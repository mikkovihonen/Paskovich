"""StemGMD (CC-BY 4.0) 6-stem dataset loader and expressive acoustic groove mixer.

Maps StemGMD's 9 isolated drum stems strictly onto 6 target stems:
  kick, snare, toms, hihat, ride, crash

Strictly isolates training kits from validation kits so validation SDR and
hihat-vs-ride-vs-crash crosstalk metrics measure genuine cross-kit generalization.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import soundfile as sf
import torch
from scipy.signal import fftconvolve
from torch.utils.data import Dataset

from groove_analyzer.drum_separator import DRUM_STEMS_6

TRAIN_KITS: tuple[str, ...] = (
    "bluebird",
    "brooklyn",
    "detroit_garage",
    "east_bay",
    "heavy",
    "motown_revisited",
    "portland",
    "retro_rock",
)
VAL_KITS: tuple[str, ...] = ("roots", "socal")

# Map raw StemGMD piece filename prefixes to our 6 canonical target stems
STEMGMD_PIECE_TO_TARGET: dict[str, str] = {
    "kick": "kick",
    "snare": "snare",
    "hi_tom": "toms",
    "mid_tom": "toms",
    "low_tom": "toms",
    "floor_tom": "toms",
    "hihat_closed": "hihat",
    "hihat_open": "hihat",
    "ride": "ride",
    "crash_left": "crash",
    "crash_right": "crash",
    "crash": "crash",
}


def _read_stereo_44k(wav_path: Path) -> np.ndarray:
    data, sr = sf.read(wav_path, dtype="float32")
    if data.ndim == 1:
        data = np.stack([data, data], axis=1)
    elif data.shape[1] > 2:
        data = data[:, :2]
    if sr != 44100:
        raise ValueError(f"Expected 44100 Hz WAV, got {sr} in {wav_path}")
    return data.T.astype(np.float32, copy=False)  # (2, samples)


def _trim_silence_tail(wav: np.ndarray, thresh: float = 1e-4) -> np.ndarray:
    env = np.max(np.abs(wav), axis=0)
    nz = np.where(env > thresh)[0]
    if len(nz) == 0:
        return wav[:, :4096]
    end = min(wav.shape[1], int(nz[-1]) + 2048)
    return wav[:, : max(2048, end)]


def _normalize_hit(wav: np.ndarray) -> np.ndarray:
    peak = float(np.max(np.abs(wav)))
    if peak < 1e-6:
        return wav
    return wav / peak


_ROLE_TO_STEM6: dict[str, str] = {
    "drum_kick": "kick",
    "drum_snare": "snare",
    "drum_tom_low": "toms",
    "drum_tom_mid": "toms",
    "drum_tom_hi": "toms",
    "drum_closed_hh": "hihat",
    "drum_open_hh": "hihat",
    "drum_ride": "ride",
    "drum_crash": "crash",
}


def _build_gmd_active_time_lookup(
    stemgmd_root: Path,
) -> dict[tuple[str, str], Path]:
    """Index Magenta GMD MIDI paths keyed cleanly by `(rel_parent, take_wav)`."""
    groove_dir = stemgmd_root / "groove"
    if not (groove_dir / "info.csv").is_file():
        return {}
    from drum_trainer.gmd_labels import _load_gmd_info_index

    midi_by_key: dict[tuple[str, str], Path] = {}
    info = _load_gmd_info_index(groove_dir)
    for midi_rel in sorted(info.keys()):
        mid_path = groove_dir / midi_rel
        if not mid_path.is_file():
            continue
        rel_p = Path(midi_rel)
        key = (rel_p.parent.as_posix(), f"{rel_p.stem}.wav")
        midi_by_key[key] = mid_path
    return midi_by_key


def _parse_active_times_for_midi(
    mid_path: Path, cache: dict[Path, dict[str, list[float]]]
) -> dict[str, list[float]]:
    if mid_path in cache:
        return cache[mid_path]
    from drum_trainer.gmd_labels import parse_gmd_midi_events

    buckets: dict[str, list[float]] = {}
    for ev in parse_gmd_midi_events(mid_path):
        s6 = _ROLE_TO_STEM6.get(ev.role)
        if s6:
            buckets.setdefault(s6, []).append(ev.time_sec)
    cache[mid_path] = buckets
    return buckets


@dataclass
class StemGMDSessionGroup:
    """Multi-track StemGMD recording folder keyed by kit + stem files + optional MIDI anchors."""

    kit: str
    stems: dict[str, list[Path]]
    active_times: dict[str, list[float]] | None = None


class StemGMD6Dataset(Dataset):
    """Generates `(mixture_2xN, targets_6x2xN)` training/validation examples.

    Supports both:
      1. `StemGMD_eval_session` / full `StemGMD` multi-track recordings (random slices +
         stem gain augmentation), and
      2. Expressive groove mixtures synthesized cleanly from `StemGMD_single_hits`
         (with hi-hat open-hit chokes, overlapping crash/ride/hi-hat phrases, tom fills,
         stereo panning jitter, optional room tail convolution, and tonal-bleed noise).
    """

    def __init__(
        self,
        stemgmd_root: Path,
        *,
        split: str = "train",
        segment_sec: float = 3.0,
        samples_per_epoch: int = 1024,
        seed: int = 20261126,
        session_ratio: float = 0.80,
    ) -> None:
        super().__init__()
        self.root = Path(stemgmd_root)
        self.sr = 44100
        self.segment_len = int(round(segment_sec * self.sr))
        self.samples_per_epoch = samples_per_epoch
        self.split = split
        self.base_seed = seed
        self.session_ratio = float(session_ratio)
        self.epoch = 0

        allowed_kits = set(TRAIN_KITS if split == "train" else VAL_KITS)

        # 1. Load isolated single hits grouped by kit -> raw_piece -> list[np.ndarray (2, L)]
        self.single_hits: dict[str, dict[str, list[np.ndarray]]] = {}
        hits_dir = self.root / "StemGMD_single_hits"
        if hits_dir.is_dir():
            for kit_dir in sorted(p for p in hits_dir.iterdir() if p.is_dir()):
                kit_name = kit_dir.name
                if kit_name not in allowed_kits:
                    continue
                pieces: dict[str, list[np.ndarray]] = {}
                for wav_path in sorted(kit_dir.glob("*.wav")):
                    piece = wav_path.stem.rsplit("-", 1)[0]
                    if piece not in STEMGMD_PIECE_TO_TARGET:
                        continue
                    arr = _trim_silence_tail(_read_stereo_44k(wav_path))
                    pieces.setdefault(piece, []).append(arr)
                if pieces:
                    self.single_hits[kit_name] = pieces

        # 2. Index extracted full session directories (eval_session or full StemGMD)
        self._gmd_midi_paths = _build_gmd_active_time_lookup(self.root)
        self._gmd_parsed_cache: dict[Path, dict[str, list[float]]] = {}
        self.sessions: list[StemGMDSessionGroup] = []
        for sub_name in ("StemGMD_eval_session", "StemGMD"):
            sub_dir = self.root / sub_name
            if not sub_dir.is_dir():
                continue
            self._index_session_tree(sub_dir, allowed_kits)

        # Build fast stratified index of sessions per scarce stem
        self.sessions_by_stem: dict[str, list[int]] = {s: [] for s in DRUM_STEMS_6}
        for s_idx, sess in enumerate(self.sessions):
            for st_name in DRUM_STEMS_6:
                if st_name not in sess.stems:
                    continue
                if sess.active_times is not None and not sess.active_times.get(st_name):
                    continue
                self.sessions_by_stem[st_name].append(s_idx)

        if not self.single_hits and not self.sessions:
            raise FileNotFoundError(
                f"No StemGMD audio found for split={split!r} under {self.root}"
            )

    def _match_kit(self, path: Path, allowed_kits: set[str]) -> str | None:
        parts = path.parts
        for part in reversed(parts):
            if part in allowed_kits:
                return part
        for part in reversed(parts):
            for k in allowed_kits:
                if part.startswith(f"{k}_") or part.endswith(f"_{k}"):
                    return k
        return None

    def _index_session_tree(self, base_dir: Path, allowed_kits: set[str]) -> None:
        # Fast path when Magenta GMD `groove/info.csv` is present alongside `audio/`:
        # avoids scanning 100k+ WAV files recursively across external drives.
        audio_root = base_dir / "audio"
        if audio_root.is_dir() and self._gmd_midi_paths:
            for (rel_sess, take_wav), mid_p in sorted(self._gmd_midi_paths.items()):
                sess_dir = audio_root / rel_sess
                if not sess_dir.is_dir():
                    continue
                active_t = _parse_active_times_for_midi(mid_p, self._gmd_parsed_cache)
                for kit_name in sorted(allowed_kits):
                    kit_dir = sess_dir / kit_name
                    if not kit_dir.is_dir():
                        continue
                    by_target: dict[str, list[Path]] = {}
                    for piece_name, target in STEMGMD_PIECE_TO_TARGET.items():
                        cand = kit_dir / piece_name / take_wav
                        if cand.is_file():
                            by_target.setdefault(target, []).append(cand)
                    if len(by_target) >= 3:
                        self.sessions.append(
                            StemGMDSessionGroup(
                                kit=kit_name,
                                stems=by_target,
                                active_times=active_t,
                            )
                        )
            if self.sessions:
                return

        # Layout 1 (eval_session without info.csv): .../<kit>/<piece>/<take>.wav
        by_take: dict[tuple[str, Path, str], dict[str, list[Path]]] = {}
        flat_dirs: set[Path] = set()

        for wav_path in sorted(base_dir.rglob("*.wav")):
            if wav_path.name.startswith("._"):
                continue
            piece_dir_name = wav_path.parent.name
            target = STEMGMD_PIECE_TO_TARGET.get(piece_dir_name)
            if target is not None:
                kit_root = wav_path.parent.parent
                kit_match = self._match_kit(kit_root, allowed_kits)
                if kit_match is not None:
                    key = (kit_match, kit_root, wav_path.name)
                    by_take.setdefault(key, {}).setdefault(target, []).append(wav_path)
            else:
                flat_dirs.add(wav_path.parent)

        for (kit_match, kit_root, take_name), by_target in sorted(by_take.items()):
            if len(by_target) >= 3:
                rel_sess = f"{kit_root.parent.parent.name}/{kit_root.parent.name}"
                mid_p = self._gmd_midi_paths.get((rel_sess, take_name))
                active_t = (
                    _parse_active_times_for_midi(mid_p, self._gmd_parsed_cache)
                    if mid_p is not None
                    else None
                )
                self.sessions.append(
                    StemGMDSessionGroup(
                        kit=kit_match,
                        stems=by_target,
                        active_times=active_t,
                    )
                )

        if self.sessions:
            return

        # Layout 2 fallback: sibling stem files sharing one leaf directory (.../<kit>/<take>/<piece>.wav)
        for dirpath in sorted(flat_dirs):
            kit_match = self._match_kit(dirpath, allowed_kits)
            if kit_match is None:
                continue
            by_target: dict[str, list[Path]] = {}
            for wav_path in sorted(dirpath.glob("*.wav")):
                if wav_path.name.startswith("._"):
                    continue
                stem_key = wav_path.stem.lower()
                mapped = next(
                    (
                        tgt
                        for prefix, tgt in STEMGMD_PIECE_TO_TARGET.items()
                        if prefix in stem_key
                    ),
                    None,
                )
                if mapped:
                    by_target.setdefault(mapped, []).append(wav_path)
            if len(by_target) >= 3:
                self.sessions.append(StemGMDSessionGroup(kit=kit_match, stems=by_target))

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __len__(self) -> int:
        return self.samples_per_epoch

    def _place_hit(
        self,
        buf: np.ndarray,
        hit: np.ndarray,
        start_sample: int,
        gain: float,
        pan_bias: float = 0.0,
    ) -> None:
        if start_sample >= buf.shape[1]:
            return
        avail = buf.shape[1] - start_sample
        n = min(avail, hit.shape[1])
        if n <= 0:
            return
        left_g = gain * (1.0 - max(0.0, pan_bias) * 0.35)
        right_g = gain * (1.0 - max(0.0, -pan_bias) * 0.35)
        buf[0, start_sample : start_sample + n] += hit[0, :n] * left_g
        buf[1, start_sample : start_sample + n] += hit[1, :n] * right_g

    def _synth_electronic_kit(self, rng: random.Random, np_rng: np.random.Generator) -> dict[str, list[np.ndarray]]:
        """Synthesize clean CC0 math-DSP electronic percussion hits to eliminate electronic drum blindspots."""
        sr = self.sr
        def stereo(mono: np.ndarray) -> np.ndarray:
            return np.stack([mono, mono], axis=0).astype(np.float32)

        t_k = np.arange(int(0.32 * sr), dtype=np.float64) / sr
        f_k = rng.uniform(42.0, 58.0) + rng.uniform(75.0, 140.0) * np.exp(-t_k / rng.uniform(0.015, 0.03))
        kick = stereo(0.9 * np.sin(2.0 * np.pi * np.cumsum(f_k) / sr) * np.exp(-t_k / rng.uniform(0.08, 0.16)))

        t_s = np.arange(int(0.24 * sr), dtype=np.float64) / sr
        sn_body = 0.45 * np.sin(2.0 * np.pi * rng.uniform(170.0, 230.0) * t_s) * np.exp(-t_s / 0.045)
        sn_noise = 0.55 * np_rng.standard_normal(len(t_s)) * np.exp(-t_s / rng.uniform(0.06, 0.11))
        snare = stereo((sn_body + sn_noise) * np.minimum(1.0, t_s / 0.001))

        t_t = np.arange(int(0.28 * sr), dtype=np.float64) / sr
        tom_hits = []
        for f0 in (rng.uniform(68.0, 88.0), rng.uniform(105.0, 130.0), rng.uniform(145.0, 185.0)):
            ft = f0 * (1.0 + 0.15 * np.exp(-t_t / 0.016))
            tom_hits.append(stereo(0.8 * np.sin(2.0 * np.pi * np.cumsum(ft) / sr) * np.exp(-t_t / 0.11)))

        t_ch = np.arange(int(0.07 * sr), dtype=np.float64) / sr
        hh_c = stereo(0.42 * np.diff(np_rng.standard_normal(len(t_ch)), prepend=0.0) * np.exp(-t_ch / 0.018))
        t_oh = np.arange(int(0.45 * sr), dtype=np.float64) / sr
        hh_o = stereo(0.42 * np.diff(np_rng.standard_normal(len(t_oh)), prepend=0.0) * np.exp(-t_oh / 0.16))

        t_cy = np.arange(int(0.85 * sr), dtype=np.float64) / sr
        ride_ping = 0.25 * np.sin(2.0 * np.pi * rng.uniform(2400.0, 3600.0) * t_cy) * np.exp(-t_cy / 0.28)
        ride_wash = 0.22 * np.diff(np_rng.standard_normal(len(t_cy)), prepend=0.0) * np.exp(-t_cy / 0.42)
        ride = stereo(ride_ping + ride_wash)
        crash = stereo(0.45 * np.diff(np_rng.standard_normal(len(t_cy)), prepend=0.0) * np.exp(-t_cy / 0.65))
        return {
            "kick": [kick],
            "snare": [snare],
            "hi_tom": [tom_hits[2]],
            "mid_tom": [tom_hits[1]],
            "low_tom": [tom_hits[0]],
            "hihat_closed": [hh_c],
            "hihat_open": [hh_o],
            "ride": [ride],
            "crash": [crash],
        }

    def _render_groove_from_hits(self, rng: random.Random, np_rng: np.random.Generator) -> np.ndarray:
        if rng.random() < 0.24 or not self.single_hits:
            pieces = self._synth_electronic_kit(rng, np_rng)
        else:
            kit = rng.choice(sorted(self.single_hits.keys()))
            pieces = self.single_hits[kit]
        targets = np.zeros((len(DRUM_STEMS_6), 2, self.segment_len), dtype=np.float32)
        stem_idx = {name: i for i, name in enumerate(DRUM_STEMS_6)}

        bpm = rng.uniform(76.0, 168.0)
        use_triplet = rng.random() < 0.20
        sub_div = 3.0 if use_triplet else 4.0
        swing = rng.uniform(0.50, 0.65) if (not use_triplet and rng.random() < 0.35) else 0.50
        step_sec = (60.0 / bpm) / sub_div
        step_samples = max(1, int(round(step_sec * self.sr)))
        n_steps = max(8, self.segment_len // step_samples)
        jitter_max = int(0.011 * self.sr)
        steps_per_bar = int(sub_div * 4)

        def pick(piece_names: Iterable[str]) -> np.ndarray | None:
            avail = [p for p in piece_names if p in pieces]
            if not avail:
                return None
            return rng.choice(pieces[rng.choice(avail)])

        # Choose metallic top-layer pattern: hihat only, ride only, OR overlapping hihat+ride+crash
        top_mode = rng.choices(
            ("hihat", "ride", "both_overlap", "crash_accent"),
            weights=(0.35, 0.25, 0.25, 0.15),
        )[0]

        hh_buf = targets[stem_idx["hihat"]]
        last_open_hh_end = 0

        for step in range(n_steps):
            swing_off = int(round((swing - 0.5) * 2.0 * step_samples)) if (not use_triplet and step % 2 == 1) else 0
            base_t = step * step_samples + swing_off + rng.randint(-jitter_max, jitter_max)
            base_t = max(0, min(self.segment_len - 1, base_t))
            beat_phase = step % steps_per_bar
            on_beat = (beat_phase % int(sub_div)) == 0
            half_bar = beat_phase == (steps_per_bar // 2)
            backbeat_1 = beat_phase == int(sub_div)
            backbeat_2 = beat_phase == int(sub_div * 3)

            # 1. Kick
            kick_prob = 0.85 if (beat_phase == 0 or half_bar) else (0.45 if on_beat else 0.16)
            if rng.random() < kick_prob:
                if (w := pick(("kick",))) is not None:
                    self._place_hit(targets[stem_idx["kick"]], w, base_t, rng.uniform(0.65, 1.15))

            # 2. Snare (+ occasional 32nd-note flam/drag ghost rolls)
            snare_prob = 0.90 if (backbeat_1 or backbeat_2) else 0.16
            if rng.random() < snare_prob:
                if (w := pick(("snare",))) is not None:
                    g = rng.uniform(0.75, 1.15) if (backbeat_1 or backbeat_2) else rng.uniform(0.22, 0.55)
                    self._place_hit(targets[stem_idx["snare"]], w, base_t, g)
                    if rng.random() < 0.14:
                        drag_t = max(0, base_t - int(rng.uniform(0.018, 0.045) * self.sr))
                        self._place_hit(targets[stem_idx["snare"]], w, drag_t, g * 0.48)

            # 3. Toms (fills & accents)
            tom_prob = 0.45 if step >= n_steps - 4 else 0.12
            if rng.random() < tom_prob:
                if (w := pick(("hi_tom", "mid_tom", "low_tom"))) is not None:
                    self._place_hit(
                        targets[stem_idx["toms"]],
                        w,
                        base_t,
                        rng.uniform(0.50, 1.0),
                        pan_bias=rng.uniform(-0.7, 0.7),
                    )

            # 4. Hi-hats with real acoustic choke envelope when closed_hh hits after open_hh
            if top_mode in ("hihat", "both_overlap", "crash_accent"):
                hh_prob = 0.85 if on_beat else 0.48
                if rng.random() < hh_prob:
                    open_hit = (not on_beat) and rng.random() < 0.25
                    piece = "hihat_open" if open_hit else "hihat_closed"
                    if (w := pick((piece, "hihat_closed"))) is not None:
                        if not open_hit and base_t < last_open_hh_end:
                            # Apply fast 18ms choke fade on ringing open hat tail
                            choke_len = min(int(0.018 * self.sr), self.segment_len - base_t)
                            fade = np.linspace(1.0, 0.0, choke_len, dtype=np.float32)
                            hh_buf[:, base_t : base_t + choke_len] *= fade
                            hh_buf[:, base_t + choke_len : min(self.segment_len, last_open_hh_end)] *= 0.05
                        g = rng.uniform(0.45, 0.95)
                        self._place_hit(hh_buf, w, base_t, g, pan_bias=rng.uniform(-0.6, 0.6))
                        if open_hit:
                            last_open_hh_end = min(self.segment_len, base_t + w.shape[1])

            # 5. Ride cymbal (steady groove + skips)
            if top_mode in ("ride", "both_overlap"):
                ride_prob = 0.82 if on_beat else 0.30
                if rng.random() < ride_prob:
                    if (w := pick(("ride",))) is not None:
                        g = rng.uniform(0.55, 1.05) if on_beat else rng.uniform(0.35, 0.75)
                        self._place_hit(
                            targets[stem_idx["ride"]],
                            w,
                            base_t,
                            g,
                            pan_bias=rng.uniform(-0.7, 0.7),
                        )

            # 6. Crash cymbal (downbeat crashes overlapping hi-hats / ride)
            crash_prob = 0.75 if (step == 0 and top_mode in ("crash_accent", "both_overlap")) else (
                0.28 if beat_phase == 0 else 0.03
            )
            if rng.random() < crash_prob:
                if (w := pick(("crash_left", "crash_right", "crash"))) is not None:
                    self._place_hit(
                        targets[stem_idx["crash"]],
                        w,
                        base_t,
                        rng.uniform(0.55, 1.05),
                        pan_bias=rng.uniform(-0.6, 0.6),
                    )

        # Optional subtle shared acoustic room reflection across kit stems
        if rng.random() < 0.35:
            ir_len = int(0.09 * self.sr)
            t_axis = np.linspace(0.0, 1.0, ir_len, dtype=np.float32)
            ir = (np_rng.standard_normal(ir_len).astype(np.float32) * np.exp(-9.0 * t_axis)) * 0.045
            ir[0] = 1.0
            for idx in range(targets.shape[0]):
                if float(np.max(np.abs(targets[idx]))) > 1e-5:
                    for ch in range(2):
                        conv = fftconvolve(targets[idx, ch], ir, mode="full")[: self.segment_len]
                        targets[idx, ch] = conv.astype(np.float32)

        return targets

    def _slice_from_session(self, rng: random.Random) -> np.ndarray:
        # Stratified rare-stem focus prevents toms/ride/crash from being starved by dense kick/snare crops
        avail_focus = [s for s in DRUM_STEMS_6 if self.sessions_by_stem.get(s)]
        focus_stem: str | None = None
        if avail_focus and rng.random() < 0.78:
            w_map = {"toms": 0.25, "crash": 0.24, "ride": 0.22, "hihat": 0.13, "snare": 0.08, "kick": 0.08}
            focus_stem = rng.choices(avail_focus, weights=[w_map[s] for s in avail_focus])[0]
            sess = self.sessions[rng.choice(self.sessions_by_stem[focus_stem])]
        else:
            sess = rng.choice(self.sessions)

        stem_idx = {name: i for i, name in enumerate(DRUM_STEMS_6)}
        any_path = next(iter(sess.stems.values()))[0]
        info = sf.info(any_path)
        max_start = max(0, int(info.frames) - self.segment_len)

        best_targets: np.ndarray | None = None
        best_score = -1.0
        anchors = sess.active_times.get(focus_stem, []) if (focus_stem and sess.active_times) else []
        n_tries = 1 if (anchors or max_start == 0) else 6

        for _ in range(n_tries):
            if anchors and max_start > 0:
                anchor_s = rng.choice(anchors)
                center = int(round((anchor_s - rng.uniform(0.15, max(0.25, self.segment_len / self.sr - 0.30))) * self.sr))
                start = max(0, min(max_start, center))
            else:
                start = rng.randint(0, max_start) if max_start > 0 else 0

            cand = np.zeros((len(DRUM_STEMS_6), 2, self.segment_len), dtype=np.float32)
            stem_gains = {name: rng.uniform(0.75, 1.30) for name in DRUM_STEMS_6}
            if focus_stem in ("toms", "ride", "crash") and rng.random() < 0.45:
                stem_gains[focus_stem] = rng.uniform(1.10, 1.55)
            for target_name, paths in sess.stems.items():
                if target_name not in stem_idx:
                    continue
                t_buf = cand[stem_idx[target_name]]
                gain = stem_gains[target_name]
                for p in paths:
                    seg, sr = sf.read(
                        p,
                        start=start,
                        frames=self.segment_len,
                        dtype="float32",
                        always_2d=True,
                    )
                    if sr != self.sr:
                        continue
                    arr = seg[:, :2].T if seg.shape[1] >= 2 else np.repeat(seg[:, :1].T, 2, axis=0)
                    n = min(self.segment_len, arr.shape[1])
                    t_buf[:, :n] += arr[:, :n] * gain

            if focus_stem is not None:
                cand_score = float(np.max(np.abs(cand[stem_idx[focus_stem]])))
            else:
                cand_score = float(np.max(np.abs(cand.sum(axis=0))))
            if cand_score > best_score:
                best_score = cand_score
                best_targets = cand
            if cand_score >= 0.025:
                break

        assert best_targets is not None
        return best_targets

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        seed = (self.base_seed + self.epoch * 1_000_003 + idx * 97_919) & 0xFFFF_FFFF
        rng = random.Random(seed)
        np_rng = np.random.default_rng(seed)

        if self.sessions and (not self.single_hits or rng.random() < self.session_ratio):
            targets = self._slice_from_session(rng)
        else:
            targets = self._render_groove_from_hits(rng, np_rng)

        # Normalize mixture peak cleanly below clipping while keeping stem ratios intact
        mix = targets.sum(axis=0)
        peak = float(np.max(np.abs(mix)))
        if peak > 1e-4:
            scale = rng.uniform(0.55, 0.95) / peak
            targets = targets * scale
            mix = targets.sum(axis=0)

        return torch.from_numpy(mix.copy()), torch.from_numpy(targets.copy())
