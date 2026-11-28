"""CC-BY 4.0 multitrack dataset loader (`Slakh2100` + `SPDMX`) for `OtherRoformer5`.

Maps GM MIDI program families deterministically into the 5 `OtherRoformer5` stems:
  strings_pad, brass_winds, synth_lead, keys_organ, other

Strictly excludes non-commercial datasets (`MoisesDB`, `MUSDB18`) and drums/bass.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import yaml
from scipy.signal import resample_poly
from torch.utils.data import Dataset

from groove_analyzer.other_separator import OTHER_STEMS_5

_FORBIDDEN_CORPUS_NAMES: tuple[str, ...] = ("moisesdb", "musdb18", "musdb")

_KEYWORD_TO_STEM5: tuple[tuple[tuple[str, ...], str], ...] = (
    (("strings", "string", "pad", "violin", "viola", "cello", "contrabass", "ensemble", "choir"), "strings_pad"),
    (("brass", "horn", "trumpet", "trombone", "tuba", "sax", "clarinet", "oboe", "bassoon", "flute", "reed", "pipe", "wind"), "brass_winds"),
    (("synth_lead", "lead", "solo_synth"), "synth_lead"),
    (("keys", "piano", "organ", "epiano", "rhodes", "wurli", "clav", "harpsichord"), "keys_organ"),
    (("other", "pluck", "arp", "guitar", "harp", "marimba", "vibraphone", "perc", "bell", "fx"), "other"),
)


def assert_cc_by_compliant_root(path: Path) -> Path:
    """Reject non-commercial dataset paths such as `MoisesDB` or `MUSDB18`."""
    resolved = Path(path).expanduser()
    lowered = resolved.as_posix().lower()
    for bad in _FORBIDDEN_CORPUS_NAMES:
        if bad in lowered:
            raise ValueError(
                f"Forbidden non-commercial corpus {bad!r} detected in path {resolved}. "
                "Only CC-BY 4.0 corpora (Slakh2100 / SPDMX) are permitted."
            )
    return resolved


def midi_program_to_other_stem5(
    program: int | None,
    *,
    is_drum: bool = False,
    inst_class: str = "",
    plugin_name: str = "",
) -> str | None:
    """Deterministically map a General MIDI program + metadata to one of `OTHER_STEMS_5`.

    Returns `None` for drums, bass (`GM 32..39`), and lead vocals so `OtherRoformer5`
    trains purely on secondary non-drum/non-bass tonal stems.
    """
    if is_drum:
        return None
    meta_lc = f"{inst_class} {plugin_name}".strip().lower()
    if any(tok in meta_lc for tok in ("drum", "percussion kit", "lead vocal", "vocal")):
        return None
    if "bass" in meta_lc and "contrabass" not in meta_lc:
        return None

    if program is not None and 0 <= int(program) <= 127:
        p = int(program)
        if 32 <= p <= 39:
            return None  # Bass programs excluded
        if (0 <= p <= 7) or (16 <= p <= 23):
            return "keys_organ"
        if (40 <= p <= 51) or (88 <= p <= 95):
            return "strings_pad"
        if 56 <= p <= 79:
            return "brass_winds"
        if 80 <= p <= 87:
            return "synth_lead"
        # Chromatic perc (8..15), guitar (24..31), choir/voice synth (52..55), FX/ethnic (96..127)
        return "other"

    for kws, stem_name in _KEYWORD_TO_STEM5:
        if any(kw in meta_lc for kw in kws):
            return stem_name
    return None


def _read_stereo_44k_segment(wav_path: Path, start_sec: float, duration_sec: float) -> np.ndarray:
    """Read or decode a stereo 44.1 kHz segment efficiently (handles WAV & FLAC)."""
    info = sf.info(wav_path)
    src_sr = int(info.samplerate)
    target_sr = 44100
    n_src = max(1, int(round(duration_sec * src_sr)))
    start_frame = max(0, int(round(start_sec * src_sr)))
    if info.frames > 0:
        start_frame = min(start_frame, max(0, info.frames - n_src))
    data, sr = sf.read(wav_path, start=start_frame, frames=n_src, dtype="float32", always_2d=True)
    if sr != target_sr and data.shape[0] > 0:
        g = math.gcd(int(sr), target_sr)
        data = resample_poly(data, target_sr // g, int(sr) // g, axis=0).astype(np.float32, copy=False)
    if data.shape[1] == 1:
        data = np.repeat(data, 2, axis=1)
    elif data.shape[1] > 2:
        data = data[:, :2]
    target_n = int(round(duration_sec * target_sr))
    if data.shape[0] < target_n:
        data = np.pad(data, ((0, target_n - data.shape[0]), (0, 0)), mode="constant")
    elif data.shape[0] > target_n:
        data = data[:target_n]
    return data.T.astype(np.float32, copy=False)  # (2, target_n)


def _deterministic_split_is_val(track_id: str, val_mod: int = 7) -> bool:
    digest = hashlib.sha256(track_id.encode("utf-8")).digest()
    return (int.from_bytes(digest[:4], "big") % val_mod) == 0


@dataclass(frozen=True)
class OtherTrackGroup:
    """A multitrack CC-BY 4.0 song indexed into target `OTHER_STEMS_5` stem audio files."""

    track_id: str
    corpus: str
    stems: dict[str, tuple[Path, ...]]
    duration_sec: float


def _index_slakh_tracks(slakh_root: Path, split: str) -> list[OtherTrackGroup]:
    assert_cc_by_compliant_root(slakh_root)
    if not slakh_root.is_dir():
        return []

    split_dir_names = ("train",) if split == "train" else ("validation", "val", "test")
    candidate_roots = [slakh_root / d for d in split_dir_names if (slakh_root / d).is_dir()]
    has_explicit_split = bool(candidate_roots)
    if not has_explicit_split:
        candidate_roots = [slakh_root]

    groups: list[OtherTrackGroup] = []
    seen_ids: set[str] = set()
    for base in candidate_roots:
        for meta_path in sorted(base.rglob("metadata.yaml")):
            track_dir = meta_path.parent
            track_id = f"slakh:{track_dir.name}"
            if track_id in seen_ids:
                continue
            if not has_explicit_split:
                is_val = _deterministic_split_is_val(track_id)
                if (split == "train" and is_val) or (split != "train" and not is_val):
                    continue

            meta = yaml.safe_load(meta_path.read_text(encoding="utf-8")) or {}
            stems_meta = meta.get("stems", {})
            stems_dir = track_dir / "stems"
            if not isinstance(stems_meta, dict) or not stems_dir.is_dir():
                continue

            buckets: dict[str, list[Path]] = {}
            max_dur = 0.0
            for stem_key, info in sorted(stems_meta.items()):
                if not isinstance(info, dict):
                    continue
                target_stem = midi_program_to_other_stem5(
                    info.get("program_num"),
                    is_drum=bool(info.get("is_drum", False)),
                    inst_class=str(info.get("inst_class", "")),
                    plugin_name=str(info.get("plugin_name", "")),
                )
                if target_stem is None:
                    continue
                audio_p: Path | None = None
                for ext in (".flac", ".wav"):
                    cand = stems_dir / f"{stem_key}{ext}"
                    if cand.is_file():
                        audio_p = cand
                        break
                if audio_p is None:
                    continue
                sf_info = sf.info(audio_p)
                if sf_info.frames <= 0:
                    continue
                max_dur = max(max_dur, float(sf_info.duration))
                buckets.setdefault(target_stem, []).append(audio_p)

            if len(buckets) >= 2 and max_dur > 0.5:
                seen_ids.add(track_id)
                groups.append(
                    OtherTrackGroup(
                        track_id=track_id,
                        corpus="Slakh2100",
                        stems={k: tuple(sorted(v)) for k, v in sorted(buckets.items())},
                        duration_sec=max_dur,
                    )
                )
    return groups


def _index_spdmx_tracks(spdmx_root: Path, split: str) -> list[OtherTrackGroup]:
    assert_cc_by_compliant_root(spdmx_root)
    if not spdmx_root.is_dir():
        return []

    split_dir_names = ("train",) if split == "train" else ("validation", "val", "test")
    candidate_roots = [spdmx_root / d for d in split_dir_names if (spdmx_root / d).is_dir()]
    has_explicit_split = bool(candidate_roots)
    if not has_explicit_split:
        candidate_roots = [spdmx_root]

    groups: list[OtherTrackGroup] = []
    seen_ids: set[str] = set()
    for base in candidate_roots:
        for song_dir in sorted(p for p in base.rglob("*") if p.is_dir()):
            audio_files = sorted(
                [p for ext in ("*.wav", "*.flac") for p in song_dir.glob(ext) if not p.name.startswith("._")]
            )
            if len(audio_files) < 2:
                continue
            track_id = f"spdmx:{song_dir.relative_to(spdmx_root).as_posix()}"
            if track_id in seen_ids:
                continue
            if not has_explicit_split:
                is_val = _deterministic_split_is_val(track_id)
                if (split == "train" and is_val) or (split != "train" and not is_val):
                    continue

            meta_json = song_dir / "metadata.json"
            stem_prog_map: dict[str, dict] = {}
            if meta_json.is_file():
                raw_meta = json.loads(meta_json.read_text(encoding="utf-8"))
                if isinstance(raw_meta, dict):
                    stem_prog_map = raw_meta.get("stems", {})

            buckets: dict[str, list[Path]] = {}
            max_dur = 0.0
            for af in audio_files:
                if af.stem.lower() in ("mix", "mixture"):
                    continue
                smeta = stem_prog_map.get(af.stem, {})
                prog = smeta.get("program_num") if isinstance(smeta, dict) else None
                is_drum = bool(smeta.get("is_drum", False)) if isinstance(smeta, dict) else False
                target_stem = midi_program_to_other_stem5(
                    prog,
                    is_drum=is_drum,
                    inst_class=af.stem,
                )
                if target_stem is None:
                    continue
                sf_info = sf.info(af)
                if sf_info.frames <= 0:
                    continue
                max_dur = max(max_dur, float(sf_info.duration))
                buckets.setdefault(target_stem, []).append(af)

            if len(buckets) >= 2 and max_dur > 0.5:
                seen_ids.add(track_id)
                groups.append(
                    OtherTrackGroup(
                        track_id=track_id,
                        corpus="SPDMX",
                        stems={k: tuple(sorted(v)) for k, v in sorted(buckets.items())},
                        duration_sec=max_dur,
                    )
                )
    return groups


class CCBYOtherDataset(Dataset):
    """Generates deterministic `(mixture_2xN, targets_5x2xN)` batches from `Slakh2100` + `SPDMX`."""

    def __init__(
        self,
        *,
        slakh_root: Path | None = None,
        spdmx_root: Path | None = None,
        split: str = "train",
        segment_sec: float = 2.0,
        samples_per_epoch: int = 512,
        seed: int = 20261128,
    ) -> None:
        super().__init__()
        self.sr = 44100
        self.segment_sec = float(segment_sec)
        self.segment_len = int(round(self.segment_sec * self.sr))
        self.samples_per_epoch = int(samples_per_epoch)
        self.split = split
        self.base_seed = int(seed)
        self.epoch = 0

        self.tracks: list[OtherTrackGroup] = []
        if slakh_root is not None:
            self.tracks.extend(_index_slakh_tracks(Path(slakh_root), split))
        if spdmx_root is not None:
            self.tracks.extend(_index_spdmx_tracks(Path(spdmx_root), split))

        if not self.tracks:
            raise FileNotFoundError(
                f"No Slakh2100/SPDMX multitrack stems found for split={split!r}"
            )

        self.tracks_by_stem: dict[str, list[int]] = {s: [] for s in OTHER_STEMS_5}
        for idx, tr in enumerate(self.tracks):
            for s in OTHER_STEMS_5:
                if s in tr.stems:
                    self.tracks_by_stem[s].append(idx)

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return self.samples_per_epoch

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        rng = random.Random((self.base_seed * 1_000_003) ^ (self.epoch * 9176) ^ idx)

        # Balanced stratified stem pick when possible so scarce brass/synth_lead stems are seen equally.
        if idx % 2 == 0:
            non_empty_stems = [s for s in OTHER_STEMS_5 if self.tracks_by_stem[s]]
            anchor_stem = non_empty_stems[idx % len(non_empty_stems)]
            cand_indices = self.tracks_by_stem[anchor_stem]
            track = self.tracks[rng.choice(cand_indices)]
        else:
            track = self.tracks[rng.randrange(len(self.tracks))]

        max_start = max(0.0, track.duration_sec - self.segment_sec)
        start_sec = rng.uniform(0.0, max_start) if max_start > 0.05 else 0.0

        targets = np.zeros((len(OTHER_STEMS_5), 2, self.segment_len), dtype=np.float32)
        for s_idx, s_name in enumerate(OTHER_STEMS_5):
            paths = track.stems.get(s_name, ())
            if not paths:
                continue
            acc = np.zeros((2, self.segment_len), dtype=np.float32)
            for p in paths:
                seg = _read_stereo_44k_segment(p, start_sec, self.segment_sec)
                if self.split == "train":
                    seg = seg * float(rng.uniform(0.65, 1.35))
                acc += seg
            targets[s_idx] = acc

        mix = targets.sum(axis=0)
        peak = float(np.max(np.abs(mix)))
        if peak > 0.92:
            scale = 0.90 / peak
            targets *= scale
            mix *= scale

        return torch.from_numpy(mix), torch.from_numpy(targets)
