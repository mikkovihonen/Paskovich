"""Offline Apple Silicon MLX Magenta RealTime 2 (`MRT2`) audio renderer.

Consumes a deterministic `Mrt2RenderSpec` JSON serialized from Rust's live
`CompiledArrangement` and generates 48 kHz stereo audio via `mrt2_base`
(user overlay) or bundled `mrt2_small`, quantized onto MRT2's 25 Hz (40 ms)
frame grid (`0=Off`, `1=Sustain`, `2=Onset`) with binary `drm` pulses and
movement-aware MusicCoCa style embeddings.
"""

from __future__ import annotations

import functools
import math
import os
import subprocess
import uuid
from pathlib import Path
from typing import Callable, Optional, Protocol

import numpy as np
import soundfile as sf

from groove_analyzer.model_manager import DEFAULT_MODELS_DIR, verify_local_models
from groove_analyzer.pipeline import resolve_bundled_ffmpeg

ProgressEmitter = Optional[Callable[[str, float, str], None]]

MRT2_FRAME_RATE_HZ = 25
MRT2_FRAME_SAMPLES = 1920  # 48000 / 25
MRT2_SAMPLE_RATE = 48000
_TOKEN_OFFSET = 7  # NUM_RESERVED_TOKENS (6) + 1 dropout token

_ENERGY_STYLE_MODIFIERS: dict[str, str] = {
    "Low": "sparse, intimate, quiet",
    "Mid": "",
    "High": "energetic, driving, rich",
    "Peak": "full, intense, explosive, climactic",
}


class Mrt2StepEngine(Protocol):
    """Protocol implemented by both `Mrt2MlxEngine` and lightweight unit test mocks."""

    tier: str

    def embed_style_tokens(self, prompt: str, seed: int) -> list[int]: ...

    def render_frames(
        self,
        notes_grid: np.ndarray,
        drums_rail: np.ndarray,
        style_spans: list[tuple[int, int, str]],
        *,
        cfg_notes: float,
        cfg_drums: float,
        cfg_musiccoca: float,
        seed: int,
        progress_cb: ProgressEmitter = None,
    ) -> np.ndarray: ...

    def close(self) -> None: ...


def compose_section_prompt(base_prompt: str, energy_tier: str, cue_tokens: list[str]) -> str:
    """Combine base `style_prompt` with concise movement energy & articulation modifiers."""
    parts = [base_prompt.strip() or "instrumental ensemble"]
    mod = _ENERGY_STYLE_MODIFIERS.get(energy_tier, "")
    if mod:
        parts.append(mod)
    cues_lc = {c.strip().lower() for c in cue_tokens if isinstance(c, str)}
    if "legato" in cues_lc:
        parts.append("legato sustained phrasing")
    if "staccato" in cues_lc or "staccatissimo" in cues_lc or "stacc." in cues_lc:
        parts.append("crisp staccato articulation")
    return ", ".join(parts)


def build_frame_style_prompts(
    spec: dict,
    n_frames: int,
    fps: int = MRT2_FRAME_RATE_HZ,
) -> list[tuple[int, int, str]]:
    """Build contiguous `[f0, f1, prompt]` frame spans across `0..n_frames`."""
    base_prompt = str(spec.get("style_prompt", "")).strip() or "instrumental ensemble"
    follow = bool(spec.get("follow_movements", True))
    sections = spec.get("sections", []) if follow else []
    if not sections:
        return [(0, n_frames, base_prompt)]

    spans: list[tuple[int, int, str]] = []
    cursor = 0
    for sec in sections:
        s_sec = max(0.0, float(sec.get("start_sec", 0.0)))
        e_sec = max(s_sec, float(sec.get("end_sec", s_sec)))
        f0 = max(cursor, min(n_frames, int(round(s_sec * fps))))
        f1 = max(f0, min(n_frames, int(math.ceil(e_sec * fps - 1e-6))))
        if f0 > cursor:
            spans.append((cursor, f0, base_prompt))
        if f1 > f0:
            prompt = compose_section_prompt(
                base_prompt,
                str(sec.get("energy_tier", "Mid")),
                list(sec.get("cue_tokens", [])),
            )
            if spans and spans[-1][2] == prompt and spans[-1][1] == f0:
                prev_s, _, _ = spans[-1]
                spans[-1] = (prev_s, f1, prompt)
            else:
                spans.append((f0, f1, prompt))
            cursor = f1

    if cursor < n_frames:
        spans.append((cursor, n_frames, base_prompt))
    return spans or [(0, n_frames, base_prompt)]


def quantize_spec_to_frames(spec: dict) -> tuple[np.ndarray, np.ndarray, list[tuple[int, int, str]], float]:
    """Quantize `Mrt2RenderSpec` onto MRT2's 25 Hz (40 ms) conditioning rails.

    Returns `(notes_grid, drums_rail, style_spans, cfg_drums)` where:
      - `notes_grid` has shape `(n_frames, 128)` with `0=Off`, `1=Sustain`, `2=Onset`
      - `drums_rail` has shape `(n_frames,)` with `0/1` (`-1` if unconditioned)
      - `style_spans` lists contiguous `(start_frame, end_frame, prompt)` slices
    """
    fps = MRT2_FRAME_RATE_HZ
    duration_sec = max(1.0 / fps, float(spec.get("duration_sec", 1.0)))
    n_frames = max(1, int(math.ceil(duration_sec * fps - 1e-6)))

    notes_grid = np.zeros((n_frames, 128), dtype=np.int32)
    tonal_notes = sorted(
        spec.get("tonal_notes", []),
        key=lambda n: (float(n["start_sec"]), int(n["pitch"]), float(n["end_sec"])),
    )
    for note in tonal_notes:
        pitch = int(note["pitch"])
        if pitch < 0 or pitch > 127:
            continue
        s_sec = max(0.0, float(note["start_sec"]))
        e_sec = max(s_sec, float(note["end_sec"]))
        if s_sec >= duration_sec:
            continue
        f0 = min(n_frames - 1, max(0, int(round(s_sec * fps))))
        f1 = min(n_frames, max(f0 + 1, int(math.ceil(e_sec * fps - 1e-6))))
        notes_grid[f0, pitch] = 2  # Onset frame
        for f in range(f0 + 1, f1):
            if notes_grid[f, pitch] == 0:
                notes_grid[f, pitch] = 1  # Sustain frame

    drum_mode = str(spec.get("drum_mode", "full_neural")).strip().lower()
    raw_drums = spec.get("drum_hits", [])
    if drum_mode == "drumless":
        drums_rail = np.zeros((n_frames,), dtype=np.int32)
        cfg_drums = 3.0
    elif not raw_drums:
        drums_rail = np.full((n_frames,), -1, dtype=np.int32)
        cfg_drums = 1.0
    else:
        drums_rail = np.zeros((n_frames,), dtype=np.int32)
        for hit in raw_drums:
            if not bool(hit.get("is_primary_pulse", False)):
                continue
            t_sec = float(hit["time_sec"])
            if t_sec < 0.0 or t_sec >= duration_sec:
                continue
            f = min(n_frames - 1, max(0, int(round(t_sec * fps))))
            drums_rail[f] = 1
        cfg_drums = 1.5

    style_spans = build_frame_style_prompts(spec, n_frames, fps=fps)
    return notes_grid, drums_rail, style_spans, cfg_drums


class MusicCoCaTextEmbedder:
    """Offline TFLite + SentencePiece MusicCoCa text style tokenizer matching `magenta_rt`."""

    def __init__(self, musiccoca_dir: Path) -> None:
        from ai_edge_litert.interpreter import Interpreter
        import sentencepiece

        self._dir = Path(musiccoca_dir)
        spm_path = self._dir / "spm.model"
        text_enc_path = self._dir / "text_encoder.tflite"
        mapper_path = self._dir / "mapper.tflite"
        quant_path = self._dir / "pretrained_vector_quantizer.tflite"
        for req in (spm_path, text_enc_path, mapper_path, quant_path):
            if not req.is_file():
                raise FileNotFoundError(f"Missing required MusicCoCa asset: {req}")

        self._vocab = sentencepiece.SentencePieceProcessor()
        self._vocab.Load(str(spm_path))

        self._text_enc = Interpreter(model_path=str(text_enc_path))
        self._text_enc.allocate_tensors()
        self._mapper = Interpreter(model_path=str(mapper_path))
        self._mapper.allocate_tensors()
        self._quantizer = Interpreter(model_path=str(quant_path))
        self._quantizer.allocate_tensors()
        self._cache: dict[tuple[str, int], list[int]] = {}

    def prompt_to_rvq_tokens(self, prompt: str, seed: int) -> list[int]:
        """Convert style text into 12 MusicCoCa RVQ token integers cleanly."""
        key = (prompt, int(seed))
        if key in self._cache:
            return list(self._cache[key])

        max_text_length = 128
        labels = list(self._vocab.EncodeAsIds(prompt.lower()))[: max_text_length - 1]
        ids = [1] + labels  # BOS token id = 1
        num_tokens = len(ids)
        ids = ids + [0] * (max_text_length - num_tokens)
        ids_arr = np.array(ids, dtype=np.int32)
        paddings = np.ones(max_text_length, dtype=np.float32)
        paddings[:num_tokens] = 0.0

        t_in = self._text_enc.get_input_details()
        t_out = self._text_enc.get_output_details()
        for detail in t_in:
            if detail["dtype"] == np.int32:
                self._text_enc.set_tensor(detail["index"], ids_arr.reshape(detail["shape"]))
            elif detail["dtype"] == np.float32:
                self._text_enc.set_tensor(detail["index"], paddings.reshape(detail["shape"]))
        self._text_enc.invoke()
        emb = self._text_enc.get_tensor(t_out[0]["index"]).flatten().astype(np.float32)

        # Map text embedding -> audio style space deterministically
        m_in = self._mapper.get_input_details()
        m_out = self._mapper.get_output_details()
        rng = np.random.RandomState(int(seed) & 0xFFFF_FFFF)
        noise = rng.randn(*emb.shape).astype(np.float32)
        self._mapper.set_tensor(m_in[0]["index"], emb.reshape(m_in[0]["shape"]))
        self._mapper.set_tensor(m_in[1]["index"], noise.reshape(m_in[1]["shape"]))
        self._mapper.invoke()
        mapped = self._mapper.get_tensor(m_out[0]["index"]).flatten().astype(np.float32)
        norm = float(np.linalg.norm(mapped))
        if norm > 1e-8:
            mapped = mapped / norm

        q_in = self._quantizer.get_input_details()
        q_out = self._quantizer.get_output_details()
        self._quantizer.set_tensor(q_in[0]["index"], mapped.reshape(q_in[0]["shape"]))
        self._quantizer.invoke()
        tokens = self._quantizer.get_tensor(q_out[0]["index"]).flatten()[:12].astype(np.int32).tolist()
        if len(tokens) < 12:
            tokens = tokens + [-1] * (12 - len(tokens))
        self._cache[key] = list(tokens)
        return tokens


class Mrt2MlxEngine:
    """Offline Apple Silicon MLX Magenta RealTime 2 runner using `.mlxfn` + MusicCoCa."""

    def __init__(
        self,
        tier: str,
        mlxfn_path: Path,
        state_path: Path,
        musiccoca_dir: Path,
        *,
        temperature: float = 1.25,
        top_k: int = 40,
        rvq_depth: int = 12,
        warmup_steps: int = 2,
    ) -> None:
        import mlx.core as mx

        self.mx = mx
        self.tier = tier
        self.temperature = float(temperature)
        self.top_k = int(top_k)
        self.rvq_depth = int(rvq_depth)

        self._style = MusicCoCaTextEmbedder(musiccoca_dir)
        self._fn = mx.import_function(str(mlxfn_path))

        state_dict = mx.load(str(state_path))
        self._initial_state = []
        for idx in range(len(state_dict)):
            key = f"state_{idx}"
            if key not in state_dict:
                break
            self._initial_state.append(state_dict[key])
        mx.eval(self._initial_state)

        if warmup_steps > 0:
            blank = np.full((1, 1, 12 + 128 + 1), -1 + _TOKEN_OFFSET, dtype=np.int32)
            args = self._build_graph_args([-1] * 12, [-1] * 128, -1, 3.0, 1.0, 1.0, blank)
            state = list(self._initial_state)
            for _ in range(warmup_steps):
                outputs = self._fn(args + state)
                mx.eval(outputs)
                state = list(outputs[1:])

    def embed_style_tokens(self, prompt: str, seed: int) -> list[int]:
        return self._style.prompt_to_rvq_tokens(prompt, seed)

    def _build_graph_args(
        self,
        style_tokens: list[int],
        note_tokens: list[int],
        drum_token: int,
        cfg_musiccoca: float,
        cfg_notes: float,
        cfg_drums: float,
        cond_arr_override: np.ndarray | None = None,
    ) -> list[object]:
        mx = self.mx
        if cond_arr_override is None:
            cond_arr = np.array(style_tokens + note_tokens + [drum_token], dtype=np.int32) + _TOKEN_OFFSET
            cond_mx = mx.array(cond_arr.reshape(1, 1, -1), dtype=mx.int32)
        else:
            cond_mx = mx.array(cond_arr_override, dtype=mx.int32)

        masked_style = [-1] * len(style_tokens)
        neg_mc = (
            np.array(masked_style + note_tokens + [drum_token], dtype=np.int32) + _TOKEN_OFFSET
        )
        masked_notes = [-1] * len(note_tokens)
        neg_notes = (
            np.array(style_tokens + masked_notes + [drum_token], dtype=np.int32) + _TOKEN_OFFSET
        )
        return [
            cond_mx,
            mx.array([self.temperature], dtype=mx.float32),
            mx.array([self.top_k], dtype=mx.int32),
            mx.array([float(cfg_musiccoca)], dtype=mx.float32),
            mx.array([float(cfg_notes)], dtype=mx.float32),
            mx.array([float(cfg_drums)], dtype=mx.float32),
            mx.array(neg_mc.reshape(1, 1, -1), dtype=mx.int32),
            mx.array(neg_notes.reshape(1, 1, -1), dtype=mx.int32),
            mx.zeros((1, 0, self.rvq_depth), dtype=mx.int32),
        ]

    def render_frames(
        self,
        notes_grid: np.ndarray,
        drums_rail: np.ndarray,
        style_spans: list[tuple[int, int, str]],
        *,
        cfg_notes: float,
        cfg_drums: float,
        cfg_musiccoca: float,
        seed: int,
        progress_cb: ProgressEmitter = None,
    ) -> np.ndarray:
        mx = self.mx
        mx.random.seed(int(seed) & 0xFFFF_FFFF)

        n_frames = int(notes_grid.shape[0])
        prompt_tokens_by_frame: list[list[int]] = [[-1] * 12 for _ in range(n_frames)]
        for s_f, e_f, prompt in style_spans:
            toks = self.embed_style_tokens(prompt, seed)
            for f in range(max(0, s_f), min(n_frames, e_f)):
                prompt_tokens_by_frame[f] = toks

        state = list(self._initial_state)
        audio_chunks: list[np.ndarray] = []
        report_every = max(1, n_frames // 20)

        for f in range(n_frames):
            args = self._build_graph_args(
                prompt_tokens_by_frame[f],
                notes_grid[f].tolist(),
                int(drums_rail[f]),
                cfg_musiccoca,
                cfg_notes,
                cfg_drums,
            )
            outputs = self._fn(args + state)
            mx.eval(outputs)
            audio_chunks.append(np.array(outputs[0]))  # (1, 2, 1920) int16
            state = list(outputs[1:])
            if progress_cb is not None and ((f + 1) % report_every == 0 or f + 1 == n_frames):
                frac = 0.25 + 0.65 * ((f + 1) / max(1, n_frames))
                progress_cb("render", frac, f"Rendering 48 kHz hubris ({f + 1}/{n_frames} frames)...")

        stacked = np.concatenate(audio_chunks, axis=-1)  # (1, 2, N)
        pcm_f32 = stacked[0].T.astype(np.float32) / 32768.0
        return np.clip(pcm_f32, -1.0, 1.0)

    def close(self) -> None:
        if hasattr(self, "mx") and hasattr(self.mx, "clear_cache"):
            try:
                self.mx.clear_cache()
            except Exception:
                pass


def select_mrt2_tier(manifest: dict) -> tuple[str, Path, Path, Path]:
    """Choose `mrt2_base` (user overlay) if installed, else bundled `mrt2_small`."""
    mc = manifest.get("musiccoca")
    if not isinstance(mc, dict) or not mc.get("dir"):
        raise RuntimeError(
            "MusicCoCa shared resources missing from manifest. "
            "Run `uv run groove-analyzer fetch-models` first."
        )
    mc_dir = Path(mc["dir"])
    for tier_key in ("mrt2_base", "mrt2_small"):
        entry = manifest.get(tier_key)
        if isinstance(entry, dict) and entry.get("mlxfn") and entry.get("state"):
            return tier_key, Path(entry["mlxfn"]), Path(entry["state"]), mc_dir
    raise RuntimeError(
        "No Magenta RealTime 2 model installed (`mrt2_small` or `mrt2_base`). "
        "Run `uv run groove-analyzer fetch-models` or 'Summon Neural Orchestra'."
    )


def _write_output_atomic(
    pcm_stereo: np.ndarray,
    out_path: Path,
    output_format: str,
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fmt = output_format.strip().lower()
    if fmt not in ("wav", "flac", "mp3"):
        raise ValueError(f"Unsupported MRT2 output format: {output_format!r}")

    uid = uuid.uuid4().hex[:10]
    tmp_wav = out_path.parent / f".paskovich_{uid}_stage.wav"
    tmp_final = out_path.parent / f".paskovich_{uid}_final.{fmt}"
    try:
        if fmt == "wav":
            sf.write(tmp_final, pcm_stereo, MRT2_SAMPLE_RATE, subtype="PCM_24")
            os.replace(tmp_final, out_path)
            return

        sf.write(tmp_wav, pcm_stereo, MRT2_SAMPLE_RATE, subtype="PCM_24")
        ffmpeg_bin = resolve_bundled_ffmpeg()
        cmd = [ffmpeg_bin, "-y", "-nostdin", "-loglevel", "error", "-i", str(tmp_wav)]
        if fmt == "flac":
            cmd.extend(["-c:a", "flac", "-compression_level", "5", str(tmp_final)])
        else:
            cmd.extend(["-c:a", "libmp3lame", "-b:a", "320k", str(tmp_final)])
        proc = subprocess.run(
            cmd,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"ffmpeg {fmt} encode failed: {proc.stderr.strip()}")
        os.replace(tmp_final, out_path)
    finally:
        tmp_wav.unlink(missing_ok=True)
        tmp_final.unlink(missing_ok=True)


def render_mrt2_spec(
    spec_json_path: Path,
    out_audio_path: Path,
    *,
    models_dir: Path = DEFAULT_MODELS_DIR,
    addons_dir: Optional[Path] = None,
    progress_cb: ProgressEmitter = None,
    engine: Optional[Mrt2StepEngine] = None,
) -> Path:
    """Render an `Mrt2RenderSpec` JSON document offline into WAV/FLAC/MP3 on Apple Silicon."""
    import json

    spec_path = Path(spec_json_path).expanduser().resolve()
    out_path = Path(out_audio_path).expanduser().resolve()
    spec = json.loads(spec_path.read_text(encoding="utf-8"))

    def emit(stage: str, pct: float, msg: str) -> None:
        if progress_cb is not None:
            progress_cb(stage, float(min(1.0, max(0.0, pct))), msg)

    emit("prepare", 0.05, "Preparing the orchestra for an ill-advised genre change...")
    notes_grid, drums_rail, style_spans, cfg_drums = quantize_spec_to_frames(spec)
    seed = int(spec.get("seed", 0x5EED6B10))
    output_format = str(spec.get("output_format", out_path.suffix.lstrip(".") or "wav")).lower()

    owns_engine = engine is None
    active_engine = engine
    try:
        if active_engine is None:
            manifest = verify_local_models(models_dir, addons_dir=addons_dir)
            tier, mlxfn_path, state_path, mc_dir = select_mrt2_tier(manifest)
            emit("load_mrt2", 0.20, f"Summoning reluctant session musicians from unified memory ({tier})...")
            active_engine = Mrt2MlxEngine(
                tier=tier,
                mlxfn_path=mlxfn_path,
                state_path=state_path,
                musiccoca_dir=mc_dir,
            )
        else:
            emit("load_mrt2", 0.20, f"Summoning reluctant session musicians ({active_engine.tier})...")

        pcm = active_engine.render_frames(
            notes_grid,
            drums_rail,
            style_spans,
            cfg_notes=1.6,
            cfg_drums=cfg_drums,
            cfg_musiccoca=3.0,
            seed=seed,
            progress_cb=emit,
        )

        # Trim rendered audio exactly to duration_sec
        target_samples = max(1, int(round(float(spec.get("duration_sec", 1.0)) * MRT2_SAMPLE_RATE)))
        pcm = pcm[:target_samples]

        emit("encode", 0.94, "Mastering the damage to disk...")
        _write_output_atomic(pcm, out_path, output_format)
        emit("complete", 1.0, f"Reincarnation complete. Saved to {out_path.name}.")
        return out_path
    finally:
        if owns_engine and active_engine is not None:
            active_engine.close()
        try:
            import torch

            if torch.backends.mps.is_available() and hasattr(torch, "mps"):
                torch.mps.empty_cache()
        except Exception:
            pass
