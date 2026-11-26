"""End-to-end 100% offline Apple Silicon ML pipeline producing SongBlueprint JSON."""

from __future__ import annotations

import contextlib
import gc
import hashlib
import json
import logging
import math
import os
import shutil
import subprocess
import sys
import uuid
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import pyloudnorm as pyln
import soundfile as sf
import torch

from groove_analyzer.features import (
    build_beat_grid,
    extract_drum_stems,
    extract_harmonic_grid,
    extract_tonal_stems,
    finalize_sections_and_stems,
    snap_sections_to_downbeats,
)
from groove_analyzer.larsnet_model import LarsNetSeparator
from groove_analyzer.model_manager import DEFAULT_MODELS_DIR, verify_local_models
from groove_analyzer.models import (
    DrumLayout,
    GenerationRecipe,
    GrooveBlueprintDocument,
    PrngAlgo,
    SongBlueprint,
    SourceMeta,
    TempoMode,
)

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

ProgressEmitter = Callable[[str, float, str], None]

CANONICAL_6_STEMS = ("vocals", "drums", "bass", "guitar", "piano", "other")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _mps_cleanup() -> None:
    gc.collect()
    if torch.backends.mps.is_available():
        try:
            torch.mps.empty_cache()
        except Exception:
            pass


def _ingest_and_normalize(
    input_audio: Path,
    norm_wav_path: Path,
) -> tuple[str, float, float | None]:
    """Decode input audio via ffmpeg to 44.1 kHz stereo float32 WAV and compute SHA-256 + LUFS."""
    source_sha = _sha256_file(input_audio)
    norm_wav_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg",
        "-y",
        "-v",
        "error",
        "-i",
        str(input_audio),
        "-ac",
        "2",
        "-ar",
        "44100",
        "-c:a",
        "pcm_f32le",
        str(norm_wav_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0 or not norm_wav_path.is_file():
        raise RuntimeError(
            f"ffmpeg ingest failed (rc={proc.returncode}): {proc.stderr.strip()}"
        )

    audio, sr = sf.read(norm_wav_path, dtype="float32")
    if audio.ndim == 1:
        audio = np.stack([audio, audio], axis=1)
    duration_sec = float(len(audio) / sr)
    if duration_sec <= 0.0:
        raise RuntimeError("SILENT_AUDIO: decoded audio has zero duration")
    if float(np.max(np.abs(audio))) < 1e-5:
        raise RuntimeError("SILENT_AUDIO: decoded audio contains no audible signal")

    lufs: float | None = None
    if duration_sec >= 0.45:
        try:
            meter = pyln.Meter(sr)
            measured = float(meter.integrated_loudness(audio))
            if math.isfinite(measured) and measured > -120.0:
                lufs = round(measured, 2)
        except Exception:
            lufs = None

    return source_sha, duration_sec, lufs


def _separate_6_stems_bs_roformer(
    input_dir: Path,
    stems_out_dir: Path,
    manifest: dict[str, dict[str, str]],
) -> dict[str, Path]:
    from bs_roformer.clean_api import BSRoformerSession

    bs_info = manifest["bs_roformer"]
    ckpt_path = Path(bs_info["ckpt"])
    cfg_path = Path(bs_info["config"])

    raw_out = stems_out_dir / "_raw"
    raw_out.mkdir(parents=True, exist_ok=True)

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    session: BSRoformerSession | None = None
    try:
        session = BSRoformerSession(
            model_name="roformer-model-bs-roformer-sw-by-jarredou",
            model_path=ckpt_path,
            config_path=cfg_path,
            device=device,
            progress=False,
        )
        session.load()
        out_manifest = session.infer(
            input_dir,
            store_dir=raw_out,
            verbose=False,
            output_format="wav_float32",
        )
    except Exception as exc:
        if device.type == "mps":
            logging.getLogger("groove_analyzer").warning(
                "BS-RoFormer MPS fallback to CPU due to: %s", exc
            )
            if session is not None:
                try:
                    session.close()
                except Exception:
                    pass
            _mps_cleanup()
            session = BSRoformerSession(
                model_name="roformer-model-bs-roformer-sw-by-jarredou",
                model_path=ckpt_path,
                config_path=cfg_path,
                device=torch.device("cpu"),
                progress=False,
            )
            session.load()
            out_manifest = session.infer(
                input_dir,
                store_dir=raw_out,
                verbose=False,
                output_format="wav_float32",
            )
        else:
            raise
    finally:
        if session is not None:
            try:
                session.close()
            except Exception:
                pass
        _mps_cleanup()

    stem_paths: dict[str, Path] = {}
    for out_file in out_manifest.outputs:
        oid = out_file.output_id.lower()
        if oid in CANONICAL_6_STEMS:
            dest = stems_out_dir / f"{oid}.wav"
            shutil.move(str(out_file.output_path), str(dest))
            stem_paths[oid] = dest

    if "drums" not in stem_paths:
        raise RuntimeError("BS-RoFormer 6-stem separation did not produce drums stem")
    return stem_paths


def _separate_6_stems_fast_demucs(
    norm_wav_path: Path,
    stems_out_dir: Path,
) -> dict[str, Path]:
    from demucs.apply import apply_model
    from demucs.pretrained import get_model as demucs_get_model

    stems_out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(42)
    model = demucs_get_model("htdemucs_6s")
    model.eval()
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

    audio, sr = sf.read(norm_wav_path, dtype="float32")
    if audio.ndim == 1:
        audio = np.stack([audio, audio], axis=1)
    wav_tensor = torch.from_numpy(audio.T.copy()).unsqueeze(0)  # (1, 2, T)

    ref = wav_tensor.mean(0)
    mean = ref.mean()
    std = ref.std().clamp_min(1e-8)
    norm_tensor = (wav_tensor - mean) / std

    try:
        model.to(device)
        with torch.no_grad():
            sources = apply_model(
                model,
                norm_tensor.to(device),
                shifts=1,
                split=True,
                overlap=0.25,
                progress=False,
                num_workers=0,
                device=device,
            )
    except Exception as exc:
        if device.type == "mps":
            logging.getLogger("groove_analyzer").warning(
                "htdemucs_6s MPS fallback to CPU due to: %s", exc
            )
            _mps_cleanup()
            model.to("cpu")
            with torch.no_grad():
                sources = apply_model(
                    model,
                    norm_tensor.cpu(),
                    shifts=1,
                    split=True,
                    overlap=0.25,
                    progress=False,
                    num_workers=0,
                    device="cpu",
                )
        else:
            raise
    finally:
        del model
        _mps_cleanup()

    sources = (sources[0] * std + mean).cpu()
    stem_paths: dict[str, Path] = {}
    for idx, name in enumerate(sources_names := ["drums", "bass", "other", "vocals", "guitar", "piano"]):
        _ = sources_names
        if idx < sources.shape[0]:
            dest = stems_out_dir / f"{name}.wav"
            sf.write(dest, sources[idx].numpy().T, 44100, subtype="FLOAT")
            stem_paths[name] = dest

    if "drums" not in stem_paths:
        raise RuntimeError("htdemucs_6s separation did not produce drums stem")
    return stem_paths


def _separate_drums_larsnet(
    drums_wav: Path,
    drum_out_dir: Path,
    manifest: dict[str, dict[str, str]],
) -> dict[str, Path]:
    drum_out_dir.mkdir(parents=True, exist_ok=True)
    lars_dir = Path(manifest["larsnet"]["kick"]).parent.parent
    # Handle either <models_dir>/larsnet/<stem>/<file>.pth or flat directory
    if not (lars_dir / "snare").is_dir() and (lars_dir.parent / "snare").is_dir():
        lars_dir = lars_dir.parent

    audio, sr = sf.read(drums_wav, dtype="float32")
    if audio.ndim == 1:
        audio = np.stack([audio, audio], axis=1)
    tensor = torch.from_numpy(audio.T.copy())

    larsnet = LarsNetSeparator(lars_dir, wiener_filter=True, wiener_exponent=1.0)
    try:
        stems = larsnet.separate(tensor)
    finally:
        del larsnet
        _mps_cleanup()

    out_paths: dict[str, Path] = {}
    for sub_name, wav_tensor in stems.items():
        dest = drum_out_dir / f"{sub_name}.wav"
        sf.write(dest, wav_tensor.numpy().T, 44100, subtype="FLOAT")
        out_paths[sub_name] = dest
    return out_paths


def _track_beats_beat_this(
    norm_wav_path: Path,
    manifest: dict[str, dict[str, str]],
) -> tuple[list[float], list[float]]:
    from beat_this.inference import File2Beats

    ckpt = manifest["beat_this"]["ckpt"]
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    tracker = None
    try:
        tracker = File2Beats(checkpoint_path=ckpt, device=device, dbn=False)
        beats, downbeats = tracker(str(norm_wav_path))
    except Exception as exc:
        if device == "mps":
            logging.getLogger("groove_analyzer").warning(
                "Beat This! MPS fallback to CPU due to: %s", exc
            )
            del tracker
            _mps_cleanup()
            tracker = File2Beats(checkpoint_path=ckpt, device="cpu", dbn=False)
            beats, downbeats = tracker(str(norm_wav_path))
        else:
            raise
    finally:
        del tracker
        _mps_cleanup()

    return [float(b) for b in beats], [float(d) for d in downbeats]


def _analyze_structure_allin1_mlx(
    norm_wav_path: Path,
    stems_dir: Path,
    work_dir: Path,
    manifest: dict[str, dict[str, str]],
) -> list[tuple[float, float, str]]:
    from allin1_mlx.analyze import analyze as allin1_analyze

    weights_dir = Path(manifest["allin1_mlx"]["dir"])
    out_dir = work_dir / "allin1_out"
    demix_dir = work_dir / "allin1_demix"
    spec_dir = work_dir / "allin1_spec"
    out_dir.mkdir(parents=True, exist_ok=True)

    prev_cwd = Path.cwd()
    os.chdir(work_dir)
    try:
        result = allin1_analyze(
            paths=[str(norm_wav_path)],
            out_dir=str(out_dir),
            demix_dir=str(demix_dir),
            spec_dir=str(spec_dir),
            stems_dir=str(stems_dir),
            model="harmonix-all",
            device="mlx",
            multiprocess=False,
            keep_byproducts=False,
            mlx_weights_dir=str(weights_dir),
            demix_seed=42,
        )
    finally:
        os.chdir(prev_cwd)

    res_obj = result[0] if isinstance(result, list) else result
    return [(float(seg.start), float(seg.end), str(seg.label)) for seg in res_obj.segments]


def run_analysis(
    input_audio: Path,
    out_blueprint_json: Path,
    *,
    work_dir: Optional[Path] = None,
    models_dir: Path = DEFAULT_MODELS_DIR,
    fast_mode: bool = False,
    seed: int = 0x5EED6B10,
    progress_cb: Optional[ProgressEmitter] = None,
) -> SongBlueprint:
    """Execute the complete offline ML analysis pipeline and write validated SongBlueprint JSON."""
    input_audio = Path(input_audio).expanduser().resolve()
    if not input_audio.is_file():
        raise FileNotFoundError(f"Input audio file not found: {input_audio}")

    out_blueprint_json = Path(out_blueprint_json).expanduser().resolve()
    models_dir = Path(models_dir).expanduser().resolve()

    def emit(stage: str, prog: float, msg: str) -> None:
        if progress_cb is not None:
            progress_cb(stage, float(min(1.0, max(0.0, prog))), msg)

    # Always isolate intermediate byproducts & allin1-mlx basenames inside a unique UUID directory
    owns_work_dir = work_dir is None
    job_uuid = uuid.uuid4().hex
    resolved_work_dir = (
        Path(work_dir).expanduser().resolve()
        if work_dir is not None
        else Path(os.environ.get("TMPDIR", "/tmp")) / f"groove-analyzer-{job_uuid}"
    )
    job_root = resolved_work_dir / f"job_{job_uuid}"
    job_root.mkdir(parents=True, exist_ok=True)

    # Route all third-party prints/warnings to stderr so stdout carries strictly NDJSON
    logging.basicConfig(level=logging.WARNING, stream=sys.stderr, force=True)

    try:
        with contextlib.redirect_stdout(sys.stderr):
            emit("verify_models", 0.02, "Inspecting your questionable source material...")
            manifest = verify_local_models(models_dir)

            emit("ingest", 0.06, "Inspecting your questionable source material...")
            input_sub = job_root / "input"
            norm_wav = input_sub / f"{job_uuid}.wav"
            source_sha, duration_sec, integrated_lufs = _ingest_and_normalize(
                input_audio, norm_wav
            )

            emit(
                "demix",
                0.16,
                "Separating the wheat from your mixdown...",
            )
            stems_6_dir = job_root / "stems_6"
            if fast_mode:
                stem_6_paths = _separate_6_stems_fast_demucs(norm_wav, stems_6_dir)
            else:
                stem_6_paths = _separate_6_stems_bs_roformer(input_sub, stems_6_dir, manifest)

            emit("drums", 0.42, "Isolating percussion before the Maestro loses patience...")
            drum_sub_paths = _separate_drums_larsnet(
                stem_6_paths["drums"], job_root / "drum_stems", manifest
            )

            emit("beats", 0.60, "Measuring how badly the drummer drifted...")
            beats_s, downbeats_s = _track_beats_beat_this(norm_wav, manifest)
            grid, tempo_map = build_beat_grid(beats_s, downbeats_s, duration_sec)

            emit("structure", 0.74, "Cataloguing movements and questionable drop decisions...")
            raw_segments = _analyze_structure_allin1_mlx(
                norm_wav, stems_6_dir, job_root, manifest
            )
            snapped_sections = snap_sections_to_downbeats(raw_segments, grid)

            # Map bar boundaries back to seconds for energy window calculations
            section_spans_sec: list[tuple[str, float, float]] = []
            bpb = grid.time_sig[0]
            beat_sec = 60.0 / max(grid.median_bpm, 20.0)
            for sec_id, _, s_bar, e_bar in snapped_sections:
                t0 = (
                    float(grid.beat_times_sec[(s_bar - 1) * bpb])
                    if (s_bar - 1) * bpb < len(grid.beat_times_sec)
                    else float((s_bar - 1) * bpb * beat_sec)
                )
                e_idx = (e_bar - 1) * bpb
                t1 = (
                    float(grid.beat_times_sec[e_idx])
                    if e_idx < len(grid.beat_times_sec)
                    else max(t0 + 0.1, duration_sec)
                )
                section_spans_sec.append((sec_id, t0, max(t0 + 0.05, t1)))

            emit("features", 0.85, "Discarding your melodies. Keeping only the skeleton...")
            drum_raw, drum_energy = extract_drum_stems(drum_sub_paths, grid, section_spans_sec)

            tonal_paths = {k: v for k, v in stem_6_paths.items() if k != "drums"}
            from basic_pitch.inference import Model as BPModel

            bp_model = BPModel(manifest["basic_pitch"]["onnx"])
            tonal_raw, tonal_energy = extract_tonal_stems(
                tonal_paths, grid, section_spans_sec, bp_model
            )

            detected_key, detected_scale, harmonic_grid = extract_harmonic_grid(tonal_paths, grid)

            all_raw_stems = drum_raw + tonal_raw
            if not all_raw_stems:
                raise RuntimeError("SILENT_AUDIO: no audible rhythmic or melodic stems extracted")
            all_energy = {**drum_energy, **tonal_energy}
            sections, stems = finalize_sections_and_stems(
                all_raw_stems, all_energy, snapped_sections
            )

            blueprint = GrooveBlueprintDocument(
                source_meta=SourceMeta(
                    filename=input_audio.name,
                    sha256=source_sha,
                    duration_sec=round(duration_sec, 6),
                    sample_rate=44100,
                    detected_key=detected_key,
                    detected_scale=detected_scale,
                    median_bpm=grid.median_bpm,
                    tempo_stability=grid.tempo_stability,
                    integrated_lufs=integrated_lufs,
                ),
                tempo_map=tempo_map,
                sections=sections,
                harmonic_grid=harmonic_grid,
                stems=stems,
                generation_recipe=GenerationRecipe(
                    prng_algo=PrngAlgo.CHACHA8,
                    seed=seed,
                    seed_slot=0,
                    target_track_count=8,
                    drum_layout=DrumLayout.CONSOLIDATED_MC707,
                    tempo_mode=TempoMode.HOST_SYNC,
                    target_bpm=grid.median_bpm,
                    target_key=detected_key,
                    target_scale=detected_scale,
                    groove_fidelity=0.90,
                    harmonic_divergence=0.65,
                    melodic_mutation=0.80,
                    hardware_profile="roland_mc707_8ch",
                ),
            )

            # Validate against schema if accessible on disk
            schema_candidate = Path(__file__).resolve().parents[4] / "schema" / "song_blueprint.schema.json"
            if schema_candidate.is_file():
                import jsonschema

                schema = json.loads(schema_candidate.read_text(encoding="utf-8"))
                jsonschema.Draft202012Validator(schema).validate(
                    blueprint.model_dump(mode="json")
                )

            out_blueprint_json.parent.mkdir(parents=True, exist_ok=True)
            tmp_out = out_blueprint_json.with_suffix(".json.tmp")
            tmp_out.write_text(blueprint.model_dump_json(indent=2), encoding="utf-8")
            tmp_out.replace(out_blueprint_json)

        emit("complete", 1.0, "Applying superior Paskovich counterpoint...")
        return blueprint
    finally:
        if owns_work_dir:
            shutil.rmtree(resolved_work_dir, ignore_errors=True)
        else:
            shutil.rmtree(job_root, ignore_errors=True)
        _mps_cleanup()
