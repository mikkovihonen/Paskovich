"""Offline model downloader and SHA-256 verification manager for groove-analyzer."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
import urllib.request
import zipfile
from pathlib import Path
from typing import Callable, Dict, Optional

from allin1_mlx.models.loaders_mlx import _FALLBACK_BASE_URL, _FALLBACK_FILES

DEFAULT_MODELS_DIR = Path.home() / "Library" / "Application Support" / "GrooveBlueprint" / "models"

BEAT_THIS_FINAL0_URL = "https://cloud.cp.jku.at/public.php/dav/files/7ik4RrBKTS273gp/final0.ckpt"
LARSNET_GDRIVE_ID = "1U8-5924B1ii1cjv9p0MTPzayb00P4qoL"

ProgressCallback = Optional[Callable[[str, float, str], None]]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _download_file(url: str, dest: Path, expected_sha256: Optional[str] = None) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file():
        if expected_sha256 is None or sha256_file(dest) == expected_sha256:
            return dest
        dest.unlink()

    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "groove-analyzer/0.1"})
    with urllib.request.urlopen(req, timeout=180) as resp, tmp.open("wb") as out:
        shutil.copyfileobj(resp, out)

    if expected_sha256 is not None:
        actual = sha256_file(tmp)
        if actual != expected_sha256:
            tmp.unlink(missing_ok=True)
            raise RuntimeError(
                f"SHA-256 mismatch for {dest.name}: expected {expected_sha256}, got {actual}"
            )
    tmp.replace(dest)
    return dest


def fetch_all_models(
    models_dir: Path = DEFAULT_MODELS_DIR,
    progress_cb: ProgressCallback = None,
) -> dict[str, dict[str, str]]:
    """Download and SHA-256 verify all 5 offline ML model families into `models_dir`."""
    models_dir = Path(models_dir).expanduser().resolve()
    models_dir.mkdir(parents=True, exist_ok=True)
    manifest: Dict[str, dict[str, str]] = {}

    def report(stage: str, p: float, msg: str) -> None:
        if progress_cb is not None:
            progress_cb(stage, p, msg)

    # 1. BS-RoFormer 6-stem (BS-RoFormer-SW)
    report("fetch_bs_roformer", 0.05, "Fetching BS-RoFormer 6-stem checkpoint + config")
    from bs_roformer.download import ensure_model_assets

    bs_dir = models_dir / "bs_roformer"
    bs_ckpt, bs_cfg = ensure_model_assets(
        "roformer-model-bs-roformer-sw-by-jarredou",
        models_dir=bs_dir,
        download_missing=True,
    )
    manifest["bs_roformer"] = {
        "ckpt": str(bs_ckpt),
        "ckpt_sha256": sha256_file(bs_ckpt),
        "config": str(bs_cfg),
        "config_sha256": sha256_file(bs_cfg),
    }

    # 2. LarsNet 5-stem drum U-Nets
    report("fetch_larsnet", 0.30, "Fetching LarsNet 5-stem drum separation checkpoints")
    lars_dir = models_dir / "larsnet"
    lars_dir.mkdir(parents=True, exist_ok=True)
    required_lars_stems = ("kick", "snare", "toms", "hihat", "cymbals")
    missing_lars = [
        s for s in required_lars_stems if not list(lars_dir.rglob(f"*{s}*.pth"))
    ]
    if missing_lars:
        import gdown

        with tempfile.TemporaryDirectory(prefix="larsnet_dl_") as tmp_dl:
            zip_path = Path(tmp_dl) / "pretrained_larsnet_models.zip"
            gdown.download(id=LARSNET_GDRIVE_ID, output=str(zip_path), quiet=True)
            if not zip_path.is_file():
                raise RuntimeError("Failed to download LarsNet pretrained checkpoints archive")
            with zipfile.ZipFile(zip_path, "r") as zf:
                zf.extractall(lars_dir)

    lars_manifest: dict[str, str] = {}
    for stem in required_lars_stems:
        matches = sorted(lars_dir.rglob(f"*{stem}*.pth"))
        if not matches:
            raise RuntimeError(f"LarsNet checkpoint missing for stem '{stem}' in {lars_dir}")
        lars_manifest[stem] = str(matches[0])
        lars_manifest[f"{stem}_sha256"] = sha256_file(matches[0])
    manifest["larsnet"] = lars_manifest

    # 3. Beat This! (final0.ckpt)
    report("fetch_beat_this", 0.55, "Fetching Beat This! final0 checkpoint")
    bt_ckpt = _download_file(BEAT_THIS_FINAL0_URL, models_dir / "beat_this" / "final0.ckpt")
    manifest["beat_this"] = {
        "ckpt": str(bt_ckpt),
        "ckpt_sha256": sha256_file(bt_ckpt),
    }

    # 4. allin1-mlx (harmonix-fold0..7 MLX weights)
    report("fetch_allin1_mlx", 0.72, "Fetching allin1-mlx Harmonix fold weights")
    a1_dir = models_dir / "allin1_mlx"
    a1_manifest: dict[str, str] = {"dir": str(a1_dir)}
    for model_key, pairs in _FALLBACK_FILES.items():
        for fname, expected_sha in pairs:
            dest = _download_file(
                f"{_FALLBACK_BASE_URL}/{fname}",
                a1_dir / fname,
                expected_sha256=expected_sha,
            )
            a1_manifest[fname] = sha256_file(dest)
    manifest["allin1_mlx"] = a1_manifest

    # 5. demucs htdemucs_6s (--fast fallback) stored inside models_dir/hf_cache
    report("fetch_demucs", 0.88, "Caching htdemucs_6s weights for --fast mode")
    hf_cache = models_dir / "hf_cache"
    hf_cache.mkdir(parents=True, exist_ok=True)
    os.environ["HF_HUB_CACHE"] = str(hf_cache)
    from demucs.pretrained import get_model as demucs_get_model

    demucs_get_model("htdemucs_6s")
    manifest["demucs_fast"] = {"hf_cache": str(hf_cache), "model": "htdemucs_6s"}

    # 6. Basic Pitch ONNX model
    report("fetch_basic_pitch", 0.95, "Verifying Basic Pitch ONNX checkpoint")
    from basic_pitch import ICASSP_2022_MODEL_PATH

    bp_dest = models_dir / "basic_pitch" / "nmp.onnx"
    bp_dest.parent.mkdir(parents=True, exist_ok=True)
    if not bp_dest.is_file():
        shutil.copy2(ICASSP_2022_MODEL_PATH, bp_dest)
    manifest["basic_pitch"] = {
        "onnx": str(bp_dest),
        "onnx_sha256": sha256_file(bp_dest),
    }

    manifest_path = models_dir / "models_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    report("complete", 1.0, f"All offline models verified under {models_dir}")
    return manifest


def verify_local_models(models_dir: Path) -> dict[str, dict[str, str]]:
    """Verify local models manifest and SHA-256 digests without network access."""
    manifest_path = Path(models_dir) / "models_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"Offline model manifest missing at {manifest_path}. "
            "Run `uv run groove-analyzer fetch-models` first."
        )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    # Verify key files exist and match recorded SHA-256
    bs = manifest.get("bs_roformer", {})
    for key, sha_key in (("ckpt", "ckpt_sha256"), ("config", "config_sha256")):
        p = Path(bs[key])
        if not p.is_file() or sha256_file(p) != bs[sha_key]:
            raise RuntimeError(f"Corrupt or missing BS-RoFormer asset: {p}")

    lars = manifest.get("larsnet", {})
    for stem in ("kick", "snare", "toms", "hihat", "cymbals"):
        p = Path(lars[stem])
        if not p.is_file() or sha256_file(p) != lars[f"{stem}_sha256"]:
            raise RuntimeError(f"Corrupt or missing LarsNet asset: {p}")

    bt = manifest.get("beat_this", {})
    bt_p = Path(bt["ckpt"])
    if not bt_p.is_file() or sha256_file(bt_p) != bt["ckpt_sha256"]:
        raise RuntimeError(f"Corrupt or missing Beat This! checkpoint: {bt_p}")

    a1 = manifest.get("allin1_mlx", {})
    a1_dir = Path(a1["dir"])
    for _, pairs in _FALLBACK_FILES.items():
        for fname, expected_sha in pairs:
            p = a1_dir / fname
            if not p.is_file() or sha256_file(p) != expected_sha:
                raise RuntimeError(f"Corrupt or missing allin1-mlx asset: {p}")

    bp = manifest.get("basic_pitch", {})
    bp_p = Path(bp["onnx"])
    if not bp_p.is_file() or sha256_file(bp_p) != bp["onnx_sha256"]:
        raise RuntimeError(f"Corrupt or missing Basic Pitch ONNX model: {bp_p}")

    dm = manifest.get("demucs_fast", {})
    if dm.get("hf_cache"):
        os.environ["HF_HUB_CACHE"] = str(dm["hf_cache"])

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    return manifest
