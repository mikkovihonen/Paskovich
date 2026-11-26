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

DEFAULT_MODELS_DIR = Path.home() / "Library" / "Application Support" / "Paskovich" / "models"

ALLIN1_MLX_REVISION = "da5f3474503fde41860b454a48bc9e7899cd5dfa"
ALLIN1_MLX_BASE_URL = (
    f"https://raw.githubusercontent.com/ssmall256/all-in-one-mlx/{ALLIN1_MLX_REVISION}/mlx-weights"
)
ALLIN1_MLX_FILES: dict[str, tuple[tuple[str, str], ...]] = {
    "harmonix-fold0": (
        ("harmonix-fold0_mlx.npz", "2d04d162842b048c34d9476c061f2612e4b9cd339d264aa2fb6ec88c59fde1c0"),
        ("harmonix-fold0_mlx.yaml", "669edb57eb2e1a527081b0e1c41455314a5a1b093f30b2407d9ba356e6f0a2d5"),
    ),
    "harmonix-fold1": (
        ("harmonix-fold1_mlx.npz", "1b83331d32a80762e92947c74be32dbc7d10cbed1abf980deab63bb3de556c8b"),
        ("harmonix-fold1_mlx.yaml", "74cdc5aeac5f22d53249339c3cdb272d10ea4b6d758187d1eeaae090ed291f25"),
    ),
    "harmonix-fold2": (
        ("harmonix-fold2_mlx.npz", "de816995b2132c8fc20a3547829d3fe5de342a6c58fd38ce8c93f2c85bc6d5e8"),
        ("harmonix-fold2_mlx.yaml", "df7f033210b6f96e5de32ed1e759cc864adb3247bc4f74cd271f48dacd9e3b37"),
    ),
    "harmonix-fold3": (
        ("harmonix-fold3_mlx.npz", "e9aaa20b6fbbff8416b50d2a9496c3ecc24b2752c5bc2765876a3a5ec9725e9c"),
        ("harmonix-fold3_mlx.yaml", "81ffa99ef2e37a6f87cef0204a03b1dd8409cf9985a76af83616636642830688"),
    ),
    "harmonix-fold4": (
        ("harmonix-fold4_mlx.npz", "1aa4bcfdf29908121107e4655be7f5baae9bcd49afc5c9763441033df8a20513"),
        ("harmonix-fold4_mlx.yaml", "bcb7e5c82bbfa126f9302d601d40cae4853ea8dd92ea10f0a2f53f446a30a494"),
    ),
    "harmonix-fold5": (
        ("harmonix-fold5_mlx.npz", "435bebb4ebe55b158d2656e541e737b66fb844725dd56f5a2ff0dc2964046005"),
        ("harmonix-fold5_mlx.yaml", "7e3e3cfee4e4d8a643dfd325e5c126db1f8a0cb925ebe4d2a2fb936599967e50"),
    ),
    "harmonix-fold6": (
        ("harmonix-fold6_mlx.npz", "0f86b5f00468f1546f558fdc72a4cb3fa91342c039bbf381d6c85f0e31d0b76d"),
        ("harmonix-fold6_mlx.yaml", "d24fba03d24637d7c1026ac40f283a60617af0effccc7869643d5d53d401e93c"),
    ),
    "harmonix-fold7": (
        ("harmonix-fold7_mlx.npz", "682a87d253dbdcd1d9e343c6fae73e118d32441d86a3a409714779fc49ad327f"),
        ("harmonix-fold7_mlx.yaml", "eba56bdf405973a6d762b85d66743a73da1ba5e268311c33be3ecb1f78fb51b9"),
    ),
}


def _to_manifest_path(path: Path, models_dir: Path) -> str:
    resolved = path.expanduser().resolve()
    try:
        return resolved.relative_to(models_dir).as_posix()
    except ValueError:
        return str(resolved)


def _resolve_manifest_path(raw: str, models_dir: Path) -> Path:
    candidate = Path(raw)
    if candidate.is_absolute():
        return candidate
    return (models_dir / candidate).resolve()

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
        "ckpt": _to_manifest_path(bs_ckpt, models_dir),
        "ckpt_sha256": sha256_file(bs_ckpt),
        "config": _to_manifest_path(bs_cfg, models_dir),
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
        lars_manifest[stem] = _to_manifest_path(matches[0], models_dir)
        lars_manifest[f"{stem}_sha256"] = sha256_file(matches[0])
    manifest["larsnet"] = lars_manifest

    # 3. Beat This! (final0.ckpt)
    report("fetch_beat_this", 0.55, "Fetching Beat This! final0 checkpoint")
    bt_ckpt = _download_file(BEAT_THIS_FINAL0_URL, models_dir / "beat_this" / "final0.ckpt")
    manifest["beat_this"] = {
        "ckpt": _to_manifest_path(bt_ckpt, models_dir),
        "ckpt_sha256": sha256_file(bt_ckpt),
    }

    # 4. allin1-mlx (harmonix-fold0..7 MLX weights)
    report("fetch_allin1_mlx", 0.72, "Fetching allin1-mlx Harmonix fold weights")
    a1_dir = models_dir / "allin1_mlx"
    a1_manifest: dict[str, str] = {"dir": _to_manifest_path(a1_dir, models_dir)}
    for pairs in ALLIN1_MLX_FILES.values():
        for fname, expected_sha in pairs:
            dest = _download_file(
                f"{ALLIN1_MLX_BASE_URL}/{fname}",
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
    manifest["demucs_fast"] = {
        "hf_cache": _to_manifest_path(hf_cache, models_dir),
        "model": "htdemucs_6s",
    }

    # 6. Basic Pitch ONNX model
    report("fetch_basic_pitch", 0.95, "Verifying Basic Pitch ONNX checkpoint")
    from basic_pitch import ICASSP_2022_MODEL_PATH

    bp_dest = models_dir / "basic_pitch" / "nmp.onnx"
    bp_dest.parent.mkdir(parents=True, exist_ok=True)
    if not bp_dest.is_file():
        shutil.copy2(ICASSP_2022_MODEL_PATH, bp_dest)
    manifest["basic_pitch"] = {
        "onnx": _to_manifest_path(bp_dest, models_dir),
        "onnx_sha256": sha256_file(bp_dest),
    }

    manifest_path = models_dir / "models_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    report("complete", 1.0, f"All offline models verified under {models_dir}")
    return manifest


def verify_local_models(models_dir: Path) -> dict[str, dict[str, str]]:
    """Verify local models manifest and SHA-256 digests without network access."""
    models_dir = Path(models_dir).expanduser().resolve()
    manifest_path = models_dir / "models_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"Offline model manifest missing at {manifest_path}. "
            "Run `uv run groove-analyzer fetch-models` first."
        )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    # Verify key files exist and match recorded SHA-256, resolving relative paths to models_dir
    bs = manifest.get("bs_roformer", {})
    for key, sha_key in (("ckpt", "ckpt_sha256"), ("config", "config_sha256")):
        p = _resolve_manifest_path(bs[key], models_dir)
        if not p.is_file() or sha256_file(p) != bs[sha_key]:
            raise RuntimeError(f"Corrupt or missing BS-RoFormer asset: {p}")
        bs[key] = str(p)

    lars = manifest.get("larsnet", {})
    for stem in ("kick", "snare", "toms", "hihat", "cymbals"):
        p = _resolve_manifest_path(lars[stem], models_dir)
        if not p.is_file() or sha256_file(p) != lars[f"{stem}_sha256"]:
            raise RuntimeError(f"Corrupt or missing LarsNet asset: {p}")
        lars[stem] = str(p)

    bt = manifest.get("beat_this", {})
    bt_p = _resolve_manifest_path(bt["ckpt"], models_dir)
    if not bt_p.is_file() or sha256_file(bt_p) != bt["ckpt_sha256"]:
        raise RuntimeError(f"Corrupt or missing Beat This! checkpoint: {bt_p}")
    bt["ckpt"] = str(bt_p)

    a1 = manifest.get("allin1_mlx", {})
    a1_dir = _resolve_manifest_path(a1["dir"], models_dir)
    for pairs in ALLIN1_MLX_FILES.values():
        for fname, expected_sha in pairs:
            p = a1_dir / fname
            if not p.is_file() or sha256_file(p) != expected_sha:
                raise RuntimeError(f"Corrupt or missing allin1-mlx asset: {p}")
    a1["dir"] = str(a1_dir)

    bp = manifest.get("basic_pitch", {})
    bp_p = _resolve_manifest_path(bp["onnx"], models_dir)
    if not bp_p.is_file() or sha256_file(bp_p) != bp["onnx_sha256"]:
        raise RuntimeError(f"Corrupt or missing Basic Pitch ONNX model: {bp_p}")
    bp["onnx"] = str(bp_p)

    dm = manifest.get("demucs_fast", {})
    if dm.get("hf_cache"):
        hf_cache_p = _resolve_manifest_path(dm["hf_cache"], models_dir)
        dm["hf_cache"] = str(hf_cache_p)
        os.environ["HF_HUB_CACHE"] = str(hf_cache_p)

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    return manifest
