"""Offline model downloader and SHA-256 verification manager for groove-analyzer.

Bundles strictly license-clean open checkpoints (`MIT`, `Apache-2.0`, `MPL-2.0`):
  - `vocals_roformer` (`MIT`, `ai-toolkit/melbandroformer` `melbandroformer_vocals_kj.safetensors`)
  - `htdemucs_ft` (`MIT`, 4-stem BagOfModels instrumental separator) + `htdemucs_6s` (`MIT`, 6-stem / residual guitar+piano)
  - `drum_separator_6s.safetensors` (`MelBandRoformer`, `MPL-2.0`, clean-room trained on StemGMD `CC-BY 4.0`)
  - `drum_transcriber_10s.safetensors` (`RoPE Conformer`, `MPL-2.0`, clean-room trained on StemGMD + Magenta GMD `CC-BY 4.0`)
  - `Beat This!` `final0.ckpt` (`MIT`)
  - `allin1-mlx` Harmonix fold weights & `DBNDownBeatTrackingProcessor` (`MIT` repository)
  - `Basic Pitch` `nmp.onnx` (`Apache-2.0`) + `torchfcpe` `fcpe_c_v001.pt` (`MIT` monophonic F0 & voicing refinement)
  - `kkoutini/PaSST` OpenMIC-2018 instrument tagger (`Apache-2.0`, exported locally as `passt_openmic_20.safetensors`)
  - Google DeepMind Magenta RealTime 2 (`Apache-2.0` code / `CC-BY 4.0` weights):
    bundled `mrt2_small` + shared `musiccoca`/`spectrostream` assets in `models_dir`, plus user-overlay `mrt2_base` in `DEFAULT_ADDONS_DIR`
  - Optional user-supplied `lucidrains/BS-RoFormer` (`MIT` code) / clean-room `OtherRoformer5` checkpoints
"""

from __future__ import annotations

import json
import hashlib
import os
import shutil
import urllib.request
from pathlib import Path
from typing import Callable, Dict, Optional

DEFAULT_MODELS_DIR = Path.home() / "Library" / "Application Support" / "Paskovich" / "models"
DEFAULT_ADDONS_DIR = DEFAULT_MODELS_DIR / "addons"
SYSTEM_ADDONS_DIR = Path("/Library/Application Support/Paskovich/models/addons")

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

BEAT_THIS_FINAL0_URL = "https://cloud.cp.jku.at/public.php/dav/files/7ik4RrBKTS273gp/final0.ckpt"
BEAT_THIS_FINAL0_SHA256 = "8c328b45f59d8dd3dff219253ff6a8d6482be57d0133a29140e2febbf8eb8331"
VOCALS_ROFORMER_URL = (
    "https://huggingface.co/ai-toolkit/melbandroformer/resolve/main/melbandroformer_vocals_kj.safetensors"
)
VOCALS_ROFORMER_SHA256 = "0a2827b81c119e4f545afb86e7fbb84d3472067f7ebca27119f90ef5ad890125"
PASST_OPENMIC_URL = (
    "https://github.com/kkoutini/PaSST/releases/download/v0.0.5/openmic-passt-s-f128-10sec-p16-s10-ap.85.pt"
)
PASST_OPENMIC_PT_SHA256 = "dc229428753176e8be0373d25887116fc15b490af86f671cecf9ed76a0f287da"

MRT2_HF_BASE_URL = "https://huggingface.co/google/magenta-realtime-2/resolve/main"
MRT2_MUSICCOCA_FILES: tuple[tuple[str, str], ...] = (
    ("spm.model", "ff325a99b61ba5726cf6437cde6eefbb633dbaa363a684f7a97ed99b55202cca"),
    ("text_encoder.tflite", "e1222e3418cbe8cc2623939571bae8e9ab6f0d511404b0d83da69f4e6e11b272"),
    ("mapper.tflite", "2f9743cc8f121a588b69c7f4d79a2a4111ce81864cbde8830054cd5e97f3d717"),
    (
        "pretrained_vector_quantizer.tflite",
        "7a8a19e2119ad405818eae84a331a970f1a582b3389d4bfd27814f75b455a444",
    ),
)
MRT2_SPECTROSTREAM_FILES: tuple[tuple[str, str], ...] = (
    ("decoder.safetensors", "0ac6f100a24945fb434783fde6acd7902ceaa8bca492ca317edfc75dd51c42dd"),
    ("encoder.safetensors", "f20c197ddcbb9cd43e1a97f9bee0d07d211f79966cd3862d9830a32885090f72"),
    ("quantizer.safetensors", "0ba89dcb85344bb14f4f34b8f597c0d6adaa560002d4fd88879a2944c98a20f0"),
    (
        "spectrostream_encoder.mlxfn",
        "887c25b21aa1714d19907fc96963c6440d5911f11571054cd5acf7306c260905",
    ),
)
MRT2_SMALL_FILES: dict[str, tuple[str, str]] = {
    "mlxfn": (
        "mrt2_small.mlxfn",
        "1a70b0de30b3e6ad054fe6a61a7765408f01127628e6362c1abc328809a3c422",
    ),
    "state": (
        "mrt2_small_state.safetensors",
        "23f1e05a6beea306fe39970bd61193f2d3e5fbd8f08af93570bda4ca9ec33255",
    ),
}
MRT2_BASE_FILES: dict[str, tuple[str, str]] = {
    "mlxfn": (
        "mrt2_base.mlxfn",
        "ee2f19f2782182095fcd05c0fc1978f7f3e020b1cc0993e9d8e643e2f7de0bfb",
    ),
    "state": (
        "mrt2_base_state.safetensors",
        "88b302502aa5b467b74b0591adefd7769cb620211bf18606b7656a9ea57eef5f",
    ),
}
ProgressCallback = Optional[Callable[[str, float, str], None]]


def resolve_addons_dir(addons_dir: Optional[Path] = None) -> Path:
    """Resolve user-writable add-on overlay directory without modifying base `models_dir`."""
    if addons_dir is not None:
        return Path(addons_dir).expanduser().resolve()
    env_dir = os.environ.get("PASKOVICH_ADDONS_DIR", "").strip()
    if env_dir:
        return Path(env_dir).expanduser().resolve()
    return DEFAULT_ADDONS_DIR.expanduser().resolve()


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
    try:
        with urllib.request.urlopen(req, timeout=180) as resp, tmp.open("wb") as out:
            shutil.copyfileobj(resp, out)

        if expected_sha256 is not None:
            actual = sha256_file(tmp)
            if actual != expected_sha256:
                raise RuntimeError(
                    f"SHA-256 mismatch for {dest.name}: expected {expected_sha256}, got {actual}"
                )
        tmp.replace(dest)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise
    return dest


def _populate_torch_hub_demucs_cache(hf_cache: Path) -> None:
    """Point torch hub + demucs checkpoint lookup into `models_dir/hf_cache` for offline reuse."""
    torch_hub_dir = hf_cache / "torch_hub"
    torch_hub_dir.mkdir(parents=True, exist_ok=True)
    os.environ["HF_HUB_CACHE"] = str(hf_cache)
    os.environ["TORCH_HOME"] = str(torch_hub_dir)


def fetch_all_models(
    models_dir: Path = DEFAULT_MODELS_DIR,
    progress_cb: ProgressCallback = None,
) -> dict[str, dict[str, str]]:
    """Fetch permissive open checkpoints and verify local clean-room drum weights into `models_dir`."""
    models_dir = Path(models_dir).expanduser().resolve()
    models_dir.mkdir(parents=True, exist_ok=True)
    manifest: Dict[str, dict[str, str]] = {}

    def report(stage: str, p: float, msg: str) -> None:
        if progress_cb is not None:
            progress_cb(stage, p, msg)

    # 1. Demucs htdemucs_ft (MIT, default 4-stem BagOfModels) + htdemucs_6s (MIT, 6-stem / residual guitar+piano)
    report("fetch_demucs", 0.15, "Fetching MIT htdemucs_ft + htdemucs_6s checkpoints")
    hf_cache = models_dir / "hf_cache"
    _populate_torch_hub_demucs_cache(hf_cache)
    from demucs.pretrained import get_model as demucs_get_model

    demucs_get_model("htdemucs_ft")
    demucs_get_model("htdemucs_6s")
    demucs_weights = {
        p.relative_to(hf_cache).as_posix(): sha256_file(p)
        for p in sorted(hf_cache.rglob("*"))
        if p.is_file()
        and not p.name.endswith((".lock", ".refs"))
        and p.stat().st_size > 1024
        and (p.suffix in {".th", ".yaml", ".pt", ".pth", ".safetensors"} or "blobs" in p.parts)
    }
    demucs_weights_json = json.dumps(demucs_weights, sort_keys=True)
    manifest["demucs_ft"] = {
        "hf_cache": _to_manifest_path(hf_cache, models_dir),
        "model": "htdemucs_ft",
        "weights_sha256": demucs_weights_json,
    }
    manifest["demucs_fast"] = {
        "hf_cache": _to_manifest_path(hf_cache, models_dir),
        "model": "htdemucs_6s",
        "weights_sha256": demucs_weights_json,
    }

    # 2. Clean-room 6-stem drum separator (trained on StemGMD CC-BY 4.0)
    report("verify_drum_separator", 0.35, "Registering clean-room 6-stem drum separator checkpoint")
    drum_dir = models_dir / "drum_separator"
    drum_ckpt = drum_dir / "drum_separator_6s.safetensors"
    drum_cfg = drum_dir / "drum_separator_6s.json"
    if not drum_ckpt.is_file():
        src_override = os.environ.get("PASKOVICH_DRUM_CKPT")
        if src_override and Path(src_override).is_file():
            drum_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src_override, drum_ckpt)
            src_cfg = Path(src_override).with_suffix(".json")
            if src_cfg.is_file():
                shutil.copy2(src_cfg, drum_cfg)
    if not drum_ckpt.is_file():
        raise FileNotFoundError(
            f"Missing clean-room 6-stem drum separator checkpoint at {drum_ckpt}. "
            "Train it with `drum-trainer` on StemGMD (CC-BY 4.0) first."
        )
    drum_entry: dict[str, str] = {
        "ckpt": _to_manifest_path(drum_ckpt, models_dir),
        "ckpt_sha256": sha256_file(drum_ckpt),
    }
    if drum_cfg.is_file():
        drum_entry["config"] = _to_manifest_path(drum_cfg, models_dir)
        drum_entry["config_sha256"] = sha256_file(drum_cfg)
    manifest["drum_separator"] = drum_entry

    # 2b. Clean-room neural 10-role drum transcriber (DrumTranscriberNet, MPL-2.0)
    dt_dir = models_dir / "drum_transcriber"
    dt_ckpt = dt_dir / "drum_transcriber_10s.safetensors"
    dt_cfg = dt_dir / "drum_transcriber_10s.json"
    if not dt_ckpt.is_file():
        dt_override = os.environ.get("PASKOVICH_DRUM_TRANSCRIBER_CKPT")
        if dt_override and Path(dt_override).is_file():
            dt_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(dt_override, dt_ckpt)
            dt_src_cfg = Path(dt_override).with_suffix(".json")
            if dt_src_cfg.is_file():
                shutil.copy2(dt_src_cfg, dt_cfg)
    if not dt_ckpt.is_file():
        raise FileNotFoundError(
            f"Missing clean-room 10-role drum transcriber checkpoint at {dt_ckpt}. "
            "Train it with `drum-transcriber-trainer` on StemGMD + GMD (CC-BY 4.0) first."
        )
    dt_entry: dict[str, str] = {
        "ckpt": _to_manifest_path(dt_ckpt, models_dir),
        "ckpt_sha256": sha256_file(dt_ckpt),
    }
    if dt_cfg.is_file():
        dt_entry["config"] = _to_manifest_path(dt_cfg, models_dir)
        dt_entry["config_sha256"] = sha256_file(dt_cfg)
    manifest["drum_transcriber"] = dt_entry

    # 3. Beat This! (MIT, final0.ckpt)
    report("fetch_beat_this", 0.55, "Fetching Beat This! final0 checkpoint")
    bt_ckpt = _download_file(
        BEAT_THIS_FINAL0_URL,
        models_dir / "beat_this" / "final0.ckpt",
        expected_sha256=BEAT_THIS_FINAL0_SHA256,
    )
    manifest["beat_this"] = {
        "ckpt": _to_manifest_path(bt_ckpt, models_dir),
        "ckpt_sha256": sha256_file(bt_ckpt),
    }

    # 4. allin1-mlx (MIT repo, harmonix-fold0..7 weights)
    report("fetch_allin1_mlx", 0.75, "Fetching allin1-mlx Harmonix fold weights")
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

    # 5. Basic Pitch ONNX model (Apache-2.0)
    report("fetch_basic_pitch", 0.85, "Verifying Basic Pitch ONNX checkpoint")
    from basic_pitch import ICASSP_2022_MODEL_PATH

    bp_dest = models_dir / "basic_pitch" / "nmp.onnx"
    bp_dest.parent.mkdir(parents=True, exist_ok=True)
    if not bp_dest.is_file():
        shutil.copy2(ICASSP_2022_MODEL_PATH, bp_dest)
    manifest["basic_pitch"] = {
        "onnx": _to_manifest_path(bp_dest, models_dir),
        "onnx_sha256": sha256_file(bp_dest),
    }

    # 5b. MIT MelBandRoformer Vocal Separator (ai-toolkit/melbandroformer)
    report("fetch_vocals_roformer", 0.90, "Fetching MIT MelBandRoformer vocal weights")
    vr_dest = _download_file(
        VOCALS_ROFORMER_URL,
        models_dir / "vocals_roformer" / "melbandroformer_vocals_kj.safetensors",
        expected_sha256=VOCALS_ROFORMER_SHA256,
    )
    manifest["vocals_roformer"] = {
        "ckpt": _to_manifest_path(vr_dest, models_dir),
        "ckpt_sha256": sha256_file(vr_dest),
    }

    # 5c. MIT torchfcpe Pitch & Voicing checkpoint
    report("fetch_fcpe", 0.95, "Verifying MIT torchfcpe pitch checkpoint")
    import torchfcpe

    fcpe_src = Path(torchfcpe.__file__).parent / "assets" / "fcpe_c_v001.pt"
    if not fcpe_src.is_file():
        raise FileNotFoundError(f"Missing bundled torchfcpe asset: {fcpe_src}")
    fcpe_dest = models_dir / "fcpe" / "fcpe_c_v001.pt"
    fcpe_dest.parent.mkdir(parents=True, exist_ok=True)
    if not fcpe_dest.is_file() or sha256_file(fcpe_dest) != sha256_file(fcpe_src):
        shutil.copy2(fcpe_src, fcpe_dest)
    manifest["fcpe"] = {
        "pt": _to_manifest_path(fcpe_dest, models_dir),
        "pt_sha256": sha256_file(fcpe_dest),
    }

    # 5d. Apache-2.0 kkoutini/PaSST OpenMIC-2018 Instrument Tagger (.safetensors)
    report("fetch_instrument_tagger", 0.97, "Preparing Apache-2.0 PaSST OpenMIC-2018 instrument tagger")
    from groove_analyzer.instrument_tagger import convert_passt_checkpoint_to_safetensors

    tagger_dir = models_dir / "instrument_tagger"
    tagger_st = tagger_dir / "passt_openmic_20.safetensors"
    tagger_cfg = tagger_dir / "passt_openmic_20.json"
    if not (tagger_st.is_file() and tagger_cfg.is_file()):
        tagger_dir.mkdir(parents=True, exist_ok=True)
        pt_tmp = tagger_dir / "openmic-passt-s-f128-10sec-p16-s10-ap.85.pt"
        try:
            _download_file(
                PASST_OPENMIC_URL,
                pt_tmp,
                expected_sha256=PASST_OPENMIC_PT_SHA256,
            )
            convert_passt_checkpoint_to_safetensors(pt_tmp, tagger_st, tagger_cfg)
        finally:
            pt_tmp.unlink(missing_ok=True)
    manifest["instrument_tagger"] = {
        "safetensors": _to_manifest_path(tagger_st, models_dir),
        "safetensors_sha256": sha256_file(tagger_st),
        "config": _to_manifest_path(tagger_cfg, models_dir),
        "config_sha256": sha256_file(tagger_cfg),
    }

    # 5e. Bundled Google DeepMind Magenta RealTime 2 Small + MusicCoCa + SpectroStream (Apache-2.0 / CC-BY 4.0)
    report("fetch_mrt2_small", 0.98, "Downloading Magenta RealTime 2 (mrt2_small) + MusicCoCa")
    mc_dir = models_dir / "musiccoca"
    mc_hashes: dict[str, str] = {}
    for fname, expected_sha in MRT2_MUSICCOCA_FILES:
        dest = mc_dir / fname
        _download_file(
            f"{MRT2_HF_BASE_URL}/resources/musiccoca/{fname}",
            dest,
            expected_sha256=expected_sha,
        )
        mc_hashes[fname] = sha256_file(dest)
    manifest["musiccoca"] = {
        "dir": _to_manifest_path(mc_dir, models_dir),
        "files": mc_hashes,
    }

    ss_dir = models_dir / "spectrostream"
    ss_hashes: dict[str, str] = {}
    for fname, expected_sha in MRT2_SPECTROSTREAM_FILES:
        dest = ss_dir / fname
        _download_file(
            f"{MRT2_HF_BASE_URL}/resources/spectrostream/{fname}",
            dest,
            expected_sha256=expected_sha,
        )
        ss_hashes[fname] = sha256_file(dest)
    manifest["spectrostream"] = {
        "dir": _to_manifest_path(ss_dir, models_dir),
        "files": ss_hashes,
    }

    mrt2_dir = models_dir / "mrt2_small"
    mlxfn_name, mlxfn_sha = MRT2_SMALL_FILES["mlxfn"]
    state_name, state_sha = MRT2_SMALL_FILES["state"]
    small_mlxfn = _download_file(
        f"{MRT2_HF_BASE_URL}/models/mrt2_small/{mlxfn_name}",
        mrt2_dir / mlxfn_name,
        expected_sha256=mlxfn_sha,
    )
    small_state = _download_file(
        f"{MRT2_HF_BASE_URL}/models/mrt2_small/{state_name}",
        mrt2_dir / state_name,
        expected_sha256=state_sha,
    )
    manifest["mrt2_small"] = {
        "mlxfn": _to_manifest_path(small_mlxfn, models_dir),
        "mlxfn_sha256": sha256_file(small_mlxfn),
        "state": _to_manifest_path(small_state, models_dir),
        "state_sha256": sha256_file(small_state),
    }

    # 6. Optional clean-room OtherRoformer5 secondary instrument separator (`CC-BY 4.0` trained)
    os_dir = models_dir / "other_separator"
    os_ckpt = os_dir / "other_separator_5s.safetensors"
    os_cfg = os_dir / "other_separator_5s.json"
    if not (os_ckpt.is_file() and os_cfg.is_file()) and os_dir.is_dir():
        st_cands = sorted(os_dir.glob("*.safetensors"))
        js_cands = sorted(os_dir.glob("*.json"))
        if st_cands and js_cands:
            os_ckpt, os_cfg = st_cands[0], js_cands[0]
    if os_ckpt.is_file() and os_cfg.is_file():
        manifest["other_separator"] = {
            "ckpt": _to_manifest_path(os_ckpt, models_dir),
            "ckpt_sha256": sha256_file(os_ckpt),
            "config": _to_manifest_path(os_cfg, models_dir),
            "config_sha256": sha256_file(os_cfg),
        }

    # 7. Optional user-supplied lucidrains/BS-RoFormer weights if explicitly placed
    bs_dir = models_dir / "bs_roformer"
    if bs_dir.is_dir():
        ckpts = sorted(bs_dir.glob("*.safetensors")) + sorted(bs_dir.glob("*.ckpt"))
        cfgs = sorted(bs_dir.glob("*.yaml")) + sorted(bs_dir.glob("*.json"))
        if ckpts and cfgs:
            manifest["bs_roformer"] = {
                "ckpt": _to_manifest_path(ckpts[0], models_dir),
                "ckpt_sha256": sha256_file(ckpts[0]),
                "config": _to_manifest_path(cfgs[0], models_dir),
                "config_sha256": sha256_file(cfgs[0]),
            }

    manifest_path = models_dir / "models_manifest.json"
    tmp_manifest = manifest_path.with_suffix(".json.tmp")
    try:
        tmp_manifest.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
        tmp_manifest.replace(manifest_path)
    except Exception:
        tmp_manifest.unlink(missing_ok=True)
        raise
    report("complete", 1.0, f"All offline models verified under {models_dir}")
    return manifest


def verify_local_models(
    models_dir: Path,
    addons_dir: Optional[Path] = None,
) -> dict[str, dict[str, str]]:
    """Verify local models manifest and SHA-256 digests cleanly offline."""
    models_dir = Path(models_dir).expanduser().resolve()
    manifest_path = models_dir / "models_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"Offline model manifest missing at {manifest_path}. "
            "Run `uv run groove-analyzer fetch-models` first."
        )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    # Demucs htdemucs_ft + htdemucs_6s cache (MIT)
    for key_name in ("demucs_ft", "demucs_fast"):
        dm = manifest.get(key_name)
        if not isinstance(dm, dict) or not dm.get("hf_cache"):
            raise RuntimeError(f"Missing {key_name} cache path in models_manifest.json")
        hf_cache_p = _resolve_manifest_path(dm["hf_cache"], models_dir)
        if not hf_cache_p.is_dir():
            raise RuntimeError(f"Missing demucs cache directory for {key_name}: {hf_cache_p}")
        if dm.get("weights_sha256"):
            expected_weights = json.loads(dm["weights_sha256"])
            if not expected_weights:
                raise RuntimeError(f"Empty demucs checkpoint digest map for {key_name}")
            for rel_path, exp_sha in expected_weights.items():
                wp = hf_cache_p / rel_path
                if not wp.is_file() or sha256_file(wp) != exp_sha:
                    raise RuntimeError(f"Corrupt or missing demucs checkpoint for {key_name}: {wp}")
        elif not any(
            p.is_file() and p.stat().st_size > 1024 and not p.name.endswith((".lock", ".refs"))
            for p in hf_cache_p.rglob("*")
        ):
            raise RuntimeError(f"Missing demucs checkpoint files in {hf_cache_p} for {key_name}")
        dm["hf_cache"] = str(hf_cache_p)
        _populate_torch_hub_demucs_cache(hf_cache_p)

    # Clean-room 6-stem drum separator (.safetensors)
    ds = manifest.get("drum_separator", {})
    if not ds or "ckpt" not in ds:
        raise RuntimeError("Missing clean-room drum_separator entry in models_manifest.json")
    ds_ckpt = _resolve_manifest_path(ds["ckpt"], models_dir)
    if not ds_ckpt.is_file() or sha256_file(ds_ckpt) != ds["ckpt_sha256"]:
        raise RuntimeError(f"Corrupt or missing drum separator checkpoint: {ds_ckpt}")
    ds["ckpt"] = str(ds_ckpt)
    if ds.get("config"):
        ds_cfg = _resolve_manifest_path(ds["config"], models_dir)
        if not ds_cfg.is_file() or sha256_file(ds_cfg) != ds["config_sha256"]:
            raise RuntimeError(f"Corrupt or missing drum separator config: {ds_cfg}")
        ds["config"] = str(ds_cfg)

    # Clean-room neural 10-role drum transcriber (.safetensors)
    dt = manifest.get("drum_transcriber", {})
    if not isinstance(dt, dict) or "ckpt" not in dt:
        raise RuntimeError("Missing clean-room drum_transcriber entry in models_manifest.json")
    dt_ckpt = _resolve_manifest_path(dt["ckpt"], models_dir)
    if not dt_ckpt.is_file() or sha256_file(dt_ckpt) != dt["ckpt_sha256"]:
        raise RuntimeError(f"Corrupt or missing drum transcriber checkpoint: {dt_ckpt}")
    dt["ckpt"] = str(dt_ckpt)
    if dt.get("config"):
        dt_cfg = _resolve_manifest_path(dt["config"], models_dir)
        if not dt_cfg.is_file() or sha256_file(dt_cfg) != dt["config_sha256"]:
            raise RuntimeError(f"Corrupt or missing drum transcriber config: {dt_cfg}")
        dt["config"] = str(dt_cfg)

    # Beat This!
    bt = manifest.get("beat_this")
    if not isinstance(bt, dict) or not bt.get("ckpt") or not bt.get("ckpt_sha256"):
        raise RuntimeError("Missing beat_this entry in models_manifest.json")
    bt_p = _resolve_manifest_path(bt["ckpt"], models_dir)
    if not bt_p.is_file() or sha256_file(bt_p) != bt["ckpt_sha256"]:
        raise RuntimeError(f"Corrupt or missing Beat This! checkpoint: {bt_p}")
    bt["ckpt"] = str(bt_p)

    # allin1-mlx
    a1 = manifest.get("allin1_mlx")
    if not isinstance(a1, dict) or not a1.get("dir"):
        raise RuntimeError("Missing allin1_mlx entry in models_manifest.json")
    a1_dir = _resolve_manifest_path(a1["dir"], models_dir)
    for pairs in ALLIN1_MLX_FILES.values():
        for fname, expected_sha in pairs:
            p = a1_dir / fname
            if not p.is_file() or sha256_file(p) != expected_sha:
                raise RuntimeError(f"Corrupt or missing allin1-mlx asset: {p}")
    a1["dir"] = str(a1_dir)

    # Basic Pitch ONNX
    bp = manifest.get("basic_pitch")
    if not isinstance(bp, dict) or not bp.get("onnx") or not bp.get("onnx_sha256"):
        raise RuntimeError("Missing basic_pitch entry in models_manifest.json")
    bp_p = _resolve_manifest_path(bp["onnx"], models_dir)
    if not bp_p.is_file() or sha256_file(bp_p) != bp["onnx_sha256"]:
        raise RuntimeError(f"Corrupt or missing Basic Pitch ONNX model: {bp_p}")
    bp["onnx"] = str(bp_p)

    # Required MIT MelBandRoformer vocal separator (fail hard cleanly if missing/corrupt)
    vr = manifest.get("vocals_roformer", {})
    if not isinstance(vr, dict) or "ckpt" not in vr:
        raise RuntimeError(
            "Missing required vocals_roformer entry in models_manifest.json. "
            "Run `uv run groove-analyzer fetch-models` first."
        )
    vr_p = _resolve_manifest_path(vr["ckpt"], models_dir)
    if not vr_p.is_file() or sha256_file(vr_p) != vr["ckpt_sha256"]:
        raise RuntimeError(f"Corrupt or missing MelBandRoformer vocal checkpoint: {vr_p}")
    vr["ckpt"] = str(vr_p)

    # Required MIT torchfcpe checkpoint (fail hard cleanly if missing/corrupt)
    fc = manifest.get("fcpe", {})
    if not isinstance(fc, dict) or "pt" not in fc:
        raise RuntimeError(
            "Missing required fcpe entry in models_manifest.json. "
            "Run `uv run groove-analyzer fetch-models` first."
        )
    fc_p = _resolve_manifest_path(fc["pt"], models_dir)
    if not fc_p.is_file() or sha256_file(fc_p) != fc["pt_sha256"]:
        raise RuntimeError(f"Corrupt or missing torchfcpe checkpoint: {fc_p}")
    fc["pt"] = str(fc_p)

    # Apache-2.0 PaSST OpenMIC-2018 instrument tagger (strictly verify SHA-256 when configured)
    it = manifest.get("instrument_tagger")
    if it is not None:
        if (
            not isinstance(it, dict)
            or not it.get("safetensors")
            or not it.get("safetensors_sha256")
            or not it.get("config")
            or not it.get("config_sha256")
        ):
            raise RuntimeError("Invalid instrument_tagger entry in models_manifest.json")
        it_st = _resolve_manifest_path(it["safetensors"], models_dir)
        it_cfg = _resolve_manifest_path(it["config"], models_dir)
        if not it_st.is_file() or sha256_file(it_st) != it["safetensors_sha256"]:
            raise RuntimeError(f"Corrupt or missing PaSST instrument_tagger safetensors: {it_st}")
        if not it_cfg.is_file() or sha256_file(it_cfg) != it["config_sha256"]:
            raise RuntimeError(f"Corrupt or missing PaSST instrument_tagger config: {it_cfg}")
        it["safetensors"] = str(it_st)
        it["config"] = str(it_cfg)

    # Optional OtherRoformer5 secondary separator (strictly verify SHA-256 when configured)
    o_sep = manifest.get("other_separator")
    if o_sep is not None:
        ckpt_key = "ckpt" if isinstance(o_sep, dict) and "ckpt" in o_sep else "safetensors"
        sha_key = f"{ckpt_key}_sha256"
        if (
            not isinstance(o_sep, dict)
            or not o_sep.get(ckpt_key)
            or not o_sep.get(sha_key)
            or not o_sep.get("config")
            or not o_sep.get("config_sha256")
        ):
            raise RuntimeError("Invalid other_separator entry in models_manifest.json")
        os_ckpt_p = _resolve_manifest_path(o_sep[ckpt_key], models_dir)
        os_cfg_p = _resolve_manifest_path(o_sep["config"], models_dir)
        if not os_ckpt_p.is_file() or sha256_file(os_ckpt_p) != o_sep[sha_key]:
            raise RuntimeError(f"Corrupt or missing OtherRoformer5 checkpoint: {os_ckpt_p}")
        if not os_cfg_p.is_file() or sha256_file(os_cfg_p) != o_sep["config_sha256"]:
            raise RuntimeError(f"Corrupt or missing OtherRoformer5 config: {os_cfg_p}")
        o_sep["ckpt"] = str(os_ckpt_p)
        o_sep["config"] = str(os_cfg_p)

    # Optional BYO lucidrains BS-RoFormer checkpoint
    bs = manifest.get("bs_roformer")
    if isinstance(bs, dict) and bs.get("ckpt") and bs.get("config"):
        ckpt_p = _resolve_manifest_path(bs["ckpt"], models_dir)
        cfg_p = _resolve_manifest_path(bs["config"], models_dir)
        if not ckpt_p.is_file() or sha256_file(ckpt_p) != bs["ckpt_sha256"]:
            raise RuntimeError(f"Corrupt or missing optional BS-RoFormer checkpoint: {ckpt_p}")
        if not cfg_p.is_file() or sha256_file(cfg_p) != bs["config_sha256"]:
            raise RuntimeError(f"Corrupt or missing optional BS-RoFormer config: {cfg_p}")
        bs["ckpt"] = str(ckpt_p)
        bs["config"] = str(cfg_p)

    # Optional user-overlay Magenta RealTime 2 (mrt2_base) & MusicCoCa/SpectroStream base checks
    mc = manifest.get("musiccoca")
    if mc is not None:
        if not isinstance(mc, dict) or not mc.get("dir") or not isinstance(mc.get("files"), dict):
            raise RuntimeError("Invalid musiccoca entry in models_manifest.json")
        mc_dir = _resolve_manifest_path(mc["dir"], models_dir)
        for fname, expected_sha in mc["files"].items():
            fp = mc_dir / fname
            if not fp.is_file() or sha256_file(fp) != expected_sha:
                raise RuntimeError(f"Corrupt or missing MusicCoCa asset: {fp}")
        mc["dir"] = str(mc_dir)

    ss = manifest.get("spectrostream")
    if ss is not None:
        if not isinstance(ss, dict) or not ss.get("dir") or not isinstance(ss.get("files"), dict):
            raise RuntimeError("Invalid spectrostream entry in models_manifest.json")
        ss_dir = _resolve_manifest_path(ss["dir"], models_dir)
        for fname, expected_sha in ss["files"].items():
            fp = ss_dir / fname
            if not fp.is_file() or sha256_file(fp) != expected_sha:
                raise RuntimeError(f"Corrupt or missing SpectroStream asset: {fp}")
        ss["dir"] = str(ss_dir)

    m2s = manifest.get("mrt2_small")
    if m2s is not None:
        if (
            not isinstance(m2s, dict)
            or not m2s.get("mlxfn")
            or not m2s.get("mlxfn_sha256")
            or not m2s.get("state")
            or not m2s.get("state_sha256")
        ):
            raise RuntimeError("Invalid mrt2_small entry in models_manifest.json")
        m2s_mlxfn = _resolve_manifest_path(m2s["mlxfn"], models_dir)
        m2s_state = _resolve_manifest_path(m2s["state"], models_dir)
        if not m2s_mlxfn.is_file() or sha256_file(m2s_mlxfn) != m2s["mlxfn_sha256"]:
            raise RuntimeError(f"Corrupt or missing mrt2_small mlxfn: {m2s_mlxfn}")
        if not m2s_state.is_file() or sha256_file(m2s_state) != m2s["state_sha256"]:
            raise RuntimeError(f"Corrupt or missing mrt2_small state safetensors: {m2s_state}")
        m2s["mlxfn"] = str(m2s_mlxfn)
        m2s["state"] = str(m2s_state)

    # Merge read-only-safe user-overlay `mrt2_base_manifest.json` from writable addons dir
    for candidate_addons in (resolve_addons_dir(addons_dir), SYSTEM_ADDONS_DIR):
        overlay_path = candidate_addons / "mrt2_base_manifest.json"
        if not overlay_path.is_file():
            continue
        overlay_data = json.loads(overlay_path.read_text(encoding="utf-8"))
        m2b = overlay_data.get("mrt2_base", overlay_data)
        if (
            not isinstance(m2b, dict)
            or not m2b.get("mlxfn")
            or not m2b.get("mlxfn_sha256")
            or not m2b.get("state")
            or not m2b.get("state_sha256")
        ):
            raise RuntimeError(f"Invalid mrt2_base_manifest.json at {overlay_path}")
        m2b_mlxfn = _resolve_manifest_path(m2b["mlxfn"], candidate_addons)
        m2b_state = _resolve_manifest_path(m2b["state"], candidate_addons)
        if not m2b_mlxfn.is_file() or sha256_file(m2b_mlxfn) != m2b["mlxfn_sha256"]:
            raise RuntimeError(f"Corrupt or missing mrt2_base mlxfn: {m2b_mlxfn}")
        if not m2b_state.is_file() or sha256_file(m2b_state) != m2b["state_sha256"]:
            raise RuntimeError(f"Corrupt or missing mrt2_base state safetensors: {m2b_state}")
        manifest["mrt2_base"] = {
            "mlxfn": str(m2b_mlxfn),
            "mlxfn_sha256": m2b["mlxfn_sha256"],
            "state": str(m2b_state),
            "state_sha256": m2b["state_sha256"],
        }
        break

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    return manifest


def fetch_mrt2_base(
    addons_dir: Optional[Path] = None,
    progress_cb: ProgressCallback = None,
) -> dict[str, dict[str, str]]:
    """Download & SHA-256 verify user-overlay `mrt2_base` into writable `addons_dir`.

    Never writes to `/Library/...` or shadows base `models_manifest.json`.
    """
    resolved_addons = resolve_addons_dir(addons_dir)
    resolved_addons.mkdir(parents=True, exist_ok=True)

    def report(stage: str, pct: float, msg: str) -> None:
        if progress_cb is not None:
            progress_cb(stage, pct, msg)

    os.environ.pop("HF_HUB_OFFLINE", None)
    os.environ.pop("TRANSFORMERS_OFFLINE", None)

    report("prepare", 0.05, "Summoning MRT2 Base Neural Orchestra weights...")
    target_dir = resolved_addons / "mrt2_base"
    mlxfn_name, mlxfn_sha = MRT2_BASE_FILES["mlxfn"]
    state_name, state_sha = MRT2_BASE_FILES["state"]

    report("download_state", 0.15, f"Downloading {state_name} (16.9 MB)...")
    state_dest = _download_file(
        f"{MRT2_HF_BASE_URL}/models/mrt2_base/{state_name}",
        target_dir / state_name,
        expected_sha256=state_sha,
    )

    report("download_mlxfn", 0.35, f"Downloading {mlxfn_name} (2.77 GB)...")
    mlxfn_dest = _download_file(
        f"{MRT2_HF_BASE_URL}/models/mrt2_base/{mlxfn_name}",
        target_dir / mlxfn_name,
        expected_sha256=mlxfn_sha,
    )

    report("verify", 0.92, "Verifying SHA-256 digests and sealing overlay manifest...")
    overlay_payload = {
        "mrt2_base": {
            "mlxfn": _to_manifest_path(mlxfn_dest, resolved_addons),
            "mlxfn_sha256": sha256_file(mlxfn_dest),
            "state": _to_manifest_path(state_dest, resolved_addons),
            "state_sha256": sha256_file(state_dest),
        }
    }
    manifest_path = resolved_addons / "mrt2_base_manifest.json"
    tmp_manifest = manifest_path.with_suffix(".json.tmp")
    try:
        tmp_manifest.write_text(
            json.dumps(overlay_payload, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        tmp_manifest.replace(manifest_path)
    except Exception:
        tmp_manifest.unlink(missing_ok=True)
        raise

    report("complete", 1.0, "Neural Orchestra (MRT2 Base) summoned successfully.")
    return overlay_payload


def mrt2_status(
    models_dir: Path = DEFAULT_MODELS_DIR,
    addons_dir: Optional[Path] = None,
) -> dict[str, object]:
    """Fast filesystem check for active bundled (`mrt2_small`) and overlay (`mrt2_base`) tiers."""
    resolved_models = Path(models_dir).expanduser().resolve()
    has_small = False
    base_manifest = resolved_models / "models_manifest.json"
    if base_manifest.is_file():
        try:
            raw = json.loads(base_manifest.read_text(encoding="utf-8"))
            m2s = raw.get("mrt2_small")
            if isinstance(m2s, dict) and m2s.get("mlxfn") and m2s.get("state"):
                p1 = _resolve_manifest_path(m2s["mlxfn"], resolved_models)
                p2 = _resolve_manifest_path(m2s["state"], resolved_models)
                has_small = p1.is_file() and p2.is_file()
        except Exception:
            has_small = False

    has_base = False
    for cand_addons in (resolve_addons_dir(addons_dir), SYSTEM_ADDONS_DIR):
        ov = cand_addons / "mrt2_base_manifest.json"
        if not ov.is_file():
            continue
        try:
            raw_ov = json.loads(ov.read_text(encoding="utf-8"))
            m2b = raw_ov.get("mrt2_base", raw_ov)
            if isinstance(m2b, dict) and m2b.get("mlxfn") and m2b.get("state"):
                p1 = _resolve_manifest_path(m2b["mlxfn"], cand_addons)
                p2 = _resolve_manifest_path(m2b["state"], cand_addons)
                if p1.is_file() and p2.is_file():
                    has_base = True
                    break
        except Exception:
            continue

    active_tier = "mrt2_base" if has_base else ("mrt2_small" if has_small else None)
    return {
        "has_small": has_small,
        "has_base": has_base,
        "active_tier": active_tier,
    }
