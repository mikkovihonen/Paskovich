#!/usr/bin/env bash
set -euo pipefail

# Build, audit, sign, and package Paskovich (CLAP, VST3, AUv2, Standalone +
# self-contained arm64 Python ML runtime + LGPL FFmpeg + offline clean-room models)
# into a zero-dependency macOS installer at target/dist/Paskovich-<version>-arm64.pkg.

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
VERSION="$(python3 -c 'import tomllib; print(tomllib.load(open("Cargo.toml","rb"))["workspace"]["package"]["version"])' 2>/dev/null || echo "0.1.0")"

VERIFY_AFTER_BUILD=0
SKIP_FFMPEG_BUILD=0
NO_NOTARIZE=1
INSTALL_SCOPE="ask"
MODELS_SRC="${HOME}/Library/Application Support/Paskovich/models"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --verify) VERIFY_AFTER_BUILD=1; shift ;;
        --skip-ffmpeg-build) SKIP_FFMPEG_BUILD=1; shift ;;
        --notarize) NO_NOTARIZE=0; shift ;;
        --no-notarize) NO_NOTARIZE=1; shift ;;
        --ask) INSTALL_SCOPE="ask"; shift ;;
        --user) INSTALL_SCOPE="user"; shift ;;
        --system) INSTALL_SCOPE="system"; shift ;;
        --scope)
            INSTALL_SCOPE="${2:-}"
            if [[ "${INSTALL_SCOPE}" != "ask" && "${INSTALL_SCOPE}" != "user" && "${INSTALL_SCOPE}" != "system" ]]; then
                echo "Invalid --scope '${INSTALL_SCOPE}' (expected ask, user, or system)" >&2
                exit 2
            fi
            shift 2
            ;;
        --models-dir) MODELS_SRC="$2"; shift 2 ;;
        -h|--help)
            cat << 'EOF'
Usage: scripts/package_macos.sh [options]
  --ask                 Allow end user to choose "Install for me only" or system-wide (default)
  --user                Lock installer to user home only (~ / no admin prompt)
  --system              Lock installer to system-wide (/Library & /Applications, admin required)
  --scope <ask|user|system>  Explicit install domain scope (default: ask)
  --verify              Run stripped-PATH clean-environment analysis + .pkg inspection
  --skip-ffmpeg-build   Reuse target/dist/ffmpeg-stage/bin/ffmpeg if already built
  --models-dir <dir>    Override verified offline models source directory
  --notarize            Submit signed .pkg via xcrun notarytool (requires creds)
  --no-notarize         Skip Apple notarization (default)
EOF
            exit 0
            ;;
        *)
            echo "Unknown option: $1" >&2
            exit 2
            ;;
    esac
done

DIST_DIR="${ROOT_DIR}/target/dist"
STAGE_DIR="${DIST_DIR}/staging"
RUNTIME_ROOT="${STAGE_DIR}/runtime_root"
RUNTIME_STAGE="${RUNTIME_ROOT}/Library/Application Support/Paskovich/runtime"
MODELS_ROOT="${STAGE_DIR}/models_root"
MODELS_STAGE="${MODELS_ROOT}/Library/Application Support/Paskovich/models"
PKG_COMPONENTS="${STAGE_DIR}/components"
PKG_RESOURCES="${STAGE_DIR}/resources"
PKG_SUFFIX=""
if [[ "${INSTALL_SCOPE}" != "ask" ]]; then
    PKG_SUFFIX="-${INSTALL_SCOPE}"
fi
OUT_PKG="${DIST_DIR}/Paskovich-${VERSION}-arm64${PKG_SUFFIX}.pkg"

rm -rf "${STAGE_DIR}" "${OUT_PKG}"
mkdir -p "${RUNTIME_STAGE}" "${MODELS_STAGE}" "${PKG_COMPONENTS}" "${PKG_RESOURCES}" "${STAGE_DIR}/wheels"

# Preflight locally trained clean-room checkpoints that `fetch-models` cannot download remotely.
if [[ ! -f "${MODELS_SRC}/drum_separator/drum_separator_6s.safetensors" && -z "${PASKOVICH_DRUM_CKPT:-}" ]]; then
    echo "ERROR: Missing clean-room drum_separator checkpoint under ${MODELS_SRC}/drum_separator/." >&2
    echo "Fetch StemGMD and train first:" >&2
    echo "  uv run --directory python/drum_trainer fetch-stemgmd --mode all" >&2
    echo "  uv run --directory python/drum_trainer drum-trainer" >&2
    exit 1
fi
if [[ ! -f "${MODELS_SRC}/drum_transcriber/drum_transcriber_10s.safetensors" && -z "${PASKOVICH_DRUM_TRANSCRIBER_CKPT:-}" ]]; then
    echo "ERROR: Missing clean-room drum_transcriber checkpoint under ${MODELS_SRC}/drum_transcriber/." >&2
    echo "Train drum transcriber first:" >&2
    echo "  uv run --directory python/drum_trainer drum-transcriber-trainer" >&2
    exit 1
fi
if [[ ! -f "${MODELS_SRC}/other_separator/other_separator_5s.safetensors" || ! -f "${MODELS_SRC}/other_separator/other_separator_5s.json" ]]; then
    echo "ERROR: Missing clean-room other_separator checkpoint under ${MODELS_SRC}/other_separator/." >&2
    echo "Fetch corpora and train OtherRoformer5 first:" >&2
    echo "  uv run --directory python/other_trainer fetch-other-corpora" >&2
    echo "  uv run --directory python/other_trainer other-trainer" >&2
    exit 1
fi

echo "== [1/7] Building Pinned-Source LGPL arm64 FFmpeg =="
FFMPEG_BIN="${DIST_DIR}/ffmpeg-stage/bin/ffmpeg"
if [[ "${SKIP_FFMPEG_BUILD}" -eq 0 || ! -x "${FFMPEG_BIN}" ]]; then
    "${ROOT_DIR}/scripts/build_ffmpeg_macos.sh" "${FFMPEG_BIN}"
fi

echo "== [2/7] Building & Staging Release Plugin Bundles (CLAP, VST3, AUv2, Standalone) =="
cd "${ROOT_DIR}"
cargo truce package --formats clap,vst3,au2,standalone --host-only --no-notarize --ask

TRUCE_COMP_DIR="${ROOT_DIR}/target/package/macos/plugin/paskovich/components"
TRUCE_PLUGIN_DIR="${ROOT_DIR}/target/package/macos/plugin/paskovich"
for pkg in Paskovich-CLAP.pkg Paskovich-VST3.pkg Paskovich-AU2.pkg Paskovich-Standalone.pkg; do
    if [[ ! -f "${TRUCE_COMP_DIR}/${pkg}" ]]; then
        echo "ERROR: Missing expected component package ${TRUCE_COMP_DIR}/${pkg}" >&2
        exit 1
    fi
    cp "${TRUCE_COMP_DIR}/${pkg}" "${PKG_COMPONENTS}/${pkg}"
done

echo "== [3/7] Staging Self-Contained Relocatable Python 3.14 ML Runtime =="
VENV_PY="${ROOT_DIR}/python/analyzer/.venv/bin/python"
if [[ ! -e "${VENV_PY}" ]]; then
    echo "ERROR: Missing python/analyzer/.venv; run uv sync --directory python/analyzer first." >&2
    exit 1
fi
PY_REAL="$(python3 -c 'import os,sys; print(os.path.realpath(sys.argv[1]))' "${VENV_PY}")"
PY_HOME="$(cd "$(dirname "${PY_REAL}")/.." && pwd)"
rm -rf "${RUNTIME_STAGE}"
cp -a "${PY_HOME}" "${RUNTIME_STAGE}"
chmod -R u+w "${RUNTIME_STAGE}"

# Trim non-runtime CPython headers, docs, tests, and Tcl/Tk GUIs
rm -rf \
    "${RUNTIME_STAGE}/include" \
    "${RUNTIME_STAGE}/share" \
    "${RUNTIME_STAGE}/lib/pkgconfig" \
    "${RUNTIME_STAGE}/lib/python3.14/test" \
    "${RUNTIME_STAGE}/lib/python3.14/idlelib" \
    "${RUNTIME_STAGE}/lib/python3.14/tkinter" \
    "${RUNTIME_STAGE}/lib/tcl"* \
    "${RUNTIME_STAGE}/lib/tk"* \
    "${RUNTIME_STAGE}/lib/itcl"* \
    "${RUNTIME_STAGE}/lib/thread"* \
    "${RUNTIME_STAGE}/lib/libtcl"* \
    "${RUNTIME_STAGE}/lib/libtk"* \
    "${RUNTIME_STAGE}/bin/idle"* \
    "${RUNTIME_STAGE}/bin/pip"* \
    "${RUNTIME_STAGE}/bin/python3.14-config" \
    "${RUNTIME_STAGE}/bin/python3-config"

VENV_SITE="${ROOT_DIR}/python/analyzer/.venv/lib/python3.14/site-packages"
STAGE_SITE="${RUNTIME_STAGE}/lib/python3.14/site-packages"
rm -rf "${STAGE_SITE}"
cp -a "${VENV_SITE}" "${STAGE_SITE}"
chmod -R u+w "${STAGE_SITE}"

uv export --directory "${ROOT_DIR}/python/analyzer" \
    --frozen --no-dev --no-emit-project --no-hashes \
    -o "${STAGE_DIR}/runtime-requirements.txt"
uv export --directory "${ROOT_DIR}/python/analyzer" \
    --frozen --only-group dev --no-hashes \
    -o "${STAGE_DIR}/dev-requirements.txt"

uv build --wheel --offline --directory "${ROOT_DIR}/python/analyzer" --out-dir "${STAGE_DIR}/wheels"
WHEEL_PATH="$(ls "${STAGE_DIR}/wheels"/groove_analyzer-*.whl | head -n 1)"

"${VENV_PY}" - << PY_STAGE_SITE
import importlib.metadata as m
import pathlib
import re
import shutil
import zipfile

stage_dir = pathlib.Path("${STAGE_DIR}")
stage_site = pathlib.Path("${STAGE_SITE}")
wheel_path = pathlib.Path("${WHEEL_PATH}")

def parse_names(req_path: pathlib.Path) -> set[str]:
    names = set()
    for line in req_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        pkg = re.split(r"[=<>!;~\\s\\[]", line, maxsplit=1)[0].strip().lower().replace("_", "-")
        if pkg:
            names.add(pkg)
    return names

runtime_names = parse_names(stage_dir / "runtime-requirements.txt")
dev_only_names = parse_names(stage_dir / "dev-requirements.txt") - runtime_names
remove_names = dev_only_names | {"groove-analyzer"}

# Remove editable .pth and dev/editable distributions via their RECORD manifests
for pth in stage_site.glob("_editable_impl_groove_analyzer*"):
    pth.unlink(missing_ok=True)

for dist in list(m.distributions(path=[str(stage_site)])):
    dist_name = (dist.metadata["Name"] or "").lower().replace("_", "-")
    if dist_name in remove_names:
        for file_entry in (dist.files or []):
            target = stage_site / pathlib.Path(str(file_entry))
            if target.exists() and not str(file_entry).startswith(".."):
                if target.is_dir():
                    shutil.rmtree(target, ignore_errors=True)
                else:
                    target.unlink(missing_ok=True)
        dist_info = pathlib.Path(str(dist._path))
        if dist_info.exists():
            shutil.rmtree(dist_info, ignore_errors=True)

# Clean leftover empty pytest/editable directories if any
for stray in ("_pytest", "pytest"):
    p = stage_site / stray
    if p.exists():
        shutil.rmtree(p, ignore_errors=True)

# Extract non-editable groove_analyzer wheel into staged site-packages
with zipfile.ZipFile(wheel_path) as zf:
    zf.extractall(stage_site)
print(f"Staged wheel {wheel_path.name} cleanly into {stage_site} (removed dev-only: {sorted(dev_only_names)})")
PY_STAGE_SITE

# Relativize dylib install names so otool -L has zero build-host paths
for dylib in "${RUNTIME_STAGE}/lib/"*.dylib; do
    if [[ -f "${dylib}" && ! -L "${dylib}" ]]; then
        cur_id="$(otool -D "${dylib}" | tail -n +2 | head -n 1 || true)"
        if [[ "${cur_id}" == /Users/* || "${cur_id}" == /opt/homebrew/* || "${cur_id}" == /usr/local/* ]]; then
            install_name_tool -id "@rpath/$(basename "${dylib}")" "${dylib}"
        fi
    fi
done

cp "${FFMPEG_BIN}" "${RUNTIME_STAGE}/bin/ffmpeg"
chmod 0755 "${RUNTIME_STAGE}/bin/ffmpeg"
cp "${ROOT_DIR}/LICENSE" "${RUNTIME_ROOT}/Library/Application Support/Paskovich/LICENSE"
cp "${ROOT_DIR}/THIRD_PARTY_LICENSES.md" "${RUNTIME_ROOT}/Library/Application Support/Paskovich/THIRD_PARTY_LICENSES.md"
rm -f "${DIST_DIR}"/groove-plugin-*-macos*.pkg

echo "== [4/7] Fetching, Staging & Verifying Clean-Room Offline Models =="
env -u HF_HUB_OFFLINE -u TRANSFORMERS_OFFLINE \
    uv run --directory "${ROOT_DIR}/python/analyzer" \
    groove-analyzer fetch-models --models-dir "${MODELS_SRC}"
if [[ ! -f "${MODELS_SRC}/models_manifest.json" ]]; then
    echo "ERROR: Missing verified models_manifest.json at ${MODELS_SRC}." >&2
    echo "Run: uv run --directory python/analyzer groove-analyzer fetch-models --models-dir \"${MODELS_SRC}\"" >&2
    exit 1
fi
for entry in models_manifest.json drum_separator drum_transcriber vocals_roformer fcpe hf_cache beat_this allin1_mlx basic_pitch instrument_tagger other_separator musiccoca spectrostream mrt2_small; do
    if [[ ! -e "${MODELS_SRC}/${entry}" ]]; then
        echo "ERROR: Missing required bundled model asset: ${MODELS_SRC}/${entry}" >&2
        echo "Ensure all offline checkpoints are fetched/trained before packaging:" >&2
        echo "  uv run --directory python/drum_trainer fetch-stemgmd --mode all" >&2
        echo "  uv run --directory python/other_trainer fetch-other-corpora" >&2
        echo "  uv run --directory python/other_trainer other-trainer" >&2
        echo "  uv run --directory python/analyzer groove-analyzer fetch-models --models-dir \"${MODELS_SRC}\"" >&2
        exit 1
    fi
    cp -a "${MODELS_SRC}/${entry}" "${MODELS_STAGE}/${entry}"
done

env -i PATH=/usr/bin:/bin HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONNOUSERSITE=1 \
    "${RUNTIME_STAGE}/bin/python3.14" - << PYCHECK
import json
from pathlib import Path
from groove_analyzer.model_manager import verify_local_models

models_dir = Path("${MODELS_STAGE}")
raw = json.loads((models_dir / "models_manifest.json").read_text(encoding="utf-8"))
for forbidden in ("larsnet", "pesto"):
    assert forbidden not in raw, f"Forbidden non-MPL model key in manifest: {forbidden}"
for required_key in (
    "drum_separator",
    "drum_transcriber",
    "vocals_roformer",
    "fcpe",
    "beat_this",
    "allin1_mlx",
    "basic_pitch",
    "instrument_tagger",
    "other_separator",
    "mrt2_small",
    "musiccoca",
    "spectrostream",
):
    assert required_key in raw, (
        f"Missing required bundled model '{required_key}' in models_manifest.json. "
        "Fetch/train all models before packaging."
    )
verify_local_models(models_dir)
print("Verified offline clean-room models manifest under", models_dir)
PYCHECK

echo "== [5/7] Zero-Homebrew Mach-O & MPL-2.0 License Audit Gates =="
"${VENV_PY}" - << PY_AUDIT
import importlib.metadata as m
import json
import pathlib
import re
import subprocess
import sys

root = pathlib.Path("${ROOT_DIR}")
runtime_stage = pathlib.Path("${RUNTIME_STAGE}")
plugin_stage = pathlib.Path("${TRUCE_PLUGIN_DIR}")

# 1. Audit Mach-O dynamic library references across bundles + staged runtime
macho_paths = []
for base in (runtime_stage, plugin_stage):
    for p in base.rglob("*"):
        if not p.is_file() or p.is_symlink():
            continue
        if p.suffix in (".dylib", ".so") or p.name in ("python3.14", "ffmpeg", "Paskovich", "groove-plugin-standalone"):
            macho_paths.append(p)

bad_links = []
for p in macho_paths:
    in_runtime = runtime_stage in p.parents
    id_out = subprocess.check_output(["otool", "-D", str(p)], text=True)
    self_ids = {
        line.strip()
        for line in id_out.splitlines()
        if line.strip() and not line.endswith(":")
    }
    out = subprocess.check_output(["otool", "-L", str(p)], text=True)
    for line in out.splitlines():
        if not line.startswith("\t"):
            continue
        dep = line.strip().rsplit(" (compatibility version", 1)[0]
        if (not in_runtime) and (dep in self_ids):
            # Cargo sets the build-tree dylib path as LC_ID_DYLIB on loaded bundle binaries (not a runtime load path).
            continue
        if dep.startswith("/opt/homebrew/") or dep.startswith("/usr/local/") or dep.startswith("/Users/"):
            bad_links.append((str(p), dep))

if bad_links:
    print("ERROR: Non-hermetic / Homebrew Mach-O dependencies detected:", file=sys.stderr)
    for item in bad_links[:20]:
        print(" ", item, file=sys.stderr)
    sys.exit(1)
print(f"Mach-O linkage gate passed ({len(macho_paths)} binaries/libs checked; 0 Homebrew/local paths).")

# 2. Audit Rust & Python dependency licenses against MPL-2.0 Larger Work rules
meta = json.loads(subprocess.check_output(["cargo", "metadata", "--format-version", "1"], cwd=root))
for pkg in meta["packages"]:
    lic = (pkg.get("license") or "").upper()
    if any(bad in lic for bad in ("CC-BY-NC", "BY-NC", "GPL-2.0-ONLY", "AGPL")):
        if pkg["name"] == "self_cell":
            continue  # Apache-2.0 OR GPL-2.0-only -> Apache-2.0 selected
        raise SystemExit(f"Incompatible Rust crate license: {pkg['name']} -> {pkg.get('license')}")

site_dir = runtime_stage / "lib" / "python3.14" / "site-packages"
for dist in m.distributions(path=[str(site_dir)]):
    name = dist.metadata["Name"]
    expr = (dist.metadata.get("License-Expression") or "").upper()
    lic_raw = (dist.metadata.get("License") or "").upper()
    classifiers = " | ".join(dist.metadata.get_all("Classifier") or []).upper()
    short_decl = expr or (lic_raw if len(lic_raw) < 120 else lic_raw.splitlines()[0])
    if (
        re.search(r"CC[- _]?BY[- _]?NC", f"{expr}\n{lic_raw}\n{classifiers}")
        or "ATTRIBUTION-NONCOMMERCIAL" in f"{expr}\n{lic_raw}\n{classifiers}"
        or re.search(r"\bNC\b", short_decl)
        or "NONCOMMERCIAL" in classifiers
        or "NON-COMMERCIAL" in classifiers
    ):
        raise SystemExit(f"Non-commercial Python dependency forbidden in .pkg: {name} -> {short_decl}")
    if name.lower() in ("bs-roformer-infer", "gdown"):
        raise SystemExit(f"Disallowed legacy dependency staged in runtime: {name}")
print("License audit gate passed.")
PY_AUDIT

echo "== [6/7] Codesigning Runtime Binaries & Building macOS .pkg =="
SIGN_ID="${TRUCE_SIGNING_IDENTITY:--}"
SIGN_FLAGS=(--force --sign "${SIGN_ID}")
if [[ "${SIGN_ID}" != "-" ]]; then
    SIGN_FLAGS+=(--options runtime --timestamp)
fi

while IFS= read -r -d '' bin_file; do
    if file -b "${bin_file}" | grep -q "Mach-O"; then
        if [[ "${SIGN_ID}" == "-" ]] && codesign --verify "${bin_file}" >/dev/null 2>&1; then
            continue
        fi
        codesign "${SIGN_FLAGS[@]}" "${bin_file}" >/dev/null
    fi
done < <(find "${RUNTIME_STAGE}" -type f \( -name "*.so" -o -name "*.dylib" \) -print0)

codesign "${SIGN_FLAGS[@]}" "${RUNTIME_STAGE}/bin/ffmpeg" >/dev/null
if [[ "${SIGN_ID}" != "-" ]] || ! codesign --verify "${RUNTIME_STAGE}/bin/python3.14" >/dev/null 2>&1; then
    codesign "${SIGN_FLAGS[@]}" "${RUNTIME_STAGE}/bin/python3.14" >/dev/null
fi

# Refresh *.dist-info/RECORD hashes for any signed/relativized native binaries (needed by mlx_audio_io preflight)
"${VENV_PY}" - << PY_RECORD
import base64
import csv
import hashlib
import pathlib

site_dir = pathlib.Path("${STAGE_SITE}")
updated = 0
for record_path in site_dir.glob("*.dist-info/RECORD"):
    rows = list(csv.reader(record_path.open("r", encoding="utf-8", newline="")))
    changed = False
    new_rows = []
    for row in rows:
        if len(row) >= 3 and row[0] and (row[0].endswith(".so") or row[0].endswith(".dylib")):
            f = site_dir / row[0]
            if f.is_file():
                data = f.read_bytes()
                digest = "sha256=" + base64.urlsafe_b64encode(hashlib.sha256(data).digest()).decode("ascii").rstrip("=")
                size_str = str(len(data))
                if row[1] != digest or row[2] != size_str:
                    row[1] = digest
                    row[2] = size_str
                    changed = True
                    updated += 1
        new_rows.append(row)
    if changed:
        with record_path.open("w", encoding="utf-8", newline="") as out_f:
            csv.writer(out_f, lineterminator="\n").writerows(new_rows)
print(f"Refreshed {updated} dist-info RECORD binary hash entries.")
PY_RECORD

export COPYFILE_DISABLE=1
find "${RUNTIME_ROOT}" "${MODELS_ROOT}" -name '._*' -delete

pkgbuild \
    --root "${RUNTIME_ROOT}" \
    --install-location "/" \
    --identifier "local.paskovich.pkg.runtime" \
    --version "${VERSION}" \
    --ownership recommended \
    "${PKG_COMPONENTS}/Paskovich-Runtime.pkg"

pkgbuild \
    --root "${MODELS_ROOT}" \
    --install-location "/" \
    --identifier "local.paskovich.pkg.models" \
    --version "${VERSION}" \
    --ownership recommended \
    "${PKG_COMPONENTS}/Paskovich-Models.pkg"

PASKOVICH_INSTALL_SCOPE="${INSTALL_SCOPE}" "${VENV_PY}" - << PY_DIST
import html
import os
import pathlib

root = pathlib.Path("${ROOT_DIR}")
res_dir = pathlib.Path("${PKG_RESOURCES}")
scope = os.environ["PASKOVICH_INSTALL_SCOPE"]
enable_user = "true" if scope in ("ask", "user") else "false"
enable_sys = "true" if scope in ("ask", "system") else "false"
pkg_auth = ' auth="None"' if scope == "user" else ""
if scope == "user":
    lib_prefix = "~/Library"
    app_prefix = "~/Applications"
elif scope == "system":
    lib_prefix = "/Library"
    app_prefix = "/Applications"
else:
    lib_prefix = "~/Library or /Library"
    app_prefix = "~/Applications or /Applications"

mpl_text = (root / "LICENSE").read_text(encoding="utf-8")
(res_dir / "license.html").write_text(
    "<html><body style='font-family: -apple-system, monospace; font-size: 11px;'>"
    "<pre>" + html.escape(mpl_text) + "</pre></body></html>",
    encoding="utf-8",
)

dist_xml = f"""<?xml version="1.0" encoding="utf-8"?>
<installer-gui-script minSpecVersion="2">
    <title>Paskovich ${VERSION}</title>
    <license file="license.html"/>
    <domains enable_anywhere="false" enable_currentUserHome="{enable_user}" enable_localSystem="{enable_sys}"/>
    <options customize="allow" require-scripts="false"/>

    <choices-outline>
        <line choice="plugins">
            <line choice="clap"/>
            <line choice="vst3"/>
            <line choice="au2"/>
            <line choice="standalone"/>
        </line>
        <line choice="runtime"/>
        <line choice="models"/>
    </choices-outline>

    <choice id="plugins" title="Paskovich Plugins &amp; App" description="VST3, CLAP, AU v2, and Standalone app"/>
    <choice id="clap" title="CLAP Plugin" description="Install Paskovich.clap to {lib_prefix}/Audio/Plug-Ins/CLAP/">
        <pkg-ref id="local.paskovich.paskovich.clap"{pkg_auth}/>
    </choice>
    <choice id="vst3" title="VST3 Plugin" description="Install Paskovich.vst3 to {lib_prefix}/Audio/Plug-Ins/VST3/">
        <pkg-ref id="local.paskovich.paskovich.vst3"{pkg_auth}/>
    </choice>
    <choice id="au2" title="Audio Unit v2" description="Install Paskovich.component to {lib_prefix}/Audio/Plug-Ins/Components/">
        <pkg-ref id="local.paskovich.paskovich.au2"{pkg_auth}/>
    </choice>
    <choice id="standalone" title="Standalone App" description="Install Paskovich.app to {app_prefix}/">
        <pkg-ref id="local.paskovich.paskovich.standalone"{pkg_auth}/>
    </choice>
    <choice id="runtime" title="Offline ML Runtime (Required)" enabled="false" selected="true" description="Self-contained Apple Silicon Python 3.14 runtime and LGPL FFmpeg ({lib_prefix}/Application Support/Paskovich/runtime)">
        <pkg-ref id="local.paskovich.pkg.runtime"{pkg_auth}/>
    </choice>
    <choice id="models" title="Offline ML Models (~1.6 GB)" enabled="false" selected="true" description="Clean-room StemGMD MelBandRoformer 6-stem drum separator, RoPE Conformer 10-role neural drum transcriber, MelBandRoformer lead vocal separator, torchfcpe F0 refiner, Demucs htdemucs_ft and htdemucs_6s, Beat This!, allin1-mlx, and Basic Pitch ({lib_prefix}/Application Support/Paskovich/models)">
        <pkg-ref id="local.paskovich.pkg.models"{pkg_auth}/>
    </choice>

    <pkg-ref id="local.paskovich.paskovich.clap" version="${VERSION}">Paskovich-CLAP.pkg</pkg-ref>
    <pkg-ref id="local.paskovich.paskovich.vst3" version="${VERSION}">Paskovich-VST3.pkg</pkg-ref>
    <pkg-ref id="local.paskovich.paskovich.au2" version="${VERSION}">Paskovich-AU2.pkg</pkg-ref>
    <pkg-ref id="local.paskovich.paskovich.standalone" version="${VERSION}">Paskovich-Standalone.pkg</pkg-ref>
    <pkg-ref id="local.paskovich.pkg.runtime" version="${VERSION}">Paskovich-Runtime.pkg</pkg-ref>
    <pkg-ref id="local.paskovich.pkg.models" version="${VERSION}">Paskovich-Models.pkg</pkg-ref>
</installer-gui-script>
"""
(pathlib.Path("${STAGE_DIR}") / "distribution.xml").write_text(dist_xml, encoding="utf-8")
PY_DIST

PRODUCT_ARGS=(
    --distribution "${STAGE_DIR}/distribution.xml"
    --package-path "${PKG_COMPONENTS}"
    --resources "${PKG_RESOURCES}"
)
if [[ -n "${INSTALLER_SIGNING_IDENTITY:-}" ]]; then
    PRODUCT_ARGS+=(--sign "${INSTALLER_SIGNING_IDENTITY}")
fi
productbuild "${PRODUCT_ARGS[@]}" "${OUT_PKG}"

if [[ "${NO_NOTARIZE}" -eq 0 && -n "${INSTALLER_SIGNING_IDENTITY:-}" ]]; then
    echo "Submitting ${OUT_PKG} for Apple notarization..."
    xcrun notarytool submit "${OUT_PKG}" --wait
    xcrun stapler staple "${OUT_PKG}"
fi

echo "== [7/7] Packaging Complete: ${OUT_PKG} ($(du -sh "${OUT_PKG}" | awk '{print $1}')) =="

if [[ "${VERIFY_AFTER_BUILD}" -eq 1 ]]; then
    echo "== Running Hermetic Clean-Environment Verification =="
    EMPTY_HOME="$(mktemp -d /tmp/paskovich_empty_home_XXXXXX)"
    VERIFY_OUT="${STAGE_DIR}/verify_blueprint.json"
    rm -f "${VERIFY_OUT}"
    trap 'rm -rf "${EMPTY_HOME}"' EXIT

    env -i \
        PATH=/usr/bin:/bin \
        HOME="${EMPTY_HOME}" \
        TMPDIR=/tmp \
        HF_HUB_OFFLINE=1 \
        TRANSFORMERS_OFFLINE=1 \
        PYTHONNOUSERSITE=1 \
        PYTHONUNBUFFERED=1 \
        PASKOVICH_FFMPEG="${RUNTIME_STAGE}/bin/ffmpeg" \
        "${RUNTIME_STAGE}/bin/python3.14" \
        -m groove_analyzer.cli analyze \
        "${ROOT_DIR}/tests/fixtures/electronic_124bpm_loop.wav" \
        --out "${VERIFY_OUT}" \
        --models-dir "${MODELS_STAGE}" \
        --progress-ndjson

    "${RUNTIME_STAGE}/bin/python3.14" - << PY_BP
import json
from pathlib import Path
from groove_analyzer.models import SongBlueprint

bp = SongBlueprint.model_validate(json.loads(Path("${VERIFY_OUT}").read_text(encoding="utf-8")))
assert any(s.domain.value == "percussive" and len(s.events) > 0 for s in bp.stems)
print(f"Verified hermetic blueprint output: {len(bp.stems)} stems, {len(bp.sections)} sections, {bp.source_meta.median_bpm} BPM")
PY_BP

    echo "== Inspecting .pkg Domains & Payload Manifest =="
    DOMINFO_OUT="$(installer -dominfo -pkg "${OUT_PKG}")"
    echo "Installer domains (${INSTALL_SCOPE}):"
    echo "${DOMINFO_OUT}"
    if [[ "${INSTALL_SCOPE}" == "ask" || "${INSTALL_SCOPE}" == "user" ]]; then
        echo "${DOMINFO_OUT}" | grep -qx "CurrentUserHomeDirectory" || {
            echo "ERROR: Expected CurrentUserHomeDirectory in installer -dominfo" >&2
            exit 1
        }
    fi
    if [[ "${INSTALL_SCOPE}" == "ask" || "${INSTALL_SCOPE}" == "system" ]]; then
        echo "${DOMINFO_OUT}" | grep -qx "LocalSystem" || {
            echo "ERROR: Expected LocalSystem in installer -dominfo" >&2
            exit 1
        }
    fi
    if [[ "${INSTALL_SCOPE}" == "user" ]] && echo "${DOMINFO_OUT}" | grep -qx "LocalSystem"; then
        echo "ERROR: Unexpected LocalSystem domain for --user installer" >&2
        exit 1
    fi
    xar -tf "${OUT_PKG}"
    EXPANDED="${STAGE_DIR}/expanded_pkg"
    rm -rf "${EXPANDED}"
    pkgutil --expand "${OUT_PKG}" "${EXPANDED}"
    for comp in Paskovich-CLAP.pkg Paskovich-VST3.pkg Paskovich-AU2.pkg Paskovich-Standalone.pkg Paskovich-Runtime.pkg Paskovich-Models.pkg; do
        if [[ ! -d "${EXPANDED}/${comp}" ]]; then
            echo "ERROR: Missing component ${comp} inside ${OUT_PKG}" >&2
            exit 1
        fi
    done
    lsbom -s "${EXPANDED}/Paskovich-Runtime.pkg/Bom" | grep -E "bin/(python3\.14|ffmpeg)$"
    MODELS_BOM="$(lsbom -s "${EXPANDED}/Paskovich-Models.pkg/Bom")"
    printf '%s\n' "${MODELS_BOM}" | grep -E "models_manifest\.json|drum_separator_6s\.safetensors|drum_transcriber_10s\.safetensors|melbandroformer_vocals_kj\.safetensors|fcpe_c_v001\.pt"
    grep -qE "models_manifest\.json$" <<< "${MODELS_BOM}"
    grep -qE "drum_separator_6s\.safetensors$" <<< "${MODELS_BOM}"
    grep -qE "drum_transcriber_10s\.safetensors$" <<< "${MODELS_BOM}"
    grep -qE "melbandroformer_vocals_kj\.safetensors$" <<< "${MODELS_BOM}"
    grep -qE "fcpe_c_v001\.pt$" <<< "${MODELS_BOM}"
    rm -rf "${EXPANDED}"
    echo "ALL PACKAGING VERIFICATIONS PASSED"
fi
