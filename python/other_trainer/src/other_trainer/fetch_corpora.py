"""Resumable downloader and extractor for CC-BY 4.0 `OtherRoformer5` corpora.

Supported corpora (100% CC-BY 4.0; commercial-clean):
  - **Slakh2100 Redux** (Zenodo record `4599666`, ~104.3 GB):
    `slakh2100_flac_redux.tar.gz` (`md5:f4b71b6c45ac9b506f59788456b3f0c4`)
  - **SPDMX** (Mozilla Data Collective Part 1 & Part 2, CC-BY 4.0):
    Checks `/Volumes/Backup/paskovich/SPDMX` and extracts downloaded archives into it
    when provided via `--spdmx-archive`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

from other_trainer.dataset import assert_cc_by_compliant_root

DEFAULT_CORPORA_ROOT = Path("/Volumes/Backup/paskovich")
DEFAULT_SLAKH_DIR = DEFAULT_CORPORA_ROOT / "Slakh2100"
DEFAULT_SPDMX_DIR = DEFAULT_CORPORA_ROOT / "SPDMX"

SLAKH_ZENODO_RECORD_URL = "https://zenodo.org/api/records/4599666"
SLAKH_ARCHIVE_NAME = "slakh2100_flac_redux.tar.gz"
SLAKH_EXPECTED_SIZE = 104_322_767_708
SLAKH_EXPECTED_CHECKSUM = "md5:f4b71b6c45ac9b506f59788456b3f0c4"

SPDMX_PART1_URL = "https://mozilladatacollective.com/datasets/cmw25vhb8001r08mqv2rhzlvu"
SPDMX_PART2_URL = "https://mozilladatacollective.com/datasets/cmw25vlq9001c07nx0f2l090a"
SPDMX_REPO_URL = "https://github.com/pnlong/SPDMX"


def _fetch_zenodo_files(url: str) -> dict[str, dict]:
    req = urllib.request.Request(url, headers={"User-Agent": "paskovich-other-trainer/0.1"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return {f["key"]: f for f in data.get("files", [])}


def _hash_file(path: Path, algo: str) -> str:
    h = hashlib.new(algo)
    with path.open("rb") as f:
        while chunk := f.read(4 * 1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def verify_checksum(path: Path, expected_checksum: str) -> bool:
    """Verify an `md5:...` or `sha256:...` digest against `path`."""
    if ":" not in expected_checksum:
        return True
    algo, digest = expected_checksum.split(":", 1)
    algo = algo.strip().lower()
    if algo not in ("md5", "sha256"):
        return True
    return _hash_file(path, algo) == digest.strip().lower()


def _download_resumable(url: str, dest: Path, expected_size: int, expected_checksum: str) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file() and (expected_size <= 0 or dest.stat().st_size == expected_size):
        if verify_checksum(dest, expected_checksum):
            print(f"[ok] {dest.name} ({dest.stat().st_size / 1e9:.2f} GB) checksum verified", flush=True)
            return
        print(f"[warn] {dest.name} failed checksum; re-downloading", flush=True)
        dest.unlink()

    cmd = [
        "curl",
        "-fL",
        "--retry",
        "8",
        "--retry-delay",
        "5",
        "-C",
        "-",
        "-o",
        str(dest),
        url,
    ]
    t0 = time.time()
    proc = subprocess.run(cmd, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"curl failed downloading {dest.name} (rc={proc.returncode})")
    if not verify_checksum(dest, expected_checksum):
        raise RuntimeError(f"Checksum mismatch after downloading {dest}")
    dt = max(0.1, time.time() - t0)
    print(
        f"[done] {dest.name} ({dest.stat().st_size / 1e9:.2f} GB in {dt:.1f}s)",
        flush=True,
    )


def _normalize_slakh_extracted_tree(dest_dir: Path) -> None:
    """Flatten top-level `slakh2100_flac_redux/` into `dest_dir/{train,validation,test}` if nested."""
    nested = dest_dir / "slakh2100_flac_redux"
    if not nested.is_dir():
        return
    for child in sorted(nested.iterdir()):
        target = dest_dir / child.name
        if not target.exists():
            child.rename(target)
        elif child.is_dir() and target.is_dir():
            for sub in sorted(child.iterdir()):
                sub_dst = target / sub.name
                if not sub_dst.exists():
                    sub.rename(sub_dst)
    try:
        nested.rmdir()
    except OSError:
        pass


def extract_slakh_archive(archive_path: Path, dest_dir: Path, *, keep_archive: bool = True) -> Path:
    """Extract `slakh2100_flac_redux.tar.gz` into `dest_dir` and normalize split folders."""
    dest_dir = assert_cc_by_compliant_root(dest_dir).resolve()
    dest_dir.mkdir(parents=True, exist_ok=True)
    sentinel = dest_dir / ".slakh_extracted"
    if sentinel.is_file() and (dest_dir / "train").is_dir():
        print(f"[ok] Slakh2100 already extracted under {dest_dir}", flush=True)
        return dest_dir

    print(f"[extract] Extracting {archive_path.name} -> {dest_dir} ...", flush=True)
    subprocess.run(["tar", "-xzf", str(archive_path), "-C", str(dest_dir)], check=True)
    _normalize_slakh_extracted_tree(dest_dir)
    if not (dest_dir / "train").is_dir():
        raise RuntimeError(f"Expected {dest_dir / 'train'} after extracting {archive_path}")
    sentinel.write_text(f"source={archive_path.name}\n", encoding="utf-8")
    if not keep_archive:
        archive_path.unlink(missing_ok=True)
        print(f"[cleanup] Removed {archive_path.name} after extraction", flush=True)
    return dest_dir


def extract_archive_auto(archive_path: Path, dest_dir: Path) -> None:
    """Extract a downloaded `.tar.gz`/`.tgz`/`.tar`/`.zip` archive into `dest_dir`."""
    archive_path = Path(archive_path).expanduser().resolve()
    if not archive_path.is_file():
        raise FileNotFoundError(f"Archive not found: {archive_path}")
    dest_dir.mkdir(parents=True, exist_ok=True)
    name_lc = archive_path.name.lower()
    if name_lc.endswith(".zip"):
        subprocess.run(["unzip", "-q", "-o", str(archive_path), "-d", str(dest_dir)], check=True)
    elif name_lc.endswith((".tar.gz", ".tgz")):
        subprocess.run(["tar", "-xzf", str(archive_path), "-C", str(dest_dir)], check=True)
    elif name_lc.endswith(".tar"):
        subprocess.run(["tar", "-xf", str(archive_path), "-C", str(dest_dir)], check=True)
    else:
        raise ValueError(f"Unsupported archive format: {archive_path.name}")


def fetch_slakh2100(
    dest_dir: Path = DEFAULT_SLAKH_DIR,
    *,
    extract: bool = True,
    keep_archive: bool = True,
) -> Path:
    """Download and extract CC-BY 4.0 `slakh2100_flac_redux.tar.gz` into `dest_dir`."""
    dest_dir = assert_cc_by_compliant_root(dest_dir).resolve()
    dest_dir.mkdir(parents=True, exist_ok=True)

    sentinel = dest_dir / ".slakh_extracted"
    if extract and sentinel.is_file() and (dest_dir / "train").is_dir():
        print(f"[ok] Slakh2100 already extracted under {dest_dir}", flush=True)
        return dest_dir

    files = _fetch_zenodo_files(SLAKH_ZENODO_RECORD_URL)
    entry = files.get(SLAKH_ARCHIVE_NAME)
    if entry is None:
        raise RuntimeError(f"Missing {SLAKH_ARCHIVE_NAME} in Zenodo record {SLAKH_ZENODO_RECORD_URL}")

    archive_path = dest_dir / SLAKH_ARCHIVE_NAME
    expected_size = int(entry.get("size", SLAKH_EXPECTED_SIZE))
    expected_checksum = str(entry.get("checksum", SLAKH_EXPECTED_CHECKSUM))
    existing_bytes = archive_path.stat().st_size if archive_path.is_file() else 0
    missing_bytes = max(0, expected_size - existing_bytes)
    extract_headroom = int(expected_size * 1.15) if extract else 0
    needed_bytes = missing_bytes + extract_headroom + 5_000_000_000

    free_bytes = shutil.disk_usage(dest_dir).free
    if free_bytes < needed_bytes:
        raise RuntimeError(
            f"Not enough free space under {dest_dir}: {free_bytes / 1e9:.1f} GB available, "
            f"need >= {needed_bytes / 1e9:.1f} GB."
        )

    _download_resumable(
        entry["links"]["self"],
        archive_path,
        expected_size=expected_size,
        expected_checksum=expected_checksum,
    )
    if extract:
        extract_slakh_archive(archive_path, dest_dir, keep_archive=keep_archive)
    return dest_dir


def check_spdmx_dir(
    spdmx_dir: Path = DEFAULT_SPDMX_DIR,
    *,
    archives: list[Path] | None = None,
) -> bool:
    """Optionally extract local SPDMX Part 1/2 archives and report readiness."""
    spdmx_dir = assert_cc_by_compliant_root(spdmx_dir).resolve()
    if archives:
        for arc in archives:
            print(f"[extract] Unpacking SPDMX archive {arc} -> {spdmx_dir} ...", flush=True)
            extract_archive_auto(arc, spdmx_dir)

    if spdmx_dir.is_dir():
        sample = next(
            (p for ext in ("*.flac", "*.wav") for p in spdmx_dir.rglob(ext) if not p.name.startswith("._")),
            None,
        )
        if sample is not None:
            print(f"[ok] SPDMX corpus present under {spdmx_dir}", flush=True)
            return True

    print(
        "[info] SPDMX is optional/manual (hosted on Mozilla Data Collective; CC-BY 4.0):\n"
        f"       Part 1: {SPDMX_PART1_URL}\n"
        f"       Part 2: {SPDMX_PART2_URL}\n"
        f"       Repo:   {SPDMX_REPO_URL}\n"
        f"       Download Part 1 + Part 2 archives and unpack into {spdmx_dir}\n"
        "       (or re-run with `--spdmx-archive <part1> --spdmx-archive <part2>`).",
        flush=True,
    )
    return False


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Fetch CC-BY 4.0 OtherRoformer5 corpora (Slakh2100 + SPDMX verification)."
    )
    parser.add_argument(
        "--dest-root",
        type=Path,
        default=DEFAULT_CORPORA_ROOT,
        help="Root directory holding Slakh2100/ and SPDMX/ (default: /Volumes/Backup/paskovich).",
    )
    parser.add_argument("--slakh-dir", type=Path, default=None, help="Explicit Slakh2100 destination.")
    parser.add_argument("--spdmx-dir", type=Path, default=None, help="Explicit SPDMX destination.")
    parser.add_argument(
        "--spdmx-archive",
        type=Path,
        action="append",
        default=[],
        help="Optional local SPDMX Part 1/2 archive downloaded from Mozilla Data Collective to extract.",
    )
    parser.add_argument("--no-slakh", action="store_true", help="Skip fetching Slakh2100.")
    parser.add_argument("--no-extract", action="store_true", help="Download archive only without extracting.")
    parser.add_argument(
        "--remove-archive-after-extract",
        action="store_true",
        help="Delete slakh2100_flac_redux.tar.gz after successful extraction.",
    )
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="Verify destination paths and free space without starting downloads.",
    )
    args = parser.parse_args(argv)

    root = assert_cc_by_compliant_root(args.dest_root).resolve()
    slakh_dir = assert_cc_by_compliant_root(args.slakh_dir or (root / "Slakh2100")).resolve()
    spdmx_dir = assert_cc_by_compliant_root(args.spdmx_dir or (root / "SPDMX")).resolve()

    if args.check_only:
        probe = root if root.exists() else root.parent
        free_gb = shutil.disk_usage(probe).free / 1e9
        slakh_ready = (slakh_dir / "train").is_dir()
        print(f"Corpora root: {root} ({free_gb:.1f} GB free)", flush=True)
        print(f"Slakh2100 ({slakh_dir}): {'READY' if slakh_ready else 'NOT DOWNLOADED (~104.3 GB archive)'}", flush=True)
        check_spdmx_dir(spdmx_dir, archives=args.spdmx_archive or None)
        return 0

    if not args.no_slakh:
        fetch_slakh2100(
            dest_dir=slakh_dir,
            extract=not args.no_extract,
            keep_archive=not args.remove_archive_after_extract,
        )
    check_spdmx_dir(spdmx_dir, archives=args.spdmx_archive or None)
    return 0


if __name__ == "__main__":
    sys.exit(main())
