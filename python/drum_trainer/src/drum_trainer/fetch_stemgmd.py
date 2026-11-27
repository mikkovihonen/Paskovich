"""Resumable Zenodo StemGMD (CC-BY 4.0) & Magenta GMD MIDI downloader and extractor.

Archives:
  - Magenta Groove MIDI-only (`CC-BY 4.0`, 3.26 MB): `groove-v1.0.0-midionly.zip`
  - Zenodo Part 1 (`7860223`, `CC-BY 4.0`): `StemGMD.z01..StemGMD.z06` (~186.83 GB)
  - Zenodo Part 2 (`7882857`, `CC-BY 4.0`): `StemGMD.zip` (~24.71 GB),
    `StemGMD_eval_session.zip` (~5.04 GB), `StemGMD_single_hits.zip` (~200 MB)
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

ZENODO_RECORDS: dict[str, str] = {
    "part1": "https://zenodo.org/api/records/7860223",
    "part2": "https://zenodo.org/api/records/7882857",
}
GROOVE_MIDI_URL = (
    "https://storage.googleapis.com/magentadata/datasets/groove/groove-v1.0.0-midionly.zip"
)
GROOVE_MIDI_SIZE = 3_260_318
GROOVE_MIDI_SHA256 = "651cbc524ffb891be1a3e46d89dc82a1cecb09a57c748c7b45b844c4841dcc1e"

DEFAULT_STEMGMD_DIR = Path("/Volumes/Backup/paskovich/StemGMD")


def _fetch_record(url: str) -> list[dict]:
    req = urllib.request.Request(url, headers={"User-Agent": "paskovich-drum-trainer/0.1"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return sorted(data.get("files", []), key=lambda f: f["key"])


def _hash_file(path: Path, algo: str) -> str:
    h = hashlib.new(algo)
    with path.open("rb") as f:
        while chunk := f.read(4 * 1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def _verify_checksum(path: Path, expected_checksum: str) -> bool:
    if expected_checksum.startswith("md5:"):
        return _hash_file(path, "md5") == expected_checksum.split(":", 1)[1].strip().lower()
    if expected_checksum.startswith("sha256:"):
        return _hash_file(path, "sha256") == expected_checksum.split(":", 1)[1].strip().lower()
    return True


def _download_resumable(url: str, dest: Path, expected_size: int, expected_checksum: str) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file() and dest.stat().st_size == expected_size:
        if _verify_checksum(dest, expected_checksum):
            print(f"[ok] {dest.name} ({expected_size / 1e6:.2f} MB) checksum verified", flush=True)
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
    if not _verify_checksum(dest, expected_checksum):
        raise RuntimeError(f"Checksum mismatch after downloading {dest}")
    dt = max(0.1, time.time() - t0)
    print(
        f"[done] {dest.name} ({dest.stat().st_size / 1e6:.1f} MB in {dt:.1f}s)",
        flush=True,
    )


def _extract_full_stemgmd_space_safe(dest_dir: Path, keep_archives: bool) -> None:
    full_zip = dest_dir / "StemGMD-full.zip"
    zip_head = dest_dir / "StemGMD.zip"
    split_parts = [dest_dir / f"StemGMD.z0{i}" for i in range(1, 7)] + [zip_head]
    missing = [p.name for p in split_parts if not p.is_file()]
    if missing:
        raise FileNotFoundError(f"Cannot assemble StemGMD-full.zip; missing: {missing}")

    free_bytes = shutil.disk_usage(dest_dir).free
    if not full_zip.is_file():
        if free_bytes < 1_450_000_000_000:
            raise RuntimeError(
                f"Insufficient free space at {dest_dir}: {free_bytes / 1e9:.1f} GB "
                "(need ~1.45 TB to merge and extract full 1.13 TB StemGMD safely)."
            )
        print("[merge] Combining split ZIP via zip -s- ...", flush=True)
        subprocess.run(
            ["zip", "-s-", str(zip_head), "-O", str(full_zip)],
            cwd=dest_dir,
            check=True,
        )
        if not keep_archives:
            for p in split_parts:
                p.unlink(missing_ok=True)
            print("[cleanup] Removed split parts after merge", flush=True)

    print("[extract] Unzipping StemGMD-full.zip ...", flush=True)
    subprocess.run(["unzip", "-q", "-o", str(full_zip), "-d", str(dest_dir)], check=True)
    marker = dest_dir / "StemGMD" / ".full_extracted"
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.write_text("StemGMD-full extracted\n", encoding="utf-8")
    if not keep_archives:
        full_zip.unlink(missing_ok=True)
        print("[cleanup] Removed StemGMD-full.zip after extraction", flush=True)


def fetch_stemgmd(
    dest_dir: Path = DEFAULT_STEMGMD_DIR,
    *,
    mode: str = "single_hits",
    extract: bool = True,
    keep_archives: bool = True,
) -> Path:
    """Download requested StemGMD & Magenta Groove MIDI (`CC-BY 4.0`) archives into `dest_dir`.

    Modes:
      - `midi_only`: 3.26 MB (`groove-v1.0.0-midionly.zip`)
      - `single_hits`: MIDI + 200 MB (`StemGMD_single_hits.zip`)
      - `eval_session`: MIDI + `single_hits` + 5.04 GB (`StemGMD_eval_session.zip`)
      - `all`: `eval_session` + full 211.5 GB multi-part `StemGMD.z01..z06` + `StemGMD.zip`
    """
    dest_dir = Path(dest_dir).expanduser().resolve()
    dest_dir.mkdir(parents=True, exist_ok=True)

    targets: list[dict] = [
        {
            "key": "groove-v1.0.0-midionly.zip",
            "size": GROOVE_MIDI_SIZE,
            "checksum": f"sha256:{GROOVE_MIDI_SHA256}",
            "links": {"self": GROOVE_MIDI_URL},
        }
    ]

    if mode != "midi_only":
        p2_files = {f["key"]: f for f in _fetch_record(ZENODO_RECORDS["part2"])}
        targets.append(p2_files["StemGMD_single_hits.zip"])
        if mode in ("eval_session", "all"):
            targets.append(p2_files["StemGMD_eval_session.zip"])
        if mode == "all":
            p1_files = {f["key"]: f for f in _fetch_record(ZENODO_RECORDS["part1"])}
            for i in range(1, 7):
                targets.append(p1_files[f"StemGMD.z0{i}"])
            targets.append(p2_files["StemGMD.zip"])

    required_bytes = sum(int(f["size"]) for f in targets)
    missing_bytes = sum(
        max(0, int(f["size"]) - ((dest_dir / f["key"]).stat().st_size if (dest_dir / f["key"]).is_file() else 0))
        for f in targets
    )
    free_bytes = shutil.disk_usage(dest_dir).free
    if free_bytes < missing_bytes + 5_000_000_000:
        raise RuntimeError(
            f"Not enough disk space in {dest_dir}: {free_bytes / 1e9:.1f} GB free, "
            f"need > {(missing_bytes + 5e9) / 1e9:.1f} GB (total archive set {required_bytes / 1e9:.1f} GB)"
        )

    for entry in targets:
        _download_resumable(
            entry["links"]["self"],
            dest_dir / entry["key"],
            int(entry["size"]),
            entry["checksum"],
        )

    if extract:
        for name, sentinel in (
            ("groove-v1.0.0-midionly.zip", dest_dir / "groove" / "info.csv"),
            ("StemGMD_single_hits.zip", dest_dir / "StemGMD_single_hits"),
            (
                "StemGMD_eval_session.zip",
                dest_dir / "StemGMD" / "audio" / "drummer1" / "eval_session",
            ),
        ):
            zp = dest_dir / name
            sentinel_ok = sentinel.is_file() if sentinel.suffix else sentinel.is_dir()
            if zp.is_file() and not sentinel_ok:
                print(f"[extract] {zp.name} -> {dest_dir}", flush=True)
                subprocess.run(["unzip", "-q", "-o", str(zp), "-d", str(dest_dir)], check=True)
        full_marker = dest_dir / "StemGMD" / ".full_extracted"
        if mode == "all" and not full_marker.is_file():
            _extract_full_stemgmd_space_safe(dest_dir, keep_archives=keep_archives)

    return dest_dir


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Fetch StemGMD + GMD MIDI (CC-BY 4.0) archives.")
    parser.add_argument("--dest", type=Path, default=DEFAULT_STEMGMD_DIR)
    parser.add_argument(
        "--mode",
        choices=("midi_only", "single_hits", "eval_session", "all"),
        default="eval_session",
    )
    parser.add_argument("--no-extract", action="store_true")
    parser.add_argument("--remove-archives-after-extract", action="store_true")
    args = parser.parse_args(argv)
    fetch_stemgmd(
        dest_dir=args.dest,
        mode=args.mode,
        extract=not args.no_extract,
        keep_archives=not args.remove_archives_after_extract,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
