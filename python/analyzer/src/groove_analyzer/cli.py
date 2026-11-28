"""CLI entrypoint for groove-analyzer (`fetch-models`, `fetch-mrt2-base`, `analyze`, and `render-mrt2`)."""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import sys
from pathlib import Path
from typing import Optional

from groove_analyzer.model_manager import DEFAULT_ADDONS_DIR, DEFAULT_MODELS_DIR


def _make_ndjson_emitter(enabled: bool):
    stdout_stream = sys.stdout
    redirected_fd1 = False
    if enabled:
        try:
            fd = sys.stdout.fileno()
            if fd == 1:
                dup_fd = os.dup(1)
                stdout_stream = os.fdopen(dup_fd, "w", encoding="utf-8", buffering=1)
                os.dup2(2, 1)
                redirected_fd1 = True
        except (OSError, ValueError, AttributeError):
            stdout_stream = sys.stdout

    def emit(stage: str, progress: float, message: str) -> None:
        if not enabled:
            return
        payload = {
            "stage": stage,
            "progress": round(float(progress), 4),
            "message": message,
        }
        stdout_stream.write(json.dumps(payload) + "\n")
        stdout_stream.flush()

    emit._redirected_fd1 = redirected_fd1  # type: ignore[attr-defined]
    return emit


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="groove-analyzer",
        description="Offline Apple Silicon ML audio analyzer for Paskovich.",
    )
    parser.add_argument("--version", action="version", version="groove-analyzer 0.1.0")

    subparsers = parser.add_subparsers(dest="command")

    fetch_p = subparsers.add_parser(
        "fetch-models",
        help="Download and SHA-256 verify all offline ML checkpoints.",
    )
    fetch_p.add_argument(
        "--models-dir",
        type=Path,
        default=DEFAULT_MODELS_DIR,
        help="Destination directory for verified offline ML checkpoints.",
    )
    fetch_p.add_argument(
        "--progress-ndjson",
        action="store_true",
        help="Emit single-line JSON progress updates on stdout.",
    )

    fetch_base_p = subparsers.add_parser(
        "fetch-mrt2-base",
        help="Download and SHA-256 verify user-overlay `mrt2_base` into writable addons dir.",
    )
    fetch_base_p.add_argument(
        "--addons-dir",
        type=Path,
        default=DEFAULT_ADDONS_DIR,
        help="Writable destination directory for user add-on models.",
    )
    fetch_base_p.add_argument(
        "--progress-ndjson",
        action="store_true",
        help="Emit single-line JSON progress updates on stdout.",
    )

    mrt2_p = subparsers.add_parser(
        "render-mrt2",
        help="Render an Mrt2RenderSpec JSON offline into WAV, FLAC, or MP3 via Magenta RealTime 2.",
    )
    mrt2_p.add_argument("render_spec", type=Path, help="Path to mrt2_render_spec.json.")
    mrt2_p.add_argument("--out", required=True, type=Path, help="Destination audio file path.")
    mrt2_p.add_argument(
        "--models-dir",
        type=Path,
        default=DEFAULT_MODELS_DIR,
        help="Base offline models directory containing models_manifest.json.",
    )
    mrt2_p.add_argument(
        "--addons-dir",
        type=Path,
        default=None,
        help="Optional user add-on directory containing mrt2_base_manifest.json.",
    )
    mrt2_p.add_argument(
        "--progress-ndjson",
        action="store_true",
        help="Emit single-line JSON progress updates on stdout.",
    )

    analyze_p = subparsers.add_parser(
        "analyze",
        help="Analyze an audio file offline into a SongBlueprint JSON document.",
    )
    analyze_p.add_argument("input_audio", type=Path, help="Path to source audio file.")
    analyze_p.add_argument("--out", required=True, type=Path, help="Output SongBlueprint JSON path.")
    analyze_p.add_argument(
        "--work-dir",
        type=Path,
        default=None,
        help="Unique per-job temp directory for isolated intermediate artifacts.",
    )
    analyze_p.add_argument(
        "--models-dir",
        type=Path,
        default=DEFAULT_MODELS_DIR,
        help="Directory holding SHA-256 verified offline ML checkpoints.",
    )
    analyze_p.add_argument(
        "--fast",
        action="store_true",
        help="Force htdemucs_6s (MIT) 6-stem separation even if an optional BS-RoFormer checkpoint is configured.",
    )
    analyze_p.add_argument(
        "--seed",
        type=int,
        default=0x5EED6B10,
        help="Initial deterministic recipe seed embedded into output blueprint.",
    )
    analyze_p.add_argument(
        "--progress-ndjson",
        action="store_true",
        help="Emit strictly one JSON progress line per stage update on stdout.",
    )

    return parser


def main(argv: Optional[list[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "fetch-models":
        from groove_analyzer.model_manager import fetch_all_models

        emitter = _make_ndjson_emitter(args.progress_ndjson)
        with contextlib.redirect_stdout(sys.stderr):
            fetch_all_models(models_dir=args.models_dir, progress_cb=emitter)
        return 0

    if args.command == "fetch-mrt2-base":
        from groove_analyzer.model_manager import fetch_mrt2_base

        emitter = _make_ndjson_emitter(args.progress_ndjson)
        with contextlib.redirect_stdout(sys.stderr):
            fetch_mrt2_base(addons_dir=args.addons_dir, progress_cb=emitter)
        return 0

    if args.command == "render-mrt2":
        from groove_analyzer.mrt2_renderer import render_mrt2_spec

        emitter = _make_ndjson_emitter(args.progress_ndjson)
        with contextlib.redirect_stdout(sys.stderr):
            render_mrt2_spec(
                args.render_spec,
                args.out,
                models_dir=args.models_dir,
                addons_dir=args.addons_dir,
                progress_cb=emitter,
            )
        return 0

    if args.command == "analyze":
        from groove_analyzer.pipeline import run_analysis

        emitter = _make_ndjson_emitter(args.progress_ndjson)
        with contextlib.redirect_stdout(sys.stderr):
            run_analysis(
                args.input_audio,
                args.out,
                work_dir=args.work_dir,
                models_dir=args.models_dir,
                fast_mode=args.fast,
                seed=args.seed,
                progress_cb=emitter,
            )
        return 0

    parser.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
