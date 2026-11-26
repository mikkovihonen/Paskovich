"""CLI entrypoint for groove-analyzer (`fetch-models` and `analyze`)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional

from groove_analyzer.model_manager import DEFAULT_MODELS_DIR


def _make_ndjson_emitter(enabled: bool):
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
        import contextlib
        from groove_analyzer.model_manager import fetch_all_models

        emitter = _make_ndjson_emitter(args.progress_ndjson)
        with contextlib.redirect_stdout(sys.stderr):
            fetch_all_models(models_dir=args.models_dir, progress_cb=emitter)
        return 0

    if args.command == "analyze":
        from groove_analyzer.pipeline import run_analysis

        emitter = _make_ndjson_emitter(args.progress_ndjson)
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
