#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

export HF_HUB_OFFLINE=1

echo "== [1/6] Python Analyzer & Clean-Room Trainer Tests (uv / Python 3.14) =="
uv run --directory python/analyzer python -m pytest
PYTHONPATH="${PWD}/python/drum_trainer/src" uv run --directory python/analyzer python -m pytest ../drum_trainer/tests

echo "== [2/6] Workspace Rust Unit & Integration Tests (default) =="
cargo test

echo "== [3/6] Gated Real ML + Editor + CoreMIDI End-to-End Tests =="
cargo test -p groove-plugin --features e2e --test e2e_pipeline

echo "== [4/6] Hard Real-Time Allocation & Deallocation Paranoid Audit =="
cargo test -p groove-plugin --features rt-paranoid

echo "== [5/6] Clippy Pedantic Verification (All Targets + Gated Features) =="
cargo clippy --workspace --all-targets -- -D warnings
cargo clippy -p groove-plugin --all-targets --features e2e,rt-paranoid -- -D warnings

echo "== [6/6] Plugin Bundles & Host Format Validation (CLAP, VST3, AUv2) =="
cargo truce build --clap --vst3 --au2
cargo truce install --clap --vst3 --au2
cargo truce reset-au --yes
cargo truce validate --all

echo "ALL E2E CHECKS PASSED"
