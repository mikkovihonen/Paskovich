#!/usr/bin/env bash
set -euo pipefail

# Uninstall system-wide and user-level Paskovich bundles, runtime, models, and caches.

PKG_IDS=(
    "local.paskovich.paskovich.clap"
    "local.paskovich.paskovich.vst3"
    "local.paskovich.paskovich.au2"
    "local.paskovich.paskovich.standalone"
    "local.paskovich.pkg.plugins"
    "local.paskovich.pkg.runtime"
    "local.paskovich.pkg.models"
)

echo "Removing Paskovich plugin bundles and shared Application Support payloads..."

PATHS=(
    "/Library/Audio/Plug-Ins/CLAP/Paskovich.clap"
    "/Library/Audio/Plug-Ins/VST3/Paskovich.vst3"
    "/Library/Audio/Plug-Ins/Components/Paskovich.component"
    "/Applications/Paskovich.app"
    "/Library/Application Support/Paskovich"
    "$HOME/Applications/Paskovich.app"
    "$HOME/Library/Audio/Plug-Ins/CLAP/Paskovich.clap"
    "$HOME/Library/Audio/Plug-Ins/VST3/Paskovich.vst3"
    "$HOME/Library/Audio/Plug-Ins/Components/Paskovich.component"
    "$HOME/Library/Application Support/Paskovich"
    "$HOME/Library/Caches/io.local.paskovich"
)

for p in "${PATHS[@]}"; do
    if [[ -e "$p" ]]; then
        echo "  removing $p"
        rm -rf "$p"
    fi
done

for id in "${PKG_IDS[@]}"; do
    pkgutil --forget "$id" >/dev/null 2>&1 || true
    pkgutil --volume "$HOME" --forget "$id" >/dev/null 2>&1 || true
done

echo "Done. If removing /Library paths installed by root, re-run with sudo."
