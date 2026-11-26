#!/usr/bin/env bash
set -euo pipefail

# Compile standalone LGPL-2.1-or-later Apple Silicon (arm64) ffmpeg from pinned upstream tarball.
# Strictly forbids Homebrew / MacPorts autodetected linkages.

FFMPEG_VERSION="9.1"
FFMPEG_TARBALL="ffmpeg-${FFMPEG_VERSION}.tar.xz"
FFMPEG_URL="https://ffmpeg.org/releases/${FFMPEG_TARBALL}"
FFMPEG_SHA256="1a4d394ae63d190a526cd052eb4415c156b5c5e2df37efab41a7de0b8fde2433"

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
OUT_BIN="${1:-${ROOT_DIR}/target/dist/ffmpeg-stage/bin/ffmpeg}"
WORK_ROOT="${ROOT_DIR}/target/dist/ffmpeg-build"
CACHE_DIR="${ROOT_DIR}/target/dist/sources"
TARBALL_PATH="${CACHE_DIR}/${FFMPEG_TARBALL}"

mkdir -p "${CACHE_DIR}" "${WORK_ROOT}" "$(dirname "${OUT_BIN}")"

if [[ ! -f "${TARBALL_PATH}" ]]; then
    if [[ -f "/tmp/${FFMPEG_TARBALL}" ]]; then
        cp "/tmp/${FFMPEG_TARBALL}" "${TARBALL_PATH}"
    else
        echo "Downloading ${FFMPEG_URL} ..."
        curl -fL --retry 5 -o "${TARBALL_PATH}.part" "${FFMPEG_URL}"
        mv "${TARBALL_PATH}.part" "${TARBALL_PATH}"
    fi
fi

ACTUAL_SHA="$(shasum -a 256 "${TARBALL_PATH}" | awk '{print $1}')"
if [[ "${ACTUAL_SHA}" != "${FFMPEG_SHA256}" ]]; then
    echo "ERROR: SHA-256 mismatch for ${TARBALL_PATH}: got ${ACTUAL_SHA}, expected ${FFMPEG_SHA256}" >&2
    exit 1
fi

SRC_DIR="${WORK_ROOT}/ffmpeg-${FFMPEG_VERSION}"
BUILD_DIR="${WORK_ROOT}/build-arm64"
rm -rf "${SRC_DIR}" "${BUILD_DIR}"
mkdir -p "${BUILD_DIR}"
tar -xJf "${TARBALL_PATH}" -C "${WORK_ROOT}"

pushd "${BUILD_DIR}" >/dev/null
PATH="/usr/bin:/bin" "${SRC_DIR}/configure" \
    --prefix="${WORK_ROOT}/install" \
    --arch=arm64 \
    --cc=/usr/bin/clang \
    --cxx=/usr/bin/clang++ \
    --enable-cross-compile \
    --target-os=darwin \
    --extra-cflags="-arch arm64 -mmacosx-version-min=13.0 -O2" \
    --extra-ldflags="-arch arm64 -mmacosx-version-min=13.0" \
    --disable-everything \
    --disable-gpl \
    --disable-nonfree \
    --disable-version3 \
    --disable-autodetect \
    --disable-doc \
    --disable-debug \
    --disable-network \
    --disable-ffplay \
    --disable-ffprobe \
    --disable-avdevice \
    --disable-swscale \
    --enable-ffmpeg \
    --enable-avcodec \
    --enable-avformat \
    --enable-avutil \
    --enable-swresample \
    --enable-avfilter \
    --enable-neon \
    --enable-protocol=file \
    --enable-demuxer=wav,aiff,flac,mp3,mov,ogg,caf,matroska,aac,au \
    --enable-muxer=wav \
    --enable-decoder=pcm_u8,pcm_s16le,pcm_s16be,pcm_s24le,pcm_s24be,pcm_s32le,pcm_s32be,pcm_f32le,pcm_f32be,pcm_f64le,pcm_f64be,flac,mp3,mp3float,aac,aac_fixed,alac,vorbis,opus \
    --enable-encoder=pcm_f32le,pcm_s16le \
    --enable-parser=aac,mpegaudio,flac,vorbis,opus \
    --enable-filter=aresample,aformat,pan,anull \
    --enable-zlib

PATH="/usr/bin:/bin" make -j"$(sysctl -n hw.ncpu)" ffmpeg
popd >/dev/null

cp "${BUILD_DIR}/ffmpeg" "${OUT_BIN}"
chmod 0755 "${OUT_BIN}"
strip -x "${OUT_BIN}" || true

echo "=== Verifying built ffmpeg Mach-O linkages ==="
OTOOL_OUT="$(otool -L "${OUT_BIN}")"
echo "${OTOOL_OUT}"
if echo "${OTOOL_OUT}" | grep -E "^\s+/(opt/homebrew|usr/local|Users)/"; then
    echo "ERROR: Forbidden non-system dynamic library dependency detected in ${OUT_BIN}" >&2
    exit 1
fi

"${OUT_BIN}" -version | head -n 5
"${OUT_BIN}" -L | head -n 20
echo "Built clean LGPL arm64 ffmpeg at ${OUT_BIN}"
