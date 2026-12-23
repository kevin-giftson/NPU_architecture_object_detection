#!/bin/bash
# Cross-compile yolo26_stream in Ubuntu WSL for the A733 (aarch64).
# Usage (from WSL):  bash build.sh
set -euo pipefail
SRC="$(cd "$(dirname "$0")" && pwd)"
MZ=${MODEL_ZOO_DIR:-$HOME/radxa-npu/model-zoo/awnpu_model_zoo-v0.9.0-20260116-83a67d4b}
BUILD=${BUILD_DIR:-$HOME/radxa-npu/build_yolo26_stream}

cmake -S "$SRC" -B "$BUILD" \
    -DCMAKE_TOOLCHAIN_FILE="$MZ/cmake_toolchain/compiler.toolchain-linux-aarch64.cmake" \
    -DMODEL_ZOO_DIR="$MZ" -DTARGET_NAME=A733 -DCMAKE_BUILD_TYPE=Release
cmake --build "$BUILD" -j2
cmake --install "$BUILD"
echo
echo "Package: $BUILD/install/yolo26_stream_a733"
ls -la "$BUILD/install/yolo26_stream_a733"
file "$BUILD/install/yolo26_stream_a733/yolo26_stream" || true
