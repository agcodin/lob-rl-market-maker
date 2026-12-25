#!/bin/sh
# Builds the browser demo into web/dist, ready to serve from any path.
# The official emsdk 7.0.2 image ships a Binaryen one version away from the one emcc expects,
# so that single warning stays a warning. The tests run against the file it produces.
set -eu
cd "$(dirname "$0")"
mkdir -p dist
em++ lob_wasm.cpp -I ../cpp/include -o dist/lob.wasm \
    -std=c++20 -O3 -DNDEBUG -fno-exceptions -fno-rtti -Wall -Wextra -Werror -Wno-error=version-check \
    --no-entry -sSTANDALONE_WASM -sFILESYSTEM=0 -sINITIAL_MEMORY=32MB
cp src/* dist/
ls -l dist
