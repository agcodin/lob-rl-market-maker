#!/bin/sh
# Builds the browser demo into web/dist, ready to serve from any path.
set -eu
cd "$(dirname "$0")"
mkdir -p dist
em++ lob_wasm.cpp -I ../cpp/include -o dist/lob.wasm \
    -std=c++20 -O3 -DNDEBUG -fno-exceptions -fno-rtti -Wall -Wextra -Werror \
    --no-entry -sSTANDALONE_WASM -sFILESYSTEM=0 -sINITIAL_MEMORY=32MB
cp src/* dist/
ls -l dist
