#!/bin/bash
# Compile web/kernel.c to web/kernel.wasm (needs clang with the wasm32 target and wasm-ld).
cd "$(dirname "$0")/../web"
clang --target=wasm32 -O3 -msimd128 -nostdlib -Wl,--no-entry -Wl,--export-dynamic -Wl,--growable-table -o kernel.wasm kernel.c
ls -l kernel.wasm
