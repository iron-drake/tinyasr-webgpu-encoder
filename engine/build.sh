#!/bin/sh
# Makes src/engine*.wasm from the source code of TinyASR (github.com/dkaraush/tinyasr, commit 39021c5), our changes to
# it, and the functions for JavaScript in src/lib.rs. It needs Rust, or Docker:
#   docker run --rm --memory=2500m -u "$(id -u):$(id -g)" -v "$PWD:/app" rust:1.100.1 /app/engine/build.sh
set -eu
cd "$(dirname "$0")"
rustup target add wasm32-unknown-unknown
rm -rf build/tinyasr
mkdir -p build
tar -xzf tinyasr-39021c5.tar.gz -C build
patch -d build/tinyasr -p1 < changes.patch

# "Relaxed" instructions make it almost twice as fast, but not every browser has them.
for name in engine:+simd128 engine-relaxed:+simd128,+relaxed-simd; do
  RUSTFLAGS="-C target-feature=${name#*:}" \
    cargo build --release --target wasm32-unknown-unknown --target-dir "build/${name%:*}"
  install -m 644 "build/${name%:*}/wasm32-unknown-unknown/release/tinyasr_engine.wasm" "../src/${name%:*}.wasm"
done
