#!/bin/sh
# Builds the native library of the own field solver (needs the PyPI package "ziglang", a C++ compiler; build time only).
#   sh native/build.sh [python of the environment with ziglang]
cd "$(dirname "$0")" || exit 1
PY=${1:-../.tools/cc/Scripts/python.exe}
CC="$PY -m ziglang c++ -target x86_64-windows-gnu -std=c++17"
OUT=${OUT:-../torqueforge/femm/own/tfcore.dll}
mkdir -p build
if [ -z "$SOLVER_ONLY" ]; then
  $CC -O2 -DTANGLE_AS_LIBRARY -c tangle/tangle.cpp -o build/tangle.o &
  $CC -O2 -c tangle/float256.cpp -o build/float256.o &
  $CC -O2 -c mesh_api.cpp -o build/mesh_api.o &
fi
$CC -mcpu=x86_64_v3 -O3 -ffast-math -fno-finite-math-only -Wall -c solver.cpp -o build/solver.o &
$CC -mcpu=x86_64_v3 -O3 -ffast-math -fno-finite-math-only -Wall -c iron3d.cpp -o build/iron3d.o &
wait
$CC -s -shared build/tangle.o build/float256.o build/mesh_api.o build/solver.o build/iron3d.o -o "$OUT" && rm -f "${OUT%/*}"/*.lib
