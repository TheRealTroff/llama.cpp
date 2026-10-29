#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p build-latency
xcrun metal -fmodules-cache-path="$PWD/build-latency/module-cache" -c perf/dependent-loads.metal -o build-latency/dependent-loads.air
xcrun metallib build-latency/dependent-loads.air -o build-latency/dependent-loads.metallib
xcrun clang++ -O2 -std=c++17 -fobjc-arc -fmodules-cache-path="$PWD/build-latency/module-cache" -framework Foundation -framework Metal perf/dependent-loads.mm -o build-latency/dependent-loads
