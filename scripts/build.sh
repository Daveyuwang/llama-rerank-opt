#!/usr/bin/env bash
# Configure and build one llama.cpp tree.
# usage: scripts/build.sh LLAMA_CPP_DIR [TARGET...]   (default targets: llama-server llama-bench test-backend-ops)
# BACKEND is cuda, metal or cpu (default: metal on macOS, cuda elsewhere). BUILD_DIR is the build directory (default
# LLAMA_CPP_DIR/build); give each backend of one tree its own. CUDA_ARCH sets CMAKE_CUDA_ARCHITECTURES (default
# 120a-real, RTX 50 series), CMAKE_ARGS adds cmake options, JOBS sets the build parallelism (default: all CPUs).
# macOS: NGL=0 on the metal build is not a clean CPU arm (see server.sh), so a CPU arm needs a BACKEND=cpu build.
# GGML_BLAS is on by default there too: F16 matrix multiplies of 32 or more tokens run on Accelerate, while Q8_0
# weights are repacked for the ggml CPU kernels. CMAKE_ARGS=-DGGML_BLAS=OFF leaves out the BLAS backend, so matrix
# multiplies run in the ggml CPU kernels; the CPU backend still uses Accelerate's vector routines for some element-wise
# ops unless -DGGML_ACCELERATE=OFF is added too.
set -euo pipefail
repo=$(cd "$(dirname "$0")/.." && pwd)
# shellcheck source=platform.sh
. "$repo/scripts/platform.sh"
dir=${1:?usage: build.sh LLAMA_CPP_DIR [TARGET...]}
shift
[ $# -gt 0 ] || set -- llama-server llama-bench test-backend-ops
build=${BUILD_DIR:-$dir/build}
case ${BACKEND:-$(default_backend)} in
    cuda) backend=(-DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES="${CUDA_ARCH:-120a-real}") ;;
    metal) backend=(-DGGML_METAL=ON) ;;
    cpu) backend=(-DGGML_CUDA=OFF -DGGML_METAL=OFF) ;;
    *) echo "BACKEND must be cuda, metal or cpu" >&2; exit 2 ;;
esac
# shellcheck disable=SC2086 # CMAKE_ARGS holds several options
cmake -S "$dir" -B "$build" -DCMAKE_BUILD_TYPE=Release "${backend[@]}" ${CMAKE_ARGS:-}
cmake --build "$build" --target "$@" -j "${JOBS:-$(ncpu)}"
