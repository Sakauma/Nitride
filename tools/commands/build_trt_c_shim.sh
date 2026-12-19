#!/usr/bin/env bash

set -euo pipefail

SCRIPT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
CXX="${CXX:-g++}"
OUTPUT="${OUTPUT:-${SCRIPT_ROOT}/libot_trt_c_shim.so}"
TRT_INC="${TRT_INC:-/usr/include/aarch64-linux-gnu}"
TRT_LIB="${TRT_LIB:-/usr/lib/aarch64-linux-gnu}"
CUDA_INC="${CUDA_INC:-/usr/local/cuda/include}"
CUDA_LIB="${CUDA_LIB:-/usr/local/cuda/lib64}"

while [ "$#" -gt 0 ]; do
    case "$1" in
        --output)
            OUTPUT="$2"
            shift 2
            ;;
        --trt-inc)
            TRT_INC="$2"
            shift 2
            ;;
        --trt-lib)
            TRT_LIB="$2"
            shift 2
            ;;
        --cuda-inc)
            CUDA_INC="$2"
            shift 2
            ;;
        --cuda-lib)
            CUDA_LIB="$2"
            shift 2
            ;;
        *)
            echo "ERROR: unknown argument: $1" >&2
            exit 2
            ;;
    esac
done

mkdir -p "$(dirname "${OUTPUT}")"
"${CXX}" -std=c++20 -O3 -fPIC -shared -Wall -Wextra \
    -I"${SCRIPT_ROOT}/c_runtime" -I"${TRT_INC}" -I"${CUDA_INC}" \
    "${SCRIPT_ROOT}/c_runtime/ot_trt_c_shim.cpp" \
    -o "${OUTPUT}" \
    -L"${TRT_LIB}" -L"${CUDA_LIB}" -lnvinfer -lcudart -ldl
echo "Built C++20 TensorRT C-ABI shim: ${OUTPUT}"
