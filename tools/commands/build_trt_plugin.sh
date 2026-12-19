#!/usr/bin/env bash

set -euo pipefail

SOURCE_CU=""
OUTPUT_SO=""
NVCC="${NVCC:-nvcc}"
CXX="${CXX:-g++}"
CUDA_ARCH="${CUDA_ARCH:-}"
TRT_INC_DIR="${TRT_INC_DIR:-}"
TRT_LIB_DIR="${TRT_LIB_DIR:-}"
SIMULATE_HOST=0
REQUIRE_TRT=0

usage() {
    cat <<'EOF'
Usage: build_trt_plugin.sh --source FILE.cu --output LIB.so [--arch SM_ARCH] [--trt-include DIR] [--trt-lib DIR] [--simulate-host] [--require-trt]
EOF
}

while [ "$#" -gt 0 ]; do
    case "$1" in
        --source)
            SOURCE_CU="$2"
            shift 2
            ;;
        --output)
            OUTPUT_SO="$2"
            shift 2
            ;;
        --arch)
            CUDA_ARCH="$2"
            shift 2
            ;;
        --trt-include)
            TRT_INC_DIR="$2"
            shift 2
            ;;
        --trt-lib)
            TRT_LIB_DIR="$2"
            shift 2
            ;;
        --simulate-host)
            SIMULATE_HOST=1
            shift
            ;;
        --require-trt)
            REQUIRE_TRT=1
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "ERROR: unknown argument: $1" >&2
            usage >&2
            exit 2
            ;;
    esac
done

if [ -z "${SOURCE_CU}" ] || [ -z "${OUTPUT_SO}" ]; then
    echo "ERROR: --source and --output are required." >&2
    usage >&2
    exit 2
fi

if [ ! -f "${SOURCE_CU}" ]; then
    echo "ERROR: plugin source file not found: ${SOURCE_CU}" >&2
    exit 1
fi

mkdir -p "$(dirname "${OUTPUT_SO}")"

HOST_ARCH_FLAGS=()
if [ "$(uname -m 2>/dev/null || echo unknown)" = "aarch64" ]; then
    if [ -f /proc/device-tree/compatible ] && tr '\0' '\n' </proc/device-tree/compatible 2>/dev/null | grep -qi "tegra234"; then
        HOST_ARCH_FLAGS+=("-mcpu=cortex-a78ae")
    fi
fi

if [ "${SIMULATE_HOST}" -eq 1 ]; then
    "${CXX}" -x c++ -std=c++20 -O3 -fPIC -shared -Wall -Wextra \
        "${HOST_ARCH_FLAGS[@]}" \
        -DONNX_CUDA_SIMULATE_DEVICE \
        "${SOURCE_CU}" -o "${OUTPUT_SO}" -lm -lpthread
    echo "Built host-simulated custom plugin library: ${OUTPUT_SO}"
    exit 0
fi

resolve_nvcc() {
    if command -v "${NVCC}" >/dev/null 2>&1; then
        command -v "${NVCC}"
        return 0
    fi
    for cand in /usr/local/cuda/bin/nvcc /usr/local/cuda-*/bin/nvcc; do
        if [ -x "${cand}" ]; then
            echo "${cand}"
            return 0
        fi
    done
    return 1
}

detect_cuda_arch() {
    if [ -f /proc/device-tree/compatible ] && tr '\0' '\n' </proc/device-tree/compatible 2>/dev/null | grep -qi "tegra234"; then
        echo "sm_87"
        return 0
    fi
    if command -v nvidia-smi >/dev/null 2>&1; then
        cap="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -n 1 | tr -d ' .' || true)"
        if [ -n "${cap}" ]; then
            echo "sm_${cap}"
            return 0
        fi
    fi
    return 1
}

find_trt_include() {
    if [ -n "${TRT_INC_DIR}" ] && [ -f "${TRT_INC_DIR}/NvInfer.h" ]; then
        echo "${TRT_INC_DIR}"
        return 0
    fi
    for d in /usr/include/aarch64-linux-gnu /usr/include/x86_64-linux-gnu /usr/local/tensorrt/include /usr/include; do
        if [ -f "${d}/NvInfer.h" ]; then
            echo "${d}"
            return 0
        fi
    done
    return 1
}

find_trt_libdir() {
    if [ -n "${TRT_LIB_DIR}" ] && [ -d "${TRT_LIB_DIR}" ]; then
        echo "${TRT_LIB_DIR}"
        return 0
    fi
    for d in /usr/lib/aarch64-linux-gnu /usr/lib/x86_64-linux-gnu /usr/local/tensorrt/lib /usr/lib64; do
        if [ -f "${d}/libnvinfer.so" ] || compgen -G "${d}/libnvinfer.so.*" >/dev/null; then
            echo "${d}"
            return 0
        fi
    done
    return 1
}

NVCC_BIN="$(resolve_nvcc || true)"
if [ -z "${NVCC_BIN}" ]; then
    echo "ERROR: nvcc not found; pass --simulate-host to build host-simulated plugin." >&2
    exit 1
fi

if [ -z "${CUDA_ARCH}" ]; then
    CUDA_ARCH="$(detect_cuda_arch || true)"
fi

NVCC_ARGS=("-std=c++20" "-O3" "-shared" "--compiler-options" "-fPIC -Wall -Wextra")
if [ -n "${CUDA_ARCH}" ]; then
    NVCC_ARGS+=("-arch=${CUDA_ARCH}")
fi

FOUND_INC="$(find_trt_include || true)"
FOUND_LIB="$(find_trt_libdir || true)"
LINK_ARGS=("-lcudart")

if [ -n "${FOUND_INC}" ] && [ -n "${FOUND_LIB}" ]; then
    NVCC_ARGS+=("-DONNX_TRT_ENABLE_NVINFER" "-I${FOUND_INC}")
    LINK_ARGS+=("-L${FOUND_LIB}" "-lnvinfer")
elif [ "${REQUIRE_TRT}" -eq 1 ]; then
    echo "ERROR: NvInfer.h / libnvinfer.so not found while --require-trt was specified." >&2
    exit 1
fi

"${NVCC_BIN}" "${NVCC_ARGS[@]}" "${SOURCE_CU}" -o "${OUTPUT_SO}" "${LINK_ARGS[@]}"
echo "Built CUDA/TensorRT custom plugin library: ${OUTPUT_SO}"
