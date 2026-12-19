#!/usr/bin/env bash

set -euo pipefail

SCRIPT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
CUDA_RT_DIR="${CUDA_RT_DIR:-${SCRIPT_ROOT}/cuda_runtime}"
OUTPUT="${OUTPUT:-tensor_ops_cuda.so}"
NVCC="${NVCC:-nvcc}"
CXX="${CXX:-g++}"
CCBIN="${CCBIN:-}"
SYSROOT="${SYSROOT:-}"
CUDA_ARCH="${CUDA_ARCH:-}"
JOBS="${JOBS:-}"
SIMULATE_HOST=0
FORCE=0

usage() {
    cat <<'EOF'
Usage: build_cuda_runtime.sh [--output PATH] [--arch SM_ARCH] [--jobs N] [--ccbin CXX] [--sysroot DIR] [--simulate-host] [--force]

Compile online CUDA runtime shared library tensor_ops_cuda.so from cuda_runtime/.
EOF
}

while [ "$#" -gt 0 ]; do
    case "$1" in
        --output)
            if [ "$#" -lt 2 ]; then
                echo "ERROR: --output requires a path." >&2
                exit 2
            fi
            OUTPUT="$2"
            shift 2
            ;;
        --arch)
            if [ "$#" -lt 2 ]; then
                echo "ERROR: --arch requires an architecture string." >&2
                exit 2
            fi
            CUDA_ARCH="$2"
            shift 2
            ;;
        --jobs|-j)
            if [ "$#" -lt 2 ]; then
                echo "ERROR: --jobs requires a count." >&2
                exit 2
            fi
            JOBS="$2"
            shift 2
            ;;
        --ccbin)
            if [ "$#" -lt 2 ]; then
                echo "ERROR: --ccbin requires a compiler path." >&2
                exit 2
            fi
            CCBIN="$2"
            shift 2
            ;;
        --sysroot)
            if [ "$#" -lt 2 ]; then
                echo "ERROR: --sysroot requires a directory." >&2
                exit 2
            fi
            SYSROOT="$2"
            shift 2
            ;;
        --simulate-host)
            SIMULATE_HOST=1
            shift
            ;;
        --force)
            FORCE=1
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

if [ ! -d "${CUDA_RT_DIR}" ]; then
    echo "ERROR: CUDA runtime source directory not found: ${CUDA_RT_DIR}" >&2
    exit 1
fi

shopt -s nullglob
cu_files=("${CUDA_RT_DIR}"/*.cu)
cuh_files=("${CUDA_RT_DIR}"/*.cuh)
if [ ${#cu_files[@]} -eq 0 ]; then
    echo "ERROR: no .cu sources found in ${CUDA_RT_DIR}" >&2
    exit 1
fi

if [ -z "${JOBS}" ]; then
    if command -v nproc >/dev/null 2>&1; then
        JOBS="$(nproc)"
    else
        JOBS=4
    fi
fi
if [ "${JOBS}" -lt 1 ] 2>/dev/null; then
    JOBS=1
fi

if [ "${FORCE}" -eq 0 ] && [ -f "${OUTPUT}" ]; then
    fresh=1
    for dep in "${cu_files[@]}" "${cuh_files[@]}" "$0"; do
        if [ -f "${dep}" ] && [ "${dep}" -nt "${OUTPUT}" ]; then
            fresh=0
            break
        fi
    done
    if [ "${fresh}" -eq 1 ]; then
        echo "Online CUDA runtime library is fresh: ${OUTPUT}"
        exit 0
    fi
fi

mkdir -p "$(dirname "${OUTPUT}")"

OBJ_TMP="$(mktemp -d)"
cleanup_objs() {
    rm -rf "${OBJ_TMP}"
}
trap cleanup_objs EXIT

if [ "${SIMULATE_HOST}" -eq 1 ]; then
    host_flags=(-x c++ -std=c++20 -O3 -fPIC -Wall -Wextra -DONNX_CUDA_SIMULATE_DEVICE)
    if [ -n "${SYSROOT}" ]; then
        host_flags+=("--sysroot=${SYSROOT}")
    fi
    obj_list=()
    active_jobs=0
    pids=()
    for src in "${cu_files[@]}"; do
        base="$(basename "${src}" .cu)"
        obj="${OBJ_TMP}/${base}.o"
        obj_list+=("${obj}")
        "${CXX}" "${host_flags[@]}" -c "${src}" -o "${obj}" &
        pids+=("$!")
        active_jobs=$((active_jobs + 1))
        if [ "${active_jobs}" -ge "${JOBS}" ]; then
            wait "${pids[0]}"
            pids=("${pids[@]:1}")
            active_jobs=$((active_jobs - 1))
        fi
    done
    for pid in "${pids[@]}"; do
        wait "${pid}"
    done
    link_flags=(-shared)
    if [ -n "${SYSROOT}" ]; then
        link_flags+=("--sysroot=${SYSROOT}")
    fi
    "${CXX}" "${link_flags[@]}" "${obj_list[@]}" -o "${OUTPUT}" -lm -lpthread -ldl
    echo "Built host-simulated online CUDA runtime library: ${OUTPUT}"
    exit 0
fi

resolve_nvcc() {
    if command -v "${NVCC}" >/dev/null 2>&1; then
        command -v "${NVCC}"
        return 0
    fi
    for candidate in /usr/local/cuda/bin/nvcc /usr/local/cuda-*/bin/nvcc; do
        if [ -x "${candidate}" ]; then
            echo "${candidate}"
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
    if [ -f /etc/nv_tegra_release ]; then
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

if ! NVCC_BIN="$(resolve_nvcc)"; then
    echo "ERROR: nvcc not found. Install CUDA toolkit, set NVCC=/path/to/nvcc, or pass --simulate-host for CPU simulation." >&2
    exit 127
fi

if [ -z "${CUDA_ARCH}" ]; then
    CUDA_ARCH="$(detect_cuda_arch || true)"
fi

nvcc_args=(-std=c++20 -O3 --expt-relaxed-constexpr -Xcompiler -fPIC)
if [ -n "${CUDA_ARCH}" ]; then
    nvcc_args+=("-arch=${CUDA_ARCH}")
fi
if [ -n "${CCBIN}" ]; then
    nvcc_args+=("-ccbin" "${CCBIN}")
fi
if [ -n "${SYSROOT}" ]; then
    nvcc_args+=("-Xcompiler" "--sysroot=${SYSROOT}")
fi

obj_list=()
active_jobs=0
pids=()
for src in "${cu_files[@]}"; do
    base="$(basename "${src}" .cu)"
    obj="${OBJ_TMP}/${base}.o"
    obj_list+=("${obj}")
    "${NVCC_BIN}" "${nvcc_args[@]}" -c "${src}" -o "${obj}" &
    pids+=("$!")
    active_jobs=$((active_jobs + 1))
    if [ "${active_jobs}" -ge "${JOBS}" ]; then
        wait "${pids[0]}"
        pids=("${pids[@]:1}")
        active_jobs=$((active_jobs - 1))
    fi
done
for pid in "${pids[@]}"; do
    wait "${pid}"
done

link_nvcc=(-shared)
if [ -n "${CUDA_ARCH}" ]; then
    link_nvcc+=("-arch=${CUDA_ARCH}")
fi
if [ -n "${CCBIN}" ]; then
    link_nvcc+=("-ccbin" "${CCBIN}")
fi
if [ -n "${SYSROOT}" ]; then
    link_nvcc+=("-Xcompiler" "--sysroot=${SYSROOT}")
fi
"${NVCC_BIN}" "${link_nvcc[@]}" "${obj_list[@]}" -o "${OUTPUT}" -ldl -lpthread -lm
echo "Built online CUDA runtime library: ${OUTPUT}"
