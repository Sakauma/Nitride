#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
MODE="auto"
CUDA_ARCH="sm_87"
JOBS=""
CROSS_PREFIX="${ORINFLOW_CROSS_PREFIX:-aarch64-linux-gnu-}"
SYSROOT="${ORINFLOW_SYSROOT:-}"
CUDA_ROOT="${CUDA_HOME:-/usr/local/cuda}"
TRT_INC_DIR="${TRT_INC:-}"
TRT_LIB_DIR="${TRT_LIB:-}"
PREFIX="${REPO_ROOT}/dist_jetpack6_orin"
TARBALL=""
OUT_JSON=""
PROBE_ONLY=0
PYTHON_BIN="${PYTHON:-python3}"

usage() {
    cat <<'EOF'
Usage: build_jetpack6_orin.sh [options]
  --mode auto|native-orin|cross-aarch64|host-sim
  --arch sm_87
  --jobs N
  --cross-prefix aarch64-linux-gnu-
  --sysroot PATH
  --cuda-root PATH
  --trt-inc PATH
  --trt-lib PATH
  --prefix DIST_DIR
  --tarball OUT.tar.gz
  --json REPORT.json
  --probe-only
EOF
}

while [ "$#" -gt 0 ]; do
    case "$1" in
        --mode) MODE="$2"; shift 2 ;;
        --arch) CUDA_ARCH="$2"; shift 2 ;;
        --jobs|-j) JOBS="$2"; shift 2 ;;
        --cross-prefix) CROSS_PREFIX="$2"; shift 2 ;;
        --sysroot) SYSROOT="$2"; shift 2 ;;
        --cuda-root) CUDA_ROOT="$2"; shift 2 ;;
        --trt-inc) TRT_INC_DIR="$2"; shift 2 ;;
        --trt-lib) TRT_LIB_DIR="$2"; shift 2 ;;
        --prefix) PREFIX="$2"; shift 2 ;;
        --tarball) TARBALL="$2"; shift 2 ;;
        --json) OUT_JSON="$2"; shift 2 ;;
        --probe-only) PROBE_ONLY=1; shift ;;
        -h|--help) usage; exit 0 ;;
        *) echo "ERROR: unknown argument: $1" >&2; usage >&2; exit 2 ;;
    esac
done

if [ -z "${JOBS}" ]; then
    if command -v nproc >/dev/null 2>&1; then
        JOBS="$(nproc)"
    else
        JOBS=4
    fi
fi

HOST_ARCH="$(uname -m 2>/dev/null || echo unknown)"
IS_TEGRA=0
if [ -f /etc/nv_tegra_release ]; then
    IS_TEGRA=1
elif [ -f /proc/device-tree/compatible ] && tr '\0' '\n' </proc/device-tree/compatible 2>/dev/null | grep -qi "tegra234"; then
    IS_TEGRA=1
fi

NVCC_BIN=""
if [ -x "${CUDA_ROOT}/bin/nvcc" ]; then
    NVCC_BIN="${CUDA_ROOT}/bin/nvcc"
elif command -v nvcc >/dev/null 2>&1; then
    NVCC_BIN="$(command -v nvcc)"
fi

if [ "${MODE}" = "auto" ]; then
    if [ "${HOST_ARCH}" = "aarch64" ] && [ -n "${NVCC_BIN}" ]; then
        MODE="native-orin"
    elif [ "${HOST_ARCH}" != "aarch64" ] && command -v "${CROSS_PREFIX}gcc" >/dev/null 2>&1 && [ -n "${NVCC_BIN}" ]; then
        MODE="cross-aarch64"
    else
        MODE="host-sim"
    fi
fi

TARGET_ARCH="aarch64"
CC_BIN="gcc"
CXX_BIN="g++"
CPU_ARCH_FLAG=""
USE_SIM_CUDA=0

case "${MODE}" in
    native-orin)
        CC_BIN="${CC:-gcc}"
        CXX_BIN="${CXX:-g++}"
        if [ "${HOST_ARCH}" = "aarch64" ]; then
            CPU_ARCH_FLAG="-mcpu=cortex-a78ae"
        fi
        TARGET_ARCH="${HOST_ARCH}"
        ;;
    cross-aarch64)
        CC_BIN="${CROSS_PREFIX}gcc"
        CXX_BIN="${CROSS_PREFIX}g++"
        CPU_ARCH_FLAG="-mcpu=cortex-a78ae"
        TARGET_ARCH="aarch64"
        ;;
    host-sim)
        CC_BIN="${CC:-gcc}"
        CXX_BIN="${CXX:-g++}"
        if [ "${HOST_ARCH}" = "aarch64" ]; then
            CPU_ARCH_FLAG="-mcpu=cortex-a78ae"
        fi
        TARGET_ARCH="${HOST_ARCH}"
        USE_SIM_CUDA=1
        ;;
    *)
        echo "ERROR: unsupported --mode ${MODE}" >&2
        exit 2
        ;;
esac

CC_FOUND=0
CXX_FOUND=0
NVCC_FOUND=0
TRT_FOUND=0
command -v "${CC_BIN}" >/dev/null 2>&1 && CC_FOUND=1
command -v "${CXX_BIN}" >/dev/null 2>&1 && CXX_FOUND=1
[ -n "${NVCC_BIN}" ] && NVCC_FOUND=1

if [ -z "${TRT_INC_DIR}" ]; then
    for cand in \
        "${SYSROOT}/usr/include/aarch64-linux-gnu" \
        /usr/include/aarch64-linux-gnu \
        /usr/include/x86_64-linux-gnu \
        /usr/local/tensorrt/include; do
        if [ -n "${cand}" ] && [ -f "${cand}/NvInfer.h" ]; then
            TRT_INC_DIR="${cand}"
            break
        fi
    done
fi
if [ -n "${TRT_INC_DIR}" ] && [ -f "${TRT_INC_DIR}/NvInfer.h" ]; then
    TRT_FOUND=1
    if [ -z "${TRT_LIB_DIR}" ]; then
        TRT_LIB_DIR="${TRT_INC_DIR/include/lib}"
    fi
fi

if [ "${PROBE_ONLY}" -eq 1 ]; then
    "${PYTHON_BIN}" - "${MODE}" "${HOST_ARCH}" "${TARGET_ARCH}" "${CUDA_ARCH}" "${CC_BIN}" "${CC_FOUND}" "${CXX_BIN}" "${CXX_FOUND}" "${NVCC_BIN}" "${NVCC_FOUND}" "${TRT_INC_DIR}" "${TRT_FOUND}" "${SYSROOT}" "${IS_TEGRA}" "${JOBS}" "${OUT_JSON}" <<'PYEOF'
import json
import sys

payload = {
    "framework": "OrinFlow",
    "version": "1.0.0",
    "abi_version": 13,
    "probe_only": True,
    "mode": sys.argv[1],
    "host_arch": sys.argv[2],
    "target_arch": sys.argv[3],
    "cuda_arch": sys.argv[4],
    "cc_bin": sys.argv[5],
    "cc_available": bool(int(sys.argv[6])),
    "cxx_bin": sys.argv[7],
    "cxx_available": bool(int(sys.argv[8])),
    "nvcc_bin": sys.argv[9],
    "nvcc_available": bool(int(sys.argv[10])),
    "trt_include_dir": sys.argv[11],
    "trt_available": bool(int(sys.argv[12])),
    "sysroot": sys.argv[13],
    "is_tegra_host": bool(int(sys.argv[14])),
    "parallel_jobs": int(sys.argv[15]),
    "cmake_toolchain": "cmake/toolchains/jetpack6-orin-aarch64.cmake",
}
text = json.dumps(payload, indent=2)
if sys.argv[16]:
    with open(sys.argv[16], "w", encoding="utf-8") as fh:
        fh.write(text + "\n")
print(text)
PYEOF
    exit 0
fi

if [ "${CC_FOUND}" -eq 0 ] || [ "${CXX_FOUND}" -eq 0 ]; then
    echo "ERROR: required compiler (${CC_BIN} / ${CXX_BIN}) not found for mode=${MODE}." >&2
    exit 127
fi
if [ "${USE_SIM_CUDA}" -eq 0 ] && [ "${NVCC_FOUND}" -eq 0 ]; then
    echo "ERROR: nvcc not found for mode=${MODE}; install JetPack 6 CUDA 12 or use --mode host-sim." >&2
    exit 127
fi

mkdir -p "${PREFIX}/lib/pkgconfig" "${PREFIX}/include/orinflow" "${PREFIX}/include/c_runtime" "${PREFIX}/bin"

SYSROOT_ARGS=()
if [ -n "${SYSROOT}" ]; then
    SYSROOT_ARGS+=("--sysroot=${SYSROOT}")
fi

C_SRCS=("${REPO_ROOT}/tensor_ops/"*.c)
C_OBJS_DIR="$(mktemp -d)"
cleanup_tmp() {
    rm -rf "${C_OBJS_DIR}"
}
trap cleanup_tmp EXIT

c_flags=(-O3 -fno-math-errno -fPIC -Wall -Wextra -fopenmp)
if [ -n "${CPU_ARCH_FLAG}" ]; then
    c_flags+=("${CPU_ARCH_FLAG}")
fi
if [ ${#SYSROOT_ARGS[@]} -gt 0 ]; then
    c_flags+=("${SYSROOT_ARGS[@]}")
fi

c_objs=()
active_jobs=0
pids=()
for csrc in "${C_SRCS[@]}"; do
    bn="$(basename "${csrc}" .c)"
    obj="${C_OBJS_DIR}/${bn}.o"
    c_objs+=("${obj}")
    "${CC_BIN}" "${c_flags[@]}" -c "${csrc}" -o "${obj}" &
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

"${CC_BIN}" -shared -fopenmp "${SYSROOT_ARGS[@]}" "${c_objs[@]}" -o "${PREFIX}/lib/liborinflow.so" -lm -ldl -lpthread
ln -sf "liborinflow.so" "${PREFIX}/lib/tensor_ops.so"

CUDA_BUILD_ARGS=(--force --jobs "${JOBS}" --output "${PREFIX}/lib/tensor_ops_cuda.so")
if [ "${USE_SIM_CUDA}" -eq 1 ]; then
    CUDA_BUILD_ARGS+=(--simulate-host)
    if [ -n "${SYSROOT}" ]; then
        CUDA_BUILD_ARGS+=(--sysroot "${SYSROOT}")
    fi
    CXX="${CXX_BIN}" bash --norc "${REPO_ROOT}/tools/commands/build_cuda_runtime.sh" "${CUDA_BUILD_ARGS[@]}"
else
    CUDA_BUILD_ARGS+=(--arch "${CUDA_ARCH}" --ccbin "${CXX_BIN}")
    if [ -n "${SYSROOT}" ]; then
        CUDA_BUILD_ARGS+=(--sysroot "${SYSROOT}")
    fi
    NVCC="${NVCC_BIN}" bash --norc "${REPO_ROOT}/tools/commands/build_cuda_runtime.sh" "${CUDA_BUILD_ARGS[@]}"
fi

cxx_flags=(-std=c++20 -O3 -Wall -Wextra)
if [ -n "${CPU_ARCH_FLAG}" ]; then
    cxx_flags+=("${CPU_ARCH_FLAG}")
fi
if [ ${#SYSROOT_ARGS[@]} -gt 0 ]; then
    cxx_flags+=("${SYSROOT_ARGS[@]}")
fi

"${CXX_BIN}" "${cxx_flags[@]}" \
    -I"${REPO_ROOT}/include" -I"${REPO_ROOT}/c_runtime" \
    "${REPO_ROOT}/c_runtime/orinflow_cli.cpp" \
    -o "${PREFIX}/bin/orinflow" -ldl -lpthread -lm

"${CXX_BIN}" "${cxx_flags[@]}" \
    -I"${REPO_ROOT}/include" -I"${REPO_ROOT}/c_runtime" \
    "${REPO_ROOT}/c_runtime/otplan_serve_cli.cpp" \
    -o "${PREFIX}/bin/otplan_serve" -ldl -lpthread -lm

TRT_BUILT=0
if [ "${USE_SIM_CUDA}" -eq 0 ] && [ "${TRT_FOUND}" -eq 1 ]; then
    TRT_PLUG_TMP="${C_OBJS_DIR}/trt_plugins"
    "${PYTHON_BIN}" "${REPO_ROOT}/tools/llm_toolkit.py" generate-trt-llm-plugins --output-dir "${TRT_PLUG_TMP}"
    make -C "${TRT_PLUG_TMP}" NVCC="${NVCC_BIN}" CUDA_ARCH="${CUDA_ARCH}" TRT_INC="${TRT_INC_DIR}" TRT_LIB="${TRT_LIB_DIR}"
    cp -f "${TRT_PLUG_TMP}/"*.so "${PREFIX}/lib/" 2>/dev/null || true
    CXX="${CXX_BIN}" TRT_INC="${TRT_INC_DIR}" TRT_LIB="${TRT_LIB_DIR}" \
        bash --norc "${REPO_ROOT}/tools/commands/build_trt_c_shim.sh" --output "${PREFIX}/lib/libot_trt_c_shim.so"
    TRT_BUILT=1
fi

cp -f "${REPO_ROOT}/include/orinflow/orinflow.h" "${PREFIX}/include/orinflow/orinflow.h"
cp -f "${REPO_ROOT}/include/orinflow/orinflow.hpp" "${PREFIX}/include/orinflow/orinflow.hpp"
cp -f "${REPO_ROOT}/c_runtime/"*.h "${REPO_ROOT}/c_runtime/"*.hpp "${PREFIX}/include/c_runtime/"

cat > "${PREFIX}/lib/pkgconfig/orinflow.pc" <<EOF
prefix=${PREFIX}
exec_prefix=\${prefix}
libdir=\${prefix}/lib
includedir=\${prefix}/include

Name: OrinFlow
Description: OrinFlow 1.0 Jetson Orin JetPack 6 sm_87 C99/C++20/CUDA/TensorRT Inference SDK
Version: 1.0.0
Libs: -L\${libdir} -lorinflow -ldl -lm -lpthread
Cflags: -I\${includedir}
EOF

cat > "${PREFIX}/bin/jetson_orin_preflight.sh" <<'EOF'
#!/usr/bin/env bash
set -euo pipefail
APPLY_CLOCKS=0
if [ "${1:-}" = "--lock-clocks" ]; then
    APPLY_CLOCKS=1
fi
L4T_STR="non-tegra-linux"
if [ -f /etc/nv_tegra_release ]; then
    L4T_STR="$(head -n 1 /etc/nv_tegra_release | tr -d '\r\n')"
fi
MEM_TOTAL_KB="$(awk '/^MemTotal:/ {print $2}' /proc/meminfo 2>/dev/null || echo 0)"
MEM_AVAIL_KB="$(awk '/^MemAvailable:/ {print $2}' /proc/meminfo 2>/dev/null || echo 0)"
CMA_FREE_KB="$(awk '/^CmaFree:/ {print $2}' /proc/meminfo 2>/dev/null || echo 0)"
GPU_CUR_HZ=0
for gf in /sys/devices/platform/17000000.ga10b/devfreq/17000000.ga10b/cur_freq /sys/class/devfreq/17000000.ga10b/cur_freq; do
    if [ -r "${gf}" ]; then
        GPU_CUR_HZ="$(cat "${gf}")"
        break
    fi
done
if [ "${APPLY_CLOCKS}" -eq 1 ]; then
    if command -v nvpmodel >/dev/null 2>&1; then
        nvpmodel -m 0 || true
    fi
    if command -v jetson_clocks >/dev/null 2>&1; then
        jetson_clocks || true
    fi
fi
printf '{"l4t_release":"%s","mem_total_kb":%s,"mem_available_kb":%s,"cma_free_kb":%s,"gpu_cur_freq_raw":%s}\n' \
    "${L4T_STR}" "${MEM_TOTAL_KB:-0}" "${MEM_AVAIL_KB:-0}" "${CMA_FREE_KB:-0}" "${GPU_CUR_HZ:-0}"
EOF
chmod +x "${PREFIX}/bin/jetson_orin_preflight.sh"

MANIFEST_PATH="${PREFIX}/jetpack6_build_manifest.json"
"${PYTHON_BIN}" - "${PREFIX}" "${MODE}" "${HOST_ARCH}" "${TARGET_ARCH}" "${CUDA_ARCH}" "${CC_BIN}" "${CXX_BIN}" "${NVCC_BIN}" "${TRT_BUILT}" "${MANIFEST_PATH}" "${OUT_JSON}" <<'PYEOF'
import hashlib
import json
from pathlib import Path
import sys
import time

prefix = Path(sys.argv[1]).resolve()
artifacts = []
for rel in [
    "lib/liborinflow.so",
    "lib/tensor_ops_cuda.so",
    "bin/orinflow",
    "bin/otplan_serve",
    "bin/jetson_orin_preflight.sh",
    "include/orinflow/orinflow.h",
    "include/orinflow/orinflow.hpp",
    "lib/pkgconfig/orinflow.pc",
]:
    fp = prefix / rel
    if fp.exists():
        h = hashlib.sha256(fp.read_bytes()).hexdigest()
        artifacts.append({"path": rel, "bytes": fp.stat().st_size, "sha256": h})

manifest = {
    "framework": "OrinFlow",
    "version": "1.0.0",
    "abi_version": 13,
    "jetpack_target": "JetPack 6 (L4T R36.x / CUDA 12 / TensorRT 10)",
    "build_mode": sys.argv[2],
    "host_arch": sys.argv[3],
    "target_arch": sys.argv[4],
    "cuda_arch": sys.argv[5],
    "c_compiler": sys.argv[6],
    "cxx_compiler": sys.argv[7],
    "nvcc_compiler": sys.argv[8],
    "tensorrt_plugins_built": bool(int(sys.argv[9])),
    "prefix": str(prefix),
    "built_at_unix": int(time.time()),
    "artifacts": artifacts,
}
text = json.dumps(manifest, indent=2)
Path(sys.argv[10]).write_text(text + "\n", encoding="utf-8")
if sys.argv[11]:
    Path(sys.argv[11]).write_text(text + "\n", encoding="utf-8")
print(text)
PYEOF

if [ -n "${TARBALL}" ]; then
    mkdir -p "$(dirname "${TARBALL}")"
    tar -czf "${TARBALL}" -C "$(dirname "${PREFIX}")" "$(basename "${PREFIX}")"
fi
