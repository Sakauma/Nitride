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

resolve_abs_path() {
    local target="$1"
    if command -v readlink >/dev/null 2>&1; then
        readlink -f "${target}" 2>/dev/null || printf '%s' "${target}"
    else
        printf '%s' "${target}"
    fi
}

resolve_executable() {
    local spec="$1"
    if [ -f "${spec}" ] && [ -x "${spec}" ]; then
        printf '%s' "${spec}"
        return 0
    fi
    if command -v "${spec}" >/dev/null 2>&1; then
        command -v "${spec}"
        return 0
    fi
    return 1
}

resolve_nvcc() {
    if resolve_executable "${NVCC}" >/dev/null 2>&1; then
        resolve_executable "${NVCC}"
        return 0
    fi
    shopt -s nullglob
    local candidate
    for candidate in /usr/local/cuda/bin/nvcc /usr/local/cuda-*/bin/nvcc; do
        if [ -x "${candidate}" ]; then
            echo "${candidate}"
            return 0
        fi
    done
    return 1
}

resolve_host_compiler() {
    local spec="$1"
    if [ -n "${spec}" ]; then
        if [ -d "${spec}" ]; then
            if [ -f "${spec}/g++" ] && [ -x "${spec}/g++" ]; then
                printf '%s' "${spec}/g++"
                return 0
            elif [ -f "${spec}/gcc" ] && [ -x "${spec}/gcc" ]; then
                printf '%s' "${spec}/gcc"
                return 0
            fi
            return 1
        fi
        resolve_executable "${spec}"
        return $?
    fi
    resolve_executable "g++"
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
        local cap
        cap="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -n 1 | tr -d ' .' || true)"
        if [ -n "${cap}" ]; then
            echo "sm_${cap}"
            return 0
        fi
    fi
    return 1
}

file_cksum_sig() {
    local target="$1"
    cksum "${target}" 2>/dev/null | awk '{print $1 " " $2}'
}

shopt -s nullglob
raw_cu_files=("${CUDA_RT_DIR}"/*.cu)
raw_cuh_files=("${CUDA_RT_DIR}"/*.cuh)
if [ ${#raw_cu_files[@]} -eq 0 ]; then
    echo "ERROR: no .cu sources found in ${CUDA_RT_DIR}" >&2
    exit 1
fi

cu_files=()
while IFS= read -r f; do
    [ -n "${f}" ] && cu_files+=("${f}")
done < <(printf '%s\n' "${raw_cu_files[@]}" | LC_ALL=C sort)

cuh_files=()
if [ ${#raw_cuh_files[@]} -gt 0 ]; then
    while IFS= read -r f; do
        [ -n "${f}" ] && cuh_files+=("${f}")
    done < <(printf '%s\n' "${raw_cuh_files[@]}" | LC_ALL=C sort)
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

# Collect all direct and transitive local quoted #include "..." dependencies
# (covers cuda_runtime/*.{cu,cuh}, ../tensor_ops/tensor_ops.h, ../tensor_ops/tensor_ops_bpe.c,
#  and indirect headers such as tensor_ops/internal/otbpe_pretok.h).
TRANSITIVE_DEPS=()
collect_transitive_deps() {
    local -a queue=()
    local -a collected=()
    local f real inc base_dir cand
    local seen=$'\n'

    for f in "${cu_files[@]}" "${cuh_files[@]}"; do
        [ -f "${f}" ] || continue
        real="$(resolve_abs_path "${f}")"
        case "${seen}" in
            *$'\n'"${real}"$'\n'*) ;;
            *)
                seen+="${real}"$'\n'
                queue+=("${real}")
                collected+=("${real}")
                ;;
        esac
    done

    local idx=0
    while [ "${idx}" -lt "${#queue[@]}" ]; do
        f="${queue[${idx}]}"
        idx=$((idx + 1))
        base_dir="$(dirname "${f}")"
        while IFS= read -r inc; do
            [ -n "${inc}" ] || continue
            cand=""
            if [ -f "${base_dir}/${inc}" ]; then
                cand="${base_dir}/${inc}"
            elif [ -f "${CUDA_RT_DIR}/${inc}" ]; then
                cand="${CUDA_RT_DIR}/${inc}"
            elif [ -f "${SCRIPT_ROOT}/${inc}" ]; then
                cand="${SCRIPT_ROOT}/${inc}"
            fi
            if [ -n "${cand}" ]; then
                real="$(resolve_abs_path "${cand}")"
                case "${seen}" in
                    *$'\n'"${real}"$'\n'*) ;;
                    *)
                        seen+="${real}"$'\n'
                        queue+=("${real}")
                        collected+=("${real}")
                        ;;
                esac
            fi
        done < <(sed -n -E 's/^[[:space:]]*#[[:space:]]*include[[:space:]]*"([^"]+)".*/\1/p' "${f}")
    done

    TRANSITIVE_DEPS=()
    while IFS= read -r f; do
        [ -n "${f}" ] && TRANSITIVE_DEPS+=("${f}")
    done < <(printf '%s\n' "${collected[@]}" | LC_ALL=C sort -u)
}

collect_transitive_deps

SCRIPT_SELF_REAL="$(resolve_abs_path "${BASH_SOURCE[0]}")"
SCRIPT_CKSUM="$(file_cksum_sig "${SCRIPT_SELF_REAL}")"
DEPS_CKSUM="$(cksum "${TRANSITIVE_DEPS[@]}")"

# Resolve effective mode, compilers, architecture, and compile/link arguments BEFORE cache check.
CAN_REUSE_CACHE=1
MODE_NAME=""
EFFECTIVE_ARCH=""
CXX_BIN=""
NVCC_BIN=""
HOST_CC_BIN=""
HOST_CC_REAL=""
host_flags=()
link_flags=()
nvcc_args=()
link_nvcc=()
CONFIG_FINGERPRINT=""

if [ "${SIMULATE_HOST}" -eq 1 ]; then
    MODE_NAME="simulate-host"
    EFFECTIVE_ARCH="host-sim"
    if ! CXX_BIN="$(resolve_executable "${CXX}")"; then
        echo "ERROR: host C++ compiler not found: ${CXX}" >&2
        exit 127
    fi
    CXX_REAL="$(resolve_abs_path "${CXX_BIN}")"
    CXX_CKSUM="$(file_cksum_sig "${CXX_REAL}")"
    CXX_VERSION="$("${CXX_BIN}" --version 2>&1 || true)"
    host_flags=(-x c++ -std=c++20 -O3 -fPIC -Wall -Wextra -DONNX_CUDA_SIMULATE_DEVICE)
    link_flags=(-shared)
    if [ -n "${SYSROOT}" ]; then
        host_flags+=("--sysroot=${SYSROOT}")
        link_flags+=("--sysroot=${SYSROOT}")
    fi
    CONFIG_FINGERPRINT="format=2
mode=${MODE_NAME}
cuda_arch=${EFFECTIVE_ARCH}
sysroot=${SYSROOT}
cxx_real=${CXX_REAL}
cxx_cksum=${CXX_CKSUM}
cxx_version=${CXX_VERSION}
compile_args=${host_flags[*]}
link_args=${link_flags[*]}
script_cksum=${SCRIPT_CKSUM}
deps_cksum=${DEPS_CKSUM}"
else
    MODE_NAME="cuda"
    if ! NVCC_BIN="$(resolve_nvcc)"; then
        echo "ERROR: nvcc not found. Install CUDA toolkit, set NVCC=/path/to/nvcc, or pass --simulate-host for CPU simulation." >&2
        exit 127
    fi
    NVCC_REAL="$(resolve_abs_path "${NVCC_BIN}")"
    NVCC_CKSUM="$(file_cksum_sig "${NVCC_REAL}")"
    NVCC_VERSION="$("${NVCC_BIN}" --version 2>&1 || true)"

    if [ -z "${CUDA_ARCH}" ]; then
        CUDA_ARCH="$(detect_cuda_arch || true)"
    fi
    EFFECTIVE_ARCH="${CUDA_ARCH}"

    HOST_CC_CKSUM="unknown"
    HOST_CC_VERSION="unknown"
    HOST_CC_REAL="unknown"
    EFFECTIVE_HOST_CC_SPEC="${CCBIN:-${NVCC_CCBIN:-}}"
    HOST_CC_ENV_OVERRIDE=0
    case " ${NVCC_PREPEND_FLAGS:-} ${NVCC_APPEND_FLAGS:-} " in
        *" -ccbin"*|*" --compiler-bindir"*)
            HOST_CC_ENV_OVERRIDE=1
            CAN_REUSE_CACHE=0
            ;;
    esac
    if [ "${HOST_CC_ENV_OVERRIDE}" -eq 0 ]; then
        if HOST_CC_BIN="$(resolve_host_compiler "${EFFECTIVE_HOST_CC_SPEC}")"; then
            HOST_CC_REAL="$(resolve_abs_path "${HOST_CC_BIN}")"
            if [ -f "${HOST_CC_REAL}" ]; then
                HOST_CC_CKSUM="$(file_cksum_sig "${HOST_CC_REAL}")"
                HOST_CC_VERSION="$("${HOST_CC_BIN}" --version 2>&1 || true)"
            else
                HOST_CC_REAL="unknown"
                HOST_CC_CKSUM="unknown"
            fi
        fi
        if [ "${HOST_CC_REAL}" = "unknown" ] || [ -z "${HOST_CC_CKSUM}" ] || [ "${HOST_CC_CKSUM}" = "unknown" ]; then
            CAN_REUSE_CACHE=0
        fi
    fi

    nvcc_args=(-std=c++20 -O3 --expt-relaxed-constexpr -Xcompiler -fPIC)
    link_nvcc=(-shared)
    if [ -n "${EFFECTIVE_ARCH}" ]; then
        nvcc_args+=("-arch=${EFFECTIVE_ARCH}")
        link_nvcc+=("-arch=${EFFECTIVE_ARCH}")
    fi
    if [ -n "${CCBIN}" ]; then
        nvcc_args+=("-ccbin" "${CCBIN}")
        link_nvcc+=("-ccbin" "${CCBIN}")
    fi
    if [ -n "${SYSROOT}" ]; then
        nvcc_args+=("-Xcompiler" "--sysroot=${SYSROOT}")
        link_nvcc+=("-Xcompiler" "--sysroot=${SYSROOT}")
    fi

    CONFIG_FINGERPRINT="format=2
mode=${MODE_NAME}
cuda_arch=${EFFECTIVE_ARCH}
sysroot=${SYSROOT}
nvcc_real=${NVCC_REAL}
nvcc_cksum=${NVCC_CKSUM}
nvcc_version=${NVCC_VERSION}
host_cc_real=${HOST_CC_REAL}
host_cc_cksum=${HOST_CC_CKSUM}
host_cc_version=${HOST_CC_VERSION}
nvcc_ccbin=${NVCC_CCBIN:-}
nvcc_prepend_flags=${NVCC_PREPEND_FLAGS:-}
nvcc_append_flags=${NVCC_APPEND_FLAGS:-}
compile_args=${nvcc_args[*]}
link_args=${link_nvcc[*]}
script_cksum=${SCRIPT_CKSUM}
deps_cksum=${DEPS_CKSUM}"
fi

OUT_DIR="$(dirname "${OUTPUT}")"
OUT_BASE="$(basename "${OUTPUT}")"
mkdir -p "${OUT_DIR}"
IDENTITY_FILE="${OUT_DIR}/.${OUT_BASE}.build-id"
LOCK_FILE="${OUT_DIR}/.${OUT_BASE}.lock"

# Single-writer contract per OUTPUT path (serialized via flock when available).
if command -v flock >/dev/null 2>&1; then
    exec 9>"${LOCK_FILE}"
    flock 9
fi

if [ "${CAN_REUSE_CACHE}" -eq 0 ]; then
    if [ "${HOST_CC_ENV_OVERRIDE:-0}" -eq 1 ]; then
        echo "Skipping cache reuse: host compiler overridden via NVCC_PREPEND_FLAGS/NVCC_APPEND_FLAGS."
    else
        echo "Skipping cache reuse: effective host compiler could not be resolved (ccbin=${EFFECTIVE_HOST_CC_SPEC:-<default g++>})."
    fi
fi

if [ "${FORCE}" -eq 0 ] && [ "${CAN_REUSE_CACHE}" -eq 1 ] && [ -s "${OUTPUT}" ] && [ -f "${IDENTITY_FILE}" ]; then
    CUR_ARTIFACT_SIG="$(file_cksum_sig "${OUTPUT}" || true)"
    if [ -n "${CUR_ARTIFACT_SIG}" ]; then
        EXPECTED_IDENTITY="artifact_cksum=${CUR_ARTIFACT_SIG}
${CONFIG_FINGERPRINT}"
        # Freshness is bound to content: deps_cksum covers every direct and transitive dependency
        # (path + CRC + size) and script_cksum covers this script, so mtime is not consulted
        # (mtime can be older after tar/cp -p restores, or skewed by coarse clocks).
        if printf '%s\n' "${EXPECTED_IDENTITY}" | cmp -s - "${IDENTITY_FILE}"; then
            echo "Online CUDA runtime library is fresh: ${OUTPUT}"
            exit 0
        fi
    fi
fi

# Invalidate previous sidecar identity before rebuilding so failures never leave stale cache hits.
rm -f "${IDENTITY_FILE}"

OBJ_TMP="$(mktemp -d)"
OUT_TMP="$(mktemp --suffix=.so "${OUT_DIR}/.${OUT_BASE}.tmp.XXXXXX")"
ID_TMP="$(mktemp "${OUT_DIR}/.${OUT_BASE}.idtmp.XXXXXX")"
cleanup_tmp() {
    rm -rf "${OBJ_TMP}" "${OUT_TMP}" "${ID_TMP}"
}
trap cleanup_tmp EXIT

wait_for_pids() {
    local rc=0
    local p
    for p in "$@"; do
        if ! wait "${p}"; then
            rc=1
        fi
    done
    return "${rc}"
}

if [ "${SIMULATE_HOST}" -eq 1 ]; then
    echo "Compiling ${#cu_files[@]} CUDA runtime source(s) [mode=${MODE_NAME}, cxx=${CXX_BIN}, flags=${host_flags[*]}] -> ${OUTPUT}"
    obj_list=()
    active_jobs=0
    pids=()
    compile_failed=0
    for src in "${cu_files[@]}"; do
        base="$(basename "${src}" .cu)"
        obj="${OBJ_TMP}/${base}.o"
        obj_list+=("${obj}")
        "${CXX_BIN}" "${host_flags[@]}" -c "${src}" -o "${obj}" &
        pids+=("$!")
        active_jobs=$((active_jobs + 1))
        if [ "${active_jobs}" -ge "${JOBS}" ]; then
            if ! wait "${pids[0]}"; then
                compile_failed=1
            fi
            pids=("${pids[@]:1}")
            active_jobs=$((active_jobs - 1))
            if [ "${compile_failed}" -ne 0 ]; then
                break
            fi
        fi
    done
    if ! wait_for_pids "${pids[@]}"; then
        compile_failed=1
    fi
    if [ "${compile_failed}" -ne 0 ]; then
        echo "ERROR: host-simulated CUDA runtime compilation failed." >&2
        exit 1
    fi
    echo "Linking host-simulated online CUDA runtime library [mode=${MODE_NAME}, cxx=${CXX_BIN}, link_flags=${link_flags[*]}] -> ${OUTPUT}"
    "${CXX_BIN}" "${link_flags[@]}" "${obj_list[@]}" -o "${OUT_TMP}" -lm -lpthread -ldl
    if [ ! -s "${OUT_TMP}" ]; then
        echo "ERROR: linker produced empty output: ${OUT_TMP}" >&2
        exit 1
    fi
    NEW_ARTIFACT_SIG="$(file_cksum_sig "${OUT_TMP}")"
    printf 'artifact_cksum=%s\n%s\n' "${NEW_ARTIFACT_SIG}" "${CONFIG_FINGERPRINT}" > "${ID_TMP}"
    chmod 0755 "${OUT_TMP}"
    chmod 0644 "${ID_TMP}"
    mv -f "${OUT_TMP}" "${OUTPUT}"
    mv -f "${ID_TMP}" "${IDENTITY_FILE}"
    echo "Built host-simulated online CUDA runtime library: ${OUTPUT} (mode=${MODE_NAME}, cxx=${CXX_BIN})"
    exit 0
fi

echo "Compiling ${#cu_files[@]} CUDA runtime source(s) [mode=${MODE_NAME}, arch=${EFFECTIVE_ARCH:-default}, nvcc=${NVCC_BIN}, host_cc=${HOST_CC_REAL}, args=${nvcc_args[*]}] -> ${OUTPUT}"
obj_list=()
active_jobs=0
pids=()
compile_failed=0
for src in "${cu_files[@]}"; do
    base="$(basename "${src}" .cu)"
    obj="${OBJ_TMP}/${base}.o"
    obj_list+=("${obj}")
    "${NVCC_BIN}" "${nvcc_args[@]}" -c "${src}" -o "${obj}" &
    pids+=("$!")
    active_jobs=$((active_jobs + 1))
    if [ "${active_jobs}" -ge "${JOBS}" ]; then
        if ! wait "${pids[0]}"; then
            compile_failed=1
        fi
        pids=("${pids[@]:1}")
        active_jobs=$((active_jobs - 1))
        if [ "${compile_failed}" -ne 0 ]; then
            break
        fi
    fi
done
if ! wait_for_pids "${pids[@]}"; then
    compile_failed=1
fi
if [ "${compile_failed}" -ne 0 ]; then
    echo "ERROR: CUDA runtime compilation failed." >&2
    exit 1
fi

echo "Linking online CUDA runtime library [mode=${MODE_NAME}, arch=${EFFECTIVE_ARCH:-default}, nvcc=${NVCC_BIN}, link_args=${link_nvcc[*]}] -> ${OUTPUT}"
"${NVCC_BIN}" "${link_nvcc[@]}" "${obj_list[@]}" -o "${OUT_TMP}" -ldl -lpthread -lm
if [ ! -s "${OUT_TMP}" ]; then
    echo "ERROR: linker produced empty output: ${OUT_TMP}" >&2
    exit 1
fi
NEW_ARTIFACT_SIG="$(file_cksum_sig "${OUT_TMP}")"
printf 'artifact_cksum=%s\n%s\n' "${NEW_ARTIFACT_SIG}" "${CONFIG_FINGERPRINT}" > "${ID_TMP}"
chmod 0755 "${OUT_TMP}"
mv -f "${OUT_TMP}" "${OUTPUT}"
if [ "${CAN_REUSE_CACHE}" -eq 1 ]; then
    chmod 0644 "${ID_TMP}"
    mv -f "${ID_TMP}" "${IDENTITY_FILE}"
fi
echo "Built online CUDA runtime library: ${OUTPUT} (mode=${MODE_NAME}, arch=${EFFECTIVE_ARCH:-default}, nvcc=${NVCC_BIN}, host_cc=${HOST_CC_REAL})"
