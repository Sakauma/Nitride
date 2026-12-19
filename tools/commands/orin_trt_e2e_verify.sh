#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
PYTHON_BIN="${PYTHON:-python3}"
SIM_MODE=0
MODEL_DIR=""
OUT_JSON=""

while [[ $# -gt 0 ]]; do
    case "$1" in
        --simulate-host)
            SIM_MODE=1
            shift
            ;;
        --model-dir)
            MODEL_DIR="$2"
            shift 2
            ;;
        --output-json)
            OUT_JSON="$2"
            shift 2
            ;;
        *)
            echo "Unknown argument: $1" >&2
            exit 2
            ;;
    esac
done

TMP_BUILD="$(mktemp -d)"
cleanup() {
    rm -rf "${TMP_BUILD}"
}
trap cleanup EXIT

make -C "${REPO_ROOT}" -s

CUDA_SO="${TMP_BUILD}/tensor_ops_cuda.so"
if [[ "${SIM_MODE}" -eq 1 ]] || ! command -v nvcc >/dev/null 2>&1; then
    bash --norc "${REPO_ROOT}/tools/commands/build_cuda_runtime.sh" --simulate-host --output "${CUDA_SO}"
else
    bash --norc "${REPO_ROOT}/tools/commands/build_cuda_runtime.sh" --output "${CUDA_SO}"
    TRT_INC_DIR="${TRT_INC:-}"
    if [[ -z "${TRT_INC_DIR}" ]]; then
        for cand in /usr/include/aarch64-linux-gnu /usr/include/x86_64-linux-gnu /usr/local/tensorrt/include; do
            if [[ -f "${cand}/NvInfer.h" ]]; then
                TRT_INC_DIR="${cand}"
                break
            fi
        done
    fi
    if [[ -n "${TRT_INC_DIR}" ]] && [[ -f "${TRT_INC_DIR}/NvInfer.h" ]]; then
        TRT_LIB_DIR="${TRT_LIB:-${TRT_INC_DIR/include/lib}}"
        "${PYTHON_BIN}" "${REPO_ROOT}/tools/llm_toolkit.py" generate-trt-llm-plugins --output-dir "${TMP_BUILD}/trt_plugins"
        make -C "${TMP_BUILD}/trt_plugins" TRT_INC="${TRT_INC_DIR}" TRT_LIB="${TRT_LIB_DIR}"
        TRT_INC="${TRT_INC_DIR}" TRT_LIB="${TRT_LIB_DIR}" bash --norc "${REPO_ROOT}/tools/commands/build_trt_c_shim.sh" --output "${TMP_BUILD}/libot_trt_c_shim.so"
    fi
fi

bash --norc "${REPO_ROOT}/tools/commands/build_chat_runner.sh" --output "${TMP_BUILD}/otplan_chat"

CMD=("${PYTHON_BIN}" "${REPO_ROOT}/tools/orin_e2e_bench.py" --cuda-lib "${CUDA_SO}")
if [[ -n "${MODEL_DIR}" ]]; then
    CMD+=(--model-dir "${MODEL_DIR}")
fi
if [[ -n "${OUT_JSON}" ]]; then
    CMD+=(--output-json "${OUT_JSON}")
fi
"${CMD[@]}"
