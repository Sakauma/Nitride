#!/usr/bin/env bash
set -euo pipefail
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
CXX="${CXX:-g++}"
CXX_STD="${CXX_STD:--std=c++20}"
OUT_PATH="${ROOT_DIR}/orinflow_cli"
while [[ $# -gt 0 ]]; do
    case "$1" in
        --output|-o) OUT_PATH="$2"; shift 2 ;;
        *) shift ;;
    esac
done
ARCH_FLAGS=()
if [ "$(uname -m 2>/dev/null || echo unknown)" = "aarch64" ]; then
    if [ -f /proc/device-tree/compatible ] && tr '\0' '\n' </proc/device-tree/compatible 2>/dev/null | grep -qi "tegra234"; then
        ARCH_FLAGS+=("-mcpu=cortex-a78ae")
    fi
fi
"${CXX}" ${CXX_STD} -O3 -Wall -Wextra -Werror "${ARCH_FLAGS[@]}" \
    -I"${ROOT_DIR}/include" -I"${ROOT_DIR}/c_runtime" \
    "${ROOT_DIR}/c_runtime/orinflow_cli.cpp" \
    -ldl -lpthread -lm -o "${OUT_PATH}"
