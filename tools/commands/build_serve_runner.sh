#!/usr/bin/env bash

set -euo pipefail

SCRIPT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
CXX="${CXX:-g++}"
OUTPUT="${OUTPUT:-${SCRIPT_ROOT}/otplan_serve}"

while [ "$#" -gt 0 ]; do
    case "$1" in
        --output)
            OUTPUT="$2"
            shift 2
            ;;
        *)
            echo "ERROR: unknown argument: $1" >&2
            exit 2
            ;;
    esac
done

ARCH_FLAGS=()
if [ "$(uname -m 2>/dev/null || echo unknown)" = "aarch64" ]; then
    if [ -f /proc/device-tree/compatible ] && tr '\0' '\n' </proc/device-tree/compatible 2>/dev/null | grep -qi "tegra234"; then
        ARCH_FLAGS+=("-mcpu=cortex-a78ae")
    fi
fi

mkdir -p "$(dirname "${OUTPUT}")"
"${CXX}" -std=c++20 -O3 -Wall -Wextra "${ARCH_FLAGS[@]}" \
    -I"${SCRIPT_ROOT}/c_runtime" \
    "${SCRIPT_ROOT}/c_runtime/otplan_serve_cli.cpp" \
    -o "${OUTPUT}" -ldl -lpthread -lm
echo "Built standalone zero-Python C++20 OpenAI HTTP/SSE server: ${OUTPUT}"
