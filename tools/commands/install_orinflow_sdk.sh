#!/usr/bin/env bash
set -euo pipefail
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PREFIX="${1:-/usr/local}"
mkdir -p "${PREFIX}/lib/pkgconfig" "${PREFIX}/include/orinflow" "${PREFIX}/include/c_runtime" "${PREFIX}/bin"
if [[ ! -f "${ROOT_DIR}/tensor_ops.so" ]]; then
    make -C "${ROOT_DIR}" tensor_ops.so
fi
cp -f "${ROOT_DIR}/tensor_ops.so" "${PREFIX}/lib/liborinflow.so"
ln -sf "${PREFIX}/lib/liborinflow.so" "${PREFIX}/lib/tensor_ops.so"
cp -f "${ROOT_DIR}/include/orinflow/orinflow.h" "${PREFIX}/include/orinflow/orinflow.h"
cp -f "${ROOT_DIR}/include/orinflow/orinflow.hpp" "${PREFIX}/include/orinflow/orinflow.hpp"
cp -f "${ROOT_DIR}/c_runtime/"*.h "${ROOT_DIR}/c_runtime/"*.hpp "${PREFIX}/include/c_runtime/"
bash --norc "${ROOT_DIR}/tools/commands/build_orinflow_cli.sh" --output "${PREFIX}/bin/orinflow"
cat > "${PREFIX}/lib/pkgconfig/orinflow.pc" <<EOF
prefix=${PREFIX}
exec_prefix=\${prefix}
libdir=\${prefix}/lib
includedir=\${prefix}/include

Name: OrinFlow
Description: OrinFlow Edge Hybrid C/CUDA/TensorRT Inference Framework
Version: 1.0.0
Libs: -L\${libdir} -lorinflow -ldl -lm -lpthread
Cflags: -I\${includedir}
EOF
