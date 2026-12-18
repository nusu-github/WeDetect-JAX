#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PJRT_INC="${PJRT_INCLUDE_DIR:-${SCRIPT_DIR}/include}"
g++ -std=c++20 -O3 -fopenmp -Wall -Wextra \
  -I"${PJRT_INC}" \
  -I"${SCRIPT_DIR}" \
  "${SCRIPT_DIR}/wedetect_pjrt_runner.cpp" \
  -ljpeg -lpng -ldl -o "${SCRIPT_DIR}/wedetect_pjrt_runner"
echo "[BUILD] Built ${SCRIPT_DIR}/wedetect_pjrt_runner (zero Python/TensorFlow dependencies)"
