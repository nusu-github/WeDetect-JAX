#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PJRT_INC="$(python3 -c 'import tensorflow as tf; print(tf.sysconfig.get_include())')"
g++ -std=c++20 -O3 -Wall -Wextra \
  -I"${PJRT_INC}" \
  "${SCRIPT_DIR}/wedetect_pjrt_runner.cpp" \
  -ldl -o "${SCRIPT_DIR}/wedetect_pjrt_runner"
echo "[BUILD] Built ${SCRIPT_DIR}/wedetect_pjrt_runner"
