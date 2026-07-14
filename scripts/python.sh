#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src:$PWD/.runtime${PYTHONPATH:+:$PYTHONPATH}"
export MPLCONFIGDIR="$PWD/.runtime/matplotlib"
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export HF_HOME="$PWD/.runtime/huggingface"
export TOKENIZERS_PARALLELISM=false
export CUBLAS_WORKSPACE_CONFIG=:4096:8
exec "${BRIDGEBENCH_PYTHON:-/home/zircon/miniforge3/envs/gpu-test/bin/python}" "$@"
