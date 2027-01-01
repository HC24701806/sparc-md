#!/usr/bin/env bash
# Run the single-GPU ATLAS encoder and its CPU MSA workers.
set -euo pipefail
: "${ROOT:?Set ROOT to your data directory}"
export ROOT="$(realpath "$ROOT")"
export ATLAS_ROOT="${ATLAS_ROOT:-${ROOT}/ATLAS}"
export PROTENIX_ROOT_DIR="${PROTENIX_ROOT_DIR:-${ROOT}/pdb}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export LAYERNORM_TYPE=torch
export TRIANGLE_ATTENTION=cuequivariance
export TRIANGLE_MULTIPLICATIVE=cuequivariance
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

cd "$(dirname "$0")/../.."
export PYTHONPATH="$PWD/sparcmd${PYTHONPATH:+:$PYTHONPATH}"
if [[ "${1:-}" != "--help" ]]; then
    if [[ "$CUDA_VISIBLE_DEVICES" == *,* ]]; then
        echo "Select one GPU with CUDA_VISIBLE_DEVICES" >&2
        exit 1
    fi
    nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-gpu=memory.total --format=csv,noheader,nounits >/dev/null
fi
exec python3 sparcmd/scripts/ops/encode_adaptive.py atlas \
    --max-workers "${ENCODE_MAX_WORKERS:-48}" \
    --target-memory "${ENCODE_TARGET_MEMORY:-0.80}" "$@"
