#!/usr/bin/env bash
set -euo pipefail

if [ "$#" -lt 1 ]; then
    echo "Usage: $0 input.pdb [checkpoint.pt]" >&2
    exit 1
fi

PDB_FILE="$(readlink -f "$1")"
CKPT="${2:-${CKPT:-}}"

if [ ! -f "${PDB_FILE}" ]; then
    echo "ERROR: PDB input not found: ${PDB_FILE}" >&2
    exit 1
fi
if [ "${PDB_FILE##*.}" != "pdb" ]; then
    echo "ERROR: input must be a .pdb file: ${PDB_FILE}" >&2
    exit 1
fi
if [ -z "${CKPT}" ]; then
    echo "ERROR: provide checkpoint.pt as the second argument or set CKPT" >&2
    exit 1
fi

CKPT="$(readlink -f "${CKPT}")"
if [ ! -f "${CKPT}" ]; then
    echo "ERROR: checkpoint not found: ${CKPT}" >&2
    exit 1
fi

cd "$(dirname "$0")"
SYSTEM_FILE="$(basename "${PDB_FILE}")"
SYSTEM_NAME="${SYSTEM_FILE%.pdb}"
RUN_DATETIME="$(date +%Y%m%d_%H%M%S)"
OUTPUT_DIR="./outputs/${SYSTEM_NAME}_${RUN_DATETIME}"

mkdir -p "${OUTPUT_DIR}"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export PYTHONPATH="${PYTHONPATH:-}:$(pwd)"
export PROTENIX_ROOT_DIR="${PROTENIX_ROOT_DIR:-${ROOT}/pdb}"
export TRIANGLE_ATTENTION="${TRIANGLE_ATTENTION:-cuequivariance}"
export TRIANGLE_MULTIPLICATIVE="${TRIANGLE_MULTIPLICATIVE:-cuequivariance}"

echo "Input PDB: ${PDB_FILE}"
echo "Checkpoint: ${CKPT}"
echo "Output directory: ${OUTPUT_DIR}"

python3 ./runner/inference.py \
    --input_file "${PDB_FILE}" \
    --seeds "${SEED:-42}" \
    --model_name "protenix-v2" \
    --load_checkpoint_path "${CKPT}" \
    --dump_dir "${OUTPUT_DIR}" \
    --flat_output_dir true \
    --dtype bf16 \
    --total_len "${TOTAL_LEN:-101}" \
    --time_interval "${TIME_INTERVAL:-1}" \
    --model.N_cycle 10 \
    --model.diffusion_module.beta 0.5 \
    --sample_diffusion.N_sample 1 \
    --sample_diffusion.N_step "${N_STEP:-20}" \
    --infer_setting.sample_diffusion_chunk_size 1 \
    --enable_diffusion_shared_vars_cache true \
    --enable_efficient_fusion false \
    --train_crop_size 4096 \
    --eval_crop_size 4096 \
    --mc_dropout_apply_rate 0 \
    --W_H "${W_H:-50}" \
    --block_size 10 \
    --triangle_attention "${TRIANGLE_ATTENTION}" \
    --triangle_multiplicative "${TRIANGLE_MULTIPLICATIVE}" \
    --data.train_sets inference \
    --data.train_sampler.train_sample_weights 1.0 \
    --data.test_sets inference \
    --data.num_dl_workers 0

echo "Trajectory output written under ${OUTPUT_DIR}"
