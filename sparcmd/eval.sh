#!/usr/bin/env bash
set -euo pipefail

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
export PROTENIX_ROOT_DIR="${PROTENIX_ROOT_DIR:-${ROOT}/pdb}"
export TRIANGLE_ATTENTION="deepspeed"
export TRIANGLE_MULTIPLICATIVE="cuequivariance"
export LAYERNORM_TYPE="fast_layernorm"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"

if [[ -n "${CKPT:-}" && "$CKPT" != /* && -f "$CKPT" ]]; then
    CKPT="$PWD/$CKPT"
fi

cd "$(dirname "$0")"
export PYTHONPATH="${PYTHONPATH:-}:$(pwd)"

if [ -z "${CKPT:-}" ] || [ ! -f "${CKPT}" ]; then
    echo "ERROR: no checkpoint found. Set CKPT=/path/to/checkpoint.pt"
    exit 1
fi
echo "Evaluating checkpoint: ${CKPT}"

NPROC="${NPROC:-4}"

if [ -n "${RUNS_DIR:-}" ]; then
    FORCE_CUSTOM_DIR="${FORCE_CUSTOM_DIR:-true}"
fi

torchrun --nproc_per_node="${NPROC}" --standalone ./runner/eval_script.py \
    --project sparcmd \
    --run_name "${RUN_NAME:-eval_sparcmd}" \
    --model_name "protenix-v2" \
    --seed "${SEED:-42}" \
    --base_dir "${RUNS_DIR:-${ROOT}/sparcmd_runs}" \
    --dtype bf16 \
    --use_wandb false \
    --load_checkpoint_path "${CKPT}" \
    --load_params_only true \
    --load_strict false \
    --start_new_run_despite_checkpoint "${FORCE_CUSTOM_DIR:-false}" \
    --train_crop_size 4096 \
    --eval_crop_size 4096 \
    --mc_dropout_apply_rate 0 \
    --W_H "${W_H:-50}" \
    --block_size "${BLOCK_SIZE:-10}" \
    --ctx_noise "${CTX_NOISE:-4e-4}" \
    --model.diffusion_module.beta 0.5 \
    --sample_diffusion.N_sample 1 \
    --sample_diffusion.N_step 20 \
    --sample_diffusion.step_scale_eta "${STEP_SCALE_ETA:-1.0}" \
    --sample_diffusion.noise_scale_lambda "${NOISE_SCALE_LAMBDA:-1.25}" \
    --enable_diffusion_shared_vars_cache true \
    --triangle_attention "${TRIANGLE_ATTENTION}" \
    --triangle_multiplicative "${TRIANGLE_MULTIPLICATIVE}" \
    --data.test_ref_pos_augment false \
    --data.test_sets "${EVAL_SETS:-atlas_test}" \
    "$@"
