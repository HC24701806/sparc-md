#!/usr/bin/env bash
set -euo pipefail

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
export PROTENIX_ROOT_DIR="${PROTENIX_ROOT_DIR:-${ROOT}/pdb}"
export TRIANGLE_ATTENTION="deepspeed"
export TRIANGLE_MULTIPLICATIVE="cuequivariance"
export LAYERNORM_TYPE="fast_layernorm"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"

cd "$(dirname "$0")"
export PYTHONPATH="${PYTHONPATH:-}:$(pwd)"

NPROC="${NPROC:-4}"

torchrun --nproc_per_node="${NPROC}" --standalone ./runner/train.py \
    --project sparcmd \
    --run_name "${RUN_NAME:-sparcmd}" \
    --model_name "protenix-v2" \
    --seed 42 \
    --base_dir "${RUNS_DIR:-${ROOT}/sparcmd_runs}" \
    --dtype bf16 \
    --use_wandb true \
    --load_checkpoint_path "${CKPT:-${ROOT}/protenix-v2.pt}" \
    --load_ema_checkpoint_path "${EMA_CKPT:-${ROOT}/protenix-v2.pt}" \
    --max_steps "${MAX_STEPS:-6000}" \
    --max_pt_steps "${MAX_PT_STEPS:-2000}" \
    --warmup_steps 200 \
    --batch_size "${BATCH_SIZE:-$((4 / NPROC))}" \
    --diffusion_batch_size 1 \
    --diffusion_chunk_size 1 \
    --iters_to_accumulate "${ACCUM_STEPS:-1}" \
    --lr 1e-4 \
    --lr_scheduler "af3" \
    --pt_lr 1e-4 \
    --pt_lr_scheduler "af3" \
    --eval_first true \
    --eval_interval "${EVAL_INTERVAL:-1000}" \
    --eval_ls_interval "${EVAL_LS_INTERVAL:-100}" \
    --log_interval 10 \
    --checkpoint_interval "${CKPT_INTERVAL:-1000}" \
    --start_new_run_despite_checkpoint "${START_NEW_RUN:-false}" \
    --ema_decay "${EMA_DECAY:-0.999}" \
    --eval_ema_only true \
    --train_crop_size "${CROP_SIZE:-640}" \
    --eval_crop_size "${EVAL_CROP_SIZE:-4096}" \
    --W_H "${W_H:-50}" \
    --block_size "${BLOCK_SIZE:-10}" \
    --ctx_noise "${CTX_NOISE:-4e-4}" \
    --block_p "${BLOCK_P:-0.25}" \
    --ctx_min_corrupt "${CTX_MIN:-0.2}" \
    --ctx_max_corrupt "${CTX_MAX:-0.45}" \
    --grad_steps "${GRAD_STEPS:-1}" \
    --grad_max_atoms "${GRAD_MAX_ATOMS:-4000}" \
    --model.diffusion_module.beta 0.5 \
    --sample_diffusion.N_sample 1 \
    --sample_diffusion.N_step 20 \
    --sample_diffusion.ctx_N_steps "${CTX_N_STEPS:-6}" \
    --sample_diffusion.step_scale_eta "${STEP_SCALE_ETA:-1.0}" \
    --sample_diffusion.noise_scale_lambda "${NOISE_SCALE_LAMBDA:-1.25}" \
    --loss.weight.alpha_clash "${ALPHA_CLASH:-8}" \
    --loss.weight.alpha_pair "${ALPHA_PAIR:-8}" \
    --enable_diffusion_shared_vars_cache true \
    --triangle_attention "${TRIANGLE_ATTENTION}" \
    --triangle_multiplicative "${TRIANGLE_MULTIPLICATIVE}" \
    --data.train_sets "${TRAIN_SETS:-atlas-train}" \
    --data.test_sets "${EVAL_SETS:-atlas_eval}"
