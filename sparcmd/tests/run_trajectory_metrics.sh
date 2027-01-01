#!/usr/bin/env bash
# Per-system trajectory diagnostics for a SPARC-MD checkpoint.
#
# For each requested ATLAS system, rolls out 3 trajectories from R1
# (mirroring eval.sh's generation parameters), then dumps per-trajectory raw
# arrays (RMSD matrices, RMSF, PC coverage, contact probabilities, exposure
# MI) for the generated rollout and each MD replicate individually under
# metrics/<run_ckpt>/<system>/<system>_data.pkl.gz (plus plots) (run_ckpt is <run>_<ckpt> for
# <run>/checkpoints/<ckpt>.pt, else <ckpt>).
#
#   CKPT=/path/to/checkpoint.pt ./tests/run_trajectory_metrics.sh
#
# ---------------------------------------------------------------------------
set -euo pipefail

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export PROTENIX_ROOT_DIR="${PROTENIX_ROOT_DIR:-${ROOT}/pdb}"
export TRIANGLE_ATTENTION="deepspeed"
export TRIANGLE_MULTIPLICATIVE="cuequivariance"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"

# Run from the sparcmd source directory (the directory containing runner/, configs/).
if [[ -n "${CKPT:-}" && "$CKPT" != /* && -f "$CKPT" ]]; then
    CKPT="$PWD/$CKPT"
fi

cd "$(dirname "$0")/.."
export PYTHONPATH="${PYTHONPATH:-}:$(pwd)"


if [ -z "${CKPT:-}" ] || [ ! -f "${CKPT}" ]; then
    echo "ERROR: no checkpoint found. Set CKPT=/path/to/checkpoint.pt"
    exit 1
fi
echo "Evaluating checkpoint: ${CKPT}"

CROP_SIZE="${CROP_SIZE:-4096}"
RUNS_DIR="${RUNS_DIR:-$(mktemp -d)}"

EXTRA_ARGS=()
for arg in "$@"; do
    if [[ "$arg" == --systems || "$arg" == --systems=* ]]; then
        SYSTEMS=""
    fi
done
if [[ -n "${SYSTEMS:-}" ]]; then
    EXTRA_ARGS+=(--systems "$SYSTEMS")
fi
if [ "${FORCE_ROLLOUT:-false}" = "true" ]; then
    EXTRA_ARGS+=(--force_rollout)
fi
if [ "${DUMP_TRAJS:-false}" = "true" ]; then
    EXTRA_ARGS+=(--dump_trajs)
fi

python ./tests/trajectory_metrics.py \
    --project sparcmd \
    --run_name trajectory_metrics \
    --model_name "protenix-v2" \
    --seed 42 \
    --base_dir "${RUNS_DIR}" \
    --dtype bf16 \
    --use_wandb false \
    --load_checkpoint_path "${CKPT}" \
    --load_params_only true \
    --load_strict false \
    --start_new_run_despite_checkpoint true \
    --train_crop_size "${CROP_SIZE}" \
    --eval_crop_size "${CROP_SIZE}" \
    --mc_dropout_apply_rate 0 \
    --W_H "${W_H:-50}" \
    --block_size "${BLOCK_SIZE:-10}" \
    --ctx_noise "${CTX_NOISE:-4e-4}" \
    --block_p "${BLOCK_P:-0.25}" \
    --model.diffusion_module.beta 0.5 \
    --sample_diffusion.N_sample 1 \
    --sample_diffusion.N_step 20 \
    --sample_diffusion.step_scale_eta "${STEP_SCALE_ETA:-1.0}" \
    --sample_diffusion.noise_scale_lambda "${NOISE_SCALE_LAMBDA:-1.25}" \
    --enable_diffusion_shared_vars_cache true \
    --triangle_attention "${TRIANGLE_ATTENTION}" \
    --triangle_multiplicative "${TRIANGLE_MULTIPLICATIVE}" \
    --data.test_ref_pos_augment false \
    --data.test_sets atlas_test \
    ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"} \
    "$@"
