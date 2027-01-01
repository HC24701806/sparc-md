#!/usr/bin/env bash
# Per-system CHARMM36m potential energy (MAD about the trajectory median,
# averaged over replicates / Hampel outlier rate) and
# MolProbity clashscore
# along trajectories, at 1 ns spacing (frame 0 excluded).
#
# Without CKPT, scores the ATLAS MD replicates (R1/R2/R3). With CKPT, rolls out
# 3 trajectories of 100 ns at 1 ns spacing in one batch (cached as
# coords_G*.npy and reused) and scores those instead. Energy: hydrogens rebuilt
# by CHARMM and relaxed 100 ABNR steps with heavy atoms fixed. MolProbity:
# heavy atoms protonated with reduce. Outputs go to phys/<atlas|run_ckpt>/:
# <system>/energy.json and metrics.csv (per
# system plus mean). energy_delta_kJ: per trajectory, median energy of the
# last 10 frames minus that of the first 10, |.| averaged over trajectories.
# MOLPROBITY_ROOT (default ${ROOT}/molprobity) locates reduce/MolProbity.
#
#   ./tests/run_trajectory_phys.sh
#   CKPT=/path/to/checkpoint.pt ./tests/run_trajectory_phys.sh
#   OUT_DIR=/path/to/out ./tests/run_trajectory_phys.sh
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

SYSTEMS="${SYSTEMS:-"6okd_C,6in7_A,7s86_A,6rwt_A,6yhu_B,6h49_A,6ono_C,7p46_A,6uof_A,6l34_A,6gus_A,7k7p_B,6xb3_H,7lp1_A,7bwf_B,7rm7_A"}"
CROP_SIZE="${CROP_SIZE:-4096}"
OUT_DIR="${OUT_DIR:-$(dirname "$(pwd)")/phys}"

COMMON_ARGS=(--out_dir "${OUT_DIR}")
for arg in "$@"; do
    if [[ "$arg" == --systems || "$arg" == --systems=* ]]; then
        SYSTEMS=""
    fi
done
if [[ -n "$SYSTEMS" ]]; then
    COMMON_ARGS+=(--systems "$SYSTEMS")
fi

if [ -z "${CKPT:-}" ]; then
    echo "No CKPT given: scoring ATLAS MD replicates"
    python ./tests/trajectory_phys.py "${COMMON_ARGS[@]}" "$@"
    exit 0
fi

if [ ! -f "${CKPT}" ]; then
    echo "ERROR: checkpoint not found: ${CKPT}"
    exit 1
fi
echo "Scoring rollouts of checkpoint: ${CKPT}"
RUNS_DIR="${RUNS_DIR:-$(mktemp -d)}"

EXTRA_ARGS=()
if [ "${FORCE_ROLLOUT:-false}" = "true" ]; then
    EXTRA_ARGS+=(--force_rollout)
fi

python ./tests/trajectory_phys.py \
    --project sparcmd \
    --run_name trajectory_phys \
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
    "${COMMON_ARGS[@]}" \
    ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"} \
    "$@"
