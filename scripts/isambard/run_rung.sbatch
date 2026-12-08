#!/usr/bin/env bash
#SBATCH --job-name=sys1-rung
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=1
#SBATCH --time=04:00:00
#SBATCH --output=${PROJECTDIR}/${USER}/runs/bm_opl/%x-%j.out
#SBATCH --error=${PROJECTDIR}/${USER}/runs/bm_opl/%x-%j.err

set -euo pipefail

source ${PROJECTDIR}/${USER}/code/bm_opl_repo/bm_opl/scripts/isambard/common.sh
setup_sys1_scratch
setup_cuda_12_9
trap cleanup_sys1_scratch EXIT

cd "${SYS1_CODE_DIR}"
export PYTHONPATH="${SYS1_CODE_DIR}"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"

: "${RUN_MODEL:?Must set RUN_MODEL}"
: "${RUN_MODE:?Must set RUN_MODE}"
: "${RUN_NAME:?Must set RUN_NAME}"
MAX_STEPS="${MAX_STEPS:-200}"
GRAD_ACCUM="${GRAD_ACCUM:-8}"
LR="${LR:-1e-4}"
PACK_SIZE="${PACK_SIZE:-8}"
MAX_CHARS="${MAX_CHARS:-4800}"
CHUNK_SIZE="${CHUNK_SIZE:-4}"
LAMBDA_MART="${LAMBDA_MART:-0.5}"
LAMBDA_ORTH="${LAMBDA_ORTH:-0.01}"
GAMMA_SYN="${GAMMA_SYN:-0.15}"
EXTRA_ARGS="${EXTRA_ARGS:-}"

"${SYS1_PYTHON}" -m bm_opl.training.trainer \
  --model "${RUN_MODEL}" \
  --mode "${RUN_MODE}" \
  --compiled-dir "${SWDO_SYS1_ARTIFACTS_DIR}/compiled" \
  --static-dir "${SWDO_SYS1_ARTIFACTS_DIR}/static" \
  --out-dir "${SYS1_RUNS_DIR}/${RUN_NAME}" \
  --max-steps "${MAX_STEPS}" \
  --grad-accum "${GRAD_ACCUM}" \
  --lr "${LR}" \
  --pack-size "${PACK_SIZE}" \
  --max-chars "${MAX_CHARS}" \
  --chunk-size "${CHUNK_SIZE}" \
  --lambda-mart "${LAMBDA_MART}" \
  --lambda-orth "${LAMBDA_ORTH}" \
  --gamma-syn "${GAMMA_SYN}" \
  ${EXTRA_ARGS}
