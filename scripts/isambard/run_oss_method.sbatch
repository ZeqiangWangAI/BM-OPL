#!/usr/bin/env bash
#SBATCH --job-name=sys1-oss-m
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=1
#SBATCH --time=05:30:00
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
export SWDO_SYS1_SEALED_EVAL_APPROVED_TOKEN="${SWDO_SYS1_SEALED_EVAL_APPROVED_TOKEN:?Must set token}"

: "${OSS_METHOD:?Must set OSS_METHOD (asl|focal|fixmatch|semantic_loss|c_hmcnn)}"
: "${RUN_NAME:?Must set RUN_NAME}"
RUN_MODEL="${RUN_MODEL:-bigai/GS1-4B}"
MAX_STEPS="${MAX_STEPS:-250}"
LR="${LR:-2e-4}"
R6_EXTRA="${R6_EXTRA:-}"

echo "=== [1/2] Training open-source competing method ${OSS_METHOD} on ${RUN_MODEL} ==="
"${SYS1_PYTHON}" -m bm_opl.training.trainer \
  --model "${RUN_MODEL}" \
  --mode "${OSS_METHOD}" \
  --compiled-dir "${SWDO_SYS1_ARTIFACTS_DIR}/compiled" \
  --static-dir "${SWDO_SYS1_ARTIFACTS_DIR}/static" \
  --out-dir "${SYS1_RUNS_DIR}/${RUN_NAME}" \
  --max-steps "${MAX_STEPS}" \
  --grad-accum 8 \
  --lr "${LR}" \
  --head-lr-mult 0.75 \
  --pack-size 8 \
  --chunk-size 4 \
  --max-chars 4800 \
  --lambda-mart 0.25 \
  --lambda-orth 0.0 \
  --gamma-syn 0.15 \
  --mart-warmup-steps 80 \
  --save-every 125 \
  --eval-max-records 1600

echo "=== [2/2] Sealed 8-benchmark evaluation of ${OSS_METHOD} (${RUN_NAME}) ==="
mkdir -p "${SYS1_RUNS_DIR}/rung6_sealed_final"
"${SYS1_PYTHON}" -m bm_opl.eval.run_rung6_sealed \
  --tag "r6_oss_${OSS_METHOD}_gs1_4b" \
  --backend gs1 \
  --model "${RUN_MODEL}" \
  --ckpt-dir "${SYS1_RUNS_DIR}/${RUN_NAME}/checkpoint" \
  --suite "${SWDO_SYS1_ARTIFACTS_DIR}/sealed/sealed_eval_suite.jsonl" \
  --out-json "${SYS1_RUNS_DIR}/rung6_sealed_final/r6_oss_${OSS_METHOD}_gs1_4b.json" \
  --chunk-size 4 \
  ${R6_EXTRA}

echo "OSS_METHOD_DONE_${OSS_METHOD}"
