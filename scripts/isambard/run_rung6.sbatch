#!/usr/bin/env bash
#SBATCH --job-name=sys1-r6
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=1
#SBATCH --time=02:30:00
#SBATCH --output=${PROJECTDIR}/${USER}/runs/bm_opl/%x-%j.out
#SBATCH --error=${PROJECTDIR}/${USER}/runs/bm_opl/%x-%j.err

set -euo pipefail

source ${PROJECTDIR}/${USER}/code/bm_opl_repo/bm_opl/scripts/isambard/common.sh
setup_sys1_scratch
setup_cuda_12_9
trap cleanup_sys1_scratch EXIT

cd "${SYS1_CODE_DIR}"
export PYTHONPATH="${SYS1_CODE_DIR}:${EXTRA_PYTHONPATH:-}"
export SWDO_SYS1_SEALED_EVAL_APPROVED_TOKEN="${SWDO_SYS1_SEALED_EVAL_APPROVED_TOKEN:?Must pass approval token}"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"

PY_BIN="${USE_PYTHON:-${SYS1_PYTHON}}"
SUITE="${SWDO_SYS1_ARTIFACTS_DIR}/sealed/sealed_eval_suite.jsonl"
OUT_DIR="${SYS1_RUNS_DIR}/rung6_sealed_final"
mkdir -p "${OUT_DIR}"

: "${R6_TAG:?Must set R6_TAG}"
: "${R6_BACKEND:?Must set R6_BACKEND}"
: "${R6_MODEL:?Must set R6_MODEL}"
R6_CKPT="${R6_CKPT:-}"
R6_CONF="${R6_CONF:-}"
R6_EXTRA="${R6_EXTRA:-}"
R6_CHUNK="${R6_CHUNK:-4}"

CMD=(
  "${PY_BIN}" -m bm_opl.eval.run_rung6_sealed
  --tag "${R6_TAG}"
  --backend "${R6_BACKEND}"
  --model "${R6_MODEL}"
  --suite "${SUITE}"
  --out-json "${OUT_DIR}/${R6_TAG}.json"
  --chunk-size "${R6_CHUNK}"
)
if [ -n "${R6_CKPT}" ]; then
  CMD+=(--ckpt-dir "${R6_CKPT}")
fi
if [ -n "${R6_CONF}" ]; then
  CMD+=(--conformal-json "${R6_CONF}")
fi

"${CMD[@]}" ${R6_EXTRA}
echo "RUNG6_DONE_${R6_TAG}"
