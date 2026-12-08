# Shared Slurm / HPC environment paths for BM-OPL (override via environment variables).
# shellcheck shell=bash

export SYS1_BASE="${SYS1_BASE:-${PROJECTDIR}/${USER}}"
export SYS1_CODE_DIR="${SYS1_CODE_DIR:-${SYS1_BASE}/code/BM-OPL}"
export SYS1_DATA_DIR="${SYS1_DATA_DIR:-${SYS1_BASE}/data/bm_opl}"
export SYS1_RUNS_DIR="${SYS1_RUNS_DIR:-${SYS1_BASE}/runs/bm_opl}"
export SYS1_ENV="${SYS1_ENV:-${SYS1_BASE}/envs/bm-opl}"
export SYS1_PYTHON="${SYS1_ENV}/bin/python"

export BMOPL_SCHEMA_DIR="${SYS1_CODE_DIR}/ontology_schema"
export BMOPL_DATASETS_ROOT="${SYS1_DATA_DIR}/datasets"
export SWDO_SYS1_PITA_DIR="${SYS1_DATA_DIR}/raw_train_dev/pita_shared_eligible"
export SWDO_SYS1_ARTIFACTS_DIR="${SYS1_DATA_DIR}/artifacts"

export HF_HOME="${SYS1_BASE}/cache/hf"
export HF_HUB_CACHE="${HF_HOME}/hub"
export PUBLIC_HF_HUB="/projects/public/brics/data/hf/hub"
export TOKENIZERS_PARALLELISM=false
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export PATH="${HOME}/.local/bin:${PATH}"

export CUDA_ARCHIVES_DIR="${CUDA_ARCHIVES_DIR:-${SYS1_BASE}/code/helpline-ontology-20261114-r2/toolchain_archives}"

unset CC CXX FC F77 F90

setup_sys1_scratch() {
  export TMPDIR="${SCRATCHDIR}/tmp/sys1-${SLURM_JOB_ID:-login}"
  export TRITON_CACHE_DIR="${SCRATCHDIR}/cache/sys1_triton"
  export TORCHINDUCTOR_CACHE_DIR="${SCRATCHDIR}/cache/sys1_torchinductor"
  export TILELANG_CACHE_DIR="${SCRATCHDIR}/cache/sys1_tilelang"
  mkdir -p "${TMPDIR}" "${TRITON_CACHE_DIR}" "${TORCHINDUCTOR_CACHE_DIR}" "${TILELANG_CACHE_DIR}" "${SYS1_RUNS_DIR}" "${SWDO_SYS1_ARTIFACTS_DIR}"
}

setup_cuda_12_9() {
  export CUDA_HOME="${TMPDIR}/cuda"
  export CUDA_PATH="${CUDA_HOME}"
  export CUDAToolkit_ROOT="${CUDA_HOME}"
  export CUDACXX="${CUDA_HOME}/bin/nvcc"
  mkdir -p "${CUDA_HOME}"
  for archive in cuda_nvcc-linux-sbsa-12.9.86-archive.tar.xz \
                 cuda_cudart-linux-sbsa-12.9.79-archive.tar.xz \
                 cuda_cccl-linux-sbsa-12.9.27-archive.tar.xz; do
    tar -xJf "${CUDA_ARCHIVES_DIR}/${archive}" --strip-components=1 -C "${CUDA_HOME}"
  done
  export PATH="${CUDA_HOME}/bin:${PATH}"
  export CPATH="${CUDA_HOME}/include:${CPATH:-}"
  export LD_LIBRARY_PATH="${CUDA_HOME}/lib:${LD_LIBRARY_PATH:-}"
}

cleanup_sys1_scratch() {
  rm -rf "${TMPDIR:-}"
}

resolve_cached_model() {
  local repo_id="$1"
  local dir="models--${repo_id//\//--}"
  local hub snap
  for hub in "${HF_HUB_CACHE}" "${PUBLIC_HF_HUB}"; do
    for snap in "${hub}/${dir}"/snapshots/*/; do
      if [ -d "${snap}" ]; then
        echo "${snap%/}"
        return 0
      fi
    done
  done
  echo "${repo_id}"
  return 0
}
