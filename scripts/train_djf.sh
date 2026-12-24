#!/usr/bin/env bash
#SBATCH --job-name=nino34-djf
#SBATCH --array=0-17%2
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --output=train_djf_%A_%a.out
#SBATCH --error=train_djf_%A_%a.err

# Submit from the repository root on a Slurm cluster, e.g.:
#   OUT_ROOT=runs/djf_v1 DATA_DIR=data sbatch scripts/train_djf.sh
# or:
#   sbatch scripts/train_djf.sh runs/djf_v1 data
# Optional recovery of already-completed tasks (never overwrites failed runs):
#   OUT_ROOT=runs/djf_v1 DATA_DIR=data sbatch scripts/train_djf.sh --skip-completed

set -euo pipefail

if [[ -z "${SLURM_JOB_ID:-}" || -z "${SLURM_ARRAY_TASK_ID:-}" ]]; then
  echo "ERROR: scripts/train_djf.sh must run inside a Slurm array job (sbatch); login-node execution is forbidden." >&2
  exit 1
fi

if ! [[ "${SLURM_ARRAY_TASK_ID}" =~ ^[0-9]+$ ]] || (( SLURM_ARRAY_TASK_ID < 0 || SLURM_ARRAY_TASK_ID > 17 )); then
  echo "ERROR: SLURM_ARRAY_TASK_ID must be an integer in 0..17, got: ${SLURM_ARRAY_TASK_ID}" >&2
  exit 1
fi

if [[ -n "${SLURM_SUBMIT_DIR:-}" ]]; then
  cd "${SLURM_SUBMIT_DIR}"
fi

if [[ ! -f "scripts/train_djf.py" || ! -f "models/factorial.py" ]]; then
  echo "ERROR: Submit from the repository root containing scripts/train_djf.py and models/factorial.py (cwd=$(pwd))." >&2
  exit 1
fi

VENV_PYTHON=".venv/bin/python"
if [[ ! -x "${VENV_PYTHON}" ]]; then
  echo "ERROR: Missing project virtual environment Python executable: ${VENV_PYTHON}" >&2
  exit 1
fi

OUT_ROOT="${OUT_ROOT:-}"
if [[ -z "${OUT_ROOT}" ]]; then
  if [[ $# -ge 1 && "$1" != -* ]]; then
    OUT_ROOT="$1"
    shift
  else
    echo "ERROR: OUT_ROOT is required (set OUT_ROOT env var or pass as first positional argument)." >&2
    exit 1
  fi
fi

DATA_DIR="${DATA_DIR:-}"
if [[ -z "${DATA_DIR}" ]]; then
  if [[ $# -ge 1 && "$1" != -* ]]; then
    DATA_DIR="$1"
    shift
  else
    DATA_DIR="data"
  fi
fi

THREADS="${SLURM_CPUS_PER_TASK:-4}"
if ! [[ "${THREADS}" =~ ^[0-9]+$ ]] || (( THREADS < 1 )); then
  echo "ERROR: Invalid SLURM_CPUS_PER_TASK=${THREADS}" >&2
  exit 1
fi

export OMP_NUM_THREADS="${THREADS}"
export MKL_NUM_THREADS="${THREADS}"
export OPENBLAS_NUM_THREADS="${THREADS}"
export NUMEXPR_NUM_THREADS="${THREADS}"
export PYTHONUNBUFFERED=1

exec "${VENV_PYTHON}" scripts/train_djf.py \
  --data "${DATA_DIR}" \
  --out-root "${OUT_ROOT}" \
  --task-id "${SLURM_ARRAY_TASK_ID}" \
  --threads "${THREADS}" \
  "$@"
