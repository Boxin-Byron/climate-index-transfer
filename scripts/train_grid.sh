#!/usr/bin/env bash
#SBATCH --job-name=grid
#SBATCH --no-requeue
#SBATCH --array=0-827%16
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=3G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
#
# Slurm array job: one grid task (lead x start month x seed) per array element.
# Usage:  sbatch [--array=SUBSET] scripts/train_grid.sh OUT_ROOT
# The array range above is only the default; override it on the sbatch command line.
# logs/ must be created by the controller BEFORE submission; Slurm does not create it.
# Submit from the repository root: Slurm copies this script to its spool directory, so
# the root is taken from SLURM_SUBMIT_DIR (or $PWD), never from the script location.
# A relative OUT_ROOT is relative to that root. Existing run directories are never
# overwritten (train_grid.py fails with FileExistsError instead).
# Re-run convention: a failed or timed-out task leaves its directory (failed.json or partial
# files) untouched and is never resumed in place. Re-submit only the failed task IDs with
# --array=ID1,ID2,... and a NEW OUT_ROOT. No requeue (--no-requeue) and no signal handler.
set -eu -o pipefail

umask 077
if [ "$#" -ne 1 ] || [ -z "$1" ] || [[ "$1" == -* ]]; then
    echo "usage: sbatch scripts/train_grid.sh OUT_ROOT" >&2
    exit 2
fi
OUT_ROOT=$1

if [ -z "${SLURM_JOB_ID:-}" ] || [ -z "${SLURM_ARRAY_TASK_ID:-}" ]; then
    echo "error: submit as an array job (SLURM_JOB_ID / SLURM_ARRAY_TASK_ID missing)" >&2
    exit 2
fi

ROOT=${SLURM_SUBMIT_DIR:-$PWD}
if [ ! -f "$ROOT/scripts/train_grid.py" ] || [ ! -x "$ROOT/.venv/bin/python" ]; then
    echo "error: $ROOT lacks scripts/train_grid.py or .venv/bin/python; submit from the repo root" >&2
    exit 2
fi
cd "$ROOT"

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
export PYTHONUNBUFFERED=1

.venv/bin/python scripts/train_grid.py --task-id "$SLURM_ARRAY_TASK_ID" \
    --out-root "$OUT_ROOT" --data data --threads 1
