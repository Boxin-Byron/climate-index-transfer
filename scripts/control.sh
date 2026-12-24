#!/bin/bash
#SBATCH --job-name=enso-control
#SBATCH --partition=shen2,shen,shen3
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=5G
#SBATCH --time=00:15:00
#SBATCH --output=logs/control-%j.log
set -euo pipefail
umask 077
cd "$SLURM_SUBMIT_DIR"
source .venv/bin/activate
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=4
python -B -u scripts/control.py --out "runs/control-$SLURM_JOB_ID"
