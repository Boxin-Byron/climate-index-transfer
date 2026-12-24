#!/bin/bash
#SBATCH --job-name=enso-eval
#SBATCH --partition=shen2,shen,shen3
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:10:00
#SBATCH --output=logs/eval-%j.log
set -euo pipefail
umask 077
cd "$SLURM_SUBMIT_DIR"
source .venv/bin/activate
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
(cd data/external && sha256sum -c checksums.sha256)
python -B -u scripts/evaluate.py --out "runs/evaluation-$SLURM_JOB_ID"
