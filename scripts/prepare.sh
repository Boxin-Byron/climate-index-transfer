#!/bin/bash
#SBATCH --job-name=enso-check
#SBATCH --partition=shen2,shen,shen3
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=6G
#SBATCH --time=00:10:00
#SBATCH --output=logs/prep-%j.log
set -euo pipefail
umask 077
cd "$SLURM_SUBMIT_DIR"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
source .venv/bin/activate
hostname
python -u scripts/verify_inputs.py
python -u validation/audit_ham.py --root . --fields-only
python -u models/train.py --smoke --data data --out "runs/smoke-$SLURM_JOB_ID"
python -u indices/build_labels.py --data data --out targets
echo 'PREP_COMPLETE'
