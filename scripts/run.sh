#!/bin/bash
#SBATCH --job-name=enso-lead7
#SBATCH --partition=shen2,shen,shen3
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00:20:00
#SBATCH --array=0-17%2
#SBATCH --output=logs/model-%A_%a.log
set -euo pipefail
umask 077
cd "$SLURM_SUBMIT_DIR"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK" PYTHONDONTWRITEBYTECODE=1
source .venv/bin/activate
targets=(archive archive NINO34 ATL3 TNA DMI)
i=$SLURM_ARRAY_TASK_ID
target=${targets[i/3]}
seed=$((42+i%3))
mode=lstm
if (( i/3 == 1 )); then mode=mlp; fi
opt=()
if [[ $target != archive ]]; then opt=(--target-dir "targets/$target"); fi
hostname
date -Is
python -u models/train.py --data data --temporal "$mode" --seed "$seed" --threads "$SLURM_CPUS_PER_TASK" --out "runs/$target-$mode-$seed" "${opt[@]}"
echo RUN_COMPLETE
date -Is
