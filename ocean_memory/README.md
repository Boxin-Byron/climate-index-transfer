# Reproducing the second ocean-only study

[Research design](PLAN.md) · [Model diagram](../docs/memory-architecture.svg) · [Experiment interfaces](CONTRACT.md) · [Mechanism checks](MECHANISMS.md) · [Historical B/C comparisons](../results/ocean_memory/BASELINES.md)

All commands below run from the repository root on allocated compute nodes. They require the data and reviewed private run produced by [Phase 1.1](../ocean/README.md). The public checkout contains aggregate results only. The original raw fields, weights, per-year targets and predictions stay on the server. There are no additional data sources. Any new large download must use a direct connection on that server.

Use the environment from Phase 1.1. The reference environment was Python 3.9.12, NumPy 1.21.5, SciPy 1.7.3, CPU PyTorch 2.6.0 and Matplotlib 3.5.1. Replace the two example directories with the earlier run and a fresh directory. The serial loops below show the task set. In the actual study, each model and initial seed was scheduled separately in Slurm, with four CPU threads. Finish the whole development set before selection, and all refits before the new evaluation.

## Source checks and earlier forecasts

```bash
set -euo pipefail
umask 077
source .venv/bin/activate
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
export NUMEXPR_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
OLD=runs/previous-ocean
RUN=runs/new-memory
test -s "$OLD/metadata/audit.json"
mkdir "$RUN"
python -B -m ocean.data --data data --out "$RUN/checks"
P0="$OLD/eval/predictions.npz"
python -B -m ocean_memory.metrics --pred "$P0" --primary B --out "$RUN/previous_scores"
python -B -m ocean_memory.signals --previous "$OLD" --pred "$P0" --primary B --out "$RUN/previous_signals"
python -B -m ocean_memory.projection --previous "$OLD" --pred "$P0" --primary B --out "$RUN/previous_projection"
python -B -m ocean_memory.intervene --previous "$OLD" --data data --out "$RUN/interventions" --threads 4
```

Only these earlier hindcasts enter the initial diagnosis. There is no estimation of a new model on those years. Do not replace the original B or C forecasts with any probe.

## Development and refitting

```bash
for model in B C B0 BU C2 D0 D1 D2 D3; do
  previous=()
  if [[ $model == B || $model == C ]]; then previous=(--previous "$OLD"); fi
  for seed in {42..46}; do
    python -B -m ocean_memory.training develop --model "$model" --seed "$seed" \
      --root "$RUN" --data data --threads 4 "${previous[@]}"
  done
done

python -B -m ocean_memory.select --root "$RUN" --previous "$OLD"
python -B -m validation.replay_memory --stage selection --root "$RUN" --previous "$OLD"
python -B -m scripts.memory_selection_stability --root "$RUN" --previous "$OLD" \
  --out "$RUN/selection_stability.csv"
for label in BR CR BH CH B0 BU C2 D0 D1 D2 D3 Dalt; do
  for seed in {42..46}; do
    python -B -m ocean_memory.training refit --root "$RUN" --previous "$OLD" \
      --label "$label" --seed "$seed" --data data --threads 4
  done
done
python -B -m ocean_memory.evaluate freeze --root "$RUN" --previous "$OLD"
```

Keep failed logs. After interruption a newly pretrained architecture can resume an intact pretraining epoch with `--resume` and the same source revision and arguments. Never resume a completed model. B and C use the previous epoch-4 checkpoint, so they do not have a recovery trajectory. Full retraining controls BR and CR must reproduce the earlier forecast archive. The head-only controls BH and CH use exactly the same weights at step zero. Each refit reconstructs the selection from its signed development inputs before reading the full SODA training period.

The stability check only reads the locked development records. It repeats the ranking for the 21 ways of omitting a contiguous three-year validation block and the five ways of omitting one initialization. Each gap is relative to the lowest mean single-initialization RMSE on the retained sample. These overlapping subsets cannot serve as independent validation periods. No refit depends on this diagnostic.

## Locked hindcast and interpretation

```bash
read -r PRIMARY MODE < <(python -c 'import json,sys; d=json.load(open(sys.argv[1])); p=d["primary"]; print(p,d["runs"][p]["mode"])' "$RUN/selection.json")
python -B -m ocean_memory.evaluate predict --root "$RUN" --previous "$OLD" \
  --data data --threads 4 --batch-size 32
P="$RUN/eval/predictions.npz"
python -B -m ocean_memory.metrics --pred "$P" --primary "$PRIMARY" --out "$RUN/scores"
python -B -m validation.replay_memory --stage final --root "$RUN" --previous "$OLD" \
  --data data --threads 4 --batch-size 32
python -B -m ocean_memory.signals --previous "$OLD" --pred "$P" --primary "$PRIMARY" --out "$RUN/signals"
python -B -m ocean_memory.projection --previous "$OLD" --pred "$P" --primary "$PRIMARY" --out "$RUN/projection"
python -B -m ocean_memory.contrasts --pred "$P" --probes "$RUN/interventions/probes.npz" \
  --primary "$PRIMARY" --mode "$MODE" --out "$RUN/contrasts"
python -B -m ocean_memory.response --root "$RUN" --previous "$OLD" --data data \
  --out "$RUN/response" --threads 4 --batch-size 32
python -B -m scripts.memory_directions --root "$RUN" --previous "$OLD" --data data \
  --out "$RUN/directions"
python -B -m scripts.memory_asymmetry --root "$RUN" --previous "$OLD" --data data \
  --out "$RUN/asymmetry.csv"
python -B -m ocean_memory.plots --root "$RUN" --out "$RUN/figures"
```

The five-element seed axis in the metrics tables is indexed 0 through 4, corresponding to seeds 42 through 46. Only the locked primary is tested for advancement. The supplemental checks below do not enter the gate.

The retrospective asymmetry check is specific to the signed D2 experiment. For leads 13–23 it retains cells with both warm and cold pairs in **both** GODAS and SODA. The `per_h` rows divide the mean target contrast by the mean initial upper-ocean temperature contrast within a cell and starting state, before averaging across cells. Each resample recomputes the shared cells. The two archives use separate year-block draws.

## Independent checks on transfer and ensemble size

```bash
for m in B C D0 D3; do
  for s in {42..46}; do
    python -B -m scripts.memory_retention run --root "$RUN" --data data --model "$m" --seed "$s" --threads 4
  done
done
python -B -m scripts.memory_retention summarize --root "$RUN" --out "$RUN/retention_summary.csv"
python -B -m scripts.memory_spread --root "$RUN" --previous "$OLD" \
  --stage development --out "$RUN/development_spread.csv"

# The two seed-42 runs are positive controls. Require both before extending the ensemble.
for s in 42 {47..81}; do
  for m in B C; do
    python -B -m scripts.memory_members fit --root "$RUN" --previous "$OLD" \
      --data data --model "$m" --seed "$s" --threads 4
  done
done
python -B -m scripts.memory_members freeze --root "$RUN" --previous "$OLD"
python -B -m scripts.score_memory_members predict --root "$RUN" --previous "$OLD" \
  --data data --threads 4 --batch-size 32
python -B -m scripts.score_memory_members score --root "$RUN" --out "$RUN/member_scores"
python -B -m validation.replay_memory_members --root "$RUN" --previous "$OLD" \
  --data data --threads 4 --batch-size 32
python -B -m scripts.memory_directions --root "$RUN" --previous "$OLD" --data data \
  --members --out "$RUN/member_directions"
python -B -m scripts.memory_spread --root "$RUN" --previous "$OLD" \
  --stage members --out "$RUN/member_spread.csv"
python -B -m scripts.compare_memory_ensembles --root "$RUN" --previous "$OLD" \
  --out "$RUN/member_context"
```

Earlier seeds 42–46 are counted once. Keep the original signed predictions for these five members. The new seed-42 replay checks both the epoch-4 and the updated model weights. The 40-member comparison isolates how adding initializations affects the B and C recipes. Ham additionally combines multiple model widths trained for individual season–lead targets.

The last command is a post-hoc description of B40 and C40 relative to Ham and the five-member Hu control. It uses the previously frozen ensembles, verifies the original comparisons and computes each paired interval directly. It cannot change the primary model or the decision for Phase 1.

The two direction tables use the same five physical features. In each cell, standardize the observations and each ensemble forecast by their own centered total norm. The contribution of a single direction is the product of the observation loading and the forecast loading difference along that direction after removal of S₀ and H. The five single-direction estimates can overlap. Use the joint projection for the additive split. The SODA loading is calculated on different years used for training and gives a sensitivity check only. The delete-three ranges omit contiguous target years without wrapping. They are not confidence intervals.

The spread tables separate the mean member MSE from the ensemble MSE and the spread removed by averaging. The expected MSE columns refer to all equally likely subsets of a given size drawn without replacement. The observed RMSE in the size tables uses disjoint groups in seed order. The two summaries answer different questions.

To compare the observed temperature scales in the two SODA periods, run the following checks on the compute node. The first value for each period is the mean population standard deviation across cells. The second is the mean cell RMSE for a forecast of zero anomaly.

```python
from pathlib import Path

import numpy as np

from ocean import data

soda = data.load_archive(Path("data"), "SODA")
for first, stop in ((2, 72), (77, 100)):
    issues = data.make_issues(soda, first, stop, months=3)
    y = data.cube(issues, issues.y).astype(np.float64)
    print(y.std(axis=0).mean(), np.sqrt((y ** 2).mean(axis=0)).mean())
```

## Redrawing the figures

The four core figures, the two mechanism and ensemble figures, and the direct comparison can be generated using public tables alone. Use fresh output directories. The last two commands require the completed 40-member tables.

```bash
python -B -m ocean_memory.plots --root results/ocean_memory --out runs/new-figures
python -B -m scripts.plot_memory_mechanisms --root results/ocean_memory --out runs/new-mechanism-figures
python -B -m scripts.plot_member_context --root results/ocean_memory --out runs/new-member-figures
```
