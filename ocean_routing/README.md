# State-dependent spatial attention for Niño3.4

[Physical hypothesis and stopping rule](PLAN.md) · [Model implementation](models.py) · [Training](training.py) · [Scoring](score.py) · [Independent replay](../validation/replay_routing.py)

![Encoding and area-weighted physical attention bias](../docs/routing-architecture.svg)

The E models keep model C's two local convolutional branches and axial attention over three input months. Their additional trainable parameters change the attention weights on the final read, before the softmax. They do not add a separate temperature prediction to the output. Three fixed spatial patterns describe the equatorial Pacific, its west–east contrast and the central region relative to the entire band. Each pattern is repeated for the three observed months. All geographic information comes from the original grid, masks, and SST and upper-ocean temperature anomalies.

The three patterns receive one coefficient each per lead and attention head. The coefficients depend on the lead and calendar in E0. E1 adds the current thermal state and its change over two months. E2 adds the zonal contrasts and their changes. Setting all coefficients to zero in the trained model tests dependence on this readout. The diagrams show idealized signs. Computation uses the T300 wet mask and cosine latitude weights.

## Reproduce the development experiment

Use the [second ocean study](../ocean_memory/README.md) environment and preserve its signed private run. Only its manifests, frozen configuration and C development records are used here. Set `R2` to that directory, and `RUN` to a fresh sibling. Run the commands on allocated compute nodes. The loop enumerates 15 independent jobs, each using four CPU threads. Keep initial job logs outside the new run directory. Reuse the verified CMIP5 and SODA files on the server.

```bash
set -euo pipefail
umask 077
source .venv/bin/activate
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
R2=runs/previous-memory
RUN=runs/new-routing
for seed in {42..46}; do
  for model in E0 E1 E2; do
    python -B -m ocean_routing.training --root "$RUN" --reference "$R2" \
      --data data --model "$model" --seed "$seed" --threads 4
  done
done
python -B -m ocean_routing.score --root "$RUN" --reference "$R2" --out "$RUN/scores"
python -B -m validation.replay_routing --root "$RUN" --reference "$R2" \
  --data data --threads 4 --batch-size 32
```

For an interrupted job, inspect the retained failure record and the saved epoch receipts before retrying the same command with `--resume`. The training identity includes the configuration, raw archive digests, training sources, plan, and reference selection and freeze digests. Do not resume a completed member. No training or scoring command in this study uses GODAS.

The score tables cover 40 combinations of model, transfer mode and update step, plus six neutral interventions at step 72, for four bands. Within each cell, average the five forecasts before calculating correlation and RMSE over 23 target years. The single-member metric reverses the first two operations and is reported separately. The primary comparison is E2 minus C with full transfer at step 72. The 7–9 last-input-month subset is diagnostic only. The paired intervals reuse the same three-year circular year blocks for all forecasts and cells.

The independent audit verifies the saved states of all E models at steps 72 and 240 for both transfer modes and recomputes the 30 neutral forecasts at step 72. It reads C validation predictions from the already signed archive. The old archive contains no weights for those intermediate C updates. Only aggregate CSV and JSON statistics may be published.
