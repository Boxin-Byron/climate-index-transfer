"""Development-only stability summaries for the locked ocean-memory selection."""

import argparse
import csv
import hashlib
import io
import math
from pathlib import Path
import statistics
import sys

from validation import replay_memory


MODELS = replay_memory.D
SEEDS = replay_memory.SEEDS
YEARS = replay_memory.DEV_SHAPE[0]
GRID = replay_memory.DEV_SHAPE[1:]
BASE_FIELDS = ("model", "epoch", "mode", "step", "primary", "full_rank", "full_rmse")
STAT_NAMES = ("wins", "rank_min", "rank_median", "rank_max", "gap_mean", "gap_max")
FIELDS = BASE_FIELDS + tuple(f"{prefix}_{name}" for prefix in ("drop3", "dropseed") for name in STAT_NAMES)


def settings():
    for model in MODELS:
        epochs, modes = replay_memory.schedule(model)
        for epoch in epochs:
            for mode in modes:
                for step in replay_memory.STEPS:
                    yield model, epoch, mode, step


def _metric(pred, truth, year_ids, seed_ids):
    """Mean per-seed RMSE after reducing the selected years, then 264 cells."""
    import numpy as np

    subset = pred[np.asarray(seed_ids)][:, np.asarray(year_ids), ...].astype(np.float64)
    target = truth[np.asarray(year_ids), ...].astype(np.float64)
    per_year_cell = np.sqrt(np.sum((subset - target[None, ...]) ** 2, axis=1) / len(year_ids))
    return float(per_year_cell.mean(axis=(-2, -1)).mean())


def _rank(metrics):
    ordered = sorted(metrics, key=lambda k: (metrics[k], k[1], k[3], k[2] != "head", k[0]))
    return {key: rank for rank, key in enumerate(ordered, 1)}


def summarize(cubes):
    """Summarize {setting: pred(seed,year,month,lead)} against shared truth."""
    import numpy as np

    expected = set(settings())
    if set(cubes) != expected:
        raise ValueError("expected all 160 D0-D3 settings")
    first = next(iter(cubes.values()))
    if not isinstance(first, tuple) or len(first) != 2:
        raise ValueError("each setting must provide (pred, truth)")
    truth = np.asarray(first[1])
    if truth.shape != (YEARS,) + GRID or not np.isfinite(truth).all():
        raise ValueError("invalid development truth shape or values")
    for key, pair in cubes.items():
        if not isinstance(pair, tuple) or len(pair) != 2:
            raise ValueError("each setting must provide (pred, truth)")
        pred, other = np.asarray(pair[0]), np.asarray(pair[1])
        if pred.shape != (len(SEEDS), YEARS) + GRID or not np.isfinite(pred).all():
            raise ValueError("invalid development prediction shape or values")
        if other.shape != truth.shape or not np.array_equal(other, truth):
            raise ValueError("development truth differs across settings")

    all_years, all_seeds = tuple(range(YEARS)), tuple(range(len(SEEDS)))
    full = {key: _metric(pair[0], truth, all_years, all_seeds) for key, pair in cubes.items()}
    full_rank = _rank(full)
    drops = {"drop3": [], "dropseed": []}
    for start in range(YEARS - 3 + 1):
        drops["drop3"].append(
            {
                key: _metric(
                    pair[0], truth, tuple(y for y in all_years if not start <= y < start + 3), all_seeds
                )
                for key, pair in cubes.items()
            }
        )
    for seed in all_seeds:
        drops["dropseed"].append(
            {
                key: _metric(pair[0], truth, all_years, tuple(s for s in all_seeds if s != seed))
                for key, pair in cubes.items()
            }
        )
    ranked_drops = {}
    for prefix, scenarios in drops.items():
        ranked_drops[prefix] = []
        for values in scenarios:
            minimum = min(values.values())
            ranked_drops[prefix].append(
                (_rank(values), {key: value - minimum for key, value in values.items()})
            )

    rows = []
    for key in settings():
        row = dict(
            zip(
                BASE_FIELDS,
                (key[0], key[1], key[2], key[3], full_rank[key] == 1, full_rank[key], full[key]),
            )
        )
        for prefix, scenarios in ranked_drops.items():
            ranks, gaps = [], []
            for rank_map, gap_map in scenarios:
                scenario_rank = rank_map[key]
                ranks.append(scenario_rank)
                gap = gap_map[key]
                if gap < 0 and gap > -1e-12:
                    gap = 0.0
                if gap < 0 or not math.isfinite(gap):
                    raise ValueError("invalid nonnegative selection gap")
                gaps.append(gap)
            row.update(
                {
                    f"{prefix}_wins": sum(rank == 1 for rank in ranks),
                    f"{prefix}_rank_min": min(ranks),
                    f"{prefix}_rank_median": statistics.median(ranks),
                    f"{prefix}_rank_max": max(ranks),
                    f"{prefix}_gap_mean": sum(gaps) / len(gaps),
                    f"{prefix}_gap_max": max(gaps),
                }
            )
        rows.append(row)
    return rows


def _output_path(root, out):
    root, out = Path(root), Path(out)
    if root.is_symlink() or not root.is_dir():
        raise ValueError("invalid run directory")
    if out.name != "selection_stability.csv" or out.parent.resolve() != root.resolve():
        raise ValueError("output must be RUN/selection_stability.csv")
    if out.is_symlink() or out.exists():
        raise ValueError("refusing existing or linked output")
    return out


def _load_cubes(root, locked):
    import numpy as np

    cubes = {}
    shared_truth = None
    for model in MODELS:
        epochs, modes = replay_memory.schedule(model)
        for seed in SEEDS:
            path = root / "dev" / model / str(seed) / "dev.npz"
            relative = f"dev/{model}/{seed}/dev.npz"
            payload = path.read_bytes()
            expected_sha = locked["files"].get(relative)
            if expected_sha is None or hashlib.sha256(payload).hexdigest() != expected_sha:
                raise ValueError("development archive changed after selection audit")
            with np.load(io.BytesIO(payload), allow_pickle=False) as archive:
                pred = archive["pred"]
                truth = archive["truth"]
            if shared_truth is None:
                shared_truth = truth.copy()
            elif not np.array_equal(truth, shared_truth):
                raise ValueError("development truth differs across jobs")
            for ei, epoch in enumerate(epochs):
                for mi, mode in enumerate(modes):
                    for si, step in enumerate(replay_memory.STEPS):
                        key = model, epoch, mode, step
                        if key not in cubes:
                            cubes[key] = [
                                np.empty((len(SEEDS),) + truth.shape, dtype=np.float64),
                                shared_truth,
                            ]
                        cubes[key][0][SEEDS.index(seed)] = pred[ei, mi, si]
    return {key: tuple(value) for key, value in cubes.items()}


def run(root, previous, out):
    root, previous = Path(root), Path(previous)
    target = _output_path(root, out)
    resolved_root, resolved_previous = root.resolve(), previous.resolve()
    if resolved_previous in resolved_root.parents:
        raise ValueError("run directory is nested in previous archive")
    locked, _ = replay_memory.selection_audit(root, previous)
    rows = summarize(_load_cubes(root, locked))
    winner_row = next(row for row in rows if row["primary"])
    winner = (winner_row["model"], winner_row["epoch"], winner_row["mode"], winner_row["step"])
    if locked.get("primary") not in MODELS:
        raise ValueError("locked primary is outside D0-D3")
    lock_key = (
        locked["primary"],
        locked["runs"][locked["primary"]]["epoch"],
        locked["runs"][locked["primary"]]["mode"],
        locked["runs"][locked["primary"]]["step"],
    )
    if winner != lock_key:
        raise ValueError("full selection differs from locked choice")
    with target.open("x", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    return len(rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--previous", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        count = run(args.root, args.previous, args.out)
        print(f"selection stability PASS rows={count}")
        return 0
    except (ValueError, KeyError, OSError, RuntimeError, TypeError, ImportError, IndexError) as exc:
        message = (
            str(exc)
            if isinstance(exc, ValueError) and "/" not in str(exc) and "\\" not in str(exc)
            else type(exc).__name__
        )
        print(f"selection stability FAIL {message}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
