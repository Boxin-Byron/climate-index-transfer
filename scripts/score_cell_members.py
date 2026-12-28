"""Public supplementary aggregates for the locked primary's 40 members."""

import argparse
import csv
import io
import os
import tempfile
from pathlib import Path
import numpy as np
from ocean_cell import contract as c, evaluate as e
from ocean_memory import metrics as m
from ocean_cell.report import counts, equal
from scripts.score_memory_members import bootstrap_all
from validation.replay_memory_members import bootstrap as replay_bootstrap


def load(root, out):
    protocol, ph = c.read_seal(root, "protocol")
    selection, sh = c.read_seal(root, "selection")
    main, mh = c.read_seal(root, "freeze")
    lock, lh = c.read_seal(out, "lock")
    freeze, fh = c.read_seal(out, "freeze")
    c.require(
        Path(lock["root"]).resolve() == root.resolve()
        and lock["protocol_sha256"] == ph
        and lock["selection_sha256"] == sh
        and main["protocol_sha256"] == ph
        and main["selection_sha256"] == sh
        and lock["primary"] == selection["primary"] == main["primary"] == freeze["primary"]
        and lock["chosen"] == selection["chosen"][lock["primary"]] == freeze["chosen"]
        and lock["seeds"] == freeze["seeds"] == list(range(42, 82))
        and freeze["lock_sha256"] == lh,
        "Inconsistent signed run",
    )
    c.require(
        all(c.encode(protocol.get(k)) == c.encode(v) for k, v in c.definition().items())
        and protocol["code_sha256"] == c.sources()
        and main["code_sha256"] == e.code_digests(protocol),
        "Original signed sources differ",
    )
    c.require(
        selection["protocol_sha256"] == ph
        and selection["selector_sha256"] == lock["code_sha256"]["ocean_cell/select.py"],
        "Selection source mismatch",
    )
    c.require(
        set(freeze) == {"version", "lock_sha256", "primary", "chosen", "seeds", "counts", "cells", "replay"}
        and freeze["version"] == 1
        and freeze["counts"] == {"extra_cells": 9240, "replay_cells": 36},
        "Supplement freeze metadata mismatch",
    )
    expected_code = set(c.CORE) | {
        "ocean_cell/select.py",
        "ocean_cell/evaluate.py",
        "ocean/evaluate.py",
        "scripts/cell_members.py",
        "scripts/cell_batch.py",
    }
    c.require(set(lock["code_sha256"]) == expected_code, "Incomplete source signatures")
    for name, digest in lock["code_sha256"].items():
        c.require(c.digest(c.REPO / name) == digest, "Source mismatch")
    c.require(
        all(lock["code_sha256"].get(k) == v for k, v in protocol["code_sha256"].items())
        and all(main["code_sha256"].get(k) == v for k, v in protocol["code_sha256"].items()),
        "Core mismatch",
    )
    c.require(
        main["refit"]
        == {
            k: {x: v[x] for x in ("done_sha256", "model_sha256")}
            for k, v in lock["original_refits"].items()
        }
        and set(main["refit"]) == {c.key(*t) for t in c.tasks()},
        "Original refit index mismatch",
    )
    for family, leads, seeds in (("cells", c.LEADS, range(47, 82)), ("replay", (2, 13, 23), (42,))):
        expected_keys = {
            f"{lock['primary']}/L{l:02d}/S{s:02d}/{seed}"
            for l in leads
            for s in c.SEASONS
            for seed in seeds
        }
        c.require(
            set(freeze[family]) == expected_keys
            and all(
                set(v)
                == {"done_sha256", "pre_sha256", "model_sha256", "pre_state_sha256", "model_state_sha256"}
                and all(c.valid_hash(h) for h in v.values())
                for v in freeze[family].values()
            ),
            "Supplement frozen index mismatch",
        )
    original, oh = c.read_record(root / "eval" / "summary.json")
    extra, _ = c.read_record(out / "predictions.json")
    expected = dict(
        version=1,
        lock_sha256=lh,
        freeze_sha256=fh,
        primary=lock["primary"],
        seeds=list(range(42, 82)),
        threads=1,
        batch_size=32,
        protocol_sha256=ph,
        selection_sha256=sh,
        original_freeze_sha256=mh,
        original_summary_sha256=oh,
        original_predictions_sha256=original["predictions_sha256"],
        godas_data_sha256=original["godas_data_sha256"],
        godas_source_hashes=original["godas_source_hashes"],
        shapes={
            "pred": [40, 34, 12, 22],
            "Hu": [5, 34, 12, 22],
            "Ham": [34, 12, 22],
            "truth": [34, 12, 22],
        },
    )
    c.require(
        set(extra) == set(expected) | {"predictions_sha256"}
        and all(extra[k] == v for k, v in expected.items()),
        "Supplement receipt mismatch",
    )
    c.require(
        original["baseline_audit_sha256"] == main["baseline"]["audit_sha256"]
        and original["baseline_predictions_sha256"]
        == main["baseline"]["artifact_digests"]["predictions_sha256"]
        and original["freeze_sha256"] == mh
        and original["protocol_sha256"] == ph
        and original["selection_sha256"] == sh
        and original["primary"] == lock["primary"]
        and original["code_sha256"] == main["code_sha256"],
        "Original receipt mismatch",
    )

    def arrays(path, sha, shapes):
        payload = c.checked_bytes(path, sha)
        with np.load(io.BytesIO(payload), allow_pickle=False) as z:
            c.require(set(z.files) == set(shapes) and len(z.files) == len(shapes), "Invalid fields")
            a = {k: z[k] for k in z.files}
        for k, shape in shapes.items():
            c.require(
                a[k].dtype == np.float32 and a[k].shape == shape and np.isfinite(a[k]).all(),
                "Invalid array",
            )
        return a

    oldshapes = {
        k: ((34, 12, 22) if k in ("Ham", "truth") else (5, 34, 12, 22))
        for k in (*c.MODELS, "Hu", "Ham", "truth")
    }
    old = arrays(root / "eval" / "predictions.npz", original["predictions_sha256"], oldshapes)
    new = arrays(
        out / "predictions.npz",
        extra["predictions_sha256"],
        {k: tuple(v) for k, v in expected["shapes"].items()},
    )
    c.require(
        np.array_equal(new["pred"][:5], old[lock["primary"]])
        and all(np.array_equal(new[k], old[k]) for k in ("Ham", "Hu", "truth")),
        "Predictions differ",
    )
    return lock["primary"], new


def calculate(primary, arrays, n_boot=10000):
    truth = arrays["truth"].astype("float64")
    members = arrays["pred"].astype("float64")
    pred = {
        primary + "40": members.mean(axis=0),
        primary + "5": members[:5].mean(axis=0),
        "Ham": arrays["Ham"].astype("float64"),
        "Hu": arrays["Hu"].astype("float64").mean(axis=0),
    }
    groups = {
        primary + " seeds " + str(42 + 5 * i) + "-" + str(46 + 5 * i): members[5 * i : 5 * i + 5].mean(
            axis=0
        )
        for i in range(8)
    }
    stats = {k: m._cell_stats(v, truth, np) for k, v in {**pred, **groups}.items()}
    lead = np.arange(2, 24)[None, :]
    masks = {name: np.broadcast_to((lead >= lo) & (lead <= hi), (12, 22)) for name, lo, hi in m.BANDS}

    def agg(st, mask):
        result = {k: float(np.mean(st[k][mask])) for k in ("r", "rmse", "bias", "sd_ratio")}
        result.update(
            n_cells=int(mask.sum()),
            n_r_undefined=int((~np.isfinite(st["r"][mask])).sum()),
            n_sd_ratio_undefined=int((~np.isfinite(st["sd_ratio"][mask])).sum()),
        )
        return result

    bands = [dict(model=k, band=b, **agg(st, mask)) for k, st in stats.items() for b, mask in masks.items()]
    cells = [
        dict(model=k, lead=l, season=s, **agg(stats[k], (np.arange(12)[:, None] == s - 1) & (lead == l)))
        for k in pred
        for l in range(2, 24)
        for s in range(1, 13)
    ]
    axes = []
    for k in pred:
        for axis, vals in (("lead", range(2, 24)), ("season", range(1, 13))):
            for v in vals:
                mask = (
                    np.broadcast_to(lead == v, (12, 22))
                    if axis == "lead"
                    else np.broadcast_to(np.arange(1, 13)[:, None] == v, (12, 22))
                )
                axes.append(dict(model=k, axis=axis, value=v, **agg(stats[k], mask)))
    idx = (
        (np.random.default_rng(20261226).integers(0, 34, size=(n_boot, 12))[:, :, None] + np.arange(3)) % 34
    ).reshape(n_boot, 36)[:, :34]
    comparisons = []
    a = primary + "40"
    for b in (primary + "5", "Ham", "Hu"):
        ci = bootstrap_all(pred[a], pred[b], truth, list(masks.items()), idx)
        replay = replay_bootstrap(pred[a], pred[b], truth, masks, idx)
        for band, mask in masks.items():
            row = dict(model=a, reference=b, band=band, n_boot=n_boot)
            for metric, i in (("r", 0), ("rmse", 1)):
                c.require(
                    ci[band][i][1] == replay[band][i][1]
                    and all(equal(x, y) for x, y in zip(ci[band][i][0], replay[band][i][0])),
                    "Bootstrap mismatch",
                )
                row.update(
                    {
                        "delta_" + metric: float(
                            np.mean(stats[a][metric][mask]) - np.mean(stats[b][metric][mask])
                        ),
                        metric + "_lo": ci[band][i][0][0],
                        metric + "_hi": ci[band][i][0][1],
                        metric + "_n_undef_boot": ci[band][i][1],
                    }
                )
            row.update(counts(stats[a], stats[b], mask))
            comparisons.append(row)
    return dict(bands=bands, cells=cells, axes=axes, comparisons=comparisons)


def run(root, out):
    root, out = Path(root), Path(out)
    target = root / "members"
    c.require(not target.exists() and not target.is_symlink(), "members output already exists")
    primary, arrays = load(root, out)
    tables = calculate(primary, arrays)
    with tempfile.TemporaryDirectory(prefix=".members-", dir=root) as temp:
        folder = Path(temp) / "result"
        folder.mkdir()
        for name, rows in tables.items():
            with (folder / (name + ".csv")).open("x", encoding="utf-8", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(rows[0]))
                writer.writeheader()
                for row in rows:
                    writer.writerow(
                        {
                            k: ("" if isinstance(v, float) and not np.isfinite(v) else v)
                            for k, v in row.items()
                        }
                    )
        if os.name == "nt":
            os.rename(folder, target)
        else:
            # The cluster's shared filesystem need not support renameat2 flags.
            import fcntl

            lock = root / ".members-publish.lock"
            c.require(not lock.is_symlink(), "Linked publication lock")
            with lock.open("a+b") as handle:
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
                c.require(not target.exists() and not target.is_symlink(), "Target already published")
                os.rename(folder, target)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    a = p.parse_args()
    run(a.root, a.out)


if __name__ == "__main__":
    main()
