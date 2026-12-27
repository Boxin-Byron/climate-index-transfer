"""Read-only independent receipt, SODA-development replay and score audit."""

import argparse
import hashlib
import io
from itertools import combinations
import math
from pathlib import Path
import sys

from validation import replay_memory as rm


MODELS = ("E0", "E1", "E2")
ALL_MODELS = ("C",) + MODELS
MODES = ("full", "head")
SEEDS = rm.SEEDS
STEPS = rm.STEPS
CUBE = rm.DEV_SHAPE
BANDS = ("2-23", "8-19", "13-23", "JAS_8-19")
C_PARAMS, C_HEAD = 289245, 29201
EXTRA = {"E0": 72, "E1": 432, "E2": 720}
ARTIFACTS = ("pre04.pt", "full072.pt", "full240.pt", "head072.pt", "head240.pt", "dev.npz")
CODE = rm.CORE | {
    "ocean/select.py",
    "ocean_memory/__init__.py",
    "ocean_memory/models.py",
    "ocean_memory/controls.py",
    "ocean_memory/training.py",
    "ocean_memory/select.py",
    "scripts/memory_members.py",
    "ocean_routing/__init__.py",
    "ocean_routing/models.py",
    "ocean_routing/training.py",
    "ocean_routing/PLAN.md",
}
HEAD = {"lead_embed", "target_month_embed", "cross_attn", "out_norm", "head"}
PAIRS = (
    ("E0", "C"),
    ("E1", "C"),
    ("E2", "C"),
    ("E1", "E0"),
    ("E2", "E1"),
    ("E0_off", "E0"),
    ("E1_off", "E1"),
    ("E2_off", "E2"),
)
BAND_KEYS = ("model", "mode", "step", "neutral", "band")
CELL_KEYS = ("model", "season", "lead")
CONTRAST_KEYS = ("mode", "contrast", "band")
need, same = rm.need, rm.same


def calendar_indices():
    """Absolute calendar-month derivation from target center month and lead."""
    import numpy as np

    # SODA inputs start January 1871; row 77 begins January 1950.
    target_center = 12 * (np.arange(1950, 1973) - 1871)[:, None, None]
    target_center = target_center + np.arange(1, 13)[None, :, None]
    absolute = target_center - np.arange(2, 24)[None, None, :]
    origins = np.unique(absolute)
    need(np.array_equal(origins, np.arange(926, 1223)), "invalid calendar support")
    return origins, np.searchsorted(origins, absolute)


def archive_hash(archive):
    """Fingerprint the reconstructed SODA archive in the signed format."""
    import numpy as np

    need(archive.name == "SODA", "invalid source archive")
    entries = {}
    for key in rm.ARRAY_NAMES:
        value = np.ascontiguousarray(getattr(archive, key))
        sha = hashlib.sha256(f"shape={value.shape};dtype={value.dtype.str};".encode("utf-8"))
        sha.update(memoryview(value).cast("B"))
        entries[key] = dict(shape=list(value.shape), dtype=str(value.dtype), sha256=sha.hexdigest())
    lines = ["archive=SODA\n"]
    lines.extend(f"{k}:{v['shape']}:{v['dtype']}:{v['sha256']}\n" for k, v in entries.items())
    return dict(name="SODA", arrays=entries, sha256=rm.hash_lines(lines))


def _check_val(arr):
    import numpy as np

    pred, truth = arr["pred"].astype(np.float64), arr["truth"]
    val = np.sqrt(np.mean(np.square(pred - truth), axis=-3)).mean(axis=(-2, -1))
    need(
        np.all(arr["fit_rmse"] >= 0)
        and np.all(arr["val_rmse"] >= 0)
        and np.max(np.abs(val - arr["val_rmse"])) <= 1e-7,
        "invalid saved RMSE",
    )
    need(
        np.array_equal(pred[0, 0], pred[1, 0])
        and arr["fit_rmse"][0, 0] == arr["fit_rmse"][1, 0]
        and arr["val_rmse"][0, 0] == arr["val_rmse"][1, 0],
        "step-zero modes differ",
    )


def _directory(path):
    need(path.is_dir() and not path.is_symlink(), "invalid directory")
    return path


def signed_arrays(path, sha, shapes):
    import numpy as np

    rm.regular(path)
    payload = path.read_bytes()
    need(hashlib.sha256(payload).hexdigest() == sha, "array digest mismatch")
    with np.load(io.BytesIO(payload), allow_pickle=False) as content:
        need(
            len(content.files) == len(shapes) and set(content.files) == set(shapes), "invalid archive keys"
        )
        result = {}
        for key, shape in shapes.items():
            value = content[key]
            need(
                value.shape == shape and value.dtype.kind == "f" and np.isfinite(value).all(),
                "invalid numeric array",
            )
            result[key] = value.astype(np.float64, copy=False)
    return result


def receive(root, reference, repo=rm.REPO):
    """Verify R2 C-only lineage and each current run's immutable signed inputs."""
    import numpy as np

    for directory in (root, reference, reference / "dev", reference / "dev" / "C"):
        _directory(directory)
    run_path = root / "run.json"
    run = rm.json_file(run_path)
    run_sha = rm.hash_file(run_path)
    required = dict(config=rm.config((4,)), epoch=4, modes=list(MODES), steps=list(STEPS))
    need(
        set(run)
        == set(required)
        | {
            "data_digest",
            "reference_selection_sha256",
            "reference_freeze_sha256",
            "code_sha256",
            "threads",
            "runtime",
        },
        "run schema mismatch",
    )
    for k, v in required.items():
        same(run[k], v, f"run {k} mismatch")
    need(set(run["code_sha256"]) == CODE, "run code manifest mismatch")
    for name in CODE:
        rm.signed(repo / name, run["code_sha256"][name])
    need(type(run["threads"]) is int and run["threads"] > 0, "invalid run thread count")
    runtime = run["runtime"]
    need(
        set(runtime) == {"python", "numpy", "torch", "machine"}
        and all(isinstance(v, str) and v.strip() for v in runtime.values()),
        "invalid runtime",
    )
    data = run["data_digest"]
    rm.data_check(data, rm.DEV_COUNTS, ("CMIP5", "SODA"))

    sel_path, freeze_path = reference / "selection.json", reference / "freeze.json"
    selection_sha = rm.signed(sel_path, run["reference_selection_sha256"])
    freeze_sha = rm.signed(freeze_path, run["reference_freeze_sha256"])
    selection, freeze = rm.json_file(sel_path), rm.json_file(freeze_path)
    same(selection["schema_version"], 1, "reference schema mismatch")
    same(selection["seeds"], list(SEEDS), "reference seed set mismatch")
    for k, v in dict(
        schema_version=1,
        selection_sha256=selection_sha,
        seeds=list(SEEDS),
        runs=selection["runs"],
        dev_summary_sha256=selection["dev_summary_sha256"],
    ).items():
        same(freeze[k], v, f"reference freeze {k} mismatch")
    summary_path = reference / "dev_summary.csv"
    rm.signed(summary_path, selection["dev_summary_sha256"])
    for label, mode in (("CR", "full"), ("CH", "head")):
        same(
            selection["runs"][label],
            dict(model="C", mode=mode, epoch=4, step=72),
            "reference schedule mismatch",
        )
    same(selection["data_digest"], data, "reference data mismatch")
    source_shas = {k: v["sha256"] for k, v in data["archives"].items()}
    same(selection["data_sha256"], source_shas, "reference archive digest mismatch")

    records, members, signatures = (
        {},
        {},
        [(run_path, run_sha), (sel_path, selection_sha), (freeze_path, freeze_sha)],
    )
    signatures.append((summary_path, selection["dev_summary_sha256"]))
    signatures.extend((repo / name, run["code_sha256"][name]) for name in CODE)
    truth = None
    reference_shape = (1, 2, 5)
    rm.directories(reference / "dev" / "C", map(str, SEEDS))
    need(set(selection["dev_artifacts"]["C"]) == set(map(str, SEEDS)), "reference seed receipts mismatch")
    for seed in SEEDS:
        prefix = f"dev/C/{seed}"
        directory = reference / prefix
        files = {
            name: rm.signed(directory / name, selection["files"][f"{prefix}/{name}"])
            for name in ("done.json", "dev.npz", "pre04.pt")
        }
        signatures.extend((directory / name, sha) for name, sha in files.items())
        same(
            selection["dev_artifacts"]["C"][str(seed)],
            dict(
                done_sha256=files["done.json"],
                dev_sha256=files["dev.npz"],
                pre_sha256={"4": files["pre04.pt"]},
            ),
            "reference member digest mismatch",
        )
        done = rm.json_file(directory / "done.json")
        expected = dict(
            stage="develop",
            model="C",
            seed=seed,
            config=required["config"],
            epochs=[4],
            steps=list(STEPS),
            modes=list(MODES),
            threads=run["threads"],
            data_digest=data,
            data_sha256=source_shas,
            dev_sha256=files["dev.npz"],
            pre_sha256={"4": files["pre04.pt"]},
        )
        for k, v in expected.items():
            same(done[k], v, f"reference member {k} mismatch")
        rm.telemetry(done)
        rm.code_check(done["code_sha256"], done["code_digest"], repo, model="C")
        same(done["params"], C_PARAMS, "reference parameter count mismatch")
        same(selection["params"]["C"], C_PARAMS, "selection parameter count mismatch")
        same(done["trainable"], C_PARAMS, "reference default parameter count mismatch")
        same(done["mode_trainable"], dict(full=C_PARAMS, head=C_HEAD), "reference transfer counts mismatch")
        same(
            done["pred_shape"], list(reference_shape + CUBE), "reference prediction shape receipt mismatch"
        )
        same(done["truth_shape"], list(CUBE), "reference truth shape receipt mismatch")
        arr = signed_arrays(
            directory / "dev.npz",
            files["dev.npz"],
            dict(
                pred=reference_shape + CUBE, truth=CUBE, fit_rmse=reference_shape, val_rmse=reference_shape
            ),
        )
        arr = {k: v if k == "truth" else v[0] for k, v in arr.items()}
        _check_val(arr)
        if truth is None:
            truth = arr["truth"]
            signature = hashlib.sha256(np.ascontiguousarray(truth, dtype="<f4").tobytes()).hexdigest()
            same(signature, selection["truth_sha256"], "reference truth digest mismatch")
        need(np.array_equal(truth, arr["truth"]), "reference truth mismatch")
        records["C", seed] = arr

    rm.directories(root / "dev", MODELS)
    for model in MODELS:
        rm.directories(root / "dev" / model, map(str, SEEDS))
        for seed in SEEDS:
            directory = root / "dev" / model / str(seed)
            done_path = directory / "done.json"
            done = rm.json_file(done_path)
            signatures.append((done_path, rm.hash_file(done_path)))
            for k, v in dict(run, model=model, seed=seed).items():
                same(done[k], v, f"member {k} mismatch")
            rm.telemetry(done)
            same(done["params"], C_PARAMS + EXTRA[model], "routing parameter count mismatch")
            same(
                done["mode_trainable"],
                dict(full=C_PARAMS + EXTRA[model], head=C_HEAD + EXTRA[model]),
                "routing transfer counts mismatch",
            )
            need(
                type(done["resumed"]) is bool
                and type(done["cmip5_sec"]) in (float, int)
                and math.isfinite(done["cmip5_sec"])
                and done["cmip5_sec"] >= 0,
                "invalid routing telemetry",
            )
            need(set(done["artifacts"]) == set(ARTIFACTS), "routing artifact set mismatch")
            for name in ARTIFACTS:
                signatures.append((directory / name, rm.signed(directory / name, done["artifacts"][name])))
            arr = signed_arrays(
                directory / "dev.npz",
                done["artifacts"]["dev.npz"],
                dict(pred=(2, 5) + CUBE, neutral=(2,) + CUBE, truth=CUBE, fit_rmse=(2, 5), val_rmse=(2, 5)),
            )
            need(np.array_equal(truth, arr["truth"]), "routing truth mismatch")
            _check_val(arr)
            records[model, seed] = arr
            members[model, seed] = done
    receipt = dict(
        reference_selection_sha256=selection_sha,
        reference_freeze_sha256=freeze_sha,
        members=15,
        reference_members=5,
    )
    return records, truth, members, receipt, data["archives"]["SODA"], signatures


def install_state(network, path, sha):
    import torch

    rm.regular(path)
    payload = path.read_bytes()
    need(hashlib.sha256(payload).hexdigest() == sha, "state digest mismatch")
    weights = torch.load(io.BytesIO(payload), map_location="cpu", weights_only=True)
    expected = network.state_dict()
    need(isinstance(weights, dict) and set(weights) == set(expected), "invalid state keys")
    for key, value in weights.items():
        need(
            torch.is_tensor(value)
            and value.dtype == expected[key].dtype
            and value.shape == expected[key].shape
            and bool(torch.isfinite(value).all()),
            "invalid state tensor",
        )
    network.load_state_dict(weights, strict=True)
    return weights


def forecast(network, archive, origins, slots, batch_size, neutral=False):
    import numpy as np
    import torch

    chunks = []
    with torch.inference_mode():
        for start in range(0, len(origins), batch_size):
            months = origins[start : start + batch_size]
            x = np.stack([archive.fields[0, i - 2 : i + 1] for i in months])
            wet = np.repeat(archive.wet, len(months), axis=0)
            values = network(
                torch.from_numpy(x), torch.from_numpy(months % 12), torch.from_numpy(wet), neutral=neutral
            )
            result = values.cpu().numpy()
            need(result.shape == (len(months), 22) and np.isfinite(result).all(), "invalid forecast")
            chunks.append(result)
    return np.concatenate(chunks)[slots, np.arange(22)]


def replay(root, archive, truth, records, members, batch_size):
    import numpy as np
    import torch
    from ocean_routing import models

    labels = np.repeat(archive.labels[0, 77:100, :, None], 22, axis=2)
    need(labels.shape == CUBE and np.array_equal(labels, truth), "SODA labels mismatch")
    origins, slots = calendar_indices()
    maximum, neutral_maximum, n, n_neutral = 0.0, 0.0, 0, 0
    for (model, seed), done in members.items():
        directory = root / "dev" / model / str(seed)
        network = models.build(model, months=3).cpu().eval()
        params = dict(network.named_parameters())
        total = sum(p.numel() for p in params.values())
        head = sum(p.numel() for k, p in params.items() if k.split(".")[0] in HEAD)
        same(total, done["params"], "architecture parameter count mismatch")
        same(done["mode_trainable"], dict(full=total, head=head), "architecture transfer count mismatch")
        pre = install_state(network, directory / "pre04.pt", done["artifacts"]["pre04.pt"])
        locked = [k for k in pre if k not in params or k.split(".")[0] not in HEAD]
        for mi, mode in enumerate(MODES):
            for step in (72, 240):
                name = f"{mode}{step:03d}.pt"
                actual = install_state(network, directory / name, done["artifacts"][name])
                if mode == "head":
                    need(
                        all(torch.equal(actual[k], pre[k]) for k in locked),
                        "head transfer changed locked state",
                    )
                pred = forecast(network, archive, origins, slots, batch_size)
                error = float(
                    np.max(
                        np.abs(
                            pred.astype(np.float64) - records[model, seed]["pred"][mi, STEPS.index(step)]
                        )
                    )
                )
                need(error <= rm.REPLAY_TOL, "normal replay exceeds tolerance")
                maximum = max(maximum, error)
                n += 1
                if step == 72:
                    off = forecast(network, archive, origins, slots, batch_size, neutral=True)
                    error = float(
                        np.max(np.abs(off.astype(np.float64) - records[model, seed]["neutral"][mi]))
                    )
                    need(error <= rm.REPLAY_TOL, "neutral replay exceeds tolerance")
                    neutral_maximum = max(neutral_maximum, error)
                    n_neutral += 1
    need(n == 60 and n_neutral == 30, "incomplete routing replay")
    return n, n_neutral, len(origins), maximum, neutral_maximum


def band_masks():
    import numpy as np

    # Month 1 denotes January. The target season is indexed by its first month,
    # while the lead is measured to its middle month.
    masks = {band: np.zeros((12, 22), dtype=bool) for band in BANDS}
    for s in range(12):
        for lead in range(2, 24):
            origin_month = (s + 1 - lead) % 12 + 1
            masks["2-23"][s, lead - 2] = True
            masks["8-19"][s, lead - 2] = 8 <= lead <= 19
            masks["13-23"][s, lead - 2] = 13 <= lead <= 23
            masks["JAS_8-19"][s, lead - 2] = 8 <= lead <= 19 and 7 <= origin_month <= 9
    need([int(m.sum()) for m in masks.values()] == [264, 144, 132, 36], "invalid band masks")
    return masks


def metrics(prediction, truth):
    """Calculate independent population skill across the year axis."""
    import numpy as np

    p, y = np.asarray(prediction, dtype=np.float64), np.asarray(truth, dtype=np.float64)
    p = p - p[..., :1, :, :]
    y = y - y[..., :1, :, :]
    p -= np.mean(p, axis=-3, keepdims=True)
    y -= np.mean(y, axis=-3, keepdims=True)
    # The decision rule uses a strict sign, so preserve the specified
    # population normalization before taking each standard deviation. An
    # algebraic rearrangement can change the sign of an exact tie in float64.
    pred_sd = np.sqrt(np.mean(p * p, axis=-3))
    obs_sd = np.sqrt(np.mean(y * y, axis=-3))
    covariance = np.mean(p * y, axis=-3)
    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.divide(covariance, pred_sd * obs_sd)
        ratio = np.full_like(pred_sd, np.nan)
        np.divide(pred_sd, obs_sd, out=ratio, where=obs_sd > 0)
    difference = np.asarray(prediction, dtype=np.float64) - truth
    return dict(
        r=np.clip(r, -1.0, 1.0),
        rmse=np.sqrt(np.mean(difference * difference, axis=-3)),
        bias=np.mean(difference, axis=-3),
        sd_ratio=ratio,
    )


def band_values(skill, mask):
    import numpy as np

    return {k: float(np.mean(v[mask])) for k, v in skill.items()}


def block_indices(draws=10000):
    import numpy as np

    n_year = 23
    starts = np.random.default_rng(20261226).integers(n_year, size=(draws, 8))
    lookup = np.array([[(start + k) % n_year for k in range(3)] for start in range(n_year)])
    return lookup[starts].reshape(draws, -1)[:, :n_year]


def intervals(ensembles, truth, masks, indices, batch_size=128):
    """Use the same circular year-block draws for every contrast and cell."""
    import numpy as np

    draw_stats = {
        (name, band, metric): np.empty(len(indices), dtype=np.float64)
        for name in ensembles
        for band in masks
        for metric in ("r", "rmse")
    }
    for start in range(0, len(indices), batch_size):
        stop = min(start + batch_size, len(indices))
        ix = indices[start:stop]
        sampled_truth = truth[ix]
        for name, pred in ensembles.items():
            skill = metrics(pred[ix], sampled_truth)
            for band, mask in masks.items():
                for metric in ("r", "rmse"):
                    draw_stats[name, band, metric][start:stop] = np.mean(skill[metric][:, mask], axis=1)
    result = {}
    for a, b in PAIRS:
        for band in masks:
            for metric in ("r", "rmse"):
                delta = draw_stats[a, band, metric] - draw_stats[b, band, metric]
                finite = delta[np.isfinite(delta)]
                bounds = np.percentile(finite, [2.5, 97.5]).tolist() if finite.size else [None, None]
                result[a, b, band, metric] = (*bounds, int(delta.size - finite.size))
    return result


def calculate(records, truth, indices):
    """Independent score rows from signed saved predictions and scalar traces."""
    import numpy as np

    masks = band_masks()
    bands, cells, contrasts = [], [], []
    selected = {mode: {} for mode in MODES}
    for model in ALL_MODELS:
        for mi, mode in enumerate(MODES):
            for si, step in enumerate(STEPS):
                for off in range(2 if step == 72 and model != "C" else 1):
                    jobs = [records[model, seed] for seed in SEEDS]
                    members = np.stack([j["neutral"][mi] if off else j["pred"][mi, si] for j in jobs])
                    ensemble = np.mean(members, axis=0, dtype=np.float64)
                    skill = metrics(ensemble, truth)
                    member_rmse = np.sqrt(np.mean(np.square(members.astype(np.float64) - truth), axis=1))
                    if step == 72:
                        selected[mode][model + ("_off" if off else "")] = ensemble
                    for band, mask in masks.items():
                        row = dict(
                            model=model,
                            mode=mode,
                            step=step,
                            neutral=off,
                            band=band,
                            n_cells=int(mask.sum()),
                            **band_values(skill, mask),
                        )
                        row["mean_member_rmse"] = float(np.mean(member_rmse[:, mask]))
                        row["mean_fit_rmse"] = row["n_fit_down_val_up_prev"] = ""
                        if band == "2-23" and not off:
                            row["mean_fit_rmse"] = float(np.mean([j["fit_rmse"][mi, si] for j in jobs]))
                            if si:
                                row["n_fit_down_val_up_prev"] = sum(
                                    int(
                                        j["fit_rmse"][mi, si] < j["fit_rmse"][mi, si - 1]
                                        and j["val_rmse"][mi, si] > j["val_rmse"][mi, si - 1]
                                    )
                                    for j in jobs
                                )
                        bands.append(row)
                    if step == 72 and mode == "full" and not off:
                        for s in range(1, 13):
                            for lead in range(2, 24):
                                cells.append(
                                    dict(
                                        model=model,
                                        season=s,
                                        lead=lead,
                                        origin_month=(s - lead) % 12 + 1,
                                        **{k: float(v[s - 1, lead - 2]) for k, v in skill.items()},
                                    )
                                )
    for mode, ensembles in selected.items():
        boot = intervals(ensembles, truth, masks, indices)
        all_skill = {name: metrics(values, truth) for name, values in ensembles.items()}
        for a, b in PAIRS:
            for band, mask in masks.items():
                row = dict(mode=mode, contrast=a + "-" + b, band=band)
                for metric in ("r", "rmse"):
                    row["delta_" + metric] = float(
                        np.mean(all_skill[a][metric][mask]) - np.mean(all_skill[b][metric][mask])
                    )
                    low, high, missing = boot[a, b, band, metric]
                    row.update(
                        {metric + "_low": low, metric + "_high": high, metric + "_undefined_draws": missing}
                    )
                contrasts.append(row)
    need((len(bands), len(cells), len(contrasts)) == (184, 1056, 64), "incomplete score calculation")
    return bands, cells, contrasts


def compare_value(actual, expected, csv=False):
    if expected is None or isinstance(expected, float) and not math.isfinite(expected):
        need(actual == "" if csv else actual is None, "undefined score mismatch")
    elif isinstance(expected, float):
        need(csv or type(actual) in (int, float), "invalid numeric score")
        rm.close(actual, expected, "numeric score mismatch")
    elif csv:
        need(actual == str(expected), "score field mismatch")
    else:
        same(actual, expected, "summary field mismatch")


def compare_table(path, keys, expected):
    actual = rm.rows_by(path, keys)
    need(set(actual) == {tuple(str(r[k]) for k in keys) for r in expected}, "score row keys mismatch")
    for row in expected:
        saved = actual[tuple(str(row[k]) for k in keys)]
        need(set(saved) == set(row), "score column mismatch")
        for k, v in row.items():
            compare_value(saved[k], v, csv=True)


def compare_summary(actual, expected):
    if isinstance(expected, dict):
        need(isinstance(actual, dict) and set(actual) == set(expected), "summary keys mismatch")
        for key in expected:
            compare_summary(actual[key], expected[key])
    elif isinstance(expected, list):
        need(isinstance(actual, list) and len(actual) == len(expected), "summary list mismatch")
        for a, b in zip(actual, expected):
            compare_summary(a, b)
    else:
        compare_value(actual, expected)


def score_audit(directory, records, truth, receipt, indices):
    _directory(directory)
    bands, cells, contrasts = calculate(records, truth, indices)
    for name, keys, rows in (
        ("bands", BAND_KEYS, bands),
        ("cells", CELL_KEYS, cells),
        ("contrasts", CONTRAST_KEYS, contrasts),
    ):
        compare_table(directory / (name + ".csv"), keys, rows)
    primary = [
        r for r in contrasts if r["mode"] == "full" and r["contrast"] == "E2-C" and r["band"] in BANDS[:3]
    ]
    eligible = all(
        math.isfinite(r["delta_r"])
        and math.isfinite(r["delta_rmse"])
        and r["delta_r"] > 0
        and r["delta_rmse"] < 0
        for r in primary
    )
    summary = dict(
        primary=dict(
            comparison="E2-C", mode="full", step=72, bands=primary, historical_review_basis=eligible
        ),
        scope="SODA development only; no deployment or model selection",
        receipt=receipt,
        bootstrap=dict(draws=10000, seed=20261226, block_years=3),
    )
    compare_summary(rm.json_file(directory / "summary.json"), summary)
    return len(bands), len(cells), len(contrasts), eligible


def audit(root, reference, data, threads=4, batch_size=32):
    import torch
    from ocean import data as od

    roots = [Path(p) for p in (root, reference, data)]
    for path in roots:
        _directory(path)
    root, reference, data = [p.resolve() for p in roots]
    need(
        all(
            a != b and a not in b.parents and b not in a.parents
            for a, b in combinations((root, reference, data), 2)
        ),
        "run directories overlap",
    )
    need(
        type(threads) is int and threads > 0 and type(batch_size) is int and batch_size > 0,
        "invalid execution sizes",
    )
    torch.set_num_threads(threads)
    records, truth, members, receipt, soda_signature, signatures = receive(root, reference)
    for filename in (od.SOURCES["SODA"].input_file, od.SOURCES["SODA"].label_file):
        rm.regular(data / filename)
    # Only SODA validation is evaluated. The full archive hash is an integrity
    # check against the training and reference receipts, not an extra dataset.
    archive = od.load_archive(data, "SODA")
    same(archive_hash(archive), soda_signature, "SODA data digest mismatch")
    states, neutral, inputs, maximum, neutral_maximum = replay(
        root, archive, truth, records, members, batch_size
    )
    scores = root / "scores"
    _directory(scores)
    signatures.extend(
        (scores / name, rm.hash_file(scores / name))
        for name in ("bands.csv", "cells.csv", "contrasts.csv", "summary.json")
    )
    bands, cells, contrasts, eligible = score_audit(scores, records, truth, receipt, block_indices())
    for path, sha in signatures:
        rm.signed(path, sha)
    return dict(
        states=states,
        neutral=neutral,
        inputs=inputs,
        max_abs=maximum,
        neutral_max_abs=neutral_maximum,
        bands=bands,
        cells=cells,
        contrasts=contrasts,
        eligible=eligible,
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "reference", "data"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args(argv)
    try:
        result = audit(args.root, args.reference, args.data, args.threads, args.batch_size)
    except Exception as exc:
        # Exception messages from I/O libraries can contain private paths.
        print(f"routing FAIL {type(exc).__name__}", file=sys.stderr)
        return 1
    print(
        "routing PASS members=15 reference_development_members=5 "
        f"normal_states={result['states']} neutral_replays={result['neutral']} unique_inputs={result['inputs']} "
        f"max_abs={result['max_abs']:.9g} neutral_max_abs={result['neutral_max_abs']:.9g} "
        f"band_rows={result['bands']} cell_rows={result['cells']} contrast_rows={result['contrasts']} "
        f"bootstrap_draws=10000 historical_review_basis={str(result['eligible']).lower()}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
