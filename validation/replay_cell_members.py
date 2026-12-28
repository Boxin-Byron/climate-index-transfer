"""Independent, read-only audit of the locked primary's 40-member supplement."""

import argparse
import hashlib
import itertools
import json
from pathlib import Path
import sys

from validation import replay_cell as cells
from validation import replay_memory as audit


EXTRA_SEEDS = tuple(range(47, 82))
ALL_SEEDS = cells.SEEDS + EXTRA_SEEDS
REPLAY_LEADS = (2, 13, 23)
ADDED_COUNT = 9240
REPLAY_COUNT = 36
SUPPLEMENT_CODE = {"scripts/cell_members.py", "scripts/cell_batch.py"}
CODE = (
    cells.CORE | {"ocean_cell/select.py", "ocean_cell/evaluate.py", "ocean/evaluate.py"} | SUPPLEMENT_CODE
)
need, same, signed = audit.need, audit.same, audit.signed


def tasks(model, replay=False):
    leads = REPLAY_LEADS if replay else cells.LEADS
    seeds = (42,) if replay else EXTRA_SEEDS
    return itertools.product((model,), leads, cells.SEASONS, seeds)


def disjoint_siblings(root, out, data):
    need(
        data.is_dir() and all(p.is_dir() and not p.is_symlink() for p in (root, out)),
        "invalid audit directory",
    )
    root, out, data = (p.resolve() for p in (root, out, data))
    need(root != out and root.parent == out.parent, "supplement must use a separate sibling directory")
    for p in (root, out):
        need(
            p != data and p not in data.parents and data not in p.parents,
            "run and data directories overlap",
        )
    return root, out, data


def root_lock_audit(root, out, data, repo):
    protocol, psha, selection, ssha, pre_sources = cells.selection_audit(root, data, repo)
    model = selection["primary"]
    chosen = selection["chosen"][model]
    lock, lock_sha = cells.read_seal(out, "lock")
    required = dict(
        version=1,
        root=str(root.resolve()),
        protocol_sha256=psha,
        selection_sha256=ssha,
        primary=model,
        chosen=chosen,
        params=protocol["params"][model],
        threads=1,
        runtime=protocol["runtime"],
        archives=protocol["archives"],
        data_files=protocol["data_files"],
        seeds=list(ALL_SEEDS),
        supplement_seeds=list(EXTRA_SEEDS),
        leads=list(cells.LEADS),
        seasons=list(cells.SEASONS),
        replay_seed=42,
        replay_leads=list(REPLAY_LEADS),
    )
    same(
        sorted(lock),
        sorted(set(required) | {"code_sha256", "original_refits"}),
        "unexpected supplemental lock fields",
    )
    for field, value in required.items():
        same(lock[field], value, "supplemental lock differs from original protocol or selection")
    cells.checked_code(lock["code_sha256"], CODE, repo)
    same(
        {k: lock["code_sha256"][k] for k in cells.CORE}, protocol["code_sha256"], "locked core code differs"
    )
    same(
        lock["code_sha256"]["ocean_cell/select.py"], selection["selector_sha256"], "locked selector differs"
    )
    same(
        sorted(lock["original_refits"]),
        sorted(map(cells.identity, cells.TASKS)),
        "incomplete original refit index",
    )
    cells.check_tree(root, "refit")
    used = set()
    for task in cells.TASKS:
        name = cells.identity(task)
        entry = lock["original_refits"][name]
        need(
            set(entry) == {"done_sha256", "model_sha256", "pre_sha256", "dev_done_sha256"},
            "invalid original refit index",
        )
        old = cells.receipt(root / "refit" / name, task, "refit", psha, {"model.pt"}, entry["done_sha256"])
        schedule = selection["chosen"][task[0]]
        pre_name = f"pre{schedule['pre_epoch']:02d}.pt"
        expected = dict(
            schedule,
            selection_sha256=ssha,
            dev_done_sha256=selection["development"][name],
            pre_sha256=pre_sources[name][pre_name],
        )
        for key, value in expected.items():
            same(old[key], value, "original refit provenance differs")
        same(entry["pre_sha256"], old["pre_sha256"], "original selected pretraining digest differs")
        same(entry["dev_done_sha256"], expected["dev_done_sha256"], "original development digest differs")
        same(entry["model_sha256"], old["artifacts"]["model.pt"], "original refit digest differs")
        need(entry["model_sha256"] not in used, "duplicate original refit")
        used.add(entry["model_sha256"])
    return lock, lock_sha, selection


def canonical_sha(value):
    payload = json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def tensor_signatures(network):
    """Verify the recorded exact dtype, shape and bytes without training code."""
    entries = {}
    for name, value in network.state_dict().items():
        descriptor = (
            json.dumps([str(value.dtype), list(value.shape)], indent=2, sort_keys=True, allow_nan=False)
            + "\n"
        )
        sha = hashlib.sha256(descriptor.encode("utf-8"))
        sha.update(value.detach().cpu().contiguous().numpy().tobytes(order="C"))
        entries[name] = sha.hexdigest()
    return canonical_sha(entries), entries


def same_state(actual, expected):
    """Exact tensor bytes, including dtypes, dimensions and signs of zero."""
    actual_state, expected_state = actual.state_dict(), expected.state_dict()
    need(actual_state.keys() == expected_state.keys(), "replay tensor names differ")
    for name, ref in expected_state.items():
        other = actual_state[name]
        need(other.shape == ref.shape and other.dtype == ref.dtype, "replay tensor metadata differs")
        need(
            other.detach().cpu().contiguous().numpy().tobytes()
            == ref.detach().cpu().contiguous().numpy().tobytes(),
            "replay tensor bytes differ",
        )


def check_tree(out, model, replay):
    directory = out / ("replay" if replay else "cells")
    leads = REPLAY_LEADS if replay else cells.LEADS
    seeds = ("42",) if replay else tuple(map(str, EXTRA_SEEDS))
    cells.exact_children(directory, (model,))
    cells.exact_children(directory / model, (f"L{lead:02d}" for lead in leads))
    for lead in leads:
        lead_dir = directory / model / f"L{lead:02d}"
        cells.exact_children(lead_dir, (f"S{season:02d}" for season in cells.SEASONS))
        for season in cells.SEASONS:
            cells.exact_children(lead_dir / f"S{season:02d}", seeds, workers=True)


def extra_receipt(root, out, lock, lock_sha, task, entry, replay):
    model, lead, season, seed = task
    name = cells.identity(task)
    directory = out / ("replay" if replay else "cells") / name
    pre_name = f"pre{lock['chosen']['pre_epoch']:02d}.pt"
    files = {pre_name, "model.pt"}
    need(
        {p.name for p in directory.iterdir()} == files | {"done.json"}, "unexpected supplemental cell files"
    )
    need(
        set(entry)
        == {"done_sha256", "pre_sha256", "model_sha256", "pre_state_sha256", "model_state_sha256"},
        "supplemental freeze entry fields differ",
    )
    signed(directory / "done.json", entry["done_sha256"])
    done = audit.json_file(directory / "done.json")
    expected = dict(
        version=1,
        stage="replay" if replay else "supplement",
        model=model,
        lead=lead,
        season=season,
        seed=seed,
        lock_sha256=lock_sha,
        protocol_sha256=lock["protocol_sha256"],
        selection_sha256=lock["selection_sha256"],
        params=lock["params"],
        threads=1,
        **lock["chosen"],
    )
    same(
        sorted(done),
        sorted(set(expected) | {"elapsed_sec", "artifacts", "state_sha256", "replay"}),
        "supplemental receipt keys differ",
    )
    for key, value in expected.items():
        same(done[key], value, "supplemental cell identity differs")
    audit.telemetry(done)
    same(
        done["artifacts"],
        {pre_name: entry["pre_sha256"], "model.pt": entry["model_sha256"]},
        "supplemental file digest differs",
    )
    same(
        done["state_sha256"],
        {pre_name: entry["pre_state_sha256"], "model.pt": entry["model_state_sha256"]},
        "supplemental tensor signature receipt differs",
    )
    pre = cells.load_network(directory / pre_name, entry["pre_sha256"], model)
    refit = cells.load_network(directory / "model.pt", entry["model_sha256"], model)
    pre_state, pre_tensors = tensor_signatures(pre)
    refit_state, refit_tensors = tensor_signatures(refit)
    same(pre_state, entry["pre_state_sha256"], "supplemental pre tensor signature differs")
    same(refit_state, entry["model_state_sha256"], "supplemental refit tensor signature differs")
    if lock["chosen"]["ft_epoch"] == 0:
        same_state(refit, pre)
    if replay:
        original = lock["original_refits"][name]
        old_pre = cells.load_network(root / "dev" / name / pre_name, original["pre_sha256"], model)
        old_refit = cells.load_network(root / "refit" / name / "model.pt", original["model_sha256"], model)
        same_state(pre, old_pre)
        same_state(refit, old_refit)
        same(
            done["replay"],
            {
                pre_name: dict(
                    original_sha256=original["pre_sha256"], state_sha256=pre_state, tensors=pre_tensors
                ),
                "model.pt": dict(
                    original_sha256=original["model_sha256"],
                    state_sha256=refit_state,
                    tensors=refit_tensors,
                ),
            },
            "recorded deterministic replay evidence differs",
        )
    else:
        same(done["replay"], None, "new seed unexpectedly contains replay evidence")
    return pre_state, refit_state


def original_primary_states(root, lock):
    """Read all five original primary members' selected pretrain and refit tensors."""
    model = lock["primary"]
    pre_name = f"pre{lock['chosen']['pre_epoch']:02d}.pt"
    originals, used_pre, used_refit = {}, set(), set()
    for lead, season, seed in itertools.product(cells.LEADS, cells.SEASONS, cells.SEEDS):
        name = cells.identity((model, lead, season, seed))
        entry = lock["original_refits"][name]
        pre = cells.load_network(root / "dev" / name / pre_name, entry["pre_sha256"], model)
        refit = cells.load_network(root / "refit" / name / "model.pt", entry["model_sha256"], model)
        if lock["chosen"]["ft_epoch"] == 0:
            same_state(pre, refit)
        pre_sha, _ = tensor_signatures(pre)
        refit_sha, _ = tensor_signatures(refit)
        need(
            pre_sha not in used_pre and refit_sha not in used_refit,
            "duplicate original primary tensor state",
        )
        used_pre.add(pre_sha)
        used_refit.add(refit_sha)
        originals[name] = (pre_sha, refit_sha)
    return originals


def supplement_freeze(root, out, lock, lock_sha):
    frozen, freeze_sha = cells.read_seal(out, "freeze")
    expected = dict(
        version=1,
        lock_sha256=lock_sha,
        primary=lock["primary"],
        chosen=lock["chosen"],
        seeds=list(ALL_SEEDS),
        counts=dict(extra_cells=ADDED_COUNT, replay_cells=REPLAY_COUNT),
    )
    same(
        sorted(frozen), sorted(set(expected) | {"cells", "replay"}), "unexpected supplemental freeze fields"
    )
    for key, value in expected.items():
        same(frozen[key], value, "supplemental freeze metadata differs")
    model = lock["primary"]
    for replay in (False, True):
        index = frozen["replay" if replay else "cells"]
        same(
            sorted(index),
            sorted(map(cells.identity, tasks(model, replay))),
            "supplemental freeze identities differ",
        )
        check_tree(out, model, replay)
    original_states = original_primary_states(root, lock)
    original_count = len(cells.LEADS) * len(cells.SEASONS) * len(cells.SEEDS)
    need(len(original_states) == original_count, "original primary tensor coverage differs")
    used_pre = {pair[0] for pair in original_states.values()}
    used_refit = {pair[1] for pair in original_states.values()}
    used_pre_bytes = {row["pre_sha256"] for row in lock["original_refits"].values()}
    used_refit_bytes = {row["model_sha256"] for row in lock["original_refits"].values()}
    for replay in (False, True):
        index = frozen["replay" if replay else "cells"]
        for task in tasks(model, replay):
            name = cells.identity(task)
            entry = index[name]
            pre_state, refit_state = extra_receipt(root, out, lock, lock_sha, task, entry, replay)
            if replay:
                same(
                    (pre_state, refit_state),
                    original_states[name],
                    "replay tensor signatures differ from original primary",
                )
            else:
                need(
                    pre_state not in used_pre and refit_state not in used_refit,
                    "new seed duplicates an original or supplemental tensor state",
                )
                need(
                    entry["pre_sha256"] not in used_pre_bytes
                    and entry["model_sha256"] not in used_refit_bytes,
                    "new seed reuses checkpoint bytes",
                )
                used_pre_bytes.add(entry["pre_sha256"])
                used_refit_bytes.add(entry["model_sha256"])
                used_pre.add(pre_state)
                used_refit.add(refit_state)
    need(
        len(used_pre) == len(used_refit) == original_count + ADDED_COUNT,
        "missing unique supplemental states",
    )
    return frozen, freeze_sha


def original_history(root, lock, selection, repo):
    """Check the previously audited run and materialize only its relevant forecasts."""
    import numpy as np

    original_freeze, original_freeze_sha = cells.read_seal(root, "freeze")
    expected = dict(
        version=1,
        protocol_sha256=lock["protocol_sha256"],
        selection_sha256=lock["selection_sha256"],
        dev_summary_sha256=selection["dev_summary_sha256"],
        primary=lock["primary"],
        chosen=selection["chosen"],
        models=list(cells.MODELS),
        leads=list(cells.LEADS),
        seasons=list(cells.SEASONS),
        seeds=list(cells.SEEDS),
        threads=1,
        counts={"refit_models": len(cells.TASKS)},
    )
    same(
        sorted(original_freeze),
        sorted(set(expected) | {"refit", "baseline", "code_sha256"}),
        "original freeze fields differ",
    )
    for key, value in expected.items():
        same(original_freeze[key], value, "original freeze metadata differs")
    cells.checked_code(original_freeze["code_sha256"], cells.CORE | cells.EVAL_SOURCE, repo)
    for name in CODE - SUPPLEMENT_CODE:
        same(
            original_freeze["code_sha256"][name],
            lock["code_sha256"][name],
            "original freeze code differs from lock",
        )
    entries = {
        key: {a: row[a] for a in ("done_sha256", "model_sha256")}
        for key, row in lock["original_refits"].items()
    }
    same(original_freeze["refit"], entries, "original frozen refits differ from lock")
    baseline = original_freeze["baseline"]
    anchor = audit.json_file(repo / cells.ANCHOR)
    need(
        set(baseline) == {"audit_sha256", "artifact_digests", "models"}
        and cells.digest_ok(baseline["audit_sha256"]),
        "original reference audit receipt differs",
    )
    same(
        baseline["artifact_digests"], anchor["artifact_digests"], "original reference audit digests differ"
    )
    same(baseline["models"], anchor["models"], "original reference audit models differ")
    need(
        all(
            anchor["reviews"][k] is True
            for k in ("selection_passed", "final_passed", "scores_pass", "physics_pass")
        ),
        "original legacy references were not audited",
    )
    directory = root / "eval"
    need(directory.is_dir() and not directory.is_symlink(), "invalid original evaluation directory")
    summary = audit.json_file(directory / "summary.json")
    summary_sha = audit.hash_file(directory / "summary.json")
    shapes = {name: (5,) + cells.FINAL_SHAPE for name in cells.MODELS + ("Hu",)}
    shapes.update(Ham=cells.FINAL_SHAPE, truth=cells.FINAL_SHAPE)
    fields = dict(
        version=1,
        primary=lock["primary"],
        freeze_sha256=original_freeze_sha,
        protocol_sha256=lock["protocol_sha256"],
        selection_sha256=lock["selection_sha256"],
        baseline_audit_sha256=baseline["audit_sha256"],
        baseline_predictions_sha256=baseline["artifact_digests"]["predictions_sha256"],
        code_sha256=original_freeze["code_sha256"],
        shapes={name: list(v) for name, v in shapes.items()},
        threads=1,
        batch_size=32,
        counts=dict(
            refit_models=len(cells.TASKS),
            unique_windows=429,
            years=34,
            forecast_points=len(cells.TASKS) * 34,
        ),
    )
    for name, value in fields.items():
        same(summary[name], value, "original evaluation receipt differs")
    path = directory / "predictions.npz"
    signed(path, summary["predictions_sha256"])
    with np.load(path, allow_pickle=False) as archive:
        need(
            set(archive.files) == set(shapes) and len(archive.files) == len(shapes),
            "original evaluation fields differ",
        )
        arrays = {name: archive[name] for name in (lock["primary"], "Hu", "Ham", "truth")}
    for name, array in arrays.items():
        need(
            array.dtype == np.float32 and array.shape == shapes[name] and np.isfinite(array).all(),
            "original reference or forecast dimensions differ",
        )
    return original_freeze_sha, summary, summary_sha, arrays


def same_predictions(original, added, primary):
    import numpy as np

    need(np.array_equal(added["pred"][:5], original[primary]), "original five members differ pointwise")
    for key in ("Hu", "Ham", "truth"):
        need(np.array_equal(original[key], added[key]), "inherited reference or truth differs pointwise")


def replay_forecasts(out, archive, frozen, added):
    import numpy as np

    primary = frozen["primary"]
    maximum, unique = 0.0, set()
    count = 0
    for lead in cells.LEADS:
        for season in cells.SEASONS:
            x, wet = cells.cell_input(archive, 2, 36, season, lead)
            unique.update(cells.cell_months(2, 36, season, lead, archive.fields.shape[1])[:, -1])
            for seed in EXTRA_SEEDS:
                name = cells.identity((primary, lead, season, seed))
                entry = frozen["cells"][name]
                model = cells.load_network(
                    out / "cells" / name / "model.pt", entry["model_sha256"], primary
                )
                prediction = cells.predict_network(model, x, wet).astype(np.float64)
                archived = added["pred"][seed - 42, :, season - 1, lead - 2]
                error = float(np.abs(prediction - archived).max())
                need(error <= audit.REPLAY_TOL, "supplemental cell prediction differs")
                maximum = max(maximum, error)
                count += 1
    need(
        count == ADDED_COUNT and unique == set(range(26, 455)),
        "supplemental prediction or historical calendar coverage differs",
    )
    return count, len(unique), maximum


def prediction_audit(root, out, data, lock, lock_sha, selection, frozen, freeze_sha, repo):
    import numpy as np
    from ocean.data import load_archive

    original_freeze_sha, original_summary, original_summary_sha, original_arrays = original_history(
        root, lock, selection, repo
    )
    summary = audit.json_file(out / "predictions.json")
    shapes = dict(
        pred=(40,) + cells.FINAL_SHAPE,
        Hu=(5,) + cells.FINAL_SHAPE,
        Ham=cells.FINAL_SHAPE,
        truth=cells.FINAL_SHAPE,
    )
    expected = dict(
        version=1,
        lock_sha256=lock_sha,
        freeze_sha256=freeze_sha,
        primary=lock["primary"],
        seeds=list(ALL_SEEDS),
        threads=1,
        batch_size=32,
        protocol_sha256=lock["protocol_sha256"],
        selection_sha256=lock["selection_sha256"],
        original_freeze_sha256=original_freeze_sha,
        original_summary_sha256=original_summary_sha,
        original_predictions_sha256=original_summary["predictions_sha256"],
        godas_data_sha256=original_summary["godas_data_sha256"],
        godas_source_hashes=original_summary["godas_source_hashes"],
        shapes={name: list(shape) for name, shape in shapes.items()},
    )
    same(
        sorted(summary),
        sorted(set(expected) | {"predictions_sha256"}),
        "unexpected supplemental predictions receipt fields",
    )
    for name, value in expected.items():
        same(summary[name], value, "supplemental prediction receipt differs")
    signed(out / "predictions.npz", summary["predictions_sha256"])
    added = audit.arrays(out / "predictions.npz", shapes)
    need(all(x.dtype == np.float32 for x in added.values()), "supplemental forecast dtype differs")
    same_predictions(original_arrays, added, lock["primary"])
    same(
        summary["godas_source_hashes"],
        cells.verify_sources(data, repo, ("GODAS",)),
        "GODAS raw source digest differs",
    )
    archive = load_archive(data, "GODAS")
    same(
        summary["godas_data_sha256"],
        cells.archive_fingerprint(archive, "GODAS")["sha256"],
        "GODAS archive digest differs",
    )
    truth = np.broadcast_to(archive.labels[0, 2:36, :, None], cells.FINAL_SHAPE)
    need(np.array_equal(truth, added["truth"]), "raw GODAS truth differs pointwise")
    original_ham = cells.ham_predictions(repo / "third_party" / "DL_ENSO")
    need(np.array_equal(original_ham, added["Ham"]), "raw Ham forecast differs pointwise")
    same(original_summary["ham_data_sha256"], cells.array_hash(original_ham), "Ham data digest differs")
    cells.ham_scores(original_ham, truth, repo, original_summary["ham_check"])
    return replay_forecasts(out, archive, frozen, added)


def run(root, out, data, threads=1, repo=cells.REPO):
    need(type(threads) is int and threads == 1, "exactly one CPU thread required")
    root, out, data = disjoint_siblings(Path(root), Path(out), Path(data))
    cells.configure_threads()
    lock, lock_sha, selection = root_lock_audit(root, out, data, repo)
    frozen, freeze_sha = supplement_freeze(root, out, lock, lock_sha)
    count, origins, error = prediction_audit(
        root, out, data, lock, lock_sha, selection, frozen, freeze_sha, repo
    )
    return count, REPLAY_COUNT, origins, error


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args(argv)
    if args.threads != 1:
        parser.error("one CPU thread required")
    try:
        count, replay, origins, error = run(args.root, args.out, args.data, args.threads)
        print(
            f"members PASS states={count} deterministic_replays={replay} unique_inputs={origins} max_abs={error:.9g}"
        )
    except (
        ValueError,
        KeyError,
        OSError,
        RuntimeError,
        TypeError,
        ImportError,
        IndexError,
        EOFError,
    ) as exc:
        print(f"members FAIL {type(exc).__name__}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
