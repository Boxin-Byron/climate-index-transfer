"""Synthetic development archive tests; no project data files are used."""
import csv
import hashlib
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

try:
    import numpy as np
except ImportError:
    np = None

if np is not None:
    from ocean_memory import select as s
    from ocean import train
    from ocean import select as legacy


def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(s.json_bytes(obj))


def make_fixture(base, weights=b"synthetic weights"):
    root, previous, repo = (base / name for name in ("new", "old", "repo"))
    paths = set(legacy.CORE_CODE_RELPATHS) | {
        "ocean/select.py", "ocean_memory/__init__.py", "ocean_memory/training.py",
        "ocean_memory/models.py", "ocean_memory/controls.py", "ocean_memory/select.py",
        "ocean_memory/evaluate.py",
    }
    for rel in paths:
        path = repo / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(rel.encode())
    code, code_digest = train.code_source_digests(repo)
    archives = []
    for name in ("CMIP5", "SODA"):
        attrs = {attr: np.ones((2,), dtype=np.float32) for attr in legacy.ARCHIVE_ARRAY_KEYS}
        archives.append(SimpleNamespace(name=name, **attrs))
    data = train.build_data_digest(archives, {"cmip5_train": 35469,
                                            "soda_dev_train": 861, "soda_dev_val": 297})
    truth = np.broadcast_to(np.linspace(-1, 1, s.CUBE[0], dtype=np.float32)[:, None, None],
                            s.CUBE).copy()
    old_files = {}
    for model in s.MODELS:
        epochs, modes = s.schedule(model)
        family = "models" if model in s.D_MODELS else "controls"
        code_map = dict(code)
        for path in ("ocean_memory/__init__.py", "ocean_memory/training.py",
                     f"ocean_memory/{family}.py"):
            code_map[path] = s.digest(repo / path)
        config = dict(legacy.EXPECTED_TRAIN_CONFIG)
        config.update(pre_epochs=max(epochs), pre_checkpoints=list(epochs))
        for seed in s.SEEDS:
            job = root / "dev" / model / str(seed)
            job.mkdir(parents=True)
            pre = {}
            for epoch in epochs:
                path = job / f"pre{epoch:02d}.pt"
                path.write_bytes(weights)
                pre[str(epoch)] = s.digest(path)
            shape = (len(epochs), len(modes), len(s.STEPS))
            offsets = np.broadcast_to(np.array([1.0, 0.6, 0.5, 0.8, 0.9]), shape).copy()
            if model == "D2":
                offsets[1, 1, 2] = 0.1
            pred = (truth + offsets[..., None, None, None]).astype(np.float32)
            fit = np.broadcast_to(np.linspace(0.8, 0.2, len(s.STEPS)), shape).copy()
            val = s.mean_band(s.rmse_cells(pred.astype(np.float64), truth), s.BANDS["all"])
            np.savez_compressed(job / "dev.npz", pred=pred, truth=truth, fit_rmse=fit, val_rmse=val)
            done = {
                "stage": "develop", "model": model, "seed": seed, "epochs": list(epochs),
                "modes": list(modes), "steps": list(s.STEPS), "dev_sha256": s.digest(job / "dev.npz"),
                "pre_sha256": pre, "code_sha256": code_map,
                "code_digest": legacy._compute_code_digest(code_map), "data_digest": data,
                "data_sha256": {name: info["sha256"] for name, info in data["archives"].items()},
                "params": 2, "mode_trainable": {"full": 2, "head": 1},
                "elapsed_sec": 0.1, "threads": 1, "config": config,
            }
            if model in ("B", "C"):
                relative = f"dev/{model}/{seed}"
                old = previous / relative
                old.mkdir(parents=True)
                (old / "pre04.pt").write_bytes(weights)
                old_pred = np.repeat(pred[0, 0, None], 3, axis=0)
                np.savez_compressed(old / "dev.npz", pred=old_pred, truth=truth)
                old_done = {
                    "stage": "develop", "model": model, "seed": seed,
                    "config": legacy.EXPECTED_TRAIN_CONFIG, "code_sha256": code,
                    "code_digest": code_digest, "data_digest": data, "pre_sha256": {"4": pre["4"]},
                    "sha256": s.digest(old / "dev.npz"),
                    "dev_rmse": {str(epoch): {str(step): float(val[0, 0, i])
                                              for i, step in enumerate(s.STEPS)}
                                 for epoch in (4, 8, 12)},
                }
                write_json(old / "done.json", old_done)
                done["previous_done_sha256"] = s.digest(old / "done.json")
                for name in ("done.json", "dev.npz", "pre04.pt"):
                    old_files[f"{relative}/{name}"] = s.digest(old / name)
            write_json(job / "done.json", done)
    truth_sha = hashlib.sha256(np.ascontiguousarray(truth, dtype="<f4").tobytes()).hexdigest()
    write_json(previous / "selection.json", {
        "seeds": list(s.SEEDS), "chosen": {name: {"epoch": 4, "step": 72} for name in ("B", "C")},
        "truth_sha256": truth_sha,
        "digests": {"dev": old_files, "data": data, "code": code, "code_digest": code_digest},
    })
    write_json(previous / "metadata" / "audit.json", {
        "reviews": {key: True for key in ("selection_passed", "final_passed", "scores_pass", "physics_pass")},
        "seeds": list(s.SEEDS), "code_fingerprints": {"core_code_digest": code_digest},
        "artifact_digests": {"selection_sha256": s.digest(previous / "selection.json"),
                             "data_digest_sha256": data["sha256"]},
    })
    return root, previous, repo


@unittest.skipIf(np is None, "NumPy unavailable")
class SelectionTests(unittest.TestCase):
    def test_ties_prefer_epoch_step_mode_and_suffix(self):
        base = {"mean_seed_val_rmse_all": 0.3, "epoch": 4, "step": 24, "mode": "full"}
        rows = [
            {**base, "model": "D0", "epoch": 8},
            {**base, "model": "D0", "step": 72},
            {**base, "model": "D0"},
            {**base, "model": "D2", "mode": "head"},
            {**base, "model": "D1", "mode": "head"},
            {**base, "model": "B0", "mean_seed_val_rmse_all": 0.01},
        ]
        primary, runs = s.choose(rows)
        self.assertEqual(primary["model"], "D1")
        self.assertEqual(runs["Dalt"]["mode"], "full")
        self.assertEqual(runs["D0"], {"model": "D0", "mode": "head", "epoch": 4, "step": 24})
        self.assertEqual(runs["BR"], {"model": "B", "mode": "full", "epoch": 4, "step": 72})

    def test_complete_selection_and_immutability(self):
        with tempfile.TemporaryDirectory() as tmp:
            root, previous, repo = make_fixture(Path(tmp))
            selection = s.select_run(root, previous, repo)
            self.assertEqual(selection["primary"], "D2")
            self.assertEqual(set(selection["runs"]), set(s.EVAL_LABELS))
            self.assertEqual(selection, s.verify_selection(root, previous, repo))
            with (root / "dev_summary.csv").open(newline="") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(len(rows), 195)
            primary = [row for row in rows if row["primary"] == "True"]
            self.assertEqual(len(primary), 1)
            self.assertEqual(primary[0]["mode"], "head")
            b = [row for row in rows if row["model"] == "B" and row["mode"] == "full"
                 and row["step"] == "144"][0]
            self.assertEqual(b["fit_down_val_up_prev"], "5")
            self.assertEqual(float(b["replay_max_abs"]), 0.0)
            self.assertNotIn("seed", rows[0])
            with self.assertRaises(ValueError):
                s.select_run(root, previous, repo)
            selection["primary"] = "D0"
            write_json(root / "selection.json", selection)
            with self.assertRaisesRegex(ValueError, "Selection does not match"):
                s.verify_selection(root, previous, repo)

    def test_rmse_averaging_order_and_bands(self):
        truth = np.zeros((2, 12, 22))
        pred = np.ones((5, 2, 12, 22))
        pred[0, :, :, 6:18] = -4
        cells = s.rmse_cells(pred, truth)
        self.assertAlmostEqual(float(s.mean_band(cells, s.BANDS["8_19"]).mean()), 1.6)
        ens_cells = s.rmse_cells(pred.mean(axis=0), truth)
        self.assertAlmostEqual(float(s.mean_band(ens_cells, s.BANDS["8_19"])), 0.0)


if __name__ == "__main__":
    unittest.main()
