"""Synthetic development and resume tests; no real archive or accelerator needed."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

try:
    import numpy as np
    import torch
    from torch import nn
    from ocean import data as od
except ImportError:  # pragma: no cover - bare Python environment
    np = torch = nn = od = None

from ocean import train as ot
from ocean_routing import training as rt


if torch is not None:

    class ToyNet(nn.Module):
        def __init__(self, name):
            super().__init__()
            self.encoder = nn.Sequential(nn.Linear(6, 8), nn.Tanh(), nn.Dropout(0.15))
            self.cross_attn = nn.Linear(8, 8)
            self.head = nn.Linear(8, 22)
            if name != "C":
                self.cross_attn.W = nn.Parameter(torch.zeros(rt.EXTRA_PARAMS[name]))
            self.name = name
            self.trace = []
            self.neutral_calls = 0

        def forward(self, x, month, wet, *, neutral=False):
            if self.training:
                self.trace.append(
                    (
                        x[:, 0, 0, 0, 0].detach().tolist(),
                        hashlib.sha256(torch.get_rng_state().numpy().tobytes()).hexdigest(),
                    )
                )
            else:
                # Eval intentionally consumes RNG, which the trainer must restore.
                torch.rand(1)
            h = self.cross_attn(self.encoder(x.flatten(1)))
            if self.name != "C" and not neutral:
                h = h + self.cross_attn.W.mean()
            if neutral:
                assert not self.training
                self.neutral_calls += 1
            return self.head(h)


class Adapter:
    def __init__(self):
        self.built = []

    def build(self, name, months=3):
        assert months == 3
        model = ToyNet(name)
        self.built.append(model)
        return model

    @staticmethod
    def set_transfer(net, mode):
        for key, param in net.named_parameters():
            param.requires_grad_(mode == "full" or not key.startswith("encoder."))


class Data:
    """Drop-in data module with real SODA issue indexing and cheap toy batches."""

    def __init__(self, validation_shift=0):
        self.loaded = []
        self.requested = []
        self.cmip = SimpleNamespace(
            name="CMIP5",
            fields=np.ones((21, 1, 2, 1, 1), np.float32),
            labels=np.ones((21, 1, 12), np.float32),
            wet=np.ones((21, 2, 1, 1), bool),
            lat=np.zeros(1),
            lon=np.zeros(1),
        )
        labels = np.linspace(-1, 1, 1200, dtype=np.float32).reshape(1, 100, 12)
        labels[:, 77:] += validation_shift
        # make_issues needs the production geometry but never reads the fields.
        fields = np.broadcast_to(np.float32(0), (1, 1224, 2, 24, 72))
        self.soda = od.Archive(
            "SODA", fields, labels, np.ones((1, 2, 24, 72), bool), od.EXPECTED_LAT, od.EXPECTED_LON
        )

    def load_archive(self, path, name):
        self.loaded.append(name)
        assert name in ("CMIP5", "SODA")
        return self.cmip if name == "CMIP5" else self.soda

    def make_issues(self, archive, first, stop, months):
        self.requested.append((archive.name, first, stop, months))
        if archive.name == "CMIP5":
            assert (first, stop, months) == (2, 141, 3)
            n = rt.ISSUE_COUNTS["cmip5_train"]
            return SimpleNamespace(
                origin=np.arange(n),
                member=np.arange(n) % 21,
                y=np.zeros((n, 22), np.float32),
                valid=np.ones((n, 22), bool),
            )
        return od.make_issues(archive, first, stop, months=months)

    def batch(self, archive, issues, idx):
        code = (idx.astype(np.float32) + 1) / 1000
        x = np.broadcast_to(code[:, None, None, None, None], (len(idx), 3, 2, 1, 1))
        return (
            x,
            issues.origin[idx] % 12,
            np.ones((len(idx), 2, 1, 1), bool),
            issues.y[idx],
            issues.valid[idx],
        )

    cube = staticmethod(lambda issues, values: od.cube(issues, values))


def _reference(root, dm, seed):
    root.mkdir()
    mm = rt.mm
    directory = root / "dev" / "C" / str(seed)
    directory.mkdir(parents=True)
    cfg = rt.CONFIG
    issues = od.make_issues(dm.soda, *cfg.soda_dev_val_range, months=cfg.months)
    truth = od.cube(issues, issues.y)
    digest = ot.build_data_digest((dm.cmip, dm.soda), rt.ISSUE_COUNTS)
    archive_shas = {name: info["sha256"] for name, info in digest["archives"].items()}
    shape = (1, 2, 5)
    pred = np.zeros(shape + rt.CUBE, dtype=np.float32)
    rmse = np.full(shape, ot.equal_weight_cell_rmse(pred[0, 0, 0], truth))
    ot._atomic_save_npz(
        directory / "dev.npz", {"pred": pred, "truth": truth, "fit_rmse": rmse, "val_rmse": rmse}
    )
    c = ToyNet("C")
    ot._atomic_save_torch(directory / "pre04.pt", c.state_dict())
    pre, dev = (mm._sha(directory / name) for name in ("pre04.pt", "dev.npz"))
    code = {
        name: mm._sha(rt.REPO / name)
        for name in ot._CORE_CODE_RELPATHS
        + ("ocean_memory/__init__.py", "ocean_memory/training.py", "ocean_memory/controls.py")
    }
    from ocean import select as legacy

    params = ot.count_parameters(c)[0]
    done = {
        "stage": "develop",
        "model": "C",
        "seed": seed,
        "epochs": [4],
        "modes": list(rt.MODES),
        "steps": list(rt.STEPS),
        "threads": 1,
        "config": cfg.to_dict(),
        "params": params,
        "code_sha256": code,
        "code_digest": legacy._compute_code_digest(code),
        "elapsed_sec": 1.0,
        "data_digest": digest,
        "data_sha256": archive_shas,
        "pre_sha256": {"4": pre},
        "dev_sha256": dev,
    }
    ot._atomic_write_json(directory / "done.json", done)
    done_sha = mm._sha(directory / "done.json")
    selection = {
        "schema_version": 1,
        "seeds": list(rt.SEEDS),
        "params": {"C": params},
        "runs": {
            "CR": {"model": "C", "epoch": 4, "step": 72, "mode": "full"},
            "CH": {"model": "C", "epoch": 4, "step": 72, "mode": "head"},
        },
        "data_digest": digest,
        "data_sha256": archive_shas,
        "dev_summary_sha256": "a" * 64,
        "truth_sha256": hashlib.sha256(np.ascontiguousarray(truth, dtype="<f4").tobytes()).hexdigest(),
        "files": {
            f"dev/C/{seed}/done.json": done_sha,
            f"dev/C/{seed}/dev.npz": dev,
            f"dev/C/{seed}/pre04.pt": pre,
        },
        "dev_artifacts": {
            "C": {str(seed): {"done_sha256": done_sha, "dev_sha256": dev, "pre_sha256": {"4": pre}}}
        },
    }
    ot._atomic_write_json(root / "selection.json", selection)
    ot._atomic_write_json(
        root / "freeze.json",
        {
            "schema_version": 1,
            "selection_sha256": mm._sha(root / "selection.json"),
            "seeds": selection["seeds"],
            "runs": selection["runs"],
            "dev_summary_sha256": selection["dev_summary_sha256"],
        },
    )
    return selection


@unittest.skipUnless(
    torch is not None and np is not None and od is not None, "NumPy/PyTorch/SciPy not installed"
)
class TrainingTests(unittest.TestCase):
    def setUp(self):
        ot.configure_cpu(1)
        self.guard = mock.patch.object(
            rt, "ISSUE_COUNTS", {"cmip5_train": 65, "soda_dev_train": 861, "soda_dev_val": 297}
        )
        self.guard.start()
        self.addCleanup(self.guard.stop)
        self.logs = mock.patch.object(ot, "_log_progress")
        self.log_mock = self.logs.start()
        self.addCleanup(self.logs.stop)

    def _run(self, root, ref, data, adapter, **kwargs):
        return rt.run(
            root, ref, ref.parent / "data", "E1", 43, 1, data_module=data, adapter=adapter, **kwargs
        )

    def _compare_states(self, a, b):
        for filename in rt.ARTIFACTS[:-1]:
            aa = torch.load(a / filename, weights_only=True)
            bb = torch.load(b / filename, weights_only=True)
            self.assertEqual(set(aa), set(bb))
            for key in aa:
                self.assertTrue(torch.equal(aa[key], bb[key]), (filename, key))

    def test_resume_rng_modes_artifacts_and_validation_isolation(self):
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            dm, ref = Data(), base / "reference"
            selection = _reference(ref, dm, 43)
            adapter = Adapter()
            run = base / "clean"
            done = self._run(run, ref, dm, adapter)
            out = run / "dev/E1/43"
            self.assertEqual(dm.loaded, ["CMIP5", "SODA"])
            self.assertEqual(dm.requested, [("CMIP5", 2, 141, 3), ("SODA", 2, 72, 3), ("SODA", 77, 100, 3)])
            self.assertEqual(done["model"], "E1")
            self.assertEqual(done["seed"], 43)
            self.assertEqual(done["epoch"], 4)
            self.assertEqual(done["modes"], ["full", "head"])
            self.assertEqual(done["steps"], [0, 24, 72, 144, 240])
            self.assertEqual(done["data_digest"], selection["data_digest"])
            self.assertEqual(done["reference_freeze_sha256"], rt.mm._sha(ref / "freeze.json"))
            self.assertEqual(set(done["code_sha256"]), set(rt.CODE_FILES))
            self.assertEqual(set(done["artifacts"]), set(rt.ARTIFACTS))
            for name, sha in done["artifacts"].items():
                self.assertEqual(rt.mm._sha(out / name), sha)
            self.assertGreater(done["mode_trainable"]["full"], done["mode_trainable"]["head"])
            self.assertEqual(done["mode_trainable"]["full"], done["params"])
            with np.load(out / "dev.npz", allow_pickle=False) as a:
                arrays = dict(a)
            self.assertEqual(
                {k: v.shape for k, v in arrays.items()},
                {
                    "pred": (2, 5, 23, 12, 22),
                    "neutral": (2, 23, 12, 22),
                    "truth": (23, 12, 22),
                    "fit_rmse": (2, 5),
                    "val_rmse": (2, 5),
                },
            )
            self.assertTrue(np.array_equal(arrays["pred"][0, 0], arrays["pred"][1, 0]))
            self.assertFalse(np.array_equal(arrays["pred"][0, 2], arrays["neutral"][0]))
            self.assertTrue(
                all(
                    item.isfinite().all()
                    for filename in rt.ARTIFACTS[:-1]
                    for item in torch.load(out / filename, weights_only=True).values()
                )
            )
            pre, full, head = adapter.built[1:]
            self.assertEqual(full.trace, head.trace)
            self.assertEqual(len(full.trace), 240)
            self.assertEqual(len(pre.trace), 12)
            for epoch in range(1, 5):
                rng = np.random.default_rng(ot.derive_seed(43, "cmip5_shuffle", epoch))
                expected = list(ot.iter_epoch_batches(65, 32, rng))
                for actual, idx in zip(pre.trace[(epoch - 1) * 3 : epoch * 3], expected):
                    np.testing.assert_array_equal(actual[0], (idx.astype(np.float32) + 1) / 1000)
                torch.manual_seed(ot.derive_torch_seed(43, "cmip5_torch", epoch))
                rng_sha = hashlib.sha256(torch.get_rng_state().numpy().tobytes()).hexdigest()
                self.assertEqual(pre.trace[(epoch - 1) * 3][1], rng_sha)
            torch.manual_seed(ot.derive_torch_seed(43, "soda_torch"))
            self.assertEqual(
                full.trace[0][1], hashlib.sha256(torch.get_rng_state().numpy().tobytes()).hexdigest()
            )
            first = next(
                ot.iter_epoch_batches(861, 32, np.random.default_rng(ot.derive_seed(43, "soda_shuffle", 1)))
            )
            np.testing.assert_array_equal(full.trace[0][0], (first.astype(np.float32) + 1) / 1000)
            self.assertGreater(full.neutral_calls, 0)
            self.assertGreater(head.neutral_calls, 0)
            for filename in ("head072.pt", "head240.pt"):
                state = torch.load(out / filename, weights_only=True)
                original = torch.load(out / "pre04.pt", weights_only=True)
                self.assertTrue(
                    all(torch.equal(state[k], original[k]) for k in original if k.startswith("encoder."))
                )
            self.assertTrue(any("updates=200/240" in call.args[0] for call in self.log_mock.call_args_list))

            interrupted = base / "resume"
            interrupted.mkdir()
            (interrupted / ".run.json.tmp.crash").write_bytes(b"partial-run")
            with self.assertRaises(ot.ResumeStop):
                self._run(interrupted, ref, dm, Adapter(), stop_after_epoch=2)
            self.assertEqual(
                next(interrupted.glob("interrupted-*/.run.json.tmp.crash")).read_bytes(), b"partial-run"
            )
            resumed_out = interrupted / "dev/E1/43"
            receipt = (resumed_out / "resume-02.json").read_bytes()
            (resumed_out / "full072.pt").write_bytes(b"partial")
            (resumed_out / ".resume-03.pt.tmp.crash").write_bytes(b"partial-checkpoint")
            self._run(interrupted, ref, dm, Adapter(), resume=True)
            self.assertEqual(receipt, (resumed_out / "resume-02.json").read_bytes())
            self.assertTrue((resumed_out / "failed.json").is_file())
            self.assertEqual(next(resumed_out.glob("interrupted-*/full072.pt")).read_bytes(), b"partial")
            self.assertEqual(
                next(resumed_out.glob("interrupted-*/.resume-03.pt.tmp.crash")).read_bytes(),
                b"partial-checkpoint",
            )
            self._compare_states(out, resumed_out)
            with np.load(resumed_out / "dev.npz", allow_pickle=False) as a:
                self.assertTrue(all(np.array_equal(a[k], value) for k, value in arrays.items()))
            with self.assertRaises((ValueError, FileExistsError)):
                self._run(interrupted, ref, dm, Adapter(), resume=True)

            # Changing validation targets (with matching signed C receipt) cannot
            # change fitting updates, even after all five eval checkpoints.
            shifted, shifted_ref = Data(validation_shift=1), base / "reference-shifted"
            _reference(shifted_ref, shifted, 43)
            shifted_run = base / "shifted"
            self._run(shifted_run, shifted_ref, shifted, Adapter())
            shifted_out = shifted_run / "dev/E1/43"
            self._compare_states(out, shifted_out)
            with np.load(shifted_out / "dev.npz", allow_pickle=False) as a:
                self.assertTrue(np.array_equal(a["fit_rmse"], arrays["fit_rmse"]))
                self.assertTrue(np.array_equal(a["pred"], arrays["pred"]))
                self.assertTrue(np.array_equal(a["neutral"], arrays["neutral"]))
                self.assertFalse(np.array_equal(a["val_rmse"], arrays["val_rmse"]))
            with self.assertRaises(ValueError):
                self._run(run, shifted_ref, shifted, Adapter())

    def test_reference_seed_digest_and_path_guards(self):
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            dm, ref = Data(), base / "reference"
            _reference(ref, dm, 43)
            with self.assertRaises(ValueError):
                self._run(ref / "accidental", ref, dm, Adapter())
            self.assertFalse((ref / "accidental").exists())
            with self.assertRaises(ValueError):
                self._run(base / "wrong_data", ref, Data(validation_shift=1), Adapter())
            directory = ref / "dev/C/43"
            # A seed spoof must fail even when the modified JSON is signed by the
            # synthetic selection fixture.
            done = json.loads((directory / "done.json").read_text(encoding="utf-8"))
            done["seed"] = 42
            ot._atomic_write_json(directory / "done.json", done)
            selection = json.loads((ref / "selection.json").read_text(encoding="utf-8"))
            signed = rt.mm._sha(directory / "done.json")
            selection["files"]["dev/C/43/done.json"] = signed
            selection["dev_artifacts"]["C"]["43"]["done_sha256"] = signed
            ot._atomic_write_json(ref / "selection.json", selection)
            with self.assertRaisesRegex(ValueError, "selection_sha256 mismatch"):
                self._run(base / "unsigned_selection", ref, dm, Adapter())
            self.assertFalse((base / "unsigned_selection").exists())
            freeze = json.loads((ref / "freeze.json").read_text(encoding="utf-8"))
            freeze["selection_sha256"] = rt.mm._sha(ref / "selection.json")
            ot._atomic_write_json(ref / "freeze.json", freeze)
            with self.assertRaisesRegex(ValueError, "seed mismatch"):
                self._run(base / "spoof", ref, dm, Adapter())
            self.assertFalse((base / "spoof").exists())

    def test_cli_arguments(self):
        with mock.patch.object(rt, "run") as run:
            self.assertEqual(
                rt.main(
                    [
                        "--root",
                        "RUN",
                        "--reference",
                        "R2",
                        "--data",
                        "data",
                        "--model",
                        "E2",
                        "--seed",
                        "46",
                        "--threads",
                        "4",
                        "--resume",
                    ]
                ),
                0,
            )
            run.assert_called_once_with(Path("RUN"), Path("R2"), Path("data"), "E2", 46, 4, True)


if __name__ == "__main__":
    unittest.main()
