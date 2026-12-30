from contextlib import redirect_stdout
import hashlib
import io
import json
from pathlib import Path
import platform
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

try:
    import numpy as np
    import torch
    from validation import check_state_fit as check
except ImportError:
    check = None


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@unittest.skipIf(check is None, "NumPy/PyTorch unavailable")
class StateFitReviewTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_coverage_and_isolated_groups(self):
        self.assertEqual(len(check.index_keys()), 9000)
        self.assertEqual(
            {g: len(list(check.tasks(g))) for g in check.RUNS}, dict(main=3960, inner=3960, members=1080)
        )
        self.assertEqual(len(check.RUNS["inner"][0]), 12)
        self.assertEqual(set(check.RUNS["members"][0]) - set(check.RUNS["inner"][0]), set(check.CAL))
        self.assertEqual(set(check.RUNS["main"][0]) - set(check.RUNS["members"][0]), {6, 13, 20})
        self.assertEqual(
            sum(len(list(check.tasks(g))) * len(check.ARMS[g]) * len(check.PRE) for g in check.RUNS), 58320
        )

    def test_statistics_do_not_mix_members_or_late_years(self):
        rng = np.random.default_rng(42)
        member = np.repeat(np.arange(21), 130)
        x = rng.normal(size=(len(member), 6))
        data = SimpleNamespace(
            member=member,
            coords=x,
            truth=3 + 2 * x[:, 0],
            background=rng.normal(size=(len(member), 3)),
            raw=rng.normal(size=(len(member), 4)),
            relative=rng.normal(size=(len(member), 5)),
        )
        result = check.statistics(data, "inner")
        ids, span = check.RUNS["inner"]
        selected = np.isin(member, ids) & (np.tile(np.arange(11, 141), 21) < span[1])
        first = np.flatnonzero(member == ids[0])[:88]
        np.testing.assert_allclose(
            result["moments"][0, 0],
            [
                data.truth[first].mean(),
                (data.truth[first] ** 2).mean(),
            ],
        )
        expected_anchor = result["theta"][0] + data.coords[selected] @ result["theta"][1:]
        np.testing.assert_allclose(
            result["reference"], [data.truth[selected].mean(), expected_anchor.std()]
        )
        for name in ("coords", "truth", "background", "raw", "relative"):
            getattr(data, name)[~selected] = 1e8
        recomputed = check.statistics(data, "inner")
        self.assertEqual(check.verify_statistics(result, recomputed), 0)
        recomputed["theta"][0] += 2e-6
        with self.assertRaises(ValueError):
            check.verify_statistics(result, recomputed)

    def make_receipt(self, root, group="inner"):
        task = ("B", 13, 12, 42)
        tag = check.raw.identity(task)
        folder = root / group / "dev" / tag
        folder.mkdir(parents=True)
        ids, (start, stop) = check.RUNS[group]
        n = len(ids) * (stop - start)
        names = check.ARMS[group]
        np.savez(
            folder / "summary.npz",
            theta=np.ones(7),
            reference=np.array([1.0, 2.0]),
            moments=np.ones((len(ids), 5, 2)),
            loss=np.ones((len(names), 4)),
        )
        for a in names:
            for ep in check.PRE:
                file = folder / f"{a}{ep}.pt"
                file.write_bytes(file.name.encode())
        rec = dict(
            version=1,
            design="1" * 64,
            id=tag,
            group=group,
            arms=list(names),
            samples=n,
            updates=4 * ((n + 31) // 32),
            initial={a: "2" * 64 for a in names},
            files={p.name: digest(p) for p in folder.iterdir()},
        )
        done = folder / "done.json"
        done.write_text(json.dumps(rec), encoding="utf-8")
        index = {group + "/" + tag: digest(done)}
        return task, folder, rec, SimpleNamespace(dh="1" * 64, index=index)

    def test_fit_receipt_tampering_and_summary_tolerance(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            task, folder, rec, context = self.make_receipt(root)
            verified, info, summary = check.read_fit(root, context, "inner", task)
            self.assertEqual(verified, folder)
            self.assertEqual(info, rec)
            self.assertEqual(summary["moments"].shape, (12, 5, 2))
            saved = (folder / "summary.npz").read_bytes()
            (folder / "summary.npz").write_bytes(saved + b"tamper")
            with self.assertRaises(ValueError):
                check.read_fit(root, context, "inner", task)
            (folder / "summary.npz").write_bytes(saved)
            rec["samples"] += 1
            (folder / "done.json").write_text(json.dumps(rec), encoding="utf-8")
            context.index["inner/" + check.raw.identity(task)] = digest(folder / "done.json")
            with self.assertRaises(ValueError):
                check.read_fit(root, context, "inner", task)

    def test_paired_initialization_and_extra_artifacts_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            task, folder, rec, context = self.make_receipt(root, "main")
            check.read_fit(root, context, "main", task)
            rec["initial"]["V"] = "3" * 64
            (folder / "done.json").write_text(json.dumps(rec), encoding="utf-8")
            context.index["main/" + check.raw.identity(task)] = digest(folder / "done.json")
            with self.assertRaises(ValueError):
                check.read_fit(root, context, "main", task)
            rec["initial"]["V"] = rec["initial"]["U"]
            (folder / "done.json").write_text(json.dumps(rec), encoding="utf-8")
            context.index["main/" + check.raw.identity(task)] = digest(folder / "done.json")
            (folder / "extra.txt").write_text("extra", encoding="utf-8")
            with self.assertRaises(ValueError):
                check.read_fit(root, context, "main", task)

    def test_all_checkpoint_tensors_and_initial_signature(self):
        task = ("A", 13, 12, 42)
        net = check.reference.initial(task, "VG")
        rec = dict(initial={"VG": check.rank_inner.initial_digest(net)}, files={})
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            for epoch in check.PRE:
                file = folder / f"VG{epoch}.pt"
                with torch.no_grad():
                    net.gate.fill_(epoch)
                torch.save(net.state_dict(), file)
                rec["files"][file.name] = digest(file)
            states = check.checkpoint_states(folder, rec, "inner", task)
            self.assertEqual(len(states), 2)
            self.assertNotEqual(states[0][1], states[1][1])
            rec["initial"]["VG"] = "0" * 64
            with self.assertRaises(ValueError):
                check.checkpoint_states(folder, rec, "inner", task)
            rec["initial"]["VG"] = check.rank_inner.initial_digest(check.reference.initial(task, "VG"))
            (folder / "VG4.pt").write_bytes(b"wrong payload")
            with self.assertRaises(ValueError):
                check.checkpoint_states(folder, rec, "inner", task)

    def review_results(self, duplicate=False):
        serial = 0
        for lead, season in check.JOBS:
            rows = []
            for group in check.RUNS:
                if lead not in check.group_leads(group):
                    continue
                for model in check.MODELS:
                    for seed in check.SEEDS:
                        entries = []
                        for _ in range(len(check.ARMS[group]) * len(check.PRE)):
                            serial += 1
                            tensor_serial = 1 if duplicate and serial == 2 else serial
                            entries.append((f"{serial:064x}", f"{100000 + tensor_serial:064x}"))
                        rows.append(
                            (group + "/" + check.raw.identity((model, lead, season, seed)), entries)
                        )
            yield (lead, season), 1e-7, rows

    def test_full_state_coverage_and_duplicate_tensor_detection(self):
        context = SimpleNamespace(index={key: f"{i:064x}" for i, key in enumerate(check.index_keys())})
        with redirect_stdout(io.StringIO()):
            self.assertEqual(check.consume(self.review_results(), context), 1e-7)
        with self.assertRaises(ValueError):
            check.consume(self.review_results(duplicate=True), context)
        with self.assertRaises(ValueError):
            check.consume(iter(()), context)

    def test_attestation_binds_fixed_probe_and_training_definition(self):
        sha = "a" * 64
        runtime = dict(python=platform.python_version(), numpy=np.__version__, torch=str(torch.__version__))
        code = lambda paths: {p: sha for p in paths}
        manifests = {
            "probe_review": (
                dict(
                    version=1,
                    probe=sha,
                    checker=sha,
                    rows=96,
                    max_abs=0,
                    dependencies=code(check.probe.DEPENDENCIES),
                ),
                check.PILOT,
            ),
            "protocol": (dict(runtime=runtime, code={}), check.probe.PROTOCOL),
            "design": (
                dict(
                    version=1,
                    protocol=check.probe.PROTOCOL,
                    probe_review=check.PILOT,
                    code=code(check.CORE),
                    runtime=runtime,
                    groups={g: [list(ids), list(sp)] for g, (ids, sp) in check.RUNS.items()},
                    arms=list(check.reference.ARMS),
                    leads=list(check.PROBE_LEADS),
                    epochs=list(check.PRE),
                    seeds=list(check.SEEDS),
                    config=check.inner.CONFIG,
                ),
                sha,
            ),
            "selection": (
                dict(
                    version=1,
                    design=sha,
                    index={k: f"{i:064x}" for i, k in enumerate(check.index_keys())},
                    states=check.STATES,
                ),
                sha,
            ),
        }
        with (
            patch.object(check.probe, "read_probe", return_value=({}, sha, b"", b"")),
            patch.object(check.inner, "seal", side_effect=lambda root, name: manifests[name]),
            patch.object(check, "hashes", side_effect=code),
            patch.object(check.audit, "hash_file", return_value=sha),
            patch.object(check.raw, "checked_code"),
            patch.object(check, "check_tree"),
        ):
            context = check.attest(Path("root"), Path("old"))
            self.assertEqual((context.dh, context.sh, len(context.index)), (sha, sha, 9000))
            manifests["probe_review"][0]["max_abs"] = 1e-7
            with self.assertRaises(ValueError):
                check.attest(Path("root"), Path("old"))


if __name__ == "__main__":
    unittest.main()
