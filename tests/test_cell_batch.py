"""Integer shard assignments require no real archives or optional packages."""

import itertools
import unittest
from unittest.mock import patch
from pathlib import Path

from scripts import cell_batch as b


class BatchTests(unittest.TestCase):
    def test_disjoint_allocations(self):
        for stage, n in (("refit", 330), ("extra", 770), ("copy", 3)):
            for sizes in (
                [(1, 1, 1)] if stage == "copy" else [(2, 4, 8), (8, 8, 8, 8), (12, 16, 16, 12, 12)]
            ):
                slots = 0
                jobs = []
                for width in sizes:
                    plan = b.partition(stage, slots, width, sum(sizes))
                    self.assertEqual(list(plan), list(range(slots, slots + width)))
                    jobs.extend(itertools.chain.from_iterable(plan.values()))
                    slots += width
                self.assertEqual(len(jobs), n)
                self.assertEqual(len(set(jobs)), n)
                if stage == "refit":
                    expected = set(itertools.product("ABC", range(2, 24), range(42, 47)))
                elif stage == "extra":
                    expected = set(itertools.product(range(2, 24), range(47, 82)))
                else:
                    expected = {(i, 42) for i in (2, 13, 23)}
                self.assertEqual(set(jobs), expected)

    def test_bad_plans(self):
        for a in ((-1, 1, 8), (3, 2, 4), (0, 17, 32), (0, 0, 4), (0, 1, 331), (False, 2, 3)):
            with self.assertRaises(ValueError):
                b.partition("refit", *a)
        with self.assertRaises(ValueError):
            b.partition("develop", 0, 1, 4)

    def test_single_supervisor(self):
        env = dict(SLURM_JOB_ID="123", SLURM_NNODES="1", SLURM_NTASKS="1", SLURM_CPUS_PER_TASK="4")
        with patch.object(b.os, "sched_getaffinity", return_value=set(range(4)), create=True):
            b.resources(4, env)
            for width, obs in (
                (2, {}),
                (5, env),
                (2, dict(env, SLURM_NNODES="2")),
                (2, dict(env, SLURM_NTASKS="2")),
            ):
                with self.assertRaises(ValueError):
                    b.resources(width, obs)

    def test_verified_selection(self):
        sel = {"dev_pretrain_sha256": "a" * 64, "selector_sha256": "b" * 64}
        with (
            patch.object(b.c, "read_protocol", return_value=({}, "c" * 64)),
            patch.object(b.c, "read_selection", return_value=(sel, "d" * 64)),
            patch.object(b.c, "digest", side_effect=["a" * 64, "b" * 64, "a" * 64, "e" * 64]),
        ):
            b.inputs(Path("."), "d" * 64)
            for h in ("d" * 64, "e" * 64):
                with self.assertRaises(ValueError):
                    b.inputs(Path("."), h)


if __name__ == "__main__":
    unittest.main()
