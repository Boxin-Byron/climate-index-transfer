"""Evaluate the fixed development criteria using only the published cell aggregates."""

import argparse
import csv
import json
import math
from pathlib import Path


def read(root, name, *fields):
    path = root / "scores" / (name + ".csv")
    with path.open(encoding="utf-8-sig", newline="") as f:
        data = list(csv.DictReader(f))
    indexed = {tuple(row[k] for k in fields): row for row in data}
    if len(data) != len(indexed):
        raise ValueError("Duplicate keys in " + name)
    return indexed


def number(row, metric):
    v = float(row[metric])
    if not math.isfinite(v):
        raise ValueError("Undefined decision metric " + metric)
    return v


def evaluate(root):
    bands = read(root, "bands", "model", "band")
    pairs = read(root, "comparisons", "model", "reference", "band")
    drift = read(root, "drift", "model", "arm", "transition", "band")
    source = read(root, "members", "model", "arm", "epoch", "sample", "lead")
    events = read(root, "extremes", "model", "arm", "band", "state")
    primary = "13-23"
    output = {}
    for model in "ABC":

        def metric(arm, key, band=primary):
            row = bands["p" if arm == "p" else model + "_" + arm, band]
            if key == "centered":
                return number(row, "mse") - number(row, "bias2")
            return number(row, key)

        def gap(arm):
            return number(drift[model, arm, "middle-late", primary], "gap_ms")

        def better(arm, ref, band, loss="centered"):
            return metric(arm, "r", band) > metric(ref, "r", band) and metric(arm, loss, band) < metric(
                ref, loss, band
            )

        def protected(arm, ref, b):
            return metric(arm, "r", b) >= metric(ref, "r", b) and metric(arm, "rmse", b) <= metric(
                ref, "rmse", b
            )

        def outside(arm, ref, g):
            x, y = [source[model, n, "locked", g, "0"] for n in (arm, ref)]
            return number(x, "r") >= number(y, "r") and number(x, "rmse") <= number(y, "rmse")

        def err(arm, state):
            r = events[model, arm, primary, state]
            return abs(number(r, "forecast") - number(r, "observed"))

        c = pairs[model + "_W", model + "_R", primary]
        if int(c["n_boot"]) != 10000 or int(c["cell_total"]) != 132:
            raise ValueError("Wrong test design")
        criteria = dict(
            paired_rmse=number(c, "family_hi") < 0 and number(c, "delta_rmse") < 0,
            centered_and_r=better("W", "R", primary),
            bias=metric("W", "bias2") < metric("R", "bias2"),
            cross_period_gap=gap("W") < gap("R"),
            short=protected("W", "R", "2-6"),
            medium=protected("W", "R", "7-12"),
            added_skill=better("W", "p", primary),
            held_member=outside("W", "R", "held"),
            later_era=outside("W", "R", "future"),
            both_shifts=outside("W", "R", "both"),
            scale=metric("W", "amplitude") <= metric("R", "amplitude"),
            warm=err("W", "warm") < err("R", "warm"),
            cold=err("W", "cold") < err("R", "cold"),
        )
        coupling = dict(
            medium=better("VG", "V", "7-12"),
            long=better("VG", "V", primary),
            held_member=outside("VG", "V", "held"),
            later_era=outside("VG", "V", "future"),
            both_shifts=outside("VG", "V", "both"),
        )
        # These estimates describe residual shrinkage, separately from the predeclared decision.
        groups = ("train", "held", "future", "both")

        def source_delta(group, first, ref):
            left, right = (source[model, arm, ep, group, "0"] for arm, ep in (first, ref))
            return {k: number(left, k) - number(right, k) for k in ("rmse", "r", "centered")}

        diagnostics = dict(
            soda_long_W_minus_VG={k: metric("W", k) - metric("VG", k) for k in ("rmse", "r", "centered")},
            source_W_minus_VG={g: source_delta(g, ("W", "locked"), ("VG", "locked")) for g in groups},
            source_epoch4_minus_1={
                arm: {g: source_delta(g, (arm, "4"), (arm, "1")) for g in groups}
                for arm in ("R", "VG", "W")
            },
        )
        output[model] = dict(
            criteria=criteria,
            all_met=all(criteria.values()),
            interaction=coupling,
            interaction_supported=all(coupling.values()),
            diagnostics=diagnostics,
        )
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    print(json.dumps(evaluate(parser.parse_args().root), indent=2, allow_nan=False))
