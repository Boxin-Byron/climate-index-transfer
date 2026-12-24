"""Recreate the 144-member lead-7 CNN experiment in an explicitly chosen run directory."""
import argparse
import csv
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from _archive import (DATA, DL_ENSO, MEMBER_COLUMNS, SEASONS, SEEDS, WIDTHS, YEARS,
                      ensure_unarchived, ham_predictions, member_rows, metrics, new_directory, read_members)
from ham_gpu import fit, samples


def report(out, ref):
    rows = []
    count = 0
    for i, season in enumerate(SEASONS):
        runs = [json.loads(p.read_text(encoding="utf-8")) for p in sorted((out / season).glob("C*H*_seed*.json"))]
        if not runs:
            continue
        y = np.array(runs[0]["truth"])
        for r in runs:
            np.testing.assert_array_equal(y, r["truth"])
            assert r["season"] == season and r["years"] == YEARS and r["lead"] == 7
        count += len(runs)
        series = [np.mean([r[key] for r in runs], axis=0) for key in ("CMIP5", "SODA")]
        if ref is not None:
            series.append(ref[i])
        row = [season, len(runs)]
        for pred in series:
            assert pred.shape == y.shape == (34,)
            row.extend([np.corrcoef(y, pred)[0, 1], np.mean((pred-y)**2)**.5])
        rows.append(row)
    if len(rows) == 12 and len({r[1] for r in rows}) == 1:
        means = np.mean([r[2:] for r in rows], axis=0)
        if ref is not None:
            np.testing.assert_allclose(means[4], .738051366177, atol=1e-6)
        rows.append(["season_mean", rows[0][1], *means])
    header = ["season", "members", "pre_r", "pre_rmse", "post_r", "post_rmse"]
    if ref is not None:
        header += ["author_r", "author_rmse"]
    with (out / "summary.tmp").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(rows)
    (out / "summary.tmp").replace(out / "summary.csv")
    if count == len(WIDTHS) * len(SEEDS) * len(SEASONS):
        members, truth = read_members(out)
        with (out / "members.tmp").open("w", newline="", encoding="utf-8-sig") as stream:
            writer = csv.writer(stream)
            writer.writerow(MEMBER_COLUMNS)
            writer.writerows(member_rows(metrics(members, truth)))
        (out / "members.tmp").replace(out / "members.csv")
    return count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="New run directory outside results/")
    parser.add_argument("--resume", action="store_true", help="Resume a matching run created by this script")
    parser.add_argument("--data-dir", type=Path, default=DATA)
    parser.add_argument("--with-ham", action="store_true", help="Include Ham's reference scores")
    parser.add_argument("--dl-enso", type=Path, default=DL_ENSO)
    args = parser.parse_args()
    out = ensure_unarchived(args.out)
    marker = out / "ensemble-run.json"
    signature = dict(lead=7, epochs=700, transfer_epochs=20, seeds=list(SEEDS), with_ham=args.with_ham)
    if args.resume:
        if not marker.is_file() or json.loads(marker.read_text(encoding="utf-8")) != signature:
            parser.error("Cannot resume without a matching ensemble-run.json")
    elif out.exists():
        parser.error("Choose a new output directory or use --resume for a previous run.")
    import torch

    if not torch.cuda.is_available():
        parser.error("The archived 144-member training setup requires CUDA. Use check_defense_numbers.py for scoring.")
    ref = ham_predictions(dl_enso=args.dl_enso) if args.with_ham else None
    if not args.resume:
        new_directory(out)
        marker.write_text(json.dumps(signature, indent=2), encoding="utf-8")
    print(torch.__version__, torch.cuda.get_device_name(), "TF32", torch.backends.cudnn.allow_tf32, flush=True)
    count = report(out, ref)
    total = len(SEASONS) * len(WIDTHS) * len(SEEDS)
    for seed in SEEDS:
        for c, h in WIDTHS:
            for month in (12, 3, 6, 9, 1, 2, 4, 5, 7, 8, 10, 11):
                season = SEASONS[month-1]
                stem = out / season / f"C{c}H{h}_seed{seed}"
                result = stem.with_suffix(".json")
                if result.exists():
                    continue
                if (out / "PAUSE").exists():
                    print("Paused after", count, flush=True)
                    return
                stem.parent.mkdir(exist_ok=True)
                print(f"{count+1}/{total} {season} {stem.name}", flush=True)
                start = perf_counter()
                data = {name: samples(name, 7, month, data_dir=args.data_dir) for name in ("CMIP5", "SODA", "GODAS")}
                model, y, pred = fit(data, c, h, seed)
                torch.save(model.state_dict(), stem.with_suffix(".pt"))
                seconds = perf_counter() - start
                record = dict(season=season, lead=7, c=c, h=h, seed=seed, seconds=seconds,
                              years=YEARS, truth=y.tolist(), **pred)
                stem.with_suffix(".tmp").write_text(json.dumps(record, allow_nan=False), encoding="utf-8")
                stem.with_suffix(".tmp").replace(result)
                count = report(out, ref)
                print(f"completed {count}/{total} in {seconds:.1f}s", flush=True)


if __name__ == "__main__":
    main()
