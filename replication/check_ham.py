"""Compare the Ham et al. archived predictions to the source table for Extended Data Fig. 2b."""
import argparse
import json
from pathlib import Path

import numpy as np

from _archive import DATA, DL_ENSO, ham_predictions, new_directory, observed_labels, unique


def score(x, y):
    return np.array([[np.corrcoef(a, b)[0, 1] for a, b in zip(xs, ys)] for xs, ys in zip(x, y)])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, help="Source .xlsx with sheet 2b (default: data/reference/*.xlsx)")
    parser.add_argument("--data-dir", type=Path, default=DATA)
    parser.add_argument("--dl-enso", type=Path, default=DL_ENSO)
    parser.add_argument("--out", type=Path, help="New directory for Ham_scores.json")
    args = parser.parse_args()
    from openpyxl import load_workbook

    source = args.reference or unique(args.data_dir / "reference", "*.xlsx")
    workbook = load_workbook(source, read_only=True, data_only=True)
    try:
        ref = np.asarray(list(workbook["2b"].values)[2:], dtype=float)
    finally:
        workbook.close()
    leads, published, mixed = ref.T
    np.testing.assert_array_equal(leads, np.arange(1, 24))
    # The original lead-1 forecast uses a two-month rather than a three-month target.
    truth = np.stack([observed_labels(args.data_dir, "12mn_2mv")[2:].T] +
                     [observed_labels(args.data_dir, "12mn_3mv")[2:].T] * 22)
    pred = np.stack([ham_predictions(lead, args.dl_enso) for lead in range(1, 24)])
    corr = score(pred, truth)
    avg = corr.mean(1)
    print("Max discrepancy:", abs(avg - published).max())
    np.testing.assert_allclose(avg, published, atol=1e-6, rtol=0)
    # Omit one year across all 12 target windows, without refitting.
    loo = np.array([score(np.delete(pred, k, 2), np.delete(truth, k, 2)).mean(1) for k in range(34)])
    print("lead / mean / published / min / max / omitted year for min")
    for i in (5, 6, 11, 16, 17, 22):
        print(i+1, avg[i], published[i], loo[:, i].min(), loo[:, i].max(), 1984 + loo[:, i].argmin())
    print("17-month, number remaining >0.5:", int(sum(loo[:, 16] > .5)))
    print("17-month cases dropping below 0.5", np.arange(1984, 2018)[loo[:, 16] < .5])
    if args.out:
        summary = dict(mean=avg, published=published, mixed=mixed, per_season=corr, omit_one_row=loo)
        (new_directory(args.out) / "Ham_scores.json").write_text(
            json.dumps({k: v.tolist() for k, v in summary.items()}, indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
