"""Recompute the archived lead-7 results. No weight files or training required."""
import argparse
from pathlib import Path

import numpy as np

from _archive import ARCHIVE, DATA, DL_ENSO, check_csv, ham_predictions, metrics, observed_labels, read_members


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=ARCHIVE, help="Directory containing 12 season folders")
    parser.add_argument("--full", action="store_true", help="Also verify GODAS labels and Ham's reference forecasts")
    parser.add_argument("--data-dir", type=Path, default=DATA)
    parser.add_argument("--dl-enso", type=Path, default=DL_ENSO)
    args = parser.parse_args()

    members, y = read_members(args.archive)
    pr = members.mean((1, 2))
    pre, post = pr
    if args.full:
        lab = observed_labels(args.data_dir)
        np.testing.assert_array_equal(observed_labels(args.data_dir, "12mn_3mv"), lab)
        np.testing.assert_array_equal(y, lab[2:].T)
        ref = ham_predictions(dl_enso=args.dl_enso)
        pr = np.concatenate([pr, ref[None]])
    scores = check_csv(args.archive, members, pr, y)
    print("Verified 144 JSON members against summary.csv and members.csv")
    for label, score in zip(("pre", "post", "Ham"), scores):
        r, rmse = score[:, :2].mean(0)
        print(f"{label} mean r={r:.9f}, mean RMSE={rmse:.9f} deg C")
    print("std pre/post/actual", *[x.std(1).mean() for x in (pre, post, y)])
    print("winter std pre/post/actual", *[x[-1].std() for x in (pre, post, y)])
    print("winter r and RMSE before/after", scores[:2, -1, :2])
    print("winter predictions at 1997/98 and 2015/16", pr[:2, -1, [13, 31]], y[-1, [13, 31]])
    for j in (13, 31):
        print(1984+j, "post member max", members[1, :, :, -1, j].max(), "truth", y[-1, j])
    mask = ~np.isin(np.arange(34), [13, 31])
    print("other 32 winters", metrics(pr[:2, -1, mask], y[-1, mask])[:, :2])
    print("worse winters in total", np.sum(abs(pre[-1]-y[-1]) < abs(post[-1]-y[-1])))
    print("JJA r and RMSE", scores[:2, 5, :2])
    print("count r up, RMSE down, SD down", (scores[0, :, 0] < scores[1, :, 0]).sum(),
          (scores[0, :, 1] > scores[1, :, 1]).sum(), (pre.std(1) > post.std(1)).sum())
    print("mean bias winter", (pr[:2, -1] - y[-1]).mean(1))
    if not args.full:
        print("Archive-only checks passed. Use --full to validate original labels and Ham forecasts.")
        return

    # Persistence uses the last available three-month mean, e.g. AMJ for a DJF target.
    months = np.arange(12)[None, :] + np.arange(2, 36)[:, None] * 12
    persist = lab.reshape(-1)[months - 8].T
    np.testing.assert_array_equal(persist[-1], lab[2:, 3])
    ps = metrics(persist, y)[:, :2]
    print("persistence, AMJ to DJF", ps[-1], "across all seasons", ps.mean(0))
    rng = np.random.default_rng(42)
    ix = (rng.integers(0, 34, (5000, 12, 1)) + np.arange(3)) % 34
    sim = []
    for a in np.array_split(ix.reshape(5000, -1)[:, :34], 25):
        sim.append(metrics(pr[:, :, a], y[:, a]).mean(1)[:, :, :2])
    est = np.concatenate(sim, axis=1)
    for i, label in ((0, "pre"), (2, "Ham")):
        print("post minus", label, "95% intervals [r, RMSE]",
              np.quantile(est[1] - est[i], [.025, .975], axis=0).T)
    print("author diff", scores[1, :, 0].mean() - scores[2, :, 0].mean())


if __name__ == "__main__":
    main()
