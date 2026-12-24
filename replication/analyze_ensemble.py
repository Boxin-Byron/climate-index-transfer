"""Analyze stored forecasts. Write derived tables and figures only on request."""
import argparse
import csv
from pathlib import Path

import numpy as np

from _archive import (ARCHIVE, DATA, DL_ENSO, MEMBER_COLUMNS, SEASONS, check_csv, ham_predictions,
                      member_rows, metrics, new_directory, observed_labels, read_members)


def plot(scores, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 1, figsize=(11.2, 7.5))
    fig.subplots_adjust(left=.095, right=.97, top=.81, bottom=.15, hspace=.4)
    fig.text(.048, .935, "Niño3.4 forecasts at a 7-month lead", fontsize=19, weight="bold", color="#17293b")
    fig.text(.049, .88, "1984–2017, verified separately for each target season.", fontsize=11, color="#41566a")
    legend = [("Before transfer (12)", "#245487", "o"), ("After transfer (12)", "#941b2e", "s"),
              ("Ham et al. (40)", "#586873", "^")]
    for j, (axis, label) in enumerate(zip(axes, ("Pearson correlation", "RMSE (°C)"))):
        for k, (name, color, marker) in enumerate(legend[:len(scores)]):
            axis.plot(np.arange(12), scores[k, :, j], marker=marker, color=color,
                      ls="--" if k == 2 else "-", lw=1.8, ms=5, label=name)
        axis.set_xticks(np.arange(12), SEASONS)
        axis.set_xlim(-.3, 11.3)
        axis.set_title(label, loc="left", fontsize=12, color="#17293b")
        axis.spines[:].set_visible(False)
        axis.grid(axis="y", color="#dce3ea", lw=.7)
        axis.tick_params(length=0, pad=6)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper right", bbox_to_anchor=(.983, .866),
               ncol=len(scores), frameon=False, fontsize=10)
    fig.text(.049, .044, "Ensemble means evaluated against GODAS. Each season contains 34 years.",
             fontsize=9.5, color="#41566a")
    fig.savefig(output / "season_comparison.png", dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    parser.add_argument("--full", action="store_true", help="Compare against independent GODAS and Ham files")
    parser.add_argument("--data-dir", type=Path, default=DATA)
    parser.add_argument("--dl-enso", type=Path, default=DL_ENSO)
    parser.add_argument("--out", type=Path, help="New directory for a regenerated members.csv")
    parser.add_argument("--plot", action="store_true", help="Also save a PNG in --out (requires matplotlib)")
    args = parser.parse_args()
    if args.plot and not args.out:
        parser.error("--plot requires --out NEW_DIRECTORY")
    x, y = read_members(args.archive)
    pr = x.mean((1, 2))
    if args.full:
        np.testing.assert_array_equal(y, observed_labels(args.data_dir, "12mn_3mv")[2:].T)
        pr = np.concatenate([pr, ham_predictions(dl_enso=args.dl_enso)[None]])
    scores = check_csv(args.archive, x, pr, y, require_members=False)
    if args.full:
        np.testing.assert_allclose(scores[-1, :, 0].mean(), .738051366177, atol=1e-9, rtol=0)
    models = metrics(x, y)
    print("Stage means: r, RMSE, MAE, bias, SD")
    print("members", np.round(models.mean((1, 2, 3)), 5))
    print("ensembles" + (" and Ham" if args.full else ""), np.round(scores.mean(1), 5))
    for m in (models, scores):
        inc = m[1, ..., 0] > m[0, ..., 0]
        dec = m[1, ..., 1] < m[0, ..., 1]
        print("r up, RMSE down, both better, both worse", inc.sum(), dec.sum(),
              (inc & dec).sum(), (~inc & ~dec).sum())
    print("SD of reference (seasonal mean)", y.std(-1).mean())
    print("Fewer fluctuations after tuning", sum(scores[1, :, 4] < scores[0, :, 4]))
    print("Average MSE components: bias, amplitude, correlation")
    for a in pr:
        parts = [np.mean((a-y).mean(-1)**2), np.mean((a.std(-1)-y.std(-1))**2),
                 np.mean(2 * a.std(-1) * y.std(-1) * (1 - metrics(a, y)[:, 0]))]
        np.testing.assert_allclose(sum(parts), np.mean((a-y)**2))
        print(np.round(parts, 5))
    # Preserve the original 5,000-draw replication. The independent audit uses 10,000 draws.
    for length in (2, 3, 5):
        rng = np.random.default_rng(42)
        ix = (rng.integers(0, 34, (5000, (34 + length - 1) // length, 1)) + np.arange(length)) % 34
        ix = ix.reshape(5000, -1)[:, :34]
        sims = []
        for batch in np.array_split(ix, 25):
            s = metrics(pr[:, :, batch], y[:, batch]).mean(axis=1)
            sims.append(np.stack([s[1, :, :2] - s[k, :, :2] for k in range(len(pr)) if k != 1], axis=1))
        print("block", length, np.round(np.quantile(np.concatenate(sims), [.025, .975], axis=0), 5))
    if args.out:
        output = new_directory(args.out)
        with (output / "members.csv").open("x", newline="", encoding="utf-8-sig") as stream:
            writer = csv.writer(stream)
            writer.writerow(MEMBER_COLUMNS)
            writer.writerows(member_rows(models))
        if args.plot:
            plot(scores, output)


if __name__ == "__main__":
    main()
