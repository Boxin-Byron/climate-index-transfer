"""Development-only source, calendar, and distribution audit.

Outputs aggregates only.  The Niño3.4 proxy is an area-weighted coarse-grid
approximation, not a reconstruction of the archived label.
"""

import argparse
import csv
from pathlib import Path
import sys

import numpy as np
from scipy.io import netcdf_file

from ocean.data import load_archive, SOURCES
from ocean_cell.training import CellKey, extract_cell
from validation.replay_cell import REPO, CORE, checked_code, archive_fingerprint, read_seal, verify_sources

SPLITS = (
    ("CMIP5", "CMIP5_train", 2, 141),
    ("SODA", "SODA_fit", 2, 72),
    ("SODA", "SODA_validation", 77, 100),
)


def date(origin, index):
    return "%04d-%02d" % (origin + index // 12, index % 12 + 1)


def indexes(row, season, lead):
    target = 24 + 12 * row + season - 1
    return target, np.arange(target - lead - 1, target - lead + 2)


def stats(values):
    values = np.asarray(values, dtype=np.float64)
    if not values.size or not np.isfinite(values).all():
        raise ValueError("empty or nonfinite diagnostic")
    return float(values.mean()), float(values.std())


def proxy(archive, channel, west, east):
    lat = (archive.lat >= -5) & (archive.lat <= 5)
    lon = (archive.lon >= west) & (archive.lon <= east)
    weights = np.cos(np.deg2rad(archive.lat[lat].astype(np.float64)))[:, None] * np.ones((1, lon.sum()))
    result = []
    fractions = []
    masks = []
    for member in range(archive.labels.shape[0]):
        mask = archive.wet[member, channel][np.ix_(lat, lon)]
        w = weights * mask
        if w.sum() == 0:
            raise ValueError("empty regional wet mask")
        block = archive.fields[member, :, channel][:, lat][:, :, lon].astype(np.float64)
        result.append((block * w).sum(axis=(1, 2)) / w.sum())
        fractions.append(float(w.sum() / weights.sum()))
        masks.append(mask)
    return np.array(result), np.array(fractions), np.array(masks)


def review_split(archive, name, first, stop, spec, original_path, label_path):
    regions = (("S0_SSTa", 0, 190, 240), ("H_T300a", 1, 120, 280))
    proxies = {label: proxy(archive, channel, west, east) for label, channel, west, east in regions}
    calendars, distributions, alignments = [], [], []
    with (
        netcdf_file(str(original_path), "r", mmap=True) as nc,
        netcdf_file(str(label_path), "r", mmap=True) as label_nc,
    ):
        for season in range(1, 13):
            labels = archive.labels[:, first:stop, season - 1].astype(np.float64)
            for shift in range(-3, 4):
                p = proxies["S0_SSTa"][0]
                pairs = [
                    (m, 24 + 12 * r + season - 1 + shift)
                    for m in range(labels.shape[0])
                    for r in range(first, stop)
                ]
                pairs = [
                    (m, t, r)
                    for m, t in pairs
                    for r in [(t - shift - 24 - (season - 1)) // 12]
                    if t - shift - 3 >= 0 and t - shift + 5 < p.shape[1]
                ]
                x = np.array([p[m, t : t + 3].mean() for m, t, r in pairs])
                y = np.array([archive.labels[m, r, season - 1] for m, t, r in pairs], dtype=np.float64)
                corr = float(np.corrcoef(x, y)[0, 1]) if x.std() and y.std() else float("nan")
                alignments.append(
                    dict(
                        split=name,
                        season=season,
                        shift_months=shift,
                        n=len(x),
                        correlation=corr,
                        rmse=float(np.sqrt(np.mean((x - y) ** 2))),
                        mean_difference=float(np.mean(x - y)),
                    )
                )
            for lead in range(2, 24):
                cell = extract_cell(archive, (first, stop), CellKey("A", lead, season, 42))
                for i, (m, r) in enumerate(zip(cell.member, cell.row)):
                    target, idx = indexes(int(r), season, lead)
                    if cell.origin[i] != idx[-1] or not np.array_equal(
                        cell.x[i].numpy(), archive.fields[m, idx]
                    ):
                        raise ValueError("extracted input differs from independent calendar")
                    if cell.y[i].item() != archive.labels[m, r, season - 1]:
                        raise ValueError("extracted label differs")
                # Every member, both boundary rows; indices refer directly to original 36-month row.
                for m in range(labels.shape[0]):
                    for r in (first, stop - 1):
                        _, idx = indexes(r, season, lead)
                        local = idx - 12 * r
                        if local.min() < 0 or local.max() >= 36:
                            raise ValueError("raw member window outside original row")
                        i = m * (stop - first) + r - first
                        raw_label = np.asarray(
                            label_nc.variables[spec.label_var][m * spec.rows + r, season - 1],
                            dtype=np.float32,
                        ).reshape(-1)
                        if raw_label.size != 1 or raw_label[0] != cell.y[i].item():
                            raise ValueError("original label and extracted label differ")
                        for ch, var in enumerate(spec.channels):
                            original = np.array(
                                nc.variables[var][m * spec.rows + r, local, :, :], dtype=np.float32
                            )
                            if not np.array_equal(original, cell.x[i, :, ch].numpy()):
                                raise ValueError("original row and extracted fields differ")
                t0, in0 = indexes(first, season, lead)
                t1, in1 = indexes(stop - 1, season, lead)
                calendars.append(
                    dict(
                        split=name,
                        lead=lead,
                        season=season,
                        members=labels.shape[0],
                        years=stop - first,
                        samples=len(cell),
                        first_input_start=date(spec.origin_year, in0[0]),
                        first_input_end=date(spec.origin_year, in0[-1]),
                        first_target_start=date(spec.origin_year, t0),
                        first_target_end=date(spec.origin_year, t0 + 2),
                        last_input_start=date(spec.origin_year, in1[0]),
                        last_input_end=date(spec.origin_year, in1[-1]),
                        last_target_start=date(spec.origin_year, t1),
                        last_target_end=date(spec.origin_year, t1 + 2),
                        end_input_to_target_start_months=lead - 1,
                        end_input_to_target_center_months=lead,
                        raw_boundary_checks=labels.shape[0] * 2,
                        passed=1,
                    )
                )
                lm, ls = stats(labels)
                for region, (series, fractions, masks) in proxies.items():
                    samples = np.array(
                        [
                            [series[m, indexes(r, season, lead)[1]].mean() for r in range(first, stop)]
                            for m in range(labels.shape[0])
                        ]
                    )
                    mean, std = stats(samples)
                    latest = np.array(
                        [
                            [series[m, indexes(r, season, lead)[1][-1]] for r in range(first, stop)]
                            for m in range(labels.shape[0])
                        ]
                    )
                    member_means = samples.mean(axis=1)
                    # Pairwise differing cells in region, summarized without member identities.
                    diffs = [
                        int(np.count_nonzero(masks[a] != masks[b]))
                        for a in range(len(masks))
                        for b in range(a + 1, len(masks))
                    ]
                    distributions.append(
                        dict(
                            split=name,
                            season=season,
                            lead=lead,
                            region=region,
                            n=samples.size,
                            label_mean=lm,
                            label_std=ls,
                            input_proxy_mean=mean,
                            input_proxy_std=std,
                            zero_prediction_rmse=float(np.sqrt(np.mean(labels**2))),
                            persistence_three_month_rmse=float(np.sqrt(np.mean((samples - labels) ** 2)))
                            if region == "S0_SSTa"
                            else "",
                            persistence_last_month_rmse=float(np.sqrt(np.mean((latest - labels) ** 2)))
                            if region == "S0_SSTa"
                            else "",
                            member_mean_min=float(member_means.min()),
                            member_mean_max=float(member_means.max()),
                            member_mean_std=float(member_means.std()),
                            wet_area_fraction_min=float(fractions.min()),
                            wet_area_fraction_max=float(fractions.max()),
                            max_pairwise_mask_cells=max(diffs) if diffs else 0,
                        )
                    )
    return calendars, distributions, alignments


def write_csv(path, rows):
    if not rows:
        raise ValueError("empty report")
    with path.open("x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run(root, data, out):
    import torch

    torch.set_num_threads(1)
    doc, _ = read_seal(root, "protocol")
    checked_code(doc["code_sha256"], CORE, REPO)
    sources = verify_sources(data, REPO, ("CMIP5", "SODA"))
    expected = {k: dict(v, size_ok=True, sha256_ok=True, md5_ok=True) for k, v in sources.items()}
    if doc["data_files"] != expected or set(doc["archives"]) != {"CMIP5", "SODA"}:
        raise ValueError("signed data receipt differs")
    if (
        doc["splits"].get("CMIP5") != [2, 141]
        or doc["splits"].get("fit") != [2, 72]
        or doc["splits"].get("validation") != [77, 100]
    ):
        raise ValueError("signed development split differs")
    out = Path(out)
    if (
        out.resolve() == Path(root).resolve()
        or out.resolve() == Path(data).resolve()
        or Path(data).resolve() in out.resolve().parents
        or out.resolve() in Path(data).resolve().parents
    ):
        raise ValueError("output overlaps source directory")
    if out.exists():
        raise FileExistsError("audit output already exists")
    calendars, distributions, alignments = [], [], []
    source_masks = {}
    for source in ("CMIP5", "SODA"):
        archive = load_archive(data, source)
        if archive_fingerprint(archive, source) != doc["archives"][source]:
            raise ValueError("signed reconstructed archive differs")
        source_masks[source] = {
            name: proxy(archive, ch, west, east)[2]
            for name, ch, west, east in (("S0_SSTa", 0, 190, 240), ("H_T300a", 1, 120, 280))
        }
        # NetCDF is opened only for the relevant signed original input.
        spec = SOURCES[source]
        original_path = Path(data) / spec.input_file
        for src, name, first, stop in SPLITS:
            if source == src:
                # review_split accepts a source path via a lightweight spec override below.
                result = review_split(
                    archive, name, first, stop, spec, original_path, Path(data) / spec.label_file
                )
                for dest, rows in zip((calendars, distributions, alignments), result):
                    dest.extend(rows)
        del archive
    out.mkdir(parents=True)
    write_csv(out / "calendar.csv", calendars)
    write_csv(out / "distribution.csv", distributions)
    write_csv(out / "alignment.csv", alignments)
    mask_rows = []
    for region in ("S0_SSTa", "H_T300a"):
        a, b = source_masks["CMIP5"][region], source_masks["SODA"][region][0]
        differences = np.array([np.count_nonzero(mask != b) for mask in a])
        mask_rows.append(
            dict(
                region=region,
                comparisons=len(differences),
                grid_cells=b.size,
                differing_cells_min=int(differences.min()),
                differing_cells_max=int(differences.max()),
                differing_cells_mean=float(differences.mean()),
            )
        )
    write_csv(out / "mask.csv", mask_rows)
    train_end = 24 + 12 * 71 + 11 + 2
    val_start = indexes(77, 1, 23)[1][0]
    write_csv(
        out / "isolation.csv",
        [
            dict(
                train_latest_target_end=date(1871, train_end),
                validation_earliest_input_start=date(1871, val_start),
                intervening_months=val_start - train_end - 1,
                passed=int(val_start > train_end),
            )
        ],
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        run(args.root, args.data, args.out)
    except (ValueError, OSError, KeyError, RuntimeError, IndexError) as exc:
        print("data audit FAIL " + type(exc).__name__, file=sys.stderr)
        return 1
    print("data audit PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
