"""Member-wise physics checks inside the early CMIP5 training block."""

import argparse
import io
import itertools
from pathlib import Path

import numpy as np

from ocean import perturb
from ocean_cell import contract as base, training as cells
from ocean_cell.contract import require
from ocean_geo import contract as geo, report, skill, branch_stats as bs
from ocean_rank.train import BASELINE

CODE = (
    "ocean_state/__init__.py",
    "ocean_state/PROBE.md",
    "ocean_state/probe.py",
    "ocean/perturb.py",
    "ocean_geo/skill.py",
    "ocean_geo/branch_stats.py",
    "ocean_geo/report.py",
    "ocean_rank/train.py",
    "ocean_cell/training.py",
    "ocean_geo/contract.py",
)
HOLD = (6, 13, 20)
TRAIN = tuple(i for i in range(21) if i not in HOLD)
EARLY = (11, 99)
REFS = ("raw", "relative")
MODELS = ("basic", "memory", "coupled")


def basis(source, i):
    wet = source.wet[i]
    lat, lon = source.lat, source.lon
    s = perturb.normalized_area_weights(lat, wet[0] & perturb.make_box_mask(lat, lon, -5, 5, 190, 240))
    h = perturb.normalized_area_weights(lat, wet[1] & perturb.make_box_mask(lat, lon, -5, 5, 120, 280))
    unit = perturb.build_perturbation_patterns(lat, lon, wet[1], delta=0.2)["tilt_unit"]
    require(abs((h * unit).sum()) < 1e-10 and abs((h * unit**2).sum() - 1) < 1e-10, "Nonorthogonal tilt")
    return np.stack([s, h, h * unit])


def project(source):
    series = []
    for i in TRAIN:
        w = basis(source, i)
        fields = source.fields[i, : 24 + 12 * EARLY[1]]
        series.append(
            np.stack([np.einsum("thw,hw->t", fields[:, c], z) for c, z in zip((0, 1, 1), w)], axis=-1)
        )
    return np.stack(series)


def calendar(lead, season, span=EARLY):
    o = 24 + 12 * np.arange(*span) + season - lead
    require(o[0] >= 134 and 2 <= lead <= 23 and 1 <= season <= 12, "Missing historical support")
    return o


def coordinates(series, origins):
    c = series[:, origins[:, None] + np.arange(-2, 1)]
    p = series[:, origins[:, None] + np.arange(-14, -11)]
    b = series[:, origins[:, None] + np.arange(-134, -14)].mean(2)
    return c.mean(2), p.mean(2), c[:, :, 2] - c[:, :, 0], b


def features(latest, last_year, tendency):
    h, d = latest[..., 1], latest[..., 2]
    hp, dp = last_year[..., 1], last_year[..., 2]
    return np.concatenate([latest, tendency, last_year, np.stack([h * d, h * dp, hp * d, hp * dp], -1)], -1)


def fit(x, y, held):
    train = x[~held].reshape(-1, x.shape[-1])
    target = y[~held].ravel()
    mu, sd = train.mean(0), train.std(0)
    z = (x - mu) * np.divide(1.0, sd, out=np.zeros_like(sd), where=sd > 1e-8)
    a = z[~held].reshape(train.shape)
    w = np.linalg.solve(a.T @ a + len(a) * 0.01 * np.eye(a.shape[1]), a.T @ (target - target.mean()))
    return target.mean() + z[held] @ w


def generate(source):
    series = project(source)
    first, last = EARLY
    y = source.labels[list(TRAIN), first:last].astype(float)
    out = np.full((2, 3, len(TRAIN), last - first, 12, 22), np.nan)
    for s, l in itertools.product(geo.SEASONS, geo.LEADS):
        c, p, v, b = coordinates(series, calendar(l, s))
        for ref in range(2):
            x = features(c - ref * b, p - ref * b, v)
            for m, q in enumerate((6, 9, 13)):
                for k in range(3):
                    held = np.arange(len(TRAIN)) % 3 == k
                    out[ref, m, held, :, s - 1, l - 2] = fit(x[:, :, :q], y[:, :, s - 1], held)
    require(np.isfinite(out).all(), "Incomplete cross-member results")
    return dict(forecast=out, truth=y[:, :, :, None] * np.ones(22))


def tables(archive):
    for i, ref in enumerate(REFS):
        for j, model in enumerate(MODELS):
            x, y = archive["forecast"][i, j], archive["truth"]
            data = skill._metrics(x.swapaxes(0, 1), y.swapaxes(0, 1))
            require(np.isfinite(data["r"]).all(), "Constant predictor")
            for k in (0, 1, 2, "all"):
                use = np.arange(len(TRAIN))
                if k != "all":
                    use = use[use % 3 == k]
                for band in bs.BANDS:
                    sl = skill._band_slice(band)
                    yield dict(
                        reference=ref,
                        model=model,
                        fold=k,
                        band=skill._band_name(band),
                        n_members=len(use),
                        n_cells=12 * (band[1] - band[0] + 1),
                        **{
                            v: data[v][use, :, sl].mean()
                            for v in ("rmse", "r", "bias2", "mse", "sd_ratio", "amplitude")
                        },
                    )


def run(root, previous, data):
    code = geo.hashes(CODE)
    doc, protocol = geo.protocol(previous)
    require(
        protocol == BASELINE["protocol"]
        and root.resolve().parent == previous.resolve().parent
        and not root.is_symlink()
        and not root.exists(),
        "Invalid probe context",
    )
    source = cells.load_verified_archive(data, doc, "CMIP5")
    entries = generate(source)
    rows = list(tables(entries))
    require(
        len(rows) == 96 and geo.hashes(CODE) == code and geo.protocol(previous)[1] == protocol,
        "Changed inputs",
    )
    root.mkdir()
    f = io.BytesIO()
    np.savez(f, **entries)
    file = root / "probe.csv"
    base.publish(root / "probe.npz", f.getvalue())
    base.publish(file, report.csv_bytes(rows))
    return base.seal(
        root,
        "probe",
        dict(
            version=1,
            protocol=protocol,
            code=code,
            archive=base.digest(root / "probe.npz"),
            files={file.name: base.digest(file)},
            rows=len(rows),
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("root", "previous", "data"):
        parser.add_argument("--" + field, required=True, type=Path)
    args = parser.parse_args()
    print("Physics probe", run(args.root, args.previous, args.data))
