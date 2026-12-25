"""Generate the 2x2 Nino3.4 target-season by lead-time diagnostic figure."""

import argparse
from contextlib import suppress
import csv
import hashlib
import io
import math
import os
from pathlib import Path
import sys
from typing import Dict, List, Optional, Sequence, Tuple

EXPECTED_SHA256 = "84bfdd7e3bd6ab07581da78ad0b168459713a78619c9d15bf379dead4c01358a"
DEFAULT_INPUT = Path("results/nino34/season_interaction/season_profiles.csv")
OUT_FILENAME = "season_landscape.png"
SEASONS = ("JFM", "FMA", "MAM", "AMJ", "MJJ", "JJA", "JAS", "ASO", "SON", "OND", "NDJ", "DJF")
LEADS, LEAD_TICKS, HIGHLIGHT_LEAD = tuple(range(2, 24)), [2, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23], 7
REQUIRED_COLUMNS = (
    "scope_type", "scope", "cells", "quantity", "metric", "season", "month", "n_years", "value",
    "ci_low", "ci_high", "first_half_1984_2000", "second_half_2001_2017", "n_years_half",
    "block_years", "draws", "seed", "resample_scheme",
)
PANEL_SPECS = (
    (("ham", "r"), "(a) Ham archived CNN"),
    (("post", "r"), "(b) Separate FNO + Transformer"),
    (("xro", "r"), "(c) Shared FNO + Transformer with XRO"),
    (("xro-post", "rmse"), "(d) Shared XRO model minus separate FNO"),
)
PANEL_KEYS = tuple(spec[0] for spec in PANEL_SPECS)
CORR_VMIN, CORR_VMAX, CORR_TICKS = -0.1, 1.0, [-0.1, 0.2, 0.5, 0.8, 1.0]
DIFF_VMIN, DIFF_VMAX, DIFF_TICKS = -0.30, 0.30, [-0.30, -0.15, 0.00, 0.15, 0.30]
DIV_COLORS = ((0.0, "#2166AC"), (0.25, "#92C5DE"), (0.5, "#FFFFFF"), (0.75, "#F4A582"), (1.0, "#B2182B"))
FIG_SIZE, FIG_DPI = (8.8, 6.0), 250
FOOTNOTE_TEXT = (
    "GODAS 1984\u20132017 (34 target start years). White contour marks r = 0.5 in panels a\u2013c. Dashed lines highlight lead 7.\n"
    "Negative (blue) \u0394RMSE in panel d indicates lower error for the shared XRO model relative to separate FNO."
)


def _parse_strict_uint(raw: str, name: str) -> int:
    token = raw.strip()
    if not token or not token.isascii() or not token.isdigit() or (len(token) > 1 and token[0] == "0"):
        raise ValueError("Invalid integer for %s" % name)
    return int(token)


def _parse_float(raw: str, name: str) -> float:
    try:
        val = float(raw.strip())
    except ValueError as exc:
        raise ValueError("Invalid float for %s" % name) from exc
    if not math.isfinite(val):
        raise ValueError("Non-finite float for %s" % name)
    return val


def _iter_csv_rows(text: str) -> List[Dict[str, str]]:
    reader = csv.DictReader(io.StringIO(text, newline=""))
    if not reader.fieldnames or len(set(reader.fieldnames)) != len(reader.fieldnames):
        raise ValueError("Invalid CSV header in season_profiles.csv")
    if any(col not in reader.fieldnames for col in REQUIRED_COLUMNS):
        raise ValueError("Missing required columns in season_profiles.csv")
    rows = list(reader)
    if any(None in row or any(row[col] is None for col in reader.fieldnames) for row in rows):
        raise ValueError("Malformed row width in season_profiles.csv")
    return rows


def verify_and_read_input(path: Path) -> str:
    if path.is_dir():
        raise IsADirectoryError("Input path is a directory")
    if not path.is_file():
        raise FileNotFoundError("Input CSV file does not exist")
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != EXPECTED_SHA256:
        raise ValueError("SHA-256 mismatch for season_profiles.csv (expected %s, got %s)" % (EXPECTED_SHA256, digest))
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError("Invalid UTF-8 in season_profiles.csv") from exc


def parse_season_profiles_csv(text: str) -> Dict[Tuple[str, str], List[List[float]]]:
    seen: Dict[Tuple[str, str, int, int], float] = {}
    panel_set, lead_set = frozenset(PANEL_KEYS), frozenset(LEADS)
    for row in _iter_csv_rows(text):
        if row["scope_type"].strip() != "lead":
            continue
        panel_key = (row["quantity"].strip(), row["metric"].strip())
        if panel_key not in panel_set:
            continue
        lead = _parse_strict_uint(row["scope"], "scope")
        if lead not in lead_set:
            continue
        if _parse_strict_uint(row["cells"], "cells") != 1 or _parse_strict_uint(row["n_years"], "n_years") != 34:
            raise ValueError("Unexpected cells or n_years in season_profiles.csv")
        month = _parse_strict_uint(row["month"], "month")
        if month < 1 or month > 12 or row["season"].strip() != SEASONS[month - 1]:
            raise ValueError("Invalid or mismatched season/month in season_profiles.csv")
        cell_key = (panel_key[0], panel_key[1], lead, month)
        if cell_key in seen:
            raise ValueError("Duplicate cell key %s in season_profiles.csv" % (cell_key,))
        val = _parse_float(row["value"], "value")
        if panel_key[1] == "r" and (val < -1.0 - 1e-9 or val > 1.0 + 1e-9):
            raise ValueError("Out-of-range correlation value in season_profiles.csv")
        seen[cell_key] = val

    grids: Dict[Tuple[str, str], List[List[float]]] = {}
    for qty, metric in PANEL_KEYS:
        if any((qty, metric, lead, month) not in seen for month in range(1, 13) for lead in LEADS):
            raise ValueError("Incomplete panel grid for %s/%s" % (qty, metric))
        grids[(qty, metric)] = [[seen[(qty, metric, lead, month)] for lead in LEADS] for month in range(1, 13)]
    return grids


def load_verified_data(path: Path) -> Dict[Tuple[str, str], List[List[float]]]:
    return parse_season_profiles_csv(verify_and_read_input(path))


def _configure_axis(ax: object, title: str, show_x: bool, show_y: bool) -> None:
    ax.set(facecolor="white", xlim=(1.5, 23.5), ylim=(11.5, -0.5))
    for spine in ax.spines.values():
        spine.set(color="#333333", linewidth=0.75)
    for guide_x in (HIGHLIGHT_LEAD - 0.5, HIGHLIGHT_LEAD + 0.5):
        ax.axvline(guide_x, color="#111111", linestyle="--", linewidth=0.75, alpha=0.72, zorder=4)
    ax.set_xticks(LEAD_TICKS)
    ax.set_xticklabels([str(t) for t in LEAD_TICKS])
    ax.set_yticks(list(range(12)))
    ax.set_yticklabels(list(SEASONS))
    ax.tick_params(axis="both", which="major", direction="out", length=3.0, width=0.75, colors="#222222",
                   labelsize=7.8, pad=2.8, labelbottom=show_x, labelleft=show_y)
    tick_7 = ax.xaxis.get_major_ticks()[LEAD_TICKS.index(HIGHLIGHT_LEAD)]
    tick_7.tick1line.set(markersize=5.2, markeredgewidth=1.4, color="#111111")
    if show_x:
        tick_7.label1.set(fontweight="bold", color="#111111")
        ax.set_xlabel("Lead (months)", fontsize=8.8, color="#1A1A1A", labelpad=4.0)
    if show_y:
        ax.set_ylabel("Target season", fontsize=8.8, color="#1A1A1A", labelpad=4.5)
    ax.set_title(title, loc="left", fontsize=8.5, fontweight="bold", color="#1A1A1A", pad=5.0)


def build_figure(data: Dict[Tuple[str, str], List[List[float]]]) -> object:
    import numpy as np
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.figure import Figure
    from matplotlib.gridspec import GridSpec

    fig = Figure(figsize=FIG_SIZE, dpi=FIG_DPI, facecolor="white")
    FigureCanvasAgg(fig)
    gs_heat = GridSpec(2, 2, figure=fig, left=0.090, right=0.855, bottom=0.165, top=0.935, wspace=0.070, hspace=0.18)
    gs_cbar = GridSpec(2, 1, figure=fig, left=0.873, right=0.892, bottom=0.165, top=0.935, hspace=0.18)
    axes = [fig.add_subplot(gs_heat[r, c]) for r in range(2) for c in range(2)]
    cax_top, cax_bot = fig.add_subplot(gs_cbar[0, 0]), fig.add_subplot(gs_cbar[1, 0])

    div_cmap = LinearSegmentedColormap.from_list("xro_minus_post_bwr", list(DIV_COLORS), N=257)
    x_coords, y_coords, images = np.arange(2, 24, dtype=float), np.arange(12, dtype=float), []
    for idx, (ax, (panel_key, title)) in enumerate(zip(axes, PANEL_SPECS)):
        arr = np.asarray(data[panel_key], dtype=float)
        if arr.shape != (12, 22):
            raise ValueError("Invalid grid shape for %s/%s" % panel_key)
        is_corr = panel_key[1] == "r"
        im = ax.imshow(
            arr, origin="upper", aspect="auto", interpolation="nearest", extent=(1.5, 23.5, 11.5, -0.5),
            cmap="viridis" if is_corr else div_cmap,
            vmin=CORR_VMIN if is_corr else DIFF_VMIN, vmax=CORR_VMAX if is_corr else DIFF_VMAX, zorder=2,
        )
        if is_corr and float(arr.min()) < 0.5 < float(arr.max()):
            ax.contour(x_coords, y_coords, arr, levels=[0.5], colors=["#FFFFFF"], linewidths=1.4, zorder=3)
        _configure_axis(ax, title, show_x=(idx >= 2), show_y=(idx % 2 == 0))
        images.append(im)

    for im, cax, ticks, fmt, label, fsize, mark_half in (
        (images[0], cax_top, CORR_TICKS, "%.1f", "Pearson r (panels a\u2013c)", 8.2, True),
        (images[3], cax_bot, DIFF_TICKS, "%.2f", "\u0394RMSE (\u00b0C, blue lowers error)", 8.0, False),
    ):
        cb = fig.colorbar(im, cax=cax, ticks=ticks, format=fmt)
        cb.set_label(label, fontsize=fsize, color="#1A1A1A", labelpad=5.0)
        cb.ax.tick_params(labelsize=7.8, colors="#222222", length=3.0, width=0.75)
        cb.outline.set(edgecolor="#333333", linewidth=0.75)
        if mark_half:
            cb.ax.axhline(0.5, color="#FFFFFF", linewidth=1.4)

    fig.text(0.090, 0.015, FOOTNOTE_TEXT, fontsize=7.6, color="#333333", ha="left", va="bottom", linespacing=1.28)
    return fig


def render_png_bytes(fig: object) -> bytes:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=FIG_DPI, facecolor="white", metadata={"Software": None})
    return buf.getvalue()


def write_png(out_dir: Path, png_bytes: bytes) -> Path:
    if os.path.lexists(str(out_dir)):
        raise FileExistsError("Output path already exists")
    created, cur = [], Path(os.path.abspath(str(out_dir)))  # type: Tuple[List[Path], Path]
    while not os.path.lexists(str(cur)) and cur.parent != cur:
        created.append(cur)
        cur = cur.parent
    out_dir.mkdir(parents=True, exist_ok=False)
    target = out_dir / OUT_FILENAME
    try:
        with open(str(target), "xb") as fh:
            fh.write(png_bytes)
    except BaseException:
        with suppress(OSError):
            os.unlink(str(target))
        for path in created:
            with suppress(OSError):
                path.rmdir()
        raise
    return target


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot Nino3.4 season-by-lead landscape figure.")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT, help="Verified season_profiles.csv path.")
    parser.add_argument("--out", type=Path, required=True, help="Brand-new output directory.")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    try:
        if os.path.lexists(str(args.out)):
            raise FileExistsError("Output path already exists")
        write_png(args.out, render_png_bytes(build_figure(load_verified_data(args.input))))
    except (ValueError, FileNotFoundError, FileExistsError, OSError) as exc:
        msg = exc.args[0] if exc.args and getattr(exc, "filename", None) is None else (getattr(exc, "strerror", None) or type(exc).__name__)
        sys.stderr.write("Error - %s\n" % msg)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
