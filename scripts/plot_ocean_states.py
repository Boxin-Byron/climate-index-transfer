"""Supplementary figure for warm/cold initial-state heat-memory pairs.

Usage:
    python -B -m scripts.plot_ocean_states --root RUN/state --out RUN/state_figures

Reads points.csv and stability.csv from --root and writes states.png (220 dpi)
and states.svg into a brand-new --out directory. Pure stdlib at import time;
matplotlib is imported lazily only during rendering.
"""

from __future__ import annotations

if __name__ == "__main__" and not __package__:
    raise SystemExit("Run as module: python -B -m scripts.plot_ocean_states --root RUN/state --out RUN/state_figures")

import argparse, csv, io, math, os, sys, tempfile
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

PLOT_BANDS: Tuple[Tuple[str, int, int], ...] = (("2-6", 2, 6), ("7-12", 7, 12), ("13-18", 13, 18), ("19-23", 19, 23))
BAND_ORDER: Tuple[str, ...] = tuple(band for band, _ls, _le in PLOT_BANDS)
BAND_LABELS: Tuple[str, ...] = ("2–6", "7–12", "13–18", "19–23")
BAND_BOUNDS: Dict[str, Tuple[int, int]] = {band: (ls, le) for band, ls, le in PLOT_BANDS}
SOURCES: Tuple[str, ...] = ("GODAS", "SODA")
CONTRAST_METRICS: Tuple[str, ...] = ("cmw_truth", "cmw_b")
OUTPUT_FILES: Tuple[str, ...] = ("states.png", "states.svg")
POINTS_REQUIRED_COLUMNS: Tuple[str, ...] = (
    "source", "band", "lead_start", "lead_end", "n_common_cells",
    "warm_truth", "cold_truth", "warm_b", "cold_b", "cmw_truth", "cmw_b",
)
STABILITY_REQUIRED_COLUMNS: Tuple[str, ...] = ("band", "metric", "point", "boot_p025", "boot_p975")

FIG_WIDTH_IN, FIG_HEIGHT_IN, PNG_DPI = 11.8, 5.6, 220
_PNG_SIG = b"\x89PNG\r\n\x1a\n"
_CONSISTENCY_TOL = 1e-9
_DASH_MODEL: Tuple[int, Tuple[float, float]] = (0, (4.5, 2.2))

FIGURE_TITLE: str = "Upper-ocean heat and Niño3.4 after warm and cold starts"
FIGURE_SUBTITLE: str = (
    "Each pair shares a forecast lead and target season, "
    "with similar initial sea surface temperatures but different heat storage."
)
FIGURE_FOOTNOTE: str = (
    "Both groups use common season–lead cells. H is the equatorial Pacific temperature anomaly averaged over the upper 300 m.\n"
    "A positive contrast means the high-H minus low-H difference is larger for cold starts than for warm starts.\n"
    "GODAS and Model B cover 1984–2017. Bars give the central 95% of a paired 3-year circular block bootstrap.\n"
    "SODA covers 1875–1972 and shows point estimates only. These comparisons are exploratory."
)

_RC_PARAMS: Dict[str, Any] = {
    "svg.fonttype": "none", "font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "axes.edgecolor": "#333333", "axes.linewidth": 0.85, "axes.titlesize": 10.0, "axes.titleweight": "bold",
    "axes.labelsize": 9.1, "xtick.labelsize": 8.4, "ytick.labelsize": 8.3, "xtick.color": "#222222",
    "ytick.color": "#222222", "legend.fontsize": 8.0, "figure.facecolor": "white",
    "axes.facecolor": "white", "savefig.facecolor": "white", "axes.unicode_minus": True,
}
_LEFT_SERIES: Tuple[Tuple[str, str, str, str, Any, bool], ...] = (
    ("warm_truth", "Warm state, obs.", "#D55E00", "o", "-", False),
    ("cold_truth", "Cold state, obs.", "#0072B2", "s", "-", False),
    ("warm_b", "Warm state, Model B", "#D55E00", "o", _DASH_MODEL, True),
    ("cold_b", "Cold state, Model B", "#0072B2", "s", _DASH_MODEL, True),
)
_RIGHT_SERIES: Tuple[Tuple[str, str, str, str, float, bool, bool], ...] = (
    ("godas_obs", "GODAS observed (95% int.)", "#111111", "o", -0.20, False, True),
    ("godas_b", "Model B, GODAS (95% int.)", "#D55E00", "s", 0.0, True, True),
    ("soda_obs", "SODA earlier ref. (point only)", "#009E73", "D", 0.20, False, False),
)


class StatePlotError(ValueError):
    """Raised when state-pair CSV inputs fail schema or value validation."""


def _parse_int(raw: str, label: str) -> int:
    text = raw.strip()
    body = text[1:] if text and text[0] in "+-" else text
    if not body or not (body.isascii() and body.isdigit()):
        raise StatePlotError(f"Invalid integer for {label}: {raw!r}")
    return int(text)


def _parse_float(raw: str, label: str) -> float:
    text = raw.strip()
    if not text:
        raise StatePlotError(f"Missing numeric value for {label}")
    try:
        val = float(text)
    except ValueError as exc:
        raise StatePlotError(f"Invalid float for {label}: {raw!r}") from exc
    if not math.isfinite(val):
        raise StatePlotError(f"Non-finite float for {label}: {raw!r}")
    return 0.0 if val == 0.0 else val


def _check_regular_file(path: Path, label: str) -> None:
    if path.is_symlink():
        raise StatePlotError(f"Symlink rejected for required file: {label}")
    if not path.exists():
        raise FileNotFoundError(f"Missing required file: {label}")
    if not path.is_file():
        raise StatePlotError(f"Required path is not a regular file: {label}")


def _ensure_out_absent(out_path: Path) -> None:
    if out_path.is_symlink() or out_path.exists():
        raise FileExistsError("Output path already exists; pass a brand-new directory")


def _read_csv_records(path: Path, label: str, required_cols: Sequence[str]) -> Tuple[List[str], List[Dict[str, str]]]:
    _check_regular_file(path, label)
    try:
        text = path.read_bytes().decode("utf-8")
        rows = list(csv.reader(io.StringIO(text, newline="")))
    except (OSError, UnicodeDecodeError, csv.Error) as exc:
        raise StatePlotError(f"Failed to read {label}: {type(exc).__name__}") from exc
    if not rows:
        raise StatePlotError(f"Empty CSV file: {label}")
    header = rows[0]
    if len(header) != len(set(header)):
        raise StatePlotError(f"Duplicate column name(s) in {label}")
    missing = [col for col in required_cols if col not in header]
    if missing:
        raise StatePlotError(f"Missing required column(s) in {label}: {', '.join(missing)}")
    width, records = len(header), []
    for line_no, raw_row in enumerate(rows[1:], start=2):
        if len(raw_row) != width:
            raise StatePlotError(f"Malformed row width in {label} line {line_no}: expected {width}, got {len(raw_row)}")
        records.append(dict(zip(header, raw_row)))
    return header, records


def _load_points(path: Path) -> Dict[str, Dict[str, Dict[str, float]]]:
    label = "points.csv"
    header, rows = _read_csv_records(path, label, POINTS_REQUIRED_COLUMNS)
    seen, band_set, source_set = set(), set(BAND_ORDER), set(SOURCES)
    data: Dict[str, Dict[str, Dict[str, float]]] = {src: {} for src in SOURCES}
    for row in rows:
        source, band = row["source"].strip(), row["band"].strip()
        if source not in source_set:
            raise StatePlotError(f"Unexpected source {source!r} in {label}")
        key = (source, band)
        if key in seen:
            raise StatePlotError(f"Duplicate row key {key} in {label}")
        seen.add(key)
        if band not in band_set:
            continue
        ls, le = _parse_int(row["lead_start"], f"{label}[{key}].lead_start"), _parse_int(row["lead_end"], f"{label}[{key}].lead_end")
        if (ls, le) != BAND_BOUNDS[band]:
            raise StatePlotError(f"Lead bounds mismatch for {key} in {label}: expected {BAND_BOUNDS[band]}, got {(ls, le)}")
        if _parse_int(row["n_common_cells"], f"{label}[{key}].n_common_cells") < 1:
            raise StatePlotError(f"n_common_cells must be >= 1 for {key} in {label}")
        if source == "GODAS":
            fields: Tuple[str, ...] = ("warm_truth", "cold_truth", "warm_b", "cold_b", "cmw_truth", "cmw_b")
        else:
            fields = ("warm_truth", "cold_truth", "cmw_truth")
            blank_cols = ("warm_b", "cold_b", "cmw_b") + (("cmw_b_minus_truth",) if "cmw_b_minus_truth" in header else ())
            for col in blank_cols:
                if row[col].strip() != "":
                    raise StatePlotError(f"Expected empty {col} for SODA row {key} in {label}")
        data[source][band] = {col: _parse_float(row[col], f"{label}[{key}].{col}") for col in fields}
    for source in SOURCES:
        missing_bands = [band for band in BAND_ORDER if band not in data[source]]
        if missing_bands:
            raise StatePlotError(f"Missing required band(s) for {source} in {label}: {', '.join(missing_bands)}")
    return data


def _load_stability(path: Path) -> Dict[str, Dict[str, Tuple[float, float, float]]]:
    label = "stability.csv"
    header, rows = _read_csv_records(path, label, STABILITY_REQUIRED_COLUMNS)
    seen, band_set, metric_set = set(), set(BAND_ORDER), set(CONTRAST_METRICS)
    out: Dict[str, Dict[str, Tuple[float, float, float]]] = {band: {} for band in BAND_ORDER}
    for row in rows:
        band, metric = row["band"].strip(), row["metric"].strip()
        key = (band, metric)
        if key in seen:
            raise StatePlotError(f"Duplicate row key {key} in {label}")
        seen.add(key)
        if band not in band_set or metric not in metric_set:
            continue
        if "boot_n_valid" in header and _parse_int(row["boot_n_valid"], f"{label}[{key}].boot_n_valid") < 1:
            raise StatePlotError(f"boot_n_valid must be >= 1 for {key} in {label}")
        point = _parse_float(row["point"], f"{label}[{key}].point")
        lo, hi = _parse_float(row["boot_p025"], f"{label}[{key}].boot_p025"), _parse_float(row["boot_p975"], f"{label}[{key}].boot_p975")
        if lo > hi:
            raise StatePlotError(f"Inverted bootstrap interval for {key} in {label}: [{lo}, {hi}]")
        out[band][metric] = (point, lo, hi)
    for band in BAND_ORDER:
        for metric in CONTRAST_METRICS:
            if metric not in out[band]:
                raise StatePlotError(f"Missing required row ({band!r}, {metric!r}) in {label}")
    return out


def load_state_plot_inputs(root: Union[Path, str]) -> Dict[str, Any]:
    """Load, validate, and structure only the 4 mutually exclusive lead bins."""
    run_root = Path(root)
    if not run_root.exists():
        raise FileNotFoundError("Input root directory does not exist")
    if not run_root.is_dir():
        raise StatePlotError("Input root path is not a directory")
    points, stability = _load_points(run_root / "points.csv"), _load_stability(run_root / "stability.csv")
    for band in BAND_ORDER:
        for metric in CONTRAST_METRICS:
            if abs(points["GODAS"][band][metric] - stability[band][metric][0]) > _CONSISTENCY_TOL:
                raise StatePlotError(f"Mismatch between points.csv and stability.csv for ({band!r}, {metric!r})")
    return {
        "bands": BAND_ORDER, "band_labels": BAND_LABELS,
        "left": {k: [points["GODAS"][b][k] for b in BAND_ORDER] for k in ("warm_truth", "cold_truth", "warm_b", "cold_b")},
        "right": {
            "godas_obs": {name: [stability[b]["cmw_truth"][idx] for b in BAND_ORDER] for idx, name in enumerate(("point", "lo", "hi"))},
            "godas_b": {name: [stability[b]["cmw_b"][idx] for b in BAND_ORDER] for idx, name in enumerate(("point", "lo", "hi"))},
            "soda_obs": {"point": [points["SODA"][b]["cmw_truth"] for b in BAND_ORDER], "lo": None, "hi": None},
        },
    }


def _padded_ylim(values: Sequence[float]) -> Tuple[float, float]:
    lo, hi = min(values), max(values)
    pad = max(0.12 * abs(hi), 0.08) if (hi - lo) < 1e-9 else 0.10 * (hi - lo)
    return (lo - pad, hi + pad)


def _setup_bin_axes(ax: Any, title: str, ylabel: str) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", color="#E5E5E5", linestyle="-", linewidth=0.7, zorder=0)
    ax.set_axisbelow(True)
    for sep in (0.5, 1.5, 2.5):
        ax.axvline(sep, color="#EFEFEF", linewidth=0.9, zorder=0.5)
    ax.axhline(0.0, color="#666666", linestyle="--", linewidth=0.95, zorder=1.0)
    ax.set_xlim(-0.52, len(BAND_ORDER) - 0.48)
    ax.set_xticks(list(range(len(BAND_ORDER))))
    ax.set_xticklabels(list(BAND_LABELS))
    ax.set_xlabel("Lead-time bin (months)", labelpad=4)
    ax.set_ylabel(ylabel)
    ax.set_title(title, pad=7)


def build_state_figure(data: Mapping[str, Any]) -> Any:
    """Construct the 1x2 Matplotlib Figure using lazy imports (Agg-safe)."""
    import matplotlib
    if "matplotlib.pyplot" not in sys.modules:
        matplotlib.use("Agg")
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.lines import Line2D

    fig = Figure(figsize=(FIG_WIDTH_IN, FIG_HEIGHT_IN), dpi=PNG_DPI, facecolor="white")
    FigureCanvasAgg(fig)
    xs_base = [float(idx) for idx in range(len(BAND_ORDER))]
    with matplotlib.rc_context(_RC_PARAMS):
        fig.suptitle(FIGURE_TITLE, y=0.957, fontsize=12.6, fontweight="bold", color="#111111")
        fig.text(0.5, 0.896, FIGURE_SUBTITLE, ha="center", va="top", fontsize=8.6, color="#444444")
        fig.text(0.5, 0.018, FIGURE_FOOTNOTE, ha="center", va="bottom", fontsize=7.2, color="#444444", linespacing=1.32)
        ax_left = fig.add_axes([0.075, 0.232, 0.400, 0.440])
        ax_right = fig.add_axes([0.565, 0.232, 0.400, 0.440])
        _setup_bin_axes(ax_left, "(a) GODAS warm and cold initial states", "High-H minus low-H diff. (°C)")
        _setup_bin_axes(ax_right, "(b) Cold minus warm contrast", "Cold minus warm contrast (°C)")

        left_vals, left_handles = [0.0], []
        for idx, (key, label, color, marker, ls, hollow) in enumerate(_LEFT_SERIES):
            ys, mfc, z = [float(v) for v in data["left"][key]], ("#FFFFFF" if hollow else color), 4.2 - 0.1 * idx
            ms, mew = (7.0, 1.6) if hollow else (5.8, 1.2)
            ax_left.plot(xs_base, ys, color=color, linestyle=ls, linewidth=1.85, marker=marker, markersize=ms,
                         markerfacecolor=mfc, markeredgecolor=color, markeredgewidth=mew, zorder=z, label=label)
            left_vals.extend(ys)
            left_handles.append(Line2D([0], [0], color=color, linestyle=ls, linewidth=1.85, marker=marker, markersize=ms - 0.5,
                                       markerfacecolor=mfc, markeredgecolor=color, markeredgewidth=mew - 0.1, label=label))
        ax_left.set_ylim(_padded_ylim(left_vals))

        right_vals, right_handles, cap = [0.0], [], 0.045
        for idx, (key, label, color, marker, offset, hollow, has_interval) in enumerate(_RIGHT_SERIES):
            entry, xs = data["right"][key], [x + offset for x in xs_base]
            pts, mfc, z = [float(v) for v in entry["point"]], ("#FFFFFF" if hollow else color), 4.5 - 0.1 * idx
            if has_interval:
                los, his = [float(v) for v in entry["lo"]], [float(v) for v in entry["hi"]]
                lw_ci = 1.9 if key == "godas_obs" else 1.7
                ax_right.vlines(xs, los, his, colors=color, linewidth=lw_ci, zorder=z - 0.15)
                ax_right.hlines(los, [x - cap for x in xs], [x + cap for x in xs], colors=color, linewidth=lw_ci, zorder=z - 0.15)
                ax_right.hlines(his, [x - cap for x in xs], [x + cap for x in xs], colors=color, linewidth=lw_ci, zorder=z - 0.15)
                right_vals.extend(los + his)
            ax_right.plot(xs, pts, color=color, linestyle="none", marker=marker, markersize=6.4, markerfacecolor=mfc,
                          markeredgecolor=color, markeredgewidth=1.45, zorder=z, label=label)
            right_vals.extend(pts)
            right_handles.append(Line2D([0], [0], color=color, linestyle="-" if has_interval else "none",
                                        linewidth=1.7 if has_interval else 0.0, marker=marker, markersize=5.8,
                                        markerfacecolor=mfc, markeredgecolor=color, markeredgewidth=1.35, label=label))
        ax_right.set_ylim(_padded_ylim(right_vals))

        fig.legend(handles=left_handles, loc="center", bbox_to_anchor=(0.275, 0.795), ncol=2, frameon=False, handlelength=2.6, columnspacing=1.5, fontsize=8.0)
        fig.legend(handles=right_handles, loc="center", bbox_to_anchor=(0.765, 0.795), ncol=2, frameon=False, handlelength=2.3, columnspacing=1.4, fontsize=7.9)
    return fig


def _render_figure_bytes(fig: Any) -> Tuple[bytes, bytes]:
    import matplotlib

    png_buf, svg_buf = io.BytesIO(), io.BytesIO()
    with matplotlib.rc_context(_RC_PARAMS):
        fig.savefig(png_buf, format="png", dpi=PNG_DPI, facecolor="white")
        fig.savefig(svg_buf, format="svg", facecolor="white")
    png_bytes, svg_bytes = png_buf.getvalue(), svg_buf.getvalue()
    if not png_bytes.startswith(_PNG_SIG):
        raise StatePlotError("Generated states.png is not a valid PNG")
    if b"<svg" not in svg_bytes:
        raise StatePlotError("Generated states.svg is not a valid SVG")
    return png_bytes, svg_bytes


def _atomic_write_bytes(dest: Path, payload: bytes) -> None:
    tmp_path: Optional[Path] = None
    try:
        with tempfile.NamedTemporaryFile(mode="wb", dir=str(dest.parent), prefix=f".{dest.name}.", suffix=".tmp", delete=False) as handle:
            tmp_path = Path(handle.name)
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(str(tmp_path), str(dest))
        tmp_path = None
    finally:
        if tmp_path is not None:
            try:
                tmp_path.unlink()
            except OSError:
                pass


def generate_state_plots(root: Union[Path, str], out: Union[Path, str]) -> List[Path]:
    """Validate inputs, render states.png and states.svg, and write to a new dir."""
    out_path = Path(out)
    _ensure_out_absent(out_path)
    png_bytes, svg_bytes = _render_figure_bytes(build_state_figure(load_state_plot_inputs(root)))
    _ensure_out_absent(out_path)
    out_path.mkdir(parents=True, exist_ok=False)
    written: List[Path] = []
    for name, payload in zip(OUTPUT_FILES, (png_bytes, svg_bytes)):
        dest = out_path / name
        _atomic_write_bytes(dest, payload)
        written.append(dest)
    return written


def _safe_error_message(exc: BaseException) -> str:
    if isinstance(exc, OSError) and (exc.errno is not None or exc.filename is not None):
        return f"I/O error ({type(exc).__name__})"
    return str(exc)


def main(argv: Optional[Sequence[str]] = None) -> int:
    """CLI entrypoint for `python -B -m scripts.plot_ocean_states`."""
    parser = argparse.ArgumentParser(prog="python -B -m scripts.plot_ocean_states", description="Render supplementary warm/cold state-pair heat-memory figure.")
    parser.add_argument("--root", type=Path, required=True, help="Input directory containing points.csv and stability.csv.")
    parser.add_argument("--out", type=Path, required=True, help="Brand-new output directory for states.png and states.svg.")
    args = parser.parse_args(argv)
    try:
        generate_state_plots(args.root, args.out)
    except (StatePlotError, ValueError, FileExistsError, FileNotFoundError, OSError) as exc:
        print(f"plot_ocean_states error: {_safe_error_message(exc)}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
