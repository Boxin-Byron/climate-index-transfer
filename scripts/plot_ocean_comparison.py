"""Generate a publication-grade architecture comparison diagram for ocean ENSO forecasting.

Compares:
  - Row A: Previous model (Shared FNO -> 4x4 avg pool -> 3x32 monthly tokens
           -> Temporal Transformer -> Last token -> 1 scalar)
  - Row B: Proposed model (Parallel Local CNN & Global FNO -> Same-grid fuse
           + pre-fold raw+DeltaX bypass -> 2x2 fold (space-to-depth / pixel unshuffle)
           -> 3x12x36 checkerboards -> Axial Transformer -> 22 lead queries -> 22 scalars)

CLI usage:
    python -B scripts/plot_ocean_comparison.py --out <new_directory>
"""

from __future__ import annotations

import argparse
import math
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

# Canvas geometry (1 data unit == 1 inch == 72 pt)
# 15.6 x 9.75 in at 240 dpi -> exact 3744 x 2340 px (width >= 3200, aspect = 1.60 in [1.50, 1.64])
FIG_WIDTH_IN: float = 15.6
FIG_HEIGHT_IN: float = 9.75
DEFAULT_DPI: int = 240

OUTPUT_PNG_NAME: str = "ocean_comparison.png"
OUTPUT_SVG_NAME: str = "ocean_comparison.svg"

# Unified functional color palette (Navy / Teal / Orange / Neutral Slate; no red/green)
PALETTE: Dict[str, str] = {
    "bg": "#FFFFFF",
    # Navy: shared input, structural flow, transformers, outputs
    "navy_stroke": "#1B365D",
    "navy_fill": "#EDF2F8",
    "navy_mid": "#B8CBE3",
    "navy_soft": "#DCE6F2",
    # Teal: spectral FNO pathway & spatial token grids
    "teal_stroke": "#0F766E",
    "teal_fill": "#E6F4F1",
    "teal_mid": "#7EC4BC",
    "teal_light": "#CBEAE5",
    # Orange: local CNN & multi-lead cross-attention query pathway
    "orange_stroke": "#C25E00",
    "orange_fill": "#FDF1E6",
    "orange_mid": "#E7A86B",
    "orange_light": "#F8DEC5",
    # Neutral slate: typography, thin dark arrows, bypass, subtle divider
    "ink_primary": "#102A43",
    "ink_secondary": "#486581",
    "ink_muted": "#52606D",
    "arrow": "#2B3440",
    "bypass": "#486581",
    "divider": "#D9E2EC",
    "bar_muted": "#CBD5E1",
}

# Vertical layout constants (inches)
Y_ROW_A_TITLE: float = 8.85
Y_ROW_A: float = 7.20
Y_DIVIDER: float = 5.50
Y_INPUT_CENTER: float = 5.10
Y_ROW_B_TITLE: float = 4.92
Y_ROW_B: float = 3.00
Y_BYPASS: float = 1.28
Y_FOOTNOTE: float = 0.40

ROW_A_TITLE: str = "A   Previous model"
ROW_B_TITLE: str = "B   Proposed model"
FOOTNOTE_TEXT: str = "Example: 3 observed months. Proposed design has not been trained."

_WORD_TOKEN_RE = re.compile(r"[A-Za-z0-9\u0394]")


def count_words(texts: Sequence[str]) -> int:
    """Count whitespace-separated non-symbol tokens across visible figure strings."""
    total = 0
    for text in texts:
        for token in text.split():
            if _WORD_TOKEN_RE.search(token):
                total += 1
    return total


def _validate_output_dir(out_dir: Path) -> Tuple[Path, Path]:
    """Validate that out_dir is safe to write without overwriting existing data."""
    if out_dir.exists():
        if not out_dir.is_dir():
            raise FileExistsError(
                f"Output path exists and is not a directory: {out_dir}"
            )
        if any(out_dir.iterdir()):
            raise FileExistsError(
                f"Output directory already exists and is non-empty: {out_dir}"
            )

    png_path = out_dir / OUTPUT_PNG_NAME
    svg_path = out_dir / OUTPUT_SVG_NAME
    if png_path.exists() or svg_path.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing output files in: {out_dir}"
        )
    return png_path, svg_path


def _add_text(
    ax: Any,
    texts_meta: List[Dict[str, Any]],
    x: float,
    y: float,
    text: str,
    role: str,
    node_id: Optional[str],
    fontsize: float,
    color: str,
    weight: str = "normal",
    ha: str = "center",
    va: str = "center",
    zorder: float = 6.0,
) -> Any:
    """Draw a sans-serif text artist and record its metadata."""
    artist = ax.text(
        x,
        y,
        text,
        fontsize=fontsize,
        color=color,
        fontweight=weight,
        fontfamily="sans-serif",
        ha=ha,
        va=va,
        zorder=zorder,
    )
    texts_meta.append(
        {
            "text": text,
            "role": role,
            "node_id": node_id,
            "artist": artist,
        }
    )
    return artist


def _add_box(
    ax: Any,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    facecolor: str,
    edgecolor: str,
    linewidth: float = 1.6,
    rounding: float = 0.11,
    zorder: float = 2.0,
) -> Tuple[float, float, float, float]:
    """Draw a rounded rectangle with exact visual bounds [x0, x1] x [y0, y1]."""
    from matplotlib.patches import FancyBboxPatch

    patch = FancyBboxPatch(
        (x0, y0),
        x1 - x0,
        y1 - y0,
        boxstyle=f"round,pad=0.0,rounding_size={rounding}",
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=linewidth,
        zorder=zorder,
    )
    ax.add_patch(patch)
    return (x0, y0, x1, y1)


def _add_arrow(
    ax: Any,
    arrows_meta: List[List[Tuple[float, float]]],
    p0: Tuple[float, float],
    p1: Tuple[float, float],
    color: str = PALETTE["arrow"],
    linewidth: float = 1.45,
    mutation_scale: float = 11.0,
    zorder: float = 3.0,
) -> None:
    """Draw a single straight vector arrow and record its polyline segment."""
    from matplotlib.patches import FancyArrowPatch

    patch = FancyArrowPatch(
        p0,
        p1,
        arrowstyle="-|>",
        mutation_scale=mutation_scale,
        linewidth=linewidth,
        color=color,
        shrinkA=0.0,
        shrinkB=0.0,
        capstyle="round",
        joinstyle="round",
        zorder=zorder,
    )
    ax.add_patch(patch)
    arrows_meta.append([p0, p1])


def _add_polyline(
    ax: Any,
    arrows_meta: List[List[Tuple[float, float]]],
    points: Sequence[Tuple[float, float]],
    color: str = PALETTE["arrow"],
    linewidth: float = 1.45,
    linestyle: str = "-",
    zorder: float = 3.0,
) -> None:
    """Draw a non-arrow polyline (trunk, fork bend, or divider) and record it."""
    xs = [pt[0] for pt in points]
    ys = [pt[1] for pt in points]
    ax.plot(
        xs,
        ys,
        color=color,
        linewidth=linewidth,
        linestyle=linestyle,
        solid_capstyle="round",
        solid_joinstyle="round",
        zorder=zorder,
    )
    arrows_meta.append(list(points))


def _draw_shared_input(
    ax: Any,
    nodes_meta: List[Dict[str, Any]],
    texts_meta: List[Dict[str, Any]],
) -> Tuple[float, float]:
    """Draw 3 stacked offset 2D gridded field planes representing 3 monthly SSTa + T300a inputs."""
    from matplotlib.patches import Rectangle

    plane_w = 1.04
    plane_h = 0.74
    # Back-to-front offsets: plane 0 (back/top-right), plane 1 (mid), plane 2 (front/bottom-left)
    origins = [
        (0.62, 5.02),
        (0.46, 4.82),
        (0.30, 4.62),
    ]
    n_rows = 4
    n_cols = 8
    cell_w = plane_w / n_cols
    cell_h = plane_h / n_rows

    # Subtle stylized anomaly-band colors (strictly Navy / Teal / Orange palette)
    tile_palette = [
        PALETTE["navy_soft"],
        PALETTE["teal_light"],
        PALETTE["navy_fill"],
        PALETTE["orange_light"],
    ]

    for idx, (ox, oy) in enumerate(origins):
        z_base = 2.0 + idx * 0.4
        # Base frame
        ax.add_patch(
            Rectangle(
                (ox, oy),
                plane_w,
                plane_h,
                facecolor=PALETTE["bg"],
                edgecolor=PALETTE["navy_stroke"],
                linewidth=1.35 if idx == 2 else 1.10,
                zorder=z_base,
            )
        )
        # Gridded cells inside each ocean field plane
        for r in range(n_rows):
            for c in range(n_cols):
                # Mild equatorial band pattern so it reads as an ocean field map
                if r in (1, 2) and (c + idx) % 4 in (1, 2):
                    fill = tile_palette[3] if (idx == 2 and c in (4, 5)) else tile_palette[1]
                elif (r + c + idx) % 3 == 0:
                    fill = tile_palette[0]
                else:
                    fill = tile_palette[2]
                ax.add_patch(
                    Rectangle(
                        (ox + c * cell_w, oy + r * cell_h),
                        cell_w,
                        cell_h,
                        facecolor=fill,
                        edgecolor=PALETTE["navy_mid"],
                        linewidth=0.45,
                        zorder=z_base + 0.1,
                    )
                )
        # Crisp outer border on top of cells
        ax.add_patch(
            Rectangle(
                (ox, oy),
                plane_w,
                plane_h,
                facecolor="none",
                edgecolor=PALETTE["navy_stroke"],
                linewidth=1.35 if idx == 2 else 1.10,
                zorder=z_base + 0.2,
            )
        )

    center_x = 0.98
    _add_text(
        ax,
        texts_meta,
        center_x,
        4.44,
        "3 months",
        role="node_main",
        node_id="shared_input",
        fontsize=11.0,
        color=PALETTE["ink_primary"],
        weight="bold",
        ha="center",
        va="top",
    )
    _add_text(
        ax,
        texts_meta,
        center_x,
        4.08,
        "SSTa + T300a",
        role="node_sub",
        node_id="shared_input",
        fontsize=9.2,
        color=PALETTE["ink_secondary"],
        weight="normal",
        ha="center",
        va="top",
    )

    bbox = (0.30, 3.88, 1.66, 5.76)
    nodes_meta.append(
        {
            "id": "shared_input",
            "row": "shared",
            "bbox": bbox,
            "center": (center_x, Y_INPUT_CENTER),
            "main_label": "3 months",
            "sub_label": "SSTa + T300a",
            "boxed": False,
        }
    )
    return (1.66, Y_INPUT_CENTER)


def _draw_two_line_node(
    ax: Any,
    nodes_meta: List[Dict[str, Any]],
    texts_meta: List[Dict[str, Any]],
    node_id: str,
    row: str,
    bbox: Tuple[float, float, float, float],
    main_label: str,
    sub_label: Optional[str],
    facecolor: str,
    edgecolor: str,
    main_size: float = 10.5,
    sub_size: float = 8.9,
    dy: float = 0.21,
) -> None:
    """Draw a standard rounded-box node with 1 main label and optional 1 sub-label."""
    x0, y0, x1, y1 = bbox
    cx = 0.5 * (x0 + x1)
    cy = 0.5 * (y0 + y1)
    _add_box(ax, x0, y0, x1, y1, facecolor=facecolor, edgecolor=edgecolor)

    if sub_label is not None:
        _add_text(
            ax,
            texts_meta,
            cx,
            cy + dy,
            main_label,
            role="node_main",
            node_id=node_id,
            fontsize=main_size,
            color=PALETTE["ink_primary"],
            weight="bold",
        )
        _add_text(
            ax,
            texts_meta,
            cx,
            cy - dy,
            sub_label,
            role="node_sub",
            node_id=node_id,
            fontsize=sub_size,
            color=PALETTE["ink_secondary"],
            weight="normal",
        )
    else:
        _add_text(
            ax,
            texts_meta,
            cx,
            cy,
            main_label,
            role="node_main",
            node_id=node_id,
            fontsize=main_size,
            color=PALETTE["ink_primary"],
            weight="bold",
        )

    nodes_meta.append(
        {
            "id": node_id,
            "row": row,
            "bbox": bbox,
            "center": (cx, cy),
            "main_label": main_label,
            "sub_label": sub_label,
            "boxed": True,
        }
    )


def _draw_row_a_monthly_tokens(
    ax: Any,
    nodes_meta: List[Dict[str, Any]],
    texts_meta: List[Dict[str, Any]],
) -> List[Tuple[float, float, float, float]]:
    """Draw 3 distinct vertical monthly token pills in Row A (x in [7.84, 9.04])."""
    bar_w = 0.24
    bar_h = 1.04
    y0 = Y_ROW_A - 0.5 * bar_h
    y1 = Y_ROW_A + 0.5 * bar_h
    x_starts = [7.84, 8.32, 8.80]
    fills = [PALETTE["teal_light"], PALETTE["teal_light"], PALETTE["teal_mid"]]

    patch_bboxes: List[Tuple[float, float, float, float]] = []
    for x0, fill in zip(x_starts, fills):
        b = _add_box(
            ax,
            x0,
            y0,
            x0 + bar_w,
            y1,
            facecolor=fill,
            edgecolor=PALETTE["teal_stroke"],
            linewidth=1.45,
            rounding=0.07,
            zorder=2.5,
        )
        patch_bboxes.append(b)
        # Subtle internal horizontal ticks suggesting a 32-dim vector per month
        for frac in (0.25, 0.50, 0.75):
            ty = y0 + frac * bar_h
            ax.plot(
                [x0 + 0.04, x0 + bar_w - 0.04],
                [ty, ty],
                color=PALETTE["teal_stroke"],
                linewidth=0.65,
                alpha=0.45,
                zorder=2.8,
            )

    cx = 8.44
    _add_text(
        ax,
        texts_meta,
        cx,
        y1 + 0.18,
        "3 tokens × 32",
        role="node_main",
        node_id="row_a_tokens",
        fontsize=10.5,
        color=PALETTE["ink_primary"],
        weight="bold",
        ha="center",
        va="bottom",
    )
    _add_text(
        ax,
        texts_meta,
        cx,
        y0 - 0.18,
        "1 per month",
        role="node_sub",
        node_id="row_a_tokens",
        fontsize=8.9,
        color=PALETTE["ink_secondary"],
        weight="normal",
        ha="center",
        va="top",
    )

    nodes_meta.append(
        {
            "id": "row_a_tokens",
            "row": "A",
            "bbox": (7.84, y0, 9.04, y1),
            "center": (cx, Y_ROW_A),
            "main_label": "3 tokens × 32",
            "sub_label": "1 per month",
            "boxed": False,
        }
    )
    return patch_bboxes


def _draw_row_a_transformer(
    ax: Any,
    nodes_meta: List[Dict[str, Any]],
    texts_meta: List[Dict[str, Any]],
    bbox: Tuple[float, float, float, float],
) -> None:
    """Draw Row A Temporal Transformer with subtle all-to-all 3-month attention arcs."""
    from matplotlib.patches import Circle

    x0, y0, x1, y1 = bbox
    cx = 0.5 * (x0 + x1)
    cy = 0.5 * (y0 + y1)
    _add_box(
        ax,
        x0,
        y0,
        x1,
        y1,
        facecolor=PALETTE["navy_fill"],
        edgecolor=PALETTE["navy_stroke"],
    )

    _add_text(
        ax,
        texts_meta,
        cx,
        cy + 0.28,
        "Temporal Transformer",
        role="node_main",
        node_id="row_a_transformer",
        fontsize=10.5,
        color=PALETTE["ink_primary"],
        weight="bold",
    )

    # All-to-all attention motif across 3 monthly nodes in lower half of box
    dot_xs = [cx - 0.52, cx, cx + 0.52]
    dot_y = cy - 0.34
    pairs = [
        (0, 1, 0.18),
        (1, 2, 0.18),
        (0, 2, 0.32),
    ]
    n_pts = 24
    for i, j, height in pairs:
        xa, xb = dot_xs[i], dot_xs[j]
        arc_xs = [xa + (xb - xa) * k / n_pts for k in range(n_pts + 1)]
        arc_ys = [
            dot_y + height * math.sin(math.pi * k / n_pts)
            for k in range(n_pts + 1)
        ]
        ax.plot(
            arc_xs,
            arc_ys,
            color=PALETTE["navy_stroke"],
            linewidth=1.05,
            alpha=0.55 if (i, j) != (0, 2) else 0.72,
            zorder=2.6,
        )

    for idx, dx in enumerate(dot_xs):
        is_last = idx == 2
        ax.add_patch(
            Circle(
                (dx, dot_y),
                radius=0.068,
                facecolor=PALETTE["navy_stroke"] if is_last else PALETTE["navy_mid"],
                edgecolor=PALETTE["navy_stroke"],
                linewidth=1.15,
                zorder=3.0,
            )
        )

    nodes_meta.append(
        {
            "id": "row_a_transformer",
            "row": "A",
            "bbox": bbox,
            "center": (cx, cy),
            "main_label": "Temporal Transformer",
            "sub_label": None,
            "boxed": True,
        }
    )


def _draw_row_a_readout(
    ax: Any,
    nodes_meta: List[Dict[str, Any]],
    texts_meta: List[Dict[str, Any]],
    bbox: Tuple[float, float, float, float],
) -> None:
    """Draw Row A Last token readout box highlighting selection of the 3rd monthly token."""
    x0, y0, x1, y1 = bbox
    cx = 0.5 * (x0 + x1)
    cy = 0.5 * (y0 + y1)
    _add_box(
        ax,
        x0,
        y0,
        x1,
        y1,
        facecolor=PALETTE["navy_fill"],
        edgecolor=PALETTE["navy_stroke"],
    )

    _add_text(
        ax,
        texts_meta,
        cx,
        cy + 0.28,
        "Last token",
        role="node_main",
        node_id="row_a_readout",
        fontsize=10.5,
        color=PALETTE["ink_primary"],
        weight="bold",
    )

    # Mini 3-token glyph showing 3rd (last) token selected
    mini_w = 0.14
    mini_h = 0.34
    mini_y0 = cy - 0.44
    mini_xs = [cx - 0.35, cx - 0.07, cx + 0.21]
    for idx, mx in enumerate(mini_xs):
        selected = idx == 2
        _add_box(
            ax,
            mx,
            mini_y0,
            mx + mini_w,
            mini_y0 + mini_h,
            facecolor=PALETTE["navy_stroke"] if selected else PALETTE["bar_muted"],
            edgecolor=PALETTE["navy_stroke"] if selected else PALETTE["ink_muted"],
            linewidth=1.15 if selected else 0.75,
            rounding=0.03,
            zorder=2.8,
        )

    nodes_meta.append(
        {
            "id": "row_a_readout",
            "row": "A",
            "bbox": bbox,
            "center": (cx, cy),
            "main_label": "Last token",
            "sub_label": None,
            "boxed": True,
        }
    )


def _draw_output_node(
    ax: Any,
    nodes_meta: List[Dict[str, Any]],
    texts_meta: List[Dict[str, Any]],
    node_id: str,
    row: str,
    bbox: Tuple[float, float, float, float],
    main_label: str,
    sub_label: str,
    n_bars: int,
    facecolor: str,
    edgecolor: str,
    bar_color: str,
) -> None:
    """Draw Row A (1-bar) or Row B (22-bar) scalar output box."""
    from matplotlib.patches import Rectangle

    x0, y0, x1, y1 = bbox
    cx = 0.5 * (x0 + x1)
    cy = 0.5 * (y0 + y1)
    _add_box(ax, x0, y0, x1, y1, facecolor=facecolor, edgecolor=edgecolor)

    _add_text(
        ax,
        texts_meta,
        cx,
        cy + 0.38,
        main_label,
        role="node_main",
        node_id=node_id,
        fontsize=10.5,
        color=PALETTE["ink_primary"],
        weight="bold",
    )

    strip_y0 = cy - 0.10
    strip_h = 0.22
    if n_bars == 1:
        bw = 0.20
        _add_box(
            ax,
            cx - 0.5 * bw,
            strip_y0,
            cx + 0.5 * bw,
            strip_y0 + strip_h,
            facecolor=bar_color,
            edgecolor=edgecolor,
            linewidth=1.0,
            rounding=0.04,
            zorder=2.8,
        )
    else:
        strip_w = 1.18
        sx0 = cx - 0.5 * strip_w
        pitch = strip_w / n_bars
        bw = pitch * 0.68
        for k in range(n_bars):
            bx = sx0 + k * pitch + 0.5 * (pitch - bw)
            ax.add_patch(
                Rectangle(
                    (bx, strip_y0),
                    bw,
                    strip_h,
                    facecolor=bar_color,
                    edgecolor="none",
                    zorder=2.8,
                )
            )

    _add_text(
        ax,
        texts_meta,
        cx,
        cy - 0.38,
        sub_label,
        role="node_sub",
        node_id=node_id,
        fontsize=8.8,
        color=PALETTE["ink_secondary"],
        weight="normal",
    )

    nodes_meta.append(
        {
            "id": node_id,
            "row": row,
            "bbox": bbox,
            "center": (cx, cy),
            "main_label": main_label,
            "sub_label": sub_label,
            "boxed": True,
        }
    )


def _draw_concat_junction(
    ax: Any,
    nodes_meta: List[Dict[str, Any]],
    texts_meta: List[Dict[str, Any]],
    cx: float,
    cy: float,
    radius: float = 0.15,
) -> Tuple[float, float, float, float]:
    """Draw a compact pre-fold channel-concatenation ('‖') junction (16 + 4 -> 20 ch)."""
    from matplotlib.patches import Circle

    ax.add_patch(
        Circle(
            (cx, cy),
            radius=radius,
            facecolor=PALETTE["bg"],
            edgecolor=PALETTE["navy_stroke"],
            linewidth=1.55,
            zorder=3.2,
        )
    )
    dx = 0.038
    half_len = 0.072
    ax.plot(
        [cx - dx, cx - dx],
        [cy - half_len, cy + half_len],
        color=PALETTE["navy_stroke"],
        linewidth=1.6,
        solid_capstyle="round",
        zorder=3.4,
    )
    ax.plot(
        [cx + dx, cx + dx],
        [cy - half_len, cy + half_len],
        color=PALETTE["navy_stroke"],
        linewidth=1.6,
        solid_capstyle="round",
        zorder=3.4,
    )

    _add_text(
        ax,
        texts_meta,
        cx,
        cy + radius + 0.13,
        "20 ch",
        role="junction_label",
        node_id="row_b_concat",
        fontsize=9.0,
        color=PALETTE["ink_primary"],
        weight="bold",
        ha="center",
        va="bottom",
    )

    bbox = (cx - radius, cy - radius, cx + radius, cy + radius)
    nodes_meta.append(
        {
            "id": "row_b_concat",
            "row": "B",
            "bbox": bbox,
            "center": (cx, cy),
            "main_label": None,
            "sub_label": None,
            "boxed": False,
        }
    )
    return bbox


def _draw_row_b_checkerboards(
    ax: Any,
    nodes_meta: List[Dict[str, Any]],
    texts_meta: List[Dict[str, Any]],
) -> List[Tuple[float, float, float, float]]:
    """Draw 3 separate non-overlapping checkerboard grid panels (x in [7.84, 9.04])."""
    from matplotlib.patches import Rectangle

    x0 = 7.84
    panel_w = 1.20
    panel_h = 0.36
    gap_y = 0.12
    # Stack 3 panels centered around Y_ROW_B = 3.00
    y_bottoms = [
        Y_ROW_B + 0.5 * panel_h + gap_y,  # top panel:    [3.30, 3.66]
        Y_ROW_B - 0.5 * panel_h,          # middle panel: [2.82, 3.18]
        Y_ROW_B - 1.5 * panel_h - gap_y,  # bottom panel: [2.34, 2.70]
    ]
    n_rows = 4
    n_cols = 12
    cell_w = panel_w / n_cols
    cell_h = panel_h / n_rows

    panel_bboxes: List[Tuple[float, float, float, float]] = []
    for p_idx, py0 in enumerate(y_bottoms):
        for r in range(n_rows):
            for c in range(n_cols):
                is_dark = (r + c + p_idx) % 2 == 0
                ax.add_patch(
                    Rectangle(
                        (x0 + c * cell_w, py0 + r * cell_h),
                        cell_w,
                        cell_h,
                        facecolor=PALETTE["teal_mid"] if is_dark else PALETTE["teal_fill"],
                        edgecolor=PALETTE["teal_stroke"],
                        linewidth=0.35,
                        zorder=2.4,
                    )
                )
        ax.add_patch(
            Rectangle(
                (x0, py0),
                panel_w,
                panel_h,
                facecolor="none",
                edgecolor=PALETTE["teal_stroke"],
                linewidth=1.35,
                zorder=2.7,
            )
        )
        panel_bboxes.append((x0, py0, x0 + panel_w, py0 + panel_h))

    cx = x0 + 0.5 * panel_w
    top_y = y_bottoms[0] + panel_h
    bot_y = y_bottoms[-1]

    _add_text(
        ax,
        texts_meta,
        cx,
        top_y + 0.14,
        "1,296 tokens × 80",
        role="node_main",
        node_id="row_b_checkerboards",
        fontsize=10.0,
        color=PALETTE["ink_primary"],
        weight="bold",
        ha="center",
        va="bottom",
    )
    _add_text(
        ax,
        texts_meta,
        cx,
        bot_y - 0.14,
        "3×12×36 (432/mo)",
        role="node_sub",
        node_id="row_b_checkerboards",
        fontsize=8.9,
        color=PALETTE["ink_secondary"],
        weight="normal",
        ha="center",
        va="top",
    )

    nodes_meta.append(
        {
            "id": "row_b_checkerboards",
            "row": "B",
            "bbox": (x0, bot_y, x0 + panel_w, top_y),
            "center": (cx, Y_ROW_B),
            "main_label": "1,296 tokens × 80",
            "sub_label": "3×12×36 (432/mo)",
            "boxed": False,
        }
    )
    return panel_bboxes


def build_comparison_figure(dpi: int = DEFAULT_DPI) -> Tuple[Any, Dict[str, Any]]:
    """Build the Matplotlib Figure and structured layout metadata dictionary.

    Uses an explicit Figure + FigureCanvasAgg with a full-canvas axes in inch
    coordinates (1 data unit == 1 inch == 72 pt) for deterministic rendering.
    """
    if dpi <= 0:
        raise ValueError(f"dpi must be a positive integer, got {dpi}")

    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    fig = Figure(
        figsize=(FIG_WIDTH_IN, FIG_HEIGHT_IN),
        dpi=dpi,
        facecolor=PALETTE["bg"],
    )
    FigureCanvasAgg(fig)

    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0.0, FIG_WIDTH_IN)
    ax.set_ylim(0.0, FIG_HEIGHT_IN)
    ax.set_aspect("equal")
    ax.axis("off")

    nodes_meta: List[Dict[str, Any]] = []
    arrows_meta: List[List[Tuple[float, float]]] = []
    texts_meta: List[Dict[str, Any]] = []

    # --- Shared Left Input ---
    in_right_x, in_y = _draw_shared_input(ax, nodes_meta, texts_meta)

    # Orthogonal trunk from shared input splitting cleanly to Row A and Row B
    x_trunk = 1.94
    _add_polyline(ax, arrows_meta, [(in_right_x, in_y), (x_trunk, in_y)])
    _add_polyline(ax, arrows_meta, [(x_trunk, in_y), (x_trunk, Y_ROW_A)])
    _add_arrow(ax, arrows_meta, (x_trunk, Y_ROW_A), (2.22, Y_ROW_A))

    # Trunk downward to Row B branches & pre-fold bypass
    _add_polyline(ax, arrows_meta, [(x_trunk, in_y), (x_trunk, Y_BYPASS)])
    _add_arrow(ax, arrows_meta, (x_trunk, 3.74), (2.22, 3.74))
    _add_arrow(ax, arrows_meta, (x_trunk, 2.26), (2.22, 2.26))

    # --- Subtle Horizontal Divider between Row A and Row B ---
    _add_polyline(
        ax,
        arrows_meta,
        [(2.22, Y_DIVIDER), (15.28, Y_DIVIDER)],
        color=PALETTE["divider"],
        linewidth=1.25,
        linestyle="-",
        zorder=1.5,
    )

    # --- Row A: Previous model ---
    _add_text(
        ax,
        texts_meta,
        2.22,
        Y_ROW_A_TITLE,
        ROW_A_TITLE,
        role="row_title",
        node_id=None,
        fontsize=14.5,
        color=PALETTE["navy_stroke"],
        weight="bold",
        ha="left",
        va="baseline",
    )

    half_h = 0.64
    y_a0 = Y_ROW_A - half_h
    y_a1 = Y_ROW_A + half_h

    _draw_two_line_node(
        ax,
        nodes_meta,
        texts_meta,
        node_id="row_a_fno",
        row="A",
        bbox=(2.22, y_a0, 4.12, y_a1),
        main_label="Shared FNO",
        sub_label="1×1 conv, FNO×2",
        facecolor=PALETTE["teal_fill"],
        edgecolor=PALETTE["teal_stroke"],
    )
    _add_arrow(ax, arrows_meta, (4.12, Y_ROW_A), (4.78, Y_ROW_A))

    _draw_two_line_node(
        ax,
        nodes_meta,
        texts_meta,
        node_id="row_a_pool",
        row="A",
        bbox=(4.78, y_a0, 6.68, y_a1),
        main_label="4×4 avg pool",
        sub_label="864 → 32",
        facecolor=PALETTE["navy_fill"],
        edgecolor=PALETTE["navy_stroke"],
    )
    _add_arrow(ax, arrows_meta, (6.68, Y_ROW_A), (7.84, Y_ROW_A))

    row_a_token_patches = _draw_row_a_monthly_tokens(ax, nodes_meta, texts_meta)
    _add_arrow(ax, arrows_meta, (9.04, Y_ROW_A), (9.32, Y_ROW_A))

    _draw_row_a_transformer(
        ax,
        nodes_meta,
        texts_meta,
        bbox=(9.32, y_a0, 11.60, y_a1),
    )
    _add_arrow(ax, arrows_meta, (11.60, Y_ROW_A), (11.90, Y_ROW_A))

    _draw_row_a_readout(
        ax,
        nodes_meta,
        texts_meta,
        bbox=(11.90, y_a0, 13.52, y_a1),
    )
    _add_arrow(ax, arrows_meta, (13.52, Y_ROW_A), (13.78, Y_ROW_A))

    _draw_output_node(
        ax,
        nodes_meta,
        texts_meta,
        node_id="row_a_output",
        row="A",
        bbox=(13.78, y_a0, 15.28, y_a1),
        main_label="1 scalar",
        sub_label="one lead & season",
        n_bars=1,
        facecolor=PALETTE["navy_fill"],
        edgecolor=PALETTE["navy_stroke"],
        bar_color=PALETTE["navy_stroke"],
    )

    # --- Row B: Proposed model (not yet trained) ---
    _add_text(
        ax,
        texts_meta,
        2.22,
        Y_ROW_B_TITLE,
        ROW_B_TITLE,
        role="row_title",
        node_id=None,
        fontsize=14.5,
        color=PALETTE["navy_stroke"],
        weight="bold",
        ha="left",
        va="baseline",
    )

    y_b0 = Y_ROW_B - half_h
    y_b1 = Y_ROW_B + half_h

    # Parallel same-resolution branches symmetrically straddling Y_ROW_B = 3.00
    _draw_two_line_node(
        ax,
        nodes_meta,
        texts_meta,
        node_id="row_b_cnn",
        row="B",
        bbox=(2.22, 3.27, 3.60, 4.21),
        main_label="Local CNN",
        sub_label="3×3×2, 8 ch",
        facecolor=PALETTE["orange_fill"],
        edgecolor=PALETTE["orange_stroke"],
        dy=0.17,
    )
    _draw_two_line_node(
        ax,
        nodes_meta,
        texts_meta,
        node_id="row_b_fno",
        row="B",
        bbox=(2.22, 1.79, 3.60, 2.73),
        main_label="Global FNO",
        sub_label="FNO×2, 8 ch",
        facecolor=PALETTE["teal_fill"],
        edgecolor=PALETTE["teal_stroke"],
        dy=0.17,
    )

    # Converging fork into Same-grid fuse
    x_merge = 3.78
    _add_polyline(ax, arrows_meta, [(3.60, 3.74), (x_merge, 3.74), (x_merge, Y_ROW_B)])
    _add_polyline(ax, arrows_meta, [(3.60, 2.26), (x_merge, 2.26), (x_merge, Y_ROW_B)])
    _add_arrow(ax, arrows_meta, (x_merge, Y_ROW_B), (3.98, Y_ROW_B))

    _draw_two_line_node(
        ax,
        nodes_meta,
        texts_meta,
        node_id="row_b_fuse",
        row="B",
        bbox=(3.98, y_b0, 5.56, y_b1),
        main_label="Same-grid fuse",
        sub_label="16 ch (CNN+FNO)",
        facecolor=PALETTE["navy_fill"],
        edgecolor=PALETTE["navy_stroke"],
    )

    # Pre-fold channel-concatenation junction (‖, not addition) and bypass (raw + DeltaX)
    x_concat = 5.93
    r_concat = 0.15
    _add_arrow(ax, arrows_meta, (5.56, Y_ROW_B), (x_concat - r_concat, Y_ROW_B))
    _draw_concat_junction(ax, nodes_meta, texts_meta, x_concat, Y_ROW_B, radius=r_concat)

    _add_polyline(
        ax,
        arrows_meta,
        [(x_trunk, Y_BYPASS), (x_concat, Y_BYPASS)],
        color=PALETTE["bypass"],
        linewidth=1.45,
    )
    _add_arrow(
        ax,
        arrows_meta,
        (x_concat, Y_BYPASS),
        (x_concat, Y_ROW_B - r_concat),
        color=PALETTE["bypass"],
        linewidth=1.45,
    )
    _add_text(
        ax,
        texts_meta,
        0.5 * (x_trunk + x_concat),
        Y_BYPASS - 0.14,
        "raw+ΔX (4 ch)",
        role="bypass_label",
        node_id="row_b_concat",
        fontsize=9.4,
        color=PALETTE["ink_secondary"],
        weight="bold",
        ha="center",
        va="top",
    )

    _add_arrow(ax, arrows_meta, (x_concat + r_concat, Y_ROW_B), (6.32, Y_ROW_B))

    # 2x2 fold: space-to-depth (pixel unshuffle), no projection
    _draw_two_line_node(
        ax,
        nodes_meta,
        texts_meta,
        node_id="row_b_shuffle",
        row="B",
        bbox=(6.32, y_b0, 7.58, y_b1),
        main_label="2×2 fold",
        sub_label="20 → 80 ch",
        facecolor=PALETTE["teal_fill"],
        edgecolor=PALETTE["teal_stroke"],
    )
    _add_arrow(ax, arrows_meta, (7.58, Y_ROW_B), (7.84, Y_ROW_B))

    # 3 separate checkerboard grid panels aligned directly below Row A's 3 token bars
    row_b_checkerboard_panels = _draw_row_b_checkerboards(ax, nodes_meta, texts_meta)
    _add_arrow(ax, arrows_meta, (9.04, Y_ROW_B), (9.32, Y_ROW_B))

    # Axial Transformer aligned directly below Row A's Temporal Transformer
    _draw_two_line_node(
        ax,
        nodes_meta,
        texts_meta,
        node_id="row_b_transformer",
        row="B",
        bbox=(9.32, y_b0, 11.60, y_b1),
        main_label="Axial Transformer",
        sub_label="Time → longitude → latitude",
        facecolor=PALETTE["navy_fill"],
        edgecolor=PALETTE["navy_stroke"],
    )

    # Multi-token fan-in arrows from Axial Transformer into 22 lead queries
    _add_arrow(
        ax,
        arrows_meta,
        (11.60, Y_ROW_B + 0.30),
        (11.90, Y_ROW_B + 0.12),
        linewidth=1.25,
        mutation_scale=9.5,
    )
    _add_arrow(
        ax,
        arrows_meta,
        (11.60, Y_ROW_B),
        (11.90, Y_ROW_B),
        linewidth=1.25,
        mutation_scale=9.5,
    )
    _add_arrow(
        ax,
        arrows_meta,
        (11.60, Y_ROW_B - 0.30),
        (11.90, Y_ROW_B - 0.12),
        linewidth=1.25,
        mutation_scale=9.5,
    )

    # 22 lead queries (cross-attention readout) aligned directly below Last token
    _draw_two_line_node(
        ax,
        nodes_meta,
        texts_meta,
        node_id="row_b_queries",
        row="B",
        bbox=(11.90, y_b0, 13.52, y_b1),
        main_label="22 lead queries",
        sub_label="attend to all tokens",
        facecolor=PALETTE["orange_fill"],
        edgecolor=PALETTE["orange_stroke"],
    )
    _add_arrow(ax, arrows_meta, (13.52, Y_ROW_B), (13.78, Y_ROW_B))

    # 22 scalars output aligned directly below 1 scalar
    _draw_output_node(
        ax,
        nodes_meta,
        texts_meta,
        node_id="row_b_output",
        row="B",
        bbox=(13.78, y_b0, 15.28, y_b1),
        main_label="22 scalars",
        sub_label="per origin (2–23)",
        n_bars=22,
        facecolor=PALETTE["orange_fill"],
        edgecolor=PALETTE["orange_stroke"],
        bar_color=PALETTE["orange_stroke"],
    )

    # --- Single Bottom Footnote ---
    _add_text(
        ax,
        texts_meta,
        0.5 * FIG_WIDTH_IN,
        Y_FOOTNOTE,
        FOOTNOTE_TEXT,
        role="footnote",
        node_id=None,
        fontsize=10.0,
        color=PALETTE["ink_muted"],
        weight="normal",
        ha="center",
        va="center",
    )

    word_count = count_words([entry["text"] for entry in texts_meta])
    meta: Dict[str, Any] = {
        "nodes": nodes_meta,
        "arrows": arrows_meta,
        "texts": texts_meta,
        "row_a_token_patches": row_a_token_patches,
        "row_b_checkerboard_panels": row_b_checkerboard_panels,
        "word_count": word_count,
        "figsize_in": (FIG_WIDTH_IN, FIG_HEIGHT_IN),
        "dpi": dpi,
        "row_a_y": Y_ROW_A,
        "row_b_y": Y_ROW_B,
        "divider_y": Y_DIVIDER,
        "bypass_y": Y_BYPASS,
        "footnote_y": Y_FOOTNOTE,
        "palette": dict(PALETTE),
    }
    return fig, meta


def save_comparison_figure(
    out_dir: Path,
    dpi: int = DEFAULT_DPI,
) -> Tuple[Path, Path]:
    """Render and save PNG and SVG comparison diagrams into a fresh directory.

    Raises ValueError if dpi <= 0, and FileExistsError if out_dir is an existing
    file, a non-empty directory, or if either output file already exists.
    """
    if dpi <= 0:
        raise ValueError(f"dpi must be a positive integer, got {dpi}")

    target_dir = Path(out_dir)
    png_path, svg_path = _validate_output_dir(target_dir)

    fig, _ = build_comparison_figure(dpi=dpi)
    target_dir.mkdir(parents=True, exist_ok=True)

    # Explicit final check right before writing outputs
    if png_path.exists() or svg_path.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing output files in: {target_dir}"
        )

    import matplotlib

    fig.savefig(
        str(png_path),
        dpi=dpi,
        format="png",
        facecolor=PALETTE["bg"],
    )
    with matplotlib.rc_context({"svg.fonttype": "none"}):
        fig.savefig(
            str(svg_path),
            format="svg",
            facecolor=PALETTE["bg"],
        )
    return png_path, svg_path


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Generate publication-grade ocean architecture comparison diagram "
            "(PNG + SVG) into a new empty output directory."
        )
    )
    parser.add_argument(
        "--out",
        required=True,
        type=Path,
        help="Destination directory (must not exist or must be empty).",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=DEFAULT_DPI,
        help=f"PNG output DPI (default: {DEFAULT_DPI}).",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    """CLI entry point."""
    parser = _build_arg_parser()
    args = parser.parse_args(argv)
    try:
        png_path, svg_path = save_comparison_figure(args.out, dpi=args.dpi)
    except (FileExistsError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    print(f"Saved: {png_path.name}")
    print(f"Saved: {svg_path.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
