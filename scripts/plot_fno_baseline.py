"""Render the executed per-(lead, target season) FNO + Transformer baseline diagram.

Usage:
    python -B scripts/plot_fno_baseline.py --out <new_output_dir> [--overwrite]

Outputs:
    fno_baseline.png   High-resolution (300 DPI) white-background raster figure
    fno_baseline.svg   Vector SVG figure with editable vector text (svg.fonttype=none)

Architectural details and parameter counts are grounded directly in
``models/factorial.py`` (``SeasonalForecaster("fno", "transformer", 3)``) and
``models/lead_controls.py`` (``DropFNOTransformer``). Rendering does not
require PyTorch.
"""

import argparse
from dataclasses import dataclass
from pathlib import Path
import sys
from typing import Dict, List, Optional, Sequence, Tuple, Union


FIG_WIDTH = 17.6
FIG_HEIGHT = 11.6

PNG_FILENAME = "fno_baseline.png"
SVG_FILENAME = "fno_baseline.svg"

MPL_RC_PARAMS: Dict[str, object] = {
    "svg.fonttype": "none",
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans"],
    "axes.unicode_minus": False,
}


@dataclass(frozen=True)
class ParameterBreakdown:
    """Exact real-equivalent scalar parameter counts for FNO + Transformer (months=3)."""

    lift: int = 30
    spectral_conv: int = 19200
    local_bypass: int = 110
    single_fno_block: int = 19310
    fno_blocks: int = 38620
    reduce: int = 88
    spatial_head: int = 27680
    fno_encoder: int = 66418
    pos_embedding: int = 96
    transformer_encoder: int = 8608
    transformer_temporal: int = 8704
    linear_readout: int = 33
    total: int = 75155
    dropout_added: int = 0


@dataclass(frozen=True)
class BoxSpec:
    """Axis-aligned rectangular or circular visual block in inch coordinates."""

    box_id: str
    x: float
    y: float
    width: float
    height: float
    role: str
    facecolor: str
    edgecolor: str
    linewidth: float = 1.4
    linestyle: str = "-"
    parent_id: Optional[str] = None
    title: str = ""
    body_lines: Tuple[str, ...] = ()
    title_fontsize: float = 10.0
    body_fontsize: float = 9.0
    title_color: str = "#0F172A"
    body_color: str = "#1E293B"
    title_y: Optional[float] = None
    body_y: Optional[float] = None
    body_linespacing: float = 1.26
    corner_radius: float = 0.10
    zorder: int = 2

    @property
    def x2(self) -> float:
        return self.x + self.width

    @property
    def y2(self) -> float:
        return self.y + self.height

    @property
    def cx(self) -> float:
        return self.x + 0.5 * self.width

    @property
    def cy(self) -> float:
        return self.y + 0.5 * self.height


@dataclass(frozen=True)
class TextSpec:
    """Standalone text label in inch coordinates."""

    text_id: str
    x: float
    y: float
    text: str
    fontsize: float
    color: str = "#0F172A"
    ha: str = "center"
    va: str = "center"
    weight: str = "normal"
    style: str = "normal"
    linespacing: float = 1.25
    parent_box_id: Optional[str] = None
    zorder: int = 6


@dataclass(frozen=True)
class ArrowSpec:
    """Orthogonal polyline connector terminating in an arrowhead."""

    arrow_id: str
    points: Tuple[Tuple[float, float], ...]
    source_id: str
    target_id: str
    color: str = "#334155"
    linewidth: float = 1.5
    linestyle: str = "-"
    arrowstyle: str = "-|>"
    mutation_scale: float = 12.0
    zorder: int = 4


@dataclass(frozen=True)
class HLineSpec:
    """Horizontal divider rule in inch coordinates."""

    line_id: str
    x1: float
    x2: float
    y: float
    color: str = "#CBD5E1"
    linewidth: float = 1.0
    zorder: int = 3


@dataclass(frozen=True)
class DiagramSpec:
    """Complete geometric and textual specification of the baseline diagram."""

    width: float
    height: float
    params: ParameterBreakdown
    boxes: Tuple[BoxSpec, ...]
    texts: Tuple[TextSpec, ...]
    arrows: Tuple[ArrowSpec, ...]
    hlines: Tuple[HLineSpec, ...]


def get_parameter_breakdown() -> ParameterBreakdown:
    """Return the verified real-equivalent parameter breakdown."""
    return ParameterBreakdown()


def build_diagram_spec() -> DiagramSpec:
    """Construct the exact inch-coordinate layout for the FNO + Transformer baseline."""
    params = get_parameter_breakdown()

    boxes: List[BoxSpec] = [
        # Header badges
        BoxSpec(
            box_id="badge_baseline",
            x=0.35,
            y=10.88,
            width=2.10,
            height=0.40,
            role="badge",
            facecolor="#1E3A5F",
            edgecolor="#1E3A5F",
            linewidth=1.0,
            title="Executed baseline",
            title_fontsize=10.0,
            title_color="#FFFFFF",
            title_y=11.08,
            corner_radius=0.14,
            zorder=3,
        ),
        BoxSpec(
            box_id="badge_params",
            x=13.80,
            y=10.88,
            width=3.45,
            height=0.40,
            role="badge",
            facecolor="#EEF2F7",
            edgecolor="#94A3B8",
            linewidth=1.1,
            title="75,155 real-eq. params / cell",
            title_fontsize=9.5,
            title_color="#1E293B",
            title_y=11.08,
            corner_radius=0.14,
            zorder=3,
        ),
        # Tier 1: Input and Shared Per-Month FNOEncoder
        BoxSpec(
            box_id="input_ocean",
            x=0.35,
            y=7.46,
            width=2.30,
            height=2.26,
            role="module",
            facecolor="#F1F5F9",
            edgecolor="#475569",
            linewidth=1.6,
            title="Ocean Input",
            body_lines=(
                "3 monthly fields",
                "(t-2, t-1, t)",
                "Oldest to newest",
                "2 ch: SSTa, T300a",
                "Grid: 24 x 72",
                "[3, 2, 24, 72]",
            ),
            title_fontsize=10.2,
            body_fontsize=9.0,
            title_color="#0F172A",
            body_color="#334155",
            title_y=9.44,
            body_y=8.36,
            body_linespacing=1.28,
            zorder=2,
        ),
        BoxSpec(
            box_id="fno_encoder_group",
            x=4.05,
            y=7.22,
            width=13.20,
            height=2.90,
            role="container",
            facecolor="#F4F8FD",
            edgecolor="#2B6CB0",
            linewidth=1.5,
            corner_radius=0.12,
            zorder=1,
        ),
        BoxSpec(
            box_id="fno_lift",
            x=4.28,
            y=7.60,
            width=2.04,
            height=1.92,
            role="module",
            parent_id="fno_encoder_group",
            facecolor="#EBF4FF",
            edgecolor="#3182CE",
            linewidth=1.4,
            title="Lift Layer",
            body_lines=(
                "1x1 Conv2d",
                "(2 -> 10) + SiLU",
                "[10, 24, 72]",
                "30 params",
            ),
            title_fontsize=10.0,
            body_fontsize=9.0,
            title_color="#1E3A8A",
            body_color="#1E293B",
            title_y=9.22,
            body_y=8.36,
            zorder=2,
        ),
        BoxSpec(
            box_id="fno_blocks",
            x=6.80,
            y=7.44,
            width=3.06,
            height=2.14,
            role="module",
            parent_id="fno_encoder_group",
            facecolor="#DCEBFA",
            edgecolor="#1D4ED8",
            linewidth=1.9,
            title="2 x FNOBlock",
            body_lines=(
                "channels = 10",
                "Spectral + 1x1 bypass",
                "Modes: +/-6 lat, 8 lon",
                "[10, 24, 72]",
                "38,620 real-eq. params",
            ),
            title_fontsize=10.4,
            body_fontsize=9.0,
            title_color="#1E3A8A",
            body_color="#0F172A",
            title_y=9.28,
            body_y=8.32,
            zorder=2,
        ),
        BoxSpec(
            box_id="fno_reduce",
            x=10.34,
            y=7.60,
            width=2.04,
            height=1.92,
            role="module",
            parent_id="fno_encoder_group",
            facecolor="#EBF4FF",
            edgecolor="#3182CE",
            linewidth=1.4,
            title="Reduce Layer",
            body_lines=(
                "1x1 Conv2d",
                "(10 -> 8) + SiLU",
                "[8, 24, 72]",
                "88 params",
            ),
            title_fontsize=10.0,
            body_fontsize=9.0,
            title_color="#1E3A8A",
            body_color="#1E293B",
            title_y=9.22,
            body_y=8.36,
            zorder=2,
        ),
        BoxSpec(
            box_id="spatial_bottleneck",
            x=12.86,
            y=7.38,
            width=4.16,
            height=2.26,
            role="module",
            parent_id="fno_encoder_group",
            facecolor="#FEF3C7",
            edgecolor="#B45309",
            linewidth=2.3,
            title="SpatialProjectionHead",
            body_lines=(
                "Before temporal interaction",
                "AvgPool2d (4x4, stride 4) -> [8, 6, 18]",
                "Flatten -> [864]",
                "Linear (864 -> 32) + Tanh -> [32]",
                "1 token / month  (27,680 params)",
            ),
            title_fontsize=10.0,
            body_fontsize=9.0,
            title_color="#78350F",
            body_color="#451A03",
            title_y=9.00,
            body_y=8.12,
            body_linespacing=1.24,
            zorder=2,
        ),
        BoxSpec(
            box_id="bottleneck_ribbon",
            x=13.06,
            y=9.28,
            width=3.76,
            height=0.28,
            role="badge",
            parent_id="spatial_bottleneck",
            facecolor="#D97706",
            edgecolor="#B45309",
            linewidth=1.0,
            title="SPATIAL COMPRESSION BOTTLENECK",
            title_fontsize=8.6,
            title_color="#FFFFFF",
            title_y=9.42,
            corner_radius=0.08,
            zorder=3,
        ),
        # Tier 2: Internal Parallel Detail of One FNOBlock
        BoxSpec(
            box_id="fno_detail_group",
            x=0.35,
            y=4.42,
            width=14.13,
            height=2.34,
            role="container",
            facecolor="#F8FBFF",
            edgecolor="#2B6CB0",
            linewidth=1.3,
            linestyle="--",
            corner_radius=0.12,
            zorder=1,
        ),
        BoxSpec(
            box_id="fno_det_in",
            x=0.56,
            y=5.12,
            width=1.38,
            height=0.70,
            role="module",
            parent_id="fno_detail_group",
            facecolor="#F1F5F9",
            edgecolor="#475569",
            linewidth=1.2,
            body_lines=("Block Input", "[10, 24, 72]"),
            body_fontsize=9.0,
            body_color="#1E293B",
            body_y=5.47,
            body_linespacing=1.22,
            zorder=2,
        ),
        BoxSpec(
            box_id="spec_pad",
            x=2.54,
            y=5.38,
            width=2.30,
            height=0.90,
            role="module",
            parent_id="fno_detail_group",
            facecolor="#DCEBFA",
            edgecolor="#2563EB",
            linewidth=1.3,
            body_lines=(
                "Lat Zero-Pad +4 N / +4 S",
                "Periodic Lon (72)",
                "[10, 32, 72]",
            ),
            body_fontsize=9.0,
            body_color="#0F172A",
            body_y=5.83,
            body_linespacing=1.20,
            zorder=2,
        ),
        BoxSpec(
            box_id="spec_rfft",
            x=5.12,
            y=5.38,
            width=1.84,
            height=0.90,
            role="module",
            parent_id="fno_detail_group",
            facecolor="#DCEBFA",
            edgecolor="#2563EB",
            linewidth=1.3,
            body_lines=(
                "2D rfft2 (ortho)",
                "Complex spectrum",
                "[10, 32, 37]",
            ),
            body_fontsize=9.0,
            body_color="#0F172A",
            body_y=5.83,
            body_linespacing=1.20,
            zorder=2,
        ),
        BoxSpec(
            box_id="spec_modes",
            x=7.26,
            y=5.38,
            width=2.84,
            height=0.90,
            role="module",
            parent_id="fno_detail_group",
            facecolor="#DCEBFA",
            edgecolor="#1D4ED8",
            linewidth=1.5,
            body_lines=(
                "Modes: +/-6 lat, 8 lon",
                "Top 6 & bottom 6 lat bands",
                "Complex weights W+, W-",
            ),
            body_fontsize=9.0,
            body_color="#0F172A",
            body_y=5.83,
            body_linespacing=1.20,
            zorder=2,
        ),
        BoxSpec(
            box_id="spec_irfft",
            x=10.40,
            y=5.38,
            width=1.74,
            height=0.90,
            role="module",
            parent_id="fno_detail_group",
            facecolor="#DCEBFA",
            edgecolor="#2563EB",
            linewidth=1.3,
            body_lines=(
                "irfft2 + Crop",
                "Lat 32 -> 24",
                "[10, 24, 72]",
            ),
            body_fontsize=9.0,
            body_color="#0F172A",
            body_y=5.83,
            body_linespacing=1.20,
            zorder=2,
        ),
        BoxSpec(
            box_id="local_bypass",
            x=4.70,
            y=4.56,
            width=5.25,
            height=0.64,
            role="module",
            parent_id="fno_detail_group",
            facecolor="#EFF6FF",
            edgecolor="#3B82F6",
            linewidth=1.3,
            body_lines=(
                "Local Bypass Branch: 1x1 Conv2d (10 -> 10)",
                "[10, 24, 72]   (110 params)",
            ),
            body_fontsize=9.0,
            body_color="#1E3A8A",
            body_y=4.88,
            body_linespacing=1.22,
            zorder=2,
        ),
        BoxSpec(
            box_id="fno_sum",
            x=12.42,
            y=5.29,
            width=0.36,
            height=0.36,
            role="circle",
            parent_id="fno_detail_group",
            facecolor="#FFFFFF",
            edgecolor="#1D4ED8",
            linewidth=1.6,
            title="+",
            title_fontsize=13.0,
            title_color="#1D4ED8",
            title_y=5.47,
            zorder=3,
        ),
        BoxSpec(
            box_id="fno_silu",
            x=13.02,
            y=5.12,
            width=1.30,
            height=0.70,
            role="module",
            parent_id="fno_detail_group",
            facecolor="#EBF4FF",
            edgecolor="#1D4ED8",
            linewidth=1.3,
            body_lines=("SiLU", "[10, 24, 72]"),
            body_fontsize=9.0,
            body_color="#0F172A",
            body_y=5.47,
            body_linespacing=1.22,
            zorder=2,
        ),
        # Tier 3: Unfold, Optional Dropout Sites, TransformerTemporal, and Scalar Readout
        BoxSpec(
            box_id="unfold_seq",
            x=0.35,
            y=1.64,
            width=1.86,
            height=1.86,
            role="module",
            facecolor="#F1F5F9",
            edgecolor="#475569",
            linewidth=1.5,
            title="Unfold",
            body_lines=(
                "Monthly seq.",
                "[3B, 32]",
                "-> [3, 32]",
                "3 tokens",
                "(t-2, t-1, t)",
            ),
            title_fontsize=10.0,
            body_fontsize=9.0,
            title_color="#0F172A",
            body_color="#334155",
            title_y=3.20,
            body_y=2.38,
            body_linespacing=1.24,
            zorder=2,
        ),
        BoxSpec(
            box_id="dropout_site_1",
            x=2.53,
            y=1.64,
            width=2.00,
            height=1.86,
            role="module",
            facecolor="#FAF5FF",
            edgecolor="#7E22CE",
            linewidth=1.8,
            linestyle="--",
            title="Dropout 30%",
            body_lines=(
                "DropFNOTransformer",
                "(train only)",
                "Only before",
                "Transformer",
            ),
            title_fontsize=10.0,
            body_fontsize=9.0,
            title_color="#581C87",
            body_color="#581C87",
            title_y=2.90,
            body_y=2.22,
            body_linespacing=1.22,
            zorder=2,
        ),
        BoxSpec(
            box_id="drop1_pill",
            x=2.65,
            y=3.16,
            width=1.76,
            height=0.26,
            role="badge",
            parent_id="dropout_site_1",
            facecolor="#7E22CE",
            edgecolor="#7E22CE",
            linewidth=1.0,
            title="OPTIONAL SITE 1",
            title_fontsize=8.5,
            title_color="#FFFFFF",
            title_y=3.29,
            corner_radius=0.07,
            zorder=3,
        ),
        BoxSpec(
            box_id="transformer_group",
            x=4.85,
            y=1.34,
            width=7.70,
            height=2.40,
            role="container",
            facecolor="#F0FDF4",
            edgecolor="#15803D",
            linewidth=1.5,
            corner_radius=0.12,
            zorder=1,
        ),
        BoxSpec(
            box_id="pos_emb",
            x=5.03,
            y=2.06,
            width=1.98,
            height=1.24,
            role="module",
            parent_id="transformer_group",
            facecolor="#DCFCE7",
            edgecolor="#16A34A",
            linewidth=1.4,
            title="+ Pos. Emb.",
            body_lines=(
                "Learnable [3, 32]",
                "Sinusoid-init",
                "96 params",
            ),
            title_fontsize=10.0,
            body_fontsize=9.0,
            title_color="#14532D",
            body_color="#14532D",
            title_y=3.06,
            body_y=2.48,
            body_linespacing=1.24,
            zorder=2,
        ),
        BoxSpec(
            box_id="tf_encoder",
            x=7.29,
            y=2.06,
            width=3.06,
            height=1.24,
            role="module",
            parent_id="transformer_group",
            facecolor="#DCFCE7",
            edgecolor="#15803D",
            linewidth=1.7,
            title="Transformer Encoder",
            body_lines=(
                "1 Pre-LN layer, 4 heads, FFN 64",
                "GELU, final LayerNorm(32)",
                "[3, 32]  (8,608 params)",
            ),
            title_fontsize=10.0,
            body_fontsize=9.0,
            title_color="#14532D",
            body_color="#14532D",
            title_y=3.06,
            body_y=2.48,
            body_linespacing=1.24,
            zorder=2,
        ),
        BoxSpec(
            box_id="select_last",
            x=10.63,
            y=2.06,
            width=1.74,
            height=1.24,
            role="module",
            parent_id="transformer_group",
            facecolor="#DCFCE7",
            edgecolor="#16A34A",
            linewidth=1.4,
            title="Final Token",
            body_lines=(
                "Select last step",
                "[:, -1, :]",
                "[32]",
            ),
            title_fontsize=10.0,
            body_fontsize=9.0,
            title_color="#14532D",
            body_color="#14532D",
            title_y=3.06,
            body_y=2.48,
            body_linespacing=1.24,
            zorder=2,
        ),
        BoxSpec(
            box_id="mutual_attn_note",
            x=5.03,
            y=1.44,
            width=7.34,
            height=0.50,
            role="callout",
            parent_id="transformer_group",
            facecolor="#ECFDF5",
            edgecolor="#15803D",
            linewidth=1.0,
            body_lines=(
                "Mutual attention: All 3 tokens attend mutually.",
                "Reading the final token does not mean looking only at the last month.",
            ),
            body_fontsize=9.0,
            body_color="#14532D",
            body_y=1.69,
            body_linespacing=1.22,
            corner_radius=0.07,
            zorder=2,
        ),
        BoxSpec(
            box_id="dropout_site_2",
            x=12.87,
            y=1.64,
            width=2.00,
            height=1.86,
            role="module",
            facecolor="#FAF5FF",
            edgecolor="#7E22CE",
            linewidth=1.8,
            linestyle="--",
            title="Dropout 30%",
            body_lines=(
                "DropFNOTransformer",
                "(train only)",
                "Only before",
                "linear readout",
            ),
            title_fontsize=10.0,
            body_fontsize=9.0,
            title_color="#581C87",
            body_color="#581C87",
            title_y=2.90,
            body_y=2.22,
            body_linespacing=1.22,
            zorder=2,
        ),
        BoxSpec(
            box_id="drop2_pill",
            x=12.99,
            y=3.16,
            width=1.76,
            height=0.26,
            role="badge",
            parent_id="dropout_site_2",
            facecolor="#7E22CE",
            edgecolor="#7E22CE",
            linewidth=1.0,
            title="OPTIONAL SITE 2",
            title_fontsize=8.5,
            title_color="#FFFFFF",
            title_y=3.29,
            corner_radius=0.07,
            zorder=3,
        ),
        BoxSpec(
            box_id="linear_readout",
            x=15.19,
            y=1.64,
            width=2.06,
            height=1.86,
            role="module",
            facecolor="#DCFCE7",
            edgecolor="#14532D",
            linewidth=2.0,
            title="Scalar Readout",
            body_lines=(
                "Linear (32 -> 1)",
                "Scalar Niño3.4",
                "[1] -> scalar",
                "Single (lead, season)",
                "33 params",
            ),
            title_fontsize=10.0,
            body_fontsize=9.0,
            title_color="#14532D",
            body_color="#14532D",
            title_y=3.20,
            body_y=2.38,
            body_linespacing=1.24,
            zorder=2,
        ),
        # Tier 4: Footer legend and technical notes
        BoxSpec(
            box_id="footer_panel",
            x=0.35,
            y=0.20,
            width=16.90,
            height=0.96,
            role="container",
            facecolor="#F8FAFC",
            edgecolor="#CBD5E1",
            linewidth=1.1,
            corner_radius=0.10,
            zorder=1,
        ),
        BoxSpec(
            box_id="swatch_input",
            x=0.55,
            y=0.86,
            width=0.22,
            height=0.16,
            role="swatch",
            parent_id="footer_panel",
            facecolor="#F1F5F9",
            edgecolor="#475569",
            linewidth=1.2,
            corner_radius=0.03,
            zorder=2,
        ),
        BoxSpec(
            box_id="swatch_fno",
            x=3.05,
            y=0.86,
            width=0.22,
            height=0.16,
            role="swatch",
            parent_id="footer_panel",
            facecolor="#DCEBFA",
            edgecolor="#1D4ED8",
            linewidth=1.2,
            corner_radius=0.03,
            zorder=2,
        ),
        BoxSpec(
            box_id="swatch_bottleneck",
            x=5.40,
            y=0.86,
            width=0.22,
            height=0.16,
            role="swatch",
            parent_id="footer_panel",
            facecolor="#FEF3C7",
            edgecolor="#B45309",
            linewidth=1.5,
            corner_radius=0.03,
            zorder=2,
        ),
        BoxSpec(
            box_id="swatch_temporal",
            x=8.55,
            y=0.86,
            width=0.22,
            height=0.16,
            role="swatch",
            parent_id="footer_panel",
            facecolor="#DCFCE7",
            edgecolor="#15803D",
            linewidth=1.2,
            corner_radius=0.03,
            zorder=2,
        ),
        BoxSpec(
            box_id="swatch_dropout",
            x=11.75,
            y=0.86,
            width=0.22,
            height=0.16,
            role="swatch",
            parent_id="footer_panel",
            facecolor="#FAF5FF",
            edgecolor="#7E22CE",
            linewidth=1.4,
            linestyle="--",
            corner_radius=0.03,
            zorder=2,
        ),
    ]

    texts: List[TextSpec] = [
        # Header title and subtitle
        TextSpec(
            text_id="main_title",
            x=2.65,
            y=11.08,
            text="Per-(Lead, Target Season) FNO + Transformer Baseline Architecture",
            fontsize=14.5,
            color="#0F172A",
            ha="left",
            va="center",
            weight="bold",
        ),
        TextSpec(
            text_id="subtitle",
            x=0.35,
            y=10.58,
            text=(
                "Independent model per (lead, target season) cell  |  "
                "Complex spectral weights counted as 2 real scalars  |  "
                "Batch axis B omitted unless noted"
            ),
            fontsize=9.2,
            color="#475569",
            ha="left",
            va="center",
        ),
        # Tier 1 container header and fold label
        TextSpec(
            text_id="fold_label",
            x=3.35,
            y=9.02,
            text="Fold months\n[3B, 2, 24, 72]",
            fontsize=8.6,
            color="#334155",
            ha="center",
            va="center",
            linespacing=1.20,
        ),
        TextSpec(
            text_id="fno_group_title",
            x=4.28,
            y=9.88,
            text="Shared Per-Month FNOEncoder  (applied identically to each monthly frame [2, 24, 72])",
            fontsize=10.2,
            color="#1E4E8C",
            ha="left",
            va="center",
            weight="bold",
            parent_box_id="fno_encoder_group",
        ),
        TextSpec(
            text_id="fno_group_params",
            x=17.02,
            y=9.88,
            text="66,418 real-eq. params",
            fontsize=9.8,
            color="#1E4E8C",
            ha="right",
            va="center",
            weight="bold",
            parent_box_id="fno_encoder_group",
        ),
        # Zoom label between Tier 1 and Tier 2
        TextSpec(
            text_id="zoom_label",
            x=8.52,
            y=6.99,
            text="Internal detail of 1 FNOBlock (19,310 real-eq. params)",
            fontsize=8.6,
            color="#1E4E8C",
            ha="left",
            va="center",
            style="italic",
        ),
        # Tier 2 container headers
        TextSpec(
            text_id="fno_detail_title",
            x=0.58,
            y=6.57,
            text="Inside One FNOBlock: Parallel Spectral Convolution + Local 1x1 Bypass",
            fontsize=10.0,
            color="#1E4E8C",
            ha="left",
            va="center",
            weight="bold",
            parent_box_id="fno_detail_group",
        ),
        TextSpec(
            text_id="fno_detail_params",
            x=14.25,
            y=6.57,
            text="SpectralConv2d (19,200) + Bypass (110) = 19,310 real-eq. params",
            fontsize=9.0,
            color="#1E4E8C",
            ha="right",
            va="center",
            weight="bold",
            parent_box_id="fno_detail_group",
        ),
        # Right routing corridor annotation
        TextSpec(
            text_id="route_label",
            x=15.16,
            y=5.60,
            text="Per-month\nembeddings\n[3B, 32]\n(compressed)",
            fontsize=9.0,
            color="#78350F",
            ha="left",
            va="center",
            linespacing=1.24,
        ),
        # Tier 3 Transformer container headers
        TextSpec(
            text_id="tf_group_title",
            x=5.03,
            y=3.54,
            text="TransformerTemporal  (3 Monthly Tokens)",
            fontsize=10.0,
            color="#166534",
            ha="left",
            va="center",
            weight="bold",
            parent_box_id="transformer_group",
        ),
        TextSpec(
            text_id="tf_group_params",
            x=12.37,
            y=3.54,
            text="8,704 params",
            fontsize=9.5,
            color="#166534",
            ha="right",
            va="center",
            weight="bold",
            parent_box_id="transformer_group",
        ),
        # Footer legend labels
        TextSpec(
            text_id="legend_input",
            x=0.84,
            y=0.94,
            text="Input / Tensor Reshape",
            fontsize=8.6,
            color="#1E293B",
            ha="left",
            va="center",
            parent_box_id="footer_panel",
        ),
        TextSpec(
            text_id="legend_fno",
            x=3.34,
            y=0.94,
            text="FNO Spatial Operator",
            fontsize=8.6,
            color="#1E293B",
            ha="left",
            va="center",
            parent_box_id="footer_panel",
        ),
        TextSpec(
            text_id="legend_bottleneck",
            x=5.69,
            y=0.94,
            text="Spatial Compression Bottleneck",
            fontsize=8.6,
            color="#1E293B",
            ha="left",
            va="center",
            parent_box_id="footer_panel",
        ),
        TextSpec(
            text_id="legend_temporal",
            x=8.84,
            y=0.94,
            text="Temporal Transformer & Readout",
            fontsize=8.6,
            color="#1E293B",
            ha="left",
            va="center",
            parent_box_id="footer_panel",
        ),
        TextSpec(
            text_id="legend_dropout",
            x=12.04,
            y=0.94,
            text="Optional DropFNOTransformer (30% Train-Only)",
            fontsize=8.6,
            color="#1E293B",
            ha="left",
            va="center",
            parent_box_id="footer_panel",
        ),
        # Footer technical notes (zero semicolons)
        TextSpec(
            text_id="footer_notes",
            x=0.55,
            y=0.48,
            text=(
                "Notes: Original baseline (plain08 / plain24) uses 0% dropout. "
                "Optional DropFNOTransformer (drop08 / drop24) adds 30% training-only dropout "
                "at the two dashed sites only (0 added parameters).\n"
                "Labels 8 and 24 denote CMIP5 pretraining epochs only, not architectural changes. "
                "Independent model per (lead, target season) cell, distinct from shared-horizon architectures."
            ),
            fontsize=8.6,
            color="#334155",
            ha="left",
            va="center",
            linespacing=1.36,
            parent_box_id="footer_panel",
        ),
    ]

    arrows: List[ArrowSpec] = [
        # Tier 1 horizontal flow
        ArrowSpec(
            arrow_id="arrow_input_to_fno",
            points=((2.65, 8.58), (4.28, 8.58)),
            source_id="input_ocean",
            target_id="fno_lift",
            color="#334155",
            linewidth=1.7,
        ),
        ArrowSpec(
            arrow_id="arrow_lift_to_blocks",
            points=((6.32, 8.58), (6.80, 8.58)),
            source_id="fno_lift",
            target_id="fno_blocks",
            color="#1D4ED8",
            linewidth=1.6,
        ),
        ArrowSpec(
            arrow_id="arrow_blocks_to_reduce",
            points=((9.86, 8.58), (10.34, 8.58)),
            source_id="fno_blocks",
            target_id="fno_reduce",
            color="#1D4ED8",
            linewidth=1.6,
        ),
        ArrowSpec(
            arrow_id="arrow_reduce_to_head",
            points=((12.38, 8.58), (12.86, 8.58)),
            source_id="fno_reduce",
            target_id="spatial_bottleneck",
            color="#B45309",
            linewidth=1.7,
        ),
        # Zoom connector from 2 x FNOBlock to FNOBlock detail panel
        ArrowSpec(
            arrow_id="zoom_fno_block",
            points=((8.33, 7.44), (8.33, 6.76)),
            source_id="fno_blocks",
            target_id="fno_detail_group",
            color="#2B6CB0",
            linewidth=1.4,
            linestyle="--",
            mutation_scale=11.0,
        ),
        # Tier 2 internal parallel branches
        ArrowSpec(
            arrow_id="det_in_to_spec",
            points=((1.94, 5.47), (2.24, 5.47), (2.24, 5.83), (2.54, 5.83)),
            source_id="fno_det_in",
            target_id="spec_pad",
            color="#1D4ED8",
            linewidth=1.4,
            mutation_scale=11.0,
        ),
        ArrowSpec(
            arrow_id="det_in_to_bypass",
            points=((2.24, 5.47), (2.24, 4.88), (4.70, 4.88)),
            source_id="fno_det_in",
            target_id="local_bypass",
            color="#3B82F6",
            linewidth=1.4,
            mutation_scale=11.0,
        ),
        ArrowSpec(
            arrow_id="det_pad_to_rfft",
            points=((4.84, 5.83), (5.12, 5.83)),
            source_id="spec_pad",
            target_id="spec_rfft",
            color="#1D4ED8",
            linewidth=1.4,
            mutation_scale=10.5,
        ),
        ArrowSpec(
            arrow_id="det_rfft_to_modes",
            points=((6.96, 5.83), (7.26, 5.83)),
            source_id="spec_rfft",
            target_id="spec_modes",
            color="#1D4ED8",
            linewidth=1.4,
            mutation_scale=10.5,
        ),
        ArrowSpec(
            arrow_id="det_modes_to_irfft",
            points=((10.10, 5.83), (10.40, 5.83)),
            source_id="spec_modes",
            target_id="spec_irfft",
            color="#1D4ED8",
            linewidth=1.4,
            mutation_scale=10.5,
        ),
        ArrowSpec(
            arrow_id="det_irfft_to_sum",
            points=((12.14, 5.83), (12.60, 5.83), (12.60, 5.65)),
            source_id="spec_irfft",
            target_id="fno_sum",
            color="#1D4ED8",
            linewidth=1.4,
            mutation_scale=10.5,
        ),
        ArrowSpec(
            arrow_id="det_bypass_to_sum",
            points=((9.95, 4.88), (12.60, 4.88), (12.60, 5.29)),
            source_id="local_bypass",
            target_id="fno_sum",
            color="#3B82F6",
            linewidth=1.4,
            mutation_scale=10.5,
        ),
        ArrowSpec(
            arrow_id="det_sum_to_silu",
            points=((12.78, 5.47), (13.02, 5.47)),
            source_id="fno_sum",
            target_id="fno_silu",
            color="#1D4ED8",
            linewidth=1.4,
            mutation_scale=10.5,
        ),
        # Inter-tier routing from SpatialProjectionHead to Unfold
        ArrowSpec(
            arrow_id="route_spatial_to_temporal",
            points=(
                (14.94, 7.38),
                (14.94, 4.04),
                (1.28, 4.04),
                (1.28, 3.50),
            ),
            source_id="spatial_bottleneck",
            target_id="unfold_seq",
            color="#B45309",
            linewidth=1.8,
            mutation_scale=13.0,
        ),
        # Tier 3 temporal flow
        ArrowSpec(
            arrow_id="arrow_unfold_to_drop1",
            points=((2.21, 2.66), (2.53, 2.66)),
            source_id="unfold_seq",
            target_id="dropout_site_1",
            color="#475569",
            linewidth=1.6,
            mutation_scale=11.0,
        ),
        ArrowSpec(
            arrow_id="arrow_drop1_to_pos",
            points=((4.53, 2.66), (5.03, 2.66)),
            source_id="dropout_site_1",
            target_id="pos_emb",
            color="#15803D",
            linewidth=1.6,
            mutation_scale=11.0,
        ),
        ArrowSpec(
            arrow_id="arrow_pos_to_tf",
            points=((7.01, 2.66), (7.29, 2.66)),
            source_id="pos_emb",
            target_id="tf_encoder",
            color="#15803D",
            linewidth=1.6,
            mutation_scale=10.5,
        ),
        ArrowSpec(
            arrow_id="arrow_tf_to_select",
            points=((10.35, 2.66), (10.63, 2.66)),
            source_id="tf_encoder",
            target_id="select_last",
            color="#15803D",
            linewidth=1.6,
            mutation_scale=10.5,
        ),
        ArrowSpec(
            arrow_id="arrow_select_to_drop2",
            points=((12.37, 2.66), (12.87, 2.66)),
            source_id="select_last",
            target_id="dropout_site_2",
            color="#15803D",
            linewidth=1.6,
            mutation_scale=11.0,
        ),
        ArrowSpec(
            arrow_id="arrow_drop2_to_readout",
            points=((14.87, 2.66), (15.19, 2.66)),
            source_id="dropout_site_2",
            target_id="linear_readout",
            color="#14532D",
            linewidth=1.7,
            mutation_scale=11.0,
        ),
    ]

    hlines: List[HLineSpec] = [
        HLineSpec(
            line_id="header_divider",
            x1=0.35,
            x2=17.25,
            y=10.34,
            color="#CBD5E1",
            linewidth=1.0,
        ),
        HLineSpec(
            line_id="footer_divider",
            x1=0.55,
            x2=17.05,
            y=0.77,
            color="#E2E8F0",
            linewidth=0.9,
        ),
    ]

    return DiagramSpec(
        width=FIG_WIDTH,
        height=FIG_HEIGHT,
        params=params,
        boxes=tuple(boxes),
        texts=tuple(texts),
        arrows=tuple(arrows),
        hlines=tuple(hlines),
    )


def collect_all_diagram_texts(spec: DiagramSpec) -> List[str]:
    """Collect every text string rendered in the figure for auditing."""
    strings: List[str] = []
    for box in spec.boxes:
        if box.title:
            strings.append(box.title)
        if box.body_lines:
            strings.append("\n".join(box.body_lines))
    for item in spec.texts:
        strings.append(item.text)
    return strings


def _import_matplotlib():
    """Import Matplotlib with Agg backend lazily so pure-Python callers need no GUI."""
    try:
        import matplotlib
    except ImportError as exc:
        raise RuntimeError(
            "matplotlib is required to render the architecture diagram"
        ) from exc
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch

    return plt, Circle, FancyArrowPatch, FancyBboxPatch


def render_figure(spec: Optional[DiagramSpec] = None, dpi: int = 150):
    """Render the DiagramSpec onto a white Matplotlib Figure using Agg."""
    if spec is None:
        spec = build_diagram_spec()

    plt, Circle, FancyArrowPatch, FancyBboxPatch = _import_matplotlib()

    with plt.rc_context(MPL_RC_PARAMS):
        fig = plt.figure(figsize=(spec.width, spec.height), dpi=dpi, facecolor="white")
        ax = fig.add_axes([0.0, 0.0, 1.0, 1.0], facecolor="white")
        ax.set_xlim(0.0, spec.width)
        ax.set_ylim(0.0, spec.height)
        ax.set_aspect("equal", adjustable="box")
        ax.set_axis_off()

        for hline in spec.hlines:
            line = ax.plot(
                [hline.x1, hline.x2],
                [hline.y, hline.y],
                color=hline.color,
                linewidth=hline.linewidth,
                solid_capstyle="butt",
                zorder=hline.zorder,
            )[0]
            line.set_gid(f"hline:{hline.line_id}")

        for box in spec.boxes:
            if box.role == "circle":
                radius = 0.5 * min(box.width, box.height)
                patch = Circle(
                    (box.cx, box.cy),
                    radius=radius,
                    facecolor=box.facecolor,
                    edgecolor=box.edgecolor,
                    linewidth=box.linewidth,
                    linestyle=box.linestyle,
                    zorder=box.zorder,
                )
            else:
                patch = FancyBboxPatch(
                    (box.x, box.y),
                    box.width,
                    box.height,
                    boxstyle=f"round,pad=0.0,rounding_size={box.corner_radius}",
                    facecolor=box.facecolor,
                    edgecolor=box.edgecolor,
                    linewidth=box.linewidth,
                    linestyle=box.linestyle,
                    zorder=box.zorder,
                )
            patch.set_gid(f"box:{box.box_id}")
            ax.add_patch(patch)

            if box.title:
                ty = box.title_y if box.title_y is not None else box.cy
                t_artist = ax.text(
                    box.cx,
                    ty,
                    box.title,
                    fontsize=box.title_fontsize,
                    color=box.title_color,
                    ha="center",
                    va="center",
                    weight="bold",
                    zorder=box.zorder + 4,
                )
                t_artist.set_gid(f"boxtext:{box.box_id}:title")

            if box.body_lines:
                by = box.body_y if box.body_y is not None else box.cy
                b_artist = ax.text(
                    box.cx,
                    by,
                    "\n".join(box.body_lines),
                    fontsize=box.body_fontsize,
                    color=box.body_color,
                    ha="center",
                    va="center",
                    linespacing=box.body_linespacing,
                    zorder=box.zorder + 4,
                )
                b_artist.set_gid(f"boxtext:{box.box_id}:body")

        for item in spec.texts:
            t_artist = ax.text(
                item.x,
                item.y,
                item.text,
                fontsize=item.fontsize,
                color=item.color,
                ha=item.ha,
                va=item.va,
                weight=item.weight,
                style=item.style,
                linespacing=item.linespacing,
                zorder=item.zorder,
            )
            parent_tag = item.parent_box_id if item.parent_box_id is not None else "canvas"
            t_artist.set_gid(f"text:{parent_tag}:{item.text_id}")

        for arrow in spec.arrows:
            if len(arrow.points) < 2:
                raise ValueError(f"Arrow {arrow.arrow_id!r} requires at least 2 points")
            if len(arrow.points) > 2:
                prefix = arrow.points[:-1]
                xs = [pt[0] for pt in prefix]
                ys = [pt[1] for pt in prefix]
                stem = ax.plot(
                    xs,
                    ys,
                    color=arrow.color,
                    linewidth=arrow.linewidth,
                    linestyle=arrow.linestyle,
                    solid_capstyle="round",
                    solid_joinstyle="round",
                    zorder=arrow.zorder,
                )[0]
                stem.set_gid(f"arrowstem:{arrow.arrow_id}")

            head = FancyArrowPatch(
                arrow.points[-2],
                arrow.points[-1],
                arrowstyle=arrow.arrowstyle,
                mutation_scale=arrow.mutation_scale,
                shrinkA=0.0,
                shrinkB=0.0,
                color=arrow.color,
                linewidth=arrow.linewidth,
                linestyle=arrow.linestyle,
                zorder=arrow.zorder,
            )
            head.set_gid(f"arrow:{arrow.arrow_id}")
            ax.add_patch(head)

    return fig


def save_diagram(
    out_dir: Union[str, Path],
    overwrite: bool = False,
    dpi: int = 300,
) -> Tuple[Path, Path]:
    """Render and write fno_baseline.png and fno_baseline.svg into out_dir."""
    out_path = Path(out_dir)
    png_path = out_path / PNG_FILENAME
    svg_path = out_path / SVG_FILENAME

    if not overwrite:
        existing = [p.name for p in (png_path, svg_path) if p.exists()]
        if existing:
            names = ", ".join(existing)
            raise FileExistsError(
                f"Refusing to overwrite existing output file(s): {names} "
                f"(pass --overwrite to replace)"
            )

    out_path.mkdir(parents=True, exist_ok=True)
    plt, _, _, _ = _import_matplotlib()

    spec = build_diagram_spec()
    fig = None
    try:
        with plt.rc_context(MPL_RC_PARAMS):
            fig = render_figure(spec=spec, dpi=dpi)
            fig.savefig(
                png_path,
                dpi=dpi,
                facecolor="white",
                edgecolor="none",
                metadata={"Software": None},
            )
            fig.savefig(
                svg_path,
                facecolor="white",
                edgecolor="none",
                metadata={"Creator": None, "Date": None},
            )
    finally:
        if fig is not None:
            plt.close(fig)

    return png_path, svg_path


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="plot_fno_baseline.py",
        description=(
            "Render the executed per-(lead, target season) FNO + Transformer "
            "baseline architecture diagram as PNG and SVG."
        ),
    )
    parser.add_argument(
        "--out",
        required=True,
        help="Destination directory for fno_baseline.png and fno_baseline.svg.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        default=False,
        help="Replace existing fno_baseline.png / fno_baseline.svg if present.",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    """CLI entry point returning 0 on success or 1 on protected overwrite refusal."""
    parser = _build_arg_parser()
    args = parser.parse_args(argv)
    try:
        save_diagram(out_dir=args.out, overwrite=args.overwrite)
    except FileExistsError as exc:
        sys.stderr.write(f"Error: {exc}\n")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
