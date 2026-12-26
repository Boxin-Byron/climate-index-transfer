#!/usr/bin/env python3
"""Render the Phase 1 Pure-Ocean Candidate A architecture blueprint.

Pure-stdlib specification, tensor-shape arithmetic, text-hygiene checks, and
geometric layout validation live at module level without importing matplotlib.
Matplotlib (Agg backend) is imported lazily only when rendering PNG/SVG files.

Usage:
    python -B scripts/plot_ocean_blueprint.py --out <new_dir>
"""

from __future__ import annotations

import argparse
import io
import math
import os
import re
import sys
import tempfile
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple, Union

# ---------------------------------------------------------------------------
# Architecture & Canvas Constants
# ---------------------------------------------------------------------------

FIG_WIDTH: float = 12.8
FIG_HEIGHT: float = 8.3
FIG_DPI: int = 300

PNG_FILENAME: str = "ocean_blueprint.png"
SVG_FILENAME: str = "ocean_blueprint.svg"

SVG_HASHSALT: str = "ocean_blueprint_v1"
BLUEPRINT_TITLE: str = "Phase 1 Pure-Ocean Candidate A Architecture Blueprint"

ALLOWED_T_VALUES: Tuple[int, ...] = (3, 6, 12, 24)
MAIN_T: int = 3

GRID_LAT: int = 24
GRID_LON: int = 72
IN_CHANNELS: int = 2
CNN_CHANNELS: int = 8
FNO_CHANNELS: int = 8
FUSED_CHANNELS: int = 16
BYPASS_CHANNELS: int = 4
PREFOLD_CHANNELS: int = 20

FOLD_FACTOR: int = 2
FOLDED_H: int = GRID_LAT // FOLD_FACTOR   # 12
FOLDED_W: int = GRID_LON // FOLD_FACTOR   # 36
MODEL_DIM: int = PREFOLD_CHANNELS * FOLD_FACTOR * FOLD_FACTOR  # 80
TOKENS_PER_MONTH: int = FOLDED_H * FOLDED_W  # 432

AXIAL_BLOCKS: int = 2
AXIAL_HEADS: int = 4
AXIAL_HEAD_DIM: int = MODEL_DIM // AXIAL_HEADS  # 20

NUM_LEADS: int = 22
MAIN_SEASONS: int = 12
MAIN_CELLS: int = NUM_LEADS * MAIN_SEASONS  # 264

AXIAL_SUBLAYER_SEQUENCE: Tuple[str, ...] = (
    "1) Per-patch Temporal Attn (observed T months only)",
    "2) Longitude Attn (W' = 36)",
    "3) Latitude Attn (H' = 12)",
    "4) Pointwise FFN (d = 80)",
)

# Conservative DejaVu Sans typography factors (inches per pt)
CHAR_WIDTH_REGULAR_FACTOR: float = 0.62 / 72.0
CHAR_WIDTH_BOLD_FACTOR: float = 0.67 / 72.0
LINE_HEIGHT_FACTOR: float = 1.45 / 72.0

# Path-leak detection regexes (no personal or absolute filesystem paths)
_FORBIDDEN_PATH_PATTERNS: Tuple[re.Pattern[str], ...] = (
    re.compile(r"(?<![A-Za-z0-9_])[A-Za-z]:[\\/]"),
    re.compile(r"(?i)(?:^|[\s\"'(=])/(?:home|Users|tmp|mnt|var|etc|opt|root|proc|sys|srv)/"),
    re.compile(r"\\\\[A-Za-z0-9_.-]+\\"),
    re.compile(r"(?i)file:///"),
)
_CJK_PATTERN: re.Pattern[str] = re.compile(
    r"[\u3000-\u303F\u3400-\u4DBF\u4E00-\u9FFF\uF900-\uFAFF\uFF00-\uFFEF]"
)
_FORBIDDEN_TERM_PATTERN: re.Pattern[str] = re.compile(r"xro", re.IGNORECASE)


# ---------------------------------------------------------------------------
# Pure-Stdlib Shape Arithmetic
# ---------------------------------------------------------------------------

def _validate_t_months(t_months: int) -> int:
    if isinstance(t_months, bool) or not isinstance(t_months, int):
        raise ValueError(f"t_months must be an integer in {ALLOWED_T_VALUES}, got {t_months!r}")
    if t_months not in ALLOWED_T_VALUES:
        raise ValueError(f"t_months must be in {ALLOWED_T_VALUES}, got {t_months}")
    return t_months


def compute_stage_shapes(
    t_months: int,
    batch_size: Optional[int] = None,
) -> Dict[str, Tuple[Union[int, str], ...]]:
    """Return exact tensor shapes at every stage for a valid window length T."""
    t = _validate_t_months(t_months)
    if batch_size is not None:
        if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size <= 0:
            raise ValueError(f"batch_size must be a positive integer or None, got {batch_size!r}")
        b: Union[int, str] = batch_size
    else:
        b = "B"

    total_tokens = TOKENS_PER_MONTH * t
    return {
        "input_x": (b, t, IN_CHANNELS, GRID_LAT, GRID_LON),
        "local_cnn": (b, t, CNN_CHANNELS, GRID_LAT, GRID_LON),
        "full_domain_fno": (b, t, FNO_CHANNELS, GRID_LAT, GRID_LON),
        "concat_c": (b, t, CNN_CHANNELS + FNO_CHANNELS, GRID_LAT, GRID_LON),
        "fused_z": (b, t, FUSED_CHANNELS, GRID_LAT, GRID_LON),
        "bypass_raw_diff": (b, t, BYPASS_CHANNELS, GRID_LAT, GRID_LON),
        "prefold_concat": (b, t, PREFOLD_CHANNELS, GRID_LAT, GRID_LON),
        "folded_2x2": (b, t, FOLDED_H, FOLDED_W, MODEL_DIM),
        "metadata_conditioned": (b, t, FOLDED_H, FOLDED_W, MODEL_DIM),
        "axial_tokens_kv": (b, total_tokens, MODEL_DIM),
        "queries_q": (b, NUM_LEADS, MODEL_DIM),
        "cross_attn_out": (b, NUM_LEADS, MODEL_DIM),
        "scalar_pred": (b, NUM_LEADS),
    }


def compute_token_counts(t_months: int) -> Dict[str, int]:
    """Return token counts contrasting Legacy 1-token/mo vs Candidate A 432 tokens/mo."""
    t = _validate_t_months(t_months)
    return {
        "t_months": t,
        "tokens_per_month": TOKENS_PER_MONTH,
        "total_tokens": TOKENS_PER_MONTH * t,
        "legacy_tokens_per_month": 1,
        "legacy_total_tokens": t,
        "retention_ratio": TOKENS_PER_MONTH,
    }


# ---------------------------------------------------------------------------
# Structured Layout Dataclasses (Coordinates in Inches on 12.8 x 8.3 Canvas)
# ---------------------------------------------------------------------------

def estimate_text_width(text: str, fontsize: float, bold: bool = False) -> float:
    """Conservative estimated width in inches for single-line DejaVu Sans text."""
    factor = CHAR_WIDTH_BOLD_FACTOR if bold else CHAR_WIDTH_REGULAR_FACTOR
    return len(text) * fontsize * factor


def estimate_line_height(fontsize: float) -> float:
    """Conservative line height in inches for a given font size in points."""
    return fontsize * LINE_HEIGHT_FACTOR


@dataclass(frozen=True)
class TextLine:
    text: str
    fontsize: float
    bold: bool = False
    color: str = "#1B2430"
    align: str = "left"


@dataclass(frozen=True)
class BoxSpec:
    box_id: str
    x: float
    y: float
    w: float
    h: float
    title: Optional[str]
    title_fontsize: float
    lines: Tuple[TextLine, ...]
    fill: str
    border: str
    header_fill: Optional[str] = None
    header_text_color: str = "#1B2430"
    header_height: float = 0.0
    parent_id: Optional[str] = None
    border_style: str = "solid"
    linewidth: float = 1.25
    pad_x: float = 0.08
    pad_y: float = 0.06
    corner_radius: float = 0.06
    center_lines: bool = False

    @property
    def x0(self) -> float:
        return self.x

    @property
    def y0(self) -> float:
        return self.y

    @property
    def x1(self) -> float:
        return self.x + self.w

    @property
    def y1(self) -> float:
        return self.y + self.h

    @property
    def cx(self) -> float:
        return self.x + 0.5 * self.w

    @property
    def cy(self) -> float:
        return self.y + 0.5 * self.h

    @property
    def body_y1(self) -> float:
        return self.y1 - self.header_height


@dataclass(frozen=True)
class ArrowSpec:
    arrow_id: str
    source_id: str
    target_id: str
    points: Tuple[Tuple[float, float], ...]
    color: str = "#1E293B"
    linestyle: str = "solid"
    linewidth: float = 1.45
    parent_id: Optional[str] = None
    head_length: float = 0.10
    head_width: float = 0.065


@dataclass(frozen=True)
class LabelSpec:
    label_id: str
    text: str
    x: float
    y: float
    fontsize: float
    bold: bool = False
    color: str = "#334155"
    ha: str = "center"
    va: str = "center"
    parent_id: Optional[str] = None

    def estimated_bbox(self) -> Tuple[float, float, float, float]:
        w = estimate_text_width(self.text, self.fontsize, self.bold)
        h = self.fontsize * 1.05 / 72.0
        if self.ha == "left":
            x0, x1 = self.x, self.x + w
        elif self.ha == "right":
            x0, x1 = self.x - w, self.x
        else:
            x0, x1 = self.x - 0.5 * w, self.x + 0.5 * w

        if self.va == "bottom":
            y0, y1 = self.y, self.y + h
        elif self.va == "top":
            y0, y1 = self.y - h, self.y
        else:
            y0, y1 = self.y - 0.5 * h, self.y + 0.5 * h
        return (x0, y0, x1, y1)


@dataclass(frozen=True)
class JunctionSpec:
    x: float
    y: float
    color: str
    radius: float = 0.032


@dataclass(frozen=True)
class BlueprintSpec:
    canvas_width: float
    canvas_height: float
    dpi: int
    title: str
    status_badge: str
    notation_line: str
    axial_sublayers: Tuple[str, ...]
    boxes: Tuple[BoxSpec, ...]
    arrows: Tuple[ArrowSpec, ...]
    labels: Tuple[LabelSpec, ...]
    junctions: Tuple[JunctionSpec, ...]

    def box_map(self) -> Dict[str, BoxSpec]:
        return {box.box_id: box for box in self.boxes}

    def all_text_strings(self) -> List[str]:
        texts: List[str] = [self.title, self.status_badge, self.notation_line]
        texts.extend(self.axial_sublayers)
        for box in self.boxes:
            if box.title:
                texts.append(box.title)
            for line in box.lines:
                texts.append(line.text)
        for label in self.labels:
            texts.append(label.text)
        return texts


def build_blueprint_spec() -> BlueprintSpec:
    """Construct the exact geometric & scientific specification for Candidate A."""
    title_text = "Phase 1 Pure-Ocean Candidate A: Spatiotemporal Architecture Blueprint"
    status_badge_text = "PROPOSED BLUEPRINT | UNTRAINED | NO SKILL CLAIM"
    notation_text = (
        "Axis: [B, T, C, Lat, Lon] pre-fold, [B, T, H', W', D] post-fold | "
        "B = batch (omitted in compact tags) | T in {3, 6, 12, 24}, T=3 main | "
        "Pure-ocean SSTa + T300a only"
    )

    boxes: Tuple[BoxSpec, ...] = (
        # ---------------- Header Band (y = 7.52 .. 8.15) ----------------
        BoxSpec(
            box_id="header_band",
            x=0.25,
            y=7.52,
            w=12.30,
            h=0.63,
            title=None,
            title_fontsize=0.0,
            lines=(),
            fill="#F8FAFC",
            border="#CBD5E1",
            linewidth=1.1,
            corner_radius=0.06,
        ),
        BoxSpec(
            box_id="status_badge",
            x=8.42,
            y=7.80,
            w=4.00,
            h=0.28,
            title=None,
            title_fontsize=0.0,
            lines=(
                TextLine(
                    text=status_badge_text,
                    fontsize=7.5,
                    bold=True,
                    color="#92400E",
                    align="center",
                ),
            ),
            fill="#FEF3C7",
            border="#B45309",
            parent_id="header_band",
            linewidth=1.1,
            pad_x=0.08,
            pad_y=0.04,
            corner_radius=0.05,
            center_lines=True,
        ),

        # ---------------- Row 1 (y = 4.78 .. 7.40) ----------------
        BoxSpec(
            box_id="stage1_input",
            x=0.25,
            y=5.44,
            w=2.50,
            h=1.96,
            title="Stage 1: Input Tensor X",
            title_fontsize=8.0,
            lines=(
                TextLine("Shape: [B, T, 2, 24, 72]", 7.3, bold=True, color="#1E3A8A"),
                TextLine("Channels (C=2): SSTa, T300a", 7.2),
                TextLine("Time axis: oldest -> newest", 7.2),
                TextLine("T in {3, 6, 12, 24} months", 7.2),
                TextLine("T=3 matched-window main", 7.1, bold=True, color="#1D4ED8"),
                TextLine("24x72 ocean grid preserved", 7.1, color="#334155"),
                TextLine("through spatiotemporal mix", 7.1, color="#334155"),
            ),
            fill="#EFF6FF",
            border="#1D4ED8",
            header_fill="#DBEAFE",
            header_text_color="#1E3A8A",
            header_height=0.26,
        ),
        BoxSpec(
            box_id="stage2a_cnn",
            x=3.20,
            y=6.49,
            w=3.35,
            h=0.91,
            title="Stage 2a: Local CNN (Shared / T)",
            title_fontsize=7.8,
            lines=(
                TextLine("2x (3x3 Conv, stride 1) -> [B, T, 8, 24, 72]", 7.1, bold=True, color="#155E75"),
                TextLine("Circular Lon / non-circular Lat padding", 7.1),
                TextLine("Shared weights across T, same 24x72 cell", 7.0, color="#334155"),
            ),
            fill="#ECFEFF",
            border="#0E7490",
            header_fill="#CFFAFE",
            header_text_color="#155E75",
            header_height=0.24,
        ),
        BoxSpec(
            box_id="stage2b_fno",
            x=3.20,
            y=5.44,
            w=3.35,
            h=0.91,
            title="Stage 2b: Full-Domain FNO (Shared / T)",
            title_fontsize=7.8,
            lines=(
                TextLine("2x low-freq spectral mix + 1x1 bypass", 7.1, bold=True, color="#312E81"),
                TextLine("Output: [B, T, 8, 24, 72] (same cell)", 7.1),
                TextLine("Zero-pad Lat / periodic Lon (shared / T)", 7.0, color="#334155"),
            ),
            fill="#EEF2FF",
            border="#4338CA",
            header_fill="#E0E7FF",
            header_text_color="#312E81",
            header_height=0.24,
        ),
        BoxSpec(
            box_id="stage3_fusion",
            x=7.00,
            y=5.44,
            w=2.60,
            h=1.96,
            title="Stage 3: Same-Cell Fusion",
            title_fontsize=8.0,
            lines=(
                TextLine("Aligned month & 24x72 cell:", 7.1, color="#334155"),
                TextLine("C = concat(CNN, FNO)", 7.3, bold=True, color="#14532D"),
                TextLine("Shape: [B, T, 16, 24, 72]", 7.2),
                TextLine("Pointwise residual mixing:", 7.1, color="#334155"),
                TextLine("Z = C + SiLU(Conv1x1(C))", 7.3, bold=True, color="#14532D"),
                TextLine("Output: [B, T, 16, 24, 72]", 7.2),
                TextLine("Spatial grid fully intact", 7.1, color="#334155"),
            ),
            fill="#F0FDF4",
            border="#15803D",
            header_fill="#DCFCE7",
            header_text_color="#14532D",
            header_height=0.26,
        ),
        BoxSpec(
            box_id="stage4_concat",
            x=10.00,
            y=5.44,
            w=2.55,
            h=1.96,
            title="Stage 4: Pre-Fold Concat",
            title_fontsize=8.0,
            lines=(
                TextLine("Concat Z + direct bypass:", 7.1, color="#334155"),
                TextLine("concat(Z, X, \u0394X)", 7.4, bold=True, color="#065F46"),
                TextLine("Z(16) + X(2) + \u0394X(2) = 20 ch", 7.1),
                TextLine("Output: [B, T, 20, 24, 72]", 7.3, bold=True, color="#065F46"),
                TextLine("Direct raw & diff injection", 7.1, color="#334155"),
                TextLine("No early global mean", 7.1, bold=True, color="#991B1B"),
                TextLine("No 1-vector collapse", 7.1, bold=True, color="#991B1B"),
            ),
            fill="#ECFDF5",
            border="#047857",
            header_fill="#D1FAE5",
            header_text_color="#065F46",
            header_height=0.26,
        ),
        BoxSpec(
            box_id="stage4_bypass",
            x=3.20,
            y=4.78,
            w=6.40,
            h=0.52,
            title=None,
            title_fontsize=0.0,
            lines=(
                TextLine(
                    "Direct Bypass (Around CNN/FNO/Fusion): Raw X (2 ch) + Backward Diff \u0394X (2 ch)",
                    7.3,
                    bold=True,
                    color="#92400E",
                    align="center",
                ),
                TextLine(
                    "Within-window backward monthly diff (t=0 set to 0) | Output [B, T, 4, 24, 72] -> Stage 4",
                    7.0,
                    color="#78350F",
                    align="center",
                ),
            ),
            fill="#FFFBEB",
            border="#B45309",
            linewidth=1.25,
            pad_x=0.10,
            pad_y=0.06,
            corner_radius=0.06,
            center_lines=True,
        ),

        # ---------------- Row 2 (y = 1.70 .. 4.34) ----------------
        BoxSpec(
            box_id="stage5_fold",
            x=0.25,
            y=2.26,
            w=2.20,
            h=2.08,
            title="Stage 5: 2x2 Rearrange",
            title_fontsize=7.9,
            lines=(
                TextLine("2x2 Space-to-Depth Fold", 7.1, bold=True, color="#4C1D95"),
                TextLine("(Pixel Unshuffle, exact reshape)", 7.0, color="#334155"),
                TextLine("[B, T, 20, 24, 72]", 7.1),
                TextLine("-> [B, T, 12, 36, 80]", 7.3, bold=True, color="#4C1D95"),
                TextLine("No dim-reducing linear proj", 7.0, color="#334155"),
                TextLine("432 spatial tokens / month", 7.1, bold=True, color="#5B21B6"),
                TextLine("12x36=432, D=20x2x2=80", 7.0, color="#334155"),
                TextLine("T=3: 1,296 | T=24: 10,368", 7.0, bold=True, color="#4C1D95"),
            ),
            fill="#F5F3FF",
            border="#6D28D9",
            header_fill="#EDE9FE",
            header_text_color="#4C1D95",
            header_height=0.26,
        ),
        BoxSpec(
            box_id="stage6_metadata",
            x=2.77,
            y=2.26,
            w=2.45,
            h=2.08,
            title="Stage 6: Metadata Cond.",
            title_fontsize=7.9,
            lines=(
                TextLine("Additive embeddings:", 7.2, bold=True, color="#1E293B"),
                TextLine("- Spatial pos (lat / lon)", 7.1),
                TextLine("- Relative month order", 7.1),
                TextLine("- Calendar phase (month)", 7.1),
                TextLine("- Input missingness flags", 7.1),
                TextLine("Unchanged: [B,T,12,36,80]", 7.1, bold=True, color="#0F172A"),
                TextLine("Metadata only: no added", 7.0, bold=True, color="#0F766E"),
                TextLine("physical variables/sources", 7.0, color="#0F766E"),
            ),
            fill="#F8FAFC",
            border="#475569",
            header_fill="#E2E8F0",
            header_text_color="#1E293B",
            header_height=0.26,
        ),
        BoxSpec(
            box_id="stage6_ocean_mask",
            x=2.77,
            y=1.70,
            w=2.45,
            h=0.38,
            title=None,
            title_fontsize=0.0,
            lines=(
                TextLine(
                    "Valid Ocean Mask (Separate)",
                    7.1,
                    bold=True,
                    color="#0F766E",
                    align="center",
                ),
                TextLine(
                    "Derived solely from SSTa/T300a",
                    6.8,
                    color="#115E59",
                    align="center",
                ),
            ),
            fill="#F0FDFA",
            border="#0F766E",
            border_style="dashed",
            linewidth=1.25,
            pad_x=0.06,
            pad_y=0.04,
            corner_radius=0.05,
            center_lines=True,
        ),
        BoxSpec(
            box_id="stage7_axial",
            x=5.54,
            y=2.26,
            w=3.76,
            h=2.08,
            title="Stage 7: Axial Spatiotemporal Transformer",
            title_fontsize=8.0,
            lines=(),
            fill="#EFF6FF",
            border="#1E3A8A",
            header_fill="#1E3A8A",
            header_text_color="#FFFFFF",
            header_height=0.26,
            linewidth=1.45,
        ),
        BoxSpec(
            box_id="stage7_sub1_temporal",
            x=5.68,
            y=3.62,
            w=3.48,
            h=0.22,
            title=None,
            title_fontsize=0.0,
            lines=(
                TextLine(
                    AXIAL_SUBLAYER_SEQUENCE[0],
                    6.9,
                    bold=True,
                    color="#1E3A8A",
                    align="center",
                ),
            ),
            fill="#FFFFFF",
            border="#3B82F6",
            parent_id="stage7_axial",
            linewidth=1.0,
            pad_x=0.06,
            pad_y=0.03,
            corner_radius=0.04,
            center_lines=True,
        ),
        BoxSpec(
            box_id="stage7_sub2_lon",
            x=5.68,
            y=3.34,
            w=3.48,
            h=0.22,
            title=None,
            title_fontsize=0.0,
            lines=(
                TextLine(
                    AXIAL_SUBLAYER_SEQUENCE[1],
                    6.9,
                    bold=True,
                    color="#1E3A8A",
                    align="center",
                ),
            ),
            fill="#FFFFFF",
            border="#3B82F6",
            parent_id="stage7_axial",
            linewidth=1.0,
            pad_x=0.06,
            pad_y=0.03,
            corner_radius=0.04,
            center_lines=True,
        ),
        BoxSpec(
            box_id="stage7_sub3_lat",
            x=5.68,
            y=3.06,
            w=3.48,
            h=0.22,
            title=None,
            title_fontsize=0.0,
            lines=(
                TextLine(
                    AXIAL_SUBLAYER_SEQUENCE[2],
                    6.9,
                    bold=True,
                    color="#1E3A8A",
                    align="center",
                ),
            ),
            fill="#FFFFFF",
            border="#3B82F6",
            parent_id="stage7_axial",
            linewidth=1.0,
            pad_x=0.06,
            pad_y=0.03,
            corner_radius=0.04,
            center_lines=True,
        ),
        BoxSpec(
            box_id="stage7_sub4_ffn",
            x=5.68,
            y=2.78,
            w=3.48,
            h=0.22,
            title=None,
            title_fontsize=0.0,
            lines=(
                TextLine(
                    AXIAL_SUBLAYER_SEQUENCE[3],
                    6.9,
                    bold=True,
                    color="#1E3A8A",
                    align="center",
                ),
            ),
            fill="#FFFFFF",
            border="#3B82F6",
            parent_id="stage7_axial",
            linewidth=1.0,
            pad_x=0.06,
            pad_y=0.03,
            corner_radius=0.04,
            center_lines=True,
        ),
        BoxSpec(
            box_id="stage8_queries",
            x=9.62,
            y=3.92,
            w=2.93,
            h=0.42,
            title=None,
            title_fontsize=0.0,
            lines=(
                TextLine(
                    "Queries Q: 22 Lead & Target-Month",
                    7.2,
                    bold=True,
                    color="#9A3412",
                    align="center",
                ),
                TextLine(
                    "Shape: [B, 22, 80] -> Cross-Attn Q",
                    7.0,
                    color="#7C2D12",
                    align="center",
                ),
            ),
            fill="#FEF2F2",
            border="#B91C1C",
            linewidth=1.15,
            pad_x=0.08,
            pad_y=0.04,
            corner_radius=0.05,
            center_lines=True,
        ),
        BoxSpec(
            box_id="stage8_readout",
            x=9.62,
            y=2.26,
            w=2.93,
            h=1.48,
            title="Stage 8: 22-Lead Readout & Head",
            title_fontsize=7.8,
            lines=(
                TextLine("Cross-Attn (Q: 22, K/V: 432T)", 7.1, bold=True, color="#9A3412"),
                TextLine("Readout -> [B, 22, 80]", 7.0),
                TextLine("Shared Scalar Head -> [B, 22]", 7.1, bold=True, color="#9A3412"),
                TextLine("Overlapping 3-mo mean Ni\u00f1o3.4 (L=2..23)", 7.0),
                TextLine("264 main cells (12 seasons)", 7.0, color="#334155"),
                TextLine("L=1 (2-mo target) separate", 7.0, color="#334155"),
            ),
            fill="#FFF7ED",
            border="#C2410C",
            header_fill="#FFEDD5",
            header_text_color="#9A3412",
            header_height=0.25,
        ),

        # ---------------- Row 3: Contrast & Protocol (y = 0.18 .. 1.52) ----------------
        BoxSpec(
            box_id="row3_contrast",
            x=0.25,
            y=0.18,
            w=6.10,
            h=1.34,
            title="T=3 Matched-Window Token Contrast (Preserved Spatial Grid vs Legacy Collapse)",
            title_fontsize=7.7,
            lines=(),
            fill="#F8FAFC",
            border="#334155",
            header_fill="#E2E8F0",
            header_text_color="#0F172A",
            header_height=0.25,
        ),
        BoxSpec(
            box_id="contrast_legacy",
            x=0.38,
            y=0.28,
            w=2.62,
            h=0.90,
            title=None,
            title_fontsize=0.0,
            lines=(
                TextLine("Legacy 3-Token Compression", 7.2, bold=True, color="#991B1B"),
                TextLine("1 token / month (whole field)", 7.0, color="#7F1D1D"),
                TextLine("T=3 -> 3 tokens total", 7.1, bold=True, color="#991B1B"),
                TextLine("Early spatial collapse before attn", 6.9, color="#7F1D1D"),
            ),
            fill="#FEF2F2",
            border="#DC2626",
            parent_id="row3_contrast",
            linewidth=1.05,
            pad_x=0.09,
            pad_y=0.06,
            corner_radius=0.05,
        ),
        BoxSpec(
            box_id="contrast_cand_a",
            x=3.26,
            y=0.28,
            w=2.96,
            h=0.90,
            title=None,
            title_fontsize=0.0,
            lines=(
                TextLine("Candidate A (432 Tokens / Month)", 7.2, bold=True, color="#14532D"),
                TextLine("12 x 36 spatial patches / month", 7.0, color="#166534"),
                TextLine("T=3 -> 1,296 | T=24 -> 10,368", 7.1, bold=True, color="#14532D"),
                TextLine("All 432T K, V into Cross-Attention", 6.9, color="#166534"),
            ),
            fill="#F0FDF4",
            border="#16A34A",
            parent_id="row3_contrast",
            linewidth=1.05,
            pad_x=0.09,
            pad_y=0.06,
            corner_radius=0.05,
        ),
        BoxSpec(
            box_id="row3_protocol",
            x=6.60,
            y=0.18,
            w=5.95,
            h=1.34,
            title="Protocol & Scope Boundaries (Phase 1 Pure-Ocean Candidate A)",
            title_fontsize=7.7,
            lines=(
                TextLine(
                    "- Status: Non-unique proposed blueprint, untrained, unverified, no skill claim",
                    7.1,
                    bold=True,
                    color="#92400E",
                ),
                TextLine(
                    "- Inputs: Pure-ocean SSTa + T300a anomalies only (24x72 grid, oldest to newest)",
                    7.0,
                ),
                TextLine(
                    "- Metadata only: masks, calendar phase, month order, lat/lon add zero physical sources",
                    7.0,
                ),
                TextLine(
                    "- Exclusions: no external forecasts, no extra index modes, no extra supervision",
                    7.0,
                ),
                TextLine(
                    "- Targets: 264 main cells (overlapping 3-mo Ni\u00f1o3.4, L=2..23, 12 seasons), L=1 2-mo separate",
                    7.0,
                ),
            ),
            fill="#FFFBEB",
            border="#92400E",
            header_fill="#FEF3C7",
            header_text_color="#78350F",
            header_height=0.25,
        ),
    )

    arrows: Tuple[ArrowSpec, ...] = (
        # Row 1 main flow
        ArrowSpec(
            arrow_id="arr_1_to_2a",
            source_id="stage1_input",
            target_id="stage2a_cnn",
            points=((2.75, 6.42), (2.975, 6.42), (2.975, 6.945), (3.20, 6.945)),
        ),
        ArrowSpec(
            arrow_id="arr_1_to_2b",
            source_id="stage1_input",
            target_id="stage2b_fno",
            points=((2.75, 6.42), (2.975, 6.42), (2.975, 5.895), (3.20, 5.895)),
        ),
        ArrowSpec(
            arrow_id="arr_2a_to_3",
            source_id="stage2a_cnn",
            target_id="stage3_fusion",
            points=((6.55, 6.945), (6.775, 6.945), (6.775, 6.42), (7.00, 6.42)),
        ),
        ArrowSpec(
            arrow_id="arr_2b_to_3",
            source_id="stage2b_fno",
            target_id="stage3_fusion",
            points=((6.55, 5.895), (6.775, 5.895), (6.775, 6.42), (7.00, 6.42)),
        ),
        ArrowSpec(
            arrow_id="arr_3_to_4",
            source_id="stage3_fusion",
            target_id="stage4_concat",
            points=((9.60, 6.42), (10.00, 6.42)),
        ),
        # Raw X + backward diff bypass rail
        ArrowSpec(
            arrow_id="arr_1_to_bypass",
            source_id="stage1_input",
            target_id="stage4_bypass",
            points=((1.50, 5.44), (1.50, 5.04), (3.20, 5.04)),
            color="#B45309",
            linewidth=1.4,
        ),
        ArrowSpec(
            arrow_id="arr_bypass_to_4",
            source_id="stage4_bypass",
            target_id="stage4_concat",
            points=((9.60, 5.04), (10.75, 5.04), (10.75, 5.44)),
            color="#B45309",
            linewidth=1.4,
        ),
        # Row 1 -> Row 2 clean transition corridor wrap-around
        ArrowSpec(
            arrow_id="arr_4_to_5",
            source_id="stage4_concat",
            target_id="stage5_fold",
            points=((11.80, 5.44), (11.80, 4.50), (1.35, 4.50), (1.35, 4.34)),
            color="#047857",
            linewidth=1.55,
        ),
        # Row 2 main flow
        ArrowSpec(
            arrow_id="arr_5_to_6",
            source_id="stage5_fold",
            target_id="stage6_metadata",
            points=((2.45, 3.30), (2.77, 3.30)),
        ),
        ArrowSpec(
            arrow_id="arr_6_to_7",
            source_id="stage6_metadata",
            target_id="stage7_axial",
            points=((5.22, 3.30), (5.54, 3.30)),
        ),
        ArrowSpec(
            arrow_id="arr_7_to_8",
            source_id="stage7_axial",
            target_id="stage8_readout",
            points=((9.30, 3.00), (9.62, 3.00)),
        ),
        ArrowSpec(
            arrow_id="arr_q_to_8",
            source_id="stage8_queries",
            target_id="stage8_readout",
            points=((11.085, 3.92), (11.085, 3.74)),
            color="#B91C1C",
            linewidth=1.35,
            head_length=0.075,
            head_width=0.055,
        ),
        # Valid Ocean Mask dashed path (independent input-derived metadata)
        ArrowSpec(
            arrow_id="arr_mask_to_6",
            source_id="stage6_ocean_mask",
            target_id="stage6_metadata",
            points=((4.00, 2.08), (4.00, 2.26)),
            color="#0F766E",
            linestyle="dashed",
            linewidth=1.3,
            head_length=0.075,
            head_width=0.055,
        ),
        ArrowSpec(
            arrow_id="arr_mask_to_7",
            source_id="stage6_ocean_mask",
            target_id="stage7_axial",
            points=((5.22, 1.89), (7.42, 1.89), (7.42, 2.26)),
            color="#0F766E",
            linestyle="dashed",
            linewidth=1.3,
        ),
        ArrowSpec(
            arrow_id="arr_mask_to_8",
            source_id="stage6_ocean_mask",
            target_id="stage8_readout",
            points=((5.22, 1.89), (11.085, 1.89), (11.085, 2.26)),
            color="#0F766E",
            linestyle="dashed",
            linewidth=1.3,
        ),
        # Internal ordered Axial Transformer connectors
        ArrowSpec(
            arrow_id="arr_axial_1_to_2",
            source_id="stage7_sub1_temporal",
            target_id="stage7_sub2_lon",
            points=((7.42, 3.62), (7.42, 3.56)),
            color="#2563EB",
            linewidth=1.1,
            parent_id="stage7_axial",
            head_length=0.036,
            head_width=0.040,
        ),
        ArrowSpec(
            arrow_id="arr_axial_2_to_3",
            source_id="stage7_sub2_lon",
            target_id="stage7_sub3_lat",
            points=((7.42, 3.34), (7.42, 3.28)),
            color="#2563EB",
            linewidth=1.1,
            parent_id="stage7_axial",
            head_length=0.036,
            head_width=0.040,
        ),
        ArrowSpec(
            arrow_id="arr_axial_3_to_4",
            source_id="stage7_sub3_lat",
            target_id="stage7_sub4_ffn",
            points=((7.42, 3.06), (7.42, 3.00)),
            color="#2563EB",
            linewidth=1.1,
            parent_id="stage7_axial",
            head_length=0.036,
            head_width=0.040,
        ),
    )

    labels: Tuple[LabelSpec, ...] = (
        # Header title & notation legend inside header_band
        LabelSpec(
            label_id="header_title",
            text=title_text,
            x=0.40,
            y=7.94,
            fontsize=11.6,
            bold=True,
            color="#0F172A",
            ha="left",
            va="center",
            parent_id="header_band",
        ),
        LabelSpec(
            label_id="header_notation",
            text=notation_text,
            x=0.40,
            y=7.65,
            fontsize=7.3,
            bold=False,
            color="#334155",
            ha="left",
            va="center",
            parent_id="header_band",
        ),
        # Stage 7 internal config & output notes
        LabelSpec(
            label_id="stage7_config",
            text="2x Pre-LN Residual Blocks | 4 Heads | d=80 (d_head=20)",
            x=7.42,
            y=3.96,
            fontsize=6.9,
            bold=True,
            color="#1E3A8A",
            ha="center",
            va="center",
            parent_id="stage7_axial",
        ),
        LabelSpec(
            label_id="stage7_note1",
            text="No pre-attn global pooling, no last-frame-only slice",
            x=7.42,
            y=2.66,
            fontsize=6.7,
            bold=False,
            color="#334155",
            ha="center",
            va="center",
            parent_id="stage7_axial",
        ),
        LabelSpec(
            label_id="stage7_note2",
            text="Not applied to 3 concatenated whole-field vectors",
            x=7.42,
            y=2.51,
            fontsize=6.7,
            bold=False,
            color="#334155",
            ha="center",
            va="center",
            parent_id="stage7_axial",
        ),
        LabelSpec(
            label_id="stage7_note3",
            text="K, V: all 432T [B, 432T, 80] (1,296 T=3 | 10,368 T=24)",
            x=7.42,
            y=2.36,
            fontsize=6.7,
            bold=True,
            color="#1E3A8A",
            ha="center",
            va="center",
            parent_id="stage7_axial",
        ),
        # Row 3 contrast 'vs' divider inside row3_contrast
        LabelSpec(
            label_id="contrast_vs",
            text="vs",
            x=3.13,
            y=0.73,
            fontsize=8.0,
            bold=True,
            color="#475569",
            ha="center",
            va="center",
            parent_id="row3_contrast",
        ),
        # Arrow annotations in clean white corridors
        LabelSpec(
            label_id="lbl_bypass_raw",
            text="Raw X",
            x=2.35,
            y=5.20,
            fontsize=6.8,
            bold=True,
            color="#92400E",
            ha="center",
            va="center",
        ),
        LabelSpec(
            label_id="lbl_corridor_flow",
            text="Pre-fold [B, T, 20, 24, 72] -> 2x2 Rearrangement",
            x=6.40,
            y=4.64,
            fontsize=7.0,
            bold=True,
            color="#047857",
            ha="center",
            va="center",
        ),
        LabelSpec(
            label_id="lbl_kv_arrow",
            text="K,V",
            x=9.46,
            y=3.14,
            fontsize=6.7,
            bold=True,
            color="#1E3A8A",
            ha="center",
            va="center",
        ),
        LabelSpec(
            label_id="lbl_ocean_mask_bus",
            text="Valid Ocean Mask -> Axial Attn & Readout",
            x=9.25,
            y=2.07,
            fontsize=6.8,
            bold=True,
            color="#0F766E",
            ha="center",
            va="center",
        ),
    )

    junctions: Tuple[JunctionSpec, ...] = (
        JunctionSpec(x=2.975, y=6.42, color="#1E293B"),
        JunctionSpec(x=6.775, y=6.42, color="#1E293B"),
        JunctionSpec(x=7.42, y=1.89, color="#0F766E"),
    )

    return BlueprintSpec(
        canvas_width=FIG_WIDTH,
        canvas_height=FIG_HEIGHT,
        dpi=FIG_DPI,
        title=BLUEPRINT_TITLE,
        status_badge=status_badge_text,
        notation_line=notation_text,
        axial_sublayers=AXIAL_SUBLAYER_SEQUENCE,
        boxes=boxes,
        arrows=arrows,
        labels=labels,
        junctions=junctions,
    )


# ---------------------------------------------------------------------------
# Text Hygiene, Output Safety & Exact Geometric Validation (Pure Stdlib)
# ---------------------------------------------------------------------------

def check_text_hygiene(texts: Iterable[str]) -> List[str]:
    """Validate rendered strings against semicolon, CJK, forbidden-term, and path rules."""
    violations: List[str] = []
    for idx, text in enumerate(texts):
        if ";" in text:
            violations.append(f"Item {idx} contains forbidden semicolon: {text!r}")
        if _CJK_PATTERN.search(text):
            violations.append(f"Item {idx} contains CJK characters: {text!r}")
        if _FORBIDDEN_TERM_PATTERN.search(text):
            violations.append(f"Item {idx} contains forbidden reference term: {text!r}")
        for pat in _FORBIDDEN_PATH_PATTERNS:
            if pat.search(text):
                violations.append(f"Item {idx} matches forbidden path pattern: {text!r}")
                break
    return violations


def validate_output_dir(out_dir: Union[str, Path]) -> Path:
    """Refuse any existing file, symlink, or directory (empty or non-empty)."""
    path = Path(out_dir)
    if path.exists() or path.is_symlink():
        label = path.name or "output path"
        raise FileExistsError(
            f"Refusing to overwrite existing output path: {label}"
        )
    return path


def _rects_overlap(
    a: Tuple[float, float, float, float],
    b: Tuple[float, float, float, float],
    eps: float = 1e-4,
) -> bool:
    ax0, ay0, ax1, ay1 = a
    bx0, by0, bx1, by1 = b
    return (ax0 < bx1 - eps) and (ax1 > bx0 + eps) and (ay0 < by1 - eps) and (ay1 > by0 + eps)


def _segment_intersects_aabb(
    p0: Tuple[float, float],
    p1: Tuple[float, float],
    rect: Tuple[float, float, float, float],
    shrink: float = 1e-4,
) -> bool:
    """Exact Liang-Barsky test for line segment intersecting a shrunk AABB interior."""
    x0, y0 = p0
    x1, y1 = p1
    rx0, ry0, rx1, ry1 = rect
    rx0 += shrink
    ry0 += shrink
    rx1 -= shrink
    ry1 -= shrink
    if rx0 >= rx1 or ry0 >= ry1:
        return False

    dx = x1 - x0
    dy = y1 - y0
    t0, t1 = 0.0, 1.0
    for p, q in (
        (-dx, x0 - rx0),
        (dx, rx1 - x0),
        (-dy, y0 - ry0),
        (dy, ry1 - y0),
    ):
        if abs(p) < 1e-12:
            if q < 0.0:
                return False
        else:
            t = q / p
            if p < 0.0:
                if t > t1:
                    return False
                if t > t0:
                    t0 = t
            else:
                if t < t0:
                    return False
                if t < t1:
                    t1 = t
    return t0 <= t1


def _point_on_box_boundary(
    pt: Tuple[float, float],
    box: BoxSpec,
    tol: float = 1e-3,
) -> bool:
    x, y = pt
    on_vertical = (abs(x - box.x0) <= tol or abs(x - box.x1) <= tol) and (
        box.y0 - tol <= y <= box.y1 + tol
    )
    on_horizontal = (abs(y - box.y0) <= tol or abs(y - box.y1) <= tol) and (
        box.x0 - tol <= x <= box.x1 + tol
    )
    return on_vertical or on_horizontal


def validate_geometry(spec: BlueprintSpec) -> List[str]:
    """Run exhaustive pure-stdlib checks on canvas bounds, overlaps, arrows, labels, and text fit."""
    errors: List[str] = []
    if not (math.isclose(spec.canvas_width, FIG_WIDTH) and math.isclose(spec.canvas_height, FIG_HEIGHT)):
        errors.append(
            f"Canvas must be ({FIG_WIDTH}, {FIG_HEIGHT}), got ({spec.canvas_width}, {spec.canvas_height})"
        )

    bmap = spec.box_map()
    if len(bmap) != len(spec.boxes):
        errors.append("Duplicate box_id detected in BlueprintSpec")

    # 1. Bounds & positive dimensions
    margin = 0.10
    for box in spec.boxes:
        if box.w <= 0.0 or box.h <= 0.0:
            errors.append(f"Box {box.box_id} has non-positive dimensions ({box.w}, {box.h})")
        if (
            box.x0 < margin
            or box.x1 > spec.canvas_width - margin
            or box.y0 < margin
            or box.y1 > spec.canvas_height - margin
        ):
            errors.append(f"Box {box.box_id} exceeds canvas margins")

    # 2. Pairwise non-overlap of top-level boxes
    top_boxes = [b for b in spec.boxes if b.parent_id is None]
    for i in range(len(top_boxes)):
        for j in range(i + 1, len(top_boxes)):
            a, b = top_boxes[i], top_boxes[j]
            if _rects_overlap((a.x0, a.y0, a.x1, a.y1), (b.x0, b.y0, b.x1, b.y1)):
                errors.append(f"Top-level boxes overlap: {a.box_id} and {b.box_id}")

    # 3. Child containment & sibling non-overlap
    children_by_parent: Dict[str, List[BoxSpec]] = {}
    for box in spec.boxes:
        if box.parent_id is not None:
            parent = bmap.get(box.parent_id)
            if parent is None:
                errors.append(f"Box {box.box_id} references unknown parent {box.parent_id}")
                continue
            if (
                box.x0 < parent.x0 + 0.02
                or box.x1 > parent.x1 - 0.02
                or box.y0 < parent.y0 + 0.02
                or box.y1 > parent.body_y1 - 0.02
            ):
                errors.append(
                    f"Child box {box.box_id} is not strictly contained inside {parent.box_id} body"
                )
            children_by_parent.setdefault(box.parent_id, []).append(box)

    for parent_id, kids in children_by_parent.items():
        for i in range(len(kids)):
            for j in range(i + 1, len(kids)):
                a, b = kids[i], kids[j]
                if _rects_overlap((a.x0, a.y0, a.x1, a.y1), (b.x0, b.y0, b.x1, b.y1)):
                    errors.append(
                        f"Sibling child boxes overlap in {parent_id}: {a.box_id} and {b.box_id}"
                    )

    # 4. Arrow validation: bounds, endpoints, and zero interior penetration of boxes
    for arrow in spec.arrows:
        if len(arrow.points) < 2:
            errors.append(f"Arrow {arrow.arrow_id} has fewer than 2 waypoints")
            continue
        if arrow.source_id not in bmap or arrow.target_id not in bmap:
            errors.append(f"Arrow {arrow.arrow_id} references missing source/target box")
            continue

        for px, py in arrow.points:
            if not (0.0 <= px <= spec.canvas_width and 0.0 <= py <= spec.canvas_height):
                errors.append(f"Arrow {arrow.arrow_id} waypoint ({px}, {py}) out of canvas")

        src = bmap[arrow.source_id]
        dst = bmap[arrow.target_id]
        if not _point_on_box_boundary(arrow.points[0], src):
            errors.append(f"Arrow {arrow.arrow_id} start point not on source {src.box_id} boundary")
        if not _point_on_box_boundary(arrow.points[-1], dst):
            errors.append(f"Arrow {arrow.arrow_id} end point not on target {dst.box_id} boundary")

        for seg_idx in range(len(arrow.points) - 1):
            p0 = arrow.points[seg_idx]
            p1 = arrow.points[seg_idx + 1]
            for box in spec.boxes:
                if arrow.parent_id is not None and box.box_id == arrow.parent_id:
                    continue
                if _segment_intersects_aabb(p0, p1, (box.x0, box.y0, box.x1, box.y1)):
                    errors.append(
                        f"Arrow {arrow.arrow_id} segment {seg_idx} penetrates box {box.box_id}"
                    )

    # 5. Label validation: canvas bounds, box non-collision, arrow non-collision
    label_bboxes: List[Tuple[LabelSpec, Tuple[float, float, float, float]]] = []
    for label in spec.labels:
        lrect = label.estimated_bbox()
        label_bboxes.append((label, lrect))
        lx0, ly0, lx1, ly1 = lrect
        if lx0 < 0.05 or lx1 > spec.canvas_width - 0.05 or ly0 < 0.05 or ly1 > spec.canvas_height - 0.05:
            errors.append(f"Label {label.label_id} exceeds canvas bounds")

        if label.parent_id is not None:
            parent = bmap.get(label.parent_id)
            if parent is None:
                errors.append(f"Label {label.label_id} references unknown parent {label.parent_id}")
            elif (
                lx0 < parent.x0 + 0.02
                or lx1 > parent.x1 - 0.02
                or ly0 < parent.y0 + 0.01
                or ly1 > parent.body_y1 - 0.01
            ):
                errors.append(
                    f"Label {label.label_id} is not contained inside parent {label.parent_id}"
                )

        for box in spec.boxes:
            if label.parent_id is not None and box.box_id == label.parent_id:
                continue
            if _rects_overlap(lrect, (box.x0, box.y0, box.x1, box.y1), eps=0.0):
                errors.append(f"Label {label.label_id} collides with box {box.box_id}")

        for arrow in spec.arrows:
            for seg_idx in range(len(arrow.points) - 1):
                if _segment_intersects_aabb(
                    arrow.points[seg_idx],
                    arrow.points[seg_idx + 1],
                    lrect,
                    shrink=0.0,
                ):
                    errors.append(
                        f"Label {label.label_id} collides with arrow {arrow.arrow_id}"
                    )

    for i in range(len(label_bboxes)):
        for j in range(i + 1, len(label_bboxes)):
            la, ra = label_bboxes[i]
            lb, rb = label_bboxes[j]
            if _rects_overlap(ra, rb, eps=0.0):
                errors.append(f"Labels collide: {la.label_id} and {lb.label_id}")

    # 6. Conservative text-fit inside every box
    for box in spec.boxes:
        usable_w = box.w - 2.0 * box.pad_x
        if box.title:
            tw = estimate_text_width(box.title, box.title_fontsize, bold=True)
            if tw > usable_w + 0.02:
                errors.append(
                    f"Box {box.box_id} title overflows width ({tw:.3f} > {usable_w:.3f})"
                )
            th = box.title_fontsize * 1.15 / 72.0
            if box.header_height > 0.0 and th > box.header_height:
                errors.append(
                    f"Box {box.box_id} title overflows header height ({th:.3f} > {box.header_height:.3f})"
                )

        usable_h = (box.h - box.header_height) - 2.0 * box.pad_y
        total_lines_h = 0.0
        for line in box.lines:
            lw = estimate_text_width(line.text, line.fontsize, bold=line.bold)
            if lw > usable_w + 0.02:
                errors.append(
                    f"Box {box.box_id} line {line.text!r} overflows width ({lw:.3f} > {usable_w:.3f})"
                )
            total_lines_h += estimate_line_height(line.fontsize)
        if box.lines and total_lines_h > usable_h + 0.03:
            errors.append(
                f"Box {box.box_id} text lines overflow height ({total_lines_h:.3f} > {usable_h:.3f})"
            )

    return errors


def assert_svg_clean(svg_text: str) -> None:
    """Assert serialized SVG parses as XML and contains no paths, CJK, forbidden terms, or text semicolons."""
    for pat in _FORBIDDEN_PATH_PATTERNS:
        if pat.search(svg_text):
            raise ValueError("Rendered SVG contains a forbidden filesystem/absolute path pattern")
    if _CJK_PATTERN.search(svg_text):
        raise ValueError("Rendered SVG contains forbidden CJK characters")
    if _FORBIDDEN_TERM_PATTERN.search(svg_text):
        raise ValueError("Rendered SVG contains forbidden reference term")

    root = ET.fromstring(svg_text)
    if not root.tag.endswith("svg"):
        raise ValueError(f"Expected <svg> root element, got {root.tag!r}")

    for elem in root.iter():
        if elem.tag.endswith("text") or elem.tag.endswith("tspan"):
            content = "".join(elem.itertext())
            if ";" in content:
                raise ValueError(f"Rendered SVG text element contains semicolon: {content!r}")


# ---------------------------------------------------------------------------
# Lazy Matplotlib Rendering (Agg Backend) & Atomic Output
# ---------------------------------------------------------------------------

def _atomic_write_bytes(target: Path, data: bytes) -> None:
    fd, tmp_name = tempfile.mkstemp(prefix=".tmp_", suffix=target.suffix, dir=str(target.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(str(tmp_path), str(target))
    except Exception:
        try:
            tmp_path.unlink()
        except OSError:
            pass
        raise


def _draw_box(ax: object, box: BoxSpec, patches_mod: object) -> None:
    FancyBboxPatch = patches_mod.FancyBboxPatch  # type: ignore[attr-defined]
    Rectangle = patches_mod.Rectangle  # type: ignore[attr-defined]

    ls = "--" if box.border_style == "dashed" else "-"
    z_base = 2 if box.parent_id is None else 4

    outer = FancyBboxPatch(
        (box.x, box.y),
        box.w,
        box.h,
        boxstyle=f"round,pad=0.0,rounding_size={box.corner_radius}",
        mutation_aspect=1.0,
        facecolor=box.fill,
        edgecolor="none",
        zorder=z_base,
    )
    ax.add_patch(outer)  # type: ignore[attr-defined]

    if box.header_fill and box.header_height > 0.0:
        header_rect = Rectangle(
            (box.x, box.body_y1),
            box.w,
            box.header_height,
            facecolor=box.header_fill,
            edgecolor="none",
            zorder=z_base + 0.2,
        )
        ax.add_patch(header_rect)  # type: ignore[attr-defined]
        header_rect.set_clip_path(outer)
        ax.plot(  # type: ignore[attr-defined]
            [box.x, box.x1],
            [box.body_y1, box.body_y1],
            color=box.border,
            linewidth=max(0.8, box.linewidth * 0.7),
            zorder=z_base + 0.4,
        )

    border_patch = FancyBboxPatch(
        (box.x, box.y),
        box.w,
        box.h,
        boxstyle=f"round,pad=0.0,rounding_size={box.corner_radius}",
        mutation_aspect=1.0,
        facecolor="none",
        edgecolor=box.border,
        linestyle=ls,
        linewidth=box.linewidth,
        zorder=z_base + 0.5,
    )
    ax.add_patch(border_patch)  # type: ignore[attr-defined]

    if box.title:
        title_y = box.body_y1 + 0.5 * box.header_height
        ax.text(  # type: ignore[attr-defined]
            box.cx,
            title_y,
            box.title,
            fontsize=box.title_fontsize,
            fontweight="bold",
            color=box.header_text_color,
            ha="center",
            va="center",
            zorder=z_base + 1.0,
        )

    if box.lines:
        heights = [estimate_line_height(line.fontsize) for line in box.lines]
        total_h = sum(heights)
        body_h = box.body_y1 - box.y0
        if box.center_lines or len(box.lines) <= 2:
            cursor_y = box.y0 + 0.5 * (body_h + total_h)
        else:
            extra = max(0.0, (body_h - 2.0 * box.pad_y) - total_h)
            step_pad = min(0.032, extra / max(1, len(box.lines)))
            adjusted_total = total_h + step_pad * max(0, len(box.lines) - 1)
            cursor_y = box.y0 + 0.5 * (body_h + adjusted_total)
            heights = [
                h + (step_pad if idx < len(heights) - 1 else 0.0)
                for idx, h in enumerate(heights)
            ]

        for line, lh in zip(box.lines, heights):
            line_center_y = cursor_y - 0.5 * estimate_line_height(line.fontsize)
            if line.align == "center":
                tx, ha = box.cx, "center"
            elif line.align == "right":
                tx, ha = box.x1 - box.pad_x, "right"
            else:
                tx, ha = box.x0 + box.pad_x, "left"
            ax.text(  # type: ignore[attr-defined]
                tx,
                line_center_y,
                line.text,
                fontsize=line.fontsize,
                fontweight="bold" if line.bold else "normal",
                color=line.color,
                ha=ha,
                va="center",
                zorder=z_base + 1.0,
            )
            cursor_y -= lh


def _draw_arrow(ax: object, arrow: ArrowSpec, patches_mod: object) -> None:
    Polygon = patches_mod.Polygon  # type: ignore[attr-defined]

    pts = list(arrow.points)
    p_prev = pts[-2]
    p_end = pts[-1]
    dx = p_end[0] - p_prev[0]
    dy = p_end[1] - p_prev[1]
    seg_len = math.hypot(dx, dy)
    if seg_len <= 1e-9:
        return

    ux, uy = dx / seg_len, dy / seg_len
    nx, ny = -uy, ux

    hl = min(arrow.head_length, 0.65 * seg_len)
    hw = arrow.head_width * (hl / arrow.head_length)

    shaft_end = (p_end[0] - 0.85 * hl * ux, p_end[1] - 0.85 * hl * uy)
    shaft_pts = pts[:-1] + [shaft_end]
    xs = [p[0] for p in shaft_pts]
    ys = [p[1] for p in shaft_pts]

    ls = (0, (4.0, 2.5)) if arrow.linestyle == "dashed" else "-"
    z = 3 if arrow.parent_id is None else 5

    ax.plot(  # type: ignore[attr-defined]
        xs,
        ys,
        color=arrow.color,
        linestyle=ls,
        linewidth=arrow.linewidth,
        solid_joinstyle="round",
        solid_capstyle="butt",
        zorder=z,
    )

    bx = p_end[0] - hl * ux
    by = p_end[1] - hl * uy
    tri = [
        (p_end[0], p_end[1]),
        (bx + 0.5 * hw * nx, by + 0.5 * hw * ny),
        (bx - 0.5 * hw * nx, by - 0.5 * hw * ny),
    ]
    head = Polygon(
        tri,
        closed=True,
        facecolor=arrow.color,
        edgecolor=arrow.color,
        linewidth=0.4,
        zorder=z + 0.2,
    )
    ax.add_patch(head)  # type: ignore[attr-defined]


def render_blueprint(
    out_dir: Union[str, Path],
    spec: Optional[BlueprintSpec] = None,
) -> Tuple[Path, Path]:
    """Validate spec & output path, render PNG and SVG in memory, and write atomically."""
    bp = spec if spec is not None else build_blueprint_spec()

    hygiene_errors = check_text_hygiene(bp.all_text_strings())
    if hygiene_errors:
        raise ValueError("Text hygiene validation failed: " + " | ".join(hygiene_errors))

    geom_errors = validate_geometry(bp)
    if geom_errors:
        raise ValueError("Geometry validation failed: " + " | ".join(geom_errors))

    out_path = validate_output_dir(out_dir)

    # Lazy matplotlib imports (Agg backend, no pyplot global state required)
    import matplotlib
    matplotlib.use("Agg", force=False)
    from matplotlib import patches as mpatches
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    rc_overrides = {
        "font.family": "DejaVu Sans",
        "svg.fonttype": "none",
        "svg.hashsalt": SVG_HASHSALT,
        "axes.unicode_minus": False,
    }

    png_metadata = {
        "Title": BLUEPRINT_TITLE,
        "Software": "plot_ocean_blueprint",
    }
    svg_metadata = {
        "Title": BLUEPRINT_TITLE,
        "Creator": "plot_ocean_blueprint",
        "Date": None,
    }

    with matplotlib.rc_context(rc_overrides):
        fig = Figure(
            figsize=(bp.canvas_width, bp.canvas_height),
            dpi=bp.dpi,
            facecolor="white",
        )
        FigureCanvasAgg(fig)
        ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
        ax.set_xlim(0.0, bp.canvas_width)
        ax.set_ylim(0.0, bp.canvas_height)
        ax.set_facecolor("white")
        ax.axis("off")

        for box in bp.boxes:
            _draw_box(ax, box, mpatches)

        for arrow in bp.arrows:
            _draw_arrow(ax, arrow, mpatches)

        for junc in bp.junctions:
            dot = mpatches.Circle(
                (junc.x, junc.y),
                radius=junc.radius,
                facecolor=junc.color,
                edgecolor="none",
                zorder=3.5,
            )
            ax.add_patch(dot)

        for label in bp.labels:
            ax.text(
                label.x,
                label.y,
                label.text,
                fontsize=label.fontsize,
                fontweight="bold" if label.bold else "normal",
                color=label.color,
                ha=label.ha,
                va=label.va,
                zorder=6.0,
            )

        svg_buf = io.BytesIO()
        fig.savefig(
            svg_buf,
            format="svg",
            facecolor="white",
            edgecolor="none",
            metadata=svg_metadata,
        )
        svg_bytes = svg_buf.getvalue()
        svg_text = svg_bytes.decode("utf-8")
        assert_svg_clean(svg_text)

        png_buf = io.BytesIO()
        fig.savefig(
            png_buf,
            format="png",
            dpi=bp.dpi,
            facecolor="white",
            edgecolor="none",
            metadata=png_metadata,
        )
        png_bytes = png_buf.getvalue()
        if not png_bytes.startswith(b"\x89PNG\r\n\x1a\n"):
            raise ValueError("Rendered PNG buffer failed PNG signature check")

    out_path.mkdir(parents=True, exist_ok=False)
    png_path = out_path / PNG_FILENAME
    svg_path = out_path / SVG_FILENAME
    _atomic_write_bytes(png_path, png_bytes)
    _atomic_write_bytes(svg_path, svg_bytes)
    return (png_path, svg_path)


# ---------------------------------------------------------------------------
# CLI Entry Point
# ---------------------------------------------------------------------------

def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Render the Phase 1 Pure-Ocean Candidate A architecture blueprint (PNG + SVG)."
    )
    parser.add_argument(
        "--out",
        required=True,
        help="Path to a new output directory (must not already exist).",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    try:
        png_path, svg_path = render_blueprint(args.out)
    except FileExistsError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    print(f"Wrote {png_path.name} and {svg_path.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
