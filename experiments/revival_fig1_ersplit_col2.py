#!/usr/bin/env python3
"""
Generate an elegant, visual, show-not-tell Page-1 Column-2 Figure 1 (`fig1_vf_rua_overview.pdf`)
showing HOW VF-RUA works:
  - Compact top visual contrast: cluttered tabletop input -> Entangled (VLA / Raw-Pixel RUA) fails
  - Main dataflow schematic of VF-RUA:
      Tier 1: Delocalized Planner (Any Frozen RUA, text & scalars only — Parse -> Epistemic Gate)
      Dashed Typed Epistemic Boundary (zero raw pixels cross upward)
      Tier 2: Two visual physical-boundary modules side-by-side:
        - Scene Precondition Contract: real cluttered tabletop thumbnail with multi-tile crop grid
          -> Frozen single-VLM (L8+L32) -> calibrated probability gauge (p_pres vs tau=0.50)
        - Body Dynamics Contract: crisp bidirectional drive + coast-down waveform glyph
          -> regime classifier pills (NOM / KIN / IMP / JAM)
      Tier 3: Isolated Motor Execution (System 1): locked Base theta_0 + modular adapter bank
        theta_1..theta_k -> clip(s_hat * a) -> Robot control.
Pure vector PDF (with crisp high-res embedded scene thumbnail), Helvetica/Arial sans-serif,
thin pure-black arrows, muted publication palette, zero bullet-point PowerPoint checklists.
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle, Circle
from PIL import Image

REPO = Path("/nethome/ksingara3/flash/flawed-composition-vlas")
OUT_PDF = REPO / "paper" / "icml2027_main" / "figures" / "fig1_vf_rua_overview.pdf"
OUT_PNG = REPO / "paper" / "icml2027_main" / "figures" / "fig1_vf_rua_overview_preview.png"

# Real high-resolution 512px cluttered LIBERO tabletop frame
THUMB_PATH = REPO / "results" / "revival" / "r75_audit" / "libero17_hd512_fresh67" / "frames_512" / "libero_object_t0_i6_intact.png"
if not THUMB_PATH.exists():
    THUMB_PATH = REPO / "results" / "revival" / "r52_wam_benchmark" / "frames_512" / "libero_goal_t1_i0_intact.png"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.linewidth": 0.7,
})

# Muted publication palette (high contrast, color-blind safe)
INK        = "#14181F"
SUB        = "#4B5563"
LINE_SOFT  = "#CBD5E1"
CORAL_BG   = "#FDF1EE"
CORAL_BD   = "#B84A32"
BLUE_BG    = "#EFF6FC"
BLUE_CHIP  = "#FFFFFF"
BLUE_BD    = "#1D5E96"
TEAL_BG    = "#EDF7F5"
TEAL_BD    = "#1B786B"
IND_BG     = "#F3F1FA"
IND_BD     = "#4B418F"
AMBER_BD   = "#C47D1A"
AMBER_BG   = "#FEF6E7"


def _rbox(ax, x, y, w, h, fc="#FFFFFF", ec=INK, lw=0.72, r=0.014, ls="-", z=2):
    p = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.0,rounding_size={r}",
        facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=z,
    )
    ax.add_patch(p)
    return p


def _arrow(ax, x0, y0, x1, y1, color=INK, lw=0.88, ms=6.8, ls="-", z=6):
    arr = FancyArrowPatch(
        (x0, y0), (x1, y1),
        arrowstyle="-|>", mutation_scale=ms,
        linewidth=lw, linestyle=ls, color=color, zorder=z,
        shrinkA=0.0, shrinkB=0.0,
    )
    ax.add_patch(arr)
    return arr


def _poly_arrow(ax, pts, color=INK, lw=0.88, ms=6.8, ls="-", z=6):
    """Draw clean orthogonal polyline ending in a crisp arrowhead."""
    xs = [p[0] for p in pts[:-1]]
    ys = [p[1] for p in pts[:-1]]
    if len(pts) > 2:
        ax.plot(xs, ys, color=color, lw=lw, ls=ls, solid_capstyle="butt", zorder=z)
    _arrow(ax, pts[-2][0], pts[-2][1], pts[-1][0], pts[-1][1], color=color, lw=lw, ms=ms, ls=ls, z=z)


def main() -> None:
    fig = plt.figure(figsize=(3.85, 4.95), dpi=300)
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    # =========================================================================
    # TOP COMPACT STRIP (y = 0.855 .. 0.990): WHY ENTANGLEMENT FAILS
    # =========================================================================
    _rbox(ax, 0.014, 0.856, 0.972, 0.132, fc=CORAL_BG, ec=CORAL_BD, lw=0.78, r=0.014, z=1)
    ax.text(0.036, 0.967, "(a) Entangled baselines", ha="left", va="center",
            fontsize=6.5, fontweight="bold", color=CORAL_BD, zorder=3)
    ax.text(0.966, 0.967, "weights & pixels coupled", ha="right", va="center",
            fontsize=5.5, color=SUB, style="italic", zorder=3)

    # Compact flow: Request+RGB -> [Monolithic VLA / Raw-Pixel RUA] -> X
    _rbox(ax, 0.032, 0.874, 0.196, 0.068, fc="#FFFFFF", ec=CORAL_BD, lw=0.60, r=0.010, z=2)
    ax.text(0.130, 0.921, "Request + RGB", ha="center", va="center", fontsize=5.5, color=INK, zorder=3)
    ax.text(0.130, 0.892, "(clutter / 0.35×)", ha="center", va="center", fontsize=4.9, color=SUB, zorder=3)

    _arrow(ax, 0.230, 0.908, 0.260, 0.908, color=CORAL_BD, lw=0.80, ms=6.0)

    _rbox(ax, 0.262, 0.874, 0.398, 0.068, fc="#FFFFFF", ec=CORAL_BD, lw=0.65, r=0.010, z=2)
    ax.text(0.461, 0.921, "Monolithic VLA  or  Raw-Pixel RUA", ha="center", va="center", fontsize=5.5, fontweight="bold", color=INK, zorder=3)
    ax.text(0.461, 0.892, "connector drift · pixel distraction · blind gain", ha="center", va="center", fontsize=4.7, color=SUB, zorder=3)

    _arrow(ax, 0.662, 0.908, 0.692, 0.908, color=CORAL_BD, lw=0.80, ms=6.0)

    _rbox(ax, 0.694, 0.874, 0.274, 0.068, fc="#FBE0DA", ec=CORAL_BD, lw=0.70, r=0.010, z=2)
    ax.text(0.831, 0.921, "×  Acts on empty table", ha="center", va="center", fontsize=5.4, fontweight="bold", color=CORAL_BD, zorder=3)
    ax.text(0.831, 0.892, "misses deletions & body shifts", ha="center", va="center", fontsize=4.7, color=INK, zorder=3)

    # =========================================================================
    # MAIN SCHEMATIC (y = 0.012 .. 0.836): HOW VF-RUA WORKS
    # =========================================================================
    _rbox(ax, 0.014, 0.012, 0.972, 0.824, fc="#FFFFFF", ec=INK, lw=0.82, r=0.016, z=1)
    ax.text(0.036, 0.815, "(b) VF-RUA: drop-in factored epistemic contracts",
            ha="left", va="center", fontsize=6.6, fontweight="bold", color=INK, zorder=3)
    ax.text(0.966, 0.815, "addable to any RUA",
            ha="right", va="center", fontsize=5.5, color=TEAL_BD, fontweight="bold", zorder=3)

    # -------------------------------------------------------------------------
    # TIER 1 (y = 0.630 .. 0.790): DELOCALIZED PLANNER (ANY FROZEN RUA)
    # -------------------------------------------------------------------------
    _rbox(ax, 0.032, 0.630, 0.936, 0.160, fc=BLUE_BG, ec=BLUE_BD, lw=0.80, r=0.013, z=2)
    ax.text(0.052, 0.770, "Delocalized Planner — Any Frozen RUA",
            ha="left", va="center", fontsize=6.1, fontweight="bold", color=BLUE_BD, zorder=3)
    # Small crisp status pill top-right of Tier 1
    _rbox(ax, 0.662, 0.757, 0.288, 0.024, fc="#FFFFFF", ec=BLUE_BD, lw=0.55, r=0.008, z=3)
    ax.text(0.806, 0.769, "text & scalars only · no pixels", ha="center", va="center",
            fontsize=4.8, color=BLUE_BD, zorder=4)

    # Input prompt chip (left)
    _rbox(ax, 0.048, 0.648, 0.228, 0.094, fc="#FFFFFF", ec=BLUE_BD, lw=0.60, r=0.010, z=3)
    ax.text(0.162, 0.720, "User Request L", ha="center", va="center", fontsize=5.4, fontweight="bold", color=INK, zorder=4)
    ax.text(0.162, 0.692, "\"Put the soup in", ha="center", va="center", fontsize=4.9, color=SUB, style="italic", zorder=4)
    ax.text(0.162, 0.668, "the basket\" + menu S", ha="center", va="center", fontsize=4.9, color=SUB, style="italic", zorder=4)

    _arrow(ax, 0.278, 0.695, 0.310, 0.695, color=BLUE_BD, lw=0.80, ms=6.0)

    # Step 1: Zero-Overlap Parse chip (center)
    _rbox(ax, 0.312, 0.648, 0.284, 0.094, fc="#FFFFFF", ec=BLUE_BD, lw=0.68, r=0.010, z=3)
    ax.text(0.454, 0.721, "1. Zero-Overlap Parse", ha="center", va="center", fontsize=5.5, fontweight="bold", color=INK, zorder=4)
    ax.text(0.454, 0.693, "screen refusal & scope", ha="center", va="center", fontsize=4.9, color=SUB, zorder=4)
    ax.text(0.454, 0.667, "extract skill s, target q", ha="center", va="center", fontsize=4.9, color=BLUE_BD, zorder=4)

    _arrow(ax, 0.598, 0.695, 0.630, 0.695, color=BLUE_BD, lw=0.80, ms=6.0)

    # Step 2: Typed Epistemic Gate chip (right)
    _rbox(ax, 0.632, 0.648, 0.318, 0.094, fc="#FFFFFF", ec=BLUE_BD, lw=0.72, r=0.010, z=3)
    ax.text(0.791, 0.721, "2. Typed Epistemic Gate", ha="center", va="center", fontsize=5.5, fontweight="bold", color=INK, zorder=4)
    ax.text(0.791, 0.694, "reads scalars (p, regime)", ha="center", va="center", fontsize=4.9, color=SUB, zorder=4)
    # Three tiny crisp action pills inside Gate (EXEC on right so EXEC(s) exits straight down)
    for cx, lbl, fc, ec in (
        (0.690, "HALT", CORAL_BG, CORAL_BD),
        (0.791, "PROBE", AMBER_BG, AMBER_BD),
        (0.892, "EXEC", TEAL_BG, TEAL_BD),
    ):
        _rbox(ax, cx - 0.044, 0.654, 0.088, 0.025, fc=fc, ec=ec, lw=0.55, r=0.006, z=4)
        ax.text(cx, 0.6665, lbl, ha="center", va="center", fontsize=4.5, fontweight="bold", color=ec, zorder=5)

    # -------------------------------------------------------------------------
    # TYPED EPISTEMIC BOUNDARY DIVIDER (y = 0.590)
    # -------------------------------------------------------------------------
    ax.plot([0.036, 0.964], [0.590, 0.590], color=TEAL_BD, lw=0.75, ls="--", alpha=0.85, zorder=2)
    _rbox(ax, 0.338, 0.577, 0.324, 0.025, fc="#FFFFFF", ec=TEAL_BD, lw=0.55, r=0.008, z=5)
    ax.text(0.500, 0.5895, "Typed Scalar Boundary (no RGB)", ha="center", va="center",
            fontsize=4.9, fontweight="bold", color=TEAL_BD, zorder=6)

    # Arrows crossing between Tier 1 and Tier 2
    # 1. Down from Parse -> Scene Contract (target phrase q)
    _poly_arrow(ax, [(0.380, 0.648), (0.380, 0.612), (0.255, 0.612), (0.255, 0.548)], color=INK, lw=0.80, ms=6.0)
    ax.text(0.244, 0.566, "target q", ha="right", va="center", fontsize=4.8, color=INK, zorder=7)

    # 2. Up from Scene + Body Contracts -> Gate (typed scalars p_pres, regime)
    _poly_arrow(ax, [(0.425, 0.548), (0.425, 0.564), (0.695, 0.564), (0.695, 0.648)], color=TEAL_BD, lw=0.88, ms=6.4)
    ax.plot([0.695, 0.695], [0.548, 0.564], color=TEAL_BD, lw=0.88, zorder=6)
    ax.text(0.706, 0.613, r"$p_{\mathrm{pres}}$, regime", ha="left", va="center",
            fontsize=4.8, fontweight="bold", color=TEAL_BD,
            bbox=dict(fc="#FFFFFF", ec="none", pad=0.6), zorder=7)

    # -------------------------------------------------------------------------
    # TIER 2 (y = 0.256 .. 0.548): EMBEDDED PHYSICAL CONTRACTS (TWO VISUAL CARDS)
    # -------------------------------------------------------------------------
    _rbox(ax, 0.032, 0.256, 0.936, 0.292, fc=TEAL_BG, ec=TEAL_BD, lw=0.80, r=0.013, z=2)
    ax.text(0.052, 0.531, "Embodied Physical Contracts", ha="left", va="center",
            fontsize=6.1, fontweight="bold", color=TEAL_BD, zorder=3)
    ax.text(0.948, 0.531, "sweep-before-probe order", ha="right", va="center",
            fontsize=5.2, color=SUB, style="italic", zorder=3)

    # ---- LEFT CARD: Scene Precondition Contract (x=0.048..0.488, y=0.272..0.512) ----
    _rbox(ax, 0.048, 0.272, 0.440, 0.240, fc="#FFFFFF", ec=TEAL_BD, lw=0.68, r=0.011, z=3)
    ax.text(0.268, 0.495, "Scene Preconditions", ha="center", va="center",
            fontsize=5.7, fontweight="bold", color=INK, zorder=4)

    # Embedded crisp real 512px tabletop thumbnail with 4-tile + center zoom overlay!
    ax_img = fig.add_axes([0.068, 0.352, 0.165, 0.125], zorder=5)
    im = Image.open(THUMB_PATH).convert("RGB").resize((256, 256), Image.LANCZOS)
    ax_img.imshow(im)
    # Subtle white dashed 2x2 + center zoom tile overlay showing multi-tile inspection!
    ax_img.axvline(128, color="#FFFFFF", lw=0.65, ls="--", alpha=0.85)
    ax_img.axhline(128, color="#FFFFFF", lw=0.65, ls="--", alpha=0.85)
    ax_img.add_patch(Rectangle((48, 48), 160, 160, fill=False, edgecolor="#FDE047", lw=0.75, ls="-"))
    ax_img.set_xticks([]); ax_img.set_yticks([])
    for sp in ax_img.spines.values():
        sp.set_edgecolor(INK); sp.set_linewidth(0.65)
    ax.text(0.150, 0.339, "5-tile HD RGB", ha="center", va="center", fontsize=4.6, color=SUB, zorder=5)

    # Arrow from image -> Single-VLM Verifier box
    _arrow(ax, 0.238, 0.415, 0.264, 0.415, color=INK, lw=0.75, ms=5.5)
    _rbox(ax, 0.266, 0.368, 0.204, 0.094, fc=TEAL_BG, ec=TEAL_BD, lw=0.62, r=0.009, z=4)
    ax.text(0.368, 0.440, "Single-VLM", ha="center", va="center", fontsize=5.3, fontweight="bold", color=TEAL_BD, zorder=5)
    ax.text(0.368, 0.414, "L8 + L32 + log-odds", ha="center", va="center", fontsize=4.6, color=INK, zorder=5)
    ax.text(0.368, 0.388, "convex Platt · 0 det.", ha="center", va="center", fontsize=4.5, color=SUB, zorder=5)

    # Calibrated probability gauge bar (y = 0.285 .. 0.326)
    gx0, gx1, gy = 0.072, 0.464, 0.304
    gw = gx1 - gx0
    # Left (HALT) half in soft coral, right (EXEC) half in soft teal
    ax.add_patch(Rectangle((gx0, gy - 0.008), gw * 0.50, 0.016, facecolor="#F8D7CF", edgecolor=INK, lw=0.45, zorder=4))
    ax.add_patch(Rectangle((gx0 + gw * 0.50, gy - 0.008), gw * 0.50, 0.016, facecolor="#CBEBE5", edgecolor=INK, lw=0.45, zorder=4))
    # Threshold vertical tick at tau = 0.50
    ax.plot([gx0 + gw * 0.50, gx0 + gw * 0.50], [gy - 0.015, gy + 0.015], color=INK, lw=1.0, zorder=6)
    ax.text(gx0 + gw * 0.50, gy + 0.021, "τ = 0.50", ha="center", va="center", fontsize=4.7, fontweight="bold", color=INK, zorder=6)
    # Example dots: absent (low p) and intact (high p)
    ax.add_patch(Circle((gx0 + gw * 0.19, gy), 0.0075, facecolor=CORAL_BD, edgecolor="#FFFFFF", lw=0.5, zorder=7))
    ax.add_patch(Circle((gx0 + gw * 0.84, gy), 0.0075, facecolor=TEAL_BD, edgecolor="#FFFFFF", lw=0.5, zorder=7))
    ax.text(gx0 + gw * 0.19, gy - 0.019, "absent → HALT", ha="center", va="center", fontsize=4.4, color=CORAL_BD, zorder=6)
    ax.text(gx0 + gw * 0.84, gy - 0.019, "present → EXEC", ha="center", va="center", fontsize=4.4, color=TEAL_BD, zorder=6)

    # ---- RIGHT CARD: Body Dynamics Contract (x=0.512..0.952, y=0.272..0.512) ----
    _rbox(ax, 0.512, 0.272, 0.440, 0.240, fc="#FFFFFF", ec=TEAL_BD, lw=0.68, r=0.011, z=3)
    ax.text(0.732, 0.495, "Body Kinematics & Impedance", ha="center", va="center",
            fontsize=5.6, fontweight="bold", color=INK, zorder=4)

    # Crisp mini vector waveform plot: bidirectional + / - drive pulse + coast-down settle!
    ax_w = fig.add_axes([0.556, 0.355, 0.376, 0.118], zorder=5)
    t = np.linspace(0, 18, 120)
    # Nominal clean drive (+), crisp coast-down, return (-), settle
    y_nom = np.piecewise(
        t,
        [t < 6, (t >= 6) & (t < 9), (t >= 9) & (t < 15), t >= 15],
        [lambda s: 0.85 * (s / 6.0),
         lambda s: 0.85,
         lambda s: 0.85 * (1.0 - (s - 9.0) / 6.0),
         lambda s: 0.0],
    )
    # Viscous damping creep during coast-down window [6, 9]
    y_imp = np.piecewise(
        t,
        [t < 6, (t >= 6) & (t < 9), (t >= 9) & (t < 15), t >= 15],
        [lambda s: 0.42 * (s / 6.0),
         lambda s: 0.42 + 0.22 * ((s - 6.0) / 3.0),
         lambda s: 0.64 - 0.46 * ((s - 9.0) / 6.0),
         lambda s: 0.18 - 0.12 * ((s - 15.0) / 3.0)],
    )
    # True two-sided jammed axis: near zero in both directions
    y_jam = 0.03 * np.sin(t * 0.6)
    ax_w.axvspan(6, 9, color=AMBER_BG, alpha=0.85, zorder=0)
    ax_w.axvspan(15, 18, color=AMBER_BG, alpha=0.85, zorder=0)
    ax_w.plot(t, y_nom, color=TEAL_BD, lw=1.25, label="nominal / gain")
    ax_w.plot(t, y_imp, color=AMBER_BD, lw=1.10, ls="--", label="coast creep (IMP)")
    ax_w.plot(t, y_jam, color=CORAL_BD, lw=1.05, ls=":", label="jammed (HALT)")
    ax_w.text(3.0, 1.11, "+drive", ha="center", va="top", fontsize=4.3, color=SUB)
    ax_w.text(7.5, 1.11, "coast", ha="center", va="top", fontsize=4.2, color=AMBER_BD, fontweight="bold")
    ax_w.text(12.0, 1.11, "−ret", ha="center", va="top", fontsize=4.3, color=SUB)
    ax_w.set_xlim(0, 18); ax_w.set_ylim(-0.12, 1.18)
    ax_w.set_xticks([]); ax_w.set_yticks([])
    ax_w.set_ylabel("Δx", fontsize=4.8, labelpad=1.5, color=SUB)
    ax_w.spines["top"].set_visible(False); ax_w.spines["right"].set_visible(False)
    ax_w.spines["left"].set_linewidth(0.55); ax_w.spines["bottom"].set_linewidth(0.55)
    ax.text(0.732, 0.339, "18-step bidir. sweep · pre-fault clipped", ha="center", va="center",
            fontsize=4.5, color=SUB, zorder=5)

    # Regime classification pills inside right card (y = 0.283 .. 0.320)
    pills = [
        (0.573, "NOM", "#EEF2F6", INK),
        (0.676, "KIN (ŝ)", TEAL_BG, TEAL_BD),
        (0.784, "IMP (1×)", AMBER_BG, AMBER_BD),
        (0.892, "JAM→HALT", CORAL_BG, CORAL_BD),
    ]
    for cx, lbl, fc, ec in pills:
        pw = 0.100 if "JAM" in lbl else (0.096 if "IMP" in lbl else 0.088)
        _rbox(ax, cx - pw / 2, 0.284, pw, 0.032, fc=fc, ec=ec, lw=0.58, r=0.007, z=4)
        ax.text(cx, 0.300, lbl, ha="center", va="center", fontsize=4.4, fontweight="bold", color=ec, zorder=5)

    # -------------------------------------------------------------------------
    # ARROWS BETWEEN TIER 2 & TIER 3
    # -------------------------------------------------------------------------
    # Left upward: RGB & proprio from System 1 -> Physical Contracts
    _arrow(ax, 0.160, 0.204, 0.160, 0.256, color=INK, lw=0.82, ms=6.2)
    ax.text(0.172, 0.230, "RGB + proprio", ha="left", va="center", fontsize=4.8, color=INK, zorder=7)

    # Right downward: EXEC(s) exits directly under EXEC pill -> Skill Bank + scale ŝ from Body Contract
    _poly_arrow(ax, [(0.892, 0.654), (0.892, 0.562), (0.976, 0.562), (0.976, 0.220), (0.505, 0.220), (0.505, 0.204)],
                color=BLUE_BD, lw=0.82, ms=6.2, z=6)
    ax.text(0.493, 0.223, "EXEC(s)", ha="right", va="center", fontsize=4.8, fontweight="bold", color=BLUE_BD, zorder=7)

    # White bridge where scale ŝ arrow crosses the EXEC(s) horizontal wire
    ax.plot([0.819, 0.819], [0.214, 0.228], color="#FFFFFF", lw=2.8, zorder=7)
    _arrow(ax, 0.819, 0.256, 0.819, 0.204, color=TEAL_BD, lw=0.88, ms=6.2, z=8)
    ax.text(0.830, 0.240, "scale ŝ", ha="left", va="center", fontsize=4.8, fontweight="bold", color=TEAL_BD,
            bbox=dict(fc="#FFFFFF", ec="none", pad=0.4), zorder=9)

    # -------------------------------------------------------------------------
    # TIER 3 (y = 0.028 .. 0.204): ISOLATED MOTOR EXECUTION (SYSTEM 1)
    # -------------------------------------------------------------------------
    _rbox(ax, 0.032, 0.028, 0.936, 0.176, fc=IND_BG, ec=IND_BD, lw=0.80, r=0.013, z=2)
    ax.text(0.052, 0.186, "Embodied Control — Isolated System 1",
            ha="left", va="center", fontsize=6.1, fontweight="bold", color=IND_BD, zorder=3)
    ax.text(0.948, 0.186, "base weights untouched",
            ha="right", va="center", fontsize=5.2, color=SUB, style="italic", zorder=3)

    # Left: Locked Base Policy theta_0
    _rbox(ax, 0.048, 0.048, 0.194, 0.114, fc="#FFFFFF", ec=IND_BD, lw=0.72, r=0.010, z=3)
    ax.text(0.145, 0.136, "Base Policy θ₀", ha="center", va="center", fontsize=5.3, fontweight="bold", color=INK, zorder=4)
    ax.text(0.145, 0.105, "VLA / WAM", ha="center", va="center", fontsize=4.9, color=SUB, zorder=4)
    _rbox(ax, 0.070, 0.058, 0.150, 0.026, fc="#EEF2F6", ec=IND_BD, lw=0.50, r=0.006, z=4)
    ax.text(0.145, 0.071, "frozen · 0 drift", ha="center", va="center", fontsize=4.5, fontweight="bold", color=IND_BD, zorder=5)

    # Plus sign
    ax.text(0.261, 0.105, "+", ha="center", va="center", fontsize=8.5, fontweight="bold", color=IND_BD, zorder=4)

    # Middle: Modular Isolated Adapter Bank (theta_1 .. theta_k)
    _rbox(ax, 0.280, 0.048, 0.376, 0.114, fc="#FFFFFF", ec=IND_BD, lw=0.70, r=0.010, z=3)
    ax.text(0.468, 0.143, "Isolated Skill Bank (1 / skill)", ha="center", va="center",
            fontsize=5.0, fontweight="bold", color=IND_BD, zorder=4)
    ad_xs = [0.322, 0.395, 0.468, 0.541, 0.614]
    ad_lbls = ["∅", "θ₁", "θ₂", "…", "θₖ"]
    for i, (cx, lbl) in enumerate(zip(ad_xs, ad_lbls)):
        active = (i == 2)  # highlight selected skill theta_2
        fc = IND_BD if active else "#F5F3FC"
        tc = "#FFFFFF" if active else INK
        _rbox(ax, cx - 0.029, 0.064, 0.058, 0.056, fc=fc, ec=IND_BD, lw=0.62 if active else 0.52, r=0.008, z=4)
        ax.text(cx, 0.092, lbl, ha="center", va="center", fontsize=5.6, fontweight="bold" if active else "normal", color=tc, zorder=5)
    ax.text(0.468, 0.055, "routed by s (∅ = base)", ha="center", va="center", fontsize=4.3, color=SUB, zorder=5)

    _arrow(ax, 0.658, 0.105, 0.688, 0.105, color=INK, lw=0.82, ms=6.0)

    # Right: Pre-Fault Clipped Action Scaling -> Robot Arm
    _rbox(ax, 0.690, 0.048, 0.262, 0.114, fc="#FFFFFF", ec=TEAL_BD, lw=0.75, r=0.010, z=3)
    ax.text(0.821, 0.136, "Scaled Control", ha="center", va="center", fontsize=5.4, fontweight="bold", color=TEAL_BD, zorder=4)
    ax.text(0.821, 0.104, r"$\mathrm{clip}(\hat{s}\!\cdot\! a,\, a_{\min},\, a_{\max})$", ha="center", va="center", fontsize=4.6, color=INK, zorder=4)
    ax.text(0.821, 0.070, "Franka · WidowX · Sawyer", ha="center", va="center", fontsize=4.5, color=SUB, zorder=4)

    OUT_PDF.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PDF, format="pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(OUT_PNG, format="png", dpi=240, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print(f"Saved elegant Figure 1: {OUT_PDF} and {OUT_PNG}")


if __name__ == "__main__":
    main()
