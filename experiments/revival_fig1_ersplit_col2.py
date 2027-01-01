#!/usr/bin/env python3
"""
Generate Page-1 Column-2 Figure 1 (`fig1_vf_rua_overview.pdf`) custom-crafted around OUR core idea:
  - Single-column width (3.60 in x 4.55 in, scaled cleanly to 1.0\\columnwidth = 3.25 in in ICML).
  - Pure vector PDF, Arial/Helvetica sans-serif, pure black thin borders & sharp arrows,
    color-blind-safe palette (following Zhuang Liu Lab Figure Guide).
"""
from __future__ import annotations

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

REPO = Path("/nethome/ksingara3/flash/flawed-composition-vlas")
OUT_PDF = REPO / "paper" / "icml2027_main" / "figures" / "fig1_vf_rua_overview.pdf"
OUT_PNG = REPO / "paper" / "icml2027_main" / "figures" / "fig1_vf_rua_overview_preview.png"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.linewidth": 0.75,
})

C_CORAL_BG = "#FCECE8"
C_CORAL_BD = "#B84A32"
C_BLUE_BG  = "#E9F2FB"
C_BLUE_BD  = "#1B66B2"
C_TEAL_BG  = "#E7F4F1"
C_TEAL_BD  = "#1F7A68"
C_IND_BG   = "#EFEBF8"
C_IND_BD   = "#483E8C"
C_GRAY_BG  = "#F6F7F9"
C_INK      = "#111111"
C_SUB      = "#3A3A3A"


def _box(ax, x, y, w, h, fc, ec="#111111", lw=0.75, r=0.015, ls="-"):
    p = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.0,rounding_size={r}",
        facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=2,
    )
    ax.add_patch(p)
    return p


def _arrow(ax, x0, y0, x1, y1, color="#111111", lw=1.0, ms=7.5):
    arr = FancyArrowPatch(
        (x0, y0), (x1, y1),
        arrowstyle="-|>", mutation_scale=ms,
        linewidth=lw, color=color, zorder=4,
    )
    ax.add_patch(arr)


def main() -> None:
    fig = plt.figure(figsize=(3.75, 4.70), dpi=300)
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    # ------------------------------------------------------------------
    # TOP SECTION (y = 0.68 .. 0.99): WHY ENTANGLEMENT BREAKS BOTH SIDES
    # ------------------------------------------------------------------
    _box(ax, 0.012, 0.682, 0.976, 0.304, fc=C_GRAY_BG, ec="#888888", lw=0.65, r=0.016)
    ax.text(0.50, 0.962, "(a) Entangling cognition and embodiment fails both ways",
            ha="center", va="center", fontsize=7.6, color=C_INK, zorder=3)

    # Left card: Monolithic VLAs / WAMs
    _box(ax, 0.030, 0.702, 0.458, 0.232, fc=C_CORAL_BG, ec=C_CORAL_BD, lw=0.80, r=0.013)
    ax.text(0.259, 0.908, "Monolithic VLAs / WAMs", ha="center", va="center", fontsize=7.0, color=C_INK, zorder=3)
    ax.text(0.259, 0.869, "Shared weights & connector", ha="center", va="center", fontsize=6.0, color=C_SUB, zorder=3)
    ax.plot([0.055, 0.463], [0.844, 0.844], color=C_CORAL_BD, lw=0.55, alpha=0.6, zorder=3)
    ax.text(0.048, 0.808, "• Connector drift erodes probes", ha="left", va="center", fontsize=5.8, color=C_INK, zorder=3)
    ax.text(0.048, 0.768, "• Sweeps empty table (no halt)", ha="left", va="center", fontsize=5.8, color=C_INK, zorder=3)
    ax.text(0.048, 0.728, "• Shared updates drift base weights", ha="left", va="center", fontsize=5.8, color=C_INK, zorder=3)

    # Right card: Naive Raw-Pixel RUAs
    _box(ax, 0.512, 0.702, 0.458, 0.232, fc=C_CORAL_BG, ec=C_CORAL_BD, lw=0.80, r=0.013)
    ax.text(0.741, 0.908, "Naive Raw-Pixel RUAs", ha="center", va="center", fontsize=7.0, color=C_INK, zorder=3)
    ax.text(0.741, 0.869, "Raw pixels in VLM prompt", ha="center", va="center", fontsize=6.0, color=C_SUB, zorder=3)
    ax.plot([0.537, 0.945], [0.844, 0.844], color=C_CORAL_BD, lw=0.55, alpha=0.6, zorder=3)
    ax.text(0.530, 0.808, "• Pixels hurt 7B/9B physics CoT", ha="left", va="center", fontsize=5.8, color=C_INK, zorder=3)
    ax.text(0.530, 0.768, "• Misses absent clutter targets", ha="left", va="center", fontsize=5.8, color=C_INK, zorder=3)
    ax.text(0.530, 0.728, "• Blind to gain & sign shifts", ha="left", va="center", fontsize=5.8, color=C_INK, zorder=3)

    # ------------------------------------------------------------------
    # BOTTOM SECTION (y = 0.012 .. 0.654): SELECTIVE FACTORING (VF-RUA + ER-SPLIT)
    # ------------------------------------------------------------------
    _box(ax, 0.012, 0.012, 0.976, 0.644, fc="#FFFFFF", ec=C_INK, lw=0.85, r=0.016)
    ax.text(0.50, 0.632, "(b) Drop-in factored contracts for any RUA across ER-Split",
            ha="center", va="center", fontsize=7.4, color=C_INK, zorder=3)

    # LAYER 1: Frozen System 2 (Delocalized Cognition) — Split 1
    _box(ax, 0.036, 0.482, 0.928, 0.122, fc=C_BLUE_BG, ec=C_BLUE_BD, lw=0.85, r=0.013)
    ax.text(0.500, 0.578, "Delocalized Cognition — Any Frozen RUA / VLM (text & scalars)",
            ha="center", va="center", fontsize=6.5, color=C_INK, zorder=3)
    ax.text(0.500, 0.540, "Split 1 · Semantic & Symbolic: refusal, scope, paraphrase",
            ha="center", va="center", fontsize=6.0, color=C_BLUE_BD, zorder=3)
    ax.text(0.500, 0.504, "Generalist & SFT/RL RUAs  ·  Zero pixel distraction or weight drift",
            ha="center", va="center", fontsize=5.7, color=C_SUB, zorder=3)

    # LAYER 2: Calibrated Epistemic Contracts (Thin Typed Bridge) — Splits 2 & 3
    _box(ax, 0.036, 0.236, 0.928, 0.194, fc=C_TEAL_BG, ec=C_TEAL_BD, lw=0.85, r=0.013)
    ax.text(0.500, 0.408, "Embodied Physical Boundary  (EXECUTE · PROBE · HALT)",
            ha="center", va="center", fontsize=6.6, color=C_INK, zorder=3)

    # Split 2 sub-box (left)
    _box(ax, 0.054, 0.252, 0.436, 0.132, fc="#FFFFFF", ec=C_TEAL_BD, lw=0.70, r=0.010)
    ax.text(0.272, 0.364, "Split 2 · Scene Preconditions", ha="center", va="center", fontsize=6.1, color=C_TEAL_BD, zorder=3)
    ax.text(0.272, 0.327, "Nested-CV multi-tile verifier", ha="center", va="center", fontsize=5.8, color=C_INK, zorder=3)
    ax.text(0.272, 0.296, "+ sweep-first wrist PROBE", ha="center", va="center", fontsize=5.8, color=C_INK, zorder=3)
    ax.text(0.272, 0.268, "zero target metadata", ha="center", va="center", fontsize=5.6, color=C_SUB, zorder=3)

    # Split 3 sub-box (right)
    _box(ax, 0.510, 0.252, 0.436, 0.132, fc="#FFFFFF", ec=C_TEAL_BD, lw=0.70, r=0.010)
    ax.text(0.728, 0.364, "Split 3 · Body Kinematics", ha="center", va="center", fontsize=6.1, color=C_TEAL_BD, zorder=3)
    ax.text(0.728, 0.327, "Drive + coast-down sweep", ha="center", va="center", fontsize=5.8, color=C_INK, zorder=3)
    ax.text(0.728, 0.296, "+ impedance regime check", ha="center", va="center", fontsize=5.8, color=C_INK, zorder=3)
    ax.text(0.728, 0.268, "signed scale & halt", ha="center", va="center", fontsize=5.6, color=C_SUB, zorder=3)

    # LAYER 3: Isolated Motor Execution (System 1) — Split 4
    _box(ax, 0.036, 0.032, 0.928, 0.150, fc=C_IND_BG, ec=C_IND_BD, lw=0.85, r=0.013)
    ax.text(0.500, 0.158, "Embodied Control — System 1 (pretrained or isolated skills)",
            ha="center", va="center", fontsize=6.5, color=C_INK, zorder=3)
    ax.text(0.500, 0.122, "Split 4 · Continual Memory: isolated adapters (no base drift)",
            ha="center", va="center", fontsize=5.9, color=C_IND_BD, zorder=3)
    for cx, lbl in ((0.195, "Pretrained VLA / WAM"), (0.500, "Isolated LoRA Bank"), (0.805, "Scaled Actions")):
        _box(ax, cx - 0.140, 0.046, 0.280, 0.050, fc="#FFFFFF", ec=C_IND_BD, lw=0.65, r=0.008)
        ax.text(cx, 0.071, lbl, ha="center", va="center", fontsize=5.7, color=C_INK, zorder=3)

    # Connecting arrows between the 3 layers
    _arrow(ax, 0.34, 0.431, 0.34, 0.481)
    ax.text(0.322, 0.456, "typed scalars", ha="right", va="center", fontsize=5.7, color=C_INK, zorder=4)
    _arrow(ax, 0.66, 0.481, 0.66, 0.431)
    ax.text(0.678, 0.456, "decision & skill", ha="left", va="center", fontsize=5.7, color=C_INK, zorder=4)

    _arrow(ax, 0.34, 0.183, 0.34, 0.235)
    ax.text(0.322, 0.209, "RGB & proprio", ha="right", va="center", fontsize=5.7, color=C_INK, zorder=4)
    _arrow(ax, 0.66, 0.235, 0.66, 0.183)
    ax.text(0.678, 0.209, "skill & scale", ha="left", va="center", fontsize=5.7, color=C_INK, zorder=4)

    OUT_PDF.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PDF, format="pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(OUT_PNG, format="png", dpi=220, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print(f"Saved {OUT_PDF} and {OUT_PNG}")


if __name__ == "__main__":
    main()
