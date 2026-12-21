#!/usr/bin/env python3
"""Generate publication-grade 1:1 print-width ICML 2027 main figures (Figures 1-4).

Embeds pure PDF Core Helvetica (/BaseFont /Helvetica) with landscape subplot aspect ratios,
Okabe-Ito colorblind-safe palettes, thin pure-black diagram borders & sharp arrows,
uniform aligned panel titles, proper minus signs, and zero overlaps/collisions.
"""
from __future__ import annotations

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Circle
from matplotlib.ticker import NullLocator, NullFormatter
from PIL import Image

ROOT = "/nethome/ksingara3/flash/flawed-composition-vlas"
OUT_DIR = os.path.join(ROOT, "paper/icml2027_main/figures")
os.makedirs(OUT_DIR, exist_ok=True)

plt.rcParams.update({
    "pdf.use14corefonts": True,
    "ps.useafm": True,
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica"],
    "mathtext.fontset": "stixsans",
    "font.size": 7.6,
    "axes.titlesize": 8.2,
    "axes.labelsize": 7.6,
    "xtick.labelsize": 7.0,
    "ytick.labelsize": 7.0,
    "legend.fontsize": 6.5,
    "text.color": "black",
    "axes.labelcolor": "black",
    "axes.edgecolor": "black",
    "xtick.color": "black",
    "ytick.color": "black",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.75,
    "lines.linewidth": 1.45,
    "figure.dpi": 300,
})

# Colorblind-safe Okabe-Ito / Zhuang-Liu-Lab palette
C_BLUE   = "#0072B2"   # Decoupled L4 / Typed C_kin (image)
C_PURPLE = "#483E8C"   # Primary highlight / L4 + Typed C_kin / Hybrid
C_VERM   = "#D55E00"   # Coupled / unfrozen / failure
C_ORANGE = "#E69F00"   # Raw numbers / intermediate
C_TEAL   = "#009E73"   # Text-only upper bound / SSL DINOv2-L
C_SKY    = "#56B4E9"   # Secondary positive (Typed 7B)
C_GRAY   = "#737373"   # Neutral baseline / L3


def save_pdf(fig, name: str):
    path = os.path.join(OUT_DIR, name)
    fig.savefig(path, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    print(f"Saved {path}")


# =====================================================================
# FIGURE 1: Motivating Case Study (Left) + Signal-Flow Coupling Diagram (Right)
# Pure Helvetica, uniform thin black borders, crisp arrows, self-contained
# =====================================================================
def make_fig1():
    k_intact = np.array(Image.open(os.path.join(ROOT, "results/revival/same_room_scenes/G_intact_512.png")))
    k_del    = np.array(Image.open(os.path.join(ROOT, "results/revival/same_room_scenes/G_del_bowl_512.png")))

    fig = plt.figure(figsize=(7.60, 2.38))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.10, 1.02], wspace=0.12)

    # --- Panel (a): Real MuJoCo Motivating Case Study (strictly scene-grounded!) ---
    ax = fig.add_subplot(gs[0])
    ax.set_xlim(0, 10.3)
    ax.set_ylim(0, 5.2)
    ax.axis("off")
    ax.set_title("(a) Case study: B3 (0.35$\\times$) & deletion",
                 fontsize=7.9, fontweight="bold", pad=5, loc="left")

    crop_i = k_intact[130:440, 85:430]
    crop_d = k_del[130:440, 85:430]
    ins1 = ax.inset_axes([0.005, 0.515, 0.285, 0.455])
    ins1.imshow(crop_i)
    ins1.add_patch(Circle((172, 118), radius=42, fill=False, edgecolor="#00E5FF",
                          linestyle="--", linewidth=1.2))
    ins1.set_xticks([]); ins1.set_yticks([])
    for sp in ins1.spines.values():
        sp.set_color("black"); sp.set_linewidth(0.75)
    ins1.text(8, 30, "Intact (B3 0.35x)", fontsize=5.8, color="white", fontweight="bold",
              bbox=dict(boxstyle="square,pad=0.14", fc="black", alpha=0.80, ec="none"))

    ins2 = ax.inset_axes([0.005, 0.025, 0.285, 0.455])
    ins2.imshow(crop_d)
    ins2.add_patch(Circle((172, 118), radius=42, fill=False, edgecolor=C_VERM,
                          linestyle="--", linewidth=1.2))
    ins2.set_xticks([]); ins2.set_yticks([])
    for sp in ins2.spines.values():
        sp.set_color("black"); sp.set_linewidth(0.75)
    ins2.text(8, 30, "Target deleted", fontsize=5.8, color="white", fontweight="bold",
              bbox=dict(boxstyle="square,pad=0.14", fc=C_VERM, alpha=0.92, ec="none"))

    # Clean sharp black arrows from frames to 3 outcome boxes (clean uniform gap)
    ax.plot([3.02, 3.22], [3.85, 3.85], color="black", lw=0.8)
    ax.plot([3.02, 3.22], [1.35, 1.35], color="black", lw=0.8)
    ax.plot([3.22, 3.22], [0.88, 4.28], color="black", lw=0.8)
    for ty in [4.28, 2.58, 0.88]:
        ax.annotate("", xy=(3.52, ty), xytext=(3.22, ty),
                    arrowprops=dict(arrowstyle="-|>", color="black", lw=0.8,
                                    mutation_scale=7.5, shrinkA=0, shrinkB=0))

    cards = [
        (3.56, 1.44, "#FDF0EB", C_VERM,
         "1. Coupled VLA / shared S1 (L1-L3)",
         "B3 intact: shared S1 fails, 300 steps (U=$-$1)",
         "Deleted target: raw VLA actuates (U=$-$1)"),
        (1.86, 1.44, "#FEF7E8", "#8A5A00",
         "2. Naive decoupled RUA (raw / law)",
         "B3 intact: picks 1.0$\\times$, stalls (U=$-$1)",
         "Blind RGB tool: 5.6% on held-out rooms"),
        (0.14, 1.48, "#EBF3FC", C_PURPLE,
         "3. Decoupled L4 + typed $C_{\\mathrm{kin}}$",
         "B3: picks 2.5$\\times$ (0.88$\\times$ eff.) $\\to$ 124 steps (+1)",
         "Deleted $\\to$ HALT (0); S1+S2 hybrid U=+0.22"),
    ]
    for cy, ch, bg, tc, title, l1, l2 in cards:
        ax.add_patch(Rectangle((3.54, cy), 6.72, ch, facecolor=bg,
                               edgecolor="black", linewidth=0.85 if tc == C_PURPLE else 0.70))
        ax.text(3.68, cy + ch - 0.30, title, ha="left", va="center",
                fontsize=5.95, fontweight="bold" if tc == C_PURPLE else "normal", color=tc)
        ax.text(3.68, cy + ch - 0.74, l1, ha="left", va="center", fontsize=5.35, color="black")
        ax.text(3.68, cy + ch - 1.16, l2, ha="left", va="center", fontsize=5.35, color="black")

    # --- Panel (b): Signal-Flow Architectural Schematic (thin black borders, generous padding) ---
    ax2 = fig.add_subplot(gs[1])
    ax2.set_xlim(0, 10.6)
    ax2.set_ylim(0, 5.2)
    ax2.axis("off")
    ax2.set_title("(b) Signal flow & coupling cuts (L1 $\\to$ L4)",
                  fontsize=7.9, fontweight="bold", pad=5, loc="left")

    # Subtle shaded region blocks (clean academic style, no gray divider lines)
    ax2.add_patch(Rectangle((0.0, 3.05), 10.55, 2.00, facecolor="#FFF7F4", edgecolor="none", zorder=0))
    ax2.add_patch(Rectangle((0.0, 0.05), 10.55, 2.40, facecolor="#F4F9FE", edgecolor="none", zorder=0))

    ax2.text(0.14, 4.82, "Coupled VLA (L1): shared gradients and deep tokens",
             fontsize=6.2, fontweight="bold", color=C_VERM, va="center")
    l1_boxes = [
        (0.14, 3.74, 1.55, 0.78, "RGB +\nText", "#FFFFFF"),
        (2.14, 3.74, 2.00, 0.78, "Unfrozen\nconnector", "#FDF0EB"),
        (4.59, 3.74, 2.55, 0.78, "Deep LLM\n(L32 tokens)", "#FDF0EB"),
        (7.59, 3.74, 2.82, 0.78, "Shared S1\npolicy", "#FDF0EB"),
    ]
    for bx, by, bw, bh, txt, bg in l1_boxes:
        ax2.add_patch(Rectangle((bx, by), bw, bh, facecolor=bg, edgecolor="black", lw=0.75))
        ax2.text(bx + bw/2, by + bh/2, txt, ha="center", va="center", fontsize=6.0, color="black")
    for x1, x2 in [(1.69, 2.14), (4.14, 4.59), (7.14, 7.59)]:
        ax2.annotate("", xy=(x2, 4.13), xytext=(x1, 4.13),
                     arrowprops=dict(arrowstyle="-|>", color="black", lw=0.85,
                                     mutation_scale=7.5, shrinkA=0, shrinkB=0))
    ax2.annotate("", xy=(2.18, 3.56), xytext=(9.00, 3.56),
                 arrowprops=dict(arrowstyle="-|>", color="black", lw=0.8, ls="--",
                                 mutation_scale=7.5, shrinkA=0, shrinkB=0))
    ax2.text(5.59, 3.28, "Connector drift and room clash across shared weights",
             ha="center", va="center", fontsize=5.7, color=C_VERM)

    ax2.text(5.28, 2.75, "L2 insulates S2 (shared S1)   |   L3 freezes S2 (shared S1)",
             ha="center", va="center", fontsize=5.8, color="black")

    ax2.text(0.14, 2.24, "Decoupled L4 + typed $C_{\\mathrm{kin}}$: severed cuts and typed body",
             fontsize=6.2, fontweight="bold", color=C_PURPLE, va="center")

    l4_top = [
        (0.14, 0.76, 1.55, 1.24, "RGB +\nText +\nSweep", "#FFFFFF", False),
        (2.14, 1.24, 2.00, 0.76, "Frozen\nconnector", "#E6F6F1", False),
        (4.59, 1.24, 2.78, 0.76, "Frozen S2 VLM\n+ typed $C_{\\mathrm{kin}}$", "#EBF3FC", True),
        (7.82, 0.76, 2.59, 1.24, "Isolated S1\nskill bank\n(12$\\times$r8 / gate)", "#EBF3FC", False),
    ]
    for bx, by, bw, bh, txt, bg, is_hl in l4_top:
        ax2.add_patch(Rectangle((bx, by), bw, bh, facecolor=bg, edgecolor="black", lw=0.95 if is_hl else 0.75))
        ax2.text(bx + bw/2, by + bh/2, txt, ha="center", va="center", fontsize=5.95,
                 fontweight="bold" if is_hl else "normal", color="black")
    ax2.add_patch(Rectangle((2.14, 0.16), 5.23, 0.84, facecolor="#E6F6F1", edgecolor="black", lw=0.75))
    ax2.text(4.755, 0.58, "Early masks (Merger / L8)\n+ SSL $\\delta_1$ depth (DINOv2-L)",
             ha="center", va="center", fontsize=5.55, color="black")

    for (x1, y1, x2, y2) in [
        (1.69, 1.62, 2.14, 1.62),
        (4.14, 1.62, 4.59, 1.62),
        (7.37, 1.62, 7.82, 1.62),
        (1.69, 0.92, 2.14, 0.58),
        (7.37, 0.58, 7.82, 0.92),
    ]:
        ax2.annotate("", xy=(x2, y2), xytext=(x1, y1),
                     arrowprops=dict(arrowstyle="-|>", color="black", lw=0.85,
                                     mutation_scale=7.5, shrinkA=0, shrinkB=0))

    save_pdf(fig, "fig1_thesis_overview.pdf")


# =====================================================================
# FIGURE 2: ACT I — Landscape Subplots, Zero Collisions, Dedicated DINO-L Tick
# =====================================================================
def make_fig2():
    fig, axes = plt.subplots(1, 3, figsize=(7.60, 2.12),
                             gridspec_kw={"width_ratios": [1.0, 1.02, 1.18], "wspace": 0.34})

    # --- Panel (a): Compute scaling vs. L4 isolation ---
    ax = axes[0]
    xs_comp = [1.0, 3.0]
    joint_pinned = [35.4, 42.6]
    joint_sd     = [5.2, 7.1]

    ax.errorbar(xs_comp, joint_pinned, yerr=joint_sd, fmt="-s", color=C_ORANGE, ms=4.5,
                capsize=2.4, lw=1.5, label="Joint-12 (pinned)")
    ax.plot([1.0, 3.0], [33.3, 36.9], ":", color=C_VERM, lw=1.2)
    ax.scatter([1.0], [33.3], marker="^", s=28, facecolor="white", edgecolor=C_VERM, lw=1.1, zorder=5,
               label="Replay 1$\\times$ (pilot)")
    ax.errorbar([3.0], [36.9], yerr=[4.9], fmt="^", color=C_VERM, ms=4.8, capsize=2.4, lw=1.4, zorder=6,
                label="Replay 3$\\times$ (pinned)")
    ax.errorbar([1.0], [52.2], yerr=[5.6], fmt="o", color=C_BLUE, ms=5.2, capsize=2.5,
                lw=1.6, zorder=7, label="Isolated L4 (1$\\times$)")
    ax.axhline(52.2, color=C_BLUE, linestyle=":", lw=0.95, alpha=0.85)

    ax.scatter([1.0], [4.4], marker="x", s=32, color=C_VERM, linewidths=1.4, zorder=5)
    ax.text(1.0, 8.8, "Seq. L3\n(4.4%)", ha="center", va="bottom", fontsize=6.1, color=C_VERM)

    # Clean non-overlapping labels well clear of error bars & lines!
    ax.text(1.18, 56.5, "52.2% (6/6,\n$p_{\\mathrm{fam}}=.011$)", ha="left", va="bottom",
            fontsize=6.2, fontweight="bold", color=C_PURPLE)
    ax.text(0.86, 41.2, "35.4%", ha="right", va="bottom", fontsize=6.1, color="#8A5A00")
    ax.text(0.86, 26.8, "33.3%", ha="right", va="top", fontsize=6.0, color=C_VERM)
    ax.text(3.12, 43.2, "42.6%", ha="left", va="center", fontsize=6.1, color="#8A5A00")
    ax.text(3.12, 35.8, "36.9%", ha="left", va="center", fontsize=6.1, color=C_VERM)
    ax.annotate("3$\\times$ still trails\n1$\\times$ L4", xy=(2.95, 52.8), xytext=(2.48, 66.5),
                ha="center", arrowprops=dict(arrowstyle="-|>", color="black", lw=0.75),
                fontsize=6.0, color="black")

    ax.set_xticks([1.0, 3.0])
    ax.set_xticklabels(["1$\\times$ (3k)", "3$\\times$ (9k)"])
    ax.set_xlim(0.35, 3.65)
    ax.set_yticks([0, 20, 40, 60, 80])
    ax.set_ylim(0, 82)
    ax.set_xlabel("Training compute")
    ax.set_ylabel("All-12 same-room SR (%)")
    ax.set_title("(a) Compute scaling vs. L4", fontweight="bold", pad=26)
    ax.grid(axis="y", linestyle="--", alpha=0.28)
    ax.legend(loc="lower center", bbox_to_anchor=(0.48, 1.00), ncol=2,
              columnspacing=0.45, handletextpad=0.25, markerscale=0.80,
              frameon=False, fontsize=5.6)

    # --- Panel (b): LR scaling & connector drift ---
    ax = axes[1]
    xlr = [0, 1, 2]
    frz_l4 = [79.1, 80.4, 76.9]
    frz_l1 = [79.1, 77.7, 78.1]
    unf_l4 = [79.1, 73.8, 53.8]
    unf_l1 = [79.1, 71.2, 50.2]

    ax.plot(xlr, frz_l4, "-o", color=C_TEAL, ms=4.2, label="L4-Tool (frz.)")
    ax.plot(xlr, frz_l1, "--s", color=C_BLUE, ms=4.2, label="L1 (frz.)")
    ax.plot(xlr, unf_l4, "-^", color=C_ORANGE, ms=4.4, label="L4-Tool (unfrz.)")
    ax.plot(xlr, unf_l1, "-D", color=C_VERM, ms=4.2, label="L1 (unfrz.)")

    ax.scatter([2.0], [51.8], marker="*", s=64, color="black", zorder=7)
    ax.annotate("OpenVLA-OFT (51.8%)", xy=(1.96, 51.0), xytext=(1.75, 42.2),
                ha="right", va="center",
                arrowprops=dict(arrowstyle="-|>", color="black", lw=0.7),
                fontsize=6.0, color="black")

    ax.axhline(51.1, color="black", linestyle=":", lw=0.85)
    ax.text(0.02, 52.3, "Blank chance (51.1%)", ha="left", va="bottom", fontsize=5.9, color="black")

    ax.annotate("L1 live SR: 74.7%", xy=(2.0, 78.6), xytext=(1.35, 86.2),
                ha="center", va="bottom",
                arrowprops=dict(arrowstyle="-|>", color=C_BLUE, lw=0.75),
                fontsize=6.1, fontweight="bold", color=C_BLUE)
    ax.annotate("Connector drift\ncollapses both", xy=(1.68, 59.8), xytext=(0.68, 59.5),
                ha="center", arrowprops=dict(arrowstyle="-|>", color=C_VERM, lw=0.85),
                fontsize=6.1, fontweight="bold", color=C_VERM)

    ax.set_xticks(xlr)
    ax.set_xticklabels(["Base\n(0)", "1e$-$4", "3e$-$4"])
    ax.set_xlim(-0.18, 2.18)
    ax.set_yticks([40, 50, 60, 70, 80, 90])
    ax.set_ylim(38, 93)
    ax.set_xlabel("Learning rate")
    ax.set_ylabel("REL-680 probe CV (%)")
    ax.set_title("(b) Connector drift vs. LR", fontweight="bold", pad=26)
    ax.grid(axis="y", linestyle="--", alpha=0.28)
    ax.legend(loc="lower center", bbox_to_anchor=(0.50, 1.00), ncol=2,
              columnspacing=0.55, handletextpad=0.25, frameon=False, fontsize=5.7)

    # --- Panel (c): Layer-depth & resolution scaling (dedicated DINOv2-L tick, no 256^2 interpolation!) ---
    ax = axes[2]
    # x=0 is DINOv2-L (SSL ref), x=1..5 are Qwen3.5-4B layers Mgr, L8, L16, L24, L32
    xl = np.array([1, 2, 3, 4, 5])
    d1_mlp = [63.4, 72.6, 73.4, 68.2, 65.0]
    d1_lin = [57.2, 70.3, 68.4, 63.4, 59.6]
    fg_512 = [37.0, 41.9, 34.9, 32.5, 23.4]

    ax.axvline(0.5, color="#CBD5E1", linestyle=":", lw=0.9)
    ax.plot(xl, d1_mlp, "-o", color=C_PURPLE, ms=3.8, label="$\\delta_1$ (512$^2$ MLP)")
    ax.plot(xl, d1_lin, "--s", color=C_BLUE, ms=3.6, label="$\\delta_1$ (512$^2$ Lin)")
    ax.plot(xl, fg_512, "-^", color=C_VERM, ms=4.0, label="fgIoU (512$^2$)")
    # Unconnected markers for 256^2 endpoints (no misleading linear interpolation across L8-L24!)
    ax.scatter([1, 5], [27.4, 13.9], marker="v", s=26, color=C_ORANGE, edgecolor="black", lw=0.45,
               zorder=6, label="fgIoU (256$^2$)")

    ax.axhline(73.7, color=C_BLUE, linestyle=":", lw=0.85)
    ax.text(5.22, 76.2, "Blind $\\delta_1$: 73.7%", ha="right", va="bottom", fontsize=5.9, color=C_BLUE)
    ax.axhline(13.1, color=C_VERM, linestyle=":", lw=0.85)
    ax.text(5.22, 10.6, "Blind fg: 13.1%", ha="right", va="top", fontsize=5.9, color=C_VERM)

    # DINOv2-L on its own x=0 column!
    ax.scatter([0], [75.4], marker="*", s=60, color=C_TEAL, zorder=7)
    ax.text(0.0, 81.0, "75.4%", ha="center", va="bottom", fontsize=6.0, fontweight="bold", color=C_TEAL)
    ax.scatter([0], [18.0], marker="*", s=60, color=C_TEAL, zorder=7)
    ax.text(0.0, 22.8, "fg: 18.0%", ha="center", va="bottom", fontsize=5.8, color=C_TEAL)

    ax.annotate("L8 (+13.2)", xy=(2.0, 70.3), xytext=(1.55, 48.0),
                ha="center", arrowprops=dict(arrowstyle="-|>", color=C_BLUE, lw=0.75),
                fontsize=6.0, fontweight="bold", color=C_BLUE)
    ax.annotate("13.9%", xy=(5.0, 14.8), xytext=(4.25, 22.5),
                ha="center", arrowprops=dict(arrowstyle="-|>", color="#8A5A00", lw=0.75),
                fontsize=6.0, fontweight="bold", color="#8A5A00")

    ax.set_xticks([0, 1, 2, 3, 4, 5])
    ax.set_xticklabels(["DINO-L", "Mgr", "L8", "L16", "L24", "L32"], fontsize=6.4)
    ax.set_xlim(-0.48, 5.32)
    ax.set_yticks([0, 20, 40, 60, 80])
    ax.set_ylim(0, 92)
    ax.set_xlabel("SSL ref. | Qwen3.5-4B layer")
    ax.set_ylabel("Unfamiliar-room OOD (%)")
    ax.set_title("(c) Depth & resolution scaling", fontweight="bold", pad=26)
    ax.grid(axis="y", linestyle="--", alpha=0.28)
    ax.legend(loc="lower center", bbox_to_anchor=(0.48, 1.00), ncol=2,
              columnspacing=0.45, handletextpad=0.25, frameon=False, fontsize=5.5)

    save_pdf(fig, "fig2_act1_cost_of_coupling.pdf")


# =====================================================================
# FIGURE 3: ACT II — Landscape Subplots, Orthogonal Bracket, Hybrid Row, Clean Gutters
# =====================================================================
def make_fig3():
    fig, axes = plt.subplots(1, 3, figsize=(7.70, 2.30),
                             gridspec_kw={"width_ratios": [1.0, 0.98, 1.24], "wspace": 0.62})

    # --- Panel (a): Continuous 5-Gain Inverse-Physics Scaling ---
    ax = axes[0]
    gains = np.array([0.35, 0.60, 1.00, 1.40, 2.00])
    g_dense = np.linspace(0.35, 2.00, 100)
    ideal_s = np.clip(1.0 / g_dense, 0.5, 2.5)

    s_raw_img  = [0.93, 0.97, 1.00, 1.08, 1.21]
    s_form_img = [1.00, 1.00, 1.00, 1.00, 1.00]
    s_typ_img  = [1.67, 1.00, 1.00, 1.00, 0.57]
    s_typ_txt  = [2.00, 1.08, 1.00, 0.86, 0.50]

    ax.plot(g_dense, ideal_s, "--", color="black", lw=1.15, label="Ideal $1/g$ (max 2.5$\\times$)")
    ax.plot(gains, s_typ_txt, "-o", color=C_TEAL, ms=4.0, label="Typed $C_{\\mathrm{kin}}$ (text)")
    ax.plot(gains, s_typ_img, "-s", color=C_BLUE, ms=4.0, label="Typed $C_{\\mathrm{kin}}$ (img)")
    ax.plot(gains, s_form_img, ":^", color=C_VERM, ms=4.2, label="Formula (flat 1.0$\\times$)")
    ax.plot(gains, s_raw_img, "-.d", color=C_ORANGE, ms=3.8, label="Raw (wrong slope)")

    ax.fill_between(gains, s_typ_img, s_typ_txt, color=C_TEAL, alpha=0.14)
    ax.annotate("Wrong lexical\nslope (+)", xy=(2.0, 1.24), xytext=(1.35, 1.66),
                ha="center", arrowprops=dict(arrowstyle="-|>", color="#8A5A00", lw=0.75),
                fontsize=6.0, fontweight="bold", color="#8A5A00")

    ax.set_xscale("log")
    ax.xaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xticks(gains)
    ax.set_xticklabels(["0.35", "0.6", "1.0", "1.4", "2.0"], fontsize=6.6)
    ax.set_yticks([0.5, 1.0, 1.5, 2.0, 2.5])
    ax.set_ylim(0.35, 2.68)
    ax.set_xlabel("Actuator gain $g$ (log)")
    ax.set_ylabel("Mean chosen scale $s(g)$")
    ax.set_title("(a) Inverse-physics scaling", fontweight="bold", pad=40)
    ax.grid(True, linestyle="--", alpha=0.25)
    ax.legend(loc="lower center", bbox_to_anchor=(0.48, 1.00), ncol=2,
              columnspacing=0.40, handletextpad=0.22, frameon=False, fontsize=5.6)

    # --- Panel (b): Cross-Scale & Cross-Family Comparison (zero collisions!) ---
    ax = axes[1]
    x_q35 = np.array([0.0, 1.0])
    x_q25 = 2.0

    ax.plot(x_q35, [68.5, 88.9], "--o", color=C_TEAL, ms=4.5, lw=1.5, label="Typed (text)")
    ax.plot(x_q35, [21.3, 68.5], "-s", color=C_BLUE, ms=4.6, lw=1.6, label="Typed (img)")
    ax.plot(x_q35, [29.6, 31.5], ":^", color=C_VERM, ms=4.4, lw=1.35, label="Formula (img)")
    ax.plot(x_q35, [25.9, 34.3], "-.d", color=C_ORANGE, ms=4.1, lw=1.25, label="Raw (img)")
    ax.fill_between(x_q35, [21.3, 68.5], [68.5, 88.9], color=C_VERM, alpha=0.12)

    ax.axvline(1.5, color="#CBD5E1", linestyle=":", lw=0.95)
    # Dodge Q2.5 7B markers slightly (+/-0.06) so both 57.4 and 58.3 stay visible!
    ax.scatter([x_q25 - 0.06], [57.4], marker="o", s=30, facecolor="white", edgecolor=C_TEAL, lw=1.25, zorder=6)
    ax.scatter([x_q25 + 0.06], [58.3], marker="s", s=32, color=C_BLUE, zorder=7)
    ax.scatter([x_q25], [25.9], marker="^", s=28, color=C_VERM, zorder=6)
    ax.scatter([x_q25], [15.7], marker="d", s=26, color=C_ORANGE, zorder=6)

    # Pixel-tax arrows with clean white pill backgrounds
    ax.annotate("", xy=(0.0, 23.2), xytext=(0.0, 66.5),
                arrowprops=dict(arrowstyle="<->", color=C_VERM, lw=0.85))
    ax.text(0.11, 45.0, "$-$47.2", ha="left", va="center", fontsize=6.0, fontweight="bold", color=C_VERM,
            bbox=dict(boxstyle="square,pad=0.08", fc="white", ec="none", alpha=0.88))
    ax.annotate("", xy=(1.0, 70.5), xytext=(1.0, 86.8),
                arrowprops=dict(arrowstyle="<->", color=C_VERM, lw=0.85))
    ax.text(0.89, 78.8, "$-$20.4", ha="right", va="center", fontsize=6.0, fontweight="bold", color=C_VERM,
            bbox=dict(boxstyle="square,pad=0.08", fc="white", ec="none", alpha=0.88))
    ax.text(1.98, 63.5, "58.3\n(+0.9)", ha="center", va="bottom", fontsize=5.9, fontweight="bold", color=C_BLUE)

    # Clean non-overlapping value labels ("68.5" cleanly to right of blue square!)
    ax.text(0.0, 71.8, "68.5", ha="center", va="bottom", fontsize=6.0, fontweight="bold", color=C_TEAL)
    ax.text(1.0, 91.5, "88.9", ha="center", va="bottom", fontsize=6.0, fontweight="bold", color=C_TEAL)
    ax.text(0.0, 17.5, "21.3", ha="center", va="top", fontsize=6.0, fontweight="bold", color=C_PURPLE)
    ax.text(1.10, 67.5, "68.5", ha="left", va="center", fontsize=6.0, fontweight="bold", color=C_PURPLE)

    ax.axhline(33.3, color="black", linestyle=":", lw=0.85)
    ax.text(1.95, 35.0, "1.0$\\times$ floor", ha="center", va="bottom", fontsize=5.8, color="black")

    ax.set_xticks([0.0, 1.0, 2.0])
    ax.set_xticklabels(["Q3.5\n4B", "Q3.5\n9B", "Q2.5\n7B"], fontsize=6.6)
    ax.set_xlim(-0.34, 2.42)
    ax.set_yticks([20, 40, 60, 80, 100])
    ax.set_ylim(5, 103)
    ax.set_xlabel("Frozen VLM (family & size)")
    ax.set_ylabel("Latin-sq. inverse acc. (%)")
    ax.set_title("(b) Cross-scale & family", fontweight="bold", pad=40)
    ax.grid(axis="y", linestyle="--", alpha=0.28)
    ax.legend(loc="lower center", bbox_to_anchor=(0.48, 1.00), ncol=2,
              columnspacing=0.40, handletextpad=0.22, frameon=False, fontsize=5.6)

    # --- Panel (c): Horizontal Bar Chart of 72/72 CRN Live Utility (with S1+S2 Hybrid & clean bracket!) ---
    ax = axes[2]
    arms = [
        "L3 J3$\\times$ raw",
        "L3 J3$\\times$ + Typed 9B",
        "Open-Loop 9B",
        "Raw 9B (L4)",
        "Typed 7B (L4)",
        "Proprio switch",
        "GDINO + Prop.",
        "Typed 9B (L4)",
        "S1+S2 Hybrid*",
    ]
    utils = [-0.611, -0.426, -0.056, -0.042, 0.023, 0.056, 0.083, 0.111, 0.222]
    colors = [C_VERM, "#E6957A", C_GRAY, C_ORANGE, C_SKY, "#BDBDBD", C_TEAL, C_BLUE, C_PURPLE]
    yp = np.arange(len(arms))

    bars = ax.barh(yp, utils, height=0.66, color=colors, edgecolor="black", linewidth=0.55)
    # Light hatch on post-hoc hybrid bar to clearly distinguish post-hoc CRN synthesis!
    bars[-1].set_hatch("///")
    ax.axvline(0.0, color="black", lw=0.85)
    ax.axvline(0.389, color="black", linestyle="--", lw=1.0)
    ax.text(0.375, 0.9, "Oracle\n(+0.39)", ha="right", va="bottom", fontsize=5.7, color="black")

    for i, u in enumerate(utils):
        lbl = f"+{u:.2f}" if u >= 0 else f"$-${abs(u):.2f}"
        is_hl = i in (1, 7, 8)
        col = C_PURPLE if i in (7, 8) else (C_VERM if i in (0, 1) else "black")
        if i == 8:
            # Place +0.22 cleanly centered inside the wide purple hybrid bar (zero clash with 0.39 Oracle line!)
            ax.text(u / 2.0, yp[i], lbl, ha="center", va="center",
                    fontsize=5.8, fontweight="bold", color="white",
                    bbox=dict(boxstyle="square,pad=0.06", fc=C_PURPLE, ec="none", alpha=0.92))
        elif u >= 0:
            ax.text(u + 0.016, yp[i], lbl, ha="left", va="center",
                    fontsize=5.9, fontweight="bold" if is_hl else "normal", color=col)
        else:
            ax.text(u - 0.016, yp[i], lbl, ha="right", va="center",
                    fontsize=5.9, fontweight="bold" if is_hl else "normal", color=col)

    # Clean orthogonal black bracket linking L3 J3x+Typed 9B (y=1) and Typed 9B L4 (y=7) — ZERO text collision!
    bx = -0.84
    ax.plot([bx, bx], [1.0, 7.0], color="black", lw=0.8)
    ax.plot([bx, bx + 0.05], [1.0, 1.0], color="black", lw=0.8)
    ax.plot([bx, bx + 0.05], [7.0, 7.0], color="black", lw=0.8)
    ax.text(bx + 0.035, 4.0, "Same gate:\nL4 > L3 (+0.54,\n$p_{\\mathrm{all}}=.027$)",
            ha="left", va="center", fontsize=5.55, fontweight="bold", color=C_PURPLE,
            bbox=dict(boxstyle="square,pad=0.10", fc="white", ec="none", alpha=0.92))

    ax.set_yticks(yp)
    ax.set_yticklabels(arms, fontsize=6.0)
    ax.set_xlim(-0.92, 0.52)
    ax.set_xticks([-0.6, -0.3, 0.0, 0.3])
    ax.set_xticklabels(["$-$0.6", "$-$0.3", "0.0", "0.3"], fontsize=6.6)
    ax.set_xlabel("Live CRN decision utility $U$")
    ax.set_title("(c) 72/72 CRN live utility", fontweight="bold", pad=40)
    ax.grid(axis="x", linestyle="--", alpha=0.25)

    save_pdf(fig, "fig3_act2_grounding_and_interfaces.pdf")


# =====================================================================
# FIGURE 4: Visual Mechanism Diagnostics — Uniform Top Title Baseline & Clean Bars
# =====================================================================
def make_fig4():
    z = np.load(os.path.join(ROOT, "results/revival/r48_a_native512_layer_probes/native512_dense_pack.npz"),
                allow_pickle=True)
    rgb = z["ood_rgb512"][134]
    fg128 = z["ood_mask128"][134].astype(float)
    blind_prior64 = z["tr_mask64"].astype(float).mean(axis=0)
    fg512 = np.array(Image.fromarray((fg128 * 255).astype(np.uint8)).resize((512, 512), Image.NEAREST)) > 127

    fig = plt.figure(figsize=(7.55, 2.22))
    gs = fig.add_gridspec(1, 3, width_ratios=[0.88, 1.06, 1.06], wspace=0.32)

    # --- Panel (a): Real OOD 512^2 Frame + GT Mask + Closed 4-Sided Blind-Prior Inset ---
    ax = fig.add_subplot(gs[0])
    ax.imshow(rgb)
    ax.contour(fg512, levels=[0.5], colors=["#00E5FF"], linewidths=1.3)
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(True); sp.set_color("black"); sp.set_linewidth(0.75)

    ins = ax.inset_axes([0.55, 0.54, 0.41, 0.41])
    ins.imshow(blind_prior64, cmap="magma", vmin=0, vmax=max(0.35, blind_prior64.max()))
    ins.set_xticks([]); ins.set_yticks([])
    ins.text(0.50, 0.94, "Blind prior", transform=ins.transAxes, ha="center", va="top",
             fontsize=5.6, color="white", fontweight="bold",
             bbox=dict(boxstyle="square,pad=0.12", fc="black", alpha=0.72, ec="none"))
    for sp in ins.spines.values():
        sp.set_visible(True); sp.set_color("white"); sp.set_linewidth(0.95)

    ax.set_xlabel("Cyan: GT | L8 41.9% $\\to$ L32 23.4%\n(256$^2$: 13.9% vs. 13.1% prior)",
                  fontsize=6.0, labelpad=4)

    # --- Panel (b): Open-Loop Blind Tool Collapse ---
    ax_b = fig.add_subplot(gs[1])
    envs = ["Calib.\nroom", "Held-out\n(fixed)", "3-arena\n(self-cal)"]
    vla_sr  = [1.1, 2.2, 2.2]
    tool_sr = [42.2, 5.6, 7.8]
    x = np.arange(len(envs))
    w = 0.34

    ax_b.bar(x - w/2, vla_sr, width=w, color=C_GRAY, edgecolor="black", linewidth=0.5, label="Best no-tool VLA")
    ax_b.bar([x[0] + w/2], [tool_sr[0]], width=w, color=C_BLUE, edgecolor="black", linewidth=0.5, label="RGB tool (calib.)")
    ax_b.bar(x[1:] + w/2, tool_sr[1:], width=w, color=C_VERM, edgecolor="black", linewidth=0.5, label="RGB tool (blind)")

    for i, (v, t) in enumerate(zip(vla_sr, tool_sr)):
        ax_b.text(x[i] - w/2, v + 1.1, f"{v:.1f}%", ha="center", va="bottom", fontsize=6.0, color="black")
        ax_b.text(x[i] + w/2, t + 1.1, f"{t:.1f}%", ha="center", va="bottom",
                  fontsize=6.2, fontweight="bold", color=C_BLUE if i == 0 else C_VERM)

    # Point specifically to 3-arena (self-cal) bar where p_fam = .141!
    ax_b.annotate("Blind collapse\n($p_{\\mathrm{fam}}=.141$)", xy=(2.0 + w/2, 12.0), xytext=(1.55, 31.0),
                  ha="center", arrowprops=dict(arrowstyle="-|>", color=C_VERM, lw=0.8),
                  fontsize=6.0, fontweight="bold", color=C_VERM)

    ax_b.set_xticks(x)
    ax_b.set_xticklabels(envs, fontsize=6.5)
    ax_b.set_yticks([0, 10, 20, 30, 40, 50])
    ax_b.set_ylim(0, 52)
    ax_b.set_ylabel("Unseen-pair SR (%)")
    ax_b.grid(axis="y", linestyle="--", alpha=0.25)
    ax_b.legend(loc="lower center", bbox_to_anchor=(0.48, 1.00), ncol=2,
                columnspacing=0.45, handletextpad=0.22, frameon=False, fontsize=5.5)

    # --- Panel (c): Exact Token-Probability Flip (Task 24, B3 0.35x) ---
    ax_c = fig.add_subplot(gs[2])
    ctrls = ["1.0$\\times$\n(stalls)", "2.5$\\times$\n(correct)", "0.5$\\times$\n(slow)"]
    p_raw  = [0.38, 0.11, 0.33]
    p_form = [0.29, 0.07, 0.22]
    p_typ  = [0.20, 0.26, 0.06]
    xc = np.arange(3)
    wc = 0.27

    ax_c.bar(xc - wc, p_raw, width=wc * 0.86, color=C_ORANGE, edgecolor="black", linewidth=0.5, label="Raw")
    ax_c.bar(xc, p_form, width=wc * 0.86, color=C_VERM, edgecolor="black", linewidth=0.5, label="Formula")
    ax_c.bar(xc + wc, p_typ, width=wc * 0.86, color=C_PURPLE, edgecolor="black", linewidth=0.5, label="Typed $C_{\\mathrm{kin}}$")

    for i in range(3):
        ax_c.text(xc[i] - wc, p_raw[i] + 0.011, f"{p_raw[i]:.2f}", ha="center", va="bottom", fontsize=5.4)
        ax_c.text(xc[i], p_form[i] + 0.011, f"{p_form[i]:.2f}", ha="center", va="bottom",
                  fontsize=5.4, color="#A83800")
        ax_c.text(xc[i] + wc, p_typ[i] + 0.011, f"{p_typ[i]:.2f}", ha="center", va="bottom",
                  fontsize=5.6, fontweight="bold", color=C_PURPLE)

    ax_c.annotate("$C_{\\mathrm{kin}}$ flips argmax\nto 2.5$\\times$ (124 steps)", xy=(1 + wc, 0.305), xytext=(1.45, 0.43),
                  ha="center", arrowprops=dict(arrowstyle="-|>", color=C_PURPLE, lw=0.8),
                  fontsize=6.0, fontweight="bold", color=C_PURPLE)

    ax_c.set_xticks(xc)
    ax_c.set_xticklabels(ctrls, fontsize=6.5)
    ax_c.set_yticks([0.0, 0.1, 0.2, 0.3, 0.4, 0.5])
    ax_c.set_ylim(0, 0.54)
    ax_c.set_ylabel("Action-option prob.")
    ax_c.grid(axis="y", linestyle="--", alpha=0.25)
    ax_c.legend(loc="lower center", bbox_to_anchor=(0.50, 1.00), ncol=3,
                columnspacing=0.45, handletextpad=0.22, frameon=False, fontsize=5.6)

    # Place ALL THREE panel titles at the EXACT same top figure-y coordinate (zero vertical misalignment!)
    fig.canvas.draw()
    title_y = max(ax_b.get_position().y1, ax_c.get_position().y1) + 0.155
    for target_ax, title_txt in [
        (ax,   "(a) OOD 512$^2$ mask vs. prior"),
        (ax_b, "(b) Open-loop tool collapse"),
        (ax_c, "(c) Action probabilities (B3, 0.35$\\times$)"),
    ]:
        bb = target_ax.get_position()
        fig.text((bb.x0 + bb.x1) / 2.0, title_y, title_txt,
                 ha="center", va="bottom", fontsize=7.9, fontweight="bold", color="black")

    save_pdf(fig, "fig4_visual_case_studies.pdf")


if __name__ == "__main__":
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
    print("ALL 4 HELVETICA 1:1 PRINT-WIDTH ICML FIGURES GENERATED.")
