#!/usr/bin/env python3
"""Generate publication-grade 1:1 print-width ICML 2027 main figures (Figures 1-4).

Embeds pure PDF Core Helvetica (/BaseFont /Helvetica) with landscape subplot aspect ratios,
Okabe-Ito colorblind-safe palettes, thin pure-black diagram borders & sharp arrows,
uniform aligned panel titles, proper minus signs, and zero overlaps/collisions.
Aligned cleanly to the plain 3-part paper structure:
  - Fig 1: Overview — Motivating Case Study + Architectural Signal Flow (L1 vs Unified L4 VF-RUA)
  - Fig 2: Part 1 (Sec 4) — Why Coupled Architectures Degrade (Compute, LR/Connector, Depth/Res)
  - Fig 3: Part 2 (Sec 5) — Why Naive Decoupling Fails (Blind RGB Tool, 5-Gain Scaling, Pixel Tax)
  - Fig 4: Part 3 (Sec 6) — Unifying Both Worlds (PR50-A Depth Dissociation & Online CRN Utility + PR50-B L8 VLA)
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
    "axes.titlesize": 8.1,
    "axes.labelsize": 7.5,
    "xtick.labelsize": 6.9,
    "ytick.labelsize": 6.9,
    "legend.fontsize": 6.3,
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

# Colorblind-safe Okabe-Ito palette
C_BLUE   = "#0072B2"   # Decoupled L4 / Typed C_kin (image) / VF-RUA L8+DINO
C_PURPLE = "#483E8C"   # Primary highlight / Unified VF-RUA / ResMLP
C_VERM   = "#D55E00"   # Coupled / unfrozen / failure
C_ORANGE = "#E69F00"   # Raw numbers / intermediate
C_TEAL   = "#009E73"   # Text-only upper bound / SSL DINOv2-L / VF-RUA L32
C_SKY    = "#56B4E9"   # Secondary positive (Typed 7B / VF-RUA 7B)
C_GRAY   = "#737373"   # Neutral baseline / L3


def save_pdf(fig, name: str):
    path = os.path.join(OUT_DIR, name)
    fig.savefig(path, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    print(f"Saved {path}")


# =====================================================================
# FIGURE 1: Motivating Case Study (Left) + Architectural Signal Flow (Right)
# =====================================================================
def make_fig1():
    k_intact = np.array(Image.open(os.path.join(ROOT, "results/revival/same_room_scenes/G_intact_512.png")))
    k_del    = np.array(Image.open(os.path.join(ROOT, "results/revival/same_room_scenes/G_del_bowl_512.png")))

    fig = plt.figure(figsize=(7.60, 2.38))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.10, 1.04], wspace=0.11)

    # --- Panel (a): Real MuJoCo Motivating Case Study ---
    ax = fig.add_subplot(gs[0])
    ax.set_xlim(0, 10.3)
    ax.set_ylim(0, 5.2)
    ax.axis("off")
    ax.set_title("(a) Case study: geared B3 (0.35$\\times$) & deletion",
                 fontsize=7.8, fontweight="bold", pad=5, loc="left")

    crop_i = k_intact[130:440, 85:430]
    crop_d = k_del[130:440, 85:430]
    ins1 = ax.inset_axes([0.005, 0.515, 0.285, 0.455])
    ins1.imshow(crop_i)
    ins1.add_patch(Circle((172, 118), radius=42, fill=False, edgecolor="#00E5FF",
                          linestyle="--", linewidth=1.2))
    ins1.set_xticks([]); ins1.set_yticks([])
    for sp in ins1.spines.values():
        sp.set_color("black"); sp.set_linewidth(0.75)
    ins1.text(8, 30, "Intact (B3 0.35x)", fontsize=5.7, color="white", fontweight="bold",
              bbox=dict(boxstyle="square,pad=0.14", fc="black", alpha=0.80, ec="none"))

    ins2 = ax.inset_axes([0.005, 0.025, 0.285, 0.455])
    ins2.imshow(crop_d)
    ins2.add_patch(Circle((172, 118), radius=42, fill=False, edgecolor=C_VERM,
                          linestyle="--", linewidth=1.2))
    ins2.set_xticks([]); ins2.set_yticks([])
    for sp in ins2.spines.values():
        sp.set_color("black"); sp.set_linewidth(0.75)
    ins2.text(8, 30, "Target deleted", fontsize=5.7, color="white", fontweight="bold",
              bbox=dict(boxstyle="square,pad=0.14", fc=C_VERM, alpha=0.92, ec="none"))

    ax.plot([3.02, 3.22], [3.85, 3.85], color="black", lw=0.8)
    ax.plot([3.02, 3.22], [1.35, 1.35], color="black", lw=0.8)
    ax.plot([3.22, 3.22], [0.88, 4.28], color="black", lw=0.8)
    for ty in [4.28, 2.58, 0.88]:
        ax.annotate("", xy=(3.52, ty), xytext=(3.22, ty),
                    arrowprops=dict(arrowstyle="-|>", color="black", lw=0.8,
                                    mutation_scale=7.5, shrinkA=0, shrinkB=0))

    cards = [
        (3.56, 1.44, "#FDF0EB", C_VERM,
         "1. Coupled VLA / shared S1 (Sec. 4)",
         "B3 intact: shared S1 forgets, fails (U=$-$1)",
         "Deleted target: raw VLA actuates (U=$-$1)"),
        (1.86, 1.44, "#FEF7E8", "#8A5A00",
         "2. Naive decoupled RUA (Sec. 5)",
         "B3 intact: raw/law stalls at 1.0$\\times$ (U=$-$1)",
         "Raw-image VLM: pixel tax + .647 AUROC (+0.11)"),
        (0.14, 1.48, "#EBF3FC", C_PURPLE,
         "3. Unified VF-RUA (Sec. 6, online)",
         "Body 2.5$\\times$ switch + text-only envelope (0 tax)",
         "Online U=+0.33 to +0.35 (86-90% of oracle)"),
    ]
    for cy, ch, bg, tc, title, l1, l2 in cards:
        ax.add_patch(Rectangle((3.54, cy), 6.72, ch, facecolor=bg,
                               edgecolor="black", linewidth=0.85 if tc == C_PURPLE else 0.70))
        ax.text(3.68, cy + ch - 0.30, title, ha="left", va="center",
                fontsize=5.95, fontweight="bold" if tc == C_PURPLE else "normal", color=tc)
        ax.text(3.68, cy + ch - 0.74, l1, ha="left", va="center", fontsize=5.30, color="black")
        ax.text(3.68, cy + ch - 1.16, l2, ha="left", va="center", fontsize=5.30, color="black")

    # --- Panel (b): Signal-Flow Architectural Schematic ---
    ax2 = fig.add_subplot(gs[1])
    ax2.set_xlim(0, 10.6)
    ax2.set_ylim(0, 5.2)
    ax2.axis("off")
    ax2.set_title("(b) Signal flow: coupled L1 vs. unified L4",
                  fontsize=7.8, fontweight="bold", pad=5, loc="left")

    ax2.add_patch(Rectangle((0.0, 3.05), 10.55, 2.00, facecolor="#FFF7F4", edgecolor="none", zorder=0))
    ax2.add_patch(Rectangle((0.0, 0.05), 10.55, 2.42, facecolor="#F4F9FE", edgecolor="none", zorder=0))

    ax2.text(0.14, 4.82, "Coupled VLA (L1): shared gradients & deep tokens",
             fontsize=6.1, fontweight="bold", color=C_VERM, va="center")
    l1_boxes = [
        (0.14, 3.74, 1.55, 0.78, "RGB +\nText", "#FFFFFF"),
        (2.14, 3.74, 2.00, 0.78, "Unfrozen\nconnector", "#FDF0EB"),
        (4.59, 3.74, 2.55, 0.78, "Deep LLM\n(L32 tokens)", "#FDF0EB"),
        (7.59, 3.74, 2.82, 0.78, "Shared S1\npolicy", "#FDF0EB"),
    ]
    for bx, by, bw, bh, txt, bg in l1_boxes:
        ax2.add_patch(Rectangle((bx, by), bw, bh, facecolor=bg, edgecolor="black", lw=0.75))
        ax2.text(bx + bw/2, by + bh/2, txt, ha="center", va="center", fontsize=5.95, color="black")
    for x1, x2 in [(1.69, 2.14), (4.14, 4.59), (7.14, 7.59)]:
        ax2.annotate("", xy=(x2, 4.13), xytext=(x1, 4.13),
                     arrowprops=dict(arrowstyle="-|>", color="black", lw=0.85,
                                     mutation_scale=7.5, shrinkA=0, shrinkB=0))
    ax2.annotate("", xy=(2.18, 3.56), xytext=(9.00, 3.56),
                 arrowprops=dict(arrowstyle="-|>", color="black", lw=0.8, ls="--",
                                 mutation_scale=7.5, shrinkA=0, shrinkB=0))
    ax2.text(5.59, 3.28, "Connector drift and room clash across shared weights",
             ha="center", va="center", fontsize=5.65, color=C_VERM)

    ax2.text(5.28, 2.75, "L2 insulates S2 (shared S1)   |   L3 freezes S2 (shared S1)",
             ha="center", va="center", fontsize=5.75, color="black")

    ax2.text(0.14, 2.25, "Unified L4 (VF-RUA): factored perception & typed envelope",
             fontsize=6.1, fontweight="bold", color=C_PURPLE, va="center")

    l4_top = [
        (0.14, 0.76, 1.52, 1.24, "RGB +\nText +\nSweep", "#FFFFFF", False),
        (2.04, 1.24, 2.28, 0.76, "Calibrated vis.\n(L8+DINO/L32)", "#E6F6F1", False),
        (4.68, 1.24, 2.68, 0.76, "Frozen S2 VLM\n(text-only env.)", "#EBF3FC", True),
        (7.76, 0.76, 2.66, 1.24, "Isolated S1\n(12$\\times$r8) +\nbody switch", "#EBF3FC", False),
    ]
    for bx, by, bw, bh, txt, bg, is_hl in l4_top:
        ax2.add_patch(Rectangle((bx, by), bw, bh, facecolor=bg, edgecolor="black", lw=0.95 if is_hl else 0.75))
        ax2.text(bx + bw/2, by + bh/2, txt, ha="center", va="center", fontsize=5.55,
                 fontweight="bold" if is_hl else "normal", color="black")
    ax2.add_patch(Rectangle((2.04, 0.16), 5.32, 0.84, facecolor="#F5F3FF", edgecolor="black", lw=0.75))
    ax2.text(4.70, 0.58, "Typed env.: ($p_{\\mathrm{pres}}$, $\\tau$, $\\hat{g}_v$, reach)\n0% drift | 100% 9B / 98.6% 7B obey",
             ha="center", va="center", fontsize=5.2, color="black")

    for (x1, y1, x2, y2) in [
        (1.66, 1.62, 2.04, 1.62),
        (4.32, 1.62, 4.68, 1.62),
        (7.36, 1.62, 7.76, 1.62),
        (1.66, 0.92, 2.04, 0.58),
        (7.36, 0.58, 7.76, 0.92),
    ]:
        ax2.annotate("", xy=(x2, y2), xytext=(x1, y1),
                     arrowprops=dict(arrowstyle="-|>", color="black", lw=0.85,
                                     mutation_scale=7.5, shrinkA=0, shrinkB=0))

    save_pdf(fig, "fig1_thesis_overview.pdf")


# =====================================================================
# FIGURE 2: PART 1 (Sec 4) — Why Coupled Architectures Degrade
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
    ax.text(1.0, 8.8, "Seq. L3\n(4.4%)", ha="center", va="bottom", fontsize=6.0, color=C_VERM)

    ax.text(1.18, 56.5, "52.2% (6/6,\n$p_{\\mathrm{fam}}=.011$)", ha="left", va="bottom",
            fontsize=6.1, fontweight="bold", color=C_PURPLE)
    ax.text(0.86, 41.2, "35.4%", ha="right", va="bottom", fontsize=6.0, color="#8A5A00")
    ax.text(0.86, 26.8, "33.3%", ha="right", va="top", fontsize=5.9, color=C_VERM)
    ax.text(3.12, 43.2, "42.6%", ha="left", va="center", fontsize=6.0, color="#8A5A00")
    ax.text(3.12, 35.8, "36.9%", ha="left", va="center", fontsize=6.0, color=C_VERM)
    ax.annotate("3$\\times$ still trails\n1$\\times$ L4", xy=(2.95, 52.8), xytext=(2.48, 66.5),
                ha="center", arrowprops=dict(arrowstyle="-|>", color="black", lw=0.75),
                fontsize=5.9, color="black")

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
              frameon=False, fontsize=5.55)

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
                fontsize=5.9, color="black")

    ax.axhline(51.1, color="black", linestyle=":", lw=0.85)
    ax.text(0.02, 52.3, "Blank chance (51.1%)", ha="left", va="bottom", fontsize=5.8, color="black")

    ax.annotate("L1 live SR: 74.7%", xy=(2.0, 78.6), xytext=(1.35, 86.2),
                ha="center", va="bottom",
                arrowprops=dict(arrowstyle="-|>", color=C_BLUE, lw=0.75),
                fontsize=6.0, fontweight="bold", color=C_BLUE)
    ax.annotate("Connector drift\ncollapses both", xy=(1.68, 59.8), xytext=(0.68, 59.5),
                ha="center", arrowprops=dict(arrowstyle="-|>", color=C_VERM, lw=0.85),
                fontsize=6.0, fontweight="bold", color=C_VERM)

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
              columnspacing=0.55, handletextpad=0.25, frameon=False, fontsize=5.6)

    # --- Panel (c): Layer-depth & resolution scaling ---
    ax = axes[2]
    xl = np.array([1, 2, 3, 4, 5])
    d1_mlp = [63.4, 72.6, 73.4, 68.2, 65.0]
    d1_lin = [57.2, 70.3, 68.4, 63.4, 59.6]
    fg_512 = [37.0, 41.9, 34.9, 32.5, 23.4]

    ax.axvline(0.5, color="#CBD5E1", linestyle=":", lw=0.9)
    ax.plot(xl, d1_mlp, "-o", color=C_PURPLE, ms=3.8, label="$\\delta_1$ (512$^2$ MLP)")
    ax.plot(xl, d1_lin, "--s", color=C_BLUE, ms=3.6, label="$\\delta_1$ (512$^2$ Lin)")
    ax.plot(xl, fg_512, "-^", color=C_VERM, ms=4.0, label="fgIoU (512$^2$)")
    ax.scatter([1, 5], [27.4, 13.9], marker="v", s=26, color=C_ORANGE, edgecolor="black", lw=0.45,
               zorder=6, label="fgIoU (256$^2$)")

    ax.axhline(73.7, color=C_BLUE, linestyle=":", lw=0.85)
    ax.text(5.22, 76.2, "Blind $\\delta_1$: 73.7%", ha="right", va="bottom", fontsize=5.8, color=C_BLUE)
    ax.axhline(13.1, color=C_VERM, linestyle=":", lw=0.85)
    ax.text(5.22, 10.6, "Blind fg: 13.1%", ha="right", va="top", fontsize=5.8, color=C_VERM)

    ax.scatter([0], [75.4], marker="*", s=60, color=C_TEAL, zorder=7)
    ax.text(0.0, 81.0, "75.4%", ha="center", va="bottom", fontsize=5.9, fontweight="bold", color=C_TEAL)
    ax.scatter([0], [18.0], marker="*", s=60, color=C_TEAL, zorder=7)
    ax.text(0.0, 22.8, "fg: 18.0%", ha="center", va="bottom", fontsize=5.7, color=C_TEAL)

    ax.annotate("L8 (+13.2)", xy=(2.0, 70.3), xytext=(1.55, 48.0),
                ha="center", arrowprops=dict(arrowstyle="-|>", color=C_BLUE, lw=0.75),
                fontsize=5.9, fontweight="bold", color=C_BLUE)
    ax.annotate("13.9%", xy=(5.0, 14.8), xytext=(4.25, 22.5),
                ha="center", arrowprops=dict(arrowstyle="-|>", color="#8A5A00", lw=0.75),
                fontsize=5.9, fontweight="bold", color="#8A5A00")

    ax.set_xticks([0, 1, 2, 3, 4, 5])
    ax.set_xticklabels(["DINO-L", "Mgr", "L8", "L16", "L24", "L32"], fontsize=6.3)
    ax.set_xlim(-0.48, 5.32)
    ax.set_yticks([0, 20, 40, 60, 80])
    ax.set_ylim(0, 92)
    ax.set_xlabel("SSL ref. | Qwen3.5-4B layer")
    ax.set_ylabel("Unfamiliar-room OOD (%)")
    ax.set_title("(c) Depth & resolution scaling", fontweight="bold", pad=26)
    ax.grid(axis="y", linestyle="--", alpha=0.28)
    ax.legend(loc="lower center", bbox_to_anchor=(0.48, 1.00), ncol=2,
              columnspacing=0.45, handletextpad=0.25, frameon=False, fontsize=5.45)

    save_pdf(fig, "fig2_part1_coupling_costs.pdf")


# =====================================================================
# FIGURE 3: PART 2 (Sec 5) — Why Naive Decoupling Fails
# (a) Blind Open-Loop Tool Collapse, (b) 5-Gain Inverse Scaling, (c) Pixel-Coupling Tax
# =====================================================================
def make_fig3():
    fig, axes = plt.subplots(1, 3, figsize=(7.60, 2.22),
                             gridspec_kw={"width_ratios": [1.00, 1.04, 1.00], "wspace": 0.34})

    # --- Panel (a): Open-Loop Blind RGB Tool Collapse ---
    ax = axes[0]
    envs = ["Calib.\nroom", "Held-out\n(fixed)", "3-arena\n(self-cal)"]
    vla_sr  = [1.1, 2.2, 2.2]
    tool_sr = [42.2, 5.6, 7.8]
    x = np.arange(len(envs))
    w = 0.34

    ax.bar(x - w/2, vla_sr, width=w, color=C_GRAY, edgecolor="black", linewidth=0.5, label="Best no-tool VLA")
    ax.bar([x[0] + w/2], [tool_sr[0]], width=w, color=C_BLUE, edgecolor="black", linewidth=0.5, label="RGB tool (calib.)")
    ax.bar(x[1:] + w/2, tool_sr[1:], width=w, color=C_VERM, edgecolor="black", linewidth=0.5, label="RGB tool (blind)")

    for i, (v, t) in enumerate(zip(vla_sr, tool_sr)):
        ax.text(x[i] - w/2, v + 1.1, f"{v:.1f}%", ha="center", va="bottom", fontsize=5.9, color="black")
        ax.text(x[i] + w/2, t + 1.1, f"{t:.1f}%", ha="center", va="bottom",
                fontsize=6.0, fontweight="bold", color=C_BLUE if i == 0 else C_VERM)

    ax.annotate("Blind collapse\n($p_{\\mathrm{fam}}=.141$)", xy=(2.0 + w/2, 12.2), xytext=(1.55, 31.5),
                ha="center", arrowprops=dict(arrowstyle="-|>", color=C_VERM, lw=0.8),
                fontsize=5.9, fontweight="bold", color=C_VERM)

    ax.set_xticks(x)
    ax.set_xticklabels(envs, fontsize=6.4)
    ax.set_yticks([0, 10, 20, 30, 40, 50])
    ax.set_ylim(0, 52)
    ax.set_xlabel("Evaluation regime")
    ax.set_ylabel("Unseen-pair SR (%)")
    ax.set_title("(a) Open-loop RGB tool collapse", fontweight="bold", pad=36)
    ax.grid(axis="y", linestyle="--", alpha=0.25)
    ax.legend(loc="lower center", bbox_to_anchor=(0.48, 1.00), ncol=2,
              columnspacing=0.40, handletextpad=0.22, frameon=False, fontsize=5.45)

    # --- Panel (b): Continuous 5-Gain Inverse-Physics Scaling ---
    ax = axes[1]
    gains = np.array([0.35, 0.60, 1.00, 1.40, 2.00])
    g_dense = np.linspace(0.35, 2.00, 100)
    ideal_s = np.clip(1.0 / g_dense, 0.5, 2.5)

    s_raw_img  = [0.93, 0.97, 1.00, 1.08, 1.21]
    s_form_img = [1.00, 1.00, 1.00, 1.00, 1.00]
    s_typ_img  = [1.67, 1.00, 1.00, 1.00, 0.57]
    s_typ_txt  = [2.00, 1.08, 1.00, 0.86, 0.50]

    ax.plot(g_dense, ideal_s, "--", color="black", lw=1.1, label="Ideal $1/g$ (max 2.5$\\times$)")
    ax.plot(gains, s_typ_txt, "-o", color=C_TEAL, ms=3.9, label="Typed $C_{\\mathrm{kin}}$ (text)")
    ax.plot(gains, s_typ_img, "-s", color=C_BLUE, ms=3.9, label="Typed $C_{\\mathrm{kin}}$ (img)")
    ax.plot(gains, s_form_img, ":^", color=C_VERM, ms=4.1, label="Formula (flat 1.0$\\times$)")
    ax.plot(gains, s_raw_img, "-.d", color=C_ORANGE, ms=3.7, label="Raw (wrong slope)")

    ax.fill_between(gains, s_typ_img, s_typ_txt, color=C_TEAL, alpha=0.14)
    ax.annotate("Wrong lexical\nslope (+)", xy=(2.0, 1.24), xytext=(1.32, 1.68),
                ha="center", arrowprops=dict(arrowstyle="-|>", color="#8A5A00", lw=0.75),
                fontsize=5.85, fontweight="bold", color="#8A5A00")

    ax.set_xscale("log")
    ax.xaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xticks(gains)
    ax.set_xticklabels(["0.35", "0.6", "1.0", "1.4", "2.0"], fontsize=6.5)
    ax.set_yticks([0.5, 1.0, 1.5, 2.0, 2.5])
    ax.set_ylim(0.35, 2.68)
    ax.set_xlabel("Actuator gain $g$ (log)")
    ax.set_ylabel("Mean chosen scale $s(g)$")
    ax.set_title("(b) Single-pass inverse scaling", fontweight="bold", pad=36)
    ax.grid(True, linestyle="--", alpha=0.25)
    ax.legend(loc="lower center", bbox_to_anchor=(0.48, 1.00), ncol=2,
              columnspacing=0.38, handletextpad=0.20, frameon=False, fontsize=5.35)

    # --- Panel (c): Cross-Scale & Cross-Family Pixel-Coupling Tax ---
    ax = axes[2]
    x_q35 = np.array([0.0, 1.0])
    x_q25 = 2.0

    ax.plot(x_q35, [68.5, 88.9], "--o", color=C_TEAL, ms=4.3, lw=1.45, label="Typed (text)")
    ax.plot(x_q35, [21.3, 68.5], "-s", color=C_BLUE, ms=4.4, lw=1.55, label="Typed (img)")
    ax.plot(x_q35, [29.6, 31.5], ":^", color=C_VERM, ms=4.2, lw=1.30, label="Formula (img)")
    ax.plot(x_q35, [25.9, 34.3], "-.d", color=C_ORANGE, ms=3.9, lw=1.20, label="Raw (img)")
    ax.fill_between(x_q35, [21.3, 68.5], [68.5, 88.9], color=C_VERM, alpha=0.12)

    ax.axvline(1.5, color="#CBD5E1", linestyle=":", lw=0.95)
    ax.scatter([x_q25 - 0.06], [57.4], marker="o", s=28, facecolor="white", edgecolor=C_TEAL, lw=1.25, zorder=6)
    ax.scatter([x_q25 + 0.06], [58.3], marker="s", s=30, color=C_BLUE, zorder=7)
    ax.scatter([x_q25], [25.9], marker="^", s=26, color=C_VERM, zorder=6)
    ax.scatter([x_q25], [15.7], marker="d", s=24, color=C_ORANGE, zorder=6)

    ax.annotate("", xy=(0.0, 23.2), xytext=(0.0, 66.5),
                arrowprops=dict(arrowstyle="<->", color=C_VERM, lw=0.85))
    ax.text(0.11, 45.0, "$-$47.2", ha="left", va="center", fontsize=5.9, fontweight="bold", color=C_VERM,
            bbox=dict(boxstyle="square,pad=0.08", fc="white", ec="none", alpha=0.88))
    ax.annotate("", xy=(1.0, 70.5), xytext=(1.0, 86.8),
                arrowprops=dict(arrowstyle="<->", color=C_VERM, lw=0.85))
    ax.text(0.89, 78.8, "$-$20.4", ha="right", va="center", fontsize=5.9, fontweight="bold", color=C_VERM,
            bbox=dict(boxstyle="square,pad=0.08", fc="white", ec="none", alpha=0.88))
    ax.text(1.98, 63.5, "58.3\n(+0.9)", ha="center", va="bottom", fontsize=5.8, fontweight="bold", color=C_BLUE)

    ax.text(0.0, 71.8, "68.5", ha="center", va="bottom", fontsize=5.9, fontweight="bold", color=C_TEAL)
    ax.text(1.0, 91.5, "88.9", ha="center", va="bottom", fontsize=5.9, fontweight="bold", color=C_TEAL)
    ax.text(0.0, 17.5, "21.3", ha="center", va="top", fontsize=5.9, fontweight="bold", color=C_PURPLE)
    ax.text(1.10, 67.5, "68.5", ha="left", va="center", fontsize=5.9, fontweight="bold", color=C_PURPLE)

    ax.axhline(33.3, color="black", linestyle=":", lw=0.85)
    ax.text(1.95, 35.0, "1.0$\\times$ floor", ha="center", va="bottom", fontsize=5.7, color="black")

    ax.set_xticks([0.0, 1.0, 2.0])
    ax.set_xticklabels(["Q3.5\n4B", "Q3.5\n9B", "Q2.5\n7B"], fontsize=6.5)
    ax.set_xlim(-0.34, 2.42)
    ax.set_yticks([20, 40, 60, 80, 100])
    ax.set_ylim(5, 103)
    ax.set_xlabel("Frozen VLM (family & size)")
    ax.set_ylabel("Latin-sq. inverse acc. (%)")
    ax.set_title("(c) Cross-family pixel tax", fontweight="bold", pad=36)
    ax.grid(axis="y", linestyle="--", alpha=0.28)
    ax.legend(loc="lower center", bbox_to_anchor=(0.48, 1.00), ncol=2,
              columnspacing=0.38, handletextpad=0.20, frameon=False, fontsize=5.45)

    save_pdf(fig, "fig3_part2_decoupling_gaps.pdf")


# =====================================================================
# FIGURE 4: PART 3 (Sec 6) — Unifying Both Worlds (PR50-A & PR50-B)
# (a) Depth Dissociation: Unseen CRN vs Open-Vocab FRESH_85 AUROC
# (b) Online 72/72 CRN Live Utility Ladder (VF-RUA reaches 86-90% of oracle!)
# (c) VLA-Side L8 vs L32 Early-Layer Tap Tradeoff (PR50-B)
# =====================================================================
def make_fig4():
    fig, axes = plt.subplots(1, 3, figsize=(7.68, 2.38),
                             gridspec_kw={"width_ratios": [0.98, 1.32, 0.94], "wspace": 0.56})

    # --- Panel (a): Disjoint-Room Presence Verifier Dissociation (PR50-A) ---
    ax = axes[0]
    models = ["ZS 4B", "L8", "L8+\nDINO", "L16", "L32"]
    crn_auc = [0.632, 0.826, 0.920, 0.837, 0.785]
    f85_auc = [0.936, 0.815, 0.812, 0.932, 0.944]
    xm = np.arange(len(models))
    w = 0.35

    ax.bar(xm - w/2, crn_auc, width=w, color=C_BLUE, edgecolor="black", lw=0.5,
           label="Unseen CRN rooms")
    ax.bar(xm + w/2, f85_auc, width=w, color=C_TEAL, edgecolor="black", lw=0.5,
           label="Unseen FRESH_85")

    ax.axhline(0.647, color=C_ORANGE, linestyle="--", lw=0.9)
    ax.text(2.45, 0.575, "Raw 9B (.647)", ha="center", va="center", fontsize=5.4, fontweight="bold",
            color="#8A5A00", bbox=dict(boxstyle="square,pad=0.10", fc="white", ec="none", alpha=0.90))

    for i, (c, f) in enumerate(zip(crn_auc, f85_auc)):
        if i == 0:
            ax.text(xm[i] - w/2, c - 0.015, f"{c:.2f}", ha="center", va="top",
                    fontsize=5.3, fontweight="bold", color="white")
        else:
            ax.text(xm[i] - w/2, c + 0.012, f"{c:.2f}", ha="center", va="bottom",
                    fontsize=5.3, fontweight="bold" if i == 2 else "normal",
                    color=C_PURPLE if i == 2 else "black")
        ax.text(xm[i] + w/2, f + 0.012, f"{f:.2f}", ha="center", va="bottom",
                fontsize=5.3, fontweight="bold" if i == 4 else "normal",
                color=C_TEAL if i == 4 else "black")

    ax.set_xticks(xm)
    ax.set_xticklabels(models, fontsize=6.0)
    ax.set_yticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    ax.set_ylim(0.50, 1.04)
    ax.set_xlabel("Frozen readout (18 disjoint rooms)")
    ax.set_ylabel("Object-presence AUROC")
    ax.set_title("(a) Depth role dissociation", fontweight="bold", pad=26)
    ax.grid(axis="y", linestyle="--", alpha=0.25)
    ax.legend(loc="lower center", bbox_to_anchor=(0.48, 1.00), ncol=2,
              columnspacing=0.40, handletextpad=0.20, frameon=False, fontsize=5.4)

    # --- Panel (b): Complete Online 72/72 CRN Live Utility Ladder ---
    ax = axes[1]
    arms = [
        "L3 J3$\\times$ + Typ. 9B",
        "Raw 9B (L4)",
        "Typed 7B (raw img)",
        "GDINO + Proprio",
        "Typed 9B (raw img)",
        "S1+S2 Hybrid*",
        "VF-RUA L8 (9B)",
        "VF-RUA L8+D (7B)",
        "VF-RUA L8+D (9B)",
        "VF-RUA L32 (9B)",
    ]
    utils = [-0.426, -0.042, 0.023, 0.083, 0.111, 0.222, 0.241, 0.319, 0.333, 0.352]
    colors = [C_VERM, C_ORANGE, "#A6CEE3", "#BDBDBD", C_SKY, "#9E9AC8",
              "#6BAED6", C_BLUE, C_PURPLE, C_TEAL]
    yp = np.arange(len(arms))

    bars = ax.barh(yp, utils, height=0.68, color=colors, edgecolor="black", linewidth=0.52)
    bars[5].set_hatch("///")  # Post-hoc hybrid clearly hatched vs online VF-RUA solid bars
    ax.axvline(0.0, color="black", lw=0.85)
    ax.axvline(0.389, color="black", linestyle="--", lw=1.0)
    ax.text(0.382, 0.35, "Oracle\n(+0.39)", ha="right", va="bottom", fontsize=5.4, color="black")

    for i, u in enumerate(utils):
        lbl = f"+{u:.2f}" if u >= 0 else f"$-${abs(u):.2f}"
        is_hl = i in (0, 8, 9)
        if i >= 7:
            ax.text(u - 0.016, yp[i], lbl, ha="right", va="center",
                    fontsize=5.55, fontweight="bold", color="white")
        elif i == 0:
            ax.text(u / 2.0, yp[i], lbl, ha="center", va="center",
                    fontsize=5.55, fontweight="bold", color="white")
        elif u >= 0:
            ax.text(u + 0.014, yp[i], lbl, ha="left", va="center",
                    fontsize=5.55, fontweight="bold" if is_hl else "normal", color="black")
        else:
            ax.text(u - 0.014, yp[i], lbl, ha="right", va="center",
                    fontsize=5.55, fontweight="bold" if is_hl else "normal", color=C_VERM)

    # Clean orthogonal bracket linking L3 J3x+Typ 9B (y=0) vs Online VF-RUA L8+D 9B (y=8)
    bx = -0.56
    ax.plot([bx, bx], [0.0, 8.0], color="black", lw=0.78)
    ax.plot([bx, bx + 0.04], [0.0, 0.0], color="black", lw=0.78)
    ax.plot([bx, bx + 0.04], [8.0, 8.0], color="black", lw=0.78)
    ax.text(bx + 0.03, 4.3, "Online VF-RUA:\n86-90% oracle\n(+$0.82$ Sc24,\n$p_{\\mathrm{all}}=.0024$)",
            ha="left", va="center", fontsize=5.35, fontweight="bold", color=C_PURPLE,
            bbox=dict(boxstyle="square,pad=0.08", fc="white", ec="none", alpha=0.92))

    ax.set_yticks(yp)
    ax.set_yticklabels(arms, fontsize=5.75)
    ax.set_xlim(-0.62, 0.45)
    ax.set_xticks([-0.4, -0.2, 0.0, 0.2, 0.4])
    ax.set_xticklabels(["$-$0.4", "$-$0.2", "0.0", "0.2", "0.4"], fontsize=6.4)
    ax.set_xlabel("Online CRN decision utility $U$")
    ax.set_title("(b) Online CRN utility (PR50-A)", fontweight="bold", pad=26)
    ax.grid(axis="x", linestyle="--", alpha=0.25)

    # --- Panel (c): VLA-Side Early-Layer L8 vs Deep L32 Tradeoff (PR50-B) ---
    ax = axes[2]
    cats = ["Y/N\n(0%)", "Live SR\n(0%)", "REL ZS\n(100%)", "Live SR\n(100%)"]
    l32_vals = [63.0, 72.0, 72.6, 74.7]
    l8_vals  = [99.9, 66.7, 72.7, 60.0]
    xc = np.arange(len(cats))
    wc = 0.35

    ax.bar(xc - wc/2, l32_vals, width=wc, color=C_GRAY, edgecolor="black", lw=0.5, label="Frozen-conn. L32")
    ax.bar(xc + wc/2, l8_vals, width=wc, color=C_PURPLE, edgecolor="black", lw=0.5, label="Frozen-conn. L8")

    for i, (v32, v8) in enumerate(zip(l32_vals, l8_vals)):
        ax.text(xc[i] - wc/2, v32 + 1.6, f"{v32:.0f}", ha="center", va="bottom", fontsize=5.6, color="black")
        ax.text(xc[i] + wc/2, v8 + 1.6, f"{v8:.0f}", ha="center", va="bottom",
                fontsize=5.7, fontweight="bold", color=C_PURPLE if i == 0 else "black")

    ax.annotate("0.00 upper LoRA\n(+36.9 pt format)", xy=(0.35, 99.5), xytext=(2.05, 102.0),
                ha="center", va="center",
                arrowprops=dict(arrowstyle="-|>", color=C_PURPLE, lw=0.75),
                fontsize=5.35, fontweight="bold", color=C_PURPLE)

    ax.set_xticks(xc)
    ax.set_xticklabels(cats, fontsize=5.95)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_ylim(0, 118)
    ax.set_xlabel("Frozen-connector L1 metric")
    ax.set_ylabel("Score (%)")
    ax.set_title("(c) VLA L8 vs. L32 (PR50-B)", fontweight="bold", pad=26)
    ax.grid(axis="y", linestyle="--", alpha=0.25)
    ax.legend(loc="lower center", bbox_to_anchor=(0.48, 1.00), ncol=2,
              columnspacing=0.35, handletextpad=0.20, frameon=False, fontsize=5.3)

    save_pdf(fig, "fig4_part3_unification.pdf")


if __name__ == "__main__":
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
    print("ALL 4 HELVETICA 1:1 PRINT-WIDTH ICML FIGURES GENERATED.")
