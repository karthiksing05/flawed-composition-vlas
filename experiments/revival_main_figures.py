#!/usr/bin/env python3
"""Generate 1:1 print-width ICML 2027 main figures (Figures 1-4) per Zhuang Liu Lab Figure Guide.

All 4 figures are sized at true ICML full-width (~6.9-7.2 in -> 6.62 in at 0.98\\textwidth,
scale ~0.92-0.96x) so 7.5-9.0 pt sans-serif text renders legibly at 100% PDF zoom, matching
the 9 pt ICML caption size with ZERO overlaps, ZERO spine crossings, and Okabe-Ito colorblind
safety.
"""
from __future__ import annotations

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Circle
import matplotlib.patheffects as pe
from PIL import Image

ROOT = "/nethome/ksingara3/flash/flawed-composition-vlas"
OUT_DIR = os.path.join(ROOT, "paper/icml2027_main/figures")
os.makedirs(OUT_DIR, exist_ok=True)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "mathtext.fontset": "dejavusans",
    "font.size": 7.6,
    "axes.titlesize": 8.4,
    "axes.labelsize": 7.8,
    "xtick.labelsize": 7.2,
    "ytick.labelsize": 7.2,
    "legend.fontsize": 6.7,
    "text.color": "black",
    "axes.labelcolor": "black",
    "axes.edgecolor": "black",
    "xtick.color": "black",
    "ytick.color": "black",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.8,
    "lines.linewidth": 1.5,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "figure.dpi": 300,
})

# Colorblind-safe Okabe-Ito / Zhuang-Liu-Lab palette
C_BLUE   = "#0072B2"   # Decoupled L4 / Typed C_kin (image)
C_PURPLE = "#483E8C"   # Primary highlight / L4 + Typed C_kin
C_VERM   = "#D55E00"   # Coupled / unfrozen / failure
C_ORANGE = "#E69F00"   # Raw numbers / intermediate
C_TEAL   = "#009E73"   # Text-only upper bound / SSL DINOv2-L
C_SKY    = "#56B4E9"   # Secondary positive (Typed 7B)
C_GRAY   = "#737373"   # Neutral baseline / L3
HALO     = [pe.withStroke(linewidth=2.0, foreground="white")]


def save_pdf(fig, name: str):
    path = os.path.join(OUT_DIR, name)
    fig.savefig(path, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    print(f"Saved {path}")


# =====================================================================
# FIGURE 1: Motivating Case Study (Left) + Signal-Flow Coupling Diagram (Right)
# Sized at 7.0 x 2.38 in (true 1:1 ICML full-width!)
# =====================================================================
def make_fig1():
    k_intact = np.array(Image.open(os.path.join(ROOT, "results/revival/same_room_scenes/G_intact_512.png")))
    k_del    = np.array(Image.open(os.path.join(ROOT, "results/revival/same_room_scenes/G_del_bowl_512.png")))

    fig = plt.figure(figsize=(7.60, 2.52))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.12, 1.0], wspace=0.14)

    # --- Panel (a): Real MuJoCo Motivating Case Study ---
    ax = fig.add_subplot(gs[0])
    ax.set_xlim(0, 10.2)
    ax.set_ylim(0, 5.2)
    ax.axis("off")
    ax.set_title("(a) Case study: B3 (0.35×) & missing target",
                 fontsize=8.0, fontweight="bold", pad=5, loc="left")

    # Real MuJoCo kitchen frames with crisp dashed callout circle on the black/metal bowl!
    crop_i = k_intact[130:440, 85:430]
    crop_d = k_del[130:440, 85:430]
    ins1 = ax.inset_axes([0.005, 0.51, 0.295, 0.46])
    ins1.imshow(crop_i)
    ins1.add_patch(Circle((172, 118), radius=42, fill=False, edgecolor="#00E5FF",
                          linestyle="--", linewidth=1.3))
    ins1.set_xticks([]); ins1.set_yticks([])
    for sp in ins1.spines.values():
        sp.set_color("black"); sp.set_linewidth(0.8)
    ins1.text(8, 30, "Intact (B3 0.35×)", fontsize=5.9, color="white", fontweight="bold",
              bbox=dict(boxstyle="square,pad=0.14", fc="black", alpha=0.80, ec="none"))

    ins2 = ax.inset_axes([0.005, 0.02, 0.295, 0.46])
    ins2.imshow(crop_d)
    ins2.add_patch(Circle((172, 118), radius=42, fill=False, edgecolor=C_VERM,
                          linestyle="--", linewidth=1.3))
    ins2.set_xticks([]); ins2.set_yticks([])
    for sp in ins2.spines.values():
        sp.set_color("black"); sp.set_linewidth(0.8)
    ins2.text(8, 30, "Target deleted", fontsize=5.9, color="white", fontweight="bold",
              bbox=dict(boxstyle="square,pad=0.14", fc=C_VERM, alpha=0.92, ec="none"))

    # Sharp black arrows from frames to 3 outcome boxes
    for ty in [4.25, 2.58, 0.90]:
        ax.annotate("", xy=(3.35, ty), xytext=(3.06, 2.58),
                    arrowprops=dict(arrowstyle="-|>", color="black", lw=0.9,
                                    mutation_scale=8, shrinkA=0, shrinkB=0))

    cards = [
        (3.52, 1.46, "#FDF0EB", C_VERM,
         "1. Coupled VLA / Shared S1 (L1–L3)",
         "Shared L3: 2.5× → 300 steps FAIL (U=−1)",
         "Unfrozen conn.: REL-680 → 50% chance"),
        (1.85, 1.46, "#FEF7E8", C_ORANGE,
         "2. Naive Decoupled RUA (Raw / Law)",
         "Raw / Law: 1.0× → 300 steps FAIL (U=−1)",
         "Blind RGB tool: drops 42.2% → 5.6%"),
        (0.14, 1.50, "#EBF3FC", C_PURPLE,
         "3. Decoupled L4 + Typed $\\mathcal{C}_{\\mathrm{kin}}$ (Ours)",
         "0.88× → 2.5× → 124 steps SOLVE (U=+1)",
         "Deleted bowl → safe HALT (U=0)"),
    ]
    for cy, ch, bg, ec, title, l1, l2 in cards:
        ax.add_patch(Rectangle((3.38, cy), 6.72, ch, facecolor=bg,
                               edgecolor=ec if ec == C_PURPLE else "black",
                               linewidth=1.3 if ec == C_PURPLE else 0.7))
        ax.text(3.54, cy + ch - 0.30, title, ha="left", va="center",
                fontsize=6.4, fontweight="bold", color=ec if ec != C_ORANGE else "#9A6700")
        ax.text(3.54, cy + ch - 0.75, l1, ha="left", va="center", fontsize=6.0, color="black")
        ax.text(3.54, cy + ch - 1.18, l2, ha="left", va="center", fontsize=6.0, color="black")

    # --- Panel (b): Signal-Flow Architectural Schematic (distinct from Table 1!) ---
    ax2 = fig.add_subplot(gs[1])
    ax2.set_xlim(0, 10.2)
    ax2.set_ylim(0, 5.2)
    ax2.axis("off")
    ax2.set_title("(b) Signal flow & three coupling cuts (L1 → L4)",
                  fontsize=8.0, fontweight="bold", pad=5, loc="left")

    # Top row: Coupled VLA (L1) shared pipeline
    ax2.text(0.08, 4.72, "Coupled VLA (L1): shared gradients & deep tokens",
             fontsize=6.3, fontweight="bold", color=C_VERM, va="center")
    l1_boxes = [
        (0.08, 3.68, 1.85, 0.76, "RGB +\nText", "#F8FAFC", "black"),
        (2.35, 3.68, 2.05, 0.76, "Unfrozen\nconnector", "#FDF0EB", C_VERM),
        (4.82, 3.68, 2.25, 0.76, "Deep LLM\n(L32 tokens)", "#FDF0EB", C_VERM),
        (7.50, 3.68, 2.60, 0.76, "Shared S1\npolicy", "#FDF0EB", C_VERM),
    ]
    for bx, by, bw, bh, txt, bg, ec in l1_boxes:
        ax2.add_patch(Rectangle((bx, by), bw, bh, facecolor=bg, edgecolor=ec, lw=0.9))
        ax2.text(bx + bw/2, by + bh/2, txt, ha="center", va="center", fontsize=6.1, color="black")
    for x1, x2 in [(1.93, 2.35), (4.40, 4.82), (7.07, 7.50)]:
        ax2.annotate("", xy=(x2, 4.06), xytext=(x1, 4.06),
                     arrowprops=dict(arrowstyle="-|>", color="black", lw=0.9, mutation_scale=8))
    ax2.annotate("", xy=(2.40, 3.56), xytext=(8.80, 3.56),
                 arrowprops=dict(arrowstyle="-|>", color=C_VERM, lw=1.0, ls="--", mutation_scale=8))
    ax2.text(5.60, 3.28, "Motor gradients & room clash across shared weights",
             ha="center", va="center", fontsize=5.7, color=C_VERM)

    ax2.plot([0.08, 10.10], [2.94, 2.94], color="#CBD5E1", lw=0.8)
    ax2.text(5.09, 2.68, "L2 insulates S2 (shared S1)  |  L3 freezes S2 (shared S1)",
             ha="center", va="center", fontsize=5.7, color="#475569")

    ax2.text(0.08, 2.28, "Decoupled L4 + Typed $\\mathcal{C}_{\\mathrm{kin}}$: severed cuts & typed body",
             fontsize=6.3, fontweight="bold", color=C_PURPLE, va="center")

    l4_top = [
        (0.08, 0.72, 1.55, 1.24, "RGB +\nText +\nSweep", "#F8FAFC", "black"),
        (2.05, 1.22, 1.95, 0.74, "Frozen\nconnector", "#E6F6F1", C_TEAL),
        (4.42, 1.22, 2.62, 0.74, "Frozen S2 VLM\n+ Typed $\\mathcal{C}_{\\mathrm{kin}}$", "#EBF3FC", C_PURPLE),
        (7.46, 0.72, 2.64, 1.24, "Isolated S1\nskill bank\n(12×r8 / gate)", "#EBF3FC", C_BLUE),
    ]
    for bx, by, bw, bh, txt, bg, ec in l4_top:
        ax2.add_patch(Rectangle((bx, by), bw, bh, facecolor=bg, edgecolor=ec, lw=1.1 if ec == C_PURPLE else 0.9))
        ax2.text(bx + bw/2, by + bh/2, txt, ha="center", va="center", fontsize=6.0,
                 fontweight="bold" if ec == C_PURPLE else "normal", color="black")
    ax2.add_patch(Rectangle((2.05, 0.16), 4.99, 0.78, facecolor="#E6F6F1", edgecolor=C_TEAL, lw=0.9))
    ax2.text(4.545, 0.55, "Early masks (Merger / L8)\n+ SSL depth (DINOv2-L)",
             ha="center", va="center", fontsize=5.8, color="black")

    for (x1, y1, x2, y2) in [
        (1.63, 1.59, 2.05, 1.59),
        (4.00, 1.59, 4.42, 1.59),
        (7.04, 1.59, 7.46, 1.59),
        (1.63, 0.90, 2.05, 0.55),
        (7.04, 0.55, 7.46, 0.95),
    ]:
        ax2.annotate("", xy=(x2, y2), xytext=(x1, y1),
                     arrowprops=dict(arrowstyle="-|>", color="black", lw=0.9, mutation_scale=8))

    save_pdf(fig, "fig1_thesis_overview.pdf")


# =====================================================================
# FIGURE 2: ACT I — Three Scaling & Interference Curves (7.25 x 2.30 in)
# =====================================================================
def make_fig2():
    fig, axes = plt.subplots(1, 3, figsize=(7.30, 2.32),
                             gridspec_kw={"width_ratios": [1.0, 1.04, 1.12], "wspace": 0.34})

    # --- Panel (a): Compute scaling vs. L4 isolation ---
    ax = axes[0]
    xs_comp = [1.0, 3.0]
    joint_pinned = [35.4, 42.6]
    joint_sd     = [5.2, 7.1]

    ax.errorbar(xs_comp, joint_pinned, yerr=joint_sd, fmt="-s", color=C_ORANGE, ms=5.0,
                capsize=2.6, lw=1.6, label="Joint-12 (pinned)")
    # Plot Replay-3x pinned (filled) connected via dotted line to PR38-B pilot Replay-1x (open!)
    ax.plot([1.0, 3.0], [33.3, 36.9], ":", color=C_VERM, lw=1.3)
    ax.scatter([1.0], [33.3], marker="^", s=34, facecolor="white", edgecolor=C_VERM, lw=1.2, zorder=5,
               label="Replay 1× (pilot)")
    ax.errorbar([3.0], [36.9], yerr=[4.9], fmt="^", color=C_VERM, ms=5.2, capsize=2.6, lw=1.4, zorder=6,
                label="Replay 3× (pinned)")
    ax.errorbar([1.0], [52.2], yerr=[5.6], fmt="o", color=C_BLUE, ms=6.2, capsize=2.8,
                lw=1.7, zorder=7, label="Isolated L4 (1×)")
    ax.axhline(52.2, color=C_BLUE, linestyle=":", lw=1.0, alpha=0.85)

    ax.scatter([1.0], [4.4], marker="x", s=36, color=C_VERM, linewidths=1.5, zorder=5)
    ax.text(1.0, 8.8, "Seq. L3\n(4.4%)", ha="center", va="bottom", fontsize=6.4, color=C_VERM)

    # Clean non-overlapping value labels
    ax.text(1.16, 53.5, "52.2% (6/6,\n$p_{\\mathrm{fam}}=.011$)", ha="left", va="bottom",
            fontsize=6.5, fontweight="bold", color=C_PURPLE)
    ax.text(0.95, 42.5, "35.4%", ha="center", va="bottom", fontsize=6.4, color="#9A6700")
    ax.text(0.95, 25.0, "33.3%", ha="center", va="top", fontsize=6.2, color=C_VERM)
    ax.text(2.85, 49.5, "42.6%", ha="right", va="bottom", fontsize=6.4, color="#9A6700")
    ax.text(2.85, 30.8, "36.9%", ha="right", va="top", fontsize=6.4, color=C_VERM)
    ax.annotate("3× still trails\n1× L4", xy=(3.0, 52.0), xytext=(2.45, 65.5),
                ha="center", arrowprops=dict(arrowstyle="-|>", color="black", lw=0.8),
                fontsize=6.3, color="black")

    ax.set_xticks([1.0, 3.0])
    ax.set_xticklabels(["1× (3k)", "3× (9k)"])
    ax.set_xlim(0.55, 3.40)
    ax.set_yticks([0, 20, 40, 60, 80])
    ax.set_ylim(0, 80)
    ax.set_xlabel("Training compute")
    ax.set_ylabel("All-12 same-room SR (%)")
    ax.set_title("(a) Compute scaling vs. L4", fontweight="bold", pad=27)
    ax.grid(axis="y", linestyle="--", alpha=0.28)
    leg = ax.legend(loc="lower right", frameon=True, framealpha=0.95, edgecolor="#CBD5E1",
                    fontsize=5.8, handletextpad=0.3, borderpad=0.25)
    leg.get_frame().set_linewidth(0.6)

    # --- Panel (b): LR scaling & connector drift ---
    ax = axes[1]
    xlr = [0, 1, 2]
    frz_l4 = [79.1, 80.4, 76.9]
    frz_l1 = [79.1, 77.7, 78.1]
    unf_l4 = [79.1, 73.8, 53.8]
    unf_l1 = [79.1, 71.2, 50.2]

    ax.plot(xlr, frz_l4, "-o", color=C_TEAL, ms=4.4, label="L4-Tool (frz.)")
    ax.plot(xlr, frz_l1, "--s", color=C_BLUE, ms=4.4, label="L1 (frz.)")
    ax.plot(xlr, unf_l4, "-^", color=C_ORANGE, ms=4.6, label="L4-Tool (unfrz.)")
    ax.plot(xlr, unf_l1, "-D", color=C_VERM, ms=4.4, label="L1 (unfrz.)")

    ax.scatter([2.0], [51.8], marker="*", s=70, color="black", zorder=7)
    ax.text(1.92, 46.2, "OpenVLA-OFT (51.8%)", ha="right", va="top", fontsize=6.2, color="black")

    ax.axhline(51.1, color="black", linestyle=":", lw=0.9)
    ax.text(0.02, 52.2, "Blank chance (51.1%)", ha="left", va="bottom", fontsize=6.1, color="black")

    ax.text(1.98, 82.0, "L1 SR: 74.7%", ha="right", va="bottom", fontsize=6.4, fontweight="bold", color=C_BLUE)
    # Place annotation cleanly in OPEN lower-left space away from curves!
    ax.annotate("Connector drift\ncollapses both", xy=(1.68, 59.5), xytext=(0.72, 58.0),
                ha="center", arrowprops=dict(arrowstyle="-|>", color=C_VERM, lw=0.9),
                fontsize=6.3, fontweight="bold", color=C_VERM)

    ax.set_xticks(xlr)
    ax.set_xticklabels(["Base\n(0)", "1e−4", "3e−4"])
    ax.set_xlim(-0.18, 2.18)
    ax.set_yticks([40, 50, 60, 70, 80, 90])
    ax.set_ylim(38, 92)
    ax.set_xlabel("Learning rate")
    ax.set_ylabel("REL-680 probe CV (%)")
    ax.set_title("(b) Connector drift vs. LR", fontweight="bold", pad=27)
    ax.grid(axis="y", linestyle="--", alpha=0.28)
    # Clean 2x2 legend strictly ABOVE plot (zero spine/tick overlap!)
    ax.legend(loc="lower center", bbox_to_anchor=(0.50, 1.00), ncol=2,
              columnspacing=0.6, handletextpad=0.3, frameon=False, fontsize=5.9)

    # --- Panel (c): Layer-depth & resolution scaling ---
    ax = axes[2]
    layers = ["Mgr", "L8", "L16", "L24", "L32"]
    xl = np.arange(len(layers))
    d1_mlp = [63.4, 72.6, 73.4, 68.2, 65.0]
    d1_lin = [57.2, 70.3, 68.4, 63.4, 59.6]
    fg_512 = [37.0, 41.9, 34.9, 32.5, 23.4]

    ax.plot(xl, d1_mlp, "-o", color=C_PURPLE, ms=4.0, label="$\\delta_1$ (512² MLP)")
    ax.plot(xl, d1_lin, "--s", color=C_BLUE, ms=3.8, label="$\\delta_1$ (512² Lin)")
    ax.plot(xl, fg_512, "-^", color=C_VERM, ms=4.2, label="fgIoU (512²)")
    ax.plot([0, 4], [27.4, 13.9], ":v", color=C_ORANGE, ms=4.2, lw=1.3, label="fgIoU (256² endpts)")

    ax.axhline(73.7, color=C_BLUE, linestyle=":", lw=0.9)
    # Put blind prior cleanly on right BELOW dotted line (no collision with DINOv2-L!)
    ax.text(4.15, 76.2, "Blind $\\delta_1$: 73.7%", ha="right", va="bottom", fontsize=6.1, color=C_BLUE)
    ax.axhline(13.1, color=C_VERM, linestyle=":", lw=0.9)
    ax.text(4.15, 11.2, "Blind fg: 13.1%", ha="right", va="top", fontsize=6.1, color=C_VERM)

    ax.scatter([0], [75.4], marker="*", s=65, color=C_TEAL, zorder=7)
    ax.text(0.12, 81.5, "DINOv2-L: 75.4%", ha="left", va="bottom", fontsize=6.2, fontweight="bold", color=C_TEAL)
    ax.scatter([0], [18.0], marker="*", s=65, color=C_TEAL, zorder=7)
    ax.text(0.14, 18.0, "DINOv2-L fg: 18%", va="center", fontsize=6.1, color=C_TEAL)

    ax.annotate("L8 (+13.2)", xy=(1.0, 70.3), xytext=(0.40, 48.0),
                ha="center", arrowprops=dict(arrowstyle="-|>", color=C_BLUE, lw=0.8),
                fontsize=6.2, fontweight="bold", color=C_BLUE)
    ax.annotate("13.9%", xy=(4.0, 14.4), xytext=(3.15, 21.5),
                ha="center", arrowprops=dict(arrowstyle="-|>", color="#9A6700", lw=0.8),
                fontsize=6.2, fontweight="bold", color="#9A6700")

    ax.set_xticks(xl)
    ax.set_xticklabels(layers)
    ax.set_xlim(-0.28, 4.25)
    ax.set_yticks([0, 20, 40, 60, 80])
    ax.set_ylim(3, 91)
    ax.set_xlabel("Qwen3.5-4B layer")
    ax.set_ylabel("Unfamiliar-room OOD (%)")
    ax.set_title("(c) Depth & resolution scaling", fontweight="bold", pad=27)
    ax.grid(axis="y", linestyle="--", alpha=0.28)
    ax.legend(loc="lower center", bbox_to_anchor=(0.48, 1.00), ncol=2,
              columnspacing=0.5, handletextpad=0.3, frameon=False, fontsize=5.7)

    save_pdf(fig, "fig2_act1_cost_of_coupling.pdf")


# =====================================================================
# FIGURE 3: ACT II — Gain Scaling, Cross-Scale/Family, Horizontal CRN Utility
# Sized at 7.35 x 2.38 in (true 1:1 ICML print width!)
# =====================================================================
def make_fig3():
    fig, axes = plt.subplots(1, 3, figsize=(7.55, 2.55),
                             gridspec_kw={"width_ratios": [1.0, 1.0, 1.15], "wspace": 0.52})

    # --- Panel (a): Continuous 5-Gain Inverse-Physics Scaling ---
    ax = axes[0]
    gains = np.array([0.35, 0.60, 1.00, 1.40, 2.00])
    g_dense = np.linspace(0.35, 2.00, 100)
    ideal_s = np.clip(1.0 / g_dense, 0.5, 2.5)

    s_raw_img  = [0.93, 0.97, 1.00, 1.08, 1.21]
    s_form_img = [1.00, 1.00, 1.00, 1.00, 1.00]
    s_typ_img  = [1.67, 1.00, 1.00, 1.00, 0.57]
    s_typ_txt  = [2.00, 1.08, 1.00, 0.86, 0.50]

    ax.plot(g_dense, ideal_s, "--", color="black", lw=1.2, label="Ideal $1/g$ (max 2.5×)")
    ax.plot(gains, s_typ_txt, "-o", color=C_TEAL, ms=4.2, label="Typed $\\mathcal{C}_{\\mathrm{kin}}$ (text)")
    ax.plot(gains, s_typ_img, "-s", color=C_BLUE, ms=4.2, label="Typed $\\mathcal{C}_{\\mathrm{kin}}$ (image)")
    ax.plot(gains, s_form_img, ":^", color=C_VERM, ms=4.4, label="Formula (flat 1.0×)")
    ax.plot(gains, s_raw_img, "-.d", color=C_ORANGE, ms=4.0, label="Raw (wrong slope)")

    ax.fill_between(gains, s_typ_img, s_typ_txt, color=C_TEAL, alpha=0.14)
    ax.annotate("Wrong lexical\nslope (+)", xy=(2.0, 1.22), xytext=(1.38, 1.62),
                ha="center", arrowprops=dict(arrowstyle="-|>", color="#9A6700", lw=0.8),
                fontsize=6.2, fontweight="bold", color="#9A6700")

    ax.set_xscale("log")
    ax.xaxis.set_minor_formatter(plt.NullFormatter())
    ax.set_xticks(gains)
    ax.set_xticklabels(["0.35", "0.60", "1.0", "1.4", "2.0"])
    ax.set_yticks([0.5, 1.0, 1.5, 2.0, 2.5])
    ax.set_ylim(0.35, 2.65)
    ax.set_xlabel("Actuator gain $g$ (log)")
    ax.set_ylabel("Mean chosen scale $s(g)$")
    ax.set_title("(a) Inverse-physics scaling", fontweight="bold", pad=34)
    ax.grid(True, linestyle="--", alpha=0.25)
    ax.legend(loc="lower center", bbox_to_anchor=(0.48, 1.00), ncol=2,
              columnspacing=0.45, handletextpad=0.25, frameon=False, fontsize=5.4)

    # --- Panel (b): Cross-Scale & Cross-Family Comparison (NO misleading shading across 7B!) ---
    ax = axes[1]
    # Categorical evenly spaced x-positions: 0=Q3.5-4B, 1=Q3.5-9B (same family!), 2=Q2.5-7B (cross-family!)
    x_q35 = np.array([0.0, 1.0])
    x_q25 = 2.0

    # Qwen3.5 family (4B -> 9B): solid/dashed lines + pink pixel-tax band strictly within Qwen3.5!
    ax.plot(x_q35, [68.5, 88.9], "--o", color=C_TEAL, ms=4.8, lw=1.6, label="Typed (text)")
    ax.plot(x_q35, [21.3, 68.5], "-s", color=C_BLUE, ms=5.0, lw=1.7, label="Typed (image)")
    ax.plot(x_q35, [29.6, 31.5], ":^", color=C_VERM, ms=4.6, lw=1.4, label="Formula (img)")
    ax.plot(x_q35, [25.9, 34.3], "-.d", color=C_ORANGE, ms=4.3, lw=1.3, label="Raw (img)")
    ax.fill_between(x_q35, [21.3, 68.5], [68.5, 88.9], color=C_VERM, alpha=0.12)

    # Subtle vertical separator for cross-family Qwen2.5-VL-7B!
    ax.axvline(1.5, color="#CBD5E1", linestyle=":", lw=1.0)
    # Qwen2.5-VL-7B markers (both text 57.4% & image 58.3% -> +0.9 pt, ZERO negative pixel tax!)
    ax.scatter([x_q25], [57.4], marker="o", s=34, facecolor="white", edgecolor=C_TEAL, lw=1.3, zorder=6)
    ax.scatter([x_q25], [58.3], marker="s", s=36, color=C_BLUE, zorder=7)
    ax.scatter([x_q25], [25.9], marker="^", s=32, color=C_VERM, zorder=6)
    ax.scatter([x_q25], [15.7], marker="d", s=28, color=C_ORANGE, zorder=6)

    # Pixel-tax arrows strictly on Qwen3.5-4B and Qwen3.5-9B (clean white pill, zero arrow overlap)
    ax.annotate("", xy=(0.0, 23.0), xytext=(0.0, 66.8),
                arrowprops=dict(arrowstyle="<->", color=C_VERM, lw=0.9))
    ax.text(0.11, 45.0, "−47.2", ha="left", va="center", fontsize=6.2, fontweight="bold", color=C_VERM,
            bbox=dict(boxstyle="square,pad=0.10", fc="white", ec="none", alpha=0.88))
    ax.annotate("", xy=(1.0, 70.2), xytext=(1.0, 87.2),
                arrowprops=dict(arrowstyle="<->", color=C_VERM, lw=0.9))
    ax.text(0.89, 78.8, "−20.4", ha="right", va="center", fontsize=6.2, fontweight="bold", color=C_VERM,
            bbox=dict(boxstyle="square,pad=0.10", fc="white", ec="none", alpha=0.88))
    ax.text(2.0, 63.0, "58.3\n(+0.9 tax)", ha="center", va="bottom", fontsize=6.1, fontweight="bold", color=C_BLUE)

    # Value labels
    ax.text(0.0, 71.5, "68.5", ha="center", va="bottom", fontsize=6.3, fontweight="bold", color=C_TEAL)
    ax.text(1.0, 91.5, "88.9", ha="center", va="bottom", fontsize=6.3, fontweight="bold", color=C_TEAL)
    ax.text(0.0, 17.5, "21.3", ha="center", va="top", fontsize=6.3, fontweight="bold", color=C_PURPLE)
    ax.text(1.0, 64.5, "68.5", ha="center", va="top", fontsize=6.3, fontweight="bold", color=C_PURPLE)

    ax.axhline(33.3, color="black", linestyle=":", lw=0.85)
    ax.text(2.35, 34.8, "1.0× floor", ha="right", va="bottom", fontsize=5.9, color="black")

    ax.set_xticks([0.0, 1.0, 2.0])
    ax.set_xticklabels(["Q3.5\n4B", "Q3.5\n9B", "Q2.5\n7B"])
    ax.set_xlim(-0.35, 2.42)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_ylim(5, 102)
    ax.set_xlabel("Frozen VLM (family & size)")
    ax.set_ylabel("Latin-sq. inverse acc. (%)")
    ax.set_title("(b) Cross-scale & family", fontweight="bold", pad=34)
    ax.grid(axis="y", linestyle="--", alpha=0.25)
    ax.legend(loc="lower center", bbox_to_anchor=(0.50, 1.00), ncol=2,
              columnspacing=0.5, handletextpad=0.25, frameon=False, fontsize=5.6)

    # --- Panel (c): Horizontal Bar Chart for 72/72 CRN Live Utility (ZERO tick merging!) ---
    ax = axes[2]
    methods = [
        "L3 J3× raw",
        "L3 J3× + Typ 9B",
        "Open-Loop 9B",
        "Raw 9B (L4)",
        "Typed 7B (L4)",
        "Proprio switch",
        "GDINO + Prop.",
        "Typed 9B (L4)",
    ]
    vals   = [-0.611, -0.426, -0.056, -0.042, +0.023, +0.056, +0.083, +0.111]
    colors = [C_VERM, "#E69B80", C_GRAY, C_ORANGE, C_SKY, "#A3A3A3", C_TEAL, C_PURPLE]
    y = np.arange(len(methods))

    ax.barh(y, vals, height=0.64, color=colors, edgecolor="black", linewidth=0.5)
    ax.axvline(0.0, color="black", lw=0.9)
    ax.axvline(0.389, color="black", linestyle="--", lw=0.95)
    ax.text(0.375, 0.25, "Oracle\n(+0.39)", ha="right", va="bottom", fontsize=6.1, color="black")

    for i, v in enumerate(vals):
        if v >= 0:
            ax.text(v + 0.02, y[i], f"{v:+.2f}", ha="left", va="center",
                    fontsize=6.4, fontweight="bold" if i == 7 else "normal",
                    color=C_PURPLE if i == 7 else "black")
        else:
            ax.text(v - 0.02, y[i], f"{v:+.2f}", ha="right", va="center",
                    fontsize=6.4, fontweight="bold" if i == 1 else "normal",
                    color=C_VERM if i <= 1 else "black")

    # Clean +0.54 isolation bracket strictly inside axes!
    ax.annotate("", xy=(0.06, 6.85), xytext=(-0.42, 1.45),
                arrowprops=dict(arrowstyle="<->", color=C_PURPLE, lw=0.9,
                                connectionstyle="arc3,rad=-0.26"))
    ax.text(-0.44, 4.40, "Same gate:\nL4 > L3 (+0.54,\n$p_{\\mathrm{all}}=.027$)",
            ha="center", va="center", fontsize=5.8, fontweight="bold", color=C_PURPLE,
            bbox=dict(boxstyle="square,pad=0.14", fc="white", alpha=0.92, ec="none"))

    ax.set_yticks(y)
    ax.set_yticklabels(methods, fontsize=6.4)
    ax.set_xticks([-0.6, -0.3, 0.0, 0.3])
    ax.set_xlim(-0.84, 0.44)
    ax.set_xlabel("Live CRN decision utility $U$")
    ax.set_title("(c) 72/72 CRN live utility", fontweight="bold", pad=34)
    ax.grid(axis="x", linestyle="--", alpha=0.25)

    save_pdf(fig, "fig3_act2_grounding_and_interfaces.pdf")


# =====================================================================
# FIGURE 4: Visual Mechanism Diagnostics (7.10 x 2.18 in, true 1:1 width!)
# =====================================================================
def make_fig4():
    z = np.load(os.path.join(ROOT, "results/revival/r48_a_native512_layer_probes/native512_dense_pack.npz"),
                allow_pickle=True)
    ood_rgb = z["ood_rgb512"][134]
    ood_mask128 = z["ood_mask128"][134].astype(float)
    blind_prior64 = z["tr_mask64"].astype(float).mean(axis=0)

    fig = plt.figure(figsize=(7.15, 2.22))
    gs = fig.add_gridspec(1, 3, width_ratios=[0.98, 1.04, 1.12], wspace=0.34)

    # --- Panel (a): Real OOD 512^2 Mask + Closed 4-Sided Blind Prior Inset ---
    ax = fig.add_subplot(gs[0])
    ax.imshow(ood_rgb)
    mask_512 = np.array(Image.fromarray((ood_mask128 * 255).astype(np.uint8)).resize((512, 512), Image.NEAREST)) > 127
    ax.contour(mask_512, levels=[0.5], colors=["#00E5FF"], linewidths=1.3)
    overlay = np.zeros((512, 512, 4))
    overlay[mask_512] = [0.0, 0.90, 1.0, 0.22]
    ax.imshow(overlay)
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(True); sp.set_color("black"); sp.set_linewidth(0.8)
    ax.set_title("(a) OOD 512² mask vs. prior", fontweight="bold", fontsize=8.0, pad=25)

    # Closed 4-sided inset padded cleanly inside top-right corner
    ins = ax.inset_axes([0.55, 0.54, 0.41, 0.41])
    ins.imshow(blind_prior64, cmap="magma", vmin=0, vmax=max(0.35, blind_prior64.max()))
    ins.set_xticks([]); ins.set_yticks([])
    ins.text(0.50, 0.94, "Blind prior", transform=ins.transAxes, ha="center", va="top",
             fontsize=5.8, color="white", fontweight="bold",
             bbox=dict(boxstyle="square,pad=0.12", fc="black", alpha=0.72, ec="none"))
    for sp in ins.spines.values():
        sp.set_visible(True); sp.set_color("white"); sp.set_linewidth(1.0)

    # Clean bottom caption strictly BELOW the image frame (zero overflow!)
    ax.set_xlabel("Cyan: GT | L8 41.9% → L32 23.4%\n(256²: 13.9% vs. 13.1% prior)",
                  fontsize=6.3, labelpad=4)

    # --- Panel (b): Open-Loop Blind Tool Collapse (ALL bar colors in legend!) ---
    ax = axes_b = fig.add_subplot(gs[1])
    envs = ["Calib.\nroom", "Unused\n(fixed)", "3-arena\n(self-cal)"]
    vla_sr  = [1.1, 2.2, 2.2]
    tool_sr = [42.2, 5.6, 7.8]
    x = np.arange(len(envs))
    w = 0.34

    ax.bar(x - w/2, vla_sr, width=w, color=C_GRAY, edgecolor="black", linewidth=0.5, label="Best no-tool VLA")
    ax.bar([x[0] + w/2], [tool_sr[0]], width=w, color=C_BLUE, edgecolor="black", linewidth=0.5, label="RGB tool (calib.)")
    ax.bar(x[1:] + w/2, tool_sr[1:], width=w, color=C_VERM, edgecolor="black", linewidth=0.5, label="RGB tool (blind)")

    for i, (v, t) in enumerate(zip(vla_sr, tool_sr)):
        ax.text(x[i] - w/2, v + 1.1, f"{v:.1f}%", ha="center", va="bottom", fontsize=6.3, color="black")
        ax.text(x[i] + w/2, t + 1.1, f"{t:.1f}%", ha="center", va="bottom",
                fontsize=6.6, fontweight="bold", color=C_PURPLE if i == 0 else C_VERM)

    ax.annotate("Blind collapse\n($p_{\\mathrm{fam}}=.141$)", xy=(1.55 + w/2, 11.5), xytext=(1.55, 29.0),
                ha="center", arrowprops=dict(arrowstyle="-|>", color=C_VERM, lw=0.9),
                fontsize=6.4, fontweight="bold", color=C_VERM)

    ax.set_xticks(x)
    ax.set_xticklabels(envs, fontsize=6.8)
    ax.set_yticks([0, 10, 20, 30, 40, 50])
    ax.set_ylim(0, 52)
    ax.set_ylabel("Unseen-pair SR (%)")
    ax.set_title("(b) Open-loop tool collapse", fontweight="bold", fontsize=8.0, pad=25)
    ax.grid(axis="y", linestyle="--", alpha=0.25)
    ax.legend(loc="lower center", bbox_to_anchor=(0.48, 1.00), ncol=2,
              columnspacing=0.45, handletextpad=0.25, frameon=False, fontsize=5.5)

    # --- Panel (c): Exact Token-Probability Flip (Task 24, B3 0.35x) ---
    ax = fig.add_subplot(gs[2])
    ctrls = ["1.0×\n(stalls)", "2.5×\n(correct)", "0.5×\n(slow)"]
    p_raw  = [0.38, 0.11, 0.33]
    p_form = [0.29, 0.07, 0.22]
    p_typ  = [0.20, 0.26, 0.06]
    xc = np.arange(3)
    wc = 0.27

    ax.bar(xc - wc, p_raw, width=wc * 0.94, color=C_ORANGE, edgecolor="black", linewidth=0.5, label="Raw")
    ax.bar(xc, p_form, width=wc * 0.94, color=C_VERM, edgecolor="black", linewidth=0.5, label="Formula")
    ax.bar(xc + wc, p_typ, width=wc * 0.94, color=C_PURPLE, edgecolor="black", linewidth=0.5, label="Typed $\\mathcal{C}_{\\mathrm{kin}}$")

    for i in range(3):
        ax.text(xc[i] - wc, p_raw[i] + 0.011, f".{int(round(p_raw[i]*100)):02d}", ha="center", va="bottom", fontsize=5.9)
        ax.text(xc[i], p_form[i] + 0.011, f".{int(round(p_form[i]*100)):02d}", ha="center", va="bottom",
                fontsize=5.9, color="#A83800")
        ax.text(xc[i] + wc, p_typ[i] + 0.011, f".{int(round(p_typ[i]*100)):02d}", ha="center", va="bottom",
                fontsize=6.1, fontweight="bold", color=C_PURPLE)

    ax.annotate("$\\mathcal{C}_{\\mathrm{kin}}$ flips argmax\nto 2.5× (124 steps)", xy=(1 + wc, 0.295), xytext=(1.42, 0.42),
                ha="center", arrowprops=dict(arrowstyle="-|>", color=C_PURPLE, lw=0.9),
                fontsize=6.4, fontweight="bold", color=C_PURPLE)

    ax.set_xticks(xc)
    ax.set_xticklabels(ctrls, fontsize=6.8)
    ax.set_yticks([0.0, 0.1, 0.2, 0.3, 0.4, 0.5])
    ax.set_ylim(0, 0.52)
    ax.set_ylabel("Action-option prob.")
    ax.set_title("(c) Prob. flip (Task 24, B3 0.35×)", fontweight="bold", fontsize=8.0, pad=25)
    ax.grid(axis="y", linestyle="--", alpha=0.25)
    ax.legend(loc="lower center", bbox_to_anchor=(0.50, 1.00), ncol=3,
              columnspacing=0.5, handletextpad=0.25, frameon=False, fontsize=5.8)

    save_pdf(fig, "fig4_visual_case_studies.pdf")


if __name__ == "__main__":
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
    print("ALL 4 1:1 PRINT-WIDTH ICML FIGURES GENERATED.")
