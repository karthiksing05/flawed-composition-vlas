#!/usr/bin/env python3
"""Generate thesis-focused, scaling-law & case-study ICML 2027 figures (Figures 1-4).

Follows Zhuang Liu Lab Figure Guide strictly:
  - Sans-serif typography (DejaVu Sans / Arial / Helvetica), 8.5-9.5 pt at print scale
  - Pure black default axes, spines, and diagram borders (no gray-as-darkest web aesthetic)
  - Manually set round axis ticks, faint dashed grids, sharp rectangular bars
  - Colorblind-safe Okabe-Ito / Zhuang-Liu-Lab palette (#1B76D2, #483E8C, #DC8969, #2A9D8F)
  - 100% locked experimental JSON numbers + real rendered MuJoCo frames

Storyboard:
  Fig 1 (fig1_thesis_overview.pdf) -- Teaser Case Study + Coupling Spectrum (Page 2):
    (a) Motivating Case Study on Real Locked Episodes (s101_t24_B3_slow_intact_i13 & t24_missing_i10)
    (b) Clean Architectural Coupling Levels (L1->L4) across 3 internal pathways + Body Interface
  Fig 2 (fig2_act1_cost_of_coupling.pdf) -- Act I: Three Scaling & Interference Curves (Section 3):
    (a) Sec 3.1: Compute Scaling (1x 3k -> 3x 9k) vs. Zero-Replay Skill Isolation (20.5M params)
    (b) Sec 3.2: LR Scaling & Connector-Drift Phase Transition (Base -> 1e-4 -> 3e-4, 60 models)
    (c) Sec 3.3: Layer-Depth & Resolution Scaling (Merger -> L32 at 512^2 & 256^2 vs. DINOv2-S/L)
  Fig 3 (fig3_act2_grounding_and_interfaces.pdf) -- Act II: Physics & Scale Laws + CRN Utility (Section 4):
    (a) Sec 4.2: Continuous 5-Gain Inverse-Physics Scaling (g in [0.35, 2.00] vs. ideal 1/g)
    (b) Sec 4.2: VLM Parameter Scaling Law (4B -> 7B -> 9B) & Shrinking Pixel-Coupling Tax
    (c) Sec 4.3: Deterministic 72/72 CRN Live Decision Utility (N=216/arm, +0.54 L4 vs. L3 gain)
  Fig 4 (fig4_visual_case_studies.pdf) -- Visual Mechanism Diagnostics (Section 4.3):
    (a) Sec 3.3: Real OOD Native-512^2 Frame + GT Manipulable Contours & Blind Spatial Prior Inset
    (b) Sec 4.1: Open-Loop Modular Tool Boundary (Calibrated 42.2% -> Blind 5.6% / 7.8%)
    (c) Sec 4.2: Exact Locked Token-Probability Flip on Geared Arm B3 (Task 24, g=0.35x, Order 1)
"""
from __future__ import annotations

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyBboxPatch
import matplotlib.patheffects as pe
from PIL import Image

ROOT = "/nethome/ksingara3/flash/flawed-composition-vlas"
OUT_DIR = os.path.join(ROOT, "paper/icml2027_main/figures")
os.makedirs(OUT_DIR, exist_ok=True)

# Zhuang Liu Lab Figure Guide: pure black axes/text, sans-serif, crisp lines
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "mathtext.fontset": "dejavusans",
    "font.size": 8.8,
    "axes.titlesize": 9.5,
    "axes.labelsize": 8.8,
    "xtick.labelsize": 8.0,
    "ytick.labelsize": 8.0,
    "legend.fontsize": 7.5,
    "text.color": "black",
    "axes.labelcolor": "black",
    "axes.edgecolor": "black",
    "xtick.color": "black",
    "ytick.color": "black",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.9,
    "lines.linewidth": 1.8,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "figure.dpi": 300,
})

# Colorblind-safe Zhuang Liu Lab / Okabe-Ito palette
C_BLUE   = "#1B76D2"   # Primary positive / decoupled L4 / Typed C_kin
C_PURPLE = "#483E8C"   # Highlight / best / L4+Typed
C_CORAL  = "#D6604D"   # Coupled / unfrozen / failure
C_ORANGE = "#E08214"   # Intermediate / raw numbers / L2
C_TEAL   = "#1B9E77"   # Secondary positive / text-only / SSL DINOv2
C_GRAY   = "#737373"   # Neutral baseline / L3
HALO     = [pe.withStroke(linewidth=2.4, foreground="white")]


def save_pdf(fig, name: str):
    path = os.path.join(OUT_DIR, name)
    fig.savefig(path, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print(f"Saved {path}")


# =====================================================================
# FIGURE 1: Teaser Visual Case Study (Left) + Coupling Spectrum (Right)
# =====================================================================
def make_fig1():
    k_intact = np.array(Image.open(os.path.join(ROOT, "results/revival/same_room_scenes/G_intact_512.png")))
    k_del    = np.array(Image.open(os.path.join(ROOT, "results/revival/same_room_scenes/G_del_bowl_512.png")))

    fig = plt.figure(figsize=(11.4, 3.25))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.16, 1.0], wspace=0.14)

    # --- Panel (a): Motivating Visual Case Study ---
    ax = fig.add_subplot(gs[0])
    ax.set_xlim(0, 12.0)
    ax.set_ylim(0, 5.4)
    ax.axis("off")
    ax.set_title("(a) Motivating case study (B3 0.35x & missing target)",
                 fontsize=9.1, fontweight="bold", pad=6, loc="left")

    # Real MuJoCo thumbnails stacked neatly on the left of Panel (a)
    crop_i = k_intact[125:445, 85:435]
    crop_d = k_del[125:445, 85:435]
    ins1 = ax.inset_axes([0.01, 0.51, 0.30, 0.45])
    ins1.imshow(crop_i)
    ins1.set_xticks([]); ins1.set_yticks([])
    for sp in ins1.spines.values():
        sp.set_color("black"); sp.set_linewidth(0.9)
    ins1.text(8, 28, "Intact (B3 0.35x)", fontsize=6.7, color="white", fontweight="bold",
              bbox=dict(boxstyle="square,pad=0.16", fc="black", alpha=0.78, ec="none"))

    ins2 = ax.inset_axes([0.01, 0.03, 0.30, 0.45])
    ins2.imshow(crop_d)
    ins2.set_xticks([]); ins2.set_yticks([])
    for sp in ins2.spines.values():
        sp.set_color("black"); sp.set_linewidth(0.9)
    ins2.text(8, 28, "Missing target", fontsize=6.7, color="white", fontweight="bold",
              bbox=dict(boxstyle="square,pad=0.16", fc=C_CORAL, alpha=0.92, ec="none"))

    # Sharp black arrows pointing from MuJoCo scene to the 3 paradigm cards
    for ty in [4.30, 2.65, 1.00]:
        ax.annotate("", xy=(4.05, ty), xytext=(3.68, 2.70),
                    arrowprops=dict(arrowstyle="-|>", color="black", lw=1.0,
                                    mutation_scale=9, shrinkA=0, shrinkB=0))

    # Three clean, sharp-bordered paradigm outcome cards (locked episodes!)
    cards = [
        (3.58, 1.44, "#FDEEEB", C_CORAL,
         "1. Coupled VLA / Shared S1 (L1–L3)",
         "• Shared S1 (L3 J3x): 2.5x -> 300s FAIL (U=-1.0)",
         "• Unfrozen connector: REL-680 -> 50% (chance)"),
        (1.93, 1.44, "#FEF6E8", C_ORANGE,
         "2. Naive Decoupled RUA (Raw / Formula)",
         "• Raw/Formula 9B: picks 1.0x -> stalls 300s (U=-1.0)",
         "• Blind RGB tool: drops 42.2% -> 5.6% cross-room"),
        (0.24, 1.50, "#EBF3FC", C_PURPLE,
         "3. Decoupled L4 + Typed Interface C_kin (Ours)",
         "• Predicts 0.88x -> 2.5x -> 124s SOLVE (U=+1.0)",
         "• Missing bowl (t24_missing_i10) -> safe HALT (U=0.0)"),
    ]
    for cy, ch, bg, ec, title, line1, line2 in cards:
        rect = Rectangle((4.10, cy), 7.80, ch, facecolor=bg, edgecolor=ec,
                         linewidth=1.5 if ec == C_PURPLE else 1.0)
        ax.add_patch(rect)
        # Replace C_kin with math text cleanly
        t_clean = title.replace("C_kin", "$\\mathcal{C}_{\\mathrm{kin}}$")
        ax.text(4.30, cy + ch - 0.30, t_clean, ha="left", va="center",
                fontsize=7.9, fontweight="bold", color=ec)
        ax.text(4.30, cy + ch - 0.74, line1, ha="left", va="center",
                fontsize=7.2, color="black")
        ax.text(4.30, cy + ch - 1.16, line2, ha="left", va="center",
                fontsize=7.2, color="black")

    # --- Panel (b): Clean Zhuang-Liu-Lab Coupling Spectrum (L1->L4) ---
    ax2 = fig.add_subplot(gs[1])
    ax2.set_xlim(0, 10.6)
    ax2.set_ylim(0, 5.4)
    ax2.axis("off")
    ax2.set_title("(b) Architectural coupling levels (L1–L4)",
                  fontsize=9.1, fontweight="bold", pad=6, loc="left")

    headers = [
        (0.65, "Level"),
        (2.45, "Connector"),
        (4.50, "Visual tap"),
        (6.65, "S1 memory"),
        (9.15, "Body interface"),
    ]
    for x, h in headers:
        ax2.text(x, 4.92, h, ha="center", va="center", fontsize=8.0, color="black")
    ax2.plot([0.05, 10.50], [4.62, 4.62], color="black", lw=0.9)

    rows = [
        ("L1", C_CORAL, "#FDEEEB", ("Updated", C_CORAL), ("Deep LLM", C_CORAL), ("Shared S1", C_CORAL), ("Implicit", C_GRAY)),
        ("L2", C_ORANGE, "#FEF6E8", ("Insulated", C_ORANGE), ("Deep LLM", C_CORAL), ("Shared S1", C_CORAL), ("Implicit", C_GRAY)),
        ("L3", C_GRAY, "#F4F4F4", ("Frozen", C_TEAL), ("Deep LLM", C_CORAL), ("Shared S1", C_CORAL), ("Raw / untyped", C_ORANGE)),
        ("L4", C_PURPLE, "#EBF3FC", ("Frozen", C_TEAL), ("Early / SSL", C_BLUE), ("Isolated S1", C_BLUE), ("Typed $\\mathcal{C}_{\\mathrm{kin}}$", C_PURPLE)),
    ]
    ys = [3.85, 2.80, 1.75, 0.68]
    for (lvl, edge_c, bg_c, c1, c2, c3, c4), y in zip(rows, ys):
        ax2.add_patch(Rectangle((0.05, y - 0.38), 10.45, 0.78,
                                facecolor=bg_c, edgecolor="black",
                                linewidth=1.2 if lvl == "L4" else 0.7))
        ax2.add_patch(Rectangle((0.20, y - 0.25), 0.85, 0.52,
                                facecolor=edge_c, edgecolor="black", linewidth=0.7))
        ax2.text(0.625, y + 0.01, lvl, ha="center", va="center",
                 color="white", fontweight="bold", fontsize=8.6)
        for px, pw, (txt, col) in [(2.45, 1.82, c1), (4.50, 1.86, c2), (6.65, 1.96, c3), (9.15, 2.40, c4)]:
            ax2.add_patch(Rectangle((px - pw/2, y - 0.23), pw, 0.48,
                                    facecolor="white", edgecolor=col, linewidth=1.0))
            ax2.text(px, y + 0.01, txt, ha="center", va="center",
                     color=col, fontsize=7.6, fontweight="bold" if col == C_PURPLE else "normal")

    ax2.text(5.28, 0.05, "Coral: coupled failure   |   Orange: untyped / partial   |   Blue/Teal: decoupled & typed",
             ha="center", va="center", fontsize=7.2, color="black")

    save_pdf(fig, "fig1_thesis_overview.pdf")


# =====================================================================
# FIGURE 2: ACT I — Three Scaling & Interference Curves (Sections 3.1-3.3)
# =====================================================================
def make_fig2():
    fig, axes = plt.subplots(1, 3, figsize=(11.4, 3.20),
                             gridspec_kw={"width_ratios": [1.0, 1.05, 1.12], "wspace": 0.30})

    # --- Panel (a): §3.1 Compute Scaling (1x 3k -> 3x 9k) vs. Skill Isolation ---
    ax = axes[0]
    # Exact locked 6-new-seed pinned confirmation (PR43-A) + 12-seed pool
    xs_comp = [1.0, 3.0]
    joint_pinned = [35.4, 42.6]
    joint_sd     = [5.2, 7.1]
    rep_pinned   = [36.9]  # Replay-3x at 3x compute (pilot 1x Replay was 33.3% in PR38-B: 60/180!)
    rep_1x_3x    = [33.3, 36.9]  # PR38-B Replay-1x (60/180 = 33.3%) -> PR43-A Replay-3x (36.9%)

    ax.errorbar(xs_comp, joint_pinned, yerr=joint_sd, fmt="-s", color=C_ORANGE, ms=6.0,
                capsize=3.2, lw=1.9, label="Shared Joint-12 (L3)")
    ax.plot(xs_comp, rep_1x_3x, "--^", color=C_CORAL, ms=6.0, lw=1.8, label="Shared Replay (L3)")
    # Isolated L4 at 1x compute (3k steps, 0 replay) + horizontal dashed reference
    ax.errorbar([1.0], [52.2], yerr=[5.6], fmt="o", color=C_BLUE, ms=8.0, capsize=3.5,
                lw=2.0, zorder=6, label="Isolated L4 (1x, 0 replay)")
    ax.axhline(52.2, color=C_BLUE, linestyle=":", lw=1.2, alpha=0.85)

    # Sequential collapse anchor at 1x (label cleanly ABOVE marker so legend has full lower-right)
    ax.scatter([1.0], [4.4], marker="x", s=55, color=C_CORAL, linewidths=2.0, zorder=5)
    ax.text(1.0, 9.0, "Seq. L3\n(4.4%)", ha="center", va="bottom", fontsize=7.0, color=C_CORAL)

    # Clean annotations
    ax.text(1.08, 54.0, "52.2% (6/6 seeds,\n$p_{fam}=.011$)", ha="left", va="bottom",
            fontsize=7.3, fontweight="bold", color=C_PURPLE)
    ax.text(1.08, 35.8, "35.4%", ha="left", va="bottom", fontsize=7.3, color=C_ORANGE)
    ax.text(2.92, 44.5, "42.6%", ha="right", va="bottom", fontsize=7.3, color=C_ORANGE)
    ax.text(2.92, 31.8, "36.9%", ha="right", va="top", fontsize=7.3, color=C_CORAL)
    ax.annotate("3x compute still\ntrails 1x L4", xy=(3.0, 51.8), xytext=(2.25, 62.5),
                ha="center", arrowprops=dict(arrowstyle="-|>", color="black", lw=0.9),
                fontsize=7.2, color="black")

    ax.set_xticks([1.0, 3.0])
    ax.set_xticklabels(["1x compute\n(3k steps)", "3x compute\n(9k steps)"])
    ax.set_xlim(0.65, 3.35)
    ax.set_yticks([0, 20, 40, 60, 80])
    ax.set_ylim(0, 80)
    ax.set_ylabel("All-12 same-room SR (%)")
    ax.set_title("(a) §3.1 Compute scaling vs. L4 isolation", fontweight="bold", pad=6)
    ax.grid(axis="y", linestyle="--", alpha=0.30)
    ax.legend(loc="lower right", frameon=True, framealpha=0.95, edgecolor="black", fontsize=6.9)

    # --- Panel (b): §3.2 LR Scaling & Connector-Drift Phase Transition ---
    ax = axes[1]
    xlr = [0, 1, 2]
    # Exact locked 3-seed Qwen3.5-4B REL-680 CV (PR38-A, PR39-A, PR41-B):
    frz_l4 = [79.1, 80.4, 76.9]   # Base -> L4-Tool 1500 (1e-4) -> L4-Tool 1500 (3e-4)
    frz_l1 = [79.1, 77.7, 78.1]   # Base -> L1+100% 1500 (1e-4) -> L1+100% 1500 (3e-4)
    unf_l4 = [79.1, 73.8, 53.8]   # Base -> Unfrz L4-Tool (1e-4) -> Unfrz L4-Tool (3e-4)
    unf_l1 = [79.1, 71.2, 50.2]   # Base -> Unfrz L1 0% (1e-4) -> Unfrz L1 0% (3e-4)

    ax.plot(xlr, frz_l4, "-o", color=C_TEAL, ms=5.5, label="L4-Tool (frozen conn.)")
    ax.plot(xlr, frz_l1, "--s", color=C_BLUE, ms=5.5, label="Coupled L1 (frozen conn.)")
    ax.plot(xlr, unf_l4, "-^", color=C_ORANGE, ms=5.8, label="L4-Tool (unfrozen conn.)")
    ax.plot(xlr, unf_l1, "-D", color=C_CORAL, ms=5.5, label="Coupled L1 (unfrozen conn.)")

    # Deployed 7.5B OpenVLA-OFT full-FT star anchor
    ax.scatter([2.0], [51.8], marker="*", s=95, color="black", zorder=7)
    ax.text(1.94, 46.8, "OpenVLA-OFT 7.5B (51.8%)", ha="right", va="top", fontsize=7.0, color="black")

    ax.axhline(51.1, color="black", linestyle=":", lw=1.0)
    ax.text(0.05, 52.3, "Blank-LM chance (51.1%)", ha="left", va="bottom", fontsize=6.9, color="black")

    # Highlight frozen L1 live SR + connector collapse
    ax.text(1.96, 81.2, "L1 SR: 74.7%", ha="right", va="bottom", fontsize=7.1, fontweight="bold", color=C_BLUE)
    ax.annotate("Connector drift\ncollapses both", xy=(2.0, 54.2), xytext=(1.32, 62.0),
                ha="center", arrowprops=dict(arrowstyle="-|>", color=C_CORAL, lw=1.0),
                fontsize=7.1, fontweight="bold", color=C_CORAL, path_effects=HALO)

    ax.set_xticks(xlr)
    ax.set_xticklabels(["Base\n(lr = 0)", "Fine-tuned\n(lr = 1e-4)", "Fine-tuned\n(lr = 3e-4)"])
    ax.set_xlim(-0.18, 2.18)
    ax.set_yticks([40, 50, 60, 70, 80, 90, 100])
    ax.set_ylim(38, 102)
    ax.set_ylabel("REL-680 linear probe CV (%)")
    ax.set_title("(b) §3.2 LR scaling & connector drift", fontweight="bold", pad=6)
    ax.grid(axis="y", linestyle="--", alpha=0.30)
    ax.legend(loc="upper center", bbox_to_anchor=(0.50, 1.00), ncol=2,
              columnspacing=0.6, handletextpad=0.35,
              frameon=True, framealpha=0.95, edgecolor="black", fontsize=6.4)

    # --- Panel (c): §3.3 Layer-Depth & Resolution Scaling (512^2 + 256^2 + DINOv2) ---
    ax = axes[2]
    layers = ["Merger", "L8", "L16", "L24", "L32"]
    xl = np.arange(len(layers))
    d1_mlp = [63.4, 72.6, 73.4, 68.2, 65.0]
    d1_lin = [57.2, 70.3, 68.4, 63.4, 59.6]
    fg_512 = [37.0, 41.9, 34.9, 32.5, 23.4]
    fg_256 = [27.4, np.nan, np.nan, np.nan, 13.9]  # exact locked native-256^2 merger -> L32

    ax.plot(xl, d1_mlp, "-o", color=C_PURPLE, ms=4.8, label="$\\delta_1$ (512² MLP)")
    ax.plot(xl, d1_lin, "--s", color=C_BLUE, ms=4.4, label="$\\delta_1$ (512² Lin)")
    ax.plot(xl, fg_512, "-^", color=C_CORAL, ms=5.0, label="fgIoU (512²)")
    ax.plot([0, 4], [27.4, 13.9], ":v", color=C_ORANGE, ms=5.0, lw=1.6, label="fgIoU (256²)")

    # Image-free priors
    ax.axhline(73.7, color=C_BLUE, linestyle=":", lw=1.0)
    ax.text(4.15, 74.6, "Blind prior $\\delta_1$ (73.7%)", ha="right", va="bottom", fontsize=6.8, color=C_BLUE)
    ax.axhline(13.1, color=C_CORAL, linestyle=":", lw=1.0)
    ax.text(4.15, 10.2, "Blind prior fgIoU (13.1%)", ha="right", va="top", fontsize=6.8, color=C_CORAL)

    # DINOv2-L (304M) vs DINOv2-S (22M) markers
    ax.scatter([0], [75.4], marker="*", s=85, color=C_TEAL, zorder=7)
    ax.text(0.14, 76.5, "DINOv2-L (304M): 75.4%", fontsize=6.8, fontweight="bold", color=C_TEAL)
    ax.scatter([0], [18.0], marker="*", s=85, color=C_TEAL, zorder=7)
    ax.text(0.14, 17.5, "DINOv2-L fg: 18.0%", va="center", fontsize=6.8, color=C_TEAL)

    ax.annotate("L8 peak\n(+13.2)", xy=(1.0, 70.3), xytext=(0.22, 47.0),
                ha="center", arrowprops=dict(arrowstyle="-|>", color=C_BLUE, lw=0.9),
                fontsize=6.9, fontweight="bold", color=C_BLUE, path_effects=HALO)
    ax.annotate("13.9% (~prior)", xy=(4.0, 14.3), xytext=(2.75, 17.0),
                ha="center", arrowprops=dict(arrowstyle="-|>", color=C_ORANGE, lw=0.9),
                fontsize=6.8, fontweight="bold", color=C_ORANGE, path_effects=HALO)

    ax.set_xticks(xl)
    ax.set_xticklabels(layers)
    ax.set_xlim(-0.28, 4.25)
    ax.set_yticks([0, 20, 40, 60, 80])
    ax.set_ylim(4, 86)
    ax.set_ylabel("Unfamiliar-room OOD (%)")
    ax.set_title("(c) §3.3 Depth & resolution scaling", fontweight="bold", pad=6)
    ax.grid(axis="y", linestyle="--", alpha=0.30)
    ax.legend(loc="center right", bbox_to_anchor=(1.00, 0.50), ncol=2,
              columnspacing=0.6, handletextpad=0.35,
              frameon=True, framealpha=0.95, edgecolor="black", fontsize=6.2)

    save_pdf(fig, "fig2_act1_cost_of_coupling.pdf")


# =====================================================================
# FIGURE 3: ACT II — Inverse-Physics Law, Parameter Scaling Law, CRN Utility
# =====================================================================
def make_fig3():
    fig, axes = plt.subplots(1, 3, figsize=(11.4, 3.20),
                             gridspec_kw={"width_ratios": [1.06, 1.04, 1.12], "wspace": 0.30})

    # --- Panel (a): §4.2 Continuous 5-Gain Inverse-Physics Curve (Qwen3.5-9B) ---
    ax = axes[0]
    gains = np.array([0.35, 0.60, 1.00, 1.40, 2.00])
    g_dense = np.linspace(0.35, 2.00, 100)
    ideal_s = np.clip(1.0 / g_dense, 0.5, 2.5)

    # Exact locked mean chosen action scaling from pr49_b_summary.json:
    s_raw_img  = [0.93, 0.97, 1.00, 1.08, 1.21]
    s_form_img = [1.00, 1.00, 1.00, 1.00, 1.00]
    s_typ_img  = [1.67, 1.00, 1.00, 1.00, 0.57]
    s_typ_txt  = [2.00, 1.08, 1.00, 0.86, 0.50]

    ax.plot(g_dense, ideal_s, "--", color="black", lw=1.3, label="Ideal inverse law ($1/g$)")
    ax.plot(gains, s_typ_txt, "-o", color=C_TEAL, ms=5.0, label="Typed $\\mathcal{C}_{\\mathrm{kin}}$ (text-only)")
    ax.plot(gains, s_typ_img, "-s", color=C_BLUE, ms=5.2, label="Typed $\\mathcal{C}_{\\mathrm{kin}}$ (image)")
    ax.plot(gains, s_form_img, ":^", color=C_CORAL, ms=5.2, label="Formula stated (flat 1.0x)")
    ax.plot(gains, s_raw_img, "-.d", color=C_ORANGE, ms=4.8, label="Raw numbers (wrong slope)")

    # Shade pixel-coupling gap at off-nominal gains
    ax.fill_between(gains, s_typ_img, s_typ_txt, color=C_TEAL, alpha=0.14)

    ax.annotate("Wrong lexical\nslope (+)", xy=(2.0, 1.21), xytext=(1.42, 1.56),
                ha="center", arrowprops=dict(arrowstyle="-|>", color=C_ORANGE, lw=0.9),
                fontsize=6.9, fontweight="bold", color=C_ORANGE)

    ax.set_xscale("log")
    ax.xaxis.set_minor_formatter(plt.NullFormatter())
    ax.set_xticks(gains)
    ax.set_xticklabels(["0.35", "0.60", "1.00", "1.40", "2.00"])
    ax.set_yticks([0.5, 1.0, 1.5, 2.0, 2.5])
    ax.set_ylim(0.35, 2.68)
    ax.set_xlabel("Physical actuator gain $g$ (log scale)")
    ax.set_ylabel("Mean chosen scaling $s(g)$")
    ax.set_title("(a) §4.2 Inverse-physics gain scaling", fontweight="bold", pad=6)
    ax.grid(True, linestyle="--", alpha=0.28)
    ax.legend(loc="upper right", frameon=True, framealpha=0.94, edgecolor="black", fontsize=6.4)

    # --- Panel (b): §4.2 VLM Parameter Scaling Law (4B -> 7B -> 9B) ---
    ax = axes[1]
    sizes_all = np.array([4.0, 7.0, 9.0])
    # Exact locked Latin-square inverse accuracy from pr49_b_summary.json:
    raw_img  = [25.9, 15.7, 34.3]
    form_img = [29.6, 25.9, 31.5]
    typ_img  = [21.3, 58.3, 68.5]
    # Qwen3.5 family text-only scaling (4B -> 9B) + Qwen2.5-7B text-only marker
    ax.plot([4.0, 9.0], [68.5, 88.9], "--o", color=C_TEAL, ms=5.5, lw=1.9,
            label="Typed $\\mathcal{C}_{\\mathrm{kin}}$ (Qwen3.5 text)")
    ax.plot(sizes_all, typ_img, "-s", color=C_BLUE, ms=5.8, lw=2.0,
            label="Typed $\\mathcal{C}_{\\mathrm{kin}}$ (image)")
    ax.plot(sizes_all, form_img, ":^", color=C_CORAL, ms=5.5, lw=1.7,
            label="Formula stated (image)")
    ax.plot(sizes_all, raw_img, "-.d", color=C_ORANGE, ms=5.0, lw=1.5,
            label="Raw numbers (image)")

    # Shade shrinking-yet-persistent pixel-coupling tax on Qwen3.5 (4B -> 9B)
    ax.fill_between([4.0, 9.0], [21.3, 68.5], [68.5, 88.9], color=C_CORAL, alpha=0.12)
    ax.annotate("", xy=(4.0, 22.8), xytext=(4.0, 67.0),
                arrowprops=dict(arrowstyle="<->", color=C_CORAL, lw=1.0))
    ax.text(4.15, 45.0, "-47.2\npts", ha="left", va="center", fontsize=6.9, fontweight="bold", color=C_CORAL)
    ax.annotate("", xy=(9.0, 70.0), xytext=(9.0, 87.4),
                arrowprops=dict(arrowstyle="<->", color=C_CORAL, lw=1.0))
    ax.text(8.85, 78.7, "-20.4 pts", ha="right", va="center", fontsize=6.9, fontweight="bold", color=C_CORAL)

    ax.axhline(33.3, color="black", linestyle=":", lw=0.95)
    ax.text(6.6, 34.8, "Default-1.0x floor (33.3%)", ha="center", va="bottom", fontsize=6.7, color="black")

    for x0, y0 in zip(sizes_all, typ_img):
        dy = -5.5 if x0 == 4.0 else 2.5
        va = "top" if x0 == 4.0 else "bottom"
        ax.text(x0, y0 + dy, f"{y0:.1f}", ha="center", va=va, fontsize=7.2, fontweight="bold", color=C_PURPLE)
    ax.text(4.0, 71.0, "68.5", ha="center", va="bottom", fontsize=7.1, fontweight="bold", color=C_TEAL)
    ax.text(9.0, 91.2, "88.9", ha="center", va="bottom", fontsize=7.1, fontweight="bold", color=C_TEAL)

    ax.set_xscale("log")
    ax.xaxis.set_minor_formatter(plt.NullFormatter())
    ax.set_xticks([4.0, 7.0, 9.0])
    ax.set_xticklabels(["4B\n(Qwen3.5)", "7B\n(Qwen2.5)", "9B\n(Qwen3.5)"])
    ax.set_xlim(3.55, 10.2)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_ylim(5, 122)
    ax.set_xlabel("Frozen VLM parameters (log scale)")
    ax.set_ylabel("Latin-square inverse acc. (%)")
    ax.set_title("(b) §4.2 VLM parameter scaling law", fontweight="bold", pad=6)
    ax.grid(axis="y", linestyle="--", alpha=0.30)
    ax.legend(loc="upper center", bbox_to_anchor=(0.50, 1.00), ncol=2,
              columnspacing=0.6, handletextpad=0.35,
              frameon=True, framealpha=0.95, edgecolor="black", fontsize=6.1)

    # --- Panel (c): §4.3 Deterministic 72/72 CRN Live Utility ---
    ax = axes[2]
    methods = ["L3 J3x\nraw", "L3 J3x\n+T9B", "Open-\nLoop", "Raw\n9B", "Typ\n7B", "Prop.\nsw.", "GDINO\n+Prop", "Typ 9B\n(L4)"]
    vals    = [-0.611, -0.426, -0.056, -0.042, +0.023, +0.056, +0.083, +0.111]
    colors  = [C_CORAL, "#E8988A", C_GRAY, C_ORANGE, "#6BAED6", "#9E9E9E", C_TEAL, C_PURPLE]
    x = np.arange(len(methods))

    ax.bar(x, vals, width=0.60, color=colors, edgecolor="black", linewidth=0.6)
    ax.axhline(0.0, color="black", lw=0.95)
    ax.axhline(0.389, color="black", linestyle="--", lw=1.0)
    ax.text(7.35, 0.405, "CRN oracle ceiling (+0.39)", ha="right", va="bottom", fontsize=7.0, color="black")

    for i, v in enumerate(vals):
        va = "bottom" if v >= 0 else "top"
        dy = 0.018 if v >= 0 else -0.024
        ax.text(x[i], v + dy, f"{v:+.2f}", ha="center", va=va,
                fontsize=7.0, fontweight="bold" if i in (1, 7) else "normal",
                color=C_PURPLE if i == 7 else (C_CORAL if i <= 1 else "black"))

    ax.annotate("", xy=(7, 0.24), xytext=(1, 0.24),
                arrowprops=dict(arrowstyle="<->", color=C_PURPLE, lw=1.05))
    ax.text(4.0, 0.26, "Same Typed 9B gate: L4 beats L3 by +0.54 ($p_{all}=.027$)",
            ha="center", va="bottom", fontsize=6.9, fontweight="bold", color=C_PURPLE)

    ax.set_xticks(x)
    ax.set_xticklabels(methods, fontsize=6.9)
    ax.set_yticks([-0.6, -0.4, -0.2, 0.0, 0.2, 0.4])
    ax.set_ylim(-0.74, 0.49)
    ax.set_ylabel("Live CRN decision utility $U$")
    ax.set_title("(c) §4.3 72/72 CRN live utility (N=216/arm)", fontweight="bold", pad=6)
    ax.grid(axis="y", linestyle="--", alpha=0.30)

    save_pdf(fig, "fig3_act2_grounding_and_interfaces.pdf")


# =====================================================================
# FIGURE 4: Visual Mechanism Diagnostics (Zero overlap with Fig. 1!)
# =====================================================================
def make_fig4():
    z = np.load(os.path.join(ROOT, "results/revival/r48_a_native512_layer_probes/native512_dense_pack.npz"),
                allow_pickle=True)
    ood_rgb = z["ood_rgb512"][134]
    ood_mask128 = z["ood_mask128"][134].astype(float)
    blind_prior64 = z["tr_mask64"].astype(float).mean(axis=0)

    fig = plt.figure(figsize=(11.4, 3.05))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.05, 1.0, 1.08], wspace=0.28)

    # --- Panel (a): Real Native-512^2 OOD Visual Mask Erosion ---
    ax = fig.add_subplot(gs[0])
    ax.imshow(ood_rgb)
    mask_512 = np.array(Image.fromarray((ood_mask128 * 255).astype(np.uint8)).resize((512, 512), Image.NEAREST)) > 127
    ax.contour(mask_512, levels=[0.5], colors=["#00E5FF"], linewidths=1.6)
    overlay = np.zeros((512, 512, 4))
    overlay[mask_512] = [0.0, 0.90, 1.0, 0.22]
    ax.imshow(overlay)
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(True); sp.set_color("black"); sp.set_linewidth(0.9)
    ax.set_title("(a) §3.3 Real OOD 512² mask vs. blind prior", fontweight="bold", fontsize=8.8, pad=6)

    ins = ax.inset_axes([0.56, 0.56, 0.41, 0.41])
    ins.imshow(blind_prior64, cmap="magma", vmin=0, vmax=max(0.35, blind_prior64.max()))
    ins.set_xticks([]); ins.set_yticks([])
    ins.set_title("Blind prior", fontsize=6.6, color="white", pad=1.5,
                  bbox=dict(boxstyle="square,pad=0.14", fc="black", alpha=0.75, ec="none"))
    for sp in ins.spines.values():
        sp.set_color("white"); sp.set_linewidth(1.0)

    ax.text(0.02, 0.03, "Cyan: GT | L8 41.9% -> L32 23.4% (256²: 13.9%)",
            transform=ax.transAxes, ha="left", va="bottom", fontsize=6.5, color="white", fontweight="bold",
            bbox=dict(boxstyle="square,pad=0.20", fc="black", alpha=0.80, ec="none"))

    # --- Panel (b): §4.1 Open-Loop Blind Tool Collapse ---
    ax = fig.add_subplot(gs[1])
    envs = ["Calibrated\ndev room", "Unused rooms\n(fixed cal.)", "Blind 3-arena\n(self-cal.)"]
    vla_sr  = [1.1, 2.2, 2.2]
    tool_sr = [42.2, 5.6, 7.8]
    x = np.arange(len(envs))
    w = 0.34

    ax.bar(x - w/2, vla_sr, width=w, color=C_GRAY, edgecolor="black", linewidth=0.6, label="Best no-tool VLA")
    ax.bar(x + w/2, tool_sr, width=w, color=[C_BLUE, C_CORAL, C_CORAL], edgecolor="black", linewidth=0.6,
           label="Zero-depth RGB tool")

    for i, (v, t) in enumerate(zip(vla_sr, tool_sr)):
        ax.text(x[i] - w/2, v + 1.0, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.3, color="black")
        ax.text(x[i] + w/2, t + 1.0, f"{t:.1f}%", ha="center", va="bottom",
                fontsize=7.5, fontweight="bold", color=C_PURPLE if i == 0 else C_CORAL)

    ax.annotate("Blind transfer\ncollapses ($p_{fam}=.141$)", xy=(1.55 + w/2, 9.8), xytext=(1.55, 29.0),
                ha="center", arrowprops=dict(arrowstyle="-|>", color=C_CORAL, lw=1.0),
                fontsize=7.2, fontweight="bold", color=C_CORAL)

    ax.set_xticks(x)
    ax.set_xticklabels(envs, fontsize=7.8)
    ax.set_yticks([0, 10, 20, 30, 40, 50])
    ax.set_ylim(0, 55)
    ax.set_ylabel("Unseen-pair SR (%)")
    ax.set_title("(b) §4.1 Open-loop tool collapse", fontweight="bold", fontsize=8.8, pad=6)
    ax.grid(axis="y", linestyle="--", alpha=0.30)
    ax.legend(loc="upper right", frameon=True, framealpha=0.95, edgecolor="black", fontsize=7.1)

    # --- Panel (c): §4.2 Exact Token-Probability Flip on Task 24, B3 (0.35x) ---
    ax = fig.add_subplot(gs[2])
    ctrls = ["1.0x\n(stalls)", "2.5x\n(correct)", "0.5x\n(slow)"]
    p_raw  = [0.38, 0.11, 0.33]
    p_form = [0.29, 0.07, 0.22]
    p_typ  = [0.20, 0.26, 0.06]
    xc = np.arange(3)
    wc = 0.25

    ax.bar(xc - wc, p_raw, width=wc, color=C_ORANGE, edgecolor="black", linewidth=0.6, label="Raw numbers")
    ax.bar(xc, p_form, width=wc, color=C_CORAL, edgecolor="black", linewidth=0.6, label="Formula stated")
    ax.bar(xc + wc, p_typ, width=wc, color=C_PURPLE, edgecolor="black", linewidth=0.6, label="Typed $\\mathcal{C}_{\\mathrm{kin}}$")

    for i in range(3):
        ax.text(xc[i] - wc, p_raw[i] + 0.012, f".{int(round(p_raw[i]*100)):02d}", ha="center", va="bottom", fontsize=7.0)
        ax.text(xc[i], p_form[i] + 0.012, f".{int(round(p_form[i]*100)):02d}", ha="center", va="bottom", fontsize=7.0, color=C_CORAL)
        ax.text(xc[i] + wc, p_typ[i] + 0.012, f".{int(round(p_typ[i]*100)):02d}", ha="center", va="bottom",
                fontsize=7.3, fontweight="bold", color=C_PURPLE)

    ax.annotate("$\\mathcal{C}_{\\mathrm{kin}}$ flips argmax\nto 2.5x (solves 124s)", xy=(1 + wc, 0.29), xytext=(1.42, 0.40),
                ha="center", arrowprops=dict(arrowstyle="-|>", color=C_PURPLE, lw=1.0),
                fontsize=7.1, fontweight="bold", color=C_PURPLE)

    ax.set_xticks(xc)
    ax.set_xticklabels(ctrls, fontsize=7.8)
    ax.set_yticks([0.0, 0.1, 0.2, 0.3, 0.4, 0.5])
    ax.set_ylim(0, 0.56)
    ax.set_ylabel("Qwen3.5-9B token prob.")
    ax.set_title("(c) §4.2 Token-prob. flip (Task 24, B3 0.35x)", fontweight="bold", fontsize=8.8, pad=6)
    ax.grid(axis="y", linestyle="--", alpha=0.30)
    ax.legend(loc="upper center", bbox_to_anchor=(0.50, 0.99), ncol=3,
              columnspacing=0.6, handletextpad=0.3,
              frameon=True, framealpha=0.95, edgecolor="black", fontsize=6.6)

    save_pdf(fig, "fig4_visual_case_studies.pdf")


if __name__ == "__main__":
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
    print("ALL 4 SCALING-LAW & CASE-STUDY FIGURES GENERATED SUCCESSFULLY.")
