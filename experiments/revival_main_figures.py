#!/usr/bin/env python3
"""Generate unified, story-aligned ICML 2027 main-body figures (Figures 1-4).

1-to-1 Storyboard Mapping:
  Fig 1 (fig1_thesis_overview.pdf):
    (a) L1->L4 Coupling Spectrum across 3 internal pathways + Body Interface
    (b) Unified 4-Mechanism Empirical Scorecard (Coupled/Untyped vs. Decoupled+Typed)
  Fig 2 (fig2_act1_cost_of_coupling.pdf) -- Act I (Section 3: All 3 Costs of Coupling):
    (a) Sec 3.1: Skill-Memory Coupling (12-skill same-room SR at matched 20.5M params)
    (b) Sec 3.2: Connector Coupling (Qwen3.5-4B frozen vs. unfrozen visual.merger + OFT)
    (c) Sec 3.3: Visual-Depth Coupling (Native-512^2 Qwen depth/mask vs. DINOv2-L & Blind Prior)
  Fig 3 (fig3_act2_grounding_and_interfaces.pdf) -- Act II (Section 4: Grounding Gap & C_kin):
    (a) Sec 4.1: Naive Decoupling Boundary (Calibrated vs. Blind Open-Loop Tool Collapse)
    (b) Sec 4.2: Untyped vs. Typed C_kin Latin-Square + Pixel-Coupling Tax (-20.4 pts)
    (c) Sec 4.3: Deterministic 72/72 CRN Live Utility (Tying Acts I & II Together)
  Fig 4 (fig4_visual_case_studies.pdf) -- Concrete Real-MuJoCo Visual Case Studies:
    (a) Visual Mask Erosion on Real OOD Native-512^2 Frame + GT Mask & Blind Prior Inset
    (b) Missing-Target Deletion Abstention (Real Intact vs. Deleted Frame + Locked CRN Trace)
    (c) Body Shift B3 (0.35x): Untyped vs. Typed C_kin Probabilities & Locked 124-Step Solve
    (d) Same Exact Episode (s101_t24_B3_slow_intact_i13): Shared L3 Fails vs. Isolated L4 Solves
"""
from __future__ import annotations

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import matplotlib.patheffects as pe
from PIL import Image

ROOT = "/nethome/ksingara3/flash/flawed-composition-vlas"
OUT_DIR = os.path.join(ROOT, "paper/icml2027_main/figures")
os.makedirs(OUT_DIR, exist_ok=True)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "mathtext.fontset": "dejavusans",
    "font.size": 8.8,
    "axes.titlesize": 9.6,
    "axes.labelsize": 8.8,
    "xtick.labelsize": 7.8,
    "ytick.labelsize": 8.0,
    "legend.fontsize": 7.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.85,
    "lines.linewidth": 1.6,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "figure.dpi": 300,
})

C_RED   = "#C94C4C"
C_CORAL = "#E07A5F"
C_AMBER = "#D9912E"
C_SLATE = "#6E7F91"
C_BLUE  = "#2B6CB0"
C_NAVY  = "#1B3B6F"
C_TEAL  = "#2A9D8F"
C_DARK  = "#1F2933"
HALO    = [pe.withStroke(linewidth=2.4, foreground="white")]


def save_pdf(fig, name: str):
    path = os.path.join(OUT_DIR, name)
    fig.savefig(path, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    print(f"Saved {path}")


# =====================================================================
# FIGURE 1: Architectural Spectrum (L1-L4) + 4-Mechanism Thesis Scorecard
# =====================================================================
def make_fig1():
    fig = plt.figure(figsize=(11.4, 3.25))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.12, 1.0], wspace=0.52)

    # --- Panel (a): Clean Architectural Coupling Spectrum ---
    ax = fig.add_subplot(gs[0])
    ax.set_xlim(0, 10.6)
    ax.set_ylim(-0.25, 5.25)
    ax.axis("off")
    ax.set_title("(a) Coupling Spectrum (L1–L4) Across Three Pathways",
                 fontweight="bold", pad=8, loc="left")

    headers = [
        (0.55, "Level"),
        (2.35, "Connector"),
        (4.45, "Visual Tap"),
        (6.65, "S1 Memory"),
        (9.15, "Body Interface"),
    ]
    for x, h in headers:
        ax.text(x, 4.82, h, ha="center", va="center", fontsize=8.0,
                fontweight="bold", color=C_DARK)
    ax.plot([0.05, 10.5], [4.54, 4.54], color="#CBD5E1", lw=1.0)

    rows = [
        ("L1", C_RED, "#FDECEC",
         ("Updated", C_RED), ("Deep LLM", C_RED), ("Shared S1", C_RED), ("Implicit", C_SLATE)),
        ("L2", C_AMBER, "#FEF6E7",
         ("Insulated", C_AMBER), ("Deep LLM", C_RED), ("Shared S1", C_RED), ("Implicit", C_SLATE)),
        ("L3", C_SLATE, "#F1F5F9",
         ("Frozen", C_TEAL), ("Deep LLM", C_RED), ("Shared S1", C_RED), ("Raw / untyped", C_AMBER)),
        ("L4", C_NAVY, "#EBF4FF",
         ("Frozen", C_TEAL), ("Early / SSL", C_BLUE), ("Isolated S1", C_BLUE), ("Typed $\\mathcal{C}_{\\mathrm{kin}}$", C_NAVY)),
    ]

    ys = [3.78, 2.74, 1.70, 0.62]
    for (lvl, edge_c, bg_c, c1, c2, c3, c4), y in zip(rows, ys):
        row_box = FancyBboxPatch((0.05, y - 0.36), 10.45, 0.76,
                                 boxstyle="round,pad=0.04,rounding_size=0.10",
                                 facecolor=bg_c, edgecolor=edge_c,
                                 linewidth=1.6 if lvl == "L4" else 0.9)
        ax.add_patch(row_box)
        badge = FancyBboxPatch((0.17, y - 0.24), 0.74, 0.52,
                               boxstyle="round,pad=0.02,rounding_size=0.08",
                               facecolor=edge_c, edgecolor="none")
        ax.add_patch(badge)
        ax.text(0.54, y + 0.02, lvl, ha="center", va="center",
                color="white", fontweight="bold", fontsize=8.8)

        pills = [(2.35, 1.80, c1), (4.45, 1.86, c2), (6.65, 1.92, c3), (9.15, 2.38, c4)]
        for px, pw, (txt, col) in pills:
            pill = FancyBboxPatch((px - pw/2, y - 0.22), pw, 0.48,
                                  boxstyle="round,pad=0.02,rounding_size=0.08",
                                  facecolor="white", edgecolor=col, linewidth=1.1)
            ax.add_patch(pill)
            ax.text(px, y + 0.02, txt, ha="center", va="center",
                    color=col, fontweight="bold", fontsize=7.6)

    ax.text(5.25, -0.15,
            "Red: coupled interference   |   Amber: partial / untyped   |   Blue/Teal: decoupled & typed (L4)",
            ha="center", va="center", fontsize=7.5, color="#475569", style="italic")

    # --- Panel (b): Unified 4-Mechanism Empirical Scorecard ---
    ax2 = fig.add_subplot(gs[1])
    mechanisms = [
        "Off-nominal body shift\n(Latin-sq. B3/B0, §4.2)",
        "Unseen-room object mask\n(Native-512² fgIoU, §3.3)",
        "Relational visual QA\n(REL-680 probe CV, §3.2)",
        "Same-room 12-skill SR\n(20.5M matched, §3.1)",
    ]
    coupled_vals   = [34.3, 23.4, 50.2, 35.4]
    decoupled_vals = [68.5, 41.9, 79.4, 52.2]
    coupled_lbl    = ["Raw 34.3%", "L32 23.4%", "Unfrz 50.2%", "Joint-1x 35.4%"]
    decoupled_lbl  = ["Typed 68.5% (+34.3)", "L8 41.9% (+18.5)", "Frz 79.4% (+29.2)", "Isol. L4 52.2% (+16.8)"]

    y = np.arange(len(mechanisms))
    h = 0.33
    ax2.barh(y - h/2, coupled_vals, height=h, color=C_RED, alpha=0.88,
             edgecolor="white", label="Coupled / untyped failure")
    ax2.barh(y + h/2, decoupled_vals, height=h, color=C_BLUE, alpha=0.95,
             edgecolor="white", label="Decoupled + typed (L4)")

    for i in range(len(mechanisms)):
        ax2.text(coupled_vals[i] + 1.5, y[i] - h/2, coupled_lbl[i],
                 va="center", ha="left", fontsize=7.4, color=C_RED, fontweight="bold")
        ax2.text(decoupled_vals[i] + 1.5, y[i] + h/2, decoupled_lbl[i],
                 va="center", ha="left", fontsize=7.5, color=C_NAVY, fontweight="bold")

    ax2.set_yticks(y)
    ax2.set_yticklabels(mechanisms, fontsize=7.9)
    ax2.set_xlim(0, 124)
    ax2.set_ylim(-0.55, 4.15)
    ax2.set_xlabel("Accuracy / Success / fgIoU (%)")
    ax2.set_title("(b) Headline Gains Across All Four Mechanisms", fontweight="bold", pad=8, loc="left")
    ax2.grid(axis="x", linestyle="--", alpha=0.30)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.50, 1.01), ncol=2,
               frameon=True, framealpha=0.95, edgecolor="#CBD5E1", fontsize=7.3)

    save_pdf(fig, "fig1_thesis_overview.pdf")


# =====================================================================
# FIGURE 2: ACT I — All Three Costs of Coupling (Sections 3.1, 3.2, 3.3)
# =====================================================================
def make_fig2():
    fig, axes = plt.subplots(1, 3, figsize=(11.4, 3.25),
                             gridspec_kw={"width_ratios": [0.98, 1.15, 1.08], "wspace": 0.30})

    # --- Panel (a): §3.1 Skill-Memory Coupling ---
    ax = axes[0]
    arms = ["Replay-3x\n(9k)", "Joint-1x\n(3k)", "Joint-3x\n(9k)", "Isolated L4\n(3k, 0 rep)"]
    pilot = [36.9, 38.1, 42.5, 47.5]
    pinned = [36.9, 35.4, 42.6, 52.2]
    pinned_sd = [4.9, 5.2, 7.1, 5.6]
    x = np.arange(len(arms))
    w = 0.35

    ax.bar(x - w/2, pilot, width=w, color="#A8B8C8", edgecolor="white", label="Pilot (6 seeds)")
    ax.bar(x + w/2, pinned, width=w, yerr=pinned_sd, capsize=2.8,
           error_kw=dict(lw=0.9, ecolor=C_DARK),
           color=[C_RED, C_RED, C_AMBER, C_BLUE], edgecolor="white",
           label="Pinned conf. (6 new seeds)")

    for i, (pv, nv) in enumerate(zip(pilot, pinned)):
        ax.text(x[i] - w/2, pv + 1.0, f"{pv:.1f}", ha="center", va="bottom", fontsize=7.0, color="#475569")
        ax.text(x[i] + w/2, nv + pinned_sd[i] + 1.0, f"{nv:.1f}", ha="center", va="bottom",
                fontsize=7.3, fontweight="bold", color=C_NAVY if i == 3 else C_DARK)

    # Clean significance bracket BELOW legend
    ax.annotate("", xy=(3 + w/2, 65.0), xytext=(1 + w/2, 65.0),
                arrowprops=dict(arrowstyle="<->", color=C_NAVY, lw=1.0))
    ax.text(2 + w/2, 66.3, "+16.8 pts (6/6, $p_{fam}=.011$)", ha="center", va="bottom",
            fontsize=7.1, fontweight="bold", color=C_NAVY)

    ax.set_xticks(x)
    ax.set_xticklabels(arms, fontsize=7.5)
    ax.set_ylim(0, 88)
    ax.set_ylabel("All-12 same-room SR (%)")
    ax.set_title("(a) §3.1 Skill-Memory (20.5M)", fontweight="bold", pad=7)
    ax.grid(axis="y", linestyle="--", alpha=0.30)
    ax.legend(loc="upper center", bbox_to_anchor=(0.50, 0.99), ncol=1,
              frameon=True, framealpha=0.95, edgecolor="#CBD5E1", fontsize=7.1)

    # --- Panel (b): §3.2 Connector Coupling ---
    ax = axes[1]
    labels = ["Base\n4B", "L4 Tool\n(Frz)", "L1+100\n(Frz)", "L4 Tool\n(Unfrz)", "L1 0%\n(Unfrz)", "OpenVLA\nOFT 7.5B"]
    cv_vals = [79.1, 80.4, 78.1, 53.8, 50.2, 51.8]
    zs_vals = [70.9, 76.3, 72.6, 52.2, 27.4, 0.0]
    x = np.arange(len(labels))
    w = 0.36

    c_cv = [C_SLATE, C_TEAL, C_BLUE, C_RED, C_RED, C_RED]
    c_zs = ["#94A3B8", "#68C3B7", "#639BE0", "#E88D8D", "#E88D8D", "#E88D8D"]
    ax.bar(x - w/2, cv_vals, width=w, color=c_cv, edgecolor="white", label="Linear probe (5-fold CV)")
    ax.bar(x + w/2, zs_vals, width=w, color=c_zs, edgecolor="white", hatch="//", label="Zero-shot Yes/No")
    ax.axhline(51.1, color=C_DARK, linestyle="--", lw=0.95, zorder=4)
    # Place Blank chance cleanly BELOW line on right side (over empty y=40..49 area!)
    ax.text(5.45, 48.2, "Blank chance (51.1%)", ha="right", va="top",
            fontsize=6.8, color=C_DARK, path_effects=HALO)

    ax.axvline(2.5, color="#94A3B8", linestyle=":", lw=1.1)
    ax.text(1.0, 94.5, "Frozen connector", ha="center", va="top", fontsize=7.4, fontweight="bold", color=C_BLUE)
    ax.text(4.0, 94.5, "Unfrozen / full-FT", ha="center", va="top", fontsize=7.4, fontweight="bold", color=C_RED)

    for i, (cv, zs) in enumerate(zip(cv_vals, zs_vals)):
        ax.text(x[i] - w/2, cv + 1.3, f"{cv:.0f}", ha="center", va="bottom", fontsize=7.1, fontweight="bold", color=C_DARK)
        zs_txt = "27*" if i == 4 else ("0*" if i == 5 else f"{zs:.0f}")
        ax.text(x[i] + w/2, max(zs, 2.0) + 1.3, zs_txt, ha="center", va="bottom", fontsize=6.9, color="#475569")

    # Clean SR badge inside frozen L1 bar (away from legend!)
    ax.text(2.0, 22.0, "SR:\n74.7%", ha="center", va="center", fontsize=6.6, fontweight="bold",
            color="white", bbox=dict(boxstyle="round,pad=0.20", fc=C_NAVY, ec="none"))

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7.2)
    ax.set_ylim(0, 114)
    ax.set_ylabel("REL-680 accuracy (%)")
    ax.set_title("(b) §3.2 Connector Drift vs. Motor Head", fontweight="bold", pad=7)
    ax.grid(axis="y", linestyle="--", alpha=0.30)
    ax.legend(loc="upper center", bbox_to_anchor=(0.50, 0.99), ncol=2,
              frameon=True, framealpha=0.95, edgecolor="#CBD5E1", fontsize=6.8)

    # --- Panel (c): §3.3 Visual-Depth Coupling ---
    ax = axes[2]
    layers = ["Merger", "L8", "L16", "L24", "L32"]
    xl = np.arange(len(layers))
    d1_lin  = [57.2, 70.3, 68.4, 63.4, 59.6]
    d1_mlp  = [63.4, 72.6, 73.4, 68.2, 65.0]
    fg_lin  = [37.0, 41.9, 34.9, 32.5, 23.4]
    fg_mlp  = [36.5, 36.1, 28.5, 31.3, 25.5]

    ax.plot(xl, d1_mlp, "-o", color=C_NAVY, ms=4.4, label="Depth $\\delta_1$ (MLP)")
    ax.plot(xl, d1_lin, "--s", color=C_BLUE, ms=4.1, label="Depth $\\delta_1$ (Lin)")
    ax.plot(xl, fg_lin, "-^", color=C_RED, ms=4.7, label="fgIoU (Lin)")
    ax.plot(xl, fg_mlp, "--d", color=C_CORAL, ms=4.1, label="fgIoU (MLP)")

    ax.axhline(73.7, color=C_BLUE, linestyle=":", lw=1.0, alpha=0.85)
    ax.text(4.15, 74.6, "Blind prior $\\delta_1$: 73.7%", ha="right", va="bottom", fontsize=6.8, color=C_BLUE)
    ax.axhline(13.1, color=C_RED, linestyle=":", lw=1.0, alpha=0.85)
    ax.text(4.15, 14.0, "Blind prior fgIoU: 13.1%", ha="right", va="bottom", fontsize=6.8, color=C_RED)

    ax.scatter([0], [75.4], marker="*", s=75, color=C_TEAL, zorder=6)
    ax.text(0.14, 76.2, "DINOv2-L: 75.4%", fontsize=6.8, fontweight="bold", color=C_TEAL)
    ax.scatter([0], [18.0], marker="*", s=75, color=C_TEAL, zorder=6)
    ax.text(0.14, 18.0, "DINOv2-L fg: 18.0%", va="center", fontsize=6.8, color=C_TEAL)

    # Peak L8 cleanly on LEFT side, away from legend on RIGHT!
    ax.annotate("L8 peak\n(+13.2)", xy=(1.0, 70.3), xytext=(0.15, 47.5),
                ha="center", arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=0.9),
                fontsize=6.9, fontweight="bold", color=C_BLUE, path_effects=HALO)
    ax.annotate("-13.6 pts", xy=(4.0, 23.4), xytext=(2.85, 19.5),
                arrowprops=dict(arrowstyle="->", color=C_RED, lw=0.9),
                fontsize=7.0, fontweight="bold", color=C_RED, path_effects=HALO)

    ax.set_xticks(xl)
    ax.set_xticklabels(layers, fontsize=7.8)
    ax.set_xlim(-0.30, 4.25)
    ax.set_ylim(8, 86)
    ax.set_ylabel("Unfamiliar-room OOD (%)")
    ax.set_title("(c) §3.3 Visual-Depth Erosion (512²)", fontweight="bold", pad=7)
    ax.grid(axis="y", linestyle="--", alpha=0.30)
    ax.legend(loc="center right", bbox_to_anchor=(1.0, 0.51), ncol=2,
              columnspacing=0.7, handletextpad=0.4,
              frameon=True, framealpha=0.94, edgecolor="#CBD5E1", fontsize=6.4)

    save_pdf(fig, "fig2_act1_cost_of_coupling.pdf")


# =====================================================================
# FIGURE 3: ACT II — Grounding Gap & Typed Interfaces (Sections 4.1-4.3)
# =====================================================================
def make_fig3():
    fig, axes = plt.subplots(1, 3, figsize=(11.4, 3.25),
                             gridspec_kw={"width_ratios": [0.92, 1.08, 1.18], "wspace": 0.32})

    # --- Panel (a): §4.1 Open-Loop Modular Tool Boundary ---
    ax = axes[0]
    envs = ["Calibrated\ndev room", "Unused\n(fixed cal.)", "Blind 3-arena\n(self-cal.)"]
    vla_sr  = [1.1, 2.2, 2.2]
    tool_sr = [42.2, 5.6, 7.8]
    x = np.arange(len(envs))
    w = 0.34

    ax.bar(x - w/2, vla_sr, width=w, color=C_SLATE, edgecolor="white", label="Best no-tool VLA")
    ax.bar(x + w/2, tool_sr, width=w, color=[C_BLUE, C_RED, C_RED], edgecolor="white", label="Zero-depth RGB tool")

    for i, (v, t) in enumerate(zip(vla_sr, tool_sr)):
        ax.text(x[i] - w/2, v + 1.0, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.2, color="#475569")
        ax.text(x[i] + w/2, t + 1.0, f"{t:.1f}%", ha="center", va="bottom",
                fontsize=7.4, fontweight="bold", color=C_NAVY if i == 0 else C_RED)

    ax.annotate("Blind transfer\ncollapses", xy=(1.55 + w/2, 9.8), xytext=(1.50, 29.0),
                ha="center", arrowprops=dict(arrowstyle="->", color=C_RED, lw=1.0),
                fontsize=7.3, fontweight="bold", color=C_RED)

    ax.set_xticks(x)
    ax.set_xticklabels(envs, fontsize=7.7)
    ax.set_ylim(0, 56)
    ax.set_ylabel("Unseen-pair SR (%)")
    ax.set_title("(a) §4.1 Open-Loop Tool Collapse", fontweight="bold", pad=7)
    ax.grid(axis="y", linestyle="--", alpha=0.30)
    ax.legend(loc="upper right", frameon=True, framealpha=0.95, edgecolor="#CBD5E1", fontsize=7.1)

    # --- Panel (b): §4.2 Latin-Square Typed Contracts + Pixel-Coupling Tax ---
    ax = axes[1]
    groups = ["Qwen3.5-9B\n(image)", "Qwen2.5-7B\n(image)", "Qwen3.5-9B\n(text-only)"]
    raw_v   = [34.3, 15.7, 49.1]
    form_v  = [31.5, 25.9, 33.3]
    typed_v = [68.5, 58.3, 88.9]
    x = np.arange(len(groups))
    w = 0.25

    ax.bar(x - w, raw_v, width=w, color=C_AMBER, edgecolor="white", label="Raw numbers")
    ax.bar(x, form_v, width=w, color=C_RED, edgecolor="white", label="Formula (0% off-nom.)")
    ax.bar(x + w, typed_v, width=w, color=[C_BLUE, C_BLUE, C_TEAL], edgecolor="white", label="Typed $\\mathcal{C}_{\\mathrm{kin}}$")

    ax.axhline(33.3, color=C_DARK, linestyle="--", lw=0.95)
    # Place floor label cleanly over the low Qwen2.5-7B Raw/Formula bars (x=0.85, empty space!)
    ax.text(0.88, 35.0, "Default-1.0x floor (33.3%)", ha="center", va="bottom",
            fontsize=6.7, color=C_DARK, path_effects=HALO)

    for i in range(3):
        ax.text(x[i] - w, raw_v[i] + 1.3, f"{raw_v[i]:.0f}", ha="center", va="bottom", fontsize=7.1, color=C_DARK)
        ax.text(x[i], form_v[i] + 1.3, f"{form_v[i]:.0f}", ha="center", va="bottom", fontsize=7.1, color=C_RED)
        ax.text(x[i] + w, typed_v[i] + 1.3, f"{typed_v[i]:.0f}", ha="center", va="bottom",
                fontsize=7.6, fontweight="bold", color=C_NAVY if i < 2 else C_TEAL)

    # Pixel-coupling tax cleanly BELOW legend (y=96)
    ax.annotate("", xy=(0 + w, 96.5), xytext=(2 + w, 96.5),
                arrowprops=dict(arrowstyle="<->", color=C_RED, lw=1.05))
    ax.text(1 + w, 98.2, "Pixel-coupling tax: -20.4 pts", ha="center", va="bottom",
            fontsize=7.2, fontweight="bold", color=C_RED)

    ax.set_xticks(x)
    ax.set_xticklabels(groups, fontsize=7.6)
    ax.set_ylim(0, 128)
    ax.set_ylabel("Latin-square inverse acc. (%)")
    ax.set_title("(b) §4.2 Typed $\\mathcal{C}_{\\mathrm{kin}}$ & Pixel Tax", fontweight="bold", pad=7)
    ax.grid(axis="y", linestyle="--", alpha=0.30)
    ax.legend(loc="upper center", bbox_to_anchor=(0.50, 0.99), ncol=2,
              columnspacing=0.8, handletextpad=0.4,
              frameon=True, framealpha=0.95, edgecolor="#CBD5E1", fontsize=6.7)

    # --- Panel (c): §4.3 Deterministic 72/72 CRN Live Utility ---
    ax = axes[2]
    methods = ["L3 J3x\nraw", "L3 J3x\n+T9B", "Open-\nLoop", "Raw\n9B", "Typ\n7B", "Prop.\nsw.", "GDINO\n+Prop", "Typ 9B\n(L4)"]
    vals    = [-0.611, -0.426, -0.056, -0.042, +0.023, +0.056, +0.083, +0.111]
    colors  = [C_RED, C_CORAL, C_SLATE, C_AMBER, "#5B9BD5", "#94A3B8", C_TEAL, C_NAVY]
    x = np.arange(len(methods))

    ax.bar(x, vals, width=0.60, color=colors, edgecolor="white")
    ax.axhline(0.0, color=C_DARK, lw=0.95)
    ax.axhline(0.389, color=C_DARK, linestyle="--", lw=0.95)
    ax.text(7.35, 0.405, "CRN oracle ceiling (+0.39)", ha="right", va="bottom", fontsize=7.0, color=C_DARK)

    for i, v in enumerate(vals):
        va = "bottom" if v >= 0 else "top"
        dy = 0.018 if v >= 0 else -0.024
        ax.text(x[i], v + dy, f"{v:+.2f}", ha="center", va=va,
                fontsize=7.0, fontweight="bold" if i in (1, 7) else "normal",
                color=C_NAVY if i == 7 else (C_RED if i <= 1 else C_DARK))

    ax.annotate("", xy=(7, 0.24), xytext=(1, 0.24),
                arrowprops=dict(arrowstyle="<->", color=C_NAVY, lw=1.05))
    ax.text(4.0, 0.26, "Same Typed 9B gate: L4 beats L3 by +0.54 ($p_{all}=.027$)",
            ha="center", va="bottom", fontsize=6.9, fontweight="bold", color=C_NAVY)

    ax.set_xticks(x)
    ax.set_xticklabels(methods, fontsize=6.9)
    ax.set_ylim(-0.74, 0.49)
    ax.set_ylabel("Live CRN utility $U$")
    ax.set_title("(c) §4.3 72/72 CRN Live Utility (N=216/arm)", fontweight="bold", pad=7)
    ax.grid(axis="y", linestyle="--", alpha=0.30)

    save_pdf(fig, "fig3_act2_grounding_and_interfaces.pdf")


# =====================================================================
# FIGURE 4: Real MuJoCo Visual Case Studies (4 Concrete Locked Episodes)
# =====================================================================
def make_fig4():
    z = np.load(os.path.join(ROOT, "results/revival/r48_a_native512_layer_probes/native512_dense_pack.npz"),
                allow_pickle=True)
    ood_rgb = z["ood_rgb512"][134]
    ood_mask128 = z["ood_mask128"][134].astype(float)
    blind_prior64 = z["tr_mask64"].astype(float).mean(axis=0)

    k_intact = np.array(Image.open(os.path.join(ROOT, "results/revival/same_room_scenes/G_intact_512.png")))
    k_del    = np.array(Image.open(os.path.join(ROOT, "results/revival/same_room_scenes/G_del_bowl_512.png")))
    k_b3_path = os.path.join(ROOT, "results/revival/r9_e3_multiroom_scenes/R5_kscene1_intact_512.png")
    k_b3 = np.array(Image.open(k_b3_path)) if os.path.exists(k_b3_path) else k_intact

    fig = plt.figure(figsize=(11.4, 3.40))
    gs = fig.add_gridspec(1, 4, width_ratios=[1.0, 1.0, 1.12, 1.05], wspace=0.30)

    # --- Case (a): Visual Geometry Erosion on Real OOD 512^2 Frame ---
    ax = fig.add_subplot(gs[0])
    ax.imshow(ood_rgb)
    mask_512 = np.array(Image.fromarray((ood_mask128 * 255).astype(np.uint8)).resize((512, 512), Image.NEAREST)) > 127
    ax.contour(mask_512, levels=[0.5], colors=["#00E5FF"], linewidths=1.5)
    overlay = np.zeros((512, 512, 4))
    overlay[mask_512] = [0.0, 0.90, 1.0, 0.22]
    ax.imshow(overlay)
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(True); sp.set_color("#CBD5E1"); sp.set_linewidth(0.8)
    ax.set_title("(a) §3.3 LLM Mask Erosion\n(Real OOD 512² Frame)", fontweight="bold", fontsize=8.4, pad=6)

    ins = ax.inset_axes([0.56, 0.56, 0.41, 0.41])
    ins.imshow(blind_prior64, cmap="magma", vmin=0, vmax=max(0.35, blind_prior64.max()))
    ins.set_xticks([]); ins.set_yticks([])
    ins.set_title("Blind prior", fontsize=6.5, color="white", pad=1.5,
                  bbox=dict(boxstyle="square,pad=0.14", fc="black", alpha=0.68, ec="none"))
    for sp in ins.spines.values():
        sp.set_color("white"); sp.set_linewidth(1.0)

    ax.text(0.5, -0.06,
            "Cyan: GT manipulable objects\n"
            "Merger/L8: 37–42% fgIoU\n"
            "L32: 23% (512²), 13.9% (256²)\n"
            "vs. 13.1% image-free prior",
            transform=ax.transAxes, ha="center", va="top", fontsize=7.0, color=C_DARK,
            bbox=dict(boxstyle="round,pad=0.28", fc="#F8FAFC", ec="#CBD5E1", lw=0.8))

    # --- Case (b): Missing-Target Deletion Abstention ---
    ax = fig.add_subplot(gs[1])
    crop_i = k_intact[135:435, 95:425]
    crop_d = k_del[135:435, 95:425]
    stacked = np.concatenate([crop_i, np.full((12, crop_i.shape[1], 3), 255, dtype=np.uint8), crop_d], axis=0)
    ax.imshow(stacked)
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(True); sp.set_color("#CBD5E1"); sp.set_linewidth(0.8)
    ax.text(8, 24, "Intact scene", fontsize=6.7, fontweight="bold", color="white",
            bbox=dict(boxstyle="round,pad=0.16", fc=C_NAVY, alpha=0.88, ec="none"))
    ax.text(8, crop_i.shape[0] + 36, "Deleted (no bowl)", fontsize=6.7, fontweight="bold", color="white",
            bbox=dict(boxstyle="round,pad=0.16", fc=C_RED, alpha=0.92, ec="none"))
    ax.set_title("(b) §4.3 Missing-Target Gate\n(CRN Ep. t24_missing_i10)", fontweight="bold", fontsize=8.4, pad=6)

    ax.text(0.5, -0.06,
            "Proprio / GDINO: CTRL_A (U=-1)\n"
            "Raw $\\pi_{0.5}$: acts 105/105 del.\n"
            "Typed 9B (L4): HALT (U=0)\n"
            "0% intact FH | .647 AUROC",
            transform=ax.transAxes, ha="center", va="top", fontsize=7.0, color=C_DARK,
            bbox=dict(boxstyle="round,pad=0.28", fc="#F8FAFC", ec="#CBD5E1", lw=0.8))

    # --- Case (c): Body Shift B3 (0.35x) Exact Probability Trace ---
    ax = fig.add_subplot(gs[2])
    ctrls = ["1.0x\n(stalls)", "2.5x\n(correct)", "0.5x\n(slow)"]
    p_raw  = [0.38, 0.11, 0.33]
    p_form = [0.29, 0.07, 0.22]
    p_typ  = [0.20, 0.26, 0.06]
    xc = np.arange(3)
    wc = 0.25

    ax.bar(xc - wc, p_raw, width=wc, color=C_AMBER, edgecolor="white", label="Raw numbers")
    ax.bar(xc, p_form, width=wc, color=C_RED, edgecolor="white", label="Formula stated")
    ax.bar(xc + wc, p_typ, width=wc, color=C_NAVY, edgecolor="white", label="Typed $\\mathcal{C}_{\\mathrm{kin}}$")

    for i in range(3):
        ax.text(xc[i] - wc, p_raw[i] + 0.012, f".{int(round(p_raw[i]*100)):02d}", ha="center", va="bottom", fontsize=6.7)
        ax.text(xc[i], p_form[i] + 0.012, f".{int(round(p_form[i]*100)):02d}", ha="center", va="bottom", fontsize=6.7, color=C_RED)
        ax.text(xc[i] + wc, p_typ[i] + 0.012, f".{int(round(p_typ[i]*100)):02d}", ha="center", va="bottom",
                fontsize=7.0, fontweight="bold", color=C_NAVY)

    ax.annotate("Switches to\n2.5x!", xy=(1 + wc, 0.285), xytext=(1.35, 0.375),
                ha="center", arrowprops=dict(arrowstyle="->", color=C_NAVY, lw=1.0),
                fontsize=7.0, fontweight="bold", color=C_NAVY)

    ax.set_xticks(xc)
    ax.set_xticklabels(ctrls, fontsize=7.5)
    ax.set_ylim(0, 0.58)
    ax.set_ylabel("Qwen3.5-9B token prob.")
    ax.set_title("(c) §4.2–4.3 Geared Arm B3\n(Task 24, g=0.35x, Order 1)", fontweight="bold", fontsize=8.4, pad=6)
    ax.grid(axis="y", linestyle="--", alpha=0.30)
    ax.legend(loc="upper center", bbox_to_anchor=(0.50, 0.99), ncol=1,
              frameon=True, framealpha=0.94, edgecolor="#CBD5E1", fontsize=6.5)

    ax.text(0.5, -0.22,
            "Raw/Form: pick 1.0x -> stall\n"
            "Typed $\\mathcal{C}_{\\mathrm{kin}}$: predicts 0.88x\n"
            "-> switches 2.5x -> solves!",
            transform=ax.transAxes, ha="center", va="top", fontsize=7.0, color=C_DARK,
            bbox=dict(boxstyle="round,pad=0.28", fc="#EBF4FF", ec=C_BLUE, lw=0.8))

    # --- Case (d): Same Exact CRN Episode (s101_t24_B3_slow_intact_i13) ---
    ax = fig.add_subplot(gs[3])
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis("off")
    ax.set_title("(d) §3.1 + §4.3 Locked CRN Trace\n(s101_t24_B3_slow_intact_i13)", fontweight="bold", fontsize=8.3, pad=6)

    ins_d = ax.inset_axes([0.10, 0.56, 0.80, 0.42])
    ins_d.imshow(k_b3[80:460, 60:452])
    ins_d.set_xticks([]); ins_d.set_yticks([])
    ins_d.text(10, 34, "Shared kitchen, B3 (0.35x)", fontsize=6.4, fontweight="bold", color="white",
               bbox=dict(boxstyle="round,pad=0.16", fc="black", alpha=0.72, ec="none"))
    for sp in ins_d.spines.values():
        sp.set_color("#CBD5E1"); sp.set_linewidth(0.8)

    cards = [
        (4.15, "Open-Loop 9B (no $\\mathcal{C}_{\\mathrm{kin}}$)", "HALT (false halt)   U=0.0", "#F1F5F9", C_SLATE),
        (2.85, "Raw 9B + Isolated L4", "1.0x -> 300s FAIL  U=-1.0", "#FEF6E7", C_AMBER),
        (1.55, "Typed 9B + Shared L3", "2.5x -> 300s FAIL  U=-1.0", "#FDECEC", C_RED),
        (0.15, "Typed 9B + Isolated L4", "2.5x -> 124s SOLVE U=+1.0", "#EBF4FF", C_NAVY),
    ]
    for cy, head, res, bg, ec in cards:
        box = FancyBboxPatch((0.15, cy), 9.7, 1.12,
                             boxstyle="round,pad=0.04,rounding_size=0.18",
                             facecolor=bg, edgecolor=ec,
                             linewidth=1.5 if ec == C_NAVY else 0.9)
        ax.add_patch(box)
        ax.text(0.50, cy + 0.78, head, ha="left", va="center", fontsize=6.8, fontweight="bold", color=ec)
        ax.text(0.50, cy + 0.30, res, ha="left", va="center", fontsize=6.7,
                fontweight="bold" if ec == C_NAVY else "normal", color=C_DARK)

    ax.text(0.5, -0.06,
            "Exact same seed & start:\n"
            "Needs BOTH typed $\\mathcal{C}_{\\mathrm{kin}}$\n"
            "AND isolated L4 skills!",
            transform=ax.transAxes, ha="center", va="top", fontsize=7.0, fontweight="bold", color=C_NAVY,
            bbox=dict(boxstyle="round,pad=0.28", fc="#EBF4FF", ec=C_NAVY, lw=0.9))

    save_pdf(fig, "fig4_visual_case_studies.pdf")


if __name__ == "__main__":
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
    print("ALL 4 UNIFIED MAIN FIGURES REGENERATED.")
