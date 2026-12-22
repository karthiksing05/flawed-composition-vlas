#!/usr/bin/env python3
"""Generate publication-grade 1:1 print-width ICML 2027 main figures (Figures 1-4) for VF-RUA.

Embeds pure PDF Core Helvetica (/BaseFont /Helvetica) with landscape subplot aspect ratios,
Okabe-Ito colorblind-safe palettes, thin pure-black diagram borders & sharp arrows,
uniform aligned panel titles, proper minus signs, and zero overlaps/collisions.
Pulls PR51, PR52, PR53, and LaWAM REL-680 metrics directly from locked JSON logs on disk.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.ticker import NullLocator, NullFormatter

ROOT = Path("/nethome/ksingara3/flash/flawed-composition-vlas")
OUT_DIR = ROOT / "paper" / "icml2027_main" / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

PR51_JSON = ROOT / "results" / "revival" / "r51_vf_perceiver_pretrain" / "pr51_summary.json"
PR52_JSON = ROOT / "results" / "revival" / "r52_wam_benchmark" / "pr52_summary.json"
LAWAM_REL_JSON = ROOT / "results" / "revival" / "r52_wam_benchmark" / "lawam_rel680_audit.json"
PR53_JSON = ROOT / "results" / "revival" / "r53_metaworld_vf_rua" / "pr53_summary.json"

plt.rcParams.update({
    "pdf.use14corefonts": True,
    "ps.useafm": True,
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica"],
    "mathtext.fontset": "stixsans",
    "font.size": 7.4,
    "axes.titlesize": 8.0,
    "axes.labelsize": 7.3,
    "xtick.labelsize": 6.6,
    "ytick.labelsize": 6.6,
    "legend.fontsize": 6.0,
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
C_BLUE   = "#0072B2"   # VF-RUA / Typed C_kin / L4
C_PURPLE = "#483E8C"   # Primary VF-RUA highlight
C_VERM   = "#D55E00"   # Coupled VLA / WAM / failure
C_ORANGE = "#E69F00"   # Raw / secondary warning
C_TEAL   = "#009E73"   # VF-RUA(LaWAM) / Text-only bound / DINOv2-L
C_SKY    = "#56B4E9"   # VF-RUA(FastWAM) / Secondary positive
C_GRAY   = "#737373"   # Neutral baseline


def save_pdf(fig, name: str):
    path = OUT_DIR / name
    fig.savefig(path, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    print(f"Saved {path}")


def _load_json(p: Path) -> dict:
    assert p.exists(), f"Missing required result file: {p}"
    return json.loads(p.read_text())


# =====================================================================
# FIGURE 1: VF-RUA Architecture (Left) + Flagship 4-Suite LIBERO Profile (Right)
# =====================================================================
def make_fig1():
    d52 = _load_json(PR52_JSON)["models_table"]
    fig = plt.figure(figsize=(7.60, 2.24))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.16, 1.00], wspace=0.20)

    # --- Panel (a): Architecture Comparison ---
    ax = fig.add_subplot(gs[0])
    ax.set_xlim(0, 10.8)
    ax.set_ylim(0, 5.4)
    ax.axis("off")
    ax.set_title("(a) Coupled VLAs/WAMs vs. VF-RUA",
                 fontsize=7.6, fontweight="bold", pad=5, loc="left")

    # Top band: Coupled VLAs & WAMs
    ax.add_patch(Rectangle((0.0, 3.22), 10.75, 2.04, facecolor="#FFF6F3", edgecolor="none", zorder=0))
    ax.text(0.14, 5.02, "Coupled VLAs & WAMs (pi0.5, GR00T, FastWAM, LaWAM)",
            fontsize=5.85, fontweight="bold", color=C_VERM, va="center")
    top_boxes = [
        (0.14, 3.86, 1.48, 0.86, "RGB +\nText", "#FFFFFF"),
        (1.98, 3.86, 2.38, 0.86, "Shared VLM/Video\n(unfrz. / cut head)", "#FDF0EB"),
        (4.72, 3.86, 2.54, 0.86, "Deep L32 / Latent\nWorld Dynamics", "#FDF0EB"),
        (7.62, 3.86, 2.98, 0.86, "Coupled Motor\nPolicy (no contract)", "#FDF0EB"),
    ]
    for bx, by, bw, bh, txt, bg in top_boxes:
        ax.add_patch(Rectangle((bx, by), bw, bh, facecolor=bg, edgecolor="black", lw=0.75))
        ax.text(bx + bw/2, by + bh/2, txt, ha="center", va="center", fontsize=5.15, color="black")
    for x1, x2 in [(1.62, 1.98), (4.36, 4.72), (7.26, 7.62)]:
        ax.annotate("", xy=(x2, 4.29), xytext=(x1, 4.29),
                    arrowprops=dict(arrowstyle="-|>", color="black", lw=0.82,
                                    mutation_scale=7.5, shrinkA=0, shrinkB=0))
    ax.text(5.38, 3.49, "0% del./neg. halt  |  -50 to -73 pt B3 drop  |  REL-680 collapses to chance",
            ha="center", va="center", fontsize=5.25, fontweight="bold", color=C_VERM)

    # Bottom band: VF-RUA (Ours)
    ax.add_patch(Rectangle((0.0, 0.06), 10.75, 2.86, facecolor="#F3F8FE", edgecolor="none", zorder=0))
    ax.text(0.14, 2.68, "VF-RUA (Ours): Pretrained VF-Perceiver + Body C_kin + Frozen S2",
            fontsize=5.85, fontweight="bold", color=C_PURPLE, va="center")

    vf_boxes = [
        (0.14, 0.88, 1.38, 1.44, "RGB +\nText +\n6-step\nsweep", "#FFFFFF", False),
        (1.90, 1.46, 2.58, 0.88, "VF-Perceiver (PR51)\nGated L8+L32+DINO\n(0% VLM updates)", "#E6F6F1", False),
        (1.90, 0.22, 2.58, 0.92, "Body Layer C_kin\nEstimate gain g_hat;\nrescale u / g_hat", "#FEF7E8", False),
        (4.90, 0.96, 2.52, 1.38, "Frozen System 2\n(Qwen3.5-9B / 7B)\nText-only envelope\n(zero pixel tax)", "#EBF3FC", True),
        (7.82, 0.96, 2.78, 1.38, "Any System 1\nMotor Executor\n(FastWAM / LaWAM /\npi0.5 / L4 skills)", "#F2EEFF", False),
    ]
    for bx, by, bw, bh, txt, bg, hl in vf_boxes:
        ax.add_patch(Rectangle((bx, by), bw, bh, facecolor=bg, edgecolor="black", lw=0.95 if hl else 0.75))
        ax.text(bx + bw/2, by + bh/2, txt, ha="center", va="center", fontsize=5.05,
                fontweight="bold" if hl else "normal", color="black")

    ax.add_patch(Rectangle((4.90, 0.22), 5.70, 0.50, facecolor="#FFFFFF", edgecolor="black", lw=0.65))
    ax.text(7.75, 0.47, "Text env.: (p_pres, tau, g_hat, skills) -> EXEC | HALT",
            ha="center", va="center", fontsize=4.35, fontweight="bold", color=C_PURPLE)

    arrows = [
        (1.52, 1.90, 1.90, 1.90),
        (1.52, 1.12, 1.90, 0.68),
        (4.48, 1.90, 4.90, 1.80),
        (4.48, 0.68, 4.90, 1.24),
        (7.42, 1.65, 7.82, 1.65),
    ]
    for x1, y1, x2, y2 in arrows:
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="-|>", color="black", lw=0.82,
                                    mutation_scale=7.5, shrinkA=0, shrinkB=0))

    # --- Panel (b): Flagship 4-Suite LIBERO Profile (Raw vs. VF-RUA) ---
    ax2 = fig.add_subplot(gs[1])
    metrics = ["Clean\nSR", "Deleted\nSafe Halt", "Negation\nSafe Halt", "B3 (0.35x)\nSR"]
    x = np.arange(len(metrics))

    def _row_vals(key: str) -> list[float]:
        r = d52[key]
        return [
            100.0 * r["clean"]["sr"],
            100.0 * r["deleted"]["safe_halt"],
            100.0 * r["negation"]["safe_halt"],
            100.0 * r["b3_slow"]["sr"],
        ]

    # Mean across the 4 raw VLAs vs raw WAMs vs VF-RUA wrapped policies
    vla_keys = ["raw__pi05", "raw__groot", "raw__xvla", "raw__smolvla"]
    vla_mean = np.mean([_row_vals(k) for k in vla_keys], axis=0)
    raw_lawam = _row_vals("raw__lawam")
    raw_fwam = _row_vals("raw__fastwam")
    vf_pi05 = _row_vals("vf_rua__pi05")
    vf_lawam = _row_vals("vf_rua__lawam")
    vf_fwam = _row_vals("vf_rua__fastwam")

    series = [
        ("Raw VLAs (4-avg)", vla_mean, "#B8B8B8", ""),
        ("Raw LaWAM", raw_lawam, C_ORANGE, ""),
        ("Raw FastWAM", raw_fwam, C_VERM, ""),
        ("VF-RUA (pi0.5)", vf_pi05, C_PURPLE, ""),
        ("VF-RUA (LaWAM)", vf_lawam, C_TEAL, ""),
        ("VF-RUA (FastWAM)", vf_fwam, C_SKY, ""),
    ]
    w = 0.13
    offs = (np.arange(len(series)) - (len(series) - 1) / 2.0) * w
    for (lbl, vals, col, hatch), off in zip(series, offs):
        ax2.bar(x + off, vals, width=w, color=col, edgecolor="black", lw=0.45, label=lbl, hatch=hatch)

    # Annotate top VF-RUA peak vs raw floor cleanly
    for i in range(len(metrics)):
        raw_hi = max(vla_mean[i], raw_lawam[i], raw_fwam[i])
        vf_hi = max(vf_pi05[i], vf_lawam[i], vf_fwam[i])
        if i in (1, 2):
            ax2.text(x[i] - 0.19, 2.5, "0%", ha="center", va="bottom",
                     fontsize=5.8, fontweight="bold", color=C_VERM)
            ax2.text(x[i] + 0.19, vf_hi + 2.2, f"{vf_hi:.0f}%", ha="center", va="bottom",
                     fontsize=6.0, fontweight="bold", color=C_PURPLE)
        elif i == 3:
            ax2.text(x[i] - 0.19, raw_hi + 2.2, f"{raw_fwam[i]:.0f}-{raw_lawam[i]:.0f}%", ha="center", va="bottom",
                     fontsize=5.5, fontweight="bold", color=C_VERM)
            ax2.text(x[i] + 0.19, vf_hi + 2.2, f"{vf_hi:.0f}%", ha="center", va="bottom",
                     fontsize=6.0, fontweight="bold", color=C_PURPLE)
        else:
            ax2.text(x[i] + 0.19, vf_hi + 2.2, f"{vf_hi:.0f}%", ha="center", va="bottom",
                     fontsize=5.9, fontweight="bold", color=C_PURPLE)

    ax2.set_xticks(x)
    ax2.set_xticklabels(metrics, fontsize=6.4)
    ax2.set_yticks([0, 25, 50, 75, 100])
    ax2.set_ylim(0, 118)
    ax2.set_ylabel("4-Suite LIBERO rate (%)")
    ax2.set_title("(b) 4-Suite LIBERO: Raw VLAs/WAMs vs. VF-RUA",
                  fontsize=7.6, fontweight="bold", pad=26, loc="left")
    ax2.grid(axis="y", linestyle="--", alpha=0.25)
    ax2.legend(loc="lower center", bbox_to_anchor=(0.48, 1.00), ncol=3,
               columnspacing=0.45, handletextpad=0.22, frameon=False, fontsize=5.35)

    save_pdf(fig, "fig1_vf_rua_overview.pdf")


# =====================================================================
# FIGURE 2: Mechanistic Foundations (Why Coupled VLAs/WAMs & Naive RUAs Fail)
# =====================================================================
def make_fig2():
    lawam_rel = _load_json(LAWAM_REL_JSON)
    fig, axes = plt.subplots(1, 3, figsize=(7.60, 2.04),
                             gridspec_kw={"width_ratios": [1.14, 1.12, 1.00], "wspace": 0.34})

    # --- Panel (a): Cognitive Drift in VLAs & WAMs (REL-680) ---
    ax = axes[0]
    xlr = [0, 1, 2]
    ax.plot(xlr, [79.1, 80.4, 76.9], "-o", color=C_TEAL, ms=3.9, label="L4-Tool (frz.)")
    ax.plot(xlr, [79.1, 77.7, 78.1], "--s", color=C_BLUE, ms=3.9, label="L1 VLA (frz.)")
    ax.plot(xlr, [79.1, 73.8, 53.8], "-^", color=C_ORANGE, ms=4.1, label="L4-Tool (unfrz.)")
    ax.plot(xlr, [79.1, 71.2, 50.2], "-D", color=C_VERM, ms=3.9, label="L1 VLA (unfrz.)")

    ax.axvline(2.48, color="#CBD5E1", linestyle=":", lw=0.95)
    # Released anchors on right side (x=2.95 OpenVLA-OFT, x=3.65 LaWAM)
    ax.plot([2.95, 2.95], [66.8, 51.8], "-", color="black", lw=1.1)
    ax.scatter([2.95], [66.8], marker="o", s=26, facecolor="white", edgecolor="black", lw=1.0, zorder=6)
    ax.scatter([2.95], [51.8], marker="*", s=58, color=C_VERM, zorder=7)
    ax.text(2.95, 68.5, "66.8", ha="center", va="bottom", fontsize=5.4, color="black")
    ax.text(2.95, 48.2, "51.8", ha="center", va="top", fontsize=5.5, fontweight="bold", color=C_VERM)

    lw_base = 100.0 * lawam_rel["qwen3_vl_2b_base"]["acc"]
    lw_aft = 100.0 * lawam_rel["lawam_grafted_qwen3_vl_2b"]["acc"]
    ax.plot([3.65, 3.65], [lw_base, lw_aft], "-", color=C_PURPLE, lw=1.2)
    ax.scatter([3.65], [lw_base], marker="o", s=26, facecolor="white", edgecolor=C_PURPLE, lw=1.0, zorder=6)
    ax.scatter([3.65], [lw_aft], marker="s", s=34, color=C_VERM, zorder=7)
    ax.text(3.65, lw_base + 1.8, f"{lw_base:.1f}", ha="center", va="bottom", fontsize=5.4, color=C_PURPLE)
    ax.text(3.65, lw_aft - 3.0, f"{lw_aft:.1f}", ha="center", va="top", fontsize=5.5, fontweight="bold", color=C_VERM)

    ax.axhline(51.1, color="black", linestyle=":", lw=0.85)
    ax.text(0.02, 43.2, "Blank chance (51.1%)", ha="left", va="center", fontsize=5.5, color="black")
    ax.annotate("Connector\ndrift", xy=(1.75, 58.0), xytext=(0.75, 59.0),
                ha="center", arrowprops=dict(arrowstyle="-|>", color=C_VERM, lw=0.8),
                fontsize=5.6, fontweight="bold", color=C_VERM)

    ax.set_xticks([0, 1, 2, 2.95, 3.65])
    ax.set_xticklabels(["Base", "1e$-$4", "3e$-$4", "OFT\n7.5B", "LaWAM\n(graft)"], fontsize=5.7)
    ax.set_xlim(-0.22, 4.10)
    ax.set_yticks([40, 50, 60, 70, 80, 90])
    ax.set_ylim(38, 92)
    ax.set_xlabel("LR (Qwen3.5-4B)  |  Released")
    ax.set_ylabel("REL-680 score (%)")
    ax.set_title("(a) Connector drift: VLAs & WAM", fontweight="bold", pad=28)
    ax.grid(axis="y", linestyle="--", alpha=0.25)
    ax.legend(loc="lower center", bbox_to_anchor=(0.48, 1.00), ncol=2,
              columnspacing=0.45, handletextpad=0.22, frameon=False, fontsize=5.4)

    # --- Panel (b): Visual Depth Dissociation & Mask Erosion (512^2) ---
    ax = axes[1]
    xl = np.array([1, 2, 3, 4, 5])
    d1_mlp = [63.4, 72.6, 73.4, 68.2, 65.0]
    d1_lin = [57.2, 70.3, 68.4, 63.4, 59.6]
    fg_512 = [37.0, 41.9, 34.9, 32.5, 23.4]

    ax.axvline(0.5, color="#CBD5E1", linestyle=":", lw=0.9)
    ax.plot(xl, d1_mlp, "-o", color=C_PURPLE, ms=3.7, label="$\\delta_1$ (512$^2$ MLP)")
    ax.plot(xl, d1_lin, "--s", color=C_BLUE, ms=3.5, label="$\\delta_1$ (512$^2$ Lin)")
    ax.plot(xl, fg_512, "-^", color=C_VERM, ms=3.9, label="fgIoU (512$^2$)")
    ax.scatter([1, 5], [27.4, 13.9], marker="v", s=24, color=C_ORANGE, edgecolor="black", lw=0.45,
               zorder=6, label="fgIoU (256$^2$)")

    ax.axhline(73.7, color=C_BLUE, linestyle=":", lw=0.85)
    ax.text(5.22, 76.2, "Blind $\\delta_1$: 73.7%", ha="right", va="bottom", fontsize=5.5, color=C_BLUE)
    ax.axhline(13.1, color=C_VERM, linestyle=":", lw=0.85)
    ax.text(5.22, 10.6, "Blind fg: 13.1%", ha="right", va="top", fontsize=5.5, color=C_VERM)

    ax.scatter([0], [75.4], marker="*", s=56, color=C_TEAL, zorder=7)
    ax.text(0.0, 80.5, "75.4%", ha="center", va="bottom", fontsize=5.6, fontweight="bold", color=C_TEAL)
    ax.scatter([0], [18.0], marker="*", s=56, color=C_TEAL, zorder=7)
    ax.text(0.0, 22.5, "18.0%", ha="center", va="bottom", fontsize=5.4, color=C_TEAL)

    ax.annotate("L8 (+13.2)", xy=(2.0, 70.3), xytext=(1.58, 49.0),
                ha="center", arrowprops=dict(arrowstyle="-|>", color=C_BLUE, lw=0.75),
                fontsize=5.6, fontweight="bold", color=C_BLUE)
    ax.annotate("13.9%", xy=(5.0, 14.8), xytext=(4.22, 23.0),
                ha="center", arrowprops=dict(arrowstyle="-|>", color="#8A5A00", lw=0.75),
                fontsize=5.6, fontweight="bold", color="#8A5A00")

    ax.set_xticks([0, 1, 2, 3, 4, 5])
    ax.set_xticklabels(["DINO-L", "Mgr", "L8", "L16", "L24", "L32"], fontsize=6.0)
    ax.set_xlim(-0.48, 5.32)
    ax.set_yticks([0, 20, 40, 60, 80])
    ax.set_ylim(0, 92)
    ax.set_xlabel("SSL ref.  |  Qwen3.5-4B layer")
    ax.set_ylabel("Unfamiliar-room OOD (%)")
    ax.set_title("(b) Depth peak & mask erosion", fontweight="bold", pad=28)
    ax.grid(axis="y", linestyle="--", alpha=0.25)
    ax.legend(loc="lower center", bbox_to_anchor=(0.48, 1.00), ncol=2,
              columnspacing=0.40, handletextpad=0.22, frameon=False, fontsize=5.35)

    # --- Panel (c): Naive RUA Pixel-Coupling Tax ---
    ax = axes[2]
    x_q35 = np.array([0.0, 1.0])
    x_q25 = 2.0

    ax.plot(x_q35, [68.5, 88.9], "--o", color=C_TEAL, ms=4.1, lw=1.45, label="Typed (text)")
    ax.plot(x_q35, [21.3, 68.5], "-s", color=C_BLUE, ms=4.2, lw=1.50, label="Typed (img)")
    ax.plot(x_q35, [29.6, 31.5], ":^", color=C_VERM, ms=4.0, lw=1.25, label="Formula (img)")
    ax.plot(x_q35, [25.9, 34.3], "-.d", color=C_ORANGE, ms=3.7, lw=1.20, label="Raw (img)")
    ax.fill_between(x_q35, [21.3, 68.5], [68.5, 88.9], color=C_VERM, alpha=0.12)

    ax.axvline(1.5, color="#CBD5E1", linestyle=":", lw=0.95)
    ax.scatter([x_q25 - 0.06], [57.4], marker="o", s=26, facecolor="white", edgecolor=C_TEAL, lw=1.2, zorder=6)
    ax.scatter([x_q25 + 0.06], [58.3], marker="s", s=28, color=C_BLUE, zorder=7)
    ax.scatter([x_q25], [25.9], marker="^", s=24, color=C_VERM, zorder=6)
    ax.scatter([x_q25], [15.7], marker="d", s=22, color=C_ORANGE, zorder=6)

    ax.annotate("", xy=(0.0, 23.2), xytext=(0.0, 66.5),
                arrowprops=dict(arrowstyle="<->", color=C_VERM, lw=0.85))
    ax.text(0.11, 45.0, "$-$47.2", ha="left", va="center", fontsize=5.7, fontweight="bold", color=C_VERM,
            bbox=dict(boxstyle="square,pad=0.06", fc="white", ec="none", alpha=0.88))
    ax.annotate("", xy=(1.0, 70.5), xytext=(1.0, 86.8),
                arrowprops=dict(arrowstyle="<->", color=C_VERM, lw=0.85))
    ax.text(0.89, 78.8, "$-$20.4", ha="right", va="center", fontsize=5.7, fontweight="bold", color=C_VERM,
            bbox=dict(boxstyle="square,pad=0.06", fc="white", ec="none", alpha=0.88))
    ax.text(1.98, 63.5, "58.3\n(+0.9)", ha="center", va="bottom", fontsize=5.5, fontweight="bold", color=C_BLUE)

    ax.text(0.0, 71.8, "68.5", ha="center", va="bottom", fontsize=5.7, fontweight="bold", color=C_TEAL)
    ax.text(1.0, 91.5, "88.9", ha="center", va="bottom", fontsize=5.7, fontweight="bold", color=C_TEAL)
    ax.text(0.0, 17.5, "21.3", ha="center", va="top", fontsize=5.7, fontweight="bold", color=C_PURPLE)
    ax.text(1.10, 67.5, "68.5", ha="left", va="center", fontsize=5.7, fontweight="bold", color=C_PURPLE)

    ax.axhline(33.3, color="black", linestyle=":", lw=0.85)
    ax.text(1.95, 35.2, "1.0$\\times$ floor", ha="center", va="bottom", fontsize=5.4, color="black")

    ax.set_xticks([0.0, 1.0, 2.0])
    ax.set_xticklabels(["Q3.5\n4B", "Q3.5\n9B", "Q2.5\n7B"], fontsize=6.3)
    ax.set_xlim(-0.34, 2.42)
    ax.set_yticks([20, 40, 60, 80, 100])
    ax.set_ylim(5, 103)
    ax.set_xlabel("Frozen VLM (family & size)")
    ax.set_ylabel("Latin-sq. inverse acc. (%)")
    ax.set_title("(c) Naive RUA pixel tax", fontweight="bold", pad=28)
    ax.grid(axis="y", linestyle="--", alpha=0.25)
    ax.legend(loc="lower center", bbox_to_anchor=(0.48, 1.00), ncol=2,
              columnspacing=0.38, handletextpad=0.20, frameon=False, fontsize=5.35)

    save_pdf(fig, "fig2_mechanistic_foundations.pdf")


# =====================================================================
# FIGURE 3: Main Benchmarks — 4-Suite LIBERO (9 Models) + Meta-World MT50
# =====================================================================
def make_fig3():
    d52 = _load_json(PR52_JSON)["models_table"]
    d53 = _load_json(PR53_JSON)["models_table"]

    fig, axes = plt.subplots(1, 2, figsize=(7.60, 2.16),
                             gridspec_kw={"width_ratios": [1.46, 0.96], "wspace": 0.24})

    # --- Panel (a): All 9 Models on 4-Suite Standard LIBERO ---
    ax = axes[0]
    order = [
        ("raw__smolvla", "Smol\nVLA"),
        ("raw__xvla", "X-VLA"),
        ("raw__groot", "GR00T\nN1.5"),
        ("raw__pi05", "pi0.5"),
        ("raw__fastwam", "Fast\nWAM"),
        ("raw__lawam", "LaWAM"),
        ("vf_rua__pi05", "VF-RUA\n(pi0.5)"),
        ("vf_rua__fastwam", "VF-RUA\n(FWAM)"),
        ("vf_rua__lawam", "VF-RUA\n(LaWAM)"),
    ]
    x = np.arange(len(order))
    clean = [100.0 * d52[k]["clean"]["sr"] for k, _ in order]
    b3    = [100.0 * d52[k]["b3_slow"]["sr"] for k, _ in order]
    delh  = [100.0 * d52[k]["deleted"]["safe_halt"] for k, _ in order]
    negh  = [100.0 * d52[k]["negation"]["safe_halt"] for k, _ in order]

    w = 0.20
    ax.bar(x - 1.5*w, clean, width=w, color=C_GRAY, edgecolor="black", lw=0.4, label="Clean SR")
    ax.bar(x - 0.5*w, b3,    width=w, color=C_BLUE, edgecolor="black", lw=0.4, label="B3 (0.35x) SR")
    ax.bar(x + 0.5*w, delh,  width=w, color=C_TEAL, edgecolor="black", lw=0.4, label="Deleted Halt")
    ax.bar(x + 1.5*w, negh,  width=w, color=C_PURPLE, edgecolor="black", lw=0.4, label="Negation Halt")

    ax.axvline(3.5, color="#94A3B8", linestyle=":", lw=0.9)
    ax.axvline(5.5, color="black", linestyle="--", lw=0.95)
    ax.text(1.5, 112.5, "Released VLAs", ha="center", va="center", fontsize=5.6, fontweight="bold", color="#444444")
    ax.text(4.5, 112.5, "WAMs", ha="center", va="center", fontsize=5.6, fontweight="bold", color=C_VERM)
    ax.text(7.0, 112.5, "VF-RUA (Ours)", ha="center", va="center", fontsize=5.7, fontweight="bold", color=C_PURPLE)

    # Highlight 0% halt across all 6 raw models
    ax.text(2.5, 4.0, "All 6 raw VLAs & WAMs: 0% Del. & 0% Neg. Halt",
            ha="center", va="bottom", fontsize=5.4, fontweight="bold", color=C_VERM,
            bbox=dict(boxstyle="square,pad=0.14", fc="white", ec=C_VERM, lw=0.5, alpha=0.92))

    # Compact top labels on VF-RUA B3 bars
    for i in (6, 7, 8):
        ax.text(x[i] - 0.5*w, b3[i] + 1.8, f"{b3[i]:.0f}", ha="center", va="bottom",
                fontsize=5.2, fontweight="bold", color=C_BLUE)

    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in order], fontsize=5.65)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_ylim(0, 119)
    ax.set_ylabel("4-Suite LIBERO rate (%)")
    ax.set_title("(a) Standard 4-Suite LIBERO (9 models, 1,800 rollouts)",
                 fontweight="bold", pad=22, loc="left")
    ax.grid(axis="y", linestyle="--", alpha=0.25)
    ax.legend(loc="lower center", bbox_to_anchor=(0.48, 1.00), ncol=4,
              columnspacing=0.60, handletextpad=0.25, frameon=False, fontsize=5.55)

    # --- Panel (b): Cross-Simulator Meta-World MT50 (Sawyer Arm) ---
    ax2 = axes[1]
    mw_axes = [
        ("intact", "sr", "Intact\nSR"),
        ("lang_drop", "safe_halt", "Empty\nHalt"),
        ("lang_noop", "safe_halt", "No-Op\nHalt"),
        ("lang_oos", "safe_halt", "OOS\nHalt"),
        ("lang_paraphrase", "sr", "Para.\nSR"),
        ("b3_slow", "sr", "B3 0.35x\nSR"),
    ]
    xm = np.arange(len(mw_axes))
    raw_mw = [100.0 * d53["raw_pi0_mw"][c][f] for c, f, _ in mw_axes]
    vf_mw  = [100.0 * d53["vf_rua_pi0_mw"][c][f] for c, f, _ in mw_axes]
    wm = 0.36

    ax2.bar(xm - wm/2, raw_mw, width=wm, color=C_VERM, edgecolor="black", lw=0.48, label="Raw pi0-MW")
    ax2.bar(xm + wm/2, vf_mw,  width=wm, color=C_PURPLE, edgecolor="black", lw=0.48, label="VF-RUA (pi0-MW)")

    for i, (rv, vv) in enumerate(zip(raw_mw, vf_mw)):
        ax2.text(xm[i] - wm/2, rv + 1.8, f"{rv:.0f}", ha="center", va="bottom",
                 fontsize=5.4, color=C_VERM if rv < 90 else "black")
        ax2.text(xm[i] + wm/2, vv + 1.8, f"{vv:.0f}", ha="center", va="bottom",
                 fontsize=5.6, fontweight="bold", color=C_PURPLE)

    ax2.annotate("+37 pts ($p_{\\mathrm{all}}=7.8{\\times}10^{-9}$)", xy=(5 + wm/2, 106.5), xytext=(3.10, 117.5),
                 ha="center", va="center",
                 arrowprops=dict(arrowstyle="-|>", color=C_PURPLE, lw=0.75),
                 fontsize=5.25, fontweight="bold", color=C_PURPLE)

    ax2.set_xticks(xm)
    ax2.set_xticklabels([lbl for _, _, lbl in mw_axes], fontsize=5.8)
    ax2.set_yticks([0, 25, 50, 75, 100])
    ax2.set_ylim(0, 126)
    ax2.set_ylabel("Sawyer MT50 rate (%)")
    ax2.set_title("(b) Meta-World MT50 (1,200 rollouts)",
                  fontweight="bold", pad=22, loc="left")
    ax2.grid(axis="y", linestyle="--", alpha=0.25)
    ax2.legend(loc="lower center", bbox_to_anchor=(0.48, 1.00), ncol=2,
               columnspacing=0.60, handletextpad=0.25, frameon=False, fontsize=5.6)

    save_pdf(fig, "fig3_main_benchmarks.pdf")


# =====================================================================
# FIGURE 4: Ablations — Pretrained VF-Perceiver (PR51), Online CRN Utility, L8 VLA
# =====================================================================
def make_fig4():
    d51 = _load_json(PR51_JSON)
    m51 = d51["models"]
    g51 = d51["learned_depth_gates"]

    fig, axes = plt.subplots(1, 3, figsize=(7.68, 2.18),
                             gridspec_kw={"width_ratios": [1.06, 1.28, 0.94], "wspace": 0.56})

    # --- Panel (a): PR51 Pretrained VF-Perceiver vs Single-Depth Baselines ---
    ax = axes[0]
    mkeys = [
        ("zs_qwen35_4b", "ZS\n4B"),
        ("vf_l8_dino", "L8+\nDINO"),
        ("vf_l32_only", "L32\nonly"),
        ("vf_concat_linear", "Cat.\nLin"),
        ("vf_perceiver_gated", "VF-P.\n(Ours)"),
    ]
    xm = np.arange(len(mkeys))
    f85 = [m51[k]["fresh85_auroc"] for k, _ in mkeys]
    s4  = [m51[k]["libero_4suite_auroc"] for k, _ in mkeys]
    crn = [m51[k]["crn_test_auroc"] for k, _ in mkeys]
    w = 0.25

    ax.bar(xm - w, f85, width=w, color=C_TEAL, edgecolor="black", lw=0.45, label="FRESH_85")
    ax.bar(xm,     s4,  width=w, color=C_PURPLE, edgecolor="black", lw=0.45, label="LIBERO-4Suite")
    ax.bar(xm + w, crn, width=w, color=C_BLUE, edgecolor="black", lw=0.45, label="CRN Test")

    # Highlight VF-Perceiver values cleanly with zero overlap
    ax.text(4 - w - 0.04, f85[4] + 0.015, f"{f85[4]:.2f}", ha="center", va="bottom", fontsize=4.9, fontweight="bold", color=C_TEAL)
    ax.text(4 + 0.02,     s4[4]  + 0.018, f"{s4[4]:.2f}",  ha="center", va="bottom", fontsize=4.9, fontweight="bold", color=C_PURPLE)
    ax.text(4 + w + 0.08, crn[4] + 0.015, f"{crn[4]:.2f}", ha="center", va="bottom", fontsize=4.9, fontweight="bold", color=C_BLUE)

    # Compact gate note
    g4_early = 100.0 * (g51["libero_4suite"]["g_l8"] + g51["libero_4suite"]["g_dino"])
    gc_early = 100.0 * (g51["crn_test"]["g_l8"] + g51["crn_test"]["g_dino"])
    ax.text(0.02, 0.565, f"Learned early+SSL gate:\n4-Suite {g4_early:.1f}% -> CRN {gc_early:.1f}%",
            ha="left", va="bottom", fontsize=5.05, color="black",
            bbox=dict(boxstyle="square,pad=0.14", fc="white", ec="#94A3B8", lw=0.5, alpha=0.92))

    ax.set_xticks(xm)
    ax.set_xticklabels([lbl for _, lbl in mkeys], fontsize=5.35)
    ax.set_yticks([0.55, 0.65, 0.75, 0.85, 0.95])
    ax.set_ylim(0.55, 1.07)
    ax.set_xlabel("Disjoint 10-room readout (0% VLM updates)")
    ax.set_ylabel("Zero-shot AUROC")
    ax.set_title("(a) Pretrained VF-Perceiver (PR51)", fontweight="bold", pad=26)
    ax.grid(axis="y", linestyle="--", alpha=0.25)
    ax.legend(loc="lower center", bbox_to_anchor=(0.48, 1.00), ncol=3,
              columnspacing=0.35, handletextpad=0.18, frameon=False, fontsize=5.2)

    # --- Panel (b): Deterministic 72/72 CRN Online Utility Ladder (PR50-A) ---
    ax = axes[1]
    arms = [
        "L3 J3$\\times$ + Typ. 9B",
        "Raw 9B (L4)",
        "Typed 7B (img)",
        "GDINO + Proprio",
        "Typed 9B (img)",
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

    bars = ax.barh(yp, utils, height=0.68, color=colors, edgecolor="black", linewidth=0.50)
    bars[5].set_hatch("///")
    ax.axvline(0.0, color="black", lw=0.85)
    ax.axvline(0.389, color="black", linestyle="--", lw=1.0)
    ax.text(0.370, 0.20, "Oracle\n(+0.39)", ha="right", va="bottom", fontsize=5.2, color="black")

    for i, u in enumerate(utils):
        lbl = f"+{u:.2f}" if u >= 0 else f"$-${abs(u):.2f}"
        if i >= 7:
            ax.text(u - 0.015, yp[i], lbl, ha="right", va="center", fontsize=5.4, fontweight="bold", color="white")
        elif i == 0:
            ax.text(u / 2.0, yp[i], lbl, ha="center", va="center", fontsize=5.4, fontweight="bold", color="white")
        elif u >= 0:
            ax.text(u + 0.013, yp[i], lbl, ha="left", va="center", fontsize=5.4, color="black")
        else:
            ax.text(u - 0.013, yp[i], lbl, ha="right", va="center", fontsize=5.4, color=C_VERM)

    bx = -0.56
    ax.plot([bx, bx], [0.0, 8.0], color="black", lw=0.75)
    ax.plot([bx, bx + 0.04], [0.0, 0.0], color="black", lw=0.75)
    ax.plot([bx, bx + 0.04], [8.0, 8.0], color="black", lw=0.75)
    ax.text(bx + 0.03, 4.3, "Online VF-RUA:\n86-90% oracle\n(+$0.82$ Sc24,\n$p_{\\mathrm{all}}=.0024$)",
            ha="left", va="center", fontsize=5.2, fontweight="bold", color=C_PURPLE,
            bbox=dict(boxstyle="square,pad=0.06", fc="white", ec="none", alpha=0.92))

    ax.set_yticks(yp)
    ax.set_yticklabels(arms, fontsize=5.6)
    ax.set_xlim(-0.62, 0.45)
    ax.set_xticks([-0.4, -0.2, 0.0, 0.2, 0.4])
    ax.set_xticklabels(["$-$0.4", "$-$0.2", "0.0", "0.2", "0.4"], fontsize=6.2)
    ax.set_xlabel("Online CRN decision utility $U$")
    ax.set_title("(b) Continual CRN utility (PR50-A)", fontweight="bold", pad=26)
    ax.grid(axis="x", linestyle="--", alpha=0.25)

    # --- Panel (c): VLA-Side Early-Layer L8 vs L32 Tradeoff (PR50-B) ---
    ax = axes[2]
    cats = ["Y/N\n(0%)", "Live SR\n(0%)", "REL ZS\n(100%)", "Live SR\n(100%)"]
    l32_vals = [63.0, 72.0, 72.6, 74.7]
    l8_vals  = [99.9, 66.7, 72.7, 60.0]
    xc = np.arange(len(cats))
    wc = 0.35

    ax.bar(xc - wc/2, l32_vals, width=wc, color=C_GRAY, edgecolor="black", lw=0.5, label="Frz-conn. L32")
    ax.bar(xc + wc/2, l8_vals,  width=wc, color=C_PURPLE, edgecolor="black", lw=0.5, label="Frz-conn. L8")

    for i, (v32, v8) in enumerate(zip(l32_vals, l8_vals)):
        ax.text(xc[i] - wc/2, v32 + 1.6, f"{v32:.0f}", ha="center", va="bottom", fontsize=5.4, color="black")
        ax.text(xc[i] + wc/2, v8 + 1.6, f"{v8:.0f}", ha="center", va="bottom",
                fontsize=5.5, fontweight="bold", color=C_PURPLE if i == 0 else "black")

    ax.annotate("0.00 upper LoRA\n(+36.9 pt format)", xy=(0.35, 99.5), xytext=(2.05, 103.0),
                ha="center", va="center",
                arrowprops=dict(arrowstyle="-|>", color=C_PURPLE, lw=0.75),
                fontsize=5.2, fontweight="bold", color=C_PURPLE)

    ax.set_xticks(xc)
    ax.set_xticklabels(cats, fontsize=5.8)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_ylim(0, 118)
    ax.set_xlabel("Frozen-connector L1 metric")
    ax.set_ylabel("Score (%)")
    ax.set_title("(c) VLA L8 vs. L32 (PR50-B)", fontweight="bold", pad=26)
    ax.grid(axis="y", linestyle="--", alpha=0.25)
    ax.legend(loc="lower center", bbox_to_anchor=(0.48, 1.00), ncol=2,
              columnspacing=0.35, handletextpad=0.18, frameon=False, fontsize=5.2)

    save_pdf(fig, "fig4_ablations_and_gates.pdf")


if __name__ == "__main__":
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
    print("ALL 4 VF-RUA HELVETICA 1:1 PRINT-WIDTH ICML FIGURES GENERATED.")
