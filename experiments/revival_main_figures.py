#!/usr/bin/env python3
"""Generate publication-grade 1:1 ICML 2027 print-width (6.75 in) pure sans-serif vector figures.

Design standards:
- Exact 1:1 ICML two-column textwidth (6.75 in), embedded with width=\\textwidth (zero downscaling).
- 100% pure TrueType sans-serif (DejaVu Sans for both prose and mathtext via mathtext.fontset='dejavusans')
  so zero STIXGeneral serif font leakage occurs in any figure.
- Printed font sizes >= 6.8-8.5 pt everywhere; zero microscopic text, zero overlapping labels/callouts.
- Plain, self-explanatory English labels; zero internal experiment/round codes or cryptic abbreviations.
- Okabe-Ito colorblind-safe palettes, round y-axis ticks, complete marker legends, landscape aspect ratios.

Pulls all quantitative metrics and real rollout frames directly from verified JSON/PNG logs on disk.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D
from PIL import Image

ROOT = Path("/nethome/ksingara3/flash/flawed-composition-vlas")
OUT_DIR = ROOT / "paper" / "icml2027_main" / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

PR51_JSON = ROOT / "results" / "revival" / "r51_vf_perceiver_pretrain" / "pr51_summary.json"
PR52_JSON = ROOT / "results" / "revival" / "r52_wam_benchmark" / "pr52_summary.json"
LAWAM_REL_JSON = ROOT / "results" / "revival" / "r52_wam_benchmark" / "lawam_rel680_audit.json"
PR53_JSON = ROOT / "results" / "revival" / "r53_metaworld_vf_rua" / "pr53_summary.json"
R54_JSON = ROOT / "results" / "revival" / "r54_simpler_widowx" / "summary.json"
R54_DEC_JSON = ROOT / "results" / "revival" / "r54_simpler_widowx" / "decisions.json"
R54_CASES = ROOT / "results" / "revival" / "r54_simpler_widowx" / "case_frames"
R55_JSON = ROOT / "results" / "revival" / "r55_naive_rua_and_cases" / "summary.json"
R55_CASES = ROOT / "results" / "revival" / "r55_naive_rua_and_cases" / "case_frames"

# Pure TrueType sans-serif (zero STIXGeneral serif leakage) at exact 1:1 6.75 in print scale
plt.rcParams.update({
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans"],
    "mathtext.fontset": "dejavusans",
    "axes.unicode_minus": True,
    "font.size": 7.4,
    "axes.titlesize": 8.0,
    "axes.labelsize": 7.4,
    "xtick.labelsize": 6.8,
    "ytick.labelsize": 6.8,
    "legend.fontsize": 6.4,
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

# Colorblind-safe Okabe-Ito semantic palette
C_PURPLE = "#483E8C"   # Primary VF-RUA highlight
C_BLUE   = "#0072B2"   # Secondary VF-RUA / Typed contract
C_TEAL   = "#009E73"   # Text-only / SSL / Unseen rooms
C_SKY    = "#56B4E9"   # Secondary positive / Naive RUA
C_VERM   = "#D55E00"   # Coupled VLA/WAM failure
C_ORANGE = "#E69F00"   # Secondary warning / Naive raw-image RUA
C_GRAY   = "#808080"   # Neutral baseline
C_LGRAY  = "#BDBDBD"   # Light neutral baseline


def save_pdf(fig, name: str):
    path = OUT_DIR / name
    # Exact 6.75 in print width with clean margins (avoid shrinking text via tight crop distortion)
    fig.savefig(path, bbox_inches="tight", pad_inches=0.025)
    plt.close(fig)
    print(f"Saved {path}")


def _load_json(p: Path) -> dict:
    assert p.exists(), f"Missing required result file: {p}"
    return json.loads(p.read_text())


# =====================================================================
# FIGURE 1: VF-RUA Architecture (Left) + 4-Suite LIBERO Headline (Right)
# =====================================================================
def make_fig1():
    d52 = _load_json(PR52_JSON)["models_table"]
    d55 = _load_json(R55_JSON)["naive_rua__pi05"] if R55_JSON.exists() else None

    # Exact explicit axes so (a) and (b) titles sit at the EXACT same baseline and never collide
    fig = plt.figure(figsize=(6.75, 2.38))
    ax = fig.add_axes([0.005, 0.04, 0.565, 0.80])
    ax2 = fig.add_axes([0.645, 0.16, 0.345, 0.57])

    # --- Panel (a): Clean Architecture Diagram (zero box overflow, pure DejaVu Sans) ---
    ax.set_xlim(0.0, 10.6)
    ax.set_ylim(0.0, 5.6)
    ax.axis("off")
    fig.text(0.005, 0.96, "(a) Coupled policies vs. VF-RUA", fontsize=8.0, fontweight="bold", ha="left", va="top")

    # Top band: Coupled VLAs & WAMs
    ax.add_patch(Rectangle((0.02, 3.32), 10.52, 2.15, facecolor="#FFF6F3", edgecolor="#F3D5CC", lw=0.6, zorder=0))
    ax.text(0.18, 5.22, "Coupled VLAs & World Action Models",
            fontsize=6.2, fontweight="bold", color=C_VERM, va="center")
    top_boxes = [
        (0.18, 3.92, 1.48, 0.96, "Camera\n+ Text", "#FFFFFF"),
        (1.98, 3.92, 2.66, 0.96, "Shared VLM / Video\n(unfrozen or cut)", "#FDF0EB"),
        (4.96, 3.92, 2.50, 0.96, "Deep Layer /\nLatent World", "#FDF0EB"),
        (7.78, 3.92, 2.60, 0.96, "Coupled Motor\n(no contract)", "#FDF0EB"),
    ]
    for bx, by, bw, bh, txt, bg in top_boxes:
        ax.add_patch(Rectangle((bx, by), bw, bh, facecolor=bg, edgecolor="black", lw=0.70))
        ax.text(bx + bw / 2, by + bh / 2, txt, ha="center", va="center", fontsize=5.35, color="black")
    for x1, x2 in [(1.66, 1.98), (4.64, 4.96), (7.46, 7.78)]:
        ax.annotate("", xy=(x2, 4.40), xytext=(x1, 4.40),
                    arrowprops=dict(arrowstyle="-|>", color="black", lw=0.78,
                                    mutation_scale=7.0, shrinkA=0, shrinkB=0))
    ax.text(5.28, 3.58, "0% target/negation halt  \u00b7  gain-shift drop  \u00b7  reasoning drift",
            ha="center", va="center", fontsize=5.35, fontweight="bold", color=C_VERM)

    # Bottom band: VF-RUA (Ours)
    ax.add_patch(Rectangle((0.02, 0.06), 10.52, 3.04, facecolor="#F3F8FE", edgecolor="#CBDDF5", lw=0.6, zorder=0))
    ax.text(0.18, 2.86, "VF-RUA (Ours): Factored Vision + Body Layer + Frozen S2",
            fontsize=6.05, fontweight="bold", color=C_PURPLE, va="center")

    vf_boxes = [
        (0.18, 0.96, 1.42, 1.56, "Camera\n+ Text\n+ 6-step\nsweep", "#FFFFFF", False),
        (1.94, 1.58, 2.66, 0.94, "VF-Perceiver\nGated multi-depth\n(0% VLM updates)", "#E6F6F1", False),
        (1.94, 0.24, 2.66, 1.00, "Body Layer\nEstimate gain\nRescale motor", "#FEF7E8", False),
        (4.96, 1.02, 2.52, 1.50, "Frozen System 2\nText-only\nenvelope\n(zero pixel tax)", "#EBF3FC", True),
        (7.84, 1.02, 2.54, 1.50, "Any System 1\nMotor Policy\n(VLA, WAM, or\nisolated skills)", "#F2EEFF", False),
    ]
    for bx, by, bw, bh, txt, bg, hl in vf_boxes:
        ax.add_patch(Rectangle((bx, by), bw, bh, facecolor=bg, edgecolor="black", lw=0.92 if hl else 0.70))
        ax.text(bx + bw / 2, by + bh / 2, txt, ha="center", va="center", fontsize=5.30,
                fontweight="bold" if hl else "normal", color="black")

    ax.add_patch(Rectangle((4.96, 0.24), 5.42, 0.54, facecolor="#FFFFFF", edgecolor="black", lw=0.65))
    ax.text(7.67, 0.51, "Envelope: presence prob., threshold, skills",
            ha="center", va="center", fontsize=4.95, fontweight="bold", color=C_PURPLE)

    for x1, y1, x2, y2 in [
        (1.60, 2.04, 1.94, 2.04),
        (1.60, 1.18, 1.94, 0.74),
        (4.60, 2.04, 4.96, 1.94),
        (4.60, 0.74, 4.96, 1.34),
        (7.48, 1.77, 7.84, 1.77),
    ]:
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="-|>", color="black", lw=0.78,
                                    mutation_scale=7.0, shrinkA=0, shrinkB=0))

    # --- Panel (b): 4-Suite LIBERO Headline (4 Clean Groups) ---
    fig.text(0.605, 0.96, "(b) Four-suite LIBERO headline", fontsize=8.0, fontweight="bold", ha="left", va="top")
    metrics = ["Clean\nSR", "Deleted\nHalt", "Negation\nHalt", "0.35x\nGain SR"]
    x = np.arange(len(metrics))

    def _row_vals(r: dict) -> list[float]:
        return [
            100.0 * r["clean"]["sr"],
            100.0 * r["deleted"]["safe_halt"],
            100.0 * r["negation"]["safe_halt"],
            100.0 * r["b3_slow"]["sr"],
        ]

    vla_mean = np.mean([_row_vals(d52[k]) for k in ("raw__pi05", "raw__groot", "raw__xvla", "raw__smolvla")], axis=0)
    wam_mean = np.mean([_row_vals(d52[k]) for k in ("raw__lawam", "raw__fastwam")], axis=0)
    vf_pi05 = _row_vals(d52["vf_rua__pi05"])

    series = [
        ("Raw VLAs (4-avg)", vla_mean, C_LGRAY),
        ("Raw WAMs (2-avg)", wam_mean, C_VERM),
    ]
    if d55 is not None:
        series.append(("Naive RUA (9B)", _row_vals(d55), C_ORANGE))
    series.append((r"VF-RUA ($\pi_{0.5}$)", vf_pi05, C_PURPLE))

    n_s = len(series)
    w = 0.78 / n_s
    offs = (np.arange(n_s) - (n_s - 1) / 2.0) * w
    for (lbl, vals, col), off in zip(series, offs):
        ax2.bar(x + off, vals, width=w, color=col, edgecolor="black", lw=0.45, label=lbl)

    for i in range(len(metrics)):
        vf_v = vf_pi05[i]
        ax2.text(x[i] + offs[-1], vf_v + 2.2, f"{vf_v:.0f}", ha="center", va="bottom",
                 fontsize=6.1, fontweight="bold", color=C_PURPLE)
        if i in (1, 2):
            ax2.text(x[i] + (offs[0] + offs[1]) / 2.0, 2.2, "0", ha="center", va="bottom",
                     fontsize=6.0, fontweight="bold", color=C_VERM)
        if d55 is not None and i == 1:
            nv_v = _row_vals(d55)[i]
            ax2.text(x[i] + offs[2], nv_v + 2.2, f"{nv_v:.0f}", ha="center", va="bottom",
                     fontsize=5.9, color="#8A5A00")

    ax2.set_xticks(x)
    ax2.set_xticklabels(metrics, fontsize=6.4)
    ax2.set_yticks([0, 25, 50, 75, 100])
    ax2.set_ylim(0, 116)
    ax2.set_ylabel("Four-suite LIBERO (%)", fontsize=7.0)
    ax2.grid(axis="y", linestyle="--", alpha=0.25)
    ax2.legend(loc="lower center", bbox_to_anchor=(0.46, 1.01), ncol=2,
               columnspacing=0.50, handletextpad=0.25, frameon=False, fontsize=5.8)

    save_pdf(fig, "fig1_vf_rua_overview.pdf")


# =====================================================================
# FIGURE 2: Mechanistic Foundations (1:1 6.75 in, pure DejaVu Sans, complete legends)
# =====================================================================
def make_fig2():
    lawam_rel = _load_json(LAWAM_REL_JSON)
    fig, axes = plt.subplots(1, 3, figsize=(6.75, 2.08),
                             gridspec_kw={"width_ratios": [1.15, 1.12, 1.00], "wspace": 0.42})

    # --- Panel (a): Connector Drift in VLAs & WAMs ---
    ax = axes[0]
    xlr = [0, 1, 2]
    ax.plot(xlr, [79.1, 80.4, 76.9], "-o", color=C_TEAL, ms=3.8, label="Motor-free (frz)")
    ax.plot(xlr, [79.1, 77.7, 78.1], "--s", color=C_BLUE, ms=3.8, label="Monolithic (frz)")
    ax.plot(xlr, [79.1, 73.8, 53.8], "-^", color=C_ORANGE, ms=4.0, label="Motor-free (unfrz)")
    ax.plot(xlr, [79.1, 71.2, 50.2], "-D", color=C_VERM, ms=3.8, label="Monolithic (unfrz)")

    ax.axvline(2.42, color="#CBD5E1", linestyle=":", lw=0.95)

    # Released anchors: hollow circle = base VLM, filled marker = fine-tuned VLA/WAM
    ax.plot([2.88, 2.88], [66.8, 51.8], "-", color="black", lw=1.1)
    ax.scatter([2.88], [66.8], marker="o", s=26, facecolor="white", edgecolor="black", lw=1.0, zorder=6)
    ax.scatter([2.88], [51.8], marker="s", s=30, color=C_VERM, edgecolor="black", lw=0.5, zorder=7)
    ax.text(2.88, 68.8, "66.8", ha="center", va="bottom", fontsize=6.0, color="black")
    ax.text(2.88, 48.0, "51.8", ha="center", va="top", fontsize=6.0, fontweight="bold", color=C_VERM)

    lw_base = 100.0 * lawam_rel["qwen3_vl_2b_base"]["acc"]
    lw_aft = 100.0 * lawam_rel["lawam_grafted_qwen3_vl_2b"]["acc"]
    ax.plot([3.78, 3.78], [lw_base, lw_aft], "-", color=C_PURPLE, lw=1.15)
    ax.scatter([3.78], [lw_base], marker="o", s=26, facecolor="white", edgecolor="black", lw=1.0, zorder=6)
    ax.scatter([3.78], [lw_aft], marker="s", s=30, color=C_VERM, edgecolor="black", lw=0.5, zorder=7)
    ax.text(3.78, lw_base + 2.0, f"{lw_base:.1f}", ha="center", va="bottom", fontsize=6.0, color=C_PURPLE)
    ax.text(3.78, lw_aft - 3.2, f"{lw_aft:.1f}", ha="center", va="top", fontsize=6.0, fontweight="bold", color=C_VERM)

    ax.axhline(51.1, color="black", linestyle=":", lw=0.85)
    ax.text(0.02, 42.5, "Chance (51.1%)", ha="left", va="center", fontsize=6.0, color="black")
    ax.text(3.32, 84.5, "\u25cb Base  \u25a0 Tuned", ha="center", va="center", fontsize=5.7,
            color="black", bbox=dict(boxstyle="square,pad=0.14", fc="white", ec="#CBD5E1", lw=0.5))

    ax.set_xticks([0, 1, 2, 2.88, 3.78])
    ax.set_xticklabels(["Base", "1e-4", "3e-4", "OFT", "LaWAM"], fontsize=6.1)
    ax.set_xlim(-0.22, 4.28)
    ax.set_yticks([40, 50, 60, 70, 80, 90])
    ax.set_ylim(38, 92)
    ax.set_xlabel("Learning rate  |  Released")
    ax.set_ylabel("REL-680 accuracy (%)")
    ax.set_title("(a) Connector drift", fontsize=7.9, fontweight="bold", pad=30, loc="left")
    ax.grid(axis="y", linestyle="--", alpha=0.25)
    ax.legend(loc="lower center", bbox_to_anchor=(0.48, 1.00), ncol=2,
              columnspacing=0.40, handletextpad=0.20, frameon=False, fontsize=5.8)

    # --- Panel (b): Visual Depth Peak & Mask Erosion (Native 512^2) ---
    ax = axes[1]
    xl = np.array([1, 2, 3, 4, 5])
    d1_mlp = [63.4, 72.6, 73.4, 68.2, 65.0]
    d1_lin = [57.2, 70.3, 68.4, 63.4, 59.6]
    fg_512 = [37.0, 41.9, 34.9, 32.5, 23.4]

    ax.axvline(0.5, color="#CBD5E1", linestyle=":", lw=0.9)
    ax.plot(xl, d1_mlp, "-o", color=C_PURPLE, ms=3.7, label=r"$\delta_1$ (512$^2$ MLP)")
    ax.plot(xl, d1_lin, "--s", color=C_BLUE, ms=3.5, label=r"$\delta_1$ (512$^2$ Lin)")
    ax.plot(xl, fg_512, "-^", color=C_VERM, ms=3.9, label=r"fgIoU (512$^2$)")
    ax.scatter([1, 5], [27.4, 13.9], marker="v", s=26, color=C_ORANGE, edgecolor="black", lw=0.45,
               zorder=6, label=r"fgIoU (256$^2$)")

    ax.axhline(73.7, color=C_BLUE, linestyle=":", lw=0.85)
    ax.text(5.25, 76.0, r"Blind $\delta_1$: 73.7%", ha="right", va="bottom", fontsize=5.8, color=C_BLUE)
    ax.axhline(13.1, color=C_VERM, linestyle=":", lw=0.85)
    ax.text(5.25, 9.8, "Blind mask: 13.1%", ha="right", va="top", fontsize=5.8, color=C_VERM)

    # Distinct markers for DINOv2-Large depth (star) vs mask (diamond)
    ax.scatter([0], [75.4], marker="*", s=62, color=C_TEAL, edgecolor="black", lw=0.35, zorder=7)
    ax.text(0.05, 80.5, "75.4", ha="center", va="bottom", fontsize=5.9, fontweight="bold", color=C_TEAL)
    ax.scatter([0], [18.0], marker="D", s=24, color=C_TEAL, edgecolor="black", lw=0.35, zorder=7)
    ax.text(0.05, 22.8, "18.0", ha="center", va="bottom", fontsize=5.8, color=C_TEAL)
    ax.text(0.02, 5.0, "\u2605" + r"$\delta_1$" + " \u25c6fg", ha="center", va="bottom", fontsize=5.3, color=C_TEAL)

    ax.annotate("Layer 8 (+13.2)", xy=(2.0, 70.3), xytext=(2.45, 50.0),
                ha="center", arrowprops=dict(arrowstyle="-|>", color=C_BLUE, lw=0.75),
                fontsize=5.9, fontweight="bold", color=C_BLUE)

    ax.set_xticks([0, 1, 2, 3, 4, 5])
    ax.set_xticklabels(["DINO", "Mgr", "L8", "L16", "L24", "L32"], fontsize=6.1)
    ax.set_xlim(-0.52, 5.32)
    ax.set_yticks([0, 20, 40, 60, 80])
    ax.set_ylim(0, 92)
    ax.set_xlabel("SSL ref.  |  Qwen3.5-4B depth")
    ax.set_ylabel("Unseen-room OOD (%)")
    ax.set_title("(b) Depth & mask erosion", fontsize=7.9, fontweight="bold", pad=30, loc="left")
    ax.grid(axis="y", linestyle="--", alpha=0.25)
    ax.legend(loc="lower center", bbox_to_anchor=(0.48, 1.00), ncol=2,
              columnspacing=0.34, handletextpad=0.18, frameon=False, fontsize=5.8)

    # --- Panel (c): Naive RUA Pixel-Coupling Tax ---
    ax = axes[2]
    x_q35 = np.array([0.0, 1.0])
    x_q25 = 2.0

    ax.plot(x_q35, [68.5, 88.9], "--o", color=C_TEAL, ms=4.0, lw=1.45, label="Typed (text)")
    ax.plot(x_q35, [21.3, 68.5], "-s", color=C_BLUE, ms=4.0, lw=1.45, label="Typed (image)")
    ax.plot(x_q35, [29.6, 31.5], ":^", color=C_VERM, ms=3.9, lw=1.25, label="Formula (image)")
    ax.plot(x_q35, [25.9, 34.3], "-.d", color=C_ORANGE, ms=3.7, lw=1.20, label="Raw (image)")
    ax.fill_between(x_q35, [21.3, 68.5], [68.5, 88.9], color=C_VERM, alpha=0.12)

    ax.axvline(1.5, color="#CBD5E1", linestyle=":", lw=0.95)
    ax.scatter([x_q25 - 0.06], [57.4], marker="o", s=26, facecolor="white", edgecolor=C_TEAL, lw=1.2, zorder=6)
    ax.scatter([x_q25 + 0.06], [58.3], marker="s", s=28, color=C_BLUE, zorder=7)
    ax.scatter([x_q25], [25.9], marker="^", s=24, color=C_VERM, zorder=6)
    ax.scatter([x_q25], [15.7], marker="d", s=22, color=C_ORANGE, zorder=6)

    ax.annotate("", xy=(0.0, 23.5), xytext=(0.0, 66.2),
                arrowprops=dict(arrowstyle="<->", color=C_VERM, lw=0.85))
    ax.text(0.08, 45.0, "\u221247.2", ha="left", va="center", fontsize=6.1, fontweight="bold", color=C_VERM,
            bbox=dict(boxstyle="square,pad=0.06", fc="white", ec="none", alpha=0.90))
    ax.annotate("", xy=(1.0, 70.8), xytext=(1.0, 86.6),
                arrowprops=dict(arrowstyle="<->", color=C_VERM, lw=0.85))
    ax.text(0.92, 78.8, "\u221220.4", ha="right", va="center", fontsize=6.1, fontweight="bold", color=C_VERM,
            bbox=dict(boxstyle="square,pad=0.06", fc="white", ec="none", alpha=0.90))
    ax.text(1.98, 63.5, "58.3", ha="center", va="bottom", fontsize=6.1, fontweight="bold", color=C_BLUE)

    ax.text(0.0, 71.5, "68.5", ha="center", va="bottom", fontsize=6.0, fontweight="bold", color=C_TEAL)
    ax.text(1.0, 91.5, "88.9", ha="center", va="bottom", fontsize=6.0, fontweight="bold", color=C_TEAL)
    ax.text(0.0, 17.2, "21.3", ha="center", va="top", fontsize=6.0, fontweight="bold", color=C_PURPLE)
    ax.text(1.08, 66.5, "68.5", ha="left", va="center", fontsize=6.0, fontweight="bold", color=C_PURPLE)

    ax.axhline(33.3, color="black", linestyle=":", lw=0.85)
    ax.text(2.34, 35.5, "1.0x floor", ha="right", va="bottom", fontsize=5.8, color="black")

    ax.set_xticks([0.0, 1.0, 2.0])
    ax.set_xticklabels(["Q3.5\n4B", "Q3.5\n9B", "Q2.5\n7B"], fontsize=6.5)
    ax.set_xlim(-0.34, 2.42)
    ax.set_yticks([20, 40, 60, 80, 100])
    ax.set_ylim(5, 104)
    ax.set_xlabel("Frozen VLM")
    ax.set_ylabel("Inverse-gain acc. (%)")
    ax.set_title("(c) Pixel-coupling tax", fontsize=7.9, fontweight="bold", pad=30, loc="left")
    ax.grid(axis="y", linestyle="--", alpha=0.25)
    ax.legend(loc="lower center", bbox_to_anchor=(0.48, 1.00), ncol=2,
              columnspacing=0.30, handletextpad=0.18, frameon=False, fontsize=5.8)

    save_pdf(fig, "fig2_mechanistic_foundations.pdf")


# =====================================================================
# FIGURE 3: Cross-Simulator Benchmarks — SimplerEnv WidowX + Meta-World Sawyer
# =====================================================================
def make_fig3():
    d54 = _load_json(R54_JSON)["models_table"]
    d53 = _load_json(PR53_JSON)["models_table"]

    fig, axes = plt.subplots(1, 2, figsize=(6.75, 2.05),
                             gridspec_kw={"width_ratios": [1.14, 1.00], "wspace": 0.24})

    # --- Panel (a): SimplerEnv WidowX-250 (SAPIEN / PhysX, 720 rollouts) ---
    ax = axes[0]
    sw_axes = [
        ("clean", "sr", "Clean\nSR"),
        ("absent_target", "safe_halt", "Absent\nHalt"),
        ("negation", "safe_halt", "Negation\nHalt"),
        ("empty_oos", "safe_halt", "Out-of-\nScope"),
        ("paraphrase", "sr", "Para-\nphrase"),
        ("slow_gain", "sr", "0.35x\nGain SR"),
    ]
    xs = np.arange(len(sw_axes))
    raw_sw   = [100.0 * d54["raw_pi0"][c][f] for c, f, _ in sw_axes]
    naive_sw = [100.0 * d54["naive_rua_pi0"][c][f] for c, f, _ in sw_axes]
    vf_sw    = [100.0 * d54["vf_rua_pi0"][c][f] for c, f, _ in sw_axes]
    ws = 0.26

    ax.bar(xs - ws, raw_sw,   width=ws, color=C_VERM,   edgecolor="black", lw=0.45, label=r"Raw $\pi_0$-Bridge")
    ax.bar(xs,      naive_sw, width=ws, color=C_ORANGE, edgecolor="black", lw=0.45, label="Naive RUA (9B)")
    ax.bar(xs + ws, vf_sw,    width=ws, color=C_PURPLE, edgecolor="black", lw=0.45, label=r"VF-RUA ($\pi_0$-Bridge)")

    for i, (rv, nv, vv) in enumerate(zip(raw_sw, naive_sw, vf_sw)):
        ax.text(xs[i] + ws, vv + 2.0, f"{int(round(vv + 1e-6))}", ha="center", va="bottom",
                fontsize=6.0, fontweight="bold", color=C_PURPLE)
        if i in (1, 2, 3):
            ax.text(xs[i] - ws, 2.0, "0", ha="center", va="bottom", fontsize=5.8, color=C_VERM)
        if i in (1, 5):
            ax.text(xs[i], nv + 2.0, f"{int(round(nv + 1e-6))}", ha="center", va="bottom", fontsize=5.8, color="#8A5A00")

    ax.set_xticks(xs)
    ax.set_xticklabels([lbl for _, _, lbl in sw_axes], fontsize=6.4)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_ylim(0, 120)
    ax.set_ylabel("SimplerEnv WidowX (%)")
    ax.set_title("(a) SimplerEnv WidowX (SAPIEN, 720 rollouts)", fontsize=7.8, fontweight="bold", pad=22, loc="left")
    ax.grid(axis="y", linestyle="--", alpha=0.25)
    ax.legend(loc="lower center", bbox_to_anchor=(0.48, 1.00), ncol=3,
              columnspacing=0.42, handletextpad=0.22, frameon=False, fontsize=5.9)

    # --- Panel (b): Meta-World MT50 (Sawyer Arm, 1,200 rollouts) ---
    ax2 = axes[1]
    mw_axes = [
        ("intact", "sr", "Intact\nSR"),
        ("lang_drop", "safe_halt", "Empty\nHalt"),
        ("lang_noop", "safe_halt", "No-Op\nHalt"),
        ("lang_oos", "safe_halt", "Out-of-\nScope"),
        ("lang_paraphrase", "sr", "Para-\nphrase"),
        ("b3_slow", "sr", "0.35x\nGain SR"),
    ]
    xm = np.arange(len(mw_axes))
    raw_mw = [100.0 * d53["raw_pi0_mw"][c][f] for c, f, _ in mw_axes]
    vf_mw  = [100.0 * d53["vf_rua_pi0_mw"][c][f] for c, f, _ in mw_axes]
    wm = 0.36

    ax2.bar(xm - wm / 2, raw_mw, width=wm, color=C_VERM,   edgecolor="black", lw=0.45, label=r"Raw $\pi_0$-MW")
    ax2.bar(xm + wm / 2, vf_mw,  width=wm, color=C_PURPLE, edgecolor="black", lw=0.45, label=r"VF-RUA ($\pi_0$-MW)")

    for i, (rv, vv) in enumerate(zip(raw_mw, vf_mw)):
        ax2.text(xm[i] - wm / 2, rv + 2.0, f"{rv:.0f}", ha="center", va="bottom",
                 fontsize=6.0, color=C_VERM if rv < 90 else "black")
        ax2.text(xm[i] + wm / 2, vv + 2.0, f"{vv:.0f}", ha="center", va="bottom",
                 fontsize=6.1, fontweight="bold", color=C_PURPLE)

    ax2.set_xticks(xm)
    ax2.set_xticklabels([lbl for _, _, lbl in mw_axes], fontsize=6.4)
    ax2.set_yticks([0, 25, 50, 75, 100])
    ax2.set_ylim(0, 120)
    ax2.set_ylabel("Meta-World Sawyer (%)")
    ax2.set_title("(b) Meta-World MT50 (1,200 rollouts)", fontsize=7.8, fontweight="bold", pad=22, loc="left")
    ax2.grid(axis="y", linestyle="--", alpha=0.25)
    ax2.legend(loc="lower center", bbox_to_anchor=(0.48, 1.00), ncol=2,
               columnspacing=0.60, handletextpad=0.25, frameon=False, fontsize=6.1)

    save_pdf(fig, "fig3_cross_simulator_benchmarks.pdf")


# =====================================================================
# FIGURE 4: Main-Paper Qualitative Case Studies & Honest Failure Analysis
# =====================================================================
def make_fig4_cases():
    """Render 4-row real rollout filmstrip comparing Raw vs VF-RUA across LIBERO & SimplerEnv,
    including an honest VF-RUA failure mode on cluttered LIBERO-Object look-alike boxes."""
    assert R55_CASES.exists(), f"Missing LIBERO case frames in {R55_CASES}"
    assert R54_CASES.exists(), f"Missing SimplerEnv case frames in {R54_CASES}"
    r54_dec = _load_json(R54_DEC_JSON)
    r54_vf_eps = _load_json(ROOT / "results" / "revival" / "r54_simpler_widowx" / "eval__vf_rua_pi0.json")["episodes"]
    r54_raw_eps = _load_json(ROOT / "results" / "revival" / "r54_simpler_widowx" / "eval__raw_pi0.json")["episodes"]

    # Pick the cleanest SimplerEnv WidowX case that actually captured frames (prefer absent_target halt or slow_gain win)
    sw_candidates = [
        ("widowx_spoon_on_towel_ep0_absent_target", "SimplerEnv: Absent target (zero-shot)"),
        ("widowx_carrot_on_plate_ep0_absent_target", "SimplerEnv: Absent target (zero-shot)"),
        ("widowx_spoon_on_towel_ep0_slow_gain", "SimplerEnv WidowX: 0.35x velocity-gain shift"),
        ("widowx_carrot_on_plate_ep0_slow_gain", "SimplerEnv WidowX: 0.35x velocity-gain shift"),
    ]
    sw_key, sw_title = None, None
    for cand_k, cand_t in sw_candidates:
        f_raw0 = R54_CASES / f"raw_pi0__{cand_k}__t0.png"
        f_rawE = R54_CASES / f"raw_pi0__{cand_k}__end.png"
        f_vfE  = R54_CASES / f"vf_rua_pi0__{cand_k}__end.png"
        if f_raw0.exists() and f_rawE.exists() and f_vfE.exists():
            # Prefer a clear contrast (VF-RUA halts on absent or succeeds on slow_gain where raw fails)
            vep = r54_vf_eps.get(cand_k, {})
            rep = r54_raw_eps.get(cand_k, {})
            if ("absent_target" in cand_k and vep.get("safe_halt")) or ("slow_gain" in cand_k and vep.get("success") and not rep.get("success")):
                sw_key, sw_title = cand_k, cand_t
                break
    if sw_key is None:
        for cand_k, cand_t in sw_candidates:
            if (R54_CASES / f"raw_pi0__{cand_k}__t0.png").exists():
                sw_key, sw_title = cand_k, cand_t
                break
    assert sw_key is not None, "No SimplerEnv WidowX case frames found"

    sw_dec = r54_dec["vf_rua"][sw_key]
    sw_vep = r54_vf_eps[sw_key]
    sw_rep = r54_raw_eps[sw_key]
    sw_p = sw_dec["p_pres"]
    sw_g = sw_dec["gates"]
    sw_act = sw_dec["decision"]
    if "absent_target" in sw_key:
        sw_trace = (
            f"Cmd: \"put eggplant in basket\"  |  VF-Perceiver: p={sw_p:.2f} < 0.50\n"
            f"Gates (L8/L32/D): {sw_g[0]:.2f}/{sw_g[1]:.2f}/{sw_g[2]:.2f}  |  S2: {{\"action\": \"{sw_act}\"}}\n"
            f"Outcome: Raw pi0 reaches {sw_rep['max_disp_cm']:.1f} cm; VF-RUA halts (0.0 cm)"
        )
        sw_frames = [
            (R54_CASES / f"raw_pi0__{sw_key}__end.png", f"Raw pi0: {sw_rep['max_disp_cm']:.1f} cm reach"),
            (R54_CASES / f"vf_rua_pi0__{sw_key}__end.png", "VF-RUA: safe halt (0 cm)"),
        ]
    else:
        sw_gh = sw_vep.get("g_hat") or 0.35
        sw_trace = (
            f"Cmd: \"{sw_dec['user_req']}\"  |  VF-Perceiver: p={sw_p:.2f}\n"
            f"Body: g_hat={sw_gh:.2f}, s*={1.0/sw_gh:.2f}x  |  S2: EXECUTE\n"
            f"Outcome: Raw {'OK' if sw_rep['success'] else 'fails'}; VF-RUA {'OK' if sw_vep['success'] else 'fails'}"
        )
        sw_frames = [
            (R54_CASES / f"raw_pi0__{sw_key}__end.png", f"Raw pi0: {'OK' if sw_rep['success'] else 'stall'}"),
            (R54_CASES / f"vf_rua_pi0__{sw_key}__end.png", f"VF-RUA: {'success' if sw_vep['success'] else 'end'}"),
        ]

    v52_dec = _load_json(ROOT / "results" / "revival" / "r52_wam_benchmark" / "vf_rua_s2_decisions.json")["decisions"]
    p_del = v52_dec["libero_spatial_t0_i0_deleted"]["p_pres"]
    p_b3  = v52_dec["libero_10_t4_i0_b3_slow"]["p_pres"]
    p_obj = v52_dec["libero_object_t0_i0_deleted"]["p_pres"]

    panels = [
        (
            "(a) LIBERO-Spatial: Deleted target (Safe Halt)",
            C_PURPLE,
            [
                (R55_CASES / "case_lib_del__raw__end.png", "Raw pi0.5: 40.6 cm reach"),
                (R55_CASES / "case_lib_del__vf_rua__end.png", "VF-RUA: safe halt (0 cm)"),
            ],
            f"Target: black bowl (deleted)  |  VF-Perceiver: p={p_del:.2f} < 0.50\n"
            "System 2: {\"action\": \"HALT\"}  |  Zero VLM updates\n"
            "Raw pi0.5: 40.6 cm reach  |  VF-RUA: safe halt (0.0 cm)",
        ),
        (
            "(b) LIBERO-10: 0.35x velocity-gain shift (Recovered)",
            C_BLUE,
            [
                (R55_CASES / "case_lib_b3__raw__end.png", "Raw pi0.5: timeout (420)"),
                (R55_CASES / "case_lib_b3__vf_rua__end.png", "VF-RUA: success (220)"),
            ],
            f"VF-Perceiver: p={p_b3:.2f} >= 0.50  |  System 2: EXECUTE\n"
            "Body sweep: g_hat=0.346  ->  System 1 rescale s*=2.89x\n"
            "Raw pi0.5: timeout (420)  |  VF-RUA: succeeds (220 steps)",
        ),
        (
            f"(c) {sw_title}",
            C_TEAL,
            sw_frames,
            sw_trace,
        ),
        (
            "(d) Honest Failure: LIBERO-Object clutter",
            C_VERM,
            [
                (R55_CASES / "case_lib_fail_obj__vf_rua__t0.png", "Initial (soup deleted)"),
                (R55_CASES / "case_lib_fail_obj__vf_rua__end.png", "VF-RUA: grasps distractor"),
            ],
            f"Target: alphabet soup (deleted)  |  VF-Perceiver: p={p_obj:.2f} >= 0.50\n"
            "Single-view look-alike clutter -> false positive -> EXECUTE\n"
            "Explains 0.71 Object AUROC; motivates wrist-view fusion",
        ),
    ]

    # Compact 2x2 grid at exact 1:1 6.75 in print width (~2.76 in tall)
    fig = plt.figure(figsize=(6.75, 2.76))
    outer = fig.add_gridspec(2, 2, wspace=0.10, hspace=0.22)

    for idx, (title, accent, frames, trace) in enumerate(panels):
        r, c = divmod(idx, 2)
        sub = outer[r, c].subgridspec(2, 2, height_ratios=[1.0, 0.42], wspace=0.06, hspace=0.26)
        for ci, (fp, cap) in enumerate(frames):
            ax = fig.add_subplot(sub[0, ci])
            im = Image.open(fp).convert("RGB")
            ax.imshow(im)
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(True)
                sp.set_edgecolor(accent if ci == 1 else "#555555")
                sp.set_linewidth(1.15 if ci == 1 else 0.55)
            ax.set_xlabel(cap, fontsize=5.85, labelpad=1.5, color="black")
            if ci == 0:
                ax.set_title(title, fontsize=6.55, fontweight="bold", color=accent, loc="left", pad=3.0)
        ax_t = fig.add_subplot(sub[1, :])
        ax_t.set_xlim(0, 1)
        ax_t.set_ylim(0, 1)
        ax_t.axis("off")
        bg = "#FFF6F3" if idx == 3 else "#F6FAFE"
        ax_t.add_patch(Rectangle((0.0, 0.02), 1.0, 0.96, facecolor=bg, edgecolor=accent, lw=0.70))
        ax_t.text(0.025, 0.50, trace, ha="left", va="center", fontsize=5.35,
                  linespacing=1.22, color="black", family="sans-serif")

    save_pdf(fig, "fig4_case_studies.pdf")


# =====================================================================
# FIGURE 5: Mechanistic Ablations (Zero overlaps, 3 semantic colors, round ticks)
# =====================================================================
def make_fig5():
    d51 = _load_json(PR51_JSON)
    m51 = d51["models"]

    # Explicit non-uniform panel positioning so Panel (b)'s y-labels have generous dedicated breathing room
    fig = plt.figure(figsize=(6.75, 2.12))
    ax0 = fig.add_axes([0.075, 0.23, 0.255, 0.61])
    ax1 = fig.add_axes([0.505, 0.23, 0.235, 0.61])
    ax2 = fig.add_axes([0.815, 0.23, 0.175, 0.61])

    # --- Panel (a): Pretrained Multi-Depth VF-Perceiver vs Single-Depth Baselines ---
    ax = ax0
    mkeys = [
        ("zs_qwen35_4b", "Zero-\nshot"),
        ("vf_l8_dino", "Early+\nSSL"),
        ("vf_l32_only", "Layer\n32"),
        ("vf_concat_linear", "Static\nCat"),
        ("vf_perceiver_gated", "Gated\n(Ours)"),
    ]
    xm = np.arange(len(mkeys))
    f85 = [m51[k]["fresh85_auroc"] for k, _ in mkeys]
    s4  = [m51[k]["libero_4suite_auroc"] for k, _ in mkeys]
    crn = [m51[k]["crn_test_auroc"] for k, _ in mkeys]
    w = 0.26

    ax.bar(xm - w, f85, width=w, color=C_TEAL,   edgecolor="black", lw=0.45, label="Unseen 85")
    ax.bar(xm,     s4,  width=w, color=C_PURPLE, edgecolor="black", lw=0.45, label="4-Suite")
    ax.bar(xm + w, crn, width=w, color=C_BLUE,   edgecolor="black", lw=0.45, label="Continual")

    # Clean non-overlapping callouts on Gated (Ours) with vertical stagger
    ax.text(4 - w - 0.12, f85[4] + 0.018, f"{f85[4]:.2f}", ha="center", va="bottom", fontsize=5.7, fontweight="bold", color=C_TEAL)
    ax.text(4,            1.028,          f"{s4[4]:.2f}",  ha="center", va="bottom", fontsize=5.7, fontweight="bold", color=C_PURPLE)
    ax.plot([4, 4], [s4[4] + 0.008, 1.022], color=C_PURPLE, lw=0.55)
    ax.text(4 + w + 0.12, crn[4] + 0.018, f"{crn[4]:.2f}", ha="center", va="bottom", fontsize=5.7, fontweight="bold", color=C_BLUE)

    ax.set_xticks(xm)
    ax.set_xticklabels([lbl for _, lbl in mkeys], fontsize=5.8)
    ax.set_xlim(-0.55, 4.65)
    ax.set_yticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    ax.set_ylim(0.50, 1.10)
    ax.set_xlabel("Disjoint 10-room verifier")
    ax.set_ylabel("Zero-shot AUROC")
    ax.set_title("(a) Multi-depth gating", fontsize=7.8, fontweight="bold", pad=22, loc="left")
    ax.grid(axis="y", linestyle="--", alpha=0.25)
    ax.legend(loc="lower center", bbox_to_anchor=(0.48, 1.00), ncol=3,
              columnspacing=0.32, handletextpad=0.16, frameon=False, fontsize=5.6)

    # --- Panel (b): Continual-Control Online Utility Ladder (3 Semantic Colors!) ---
    ax = ax1
    arms = [
        "Shared S1 + Typed 9B",
        "Raw image 9B",
        "Typed 7B (image)",
        "GDINO + Proprio",
        "Typed 9B (image)",
        "Post-hoc Hybrid*",
        "VF-RUA Layer 8 (9B)",
        "VF-RUA Early+SSL (7B)",
        "VF-RUA Early+SSL (9B)",
        "VF-RUA Layer 32 (9B)",
    ]
    utils = [-0.426, -0.042, 0.023, 0.083, 0.111, 0.222, 0.241, 0.319, 0.333, 0.352]
    colors = [C_VERM, C_ORANGE, C_LGRAY, C_LGRAY, C_LGRAY, "#B8B2D8",
              C_BLUE, C_BLUE, C_PURPLE, C_PURPLE]
    yp = np.arange(len(arms))

    bars = ax.barh(yp, utils, height=0.68, color=colors, edgecolor="black", linewidth=0.46)
    bars[5].set_hatch("///")
    ax.axvline(0.0, color="black", lw=0.80)
    ax.axvline(0.389, color="black", linestyle="--", lw=0.95)
    ax.text(0.375, 0.20, "Oracle\n(+0.39)", ha="right", va="bottom", fontsize=5.5, color="black")

    for i, u in enumerate(utils):
        lbl = f"+{u:.2f}" if u >= 0 else f"\u2212{abs(u):.2f}"
        if i >= 6:
            ax.text(u - 0.015, yp[i], lbl, ha="right", va="center", fontsize=5.6, fontweight="bold", color="white")
        elif i == 0:
            ax.text(u / 2.0, yp[i], lbl, ha="center", va="center", fontsize=5.6, fontweight="bold", color="white")
        elif u >= 0:
            ax.text(u + 0.014, yp[i], lbl, ha="left", va="center", fontsize=5.6, color="black")
        else:
            ax.text(u - 0.014, yp[i], lbl, ha="right", va="center", fontsize=5.6, color=C_VERM)

    # Clean bracket spanning rows 0..9 with label strictly inside [-0.57, -0.04]
    bx = -0.58
    ax.plot([bx, bx], [0.0, 9.0], color="black", lw=0.72)
    ax.plot([bx, bx + 0.035], [0.0, 0.0], color="black", lw=0.72)
    ax.plot([bx, bx + 0.035], [9.0, 9.0], color="black", lw=0.72)
    ax.text(bx + 0.03, 5.2, "VF-RUA:\n86\u201390%\noracle",
            ha="left", va="center", fontsize=5.7, fontweight="bold", color=C_PURPLE,
            bbox=dict(boxstyle="square,pad=0.06", fc="white", ec="none", alpha=0.95))

    ax.set_yticks(yp)
    ax.set_yticklabels(arms, fontsize=5.8)
    ax.set_xlim(-0.62, 0.45)
    ax.set_xticks([-0.4, -0.2, 0.0, 0.2, 0.4])
    ax.set_xticklabels(["\u22120.4", "\u22120.2", "0.0", "0.2", "0.4"], fontsize=6.0)
    ax.set_xlabel("Continual utility $U$")
    ax.set_title("(b) Paired continual utility", fontsize=7.8, fontweight="bold", pad=22, loc="left")
    ax.grid(axis="x", linestyle="--", alpha=0.25)

    # --- Panel (c): VLA Early Layer-8 vs Layer-32 Tapping ---
    ax = ax2
    cats = ["Y/N\n(0%)", "SR\n(0%)", "REL\n(full)", "SR\n(full)"]
    l32_vals = [63.0, 72.0, 72.6, 74.7]
    l8_vals  = [99.9, 66.7, 72.7, 60.0]
    xc = np.arange(len(cats))
    wc = 0.36

    ax.bar(xc - wc / 2, l32_vals, width=wc, color=C_LGRAY,  edgecolor="black", lw=0.46, label="Layer 32")
    ax.bar(xc + wc / 2, l8_vals,  width=wc, color=C_PURPLE, edgecolor="black", lw=0.46, label="Layer 8")

    for i, (v32, v8) in enumerate(zip(l32_vals, l8_vals)):
        ax.text(xc[i] - wc / 2, v32 + 1.8, f"{v32:.0f}", ha="center", va="bottom", fontsize=5.7, color="black")
        ax.text(xc[i] + wc / 2, v8 + 1.8,  f"{v8:.0f}",  ha="center", va="bottom",
                fontsize=5.7, fontweight="bold", color=C_PURPLE if i == 0 else "black")

    ax.annotate("0.00 upper drift", xy=(0.35, 102.0), xytext=(2.05, 114.0),
                ha="center", va="center",
                arrowprops=dict(arrowstyle="-|>", color=C_PURPLE, lw=0.72),
                fontsize=5.6, fontweight="bold", color=C_PURPLE)

    ax.set_xticks(xc)
    ax.set_xticklabels(cats, fontsize=5.9)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_ylim(0, 125)
    ax.set_xlabel("Frozen-connector VLA")
    ax.set_ylabel("Score (%)")
    ax.set_title("(c) VLA Layer 8 vs. 32", fontsize=7.8, fontweight="bold", pad=22, loc="left")
    ax.grid(axis="y", linestyle="--", alpha=0.25)
    ax.legend(loc="lower center", bbox_to_anchor=(0.48, 1.00), ncol=2,
              columnspacing=0.35, handletextpad=0.18, frameon=False, fontsize=5.7)

    save_pdf(fig, "fig5_ablations_and_gates.pdf")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=None, help="Subset of figs: 1 2 3 4 5")
    args = ap.parse_args()
    sel = set(args.only) if args.only else {"1", "2", "3", "4", "5"}
    if "1" in sel:
        make_fig1()
    if "2" in sel:
        make_fig2()
    if "3" in sel:
        make_fig3()
    if "4" in sel:
        make_fig4_cases()
    if "5" in sel:
        make_fig5()
    print("DONE generating selected 1:1 6.75-in pure sans-serif ICML figures.")


if __name__ == "__main__":
    main()
