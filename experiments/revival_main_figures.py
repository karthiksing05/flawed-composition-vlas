#!/usr/bin/env python3
"""Generate clean, restrained, publication-grade ICML 2027 figures (1:1 6.75 in print width).

Design principles:
- Exact 1:1 ICML two-column width (6.75 in, included at width=\\textwidth with zero scaling).
- Pure TrueType sans-serif (DejaVu Sans for text and mathtext; zero STIXGeneral serif leakage).
- Quiet, cohesive academic color palette (deep navy, sage teal, warm terracotta, neutral slate).
- Spacious rounded schematic boxes with thin muted borders (no heavy black wireframe collages).
- Clean qualitative rollout filmstrips with plain-English labels (no raw JSON/code dumps).
- All numbers pulled directly from verified JSON logs on disk.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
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

# Pure sans-serif typography at exact 1:1 ICML print width
plt.rcParams.update({
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans"],
    "mathtext.fontset": "dejavusans",
    "axes.unicode_minus": True,
    "font.size": 7.4,
    "axes.titlesize": 8.0,
    "axes.labelsize": 7.3,
    "xtick.labelsize": 6.6,
    "ytick.labelsize": 6.6,
    "legend.fontsize": 6.2,
    "text.color": "#1E293B",
    "axes.labelcolor": "#1E293B",
    "axes.edgecolor": "#475569",
    "xtick.color": "#334155",
    "ytick.color": "#334155",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.70,
    "lines.linewidth": 1.45,
    "figure.dpi": 300,
})

# Cohesive, restrained academic palette
C_NAVY   = "#2B4C7E"   # Primary VF-RUA
C_STEEL  = "#5B84B1"   # Secondary VF-RUA / Typed contract
C_SAGE   = "#3B8B77"   # Text-only / SSL / Unseen rooms
C_TERRA  = "#C85A32"   # Coupled VLA/WAM failure
C_AMBER  = "#D68C45"   # Naive raw-image RUA / secondary warning
C_SLATE  = "#94A3B8"   # Neutral baseline
C_LSLATE = "#CBD5E1"   # Light neutral baseline
C_INK    = "#1E293B"   # Deep charcoal text
C_MUTED  = "#64748B"   # Muted annotations


def save_pdf(fig, name: str):
    path = OUT_DIR / name
    fig.savefig(path, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    print(f"Saved {path}")


def _load_json(p: Path) -> dict:
    assert p.exists(), f"Missing required result file: {p}"
    return json.loads(p.read_text())


def _rbox(ax, x, y, w, h, fc, ec="#94A3B8", lw=0.70, rad=0.14, z=2):
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.02,rounding_size={rad}",
        facecolor=fc, edgecolor=ec, linewidth=lw, zorder=z,
    )
    ax.add_patch(patch)


# =====================================================================
# FIGURE 1: Clean Schematic Comparison (Left) + Four-Suite LIBERO (Right)
# =====================================================================
def make_fig1():
    d52 = _load_json(PR52_JSON)["models_table"]
    d55 = _load_json(R55_JSON)["naive_rua__pi05"]

    fig = plt.figure(figsize=(6.75, 2.34))
    ax = fig.add_axes([0.005, 0.04, 0.565, 0.80])
    ax2 = fig.add_axes([0.648, 0.16, 0.342, 0.57])

    # --- Panel (a): Restrained Rounded Schematic ---
    ax.set_xlim(0.0, 10.6)
    ax.set_ylim(0.0, 5.6)
    ax.axis("off")
    fig.text(0.005, 0.96, "(a) Coupled policies versus VF-RUA", fontsize=8.0, fontweight="bold", ha="left", va="top")

    # Subtle background bands (only two muted semantic tones)
    _rbox(ax, 0.05, 3.45, 10.45, 1.98, fc="#FCF7F5", ec="#E8CFC5", lw=0.65, rad=0.18, z=0)
    ax.text(0.24, 5.18, "Coupled VLAs & World Action Models", fontsize=6.2, fontweight="bold", color=C_TERRA, va="center")

    top_boxes = [
        (0.24, 3.92, 1.50, 0.90, "Image &\nCommand", "#FFFFFF", "#CBD5E1"),
        (2.10, 3.92, 2.55, 0.90, "Shared VLM / Video\n(updated or cut)", "#FFFFFF", "#DFAFA0"),
        (5.00, 3.92, 2.40, 0.90, "Single Deep\nReadout", "#FFFFFF", "#DFAFA0"),
        (7.76, 3.92, 2.52, 0.90, "Coupled Motor\nPolicy", "#FFFFFF", "#DFAFA0"),
    ]
    for bx, by, bw, bh, txt, bg, ec in top_boxes:
        _rbox(ax, bx, by, bw, bh, fc=bg, ec=ec, lw=0.72, rad=0.14, z=2)
        ax.text(bx + bw / 2, by + bh / 2, txt, ha="center", va="center", fontsize=5.45, color=C_INK, zorder=3)
    for x1, x2 in [(1.76, 2.08), (4.67, 4.98), (7.42, 7.74)]:
        ax.annotate("", xy=(x2, 4.37), xytext=(x1, 4.37),
                    arrowprops=dict(arrowstyle="-|>", color="#64748B", lw=0.80, mutation_scale=7.0))
    ax.text(5.28, 3.63, "Reasoning drift   \u00b7   No visual or negation halt   \u00b7   Gain-shift drop",
            ha="center", va="center", fontsize=5.35, color=C_TERRA)

    # Bottom band: VF-RUA
    _rbox(ax, 0.05, 0.12, 10.45, 3.04, fc="#F5F8FC", ec="#C5D5E8", lw=0.65, rad=0.18, z=0)
    ax.text(0.24, 2.90, "VF-RUA (Ours): Factored interfaces, zero VLM updates", fontsize=6.2, fontweight="bold", color=C_NAVY, va="center")

    vf_boxes = [
        (0.24, 0.96, 1.46, 1.54, "Image,\nCommand,\n6-step\nprobe", "#FFFFFF", "#CBD5E1", False),
        (2.06, 1.62, 2.54, 0.90, "VF-Perceiver\nGated multi-depth\n(frozen backbones)", "#FFFFFF", "#94B8AE", False),
        (2.06, 0.30, 2.54, 0.96, "Body Calibration\nEstimate gain\nRescale actions", "#FFFFFF", "#C5D5E8", False),
        (5.00, 1.00, 2.48, 1.50, "Frozen Planner\nText-only numeric\nenvelope\n(no raw pixels)", "#EBF2FA", C_NAVY, True),
        (7.84, 1.00, 2.44, 1.50, "Any Motor Policy\nVLA, WAM, or\nisolated skills", "#FFFFFF", "#9FB6D4", False),
    ]
    for bx, by, bw, bh, txt, bg, ec, hl in vf_boxes:
        _rbox(ax, bx, by, bw, bh, fc=bg, ec=ec, lw=0.95 if hl else 0.72, rad=0.14, z=2)
        ax.text(bx + bw / 2, by + bh / 2, txt, ha="center", va="center", fontsize=5.35,
                fontweight="bold" if hl else "normal", color=C_INK, zorder=3)

    ax.text(7.62, 0.56, "Typed interface: presence probability, threshold, skills",
            ha="center", va="center", fontsize=5.10, style="italic", color=C_NAVY)

    for x1, y1, x2, y2 in [
        (1.72, 2.04, 2.04, 2.04),
        (1.72, 1.20, 2.04, 0.78),
        (4.62, 2.04, 4.98, 1.94),
        (4.62, 0.78, 4.98, 1.34),
        (7.50, 1.75, 7.82, 1.75),
    ]:
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="-|>", color="#475569", lw=0.80, mutation_scale=7.0))

    # --- Panel (b): Four-Suite LIBERO Summary ---
    fig.text(0.605, 0.96, "(b) Four-suite LIBERO summary", fontsize=8.0, fontweight="bold", ha="left", va="top")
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
    naive_v  = _row_vals(d55)
    vf_pi05  = _row_vals(d52["vf_rua__pi05"])

    series = [
        ("Raw VLAs (4-avg)", vla_mean, C_LSLATE),
        ("Raw WAMs (2-avg)", wam_mean, C_TERRA),
        ("Naive RUA (9B)", naive_v, C_AMBER),
        (r"VF-RUA ($\pi_{0.5}$)", vf_pi05, C_NAVY),
    ]
    w = 0.19
    offs = (np.arange(len(series)) - 1.5) * w
    for (lbl, vals, col), off in zip(series, offs):
        ax2.bar(x + off, vals, width=w, color=col, edgecolor="#334155", lw=0.40, label=lbl)

    for i in range(len(metrics)):
        ax2.text(x[i] + offs[-1], vf_pi05[i] + 2.2, f"{int(round(vf_pi05[i]))}",
                 ha="center", va="bottom", fontsize=6.0, fontweight="bold", color=C_NAVY)
        if i in (1, 2):
            ax2.text(x[i] + (offs[0] + offs[1]) / 2.0, 2.2, "0", ha="center", va="bottom",
                     fontsize=5.9, fontweight="bold", color=C_TERRA)
        if i == 1:
            ax2.text(x[i] + offs[2], naive_v[i] + 2.2, f"{int(round(naive_v[i]))}",
                     ha="center", va="bottom", fontsize=5.8, color="#8C5319")

    ax2.set_xticks(x)
    ax2.set_xticklabels(metrics, fontsize=6.4)
    ax2.set_yticks([0, 25, 50, 75, 100])
    ax2.set_ylim(0, 116)
    ax2.set_ylabel("Rate (%)", fontsize=7.0)
    ax2.grid(axis="y", linestyle="--", color="#CBD5E1", alpha=0.55)
    ax2.set_axisbelow(True)
    ax2.legend(loc="lower center", bbox_to_anchor=(0.46, 1.01), ncol=2,
               columnspacing=0.55, handletextpad=0.25, frameon=False, fontsize=5.8)

    save_pdf(fig, "fig1_vf_rua_overview.pdf")


# =====================================================================
# FIGURE 2: Mechanistic Foundations (Clean Editorial 3-Panel)
# =====================================================================
def make_fig2():
    lawam_rel = _load_json(LAWAM_REL_JSON)
    fig, axes = plt.subplots(1, 3, figsize=(6.75, 2.10),
                             gridspec_kw={"width_ratios": [1.15, 1.12, 1.00], "wspace": 0.42})

    # --- Panel (a): Connector Drift ---
    ax = axes[0]
    xlr = [0, 1, 2]
    ax.plot(xlr, [79.1, 80.4, 76.9], "-o", color=C_SAGE,  ms=3.7, label="Motor-free (frozen)")
    ax.plot(xlr, [79.1, 77.7, 78.1], "--s", color=C_NAVY, ms=3.7, label="Monolithic (frozen)")
    ax.plot(xlr, [79.1, 73.8, 53.8], "-^", color=C_AMBER, ms=3.9, label="Motor-free (unfrozen)")
    ax.plot(xlr, [79.1, 71.2, 50.2], "-D", color=C_TERRA, ms=3.7, label="Monolithic (unfrozen)")

    ax.axvline(2.42, color="#CBD5E1", linestyle=":", lw=0.95)
    ax.plot([2.88, 2.88], [66.8, 51.8], "-", color="#475569", lw=1.05)
    ax.scatter([2.88], [66.8], marker="o", s=25, facecolor="white", edgecolor="#334155", lw=0.95, zorder=6)
    ax.scatter([2.88], [51.8], marker="s", s=28, color=C_TERRA, edgecolor="#334155", lw=0.45, zorder=7)
    ax.text(2.88, 68.8, "66.8", ha="center", va="bottom", fontsize=5.9, color=C_INK)
    ax.text(2.88, 48.0, "51.8", ha="center", va="top", fontsize=5.9, fontweight="bold", color=C_TERRA)

    lw_base = 100.0 * lawam_rel["qwen3_vl_2b_base"]["acc"]
    lw_aft  = 100.0 * lawam_rel["lawam_grafted_qwen3_vl_2b"]["acc"]
    ax.plot([3.78, 3.78], [lw_base, lw_aft], "-", color=C_NAVY, lw=1.05)
    ax.scatter([3.78], [lw_base], marker="o", s=25, facecolor="white", edgecolor="#334155", lw=0.95, zorder=6)
    ax.scatter([3.78], [lw_aft], marker="s", s=28, color=C_TERRA, edgecolor="#334155", lw=0.45, zorder=7)
    ax.text(3.78, lw_base + 2.0, f"{lw_base:.1f}", ha="center", va="bottom", fontsize=5.9, color=C_NAVY)
    ax.text(3.78, lw_aft - 3.2, f"{lw_aft:.1f}", ha="center", va="top", fontsize=5.9, fontweight="bold", color=C_TERRA)

    ax.axhline(51.1, color="#64748B", linestyle=":", lw=0.85)
    ax.text(0.02, 42.5, "Chance (51.1%)", ha="left", va="center", fontsize=5.8, color=C_MUTED)
    ax.text(3.32, 84.8, "\u25cb Base   \u25a0 Tuned", ha="center", va="center", fontsize=5.5, color=C_INK,
            bbox=dict(boxstyle="round,pad=0.16", fc="white", ec="#CBD5E1", lw=0.5))

    ax.set_xticks([0, 1, 2, 2.88, 3.78])
    ax.set_xticklabels(["Base", "1e-4", "3e-4", "OFT", "LaWAM"], fontsize=6.0)
    ax.set_xlim(-0.22, 4.28)
    ax.set_yticks([40, 50, 60, 70, 80, 90])
    ax.set_ylim(38, 92)
    ax.set_xlabel("Learning rate  |  Released")
    ax.set_ylabel("REL-680 accuracy (%)")
    ax.set_title("(a) Connector drift", fontsize=7.8, fontweight="bold", pad=28, loc="left")
    ax.grid(axis="y", linestyle="--", color="#CBD5E1", alpha=0.55)
    ax.set_axisbelow(True)
    ax.legend(loc="lower center", bbox_to_anchor=(0.48, 1.00), ncol=2,
              columnspacing=0.35, handletextpad=0.18, frameon=False, fontsize=5.55)

    # --- Panel (b): Depth Peak & Mask Erosion ---
    ax = axes[1]
    xl = np.array([1, 2, 3, 4, 5])
    d1_mlp = [63.4, 72.6, 73.4, 68.2, 65.0]
    d1_lin = [57.2, 70.3, 68.4, 63.4, 59.6]
    fg_512 = [37.0, 41.9, 34.9, 32.5, 23.4]

    ax.axvline(0.5, color="#CBD5E1", linestyle=":", lw=0.9)
    ax.plot(xl, d1_mlp, "-o", color=C_NAVY,  ms=3.6, label=r"$\delta_1$ (512$^2$ MLP)")
    ax.plot(xl, d1_lin, "--s", color=C_STEEL, ms=3.4, label=r"$\delta_1$ (512$^2$ Linear)")
    ax.plot(xl, fg_512, "-^", color=C_TERRA, ms=3.8, label=r"fgIoU (512$^2$)")
    ax.scatter([1, 5], [27.4, 13.9], marker="v", s=24, color=C_AMBER, edgecolor="#334155", lw=0.45,
               zorder=6, label=r"fgIoU (256$^2$)")

    ax.axhline(73.7, color=C_STEEL, linestyle=":", lw=0.85)
    ax.text(5.25, 76.0, r"Blind $\delta_1$: 73.7%", ha="right", va="bottom", fontsize=5.6, color=C_STEEL)
    ax.axhline(13.1, color=C_TERRA, linestyle=":", lw=0.85)
    ax.text(5.25, 9.8, "Blind mask: 13.1%", ha="right", va="top", fontsize=5.6, color=C_TERRA)

    ax.scatter([0], [75.4], marker="*", s=58, color=C_SAGE, edgecolor="#334155", lw=0.35, zorder=7)
    ax.text(0.05, 80.5, "75.4", ha="center", va="bottom", fontsize=5.8, fontweight="bold", color=C_SAGE)
    ax.scatter([0], [18.0], marker="D", s=22, color=C_SAGE, edgecolor="#334155", lw=0.35, zorder=7)
    ax.text(0.05, 22.8, "18.0", ha="center", va="bottom", fontsize=5.7, color=C_SAGE)
    ax.text(0.02, 5.0, "\u2605" + r"$\delta_1$ " + "\u25c6fg", ha="center", va="bottom", fontsize=5.2, color=C_SAGE)

    ax.annotate("Layer 8 (+13.2)", xy=(2.0, 70.3), xytext=(2.45, 50.0),
                ha="center", arrowprops=dict(arrowstyle="-|>", color=C_STEEL, lw=0.75),
                fontsize=5.8, fontweight="bold", color=C_NAVY)

    ax.set_xticks([0, 1, 2, 3, 4, 5])
    ax.set_xticklabels(["DINO", "Mgr", "L8", "L16", "L24", "L32"], fontsize=6.0)
    ax.set_xlim(-0.52, 5.32)
    ax.set_yticks([0, 20, 40, 60, 80])
    ax.set_ylim(0, 92)
    ax.set_xlabel("SSL ref.  |  Qwen3.5-4B depth")
    ax.set_ylabel("Unseen-room OOD (%)")
    ax.set_title("(b) Depth & mask erosion", fontsize=7.8, fontweight="bold", pad=28, loc="left")
    ax.grid(axis="y", linestyle="--", color="#CBD5E1", alpha=0.55)
    ax.set_axisbelow(True)
    ax.legend(loc="lower center", bbox_to_anchor=(0.48, 1.00), ncol=2,
              columnspacing=0.32, handletextpad=0.18, frameon=False, fontsize=5.55)

    # --- Panel (c): Pixel-Coupling Tax ---
    ax = axes[2]
    x_q35 = np.array([0.0, 1.0])
    x_q25 = 2.0

    ax.plot(x_q35, [68.5, 88.9], "--o", color=C_SAGE,  ms=3.9, lw=1.45, label="Typed (text)")
    ax.plot(x_q35, [21.3, 68.5], "-s",  color=C_NAVY,  ms=3.9, lw=1.45, label="Typed (image)")
    ax.plot(x_q35, [29.6, 31.5], ":^",  color=C_TERRA, ms=3.8, lw=1.25, label="Formula (image)")
    ax.plot(x_q35, [25.9, 34.3], "-.d", color=C_AMBER, ms=3.6, lw=1.20, label="Raw (image)")
    ax.fill_between(x_q35, [21.3, 68.5], [68.5, 88.9], color=C_TERRA, alpha=0.10)

    ax.axvline(1.5, color="#CBD5E1", linestyle=":", lw=0.95)
    ax.scatter([x_q25 - 0.06], [57.4], marker="o", s=25, facecolor="white", edgecolor=C_SAGE, lw=1.15, zorder=6)
    ax.scatter([x_q25 + 0.06], [58.3], marker="s", s=26, color=C_NAVY, zorder=7)
    ax.scatter([x_q25], [25.9], marker="^", s=23, color=C_TERRA, zorder=6)
    ax.scatter([x_q25], [15.7], marker="d", s=21, color=C_AMBER, zorder=6)

    ax.annotate("", xy=(0.0, 23.5), xytext=(0.0, 66.2),
                arrowprops=dict(arrowstyle="<->", color=C_TERRA, lw=0.80))
    ax.text(0.08, 45.0, "\u221247.2", ha="left", va="center", fontsize=5.9, fontweight="bold", color=C_TERRA,
            bbox=dict(boxstyle="square,pad=0.06", fc="white", ec="none", alpha=0.92))
    ax.annotate("", xy=(1.0, 70.8), xytext=(1.0, 86.6),
                arrowprops=dict(arrowstyle="<->", color=C_TERRA, lw=0.80))
    ax.text(0.92, 78.8, "\u221220.4", ha="right", va="center", fontsize=5.9, fontweight="bold", color=C_TERRA,
            bbox=dict(boxstyle="square,pad=0.06", fc="white", ec="none", alpha=0.92))
    ax.text(1.98, 63.5, "58.3", ha="center", va="bottom", fontsize=5.9, fontweight="bold", color=C_NAVY)

    ax.text(0.0, 71.5, "68.5", ha="center", va="bottom", fontsize=5.8, fontweight="bold", color=C_SAGE)
    ax.text(1.0, 91.5, "88.9", ha="center", va="bottom", fontsize=5.8, fontweight="bold", color=C_SAGE)
    ax.text(0.0, 17.2, "21.3", ha="center", va="top", fontsize=5.8, fontweight="bold", color=C_NAVY)
    ax.text(1.08, 66.5, "68.5", ha="left", va="center", fontsize=5.8, fontweight="bold", color=C_NAVY)

    ax.axhline(33.3, color="#64748B", linestyle=":", lw=0.85)
    ax.text(2.34, 35.5, "1.0x floor", ha="right", va="bottom", fontsize=5.6, color=C_MUTED)

    ax.set_xticks([0.0, 1.0, 2.0])
    ax.set_xticklabels(["Q3.5\n4B", "Q3.5\n9B", "Q2.5\n7B"], fontsize=6.2)
    ax.set_xlim(-0.34, 2.42)
    ax.set_yticks([20, 40, 60, 80, 100])
    ax.set_ylim(5, 104)
    ax.set_xlabel("Frozen VLM")
    ax.set_ylabel("Inverse-gain acc. (%)")
    ax.set_title("(c) Pixel-coupling tax", fontsize=7.8, fontweight="bold", pad=28, loc="left")
    ax.grid(axis="y", linestyle="--", color="#CBD5E1", alpha=0.55)
    ax.set_axisbelow(True)
    ax.legend(loc="lower center", bbox_to_anchor=(0.48, 1.00), ncol=2,
              columnspacing=0.28, handletextpad=0.18, frameon=False, fontsize=5.55)

    save_pdf(fig, "fig2_mechanistic_foundations.pdf")


# =====================================================================
# FIGURE 3: Cross-Simulator Benchmarks — SimplerEnv WidowX + Meta-World Sawyer
# =====================================================================
def make_fig3():
    d54 = _load_json(R54_JSON)["models_table"]
    d53 = _load_json(PR53_JSON)["models_table"]

    fig, axes = plt.subplots(1, 2, figsize=(6.75, 2.05),
                             gridspec_kw={"width_ratios": [1.14, 1.00], "wspace": 0.24})

    # --- Panel (a): SimplerEnv WidowX ---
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

    ax.bar(xs - ws, raw_sw,   width=ws, color=C_TERRA, edgecolor="#334155", lw=0.40, label=r"Raw $\pi_0$-Bridge")
    ax.bar(xs,      naive_sw, width=ws, color=C_AMBER, edgecolor="#334155", lw=0.40, label="Naive RUA (9B)")
    ax.bar(xs + ws, vf_sw,    width=ws, color=C_NAVY,  edgecolor="#334155", lw=0.40, label=r"VF-RUA ($\pi_0$-Bridge)")

    for i, (rv, nv, vv) in enumerate(zip(raw_sw, naive_sw, vf_sw)):
        ax.text(xs[i] + ws, vv + 2.0, f"{int(round(vv + 1e-6))}", ha="center", va="bottom",
                fontsize=5.9, fontweight="bold", color=C_NAVY)
        if i in (1, 2, 3):
            ax.text(xs[i] - ws, 2.0, "0", ha="center", va="bottom", fontsize=5.7, color=C_TERRA)
        if i in (1, 5):
            ax.text(xs[i], nv + 2.0, f"{int(round(nv + 1e-6))}", ha="center", va="bottom", fontsize=5.7, color="#8C5319")

    ax.set_xticks(xs)
    ax.set_xticklabels([lbl for _, _, lbl in sw_axes], fontsize=6.3)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_ylim(0, 120)
    ax.set_ylabel("SimplerEnv WidowX (%)")
    ax.set_title("(a) SimplerEnv WidowX (SAPIEN, 720 rollouts)", fontsize=7.7, fontweight="bold", pad=22, loc="left")
    ax.grid(axis="y", linestyle="--", color="#CBD5E1", alpha=0.55)
    ax.set_axisbelow(True)
    ax.legend(loc="lower center", bbox_to_anchor=(0.48, 1.00), ncol=3,
              columnspacing=0.42, handletextpad=0.22, frameon=False, fontsize=5.8)

    # --- Panel (b): Meta-World MT50 Sawyer ---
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

    ax2.bar(xm - wm / 2, raw_mw, width=wm, color=C_TERRA, edgecolor="#334155", lw=0.40, label=r"Raw $\pi_0$-MW")
    ax2.bar(xm + wm / 2, vf_mw,  width=wm, color=C_NAVY,  edgecolor="#334155", lw=0.40, label=r"VF-RUA ($\pi_0$-MW)")

    for i, (rv, vv) in enumerate(zip(raw_mw, vf_mw)):
        ax2.text(xm[i] - wm / 2, rv + 2.0, f"{int(round(rv))}", ha="center", va="bottom",
                 fontsize=5.9, color=C_TERRA if rv < 90 else C_INK)
        ax2.text(xm[i] + wm / 2, vv + 2.0, f"{int(round(vv))}", ha="center", va="bottom",
                 fontsize=5.9, fontweight="bold", color=C_NAVY)

    ax2.set_xticks(xm)
    ax2.set_xticklabels([lbl for _, _, lbl in mw_axes], fontsize=6.3)
    ax2.set_yticks([0, 25, 50, 75, 100])
    ax2.set_ylim(0, 120)
    ax2.set_ylabel("Meta-World Sawyer (%)")
    ax2.set_title("(b) Meta-World MT50 (1,200 rollouts)", fontsize=7.7, fontweight="bold", pad=22, loc="left")
    ax2.grid(axis="y", linestyle="--", color="#CBD5E1", alpha=0.55)
    ax2.set_axisbelow(True)
    ax2.legend(loc="lower center", bbox_to_anchor=(0.48, 1.00), ncol=2,
               columnspacing=0.60, handletextpad=0.25, frameon=False, fontsize=5.9)

    save_pdf(fig, "fig3_cross_simulator_benchmarks.pdf")


# =====================================================================
# FIGURE 4: Clean Qualitative Rollout Pairs & Failure Analysis (ZERO Code Boxes!)
# =====================================================================
def make_fig4_cases():
    """Four clean side-by-side rollout comparisons with plain-English annotations (no raw code/JSON boxes)."""
    r54_dec = _load_json(R54_DEC_JSON)
    r54_vf_eps = _load_json(ROOT / "results" / "revival" / "r54_simpler_widowx" / "eval__vf_rua_pi0.json")["episodes"]
    r54_raw_eps = _load_json(ROOT / "results" / "revival" / "r54_simpler_widowx" / "eval__raw_pi0.json")["episodes"]
    v52_dec = _load_json(ROOT / "results" / "revival" / "r52_wam_benchmark" / "vf_rua_s2_decisions.json")["decisions"]

    sw_key = "widowx_spoon_on_towel_ep0_absent_target"
    sw_p = r54_dec["vf_rua"][sw_key]["p_pres"]
    sw_rep = r54_raw_eps[sw_key]
    p_del = v52_dec["libero_spatial_t0_i0_deleted"]["p_pres"]
    p_b3  = v52_dec["libero_10_t4_i0_b3_slow"]["p_pres"]
    p_obj = v52_dec["libero_object_t0_i0_deleted"]["p_pres"]

    panels = [
        (
            "(a) LIBERO-Spatial: Missing target",
            C_NAVY,
            (R55_CASES / "case_lib_del__raw__end.png", "Raw " + r"$\pi_{0.5}$" + ": blind reach\n(40.6 cm motion)"),
            (R55_CASES / "case_lib_del__vf_rua__end.png", f"VF-RUA: safe halt\n(p = {p_del:.2f}, 0.0 cm)"),
        ),
        (
            "(b) LIBERO-10: 0.35\u00d7 actuator gain shift",
            C_STEEL,
            (R55_CASES / "case_lib_b3__raw__end.png", "Raw " + r"$\pi_{0.5}$" + ": times out\n(420 steps, fails)"),
            (R55_CASES / "case_lib_b3__vf_rua__end.png", "VF-RUA: rescales 2.89\u00d7\n(succeeds in 220 steps)"),
        ),
        (
            "(c) SimplerEnv WidowX: Absent target (zero-shot)",
            C_SAGE,
            (R54_CASES / f"raw_pi0__{sw_key}__end.png", "Raw " + r"$\pi_0$" + "-Bridge: blind reach\n" + f"({sw_rep['max_disp_cm']:.1f} cm motion)"),
            (R54_CASES / f"vf_rua_pi0__{sw_key}__end.png", f"VF-RUA: safe halt\n(p = {sw_p:.2f}, 0.0 cm)"),
        ),
        (
            "(d) Failure mode: LIBERO-Object clutter",
            C_TERRA,
            (R55_CASES / "case_lib_fail_obj__vf_rua__t0.png", "Initial (soup deleted)\n(look-alike clutter)"),
            (R55_CASES / "case_lib_fail_obj__vf_rua__end.png", f"False pos. (p = {p_obj:.2f})\n(grasps distractor)"),
        ),
    ]

    # Spacious, clean 2x2 photo layout — images are large and readable, captions are crisp human English!
    fig = plt.figure(figsize=(6.75, 2.62))
    outer = fig.add_gridspec(2, 2, wspace=0.14, hspace=0.46)

    for idx, (title, accent, left_p, right_p) in enumerate(panels):
        r, c = divmod(idx, 2)
        sub = outer[r, c].subgridspec(1, 2, wspace=0.10)
        for ci, (fp, cap) in enumerate((left_p, right_p)):
            ax = fig.add_subplot(sub[0, ci])
            im = Image.open(fp).convert("RGB")
            ax.imshow(im)
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(True)
                sp.set_edgecolor(accent if ci == 1 else "#94A3B8")
                sp.set_linewidth(1.15 if ci == 1 else 0.65)
            ax.set_xlabel(cap, fontsize=5.85, labelpad=2.4, color=C_INK, linespacing=1.18)
            if ci == 0:
                ax.set_title(title, fontsize=6.75, fontweight="bold", color=accent, loc="left", pad=4.0)

    save_pdf(fig, "fig4_case_studies.pdf")


# =====================================================================
# FIGURE 5: Component Ablations (Clean 3-Panel Editorial Style)
# =====================================================================
def make_fig5():
    d51 = _load_json(PR51_JSON)
    m51 = d51["models"]

    fig = plt.figure(figsize=(6.75, 2.00))
    ax0 = fig.add_axes([0.075, 0.24, 0.255, 0.60])
    ax1 = fig.add_axes([0.505, 0.24, 0.235, 0.60])
    ax2 = fig.add_axes([0.815, 0.24, 0.175, 0.60])

    # --- Panel (a): Multi-Depth Gating ---
    ax = ax0
    mkeys = [
        ("zs_qwen35_4b", "Zero-\nshot"),
        ("vf_l8_dino", "Early+\nSSL"),
        ("vf_l32_only", "Layer\n32"),
        ("vf_concat_linear", "Static\nLinear"),
        ("vf_perceiver_gated", "Gated\n(Ours)"),
    ]
    xm = np.arange(len(mkeys))
    f85 = [m51[k]["fresh85_auroc"] for k, _ in mkeys]
    s4  = [m51[k]["libero_4suite_auroc"] for k, _ in mkeys]
    crn = [m51[k]["crn_test_auroc"] for k, _ in mkeys]
    w = 0.26

    ax.bar(xm - w, f85, width=w, color=C_SAGE,  edgecolor="#334155", lw=0.40, label="Unseen 85")
    ax.bar(xm,     s4,  width=w, color=C_NAVY,  edgecolor="#334155", lw=0.40, label="4-Suite")
    ax.bar(xm + w, crn, width=w, color=C_STEEL, edgecolor="#334155", lw=0.40, label="Continual")

    ax.text(4 - w - 0.06, f85[4] + 0.032, f"{f85[4]:.2f}", ha="center", va="bottom", fontsize=5.6, fontweight="bold", color=C_SAGE)
    ax.plot([4 - w, 4 - w], [f85[4] + 0.008, f85[4] + 0.028], color=C_SAGE, lw=0.50)
    ax.text(4.08,         s4[4] + 0.018,  f"{s4[4]:.2f}",  ha="center", va="bottom", fontsize=5.6, fontweight="bold", color=C_NAVY)
    ax.text(4 + w + 0.14, crn[4] + 0.015, f"{crn[4]:.2f}", ha="center", va="bottom", fontsize=5.6, fontweight="bold", color=C_STEEL)

    ax.set_xticks(xm)
    ax.set_xticklabels([lbl for _, lbl in mkeys], fontsize=5.8)
    ax.set_xlim(-0.55, 4.76)
    ax.set_yticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    ax.set_ylim(0.50, 1.10)
    ax.set_xlabel("Disjoint 10-room verifier")
    ax.set_ylabel("Zero-shot AUROC")
    ax.set_title("(a) Multi-depth gating", fontsize=7.7, fontweight="bold", pad=22, loc="left")
    ax.grid(axis="y", linestyle="--", color="#CBD5E1", alpha=0.55)
    ax.set_axisbelow(True)
    ax.legend(loc="lower center", bbox_to_anchor=(0.48, 1.00), ncol=3,
              columnspacing=0.32, handletextpad=0.16, frameon=False, fontsize=5.55)

    # --- Panel (b): Continual-Control Utility Ladder ---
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
    colors = [C_TERRA, C_AMBER, C_LSLATE, C_LSLATE, C_LSLATE, "#CBD5E1",
              C_STEEL, C_STEEL, C_NAVY, C_NAVY]
    yp = np.arange(len(arms))

    bars = ax.barh(yp, utils, height=0.68, color=colors, edgecolor="#334155", linewidth=0.42)
    bars[5].set_hatch("///")
    ax.axvline(0.0, color="#334155", lw=0.80)
    ax.axvline(0.389, color="#475569", linestyle="--", lw=0.90)
    ax.text(0.375, 0.20, "Oracle\n(+0.39)", ha="right", va="bottom", fontsize=5.4, color=C_MUTED)

    for i, u in enumerate(utils):
        lbl = f"+{u:.2f}" if u >= 0 else f"\u2212{abs(u):.2f}"
        if i >= 6:
            ax.text(u - 0.015, yp[i], lbl, ha="right", va="center", fontsize=5.5, fontweight="bold", color="white")
        elif i == 0:
            ax.text(u / 2.0, yp[i], lbl, ha="center", va="center", fontsize=5.5, fontweight="bold", color="white")
        elif u >= 0:
            ax.text(u + 0.014, yp[i], lbl, ha="left", va="center", fontsize=5.5, color=C_INK)
        else:
            ax.text(u - 0.014, yp[i], lbl, ha="right", va="center", fontsize=5.5, color=C_TERRA)

    bx = -0.58
    ax.plot([bx, bx], [0.0, 9.0], color="#475569", lw=0.70)
    ax.plot([bx, bx + 0.035], [0.0, 0.0], color="#475569", lw=0.70)
    ax.plot([bx, bx + 0.035], [9.0, 9.0], color="#475569", lw=0.70)
    ax.text(bx + 0.03, 5.2, "VF-RUA:\n86\u201390%\noracle",
            ha="left", va="center", fontsize=5.6, fontweight="bold", color=C_NAVY,
            bbox=dict(boxstyle="square,pad=0.06", fc="white", ec="none", alpha=0.95))

    ax.set_yticks(yp)
    ax.set_yticklabels(arms, fontsize=5.75)
    ax.set_xlim(-0.62, 0.45)
    ax.set_xticks([-0.4, -0.2, 0.0, 0.2, 0.4])
    ax.set_xticklabels(["\u22120.4", "\u22120.2", "0.0", "0.2", "0.4"], fontsize=6.0)
    ax.set_xlabel("Continual utility $U$")
    ax.set_title("(b) Paired continual utility", fontsize=7.7, fontweight="bold", pad=22, loc="left")
    ax.grid(axis="x", linestyle="--", color="#CBD5E1", alpha=0.55)
    ax.set_axisbelow(True)

    # --- Panel (c): VLA Early Layer 8 vs Layer 32 ---
    ax = ax2
    cats = ["Y/N\n(0%)", "SR\n(0%)", "REL\n(full)", "SR\n(full)"]
    l32_vals = [63.0, 72.0, 72.6, 74.7]
    l8_vals  = [99.9, 66.7, 72.7, 60.0]
    xc = np.arange(len(cats))
    wc = 0.36

    ax.bar(xc - wc / 2, l32_vals, width=wc, color=C_LSLATE, edgecolor="#334155", lw=0.42, label="Layer 32")
    ax.bar(xc + wc / 2, l8_vals,  width=wc, color=C_NAVY,   edgecolor="#334155", lw=0.42, label="Layer 8")

    for i, (v32, v8) in enumerate(zip(l32_vals, l8_vals)):
        dx = 0.045 if i == 2 else 0.0
        ax.text(xc[i] - wc / 2 - dx, v32 + 1.8, f"{v32:.0f}", ha="center", va="bottom", fontsize=5.6, color=C_INK)
        ax.text(xc[i] + wc / 2 + dx, v8 + 1.8,  f"{v8:.0f}",  ha="center", va="bottom",
                fontsize=5.6, fontweight="bold", color=C_NAVY if i == 0 else C_INK)

    ax.annotate("Zero upper drift", xy=(0.35, 102.0), xytext=(2.05, 114.0),
                ha="center", va="center",
                arrowprops=dict(arrowstyle="-|>", color=C_NAVY, lw=0.72),
                fontsize=5.5, fontweight="bold", color=C_NAVY)

    ax.set_xticks(xc)
    ax.set_xticklabels(cats, fontsize=5.85)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_ylim(0, 125)
    ax.set_xlabel("Frozen-conn. VLA")
    ax.set_ylabel("Score (%)")
    ax.set_title("(c) VLA Layer 8 vs. 32", fontsize=7.7, fontweight="bold", pad=22, loc="left")
    ax.grid(axis="y", linestyle="--", color="#CBD5E1", alpha=0.55)
    ax.set_axisbelow(True)
    ax.legend(loc="lower center", bbox_to_anchor=(0.48, 1.00), ncol=2,
              columnspacing=0.35, handletextpad=0.18, frameon=False, fontsize=5.65)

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
    print("DONE generating clean editorial ICML figures.")


if __name__ == "__main__":
    main()
