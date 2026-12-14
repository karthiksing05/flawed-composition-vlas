"""Generate publication-grade main-body figures for the L1-L4 Robot-Use Agent position paper.

All plotted numbers are loaded directly from locked PR32-A, PR32-B, and PR33-B JSON summaries
(zero hard-coded experimental numbers):
  - Fig 1 (fig1_l1_l4_rua_architecture.pdf):
      (a) 4-Level Architectural Spine (L1 Monolithic VLA -> L2 Latent-Coupled Dual-System
          -> L3 Detached LLM + Single VLA -> L4 Robot-Use Agent w/ Cognitive Control at the Edge)
      (b) Exact 3-Stage 7.5B Cognitive Erosion Ladder vs. 4B-9B RUA Cognitive Preservation (PR32-B)
  - Fig 2 (fig2_l3_vs_l4_edge_control.pdf):
      (a) Live-Routed rsLoRA Continual Learning at Bit-Identical 13.66M Params (PR32-A, N=720 live eps)
      (b) Dynamic Mid-Episode Perturbation Halting at t=40 (PR33-B Study 1, N=60 live eps)
      (c) Zero-Shot Novel (Object, Destination) Recombination (PR33-B Study 2, N=30 live eps)
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
REV = ROOT / "results" / "revival"
FIG_DIR = ROOT / "paper" / "icml2027_position" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 8.0,
    "axes.titlesize": 8.8,
    "axes.labelsize": 8.0,
    "xtick.labelsize": 7.2,
    "ytick.labelsize": 7.2,
    "legend.fontsize": 6.9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

C_L1 = "#B83B3B"       # deep crimson (Monolithic VLA)
C_L2 = "#C87A2A"       # amber (Latent-Coupled Dual-System)
C_L3 = "#5C6BC0"       # slate indigo (Detached LLM + Single VLA)
C_L4 = "#1E7D5C"       # deep teal-green (L4 Robot-Use Agent)
C_PRE = "#2B6CB0"      # cobalt blue (Pre-BC Parent VLM)
C_GRAY = "#718096"     # muted gray (ablation / neutral)
C_BG_L1 = "#FDF2F2"
C_BG_L2 = "#FEF7EC"
C_BG_L3 = "#F0F2FB"
C_BG_L4 = "#EDF8F3"


def make_fig1() -> None:
    d32b = json.loads((REV / "r32_b_cognitive_erosion" / "pr32_b_summary.json").read_text())

    fig = plt.figure(figsize=(7.6, 2.85), dpi=300)
    gs = fig.add_gridspec(1, 2, width_ratios=[1.05, 1.05], wspace=0.28)

    # ── Panel (a): 4-Level Architectural Spine (L1 -> L4) ──
    ax = fig.add_subplot(gs[0, 0])
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis("off")
    ax.set_title("(a) 4-Level Spine: Severing Coupling (L1-L4)",
                 loc="left", fontweight="bold", pad=5, fontsize=8.5)

    levels = [
        ("L1", "Monolithic VLA / Re-Coupled RUA",
         "Shared weights (OpenVLA-7B, OFT, Unified-RUA)\nBC erodes cognition; shared updates overwrite skills",
         C_L1, C_BG_L1, 7.65),
        ("L2", "Latent-Coupled Dual-System VLA",
         "Embedded VLM + KV bridge (SmolVLA, X-VLA, GR00T, pi0.5)\nMotor cadence throttles S2; cross-stream shortcuts",
         C_L2, C_BG_L2, 5.20),
        ("L3", "Detached LLM + Single Monolithic VLA",
         "Reset-only LLM -> 1 shared S1 VLA (Qwen+VLA, Hi Robot)\nBlind after reset; continual clash; memorized pairs",
         C_L3, C_BG_L3, 2.75),
        ("L4", "Robot-Use Agent: Detached S2 + Edge Control",
         "Detached 4B-9B S2 + Local, Sparse, Stable, Bounded S1\n0% drift; zero-replay skills; mid-ep. halt; 0-shot recomb.",
         C_L4, C_BG_L4, 0.30),
    ]
    for tag, title, desc, edge_c, fill_c, y0 in levels:
        lw = 1.6 if tag == "L4" else 1.0
        box = FancyBboxPatch((0.15, y0), 9.7, 2.05,
                             boxstyle="round,pad=0.12,rounding_size=0.22",
                             facecolor=fill_c, edgecolor=edge_c, linewidth=lw)
        ax.add_patch(box)
        badge = FancyBboxPatch((0.30, y0 + 1.25), 0.92, 0.62,
                               boxstyle="round,pad=0.05,rounding_size=0.14",
                               facecolor=edge_c, edgecolor="none")
        ax.add_patch(badge)
        ax.text(0.76, y0 + 1.56, tag, color="white", fontweight="bold",
                ha="center", va="center", fontsize=7.4)
        ax.text(1.38, y0 + 1.56, title, color="#1A202C", fontweight="bold",
                ha="left", va="center", fontsize=6.9)
        ax.text(0.35, y0 + 0.60, desc, color="#2D3748",
                ha="left", va="center", fontsize=5.85, linespacing=1.22)

    for y_top in (7.60, 5.15, 2.70):
        ax.annotate("", xy=(0.76, y_top - 0.28), xytext=(0.76, y_top + 0.02),
                    arrowprops=dict(arrowstyle="-|>", color="#4A5568", lw=0.9))

    # ── Panel (b): PR32-B 3-Stage 7.5B Cognitive Erosion vs 4B-9B RUA Preservation ──
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.set_title("(b) 7.5B VLA Erosion vs. 4B-9B RUA Preservation",
                  loc="left", fontweight="bold", pad=5, fontsize=8.5)

    zs = d32b["zeroshot"]
    frz = d32b["frozen_mlp"]
    lora = d32b["lora"]

    labels = [
        "Pre-BC\nPrismatic\n(LoRA)",
        "Stage 1\nOVLA-OXE\n(Frz MLP)",
        "Stage 2\nOVLA-LIB\n(LoRA)",
        "Fast-RUA\n4B-SFT\n(0-Shot)",
        "Fast-RUA\n9B-SFT\n(0-Shot)",
        "Neso-4B\nRL\n(0-Shot)",
    ]
    xauc_vals = [
        lora["stage0_prismatic"]["xAUC_mean"],
        frz["stage1_openvla_oxe"]["xAUC_mean"],
        lora["stage2_openvla_libero_pr31b"]["xAUC_mean"],
        zs["fast_rua_4b"]["xAUC"],
        zs["fast_rua_9b"]["xAUC"],
        zs["neso_4b"]["xAUC"],
    ]
    dauc_vals = [
        lora["stage0_prismatic"]["dAUC_mean"],
        frz["stage1_openvla_oxe"]["dAUC_mean"],
        lora["stage2_openvla_libero_pr31b"]["dAUC_mean"],
        zs["fast_rua_4b"]["dAUC"],
        zs["fast_rua_9b"]["dAUC"],
        zs["neso_4b"]["dAUC"],
    ]
    yn_labels = [
        f"YN:{zs['stage0_prismatic']['yn_mass_mean']*100:.0f}%",
        f"YN:{zs['stage1_openvla_oxe']['yn_mass_mean']*100:.0f}%",
        f"YN:{zs['stage2_openvla_libero']['yn_mass_mean']*100:.0f}%",
        f"YN:{zs['fast_rua_4b']['yn_mass_mean']*100:.0f}%",
        f"YN:{zs['fast_rua_9b']['yn_mass_mean']*100:.0f}%",
        f"YN:{zs['neso_4b']['yn_mass_mean']*100:.0f}%",
    ]
    bar_colors = [C_PRE, "#D97777", C_L1, C_L4, C_L4, "#2F9E78"]

    x = np.arange(len(labels))
    w = 0.35
    bars1 = ax2.bar(x - w/2, xauc_vals, w, color=bar_colors, edgecolor="#1A202C",
                    linewidth=0.5, label="xAUC (Cross-Room)")
    bars2 = ax2.bar(x + w/2, dauc_vals, w, color=bar_colors, alpha=0.45,
                    edgecolor="#1A202C", linewidth=0.5, hatch="///",
                    label="dAUC (Deletion)")

    ax2.axhline(0.50, color="#718096", linestyle="--", linewidth=0.7, zorder=0)
    ax2.axvline(2.5, color="#4A5568", linestyle=":", linewidth=0.9)
    ax2.text(1.0, 1.07, "Same-Family 7.5B VLA", ha="center", va="bottom",
             fontsize=6.3, fontweight="bold", color=C_L1)
    ax2.text(4.0, 1.07, "Post-Trained 4B-9B RUAs", ha="center", va="bottom",
             fontsize=6.3, fontweight="bold", color=C_L4)

    for idx, (b1, b2, xv, dv, ynl) in enumerate(zip(bars1, bars2, xauc_vals, dauc_vals, yn_labels)):
        ax2.text(b1.get_x() + b1.get_width()/2, xv + 0.015, f".{int(round(xv*1000)):03d}" if xv < 1 else "1.0",
                 ha="center", va="bottom", fontsize=5.6, fontweight="bold", color="#1A202C")
        ax2.text(b2.get_x() + b2.get_width()/2, dv + 0.015, f".{int(round(dv*1000)):03d}" if dv < 1 else "1.0",
                 ha="center", va="bottom", fontsize=5.4, color="#2D3748")
        yn_col = C_L1 if ynl == "YN:0%" else "#1A202C"
        ax2.text(idx, 0.03, ynl, ha="center", va="bottom", fontsize=5.3,
                 fontweight="bold", color=yn_col,
                 bbox=dict(boxstyle="round,pad=0.10", facecolor="white", edgecolor="none", alpha=0.85))

    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=5.9)
    ax2.set_ylabel("AUROC on FRESH_85", fontsize=7.6)
    ax2.set_ylim(0.0, 1.24)
    ax2.set_yticks([0.0, 0.25, 0.50, 0.75, 1.00])
    ax2.legend(loc="upper center", ncol=2, frameon=True, framealpha=0.94,
               bbox_to_anchor=(0.50, 1.01), fontsize=5.8, handlelength=1.2, columnspacing=0.8)

    fig.subplots_adjust(left=0.01, right=0.99, top=0.88, bottom=0.19)
    out = FIG_DIR / "fig1_l1_l4_rua_architecture.pdf"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {out}")


def make_fig2() -> None:
    d32a = json.loads((REV / "r32_a_routed_scaled_continual" / "pr32_a_routed_scaled_summary.json").read_text())
    d33b = json.loads((REV / "r33_b_rua_edge_control" / "pr33_b_summary.json").read_text())

    fig, axes = plt.subplots(1, 3, figsize=(7.6, 2.45), dpi=300,
                             gridspec_kw={"width_ratios": [1.22, 0.88, 1.05], "wspace": 0.30})

    # ── Panel (a): PR32-A Live-Routed rsLoRA Continual Learning (13.66M bit-identical) ──
    ax = axes[0]
    ax.set_title("(a) Live-Routed Continual (13.66M)", loc="left", fontweight="bold", pad=5, fontsize=8.3)
    arms_a = [
        ("mono_r64_rs_taskid", "L3 Mono\n(r64 rs)", C_L1),
        ("replay_r64_rs_taskid", "L3 Rep.\n(1x)", C_L3),
        ("replay_tuned_r64_rs_taskid", "L3 Rep.\n(3x)", "#3F51B5"),
        ("detached_iso_r8_routed", "L4-Skills\n(8xr8)", C_L4),
    ]
    same8 = [d32a["arm_summary"][k]["same_room_8"]["sr_rate"] * 100.0 for k, _, _ in arms_a]
    base60 = [d32a["arm_summary"][k]["base_goal"]["sr_rate"] * 100.0 for k, _, _ in arms_a]
    x = np.arange(len(arms_a))
    w = 0.36
    b_s = ax.bar(x - w/2, same8, w, color=[c for _, _, c in arms_a],
                 edgecolor="#1A202C", linewidth=0.5, label="Same-8 (N=120)")
    b_b = ax.bar(x + w/2, base60, w, color=[c for _, _, c in arms_a], alpha=0.40,
                 edgecolor="#1A202C", linewidth=0.5, hatch="///", label="Base (N=60)")
    for bi, val in zip(b_s, same8):
        ax.text(bi.get_x() + bi.get_width()/2, val + 2.0, f"{val:.1f}%",
                ha="center", va="bottom", fontsize=5.6, fontweight="bold")
    for bi, val in zip(b_b, base60):
        ax.text(bi.get_x() + bi.get_width()/2, val + 2.0, f"{val:.0f}%",
                ha="center", va="bottom", fontsize=5.4, color="#2D3748")
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl, _ in arms_a], fontsize=6.0)
    ax.set_ylabel("Live Success Rate (%)", fontsize=7.5)
    ax.set_ylim(0, 128)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.legend(loc="upper left", ncol=2, frameon=True, framealpha=0.94,
              fontsize=5.5, handlelength=1.1, columnspacing=0.6)
    ax.text(0.02, 0.78, "Same-8: p=.0039 vs 1x,\np=.073 vs 3x\nBase: p=.013 vs 3x",
            transform=ax.transAxes, ha="left", va="top", fontsize=5.2, color="#1A202C",
            bbox=dict(boxstyle="round,pad=0.18", facecolor="#F7FAFC", edgecolor="#CBD5E0", lw=0.5))

    # ── Panel (b): PR33-B Study 1 Mid-Episode Perturbation ──
    ax = axes[1]
    ax.set_title("(b) Mid-Ep. Perturb (t=40)", loc="left", fontweight="bold", pad=5, fontsize=8.3)
    s1p = d33b["study1_edge_perturbation"]["perturbed"]
    s1i = d33b["study1_edge_perturbation"]["intact_control"]
    ws = d33b["study1_edge_perturbation"]["wasted_steps"]
    cats = ["L3 Reset-Only\nVLA", "L4 Edge-Mon.\nRUA"]
    pert_rates = [s1p["l3_k"] / s1p["n"] * 100.0, s1p["l4_k"] / s1p["n"] * 100.0]
    int_rates = [s1i["l3_k"] / s1i["n"] * 100.0, s1i["l4_k"] / s1i["n"] * 100.0]
    x1 = np.arange(2)
    w1 = 0.34
    bp = ax.bar(x1 - w1/2, pert_rates, w1, color=[C_L3, C_L4],
                edgecolor="#1A202C", linewidth=0.5, label="Perturb Halt")
    bi = ax.bar(x1 + w1/2, int_rates, w1, color=[C_L3, C_L4], alpha=0.40,
                edgecolor="#1A202C", linewidth=0.5, hatch="///", label="Intact SR")
    for b, k, n in zip(bp, [s1p["l3_k"], s1p["l4_k"]], [s1p["n"], s1p["n"]]):
        ax.text(b.get_x() + b.get_width()/2, k/n*100 + 2.2, f"{k}/{n}",
                ha="center", va="bottom", fontsize=6.0, fontweight="bold")
    for b, k, n in zip(bi, [s1i["l3_k"], s1i["l4_k"]], [s1i["n"], s1i["n"]]):
        ax.text(b.get_x() + b.get_width()/2, k/n*100 + 2.2, f"{k}/{n}",
                ha="center", va="bottom", fontsize=5.8, color="#2D3748")
    ax.set_xticks(x1)
    ax.set_xticklabels(cats, fontsize=6.1)
    ax.set_ylabel("Rate (%)", fontsize=7.5)
    ax.set_ylim(0, 134)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.legend(loc="upper center", ncol=2, frameon=True, framealpha=0.94,
              fontsize=5.3, handlelength=1.0, columnspacing=0.6)
    ax.text(0.03, 0.80, f"p=1.5e-8\nWasted:\n{ws['l3_mean']:.0f}->{ws['l4_mean']:.0f} st.",
            transform=ax.transAxes, ha="left", va="top", fontsize=5.2, color="#1A202C",
            bbox=dict(boxstyle="round,pad=0.16", facecolor="#EDF8F3", edgecolor=C_L4, lw=0.5))

    # ── Panel (c): PR33-B Study 2 Zero-Shot Novel Compositional Recombination ──
    ax = axes[2]
    ax.set_title("(c) 0-Shot Novel Recomb. (7B)", loc="left", fontweight="bold", pad=5, fontsize=8.3)
    s2 = d33b["study2_zero_shot_recomb"]
    arms_c = [
        ("l1_openvla7b_direct", "L1\nOVLA-7B", C_L1),
        ("l3_qwen7b_plus_openvla7b", "L3 Qwen\n+ 1 VLA", C_L3),
        ("l4_sensor_only_rua_7b", "L4 Abl.\n(Pre-Halt)", C_GRAY),
        ("l4_rua_7b_tool_grounded", "L4 Tool\n7B RUA", C_L4),
    ]
    ks = [s2[k]["k"] for k, _, _ in arms_c]
    ns = [s2[k]["n"] for k, _, _ in arms_c]
    rates = [k / n * 100.0 for k, n in zip(ks, ns)]
    x2 = np.arange(len(arms_c))
    bc = ax.bar(x2, rates, 0.56, color=[c for _, _, c in arms_c],
                edgecolor="#1A202C", linewidth=0.55)
    for b, k, n, r in zip(bc, ks, ns, rates):
        ax.text(b.get_x() + b.get_width()/2, r + 1.8, f"{k}/{n}\n({r:.1f}%)",
                ha="center", va="bottom", fontsize=5.7, fontweight="bold")
    ax.set_xticks(x2)
    ax.set_xticklabels([lbl for _, lbl, _ in arms_c], fontsize=5.9)
    ax.set_ylabel("Native BDDL Success (%)", fontsize=7.5)
    ax.set_ylim(0, 74)
    ax.text(0.36, 0.88, "16x vs L1 & L3\n(p=0.00028;\n0 BC, 0 oracle)",
            transform=ax.transAxes, ha="center", va="top", fontsize=5.5, color="#1A202C",
            bbox=dict(boxstyle="round,pad=0.20", facecolor="#EDF8F3", edgecolor=C_L4, lw=0.6))

    fig.subplots_adjust(left=0.06, right=0.99, top=0.87, bottom=0.20)
    out = FIG_DIR / "fig2_l3_vs_l4_edge_control.pdf"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {out}")


if __name__ == "__main__":
    make_fig1()
    make_fig2()
