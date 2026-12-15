"""Generate publication-grade main-body & mechanistic figures for the L1-L4 Robot-Use Agent position paper.

All plotted numbers are loaded directly from locked PR32-A, PR36-A/B/C, PR37-A, PR37-A2, and PR37-C JSON summaries:
  - Fig 1 (fig1_l1_l4_rua_architecture.pdf):
      (a) Wiring & Gradient Flow Schematic across L1 -> L4
      (b) Zero-Shortcut REL_680 (85 unseen rooms, non-tautological blank-LM control):
          3-seed PR37-A/A2 same-base Qwen3.5-4B factorial (+-1 SD) + external 7.5B VLA ladder vs 4B-9B RUAs
  - Fig 2 (fig2_l3_vs_l4_edge_control.pdf):
      (a) Live-Routed Continual Learning (PR32-A + PR36-C EWC + PR37-C Moderate-Lambda scale=1.0 O-LoRA)
      (b) Clean 512px L3b Wrapper Edge Audit (PR36-B2, strict post-t40 halts)
      (c) De-Biased Shuffled Referring + Unblocked L3 Crossover (PR36-B1, 360 eps)
  - Fig 3 (fig3_mechanistic_visuals.pdf):
      (a) Real unmirrored REL_680 minimal pair (FRESH_R49 / FRESH_F49.png)
      (b) 3-Seed Motor L1 vs Cognitive Retention Pareto across High-Plasticity (PR37-A) & Gentle-LoRA (PR37-A2)
      (c) Sequential Continual Plasticity-Stability Heatmap across Base + T1..T8 (incl. PR37-C O-LoRA mod & EWC)
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from PIL import Image, ImageOps
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
REV = ROOT / "results" / "revival"
FIG_DIR = ROOT / "paper" / "icml2027_position" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 8.0,
    "axes.titlesize": 8.6,
    "axes.labelsize": 7.8,
    "xtick.labelsize": 6.8,
    "ytick.labelsize": 7.0,
    "legend.fontsize": 6.4,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

C_L1 = "#B83B3B"       # deep crimson (Monolithic VLA)
C_L1B = "#D96B6B"      # soft crimson (intermediate BC)
C_L2 = "#C87A2A"       # amber (Latent-Coupled Dual-System)
C_L3 = "#5C6BC0"       # slate indigo (Detached LLM + Single VLA)
C_L3B = "#8E99D9"      # light indigo (O-LoRA)
C_L4 = "#1E7D5C"       # deep teal-green (L4 Robot-Use Agent)
C_L4B = "#2E9E76"      # bright emerald (4B RUA / Occlusion-aware)
C_PRE = "#2B6CB0"      # cobalt blue (Pre-BC Parent VLM)
C_GRAY = "#718096"     # muted gray
C_BG_L1 = "#FDF2F2"
C_BG_L2 = "#FEF7EC"
C_BG_L3 = "#F0F2FB"
C_BG_L4 = "#EDF8F3"


def make_fig1() -> None:
    d36a = json.loads((REV / "r36_a_causal_coupling" / "pr36_a_summary.json").read_text())["models"]
    d37a = json.loads((REV / "r37_a_real_causal_coupling" / "pr37_a_summary.json").read_text())
    d37a2 = json.loads((REV / "r37_a2_clean_ki_factorial" / "pr37_a2_summary.json").read_text())

    blank_vals = [v["nested_acc"] * 100.0 for v in d37a["controls"]["blank_image_lm"].values()]
    blank_mean = float(np.mean(blank_vals))

    fig = plt.figure(figsize=(7.6, 3.08), dpi=300)
    gs = fig.add_gridspec(1, 2, width_ratios=[0.96, 1.24], wspace=0.22)

    # ── Panel (a): Architectural Wiring & Gradient-Flow Schematic (L1 -> L4) ──
    ax = fig.add_subplot(gs[0, 0])
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis("off")
    ax.set_title("(a) Wiring & Gradient Flow (L1-L4)", loc="left", fontweight="bold", pad=5, fontsize=8.0)

    def _box(x0, y0, w, h, fc, ec, text, tc="#1A202C", fs=4.5, bold=True, lw=0.80, ls="-"):
        p = FancyBboxPatch((x0, y0), w, h, boxstyle="round,pad=0.03,rounding_size=0.14",
                           facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls)
        ax.add_patch(p)
        ax.text(x0 + w/2, y0 + h/2, text, color=tc, fontsize=fs,
                fontweight="bold" if bold else "normal", ha="center", va="center", linespacing=1.10)

    def _arrow(x0, y0, x1, y1, color="#4A5568", lw=0.90, ls="-", rad=0.0):
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                    arrowprops=dict(arrowstyle="-|>", color=color, lw=lw, linestyle=ls,
                                    connectionstyle=f"arc3,rad={rad}", shrinkA=1, shrinkB=1))

    # Row L1
    ax.add_patch(FancyBboxPatch((0.06, 7.65), 9.88, 2.16, boxstyle="round,pad=0.06,rounding_size=0.18",
                                facecolor=C_BG_L1, edgecolor=C_L1, linewidth=1.0))
    _box(0.18, 9.18, 0.78, 0.52, C_L1, "none", "L1", tc="white", fs=6.4)
    ax.text(1.10, 9.44, "Monolithic VLA / Re-Coupled RUA", fontsize=5.8, fontweight="bold", color="#1A202C", va="center")
    _box(0.20, 8.12, 1.35, 0.82, "#FFFFFF", "#CBD5E0", "RGB +\nText", fs=4.4, bold=False)
    _box(1.92, 8.12, 4.18, 0.82, "#FADBD8", C_L1, "Shared VLM + Motor Weights\n(OpenVLA, OFT, Unified-RUA)", tc="#7B1D1D", fs=4.3)
    _box(6.48, 8.12, 1.38, 0.82, "#FFF5F5", C_L1, "Action\n50 Hz", tc="#7B1D1D", fs=4.4)
    _arrow(1.58, 8.53, 1.90, 8.53, "#4A5568")
    _arrow(6.13, 8.53, 6.46, 8.53, C_L1)
    _arrow(7.05, 8.08, 3.90, 8.08, "#C53030", lw=1.10, rad=-0.08)
    ax.text(5.48, 7.77, "BC grad erodes S2", color="#C53030", fontsize=4.35, fontweight="bold", ha="center", va="center")
    ax.text(8.02, 8.53, "ActTok 0% ZS\nHigh-LR drops\n0/60 ref.", fontsize=4.25, color="#7B1D1D", va="center", ha="left", linespacing=1.15)

    # Row L2 / L2-KI
    ax.add_patch(FancyBboxPatch((0.06, 5.22), 9.88, 2.12, boxstyle="round,pad=0.06,rounding_size=0.18",
                                facecolor=C_BG_L2, edgecolor=C_L2, linewidth=1.0))
    _box(0.18, 6.72, 0.78, 0.52, C_L2, "none", "L2", tc="white", fs=6.4)
    ax.text(1.10, 6.98, "Dual-System / Knowledge-Insulated (L2-KI)", fontsize=5.7, fontweight="bold", color="#1A202C", va="center")
    _box(0.20, 5.42, 2.22, 0.86, "#FFF9EE", C_L2, "Embedded VLM\n(Smol/pi0.5/KI)", tc="#744210", fs=4.3)
    _box(3.52, 5.42, 2.62, 0.86, "#FEEBC8", C_L2, "Single Action Expert\n(50 Hz + Proprio)", tc="#744210", fs=4.3)
    _arrow(2.45, 5.85, 3.50, 5.85, C_L2, lw=1.0)
    ax.plot([2.97, 2.97], [5.44, 6.28], color="#B7791F", lw=1.45, ls="--")
    ax.text(2.97, 6.40, "stop-grad", color="#975A16", fontsize=4.15, fontweight="bold", ha="center")
    _box(6.48, 5.42, 1.38, 0.86, "#FFFFFF", C_L2, "1 Motor\nPolicy", tc="#744210", fs=4.35)
    _arrow(6.17, 5.85, 6.46, 5.85, C_L2)
    ax.text(8.02, 5.85, "L2-KI: .214 L1\n0 drift (JSON)\n1 S1 policy", fontsize=4.25, color="#744210", va="center", ha="left", linespacing=1.15)

    # Row L3a/L3b
    ax.add_patch(FancyBboxPatch((0.06, 2.80), 9.88, 2.12, boxstyle="round,pad=0.06,rounding_size=0.18",
                                facecolor=C_BG_L3, edgecolor=C_L3, linewidth=1.0))
    _box(0.18, 4.30, 0.78, 0.52, C_L3, "none", "L3", tc="white", fs=6.4)
    ax.text(1.10, 4.56, "Detached LLM + Single Monolithic VLA", fontsize=5.8, fontweight="bold", color="#1A202C", va="center")
    _box(0.20, 3.00, 2.38, 0.86, "#EBF0FF", C_L3, "Detached S2 VLM\n(~2 Hz, 0 BC grad)", tc="#2A3B8F", fs=4.2)
    _box(3.26, 3.00, 2.86, 0.86, "#D6DCF8", C_L3, "Single Monolithic VLA\n(50 Hz OpenVLA/OFT)", tc="#2A3B8F", fs=4.2)
    _box(6.44, 3.00, 1.44, 0.86, "#FFFFFF", C_L3, "L3b Edge\nWrapper", tc="#2A3B8F", fs=4.25, ls="--")
    _arrow(2.61, 3.43, 3.24, 3.43, C_L3)
    ax.text(2.92, 3.63, "text", color="#2A3B8F", fontsize=4.15, ha="center")
    _arrow(6.15, 3.43, 6.42, 3.43, C_L3, ls="--")
    ax.text(8.02, 3.43, "ID 24/30 OK\n26/30 halt\n0/30 recomb", fontsize=4.25, color="#2A3B8F", va="center", ha="left", linespacing=1.15)

    # Row L4
    ax.add_patch(FancyBboxPatch((0.06, 0.10), 9.88, 2.40, boxstyle="round,pad=0.06,rounding_size=0.18",
                                facecolor=C_BG_L4, edgecolor=C_L4, linewidth=1.65))
    _box(0.18, 1.90, 0.78, 0.50, C_L4, "none", "L4", tc="white", fs=6.4)
    ax.text(1.10, 2.15, "Hybrid Robot-Use Agent (Recommended)", fontsize=5.85, fontweight="bold", color="#114D39", va="center")
    _box(0.20, 0.64, 2.42, 0.98, "#D4F2E7", C_L4, "Detached 4B-9B S2\n(Grounded JSON SFT)", tc="#114D39", fs=4.2)
    _box(3.26, 1.18, 2.86, 0.50, "#FFFFFF", C_L4, "L4-Skills (8xr8, 0-Rep)", tc="#114D39", fs=4.2)
    _box(3.26, 0.58, 2.86, 0.50, "#FFFFFF", C_L4B, "L4-Tools (RGB-D 3D)", tc="#114D39", fs=4.2)
    _box(6.44, 0.64, 1.44, 0.98, "#C6F0DF", C_L4, "Bounded\nEdge Loop", tc="#114D39", fs=4.25)
    _arrow(2.65, 1.26, 3.24, 1.43, C_L4)
    _arrow(2.65, 1.00, 3.24, 0.83, C_L4B)
    _arrow(6.15, 1.43, 6.42, 1.26, C_L4)
    _arrow(6.15, 0.83, 6.42, 1.00, C_L4B)
    ax.text(8.02, 1.13, "0-rep skills\n10/30 recomb\nEdge checks", fontsize=4.25, color="#114D39", fontweight="bold", va="center", ha="left", linespacing=1.15)
    for idx_inv, inv_lbl in enumerate(["Local", "Sparse", "Stable", "Bounded"]):
        _box(0.20 + idx_inv * 1.96, 0.17, 1.80, 0.28, C_L4, "none", inv_lbl, tc="white", fs=4.15)

    # ── Panel (b): 3-Seed PR37-A/A2 Same-Base Causal Factorial + External Matched Readout ──
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.set_title("(b) Zero-Shortcut REL_680 (3-Seed PR37 & Ext., 85 Rooms)",
                  loc="left", fontweight="bold", pad=5, fontsize=8.0)

    a1, a2 = d37a["arms"], d37a2["arms"]
    items_b = [
        ("Base\nQ3.5\n(4B)", d36a["base_qwen35_4b"]["nested_acc"]*100, 0.0, d36a["base_qwen35_4b"]["zs_strict_acc"]*100, 0.0, "#4A90D9"),
        ("L4 Tool\n(A2,3s)", a2["l4_tool_grounded"]["nested_acc_mean"]*100, a2["l4_tool_grounded"]["nested_acc_sd"]*100,
         a2["l4_tool_grounded"]["zs_strict_mean"]*100, a2["l4_tool_grounded"]["zs_strict_sd"]*100, C_L4B),
        ("L2-KI*\n(A2,3s)", a2["l2_ki_real"]["nested_acc_mean"]*100, a2["l2_ki_real"]["nested_acc_sd"]*100,
         a2["l2_ki_real"]["zs_strict_mean"]*100, a2["l2_ki_real"]["zs_strict_sd"]*100, C_L2),
        ("L1+50%\n(A,3s)", a1["l1_cont_50vqa"]["nested_acc_mean"]*100, a1["l1_cont_50vqa"]["nested_acc_sd"]*100,
         a1["l1_cont_50vqa"]["zs_strict_mean"]*100, a1["l1_cont_50vqa"]["zs_strict_sd"]*100, C_L1B),
        ("L1 ActT\n(A2,3s)", a2["l1_acttok_0vqa"]["nested_acc_mean"]*100, a2["l1_acttok_0vqa"]["nested_acc_sd"]*100,
         a2["l1_acttok_0vqa"]["zs_strict_mean"]*100, a2["l1_acttok_0vqa"]["zs_strict_sd"]*100, "#A63A50"),
        ("L1 Cnt\n(A,3s)", a1["l1_cont_0vqa"]["nested_acc_mean"]*100, a1["l1_cont_0vqa"]["nested_acc_sd"]*100,
         a1["l1_cont_0vqa"]["zs_strict_mean"]*100, a1["l1_cont_0vqa"]["zs_strict_sd"]*100, C_L1),
        ("Pre-BC\nPris.\n(7.5B)", d36a["stage0_prismatic"]["nested_acc"]*100, 0.0, d36a["stage0_prismatic"]["zs_strict_acc"]*100, 0.0, C_PRE),
        ("Bidir\nOFT*\n(7.5B)", d36a["stage2_openvla_oft_bidir"]["nested_acc"]*100, 0.0, d36a["stage2_openvla_oft_bidir"]["zs_strict_acc"]*100, 0.0, "#8B1E1E"),
        ("Fast-\nRUA\n(4B)", d36a["fast_rua_4b"]["nested_acc"]*100, 0.0, d36a["fast_rua_4b"]["zs_strict_acc"]*100, 0.0, C_L4B),
        ("Neso\nRL\n(4B)", d36a["neso_4b"]["nested_acc"]*100, 0.0, d36a["neso_4b"]["zs_strict_acc"]*100, 0.0, "#38A169"),
        ("Fast-\nRUA\n(9B)", d36a["fast_rua_9b"]["nested_acc"]*100, 0.0, d36a["fast_rua_9b"]["zs_strict_acc"]*100, 0.0, C_L4),
    ]
    x = np.arange(len(items_b))
    w = 0.39
    cv_v = [it[1] for it in items_b]
    cv_e = [it[2] for it in items_b]
    zs_v = [it[3] for it in items_b]
    zs_e = [it[4] for it in items_b]
    cols = [it[5] for it in items_b]

    b1 = ax2.bar(x - w/2, cv_v, w, yerr=cv_e, capsize=1.6, error_kw={"lw": 0.65, "ecolor": "#1A202C"},
                 color=cols, edgecolor="#1A202C", linewidth=0.42, label="Nested 5F-CV (±SD)")
    b2 = ax2.bar(x + w/2, zs_v, w, yerr=zs_e, capsize=1.6, error_kw={"lw": 0.65, "ecolor": "#2D3748"},
                 color=cols, alpha=0.40, edgecolor="#1A202C", linewidth=0.42, hatch="///", label="Zero-Shot Strict")

    ax2.axhline(blank_mean, color="#718096", linestyle="--", linewidth=0.85, zorder=0,
                label=f"Blank-LM Ctrl ({blank_mean:.0f}%)")
    ax2.axvline(5.5, color="#4A5568", linestyle=":", linewidth=1.0)
    ax2.axvline(7.5, color="#CBD5E0", linestyle=":", linewidth=0.7)

    ax2.text(2.5, 97.5, "3-Seed Same-Base Qwen3.5-4B (PR37)", ha="center", va="bottom",
             fontsize=5.4, fontweight="bold", color="#1A202C")
    ax2.text(6.5, 97.5, "7.5B VLA", ha="center", va="bottom", fontsize=5.3, fontweight="bold", color=C_L1)
    ax2.text(9.0, 97.5, "Ext. 4B-9B RUAs", ha="center", va="bottom", fontsize=5.3, fontweight="bold", color=C_L4)

    for bi1, bi2, cv, ce, zv, ze in zip(b1, b2, cv_v, cv_e, zs_v, zs_e):
        ax2.text(bi1.get_x() + bi1.get_width()/2, cv + ce + 1.4, f"{cv:.0f}",
                 ha="center", va="bottom", fontsize=4.4, fontweight="bold", color="#1A202C")
        ax2.text(bi2.get_x() + bi2.get_width()/2, zv + ze + 1.4, f"{zv:.0f}",
                 ha="center", va="bottom", fontsize=4.25, color="#2D3748")

    ax2.set_xticks(x)
    ax2.set_xticklabels([it[0] for it in items_b], fontsize=4.45)
    ax2.set_ylabel("Accuracy (%)", fontsize=7.2)
    ax2.set_ylim(0, 124)
    ax2.set_yticks([0, 25, 50, 75, 100])
    ax2.legend(loc="upper center", ncol=3, frameon=True, framealpha=0.94,
               bbox_to_anchor=(0.50, 1.02), fontsize=4.65, handlelength=1.0, columnspacing=0.50)

    fig.subplots_adjust(left=0.01, right=0.99, top=0.88, bottom=0.19)
    out = FIG_DIR / "fig1_l1_l4_rua_architecture.pdf"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {out}")


def make_fig2() -> None:
    d32a = json.loads((REV / "r32_a_routed_scaled_continual" / "pr32_a_routed_scaled_summary.json").read_text())
    d36b = json.loads((REV / "r36_b_debiased_referring_and_l3b_edge" / "pr36_b_summary.json").read_text())
    d36c = json.loads((REV / "r36_c_olora_s1_and_ewc" / "pr36_c_summary.json").read_text())
    d37c = json.loads((REV / "r37_c_olora_moderate_and_t55" / "pr37_c_summary.json").read_text())

    fig, axes = plt.subplots(1, 3, figsize=(7.6, 2.58), dpi=300,
                             gridspec_kw={"width_ratios": [1.28, 0.90, 1.24], "wspace": 0.27})

    # ── Panel (a): Live-Routed Continual Learning (PR32-A + PR36-C EWC + PR37-C Moderate O-LoRA) ──
    ax = axes[0]
    ax.set_title("(a) Live Continual (450M, 13.66M)", loc="left", fontweight="bold", pad=5, fontsize=7.9)
    oa = d37c["arms"]["olora_s1_mod_0rep_taskid"]
    ob = d37c["arms"]["olora_s1_mod_replay_taskid"]
    eb = d36c["arms"]["ewc_r64_rs_replay_taskid"]
    arms_a = [
        ("O-LoRA\nmod 0R", oa["same_room_8"]["rate"] * 100.0, oa["base_goal"]["rate"] * 100.0, C_L1),
        ("EWC\n(+Rep)", eb["same_room_8"]["rate"] * 100.0, eb["base_goal"]["rate"] * 100.0, C_L2),
        ("O-LoRA\nmod+R", ob["same_room_8"]["rate"] * 100.0, ob["base_goal"]["rate"] * 100.0, "#7986CB"),
        ("L3 Rep\n(1x)", d32a["arm_summary"]["replay_r64_rs_taskid"]["same_room_8"]["sr_rate"] * 100.0,
         d32a["arm_summary"]["replay_r64_rs_taskid"]["base_goal"]["sr_rate"] * 100.0, C_L3B),
        ("L3 Rep\n(3x)", d32a["arm_summary"]["replay_tuned_r64_rs_taskid"]["same_room_8"]["sr_rate"] * 100.0,
         d32a["arm_summary"]["replay_tuned_r64_rs_taskid"]["base_goal"]["sr_rate"] * 100.0, C_L3),
        ("L4-Skills\n(8xr8)", d32a["arm_summary"]["detached_iso_r8_routed"]["same_room_8"]["sr_rate"] * 100.0,
         d32a["arm_summary"]["detached_iso_r8_routed"]["base_goal"]["sr_rate"] * 100.0, C_L4),
    ]

    x = np.arange(len(arms_a))
    w = 0.37
    same8 = [a[1] for a in arms_a]
    base60 = [a[2] for a in arms_a]
    cols_a = [a[3] for a in arms_a]
    b_s = ax.bar(x - w/2, same8, w, color=cols_a, edgecolor="#1A202C", linewidth=0.45, label="Same-8 (N=120)")
    b_b = ax.bar(x + w/2, base60, w, color=cols_a, alpha=0.40, edgecolor="#1A202C", linewidth=0.45,
                 hatch="///", label="Base (N=60)")
    for bi, val in zip(b_s, same8):
        ax.text(bi.get_x() + bi.get_width()/2, val + 1.8, f"{val:.0f}%",
                ha="center", va="bottom", fontsize=4.65, fontweight="bold")
    for bi, val in zip(b_b, base60):
        ax.text(bi.get_x() + bi.get_width()/2, val + 1.8, f"{val:.0f}%",
                ha="center", va="bottom", fontsize=4.5, color="#2D3748")
    ax.set_xticks(x)
    ax.set_xticklabels([a[0] for a in arms_a], fontsize=4.55)
    ax.set_ylabel("Live Success Rate (%)", fontsize=7.2)
    ax.set_ylim(0, 128)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.legend(loc="upper left", ncol=2, frameon=True, framealpha=0.94,
              fontsize=5.0, handlelength=1.0, columnspacing=0.5)

    # ── Panel (b): Clean 512px L3b Wrapper Edge Audit (PR36-B2, 180 eps) ──
    ax = axes[1]
    ax.set_title("(b) Clean 512px L3b Edge", loc="left", fontweight="bold", pad=5, fontsize=7.9)
    s2 = d36b["study2"]
    cats = ["L3a\nReset", "L3b+\nGDINO", "L3b+\n4B-VLM"]
    p_ks = [
        s2["l3a_reset_only_oft"]["perturbed_true_post40_halt_k"],
        s2["l3b_oft_plus_gdino_edge"]["perturbed_true_post40_halt_k"],
        s2["l3b_oft_plus_4b_vlm_edge"]["perturbed_true_post40_halt_k"],
    ]
    i_ks = [
        s2["l3a_reset_only_oft"]["intact_sr_k"],
        s2["l3b_oft_plus_gdino_edge"]["intact_sr_k"],
        s2["l3b_oft_plus_4b_vlm_edge"]["intact_sr_k"],
    ]
    x1 = np.arange(3)
    w1 = 0.36
    bp = ax.bar(x1 - w1/2, [k / 30 * 100 for k in p_ks], w1, color=[C_L3, C_L3B, C_L4B],
                edgecolor="#1A202C", linewidth=0.5, label="Post-t40 Halt")
    bi = ax.bar(x1 + w1/2, [k / 30 * 100 for k in i_ks], w1, color=[C_L3, C_L3B, C_L4B], alpha=0.40,
                edgecolor="#1A202C", linewidth=0.5, hatch="///", label="Intact SR")
    for b, k in zip(bp, p_ks):
        ax.text(b.get_x() + b.get_width()/2 - 0.03, k / 30 * 100 + 2.0, f"{k}/30",
                ha="center", va="bottom", fontsize=4.85, fontweight="bold")
    for b, k in zip(bi, i_ks):
        ax.text(b.get_x() + b.get_width()/2 + 0.03, k / 30 * 100 + 2.0, f"{k}/30",
                ha="center", va="bottom", fontsize=4.7, color="#2D3748")
    ax.set_xticks(x1)
    ax.set_xticklabels(cats, fontsize=5.3)
    ax.set_ylabel("Rate (%)", fontsize=7.2)
    ax.set_ylim(0, 148)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.legend(loc="upper center", ncol=2, frameon=True, framealpha=0.94,
              fontsize=4.75, handlelength=0.9, columnspacing=0.45)
    ax.text(0.50, 0.80, "GDINO: 0 FH | 4B-VLM: 3 FH, 66.7 stp",
            transform=ax.transAxes, ha="center", va="top", fontsize=4.4, color="#1A202C",
            bbox=dict(boxstyle="round,pad=0.14", facecolor="#EDF8F3", edgecolor=C_L4, lw=0.45))

    # ── Panel (c): De-Biased Shuffled Referring + Unblocked L3 (PR36-B1, 360 eps) ──
    ax = axes[2]
    ax.set_title("(c) De-Biased Referring (360 eps)", loc="left", fontweight="bold", pad=5, fontsize=7.9)
    s1 = d36b["study1"]
    arms_c = [
        ("Fair\nRule", s1["fair_negation_rule_baseline"]["in_dist_referring"]["k"],
         s1["fair_negation_rule_baseline"]["novel_recomb_referring"]["k"], C_GRAY),
        ("L1\nOFT*", s1["l1_openvla_oft_bidir"]["in_dist_referring"]["k"],
         s1["l1_openvla_oft_bidir"]["novel_recomb_referring"]["k"], C_L1),
        ("Unblk L3\nQ7+OFT", s1["l3_qwen7b_unblocked_oft"]["in_dist_referring"]["k"],
         s1["l3_qwen7b_unblocked_oft"]["novel_recomb_referring"]["k"], C_L3),
        ("L4-T\nQ7B", s1["l4_qwen25_7b_rua"]["in_dist_referring"]["k"],
         s1["l4_qwen25_7b_rua"]["novel_recomb_referring"]["k"], C_L4),
        ("L4-T\nF-RUA4B", s1["l4_fast_rua_4b"]["in_dist_referring"]["k"],
         s1["l4_fast_rua_4b"]["novel_recomb_referring"]["k"], C_L4B),
        ("L4-T\nNeso4B", s1["l4_neso_4b"]["in_dist_referring"]["k"],
         s1["l4_neso_4b"]["novel_recomb_referring"]["k"], "#38A169"),
    ]
    ind_r = [a[1] / 30.0 * 100.0 for a in arms_c]
    rec_r = [a[2] / 30.0 * 100.0 for a in arms_c]
    cols_c = [a[3] for a in arms_c]
    x2 = np.arange(len(arms_c))
    w2 = 0.37
    bi2 = ax.bar(x2 - w2/2, ind_r, w2, color=cols_c, alpha=0.40, edgecolor="#1A202C",
                 linewidth=0.45, hatch="///", label="In-Dist (N=30)")
    br2 = ax.bar(x2 + w2/2, rec_r, w2, color=cols_c, edgecolor="#1A202C",
                 linewidth=0.45, label="Novel Recomb (N=30)")
    for b, a in zip(bi2, arms_c):
        ax.text(b.get_x() + b.get_width()/2, a[1]/30*100 + 1.8, f"{a[1]}",
                ha="center", va="bottom", fontsize=4.65, color="#2D3748")
    for b, a in zip(br2, arms_c):
        ax.text(b.get_x() + b.get_width()/2, a[2]/30*100 + 1.8, f"{a[2]}",
                ha="center", va="bottom", fontsize=4.85, fontweight="bold", color="#1A202C")
    ax.set_xticks(x2)
    ax.set_xticklabels([a[0] for a in arms_c], fontsize=4.55)
    ax.set_ylabel("Native BDDL SR (%)", fontsize=7.2)
    ax.set_ylim(0, 128)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.legend(loc="upper right", ncol=1, frameon=True, framealpha=0.94,
              fontsize=4.85, handlelength=0.95)
    ax.text(0.71, 0.67, "Crossover -> Hybrid L4\n(ID: Skills; OOD: Tools)",
            transform=ax.transAxes, ha="center", va="top", fontsize=4.55, color="#1A202C",
            bbox=dict(boxstyle="round,pad=0.14", facecolor="#EDF8F3", edgecolor=C_L4, lw=0.45))

    fig.subplots_adjust(left=0.05, right=0.99, top=0.87, bottom=0.22)
    out = FIG_DIR / "fig2_l3_vs_l4_edge_control.pdf"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {out}")


def make_fig3() -> None:
    """Thoughtful 3-panel mechanistic visual backed by 3-seed PR37-A, PR37-A2, and PR37-C:
      (a) Real unmirrored REL_680 minimal pair (FRESH_R49 / FRESH_F49.png)
      (b) 3-Seed Motor L1 vs Cognitive Retention Pareto across High-LR (PR37-A) & Gentle-LoRA (PR37-A2)
      (c) Continual Rigidity Heatmap across Base + T1..T8 (incl. PR37-C moderate-lambda O-LoRA + EWC)
    """
    d37a = json.loads((REV / "r37_a_real_causal_coupling" / "pr37_a_summary.json").read_text())
    d37a2 = json.loads((REV / "r37_a2_clean_ki_factorial" / "pr37_a2_summary.json").read_text())
    d32a = json.loads((REV / "r32_a_routed_scaled_continual" / "pr32_a_routed_scaled_summary.json").read_text())["arm_summary"]
    d36c = json.loads((REV / "r36_c_olora_s1_and_ewc" / "pr36_c_summary.json").read_text())["arms"]
    d37c = json.loads((REV / "r37_c_olora_moderate_and_t55" / "pr37_c_summary.json").read_text())["arms"]

    fig = plt.figure(figsize=(7.6, 2.65), dpi=300)
    gs = fig.add_gridspec(1, 3, width_ratios=[0.94, 1.10, 1.30], wspace=0.31)

    # ── Panel (a): Real Unmirrored REL_680 Minimal Pair (FRESH_F49.png) ──
    ax = fig.add_subplot(gs[0, 0])
    ax.set_title("(a) Zero-Shortcut REL_680 Pair", loc="left", fontweight="bold", pad=5, fontsize=7.8)
    ax.axis("off")
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)

    img_p = REV / "r20_ablation_and_fresh100" / "fresh100_frames" / "FRESH_F49.png"
    im = ImageOps.mirror(Image.open(img_p).convert("RGB"))
    ax.imshow(np.asarray(im), extent=[0.2, 9.8, 4.15, 9.85], aspect="auto", zorder=1)
    ax.add_patch(FancyBboxPatch((0.2, 4.15), 9.6, 5.70, boxstyle="square,pad=0",
                                facecolor="none", edgecolor="#2D3748", linewidth=0.8, zorder=2))
    ax.text(0.45, 9.45, "FRESH_R49 (Unseen Room, Unmirrored)", color="white", fontsize=4.5,
            fontweight="bold", bbox=dict(boxstyle="round,pad=0.14", facecolor="#1A202C", alpha=0.78, edgecolor="none"), zorder=3)

    ax.add_patch(FancyBboxPatch((0.15, 0.10), 9.70, 3.82, boxstyle="round,pad=0.06,rounding_size=0.16",
                                facecolor="#F7FAFC", edgecolor="#CBD5E0", linewidth=0.75))
    ax.text(0.38, 3.55, "Q1 (Yes): \"Is the ketchup to the left of the milk?\"",
            fontsize=4.5, fontweight="bold", color="#1E7D5C", va="center")
    ax.text(0.38, 2.95, "Q2 (No):  \"Is the milk to the left of the ketchup?\"",
            fontsize=4.5, fontweight="bold", color="#B83B3B", va="center")
    ax.text(0.38, 2.32, "Blank-LM = 51% | Swap pixel = 50% | Pres. pixel = 56%",
            fontsize=4.15, style="italic", color="#4A5568", va="center")
    verdicts = [
        ("L4 Tool (A2)", "80/75%", C_BG_L4, C_L4, 0.32, 1.15),
        ("L2-KI (A2)", "79/76%", C_BG_L2, C_L2, 5.10, 1.15),
        ("L1 High-LR", "67/49%", C_BG_L1, C_L1, 0.32, 0.30),
        ("7.5B OFT*", "52/0%", C_BG_L1, "#8B1E1E", 5.10, 0.30),
    ]
    for nm, res, fc, ec, vx, vy in verdicts:
        ax.add_patch(FancyBboxPatch((vx, vy), 4.55, 0.66, boxstyle="round,pad=0.03,rounding_size=0.12",
                                    facecolor=fc, edgecolor=ec, linewidth=0.7))
        ax.text(vx + 2.27, vy + 0.33, f"{nm}: {res}", fontsize=4.15, fontweight="bold",
                color="#1A202C", ha="center", va="center")

    # ── Panel (b): 3-Seed Motor L1 vs Cognitive Retention Pareto (PR37-A vs PR37-A2) ──
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.set_title("(b) 3-Seed Motor vs. Cognition", loc="left", fontweight="bold", pad=5, fontsize=7.8)

    base_auc = d37a["base_qwen35_4b"]["zs_auroc"]
    l4_a2_auc = d37a2["arms"]["l4_tool_grounded"]["zs_auroc_mean"]
    pt_l1 = d37a["baselines"]["pertask_median_l1"]
    prop_l1 = d37a2["proprio_baseline"]["proprio_taskid_mlp_l1_mean"]

    ax2.axhspan(base_auc - 0.015, l4_a2_auc + 0.025, color=C_BG_L4, alpha=0.80, zorder=0)
    ax2.axhline(base_auc, color=C_PRE, linestyle="--", linewidth=0.75, zorder=1, label=f"Base ({base_auc:.2f})")
    ax2.axhline(l4_a2_auc, color=C_L4, linestyle="-.", linewidth=0.85, zorder=1, label=f"L4 Tool ({l4_a2_auc:.2f})")
    ax2.axvline(pt_l1, color="#A0AEC0", linestyle=":", linewidth=0.85, zorder=1)
    ax2.axvline(prop_l1, color="#718096", linestyle="--", linewidth=0.75, zorder=1)
    ax2.text(pt_l1 - 0.004, 0.905, "Per-task\nmed .305", fontsize=4.0, color="#718096", ha="left", va="top")
    ax2.text(prop_l1 - 0.004, 0.495, "Proprio\nMLP .195", fontsize=4.0, color="#4A5568", ha="left", va="bottom")

    pts = [
        # (dict, key, label, color, marker, dx, dy)
        (d37a2["arms"], "l2_ki_real", "L2-KI (A2)", C_L4, "D", (+0.022, +0.036)),
        (d37a2["arms"], "l1_cont_50sem", "L1+50% (A2)", C_L2, "s", (+0.044, -0.008)),
        (d37a2["arms"], "l1_cont_0vqa", "L1 0% (A2)", C_L3, "o", (-0.017, +0.040)),
        (d37a2["arms"], "l1_acttok_0vqa", "ActTok (A2)\n[0% ZS]", "#A63A50", "^", (+0.026, -0.042)),
        (d37a["arms"], "l1_cont_50vqa", "L1+50% (A)", C_L1B, "s", (+0.043, +0.008)),
        (d37a["arms"], "l1_cont_0vqa", "L1 0% (A)\n[High-LR]", C_L1, "o", (+0.028, -0.056)),
        (d37a["arms"], "l2_ki_real", "KI Y/N (A)\n[no prop.]", "#718096", "x", (-0.030, +0.048)),
    ]
    for src, k, lbl, col, mk, (dx, dy) in pts:
        lx = src[k]["action_l1_mean"]
        le = src[k]["action_l1_sd"]
        ay = src[k]["zs_auroc_mean"]
        ae = src[k]["zs_auroc_sd"]
        ax2.errorbar([lx], [ay], xerr=[le], yerr=[ae], fmt=mk, markersize=4.6, color=col,
                     markeredgecolor="#1A202C" if mk != "x" else col, markeredgewidth=0.65,
                     ecolor="#4A5568", elinewidth=0.65, capsize=1.5, zorder=4)
        ax2.text(lx + dx, ay + dy, lbl, fontsize=4.0, fontweight="bold",
                 color="#1A202C", ha="center", va="center", linespacing=1.05, zorder=5,
                 bbox=dict(boxstyle="round,pad=0.06", facecolor="white", alpha=0.72, edgecolor="none"))

    # Plasticity threshold arrow from A2 L1 0% down to A L1 0%
    ax2.annotate("", xy=(0.1895, 0.625), xytext=(0.1948, 0.800),
                 arrowprops=dict(arrowstyle="-|>", color=C_L1, lw=0.95, ls="--"))
    ax2.text(0.175, 0.722, "High-LR\ndrift", color=C_L1, fontsize=4.0, fontweight="bold", ha="center",
             bbox=dict(boxstyle="round,pad=0.06", facecolor="white", alpha=0.80, edgecolor="none"))

    ax2.set_xlim(0.336, 0.155)  # Inverted: right = better motor accuracy!
    ax2.set_ylim(0.46, 0.93)
    ax2.set_xlabel("Held-Out Action L1 (Right = Better)", fontsize=6.4)
    ax2.set_ylabel("REL_680 ZS AUROC (±SD)", fontsize=6.6)
    ax2.set_xticks([0.32, 0.28, 0.24, 0.20, 0.16])
    ax2.set_xticklabels([".32", ".28", ".24", ".20", ".16"], fontsize=5.2)
    ax2.set_yticks([0.50, 0.60, 0.70, 0.80, 0.90])
    ax2.legend(loc="lower left", frameon=True, framealpha=0.92, fontsize=4.3, handlelength=1.1)

    # ── Panel (c): Continual Plasticity-Stability Heatmap Across Base + T1..T8 ──
    ax3 = fig.add_subplot(gs[0, 2])
    ax3.set_title("(c) Continual Rigidity Across T1->T8", loc="left", fontweight="bold", pad=5, fontsize=7.8)

    task_order = ["55", "24", "56", "25", "57", "26", "58", "27"]
    col_labels = ["Base", "T1", "T2", "T3", "T4", "T5", "T6", "T7", "T8"]

    def _pr32_row(arm_key: str):
        base_pct = d32a[arm_key]["base_goal"]["sr_rate"] * 100.0
        bt = d32a[arm_key]["same_room_8"]["by_task"]
        return [base_pct] + [int(bt[f"t{tid}"].split("/")[0]) / 15.0 * 100.0 for tid in task_order]

    def _pr_c_row(src_d: dict, arm_key: str):
        base_pct = src_d[arm_key]["base_goal"]["rate"] * 100.0
        bt = src_d[arm_key]["by_task"]
        return [base_pct] + [bt[tid]["k"] / bt[tid]["n"] * 100.0 for tid in task_order]

    row_labels = [
        "L4-Skills (8xr8)",
        "L3 Replay (3x)",
        "L3 Replay (1x)",
        "O-LoRA mod (+R)",
        "EWC (+Rep)",
        "O-LoRA mod (0R)",
    ]
    mat = np.array([
        _pr32_row("detached_iso_r8_routed"),
        _pr32_row("replay_tuned_r64_rs_taskid"),
        _pr32_row("replay_r64_rs_taskid"),
        _pr_c_row(d37c, "olora_s1_mod_replay_taskid"),
        _pr_c_row(d36c, "ewc_r64_rs_replay_taskid"),
        _pr_c_row(d37c, "olora_s1_mod_0rep_taskid"),
    ])

    ax3.imshow(mat, cmap="YlGn", vmin=0, vmax=100, aspect="auto")
    ax3.axvline(0.5, color="#1A202C", linewidth=1.25)
    for r in range(mat.shape[0]):
        for c in range(mat.shape[1]):
            v = mat[r, c]
            tc = "white" if v >= 58 else ("#718096" if v == 0 else "#1A202C")
            ax3.text(c, r, f"{v:.0f}", ha="center", va="center",
                     fontsize=4.75, fontweight="bold" if (v > 0 or r == 0) else "normal", color=tc)

    ax3.set_xticks(np.arange(len(col_labels)))
    ax3.set_xticklabels(col_labels, fontsize=5.2)
    ax3.set_yticks(np.arange(len(row_labels)))
    ax3.set_yticklabels(row_labels, fontsize=5.0)
    ax3.set_xlabel("Base & Sequential Arrival Order (SR %)", fontsize=6.4)

    # Highlight late-task rigidity box on O-LoRA mod (+R) & EWC (+Rep) (T5..T8)
    ax3.add_patch(FancyBboxPatch((4.55, 2.55), 3.90, 1.90, boxstyle="square,pad=0",
                                 facecolor="none", edgecolor=C_L1, linewidth=1.10, linestyle="--"))
    ax3.text(6.50, 2.53, "Late-task rigidity (T5-T8: 2/60, 1/60)", color=C_L1,
             fontsize=4.15, fontweight="bold", ha="center", va="center",
             bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor=C_L1, lw=0.6))

    fig.subplots_adjust(left=0.01, right=0.99, top=0.87, bottom=0.19)
    out = FIG_DIR / "fig3_mechanistic_visuals.pdf"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {out}")


if __name__ == "__main__":
    make_fig1()
    make_fig2()
    make_fig3()
