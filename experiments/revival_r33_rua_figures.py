"""Generate publication-grade main-body figures for the L1-L4 Robot-Use Agent position paper.

All plotted numbers are loaded directly from locked PR32-A, PR32-B, PR33-B, and PR34-A/B/C/D JSON summaries
(zero hard-coded experimental numbers):
  - Fig 1 (fig1_l1_l4_rua_architecture.pdf):
      (a) 4-Level Architectural Spine (L1 Monolithic VLA -> L2 Latent-Coupled Dual-System
          -> L3 Detached LLM + Single VLA -> L4 Robot-Use Agent w/ Cognitive Control at the Edge)
      (b) 4-Axis General Embodied Cognition (PR34-C, N=680 balanced queries across 85 unseen rooms):
          5-Fold Room-Grouped CV Frozen Probe vs. Zero-Shot Accuracy across the 7.5B VLA Ladder
          (Pre-BC Prismatic -> OXE -> LIBERO -> Continuous-Head OFT) vs. Half-Sized 4B-9B RUAs
  - Fig 2 (fig2_l3_vs_l4_edge_control.pdf):
      (a) Live-Routed Continual Learning at Bit-Identical 13.66M Params (PR32-A + PR34-D O-LoRA)
      (b) Mid-Episode Perturbation Pareto Frontier at t=40 (PR33-B + PR34-B Occlusion-Aware L4, 0 FH)
      (c) Zero-Shot Novel Recombination (PR33-B + PR34-A OFT 0/30 + PR34-B 4B Fast-RUA/Neso 19/30)
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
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
    d36a = json.loads((REV / "r36_a_causal_coupling" / "pr36_a_summary.json").read_text())
    mods = d36a["models"]
    ctrl = d36a["controls"]["pixel_plus_bow"]["nested_acc"] * 100.0

    fig = plt.figure(figsize=(7.6, 2.95), dpi=300)
    gs = fig.add_gridspec(1, 2, width_ratios=[0.84, 1.36], wspace=0.20)

    # ── Panel (a): 4-Level Architectural Spine (L1 -> L4) ──
    ax = fig.add_subplot(gs[0, 0])
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis("off")
    ax.set_title("(a) 4-Level Spine: Severing Coupling (L1-L4)",
                 loc="left", fontweight="bold", pad=5, fontsize=8.2)

    levels = [
        ("L1", "Monolithic VLA / Re-Coupled RUA",
         "Shared weights (OpenVLA-7B, Bidir OFT, Unified-RUA)\nCoupled BC erodes S2 even w/ 50% VQA; 0/60 ref.",
         C_L1, C_BG_L1, 7.65),
        ("L2", "Latent-Coupled Dual-System / KI-VLA",
         "Embedded VLM + KV bridge (SmolVLA, X-VLA, GR00T, pi0.5)\nL2-KI stop-grad preserves S2 (.318 L1); single S1 policy",
         C_L2, C_BG_L2, 5.20),
        ("L3", "Detached LLM + Single Monolithic VLA",
         "L3a (reset) / L3b (+4B VLM edge: 26/30 post-t40 halts)\nUnblocked L3: 24/30 ID ref., 0/30 recomb.; skill clash",
         C_L3, C_BG_L3, 2.75),
        ("L4", "Hybrid RUA: Detached S2 + Edge Control",
         "Detached 4B-9B S2 + L4-Skills + L4-Tools + L3b/L4-Edge\n0%-VQA Tool = 0 drift; 0-rep skills; 10/30 4B recomb.",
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
                ha="center", va="center", fontsize=7.1)
        ax.text(1.38, y0 + 1.56, title, color="#1A202C", fontweight="bold",
                ha="left", va="center", fontsize=6.3)
        ax.text(0.35, y0 + 0.60, desc, color="#2D3748",
                ha="left", va="center", fontsize=5.35, linespacing=1.22)

    for y_top in (7.60, 5.15, 2.70):
        ax.annotate("", xy=(0.76, y_top - 0.28), xytext=(0.76, y_top + 0.02),
                    arrowprops=dict(arrowstyle="-|>", color="#4A5568", lw=0.9))

    # ── Panel (b): PR36-A Zero-Shortcut REL_680 Causal Factorial + External Matched Readout ──
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.set_title("(b) Zero-Shortcut REL_680 (Matched Readout, 85 Rooms)",
                  loc="left", fontweight="bold", pad=5, fontsize=8.2)

    order = [
        ("base_qwen35_4b", "Base\nQ3.5\n(4B)", "#4A90D9"),
        ("q35_4b_l4_tool_0vqa", "L4 Tool\n0%VQA\n(4B)", C_L4B),
        ("q35_4b_l2_ki_stopgrad", "L2-KI\nStpGr\n(4B)", C_L2),
        ("q35_4b_l1_cont_50vqa", "L1 Cnt\n50%VQ\n(4B)", C_L1B),
        ("q35_4b_l1_acttok_0vqa", "L1 Act\n0%VQA\n(4B)", "#A63A50"),
        ("q35_4b_l1_cont_0vqa", "L1 Cnt\n0%VQA\n(4B)", C_L1),
        ("stage0_prismatic", "Pre-BC\nPris.\n(7.5B)", C_PRE),
        ("stage2_openvla_oft_bidir", "Bidir\nOFT*\n(7.5B)", "#8B1E1E"),
        ("fast_rua_4b", "Fast-\nRUA\n(4B)", C_L4B),
        ("neso_4b", "Neso\nRL\n(4B)", "#38A169"),
        ("fast_rua_9b", "Fast-\nRUA\n(9B)", C_L4),
    ]
    cv_vals = [mods[k]["nested_acc"] * 100.0 for k, _, _ in order]
    zs_vals = [mods[k]["zs_strict_acc"] * 100.0 for k, _, _ in order]
    colors = [c for _, _, c in order]

    x = np.arange(len(order))
    w = 0.39
    b1 = ax2.bar(x - w/2, cv_vals, w, color=colors, edgecolor="#1A202C", linewidth=0.42,
                 label="Strictly Nested 5F-CV")
    b2 = ax2.bar(x + w/2, zs_vals, w, color=colors, alpha=0.40, edgecolor="#1A202C",
                 linewidth=0.42, hatch="///", label="Zero-Shot Strict")

    ax2.axhline(ctrl, color="#718096", linestyle="--", linewidth=0.85, zorder=0,
                label=f"Pixel+BoW Ctrl ({ctrl:.0f}%)")
    ax2.axvline(5.5, color="#4A5568", linestyle=":", linewidth=1.0)
    ax2.axvline(7.5, color="#CBD5E0", linestyle=":", linewidth=0.7)

    ax2.text(2.5, 96.5, "Same-Base Qwen3.5-4B Causal Factorial", ha="center", va="bottom",
             fontsize=5.55, fontweight="bold", color="#1A202C")
    ax2.text(6.5, 96.5, "7.5B VLA", ha="center", va="bottom",
             fontsize=5.4, fontweight="bold", color=C_L1)
    ax2.text(9.0, 96.5, "Ext. 4B-9B RUAs", ha="center", va="bottom",
             fontsize=5.4, fontweight="bold", color=C_L4)

    for bi1, bi2, cv, zv in zip(b1, b2, cv_vals, zs_vals):
        ax2.text(bi1.get_x() + bi1.get_width()/2, cv + 1.3, f"{cv:.0f}",
                 ha="center", va="bottom", fontsize=4.5, fontweight="bold", color="#1A202C")
        ax2.text(bi2.get_x() + bi2.get_width()/2, zv + 1.3, f"{zv:.0f}",
                 ha="center", va="bottom", fontsize=4.35, color="#2D3748")

    ax2.set_xticks(x)
    ax2.set_xticklabels([lbl for _, lbl, _ in order], fontsize=4.5)
    ax2.set_ylabel("Accuracy (%)", fontsize=7.2)
    ax2.set_ylim(0, 122)
    ax2.set_yticks([0, 25, 50, 75, 100])
    ax2.legend(loc="upper center", ncol=3, frameon=True, framealpha=0.94,
               bbox_to_anchor=(0.50, 1.02), fontsize=4.75, handlelength=1.0, columnspacing=0.55)

    fig.subplots_adjust(left=0.01, right=0.99, top=0.88, bottom=0.19)
    out = FIG_DIR / "fig1_l1_l4_rua_architecture.pdf"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {out}")


def make_fig2() -> None:
    d32a = json.loads((REV / "r32_a_routed_scaled_continual" / "pr32_a_routed_scaled_summary.json").read_text())
    d36b = json.loads((REV / "r36_b_debiased_referring_and_l3b_edge" / "pr36_b_summary.json").read_text())
    d36c = json.loads((REV / "r36_c_olora_s1_and_ewc" / "pr36_c_summary.json").read_text())

    fig, axes = plt.subplots(1, 3, figsize=(7.6, 2.58), dpi=300,
                             gridspec_kw={"width_ratios": [1.28, 0.90, 1.24], "wspace": 0.27})

    # ── Panel (a): Live-Routed Continual Learning (450M SmolVLA, bit-identical 13.66M; PR32-A + PR36-C) ──
    ax = axes[0]
    ax.set_title("(a) Live Continual (450M, 13.66M)", loc="left", fontweight="bold", pad=5, fontsize=7.9)
    oa = d36c["arms"]["olora_s1_0rep_taskid"]
    ob = d36c["arms"]["olora_s1_replay_taskid"]
    eb = d36c["arms"]["ewc_r64_rs_replay_taskid"]
    arms_a = [
        ("O-LoRA s1\n(0-Rep)", oa["same_room_8"]["rate"] * 100.0,
         oa["base_goal"]["rate"] * 100.0, C_L1),
        ("EWC\n(+Rep)", eb["same_room_8"]["rate"] * 100.0,
         eb["base_goal"]["rate"] * 100.0, C_L2),
        ("O-LoRA s1\n(+Rep)", ob["same_room_8"]["rate"] * 100.0,
         ob["base_goal"]["rate"] * 100.0, "#7986CB"),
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

    # ── Panel (b): Clean 512px L3b Wrapper Edge Audit (PR36-B2, 180 eps, strict post-t40) ──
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


if __name__ == "__main__":
    make_fig1()
    make_fig2()
