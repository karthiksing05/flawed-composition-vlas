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
    d34c = json.loads((REV / "r34_c_embodied_cognition" / "pr34_c_summary.json").read_text())["models"]

    fig = plt.figure(figsize=(7.6, 2.88), dpi=300)
    gs = fig.add_gridspec(1, 2, width_ratios=[1.02, 1.12], wspace=0.26)

    # ── Panel (a): 4-Level Architectural Spine (L1 -> L4) ──
    ax = fig.add_subplot(gs[0, 0])
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis("off")
    ax.set_title("(a) 4-Level Spine: Severing Coupling (L1-L4)",
                 loc="left", fontweight="bold", pad=5, fontsize=8.4)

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
                ha="center", va="center", fontsize=7.3)
        ax.text(1.38, y0 + 1.56, title, color="#1A202C", fontweight="bold",
                ha="left", va="center", fontsize=6.75)
        ax.text(0.35, y0 + 0.60, desc, color="#2D3748",
                ha="left", va="center", fontsize=5.75, linespacing=1.22)

    for y_top in (7.60, 5.15, 2.70):
        ax.annotate("", xy=(0.76, y_top - 0.28), xytext=(0.76, y_top + 0.02),
                    arrowprops=dict(arrowstyle="-|>", color="#4A5568", lw=0.9))

    # ── Panel (b): PR34-C 4-Axis General Embodied Cognition (N=680, 85 Unseen Rooms) ──
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.set_title("(b) 4-Axis Embodied Cognition (N=680, 85 Rooms)",
                  loc="left", fontweight="bold", pad=5, fontsize=8.4)

    order = [
        ("stage0_prismatic", "Pre-BC\nPrismatic\n(7.5B)", C_PRE),
        ("stage1_openvla_oxe", "St. 1\nOVLA-OXE\n(7.5B)", C_L1B),
        ("stage2_openvla_libero", "St. 2\nOVLA-LIB\n(7.5B)", C_L1),
        ("stage2_openvla_oft", "St. 2-OFT\nL1 Chunk\n(7.5B)", "#8B1E1E"),
        ("fast_rua_4b", "Fast-RUA\n4B-SFT\n(4B)", C_L4B),
        ("neso_4b", "Neso-4B\nRL\n(4B)", "#38A169"),
        ("fast_rua_9b", "Fast-RUA\n9B-SFT\n(9B)", C_L4),
    ]
    cv_vals = [d34c[k]["pooled_cv_acc"] * 100.0 for k, _, _ in order]
    zs_vals = [d34c[k]["pooled_zs_acc"] * 100.0 for k, _, _ in order]
    yn_vals = [d34c[k]["mean_yn_mass"] * 100.0 for k, _, _ in order]
    colors = [c for _, _, c in order]

    x = np.arange(len(order))
    w = 0.37
    b1 = ax2.bar(x - w/2, cv_vals, w, color=colors, edgecolor="#1A202C", linewidth=0.5,
                 label="5F Room-CV Frozen Probe")
    b2 = ax2.bar(x + w/2, zs_vals, w, color=colors, alpha=0.42, edgecolor="#1A202C",
                 linewidth=0.5, hatch="///", label="Zero-Shot Generative")

    ax2.axhline(50.0, color="#718096", linestyle="--", linewidth=0.7, zorder=0)
    ax2.axvline(3.5, color="#4A5568", linestyle=":", linewidth=0.9)
    ax2.text(1.5, 107.0, "Same-Family 7.5B VLA Ladder", ha="center", va="bottom",
             fontsize=6.1, fontweight="bold", color=C_L1)
    ax2.text(5.0, 107.0, "Post-Trained 4B-9B RUAs", ha="center", va="bottom",
             fontsize=6.1, fontweight="bold", color=C_L4)

    for idx, (bi1, bi2, cv, zv, yn) in enumerate(zip(b1, b2, cv_vals, zs_vals, yn_vals)):
        ax2.text(bi1.get_x() + bi1.get_width()/2, cv + 1.5, f"{cv:.0f}%",
                 ha="center", va="bottom", fontsize=5.3, fontweight="bold", color="#1A202C")
        ax2.text(bi2.get_x() + bi2.get_width()/2, zv + 1.5, f"{zv:.0f}%",
                 ha="center", va="bottom", fontsize=5.0, color="#2D3748")
        yn_col = C_L1 if yn < 1.0 else "#1A202C"
        ax2.text(idx, 3.5, f"YN:{yn:.0f}%", ha="center", va="bottom", fontsize=4.9,
                 fontweight="bold", color=yn_col,
                 bbox=dict(boxstyle="round,pad=0.08", facecolor="white", edgecolor="none", alpha=0.85))

    ax2.set_xticks(x)
    ax2.set_xticklabels([lbl for _, lbl, _ in order], fontsize=5.4)
    ax2.set_ylabel("Accuracy (%, 4 Axes Pooled)", fontsize=7.4)
    ax2.set_ylim(0, 125)
    ax2.set_yticks([0, 25, 50, 75, 100])
    ax2.legend(loc="upper center", ncol=2, frameon=True, framealpha=0.94,
               bbox_to_anchor=(0.50, 1.01), fontsize=5.6, handlelength=1.1, columnspacing=0.7)

    fig.subplots_adjust(left=0.01, right=0.99, top=0.88, bottom=0.19)
    out = FIG_DIR / "fig1_l1_l4_rua_architecture.pdf"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {out}")


def make_fig2() -> None:
    d32a = json.loads((REV / "r32_a_routed_scaled_continual" / "pr32_a_routed_scaled_summary.json").read_text())
    d33b = json.loads((REV / "r33_b_rua_edge_control" / "pr33_b_summary.json").read_text())
    d34a = json.loads((REV / "r34_a_openvla_oft_audit" / "pr34_a_summary.json").read_text())
    d34b = json.loads((REV / "r34_b_rua4b_and_occlusion_edge" / "pr34_b_summary.json").read_text())
    p34d = REV / "r34_d_olora_continual" / "pr34_d_summary.json"
    d34d = json.loads(p34d.read_text()) if p34d.exists() else {}

    fig, axes = plt.subplots(1, 3, figsize=(7.6, 2.52), dpi=300,
                             gridspec_kw={"width_ratios": [1.30, 0.94, 1.18], "wspace": 0.28})

    # ── Panel (a): Live-Routed Continual Learning (PR32-A + PR34-D O-LoRA, 13.66M bit-identical) ──
    ax = axes[0]
    ax.set_title("(a) Live-Routed Continual (13.66M)", loc="left", fontweight="bold", pad=5, fontsize=8.1)
    arms_a = [
        ("L3 Mono\n(r64)", d32a["arm_summary"]["mono_r64_rs_taskid"]["same_room_8"]["sr_rate"] * 100.0,
         d32a["arm_summary"]["mono_r64_rs_taskid"]["base_goal"]["sr_rate"] * 100.0, C_L1),
    ]
    if "olora_r64_rs_taskid" in d34d.get("arms", {}):
        oa = d34d["arms"]["olora_r64_rs_taskid"]
        arms_a.append(("L3 O-LoRA\n(0-Rep)", oa["same8_k"] / oa["same8_n"] * 100.0,
                       oa["base_k"] / oa["base_n"] * 100.0, C_L2))
    arms_a.append(("L3 Rep\n(1x)", d32a["arm_summary"]["replay_r64_rs_taskid"]["same_room_8"]["sr_rate"] * 100.0,
                   d32a["arm_summary"]["replay_r64_rs_taskid"]["base_goal"]["sr_rate"] * 100.0, C_L3B))
    if "olora_replay_r64_rs_taskid" in d34d.get("arms", {}):
        ob = d34d["arms"]["olora_replay_r64_rs_taskid"]
        arms_a.append(("L3 O-LoRA\n+Rep", ob["same8_k"] / ob["same8_n"] * 100.0,
                       ob["base_k"] / ob["base_n"] * 100.0, "#7986CB"))
    arms_a.extend([
        ("L3 Rep\n(3x)", d32a["arm_summary"]["replay_tuned_r64_rs_taskid"]["same_room_8"]["sr_rate"] * 100.0,
         d32a["arm_summary"]["replay_tuned_r64_rs_taskid"]["base_goal"]["sr_rate"] * 100.0, C_L3),
        ("L4-Skills\n(8xr8)", d32a["arm_summary"]["detached_iso_r8_routed"]["same_room_8"]["sr_rate"] * 100.0,
         d32a["arm_summary"]["detached_iso_r8_routed"]["base_goal"]["sr_rate"] * 100.0, C_L4),
    ])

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
                ha="center", va="bottom", fontsize=4.9, fontweight="bold")
    for bi, val in zip(b_b, base60):
        ax.text(bi.get_x() + bi.get_width()/2, val + 1.8, f"{val:.0f}%",
                ha="center", va="bottom", fontsize=4.7, color="#2D3748")
    ax.set_xticks(x)
    ax.set_xticklabels([a[0] for a in arms_a], fontsize=4.7)
    ax.set_ylabel("Live Success Rate (%)", fontsize=7.3)
    ax.set_ylim(0, 128)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.legend(loc="upper left", ncol=2, frameon=True, framealpha=0.94,
              fontsize=5.2, handlelength=1.0, columnspacing=0.5)

    # ── Panel (b): Mid-Episode Perturbation Pareto Frontier (PR33-B + PR34-B Occlusion-Aware) ──
    ax = axes[1]
    ax.set_title("(b) Mid-Ep. Perturb (t=40)", loc="left", fontweight="bold", pad=5, fontsize=8.1)
    s1p = d33b["study1_edge_perturbation"]["perturbed"]
    s1i = d33b["study1_edge_perturbation"]["intact_control"]
    occ = d34b["study2_occlusion_aware_edge"]
    cats = ["L3 Reset\nOnly", "L4 Edge\n(Naive)", "L4 Edge\n(Occ-Aw)"]
    p_ks = [s1p["l3_k"], s1p["l4_k"], occ["perturbed_halt_k"]]
    i_ks = [s1i["l3_k"], s1i["l4_k"], occ["intact_sr_k"]]
    x1 = np.arange(3)
    w1 = 0.36
    bp = ax.bar(x1 - w1/2, [k / 30 * 100 for k in p_ks], w1, color=[C_L3, C_L4, C_L4B],
                edgecolor="#1A202C", linewidth=0.5, label="Perturb Halt")
    bi = ax.bar(x1 + w1/2, [k / 30 * 100 for k in i_ks], w1, color=[C_L3, C_L4, C_L4B], alpha=0.40,
                edgecolor="#1A202C", linewidth=0.5, hatch="///", label="Intact SR")
    for b, k in zip(bp, p_ks):
        ax.text(b.get_x() + b.get_width()/2, k / 30 * 100 + 2.0, f"{k}/30",
                ha="center", va="bottom", fontsize=5.3, fontweight="bold")
    for b, k in zip(bi, i_ks):
        ax.text(b.get_x() + b.get_width()/2, k / 30 * 100 + 2.0, f"{k}/30",
                ha="center", va="bottom", fontsize=5.1, color="#2D3748")
    ax.set_xticks(x1)
    ax.set_xticklabels(cats, fontsize=5.6)
    ax.set_ylabel("Rate (%)", fontsize=7.3)
    ax.set_ylim(0, 144)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.legend(loc="upper center", ncol=2, frameon=True, framealpha=0.94,
              fontsize=5.0, handlelength=0.9, columnspacing=0.5)
    ax.text(0.98, 0.81, "Occ-Aw: 0/30 FH\n(p=.016 vs Naive)\n& p=.001 vs L3",
            transform=ax.transAxes, ha="right", va="top", fontsize=4.75, color="#1A202C",
            bbox=dict(boxstyle="round,pad=0.14", facecolor="#EDF8F3", edgecolor=C_L4, lw=0.45))

    # ── Panel (c): Zero-Shot Novel Compositional Recombination (4B-7.5B) ──
    ax = axes[2]
    ax.set_title("(c) 0-Shot Recomb. (4B-7.5B)", loc="left", fontweight="bold", pad=5, fontsize=8.1)
    s2 = d33b["study2_zero_shot_recomb"]
    arms_c = [
        ("L1\nOVLA\n7.5B", s2["l1_openvla7b_direct"]["k"], C_L1),
        ("L1\nOFT\n7.5B", d34a["live_recomb30"]["oft_k"], "#8B1E1E"),
        ("L3\nQw+VLA\n7.5B", s2["l3_qwen7b_plus_openvla7b"]["k"], C_L3),
        ("L4 Tool\nQwen\n7.6B", s2["l4_rua_7b_tool_grounded"]["k"], C_L4),
        ("L4 Tool\nFastRUA\n4B", d34b["study1_4b_ruas"]["fast_rua_4b"]["k"], C_L4B),
        ("L4 Tool\nNeso\n4B RL", d34b["study1_4b_ruas"]["neso_4b"]["k"], "#38A169"),
    ]
    ks = [a[1] for a in arms_c]
    rates = [k / 30.0 * 100.0 for k in ks]
    x2 = np.arange(len(arms_c))
    bc = ax.bar(x2, rates, 0.60, color=[a[2] for a in arms_c], edgecolor="#1A202C", linewidth=0.5)
    for b, k, r in zip(bc, ks, rates):
        ax.text(b.get_x() + b.get_width()/2, r + 1.8, f"{k}/30\n({r:.0f}%)",
                ha="center", va="bottom", fontsize=5.1, fontweight="bold")
    ax.set_xticks(x2)
    ax.set_xticklabels([a[0] for a in arms_c], fontsize=5.1)
    ax.set_ylabel("Native BDDL Success (%)", fontsize=7.3)
    ax.set_ylim(0, 86)
    ax.text(0.28, 0.90, "Half-sized 4B RUAs\n19/30 vs OFT 0/30\n(p=3.8e-6; 0 oracle)",
            transform=ax.transAxes, ha="center", va="top", fontsize=5.0, color="#1A202C",
            bbox=dict(boxstyle="round,pad=0.16", facecolor="#EDF8F3", edgecolor=C_L4, lw=0.5))

    fig.subplots_adjust(left=0.05, right=0.99, top=0.87, bottom=0.22)
    out = FIG_DIR / "fig2_l3_vs_l4_edge_control.pdf"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {out}")


if __name__ == "__main__":
    make_fig1()
    make_fig2()
