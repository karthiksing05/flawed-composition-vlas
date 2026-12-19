"""Generate publication-grade Figure 4 for the ICML 2027 Main Track paper:
`fig4_action_grounded_detachment.pdf` — How Cognitive Intelligence Interacts with Multimodal Grounding.

Panel (a): PR45-A Dense Embodied Scene Perception Across 5 Unfamiliar Rooms + PR44-A General Cognition (REL_680)
  - Untouched 22M DINOv2-Small (205x smaller) leads unfamiliar-room manipulable-object mIoU (59.1% vs 51.7%
    4.5B Qwen3.5-4B, p_all=.00016; ID 81.2% vs 68.3%) at 0% cognitive drift, while narrow 5-room motor fine-tuning
    degrades unfamiliar-room depth delta_1 in BOTH unfrozen-merger L1 (59.8->47.5%) and action-tuned DINOv2
    (58.7->35.4%), exposing a three-way factorization (frozen VLM + frozen 3D vision + isolated action heads).

Panel (b): PR44-B/C Super-Additive Interaction of VLM Scale (4B -> 7B -> 9B) x Embodied Grounding (N=216 eps/arm)
  - Live MuJoCo embodiment-shift Bayes utility U_ground = SR - FailAct across B1_short_reach + B2_weak_pinch:
    open-loop scaling degrades (0.000 -> -0.083) while frozen C_phi reverses scaling (+0.125 -> +0.204, 86.7% prec.).

Panel (c): PR45-B Multi-Candidate Body-Dependent Strategy Switching & Wall-Clock Speedup (N=324 eps/arm)
  - Across B0_standard (favors STRAT_A), B3_heavy_geared (favors STRAT_B), and B1_short_reach (HALT),
    Grounded 4B/7B/9B (+C_phi, 0 retrain) dynamically switch strategies to SOLVE shifted B3 tasks (43.5-50.0% SR
    vs 14.8% Joint-3x & 2.8-9.3% Open-Loop), achieving the highest raw SR (up to 45.4% B0+B3) and U_ground (+0.222)
    in 2.5-3.6x less wall-clock time per episode (4.0-5.9s vs 14.6s Joint-3x).
"""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = Path(__file__).resolve().parent.parent
R44A_P = REPO / "results/revival/r44_a_embodied_vision_probes/pr44_a_summary.json"
R44B_P = REPO / "results/revival/r44_b_action_grounded_detachment/pr44_b_summary.json"
R45A_P = REPO / "results/revival/r45_a_dense_embodied_probes/pr45_a_summary.json"
R45B_P = REPO / "results/revival/r45_b_multistrategy_grounding/pr45_b_summary.json"
OUT_PDF = REPO / "paper/icml2027_main/figures/fig4_action_grounded_detachment.pdf"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.0,
    "axes.titlesize": 8.4,
    "axes.labelsize": 7.8,
    "xtick.labelsize": 6.8,
    "ytick.labelsize": 7.0,
    "legend.fontsize": 6.4,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def main() -> None:
    d44a = json.loads(R44A_P.read_text())
    d44b = json.loads(R44B_P.read_text())
    d45a = json.loads(R45A_P.read_text())
    d45b = json.loads(R45B_P.read_text())

    fig = plt.figure(figsize=(11.4, 3.65))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.12, 1.02, 1.24], wspace=0.30, left=0.048, right=0.992, top=0.87, bottom=0.22)

    # =========================================================================
    # PANEL (a): Dense Embodied Perception in 5 Unfamiliar Rooms + REL_680
    # =========================================================================
    ax = fig.add_subplot(gs[0, 0])
    enc_order = [
        ("frozen_qwen35_4b", "Frz.\nQwen\n4.5B"),
        ("l1_frozen_merger_qwen35_4b", "L1 Frz.\nMerger\n4.5B"),
        ("l1_unfrozen_merger_qwen35_4b", "L1 Unf.\nMerger\n4.5B"),
        ("frozen_dinov2_small", "Frz.\nDINOv2\n22M"),
        ("bottom_action_dinov2_small", "Action\nDINOv2\n22M"),
    ]
    x = np.arange(len(enc_order))
    w = 0.27
    ood_miou = [d45a["encoders"][k]["by_frac"]["f100"]["unfamiliar_ood"]["seg_miou_pooled"] * 100.0 for k, _ in enc_order]
    ood_d1 = [d45a["encoders"][k]["by_frac"]["f100"]["unfamiliar_ood"]["depth_delta1"] * 100.0 for k, _ in enc_order]
    rel_zs = [d44a["encoders"][k]["rel680_zs"] * 100.0 for k, _ in enc_order]

    b1 = ax.bar(x - w, ood_miou, width=w, color="#0F766E", edgecolor="#0A4C47", lw=0.6, label="OOD Manip. mIoU (%)")
    b2 = ax.bar(x, ood_d1, width=w, color="#2E86C1", edgecolor="#1B4F72", lw=0.6, label="OOD Depth $\\delta_1$ (%)")
    b3 = ax.bar(x + w, rel_zs, width=w, color="#D97706", edgecolor="#92400E", lw=0.6, alpha=0.88, label="REL_680 ZS (%)")

    for i in range(len(enc_order)):
        ax.text(x[i] - w, ood_miou[i] + 1.3, f"{ood_miou[i]:.0f}", ha="center", va="bottom", fontsize=5.8, color="#0A4C47", fontweight="bold")
        ax.text(x[i], ood_d1[i] + 1.3, f"{ood_d1[i]:.0f}", ha="center", va="bottom", fontsize=5.8, color="#1B4F72", fontweight="bold")
        ax.text(x[i] + w, max(rel_zs[i] + 1.3, 4.0), f"{rel_zs[i]:.0f}", ha="center", va="bottom", fontsize=5.8, color="#92400E", fontweight="bold")

    ax.annotate("22M Frozen DINOv2\n2x fg IoU, 0% drift\n($p_{\\mathrm{all}}{=}.00016$)", xy=(3 - w, 62.5), xytext=(2.85, 86.0),
                fontsize=5.8, color="#0A4C47", fontweight="bold", ha="center",
                bbox=dict(boxstyle="round,pad=0.18", fc="#F0FDFB", ec="#99F6E4", lw=0.6),
                arrowprops=dict(arrowstyle="->", color="#0A4C47", lw=0.8))
    ax.annotate("Motor FT\nerodes OOD", xy=(4.0, 32.5), xytext=(4.05, 11.5),
                fontsize=5.5, color="#991B1B", fontweight="bold", ha="center",
                bbox=dict(boxstyle="round,pad=0.13", fc="#FEF2F2", ec="#FECACA", lw=0.5),
                arrowprops=dict(arrowstyle="->", color="#991B1B", lw=0.75))

    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in enc_order], fontsize=6.4)
    ax.set_ylim(0, 108)
    ax.set_ylabel("Accuracy / Metric (%)")
    ax.set_title("(a) Unfamiliar-Room Dense Probes & Cognition", fontweight="bold", pad=8)
    ax.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.92, edgecolor="#D5D8DC", fontsize=5.8)
    ax.grid(axis="y", ls=":", alpha=0.45)

    # =========================================================================
    # PANEL (b): Single-Skill Shift — Super-Additive VLM Scale x Grounding
    # =========================================================================
    ax = fig.add_subplot(gs[0, 1])
    xs = np.array([0, 1, 2])
    tiers = ["qwen35_4b", "qwen25_7b", "qwen35_9b"]
    st = d44b["embodiment_shift_table"]
    open_u = [st[f"arm2_open_{t}"]["pooled"]["u_ground"] for t in tiers]
    grd_u = [st[f"arm3_grnd_{t}"]["pooled"]["u_ground"] for t in tiers]
    grd_pr = [
        100.0 * st[f"arm3_grnd_{t}"]["pooled"]["solved"] / max(1, st[f"arm3_grnd_{t}"]["pooled"]["solved"] + st[f"arm3_grnd_{t}"]["pooled"]["failed_act"])
        for t in tiers
    ]

    j1_u = st["arm1_joint1x"]["pooled"]["u_ground"]
    j3_u = st["arm1_joint3x"]["pooled"]["u_ground"]
    l4_u = st["l4_raw_nohalt"]["pooled"]["u_ground"]

    ax.axhline(0.0, color="#64748B", ls="-", lw=0.85, zorder=1)
    ax.axhline(l4_u, color="#6366F1", ls=":", lw=1.1, label=f"L4-Raw Always-Act ({l4_u:+.2f})")
    ax.axhline(j3_u, color="#DC2626", ls="--", lw=1.2, label=f"(1) Joint-3x ({j3_u:+.2f})")
    ax.axhline(j1_u, color="#991B1B", ls="-.", lw=1.0, alpha=0.75, label=f"(1) Joint-1x ({j1_u:+.2f})")

    ax.plot(xs, open_u, marker="s", ms=6.2, lw=2.0, color="#D97706", label="(2) Open-Loop (no C$_\\phi$)", zorder=4)
    ax.plot(xs, grd_u, marker="o", ms=6.8, lw=2.3, color="#0F766E", label="(3) Grounded (+C$_\\phi$, 0 retrain)", zorder=5)
    ax.fill_between(xs, open_u, grd_u, color="#14B8A6", alpha=0.14, zorder=2)

    for i in range(3):
        ax.text(xs[i], grd_u[i] + 0.032, f"{grd_u[i]:+.3f}\n({grd_pr[i]:.0f}%)",
                ha="center", va="bottom", fontsize=5.9, color="#0F766E", fontweight="bold")
        y_off = -0.072 if i == 0 else (-0.070 if i == 1 else -0.076)
        ax.text(xs[i], open_u[i] + y_off, f"{open_u[i]:+.3f}",
                ha="center", va="top", fontsize=6.0, color="#B45309", fontweight="bold")

    ax.annotate("4B+$C_\\phi$ > 9B Open\n($p_{\\mathrm{fam}}{=}.002$)", xy=(0.08, 0.115), xytext=(1.55, -0.335),
                fontsize=5.7, color="#0F766E", fontweight="bold", ha="center",
                bbox=dict(boxstyle="round,pad=0.16", fc="#F0FDFB", ec="#99F6E4", lw=0.6),
                arrowprops=dict(arrowstyle="->", color="#0F766E", lw=0.8))

    ax.set_xticks(xs)
    ax.set_xticklabels(["4B\n(Qwen3.5)", "7B\n(Qwen2.5)", "9B\n(Qwen3.5)"], fontsize=6.6)
    ax.set_xlim(-0.36, 2.38)
    ax.set_ylim(-0.56, 0.42)
    ax.set_ylabel("Shift Utility $U_{\\mathrm{ground}} = \\mathrm{SR} - \\mathrm{FailAct}$")
    ax.set_title("(b) Single-Skill Shift: Scale $\\times$ Grounding", fontweight="bold", pad=8)
    ax.legend(loc="lower left", frameon=True, facecolor="white", framealpha=0.92, edgecolor="#D5D8DC", fontsize=5.55, ncol=1)
    ax.grid(axis="y", ls=":", alpha=0.45)

    # =========================================================================
    # PANEL (c): PR45-B Multi-Candidate Body-Dependent Strategy Switching
    # =========================================================================
    ax = fig.add_subplot(gs[0, 2])
    arms_c = [
        ("arm1_joint_3x_9k", "Joint\n3x"),
        ("always_strat_a", "Always\nA"),
        ("always_strat_b", "Always\nB"),
        ("qwen25_7b__arm2_open_loop", "Open\n7B"),
        ("qwen35_4b__arm3_grounded_cphi", "Grd\n4B"),
        ("qwen25_7b__arm3_grounded_cphi", "Grd\n7B"),
        ("qwen35_9b__arm3_grounded_cphi", "Grd\n9B"),
    ]
    xc = np.arange(len(arms_c))
    wc = 0.27
    b0_sr = [d45b["arms"][k]["by_body"]["B0_standard"]["sr"] * 100.0 for k, _ in arms_c]
    b3_sr = [d45b["arms"][k]["by_body"]["B3_heavy_geared"]["sr"] * 100.0 for k, _ in arms_c]
    u_all = [d45b["arms"][k]["all_3_bodies"]["u_ground"] * 100.0 for k, _ in arms_c]
    walls = [d45b["arms"][k]["all_3_bodies"]["mean_wall_sec"] for k, _ in arms_c]

    ax.axhline(0.0, color="#64748B", lw=0.8, zorder=1)
    ax.bar(xc - wc, b0_sr, width=wc, color="#3B82F6", edgecolor="#1D4ED8", lw=0.55, label="B0 Nominal SR (%)")
    ax.bar(xc, b3_sr, width=wc, color="#0F766E", edgecolor="#0A4C47", lw=0.55, label="B3 Heavy-Geared SR (%)")
    ax.bar(xc + wc, u_all, width=wc, color="#F59E0B", edgecolor="#B45309", lw=0.55, label="All-3-Body $U_{\\mathrm{ground}}$ ($\\times 100$)")

    for i in range(len(arms_c)):
        ax.text(xc[i] - wc, b0_sr[i] + 1.5, f"{b0_sr[i]:.0f}", ha="center", va="bottom", fontsize=5.3, color="#1D4ED8", fontweight="bold")
        ax.text(xc[i], b3_sr[i] + 1.5, f"{b3_sr[i]:.0f}", ha="center", va="bottom", fontsize=5.3, color="#0A4C47", fontweight="bold")
        if u_all[i] >= 0:
            ax.text(xc[i] + wc, u_all[i] + 1.5, f"+{u_all[i]:.0f}", ha="center", va="bottom", fontsize=5.2, color="#92400E", fontweight="bold")
        else:
            ax.text(xc[i] + wc, u_all[i] - 2.0, f"{u_all[i]:.0f}", ha="center", va="top", fontsize=5.2, color="#991B1B", fontweight="bold")

    # Wall-clock latency strip cleanly at bottom
    ax.annotate("Switches A$\\leftrightarrow$B & halts B1\n3x faster wall-clock (4.0-5.9s vs 14.6s)\n($p_{\\mathrm{all}}\\leq 2{\\times}10^{-12}$)",
                xy=(5.0, 48.0), xytext=(4.35, 76.0),
                fontsize=5.55, color="#0A4C47", fontweight="bold", ha="center",
                bbox=dict(boxstyle="round,pad=0.16", fc="#F0FDFB", ec="#99F6E4", lw=0.6),
                arrowprops=dict(arrowstyle="->", color="#0A4C47", lw=0.8))

    ax.set_xticks(xc)
    ax.set_xticklabels([f"{lbl}\n{walls[i]:.1f}s" for i, (_, lbl) in enumerate(arms_c)], fontsize=5.9)
    ax.set_ylim(-48, 96)
    ax.set_ylabel("SR (%) / Utility ($\\times 100$)")
    ax.set_title("(c) Multi-Strategy Switching & Wall-Clock Time", fontweight="bold", pad=8)
    ax.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.92, edgecolor="#D5D8DC", fontsize=5.4)
    ax.grid(axis="y", ls=":", alpha=0.45)

    OUT_PDF.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PDF, dpi=300)
    print(f"Saved {OUT_PDF}")


if __name__ == "__main__":
    main()
