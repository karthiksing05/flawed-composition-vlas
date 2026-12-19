"""Generate publication-grade Figure 4 for the ICML 2027 Main Track paper:
`fig4_action_grounded_detachment.pdf` — How Cognitive Intelligence Interacts with Multimodal Grounding.

Panel (a): PR46-A Exact 2x224px Resolution-Matched, Nested-CV-Tuned Visual Factorization (Unique Frames)
  - Shows the authentic split: Qwen3.5-4B visual.merger leads ID 3D EE MAE (1.82 cm vs 2.33 cm DINOv2),
    whereas untouched 22M DINOv2-Small (205x smaller) significantly leads unfamiliar-room OOD metric depth
    delta_1 (62.6% vs 56.6% best Qwen, p_all=5.4e-27) & OOD manipulable mIoU (59.7% vs 57.6%, p_fam=.010),
    and narrow 5-room motor FT destroys DINOv2 OOD depth by -30.0 pts (62.6->32.6%, 3-seed p=.035).

Panel (b): PR45-B Rollout-Calibrated C_phi vs. 1-Line No-VLM Table Rule (3 Bodies, N=324 eps/arm)
  - Transparently benchmarks Grounded 4B/7B/9B (+C_phi) against the exact 1-line No-VLM Table Rule
    (U=+0.173, B0+B3 SR=33.3%), Joint-3x (-0.377), Always-A (-0.352), and Open-Loop 4B/7B/9B:
    calibrated tables drive U>0 (+0.173 vs +0.182..+0.222), while Grounded VLMs lift B0+B3 raw SR to 45.4%.

Panel (c): PR46-B Zero-Oracle Pure-Proprioceptive Grounding (n_cal=0, 0 Prompt Rule, Same-Family Qwen3.5, N=216)
  - Proves genuine visual-body reasoning (100% A->B switching on B3, 61-72% missing-target halting,
    Grounded 9B crushes No-VLM Proprio Rule by +0.426 U, p_all=1.1e-8; Grounded 4B > Open 9B, p_fam=.0017),
    while exposing two honest boundaries: (i) zero-shot U stays <0 without task calibration (img-ablated
    halts 100% at U=0.000, 0% SR), and (ii) the same 9B gate rescues Joint-3x (-0.500 -> -0.083) equally.
"""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = Path(__file__).resolve().parent.parent
R45B_P = REPO / "results/revival/r45_b_multistrategy_grounding/pr45_b_summary.json"
R46A_P = REPO / "results/revival/r46_a_fair_cv_probes/pr46_a_summary.json"
R46B_P = REPO / "results/revival/r46_b_visual_body_grounding/pr46_b_summary.json"
OUT_PDF = REPO / "paper/icml2027_main/figures/fig4_action_grounded_detachment.pdf"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 7.8,
    "axes.titlesize": 8.2,
    "axes.labelsize": 7.6,
    "xtick.labelsize": 6.6,
    "ytick.labelsize": 6.8,
    "legend.fontsize": 6.0,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def main() -> None:
    d45b = json.loads(R45B_P.read_text())
    d46a = json.loads(R46A_P.read_text())
    d46b = json.loads(R46B_P.read_text())

    fig = plt.figure(figsize=(11.5, 3.65))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.05, 1.05, 1.25], wspace=0.30, left=0.048, right=0.992, top=0.86, bottom=0.23)

    # =========================================================================
    # PANEL (a): PR46-A Fair 2x224px Nested-CV Probes (Unique Frames)
    # =========================================================================
    ax = fig.add_subplot(gs[0, 0])
    r46a = d46a["results"]
    ab = r46a["bottom_action_dinov2_by_seed"]
    act_d1 = float(np.mean([ab[s]["dense"]["unfamiliar_ood"]["depth_delta1"] * 100.0 for s in ("11", "22", "33")]))
    act_mi = float(np.mean([ab[s]["dense"]["unfamiliar_ood"]["seg_miou_frame_mean"] * 100.0 for s in ("11", "22", "33")]))
    act_ee = float(np.mean([ab[s]["scalar"]["ee_mae_cm"] for s in ("11", "22", "33")]))

    labels_a = ["Qwen3.5\nvis_merger\n(4.5B)", "Qwen3.5\nllm_vis\n(4.5B)", "Frozen\nDINOv2\n(22M)", "Action\nDINOv2\n(22M, 3s)"]
    ood_d1 = [
        r46a["frozen_qwen35_vis_merger"]["dense"]["unfamiliar_ood"]["depth_delta1"] * 100.0,
        r46a["frozen_qwen35_llm_vis"]["dense"]["unfamiliar_ood"]["depth_delta1"] * 100.0,
        r46a["frozen_dinov2_small"]["dense"]["unfamiliar_ood"]["depth_delta1"] * 100.0,
        act_d1,
    ]
    ood_mi = [
        r46a["frozen_qwen35_vis_merger"]["dense"]["unfamiliar_ood"]["seg_miou_frame_mean"] * 100.0,
        r46a["frozen_qwen35_llm_vis"]["dense"]["unfamiliar_ood"]["seg_miou_frame_mean"] * 100.0,
        r46a["frozen_dinov2_small"]["dense"]["unfamiliar_ood"]["seg_miou_frame_mean"] * 100.0,
        act_mi,
    ]
    ee_cm = [
        r46a["frozen_qwen35_vis_merger"]["scalar"]["ee_mae_cm"],
        r46a["frozen_qwen35_llm_vis"]["scalar"]["ee_mae_cm"],
        r46a["frozen_dinov2_small"]["scalar"]["ee_mae_cm"],
        act_ee,
    ]

    x = np.arange(4)
    w = 0.34
    ax.bar(x - w / 2, ood_d1, width=w, color="#2E86C1", edgecolor="#1B4F72", lw=0.6, label="OOD Depth $\\delta_1$ (%)")
    ax.bar(x + w / 2, ood_mi, width=w, color="#0F766E", edgecolor="#0A4C47", lw=0.6, label="OOD Manip. mIoU (%)")

    for i in range(4):
        ax.text(x[i] - w / 2, ood_d1[i] + 1.3, f"{ood_d1[i]:.1f}", ha="center", va="bottom", fontsize=5.8, color="#1B4F72", fontweight="bold")
        ax.text(x[i] + w / 2, ood_mi[i] + 1.3, f"{ood_mi[i]:.1f}", ha="center", va="bottom", fontsize=5.8, color="#0A4C47", fontweight="bold")
        ax.text(x[i], 3.0, f"EE:{ee_cm[i]:.2f}cm", ha="center", va="bottom", fontsize=5.2, color="white", fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.12", fc="#1E293B", ec="none", alpha=0.80))

    ax.annotate("22M Frz. DINOv2:\n+6.0 OOD $\\delta_1$ ($p_{\\mathrm{all}}{=}5{\\times}10^{-27}$)\n+2.1 mIoU ($p_{\\mathrm{fam}}{=}.010$)",
                xy=(2 - w / 2, 67.0), xytext=(2.42, 84.0),
                fontsize=5.4, color="#0A4C47", fontweight="bold", ha="center",
                bbox=dict(boxstyle="round,pad=0.16", fc="#F0FDFB", ec="#99F6E4", lw=0.6),
                arrowprops=dict(arrowstyle="->", color="#0A4C47", lw=0.75))
    ax.annotate("5-room FT:\n$-30.0$ $\\delta_1$\n($p{=}.035$)", xy=(3 - w / 2, 36.5), xytext=(3.05, 56.5),
                fontsize=5.3, color="#991B1B", fontweight="bold", ha="center",
                bbox=dict(boxstyle="round,pad=0.14", fc="#FEF2F2", ec="#FECACA", lw=0.5),
                arrowprops=dict(arrowstyle="->", color="#991B1B", lw=0.75))

    ax.set_xticks(x)
    ax.set_xticklabels(labels_a, fontsize=6.2)
    ax.set_ylim(0, 105)
    ax.set_ylabel("Unfamiliar-Room Probe (%)")
    ax.set_title("(a) Fair 2$\\times$224px Nested-CV Probes", fontweight="bold", pad=8)
    ax.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.92, edgecolor="#D5D8DC", fontsize=5.5)
    ax.grid(axis="y", ls=":", alpha=0.45)

    # =========================================================================
    # PANEL (b): PR45-B Rollout-Calibrated C_phi vs. 1-Line No-VLM Table Rule
    # =========================================================================
    ax = fig.add_subplot(gs[0, 1])
    st45 = d45b["arms"]
    arms_b = [
        ("arm1_joint_3x_9k", "Joint\n3x"),
        ("always_strat_a", "Alw.\nA"),
        ("qwen35_9b__arm2_open_loop", "Open\n9B"),
        ("qwen35_4b__arm3_grounded_cphi", "Grd\n4B"),
        ("qwen25_7b__arm3_grounded_cphi", "Grd\n7B"),
        ("qwen35_9b__arm3_grounded_cphi", "Grd\n9B"),
    ]
    xb = np.arange(len(arms_b))
    u45 = [st45[k]["all_3_bodies"]["u_ground"] for k, _ in arms_b]
    sr45 = [st45[k]["switch_b0_b3"]["sr"] * 100.0 for k, _ in arms_b]
    cols_b = ["#DC2626", "#64748B", "#D97706", "#0D9488", "#0F766E", "#115E59"]

    ax.axhline(0.0, color="#64748B", ls="-", lw=0.8)
    ax.axhline(0.173, color="#7C3AED", ls="--", lw=1.25, label="No-VLM Table Rule (+0.173; 33.3% SR)")
    ax.bar(xb, u45, width=0.58, color=cols_b, edgecolor="#1F2937", lw=0.55)
    for i in range(len(arms_b)):
        ytxt = u45[i] + 0.022 if u45[i] >= 0 else u45[i] - 0.024
        va = "bottom" if u45[i] >= 0 else "top"
        ax.text(xb[i], ytxt, f"{u45[i]:+.2f}\n({sr45[i]:.0f}%)", ha="center", va=va, fontsize=5.5, fontweight="bold",
                color="#0F766E" if i >= 3 else "#334155")

    ax.annotate("Table drives $U>0$;\nVLMs lift B0+B3 SR\n33%$\\to$45% ($p_{\\mathrm{fam}}{=}.041$)",
                xy=(4.8, 0.215), xytext=(1.55, 0.275),
                fontsize=5.4, color="#5B21B6", fontweight="bold", ha="center",
                bbox=dict(boxstyle="round,pad=0.15", fc="#F5F3FF", ec="#DDD6FE", lw=0.6),
                arrowprops=dict(arrowstyle="->", color="#5B21B6", lw=0.75))

    ax.set_xticks(xb)
    ax.set_xticklabels([l for _, l in arms_b], fontsize=6.2)
    ax.set_ylim(-0.52, 0.42)
    ax.set_ylabel("All-3-Body Utility $U_{\\mathrm{ground}}$ (B0+B3 SR%)")
    ax.set_title("(b) Calibrated $\\mathcal{C}_\\phi$ vs. No-VLM Table", fontweight="bold", pad=8)
    ax.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.92, edgecolor="#D5D8DC", fontsize=5.3)
    ax.grid(axis="y", ls=":", alpha=0.45)

    # =========================================================================
    # PANEL (c): PR46-B Zero-Oracle Pure-Proprioceptive Grounding (n_cal=0, 0 Rule)
    # =========================================================================
    ax = fig.add_subplot(gs[0, 2])
    st46 = d46b["arms"]
    arms_c = [
        ("no_vlm_always_a", "NoVLM\nAlw.A"),
        ("no_vlm_proprio_rule", "NoVLM\nRule"),
        ("joint3x_raw", "Joint3x\nRaw"),
        ("open_loop_9b", "Open\n9B"),
        ("grounded_9b", "Grd\n9B"),
        ("joint3x_grounded_9b", "J3x+\n9BGate"),
        ("grounded_4b", "Grd\n4B"),
        ("img_ablated_9b", "ImgAbl\n9B"),
    ]
    xc = np.arange(len(arms_c))
    u46 = [st46[k]["u_ground"] for k, _ in arms_c]
    sr46 = [st46[k]["sr_rate"] * 100.0 for k, _ in arms_c]
    cols_c = ["#991B1B", "#DC2626", "#EF4444", "#D97706", "#0F766E", "#2563EB", "#14B8A6", "#94A3B8"]

    ax.axhline(0.0, color="#64748B", ls="-", lw=0.85)
    ax.bar(xc, u46, width=0.62, color=cols_c, edgecolor="#1F2937", lw=0.55)
    for i in range(len(arms_c)):
        if u46[i] < -0.01:
            ax.text(xc[i], u46[i] - 0.022, f"{u46[i]:+.2f}\n({sr46[i]:.0f}%)", ha="center", va="top", fontsize=5.3, fontweight="bold",
                    color="#0F766E" if i in (4, 6) else ("#1D4ED8" if i == 5 else "#334155"))
        else:
            ax.text(xc[i], 0.020, f"{u46[i]:+.2f}\n(0%SR)", ha="center", va="bottom", fontsize=5.3, fontweight="bold", color="#475569")

    ax.annotate("Grd 9B > Proprio Rule\n+0.426 $U$ ($p_{\\mathrm{all}}{=}1.1{\\times}10^{-8}$)\n100% A$\\to$B on B3",
                xy=(4.0, -0.25), xytext=(4.15, -0.68),
                fontsize=5.2, color="#0A4C47", fontweight="bold", ha="center",
                bbox=dict(boxstyle="round,pad=0.15", fc="#F0FDFB", ec="#99F6E4", lw=0.6),
                arrowprops=dict(arrowstyle="->", color="#0A4C47", lw=0.75))
    ax.annotate("Same gate rescues\nJoint-3x equally;\n0-oracle stays $U<0$",
                xy=(5.0, -0.20), xytext=(6.25, -0.44),
                fontsize=5.1, color="#1D4ED8", fontweight="bold", ha="center",
                bbox=dict(boxstyle="round,pad=0.14", fc="#EFF6FF", ec="#BFDBFE", lw=0.6),
                arrowprops=dict(arrowstyle="->", color="#1D4ED8", lw=0.75))

    ax.set_xticks(xc)
    ax.set_xticklabels([l for _, l in arms_c], fontsize=5.8)
    ax.set_ylim(-0.88, 0.16)
    ax.set_ylabel("Zero-Oracle Utility $U_{\\mathrm{ground}}$ (SR%)")
    ax.set_title("(c) Zero-Oracle $\\mathcal{C}_\\phi^{\\mathrm{env}}$ ($n_{\\mathrm{cal}}{=}0$, 0 Rule)", fontweight="bold", pad=8)
    ax.grid(axis="y", ls=":", alpha=0.45)

    OUT_PDF.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PDF, dpi=300)
    plt.close(fig)
    print(f"Saved {OUT_PDF}")


if __name__ == "__main__":
    main()
