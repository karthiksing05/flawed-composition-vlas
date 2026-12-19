"""Generate publication-grade Figure 4 for the ICML 2027 Main Track paper:
`fig4_action_grounded_detachment.pdf` — How Cognitive Intelligence Interacts with Multimodal Grounding.

Panel (a): PR47-A Exact Token-Parity (16x16) & Pixel+Token-Parity (8x8) Dense Probes (Scene-Clustered N=30)
  - Shows the exact mechanistic split across unfamiliar rooms:
    * At 8x8 pixel+token parity (224px, 64 tok): 22M frozen DINOv2-S beats 4.54B Qwen3.5-4B on BOTH
      OOD depth delta_1 (64.7% vs 60.7%, p_fam=7.7e-6) and OOD foreground IoU (22.5% vs 15.1%, p_fam=.033).
    * At 16x16 native token parity (DINOv2@224 vs Qwen@512, 256 tok): Qwen visual.merger jumps to
      38.1% pooled fgIoU (beating DINOv2 28.3%, p_fam=2.3e-5) while llm_vis catches up on depth (61.0% vs 62.6%)
      yet collapses on fgIoU (38.1% -> 6.4%) after passing through the LLM layers.
    * 5-room motor FT directionally drops DINOv2 OOD depth -30.0 pts (p_fam=.104, n.s.).

Panel (b): PR45-B Calibrated C_phi vs. Strong No-VLM Baselines (No-VLM Table & Per-Body Switch, N=324/arm)
  - Explicitly foregrounds the 1-line No-VLM Table (U=+0.173, 33.3% B0+B3 SR) and trivial Per-Body Switch
    (58.8% B0+B3 SR, U=+0.176 on B0+B3) alongside Joint-3x, Always-A, Open-Loop 9B, and Grounded 4B/7B/9B.

Panel (c): PR47-B Strictly Zero-Rule, Raw-Number 2x2 Visual-Body Grounding (High-Mastery 6 Tasks, zhurong, N=252/arm)
  - Zero prompt rules, zero thresholds, matched init_idx scenes:
    * Frozen 9B spontaneously switches A->B on 27/54 B3_intact (vs 0/54 open-loop, p_fam=1.2e-7) and beats
      halting proprio rule (+0.155 U, p_fam=.024) with 0.72 missing-target AUROC (vs 0.44 GroundingDINO).
    * Yet uncalibrated false accepts keep Grounded 9B (-0.194) and Joint-3x+9BGate (-0.107) significantly
      below Always-Halt (0.000, p_fam=.0004) and Open-Loop 9B (-0.024, p_fam=.0034).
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
R47A_P = REPO / "results/revival/r47_a_token_parity_probes/pr47_a_summary.json"
R47B_P = REPO / "results/revival/r47_b_zerorule_2x2_grounding/pr47_b_summary.json"
OUT_PDF = REPO / "paper/icml2027_main/figures/fig4_action_grounded_detachment.pdf"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 7.6,
    "axes.titlesize": 8.0,
    "axes.labelsize": 7.4,
    "xtick.labelsize": 6.2,
    "ytick.labelsize": 6.6,
    "legend.fontsize": 5.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def main() -> None:
    d45b = json.loads(R45B_P.read_text())
    d47a = json.loads(R47A_P.read_text())
    d47b = json.loads(R47B_P.read_text())

    fig = plt.figure(figsize=(11.6, 3.70))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.22, 1.00, 1.25], wspace=0.28, left=0.046, right=0.992, top=0.86, bottom=0.24)

    # =========================================================================
    # PANEL (a): PR47-A Exact Token-Parity (16x16) & Pixel+Token-Parity (8x8)
    # =========================================================================
    ax = fig.add_subplot(gs[0, 0])
    enc = d47a["encoders"]
    act = d47a["bottom_action_dinov2_16x16_by_seed"]
    act_d1 = float(np.mean([act[s]["unfamiliar_ood"]["depth_delta1"] * 100.0 for s in ("11", "22", "33")]))
    act_fg = float(np.mean([act[s]["unfamiliar_ood"]["seg_fg_iou_pooled"] * 100.0 for s in ("11", "22", "33")]))

    labels_a = [
        "Qwen224\nmerger\n(8x8)",
        "DINO224\npooled\n(8x8)",
        "Qwen512\nmerger\n(16x16)",
        "Qwen512\nllm_vis\n(16x16)",
        "DINO224\nnative\n(16x16)",
        "ActDINO\n5-rm FT\n(16x16)",
    ]
    d1_vals = [
        enc["frozen_qwen35_224_vis_merger"]["unfamiliar_ood"]["depth_delta1"] * 100.0,
        enc["frozen_dinov2_small_8x8"]["unfamiliar_ood"]["depth_delta1"] * 100.0,
        enc["frozen_qwen35_512_vis_merger"]["unfamiliar_ood"]["depth_delta1"] * 100.0,
        enc["frozen_qwen35_512_llm_vis"]["unfamiliar_ood"]["depth_delta1"] * 100.0,
        enc["frozen_dinov2_small_16x16"]["unfamiliar_ood"]["depth_delta1"] * 100.0,
        act_d1,
    ]
    fg_vals = [
        enc["frozen_qwen35_224_vis_merger"]["unfamiliar_ood"]["seg_fg_iou_pooled"] * 100.0,
        enc["frozen_dinov2_small_8x8"]["unfamiliar_ood"]["seg_fg_iou_pooled"] * 100.0,
        enc["frozen_qwen35_512_vis_merger"]["unfamiliar_ood"]["seg_fg_iou_pooled"] * 100.0,
        enc["frozen_qwen35_512_llm_vis"]["unfamiliar_ood"]["seg_fg_iou_pooled"] * 100.0,
        enc["frozen_dinov2_small_16x16"]["unfamiliar_ood"]["seg_fg_iou_pooled"] * 100.0,
        act_fg,
    ]

    x = np.arange(len(labels_a))
    w = 0.36
    ax.bar(x - w / 2, d1_vals, width=w, color="#2E86C1", edgecolor="#1B4F72", lw=0.55, label="OOD Depth $\\delta_1$ (%)")
    ax.bar(x + w / 2, fg_vals, width=w, color="#0F766E", edgecolor="#0A4C47", lw=0.55, label="OOD Fg Object IoU (%)")
    ax.axvline(1.5, color="#94A3B8", ls="--", lw=0.8)

    for i in range(len(labels_a)):
        ax.text(x[i] - w / 2, d1_vals[i] + 1.2, f"{d1_vals[i]:.1f}", ha="center", va="bottom", fontsize=5.1, color="#1B4F72", fontweight="bold")
        ax.text(x[i] + w / 2, fg_vals[i] + 1.2, f"{fg_vals[i]:.1f}", ha="center", va="bottom", fontsize=5.1, color="#0A4C47", fontweight="bold")

    ax.annotate("8x8 parity:\nDINO wins $\\delta_1$ & fgIoU",
                xy=(1.0, 69.0), xytext=(0.85, 86.0),
                fontsize=5.0, color="#1B4F72", fontweight="bold", ha="center",
                bbox=dict(boxstyle="round,pad=0.14", fc="#EFF6FF", ec="#BFDBFE", lw=0.55),
                arrowprops=dict(arrowstyle="->", color="#1B4F72", lw=0.7))
    ax.annotate("LLM erases fgIoU\n38.1%$\\to$6.4%\n(16x16 merger wins)",
                xy=(3 + w / 2, 11.5), xytext=(3.15, 85.0),
                fontsize=5.0, color="#991B1B", fontweight="bold", ha="center",
                bbox=dict(boxstyle="round,pad=0.14", fc="#FEF2F2", ec="#FECACA", lw=0.55),
                arrowprops=dict(arrowstyle="->", color="#991B1B", lw=0.7))

    ax.set_xticks(x)
    ax.set_xticklabels(labels_a, fontsize=5.4)
    ax.set_ylim(0, 108)
    ax.set_ylabel("Unfamiliar-Room Probe (%, $N_{\\mathrm{scene}}{=}30$)")
    ax.set_title("(a) Token-Parity Dense Probes (8x8 vs. 16x16)", fontweight="bold", pad=8)
    ax.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.95, edgecolor="#D5D8DC", fontsize=4.9)
    ax.grid(axis="y", ls=":", alpha=0.45)

    # =========================================================================
    # PANEL (b): PR45-B Calibrated C_phi vs. Strong No-VLM Baselines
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
    ax.axhline(0.173, color="#7C3AED", ls="--", lw=1.25, label="No-VLM Table (+0.173 U; 33% SR)")
    ax.bar(xb, u45, width=0.58, color=cols_b, edgecolor="#1F2937", lw=0.55)
    for i in range(len(arms_b)):
        ytxt = u45[i] + 0.022 if u45[i] >= 0 else u45[i] - 0.024
        va = "bottom" if u45[i] >= 0 else "top"
        ax.text(xb[i], ytxt, f"{u45[i]:+.2f}\n({sr45[i]:.0f}%)", ha="center", va=va, fontsize=5.3, fontweight="bold",
                color="#0F766E" if i >= 3 else "#334155")

    ax.annotate("Table matches VLM U;\nNo-VLM body switch hits\n58.8% B0+B3 SR (>45.4%)",
                xy=(4.8, 0.275), xytext=(1.55, 0.365),
                fontsize=5.0, color="#5B21B6", fontweight="bold", ha="center",
                bbox=dict(boxstyle="round,pad=0.14", fc="#F5F3FF", ec="#DDD6FE", lw=0.55),
                arrowprops=dict(arrowstyle="->", color="#5B21B6", lw=0.7))

    ax.set_xticks(xb)
    ax.set_xticklabels([l for _, l in arms_b], fontsize=5.9)
    ax.set_ylim(-0.52, 0.50)
    ax.set_ylabel("All-3-Body Utility $U$ (B0+B3 SR%)")
    ax.set_title("(b) Calibrated $\\mathcal{C}_\\phi$ vs. No-VLM Baselines", fontweight="bold", pad=8)
    ax.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.92, edgecolor="#D5D8DC", fontsize=5.1)
    ax.grid(axis="y", ls=":", alpha=0.45)

    # =========================================================================
    # PANEL (c): PR47-B Strictly Zero-Rule, Raw-Number 2x2 Grounding (zhurong)
    # =========================================================================
    ax = fig.add_subplot(gs[0, 2])
    st47 = d47b["arms"]
    arms_c = [
        ("no_vlm_always_a", "NoVLM\nAlw.A"),
        ("joint3x_raw", "Joint3x\nRaw"),
        ("no_vlm_proprio_halt_blocked", "Proprio\nHaltBlk"),
        ("no_vlm_gdino_proprio", "GDINO+\nProprio"),
        ("grounded_9b", "Grd 9B\n(0-rule)"),
        ("joint3x_grounded_9b", "J3x+\n9BGate"),
        ("open_loop_9b", "Open\n9B"),
        ("always_halt", "Always\nHalt"),
    ]
    xc = np.arange(len(arms_c))
    u47 = [st47[k]["u_ground"] for k, _ in arms_c]
    sr47 = [st47[k]["sr_rate"] * 100.0 for k, _ in arms_c]
    cols_c = ["#991B1B", "#DC2626", "#EA580C", "#B45309", "#0F766E", "#2563EB", "#64748B", "#94A3B8"]

    ax.axhline(0.0, color="#64748B", ls="-", lw=0.85)
    ax.bar(xc, u47, width=0.62, color=cols_c, edgecolor="#1F2937", lw=0.55)
    for i in range(len(arms_c)):
        if u47[i] < -0.01:
            ax.text(xc[i], u47[i] - 0.020, f"{u47[i]:+.2f}\n({sr47[i]:.0f}%)", ha="center", va="top", fontsize=5.0, fontweight="bold",
                    color="#0F766E" if i == 4 else ("#1D4ED8" if i == 5 else "#334155"))
        else:
            ax.text(xc[i], 0.020, f"{u47[i]:+.2f}\n(0%SR)", ha="center", va="bottom", fontsize=5.0, fontweight="bold", color="#475569")

    ax.annotate("Zero-rule 9B:\n27/54 B3-B ($p_{\\mathrm{fam}}{=}10^{-7}$)\n>ProprioHalt ($p_{\\mathrm{fam}}{=}.024$)",
                xy=(4.0, -0.32), xytext=(3.95, -0.68),
                fontsize=4.9, color="#0A4C47", fontweight="bold", ha="center",
                bbox=dict(boxstyle="round,pad=0.14", fc="#F0FDFB", ec="#99F6E4", lw=0.55),
                arrowprops=dict(arrowstyle="->", color="#0A4C47", lw=0.7))
    ax.annotate("Uncalibrated false accepts\nkeep all active arms $< 0$\n& gate helps J3x equally",
                xy=(5.2, -0.22), xytext=(6.05, -0.45),
                fontsize=4.9, color="#1D4ED8", fontweight="bold", ha="center",
                bbox=dict(boxstyle="round,pad=0.14", fc="#EFF6FF", ec="#BFDBFE", lw=0.55),
                arrowprops=dict(arrowstyle="->", color="#1D4ED8", lw=0.7))

    ax.set_xticks(xc)
    ax.set_xticklabels([l for _, l in arms_c], fontsize=5.4)
    ax.set_ylim(-0.84, 0.16)
    ax.set_ylabel("Zero-Rule Utility $U_{\\mathrm{ground}}$ (SR%)")
    ax.set_title("(c) Strictly Zero-Rule 2$\\times$2 Grounding (High-SR)", fontweight="bold", pad=8)
    ax.grid(axis="y", ls=":", alpha=0.45)

    OUT_PDF.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PDF, dpi=300)
    plt.close(fig)
    print(f"Saved {OUT_PDF}")


if __name__ == "__main__":
    main()
