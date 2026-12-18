"""Generate publication-grade Figure 4 for the ICML 2027 Main Track paper:
`fig4_action_grounded_detachment.pdf` — How Cognitive Intelligence Interacts with Multimodal Grounding.

Panel (a): PR44-A Embodied Visual Representation Probes vs. General Cognition (pi_1 Fig. 16 Test)
  - 3D EE Position MAE (cm) & Next-Action Linear R^2 (10% vs 100% probe data) vs REL_680 Zero-Shot Acc
  - Shows 22M DINOv2-Small (205x smaller) outperforms 4.5B VLM on 3D geometry (2.39 cm) & action dynamics (0.630 R^2)
    with 0% cognitive drift, while unfrozen-merger L1 collapses REL_680 (2.2%) and degrades spatial MAE (3.66 cm).

Panel (b): PR44-B/C Super-Additive Interaction of VLM Scale (4B -> 7B -> 9B) x Embodied Grounding (N=216 eps/arm)
  - Live MuJoCo Embodiment-Shift Bayes Utility U_ground = SR - FailedActRate across B1_short_reach + B2_weak_pinch
  - Without grounding (Arm 2 Open-Loop): NEGATIVE scaling (0.000 -> -0.046 -> -0.083; paralysis -> overconfidence)
  - With frozen Action-Layer Embodiment Contract C_phi (Arm 3 Grounded): MONOTONIC ZERO-COST SCALING (+0.125 -> +0.157 -> +0.204)
  - Conditional Execution Precision (Solve / Act): 73.7% -> 81.5% -> 86.7% (52/60) vs 25.9%-28.7% Joint VLAs!

Panel (c): PR44-B Standard Body (B0) Mid-Rollout Recovery (Natural 400-Step SR vs Mid-Episode Deletion Halts & Intact FH)
  - Honest trade-off: Grounded 4B hits 66.7% nat. SR (5/108 FH) + 47.2% del. halts; Grounded 7B boosts del. halts
    5.6% -> 58.3% (p=2.1e-5); 9B reaches 75.0% del. halts at higher intact FH (25%).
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
OUT_PDF = REPO / "paper/icml2027_main/figures/fig4_action_grounded_detachment.pdf"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.0,
    "axes.titlesize": 8.8,
    "axes.labelsize": 8.0,
    "xtick.labelsize": 7.3,
    "ytick.labelsize": 7.3,
    "legend.fontsize": 6.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
})

C_JOINT = "#C0392B"     # crimson (Arm 1 Joint VLA)
C_OPEN = "#D68910"      # amber (Arm 2 Open-Loop Detached)
C_GRND = "#1B7A6E"      # deep teal (Arm 3 Action-Grounded Detached)
C_DINO = "#2E6F9E"      # steel blue (22M bottom encoder)
C_RAW = "#6C7A89"       # slate gray


def main() -> None:
    d44a = json.loads(R44A_P.read_text())
    d44b = json.loads(R44B_P.read_text())

    fig, axes = plt.subplots(1, 3, figsize=(12.6, 3.35), gridspec_kw={"width_ratios": [1.08, 1.18, 1.05]})
    plt.subplots_adjust(left=0.052, right=0.988, top=0.84, bottom=0.19, wspace=0.28)

    # =========================================================================
    # Panel (a): PR44-A Embodied Visual Probes vs. General Cognition (Pareto)
    # =========================================================================
    ax = axes[0]
    encs = [
        ("frozen_qwen35_4b", "Frozen\nQwen3.5\n(4.5B)", C_RAW),
        ("l1_frozen_merger_qwen35_4b", "L1 Frz.\nMerger\n(4.5B)", "#5DADE2"),
        ("l1_unfrozen_merger_qwen35_4b", "L1 Unfrz.\nMerger\n(4.5B)", C_JOINT),
        ("frozen_dinov2_small", "Frozen\nDINOv2\n(22M)", C_DINO),
        ("bottom_action_dinov2_small", "Action\nDINOv2\n(22M)", C_GRND),
    ]
    x = np.arange(len(encs))
    w = 0.27
    act_r2_10 = [d44a["encoders"][k]["by_frac"]["f10"]["act_r2"] * 100 for k, _, _ in encs]
    act_r2_100 = [d44a["encoders"][k]["by_frac"]["f100"]["act_r2"] * 100 for k, _, _ in encs]
    rel_zs = [d44a["encoders"][k]["rel680_zs"] * 100 for k, _, _ in encs]
    ee_mae = [d44a["encoders"][k]["by_frac"]["f100"]["ee_mae_cm"] for k, _, _ in encs]

    b1 = ax.bar(x - w, act_r2_10, w, color="#A9CCE3", edgecolor="#2E6F9E", lw=0.7, label="Action $R^2$ (10% probe)")
    b2 = ax.bar(x, act_r2_100, w, color=C_DINO, edgecolor="#1B4F72", lw=0.7, label="Action $R^2$ (100% probe)")
    b3 = ax.bar(x + w, rel_zs, w, color=C_GRND, edgecolor="#0E4D45", lw=0.7, alpha=0.88, label="REL_680 ZS (%)")
    # Highlight collapse bar in crimson
    b3[2].set_facecolor(C_JOINT)
    b3[2].set_edgecolor("#7B241C")

    for i in range(len(encs)):
        ax.text(x[i], act_r2_100[i] + 1.4, f"{act_r2_100[i]:.0f}", ha="center", va="bottom", fontsize=6.4, color="#1B4F72", fontweight="bold")
        c_lbl = C_JOINT if i == 2 else "#0E4D45"
        ax.text(x[i] + w + 0.02, rel_zs[i] + 1.4, f"{rel_zs[i]:.0f}%", ha="center", va="bottom", fontsize=6.3, color=c_lbl, fontweight="bold")
        # Annotate 3D EE MAE cleanly inside/below top
        ax.text(x[i], 93.5, f"{ee_mae[i]:.2f}cm", ha="center", va="center", fontsize=6.2,
                bbox=dict(boxstyle="round,pad=0.16", fc="#F8F9F9", ec="#BFC9CA", lw=0.5),
                color=(C_GRND if i == 3 else "#2C3E50"), fontweight=("bold" if i == 3 else "normal"))

    ax.text(-0.48, 101.5, "3D EE MAE (lower=better):", fontsize=6.2, color="#566573", style="italic")
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl, _ in encs], fontsize=6.7)
    ax.set_ylim(0, 122)
    ax.set_ylabel("Score (% / $R^2\\times 100$)")
    ax.set_title("(a) Bottom-Layer Vision vs. Joint VLA (3 Seeds)", fontweight="bold", pad=8)
    ax.legend(loc="upper center", frameon=True, facecolor="white", framealpha=0.95, edgecolor="#D5D8DC", ncol=3,
              fontsize=5.9, handlelength=1.1, columnspacing=0.7, handletextpad=0.35)
    ax.grid(axis="y", ls=":", alpha=0.45)

    # =========================================================================
    # Panel (b): PR44-B/C Super-Additive VLM Scale x Grounding Interaction
    # =========================================================================
    ax = axes[1]
    sh = d44b["embodiment_shift_table"]

    # Reference horizontal lines for Arm 1 Joint VLAs & L4-Raw (Always-Act)
    u_j3 = sh["arm1_joint3x"]["pooled"]["u_ground"]
    u_j1 = sh["arm1_joint1x"]["pooled"]["u_ground"]
    u_raw = sh["l4_raw_nohalt"]["pooled"]["u_ground"]
    ax.axhline(0.0, color="#7F8C8D", ls="-", lw=0.8, alpha=0.7)
    ax.axhline(u_j3, color=C_JOINT, ls="--", lw=1.2, label=f"Arm 1 Joint-3× (9k): {u_j3:+.2f}")
    ax.axhline(u_raw, color=C_RAW, ls=":", lw=1.1, label=f"L4-Raw (Always-Act): {u_raw:+.2f}")

    tiers = [0, 1, 2]
    tier_lbls = ["Qwen3.5-4B\n(4B)", "Qwen2.5-VL\n(7B)", "Qwen3.5-9B\n(9B)"]
    u_open = [sh[f"arm2_open_{t}"]["pooled"]["u_ground"] for t in ("qwen35_4b", "qwen25_7b", "qwen35_9b")]
    u_grnd = [sh[f"arm3_grnd_{t}"]["pooled"]["u_ground"] for t in ("qwen35_4b", "qwen25_7b", "qwen35_9b")]
    prec_open = [100.0 * sh[f"arm2_open_{t}"]["pooled"]["solved"] / max(1, sh[f"arm2_open_{t}"]["pooled"]["solved"] + sh[f"arm2_open_{t}"]["pooled"]["failed_act"]) for t in ("qwen35_4b", "qwen25_7b", "qwen35_9b")]
    prec_grnd = [100.0 * sh[f"arm3_grnd_{t}"]["pooled"]["solved"] / max(1, sh[f"arm3_grnd_{t}"]["pooled"]["solved"] + sh[f"arm3_grnd_{t}"]["pooled"]["failed_act"]) for t in ("qwen35_4b", "qwen25_7b", "qwen35_9b")]

    # Per-seed scatter dots for visual honesty
    h54 = d44b["hypotheses_family54_grounding"]
    h55 = d44b["hypotheses_family55_vlm_scaling"]
    seeds_open = [h55["H_R44C_2_grounded_4b_gt_openloop_4b_shift_U"]["seed_b"],
                  h54["H_R44B_1_grounded_gt_openloop_7b_shift_U"]["seed_b"],
                  h55["H_R44C_3_grounded_9b_gt_openloop_9b_shift_U"]["seed_b"]]
    seeds_grnd = [h55["H_R44C_2_grounded_4b_gt_openloop_4b_shift_U"]["seed_a"],
                  h54["H_R44B_1_grounded_gt_openloop_7b_shift_U"]["seed_a"],
                  h55["H_R44C_3_grounded_9b_gt_openloop_9b_shift_U"]["seed_a"]]

    ax.plot(tiers, u_open, "-o", color=C_OPEN, lw=2.0, ms=6.2, label="Arm 2 Open-Loop (no feedback)")
    ax.plot(tiers, u_grnd, "-s", color=C_GRND, lw=2.2, ms=6.5, label="Arm 3 Grounded (+$\\mathcal{C}_\\phi$, 0 retrain)")

    for i in tiers:
        ax.scatter([i - 0.06, i, i + 0.06], seeds_open[i], color=C_OPEN, s=14, alpha=0.45, zorder=3)
        ax.scatter([i - 0.06, i, i + 0.06], seeds_grnd[i], color=C_GRND, s=16, alpha=0.50, zorder=3)
        ax.text(i, u_grnd[i] + 0.045, f"{u_grnd[i]:+.3f}\n({prec_grnd[i]:.0f}% prec.)", ha="center", va="bottom",
                fontsize=6.5, color="#0E4D45", fontweight="bold")
        y_off = -0.075 if i < 2 else -0.105
        ax.text(i, u_open[i] + y_off, f"{u_open[i]:+.3f}", ha="center", va="top",
                fontsize=6.6, color="#9A630B", fontweight="bold")

    # Annotate key Holm-significant interaction arrows cleanly in open whitespace
    ax.annotate("Grounded 4B > Open 9B\n($p_{\\mathrm{fam}}{=}.002^*$)", xy=(0.06, 0.105), xytext=(1.42, -0.32),
                fontsize=6.1, color="#1B4F72", fontweight="bold", ha="center",
                bbox=dict(boxstyle="round,pad=0.18", fc="#F4F8FB", ec="#A9CCE3", lw=0.6),
                arrowprops=dict(arrowstyle="->", color="#1B4F72", lw=0.9, ls="--", connectionstyle="arc3,rad=-0.12"))
    ax.text(1.0, 0.375, "Zero-cost 4B$\\to$9B upgrade: $p_{\\mathrm{fam}}{=}.036^*$", ha="center", va="top",
            fontsize=6.3, color=C_GRND, fontweight="bold")

    ax.set_xticks(tiers)
    ax.set_xticklabels(tier_lbls, fontsize=7.2)
    ax.set_xlim(-0.35, 2.38)
    ax.set_ylim(-0.52, 0.40)
    ax.set_ylabel("Bayes Utility $U_{\\text{ground}} = \\text{SR} - \\text{FailAct}$")
    ax.set_title("(b) Embodiment Shift: Scale $\\times$ Grounding ($N{=}216$/arm)", fontweight="bold", pad=8)
    ax.legend(loc="lower left", frameon=True, facecolor="white", framealpha=0.92, edgecolor="#D5D8DC", fontsize=6.2)
    ax.grid(axis="y", ls=":", alpha=0.45)

    # =========================================================================
    # Panel (c): PR44-B Standard Body (B0) Mid-Rollout Recovery (Natural + Pert)
    # =========================================================================
    ax = axes[2]
    b0 = d44b["b0_recovery_table"]
    cats = [
        ("arm1_joint3x", "Joint-3×\n(9k)"),
        ("l4_raw_nohalt", "L4-Raw\n(NoChk)"),
        ("arm2_open_qwen35_4b", "Open\n4B"),
        ("arm3_grnd_qwen35_4b", "Grnd\n4B"),
        ("arm2_open_qwen25_7b", "Open\n7B"),
        ("arm3_grnd_qwen25_7b", "Grnd\n7B"),
        ("arm2_open_qwen35_9b", "Open\n9B"),
        ("arm3_grnd_qwen35_9b", "Grnd\n9B"),
    ]
    xc = np.arange(len(cats))
    wc = 0.27
    nat_sr = [b0[k]["nat_sr"] * 100 for k, _ in cats]
    pert_h = [b0[k]["pert_halt_rate"] * 100 for k, _ in cats]
    int_fh = [100.0 * b0[k]["nat_intact_fh"] / b0[k]["nat_n"] for k, _ in cats]

    ax.bar(xc - wc, nat_sr, wc, color=C_DINO, label="B0 Natural SR (n=108)")
    ax.bar(xc, pert_h, wc, color=C_GRND, label="t=100 Del. Halt (n=36)")
    ax.bar(xc + wc, int_fh, wc, color=C_JOINT, alpha=0.82, label="Intact False Halt (%)")

    for i in range(len(cats)):
        y_sr = nat_sr[i] + (2.8 if i == 5 else 1.5)
        ax.text(xc[i] - wc, y_sr, f"{nat_sr[i]:.0f}", ha="center", va="bottom", fontsize=5.8, color="#1B4F72", fontweight="bold")
        if pert_h[i] > 0:
            ax.text(xc[i], pert_h[i] + 1.4, f"{pert_h[i]:.0f}", ha="center", va="bottom", fontsize=5.8, color="#0E4D45", fontweight="bold")
        if int_fh[i] >= 4:
            ax.text(xc[i] + wc, int_fh[i] + 1.4, f"{int_fh[i]:.0f}", ha="center", va="bottom", fontsize=5.5, color="#922B21")

    ax.annotate("7B Del. Halt:\n5.6$\\to$58.3% ($p_{\\mathrm{all}}{=}.008$)", xy=(5.0, 62.0), xytext=(5.35, 96.0),
                fontsize=6.0, color="#0E4D45", fontweight="bold", ha="center",
                bbox=dict(boxstyle="round,pad=0.18", fc="#F2FBF9", ec="#A3D5CC", lw=0.6),
                arrowprops=dict(arrowstyle="->", color="#0E4D45", lw=0.85))

    ax.set_xticks(xc)
    ax.set_xticklabels([lbl for _, lbl in cats], fontsize=6.4)
    ax.set_ylim(0, 116)
    ax.set_ylabel("Rate (%)")
    ax.set_title("(c) B0 Mid-Rollout Recovery (400-Step Cap)", fontweight="bold", pad=8)
    ax.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.92, edgecolor="#D5D8DC", fontsize=6.1)
    ax.grid(axis="y", ls=":", alpha=0.45)

    OUT_PDF.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PDF, dpi=300)
    print(f"Saved {OUT_PDF}")


if __name__ == "__main__":
    main()
