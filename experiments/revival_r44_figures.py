"""Generate publication-grade Figure 4 for the ICML 2027 Main Track paper:
`fig4_action_grounded_detachment.pdf` — Native-512px Layer-Depth Geometry Divergence (PR48-A),
Zero-Rule Surface Magnitude Matching vs. Inverse Physics (PR48-B Stage 1), and Held-Out Live Utility
vs. Oracle Ceiling & Sanity-Checked Count-GDINO (PR48-B Stage 2).
"""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = Path(__file__).resolve().parent.parent
R48A_P = REPO / "results/revival/r48_a_native512_layer_probes/pr48_a_summary.json"
R48B_P = REPO / "results/revival/r48_b_doseresponse_and_calibrated_grounding/pr48_b_summary.json"
OUT_PDF = REPO / "paper/icml2027_main/figures/fig4_action_grounded_detachment.pdf"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 7.5,
    "axes.titlesize": 7.9,
    "axes.labelsize": 7.2,
    "xtick.labelsize": 6.2,
    "ytick.labelsize": 6.4,
    "legend.fontsize": 5.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def main() -> None:
    d48a = json.loads(R48A_P.read_text())
    d48b = json.loads(R48B_P.read_text())

    fig = plt.figure(figsize=(11.6, 3.65))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.22, 1.05, 1.25], wspace=0.28, left=0.048, right=0.988, top=0.86, bottom=0.20)

    # =========================================================================
    # PANEL (a): PR48-A Native-512px Layer-Depth Divergence (Linear & 2L-MLP)
    # =========================================================================
    ax = fig.add_subplot(gs[0, 0])
    lin = d48a["linear_probes"]
    mlp = d48a["mlp_probes"]

    layers = ["qwen512_vis_merger", "qwen512_llm_L8", "qwen512_llm_L16", "qwen512_llm_L24", "qwen512_llm_L32"]
    x_q = np.array([1.2, 2.2, 3.2, 4.2, 5.2])

    d1_lin = [lin[k]["unfamiliar_ood"]["depth_delta1"] * 100.0 for k in layers]
    d1_mlp = [mlp[k]["unfamiliar_ood"]["depth_delta1"] * 100.0 for k in layers]
    fg_lin = [lin[k]["unfamiliar_ood"]["seg_fg_iou_pooled"] * 100.0 for k in layers]
    fg_mlp = [mlp[k]["unfamiliar_ood"]["seg_fg_iou_pooled"] * 100.0 for k in layers]

    dino_d1 = lin["dinov2_448_16x16"]["unfamiliar_ood"]["depth_delta1"] * 100.0
    dino_fg = lin["dinov2_448_16x16"]["unfamiliar_ood"]["seg_fg_iou_pooled"] * 100.0

    # DINOv2@448 matched 32x32->16x16 reference markers at x=0
    ax.scatter([0.0], [dino_d1], s=42, marker="D", color="#1D4ED8", zorder=5, label="DINO@448 (22M, Lin)")
    ax.scatter([0.0], [dino_fg], s=42, marker="D", color="#DC2626", zorder=5)
    ax.text(0.0, dino_d1 + 2.3, f"{dino_d1:.1f}", ha="center", va="bottom", fontsize=5.2, color="#1D4ED8", fontweight="bold")
    ax.text(0.0, dino_fg - 4.8, f"{dino_fg:.1f}", ha="center", va="top", fontsize=5.2, color="#DC2626", fontweight="bold")
    ax.axvline(0.6, color="#94A3B8", ls=":", lw=0.8)

    # Qwen3.5-4B 5-depth trajectories
    ax.plot(x_q, d1_mlp, "-o", color="#1D4ED8", lw=1.6, ms=4.2, label="Qwen Depth $\\delta_1$ (2L-MLP)")
    ax.plot(x_q, d1_lin, "--s", color="#60A5FA", lw=1.2, ms=3.5, label="Qwen Depth $\\delta_1$ (Lin)")
    ax.plot(x_q, fg_mlp, "-o", color="#DC2626", lw=1.6, ms=4.2, label="Qwen Fg IoU (2L-MLP)")
    ax.plot(x_q, fg_lin, "--s", color="#F87171", lw=1.2, ms=3.5, label="Qwen Fg IoU (Lin)")

    # Key point labels
    ax.text(x_q[0], d1_mlp[0] + 2.3, f"{d1_mlp[0]:.1f}", ha="center", va="bottom", fontsize=5.0, color="#1D4ED8", fontweight="bold")
    ax.text(x_q[2], d1_mlp[2] + 2.0, f"{d1_mlp[2]:.1f}", ha="center", va="bottom", fontsize=5.2, color="#1D4ED8", fontweight="bold")
    ax.text(x_q[4], d1_mlp[4] + 2.0, f"{d1_mlp[4]:.1f}", ha="center", va="bottom", fontsize=5.0, color="#1D4ED8")
    ax.text(x_q[0], fg_mlp[0] - 4.2, f"{fg_mlp[0]:.1f}", ha="center", va="top", fontsize=5.1, color="#DC2626", fontweight="bold")
    ax.text(x_q[4], fg_mlp[4] + 2.0, f"{fg_mlp[4]:.1f}", ha="center", va="bottom", fontsize=5.1, color="#DC2626", fontweight="bold")
    ax.text(x_q[4], fg_lin[4] - 3.6, f"{fg_lin[4]:.1f}", ha="center", va="top", fontsize=5.0, color="#B91C1C")

    ax.annotate("MLP fgIoU drops -28.8 pts\n($p_{\\mathrm{all}}{=}6.5{\\times}10^{-7}$)",
                xy=(x_q[4], fg_mlp[4]), xytext=(2.75, 13.0),
                fontsize=4.9, color="#991B1B", fontweight="bold", ha="center",
                bbox=dict(boxstyle="round,pad=0.16", fc="#FEF2F2", ec="#FECACA", lw=0.55),
                arrowprops=dict(arrowstyle="->", color="#991B1B", lw=0.75))

    ax.set_xticks([0.0] + list(x_q))
    ax.set_xticklabels(["DINO\n@448", "Merger\n/ L0", "L8", "L16", "L24", "L32\n(Final)"], fontsize=5.6)
    ax.set_ylim(4, 106)
    ax.set_ylabel("Unfamiliar-Room OOD Probe (%, $N_{\\mathrm{scene}}{=}30$)")
    ax.set_title("(a) Native 512px Layer Divergence (PR48-A)", fontweight="bold", pad=4)
    ax.grid(axis="y", ls=":", alpha=0.4)
    ax.legend(loc="upper center", frameon=True, framealpha=0.92, ncol=2, fontsize=4.8, columnspacing=0.6, handlelength=1.4, borderpad=0.25)

    # =========================================================================
    # PANEL (b): PR48-B Stage 1 — Surface Magnitude Matching vs. Inverse Physics
    # =========================================================================
    ax = fig.add_subplot(gs[0, 1])
    bg = d48b["stage1_doseresponse_9b"]["by_gain"]
    gains = [0.35, 0.60, 1.00, 1.40, 2.00]
    xg = np.arange(len(gains))
    p10 = [bg[f"{g:.2f}"]["mean_p_10x"] for g in gains]
    p25 = [bg[f"{g:.2f}"]["mean_p_25x"] for g in gains]
    p05 = [bg[f"{g:.2f}"]["mean_p_05x"] for g in gains]
    ph  = [bg[f"{g:.2f}"]["mean_p_halt"] for g in gains]

    ax.plot(xg, p25, "-o", color="#DC2626", lw=1.7, ms=4.5, label="$P(\\mathrm{2.5\\times\\ Amp.})$ [wrong sign!]")
    ax.plot(xg, p10, "-s", color="#1D4ED8", lw=1.4, ms=4.0, label="$P(\\mathrm{1.0\\times\\ Nom.})$")
    ax.plot(xg, p05, "-^", color="#0F766E", lw=1.4, ms=4.2, label="$P(\\mathrm{0.5\\times\\ Atten.})$")
    ax.plot(xg, ph,  ":d", color="#64748B", lw=1.1, ms=3.4, label="$P(\\mathrm{HALT})$")

    ax.text(xg[0] + 0.14, p25[0] - 0.010, f"{p25[0]:.2f}", ha="left", va="top", fontsize=5.0, color="#DC2626", fontweight="bold")
    ax.text(xg[2], p25[2] + 0.025, f"{p25[2]:.2f}", ha="center", va="bottom", fontsize=5.0, color="#DC2626", fontweight="bold")
    ax.text(xg[4], p25[4] + 0.028, f"{p25[4]:.2f}", ha="center", va="bottom", fontsize=5.0, color="#DC2626", fontweight="bold")
    ax.text(xg[2], p10[2] + 0.026, f"{p10[2]:.2f}", ha="center", va="bottom", fontsize=5.0, color="#1D4ED8", fontweight="bold")
    ax.text(xg[0], p05[0] + 0.028, f"{p05[0]:.2f}", ha="center", va="bottom", fontsize=5.0, color="#0F766E", fontweight="bold")

    ax.annotate("Spearman $\\bar{\\rho}{=}+0.606$\n($p_{\\mathrm{all}}{=}6.8{\\times}10^{-23}$)\nPicks 2.5x when 2x TOO FAST!",
                xy=(4, p25[4]), xytext=(3.15, 0.72),
                fontsize=4.8, color="#991B1B", fontweight="bold", ha="center",
                bbox=dict(boxstyle="round,pad=0.16", fc="#FEF2F2", ec="#FECACA", lw=0.55),
                arrowprops=dict(arrowstyle="->", color="#991B1B", lw=0.75))

    ax.set_xticks(xg)
    ax.set_xticklabels([f"{g:.2f}" for g in gains], fontsize=6.0)
    ax.set_xlabel("Measured Velocity Gain $g$ (Nominal $=1.00$)")
    ax.set_ylim(0.0, 0.94)
    ax.set_ylabel("Frozen Qwen3.5-9B Choice Prob.")
    ax.set_title("(b) Magnitude Matching vs. $1/g$ Physics", fontweight="bold", pad=4)
    ax.grid(axis="y", ls=":", alpha=0.4)
    ax.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=4.9, borderpad=0.22)

    # =========================================================================
    # PANEL (c): PR48-B Stage 2 — Live Utility vs. Oracle Ceiling & Count-GDINO
    # =========================================================================
    ax = fig.add_subplot(gs[0, 2])
    arms = d48b["arms"]
    oracle_u = float(d48b["realized_vs_expected"]["oracle_gate_ceiling_l4_U"])

    rows_c = [
        ("Always-Halt (ref)", 0.0, "#64748B", "0% SR"),
        ("Count-GDINO+Prop.", arms["no_vlm_count_gdino_proprio"]["U"], "#0F766E", f"{arms['no_vlm_count_gdino_proprio']['sr']*100:.1f}% SR"),
        ("Open-Loop 9B", arms["open_loop_9b"]["U"], "#94A3B8", f"{arms['open_loop_9b']['sr']*100:.1f}% SR"),
        ("Cal-9B (L4, 1D $\\tau$)", arms["grounded_9b_cal"]["U"], "#2563EB", f"{arms['grounded_9b_cal']['sr']*100:.1f}% SR"),
        ("Cal-9B (Joint-3x)", arms["joint3x_grounded_9b_cal"]["U"], "#6366F1", f"{arms['joint3x_grounded_9b_cal']['sr']*100:.1f}% SR"),
        ("Proprio Switch", arms["no_vlm_proprio_switch"]["U"], "#0EA5E9", f"{arms['no_vlm_proprio_switch']['sr']*100:.1f}% SR"),
        ("Raw 9B (L4)", arms["grounded_9b_raw"]["U"], "#F59E0B", f"{arms['grounded_9b_raw']['sr']*100:.1f}% SR"),
        ("Always-A (L4)", arms["no_vlm_always_a"]["U"], "#FB923C", f"{arms['no_vlm_always_a']['sr']*100:.1f}% SR"),
        ("Joint-3x Raw", arms["joint3x_raw"]["U"], "#DC2626", f"{arms['joint3x_raw']['sr']*100:.1f}% SR"),
    ]
    y_c = np.arange(len(rows_c))[::-1]
    vals_c = [r[1] for r in rows_c]
    cols_c = [r[2] for r in rows_c]

    ax.barh(y_c, vals_c, height=0.62, color=cols_c, edgecolor="#1E293B", lw=0.45, alpha=0.92)
    ax.axvline(0.0, color="#1E293B", lw=0.9)
    ax.axvline(oracle_u, color="#15803D", ls="--", lw=1.2)
    ax.text(oracle_u - 0.012, 0.85, f"Oracle L4\nCeiling\n({oracle_u:+.3f})",
            ha="right", va="center", fontsize=5.0, color="#15803D", fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.15", fc="#F0FDF4", ec="#BBF7D0", lw=0.5))

    for yi, (lbl, val, _, sr_txt) in zip(y_c, rows_c):
        if abs(val) < 0.02:
            ax.text(0.012, yi, f"{val:+.3f} ({sr_txt})", ha="left", va="center", fontsize=5.1, color="#1E293B", fontweight="bold")
        else:
            ax.text(val - 0.012, yi, f"{val:+.3f}", ha="right", va="center", fontsize=5.1, color="#1E293B", fontweight="bold")
            ax.text(0.012, yi, sr_txt, ha="left", va="center", fontsize=4.9, color="#475569")

    ax.set_yticks(y_c)
    ax.set_yticklabels([r[0] for r in rows_c], fontsize=5.7)
    ax.set_xlim(-0.56, 0.25)
    ax.set_xlabel("Live Utility $U_{\\mathrm{ground}}$ ($N{=}216$/arm, 67% Intact)")
    ax.set_title("(c) Held-Out Live Grounding vs. Baselines", fontweight="bold", pad=4)
    ax.grid(axis="x", ls=":", alpha=0.4)

    OUT_PDF.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PDF, dpi=300)
    out_png = OUT_PDF.with_suffix(".png")
    fig.savefig(out_png, dpi=220)
    plt.close(fig)
    print(f"Saved {OUT_PDF} and {out_png}")


if __name__ == "__main__":
    main()
