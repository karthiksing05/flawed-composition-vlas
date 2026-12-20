"""Generate Zhuang Liu Lab Figure Guide-compliant Figure 4 directly from PR49-A & PR49-B JSONs.

  (a) PR49-A: Strict-downward native-512^2 visual geometry across Qwen3.5-4B depth
      (vis_merger -> L8 -> L16 -> L24 -> L32) vs. DINOv2-Large@448 (304M) & image-free priors.
  (b) PR49-B Stage 1: Full 3-order cyclic Latin-square inverse-control accuracy across
      3 interface regimes (Raw, Formula, Typed Contract) x 2 modalities x 2 VLM families (N_task=12).
  (c) PR49-B Stage 2: Deterministic 72/72 CRN live MuJoCo decision utility U on brand-new seeds
      {101,112,123} and virgin starts inits[10..15] (N=216/arm, equal 1-scalar global calibration).
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO = Path(__file__).resolve().parent.parent
REV = REPO / "results" / "revival"
MAIN_FIG = REPO / "paper" / "icml2027_main" / "figures"
POS_FIG = REPO / "paper" / "icml2027_position" / "figures"
MAIN_FIG.mkdir(parents=True, exist_ok=True)
POS_FIG.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "mathtext.fontset": "dejavusans",
    "font.size": 9.8,
    "axes.titlesize": 10.6,
    "axes.labelsize": 9.8,
    "xtick.labelsize": 8.6,
    "ytick.labelsize": 8.8,
    "legend.fontsize": 7.8,
    "axes.edgecolor": "#000000",
    "text.color": "#000000",
    "axes.labelcolor": "#000000",
    "xtick.color": "#000000",
    "ytick.color": "#000000",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

C_INDIGO = "#483e8c"   # Zhuang Liu recommended indigo (delocalized / typed / L4)
C_BLUE = "#1b76d2"     # Zhuang Liu recommended blue (depth / second family)
C_CORAL = "#dc8969"    # Zhuang Liu recommended terracotta (coupled / raw / mask decay)
C_AMBER = "#d99b26"    # Ochre amber (formula / proprio)
C_SLATE = "#475569"    # Neutral reference


def make_fig4() -> None:
    d49a = json.loads((REV / "r49_a_native512_residual_probes" / "pr49_a_summary.json").read_text())
    d49b = json.loads((REV / "r49_b_crn_latinsquare_typed_grounding" / "pr49_b_summary.json").read_text())

    fig, axes = plt.subplots(
        1, 3, figsize=(11.8, 3.65),
        gridspec_kw={"width_ratios": [1.14, 1.08, 1.42], "wspace": 0.26},
    )

    # =========================================================================
    # Panel (a): PR49-A Native-512^2 Layer-Wise Depth vs. Mask Geometry
    # =========================================================================
    ax = axes[0]
    lin = d49a["linear_probes"]
    mlp = d49a["residual_mlp_probes"]
    ifree = d49a["image_free_baselines"]["unfamiliar_ood"]

    layers = ["qwen512_vis_merger", "qwen512_llm_L8", "qwen512_llm_L16", "qwen512_llm_L24", "qwen512_llm_L32"]
    xl = np.arange(len(layers))
    x_lbl = ["Merger", "L8", "L16", "L24", "L32"]

    d1_lin = [lin[k]["unfamiliar_ood"]["depth_delta1_pooled"] * 100 for k in layers]
    d1_mlp = [mlp[k]["unfamiliar_ood"]["depth_delta1_pooled"] * 100 for k in layers]
    fg_lin = [lin[k]["unfamiliar_ood"]["seg_fg_iou_pooled"] * 100 for k in layers]
    fg_mlp = [mlp[k]["unfamiliar_ood"]["seg_fg_iou_pooled"] * 100 for k in layers]

    dino_d1_mlp = mlp["dinov2_large_448_16x16"]["unfamiliar_ood"]["depth_delta1_pooled"] * 100
    dino_fg_mlp = mlp["dinov2_large_448_16x16"]["unfamiliar_ood"]["seg_fg_iou_pooled"] * 100

    ax.grid(axis="y", linestyle="--", alpha=0.28, color="#64748B", zorder=0)
    ax.plot(xl, d1_mlp, "-o", color=C_BLUE, lw=1.7, ms=4.8, label="Depth $\\delta_1$ (ResMLP)", zorder=4)
    ax.plot(xl, d1_lin, "--s", color=C_BLUE, lw=1.25, ms=4.2, alpha=0.80, label="Depth $\\delta_1$ (Linear)", zorder=4)
    ax.plot(xl, fg_lin, "-^", color=C_CORAL, lw=1.7, ms=5.0, label="Object fgIoU (Linear)", zorder=4)
    ax.plot(xl, fg_mlp, "--D", color=C_INDIGO, lw=1.35, ms=4.2, label="Object fgIoU (ResMLP)", zorder=4)

    # Image-free spatial priors & DINOv2-Large@448 reference markers
    ax.axhline(ifree["depth_delta1_pooled"] * 100, color=C_BLUE, ls=":", lw=0.95, zorder=2)
    ax.axhline(ifree["seg_fg_iou_pooled"] * 100, color=C_CORAL, ls=":", lw=0.95, zorder=2)
    ax.text(4.05, ifree["depth_delta1_pooled"] * 100 + 1.5, f"Prior $\\delta_1$: {ifree['depth_delta1_pooled']*100:.1f}%", ha="right", fontsize=7.6, color=C_BLUE)
    ax.text(4.05, ifree["seg_fg_iou_pooled"] * 100 - 4.8, f"Prior fgIoU: {ifree['seg_fg_iou_pooled']*100:.1f}%", ha="right", fontsize=7.6, color="#9A3412")

    ax.scatter([0.0], [dino_d1_mlp], marker="*", s=84, color="#000000", zorder=6)
    ax.text(0.16, dino_d1_mlp + 1.8, f"DINOv2-L: {dino_d1_mlp:.1f}%", fontsize=7.8, color="#000000")
    ax.scatter([0.0], [dino_fg_mlp], marker="*", s=64, color="#000000", zorder=6)
    ax.text(0.16, dino_fg_mlp - 1.5, f"DINOv2-L fg: {dino_fg_mlp:.1f}%", fontsize=7.5, color="#000000")

    ax.set_xticks(xl)
    ax.set_xticklabels(x_lbl, fontsize=8.8)
    ax.set_yticks([0, 20, 40, 60, 80])
    ax.set_ylim(4, 88)
    ax.set_ylabel("Unfamiliar-room OOD (%)")
    ax.set_title("(a) Native-$512^2$ layer geometry", fontweight="normal", pad=6)
    ax.legend(loc="center right", bbox_to_anchor=(1.0, 0.56), frameon=True, edgecolor="#000000", framealpha=0.94, fontsize=7.2, handlelength=1.5)

    # =========================================================================
    # Panel (b): PR49-B Stage 1 — 3-Order Cyclic Latin-Square Inverse Control
    # =========================================================================
    ax = axes[1]
    s1 = d49b["stage1_latin_square"]
    groups = ["Qwen3.5-9B\n(image)", "Qwen2.5-7B\n(image)", "Qwen3.5-9B\n(text-only)"]
    raw_v = [
        s1["qwen35_9b"]["image"]["raw_zero_rule"]["latin_inverse_acc_mean"] * 100,
        s1["qwen25_7b"]["image"]["raw_zero_rule"]["latin_inverse_acc_mean"] * 100,
        s1["qwen35_9b"]["text_only"]["raw_zero_rule"]["latin_inverse_acc_mean"] * 100,
    ]
    rul_v = [
        s1["qwen35_9b"]["image"]["rule_stated"]["latin_inverse_acc_mean"] * 100,
        s1["qwen25_7b"]["image"]["rule_stated"]["latin_inverse_acc_mean"] * 100,
        s1["qwen35_9b"]["text_only"]["rule_stated"]["latin_inverse_acc_mean"] * 100,
    ]
    typ_v = [
        s1["qwen35_9b"]["image"]["typed_contract"]["latin_inverse_acc_mean"] * 100,
        s1["qwen25_7b"]["image"]["typed_contract"]["latin_inverse_acc_mean"] * 100,
        s1["qwen35_9b"]["text_only"]["typed_contract"]["latin_inverse_acc_mean"] * 100,
    ]

    xb = np.arange(len(groups))
    wb = 0.25
    ax.grid(axis="y", linestyle="--", alpha=0.28, color="#64748B", zorder=0)
    ax.bar(xb - wb, raw_v, wb, color=C_CORAL, edgecolor="#000000", lw=0.45, label="Raw numbers", zorder=3)
    ax.bar(xb, rul_v, wb, color=C_AMBER, edgecolor="#000000", lw=0.45, label="Formula stated", zorder=3)
    ax.bar(xb + wb, typ_v, wb, color=C_INDIGO, edgecolor="#000000", lw=0.45, label="Typed contract $C_{\\mathrm{kin}}$", zorder=3)
    ax.axhline(33.3, color="#000000", ls="--", lw=0.85, label="Default-1.0x floor (33.3%)", zorder=4)

    halo = dict(facecolor="white", edgecolor="none", pad=0.35, alpha=0.90)
    for i in range(len(groups)):
        ax.text(xb[i] - wb, raw_v[i] + 1.8, f"{raw_v[i]:.0f}", ha="center", va="bottom", fontsize=7.9, color="#000000", bbox=halo, zorder=6)
        ax.text(xb[i], rul_v[i] + 1.8, f"{rul_v[i]:.0f}", ha="center", va="bottom", fontsize=7.9, color="#000000", bbox=halo, zorder=6)
        ax.text(xb[i] + wb, typ_v[i] + 1.8, f"{typ_v[i]:.0f}", ha="center", va="bottom", fontsize=8.1, color="#000000", bbox=halo, zorder=6)

    ax.set_xticks(xb)
    ax.set_xticklabels(groups, fontsize=8.5)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_ylim(0, 108)
    ax.set_ylabel("Latin-square inverse acc. (%)")
    ax.set_title("(b) Interface typing across 2 VLM families", fontweight="normal", pad=6)
    ax.legend(loc="upper left", frameon=True, edgecolor="#000000", framealpha=0.95, fontsize=7.3, handlelength=1.3)

    # =========================================================================
    # Panel (c): PR49-B Stage 2 — Deterministic CRN Live Utility U (72/72 CRN)
    # =========================================================================
    ax = axes[2]
    lv = d49b["stage2_live_crn"]
    u_orc = float(d49b["realized_crn_oracle_ceiling_u"])

    arms_c = [
        ("Joint-3x\nraw", lv["joint3x_raw"]["utility"], C_CORAL),
        ("Joint-3x\n+Typ. 9B", lv["typed_9b_global_cal_joint3x"]["utility"], C_CORAL),
        ("Open\n9B", lv["open_loop_9b"]["utility"], C_SLATE),
        ("Raw 9B\n(L4)", lv["raw_9b_global_cal"]["utility"], C_AMBER),
        ("Proprio\nswitch", lv["no_vlm_proprio_switch"]["utility"], C_BLUE),
        ("GDINO\n(1D)", lv["no_vlm_gdino_global_proprio"]["utility"], C_BLUE),
        ("Typ. 7B\n(L4)", lv["typed_qwen25_7b_global_cal"]["utility"], "#7c72bd"),
        ("Typ. 9B\n(L4)", lv["typed_9b_global_cal"]["utility"], C_INDIGO),
    ]
    xc = np.arange(len(arms_c))
    vals_c = [v for _, v, _ in arms_c]
    cols_c = [c for _, _, c in arms_c]

    ax.grid(axis="y", linestyle="--", alpha=0.28, color="#64748B", zorder=0)
    ax.bar(xc, vals_c, width=0.62, color=cols_c, edgecolor="#000000", lw=0.45, zorder=3)
    ax.axhline(0.0, color="#000000", lw=0.9, zorder=4)
    ax.axhline(u_orc, color=C_INDIGO, ls="--", lw=0.95, zorder=4)
    ax.text(7.35, u_orc - 0.03, f"CRN oracle ceiling ({u_orc:+.2f})", ha="right", va="top", fontsize=7.6, color=C_INDIGO)

    for i, v in enumerate(vals_c):
        va = "bottom" if v >= 0 else "top"
        off = 0.025 if v >= 0 else -0.032
        ax.text(xc[i], v + off, f"{v:+.2f}", ha="center", va=va, fontsize=7.7, color="#000000")

    ax.set_xticks(xc)
    ax.set_xticklabels([n for n, _, _ in arms_c], fontsize=7.6)
    ax.set_yticks([-0.6, -0.4, -0.2, 0.0, 0.2, 0.4])
    ax.set_ylim(-0.76, 0.48)
    ax.set_ylabel("Live CRN decision utility $U$")
    ax.set_title("(c) Deterministic CRN live utility ($N{=}216$/arm)", fontweight="normal", pad=6)

    fig.subplots_adjust(left=0.05, right=0.99, top=0.89, bottom=0.17, wspace=0.27)
    for d_out in (MAIN_FIG, POS_FIG):
        p_pdf = d_out / "fig4_action_grounded_detachment.pdf"
        fig.savefig(p_pdf, bbox_inches="tight", pad_inches=0.05, dpi=240)
        print(f"Saved {p_pdf}")
    plt.close(fig)


if __name__ == "__main__":
    make_fig4()
