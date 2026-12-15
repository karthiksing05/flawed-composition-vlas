"""Generate upgraded ICML 2027 Position Paper Figures 1, 2, and 3 directly from verified JSON results.

- fig1_l1_l4_rua_architecture.pdf:
    (a) L1--L4 architectural wiring spine showing severed couplings and Hybrid L4 design;
    (b) Cognitive capacity across deployed 7.5B VLA ladder vs. 4B--9B RUAs and PR38-A closed-loop
        vision-only Qwen3.5-4B Visuomotor Coupling Dilemma (REL_680 CV/ZS + Live MuJoCo SR).
- fig2_l3_vs_l4_edge_control.pdf:
    (a) PR38-B Powered 12-Skill 3-Room Continual Isolation behind 16-skill live router (960 eps);
    (b) PR38-C Powered Non-Privileged RGB-Only Hybrid L4 Decoupled Combination (750 eps, 0 depth);
    (c) PR36-B2 Clean 512px L3b/L4-Edge Mid-Rollout Perturbation Halting (180 eps).
- fig3_mechanistic_visuals.pdf (Appendix mechanistic dissection):
    (a) Real REL_680 minimal pair (FRESH_R49) + blank-LM / pixel chance controls;
    (b) Full PR38-A 2x4 LR x Coupling closed-loop SR vs. REL_680 AUROC trade-off;
    (c) PR38-B 12-Skill 3-Room sequential arrival-order heatmap (Base + T1..T12).
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
from PIL import Image

REPO = Path(__file__).resolve().parent.parent
REV = REPO / "results" / "revival"
FIG_DIR = REPO / "paper" / "icml2027_position" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.0,
    "axes.titlesize": 8.6,
    "axes.labelsize": 8.0,
    "xtick.labelsize": 7.3,
    "ytick.labelsize": 7.3,
    "legend.fontsize": 6.9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

C_L1 = "#C63D2F"      # Brick red (coupled / monolithic)
C_L2 = "#D97706"      # Amber (latent-coupled / L2-KI)
C_L3 = "#3B82F6"      # Cobalt blue (L3 half-detached)
C_L4 = "#0F766E"      # Deep teal (L4 decoupled / Hybrid L4)
C_L4L = "#14B8A6"     # Bright teal (L4-Tools / ZS)
C_GRAY = "#64748B"    # Slate gray
C_BASE = "#334155"    # Dark slate


def _draw_box(ax, x, y, w, h, text, fc, ec, tc="#111827", fs=6.8, bold=False, lw=1.0, ls="-"):
    p = patches.FancyBboxPatch(
        (x, y), w, h, boxstyle="round,pad=0.012,rounding_size=0.025",
        facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=3,
    )
    ax.add_patch(p)
    ax.text(
        x + w / 2, y + h / 2, text, ha="center", va="center",
        fontsize=fs, color=tc, fontweight=("bold" if bold else "normal"), zorder=4,
    )


def _draw_arrow(ax, x1, y1, x2, y2, color="#334155", lw=1.0, ls="-", style="->"):
    ax.annotate(
        "", xy=(x2, y2), xytext=(x1, y1),
        arrowprops=dict(arrowstyle=style, color=color, lw=lw, ls=ls, shrinkA=1, shrinkB=1),
        zorder=2,
    )


# ===========================================================================
# FIGURE 1: L1-L4 WIRING SPINE + VISUOMOTOR COUPLING DILEMMA & DEPLOYED LADDER
# ===========================================================================
def make_fig1() -> None:
    d38a = json.loads((REV / "r38_a_vision_closedloop_factorial" / "pr38_a_summary.json").read_text())
    d37a2 = json.loads((REV / "r37_a2_clean_ki_factorial" / "pr37_a2_summary.json").read_text())
    d36a = json.loads((REV / "r36_a_causal_coupling" / "pr36_a_summary.json").read_text())

    fig = plt.figure(figsize=(10.8, 3.85))
    gs = fig.add_gridspec(1, 2, width_ratios=[0.98, 1.42], wspace=0.22)

    # --- Panel (a): Clean L1-L4 Architectural Spine ---
    ax = fig.add_subplot(gs[0, 0])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.set_title("(a) L1 → L4 Architectural Spine", fontweight="bold", pad=8)

    rows = [
        ("L1", 0.77, "#FEE2E2", C_L1, "Monolithic VLA\n(OpenVLA / OFT)", "Shared VLM + Merger + Action\nMotor grad → Cognitive erosion"),
        ("L2", 0.53, "#FEF3C7", C_L2, "Dual-Sys / L2-KI\n(pi0.5 / Smol / KI)", "Stop-grad saves S2 weights,\nbut vision-only CL fails (1.3%)"),
        ("L3", 0.29, "#DBEAFE", C_L3, "LLM + 1 VLA\n(L3a / L3b Wrap)", "Detached S2 + L3b edge halt,\nbut 1 S1 clashes & 0/90 recomb."),
        ("L4", 0.04, "#CCFBF1", C_L4, "Hybrid L4 RUA\n(Recommended)", "Detached 4B S2 + L4-Skills +\n0-Depth L4-Tools + L4-Edge"),
    ]
    for tag, y, fc, ec, left_t, right_t in rows:
        _draw_box(ax, 0.01, y, 0.085, 0.17, tag, ec, ec, tc="white", fs=7.8, bold=True)
        _draw_box(ax, 0.115, y, 0.32, 0.17, left_t, fc, ec, fs=6.7, bold=(tag == "L4"), lw=(1.5 if tag == "L4" else 0.9))
        _draw_box(ax, 0.495, y, 0.495, 0.17, right_t, "#FFFFFF", ec, fs=6.6, bold=(tag == "L4"), lw=(1.5 if tag == "L4" else 0.9))
        if tag in ("L1",):
            _draw_arrow(ax, 0.435, y + 0.085, 0.495, y + 0.085, color=C_L1, lw=1.4, style="<->")
        elif tag == "L2":
            _draw_arrow(ax, 0.435, y + 0.085, 0.495, y + 0.085, color=C_L2, lw=1.2, ls="--", style="->")
        elif tag == "L3":
            _draw_arrow(ax, 0.435, y + 0.085, 0.495, y + 0.085, color=C_L3, lw=1.2, style="->")
        else:
            _draw_arrow(ax, 0.435, y + 0.085, 0.495, y + 0.085, color=C_L4, lw=1.5, style="->")

    # --- Panel (b): PR38-A Closed-Loop Coupling Dilemma + Deployed Ladder ---
    ax2 = fig.add_subplot(gs[0, 1])
    g38 = d38a["grid"]
    ext = d36a["models"]

    labels = [
        "Base\nQwen4B",
        "L4 Tool\n(Frz Mrg)",
        "L2-KI\n(1e-4)",
        "L1+50%\n(1e-4)",
        "L1 0%\n(3e-4)",
        "L1+50%\n(3e-4)",
        "Pris-7B\n(St.0)",
        "OFT-7B\n(St.2)",
        "FastRUA\n4B (L4)",
    ]
    cv_vals = [
        d38a["base_qwen35_4b"]["cv"] * 100,
        d37a2["arms"]["l4_tool_grounded"]["nested_acc_mean"] * 100,
        g38["l2_ki_50sem__lr1em4"]["cv_mean"] * 100,
        g38["l1_coupled_50sem__lr1em4"]["cv_mean"] * 100,
        g38["l1_coupled_0sem__lr3em4"]["cv_mean"] * 100,
        g38["l1_coupled_50sem__lr3em4"]["cv_mean"] * 100,
        ext["stage0_prismatic"]["nested_acc"] * 100,
        ext["stage2_openvla_oft_bidir"]["nested_acc"] * 100,
        ext["fast_rua_4b"]["nested_acc"] * 100,
    ]
    zs_vals = [
        d38a["base_qwen35_4b"]["zs"] * 100,
        d37a2["arms"]["l4_tool_grounded"]["zs_strict_mean"] * 100,
        g38["l2_ki_50sem__lr1em4"]["zs_mean"] * 100,
        g38["l1_coupled_50sem__lr1em4"]["zs_mean"] * 100,
        g38["l1_coupled_0sem__lr3em4"]["zs_mean"] * 100,
        g38["l1_coupled_50sem__lr3em4"]["zs_mean"] * 100,
        ext["stage0_prismatic"]["zs_strict_acc"] * 100,
        ext["stage2_openvla_oft_bidir"]["zs_strict_acc"] * 100,
        ext["fast_rua_4b"]["zs_strict_acc"] * 100,
    ]
    cl_tags = [
        "", "", "CL:1%", "CL:48%", "CL:49%", "CL:53%", "", "", ""
    ]

    x = np.arange(len(labels))
    w = 0.36
    b1 = ax2.bar(x - w / 2, cv_vals, w, color=[C_BASE, C_L4, C_L2, C_L1, C_L1, C_L1, C_GRAY, C_L1, C_L4], alpha=0.90, label="REL_680 Probe (5F CV)")
    b2 = ax2.bar(x + w / 2, zs_vals, w, color=[C_BASE, C_L4L, "#F59E0B", "#EF4444", "#EF4444", "#EF4444", "#94A3B8", "#EF4444", C_L4L], alpha=0.55, hatch="///", edgecolor="#1E293B", linewidth=0.4, label="REL_680 Zero-Shot")

    ax2.axhline(51.1, color="#475569", ls="--", lw=0.9, label="Blank-LM Chance (51.1%)")
    ax2.axvline(5.5, color="#94A3B8", ls=":", lw=1.0)
    ax2.text(2.5, 97.5, "Same-Base Qwen3.5-4B (3-Seed Closed-Loop)", ha="center", va="top", fontsize=6.8, fontweight="bold", color="#1E293B")
    ax2.text(7.0, 97.5, "Deployed 7.5B vs 4B", ha="center", va="top", fontsize=6.8, fontweight="bold", color="#1E293B")

    for i, (cv, zs, cl) in enumerate(zip(cv_vals, zs_vals, cl_tags)):
        ax2.text(x[i] - w / 2, cv + 1.3, f"{cv:.0f}", ha="center", va="bottom", fontsize=6.2, fontweight="bold")
        if zs >= 1.0:
            ax2.text(x[i] + w / 2, zs + 1.3, f"{zs:.0f}", ha="center", va="bottom", fontsize=6.0, color="#334155")
        else:
            ax2.text(x[i] + w / 2, 2.0, "0", ha="center", va="bottom", fontsize=6.2, color=C_L1, fontweight="bold")
        if cl:
            ax2.text(x[i], 3.2, cl, ha="center", va="bottom", fontsize=5.8, fontweight="bold",
                     color="white",
                     bbox=dict(boxstyle="round,pad=0.14", fc=("#0F766E" if "4" in cl or "5" in cl else "#B45309"), ec="none", alpha=0.90))

    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=6.6)
    ax2.set_ylim(0, 114)
    ax2.set_ylabel("REL_680 Accuracy (%)")
    ax2.set_title("(b) Visuomotor Coupling Dilemma & Deployed VLA Ladder", fontweight="bold", pad=8)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.50, 0.99), frameon=True, framealpha=0.95, ncol=3, fontsize=6.1, handlelength=1.4, columnspacing=0.9)

    fig.subplots_adjust(left=0.02, right=0.99, top=0.90, bottom=0.15)
    out_p = FIG_DIR / "fig1_l1_l4_rua_architecture.pdf"
    fig.savefig(out_p, bbox_inches="tight", dpi=240)
    plt.close(fig)
    print(f"Saved {out_p}")


# ===========================================================================
# FIGURE 2: PR38-B 12-SKILL CONTINUAL + PR38-C NON-PRIV HYBRID L4 + L3b EDGE
# ===========================================================================
def make_fig2() -> None:
    d38b = json.loads((REV / "r38_b_12skill_continual" / "pr38_b_summary.json").read_text())
    d38c = json.loads((REV / "r38_c_nonpriv_hybrid_l4" / "pr38_c_summary.json").read_text())
    d36b = json.loads((REV / "r36_b_debiased_referring_and_l3b_edge" / "pr36_b_summary.json").read_text())

    fig, axes = plt.subplots(1, 3, figsize=(10.6, 3.25), gridspec_kw={"width_ratios": [1.18, 1.25, 0.92], "wspace": 0.25})

    # --- Panel (a): PR38-B Powered 12-Skill 3-Room Continual Isolation ---
    ax = axes[0]
    a38b = d38b["arms"]
    names_b = ["L3 Seq.\n(r96)", "L3 1×Rep\n(r96)", "L3 3×Rep\n(r96)", "L4-Skills\n(12×r8)"]
    keys_b = ["mono_r96_rs_taskid", "replay_1x_r96_rs_taskid", "replay_3x_r96_rs_taskid", "detached_iso_r8_routed"]
    s12 = [a38b[k]["same12_sr"] * 100 for k in keys_b]
    bsr = [a38b[k]["base_sr"] * 100 for k in keys_b]
    xb = np.arange(len(names_b))
    wb = 0.36
    ax.bar(xb - wb / 2, s12, wb, color=[C_L1, C_L3, C_L2, C_L4], label="Same-12 (N=180)")
    ax.bar(xb + wb / 2, bsr, wb, color=[C_L1, C_L3, C_L2, C_L4], alpha=0.42, hatch="///", edgecolor="#1E293B", lw=0.4, label="Base-4 (N=60)")
    for i, (v1, v2) in enumerate(zip(s12, bsr)):
        ax.text(xb[i] - wb / 2, v1 + 1.8, f"{v1:.1f}%", ha="center", va="bottom", fontsize=6.4, fontweight="bold")
        ax.text(xb[i] + wb / 2, v2 + 1.8, f"{v2:.0f}%", ha="center", va="bottom", fontsize=6.2, color="#334155")
    ax.annotate("p_12task=.0078\np_all=.046", xy=(2.82, 54.5), xytext=(0.42, 62),
                fontsize=6.1, fontweight="bold", color=C_L4, ha="center",
                bbox=dict(boxstyle="round,pad=0.2", fc="#F0FDFA", ec=C_L4, lw=0.6),
                arrowprops=dict(arrowstyle="->", color=C_L4, lw=0.9, connectionstyle="arc3,rad=-0.12"))
    ax.set_xticks(xb)
    ax.set_xticklabels(names_b, fontsize=6.8)
    ax.set_ylim(0, 114)
    ax.set_ylabel("Live Success Rate (%)")
    ax.set_title("(a) 12-Skill 3-Room Continual\n(Live 16-Skill Router, 960 Eps)", fontweight="bold", pad=5)
    ax.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=6.2)

    # --- Panel (b): PR38-C Non-Privileged RGB-Only Hybrid L4 Crossover ---
    ax = axes[1]
    a38c = d38c["arms"]
    names_c = ["L1\nOFT", "Unbl.\nL3", "L4-Tools\nRGB-Only", "Hybrid L4\nRGB-Only", "L4-Tools\nRGB-D*"]
    keys_c = ["l1_openvla_oft", "l3_unblocked_oft", "l4_tools_rgbonly", "l4_hybrid_rgbonly", "l4_tools_rgbd"]
    id_sr = [a38c[k]["id_sr"] * 100 for k in keys_c]
    rc_sr = [a38c[k]["recomb_sr"] * 100 for k in keys_c]
    xc = np.arange(len(names_c))
    wc = 0.36
    ax.bar(xc - wc / 2, id_sr, wc, color=[C_L1, C_L3, C_GRAY, C_L4, "#94A3B8"], label="ID Referring (N=60)")
    ax.bar(xc + wc / 2, rc_sr, wc, color=[C_L1, C_L3, C_L4L, C_L4L, "#64748B"], alpha=0.85, hatch="///", edgecolor="#1E293B", lw=0.4, label="Novel Recomb (N=90)")
    for i, (v1, v2) in enumerate(zip(id_sr, rc_sr)):
        ax.text(xc[i] - wc / 2, v1 + 1.5, f"{v1:.0f}%", ha="center", va="bottom", fontsize=6.3, fontweight="bold")
        ax.text(xc[i] + wc / 2, v2 + 1.5, f"{v2:.1f}%", ha="center", va="bottom", fontsize=6.1, color="#1E293B")
    ax.annotate("17 vs 0/90\np_all=.0026", xy=(2.18, 22.5), xytext=(2.05, 47.0),
                fontsize=6.0, fontweight="bold", color=C_L4, ha="center",
                bbox=dict(boxstyle="round,pad=0.2", fc="#F0FDFA", ec=C_L4, lw=0.6),
                arrowprops=dict(arrowstyle="->", color=C_L4, lw=0.9))
    ax.set_xticks(xc)
    ax.set_xticklabels(names_c, fontsize=6.5)
    ax.set_ylim(0, 78)
    ax.set_ylabel("Fresh-Start SR (%)")
    ax.set_title("(b) Zero-Depth Decoupled Combination\n(Matched Fast-RUA-4B, 750 Eps)", fontweight="bold", pad=5)
    ax.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=6.1)

    # --- Panel (c): PR36-B2 Clean 512px L3b Edge Monitoring ---
    ax = axes[2]
    s2 = d36b["study2"]
    names_e = ["L3a\nReset", "L3b+\nGDINO", "L3b+\n4B-VLM"]
    keys_e = ["l3a_reset_only_oft", "l3b_oft_plus_gdino_edge", "l3b_oft_plus_4b_vlm_edge"]
    p40 = [s2[k]["perturbed_true_post40_halt_k"] / 30.0 * 100 for k in keys_e]
    isr = [s2[k]["intact_sr_k"] / 30.0 * 100 for k in keys_e]
    xe = np.arange(len(names_e))
    we = 0.36
    ax.bar(xe - we / 2, p40, we, color=[C_L1, C_L2, C_L4], label="Post-t=40 Halt")
    ax.bar(xe + we / 2, isr, we, color=[C_GRAY, C_L3, C_L4L], alpha=0.55, hatch="///", edgecolor="#1E293B", lw=0.4, label="Intact SR")
    for i, (v1, v2) in enumerate(zip(p40, isr)):
        ax.text(xe[i] - we / 2, v1 + 2.0, f"{v1:.0f}%", ha="center", va="bottom", fontsize=6.4, fontweight="bold")
        ax.text(xe[i] + we / 2, v2 + 2.0, f"{v2:.0f}%", ha="center", va="bottom", fontsize=6.3, color="#334155")
    ax.set_xticks(xe)
    ax.set_xticklabels(names_e, fontsize=6.9)
    ax.set_ylim(0, 124)
    ax.set_ylabel("Rate (% of 30 Eps)")
    ax.set_title("(c) Wrapper Edge Halting\n(512px Clean, 180 Eps)", fontweight="bold", pad=5)
    ax.legend(loc="upper center", ncol=2, frameon=True, framealpha=0.92, fontsize=5.9, columnspacing=0.6, handlelength=1.2)

    fig.subplots_adjust(left=0.05, right=0.99, top=0.86, bottom=0.16, wspace=0.25)
    out_p = FIG_DIR / "fig2_l3_vs_l4_edge_control.pdf"
    fig.savefig(out_p, bbox_inches="tight", dpi=240)
    plt.close(fig)
    print(f"Saved {out_p}")


# ===========================================================================
# FIGURE 3 (APPENDIX): MECHANISTIC DISSECTION (MINIMAL PAIR, PR38-A 2x4, PR38-B HEATMAP)
# ===========================================================================
def make_fig3() -> None:
    d38a = json.loads((REV / "r38_a_vision_closedloop_factorial" / "pr38_a_summary.json").read_text())
    d38b = json.loads((REV / "r38_b_12skill_continual" / "pr38_b_summary.json").read_text())
    d37a = json.loads((REV / "r37_a_real_causal_coupling" / "pr37_a_summary.json").read_text())

    fig, axes = plt.subplots(1, 3, figsize=(11.4, 3.55), gridspec_kw={"width_ratios": [0.92, 1.15, 1.38], "wspace": 0.44})

    # --- Panel (a): Real REL_680 Minimal Pair ---
    ax = axes[0]
    im_path = REPO / "results/revival/r20_ablation_and_fresh100/fresh100_frames/FRESH_F49.png"
    if im_path.exists():
        from PIL import ImageOps
        im = ImageOps.mirror(Image.open(im_path).convert("RGB"))
        ax.imshow(im)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title("(a) Real REL_680 Minimal Pair\n(Identical Pixels & Bag-of-Words)", fontweight="bold", pad=5)
        ax.set_xlabel(
            "Pos: 'ketchup LEFT of milk?' -> Yes\n"
            "Neg: 'milk LEFT of ketchup?' -> No\n"
            "Blank-LM: 50.6–52.2% | Swap Pixels: 50.0%",
            fontsize=6.3, labelpad=4,
        )
    else:
        ax.text(0.5, 0.5, "FRESH_F49", ha="center", va="center")
        ax.axis("off")

    # --- Panel (b): PR38-A Full 2x4 Closed-Loop SR vs REL_680 AUROC Trade-Off ---
    ax = axes[1]
    g38 = d38a["grid"]
    pts = [
        ("L1 0% (1e-4)", g38["l1_coupled_0sem__lr1em4"]["cl_real_sr_mean"] * 100, g38["l1_coupled_0sem__lr1em4"]["auroc_mean"], C_L1, "o", (-6, 5), "right"),
        ("L1+50% (1e-4)", g38["l1_coupled_50sem__lr1em4"]["cl_real_sr_mean"] * 100, g38["l1_coupled_50sem__lr1em4"]["auroc_mean"], C_L1, "s", (-6, -12), "right"),
        ("L1 0% (3e-4)", g38["l1_coupled_0sem__lr3em4"]["cl_real_sr_mean"] * 100, g38["l1_coupled_0sem__lr3em4"]["auroc_mean"], "#991B1B", "o", (-6, -11), "right"),
        ("L1+50% (3e-4)", g38["l1_coupled_50sem__lr3em4"]["cl_real_sr_mean"] * 100, g38["l1_coupled_50sem__lr3em4"]["auroc_mean"], "#991B1B", "s", (-6, 6), "right"),
        ("L2-KI (1e-4)", g38["l2_ki_50sem__lr1em4"]["cl_real_sr_mean"] * 100, g38["l2_ki_50sem__lr1em4"]["auroc_mean"], C_L2, "^", (7, -2), "left"),
        ("L2-KI (3e-4)", g38["l2_ki_50sem__lr3em4"]["cl_real_sr_mean"] * 100, g38["l2_ki_50sem__lr3em4"]["auroc_mean"], "#B45309", "^", (7, -2), "left"),
    ]
    for lbl, sr, auc, col, mk, (dx, dy), ha in pts:
        ax.scatter(sr, auc, s=56, color=col, marker=mk, edgecolor="#111827", lw=0.6, zorder=4)
        ax.annotate(lbl, (sr, auc), xytext=(dx, dy), textcoords="offset points", fontsize=6.2, fontweight="bold", color=col, ha=ha)

    ax.axhline(d38a["base_qwen35_4b"]["auroc"], color=C_L4, ls="--", lw=1.0, label="Base Qwen3.5-4B (.815)")
    ax.axhline(0.50, color="#64748B", ls=":", lw=0.9, label="Chance AUROC (.50)")
    ax.axvline(0.0, color="#94A3B8", ls="-.", lw=0.8)
    ax.set_xlim(-6, 64)
    ax.set_ylim(0.45, 0.87)
    ax.set_xlabel("Live Closed-Loop MuJoCo SR (%)  [Blind = 0.0%]")
    ax.set_ylabel("REL_680 Zero-Shot AUROC")
    ax.set_title("(b) Visuomotor Coupling Dilemma\n(PR38-A 3-Seed Qwen3.5-4B, 630 Eps)", fontweight="bold", pad=5)
    ax.legend(loc="lower left", frameon=True, framealpha=0.92, fontsize=6.1)

    # --- Panel (c): PR38-B 12-Skill Arrival-Order Heatmap ---
    ax = axes[2]
    a38b = d38b["arms"]
    order_tids = ["55", "24", "69", "56", "25", "70", "57", "26", "71", "59", "27", "72"]
    col_lbls = ["Base"] + [f"T{i+1}" for i in range(12)]
    arm_rows = [
        ("L4-Skills (12×r8)", "detached_iso_r8_routed"),
        ("L3 3×Rep (r96)", "replay_3x_r96_rs_taskid"),
        ("L3 1×Rep (r96)", "replay_1x_r96_rs_taskid"),
        ("L3 Seq. (r96)", "mono_r96_rs_taskid"),
    ]
    mat = np.zeros((len(arm_rows), len(col_lbls)), dtype=float)
    for r, (_, ak) in enumerate(arm_rows):
        mat[r, 0] = a38b[ak]["base_sr"] * 100
        for c, tid in enumerate(order_tids):
            mat[r, c + 1] = a38b[ak]["per_task"][tid]["sr"] * 100

    im_h = ax.imshow(mat, cmap="YlGnBu", vmin=0, vmax=100, aspect="auto")
    ax.set_xticks(np.arange(len(col_lbls)))
    ax.set_xticklabels(col_lbls, fontsize=6.4, rotation=0)
    ax.set_yticks(np.arange(len(arm_rows)))
    ax.set_yticklabels([r[0] for r in arm_rows], fontsize=6.7)
    for r in range(mat.shape[0]):
        for c in range(mat.shape[1]):
            v = mat[r, c]
            ax.text(c, r, f"{v:.0f}", ha="center", va="center", fontsize=6.0,
                    color=("white" if v >= 55 else "#111827"), fontweight=("bold" if r == 0 else "normal"))
    ax.set_title("(c) 12-Skill 3-Room Arrival-Order Heatmap\n(SR % by Task Arrival T1..T12; PR38-B)", fontweight="bold", pad=5)
    cbar = fig.colorbar(im_h, ax=ax, fraction=0.038, pad=0.02)
    cbar.ax.tick_params(labelsize=6.3)
    cbar.set_label("SR (%)", fontsize=6.5)

    fig.subplots_adjust(left=0.02, right=0.96, top=0.85, bottom=0.18, wspace=0.44)
    out_p = FIG_DIR / "fig3_mechanistic_visuals.pdf"
    fig.savefig(out_p, bbox_inches="tight", dpi=240)
    plt.close(fig)
    print(f"Saved {out_p}")


if __name__ == "__main__":
    make_fig1()
    make_fig2()
    make_fig3()
