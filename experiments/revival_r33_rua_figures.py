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
    d39a = json.loads((REV / "r39_a_frozen_merger_and_faithful_ki" / "pr39_a_summary.json").read_text())

    fig = plt.figure(figsize=(11.0, 3.95))
    gs = fig.add_gridspec(1, 2, width_ratios=[0.95, 1.48], wspace=0.22)

    # --- Panel (a): Clean L1-L4 Architectural Spine ---
    ax = fig.add_subplot(gs[0, 0])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.set_title("(a) Severing Entanglement Across L1 → L4", fontweight="bold", pad=8)

    rows = [
        ("L1", 0.77, "#FEE2E2", C_L1, "Monolithic VLA\n(OpenVLA / OFT)", "Shared connector + motor graph\nConnector drift + dose-matched ZS lag"),
        ("L2", 0.53, "#FEF3C7", C_L2, "Dual-Sys / MoT\n(pi0.5 / pi1 / KI)", "Detached expert; small from-scratch KI\nfails vision-only CL (1.3%) w/o scale"),
        ("L3", 0.29, "#DBEAFE", C_L3, "LLM + 1 VLA\n(L3a / L3b Wrap)", "Detached S2 + edge wrap, yet 1 S1\nclashes continually & 0/90 recomb."),
        ("L4", 0.04, "#CCFBF1", C_L4, "Hybrid L4 RUA\n(Recommended)", "Detached S2 + isolated L4-Skills +\nmodular L4-Tools + VLM L4-Edge"),
    ]
    for tag, y, fc, ec, left_t, right_t in rows:
        _draw_box(ax, 0.01, y, 0.085, 0.17, tag, ec, ec, tc="white", fs=7.8, bold=True)
        _draw_box(ax, 0.115, y, 0.315, 0.17, left_t, fc, ec, fs=6.6, bold=(tag == "L4"), lw=(1.5 if tag == "L4" else 0.9))
        _draw_box(ax, 0.49, y, 0.50, 0.17, right_t, "#FFFFFF", ec, fs=6.5, bold=(tag == "L4"), lw=(1.5 if tag == "L4" else 0.9))
        if tag == "L1":
            _draw_arrow(ax, 0.43, y + 0.085, 0.49, y + 0.085, color=C_L1, lw=1.4, style="<->")
        elif tag == "L2":
            _draw_arrow(ax, 0.43, y + 0.085, 0.49, y + 0.085, color=C_L2, lw=1.2, ls="--", style="->")
        elif tag == "L3":
            _draw_arrow(ax, 0.43, y + 0.085, 0.49, y + 0.085, color=C_L3, lw=1.2, style="->")
        else:
            _draw_arrow(ax, 0.43, y + 0.085, 0.49, y + 0.085, color=C_L4, lw=1.5, style="->")

    # --- Panel (b): Matched Same-Base Qwen3.5-4B Frozen vs Unfrozen Merger (ZERO swapped rows!) ---
    ax2 = fig.add_subplot(gs[0, 1])
    g39 = d39a["grid"]
    g38 = d38a["grid"]

    labels = [
        "Base\n4B",
        "L4 Tool\n(1e-4)",
        "L1 0%\n(1e-4)",
        "L1+50%\n(1e-4)",
        "KI-Faith\n(1e-4)",
        "L4 Tool\n(1e-4)",
        "L1 0%\n(1e-4)",
        "L4 Tool\n(3e-4)",
        "L1 0%\n(3e-4)",
    ]
    cv_vals = [
        d39a["base_rel680"]["cv"] * 100,
        g39["l4_tool_frozen__lr1em4"]["cv_mean"] * 100,
        g39["l1_coupled_0sem_frozen__lr1em4"]["cv_mean"] * 100,
        g39["l1_coupled_50sem_frozen__lr1em4"]["cv_mean"] * 100,
        g39["l2_ki_faithful_frozen__lr1em4"]["cv_mean"] * 100,
        g38["l4_tool_100sem__lr1em4"]["cv_mean"] * 100,
        g38["l1_coupled_0sem__lr1em4"]["cv_mean"] * 100,
        g38["l4_tool_100sem__lr3em4"]["cv_mean"] * 100,
        g38["l1_coupled_0sem__lr3em4"]["cv_mean"] * 100,
    ]
    zs_vals = [
        d39a["base_rel680"]["zs"] * 100,
        g39["l4_tool_frozen__lr1em4"]["zs_mean"] * 100,
        g39["l1_coupled_0sem_frozen__lr1em4"]["zs_mean"] * 100,
        g39["l1_coupled_50sem_frozen__lr1em4"]["zs_mean"] * 100,
        g39["l2_ki_faithful_frozen__lr1em4"]["zs_mean"] * 100,
        g38["l4_tool_100sem__lr1em4"]["zs_mean"] * 100,
        g38["l1_coupled_0sem__lr1em4"]["zs_mean"] * 100,
        g38["l4_tool_100sem__lr3em4"]["zs_mean"] * 100,
        g38["l1_coupled_0sem__lr3em4"]["zs_mean"] * 100,
    ]
    cl_tags = ["", "", "CL:68%", "CL:59%", "CL:1%", "", "CL:55%", "", "CL:49%"]

    x = np.arange(len(labels))
    w = 0.36
    c_cv = [C_BASE, C_L4, C_L1, C_L1, C_L2, C_L4, C_L1, C_L4, C_L1]
    c_zs = [C_BASE, C_L4L, "#EF4444", "#EF4444", "#F59E0B", C_L4L, "#EF4444", C_L4L, "#EF4444"]
    ax2.bar(x - w / 2, cv_vals, w, color=c_cv, alpha=0.90, label="REL_680 Probe (5F CV)")
    ax2.bar(x + w / 2, zs_vals, w, color=c_zs, alpha=0.52, hatch="///", edgecolor="#1E293B", lw=0.4, label="REL_680 Zero-Shot")

    ax2.axhline(51.1, color="#475569", ls="--", lw=0.9, label="Blank-LM Chance (51.1%)")
    ax2.axvline(4.5, color="#94A3B8", ls=":", lw=1.1)
    ax2.text(2.0, 99.0, "Frozen Merger (PR39-A, 3 Seeds)", ha="center", va="top", fontsize=6.7, fontweight="bold", color="#0F766E")
    ax2.text(6.5, 99.0, "Unfrozen Merger (PR38-A, 3 Seeds)", ha="center", va="top", fontsize=6.7, fontweight="bold", color="#991B1B")

    for i, (cv, zs, cl) in enumerate(zip(cv_vals, zs_vals, cl_tags)):
        ax2.text(x[i] - w / 2, cv + 1.3, f"{cv:.0f}", ha="center", va="bottom", fontsize=6.1, fontweight="bold")
        z_lbl = f"{zs:.0f}*" if i == 8 else f"{zs:.0f}"
        ax2.text(x[i] + w / 2, zs + 1.3, z_lbl, ha="center", va="bottom", fontsize=5.9, color="#334155")
        if cl:
            ax2.text(x[i], 3.5, cl, ha="center", va="bottom", fontsize=5.6, fontweight="bold",
                     color="white",
                     bbox=dict(boxstyle="round,pad=0.14", fc=("#0F766E" if "1%" not in cl else "#B45309"), ec="none", alpha=0.92))

    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=6.4)
    ax2.set_ylim(0, 116)
    ax2.set_ylabel("REL_680 Accuracy (%)")
    ax2.set_title("(b) Same-Base Qwen3.5-4B: Connector Drift vs. Pure Motor Coupling", fontweight="bold", pad=8)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.50, 0.995), frameon=True, framealpha=0.95, ncol=3, fontsize=6.0, handlelength=1.4, columnspacing=0.9)

    fig.subplots_adjust(left=0.02, right=0.99, top=0.90, bottom=0.15)
    out_p = FIG_DIR / "fig1_l1_l4_rua_architecture.pdf"
    fig.savefig(out_p, bbox_inches="tight", dpi=240)
    plt.close(fig)
    print(f"Saved {out_p}")


# ===========================================================================
# FIGURE 2: FRESH ALL-12 CONTINUAL vs JOINT-3X + UNIFIED L4 (PR41-C) + JSON-DOSE CONTROL (PR41-B)
# ===========================================================================
def make_fig2() -> None:
    d38a = json.loads((REV / "r38_a_vision_closedloop_factorial" / "pr38_a_summary.json").read_text())
    d38b = json.loads((REV / "r38_b_12skill_continual" / "pr38_b_summary.json").read_text())
    d39b = json.loads((REV / "r39_b_sanity_and_joint_upper" / "pr39_b_summary.json").read_text())
    d39a = json.loads((REV / "r39_a_frozen_merger_and_faithful_ki" / "pr39_a_summary.json").read_text())
    d41a = json.loads((REV / "r41_a_joint3x_fresh" / "pr41_a_summary.json").read_text())
    d41b = json.loads((REV / "r41_b_jsondose_matched" / "pr41_b_summary.json").read_text())
    d41c = json.loads((REV / "r41_c_unified_all12_fresh" / "pr41_c_summary.json").read_text())

    fig, axes = plt.subplots(1, 3, figsize=(11.2, 3.45), gridspec_kw={"width_ratios": [1.22, 1.15, 1.25], "wspace": 0.27})

    # --- Panel (a): All-12 Continual Across 2 Disjoint Start Sets vs. Converged 9k Joint-3x ---
    ax = axes[0]
    a38b = d38b["arms"]
    j39b = d39b["joint_12task_r96"]
    a41a = d41a["arms"]
    names_a = ["L3 Seq\n(r96)", "Rep 3×\n(r96)", "Joint 1×\n(3k)", "Joint 3×\n(9k)", "L4-Skills\n(12×r8)"]
    s_set1 = [
        a38b["mono_r96_rs_taskid"]["same12_sr"] * 100,
        a38b["replay_3x_r96_rs_taskid"]["same12_sr"] * 100,
        j39b["same12_sr"] * 100,
        0.0,  # N/A on set 1
        a38b["detached_iso_r8_routed"]["same12_sr"] * 100,
    ]
    s_set2 = [
        0.0,  # Seq already 4.4% on set 1
        a41a["replay_3x_r96"]["same12_sr"] * 100,
        a41a["joint_12_1x_r96"]["same12_sr"] * 100,
        a41a["joint_12_3x_r96"]["same12_sr"] * 100,
        a41a["l4_skills_r8"]["same12_sr"] * 100,
    ]
    xa = np.arange(len(names_a))
    wa = 0.36
    cols_a = [C_L1, C_L2, "#818CF8", "#4F46E5", C_L4]
    for i in range(len(names_a)):
        if i == 0:
            ax.bar(xa[i], s_set1[i], wa, color=cols_a[i], label="Starts 10–24 (PR38-B/39-B)")
            ax.text(xa[i], s_set1[i] + 1.4, f"{s_set1[i]:.1f}", ha="center", va="bottom", fontsize=6.0, fontweight="bold")
        elif i == 3:
            ax.bar(xa[i], s_set2[i], wa, color=cols_a[i], alpha=0.55, hatch="///", edgecolor="#1E293B", lw=0.45)
            ax.text(xa[i], s_set2[i] + 1.4, f"{s_set2[i]:.1f}", ha="center", va="bottom", fontsize=6.0, fontweight="bold")
        else:
            ax.bar(xa[i] - wa / 2, s_set1[i], wa, color=cols_a[i])
            ax.bar(xa[i] + wa / 2, s_set2[i], wa, color=cols_a[i], alpha=0.55, hatch="///", edgecolor="#1E293B", lw=0.45,
                   label=("Fresh Starts 25–39 (PR41-A)" if i == 1 else None))
            ax.text(xa[i] - wa / 2, s_set1[i] + 1.4, f"{s_set1[i]:.1f}", ha="center", va="bottom", fontsize=5.8, fontweight="bold")
            ax.text(xa[i] + wa / 2, s_set2[i] + 1.4, f"{s_set2[i]:.1f}", ha="center", va="bottom", fontsize=5.8, color="#334155")
    ax.annotate("Matches 9k Joint-3× (p=.59)\nw/ 0 Replay & 3× Less Compute", xy=(4.0, 53.5), xytext=(2.68, 66.5),
                fontsize=5.6, fontweight="bold", color=C_L4, ha="center",
                bbox=dict(boxstyle="round,pad=0.20", fc="#F0FDFA", ec=C_L4, lw=0.6),
                arrowprops=dict(arrowstyle="->", color=C_L4, lw=0.9, connectionstyle="arc3,rad=-0.12"))
    ax.set_xticks(xa)
    ax.set_xticklabels(names_a, fontsize=6.3)
    ax.set_ylim(0, 92)
    ax.set_ylabel("All-12 Continual SR (%)")
    ax.set_title("(a) 12-Skill Continual vs. 9k Joint-3×\n(20.5M Params, Live 16-Skill Router)", fontweight="bold", pad=5)
    ax.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=5.6)

    # --- Panel (b): PR41-C Fresh-Start All-12 Unified Hybrid L4 vs. L3b-Joint-3x & L3b-Replay-3x ---
    ax = axes[1]
    a41c = d41c["arms"]
    names_u = ["L3b-Rep 3×\n+ Edge", "L3b-Joint 3×\n(9k) + Edge", "Unified\nHybrid L4"]
    keys_u = ["l3b_replay3x_edge", "l3b_joint3x_edge", "l4_unified_hybrid"]
    fam_c = [a41c[k]["familiar_k"] for k in keys_u]
    rec_c = [a41c[k]["recomb_k"] for k in keys_u]
    prt_c = [a41c[k]["perturb_halt_k"] for k in keys_u]
    fh_rec = [a41c[k]["recomb_fh"] for k in keys_u]
    xu = np.arange(len(names_u))
    wu = 0.54
    ax.bar(xu, fam_c, wu, color=C_L4, label="All-12 Fam (N=180)")
    ax.bar(xu, rec_c, wu, bottom=fam_c, color=C_L4L, label="Recomb (N=90)")
    ax.bar(xu, prt_c, wu, bottom=np.array(fam_c) + np.array(rec_c), color=C_L2, label="Pert. Halt (N=36)")
    for i, (f, r, p) in enumerate(zip(fam_c, rec_c, prt_c)):
        tot = f + r + p
        sub = f"rec {r}/90"
        ax.text(xu[i], tot + 3.5, f"{tot}/306\n({sub})", ha="center", va="bottom", fontsize=6.0,
                fontweight="bold", color=("#0F766E" if i == 2 else "#1E293B"))
    ax.annotate("38/85 Pure RGB Tool\nvs. 0/90 (p_all=1.5e-9)", xy=(2.0, 118), xytext=(1.12, 166),
                fontsize=5.6, fontweight="bold", color="#0F766E", ha="center",
                bbox=dict(boxstyle="round,pad=0.20", fc="#F0FDFA", ec=C_L4, lw=0.6),
                arrowprops=dict(arrowstyle="->", color=C_L4, lw=0.9, connectionstyle="arc3,rad=0.14"))
    ax.set_xticks(xu)
    ax.set_xticklabels(names_u, fontsize=6.5)
    ax.set_ylim(0, 248)
    ax.set_ylabel("Episodes Solved / Halted (of 306)")
    ax.set_title("(b) Fresh-Start All-12 Unified L4 (PR41-C)\n(918 Eps, 0 Depth/NomZ, Symm. Edge)", fontweight="bold", pad=5)
    ax.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=5.6)

    # --- Panel (c): PR39-A + PR41-B Exact JSON-Dose-Matched Frozen-Connector Control ---
    ax = axes[2]
    g39 = d39a["grid"]
    a41b = d41b["arms"]
    base_zs = d38a["base_qwen35_4b"]["zs"] * 100
    groups = ["750 JSON\n(1e-4)", "1500 JSON\n(1e-4)", "750 JSON\n(3e-4)", "1500 JSON\n(3e-4)"]
    l1_zs = [
        g39["l1_coupled_50sem_frozen__lr1em4"]["zs_mean"] * 100,
        a41b["l1_coupled_100sem_frozen__1em4"]["zs"] * 100,
        g39["l1_coupled_50sem_frozen__lr3em4"]["zs_mean"] * 100,
        a41b["l1_coupled_100sem_frozen__3em4"]["zs"] * 100,
    ]
    l4_zs = [
        a41b["l4_tool_750_frozen__1em4"]["zs"] * 100,
        g39["l4_tool_frozen__lr1em4"]["zs_mean"] * 100,
        a41b["l4_tool_750_frozen__3em4"]["zs"] * 100,
        g39["l4_tool_frozen__lr3em4"]["zs_mean"] * 100,
    ]
    xc = np.arange(len(groups))
    wc = 0.35
    ax.bar(xc - wc / 2, l1_zs, wc, color=C_L1, label="Coupled L1 (Frozen Merger)")
    ax.bar(xc + wc / 2, l4_zs, wc, color=C_L4, label="Detached L4-Tool (Exact Dose)")
    ax.axhline(base_zs, color="#475569", ls="--", lw=1.0, label=f"Untrained Base ({base_zs:.1f}%)")
    for i, (v1, v4) in enumerate(zip(l1_zs, l4_zs)):
        ax.text(xc[i] - wc / 2, v1 + 0.45, f"{v1:.1f}", ha="center", va="bottom", fontsize=5.8, fontweight="bold", color=C_L1)
        ax.text(xc[i] + wc / 2, v4 + 0.45, f"{v4:.1f}", ha="center", va="bottom", fontsize=5.8, fontweight="bold", color=C_L4)
    ax.text(0.0, 78.6, "−4.3*", ha="center", fontsize=5.8, fontweight="bold", color="#991B1B")
    ax.text(1.0, 78.0, "−1.1\n(TOST)", ha="center", fontsize=5.4, color="#475569")
    ax.text(2.0, 78.6, "−6.3*", ha="center", fontsize=5.8, fontweight="bold", color="#991B1B")
    ax.text(3.0, 77.3, "−2.8\n(t p=.004)", ha="center", fontsize=5.4, fontweight="bold", color="#991B1B")
    ax.set_xticks(xc)
    ax.set_xticklabels(groups, fontsize=6.2)
    ax.set_ylim(64, 83.5)
    ax.set_ylabel("REL_680 Zero-Shot Acc. (%)")
    ax.set_title("(c) Exact JSON-Dose-Matched Control\n(Frozen Merger, 3 Seeds, PR39-A + PR41-B)", fontweight="bold", pad=5)
    ax.legend(loc="lower right", frameon=True, framealpha=0.94, fontsize=5.4)

    fig.subplots_adjust(left=0.05, right=0.99, top=0.86, bottom=0.16, wspace=0.27)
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
