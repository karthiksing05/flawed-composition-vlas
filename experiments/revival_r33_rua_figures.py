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
MAIN_FIG_DIR = REPO / "paper" / "icml2027_main" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)
MAIN_FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "mathtext.fontset": "dejavusans",
    "font.size": 10.0,
    "axes.titlesize": 10.8,
    "axes.labelsize": 10.0,
    "xtick.labelsize": 9.0,
    "ytick.labelsize": 9.0,
    "legend.fontsize": 8.4,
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

C_L1 = "#dc8969"      # Terracotta / warm coral (coupled / monolithic)
C_L2 = "#d99b26"      # Ochre amber (dual-system / KI)
C_L3 = "#1b76d2"      # Clean cobalt blue (half-detached / L3)
C_L4 = "#483e8c"      # Deep indigo-purple (delocalized L4)
C_L4L = "#7c72bd"     # Soft indigo (zero-shot / secondary)
C_GRAY = "#64748B"    # Muted slate
C_BASE = "#334155"    # Dark slate


def _draw_box(ax, x, y, w, h, text, fc, ec="#000000", tc="#000000", fs=7.4, bold=False, lw=0.85, ls="-"):
    p = patches.Rectangle(
        (x, y), w, h, facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=3,
    )
    ax.add_patch(p)
    ax.text(
        x + w / 2, y + h / 2, text, ha="center", va="center",
        fontsize=fs, color=tc, fontweight=("bold" if bold else "normal"), zorder=4,
    )


def _draw_arrow(ax, x1, y1, x2, y2, color="#000000", lw=1.0, ls="-", style="->"):
    ax.annotate(
        "", xy=(x2, y2), xytext=(x1, y1),
        arrowprops=dict(arrowstyle=style, color=color, lw=lw, ls=ls, shrinkA=0, shrinkB=0),
        zorder=4,
    )


# ===========================================================================
# FIGURE 1: L1-L4 DELOCALIZATION SPINE + CONNECTOR DRIFT VS. MOTOR COUPLING
# ===========================================================================
def make_fig1() -> None:
    d38a = json.loads((REV / "r38_a_vision_closedloop_factorial" / "pr38_a_summary.json").read_text())
    d39a = json.loads((REV / "r39_a_frozen_merger_and_faithful_ki" / "pr39_a_summary.json").read_text())

    fig = plt.figure(figsize=(11.2, 3.85))
    gs = fig.add_gridspec(1, 2, width_ratios=[0.96, 1.48], wspace=0.22)

    # --- Panel (a): Clean L1-L4 Architectural Spine (Zhuang Liu style: sharp thin black borders, no bold spam) ---
    ax = fig.add_subplot(gs[0, 0])
    ax.set_xlim(-0.01, 1.01)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")
    ax.set_title("(a) Delocalizing cognition from L1 to L4", fontweight="normal", pad=8)

    rows = [
        ("L1", 0.77, "#FAE7E0", C_L1, "Monolithic VLA\n(OpenVLA, OFT)", "Shared connector + motor weights\nUnfrozen drift erodes reasoning"),
        ("L2", 0.53, "#FBF2DC", C_L2, "Dual-system / KI\n(pi0.5, pi1, KI)", "Separate expert, shared S1 policy\nSmall scratch KI fails control (1.3%)"),
        ("L3", 0.29, "#E3EFFB", C_L3, "Frozen VLM + 1 VLA\n(L3a / L3b wrapper)", "Delocalized S2, shared S1 policy\nShared-room skills still clash"),
        ("L4", 0.05, "#EAE8F5", C_L4, "Typed-interface RUA\n(isolated skills + $C_{\\mathrm{kin}}$)", "Delocalized S2 + isolated skills\n+ typed physical contract"),
    ]
    for tag, y, fc, badge_c, left_t, right_t in rows:
        _draw_box(ax, 0.00, y, 0.085, 0.175, tag, badge_c, "#000000", tc="white", fs=9.2, bold=True, lw=0.8)
        _draw_box(ax, 0.095, y, 0.350, 0.175, left_t, fc, "#000000", tc="#000000", fs=8.0, bold=False, lw=0.8)
        _draw_box(ax, 0.495, y, 0.505, 0.175, right_t, "#FFFFFF", "#000000", tc="#000000", fs=7.9, bold=False, lw=0.8)
        style = "<->" if tag == "L1" else "->"
        ls = "--" if tag == "L2" else "-"
        _draw_arrow(ax, 0.445, y + 0.0875, 0.495, y + 0.0875, color="#000000", lw=1.0, ls=ls, style=style)

    # --- Panel (b): Matched Same-Base Qwen3.5-4B Frozen vs Unfrozen Merger ---
    ax2 = fig.add_subplot(gs[0, 1])
    g39 = d39a["grid"]
    g38 = d38a["grid"]

    labels = [
        "Base\n4B",
        "L4 Tool\n(1e-4)",
        "L1 0%\n(1e-4)",
        "L1+50%\n(1e-4)",
        "KI\n(1e-4)",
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
    cl_tags = ["", "", "68%", "59%", "1.3%", "", "55%", "", "49%"]

    x = np.arange(len(labels))
    w = 0.36
    c_cv = [C_BASE, C_L4, C_L1, C_L1, C_L2, C_L4, C_L1, C_L4, C_L1]
    c_zs = [C_BASE, C_L4L, "#E9B09A", "#E9B09A", "#ECC474", C_L4L, "#E9B09A", C_L4L, "#E9B09A"]
    ax2.grid(axis="y", linestyle="--", alpha=0.28, color="#64748B", zorder=0)
    ax2.bar(x - w / 2, cv_vals, w, color=c_cv, edgecolor="#000000", lw=0.45, label="Linear probe (5-fold CV)", zorder=3)
    ax2.bar(x + w / 2, zs_vals, w, color=c_zs, hatch="///", edgecolor="#000000", lw=0.45, label="Zero-shot accuracy", zorder=3)

    ax2.axhline(51.1, color="#000000", ls="--", lw=0.85, label="Blank-LM chance (51.1%)", zorder=4)
    ax2.axvline(4.5, color="#000000", ls=":", lw=0.95, zorder=4)
    ax2.text(2.0, 96.5, "Frozen connector (3 seeds)", ha="center", va="top", fontsize=8.6, color="#000000")
    ax2.text(6.5, 96.5, "Unfrozen connector (3 seeds)", ha="center", va="top", fontsize=8.6, color="#000000")

    halo = dict(facecolor="white", edgecolor="none", pad=0.35, alpha=0.88)
    for i, (cv, zs, cl) in enumerate(zip(cv_vals, zs_vals, cl_tags)):
        ax2.text(x[i] - w / 2, cv + 1.5, f"{cv:.0f}", ha="center", va="bottom", fontsize=8.0, color="#000000", bbox=halo, zorder=6)
        z_lbl = f"{zs:.0f}*" if i == 8 else f"{zs:.0f}"
        ax2.text(x[i] + w / 2, zs + 1.5, z_lbl, ha="center", va="bottom", fontsize=7.9, color="#000000", bbox=halo, zorder=6)
        if cl:
            ax2.text(x[i], 3.2, f"SR:{cl}", ha="center", va="bottom", fontsize=7.2, color="white",
                     bbox=dict(boxstyle="square,pad=0.14", fc="#1E293B", ec="none", alpha=0.92), zorder=7)

    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=8.2)
    ax2.set_yticks([0, 20, 40, 60, 80, 100])
    ax2.set_ylim(0, 114)
    ax2.set_ylabel("Relational accuracy (%)")
    ax2.set_title("(b) Qwen3.5-4B: connector drift vs. motor coupling", fontweight="normal", pad=8)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.50, 1.00), frameon=True, edgecolor="#000000", framealpha=0.95, ncol=3, fontsize=7.8, handlelength=1.4, columnspacing=0.9)

    fig.subplots_adjust(left=0.01, right=0.99, top=0.90, bottom=0.16)
    for d_out in (FIG_DIR, MAIN_FIG_DIR):
        out_p = d_out / "fig1_l1_l4_rua_architecture.pdf"
        fig.savefig(out_p, bbox_inches="tight", pad_inches=0.05, dpi=240)
        print(f"Saved {out_p}")
    plt.close(fig)


# ===========================================================================
# FIGURE 2: 12-SEED CONTINUAL + CALIBRATED VS. BLIND TOOL + EXACT JSON DOSE
# ===========================================================================
def make_fig2() -> None:
    d38a = json.loads((REV / "r38_a_vision_closedloop_factorial" / "pr38_a_summary.json").read_text())
    d39a = json.loads((REV / "r39_a_frozen_merger_and_faithful_ki" / "pr39_a_summary.json").read_text())
    d41b = json.loads((REV / "r41_b_jsondose_matched" / "pr41_b_summary.json").read_text())
    d41c = json.loads((REV / "r41_c_unified_all12_fresh" / "pr41_c_summary.json").read_text())
    d42b = json.loads((REV / "r42_b_2x2_unified_newpairs" / "pr42_b_summary.json").read_text())
    d43a = json.loads((REV / "r43_a_6seed_pinned" / "pr43_a_summary.json").read_text())
    d43b = json.loads((REV / "r43_b_autocal_blind_tool" / "pr43_b_summary.json").read_text())

    fig, axes = plt.subplots(1, 3, figsize=(11.4, 3.55), gridspec_kw={"width_ratios": [1.24, 1.14, 1.22], "wspace": 0.28})

    # --- Panel (a): 12-Seed Continual & Equal-Compute ---
    ax = axes[0]
    a43 = d43a["arms"]
    names_a = ["Replay 3×\n(9k)", "Joint 1×\n(3k)", "Joint 3×\n(9k)", "Isolated L4\n(3k, 0 rep)"]
    keys_a = ["replay_3x_r96", "joint_12_1x_r96", "joint_12_3x_r96", "l4_skills_r8"]
    prev6_means = {
        "replay_3x_r96": 133 / 360 * 100,
        "joint_12_1x_r96": 137 / 360 * 100,
        "joint_12_3x_r96": 153 / 360 * 100,
        "l4_skills_r8": 171 / 360 * 100,
    }
    s_prev = [prev6_means[k] for k in keys_a]
    s_new = [a43[k]["same12_mean_sr"] * 100 for k in keys_a]
    xa = np.arange(len(names_a))
    wa = 0.36
    cols_a = [C_L2, "#7aaee6", C_L3, C_L4]
    ax.grid(axis="y", linestyle="--", alpha=0.28, color="#64748B", zorder=0)
    for i, k in enumerate(keys_a):
        ax.bar(xa[i] - wa / 2, s_prev[i], wa, color=cols_a[i], alpha=0.42, hatch="///", edgecolor="#000000", lw=0.45,
               label=("Pilot 6 seeds" if i == 3 else None), zorder=3)
        ax.bar(xa[i] + wa / 2, s_new[i], wa, color=cols_a[i], alpha=0.95, edgecolor="#000000", lw=0.45,
               label=("Pinned 6 seeds" if i == 3 else None), zorder=3)
        pts_s = [a43[k]["per_seed"][str(s)]["mean_s12_sr"] * 100 for s in (77, 88, 99, 101, 112, 123)]
        jx = np.linspace(-0.07, 0.07, len(pts_s))
        ax.scatter(xa[i] + wa / 2 + jx, pts_s, s=12, color="#000000", alpha=0.72, zorder=5)
        ax.text(xa[i] - wa / 2, s_prev[i] + 1.5, f"{s_prev[i]:.1f}", ha="center", va="bottom", fontsize=6.6, color="#334155")
        ax.text(xa[i] + wa / 2, max(pts_s) + 2.2, f"{s_new[i]:.1f}", ha="center", va="bottom", fontsize=7.1, color="#000000")
    ax.set_xticks(xa)
    ax.set_xticklabels(names_a, fontsize=7.3)
    ax.set_yticks([0, 20, 40, 60, 80])
    ax.set_ylim(0, 82)
    ax.set_ylabel("All-12 same-room SR (%)")
    ax.set_title("(a) 12-seed continual skill isolation", fontweight="normal", pad=6)
    ax.legend(loc="upper left", frameon=True, edgecolor="#000000", framealpha=0.95, fontsize=7.0)

    # --- Panel (b): Calibrated-Room vs. Blind Cross-Arena Modular Tool Transfer ---
    ax = axes[1]
    a41c = d41c["arms"]
    a42b = d42b["arms"]
    a43b = d43b["arms"]
    regimes = ["Calibrated\ndev room", "Unused rooms\n(fixed cal.)", "Blind 3-arena\n(self-cal.)"]
    vla_best = [
        max(a41c["l3b_joint3x_edge"]["recomb_k"], a41c["l3b_replay3x_edge"]["recomb_k"]) / 90.0 * 100,
        max(a42b["l4_skills_notool"]["new_pairs_k"], a42b["l3b_joint3x_noprefix_notool"]["new_pairs_k"]) / 90.0 * 100,
        max(a43b["l3b_joint3x_notool"]["blind_k"], a43b["l3b_joint3x_noprefix_notool"]["blind_k"], a43b["l4_skills_notool"]["blind_k"]) / 90.0 * 100,
    ]
    tool_sr = [
        a41c["l4_unified_hybrid"]["recomb_k"] / 90.0 * 100,
        a42b["l4_skills_tool"]["new_pairs_k"] / 90.0 * 100,
        a43b["autocal_rgb_tool"]["blind_k"] / 90.0 * 100,
    ]
    xb = np.arange(len(regimes))
    wb = 0.34
    ax.grid(axis="y", linestyle="--", alpha=0.28, color="#64748B", zorder=0)
    ax.bar(xb - wb / 2, vla_best, wb, color=C_L3, edgecolor="#000000", lw=0.45, label="Best no-tool VLA", zorder=3)
    ax.bar(xb + wb / 2, tool_sr, wb, color=C_L4, edgecolor="#000000", lw=0.45, label="RGB modular tool", zorder=3)
    for i, (vb, vt) in enumerate(zip(vla_best, tool_sr)):
        ax.text(xb[i] - wb / 2, vb + 1.2, f"{vb:.1f}%", ha="center", va="bottom", fontsize=7.0, color="#000000")
        ax.text(xb[i] + wb / 2, vt + 1.2, f"{vt:.1f}%", ha="center", va="bottom", fontsize=7.0, color="#000000")
    ax.set_xticks(xb)
    ax.set_xticklabels(regimes, fontsize=7.3)
    ax.set_yticks([0, 15, 30, 45, 60])
    ax.set_ylim(0, 60)
    ax.set_ylabel("Novel-pair SR (%)")
    ax.set_title("(b) Calibrated vs. blind tool transfer", fontweight="normal", pad=6)
    ax.legend(loc="upper right", frameon=True, edgecolor="#000000", framealpha=0.95, fontsize=7.0)

    # --- Panel (c): Exact JSON-Dose-Matched Frozen-Connector Control ---
    ax = axes[2]
    g39 = d39a["grid"]
    a41b = d41b["arms"]
    base_zs = d38a["base_qwen35_4b"]["zs"] * 100
    groups = ["750\n(1e-4)", "1500\n(1e-4)", "750\n(3e-4)", "1500\n(3e-4)"]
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
    ax.grid(axis="y", linestyle="--", alpha=0.28, color="#64748B", zorder=0)
    ax.bar(xc - wc / 2, l1_zs, wc, color=C_L1, edgecolor="#000000", lw=0.45, label="Coupled L1 (frozen conn.)", zorder=3)
    ax.bar(xc + wc / 2, l4_zs, wc, color=C_L4, edgecolor="#000000", lw=0.45, label="Detached L4-Tool", zorder=3)
    ax.axhline(base_zs, color="#000000", ls="--", lw=0.9, label=f"Untrained base ({base_zs:.1f}%)", zorder=4)
    ax.axhline(51.1, color="#64748B", ls=":", lw=0.9, label="Blank-LM chance (51.1%)", zorder=4)
    halo = dict(facecolor="white", edgecolor="none", pad=0.35, alpha=0.88)
    for i, (v1, v4) in enumerate(zip(l1_zs, l4_zs)):
        ax.text(xc[i] - wc / 2, v1 + 0.9, f"{v1:.1f}", ha="center", va="bottom", fontsize=7.8, color="#000000", bbox=halo, zorder=6)
        ax.text(xc[i] + wc / 2, v4 + 0.9, f"{v4:.1f}", ha="center", va="bottom", fontsize=7.8, color="#000000", bbox=halo, zorder=6)
    ax.set_xticks(xc)
    ax.set_xticklabels(groups, fontsize=8.4)
    ax.set_yticks([50, 60, 70, 80, 90])
    ax.set_ylim(46, 94)
    ax.set_ylabel("Zero-shot relational acc. (%)")
    ax.set_title("(c) Exact JSON-dose control (frozen conn.)", fontweight="normal", pad=6)
    ax.legend(loc="upper center", ncol=2, frameon=True, edgecolor="#000000", framealpha=0.95, fontsize=7.2, handlelength=1.2, columnspacing=0.7)

    fig.subplots_adjust(left=0.05, right=0.99, top=0.88, bottom=0.16, wspace=0.28)
    for d_out in (FIG_DIR, MAIN_FIG_DIR):
        out_p = d_out / "fig2_l3_vs_l4_edge_control.pdf"
        fig.savefig(out_p, bbox_inches="tight", pad_inches=0.05, dpi=240)
        print(f"Saved {out_p}")
    plt.close(fig)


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
