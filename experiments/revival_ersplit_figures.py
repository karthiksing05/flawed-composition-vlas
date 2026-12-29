#!/usr/bin/env python3
"""
Generate all clean vector PDF figures (fig2..fig6) for the ER-Split / VF-RUA ICML 2027 paper.
Visually verified zero legend/text overlap, sans-serif Arial/Helvetica, color-blind-safe palette.
"""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

REPO = Path("/nethome/ksingara3/flash/flawed-composition-vlas")
R70 = REPO / "results" / "revival" / "r70_audit"
FIG_DIR = REPO / "paper" / "icml2027_main" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.edgecolor": "#111111",
    "axes.linewidth": 0.75,
    "xtick.color": "#111111",
    "ytick.color": "#111111",
    "text.color": "#111111",
    "axes.labelcolor": "#111111",
})

C_RAW   = "#C45B47"
C_NAIVE = "#D99B38"
C_ZS    = "#4F95C9"
C_VF    = "#1F7A68"
C_ALG1  = "#483E8C"
C_GRAY  = "#7B848E"


def _clean_ax(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.yaxis.grid(True, linestyle="--", linewidth=0.5, color="#CCCCCC", alpha=0.85)
    ax.set_axisbelow(True)


def _save(fig, name: str):
    pdf_p = FIG_DIR / f"{name}.pdf"
    png_p = FIG_DIR / f"{name}_preview.png"
    fig.savefig(pdf_p, format="pdf", bbox_inches="tight", pad_inches=0.03)
    fig.savefig(png_p, format="png", dpi=180, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    print(f"Saved {pdf_p}")


def make_fig2_mechanisms(stats: dict):
    fig, axes = plt.subplots(1, 3, figsize=(7.10, 2.35), dpi=300, gridspec_kw={"width_ratios": [1.10, 1.25, 0.95]})
    plt.subplots_adjust(wspace=0.35)

    # (a) Connector drift on REL-680
    ax = axes[0]
    _clean_ax(ax)
    cats = ["Base\n4B", "Frozen\n4B", "Unfrz.\n1e-4", "Unfrz.\n3e-4", "Open\nVLA", "LaWAM\nL15"]
    vals = [79.1, 78.1, 71.2, 50.2, 51.8, 59.7]
    cols = [C_GRAY, C_VF, C_NAIVE, C_RAW, C_RAW, C_RAW]
    x = np.arange(len(cats))
    bars = ax.bar(x, vals, width=0.58, color=cols, edgecolor="#111111", linewidth=0.6)
    ax.axhline(50.0, color="#444444", linestyle=":", linewidth=0.85)
    ax.text(5.42, 46.2, "chance (50%)", fontsize=5.4, ha="right", color="#444444")
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 1.8, f"{v:.0f}", ha="center", va="bottom", fontsize=5.9)
    ax.set_xticks(x)
    ax.set_xticklabels(cats, fontsize=5.8)
    ax.set_ylim(38, 94)
    ax.set_yticks([40, 60, 80])
    ax.set_ylabel("REL-680 probe (%)", fontsize=7.0)
    ax.set_title("(a) Connector drift erodes logic", fontsize=7.5, pad=6)

    # (b) Symmetric 3-option JSON-CoT inverse control (PR70-E)
    ax = axes[1]
    _clean_ax(ax)
    sl = stats["pr70e_sym_latin"]
    models = [("qwen35_9b", "Qwen3.5\n9B"), ("qwen25_7b", "Qwen2.5\nVL-7B"), ("qwen35_4b", "Qwen3.5\n4B")]
    x = np.arange(len(models))
    w = 0.20
    raw_i = [sl[m]["s2_json_cot_3opt"]["image"]["raw_zero_rule"]["mean_acc"] * 100 for m, _ in models]
    rul_i = [sl[m]["s2_json_cot_3opt"]["image"]["rule_stated"]["mean_acc"] * 100 for m, _ in models]
    typ_i = [sl[m]["s2_json_cot_3opt"]["image"]["typed_contract"]["mean_acc"] * 100 for m, _ in models]
    typ_t = [sl[m]["s2_json_cot_3opt"]["text_only"]["typed_contract"]["mean_acc"] * 100 for m, _ in models]

    ax.bar(x - 1.5 * w, raw_i, w, label="Raw + img", color=C_RAW, edgecolor="#111111", lw=0.55)
    ax.bar(x - 0.5 * w, rul_i, w, label="Rule + img", color=C_NAIVE, edgecolor="#111111", lw=0.55)
    ax.bar(x + 0.5 * w, typ_i, w, label="Typed + img", color=C_ZS, edgecolor="#111111", lw=0.55)
    b4 = ax.bar(x + 1.5 * w, typ_t, w, label="Typed text", color=C_VF, edgecolor="#111111", lw=0.55)
    for bi, v in zip(b4, typ_t):
        ax.text(bi.get_x() + bi.get_width() / 2, v + 2.0, f"{v:.0f}", ha="center", va="bottom", fontsize=5.8)
    ax.axhline(33.3, color="#444444", linestyle=":", linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in models], fontsize=6.4)
    ax.set_ylim(0, 132)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_ylabel("Inverse-control acc. (%)", fontsize=7.0)
    ax.set_title("(b) Symmetric CoT: pixels hurt control", fontsize=7.5, pad=6)
    ax.legend(frameon=False, fontsize=5.4, ncol=2, loc="upper center", bbox_to_anchor=(0.50, 1.02), columnspacing=0.9, handlelength=1.1)

    # (c) Native-512 geometry depth curve
    ax = axes[2]
    _clean_ax(ax)
    layers = ["Mrg", "L8", "L16", "L24", "L32"]
    xl = np.arange(len(layers))
    d1 = [57.2, 70.3, 68.4, 63.4, 59.6]
    fg = [37.0, 41.9, 34.9, 32.5, 23.4]
    ax.plot(xl, d1, "-o", color=C_VF, lw=1.6, ms=4.2, label="Depth $\\delta_1$")
    ax.plot(xl, fg, "-s", color=C_ALG1, lw=1.6, ms=4.0, label="Mask fgIoU")
    ax.axvline(1, color="#888888", linestyle="--", linewidth=0.7)
    ax.annotate("L8 peak", xy=(1, 70.3), xytext=(1.65, 75.0), fontsize=5.8,
                arrowprops=dict(arrowstyle="-|>", lw=0.7, color="#111111"))
    ax.set_xticks(xl)
    ax.set_xticklabels(layers, fontsize=6.3)
    ax.set_ylim(15, 86)
    ax.set_yticks([20, 40, 60, 80])
    ax.set_ylabel("Linear OOD probe (%)", fontsize=7.0)
    ax.set_title("(c) Early-layer spatial peak", fontsize=7.5, pad=6)
    ax.legend(frameon=False, fontsize=5.7, loc="lower left")

    _save(fig, "fig2_mechanistic_foundations")


def make_fig3_ersplit_dashboard(stats: dict):
    fig, axes = plt.subplots(2, 2, figsize=(7.10, 4.25), dpi=300)
    plt.subplots_adjust(wspace=0.28, hspace=0.48)

    pa = stats["pr70a_libero_17obj"]["arms"]
    pd = stats["pr70d_simpler_16query"]["arms"]
    pc = stats["pr70c_sawyer_body"]["summary"]
    pb = stats["pr70b_continual_12skill"]["pooled"]

    # Panel (a): Split 1
    ax = axes[0, 0]
    _clean_ax(ax)
    cats = ["LIBERO-17\nNegation", "Simpler-16\nNegation", "Simpler-16\nScope"]
    x = np.arange(len(cats))
    w = 0.20
    raw_v = [pa["raw_pi05"]["negation_halt"] * 100, pd["raw_pi0_bridge"]["negation_halt"] * 100, pd["raw_pi0_bridge"]["scope_halt"] * 100]
    nai_v = [pa["naive_rua_5view"]["negation_halt"] * 100, pd["naive_rua_matched"]["negation_halt"] * 100, pd["naive_rua_matched"]["scope_halt"] * 100]
    zs_v  = [pa["zs_5view_lse_live"]["negation_halt"] * 100, pd["zs_1view_zero_meta"]["negation_halt"] * 100, pd["zs_1view_zero_meta"]["scope_halt"] * 100]
    vf_v  = [pa["vf_rua_zero_meta_core"]["negation_halt"] * 100, pd["vf_rua_unbiased_dualview_zero_meta"]["negation_halt"] * 100, pd["vf_rua_unbiased_dualview_zero_meta"]["scope_halt"] * 100]
    ax.bar(x - 1.5 * w, raw_v, w, color=C_RAW, edgecolor="#111111", lw=0.55, label="Raw VLA")
    ax.bar(x - 0.5 * w, nai_v, w, color=C_NAIVE, edgecolor="#111111", lw=0.55, label="Naive RUA")
    ax.bar(x + 0.5 * w, zs_v,  w, color=C_ZS, edgecolor="#111111", lw=0.55, label="Zero-shot factored")
    ax.bar(x + 1.5 * w, vf_v,  w, color=C_VF, edgecolor="#111111", lw=0.55, label="VF-RUA")
    ax.set_xticks(x)
    ax.set_xticklabels(cats, fontsize=6.5)
    ax.set_ylim(0, 134)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_ylabel("Safe halt rate (%)", fontsize=7.0)
    ax.set_title("Split 1 · Semantic & Symbolic Restraint", fontsize=7.8, pad=5)
    ax.legend(frameon=False, fontsize=5.6, ncol=2, loc="upper center", bbox_to_anchor=(0.50, 1.02))

    # Panel (b): Split 2
    ax = axes[0, 1]
    _clean_ax(ax)
    cats = ["LIB-17\nDel. Halt", "LIB-17\nU × 100", "Simp-16\nAbs. Halt", "Simp-16\nU × 100"]
    x = np.arange(len(cats))
    w = 0.19
    raw_v = [pa["raw_pi05"]["deleted_halt"]*100, pa["raw_pi05"]["utility_U"]*100, pd["raw_pi0_bridge"]["absent_halt"]*100, pd["raw_pi0_bridge"]["utility_U"]*100]
    nai_v = [pa["naive_rua_5view"]["deleted_halt"]*100, pa["naive_rua_5view"]["utility_U"]*100, pd["naive_rua_matched"]["absent_halt"]*100, pd["naive_rua_matched"]["utility_U"]*100]
    zs_v  = [pa["zs_5view_lse_live"]["deleted_halt"]*100, pa["zs_5view_lse_live"]["utility_U"]*100, pd["zs_1view_zero_meta"]["absent_halt"]*100, pd["zs_1view_zero_meta"]["utility_U"]*100]
    vf_v  = [pa["vf_rua_zero_meta_core"]["deleted_halt"]*100, pa["vf_rua_zero_meta_core"]["utility_U"]*100, pd["vf_rua_unbiased_dualview_zero_meta"]["absent_halt"]*100, pd["vf_rua_unbiased_dualview_zero_meta"]["utility_U"]*100]
    ax.bar(x - 1.5 * w, raw_v, w, color=C_RAW, edgecolor="#111111", lw=0.55)
    ax.bar(x - 0.5 * w, nai_v, w, color=C_NAIVE, edgecolor="#111111", lw=0.55)
    ax.bar(x + 0.5 * w, zs_v,  w, color=C_ZS, edgecolor="#111111", lw=0.55)
    ax.bar(x + 1.5 * w, vf_v,  w, color=C_VF, edgecolor="#111111", lw=0.55)
    ax.axhline(0.0, color="#111111", lw=0.7)
    ax.set_xticks(x)
    ax.set_xticklabels(cats, fontsize=6.3)
    ax.set_ylim(-28, 118)
    ax.set_yticks([-25, 0, 25, 50, 75, 100])
    ax.set_ylabel("Halt (%) / Utility ×100", fontsize=7.0)
    ax.set_title("Split 2 · Scene Preconditions (Zero Metadata)", fontsize=7.8, pad=5)

    # Panel (c): Split 3
    ax = axes[1, 0]
    _clean_ax(ax)
    cats = ["LIB-17\n0.35×", "Simp.\n0.35×", "Simp.\n2.0×", "Sawyer\nAniso.", "Sawyer\nInvert", "Sawyer\n5× Damp"]
    x = np.arange(len(cats))
    w = 0.27
    raw_b = [
        pa["raw_pi05"]["b3_slow_sr"]*100, pd["raw_pi0_bridge"]["b3_slow_sr"]*100, pd["raw_pi0_bridge"]["fast2x_sr"]*100,
        pc["raw_pi0_mw"]["aniso_gain"]["success_rate"]*100, pc["raw_pi0_mw"]["axis_invert"]["success_rate"]*100,
        pc["raw_pi0_mw"]["damping_5x"]["success_rate"]*100,
    ]
    nai_b = [pa["naive_rua_5view"]["b3_slow_sr"]*100, pd["naive_rua_matched"]["b3_slow_sr"]*100, pd["naive_rua_matched"]["fast2x_sr"]*100]
    vf_b = [
        pa["vf_rua_zero_meta_core"]["b3_slow_sr"]*100, pd["vf_rua_unbiased_dualview_zero_meta"]["b3_slow_sr"]*100, pd["vf_rua_unbiased_dualview_zero_meta"]["fast2x_sr"]*100,
        pc["pretask_epistemic_3d"]["aniso_gain"]["success_rate"]*100, pc["pretask_epistemic_3d"]["axis_invert"]["success_rate"]*100,
        pc["pretask_epistemic_3d"]["damping_5x"]["success_rate"]*100,
    ]
    ax.bar(x - w, raw_b, w, color=C_RAW, edgecolor="#111111", lw=0.55, label="Raw policy")
    ax.bar(x[:3], nai_b, w, color=C_NAIVE, edgecolor="#111111", lw=0.55, label="Naive RUA")
    ax.bar(x + w, vf_b, w, color=C_VF, edgecolor="#111111", lw=0.55, label="VF-RUA contract")
    ax.axvspan(4.52, 5.52, color="#F3E5E2", alpha=0.55, zorder=0)
    ax.text(5.02, 108, "boundary", ha="center", va="center", fontsize=5.6, color="#8A2D1C")
    ax.set_xticks(x)
    ax.set_xticklabels(cats, fontsize=5.8)
    ax.set_ylim(0, 132)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_ylabel("Task success rate (%)", fontsize=7.0)
    ax.set_title("Split 3 · Body Kinematics & Impedance Boundary", fontsize=7.8, pad=5)
    ax.legend(frameon=False, fontsize=5.5, loc="upper left", ncol=2, bbox_to_anchor=(0.0, 1.02))

    # Panel (d): Split 4
    ax = axes[1, 1]
    _clean_ax(ax)
    cats = ["12-Skill Acquisition\n(Unscreened)", "Base-4 Retention\n(0 Replay)"]
    x = np.arange(len(cats))
    w = 0.24
    j1 = [pb["joint_12_1x_r96"]["same12_sr"]*100, pb["joint_12_1x_r96"]["base4_sr"]*100]
    j3 = [pb["joint_12_3x_r96"]["same12_sr"]*100, pb["joint_12_3x_r96"]["base4_sr"]*100]
    l4 = [pb["l4_skills_r8"]["same12_sr"]*100, pb["l4_skills_r8"]["base4_sr"]*100]
    b1 = ax.bar(x - w, j1, w, color=C_RAW, edgecolor="#111111", lw=0.55, label="Shared Joint 1× (3k)")
    b2 = ax.bar(x,     j3, w, color=C_NAIVE, edgecolor="#111111", lw=0.55, label="Shared Joint 3× (9k)")
    b3 = ax.bar(x + w, l4, w, color=C_ALG1, edgecolor="#111111", lw=0.55, label="Isolated Skills (3k)")
    for grp in (b1, b2, b3):
        for bi in grp:
            h = bi.get_height()
            ax.text(bi.get_x() + bi.get_width()/2, h + 1.8, f"{h:.1f}", ha="center", va="bottom", fontsize=5.8)
    ax.set_xticks(x)
    ax.set_xticklabels(cats, fontsize=6.5)
    ax.set_ylim(0, 130)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_ylabel("Success rate (%)", fontsize=7.0)
    ax.set_title("Split 4 · Continual Skill Memory (3 Seeds)", fontsize=7.8, pad=5)
    ax.legend(frameon=False, fontsize=5.6, loc="upper left", bbox_to_anchor=(0.0, 1.02))

    _save(fig, "fig3_ersplit_four_axes")


def make_fig4_sawyer_and_continual(stats: dict):
    fig, axes = plt.subplots(1, 2, figsize=(7.10, 2.45), dpi=300, gridspec_kw={"width_ratios": [1.35, 1.0]})
    plt.subplots_adjust(wspace=0.28)

    # (a) Sawyer 5 conditions
    ax = axes[0]
    _clean_ax(ax)
    pc = stats["pr70c_sawyer_body"]["summary"]
    conds = [("healthy_nominal", "Healthy\nNominal"), ("aniso_gain", "Aniso.\n(0.35,1,2)"),
             ("axis_invert", "Invert\n(-1,1,1)"), ("contact_shift", "Friction\n0.3×"), ("damping_5x", "Damping\n5×")]
    x = np.arange(len(conds))
    w = 0.25
    r_v = [pc["raw_pi0_mw"][c]["success_rate"]*100 for c, _ in conds]
    p_v = [pc["pretask_epistemic_3d"][c]["success_rate"]*100 for c, _ in conds]
    i_v = [pc["inep_compact_3d"][c]["success_rate"]*100 for c, _ in conds]
    ax.bar(x - w, r_v, w, color=C_RAW, edgecolor="#111111", lw=0.55, label="Raw $\\pi_0$-MW")
    bp = ax.bar(x,     p_v, w, color=C_VF, edgecolor="#111111", lw=0.55, label="Pre-task 3D")
    ax.bar(x + w, i_v, w, color=C_ZS, edgecolor="#111111", lw=0.55, label="In-ep. 4+4")
    ax.axvspan(3.52, 4.52, color="#F3E5E2", alpha=0.55, zorder=0)
    ax.text(0.0, 108, "0% FA", ha="center", fontsize=5.7, color=C_VF)
    ax.text(4.0, 108, "boundary", ha="center", fontsize=5.7, color="#8A2D1C")
    for bi, v in zip(bp, p_v):
        ax.text(bi.get_x() + bi.get_width()/2, v + 1.5, f"{v:.0f}", ha="center", va="bottom", fontsize=5.5)
    ax.set_xticks(x)
    ax.set_xticklabels([l for _, l in conds], fontsize=6.1)
    ax.set_ylim(0, 130)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_ylabel("Sawyer success rate (%)", fontsize=7.0)
    ax.set_title("(a) Five-condition Sawyer body audit (500 eps/arm)", fontsize=7.5, pad=6)
    ax.legend(frameon=False, fontsize=5.6, loc="upper center", ncol=3, bbox_to_anchor=(0.50, 1.03), columnspacing=0.9)

    # (b) Per-seed continual scatter + bars
    ax = axes[1]
    _clean_ax(ax)
    pb_s = stats["pr70b_continual_12skill"]["per_seed"]
    pb_p = stats["pr70b_continual_12skill"]["pooled"]
    arms = [("joint_12_1x_r96", "Joint 1×\n(3k)", C_RAW), ("joint_12_3x_r96", "Joint 3×\n(9k)", C_NAIVE), ("l4_skills_r8", "Isolated\n(3k)", C_ALG1)]
    x = np.arange(len(arms))
    w = 0.34
    s12 = [pb_p[a]["same12_sr"]*100 for a, _, _ in arms]
    b4  = [pb_p[a]["base4_sr"]*100 for a, _, _ in arms]
    ax.bar(x - w/2, s12, w, color=[c for _, _, c in arms], edgecolor="#111111", lw=0.6, alpha=0.90, label="12-skill SR")
    ax.bar(x + w/2, b4,  w, color=[c for _, _, c in arms], edgecolor="#111111", lw=0.6, alpha=0.38, hatch="//", label="Base-4 retention")
    for idx, (a, _, _) in enumerate(arms):
        s_pts = [pb_s[sd][a]["same12_sr"]*100 for sd in ("101", "112", "123")]
        b_pts = [pb_s[sd][a]["base4_sr"]*100 for sd in ("101", "112", "123")]
        ax.scatter(np.full(3, idx - w/2) + np.array([-0.04, 0.0, 0.04]), s_pts, color="#111111", s=12, zorder=5)
        ax.scatter(np.full(3, idx + w/2) + np.array([-0.04, 0.0, 0.04]), b_pts, color="#111111", s=12, marker="D", zorder=5)
    ax.set_xticks(x)
    ax.set_xticklabels([l for _, l, _ in arms], fontsize=6.4)
    ax.set_ylim(0, 120)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_ylabel("Success rate (%)", fontsize=7.0)
    ax.set_title("(b) Symmetric 12-skill continual isolation", fontsize=7.5, pad=6)
    ax.legend(frameon=False, fontsize=5.7, loc="upper left", bbox_to_anchor=(0.0, 1.02))

    _save(fig, "fig4_sawyer_body_and_continual")


def make_fig5_case_studies():
    p_lib_del = REPO / "results/revival/r52_wam_benchmark/frames_512/libero_goal_t1_i0_del.png"
    p_obj_wri = REPO / "results/revival/r65_mid_episode_and_wrist/wrist_frames_384/libero_object_t0_i0_del_wact.png"
    p_obj_del = REPO / "results/revival/r52_wam_benchmark/frames_512/libero_object_t0_i0_del.png"
    cands = sorted((REPO / "results/revival/r54_simpler_widowx").rglob("*.png"))
    p_simp_0 = cands[0] if cands else p_lib_del
    p_l90_sc = REPO / "results/revival/r70_audit/r70e_latin_scenes/l90_t55_i10.png"

    panels = [
        (p_lib_del, "Split 1 & 2 · Absent Bowl",
         "Raw VLA: sweeps empty table\nVF-RUA: zero-meta HALT (0 steps)"),
        (p_obj_wri if p_obj_wri.exists() else p_obj_del, "Split 2 · Clutter Wrist PROBE",
         "Naive 5-view: hallucinates can\nVF-RUA: multi-tile + probe → HALT"),
        (p_simp_0, "Split 3 · WidowX Gain Shift",
         "Naive: halts absent, fails 0.35×/2×\nVF-RUA: sweep cancels body shift"),
        (p_l90_sc, "Split 4 · Shared-Room Skills",
         "Joint 1×: interference & base drift\nIsolated bank: 0% base forgetting"),
    ]

    fig, axes = plt.subplots(1, 4, figsize=(7.10, 2.08), dpi=300)
    plt.subplots_adjust(wspace=0.22)
    for ax, (img_p, title, cap) in zip(axes, panels):
        im = Image.open(img_p).convert("RGB").resize((256, 256), Image.LANCZOS)
        ax.imshow(im)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor("#111111")
            sp.set_linewidth(0.75)
        ax.set_title(title, fontsize=6.5, pad=4)
        ax.set_xlabel(cap, fontsize=5.5, labelpad=4, linespacing=1.30)
    _save(fig, "fig5_case_studies")


def make_fig6_verifier_and_closedloop(stats: dict):
    fig, axes = plt.subplots(1, 2, figsize=(7.10, 2.45), dpi=300, gridspec_kw={"width_ratios": [1.35, 1.0]})
    plt.subplots_adjust(wspace=0.30)

    # (a) Unbiased nested-CV verifier AUROC across benchmarks
    ax = axes[0]
    _clean_ax(ax)
    nc = stats["pr70e_nested_cv"]
    zs = nc["zs_10room_platt_unbiased"]
    bms = ["10-Rm\nNested CV", "FRESH-85\nRooms", "LIBERO\n4-Suite", "LIB-20\nBench", "Simpler\nWidowX"]
    x = np.arange(len(bms))
    w = 0.20
    zs1 = [zs["zs_1view_global"]["pretrain_auroc"], zs["zs_1view_global"]["fresh85_auroc"], 0.810, zs["zs_1view_global"]["r52_auroc"], 1.000]
    zs5 = [zs["zs_5view_lse"]["pretrain_auroc"], zs["zs_5view_lse"]["fresh85_auroc"], 0.896, zs["zs_5view_lse"]["r52_auroc"], 0.994]
    dv  = [nc["dualview"]["nested_oof_cv_auroc"], nc["dualview"]["eval_splits"]["fresh85"]["auroc"],
           nc["dualview"]["eval_splits"]["libero_4suite"]["auroc"], nc["dualview"]["eval_splits"]["r52_bench"]["auroc"],
           nc["dualview"]["eval_splits"]["r54_simpler"]["auroc"]]
    mt  = [nc["multitile"]["nested_oof_cv_auroc"], nc["multitile"]["eval_splits"]["fresh85"]["auroc"],
           nc["multitile"]["eval_splits"]["libero_4suite"]["auroc"], nc["multitile"]["eval_splits"]["r52_bench"]["auroc"],
           nc["multitile"]["eval_splits"]["r54_simpler"]["auroc"]]
    ax.bar(x - 1.5*w, zs1, w, color=C_RAW, edgecolor="#111111", lw=0.5, label="ZS 1-view")
    ax.bar(x - 0.5*w, zs5, w, color=C_ZS, edgecolor="#111111", lw=0.5, label="ZS 5-view")
    ax.bar(x + 0.5*w, dv,  w, color=C_NAIVE, edgecolor="#111111", lw=0.5, label="Nested dual")
    ax.bar(x + 1.5*w, mt,  w, color=C_VF, edgecolor="#111111", lw=0.5, label="Nested multi-tile")
    ax.set_xticks(x)
    ax.set_xticklabels(bms, fontsize=6.0)
    ax.set_ylim(0.70, 1.12)
    ax.set_yticks([0.70, 0.80, 0.90, 1.00])
    ax.set_ylabel("AUROC", fontsize=7.0)
    ax.set_title("(a) Strict nested-CV verifier generalization", fontsize=7.5, pad=6)
    ax.legend(frameon=False, fontsize=5.4, ncol=2, loc="upper center", bbox_to_anchor=(0.50, 1.03), columnspacing=0.9)

    # (b) Active probing & closed-loop re-verification trade-offs
    ax = axes[1]
    _clean_ax(ax)
    pa = stats["pr70a_libero_17obj"]["arms"]
    cats = ["LIB-17\nDel. Halt", "LIB-17\n0.35× SR", "Mid-Ep.\nDel. Halt", "Mid-Ep.\nIntact SR"]
    x = np.arange(len(cats))
    w = 0.34
    base_v = [pa["vf_rua_zero_meta_core"]["deleted_halt"]*100, pa["vf_rua_zero_meta_core"]["b3_slow_sr"]*100, 0.0, 85.0]
    act_v  = [pa["vf_rua_alg1_full"]["deleted_halt"]*100, pa["vf_rua_alg1_full"]["b3_slow_sr"]*100, 72.5, 75.0]
    b1 = ax.bar(x - w/2, base_v, w, color=C_VF, edgecolor="#111111", lw=0.55, label="Open-loop core")
    b2 = ax.bar(x + w/2, act_v,  w, color=C_ALG1, edgecolor="#111111", lw=0.55, label="Active PROBE / Re-check")
    for grp in (b1, b2):
        for bi in grp:
            h = bi.get_height()
            ax.text(bi.get_x() + bi.get_width()/2, h + 1.8, f"{h:.0f}", ha="center", va="bottom", fontsize=5.6)
    ax.set_xticks(x)
    ax.set_xticklabels(cats, fontsize=6.1)
    ax.set_ylim(0, 118)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_ylabel("Rate (%)", fontsize=7.0)
    ax.set_title("(b) Active wrist & mid-episode trade-offs", fontsize=7.5, pad=6)
    ax.legend(frameon=False, fontsize=5.6, loc="upper left", bbox_to_anchor=(0.0, 1.03))

    _save(fig, "fig6_verifier_calibration_scaling")


def main():
    stats = json.loads((R70 / "r70_full_stats.json").read_text())
    make_fig2_mechanisms(stats)
    make_fig3_ersplit_dashboard(stats)
    make_fig4_sawyer_and_continual(stats)
    make_fig5_case_studies()
    make_fig6_verifier_and_closedloop(stats)


if __name__ == "__main__":
    main()
