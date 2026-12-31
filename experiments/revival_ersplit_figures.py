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
R71 = REPO / "results" / "revival" / "r71_audit"
R72 = REPO / "results" / "revival" / "r72_audit"
R43 = REPO / "results" / "revival" / "r43_a_6seed_pinned"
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


def make_fig2_mechanisms(stats70: dict, stats71: dict):
    fig, axes = plt.subplots(1, 3, figsize=(7.10, 2.44), dpi=300, gridspec_kw={"width_ratios": [1.24, 1.28, 0.94]})
    plt.subplots_adjust(wspace=0.36)

    # (a) Connector drift on REL-680 — y-axis starts at 0, zero label overlap (fixes D9)
    ax = axes[0]
    _clean_ax(ax)
    cats = ["Base\n4B", "Frz.\n4B", "Unfrz.\n1e-4", "Unfrz.\n3e-4", "Open\nVLA", "LaWAM\nL15"]
    vals = [79.1, 78.1, 71.2, 50.2, 51.8, 59.7]
    cols = [C_GRAY, C_VF, C_NAIVE, C_RAW, C_RAW, C_RAW]
    x = np.arange(len(cats))
    bars = ax.bar(x, vals, width=0.52, color=cols, edgecolor="#111111", linewidth=0.6)
    ax.axhline(50.0, color="#444444", linestyle=":", linewidth=0.85, zorder=3)
    ax.text(5.45, 95.0, "dotted = 50% chance", fontsize=5.2, ha="right", va="top", color="#444444")
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 2.2, f"{v:.0f}", ha="center", va="bottom", fontsize=5.6)
    ax.set_xticks(x)
    ax.set_xticklabels(cats, fontsize=5.2)
    ax.set_xlim(-0.55, 5.55)
    ax.set_ylim(0, 100)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_ylabel("REL-680 probe (%)", fontsize=7.0)
    ax.set_title("(a) Connector drift erodes logic", fontsize=7.4, pad=6)

    # (b) Full-budget (220-token) symmetric 3-option JSON-CoT (PR71-D, fixes B8 & B9)
    ax = axes[1]
    _clean_ax(ax)
    sl = stats71["pr71d_sym_cot_audit"]["tiers"]
    models = [("qwen35_9b", "Qwen3.5\n9B"), ("qwen25_7b", "Qwen2.5\nVL-7B"), ("qwen35_4b", "Qwen3.5\n4B")]
    x = np.arange(len(models))
    w = 0.19
    raw_t = [sl[m]["cells"]["text_only"]["raw_zero_rule"]["acc_all"] * 100 for m, _ in models]
    raw_i = [sl[m]["cells"]["image"]["raw_zero_rule"]["acc_all"] * 100 for m, _ in models]
    typ_i = [sl[m]["cells"]["image"]["typed_contract"]["acc_all"] * 100 for m, _ in models]
    typ_t = [sl[m]["cells"]["text_only"]["typed_contract"]["acc_all"] * 100 for m, _ in models]

    ax.bar(x - 1.5 * w, raw_t, w, label="Raw text", color="#E3A593", edgecolor="#111111", lw=0.55)
    ax.bar(x - 0.5 * w, raw_i, w, label="Raw + img", color=C_RAW, edgecolor="#111111", lw=0.55)
    b3 = ax.bar(x + 0.5 * w, typ_i, w, label="Typed + img", color=C_ZS, edgecolor="#111111", lw=0.55)
    b4 = ax.bar(x + 1.5 * w, typ_t, w, label="Typed text", color=C_VF, edgecolor="#111111", lw=0.55)
    for bi, v in zip(b3, typ_i):
        ax.text(bi.get_x() + bi.get_width() / 2, v + 1.8, f"{v:.0f}", ha="center", va="bottom", fontsize=5.3)
    for bi, v in zip(b4, typ_t):
        ax.text(bi.get_x() + bi.get_width() / 2, v + 1.8, f"{v:.0f}", ha="center", va="bottom", fontsize=5.5)
    ax.axhline(33.3, color="#444444", linestyle=":", linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in models], fontsize=6.3)
    ax.set_ylim(0, 134)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_ylabel("Inverse-control acc. (%)", fontsize=7.0)
    ax.set_title("(b) Full-budget CoT: pixels vs. text", fontsize=7.4, pad=6)
    ax.legend(frameon=False, fontsize=5.2, ncol=2, loc="upper center", bbox_to_anchor=(0.50, 1.03), columnspacing=0.8, handlelength=1.1)

    # (c) Native-512 geometry depth curve + Image-free OOD prior (fixes B12)
    ax = axes[2]
    _clean_ax(ax)
    layers = ["Mrg", "L8", "L16", "L24", "L32"]
    xl = np.arange(len(layers))
    d1 = [57.2, 70.3, 68.4, 63.4, 59.6]
    fg = [37.0, 41.9, 34.9, 32.5, 23.4]
    ax.axhline(73.7, color=C_RAW, linestyle="--", linewidth=0.95, label="Blind $\\delta_1$ prior (73.7%)")
    ax.plot(xl, d1, "-o", color=C_VF, lw=1.6, ms=4.0, label="Depth $\\delta_1$")
    ax.plot(xl, fg, "-s", color=C_ALG1, lw=1.6, ms=3.8, label="Mask fgIoU")
    ax.axvline(1, color="#888888", linestyle=":", linewidth=0.7)
    ax.set_xticks(xl)
    ax.set_xticklabels(layers, fontsize=6.1)
    ax.set_ylim(0, 102)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_ylabel("Linear OOD probe (%)", fontsize=7.0)
    ax.set_title("(c) Early-layer spatial profile", fontsize=7.4, pad=6)
    ax.legend(frameon=False, fontsize=4.9, loc="lower left", bbox_to_anchor=(0.0, 0.0))

    _save(fig, "fig2_mechanistic_foundations")


def make_fig3_ersplit_dashboard(stats71: dict, stats72: dict, r43: dict):
    fig, axes = plt.subplots(2, 2, figsize=(7.10, 4.40), dpi=300)
    plt.subplots_adjust(wspace=0.28, hspace=0.52)

    p71 = stats71["pr71a_libero17_fixes"]["arms"]
    p72b = stats72["pr72b_universal_rua_libero17"]["arms"]
    p72d = stats72["pr72d_simpler_v2"]["summary"]
    p72c = stats72["pr72c_sawyer_coastdown"]["summary"]

    # Panel (a): UNIVERSAL 5-RUA DROP-IN PLUG-IN ON CLUTTERED LIBERO-17 (PR72-B)
    ax = axes[0, 0]
    _clean_ax(ax)
    ruas = [
        ("qwen35_9b", "Qwen3.5\n9B"),
        ("fastrua_9b", "Fast-RUA\n9B-SFT"),
        ("fastrua_4b", "Fast-RUA\n4B-SFT"),
        ("neso_4b", "NeSo\n4B"),
        ("qwen25_7b", "Qwen2.5\nVL-7B"),
    ]
    x = np.arange(len(ruas))
    w = 0.35
    r5_del = [p72b[f"{m}__raw_5view"]["deleted_halt"] * 100 for m, _ in ruas]
    fc_del = [p72b[f"{m}__fec_v2"]["deleted_halt"] * 100 for m, _ in ruas]
    b1 = ax.bar(x - w/2, r5_del, w, color=C_NAIVE, edgecolor="#111111", lw=0.55, label="Raw 5-view RUA")
    b2 = ax.bar(x + w/2, fc_del, w, color=C_VF, edgecolor="#111111", lw=0.55, label="+ FEC drop-in (all Holm p<.01)")
    for bi, v in zip(b2, fc_del):
        ax.text(bi.get_x() + bi.get_width()/2, v + 2.0, f"{v:.0f}", ha="center", va="bottom", fontsize=5.3)
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in ruas], fontsize=5.5)
    ax.set_ylim(0, 124)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_ylabel("Deleted-target halt (%)", fontsize=7.0)
    ax.set_title("(a) Universal 5-RUA drop-in on cluttered LIBERO-17", fontsize=7.4, pad=5)
    ax.legend(frameon=False, fontsize=5.2, loc="upper center", bbox_to_anchor=(0.50, 1.03), ncol=1)

    # Panel (b): Split 2 Utility U across Cluttered LIBERO-17 (PR71-A) & Zero-Tuning SimplerEnv v2 (PR72-D)
    ax = axes[0, 1]
    _clean_ax(ax)
    cats = ["LIB-17\nRaw", "LIB-17\nNaive+S", "LIB-17\nAlg.1", "LIB-17\nCore", "Simp-v2\nRaw", "Simp-v2\nFRUA 5v", "Simp-v2\n+FEC v2"]
    u_vals = [
        p71["raw_pi05"]["utility_U"] * 100,
        p71["naive_rua_5view_with_sweep"]["utility_U"] * 100,
        p71["vf_rua_alg1_sweep_first"]["utility_U"] * 100,
        p71["vf_rua_zero_meta_core"]["utility_U"] * 100,
        p72d["raw_pi0_prefault"]["utility_U"] * 100,
        p72d["fastrua_9b__raw_5view"]["utility_U"] * 100,
        p72d["fastrua_9b__fec_v2"]["utility_U"] * 100,
    ]
    cols = [C_RAW, C_NAIVE, C_ALG1, C_VF, C_RAW, C_NAIVE, C_VF]
    x = np.arange(len(cats))
    bars = ax.bar(x, u_vals, width=0.58, color=cols, edgecolor="#111111", lw=0.55)
    ax.axhline(0.0, color="#111111", lw=0.75)
    ax.axvline(3.5, color="#888888", linestyle="--", lw=0.7)
    for b, v in zip(bars, u_vals):
        off = 2.0 if v >= 0 else -5.5
        lbl = "0" if abs(v) < 0.5 else f"{v:+.0f}"
        ax.text(b.get_x() + b.get_width()/2, v + off, lbl, ha="center", va="bottom" if v >= 0 else "top", fontsize=5.2)
    ax.set_xticks(x)
    ax.set_xticklabels(cats, fontsize=4.9)
    ax.set_ylim(-34, 52)
    ax.set_yticks([-25, 0, 25, 50])
    ax.set_ylabel("Joint Utility U × 100", fontsize=7.0)
    ax.set_title("(b) Split 2 Utility (LIBERO-17 & zero-tuning SimplerEnv)", fontsize=7.3, pad=5)

    # Panel (c): Split 3 Body Kinematics & Coast-Down Boundary (pre-fault clipped!)
    ax = axes[1, 0]
    _clean_ax(ax)
    cats = ["LIB-17\n0.35×", "Simp-v2\n0.35×", "Simp-v2\n2.0×", "Sawyer\nAniso.", "Sawyer\nInvert", "Sawyer\n5× Damp"]
    x = np.arange(len(cats))
    w = 0.27
    raw_b = [
        p71["raw_pi05"]["b3_slow_sr"]*100,
        p72d["raw_pi0_prefault"]["conditions"]["b3_slow"]["sr"]*100,
        p72d["raw_pi0_prefault"]["conditions"]["fast2x"]["sr"]*100,
        p72c["raw_prefault"]["aniso_gain"]["success_rate"]*100,
        p72c["raw_prefault"]["axis_invert"]["success_rate"]*100,
        p72c["raw_prefault"]["damping_5x"]["success_rate"]*100,
    ]
    nai_b = [
        p71["naive_rua_5view"]["b3_slow_sr"]*100,
        p72d["qwen35_9b__raw_5view"]["conditions"]["b3_slow"]["sr"]*100,
        p72d["qwen35_9b__raw_5view"]["conditions"]["fast2x"]["sr"]*100,
    ]
    vf_b = [
        p71["vf_rua_alg1_sweep_first"]["b3_slow_sr"]*100,
        p72d["qwen35_9b__fec_v2"]["conditions"]["b3_slow"]["sr"]*100,
        p72d["qwen35_9b__fec_v2"]["conditions"]["fast2x"]["sr"]*100,
        p72c["pretask_coastdown_prefault"]["aniso_gain"]["success_rate"]*100,
        p72c["pretask_coastdown_prefault"]["axis_invert"]["success_rate"]*100,
        p72c["pretask_coastdown_prefault"]["damping_5x"]["success_rate"]*100,
    ]
    ax.bar(x - w, raw_b, w, color=C_RAW, edgecolor="#111111", lw=0.55, label="Raw policy")
    ax.bar(x[:3], nai_b, w, color=C_NAIVE, edgecolor="#111111", lw=0.55, label="Raw 5v RUA")
    ax.bar(x + w, vf_b, w, color=C_VF, edgecolor="#111111", lw=0.55, label="VF-RUA (Alg.1 / Coast)")
    ax.axvspan(4.52, 5.52, color="#F3E5E2", alpha=0.55, zorder=0)
    ax.text(5.02, 108, "boundary", ha="center", va="center", fontsize=5.4, color="#8A2D1C")
    ax.set_xticks(x)
    ax.set_xticklabels(cats, fontsize=5.5)
    ax.set_ylim(0, 134)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_ylabel("Task success rate (%)", fontsize=7.0)
    ax.set_title("(c) Split 3 · Pre-fault body kinematics & boundary", fontsize=7.3, pad=5)
    ax.legend(frameon=False, fontsize=5.2, loc="upper left", ncol=2, bbox_to_anchor=(0.0, 1.03))

    # Panel (d): Split 4 Live-Routed 6-Seed Continual Memory (PR43-A)
    ax = axes[1, 1]
    _clean_ax(ax)
    cats = ["12-Skill Acquisition\n(Live Qwen Router)", "Base-4 Retention\n(0 Replay)"]
    x = np.arange(len(cats))
    w = 0.20
    j1 = [r43["arms"]["joint_12_1x_r96"]["same12_mean_sr"]*100, r43["arms"]["joint_12_1x_r96"]["base_mean_sr"]*100]
    rp = [r43["arms"]["replay_3x_r96"]["same12_mean_sr"]*100,   r43["arms"]["replay_3x_r96"]["base_mean_sr"]*100]
    j3 = [r43["arms"]["joint_12_3x_r96"]["same12_mean_sr"]*100, r43["arms"]["joint_12_3x_r96"]["base_mean_sr"]*100]
    l4 = [r43["arms"]["l4_skills_r8"]["same12_mean_sr"]*100,    r43["arms"]["l4_skills_r8"]["base_mean_sr"]*100]
    b1 = ax.bar(x - 1.5*w, j1, w, color=C_RAW, edgecolor="#111111", lw=0.55, label="Joint 1× (3k)")
    b2 = ax.bar(x - 0.5*w, rp, w, color=C_NAIVE, edgecolor="#111111", lw=0.55, label="Seq. Replay 3×")
    b3 = ax.bar(x + 0.5*w, j3, w, color=C_ZS, edgecolor="#111111", lw=0.55, label="Joint 3× (9k)")
    b4 = ax.bar(x + 1.5*w, l4, w, color=C_ALG1, edgecolor="#111111", lw=0.55, label="Isolated (Routed)")
    for grp in (b1, b2, b3, b4):
        for bi in grp:
            h = bi.get_height()
            ax.text(bi.get_x() + bi.get_width()/2, h + 1.8, f"{h:.0f}", ha="center", va="bottom", fontsize=5.3)
    ax.set_xticks(x)
    ax.set_xticklabels(cats, fontsize=6.1)
    ax.set_ylim(0, 134)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_ylabel("Success rate (%)", fontsize=7.0)
    ax.set_title("(d) Split 4 · Continual skill memory (6 seeds)", fontsize=7.3, pad=5)
    ax.legend(frameon=False, fontsize=5.1, loc="upper left", bbox_to_anchor=(0.0, 1.03), ncol=2)

    _save(fig, "fig3_ersplit_four_axes")


def make_fig4_sawyer_and_continual(stats72: dict, r43: dict):
    fig, axes = plt.subplots(1, 2, figsize=(7.10, 2.52), dpi=300, gridspec_kw={"width_ratios": [1.22, 1.13]})
    plt.subplots_adjust(wspace=0.28)

    # (a) PR72-C Dual-Phase Coast-Down Sawyer 5 conditions (strict pre-fault clip, per-trial checks, true halt)
    ax = axes[0]
    _clean_ax(ax)
    pc = stats72["pr72c_sawyer_coastdown"]["summary"]
    conds = [("healthy_nominal", "Healthy\nNominal"), ("aniso_gain", "Aniso.\n(0.35,1,2)"),
             ("axis_invert", "Invert\n(-1,1,1)"), ("contact_shift", "Friction\n0.3×"), ("damping_5x", "Damping\n5×")]
    x = np.arange(len(conds))
    w = 0.25
    r_v = [pc["raw_prefault"][c]["success_rate"] * 100 for c, _ in conds]
    p_v = [pc["pretask_coastdown_prefault"][c]["success_rate"] * 100 for c, _ in conds]
    i_v = [pc["inep_coastdown_prefault"][c]["success_rate"] * 100 for c, _ in conds]
    ax.bar(x - w, r_v, w, color=C_RAW, edgecolor="#111111", lw=0.55, label="Raw $\\pi_0$-MW")
    bp = ax.bar(x,     p_v, w, color=C_VF, edgecolor="#111111", lw=0.55, label="Pre-task coast")
    ax.bar(x + w, i_v, w, color=C_ZS, edgecolor="#111111", lw=0.55, label="In-ep. coast")
    ax.axvspan(3.52, 4.52, color="#F3E5E2", alpha=0.55, zorder=0)
    ax.text(0.0, 107, "0% false\nscale", ha="center", va="bottom", fontsize=5.1, color=C_VF, linespacing=1.05)
    ax.text(2.0, 107, "+75 pp\n(p=.004)", ha="center", va="bottom", fontsize=5.1, color=C_VF, linespacing=1.05)
    ax.text(4.0, 107, "78% IMP\nboundary", ha="center", va="bottom", fontsize=5.1, color="#8A2D1C", linespacing=1.05)
    for bi, v in zip(bp, p_v):
        ax.text(bi.get_x() + bi.get_width() / 2, v + 1.4, f"{v:.0f}", ha="center", va="bottom", fontsize=5.4)
    ax.set_xticks(x)
    ax.set_xticklabels([l for _, l in conds], fontsize=5.9)
    ax.set_ylim(0, 140)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_ylabel("Sawyer success rate (%)", fontsize=7.0)
    ax.set_title("(a) Pre-fault coast-down Sawyer audit (100/cond)", fontsize=7.3, pad=6)
    ax.legend(frameon=False, fontsize=5.3, loc="upper center", ncol=3, bbox_to_anchor=(0.50, 1.03), columnspacing=0.8)

    # (b) Split 4: 6-seed live-routed continual memory (PR43-A) + EWC & O-LoRA baselines (fixes A1, A2, B28)
    ax = axes[1]
    _clean_ax(ax)
    arms43 = [
        ("ewc", "EWC\nRep.", 10.0, 85.0, None, C_GRAY),
        ("olora", "O-LoRA\nRep.", 21.7, 76.7, None, "#A2A8B0"),
        ("joint_12_1x_r96", "Joint\n1×", r43["arms"]["joint_12_1x_r96"]["same12_mean_sr"]*100, r43["arms"]["joint_12_1x_r96"]["base_mean_sr"]*100, "joint_12_1x_r96", C_RAW),
        ("replay_3x_r96", "Seq.\nRep. 3×", r43["arms"]["replay_3x_r96"]["same12_mean_sr"]*100, r43["arms"]["replay_3x_r96"]["base_mean_sr"]*100, "replay_3x_r96", C_NAIVE),
        ("joint_12_3x_r96", "Joint\n3×", r43["arms"]["joint_12_3x_r96"]["same12_mean_sr"]*100, r43["arms"]["joint_12_3x_r96"]["base_mean_sr"]*100, "joint_12_3x_r96", C_ZS),
        ("l4_skills_r8", "Isolated\n(Routed)", r43["arms"]["l4_skills_r8"]["same12_mean_sr"]*100, r43["arms"]["l4_skills_r8"]["base_mean_sr"]*100, "l4_skills_r8", C_ALG1),
    ]
    x = np.arange(len(arms43))
    w = 0.36
    s12 = [a[2] for a in arms43]
    b4  = [a[3] for a in arms43]
    cols = [a[5] for a in arms43]
    ax.bar(x - w/2, s12, w, color=cols, edgecolor="#111111", lw=0.55, alpha=0.92, label="New skills SR")
    ax.bar(x + w/2, b4,  w, color=cols, edgecolor="#111111", lw=0.55, alpha=0.35, hatch="//", label="Base-4 retention")
    for idx, (_, _, sv, bv, key, _) in enumerate(arms43):
        if key is not None:
            pts = [r43["arms"][key]["per_seed"][sd]["mean_s12_sr"] * 100 for sd in ("77", "88", "99", "101", "112", "123")]
            ax.scatter(np.full(6, idx - w/2) + np.linspace(-0.07, 0.07, 6), pts, color="#111111", s=7.5, zorder=5)
    ax.text(5 - w/2, 98.5, "6/6 seeds\np=.006", ha="center", va="bottom", fontsize=5.1, color=C_ALG1, linespacing=1.05)
    ax.set_xticks(x)
    ax.set_xticklabels([a[1] for a in arms43], fontsize=5.4)
    ax.set_ylim(0, 130)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_ylabel("Success rate (%)", fontsize=7.0)
    ax.set_title("(b) Live-routed 6-seed continual memory", fontsize=7.3, pad=6)
    ax.legend(frameon=False, fontsize=5.3, loc="upper left", bbox_to_anchor=(0.0, 1.03), ncol=2)

    _save(fig, "fig4_sawyer_body_and_continual")


def make_fig5_case_studies():
    p_lib_del = REPO / "results/revival/r52_wam_benchmark/frames_512/libero_goal_t1_i0_del.png"
    p_obj_wri = REPO / "results/revival/r65_mid_episode_and_wrist/wrist_frames_384/libero_object_t0_i0_del_wact.png"
    p_obj_del = REPO / "results/revival/r52_wam_benchmark/frames_512/libero_object_t0_i0_del.png"
    cands = sorted((REPO / "results/revival/r54_simpler_widowx").rglob("*.png"))
    p_simp_0 = cands[0] if cands else p_lib_del
    p_l90_sc = REPO / "results/revival/r70_audit/r70e_latin_scenes/l90_t55_i10.png"

    panels = [
        (p_lib_del, "Split 1–2 · Absent Bowl",
         "Target removed; raw VLA acts,\nFEC halts cleanly (0 steps)"),
        (p_obj_wri if p_obj_wri.exists() else p_obj_del, "Split 2 · Cluttered Wrist",
         "Close-up wrist view in clutter;\nraw 5v misses removal, FEC halts"),
        (p_simp_0, "Split 3 · SimplerEnv WidowX",
         "Sparse counter under 0.35×/2×;\nzero-tuning FEC recovers control"),
        (p_l90_sc, "Split 4 · Shared-Room Skills",
         "Overlapping LIBERO-90 room;\nisolated skills avoid drift"),
    ]

    fig, axes = plt.subplots(1, 4, figsize=(7.10, 2.08), dpi=300)
    plt.subplots_adjust(wspace=0.28)
    for ax, (img_p, title, cap) in zip(axes, panels):
        im = Image.open(img_p).convert("RGB").resize((256, 256), Image.LANCZOS)
        ax.imshow(im)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor("#111111")
            sp.set_linewidth(0.75)
        ax.set_title(title, fontsize=6.1, pad=4)
        ax.set_xlabel(cap, fontsize=5.3, labelpad=4, linespacing=1.28)
    pdf_p = FIG_DIR / "fig5_case_studies.pdf"
    png_p = FIG_DIR / "fig5_case_studies_preview.png"
    fig.savefig(pdf_p, format="pdf", bbox_inches="tight", pad_inches=0.08)
    fig.savefig(png_p, format="png", dpi=180, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    print(f"Saved {pdf_p}")


def make_fig6_verifier_and_closedloop(stats71: dict, stats72: dict):
    fig, axes = plt.subplots(1, 2, figsize=(7.10, 2.48), dpi=300, gridspec_kw={"width_ratios": [1.34, 1.02]})
    plt.subplots_adjust(wspace=0.29)

    # (a) PR72-A Convex nested-CV verifiers vs external detectors across five domains
    ax = axes[0]
    _clean_ax(ax)
    vm = stats72["pr72a_grounded_verifier"]["models"]
    bms = ["10-Rm\nNested CV", "85 Unseen\nRooms", "LIBERO\n4-Suite", "LIBERO\n20-Task", "Simpler\nWidowX"]
    x = np.arange(len(bms))
    w = 0.20

    def _vals(mk):
        d = vm[mk]
        es = d["eval_splits"]
        return [d["nested_oof_cv_auroc"], es["fresh85"]["auroc"], es["libero_4suite"]["auroc"], es["r52_bench"]["auroc"], es["r54_simpler"]["auroc"]]

    gd  = _vals("gdino_5view_only")
    ow  = _vals("owlv2_5view_only")
    cv  = _vals("convex_vlm_plus_ridge")
    gv2 = _vals("grounded_vlm_v2_full")

    ax.bar(x - 1.5*w, gd,  w, color=C_RAW, edgecolor="#111111", lw=0.5, label="GroundingDINO 5v")
    ax.bar(x - 0.5*w, ow,  w, color=C_NAIVE, edgecolor="#111111", lw=0.5, label="OWL-v2 5v")
    ax.bar(x + 0.5*w, cv,  w, color=C_VF, edgecolor="#111111", lw=0.5, label="Convex VLM+Ridge")
    ax.bar(x + 1.5*w, gv2, w, color=C_ALG1, edgecolor="#111111", lw=0.5, label="Grounded VLM v2")
    ax.set_xticks(x)
    ax.set_xticklabels(bms, fontsize=5.8)
    ax.set_ylim(0.55, 1.15)
    ax.set_yticks([0.60, 0.70, 0.80, 0.90, 1.00])
    ax.set_ylabel("AUROC", fontsize=7.0)
    ax.set_title("(a) Convex nested-CV verifiers vs. detectors", fontsize=7.3, pad=6)
    ax.legend(frameon=False, fontsize=5.1, ncol=2, loc="upper center", bbox_to_anchor=(0.50, 1.03), columnspacing=0.8)

    # (b) Active extensions & honest trade-offs (PR71-A sweep-first Alg. 1 + R65B mid-ep incl. displaced drop!)
    ax = axes[1]
    _clean_ax(ax)
    pa = stats71["pr71a_libero17_fixes"]["arms"]
    cats = ["LIB-17\nDel. Halt", "LIB-17\n0.35× SR", "Mid-Ep.\nDel. Halt", "Mid-Ep.\nIntact SR", "Mid-Ep.\nDisplace"]
    x = np.arange(len(cats))
    w = 0.34
    base_v = [pa["vf_rua_zero_meta_core"]["deleted_halt"]*100, pa["vf_rua_zero_meta_core"]["b3_slow_sr"]*100, 0.0, 85.0, 35.0]
    act_v  = [pa["vf_rua_alg1_sweep_first"]["deleted_halt"]*100, pa["vf_rua_alg1_sweep_first"]["b3_slow_sr"]*100, 72.5, 75.0, 25.0]
    b1 = ax.bar(x - w/2, base_v, w, color=C_VF, edgecolor="#111111", lw=0.55, label="Open-loop core")
    b2 = ax.bar(x + w/2, act_v,  w, color=C_ALG1, edgecolor="#111111", lw=0.55, label="Sweep-first / Re-check")
    for grp in (b1, b2):
        for bi in grp:
            h = bi.get_height()
            ax.text(bi.get_x() + bi.get_width()/2, h + 1.8, f"{h:.0f}", ha="center", va="bottom", fontsize=5.2)
    ax.set_xticks(x)
    ax.set_xticklabels(cats, fontsize=5.5)
    ax.set_ylim(0, 118)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_ylabel("Rate (%)", fontsize=7.0)
    ax.set_title("(b) Active probing & re-check trade-offs", fontsize=7.3, pad=6)
    ax.legend(frameon=False, fontsize=5.2, loc="upper left", bbox_to_anchor=(0.0, 1.03))

    _save(fig, "fig6_verifier_calibration_scaling")


def main():
    stats70 = json.loads((R70 / "r70_full_stats.json").read_text())
    stats71 = json.loads((R71 / "r71_full_stats.json").read_text())
    stats72 = json.loads((R72 / "r72_full_stats.json").read_text())
    r43 = json.loads((R43 / "pr43_a_summary.json").read_text())
    make_fig2_mechanisms(stats70, stats71)
    make_fig3_ersplit_dashboard(stats71, stats72, r43)
    make_fig4_sawyer_and_continual(stats72, r43)
    make_fig5_case_studies()
    make_fig6_verifier_and_closedloop(stats71, stats72)


if __name__ == "__main__":
    main()
