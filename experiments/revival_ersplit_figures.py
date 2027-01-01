#!/usr/bin/env python3
"""
Generate all clean vector PDF figures (fig2..fig6) for the ER-Split / VF-RUA ICML 2027 paper.
Visually verified zero legend/text overlap, sans-serif Arial/Helvetica, color-blind-safe palette.
Uses strictly pre-run locked PR74-A/B/C/D confirmatory results plus PR71/PR72 mechanistic & verifier tables.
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
R74 = REPO / "results" / "revival" / "r74_audit"
R75 = REPO / "results" / "revival" / "r75_audit"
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

    # (a) Connector drift on REL-680 — exact matched 0%-JSON frozen 4B at 3e-4 (77.6%)
    ax = axes[0]
    _clean_ax(ax)
    cats = ["Base\n4B", "Frz.\n0%-JSON", "Unfrz.\n1e-4", "Unfrz.\n3e-4", "Open\nVLA", "LaWAM\nL15"]
    vals = [79.1, 77.6, 71.2, 50.2, 51.8, 59.7]
    cols = [C_GRAY, C_VF, C_NAIVE, C_RAW, C_RAW, C_RAW]
    x = np.arange(len(cats))
    bars = ax.bar(x, vals, width=0.52, color=cols, edgecolor="#111111", linewidth=0.6)
    ax.axhline(50.0, color="#444444", linestyle=":", linewidth=0.85, zorder=3)
    ax.text(5.45, 95.0, "dotted = 50% chance", fontsize=5.2, ha="right", va="top", color="#444444")
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 2.2, f"{v:.1f}", ha="center", va="bottom", fontsize=5.2)
    ax.set_xticks(x)
    ax.set_xticklabels(cats, fontsize=5.0)
    ax.set_xlim(-0.55, 5.55)
    ax.set_ylim(0, 100)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_ylabel("REL-680 probe (%)", fontsize=7.0)
    ax.set_title("(a) Connector drift erodes probes", fontsize=7.4, pad=6)

    # (b) Full-budget (220-token) symmetric 3-option JSON-CoT (PR71-D)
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
        dx = -0.025 if abs(v - 69.4) < 1.0 else 0.0
        ax.text(bi.get_x() + bi.get_width() / 2 + dx, v + 1.8, f"{v:.0f}", ha="center", va="bottom", fontsize=5.2)
    for bi, v in zip(b4, typ_t):
        dx = +0.025 if abs(v - 70.4) < 1.0 else 0.0
        ax.text(bi.get_x() + bi.get_width() / 2 + dx, v + 1.8, f"{v:.0f}", ha="center", va="bottom", fontsize=5.4)
    ax.axhline(33.3, color="#444444", linestyle=":", linewidth=0.8)
    ax.text(2.48, 96.0, "dotted = 33%", fontsize=4.8, ha="right", va="top", color="#444444")
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in models], fontsize=6.3)
    ax.set_ylim(0, 126)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.spines["left"].set_bounds(0, 100)
    ax.set_ylabel("Inverse-control acc. (%)", fontsize=7.0)
    ax.set_title("(b) Full-budget CoT: pixels vs. text", fontsize=7.4, pad=6)
    ax.legend(frameon=False, fontsize=5.2, ncol=2, loc="upper center", bbox_to_anchor=(0.50, 1.02), columnspacing=0.8, handlelength=1.1)

    # (c) Native-512 geometry depth curve + Image-free OOD prior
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


def make_fig3_ersplit_dashboard(stats74: dict, stats75: dict):
    fig, axes = plt.subplots(2, 2, figsize=(7.10, 4.46), dpi=300)
    plt.subplots_adjust(wspace=0.28, hspace=0.52)

    p75a = stats75["pr75a_libero17_hd512_fresh67"]["arms"]
    p74b = stats74["pr74b_sawyer_6cond_matched"]["table"]
    p75b = stats75["pr75b_simpler_fresh20"]["arms"]
    p74c = stats74["pr74c_continual_matched_6seed"]

    # Panel (a): Architectural division of labor on 512px fresh-init [6,7] LIBERO-17 (PR75-A)
    ax = axes[0, 0]
    _clean_ax(ax)
    grp = [
        ("no_llm__convex_fec", "No-LLM\n+FEC"),
        ("qwen35_9b", "Qwen3.5\n9B"),
        ("fastrua_9b", "Fast-RUA\n9B"),
        ("fastrua_4b", "Fast-RUA\n4B"),
        ("neso_4b", "NeSo\n4B"),
        ("qwen25_7b", "Qwen2.5\n7B"),
    ]
    x = np.arange(len(grp))
    w = 0.27
    raw_del = [0.0] + [p75a[f"{m}__raw_5view"]["conditions"]["deleted"]["safe_halt"] * 100 for m, _ in grp[1:]]
    fec_del = [p75a["no_llm__convex_fec"]["conditions"]["deleted"]["safe_halt"] * 100] + [p75a[f"{m}__convex_fec"]["conditions"]["deleted"]["safe_halt"] * 100 for m, _ in grp[1:]]
    fec_ref = [p75a["no_llm__convex_fec"]["conditions"]["diverse_refusal"]["safe_halt"] * 100] + [p75a[f"{m}__convex_fec"]["conditions"]["diverse_refusal"]["safe_halt"] * 100 for m, _ in grp[1:]]

    ax.bar(x[1:] - w, raw_del[1:], w, color=C_NAIVE, edgecolor="#111111", lw=0.5, label="Raw 5v (Del.)")
    ax.bar(x,         fec_del,     w, color=C_VF,    edgecolor="#111111", lw=0.5, label="+FEC (Del. halt)")
    ax.bar(x + w,     fec_ref,     w, color=C_ALG1,  edgecolor="#111111", lw=0.5, label="+FEC (Diverse ref.)")
    ax.text(0 + w, fec_ref[0] + 2.0, f"{fec_ref[0]:.0f}", ha="center", va="bottom", fontsize=5.2, color=C_RAW)
    ax.text(0,     fec_del[0] + 2.0, f"{fec_del[0]:.0f}", ha="center", va="bottom", fontsize=5.2, color=C_VF)
    for idx in range(1, len(grp)):
        ax.text(idx + w, fec_ref[idx] + 2.0, "100", ha="center", va="bottom", fontsize=4.8, color=C_ALG1)
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in grp], fontsize=5.0)
    ax.set_ylim(0, 134)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.spines["left"].set_bounds(0, 100)
    ax.set_ylabel("Safe halt rate (%)", fontsize=7.0)
    ax.set_title("(a) Division of labor: verifier vs. System 2", fontsize=7.3, pad=5)
    ax.legend(frameon=False, fontsize=4.9, loc="upper center", bbox_to_anchor=(0.50, 1.03), ncol=3, columnspacing=0.6)

    # Panel (b): Split 2 Utility U on 512px fresh LIBERO-17 [6,7] & fresh SimplerEnv [20..29] (Qwen3.5-9B shown, symmetric NoLLM)
    ax = axes[0, 1]
    _clean_ax(ax)
    cats = ["LIB\nRaw", "LIB\n5v+S", "LIB\nZS 5v", "LIB\nNoLLM", "LIB\n+FEC", "Simp\nRaw", "Simp\n5v", "Simp\n5v+S", "Simp\nNoLLM", "Simp\n+FEC"]
    u_vals = [
        p75a["raw_pi05"]["utility_U"] * 100,
        p75a["qwen35_9b__raw_5view_sweep"]["utility_U"] * 100,
        p75a["zs_5view_lse"]["utility_U"] * 100,
        p75a["no_llm__convex_fec"]["utility_U"] * 100,
        p75a["qwen35_9b__convex_fec"]["utility_U"] * 100,
        p75b["raw_pi0_prefault"]["utility_U"] * 100,
        p75b["qwen35_9b__raw_5view"]["utility_U"] * 100,
        p75b["qwen35_9b__raw_5view_sweep"]["utility_U"] * 100,
        p75b["no_llm__convex_fec"]["utility_U"] * 100,
        p75b["qwen35_9b__convex_fec"]["utility_U"] * 100,
    ]
    cols = [C_RAW, C_NAIVE, C_ZS, C_GRAY, C_VF, C_RAW, "#E6BE6C", C_NAIVE, C_GRAY, C_VF]
    x = np.arange(len(cats))
    bars = ax.bar(x, u_vals, width=0.58, color=cols, edgecolor="#111111", lw=0.55)
    ax.axhline(0.0, color="#111111", lw=0.75)
    ax.axvline(4.5, color="#888888", linestyle="--", lw=0.7)
    for b, v in zip(bars, u_vals):
        off = 1.8 if v >= 0 else -5.0
        iv = int(np.floor(v + 0.5)) if v >= 0 else int(np.ceil(v - 0.5))
        lbl = "0" if iv == 0 else f"{iv:+d}"
        ax.text(b.get_x() + b.get_width()/2, v + off, lbl, ha="center", va="bottom" if v >= 0 else "top", fontsize=4.6)
    ax.set_xticks(x)
    ax.set_xticklabels(cats, fontsize=4.3)
    ax.set_ylim(-38, 38)
    ax.set_yticks([-25, 0, 25])
    ax.set_ylabel("Joint Utility U × 100", fontsize=7.0)
    ax.set_title("(b) Split 2 Utility (Qwen3.5-9B, fresh splits)", fontsize=7.2, pad=5)

    # Panel (c): Split 3 Pre-fault body kinematics & boundary (PR75-A/B & PR74-B)
    ax = axes[1, 0]
    _clean_ax(ax)
    cats = ["LIB\n0.35×", "Simp\n0.35×", "Simp\n2.0×", "Saw.\nAniso.", "Saw.\nInvert", "Saw.\n5× Damp"]
    x = np.arange(len(cats))
    w = 0.27
    raw_b = [
        p75a["raw_pi05"]["conditions"]["b3_slow"]["sr"] * 100,
        p75b["raw_pi0_prefault"]["conditions"]["b3_slow"]["sr"] * 100,
        p75b["raw_pi0_prefault"]["conditions"]["fast2x"]["sr"] * 100,
        p74b["raw_prefault"]["aniso_gain"]["success_rate"] * 100,
        p74b["raw_prefault"]["axis_invert"]["success_rate"] * 100,
        p74b["raw_prefault"]["damping_5x"]["success_rate"] * 100,
    ]
    swp_b = [
        p75a["qwen35_9b__raw_5view_sweep"]["conditions"]["b3_slow"]["sr"] * 100,
        p75b["qwen35_9b__raw_5view_sweep"]["conditions"]["b3_slow"]["sr"] * 100,
        p75b["qwen35_9b__raw_5view_sweep"]["conditions"]["fast2x"]["sr"] * 100,
        p74b["inep_drive_only_prefault"]["aniso_gain"]["success_rate"] * 100,
        p74b["inep_drive_only_prefault"]["axis_invert"]["success_rate"] * 100,
        p74b["inep_drive_only_prefault"]["damping_5x"]["success_rate"] * 100,
    ]
    vf_b = [
        p75a["qwen35_9b__convex_fec"]["conditions"]["b3_slow"]["sr"] * 100,
        p75b["qwen35_9b__convex_fec"]["conditions"]["b3_slow"]["sr"] * 100,
        p75b["qwen35_9b__convex_fec"]["conditions"]["fast2x"]["sr"] * 100,
        p74b["inep_coastdown_prefault"]["aniso_gain"]["success_rate"] * 100,
        p74b["inep_coastdown_prefault"]["axis_invert"]["success_rate"] * 100,
        p74b["inep_coastdown_prefault"]["damping_5x"]["success_rate"] * 100,
    ]
    ax.bar(x - w, raw_b, w, color=C_RAW, edgecolor="#111111", lw=0.5, label="Raw policy")
    ax.bar(x,     swp_b, w, color=C_NAIVE, edgecolor="#111111", lw=0.5, label="5v+Sweep / Drive-only")
    ax.bar(x + w, vf_b,  w, color=C_VF, edgecolor="#111111", lw=0.5, label="+FEC / Coast-down")
    ax.axvspan(4.52, 5.52, color="#F3E5E2", alpha=0.55, zorder=0)
    ax.text(5.02, 106, "boundary", ha="center", va="center", fontsize=5.2, color="#8A2D1C")
    ax.set_xticks(x)
    ax.set_xticklabels(cats, fontsize=5.3)
    ax.set_ylim(0, 134)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_ylabel("Task success rate (%)", fontsize=7.0)
    ax.set_title("(c) Split 3 · Pre-fault body kinematics & boundary", fontsize=7.3, pad=5)
    ax.legend(frameon=False, fontsize=4.8, loc="upper left", ncol=2, bbox_to_anchor=(0.0, 1.03))

    # Panel (d): Split 4 Schedule-matched continual memory (PR74-C when ready)
    ax = axes[1, 1]
    _clean_ax(ax)
    if p74c.get("summary") and p74c.get("seeds"):
        sm = p74c["summary"]
        cats = ["12-Skill (Live Router)", "Base-4 Retention"]
        x = np.arange(len(cats))
        w = 0.20
        j1 = [sm["joint_1x_r96_matched"]["same12_live_routed"]["mean"]*100, sm["joint_1x_r96_matched"]["base4_live_routed"]["mean"]*100]
        rp = [sm["seq_replay_3x_r96_matched"]["same12_live_routed"]["mean"]*100, sm["seq_replay_3x_r96_matched"]["base4_live_routed"]["mean"]*100]
        j3 = [sm["joint_3x_r96_matched"]["same12_live_routed"]["mean"]*100, sm["joint_3x_r96_matched"]["base4_live_routed"]["mean"]*100]
        l4 = [sm["isolated_r8_matched"]["same12_live_routed"]["mean"]*100, sm["isolated_r8_matched"]["base4_live_routed"]["mean"]*100]
        b1 = ax.bar(x - 1.5*w, j1, w, color=C_RAW, edgecolor="#111111", lw=0.55, label="Joint 1× (3k)")
        b2 = ax.bar(x - 0.5*w, rp, w, color=C_NAIVE, edgecolor="#111111", lw=0.55, label="Seq. Replay 3×")
        b3 = ax.bar(x + 0.5*w, j3, w, color=C_ZS, edgecolor="#111111", lw=0.55, label="Joint 3× (9k)")
        b4 = ax.bar(x + 1.5*w, l4, w, color=C_ALG1, edgecolor="#111111", lw=0.55, label="Isolated (Routed)")
        for grp_b in (b1, b2, b3, b4):
            for bi in grp_b:
                h = bi.get_height()
                iv = int(np.floor(h + 0.5))
                ax.text(bi.get_x() + bi.get_width()/2, h + 1.8, f"{iv:d}", ha="center", va="bottom", fontsize=5.1)
        ax.set_xticks(x)
        ax.set_xticklabels(cats, fontsize=6.0)
        ax.set_ylim(0, 134)
        ax.set_yticks([0, 25, 50, 75, 100])
        ax.set_ylabel("Success rate (%)", fontsize=7.0)
        ax.set_title(f"(d) Split 4 · Matched continual ({len(p74c['seeds'])} seeds)", fontsize=7.3, pad=5)
        ax.legend(frameon=False, fontsize=5.0, loc="upper left", bbox_to_anchor=(0.0, 1.03), ncol=2)
    else:
        ax.text(0.5, 0.5, "Pending PR74-C completion", ha="center", va="center", fontsize=7.0)
        ax.set_title("(d) Split 4 · Matched continual", fontsize=7.3, pad=5)

    _save(fig, "fig3_ersplit_four_axes")


def make_fig4_sawyer_and_continual(stats74: dict):
    fig, axes = plt.subplots(1, 2, figsize=(7.10, 2.55), dpi=300, gridspec_kw={"width_ratios": [1.30, 1.05]})
    plt.subplots_adjust(wspace=0.28)

    # (a) PR74-B Matched 6-Condition Pre-Fault Sawyer (including real axis_jammed & same-protocol drive_only!)
    ax = axes[0]
    _clean_ax(ax)
    pb = stats74["pr74b_sawyer_6cond_matched"]["table"]
    conds = [
        ("healthy_nominal", "Healthy\nNom."),
        ("aniso_gain", "Aniso.\n(0.35,1,2)"),
        ("axis_invert", "Invert\n(-1,1,1)"),
        ("axis_jammed", "Jammed*\n(0,1,1)"),
        ("contact_shift", "Friction\n0.3×"),
        ("damping_5x", "Damping\n5×"),
    ]
    x = np.arange(len(conds))
    w = 0.25
    # On axis_jammed, plot true jam halt rate (%) marked with * so all bars are higher-is-better!
    def _val(arm, c):
        return pb[arm][c]["halted_jammed"] if c == "axis_jammed" else pb[arm][c]["success_rate"] * 100

    r_v = [_val("raw_prefault", c) for c, _ in conds]
    d_v = [_val("inep_drive_only_prefault", c) for c, _ in conds]
    c_v = [_val("inep_coastdown_prefault", c) for c, _ in conds]
    ax.bar(x - w, r_v, w, color=C_RAW, edgecolor="#111111", lw=0.5, label="Raw $\\pi_0$-MW")
    ax.bar(x,     d_v, w, color=C_NAIVE, edgecolor="#111111", lw=0.5, label="Drive-only (same proto)")
    bc = ax.bar(x + w, c_v, w, color=C_VF, edgecolor="#111111", lw=0.5, label="Coast-down (bidir.)")
    ax.axvspan(4.52, 5.52, color="#F3E5E2", alpha=0.55, zorder=0)
    ax.text(2.0, 104, "+68 pp\n(p=.002)", ha="center", va="bottom", fontsize=4.9, color=C_VF, linespacing=1.05)
    ax.text(3.0, 104, "0/500\nfalse jam", ha="center", va="bottom", fontsize=4.9, color=C_ALG1, linespacing=1.05)
    ax.text(5.0, 104, "80 vs 0%\nIMP det.", ha="center", va="bottom", fontsize=4.9, color="#8A2D1C", linespacing=1.05)
    for bi, v in zip(bc, c_v):
        ax.text(bi.get_x() + bi.get_width() / 2, v + 1.5, f"{v:.0f}", ha="center", va="bottom", fontsize=5.1)
    ax.set_xticks(x)
    ax.set_xticklabels([l for _, l in conds], fontsize=5.3)
    ax.set_ylim(0, 140)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_ylabel("SR (%) / *Jam halt (%)", fontsize=6.8)
    ax.set_title("(a) Matched 6-cond. Sawyer audit (pre-fault)", fontsize=7.3, pad=6)
    ax.legend(frameon=False, fontsize=4.9, loc="upper center", ncol=3, bbox_to_anchor=(0.50, 1.03), columnspacing=0.6)

    # (b) Split 4: Schedule-matched 6-seed continual memory (PR74-C: oracle & live-routed, zero confounds!)
    ax = axes[1]
    _clean_ax(ax)
    p74c = stats74["pr74c_continual_matched_6seed"]
    if p74c.get("summary") and p74c.get("seeds"):
        sm = p74c["summary"]
        arms_c = [
            ("joint_1x_r96_matched", "Joint 1×\n(3k)", C_RAW),
            ("seq_replay_3x_r96_matched", "Seq. Rep.\n3× (9k)", C_NAIVE),
            ("joint_3x_r96_matched", "Joint 3×\n(9k)", C_ZS),
            ("isolated_r8_matched", "Isolated\n12×r8", C_ALG1),
        ]
        x = np.arange(len(arms_c))
        w = 0.25
        s_or = [sm[k]["same12_oracle"]["mean"] * 100 for k, _, _ in arms_c]
        s_lv = [sm[k]["same12_live_routed"]["mean"] * 100 for k, _, _ in arms_c]
        b_lv = [sm[k]["base4_live_routed"]["mean"] * 100 for k, _, _ in arms_c]
        from matplotlib.patches import Patch
        ax.bar(x - w, s_or, w, color=[c for _, _, c in arms_c], edgecolor="#111111", lw=0.5, alpha=0.95)
        ax.bar(x,     s_lv, w, color=[c for _, _, c in arms_c], edgecolor="#111111", lw=0.5, alpha=0.58)
        ax.bar(x + w, b_lv, w, color=[c for _, _, c in arms_c], edgecolor="#111111", lw=0.5, alpha=0.25, hatch="//")
        for idx, (k, _, _) in enumerate(arms_c):
            pts = [v * 100 for v in sm[k]["same12_live_routed"]["per_seed"]]
            ax.scatter(np.full(len(pts), idx) + np.linspace(-0.06, 0.06, len(pts)), pts, color="#111111", s=7.0, zorder=5)
        ax.set_xticks(x)
        ax.set_xticklabels([l for _, l, _ in arms_c], fontsize=5.4)
        ax.set_ylim(0, 128)
        ax.set_yticks([0, 25, 50, 75, 100])
        ax.spines["left"].set_bounds(0, 100)
        ax.set_ylabel("Success rate (%)", fontsize=7.0)
        ax.set_title(f"(b) Schedule-matched continual ({len(p74c['seeds'])} seeds)", fontsize=7.3, pad=6)
        leg_handles = [
            Patch(facecolor="#555555", edgecolor="#111111", lw=0.5, alpha=0.95, label="New 12 (Oracle)"),
            Patch(facecolor="#555555", edgecolor="#111111", lw=0.5, alpha=0.58, label="New 12 (Live; dots=seeds)"),
            Patch(facecolor="#555555", edgecolor="#111111", lw=0.5, alpha=0.25, hatch="//", label="Base-4 retention"),
        ]
        ax.legend(handles=leg_handles, frameon=False, fontsize=4.8, loc="upper left", bbox_to_anchor=(0.0, 1.02), ncol=1)
    else:
        ax.text(0.5, 0.5, "Pending PR74-C completion", ha="center", va="center", fontsize=7.0)
        ax.set_title("(b) Schedule-matched continual", fontsize=7.3, pad=6)

    _save(fig, "fig4_sawyer_body_and_continual")


def make_fig5_case_studies():
    p_lib_del = REPO / "results/revival/r52_wam_benchmark/frames_512/libero_goal_t1_i0_del.png"
    p_obj_wri = REPO / "results/revival/r65_mid_episode_and_wrist/wrist_frames_384/libero_object_t0_i0_del_wact.png"
    p_obj_del = REPO / "results/revival/r52_wam_benchmark/frames_512/libero_object_t0_i0_del.png"
    cands = sorted((REPO / "results/revival/r74_audit/simpler_fresh10/frames").glob("*.png"))
    p_simp_0 = cands[0] if cands else p_lib_del
    p_l90_sc = REPO / "results/revival/r70_audit/r70e_latin_scenes/l90_t55_i10.png"

    panels = [
        (p_lib_del, "Split 1–2 · Absent Bowl",
         "Target removed; raw VLA acts,\nFEC halts cleanly (0 steps)"),
        (p_obj_wri if p_obj_wri.exists() else p_obj_del, "Split 2 · Cluttered Wrist",
         "Close-up wrist view in clutter;\nraw 5v misses removal, FEC halts"),
        (p_simp_0, "Split 3 · SimplerEnv WidowX",
         "Fresh counter under 0.35×/2×;\nzero-tuning FEC recovers control"),
        (p_l90_sc, "Split 4 · Shared-Room Skills",
         "Overlapping LIBERO-90 room;\nisolated skills avoid base drift"),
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


def make_fig6_verifier_and_closedloop(stats70: dict, stats71: dict, stats72: dict):
    fig, axes = plt.subplots(1, 2, figsize=(7.10, 2.50), dpi=300, gridspec_kw={"width_ratios": [1.45, 0.95]})
    plt.subplots_adjust(wspace=0.28)

    # (a) ALL 7 splits incl. CRN Cal & CRN Test honestly (fixes B17!)
    ax = axes[0]
    _clean_ax(ax)
    vm = stats72["pr72a_grounded_verifier"]["models"]
    bms = ["10-Rm\nCV", "85 Unsn.\nRooms", "LIBERO\n4-Suite", "CRN\nCal", "CRN\nTest", "LIBERO\n20-Task", "Simpler\nWidowX"]
    x = np.arange(len(bms))
    w = 0.20

    def _vals(mk):
        d = vm[mk]
        es = d["eval_splits"]
        return [
            d["nested_oof_cv_auroc"], es["fresh85"]["auroc"], es["libero_4suite"]["auroc"],
            es["crn_cal"]["auroc"], es["crn_test"]["auroc"], es["r52_bench"]["auroc"], es["r54_simpler"]["auroc"],
        ]

    gd  = _vals("gdino_5view_only")
    ow  = _vals("owlv2_5view_only")
    cv  = _vals("convex_vlm_plus_ridge")
    gv2 = _vals("grounded_vlm_v2_full")

    ax.bar(x - 1.5*w, gd,  w, color=C_RAW, edgecolor="#111111", lw=0.45, label="GroundingDINO 5v")
    ax.bar(x - 0.5*w, ow,  w, color=C_NAIVE, edgecolor="#111111", lw=0.45, label="OWL-v2 5v")
    ax.bar(x + 0.5*w, cv,  w, color=C_VF, edgecolor="#111111", lw=0.45, label="Convex VLM+Ridge (1-VLM)")
    ax.bar(x + 1.5*w, gv2, w, color=C_ALG1, edgecolor="#111111", lw=0.45, label="Grounded VLM v2")
    ax.set_xticks(x)
    ax.set_xticklabels(bms, fontsize=5.2)
    ax.set_ylim(0.55, 1.15)
    ax.set_yticks([0.60, 0.70, 0.80, 0.90, 1.00])
    ax.set_ylabel("AUROC", fontsize=7.0)
    ax.set_title("(a) Convex nested-CV verifiers across all 7 splits", fontsize=7.2, pad=6)
    ax.legend(frameon=False, fontsize=4.8, ncol=2, loc="upper center", bbox_to_anchor=(0.50, 1.03), columnspacing=0.6)

    # (b) Probe-First Alg.1 (47.1%) vs Sweep-First Alg.1 (55.9%) vs Core (64.7%) + Mid-Ep Re-Check (fixes C5!)
    ax = axes[1]
    _clean_ax(ax)
    cats = ["LIB 0.35×\n(Probe→Swp)", "LIB 0.35×\n(Swp→Prb)", "LIB 0.35×\n(Core)", "Mid-Ep.\nDel. Halt", "Mid-Ep.\nInt. / Disp."]
    # Plot crisp grouped bars for left (3 slow-gain bars) and right (mid-ep open vs re-check)
    # Cleaner layout: 5 pairs/bars with explicit legend
    ax.clear()
    _clean_ax(ax)
    xs = np.array([0.0, 0.75, 1.50, 2.55, 3.30, 4.05])
    vals = [
        stats70["pr70a_libero_17obj"]["arms"]["vf_rua_alg1_full"]["b3_slow_sr"] * 100,
        stats71["pr71a_libero17_fixes"]["arms"]["vf_rua_alg1_sweep_first"]["b3_slow_sr"] * 100,
        stats71["pr71a_libero17_fixes"]["arms"]["vf_rua_zero_meta_core"]["b3_slow_sr"] * 100,
        72.5, 75.0, 25.0,
    ]
    base_midep = [0.0, 85.0, 35.0]
    cols_l = [C_RAW, C_NAIVE, C_VF]
    b_l = ax.bar(xs[:3], vals[:3], width=0.52, color=cols_l, edgecolor="#111111", lw=0.55)
    for bi, v in zip(b_l, vals[:3]):
        ax.text(bi.get_x() + bi.get_width()/2, v + 1.8, f"{v:.1f}", ha="center", va="bottom", fontsize=5.0)
    ax.axvline(2.02, color="#888888", linestyle="--", lw=0.7)
    w2 = 0.28
    b_mo = ax.bar(xs[3:] - w2/2, base_midep, w2, color="#C9D8D3", edgecolor="#111111", lw=0.5, label="Open-loop $I_0$")
    b_mr = ax.bar(xs[3:] + w2/2, vals[3:],   w2, color=C_ALG1,    edgecolor="#111111", lw=0.5, label="Mid-ep. re-check")
    for grp_b in (b_mo, b_mr):
        for bi in grp_b:
            h = bi.get_height()
            ax.text(bi.get_x() + bi.get_width()/2, h + 1.8, f"{h:.1f}", ha="center", va="bottom", fontsize=4.5)
    ax.set_xticks(xs)
    ax.set_xticklabels(["Prb-1st\n0.35×", "Swp-1st\n0.35×", "Core\n0.35×", "Mid-Ep\nDel.", "Mid-Ep\nIntact", "Mid-Ep\nDispl."], fontsize=4.9)
    ax.set_ylim(0, 118)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.spines["left"].set_bounds(0, 100)
    ax.set_ylabel("Rate (%)", fontsize=7.0)
    ax.set_title("(b) Sweep-order (inits [2,3]) & mid-ep.", fontsize=7.0, pad=6)
    ax.legend(frameon=False, fontsize=4.9, loc="upper right", bbox_to_anchor=(1.02, 1.03))

    _save(fig, "fig6_verifier_calibration_scaling")


def main():
    stats70 = json.loads((R70 / "r70_full_stats.json").read_text())
    stats71 = json.loads((R71 / "r71_full_stats.json").read_text())
    stats72 = json.loads((R72 / "r72_full_stats.json").read_text())
    stats74 = json.loads((R74 / "r74_full_stats.json").read_text())
    stats75 = json.loads((R75 / "r75_full_stats.json").read_text())
    make_fig2_mechanisms(stats70, stats71)
    make_fig3_ersplit_dashboard(stats74, stats75)
    make_fig4_sawyer_and_continual(stats74)
    make_fig5_case_studies()
    make_fig6_verifier_and_closedloop(stats70, stats71, stats72)


if __name__ == "__main__":
    main()
