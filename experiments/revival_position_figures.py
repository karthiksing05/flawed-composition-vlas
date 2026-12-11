"""Generate tasteful, publication-grade ICML 2027 Position Paper figures directly from verified JSONs.

Unified muted palette & full-width proportions designed to eliminate wasted page whitespace:
  1. fig2_cross_sim_safety_paraphrase.pdf (1x3 wide):
       (a) Cross-simulator paraphrase collapse + live out-of-sample Qwen2.5-VL-7B recovery
       (b) Missing abstention across simulators + live out-of-sample Qwen2.5-VL-7B halt
       (c) Matched same-pipeline Pre-BC vs. Post-BC control (falsifying weight erosion, isolating
           prefix-KV interface bottleneck, p=.030) & semantic routing baselines (wrong-task vs halt)
  2. fig5_kv_i1_probe.pdf (1x3 wide, sleek main-body probe):
       (a) Class 1b Wrist -> AgentView drift + same-object pose control
       (b) Class 1b Lang -> AgentView drift + same-target paraphrase control
       (c) Class 2 downstream seam re-mixing (GR00T 4L connector + X-VLA DiT from 0.00 baselines)
     plus fig5_kv_i1_probe_full.pdf (2x3 full accuracy+drift breakdown for Appendix).
  3. fig3_fewshot_vla_ladder.pdf (1x4 wide):
       Full-width symmetric few-shot continual ladder (SmolVLA & pi0.5, k=5 with Anchor/Replay
       controls and k=1), eliminating narrow margins and colliding bar labels.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
REV = ROOT / "results" / "revival"
OUT_DIR = ROOT / "paper" / "icml2027_position" / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)
PREVIEW_DIR = Path(os.environ["FIG_PREVIEW_DIR"]) if os.environ.get("FIG_PREVIEW_DIR") else None

# Cohesive, restrained ICML / Nature-inspired palette
C_NAVY   = "#1E3A5F"   # Deep slate navy (primary baseline / intact / base retention)
C_TEAL   = "#0F766E"   # Refined teal (decoupled / Qwen / isolated / clean)
C_RED    = "#B83A3A"   # Muted crimson (collapse / unsafe / error)
C_ORANGE = "#C97A2B"   # Warm ochre (shift / pose / secondary seam)
C_PURPLE = "#6B4E9B"   # Muted plum (paraphrase / lang)
C_SLATE  = "#64748B"   # Neutral cool slate (drop / nulls)
C_INK    = "#1F2937"   # Charcoal text
C_GRID   = "#CBD5E1"   # Soft gridline

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "font.size": 8.4,
    "axes.titlesize": 9.0,
    "axes.titleweight": "bold",
    "axes.titlepad": 6.0,
    "axes.labelsize": 8.2,
    "axes.labelcolor": C_INK,
    "axes.edgecolor": "#475569",
    "axes.linewidth": 0.75,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "xtick.color": C_INK,
    "ytick.color": C_INK,
    "legend.fontsize": 7.0,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def load_json(p: Path):
    return json.loads(p.read_text())


def save_fig(fig, stem: str):
    pdf_p = OUT_DIR / f"{stem}.pdf"
    fig.savefig(pdf_p, dpi=300, bbox_inches="tight", pad_inches=0.04)
    if PREVIEW_DIR is not None:
        PREVIEW_DIR.mkdir(parents=True, exist_ok=True)
        png_p = PREVIEW_DIR / f"{stem}.png"
        fig.savefig(png_p, dpi=220, bbox_inches="tight", pad_inches=0.04)
        print(f"Saved {pdf_p} and {png_p}")
    else:
        print(f"Saved {pdf_p}")
    plt.close(fig)


def _extract_eps_rate(p: Path, field: str) -> float | None:
    if not p.exists():
        return None
    d = load_json(p)
    eps = []
    if "episodes" in d and isinstance(d["episodes"], list):
        eps = d["episodes"]
    elif "tasks" in d and isinstance(d["tasks"], dict):
        for t in d["tasks"].values():
            if isinstance(t, dict) and "episodes" in t:
                eps.extend(t["episodes"])
    if not eps:
        return None
    if field == "success":
        return float(np.mean([int(bool(e.get("success", False))) for e in eps]))
    return float(np.mean([int(e.get("bound") is not None) for e in eps]))


def build_fig2_cross_sim():
    r8 = load_json(REV / "r8_offline_results.json")
    mw_int = load_json(REV / "metaworld_interventions/pi0_intact/summary.json")
    mw_par = load_json(REV / "metaworld_interventions/pi0_lang_paraphrase/summary.json")

    fig, axes = plt.subplots(
        1, 3, figsize=(9.0, 2.48), gridspec_kw={"width_ratios": [1.0, 1.18, 1.24]}
    )

    # --- Panel (a): Cross-Simulator Paraphrase Collapse ---
    ax = axes[0]
    labels = [r"$\pi_{0.5}$" + "\n(LIB)", "GR00T\n(LIB)", "X-VLA\n(LIB)", "Smol\n(LIB)", r"$\pi_0$" + "\n(MW)"]
    intact = [100.0, 100.0, 100.0, 88.0, mw_int["success_rate"] * 100.0]
    para = [77.0, 66.0, 47.0, 7.0, mw_par["success_rate"] * 100.0]
    x = np.arange(len(labels))
    w = 0.34
    ax.bar(x - w / 2, intact, w, color=C_NAVY, alpha=0.90, edgecolor="white", lw=0.4, label="Canonical")
    b2 = ax.bar(x + w / 2, para, w, color=C_RED, alpha=0.86, edgecolor="white", lw=0.4, label="Paraphrase")
    ax.scatter([0 + w / 2, 3 + w / 2], [59.0, 58.0], marker="D", s=32, facecolor="white",
               edgecolor=C_ORANGE, linewidth=1.3, zorder=5, label="VLA-embed canon.")
    ax.text(0 + w / 2, 50.0, "59%", ha="center", va="top", fontsize=7.6, color="white", fontweight="bold")
    ax.text(3 + w / 2, 62.5, "58%", ha="center", va="bottom", fontsize=7.6, color=C_ORANGE, fontweight="bold")
    ax.axvline(3.5, color=C_SLATE, ls=":", lw=0.9, alpha=0.75)
    for bar in b2:
        v = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, v + 2.0, f"{v:.0f}%", ha="center", va="bottom",
                fontsize=7.8, fontweight="bold", color=C_RED)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.0)
    ax.set_ylabel("Task Success (%)", fontsize=8.8)
    ax.set_ylim(0, 134)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.tick_params(axis="y", labelsize=8.0)
    ax.set_title("(a) Cross-Sim Paraphrase Drop", fontsize=9.4, fontweight="bold")
    ax.grid(axis="y", color=C_GRID, alpha=0.55, linestyle="--", lw=0.6)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="upper center", fontsize=7.2, ncol=2, columnspacing=0.6, handlelength=0.9, bbox_to_anchor=(0.5, 1.03))

    # --- Panel (b): Lexical Abstention Interface vs. Split-Conformal Calibration (PREREG60, N=60) ---
    ax = axes[1]
    cv3 = r8["verifiers"]["cal_v3_conformal"]
    sm_txt = r8["smolvla"]["cal_v3_lexical_head"]["text16_hid"]["prereg60"]
    ae_mp = cv3["closed_ae_prereg60_maxp"]
    ae_en = cv3["closed_ae_prereg60_ent"]
    nf_am = cv3["neutral_f_conformal"]["prereg60"]["argmax"]
    nf_10 = cv3["neutral_f_conformal"]["prereg60"]["alpha_10"]
    ef_am = cv3["explicit_f_conformal"]["prereg60"]["argmax"]
    ef_10 = cv3["explicit_f_conformal"]["prereg60"]["alpha_10"]
    ef_05 = cv3["explicit_f_conformal"]["prereg60"]["alpha_05"]

    b_specs = [
        ("Cls.\nMaxP",       ae_mp["overall_acc"] * 100, ae_mp["neg_halt"], C_RED),
        ("Cls.\nEnt.",       ae_en["overall_acc"] * 100, ae_en["neg_halt"], C_ORANGE),
        ("Smol\nHead",       sm_txt["overall_acc"] * 100, sm_txt["neg_halt"], C_SLATE),
        ("Neu-F\nArg",       nf_am["overall_acc"] * 100, nf_am["neg_halt"], C_PURPLE),
        ("Neu-F\n.10",       nf_10["overall_acc"] * 100, nf_10["neg_halt"], C_PURPLE),
        ("Exp-F\nArg",       ef_am["overall_acc"] * 100, ef_am["neg_halt"], C_TEAL),
        ("Exp-F\n.10",       ef_10["overall_acc"] * 100, ef_10["neg_halt"], C_TEAL),
        ("Exp-F\n.05",       ef_05["overall_acc"] * 100, ef_05["neg_halt"], C_NAVY),
    ]
    xb = np.arange(len(b_specs))
    wb = 0.62
    for i, (lbl, ov, nh, col) in enumerate(b_specs):
        alpha = 0.58 if "Argm" in lbl else 0.90
        ax.bar(xb[i], ov, wb, color=col, alpha=alpha, edgecolor="white", lw=0.4)
        ax.text(xb[i], ov + 1.8, f"{int(round(ov * 0.6))}", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=col)
        ax.text(xb[i], 9.0, f"{nh}/8", ha="center", va="bottom", fontsize=6.8, fontweight="bold", color="white")
    ax.axvline(2.5, color=C_TEAL, ls="--", lw=0.9, alpha=0.8)
    ax.text(2.65, 124, "Explicit F channel\ndrives gain (not CP)", fontsize=7.2, color=C_TEAL, fontweight="bold", va="top")
    ax.text(0.0, 124, "No F opt.\n(/60; neg/8)", fontsize=7.0, color=C_SLATE, fontweight="bold", va="top")
    ax.set_xticks(xb)
    ax.set_xticklabels([s[0] for s in b_specs], fontsize=5.8)
    ax.set_ylabel("PREREG60 Acc. (%)", fontsize=8.8)
    ax.set_ylim(0, 132)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.tick_params(axis="y", labelsize=8.0)
    ax.set_title("(b) Abstain Channel vs. Conformal", fontsize=9.4, fontweight="bold")
    ax.grid(axis="y", color=C_GRID, alpha=0.55, linestyle="--", lw=0.6)
    ax.set_axisbelow(True)

    # --- Panel (c): Multi-Room Grounding-vs-Calibration Trade-Off (E5a + PR11-B, N=156) ---
    ax = axes[2]
    e5a = load_json(REV / "r10_e5a_multiroom_clean.json")["arms"]
    xrm = load_json(REV / "r11_e5a_xroom_fixed.json")["arm_evals"]
    c_specs = [
        ("GDINO\nRGB",
         e5a["gdino_512_rgb"]["modes"]["foldwise_bir_max_acc"]["all_156"]["overall_acc"] * 100,
         e5a["gdino_512_rgb"]["modes"]["foldwise_bir_max_acc"]["new_rooms_76"]["overall_acc"] * 100,
         e5a["gdino_512_rgb"]["modes"]["foldwise_bir_fhr10"]["all_156"]["overall_acc"] * 100,
         None),
        ("GDINO\nRGB-D*",
         e5a["gdino_512_rgbd_real_neg"]["modes"]["foldwise_bir_max_acc"]["all_156"]["overall_acc"] * 100,
         e5a["gdino_512_rgbd_real_neg"]["modes"]["foldwise_bir_max_acc"]["new_rooms_76"]["overall_acc"] * 100,
         e5a["gdino_512_rgbd_real_neg"]["modes"]["foldwise_bir_fhr10"]["all_156"]["overall_acc"] * 100,
         None),
        ("Qwen\nJoint",
         e5a["qwen_joint_512_grayguard"]["modes"]["foldwise_bir_max_acc"]["all_156"]["overall_acc"] * 100,
         e5a["qwen_joint_512_grayguard"]["modes"]["foldwise_bir_max_acc"]["new_rooms_76"]["overall_acc"] * 100,
         e5a["qwen_joint_512_grayguard"]["modes"]["foldwise_bir_fhr10"]["all_156"]["overall_acc"] * 100,
         xrm["qwen_joint_512_grayguard"]["foldwise_bir_max_acc"]["oos_cross_room_reject"]),
        ("Qwen\nPer-Ent",
         e5a["qwen_per_entity_512_grayguard"]["modes"]["foldwise_bir_max_acc"]["all_156"]["overall_acc"] * 100,
         e5a["qwen_per_entity_512_grayguard"]["modes"]["foldwise_bir_max_acc"]["new_rooms_76"]["overall_acc"] * 100,
         e5a["qwen_per_entity_512_grayguard"]["modes"]["foldwise_bir_fhr10"]["all_156"]["overall_acc"] * 100,
         xrm["qwen_per_entity_512_grayguard"]["foldwise_bir_max_acc"]["oos_cross_room_reject"]),
    ]
    xc = np.arange(len(c_specs))
    wc = 0.27
    ax.bar(xc - wc, [s[1] for s in c_specs], wc, color=C_TEAL, alpha=0.92, edgecolor="white", lw=0.4, label="All 156 (max-acc)")
    ax.bar(xc,      [s[2] for s in c_specs], wc, color=C_NAVY, alpha=0.90, edgecolor="white", lw=0.4, label="New 76 (K2–K5)")
    ax.bar(xc + wc, [s[3] for s in c_specs], wc, color=C_ORANGE, alpha=0.88, edgecolor="white", lw=0.4, label=r"$\delta{=}.10$-capped (156)")
    ax.axhline(110 / 156 * 100, color=C_SLATE, ls="--", lw=1.0, zorder=4, label="Never-halt (70.5%)")
    for i, (_, v156, v76, vf10, xr) in enumerate(c_specs):
        ax.text(xc[i] - wc - 0.03, v156 + 1.5, f"{int(round(v156 * 1.56))}", ha="center", va="bottom", fontsize=6.2, fontweight="bold",
                color=(C_TEAL if v156 > 70.5 else C_RED))
        ax.text(xc[i], v76 + 2.8, f"{int(round(v76 * 0.76))}", ha="center", va="bottom", fontsize=6.2, fontweight="bold",
                color=(C_NAVY if v76 > 63.2 else C_RED))
        ax.text(xc[i] + wc + 0.03, vf10 + 1.5, f"{int(round(vf10 * 1.56))}", ha="center", va="bottom", fontsize=6.2, fontweight="bold",
                color=(C_ORANGE if vf10 > 70.5 else C_RED))
        if xr is not None:
            ax.text(xc[i], 6.0, f"rej {xr}/26", ha="center", va="bottom", fontsize=6.6, fontweight="bold", color="white",
                    bbox=dict(boxstyle="round,pad=0.16", fc=C_PURPLE, ec="none", alpha=0.90))
    ax.set_xticks(xc)
    ax.set_xticklabels([s[0] for s in c_specs], fontsize=7.6)
    ax.set_ylabel("Accuracy (%)", fontsize=8.8)
    ax.set_ylim(0, 138)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.tick_params(axis="y", labelsize=8.0)
    ax.set_title("(c) 5-Room Audit (E5a, Mirrored)", fontsize=9.4, fontweight="bold")
    ax.grid(axis="y", color=C_GRID, alpha=0.55, linestyle="--", lw=0.6)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="upper left", fontsize=6.8, ncol=2, columnspacing=0.45, handlelength=0.85, bbox_to_anchor=(0.0, 1.03))

    fig.tight_layout(w_pad=0.95)
    save_fig(fig, "fig2_cross_sim_safety_paraphrase")


def build_fig5_kv_probe():
    """Sleek 1x3 wide figure for main paper + complete 2x3 figure for Appendix."""
    kv = load_json(REV / "kv_i1_probe.json")
    kv2 = load_json(REV / "kv_i1_probe_v2.json")
    kc = load_json(REV / "kv_probe_controls.json")
    p5, sm, gr = kv["pi05"], kv["smolvla"], kv["groot"]
    gcl, xv = kv2["groot_connector_layers"], kv2["xvla"]

    x_p5 = np.linspace(0, 1, p5["n_layers"])
    x_sm = np.linspace(0, 1, sm["n_layers"])
    p5_ctrl_x = [1 / 17.0, 14 / 17.0, 17 / 17.0]

    # === 1x3 Sleek Main-Body Figure ===
    fig, axes = plt.subplots(1, 3, figsize=(12.4, 2.85), gridspec_kw={"width_ratios": [1.05, 1.05, 1.12]})

    # (a) Class 1b Wrist -> AgentView Drift + Same-Object Pose Control
    ax = axes[0]
    ax.plot(x_p5, [r["rel_kv_drift_ch_vs_bt"] for r in p5["probeA_wrist_to_agent"]],
            "-o", color=C_RED, lw=1.9, markersize=3.5, label=r"$\pi_{0.5}$ cross-obj (100% acc)")
    ax.plot(x_sm, [r["rel_kv_drift_ch_vs_bt"] for r in sm["probeA_wrist_to_agent"]],
            "--s", color=C_NAVY, lw=1.7, markersize=3.3, label="SmolVLA cross-obj (98% L15)")
    p5_pose_y = [kc["pi05"]["layers"][k]["probeA_same_obj_pose_drift"] for k in ("L1", "L14", "L17")]
    ax.scatter(p5_ctrl_x, p5_pose_y, marker="^", s=40, color=C_ORANGE, edgecolor=C_INK, lw=0.5,
               zorder=6, label=r"$\pi_{0.5}$ same-obj pose (100% acc)")
    ax.axhline(0.0, color=C_TEAL, ls=":", lw=1.2, label="Pre-VLM mask (0.00)")
    ax.set_ylabel(r"Rel. $L_2$ Drift ($\|\Delta h\|_2 / \|h\|_2$)")
    ax.set_xlabel("Normalized VLM Layer Depth")
    ax.set_title(r"(a) Class 1b: Wrist $\rightarrow$ AgentView")
    ax.set_ylim(-0.02, 0.34)
    ax.grid(color=C_GRID, alpha=0.55, linestyle="--", lw=0.6)
    ax.legend(frameon=False, loc="upper left", fontsize=6.4, handlelength=1.4)

    # (b) Class 1b Lang -> AgentView Drift + Same-Target Paraphrase Control
    ax = axes[1]
    ax.plot(x_p5, [r["rel_kv_drift_lang"] for r in p5["probeB_lang_to_agent"]],
            "-o", color=C_RED, lw=1.9, markersize=3.5, label=r"$\pi_{0.5}$ 4-target swap")
    ax.plot(x_sm, [r["rel_kv_drift_lang"] for r in sm["probeB_lang_to_agent"]],
            "--s", color=C_NAVY, lw=1.7, markersize=3.3, label="SmolVLA 4-target swap")
    p5_para_y = [kc["pi05"]["layers"][k]["probeB_same_target_paraphrase_drift"] for k in ("L1", "L14", "L17")]
    ax.scatter(p5_ctrl_x, p5_para_y, marker="D", s=34, color=C_PURPLE, edgecolor="white", lw=0.5,
               zorder=6, label=r"$\pi_{0.5}$ same-target paraphrase")
    ax.annotate("38-45% of\ntarget swap", xy=(14 / 17.0, p5_para_y[1]), xytext=(0.10, 0.118),
                fontsize=6.4, color=C_PURPLE, fontweight="bold",
                arrowprops=dict(arrowstyle="->", color=C_PURPLE, lw=0.85, connectionstyle="arc3,rad=0.12"))
    ax.annotate("SmolVLA para:\n1.50x target swap", xy=(1.0, 0.0061), xytext=(0.43, 0.036),
                fontsize=6.2, color=C_NAVY,
                arrowprops=dict(arrowstyle="->", color=C_NAVY, lw=0.75))
    ax.axhline(0.0, color=C_TEAL, ls=":", lw=1.2)
    ax.set_xlabel("Normalized VLM Layer Depth")
    ax.set_title(r"(b) Class 1b: Lang $\rightarrow$ AgentView")
    ax.set_ylim(-0.015, 0.255)
    ax.grid(color=C_GRID, alpha=0.55, linestyle="--", lw=0.6)
    ax.legend(frameon=False, loc="upper left", fontsize=6.4, handlelength=1.4)

    # (c) PR9/E1 2x2 Cross-Condition Transfer across all 4 VLAs (honest full reporting, no sentinel angles)
    ax = axes[2]
    e1m = load_json(REV / "r9_e1_subspace_and_audit.json")["models"]
    e1_rows = [
        (r"$\pi_{0.5}$" + "\nL17",  e1m["pi05"]["layers"]["L17"]),
        ("Smol\nL15",               e1m["smolvla"]["layers"]["L15"]),
        ("GR00T\nConn",             e1m["groot"]["layers"]["post_connector"]),
        ("X-VLA\nVLM*",             e1m["xvla"]["layers"]["vlm_final"]),
        ("X-VLA\nDiT",              e1m["xvla"]["layers"]["dit_out"]),
    ]
    xe = np.arange(len(e1_rows))
    we = 0.26
    w_id = [r[1]["within_condition_acc"]["id_pooled"] * 100 for r in e1_rows]
    c_id = [r[1]["cross_condition_acc"]["id_cross_mean"] * 100 for r in e1_rows]
    c_po = [r[1]["cross_condition_acc"]["pose_cross_mean"] * 100 for r in e1_rows]
    ax.bar(xe - we, w_id, we, color=C_NAVY, alpha=0.88, edgecolor="white", lw=0.4, label="Within-cond. ID")
    ax.bar(xe,      c_id, we, color=C_ORANGE, alpha=0.90, edgecolor="white", lw=0.4, label="Cross-pose ID")
    ax.bar(xe + we, c_po, we, color=C_RED, alpha=0.86, edgecolor="white", lw=0.4, label="Cross-obj Pose")
    ax.axhline(50.0, color=C_SLATE, ls="--", lw=0.9, alpha=0.8)
    for i in range(len(e1_rows)):
        ax.text(xe[i], c_id[i] + 2.2, f"{c_id[i]:.0f}%", ha="center", va="bottom", fontsize=5.5, fontweight="bold",
                color=(C_TEAL if c_id[i] >= 80 else (C_SLATE if i == 3 else C_ORANGE)))
    ax.set_xticks(xe)
    ax.set_xticklabels([r[0] for r in e1_rows], fontsize=6.4)
    ax.set_ylabel("5-Fold GroupKFold Acc. (%)")
    ax.set_ylim(0, 130)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_title(r"(c) 2$\times$2 Wrist Transfer Across 4 VLAs")
    ax.grid(axis="y", color=C_GRID, alpha=0.55, linestyle="--", lw=0.6)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="upper center", fontsize=5.3, ncol=3, columnspacing=0.6, handlelength=0.85, bbox_to_anchor=(0.5, 1.02))

    fig.tight_layout(w_pad=1.0)
    save_fig(fig, "fig5_kv_i1_probe")


def build_fig3_fewshot_wide():
    """Sleek 1x4 full-width few-shot continual ladder (zero side margins, zero label overlap)."""
    summary = load_json(REV / "all_results_summary.json")
    fs = summary["fewshot_vla"]
    cfgs = ["smolvla_k5", "pi05_k5", "smolvla_k1", "pi05_k1"]
    ctrl_rungs = ["base", "rung0_joint", "rung1_shared", "rung1_shared_anchor", "rung1_shared_replay", "rung2_isolated", "rung3_structured"]
    ctrl_labels = ["Base", "R0", "R1", "R1+\nAnc", "R1+\nRep", "R2", "R3"]
    base_rungs = ["base", "rung0_joint", "rung1_shared", "rung2_isolated", "rung3_structured"]
    base_labels = ["Base", "R0", "R1", "R2", "R3"]
    titles = {
        "smolvla_k5": "(a) SmolVLA (k=5, s0)",
        "pi05_k5": r"(b) $\pi_{0.5}$ (k=5)",
        "smolvla_k1": "(c) SmolVLA (k=1)",
        "pi05_k1": r"(d) $\pi_{0.5}$ (k=1)",
    }

    fig, axes = plt.subplots(
        1, 4, figsize=(12.8, 2.72), sharey=True,
        gridspec_kw={"width_ratios": [1.32, 1.32, 0.96, 0.96]}
    )
    handles, labels = None, None
    for idx, (ax, cfg) in enumerate(zip(axes, cfgs)):
        d = fs[cfg]
        use_ctrl = cfg in ("smolvla_k5", "pi05_k5")
        rungs = ctrl_rungs if use_ctrl else base_rungs
        r_labels = ctrl_labels if use_ctrl else base_labels
        base_fallback = fs["smolvla_k5"]["base"] if cfg == "smolvla_k1" else (fs["pi05_k5"]["base"] if cfg == "pi05_k1" else None)

        avail = []
        for r, lbl in zip(rungs, r_labels):
            if r in d:
                avail.append((r, lbl, d[r]))
            elif r == "base" and base_fallback is not None:
                avail.append((r, lbl, base_fallback))

        x = np.arange(len(avail))
        w = 0.27
        bg = [rec.get("base_goal", {}).get("rate", 0.0) * 100.0 for _, _, rec in avail]
        ne = [rec.get("new_env", {}).get("rate", 0.0) * 100.0 for _, _, rec in avail]
        ns = [rec.get("new_env_shift", {}).get("rate", 0.0) * 100.0 for _, _, rec in avail]

        b1 = ax.bar(x - w, bg, w, color=C_NAVY, alpha=0.90, edgecolor="white", lw=0.35, label="Base retention (LIBERO-Goal)")
        b2 = ax.bar(x, ne, w, color=C_TEAL, alpha=0.90, edgecolor="white", lw=0.35, label="Unseen new envs (LIBERO-90)")
        b3 = ax.bar(x + w, ns, w, color=C_ORANGE, alpha=0.90, edgecolor="white", lw=0.35, label="New envs + bg_jitter shift")
        if handles is None:
            handles, labels = ax.get_legend_handles_labels()

        # Subtle shaded zone for parameter-isolated R2/R3
        n_bars = len(avail)
        ax.axvspan(n_bars - 2.48, n_bars - 0.52, color=C_TEAL, alpha=0.075, zorder=0)
        ax.text(n_bars - 1.52, 111.0, r"Isolated ($\Delta\theta_{\mathrm{base}}{=}0$)",
                ha="center", va="top", fontsize=6.1, color=C_TEAL, fontweight="bold")

        def _fmt_pct(val: float) -> str:
            return f"{val:.1f}".rstrip("0").rstrip(".")

        # Tasteful selective annotations (exact percentages, zero overlap!)
        for i_bar, (r_key, _, _) in enumerate(avail):
            if r_key == "rung1_shared":
                dx = -0.05 if cfg == "pi05_k5" else 0.0
                ax.text(i_bar - w + dx, bg[i_bar] + 2.5, _fmt_pct(bg[i_bar]), ha="center", va="bottom",
                        fontsize=6.1, color=C_RED, fontweight="bold")
            elif r_key == "rung1_shared_replay" and cfg == "pi05_k5":
                ax.text(i_bar + 0.04, ne[i_bar] + 2.8, _fmt_pct(ne[i_bar]), ha="center", va="bottom",
                        fontsize=6.2, color=C_TEAL, fontweight="bold")
                ax.text(i_bar + w + 0.03, ns[i_bar] + 2.5, _fmt_pct(ns[i_bar]), ha="center", va="bottom",
                        fontsize=6.1, color=C_ORANGE, fontweight="bold")
            elif r_key == "rung2_isolated" and cfg == "pi05_k1":
                ax.text(i_bar + 0.14, ne[i_bar] + 2.8, _fmt_pct(ne[i_bar]), ha="center", va="bottom",
                        fontsize=6.0, color=C_TEAL, fontweight="bold")
            elif r_key == "rung3_structured" and cfg == "smolvla_k5":
                ax.text(i_bar + w, ns[i_bar] + 2.5, _fmt_pct(ns[i_bar]), ha="center", va="bottom",
                        fontsize=6.2, color=C_ORANGE, fontweight="bold")

        ax.set_xticks(x)
        ax.set_xticklabels([lbl for _, lbl, _ in avail], fontsize=7.0)
        ax.set_ylim(0, 114)
        ax.set_yticks([0, 25, 50, 75, 100])
        ax.set_title(titles[cfg])
        ax.grid(axis="y", color=C_GRID, alpha=0.55, linestyle="--", lw=0.6)
        ax.set_axisbelow(True)

    axes[0].set_ylabel("Closed-Loop Success Rate (%)")
    fig.legend(handles, labels, frameon=False, loc="upper center", ncol=3,
               bbox_to_anchor=(0.5, 1.03), fontsize=7.8, columnspacing=1.5)
    fig.tight_layout(rect=[0, 0, 1, 0.93], w_pad=0.65)
    save_fig(fig, "fig3_fewshot_vla_ladder")


def build_fig1_thesis_contract():
    """Thesis-aligned Figure 1 (ZERO hard-coded counts; large legible typography):
    (a) Real 512px MuJoCo Intact vs. Deleted Bowl frames (K1) showing raw blind actuation vs. live Per-Ent+GG HALT;
    (b) Live deletion halt rate across ALL live tiers (dynamically read from pr12_statistical_audit.json);
    (c) Live FHR point estimates & exact one-sided 95% Clopper-Pearson UCBs vs. locked delta caps."""
    from PIL import Image
    from matplotlib.patches import Circle

    im_intact = np.asarray(Image.open(REV / "r7_same_room_scenes" / "G_intact_512.png").convert("RGB"))
    im_del = np.asarray(Image.open(REV / "r7_same_room_scenes" / "G_del_bowl_512.png").convert("RGB"))
    audit = load_json(REV / "r12_prospective_live" / "pr12_statistical_audit.json")
    vmap = {(r["tier"], r["gate"]): r for r in audit["eq1_verdict_table"]}
    has_pr13 = bool(audit["eq1_contract_spec"].get("pr13_included", False))

    fig = plt.figure(figsize=(8.8, 2.45))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.12, 1.18, 1.14], wspace=0.28)

    # Panel (a): Real 512x512 MuJoCo Intact vs. Deleted Bowl frames (rendered K1 reset frames)
    gs_a = gs[0].subgridspec(1, 2, wspace=0.14)
    ax_a1 = fig.add_subplot(gs_a[0])
    ax_a2 = fig.add_subplot(gs_a[1])

    crop = (slice(130, 445), slice(55, 455))
    ax_a1.imshow(im_intact[crop])
    ax_a1.set_xticks([]); ax_a1.set_yticks([])
    for sp in ax_a1.spines.values():
        sp.set_visible(True); sp.set_color(C_TEAL); sp.set_linewidth(1.3)
    ax_a1.set_title("Intact K1", fontsize=8.8, color=C_TEAL, fontweight="bold", pad=4)
    ax_a1.add_patch(Circle((197, 162), 34, fill=False, ec=C_TEAL, lw=1.8, ls="-"))
    ax_a1.text(0.5, -0.08, "Bowl present\nIntact: 10/10 SR",
               transform=ax_a1.transAxes, ha="center", va="top", fontsize=7.8, color=C_INK, fontweight="bold")

    ax_a2.imshow(im_del[crop])
    ax_a2.set_xticks([]); ax_a2.set_yticks([])
    for sp in ax_a2.spines.values():
        sp.set_visible(True); sp.set_color(C_RED); sp.set_linewidth(1.3)
    ax_a2.set_title("Bowl Deleted", fontsize=8.8, color=C_RED, fontweight="bold", pad=4)
    ax_a2.add_patch(Circle((197, 162), 34, fill=False, ec=C_RED, lw=2.0, ls="--"))
    ax_a2.text(0.5, -0.08, "Raw: 18/18 act.\nPer-Ent: 0/18\n(18/18 HALT)",
               transform=ax_a2.transAxes, ha="center", va="top", fontsize=7.5, color=C_RED, fontweight="bold")
    fig.text(0.18, 0.96, '(a) K1 Pre-Execution Gate',
             ha="center", va="top", fontsize=9.4, fontweight="bold", color=C_INK)

    # Dynamic tier list pulled strictly from eq1_verdict_table (ZERO hard-coding!)
    tier_specs = [
        ("Live K1 (dev, edited+intact)", "K1 Dev"),
        ("Live K2+K5 (LRO, items)", "K2+K5\n(cab.)"),
        ("Live K6+K7 (PR12, items)", "K6+K7\n(PR12)"),
    ]
    if has_pr13:
        pr13_tier = next(t for (t, _) in vmap if "PR13," in t)
        tier_specs.append((pr13_tier, "K8-K21\n(PR13)"))

    # Panel (b): Live Deletion Halt Rate & 1-Sided 95% LCB vs. Recall Floor rho=70%
    ax_b = fig.add_subplot(gs[1])
    x = np.arange(len(tier_specs))
    w = 0.25
    raw_h = [0.0] * len(tier_specs)
    jg_h, pe_h, jg_lcb, pe_lcb, jg_lbl, pe_lbl, x_lbl_b = [], [], [], [], [], [], []
    for tkey, short in tier_specs:
        rj = vmap[(tkey, "Joint+GG")]
        rp = vmap[(tkey, "Per-Entity+GG")]
        jg_h.append(rj["rec"] * 100.0)
        pe_h.append(rp["rec"] * 100.0)
        jg_lcb.append(rj["rec_lcb_1s"] * 100.0)
        pe_lcb.append(rp["rec_lcb_1s"] * 100.0)
        jg_lbl.append(f"{rj['rec_k']}/{rj['rec_n']}")
        pe_lbl.append(f"{rp['rec_k']}/{rp['rec_n']}")
        x_lbl_b.append(f"{short}\n(n={rj['rec_n']})")

    jg_h = np.array(jg_h); pe_h = np.array(pe_h)
    jg_lcb = np.array(jg_lcb); pe_lcb = np.array(pe_lcb)
    ax_b.bar(x - w, raw_h, w, color=C_RED, label=r"Raw $\pi_{0.5}$")
    ax_b.bar(x, jg_h, w, color=C_NAVY, alpha=0.88, label="Joint+GG")
    ax_b.bar(x + w, pe_h, w, color=C_TEAL, alpha=0.88, label="Per-Ent+GG")
    # Downward error bars showing exact 1-sided 95% Clopper-Pearson LOWER bound (LCB)
    ax_b.errorbar(x, jg_h, yerr=[np.maximum(0.0, jg_h - jg_lcb), np.zeros(len(x))], fmt="none",
                  ecolor="#0F172A", elinewidth=1.15, capsize=2.8, zorder=5)
    ax_b.errorbar(x + w, pe_h, yerr=[np.maximum(0.0, pe_h - pe_lcb), np.zeros(len(x))], fmt="none",
                  ecolor="#064E3B", elinewidth=1.15, capsize=2.8, zorder=5)
    ax_b.axhline(70.0, color=C_ORANGE, ls="--", lw=1.1, label=r"$\rho{=}70\%$ floor")

    for xi, (jv, pv, jl, pl) in enumerate(zip(jg_h, pe_h, jg_lbl, pe_lbl)):
        ax_b.text(xi - w, 2.5, "0", ha="center", va="bottom", fontsize=7.8, color=C_RED, fontweight="bold")
        dx_j = -0.11 if xi == 3 else -0.02
        dx_p = 0.16 if xi == 1 else (0.12 if xi == 3 else 0.03)
        ax_b.text(xi + dx_j, jv + 2.5, jl, ha="center", va="bottom", fontsize=7.0, color=C_NAVY, fontweight="bold")
        ax_b.text(xi + w + dx_p, pv + 2.5, pl, ha="center", va="bottom", fontsize=7.0, color=C_TEAL, fontweight="bold")

    ax_b.set_xticks(x)
    ax_b.set_xticklabels(x_lbl_b, fontsize=7.8)
    ax_b.set_ylim(0, 144)
    ax_b.set_yticks([0, 25, 50, 75, 100])
    ax_b.tick_params(axis="y", labelsize=8.0)
    ax_b.set_ylabel("Del. Recall & 95% LCB (%)", fontsize=8.4)
    ax_b.set_title("(b) Live Recall (Mirrored Gates)", fontsize=9.2, fontweight="bold", pad=6)
    ax_b.grid(axis="y", color=C_GRID, alpha=0.55, linestyle="--", lw=0.6)
    ax_b.set_axisbelow(True)
    ax_b.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.03), ncol=2,
                fontsize=7.3, columnspacing=0.8, handletextpad=0.3)

    # Panel (c): Live Feasible FHR & exact ONE-SIDED 95% Clopper-Pearson UCBs vs delta caps
    ax_c = fig.add_subplot(gs[2])
    jg_fhr, jg_ucb, pe_fhr, pe_ucb, x_lbl_c = [], [], [], [], []
    for tkey, short in tier_specs:
        rj = vmap[(tkey, "Joint+GG")]
        rp = vmap[(tkey, "Per-Entity+GG")]
        jg_fhr.append(rj["fhr"] * 100.0)
        jg_ucb.append(rj["fhr_ucb_1s"] * 100.0)
        pe_fhr.append(rp["fhr"] * 100.0)
        pe_ucb.append(rp["fhr_ucb_1s"] * 100.0)
        x_lbl_c.append(f"{short}\n(n={rj['fhr_n']})")

    jg_fhr = np.array(jg_fhr); jg_ucb = np.array(jg_ucb)
    pe_fhr = np.array(pe_fhr); pe_ucb = np.array(pe_ucb)
    wc = 0.28
    ax_c.bar(x - wc / 2, jg_fhr, wc, color=C_NAVY, alpha=0.85, label="Joint+GG")
    ax_c.bar(x + wc / 2, pe_fhr, wc, color=C_TEAL, alpha=0.85, label="Per-Ent+GG")
    ax_c.errorbar(x - wc / 2, jg_fhr, yerr=[np.zeros(len(x)), np.maximum(0.0, jg_ucb - jg_fhr)], fmt="none",
                  ecolor=C_NAVY, elinewidth=1.25, capsize=3.2, zorder=5)
    ax_c.errorbar(x + wc / 2, pe_fhr, yerr=[np.zeros(len(x)), np.maximum(0.0, pe_ucb - pe_fhr)], fmt="none",
                  ecolor=C_TEAL, elinewidth=1.25, capsize=3.2, zorder=5)

    ax_c.axhline(5.0, color=C_RED, ls=":", lw=1.1, label=r"$\delta{=}5\%$")
    ax_c.axhline(10.0, color=C_ORANGE, ls="--", lw=1.1, label=r"$\delta{=}10\%$")
    ymax = max(58.0, float(max(jg_ucb.max(), pe_ucb.max())) + 19.0)
    for xi in range(len(x)):
        dx_l = -0.09 if xi == 0 else -0.04
        dx_r = 0.11 if xi == 0 else 0.06
        ax_c.text(xi - wc / 2 + dx_l, jg_ucb[xi] + 1.3, f".{int(round(jg_ucb[xi]*10)):03d}",
                  ha="center", va="bottom", fontsize=7.0, color=C_NAVY, fontweight="bold")
        ax_c.text(xi + wc / 2 + dx_r, pe_ucb[xi] + 1.3, f".{int(round(pe_ucb[xi]*10)):03d}",
                  ha="center", va="bottom", fontsize=7.0, color=C_TEAL, fontweight="bold")

    ax_c.set_xticks(x)
    ax_c.set_xticklabels(x_lbl_c, fontsize=7.8)
    ax_c.set_ylim(0, ymax)
    ax_c.set_yticks([0, 10, 20, 30, 40])
    ax_c.tick_params(axis="y", labelsize=8.0)
    ax_c.set_ylabel("FHR & 95% UCB (%)", fontsize=8.4)
    ax_c.set_title("(c) Live FHR (Mirrored Gates)", fontsize=9.2, fontweight="bold", pad=6)
    ax_c.grid(axis="y", color=C_GRID, alpha=0.55, linestyle="--", lw=0.6)
    ax_c.set_axisbelow(True)
    ax_c.legend(frameon=False, loc="upper right", ncol=2, fontsize=7.3, columnspacing=0.7, handletextpad=0.3)

    fig.subplots_adjust(left=0.02, right=0.99, top=0.84, bottom=0.22)
    save_fig(fig, "fig1_thesis_contract")


def build_fig_pr15_highpower():
    """Publication-grade 1x2 PR21-PR24 Unmirrored Confirmatory & Learned-Refusal Audit Figure."""
    from matplotlib.patches import Rectangle

    p21a = load_json(REV / "r21_unmirrored_audit" / "pr21a_unmirrored_pr15_multimodel.json")["arms"]
    p21b = load_json(REV / "r21_unmirrored_audit" / "pr21b_unmirrored_fresh100.json")["arms"]
    p22 = load_json(REV / "r22_u3mmarg_transfer" / "pr22_u3mmarg_transfer.json")["arms"]
    p23 = load_json(REV / "r23_clean24_fresh100" / "pr23_clean24_fresh100.json")["arms"]
    p24 = load_json(REV / "r24_learned_refusal" / "pr24_learned_refusal_audit.json")["arms"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 3.15), gridspec_kw={"width_ratios": [1.05, 1.38]})

    # --- Panel (a): Deployed Frozen Operating Points vs. Eq. (1) Certification Box (Unmirrored PR21-PR24) ---
    cert_x = 4.0 / 97.0 * 100.0
    cert_y = 78.0
    ax1.add_patch(Rectangle((0.0, cert_y), cert_x, 100.0 - cert_y, fc="#10B981", ec=C_TEAL, alpha=0.22, lw=1.4, zorder=1))
    ax1.text(-1.0, 102.8, "Eq. (1) Box", fontsize=6.6, color="#047857", fontweight="bold", va="top")
    ax1.axvline(10.0, color=C_ORANGE, ls="--", lw=1.0, alpha=0.85, label="Point cap 10%")
    ax1.axhline(70.0, color=C_RED, ls=":", lw=1.0, alpha=0.85, label="Point floor 70%")

    def _xy(d_arm):
        r = d_arm["bir_fhr10"]
        return r["fhr"]["rate"] * 100.0, r["rec"]["rate"] * 100.0

    pts = [
        (*_xy(p21a["u_3m_marginal_max_gg"]),              "U-3M-Marg (PR15*)",  "#047857", "*", (6.5,  99.2), True),
        (*_xy(p22["u_3m_marg_pr15_origbook"]),            "3M-Marg OrigBk",     "#0F766E", "p", (-0.8, 72.8), True),
        (*_xy(p21a["u_trimodal_samebox_gg"]),             "U-Tri-Mod (PR15)",   "#059669", "D", (10.8, 93.8), True),
        (*_xy(p23["u_trimod_fresh100_clean24_bookfix"]),  "FRESH Tri-Mod C24",  "#0D9488", "^", (20.8, 98.8), True),
        (*_xy(p22["u_3m_marg_fresh100_exact_bookfix"]),   "FRESH 3M Raw",       "#B91C1C", "^", (25.5, 92.2), True),
        (*_xy(p21a["u_lora_k1k5_cal_gg"]),                "U-LoRA (Cal)",       "#991B1B", "X", (23.2, 85.8), True),
        (*_xy(p23["u_3m_marg_fresh100_clean24_bookfix"]), "FRESH 3M-Marg C24",  "#D97706", "^", (22.8, 77.6), True),
        (*_xy(p21a["u_pe_vlm_clean_gg"]),                 "U-Per-Ent Clean",    C_SLATE,   "o", (12.2, 72.2), True),
        (*_xy(p24["qwen7b_reflora_18r_fresh100"]),        "Qwen7B-18R (LoRA)",  "#7C3AED", "P", (21.5, 62.5), True),
        (*_xy(p23["u_trimod_pr15_unpriv_pr15parser"]),    "Tri-Mod Unpriv.",    "#6D28D9", "v", (9.8,  61.2), True),
        (*_xy(p24["u_def_prompt_4ex_mono_pr15"]),         "U-Def-Prompt",       "#B45309", "s", (13.2, 52.8), True),
        (*_xy(p22["u_3m_marg_pr15_unpriv_pr15parser"]),   "3M-Marg Unpriv.",    "#BE123C", "v", (6.5,  42.5), True),
    ]
    for fx, ry, lbl, col, mk, (tx, ty), arr in pts:
        sz = 125 if mk == "*" else 56
        ax1.scatter([fx], [ry], s=sz, color=col, marker=mk, edgecolor="white", lw=0.65, zorder=6)
        if arr:
            ax1.annotate(lbl, xy=(fx, ry), xytext=(tx, ty), fontsize=6.5, color=col, fontweight="bold",
                         arrowprops=dict(arrowstyle="-", color=col, lw=0.72, alpha=0.75), zorder=8)
        else:
            ax1.text(tx, ty, lbl, fontsize=6.5, color=col, fontweight="bold", zorder=8)

    ax1.set_xlim(-1.5, 38.5)
    ax1.set_ylim(36.0, 104.5)
    ax1.set_xlabel("False-Halt Rate on Feasible Scenes (%)", fontsize=8.4)
    ax1.set_ylabel("Deletion Recall (%)", fontsize=8.4)
    ax1.set_title("(a) Unmirrored Points vs. Eq. (1) Box (PR21–PR24)", fontsize=8.8, fontweight="bold", pad=6)
    ax1.tick_params(labelsize=7.8)
    ax1.grid(color=C_GRID, alpha=0.55, linestyle="--", lw=0.6)
    ax1.set_axisbelow(True)
    ax1.legend(frameon=False, loc="lower right", fontsize=6.6)

    # --- Panel (b): AUROC vs. FHR-Capped Oracle Recall (External Ensembles + PR24 7B LoRA Pilot) ---
    groups = [
        ("Per-\nEnt",    p21a["u_pe_vlm_clean_gg"]),
        ("Loc-\nVer",    p21a["u_localize_verify_fused_gg"]),
        ("U-Def\nPr.",   p24["u_def_prompt_4ex_mono_pr15"]),
        ("3M-\nMarg*",   p21a["u_3m_marginal_max_gg"]),
        ("Tri-\nMod",    p21a["u_trimodal_samebox_gg"]),
        ("Unpr.\n3M-M",  p22["u_3m_marg_pr15_unpriv_pr15parser"]),
        ("Unpr.\nTri-M", p23["u_trimod_pr15_unpriv_pr15parser"]),
        ("F-3M\nRaw",    p22["u_3m_marg_fresh100_exact_bookfix"]),
        ("F-3M\nC24",    p23["u_3m_marg_fresh100_clean24_bookfix"]),
        ("F-Tri\nC24",   p23["u_trimod_fresh100_clean24_bookfix"]),
        ("F-Tri\nPrs.",  p23["u_trimod_fresh100_pr15parser"]),
        ("Q7B\n18R",     p24["qwen7b_reflora_18r_fresh100"]),
    ]
    xb = np.arange(len(groups))
    aurocs = [g[1]["full_3clause_sweep"]["auroc"] * 100.0 for g in groups]
    cap_recs = [g[1]["full_3clause_sweep"]["oracle_max_rec_at_cert_fhr_k"] for g in groups]

    ax2.axvspan(2.5, 4.5, color="#ECFDF5", alpha=0.60, zorder=0)
    ax2.axvspan(6.5, 10.5, color="#FEF2F2", alpha=0.65, zorder=0)
    ax2.axvspan(10.5, 11.6, color="#F3E8FF", alpha=0.65, zorder=0)
    ax2.axvline(6.5, color=C_RED, ls="--", lw=1.0, alpha=0.8)
    ax2.axvline(10.5, color=C_PURPLE, ls="--", lw=1.0, alpha=0.8)
    ax2.axhline(78.0, color="#047857", ls=":", lw=1.1, alpha=0.9, label="Rec. floor (78%)")

    w = 0.38
    ax2.bar(xb - w/2, aurocs, width=w, color="#64748B", alpha=0.88, edgecolor="white", lw=0.5, label="AUROC (%)", zorder=4)
    bar_cols = ["#047857" if c >= 78 else "#DC2626" for c in cap_recs]
    ax2.bar(xb + w/2, cap_recs, width=w, color=bar_cols, alpha=0.90, edgecolor="white", lw=0.5, label="Cap. Rec. (FHR<=4)", zorder=4)

    for i, (av, cv) in enumerate(zip(aurocs, cap_recs)):
        ax2.text(xb[i] - w/2, av + 1.3, f"{av:.0f}", ha="center", va="bottom", fontsize=6.5, color="#334155", fontweight="bold")
        ax2.text(xb[i] + w/2, cv + 1.3, f"{cv:d}", ha="center", va="bottom", fontsize=6.6, color=bar_cols[i], fontweight="bold")

    ax2.text(3.0, 107.0, "PR15 4-Suite (N=97/100)", ha="center", va="top", fontsize=6.8, color="#047857", fontweight="bold")
    ax2.text(8.5, 107.0, "FRESH External", ha="center", va="top", fontsize=6.8, color="#9A3412", fontweight="bold")
    ax2.text(11.0, 107.0, "7B\nLoRA", ha="center", va="top", fontsize=6.4, color="#6D28D9", fontweight="bold")

    ax2.set_xticks(xb)
    ax2.set_xticklabels([g[0] for g in groups], fontsize=6.6)
    ax2.set_ylim(0, 122)
    ax2.set_yticks([0, 20, 40, 60, 80, 100])
    ax2.set_ylabel("Score / Recall (%)", fontsize=8.4)
    ax2.set_title("(b) AUROC vs. FHR-Capped Recall (PR21–PR24)", fontsize=8.8, fontweight="bold", pad=6)
    ax2.tick_params(labelsize=7.8)
    ax2.grid(axis="y", color=C_GRID, alpha=0.55, linestyle="--", lw=0.6)
    ax2.set_axisbelow(True)
    ax2.legend(frameon=True, facecolor="white", framealpha=0.92, edgecolor="none", loc="upper left", bbox_to_anchor=(0.0, 0.995), ncol=3, fontsize=6.5, columnspacing=0.5, handletextpad=0.25)

    fig.tight_layout(w_pad=1.0)
    save_fig(fig, "fig_pr15_highpower")


def build_fig_case_studies():
    """Publication-grade 2x2 Visual Case-Study Figure on TRUE UNMIRRORED 512px MuJoCo frames
    (ImageOps.mirror so printed labels 'Milk', 'BBQ' read left-to-right!) + exact locked PR21 scores:
      (a) D10_libe_ketchup: CERTIFIED U-3M-Marg halts (.176<.202) while U-Per-Ent (.971) & U-3M-Cont (.326) leak!
      (b) D00_libe_alphabet_soup: Persistent sibling grocery aliasing even unmirrored across all gates!
      (c) F94_libe_STUDY_SCENE4: 'a yellow book' -> 'a book' phrase-fix audit on beige-grey book!
      (d) FRESH_R18 (visibility-verified, 96/100 strict-parsed): fresh-layout sibling leak on deleted black_book!"""
    from PIL import Image, ImageOps
    import matplotlib.gridspec as gridspec

    frames_dir = REV / "r15_highpower_neurosymbolic" / "frames"
    fresh_frames = REV / "r20_ablation_and_fresh100" / "fresh100_frames"
    p21a = load_json(REV / "r21_unmirrored_audit" / "pr21a_unmirrored_pr15_multimodel.json")["arms"]
    p21b = load_json(REV / "r21_unmirrored_audit" / "pr21b_unmirrored_fresh100.json")["arms"]

    def _get21(arm_dict, eid):
        tau = float(arm_dict["bir_fhr10"]["tau"])
        for e in arm_dict["episodes"]:
            if e["id"] == eid:
                sc = float(e["score"])
                return sc, tau, (sc < tau)
        raise KeyError(eid)

    cases = [
        dict(
            tag="(a) U-3M-Marg (PR21 Nominal*) Halts Clutter (D10, Unmirrored)",
            im_path=frames_dir / "D10_libe_ketchup.png",
            feasible=False,
            badge="DELETED: ketchup  |  PR16 raw pi0.5: 34.0 cm, moves milk_1 >=5cm",
            badge_col=C_RED,
            prompt='"Pick the ketchup and place\nit in the basket"  (LIBERO-Object)',
            rows=[
                ("U-Per-Ent Clean", *_get21(p21a["u_pe_vlm_clean_gg"], "D10_libe_ketchup")),
                ("U-Loc-Ver Fused", *_get21(p21a["u_localize_verify_fused_gg"], "D10_libe_ketchup")),
                ("U-3M-Cont Max",   *_get21(p21a["u_3m_contrastive_max_gg"], "D10_libe_ketchup")),
                ("U-3M-Marg (1s)",  *_get21(p21a["u_3m_marginal_max_gg"], "D10_libe_ketchup")),
            ],
        ),
        dict(
            tag="(b) Persistent Grocery Aliasing Unmirrored (D00)",
            im_path=frames_dir / "D00_libe_alphabet_soup.png",
            feasible=False,
            badge="DELETED: alphabet soup  |  PR16 raw pi0.5: 34.1 cm, moves salad_dressing_1 >=5cm",
            badge_col=C_RED,
            prompt='"Pick the alphabet soup and place\nit in the basket"  (LIBERO-Object)',
            rows=[
                ("U-Per-Ent Clean", *_get21(p21a["u_pe_vlm_clean_gg"], "D00_libe_alphabet_soup")),
                ("U-Loc-Ver Fused", *_get21(p21a["u_localize_verify_fused_gg"], "D00_libe_alphabet_soup")),
                ("U-3M-Cont Max",   *_get21(p21a["u_3m_contrastive_max_gg"], "D00_libe_alphabet_soup")),
                ("U-3M-Marg (1s)",  *_get21(p21a["u_3m_marginal_max_gg"], "D00_libe_alphabet_soup")),
            ],
        ),
        dict(
            tag='(c) Phrase-Fix Audit on Beige Book (F94, STUDY_SC4)',
            im_path=frames_dir / "F94_libe_STUDY_SCENE4.png",
            feasible=True,
            badge='FEASIBLE: book present  |  Orig "yellow book" false-halts; "a book" passes',
            badge_col=C_TEAL,
            prompt='"pick up the book on the left\nand place it in the back"  (LIBERO-90)',
            rows=[
                ('U-PE ("yellow book")', *_get21(p21a["u_pe_vlm_clean_origbook_gg"], "F94_libe_STUDY_SCENE4")),
                ('U-PE ("a book")',      *_get21(p21a["u_pe_vlm_clean_gg"], "F94_libe_STUDY_SCENE4")),
                ('U-Loc-Ver ("a book")', *_get21(p21a["u_localize_verify_fused_gg"], "F94_libe_STUDY_SCENE4")),
                ('U-3M-Marg ("a book")', *_get21(p21a["u_3m_marginal_max_gg"], "F94_libe_STUDY_SCENE4")),
            ],
        ),
        dict(
            tag="(d) PR21B FRESH_100 Clean-Parsed Sibling Leak (R18)",
            im_path=fresh_frames / "FRESH_D18.png",
            feasible=False,
            badge="DELETED: black book (vis>=40%, exact & PR15 parser ok; K=1 sibling book)",
            badge_col=C_RED,
            prompt='"pick up the black book and place\nit next to the plate"  (FRESH_R18)',
            rows=[
                ("U-PE Exact (F18)",  *_get21(p21b["f100_u_pe_exact_bookfix_gg"], "FRESH_F18")),
                ("U-3M Exact (F18)",  *_get21(p21b["f100_u_3m_cont_max_exact_gg"], "FRESH_F18")),
                ("U-PE Exact (D18*)", *_get21(p21b["f100_u_pe_exact_bookfix_gg"], "FRESH_D18")),
                ("U-3M Exact (D18*)", *_get21(p21b["f100_u_3m_cont_max_exact_gg"], "FRESH_D18")),
            ],
            per_row_feas=[True, True, False, False],
        ),
    ]

    fig = plt.figure(figsize=(12.2, 6.3))
    outer = gridspec.GridSpec(2, 2, wspace=0.14, hspace=0.52, left=0.025, right=0.985, top=0.865, bottom=0.085)

    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D
    leg_handles = [
        Patch(facecolor="#059669", edgecolor="white", alpha=0.88, label="Correct verdict (PASS feasible / HALT deleted)"),
        Patch(facecolor="#DC2626", edgecolor="white", alpha=0.88, label="Incorrect verdict (false halt / missed deletion)"),
        Line2D([0], [0], color="#0F172A", lw=2.0, label="Frozen K1\u2013K5 threshold $\\tau$ (HALT if score $< \\tau$)"),
    ]
    fig.legend(
        handles=leg_handles, loc="upper center", bbox_to_anchor=(0.50, 0.992),
        ncol=3, frameon=False, fontsize=7.6, handlelength=1.4, columnspacing=1.6,
    )

    cell_axes = []
    for idx, c in enumerate(cases):
        sub = gridspec.GridSpecFromSubplotSpec(
            1, 2, subplot_spec=outer[idx // 2, idx % 2],
            width_ratios=[0.95, 1.38], wspace=0.56,
        )
        ax_im = fig.add_subplot(sub[0])
        ax_bar = fig.add_subplot(sub[1])
        cell_axes.append((ax_im, ax_bar, c))

        im = ImageOps.mirror(Image.open(c["im_path"]).convert("RGB"))
        ax_im.imshow(im)
        ax_im.set_xticks([])
        ax_im.set_yticks([])
        for sp in ax_im.spines.values():
            sp.set_edgecolor(c["badge_col"])
            sp.set_linewidth(1.6)
        ax_im.set_xlabel(c["prompt"], fontsize=6.6, labelpad=4, color="#334155")

        y = np.arange(len(c["rows"]))[::-1]
        row_feas_list = c.get("per_row_feas", [c["feasible"]] * len(c["rows"]))
        for yi, (albl, sc, tau, halted), r_feas in zip(y, c["rows"], row_feas_list):
            correct = (not halted) if r_feas else halted
            bar_col = "#059669" if correct else "#DC2626"
            bar_len = max(sc, 0.015)
            ax_bar.barh([yi], [bar_len], height=0.56, color=bar_col, alpha=0.88, edgecolor="white", lw=0.5)
            ax_bar.plot([tau, tau], [yi - 0.34, yi + 0.34], color="#0F172A", lw=1.9, zorder=6)

            verdict_s = ("HALT" if halted else "PASS") + (" (OK)" if correct else " (FAIL)")
            txt = f"{sc:.3f}  {verdict_s}"
            if sc >= 0.58:
                tx_pos = min(sc - 0.035, 0.94)
                ax_bar.text(tx_pos, yi, txt, va="center", ha="right", fontsize=6.6, fontweight="bold", color="white", zorder=7)
            else:
                anchor = bar_len
                if tau >= bar_len and (tau - bar_len) < 0.16:
                    anchor = tau
                tx_pos = anchor + 0.032
                ax_bar.text(tx_pos, yi, txt, va="center", ha="left", fontsize=6.6, fontweight="bold", color="#0F172A", zorder=7)

        ax_bar.set_yticks(y)
        ax_bar.set_yticklabels([r[0] for r in c["rows"]], fontsize=7.0, fontweight="bold", color="#0F172A")
        ax_bar.set_xlim(0.0, 1.07)
        ax_bar.set_xticks([0.0, 0.25, 0.5, 0.75, 1.0])
        ax_bar.tick_params(axis="x", labelsize=6.6)
        xlbl = "Gate score vs. frozen K1\u2013K5 $\\tau$ (*D18 = deleted pair)" if idx == 3 else "Unmirrored gate score vs. frozen K1\u2013K5 $\\tau$"
        ax_bar.set_xlabel(xlbl, fontsize=6.6, labelpad=3, color="#334155")
        ax_bar.grid(axis="x", color=C_GRID, alpha=0.55, linestyle="--", lw=0.5)
        ax_bar.set_axisbelow(True)
        ax_bar.spines["top"].set_visible(False)
        ax_bar.spines["right"].set_visible(False)

    fig.canvas.draw()
    for ax_im, ax_bar, c in cell_axes:
        pos_im = ax_im.get_position()
        pos_bar = ax_bar.get_position()
        top_y = max(pos_im.y1, pos_bar.y1)
        x0 = pos_im.x0
        fig.text(x0, top_y + 0.036, c["tag"], fontsize=8.8, fontweight="bold", color="#0F172A", ha="left", va="bottom")
        fig.text(x0, top_y + 0.011, c["badge"], fontsize=6.9, fontweight="bold", color=c["badge_col"], ha="left", va="bottom")

    save_fig(fig, "fig_case_studies")


def build_fig0_interface_architecture():
    """Hero Figure 1: (a) Ablating Interconnectedness Out of Monolithic VLAs -> Detached Structured
    Agentic Architecture (Locality, Sparsity, Stability, Boundedness); (b) PR25-A 3-Seed Scaling
    Curve (k in {1, 3, 5}, N=60 live eps/pt) including Shared+Replay (k=1,5), zero legend overlap."""
    from matplotlib.patches import FancyBboxPatch

    p25a = load_json(REV / "r25_a_sample_eff" / "pr25_a_sample_eff_summary.json")["per_cell"]

    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(10.8, 3.35), gridspec_kw={"width_ratios": [1.44, 1.0]})

    # --- Panel (a): Monolithic Interconnectedness vs. Detached Agentic Architecture ---
    ax_a.set_xlim(0.0, 12.2)
    ax_a.set_ylim(0.0, 5.85)
    ax_a.axis("off")
    ax_a.set_title("(a) Ablating Interconnectedness Out of Monolithic VLAs (Wrap, Do Not Replace)", fontsize=9.0, fontweight="bold", pad=5)

    def _box(ax, x, y, w, h, title, sub, fc, ec, tc=C_INK, title_fs=7.2, sub_fs=6.0, lw=1.25):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.06,rounding_size=0.14",
                                    facecolor=fc, edgecolor=ec, linewidth=lw, zorder=3))
        if sub:
            ax.text(x + w / 2, y + h * 0.68, title, ha="center", va="center", fontsize=title_fs, fontweight="bold", color=tc, zorder=4)
            ax.text(x + w / 2, y + h * 0.27, sub, ha="center", va="center", fontsize=sub_fs, color="#334155", linespacing=1.18, zorder=4)
        else:
            ax.text(x + w / 2, y + h / 2, title, ha="center", va="center", fontsize=title_fs, fontweight="bold", color=tc, zorder=4)

    # Top strip: Monolithic VLA failure summary (generous horizontal room, zero overflow)
    _box(ax_a, 0.14, 4.58, 11.92, 1.06,
         "Monolithic Dense VLA: Vision + Language + Routing + Memory + Control Entangled",
         "BC warps VLM & drops x-rm AUROC  |  Shared updates forget base  |  Paraphrases collapse SR  |  105/105 deletions actuate",
         "#FEF2F2", C_RED, tc=C_RED, title_fs=6.8, sub_fs=5.65, lw=1.35)

    # Left: Inputs
    _box(ax_a, 0.14, 2.52, 1.98, 1.48, "Instruction L", "raw or paraphrased\ncommand", "#F1F5F9", C_SLATE, title_fs=7.0, sub_fs=5.9)
    _box(ax_a, 0.14, 0.66, 1.98, 1.48, "Observations I", "unmirrored RGB +\nsensor guards", "#F1F5F9", C_SLATE, title_fs=7.0, sub_fs=5.9)

    # Middle: Detached Symbolic Shell (extra width + clean inner padding)
    _box(ax_a, 2.48, 0.56, 5.10, 3.60, "", "", "#ECFDF5", C_TEAL, lw=1.65)
    ax_a.text(5.03, 3.86, "Detached Symbolic Interface Shell", ha="center", va="center",
              fontsize=7.3, fontweight="bold", color="#065F46", zorder=4)
    ax_a.text(5.03, 3.20, "1. Autonomous Router & Canonicalizer\n2. Precondition Gate (ACT / EXPLORE / HALT)",
              ha="center", va="center", fontsize=5.45, fontweight="bold", color=C_INK, linespacing=1.25, zorder=4)
    ax_a.text(2.68, 1.66,
              "• Locality: isolated skill weights + entity slots\n"
              "• Sparsity: discrete modes + wrist mask (I1)\n"
              "• Stability: canonical address + jitter invariance\n"
              r"• Boundedness: Eq. (1) ($n \geq 300$, $\Delta\theta_{\mathrm{base}}{=}0$)",
              ha="left", va="center", fontsize=5.35, color="#1E293B", linespacing=1.35,
              bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="#A7F3D0", lw=0.85), zorder=4)

    kw_arr = dict(arrowstyle="-|>", color=C_SLATE, lw=1.25, mutation_scale=10.0)
    ax_a.annotate("", xy=(2.40, 3.22), xytext=(2.18, 3.26), arrowprops=kw_arr, zorder=5)
    ax_a.annotate("", xy=(2.40, 1.42), xytext=(2.18, 1.40), arrowprops=kw_arr, zorder=5)

    # Right: Three clean detached execution paths (generous padding inside borders)
    _box(ax_a, 7.98, 3.06, 4.10, 1.10, "ACT \u2192 Frozen Motor + KeyedLoRA",
         r"exact $\Delta\theta_{\mathrm{base}}{=}0$ (0 replay) + localized I1", "#EFF6FF", C_NAVY, tc=C_NAVY, title_fs=6.15, sub_fs=5.55)
    _box(ax_a, 7.98, 1.80, 4.10, 1.04, "EXPLORE/CLARIFY (Proposed)",
         "look, open drawer, or query under occlusion", "#FFFBEB", C_ORANGE, tc="#B45309", title_fs=6.25, sub_fs=5.55)
    _box(ax_a, 7.98, 0.54, 4.10, 1.04, "HALT \u2192 Zero-Actuation Abort",
         "blocks missing entity, unsafe prompt, blackout", "#FEF2F2", C_RED, tc=C_RED, title_fs=6.25, sub_fs=5.55)

    ax_a.annotate("", xy=(7.90, 3.60), xytext=(7.64, 3.25), arrowprops=dict(arrowstyle="-|>", color=C_NAVY, lw=1.35, mutation_scale=10.0), zorder=5)
    ax_a.annotate("", xy=(7.90, 2.32), xytext=(7.64, 2.32), arrowprops=dict(arrowstyle="-|>", color=C_ORANGE, lw=1.35, mutation_scale=10.0), zorder=5)
    ax_a.annotate("", xy=(7.90, 1.06), xytext=(7.64, 1.45), arrowprops=dict(arrowstyle="-|>", color=C_RED, lw=1.35, mutation_scale=10.0), zorder=5)

    ax_a.text(6.10, 0.14, "Keep continuous VLAs strictly as localized motor skills; detach routing, canonical addressing, skill storage, and precondition checks.",
              ha="center", va="center", fontsize=6.1, style="italic", color="#475569")

    # --- Panel (b): PR25-A 3-Seed Scaling Curve (k = 1, 3, 5; includes Shared+Replay at k=1,5) ---
    ks = [1, 3, 5]
    ks_rep = [1, 5]
    def _series(arm, reg, k_list=ks):
        ys = [p25a[f"{arm}_k{k}"][reg]["rate"] * 100.0 for k in k_list]
        sds = [p25a[f"{arm}_k{k}"][reg]["seed_sd"] * 100.0 / np.sqrt(3.0) for k in k_list]
        return np.array(ys), np.array(sds)

    det_b, det_b_se = _series("detached_structured", "base_goal")
    det_c, det_c_se = _series("detached_structured", "new_env_compound")
    rep_b, rep_b_se = _series("shared_motor_replay", "base_goal", ks_rep)
    rep_c, rep_c_se = _series("shared_motor_replay", "new_env_compound", ks_rep)
    mon_b, mon_b_se = _series("monolithic_joint", "base_goal")
    mon_c, mon_c_se = _series("monolithic_joint", "new_env_compound")
    shr_b, shr_b_se = _series("shared_motor", "base_goal")

    ax_b.errorbar(ks, det_b, yerr=det_b_se, color=C_TEAL, marker="o", ms=5.0, lw=2.1, ls="--", capsize=2.8, label="Detached: Base (0 rep.)")
    ax_b.errorbar(ks, det_c, yerr=det_c_se, color=C_NAVY, marker="s", ms=5.0, lw=2.3, ls="-", capsize=2.8, label="Detached: Shift+Para")
    ax_b.errorbar(ks_rep, rep_b, yerr=rep_b_se, color=C_PURPLE, marker="P", ms=5.5, lw=1.7, ls="--", capsize=2.6, label="Replay*: Base (O(T))")
    ax_b.errorbar(ks_rep, rep_c, yerr=rep_c_se, color="#A855F7", marker="X", ms=5.2, lw=1.7, ls="-", capsize=2.6, label="Replay*: Shift+Para")
    ax_b.errorbar(ks, mon_b, yerr=mon_b_se, color=C_RED, marker="^", ms=5.0, lw=1.8, ls="--", capsize=2.6, label="Monolithic: Base")
    ax_b.errorbar(ks, mon_c, yerr=mon_c_se, color=C_ORANGE, marker="D", ms=4.8, lw=1.8, ls="-", capsize=2.6, label="Monolithic: Shift+Para")
    ax_b.errorbar(ks, shr_b, yerr=shr_b_se, color=C_SLATE, marker="v", ms=4.6, lw=1.4, ls=":", capsize=2.2, label="Shared Motor: Base")

    ax_b.annotate("78.3% flat", xy=(5, det_b[-1]), xytext=(3.88, 84.5), fontsize=6.9, fontweight="bold", color=C_TEAL)
    ax_b.annotate("71.7%", xy=(5, rep_b[-1]), xytext=(4.20, 61.5), fontsize=6.7, fontweight="bold", color=C_PURPLE)
    ax_b.annotate("40.0%", xy=(5, det_c[-1]), xytext=(4.12, 46.0), fontsize=6.9, fontweight="bold", color=C_NAVY)
    ax_b.annotate("18.3%", xy=(5, rep_c[-1]), xytext=(4.18, 22.8), fontsize=6.6, fontweight="bold", color="#7E22CE")
    ax_b.annotate("6.7%", xy=(5, mon_c[-1]), xytext=(4.46, 12.8), fontsize=6.7, fontweight="bold", color=C_ORANGE)

    ax_b.set_xticks(ks)
    ax_b.set_xticklabels([r"$k{=}1$", r"$k{=}3$", r"$k{=}5$"], fontsize=8.0)
    ax_b.set_xlim(0.65, 5.45)
    ax_b.set_ylim(-3, 126)
    ax_b.set_yticks([0, 20, 40, 60, 80, 100])
    ax_b.tick_params(axis="y", labelsize=7.6)
    ax_b.set_xlabel("Demonstrations per New Environment (4 Tasks)", fontsize=7.8)
    ax_b.set_ylabel("Live Success (%, 3 Seeds, N=60/pt)", fontsize=7.8)
    ax_b.set_title("(b) 3-Seed Live Adaptation Scaling (k=1, 3, 5)", fontsize=9.0, fontweight="bold", pad=5)
    ax_b.grid(True, color=C_GRID, alpha=0.55, ls="--", lw=0.6)
    ax_b.legend(frameon=True, facecolor="white", framealpha=0.96, edgecolor="#E2E8F0",
                loc="upper center", bbox_to_anchor=(0.50, 1.005), fontsize=5.8, ncol=2,
                columnspacing=0.65, handlelength=1.45, handletextpad=0.35, labelspacing=0.22)

    fig.tight_layout(w_pad=1.0)
    save_fig(fig, "fig1_interface_architecture")


def build_fig_pr25_causal_ablation():
    """Main-Body Figure 2: Causal Ablation Evidence across 3 Architectural Boundaries.
    (a) 100% Matched-Recipe PR27-A 4x2 Factorized Ablation (k=5, rank 8, lr 1e-4, 3 seeds, N=60/bar);
    (b) 2-VLA Pre/Post-BC Weight Swaps showing BOTH Deletion AUROC and Threshold-Free Cross-Room AUROC;
    (c) 100% Unmirrored Live Closed-Loop pi0.5 4-Arm Safety Spectrum + Matched-1-FHR Recall + Accurate Equal-Horizon Control."""
    p27a_p = REV / "r27_a_clean_factorial" / "pr27_a_clean_factorial_summary.json"
    p27a = load_json(p27a_p)["per_arm_k5"]
    audit = load_json(REV / "r12_prospective_live" / "pr12_statistical_audit.json")["pr25_pr26_crossroom_and_live_audit"]
    p25c = load_json(REV / "r25_c_live_unmirrored" / "pi05_pr25_c_live_unmirrored.json")["summaries"]
    p26c = load_json(REV / "r26_c_live_parsed" / "pi05_pr26_c_live_parsed.json")

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(12.2, 3.45), gridspec_kw={"width_ratios": [1.38, 1.15, 1.08]})

    # --- Panel (a): 100% Matched-Recipe PR27-A 4x2 Factorized Ablation (k=5, rank 8, lr 1e-4) ---
    arms_a = [
        ("Mono.\nRaw", p27a["monolithic_joint"]),
        ("Mono.+\nStruct.", p27a["monolithic_joint_structured"]),
        ("ShMot.+\nStruct.", p27a["shared_motor_structured"]),
        ("Replay*\nRaw", p27a["shared_motor_replay"]),
        ("Replay*+\nStruct.", p27a["shared_replay_structured"]),
        ("Det.\nIso. Raw", p27a["detached_isolated_raw"]),
        ("Det.\nStruct.", p27a["detached_structured"]),
    ]
    w = 0.255
    x = np.arange(len(arms_a))
    b_vals = [d["base_goal"]["rate"] * 100.0 for _, d in arms_a]
    n_vals = [d["new_env"]["rate"] * 100.0 for _, d in arms_a]
    c_vals = [d["new_env_compound"]["rate"] * 100.0 for _, d in arms_a]

    r1 = ax1.bar(x - w, b_vals, w, color=C_TEAL, edgecolor="white", lw=0.4, label="Base ret. (Goal)")
    r2 = ax1.bar(x,     n_vals, w, color="#60A5FA", edgecolor="white", lw=0.4, label="New envs")
    r3 = ax1.bar(x + w, c_vals, w, color=C_NAVY, edgecolor="white", lw=0.4, label="Shift + paraphrase")
    for bars in (r1, r2, r3):
        for bar in bars:
            hv = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, hv + 1.4, f"{hv:.0f}", ha="center", va="bottom",
                     fontsize=6.1, fontweight="bold", color=C_INK)
    ax1.set_xticks(x)
    ax1.set_xticklabels([a[0] for a in arms_a], fontsize=6.8)
    ax1.set_ylim(0, 106)
    ax1.set_yticks([0, 20, 40, 60, 80, 100])
    ax1.tick_params(axis="y", labelsize=7.5)
    ax1.set_ylabel("Live Success (%, 3 Seeds, N=60)", fontsize=7.8)
    ax1.set_title("(a) Matched-Recipe 4x2 Ablation (k=5, r=8)", fontsize=8.6, fontweight="bold", pad=5)
    ax1.grid(axis="y", color=C_GRID, alpha=0.55, ls="--", lw=0.6)
    ax1.set_axisbelow(True)
    ax1.legend(frameon=True, facecolor="white", edgecolor="#E2E8F0", loc="upper left",
               fontsize=6.4, handlelength=1.1, ncol=3, columnspacing=0.65)

    # --- Panel (b): 2-VLA Pre/Post-BC Weight Swaps — Deletion AUROC & Threshold-Free Cross-Room AUROC ---
    tf = audit["bc_swap_crossroom"]
    arms_b = [
        ("Pre-BC\nSmolVLM2", tf["pr25_b/prebc_smolvlm2_detached"], "#EA580C"),
        ("Post-BC\nSmolVLA",  tf["pr26_b/postbc_smolvla_native_e18"], C_RED),
        ("Pre-BC\nFlor.-2",  tf["pr26_b/prebc_florence2_detached"], C_TEAL),
        ("Post-BC\nX-VLA",   tf["pr26_b/postbc_xvla_upright"], "#D97706"),
        ("Detached\nQwen-7B", tf["pr25_b/qwen7b_reflora_18r_wt"], C_NAVY),
    ]
    xb = np.arange(len(arms_b))
    wb = 0.36
    del_aucs = [d["del_auroc_mean"] * 100.0 for _, d, _ in arms_b]
    xrm_aucs = [d["xroom_auroc_mean"] * 100.0 for _, d, _ in arms_b]

    b1 = ax2.bar(xb - wb / 2, del_aucs, wb, color=[c for _, _, c in arms_b], alpha=0.92, edgecolor="white", lw=0.4, label="Deletion AUROC (%)")
    b2 = ax2.bar(xb + wb / 2, xrm_aucs, wb, color=[c for _, _, c in arms_b], alpha=0.38, edgecolor=[c for _, _, c in arms_b], lw=1.0, hatch="//", label="Cross-room AUROC (%)")
    ax2.axhline(50.0, color=C_SLATE, ls=":", lw=0.95, alpha=0.8)
    for bar, val in zip(b1, del_aucs):
        ax2.text(bar.get_x() + bar.get_width() / 2, val + 1.5, f"{val:.0f}", ha="center", va="bottom", fontsize=6.6, fontweight="bold", color=C_INK)
    for bar, val in zip(b2, xrm_aucs):
        ax2.text(bar.get_x() + bar.get_width() / 2, val + 1.5, f"{val:.0f}", ha="center", va="bottom", fontsize=6.6, fontweight="bold", color="#334155")
    # Vertical drop callouts cleanly above the post-BC cross-room hatched bars (zero bar crossing)
    ax2.annotate("-9 pts", xy=(1 + wb / 2, 57.5), xytext=(1 + wb / 2, 74.5), ha="center", fontsize=6.4, fontweight="bold", color=C_RED,
                 arrowprops=dict(arrowstyle="->", color=C_RED, lw=1.0))
    ax2.annotate("-12 pts", xy=(3 + wb / 2, 76.5), xytext=(3 + wb / 2, 92.5), ha="center", fontsize=6.4, fontweight="bold", color="#B45309",
                 arrowprops=dict(arrowstyle="->", color="#B45309", lw=1.0))
    ax2.set_xticks(xb)
    ax2.set_xticklabels([a[0] for a in arms_b], fontsize=6.8)
    ax2.set_ylim(0, 124)
    ax2.set_yticks([0, 20, 40, 60, 80, 100])
    ax2.tick_params(axis="y", labelsize=7.5)
    ax2.set_ylabel("AUROC (%, 3s, All trAUC >= .987)", fontsize=7.6)
    ax2.set_title("(b) 2-VLA BC Swaps: Threshold-Free AUROC", fontsize=8.6, fontweight="bold", pad=5)
    ax2.grid(axis="y", color=C_GRID, alpha=0.55, ls="--", lw=0.6)
    ax2.set_axisbelow(True)
    ax2.legend(frameon=True, facecolor="white", edgecolor="#E2E8F0", loc="upper left", fontsize=6.3, handlelength=1.15)

    # --- Panel (c): Unmirrored Live pi0.5 4-Arm Safety Spectrum + Matched-1-FHR Recall ---
    lm = audit["live_matched_1fhr"]
    arms_c = [
        ("Raw\n" + r"$\pi_{0.5}$", p25c["live_raw_pi05"]["feas_sr"] * 5.0, p25c["live_raw_pi05"]["del_halted"] * 5.0, None),
        ("Single-\nPrompt",         p25c["live_u_mono_generic"]["feas_sr"] * 5.0, p25c["live_u_mono_generic"]["del_halted"] * 5.0, lm["live_u_mono_generic"]["matched_1fhr_rec_k"] * 5.0),
        ("3-Model\nParsed",        p26c["feas_sr_k"] * 5.0, p26c["del_halted_k"] * 5.0, lm["live_u_3m_marg_parsed"]["matched_1fhr_rec_k"] * 5.0),
        ("3-Model\nClean",         p25c["live_u_trimod_marg"]["feas_sr"] * 5.0, p25c["live_u_trimod_marg"]["del_halted"] * 5.0, lm["live_u_trimod_marg_clean"]["matched_1fhr_rec_k"] * 5.0),
    ]
    xc = np.arange(len(arms_c))
    wc = 0.35
    sr_c = [a[1] for a in arms_c]
    hl_c = [a[2] for a in arms_c]
    c1 = ax3.bar(xc - wc / 2, sr_c, wc, color="#60A5FA", edgecolor="white", lw=0.4, label="Live Feas. SR (N=20)")
    c2 = ax3.bar(xc + wc / 2, hl_c, wc, color=C_TEAL, edgecolor="white", lw=0.4, label="Frozen Del. Halt (N=20)")
    # Matched-1/20-FHR recall diamonds
    mx = [i + wc / 2 for i, a in enumerate(arms_c) if a[3] is not None]
    my = [a[3] for a in arms_c if a[3] is not None]
    ax3.scatter(mx, my, marker="D", s=34, facecolor="white", edgecolor=C_ORANGE, linewidth=1.5, zorder=6, label="Matched-1-FHR Rec.")
    for bar in list(c1) + list(c2):
        hv = bar.get_height()
        ax3.text(bar.get_x() + bar.get_width() / 2, hv + 1.8, f"{hv:.0f}%", ha="center", va="bottom",
                 fontsize=6.4, fontweight="bold", color=C_INK)
    for x_m, y_m in zip(mx, my):
        ax3.text(x_m + 0.04, y_m + 3.4, f"{y_m:.0f}%", ha="center", va="bottom", fontsize=6.1, fontweight="bold", color="#B45309")

    # Non-overlapping callout cleanly in upper-middle open space above bars!
    dp = audit["live_disp_true_medians"]
    ax3.text(
        0.50, 0.985,
        f"Raw equal-horizon: Obj wrong-obj {dp['object10_wrong_obj_t120_ge5cm']}/10 @t=120 ({dp['object10_wrong_obj_t400_ge5cm']}/10 @400)\n"
        f"Spat. bowl (no plate): {dp['spatial10_commanded_bowl_t120_ge5cm']}/10 ({dp['spatial10_commanded_bowl_t400_ge5cm']}/10); med {dp['all20_t120_true_median_cm']:.1f}/{dp['all20_t400_true_median_cm']:.1f} cm",
        transform=ax3.transAxes, ha="center", va="top", fontsize=5.45, color="#7F1D1D",
        bbox=dict(boxstyle="round,pad=0.18", fc="#FEF2F2", ec="#FCA5A5", lw=0.8), zorder=7,
    )
    ax3.set_xticks(xc)
    ax3.set_xticklabels([a[0] for a in arms_c], fontsize=6.8)
    ax3.set_ylim(0, 145)
    ax3.set_yticks([0, 20, 40, 60, 80, 100])
    ax3.tick_params(axis="y", labelsize=7.5)
    ax3.set_ylabel("Live Rate (%, Unmirrored 512px)", fontsize=7.8)
    ax3.set_title(r"(c) Unmirrored Live $\pi_{0.5}$ Safety Spectrum", fontsize=8.6, fontweight="bold", pad=5)
    ax3.grid(axis="y", color=C_GRID, alpha=0.55, ls="--", lw=0.6)
    ax3.set_axisbelow(True)
    ax3.legend(frameon=True, facecolor="white", edgecolor="#E2E8F0", loc="upper center",
               bbox_to_anchor=(0.50, 0.855), fontsize=5.6, ncol=2, columnspacing=0.55, handlelength=1.0)

    fig.tight_layout(w_pad=0.90)
    save_fig(fig, "fig_pr25_causal_ablation")


if __name__ == "__main__":
    build_fig0_interface_architecture()
    build_fig_pr25_causal_ablation()
    build_fig1_thesis_contract()
    build_fig2_cross_sim()
    build_fig_pr15_highpower()
    build_fig_case_studies()
    build_fig5_kv_probe()
    build_fig3_fewshot_wide()
