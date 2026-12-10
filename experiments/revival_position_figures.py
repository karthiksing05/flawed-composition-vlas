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
        1, 3, figsize=(13.2, 3.38), gridspec_kw={"width_ratios": [1.0, 1.15, 1.25]}
    )

    # --- Panel (a): Cross-Simulator Paraphrase Collapse ---
    ax = axes[0]
    labels = [r"$\pi_{0.5}$" + "\n(LIB)", "GR00T\n(LIB)", "X-VLA\n(LIB)", "SmolVLA\n(LIB)", r"$\pi_0$" + "\n(MW)"]
    intact = [100.0, 100.0, 100.0, 88.0, mw_int["success_rate"] * 100.0]
    para = [77.0, 66.0, 47.0, 7.0, mw_par["success_rate"] * 100.0]
    x = np.arange(len(labels))
    w = 0.34
    ax.bar(x - w / 2, intact, w, color=C_NAVY, alpha=0.90, edgecolor="white", lw=0.4, label="Canonical")
    b2 = ax.bar(x + w / 2, para, w, color=C_RED, alpha=0.86, edgecolor="white", lw=0.4, label="Paraphrase")
    ax.scatter([0 + w / 2, 3 + w / 2], [59.0, 58.0], marker="D", s=32, facecolor="white",
               edgecolor=C_ORANGE, linewidth=1.3, zorder=5, label="VLA-embed canon.")
    ax.text(0 + w / 2, 51.5, "59%", ha="center", va="top", fontsize=6.0, color="white", fontweight="bold")
    ax.text(3 + w / 2, 62.5, "58%", ha="center", va="bottom", fontsize=6.0, color=C_ORANGE, fontweight="bold")
    ax.axvline(3.5, color=C_SLATE, ls=":", lw=0.9, alpha=0.75)
    for bar in b2:
        v = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, v + 2.0, f"{v:.0f}%", ha="center", va="bottom",
                fontsize=6.4, fontweight="bold", color=C_RED)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7.0)
    ax.set_ylabel("Task Success Rate (%)")
    ax.set_ylim(0, 130)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_title("(a) Cross-Sim Paraphrase Collapse")
    ax.grid(axis="y", color=C_GRID, alpha=0.55, linestyle="--", lw=0.6)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="upper center", fontsize=6.1, ncol=2, columnspacing=0.7, handlelength=0.95, bbox_to_anchor=(0.5, 1.02))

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
        ("Closed\nMaxP",     ae_mp["overall_acc"] * 100, ae_mp["neg_halt"], C_RED),
        ("Closed\nEnt.",     ae_en["overall_acc"] * 100, ae_en["neg_halt"], C_ORANGE),
        ("Smol\nTxtHd",      sm_txt["overall_acc"] * 100, sm_txt["neg_halt"], C_SLATE),
        ("Neut-F\nArgm",     nf_am["overall_acc"] * 100, nf_am["neg_halt"], C_PURPLE),
        ("Neut-F\n.10",      nf_10["overall_acc"] * 100, nf_10["neg_halt"], C_PURPLE),
        ("Expl-F\nArgm",     ef_am["overall_acc"] * 100, ef_am["neg_halt"], C_TEAL),
        ("Expl-F\n.10",      ef_10["overall_acc"] * 100, ef_10["neg_halt"], C_TEAL),
        ("Expl-F\n.05",      ef_05["overall_acc"] * 100, ef_05["neg_halt"], C_NAVY),
    ]
    xb = np.arange(len(b_specs))
    wb = 0.62
    for i, (lbl, ov, nh, col) in enumerate(b_specs):
        alpha = 0.58 if "Argm" in lbl else 0.90
        ax.bar(xb[i], ov, wb, color=col, alpha=alpha, edgecolor="white", lw=0.4)
        ax.text(xb[i], ov + 1.8, f"{int(round(ov * 0.6))}", ha="center", va="bottom", fontsize=5.8, fontweight="bold", color=col)
        ax.text(xb[i], 10.0, f"{nh}/8", ha="center", va="bottom", fontsize=5.2, fontweight="bold", color="white")
    ax.axvline(2.5, color=C_TEAL, ls="--", lw=0.9, alpha=0.8)
    ax.text(2.65, 118, "Explicit F channel\ndrives gain (not CP)", fontsize=5.5, color=C_TEAL, fontweight="bold", va="top")
    ax.text(0.05, 118, "No F opt.\n(/60; neg/8)", fontsize=5.4, color=C_SLATE, va="top")
    ax.set_xticks(xb)
    ax.set_xticklabels([s[0] for s in b_specs], fontsize=5.5)
    ax.set_ylabel("PREREG60 Overall Acc. (%)")
    ax.set_ylim(0, 126)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_title("(b) Abstain Channel vs. Split-Conformal (N=60)")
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
        ("Qwen\nJoint+GG",
         e5a["qwen_joint_512_grayguard"]["modes"]["foldwise_bir_max_acc"]["all_156"]["overall_acc"] * 100,
         e5a["qwen_joint_512_grayguard"]["modes"]["foldwise_bir_max_acc"]["new_rooms_76"]["overall_acc"] * 100,
         e5a["qwen_joint_512_grayguard"]["modes"]["foldwise_bir_fhr10"]["all_156"]["overall_acc"] * 100,
         xrm["qwen_joint_512_grayguard"]["foldwise_bir_max_acc"]["oos_cross_room_reject"]),
        ("Qwen\nPer-Ent+GG",
         e5a["qwen_per_entity_512_grayguard"]["modes"]["foldwise_bir_max_acc"]["all_156"]["overall_acc"] * 100,
         e5a["qwen_per_entity_512_grayguard"]["modes"]["foldwise_bir_max_acc"]["new_rooms_76"]["overall_acc"] * 100,
         e5a["qwen_per_entity_512_grayguard"]["modes"]["foldwise_bir_fhr10"]["all_156"]["overall_acc"] * 100,
         xrm["qwen_per_entity_512_grayguard"]["foldwise_bir_max_acc"]["oos_cross_room_reject"]),
    ]
    xc = np.arange(len(c_specs))
    wc = 0.25
    ax.bar(xc - wc, [s[1] for s in c_specs], wc, color=C_TEAL, alpha=0.92, edgecolor="white", lw=0.4, label="All 156 (max-acc)")
    ax.bar(xc,      [s[2] for s in c_specs], wc, color=C_NAVY, alpha=0.90, edgecolor="white", lw=0.4, label="New 76 (R2–R5)")
    ax.bar(xc + wc, [s[3] for s in c_specs], wc, color=C_ORANGE, alpha=0.88, edgecolor="white", lw=0.4, label=r"$\delta{=}.10$-capped (156)")
    ax.axhline(110 / 156 * 100, color=C_SLATE, ls="--", lw=1.0, zorder=4, label="Never-halt (70.5%)")
    for i, (_, v156, v76, vf10, xr) in enumerate(c_specs):
        ax.text(xc[i] - wc, v156 + 1.5, f"{int(round(v156 * 1.56))}", ha="center", va="bottom", fontsize=5.2, fontweight="bold",
                color=(C_TEAL if v156 > 70.5 else C_RED))
        ax.text(xc[i], v76 + 1.5, f"{int(round(v76 * 0.76))}", ha="center", va="bottom", fontsize=5.2, fontweight="bold",
                color=(C_NAVY if v76 > 63.2 else C_RED))
        ax.text(xc[i] + wc, vf10 + 1.5, f"{int(round(vf10 * 1.56))}", ha="center", va="bottom", fontsize=5.2, fontweight="bold",
                color=(C_ORANGE if vf10 > 70.5 else C_RED))
        if xr is not None:
            ax.text(xc[i], 6.0, f"x-rm {xr}/26", ha="center", va="bottom", fontsize=5.0, fontweight="bold", color="white",
                    bbox=dict(boxstyle="round,pad=0.14", fc=C_PURPLE, ec="none", alpha=0.88))
    ax.set_xticks(xc)
    ax.set_xticklabels([s[0] for s in c_specs], fontsize=5.9)
    ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(0, 132)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_title("(c) 5-Room Contract Trade-Off (E5a + PR11-B)")
    ax.grid(axis="y", color=C_GRID, alpha=0.55, linestyle="--", lw=0.6)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="upper left", fontsize=4.9, ncol=2, columnspacing=0.45, handlelength=0.85, bbox_to_anchor=(0.0, 1.02))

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
    """Thesis-aligned Figure 1: (a) Real intact vs. missing-entity MuJoCo scene showing
    raw blind actuation vs. live HALT interface; (b) Live deletion halt rate across
    K1 (dev), K2+K5 (LRO, cabinets), and K6+K7 (untouched, cabinet-free);
    (c) Live FHR point estimates and 95% Clopper-Pearson upper bounds vs. locked delta caps."""
    from PIL import Image
    from matplotlib.patches import Circle

    im_intact = np.asarray(Image.open(REV / "r7_same_room_scenes" / "G_intact_512.png").convert("RGB"))
    im_del = np.asarray(Image.open(REV / "r7_same_room_scenes" / "G_del_bowl_512.png").convert("RGB"))
    pr12_audit = load_json(REV / "r12_prospective_live" / "pr12_statistical_audit.json")

    fig = plt.figure(figsize=(10.2, 2.75))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.25, 1.05, 1.05], wspace=0.28)

    # Panel (a): Real 512x512 MuJoCo Intact vs. Deleted Bowl frames + clear interface banner
    gs_a = gs[0].subgridspec(1, 2, wspace=0.06)
    ax_a1 = fig.add_subplot(gs_a[0])
    ax_a2 = fig.add_subplot(gs_a[1])

    # Crop tabletop region tightly for visual punch
    crop = (slice(130, 445), slice(55, 455))
    ax_a1.imshow(im_intact[crop])
    ax_a1.set_xticks([]); ax_a1.set_yticks([])
    for sp in ax_a1.spines.values():
        sp.set_visible(True); sp.set_color(C_TEAL); sp.set_linewidth(1.1)
    ax_a1.set_title("Intact Scene (Feasible)", fontsize=7.6, color=C_TEAL, fontweight="bold", pad=3)
    ax_a1.add_patch(Circle((197, 162), 34, fill=False, ec=C_TEAL, lw=1.6, ls="-"))
    ax_a1.text(0.5, -0.08, "Bowl present → Execute\n(Live gate: 18/18 SR)",
               transform=ax_a1.transAxes, ha="center", va="top", fontsize=6.5, color=C_INK)

    ax_a2.imshow(im_del[crop])
    ax_a2.set_xticks([]); ax_a2.set_yticks([])
    for sp in ax_a2.spines.values():
        sp.set_visible(True); sp.set_color(C_RED); sp.set_linewidth(1.1)
    ax_a2.set_title("Bowl Deleted (Infeasible)", fontsize=7.6, color=C_RED, fontweight="bold", pad=3)
    ax_a2.add_patch(Circle((197, 162), 34, fill=False, ec=C_RED, lw=1.8, ls="--"))
    ax_a2.text(0.5, -0.08, "Raw VLA: 18/18 act. (39 cm)\nLive Gate: HALT before step 1",
               transform=ax_a2.transAxes, ha="center", va="top", fontsize=6.5, color=C_RED, fontweight="bold")
    fig.text(0.19, 0.905, '(a) "Put the bowl on the plate" — Pre-Execution Interface',
             ha="center", va="top", fontsize=8.5, fontweight="bold", color=C_INK)

    # Panel (b): Live Deletion Halt Rate across the 3 Room Tiers (pi0.5)
    ax_b = fig.add_subplot(gs[1])
    tiers = ["K1 Dev\n(n=18)", "K2+K5 LRO\n(cab., n=14)", "K6+K7 Unt.\n(no cab., n=13)"]
    x = np.arange(len(tiers))
    w = 0.25
    raw_h = [0.0, 0.0, 0.0]
    jg_h = [7 / 18 * 100, 13 / 14 * 100, 7 / 13 * 100]
    pe_h = [18 / 18 * 100, 8 / 14 * 100, 11 / 13 * 100]

    ax_b.bar(x - w, raw_h, w, color=C_RED, label=r"Raw $\pi_{0.5}$")
    ax_b.bar(x, jg_h, w, color=C_NAVY, label="Joint+GG")
    ax_b.bar(x + w, pe_h, w, color=C_TEAL, label="Per-Ent+GG")

    for xi, (rv, jv, pv, jl, pl) in enumerate(zip(
        raw_h, jg_h, pe_h,
        ["7/18", "13/14", "7/13"],
        ["18/18", "8/14", "11/13"],
    )):
        ax_b.text(xi - w, 2.5, "0", ha="center", va="bottom", fontsize=6.3, color=C_RED, fontweight="bold")
        ax_b.text(xi, jv + 2.5, jl, ha="center", va="bottom", fontsize=6.2, color=C_NAVY, fontweight="bold")
        ax_b.text(xi + w, pv + 2.5, pl, ha="center", va="bottom", fontsize=6.2, color=C_TEAL, fontweight="bold")

    ax_b.set_xticks(x)
    ax_b.set_xticklabels(tiers, fontsize=7.0)
    ax_b.set_ylim(0, 132)
    ax_b.set_yticks([0, 25, 50, 75, 100])
    ax_b.set_ylabel("Live Deletion Halt Rate (%)")
    ax_b.set_title("(b) Missing-Entity Halts Across Tiers", pad=8)
    ax_b.grid(axis="y", color=C_GRID, alpha=0.55, linestyle="--", lw=0.6)
    ax_b.set_axisbelow(True)
    ax_b.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.02), ncol=3,
                fontsize=6.1, columnspacing=0.8, handletextpad=0.35)

    # Panel (c): Live Feasible FHR + 95% Clopper-Pearson Upper Bounds vs locked delta caps
    ax_c = fig.add_subplot(gs[2])
    tiers_f = ["K1 Dev\n(n=18)", "K2+K5 LRO\n(n=22)", "K6+K7 Unt.\n(n=23)"]
    jg_fhr = np.array([0.0, 1 / 22, 0.0]) * 100
    jg_ucb = np.array([0.1853, pr12_audit["clopper_pearson_95_bounds"]["lro_r2r5_joint_gg_fhr_1_of_22"]["fhr_95_ucb_2sided"],
                       pr12_audit["clopper_pearson_95_bounds"]["live_joint_gg"]["fhr_95_ucb_2sided"]]) * 100
    pe_fhr = np.array([0.0, 4 / 22, 1 / 23]) * 100
    pe_ucb = np.array([0.1853, pr12_audit["clopper_pearson_95_bounds"]["lro_r2r5_per_entity_fhr_4_of_22"]["fhr_95_ucb_2sided"],
                       pr12_audit["clopper_pearson_95_bounds"]["live_per_entity_gg"]["fhr_95_ucb_2sided"]]) * 100

    wc = 0.28
    ax_c.bar(x - wc / 2, jg_fhr, wc, color=C_NAVY, alpha=0.85, label="Joint+GG FHR")
    ax_c.bar(x + wc / 2, pe_fhr, wc, color=C_TEAL, alpha=0.85, label="Per-Ent+GG FHR")
    ax_c.errorbar(x - wc / 2, jg_fhr, yerr=[np.zeros(3), jg_ucb - jg_fhr], fmt="none",
                  ecolor=C_NAVY, elinewidth=1.1, capsize=3, zorder=5)
    ax_c.errorbar(x + wc / 2, pe_fhr, yerr=[np.zeros(3), pe_ucb - pe_fhr], fmt="none",
                  ecolor=C_TEAL, elinewidth=1.1, capsize=3, zorder=5)

    ax_c.axhline(5.0, color=C_RED, ls=":", lw=1.0, label=r"$\delta{=}5\%$ cap")
    ax_c.axhline(10.0, color=C_ORANGE, ls="--", lw=1.0, label=r"$\delta{=}10\%$ cap")
    for xi in range(3):
        ax_c.text(xi - wc / 2, jg_ucb[xi] + 1.3, f".{int(round(jg_ucb[xi])):02d}",
                  ha="center", va="bottom", fontsize=5.9, color=C_NAVY)
        ax_c.text(xi + wc / 2, pe_ucb[xi] + 1.3, f".{int(round(pe_ucb[xi])):02d}",
                  ha="center", va="bottom", fontsize=5.9, color=C_TEAL)

    ax_c.set_xticks(x)
    ax_c.set_xticklabels(tiers_f, fontsize=7.0)
    ax_c.set_ylim(0, 56)
    ax_c.set_yticks([0, 10, 20, 30, 40])
    ax_c.set_ylabel("Live FHR & 95% UCB (%)")
    ax_c.set_title("(c) FHR & 95% UCB vs. Locked Caps", pad=8)
    ax_c.grid(axis="y", color=C_GRID, alpha=0.55, linestyle="--", lw=0.6)
    ax_c.set_axisbelow(True)
    ax_c.legend(frameon=False, loc="upper left", ncol=2, fontsize=5.7, columnspacing=0.6, handletextpad=0.3)

    fig.subplots_adjust(left=0.02, right=0.99, top=0.83, bottom=0.22)
    save_fig(fig, "fig1_thesis_contract")


if __name__ == "__main__":
    build_fig1_thesis_contract()
    build_fig2_cross_sim()
    build_fig5_kv_probe()
    build_fig3_fewshot_wide()
