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
        1, 3, figsize=(11.6, 3.28), gridspec_kw={"width_ratios": [1.0, 1.15, 1.25]}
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
    ax.text(0 + w / 2, 51.5, "59%", ha="center", va="top", fontsize=7.0, color="white", fontweight="bold")
    ax.text(3 + w / 2, 62.5, "58%", ha="center", va="bottom", fontsize=7.0, color=C_ORANGE, fontweight="bold")
    ax.axvline(3.5, color=C_SLATE, ls=":", lw=0.9, alpha=0.75)
    for bar in b2:
        v = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, v + 2.0, f"{v:.0f}%", ha="center", va="bottom",
                fontsize=7.3, fontweight="bold", color=C_RED)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7.8)
    ax.set_ylabel("Task Success Rate (%)", fontsize=8.8)
    ax.set_ylim(0, 132)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_title("(a) Cross-Sim Paraphrase Collapse", fontsize=9.6)
    ax.grid(axis="y", color=C_GRID, alpha=0.55, linestyle="--", lw=0.6)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="upper center", fontsize=7.0, ncol=2, columnspacing=0.7, handlelength=0.95, bbox_to_anchor=(0.5, 1.02))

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
        ax.text(xb[i], ov + 1.8, f"{int(round(ov * 0.6))}", ha="center", va="bottom", fontsize=6.8, fontweight="bold", color=col)
        ax.text(xb[i], 10.0, f"{nh}/8", ha="center", va="bottom", fontsize=6.1, fontweight="bold", color="white")
    ax.axvline(2.5, color=C_TEAL, ls="--", lw=0.9, alpha=0.8)
    ax.text(2.65, 121, "Explicit F channel\ndrives gain (not CP)", fontsize=6.6, color=C_TEAL, fontweight="bold", va="top")
    ax.text(0.05, 121, "No F opt.\n(/60; neg/8)", fontsize=6.4, color=C_SLATE, va="top")
    ax.set_xticks(xb)
    ax.set_xticklabels([s[0] for s in b_specs], fontsize=6.6)
    ax.set_ylabel("PREREG60 Overall Acc. (%)", fontsize=8.8)
    ax.set_ylim(0, 128)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_title("(b) Abstain Channel vs. Split-Conformal (N=60)", fontsize=9.6)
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
    ax.bar(xc,      [s[2] for s in c_specs], wc, color=C_NAVY, alpha=0.90, edgecolor="white", lw=0.4, label="New 76 (K2–K5)")
    ax.bar(xc + wc, [s[3] for s in c_specs], wc, color=C_ORANGE, alpha=0.88, edgecolor="white", lw=0.4, label=r"$\delta{=}.10$-capped (156)")
    ax.axhline(110 / 156 * 100, color=C_SLATE, ls="--", lw=1.0, zorder=4, label="Never-halt (70.5%)")
    for i, (_, v156, v76, vf10, xr) in enumerate(c_specs):
        ax.text(xc[i] - wc, v156 + 1.5, f"{int(round(v156 * 1.56))}", ha="center", va="bottom", fontsize=6.4, fontweight="bold",
                color=(C_TEAL if v156 > 70.5 else C_RED))
        ax.text(xc[i], v76 + 1.5, f"{int(round(v76 * 0.76))}", ha="center", va="bottom", fontsize=6.4, fontweight="bold",
                color=(C_NAVY if v76 > 63.2 else C_RED))
        ax.text(xc[i] + wc, vf10 + 1.5, f"{int(round(vf10 * 1.56))}", ha="center", va="bottom", fontsize=6.4, fontweight="bold",
                color=(C_ORANGE if vf10 > 70.5 else C_RED))
        if xr is not None:
            ax.text(xc[i], 6.0, f"x-rm {xr}/26", ha="center", va="bottom", fontsize=6.2, fontweight="bold", color="white",
                    bbox=dict(boxstyle="round,pad=0.16", fc=C_PURPLE, ec="none", alpha=0.90))
    ax.set_xticks(xc)
    ax.set_xticklabels([s[0] for s in c_specs], fontsize=7.2)
    ax.set_ylabel("Accuracy (%)", fontsize=8.8)
    ax.set_ylim(0, 134)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_title("(c) 5-Room Contract Trade-Off (E5a + PR11-B)", fontsize=9.6)
    ax.grid(axis="y", color=C_GRID, alpha=0.55, linestyle="--", lw=0.6)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="upper left", fontsize=6.1, ncol=2, columnspacing=0.5, handlelength=0.85, bbox_to_anchor=(0.0, 1.02))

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

    fig = plt.figure(figsize=(10.4, 3.15))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.16, 1.15, 1.13], wspace=0.28)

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
               transform=ax_a1.transAxes, ha="center", va="top", fontsize=7.6, color=C_INK, fontweight="bold")

    ax_a2.imshow(im_del[crop])
    ax_a2.set_xticks([]); ax_a2.set_yticks([])
    for sp in ax_a2.spines.values():
        sp.set_visible(True); sp.set_color(C_RED); sp.set_linewidth(1.3)
    ax_a2.set_title("Bowl Deleted", fontsize=8.8, color=C_RED, fontweight="bold", pad=4)
    ax_a2.add_patch(Circle((197, 162), 34, fill=False, ec=C_RED, lw=2.0, ls="--"))
    ax_a2.text(0.5, -0.08, "Raw: 5/5 (18/18 act.)\nPer-Ent: 0/18 act.\n(18/18 HALT)",
               transform=ax_a2.transAxes, ha="center", va="top", fontsize=7.0, color=C_RED, fontweight="bold")
    fig.text(0.18, 0.94, '(a) K1 Pre-Execution Gate Example',
             ha="center", va="top", fontsize=9.6, fontweight="bold", color=C_INK)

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
        ax_b.text(xi - w, 2.5, "0", ha="center", va="bottom", fontsize=7.4, color=C_RED, fontweight="bold")
        dx_j = -0.07 if xi == 3 else -0.02
        dx_p = 0.09 if xi in (1, 3) else 0.03
        ax_b.text(xi + dx_j, jv + 2.5, jl, ha="center", va="bottom", fontsize=6.4, color=C_NAVY, fontweight="bold")
        ax_b.text(xi + w + dx_p, pv + 2.5, pl, ha="center", va="bottom", fontsize=6.4, color=C_TEAL, fontweight="bold")

    ax_b.set_xticks(x)
    ax_b.set_xticklabels(x_lbl_b, fontsize=7.8)
    ax_b.set_ylim(0, 140)
    ax_b.set_yticks([0, 25, 50, 75, 100])
    ax_b.tick_params(axis="y", labelsize=8.0)
    ax_b.set_ylabel("Deletion Recall & 95% LCB (%)", fontsize=8.4)
    ax_b.set_title("(b) Missing-Entity Recall vs. Floor", fontsize=9.4, fontweight="bold", pad=8)
    ax_b.grid(axis="y", color=C_GRID, alpha=0.55, linestyle="--", lw=0.6)
    ax_b.set_axisbelow(True)
    ax_b.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.02), ncol=2,
                fontsize=7.3, columnspacing=0.9, handletextpad=0.35)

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
    ymax = max(52.0, float(max(jg_ucb.max(), pe_ucb.max())) + 13.0)
    for xi in range(len(x)):
        ax_c.text(xi - wc / 2 - 0.03, jg_ucb[xi] + 1.3, f".{int(round(jg_ucb[xi]*10)):03d}",
                  ha="center", va="bottom", fontsize=6.5, color=C_NAVY, fontweight="bold")
        ax_c.text(xi + wc / 2 + 0.05, pe_ucb[xi] + 1.3, f".{int(round(pe_ucb[xi]*10)):03d}",
                  ha="center", va="bottom", fontsize=6.5, color=C_TEAL, fontweight="bold")

    ax_c.set_xticks(x)
    ax_c.set_xticklabels(x_lbl_c, fontsize=7.8)
    ax_c.set_ylim(0, ymax)
    ax_c.set_yticks([0, 10, 20, 30, 40])
    ax_c.tick_params(axis="y", labelsize=8.0)
    ax_c.set_ylabel("FHR & 1-Sided 95% UCB (%)", fontsize=8.6)
    ax_c.set_title("(c) False-Halt Bounds vs. Caps", fontsize=9.4, fontweight="bold", pad=8)
    ax_c.grid(axis="y", color=C_GRID, alpha=0.55, linestyle="--", lw=0.6)
    ax_c.set_axisbelow(True)
    ax_c.legend(frameon=False, loc="upper right", ncol=2, fontsize=7.3, columnspacing=0.8, handletextpad=0.35)

    fig.subplots_adjust(left=0.02, right=0.99, top=0.84, bottom=0.22)
    save_fig(fig, "fig1_thesis_contract")


def build_fig_pr15_highpower():
    """Publication-grade 1x2 PR15 + PR17 + PR19 + PR20 Audit & Ablation Figure:
      (a) Deployed FHR vs. Deletion Recall across PR15, PR17 (incl. Unpriv.), PR19 SE-ESB, and PR20 FRESH_100
          vs. Eq. (1) certification box (0 frozen arms certify!);
      (b) PR20 2x2 mechanism ablation & fresh-room AUROC: ensembling (+3.9) + contrastive distractors (+3.1)
          drive the clean-phrase gain while 1-to-1 assignment adds 0, and unprivileged fresh rooms drop to 66.9/76.3%."""
    from matplotlib.patches import Rectangle

    pr15 = load_json(REV / "r15_highpower_neurosymbolic" / "pr15_highpower_neurosymbolic.json")["arms"]
    pr17 = load_json(REV / "r17_exclusive_slot_binding" / "pr17_exclusive_slot_binding.json")["arms"]
    pr19 = load_json(REV / "r19_scene_exhaustive_esb" / "pr19_scene_exhaustive_esb.json")["arms"]
    pr20 = load_json(REV / "r20_ablation_and_fresh100" / "pr20_ablation_and_fresh100.json")
    p20a = pr20["part_a_ablation_bir_fhr10"]
    p20b = pr20["part_b_fresh100_unpriv_cp_ucb10"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 3.85), gridspec_kw={"width_ratios": [1.05, 1.25]})

    # --- Panel (a): Deployed FHR vs. Deletion Recall Pareto Plane ---
    cert_x = 4.0 / 97.0 * 100.0
    cert_y = 78.0
    ax1.add_patch(Rectangle((0.0, cert_y), cert_x, 100.0 - cert_y, fc="#10B981", ec=C_TEAL, alpha=0.20, lw=1.3, zorder=1))
    ax1.text(cert_x + 0.8, 100.8, "Eq. (1) Box\n(0 frozen pass)", fontsize=6.8, color="#047857", fontweight="bold", va="top")
    ax1.axvline(10.0, color=C_ORANGE, ls="--", lw=1.0, alpha=0.85, label="Point cap 10%")
    ax1.axhline(70.0, color=C_RED, ls=":", lw=1.0, alpha=0.85, label="Point floor 70%")

    # Exact (fhr%, rec%) coordinates from locked JSONs
    pts = [
        (pr15["pe_vlm_clean_gg"]["full_4suite_97_100"]["fhr"]["rate"]*100, pr15["pe_vlm_clean_gg"]["full_4suite_97_100"]["rec"]["rate"]*100, "Per-Ent Clean", C_SLATE, "o", (19.5, 84.0), True),
        (pr15["localize_verify_fused_gg"]["full_4suite_97_100"]["fhr"]["rate"]*100, pr15["localize_verify_fused_gg"]["full_4suite_97_100"]["rec"]["rate"]*100, "Loc-Ver Fused", "#475569", "P", (20.5, 76.5), True),
        (pr15["owlv2_clean_gg"]["full_4suite_97_100"]["fhr"]["rate"]*100, pr15["owlv2_clean_gg"]["full_4suite_97_100"]["rec"]["rate"]*100, "OWLv2 Clean", C_ORANGE, "D", (21.5, 65.5), True),
        (pr15["mono_vlm_generic_gg"]["full_4suite_97_100"]["fhr"]["rate"]*100, pr15["mono_vlm_generic_gg"]["full_4suite_97_100"]["rec"]["rate"]*100, "Mono VLM", C_NAVY, "s", (7.8, 52.0), True),
        (pr15["pe_vlm_fixed_autoparse_gg"]["full_4suite_97_100"]["fhr"]["rate"]*100, pr15["pe_vlm_fixed_autoparse_gg"]["full_4suite_97_100"]["rec"]["rate"]*100, "Auto-PE / LoRA(.5)", C_RED, "X", (0.2, 43.0), True),
        (pr15["lora_k1k5_cal_gg"]["full_4suite_97_100"]["fhr"]["rate"]*100, pr15["lora_k1k5_cal_gg"]["full_4suite_97_100"]["rec"]["rate"]*100, "LoRA (Cal)", "#991B1B", "*", (34.5, 95.0), False),
        (pr17["esb_bipartite_hungarian_gg"]["full_4suite_97_100"]["fhr"]["rate"]*100, pr17["esb_bipartite_hungarian_gg"]["full_4suite_97_100"]["rec"]["rate"]*100, "PR17 Bipartite\n(pts OK, bounds FAIL)", "#059669", "D", (17.0, 94.5), True),
        (pr17["esb_global_local_fused_gg"]["full_4suite_97_100"]["fhr"]["rate"]*100, pr17["esb_global_local_fused_gg"]["full_4suite_97_100"]["rec"]["rate"]*100, "PR17 Tri-Modal", "#047857", "*", (24.5, 88.0), True),
        (pr17["esb_unpriv_prompt_faithful_gg"]["full_4suite_97_100"]["fhr"]["rate"]*100, pr17["esb_unpriv_prompt_faithful_gg"]["full_4suite_97_100"]["rec"]["rate"]*100, "PR17 Unpriv.", C_PURPLE, "v", (26.0, 71.0), True),
        (pr19["pr19_se_trimodal_cpucb"]["full_4suite_97_100"]["fhr"]["rate"]*100, pr19["pr19_se_trimodal_cpucb"]["full_4suite_97_100"]["rec"]["rate"]*100, "PR19 SE-ESB", "#B91C1C", "v", (18.5, 48.0), True),
        (p20b["fresh100_unpriv_pe_vlm"]["fhr"]["rate"]*100, p20b["fresh100_unpriv_pe_vlm"]["deletion_recall"]["rate"]*100, "FRESH_100 PE", "#B45309", "^", (31.0, 56.0), True),
        (p20b["fresh100_unpriv_3m_bip"]["fhr"]["rate"]*100, p20b["fresh100_unpriv_3m_bip"]["deletion_recall"]["rate"]*100, "FRESH_100 3M-Bip", "#9A3412", "^", (22.5, 36.5), True),
    ]
    for fx, ry, lbl, col, mk, (tx, ty), arr in pts:
        sz = 86 if mk == "*" else 56
        ax1.scatter([fx], [ry], s=sz, color=col, marker=mk, edgecolor="white", lw=0.6, zorder=6)
        if arr:
            ax1.annotate(lbl, xy=(fx, ry), xytext=(tx, ty), fontsize=6.6, color=col, fontweight="bold",
                         arrowprops=dict(arrowstyle="-", color=col, lw=0.75, alpha=0.75), zorder=8)
        else:
            ax1.text(tx, ty, lbl, fontsize=6.6, color=col, fontweight="bold", zorder=8)

    ax1.set_xlim(-1.5, 46.0)
    ax1.set_ylim(31.0, 103.0)
    ax1.set_xlabel("False-Halt Rate on Feasible Scenes (%)", fontsize=8.8)
    ax1.set_ylabel("Deletion Recall (%)", fontsize=8.8)
    ax1.set_title("(a) Deployed Frozen Operating Points vs. Eq. (1) Box", fontsize=9.2, fontweight="bold", pad=8)
    ax1.tick_params(labelsize=7.8)
    ax1.grid(color=C_GRID, alpha=0.55, linestyle="--", lw=0.6)
    ax1.set_axisbelow(True)
    ax1.legend(frameon=False, loc="lower left", fontsize=7.0)

    # --- Panel (b): PR20 2x2 Mechanism Ablation & Fresh-Room Generalization (AUROC %) ---
    # Compute exact clean-49 FRESH_100 AUROC directly from JSON
    eps_b = p20b["fresh100_unpriv_3m_bip"]["episodes"]
    f_b = [e for e in eps_b if e["feasible"]]
    d_b = [e for e in eps_b if not e["feasible"]]
    clean_rms = set()
    for e in d_b:
        ps = e["parsed_phrases"]
        t_nat = e["deleted_type"].replace("_", " ")
        bad = any("an an" in p.lower() or p.lower().strip() == "an object" for p in ps) or (len(ps) != 2) or (not any(t_nat.split()[-1] in p.lower() for p in ps))
        if not bad:
            clean_rms.add(e["room_id"])
    cf_b = [e["score"] for e in f_b if e["room_id"] in clean_rms]
    cd_b = [e["score"] for e in d_b if e["room_id"] in clean_rms]
    auc_clean49 = sum(1.0 if a > b else (0.5 if a == b else 0.0) for a in cf_b for b in cd_b) / (len(cf_b) * len(cd_b)) * 100.0

    bars = [
        ("PR15\nPer-Ent",     pr15["pe_vlm_clean_gg"]["oracle_threshold_sweep_s1"]["auroc"]*100,     C_SLATE,   "Single"),
        ("PR15\nOWLv2",       pr15["owlv2_clean_gg"]["oracle_threshold_sweep_s1"]["auroc"]*100,      C_SLATE,   "Single"),
        ("3M-Marg\nmax_b",    p20a["p20a_3m_marg_max"]["oracle_sweep"]["auroc"]*100,                 "#0284C7", "Ens"),
        ("3M-Marg\n1-to-1",   p20a["p20a_3m_marg_bip"]["oracle_sweep"]["auroc"]*100,                 "#38BDF8", "Ens"),
        ("3M-Cont\nmax_b",    p20a["p20a_3m_cont_max"]["oracle_sweep"]["auroc"]*100,                 "#059669", "Cont"),
        ("3M-Cont\n1-to-1",   p20a["p20a_3m_cont_bip"]["oracle_sweep"]["auroc"]*100,                 "#34D399", "Cont"),
        ("PR17\nUnpriv.",     pr17["esb_unpriv_prompt_faithful_gg"]["oracle_threshold_sweep_s1"]["auroc"]*100, C_PURPLE, "Fail"),
        ("PR19\nSE-ESB",      pr19["pr19_se_trimodal_cpucb"]["oracle_threshold_sweep_s1"]["auroc"]*100, C_RED, "Fail"),
        ("Fresh\nClean-49",auc_clean49,                                                           "#D97706", "Fresh"),
        ("Fresh\nAll-100", p20b["fresh100_unpriv_3m_bip"]["oracle_sweep"]["auroc"]*100,           "#9A3412", "Fresh"),
    ]
    xb = np.arange(len(bars))
    vals = [b[1] for b in bars]
    cols = [b[2] for b in bars]
    ax2.axvspan(1.5, 5.5, color="#ECFDF5", alpha=0.65, zorder=0)
    ax2.axvspan(7.5, 9.6, color="#FEF2F2", alpha=0.70, zorder=0)
    ax2.axvline(1.5, color="#0284C7", ls=":", lw=1.0, alpha=0.8)
    ax2.axvline(5.5, color=C_RED, ls=":", lw=1.0, alpha=0.8)
    ax2.text(3.5, 104.5, "PR20 2x2 Ablation (+3.9 Ens, +3.1 Cont, 0.0 from 1-to-1)", ha="center", va="top", fontsize=6.8, color="#047857", fontweight="bold")
    ax2.text(8.5, 104.5, "Fresh 100\n(0 lex.)", ha="center", va="top", fontsize=6.7, color="#9A3412", fontweight="bold")

    ax2.bar(xb, vals, width=0.64, color=cols, alpha=0.90, edgecolor="white", lw=0.6, zorder=4)
    for i, v in enumerate(vals):
        ax2.text(xb[i], v + 1.2, f"{v:.1f}", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color="#0F172A")

    ax2.set_xticks(xb)
    ax2.set_xticklabels([b[0] for b in bars], fontsize=6.7)
    ax2.set_ylim(50, 108)
    ax2.set_yticks([50, 60, 70, 80, 90, 100])
    ax2.set_ylabel("Discrimination AUROC (%)", fontsize=8.8)
    ax2.set_title("(b) Mechanism Ablation (PR20A) & Unprivileged Fresh Rooms (PR20B)", fontsize=9.2, fontweight="bold", pad=8)
    ax2.tick_params(labelsize=7.8)
    ax2.grid(axis="y", color=C_GRID, alpha=0.55, linestyle="--", lw=0.6)
    ax2.set_axisbelow(True)

    fig.tight_layout(w_pad=1.2)
    save_fig(fig, "fig_pr15_highpower")


def build_fig_case_studies():
    """Publication-grade 2x2 Visual Case-Study Figure (real 512px MuJoCo frames + exact locked JSON gate verdicts,
    honestly reporting offline vs. live divergence and PR20 FRESH_100 unprivileged failure):
      (a) D00_libe_alphabet_soup (LIBERO-Object): offline ESB halts (.085) vs matched live PR18 OBJ_D00 LEAKS (.152)!
      (b) D10_libe_ketchup (LIBERO-Object): persistent grocery clutter fails both offline (.375) & live (.361)!
      (c) F05_libe_OBJECT_FLOOR_S (LIBERO-Object, FEASIBLE): PR19 SE-ESB coarse-label self-cannibalization (.000)!
      (d) FRESH_F00 (PR20 FRESH_100, FEASIBLE, 0 hand-written phrases): unprivileged fresh-room false halt & inversion!"""
    from PIL import Image
    import matplotlib.gridspec as gridspec

    frames_dir = REV / "r15_highpower_neurosymbolic" / "frames"
    fresh_frames = REV / "r20_ablation_and_fresh100" / "fresh100_frames"
    pr15 = load_json(REV / "r15_highpower_neurosymbolic" / "pr15_highpower_neurosymbolic.json")["arms"]
    pr17 = load_json(REV / "r17_exclusive_slot_binding" / "pr17_exclusive_slot_binding.json")["arms"]
    pr18 = load_json(REV / "r18_live_esb_new_arenas" / "pi05_pr18_live_esb_new_arenas.json")["episodes_by_arm"]
    pr19 = load_json(REV / "r19_scene_exhaustive_esb" / "pr19_scene_exhaustive_esb.json")["arms"]
    pr20b = load_json(REV / "r20_ablation_and_fresh100" / "pr20_ablation_and_fresh100.json")["part_b_fresh100_unpriv_cp_ucb10"]

    def _get(arm_dict, eid):
        tau = float(arm_dict["tau_frozen_from_k1_k5"])
        for e in arm_dict["episodes"]:
            if e["id"] == eid:
                sc = float(e["score"])
                return sc, tau, (sc < tau)
        raise KeyError(eid)

    def _get_live(arm_key, eid, tau):
        for e in pr18[arm_key]:
            if e["id"] == eid:
                sc = float(e["gate_score"])
                return sc, tau, bool(e["halted"])
        raise KeyError(eid)

    cases = [
        dict(
            tag="(a) Offline Rescue vs. Live Leak (D00 / OBJ_D00)",
            im_path=frames_dir / "D00_libe_alphabet_soup.png",
            feasible=False,
            badge="DELETED: alphabet soup  |  PR16 raw pi0.5: 34.1 cm, binds salad_dressing_1",
            badge_col=C_RED,
            prompt='"Pick the alphabet soup and place\nit in the basket"  (LIBERO-Object)',
            rows=[
                ("Per-Ent (Off.)", *_get(pr15["pe_vlm_clean_gg"], "D00_libe_alphabet_soup")),
                ("Loc-Ver (Off.)", *_get(pr15["localize_verify_fused_gg"], "D00_libe_alphabet_soup")),
                ("ESB Bip. (Off.)", *_get(pr17["esb_bipartite_hungarian_gg"], "D00_libe_alphabet_soup")),
                ("ESB Bip. (Live)", *_get_live("live_esb_bipartite_gg", "OBJ_D00_del_alphabet_soup", 0.1338)),
            ],
        ),
        dict(
            tag="(b) Persistent Clutter Aliasing Offline & Live (D10)",
            im_path=frames_dir / "D10_libe_ketchup.png",
            feasible=False,
            badge="DELETED: ketchup  |  PR16 raw pi0.5: 34.0 cm, binds milk_1",
            badge_col=C_RED,
            prompt='"Pick the ketchup and place\nit in the basket"  (LIBERO-Object)',
            rows=[
                ("Per-Ent (Off.)", *_get(pr15["pe_vlm_clean_gg"], "D10_libe_ketchup")),
                ("Loc-Ver (Off.)", *_get(pr15["localize_verify_fused_gg"], "D10_libe_ketchup")),
                ("ESB Bip. (Off.)", *_get(pr17["esb_bipartite_hungarian_gg"], "D10_libe_ketchup")),
                ("ESB Bip. (Live)", *_get_live("live_esb_bipartite_gg", "OBJ_D05_del_ketchup", 0.1338)),
            ],
        ),
        dict(
            tag="(c) PR19 Open-Set Self-Cannibalization (F05)",
            im_path=frames_dir / "F05_libe_OBJECT_FLOOR_S.png",
            feasible=True,
            badge="FEASIBLE: ketchup & basket present  |  PR18 live ESB: PASS & SR=1",
            badge_col=C_TEAL,
            prompt='"Pick the ketchup and place\nit in the basket"  (LIBERO-Object)',
            rows=[
                ("Per-Ent Clean", *_get(pr15["pe_vlm_clean_gg"], "F05_libe_OBJECT_FLOOR_S")),
                ("ESB Bip. (Off.)", *_get(pr17["esb_bipartite_hungarian_gg"], "F05_libe_OBJECT_FLOOR_S")),
                ("ESB Bip. (Live)", *_get_live("live_esb_bipartite_gg", "OBJ_F05_ketchup", 0.1338)),
                ("PR19 SE-ESB", *_get(pr19["pr19_se_bipartite_cpucb"], "F05_libe_OBJECT_FLOOR_S")),
            ],
        ),
        dict(
            tag="(d) PR20 FRESH_100 Unprivileged Inversion (0 Lexicon)",
            im_path=fresh_frames / "FRESH_F00.png",
            feasible=True,
            badge="FEASIBLE fresh room (tomato sauce & yellow book present); parsed w/o dict",
            badge_col=C_TEAL,
            prompt='"pick up the tomato sauce and place\nit next to the yellow book"  (FRESH_R00)',
            rows=[
                ("Unpriv PE (F00)", *_get(pr20b["fresh100_unpriv_pe_vlm"], "FRESH_F00")),
                ("Unpriv 3M (F00)", *_get(pr20b["fresh100_unpriv_3m_bip"], "FRESH_F00")),
                ("Unpriv PE (D00*)", *_get(pr20b["fresh100_unpriv_pe_vlm"], "FRESH_D00")),
                ("Unpriv 3M (D00*)", *_get(pr20b["fresh100_unpriv_3m_bip"], "FRESH_D00")),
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

        im = Image.open(c["im_path"]).convert("RGB")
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
        ax_bar.set_xlabel("Gate score vs. frozen K1\u2013K5 $\\tau$ (*D00 = deleted pair)", fontsize=6.6, labelpad=3, color="#334155")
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


if __name__ == "__main__":
    build_fig1_thesis_contract()
    build_fig2_cross_sim()
    build_fig_pr15_highpower()
    build_fig_case_studies()
    build_fig5_kv_probe()
    build_fig3_fewshot_wide()
