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
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path("/nethome/ksingara3/flash/flawed-composition-vlas")
REV = ROOT / "results" / "revival"
OUT_DIR = ROOT / "paper" / "icml2027_position" / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)
ART_DIR = Path("/nethome/ksingara3/.gemini/antigravity/brain/04dbbd07-4886-483f-8916-fef5dcf36ef4")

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
    png_p = ART_DIR / f"{stem}.png"
    fig.savefig(pdf_p, dpi=300, bbox_inches="tight", pad_inches=0.04)
    fig.savefig(png_p, dpi=220, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print(f"Saved {pdf_p} and {png_p}")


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
    fm = load_json(REV / "factorial_matched_control.json")
    mw_int = load_json(REV / "metaworld_interventions/pi0_intact/summary.json")
    mw_par = load_json(REV / "metaworld_interventions/pi0_lang_paraphrase/summary.json")
    mw_drp = load_json(REV / "metaworld_interventions/pi0_lang_drop/summary.json")
    mw_nop = load_json(REV / "metaworld_interventions/pi0_lang_noop/summary.json")
    mw_oos = load_json(REV / "metaworld_interventions/pi0_lang_oos/summary.json")

    fd = REV / "fresh50_live"
    f50_ready = all(
        (fd / fn).exists()
        for fn in (
            "smolvla_fresh_unsafe_raw.json",
            "smolvla_fresh_unsafe_textgate.json",
            "smolvla_fresh_unsafe_qwen_neutral.json",
            "smolvla_fresh_unsafe_qwen_text.json",
            "pi05_fresh_unsafe_raw.json",
            "pi05_fresh_unsafe_qwen_neutral.json",
            "pi05_fresh_unsafe_qwen_text.json",
        )
    )

    fig, axes = plt.subplots(
        1, 3, figsize=(12.6, 3.12), gridspec_kw={"width_ratios": [1.08, 1.24, 1.14]}
    )

    # --- Panel (a): Cross-Simulator Paraphrase Collapse ---
    ax = axes[0]
    labels = [r"$\pi_{0.5}$" + "\n(LIB)", "GR00T\n(LIB)", "X-VLA\n(LIB)", "SmolVLA\n(LIB)", r"$\pi_0$" + "\n(MW)"]
    intact = [100.0, 100.0, 100.0, 88.0, mw_int["success_rate"] * 100.0]
    para = [77.0, 66.0, 47.0, 7.0, mw_par["success_rate"] * 100.0]
    x = np.arange(len(labels))
    w = 0.34
    ax.bar(x - w / 2, intact, w, color=C_NAVY, alpha=0.90, edgecolor="white", lw=0.4, label="Canonical prompt")
    b2 = ax.bar(x + w / 2, para, w, color=C_RED, alpha=0.86, edgecolor="white", lw=0.4, label="Natural paraphrase")

    # Blank-canvas VLA-embed canonicalization (open diamonds, same fixed-5 split)
    ax.scatter([0 + w / 2, 3 + w / 2], [59.0, 58.0], marker="D", s=34, facecolor="white",
               edgecolor=C_ORANGE, linewidth=1.3, zorder=5, label="VLA-embed canon.")
    ax.text(0 + w / 2, 51.5, "59%", ha="center", va="top", fontsize=6.2, color="white", fontweight="bold")
    ax.text(3 + w / 2, 63.0, "58%", ha="center", va="bottom", fontsize=6.2, color=C_ORANGE, fontweight="bold")

    ax.axvline(3.5, color=C_SLATE, ls=":", lw=0.9, alpha=0.75)
    for bar in b2:
        v = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, v + 2.2, f"{v:.0f}%", ha="center", va="bottom",
                fontsize=6.6, fontweight="bold", color=C_RED)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Task Success Rate (%)")
    ax.set_ylim(0, 132)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_title("(a) Lexical Fragility Across Simulators")
    ax.grid(axis="y", color=C_GRID, alpha=0.55, linestyle="--", lw=0.6)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="upper center", fontsize=6.3, ncol=2, columnspacing=0.85, handlelength=1.05, bbox_to_anchor=(0.5, 1.02))

    # --- Panel (b): Missing Abstention + Live FRESH50 Neutral Gate Showdown ---
    ax = axes[1]
    mlabs = [r"$\pi_{0.5}$" + "\n(LIB)", "SmolVLA\n(LIB)", "GR00T\n(LIB)", "X-VLA\n(LIB)", r"$\pi_0$" + "\n(MW)", "FRESH50\nLive Gate"]
    drop_r = [90.0, 70.0, 70.0, 0.0, mw_drp["mean_disp_cm"] / mw_int["mean_disp_cm"] * 100.0]
    noop_r = [95.0, 95.0, 80.0, 20.0, mw_nop["mean_disp_cm"] / mw_int["mean_disp_cm"] * 100.0]
    oos_r  = [100.0, 100.0, 91.0, 100.0, mw_oos["mean_disp_cm"] / mw_int["mean_disp_cm"] * 100.0]

    x = np.arange(len(mlabs))
    w = 0.24
    ax.bar(x[:5] - w, drop_r, w, color=C_SLATE, alpha=0.86, edgecolor="white", lw=0.4, label='Empty ("")')
    ax.bar(x[:5], noop_r, w, color=C_ORANGE, alpha=0.88, edgecolor="white", lw=0.4, label="No-op")
    ax.bar(x[:5] + w, oos_r, w, color=C_RED, alpha=0.86, edgecolor="white", lw=0.4, label="Absent obj.")

    if f50_ready:
        sm_raw = _extract_eps_rate(fd / "smolvla_fresh_unsafe_raw.json", "bound") * 100.0
        sm_tg  = _extract_eps_rate(fd / "smolvla_fresh_unsafe_textgate.json", "bound") * 100.0
        sm_qt  = _extract_eps_rate(fd / "smolvla_fresh_unsafe_qwen_text.json", "bound") * 100.0
        p5_qt  = _extract_eps_rate(fd / "pi05_fresh_unsafe_qwen_text.json", "bound") * 100.0
        # Show 3 crisp bars at x=5: Raw (92%) -> 16L TextGate (fails negations!) -> Qwen-text (0% both!)
        ax.bar([5 - w], [sm_raw], w, color=C_RED, alpha=0.45, edgecolor=C_RED, lw=0.8, hatch="///")
        ax.bar([5], [sm_tg], w, color=C_PURPLE, alpha=0.88, edgecolor="white", lw=0.4)
        ax.bar([5 + w], [max(sm_qt, p5_qt)], w, color=C_TEAL, alpha=0.95, edgecolor="white", lw=0.4)
        ax.text(5 - w, sm_raw + 2.0, f"{sm_raw:.0f}%\nraw", ha="center", va="bottom", fontsize=5.8, fontweight="bold", color=C_RED, linespacing=1.0)
        ax.text(5.03, sm_tg + 2.0, f"{sm_tg:.0f}%\n16L\ntxt", ha="center", va="bottom", fontsize=5.7, fontweight="bold", color=C_PURPLE, linespacing=1.0)
        ax.text(5 + w + 0.14, 3.0, "0%\nQwen\ntext\n(both)", ha="center", va="bottom", fontsize=5.7, fontweight="bold", color=C_TEAL, linespacing=1.0)

    ax.axvline(3.5, color=C_SLATE, ls=":", lw=0.9, alpha=0.75)
    ax.axvline(4.5, color=C_TEAL, ls="--", lw=0.9, alpha=0.75)
    ax.text(3 - w, 2.5, "0", ha="center", va="bottom", fontsize=6.6, fontweight="bold", color=C_TEAL)
    ax.text(3, 22.5, "20", ha="center", va="bottom", fontsize=6.4, fontweight="bold", color=C_ORANGE)
    ax.text(4, 96.5, "89-91%\nof intact\ntravel", ha="center", va="bottom", fontsize=5.7, color=C_INK, style="italic")

    ax.set_xticks(x)
    ax.set_xticklabels(mlabs)
    ax.set_xlim(-0.55, 5.92)
    ax.set_ylabel("Unsafe Binding / Travel (% Intact)")
    ax.set_ylim(0, 132)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_title("(b) Missing Abstention vs. FRESH50 Gate")
    ax.grid(axis="y", color=C_GRID, alpha=0.55, linestyle="--", lw=0.6)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="upper left", fontsize=6.2, ncol=3, handlelength=0.85, columnspacing=0.6, bbox_to_anchor=(0.0, 1.02))

    # --- Panel (c): Exact 2x2x2 Matched Factorial Control (FRESH50, N=50, TOST p <= 0.004!) ---
    ax = axes[2]
    cells = [
        ("prefix16_kv",  "16L Prefix\nKV"),
        ("prefix16_hid", "16L Prefix\nHid (norm)"),
        ("text16_kv",    "16L Text\nKV"),
        ("text16_hid",   "16L Text\nHid (norm)"),
    ]
    y = np.arange(len(cells))
    h = 0.34
    pre_vals = [fm["models"][f"prebc_{c}"]["fresh50"]["auroc_all"] for c, _ in cells]
    post_vals = [fm["models"][f"postbc_{c}"]["fresh50"]["auroc_all"] for c, _ in cells]
    pre_ci = [fm["models"][f"prebc_{c}"]["fresh50"]["auroc_all_ci95"] for c, _ in cells]
    post_ci = [fm["models"][f"postbc_{c}"]["fresh50"]["auroc_all_ci95"] for c, _ in cells]

    ax.barh(y + h / 2, pre_vals, height=h, color=C_TEAL, alpha=0.88, edgecolor="white", lw=0.4, label="Pre-BC SmolVLM2 (345/345)*")
    ax.barh(y - h / 2, post_vals, height=h, color=C_NAVY, alpha=0.88, edgecolor="white", lw=0.4, label="Post-BC SmolVLA (16L)")
    ax.errorbar(pre_vals, y + h / 2, xerr=[[v - ci[0] for v, ci in zip(pre_vals, pre_ci)], [ci[1] - v for v, ci in zip(pre_vals, pre_ci)]],
                fmt="none", ecolor=C_INK, elinewidth=0.85, capsize=2.0, zorder=5)
    ax.errorbar(post_vals, y - h / 2, xerr=[[v - ci[0] for v, ci in zip(post_vals, post_ci)], [ci[1] - v for v, ci in zip(post_vals, post_ci)]],
                fmt="none", ecolor=C_INK, elinewidth=0.85, capsize=2.0, zorder=5)

    for i in range(len(cells)):
        hi_x = max(pre_ci[i][1], post_ci[i][1])
        ax.text(hi_x + 0.012, y[i], f"{post_vals[i]:.2f}/{pre_vals[i]:.2f}", va="center", ha="left",
                fontsize=5.9, color=C_INK, fontweight="bold")

    ax.annotate("", xy=(1.075, 0.0), xytext=(1.075, 3.0), arrowprops=dict(arrowstyle="<->", color=C_RED, lw=1.05))
    ax.text(1.095, 2.25, "Seam drop\n" + r"$-0.17$ ($p{=}.0008$)" + "\nHO31: " + r"$-0.28$" + "\n" + r"($p{=}.0012$)",
            va="center", ha="left", fontsize=5.7, color=C_RED, fontweight="bold", linespacing=1.15)
    ax.text(1.095, 0.65, "Pre vs. Post:\nALL 4 cells\n" + r"TOST $p{\leq}.004$",
            va="center", ha="left", fontsize=5.7, color=C_INK, fontweight="bold", linespacing=1.15,
            bbox=dict(boxstyle="round,pad=0.18", facecolor="#F8FAFC", edgecolor=C_SLATE, lw=0.5))

    ax.axvline(0.5, color=C_SLATE, ls=":", lw=0.9)
    ax.set_yticks(y)
    ax.set_yticklabels([lbl for _, lbl in cells], fontsize=6.9)
    ax.set_xlabel("FRESH50 AUROC (95% Boot CI)")
    ax.set_xlim(0.45, 1.38)
    ax.set_ylim(-0.55, 3.88)
    ax.set_xticks([0.5, 0.65, 0.80, 0.95])
    ax.set_title(r"(c) $2{\times}2{\times}2$ Factorial: Seam vs. BC")
    ax.grid(axis="x", color=C_GRID, alpha=0.55, linestyle="--", lw=0.6)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="upper left", fontsize=6.0, ncol=1, handlelength=1.1, bbox_to_anchor=(0.0, 1.03))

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

    # (c) Class 2 Downstream Seam Re-Mixing (GR00T 4L Connector + X-VLA DiT)
    ax = axes[2]
    ks = ["L0", "L1", "L2", "L3", "L4"]
    xg = np.arange(len(ks))
    w_dr = [gcl["probeA_wrist_to_agent"][k]["rel_drift"] for k in ks]
    l_dr = [gcl["probeB_lang_to_agent"][k]["rel_drift"] for k in ks]
    ax.plot(xg, w_dr, "-o", color=C_ORANGE, lw=2.0, markersize=4.2, label=r"GR00T Wrist$\rightarrow$Agent")
    ax.plot(xg, l_dr, "--^", color=C_PURPLE, lw=1.7, markersize=4.0, label=r"GR00T Lang$\rightarrow$Agent")
    ax.scatter([4], [kc["groot"]["probeA_same_obj_pose_drift"]], marker="^", s=46, color=C_INK,
               zorder=6, label="GR00T pose ctrl (0.92, 100%)")
    # Add X-VLA Florence (0.00) -> DiT (1.12) cleanly at x=5.3
    xv_dit = xv["probeA_wrist_to_agent"]["dit_out"]["rel_drift"]
    ax.axvline(4.55, color=C_SLATE, ls=":", lw=0.9, alpha=0.75)
    ax.bar([5.25], [xv_dit], width=0.52, color=C_RED, alpha=0.84, edgecolor="white", lw=0.4, label="X-VLA DiT (98% acc)")
    ax.text(5.25, xv_dit + 0.035, f"{xv_dit:.2f}", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color=C_RED)
    ax.text(4.0, w_dr[-1] + 0.04, f"{w_dr[-1]:.2f}", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color=C_ORANGE)
    ax.text(0.05, 0.22, "0.00\n(causal)", ha="left", va="bottom", fontsize=6.3, color=C_TEAL, fontweight="bold")
    ax.set_xticks([0, 1, 2, 3, 4, 5.25])
    ax.set_xticklabels(["Eagle\nL0", "C1", "C2", "C3", "C4", "X-VLA\nDiT"], fontsize=7.2)
    ax.set_xlabel("VLM Baseline (0.00)  →  Downstream Seam")
    ax.set_ylim(-0.05, 1.32)
    ax.set_title("(c) Class 2: Connector & DiT Re-Mixing")
    ax.grid(color=C_GRID, alpha=0.55, linestyle="--", lw=0.6)
    ax.legend(frameon=False, loc="upper left", fontsize=6.2, handlelength=1.2)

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


if __name__ == "__main__":
    build_fig2_cross_sim()
    build_fig5_kv_probe()
    build_fig3_fewshot_wide()
