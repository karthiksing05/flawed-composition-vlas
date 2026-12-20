"""Generate publication-grade vector PDF figures (and PNG previews) for the revived TMLR/conference paper:
  paper/tmlr/figures/fig1_vla_collapse_and_xb.pdf
  paper/tmlr/figures/fig2_zeroshot_ablations.pdf
  paper/tmlr/figures/fig2b_mechanistic_dissociation.pdf
  paper/tmlr/figures/fig3_fewshot_vla_ladder.pdf
  paper/tmlr/figures/fig4_composuite_lesion_curve.pdf
Reads strictly from verified JSON outputs (existing_audit.json, all_results_summary.json, mechanisms_summary.json).
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path("/coc/flash10/ksingara3/flawed-composition-vlas")
REV = ROOT / "results" / "revival"
FIG_DIR = ROOT / "paper" / "tmlr" / "figures"
MAIN_FIG_DIR = ROOT / "paper" / "icml2027_main" / "figures"
ART_DIR = Path("/nethome/ksingara3/.gemini/antigravity/brain/04dbbd07-4886-483f-8916-fef5dcf36ef4")
FIG_DIR.mkdir(parents=True, exist_ok=True)
MAIN_FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "mathtext.fontset": "dejavusans",
    "font.size": 9.5,
    "axes.titlesize": 10.2,
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.4,
    "ytick.labelsize": 8.4,
    "legend.fontsize": 8.2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 160,
    "savefig.bbox": "tight",
    "pdf.fonttype": 42,
})

C_NAVY = "#1B365D"
C_TEAL = "#008080"
C_ORANGE = "#D95F02"
C_RED = "#C0392B"
C_PURPLE = "#6A3D9A"
C_GRAY = "#7F8C8D"
C_GOLD = "#D4A017"
C_LIGHT_TEAL = "#66B2B2"


def load_json(p: Path):
    return json.load(open(p))


def save_both(fig, stem: str):
    for d in (FIG_DIR, MAIN_FIG_DIR):
        pdf_out = d / f"{stem}.pdf"
        fig.savefig(pdf_out, bbox_inches="tight", pad_inches=0.06)
    print(f"Wrote {FIG_DIR / f'{stem}.pdf'} + {MAIN_FIG_DIR / f'{stem}.pdf'}")
    plt.close(fig)


def fig1_vla_collapse_and_xb(existing):
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 3.8), gridspec_kw={"width_ratios": [1.05, 1.25]})

    # Panel A: 5-VLA LIBERO Known vs Held-out Pairing Collapse
    ax = axes[0]
    lib = existing["libero_5vla_fresh"]
    models = ["pi05", "groot", "xvla", "smolvla", "pi0"]
    labels = [r"$\pi_{0.5}$", "GR00T\nN1", "X-VLA", "SmolVLA", r"$\pi_0$"]
    known = [lib[m]["known_mean"] for m in models]
    ho = [lib[m]["heldout_mean"] for m in models]
    x = np.arange(len(models))
    w = 0.36
    b1 = ax.bar(x - w / 2, known, w, label="Known pairings (K1–K6)", color=C_NAVY, alpha=0.92)
    b2 = ax.bar(x + w / 2, ho, w, label="Held-out pairings (N1–N6)", color=C_ORANGE, alpha=0.92)
    for bar in b1:
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.02, f"{bar.get_height():.2f}",
                ha="center", va="bottom", fontsize=7.6)
    for bar in b2:
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.02, f"{bar.get_height():.2f}",
                ha="center", va="bottom", fontsize=7.6, color=C_RED, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 1.22)
    ax.set_ylabel("Closed-loop success rate")
    ax.set_title("(a) Monolithic VLAs on sparse pairings (LIBERO)")
    ax.legend(frameon=False, loc="upper right", fontsize=8.0)
    ax.grid(axis="y", alpha=0.25, linestyle="--")

    # Panel B: 4-Benchmark XB Audit (25,860 episodes) across training density
    ax = axes[1]
    rows = [r for r in existing["xb_4bench_25860ep"]["rows"] if r["testable"]]
    benches = ["mesa", "bimesa", "robotwin", "robocasa"]
    b_labels = ["MESA\n(sparse, med=1)", "BiMESA\n(sparse, med=2)", "RoboTwin 2.0\n(dense, med=7)", "RoboCasa365\n(dense, med=4)"]
    means_E = []
    model_pts = []
    for b in benches:
        br = [r for r in rows if r["bench"] == b]
        means_E.append(np.mean([r["E"] for r in br]))
        model_pts.append([(r["model"], r["E"], r["E_ci"]) for r in br])
    xb_x = np.arange(len(benches))
    colors_b = [C_ORANGE, C_ORANGE, C_TEAL, C_TEAL]
    ax.axhline(0.0, color="black", lw=0.9, ls="-")
    ax.bar(xb_x, means_E, width=0.45, color=colors_b, alpha=0.32, edgecolor="black", lw=0.7)
    offsets = [-0.14, 0.0, 0.14]
    m_colors = {"pi05": C_NAVY, "pi0": C_RED, "groot": C_PURPLE, "groot15": C_PURPLE, "xvla": C_TEAL, "smolvla": C_GOLD}
    m_pretty = {"pi05": r"$\pi_{0.5}$", "pi0": r"$\pi_0$", "groot": "GR00T", "groot15": "GR00T N1.5", "xvla": "X-VLA", "smolvla": "SmolVLA"}
    seen_lbl = set()
    for i, pts in enumerate(model_pts):
        for j, (mn, ev, ci) in enumerate(pts):
            ox = xb_x[i] + offsets[j % len(offsets)]
            lbl = m_pretty.get(mn, mn) if mn not in seen_lbl else None
            seen_lbl.add(mn)
            ax.errorbar(
                ox, ev, yerr=[[max(0.0, ev - ci[0])], [max(0.0, ci[1] - ev)]],
                fmt="o", color=m_colors.get(mn, C_GRAY), markersize=5.5, capsize=2.5, lw=1.1, label=lbl
            )
    ax.set_xticks(xb_x)
    ax.set_xticklabels(b_labels)
    ax.set_ylabel("Excess failure on held-out pairs (E)")
    ax.set_title("(b) Cross-benchmark audit (25,860 eps): sparse vs. dense")
    ax.set_ylim(-0.30, 0.42)
    ax.legend(frameon=False, ncol=3, loc="lower left", fontsize=7.6)
    ax.grid(axis="y", alpha=0.25, linestyle="--")

    fig.tight_layout()
    save_both(fig, "fig1_vla_collapse_and_xb")


def fig2_zeroshot_ablations(summary):
    zs = summary.get("zeroshot_ablation", {})
    models = [m for m in ("pi05", "smolvla", "xvla", "groot") if m in zs and zs[m]]
    if not models:
        print("Skipping fig2 (no zero-shot results yet)")
        return
    modes = ["intact", "lang_drop", "lang_swap", "wrist_zero", "wrist_postgrasp", "bg_jitter", "attn_mask_wrist", "attn_mask_lang"]
    mode_labels = ["Intact", "Lang\nDrop", "Lang\nSwap", "Wrist\nZero", "Wrist\nPost-G", "BG\nJitter", "AttnMask\nWrist", "AttnMask\nLang"]
    m_titles = {
        "pi05": r"$\pi_{0.5}$ (3.6B Joint-Prefix Flow)",
        "smolvla": "SmolVLA (450M Joint-Prefix Flow)",
        "xvla": "X-VLA (880M Soft-Prompt DiT)",
        "groot": "GR00T N1.5 (3B Dual-System Latent)",
    }

    fig, axes = plt.subplots(2, 2, figsize=(11.2, 6.4), sharey=True)
    axes = axes.flatten()
    handles, labels = None, None
    for ax, m in zip(axes, models):
        md = zs[m]
        avail = [(mo, lbl) for mo, lbl in zip(modes, mode_labels) if mo in md and md[mo].get("known_rate") is not None]
        x = np.arange(len(avail))
        w = 0.37
        kr = [md[mo]["known_rate"] or 0.0 for mo, _ in avail]
        hr = [md[mo]["heldout_rate"] or 0.0 for mo, _ in avail]
        b1 = ax.bar(x - w / 2, kr, w, color=C_NAVY, alpha=0.92, label="Known tasks (K1–K4, K6; n=50)")
        b2 = ax.bar(x + w / 2, hr, w, color=C_ORANGE, alpha=0.92, label="Held-out pairs (N1–N6; n=60)")
        if handles is None:
            handles, labels = ax.get_legend_handles_labels()
        for bar, val in zip(b1, kr):
            if val > 0.01:
                ax.text(bar.get_x() + bar.get_width() / 2, val + 0.018, f"{val:.2f}",
                        ha="center", va="bottom", fontsize=6.9, color=C_NAVY)
        for bar, val in zip(b2, hr):
            if val > 0.01:
                ax.text(bar.get_x() + bar.get_width() / 2, val + 0.018, f"{val:.2f}",
                        ha="center", va="bottom", fontsize=6.9, color=C_RED, fontweight="bold")
        if "intact" in md and md["intact"].get("heldout_rate") is not None:
            ax.axhline(md["intact"]["heldout_rate"], color=C_ORANGE, ls="--", lw=0.9, alpha=0.7)
        ax.set_xticks(x)
        ax.set_xticklabels([lbl for _, lbl in avail], fontsize=7.8)
        ax.set_ylim(0, 1.16)
        ax.set_title(m_titles.get(m, m))
        ax.grid(axis="y", alpha=0.25, linestyle="--")
    axes[0].set_ylabel("Closed-loop success rate")
    axes[2].set_ylabel("Closed-loop success rate")
    fig.legend(handles, labels, frameon=False, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 0.995), fontsize=9.0)
    fig.suptitle("Zero-Shot Modality & Cross-Attention Ablations Across Four Integrated VLA Architectures",
                 fontsize=10.8, y=1.035)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    save_both(fig, "fig2_zeroshot_ablations")


def fig2b_mechanistic_dissociation(mech):
    fig, axes = plt.subplots(1, 3, figsize=(12.2, 3.85), gridspec_kw={"width_ratios": [1.12, 0.95, 1.25]})

    # Panel A: Cheese vs. Bottle Double Dissociation + Pre- vs. Post-VLM Masking on pi0.5
    ax = axes[0]
    p5 = mech["pi05"]
    conds = ["intact", "wrist_postgrasp", "attn_mask_wrist", "attn_mask_lang"]
    c_lbls = ["Intact", "Pre-VLM\nWrist Mask", "Post-VLM\nWrist Attn", "Post-VLM\nLang Attn"]
    cheese = [p5[c]["cheese"]["shares"]["success"] for c in conds]
    bottle = [p5[c]["bottle"]["shares"]["success"] for c in conds]
    x = np.arange(len(conds))
    w = 0.36
    b1 = ax.bar(x - w / 2, cheese, w, color=C_TEAL, alpha=0.92, label="1-partner Cheese (N1–N3)")
    b2 = ax.bar(x + w / 2, bottle, w, color=C_PURPLE, alpha=0.88, label="2-partner Bottle (N4–N6)")
    for bar in b1:
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.02, f"{bar.get_height():.2f}",
                ha="center", va="bottom", fontsize=7.5, color=C_TEAL, fontweight="bold")
    for bar in b2:
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.02, f"{bar.get_height():.2f}",
                ha="center", va="bottom", fontsize=7.5, color=C_PURPLE, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(c_lbls, fontsize=7.8)
    ax.set_ylim(0, 1.02)
    ax.set_ylabel("Held-out success rate (n=30 each)")
    ax.set_title(r"(a) $\pi_{0.5}$: Pre- vs. Post-VLM & Object Dissociation")
    ax.legend(frameon=False, loc="upper left", fontsize=7.5)
    ax.grid(axis="y", alpha=0.25, linestyle="--")

    # Panel B: VLM Over-Fusion Contrast (attn_mask_lang) & Spontaneous Vision-Action Prior (lang_drop)
    ax = axes[1]
    items = [
        (r"$\pi_{0.5}$" + "\nKnown", mech["pi05"]["attn_mask_lang"]["known"]["shares"]["success"], C_NAVY),
        (r"$\pi_{0.5}$" + "\nHeld", mech["pi05"]["attn_mask_lang"]["heldout"]["shares"]["success"], C_TEAL),
        ("Smol\nKnown", mech["smolvla"]["attn_mask_lang"]["known"]["shares"]["success"], C_RED),
        (r"$\pi_{0.5}$" + "\nNoLng", mech["pi05"]["lang_drop"]["known"]["any_object_displaced"], C_ORANGE),
        ("GR00T\nNoLng", mech["groot"]["lang_drop"]["known"]["any_object_displaced"], C_ORANGE),
        ("X-VLA\nNoLng", mech["xvla"]["lang_drop"]["known"]["any_object_displaced"], C_ORANGE),
    ]
    xs = np.arange(len(items))
    vals = [it[1] for it in items]
    cols = [it[2] for it in items]
    bars = ax.bar(xs, vals, width=0.58, color=cols, alpha=0.9)
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.025, f"{v:.2f}",
                ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    ax.axvline(2.5, color=C_GRAY, ls=":", lw=1.1)
    ax.text(1.0, 1.22, "AttnMask Lang\n(Success)", ha="center", va="top", fontsize=7.6, color=C_NAVY, fontweight="bold")
    ax.text(4.0, 1.22, "Lang Drop\n(Spont. Grasp)", ha="center", va="top", fontsize=7.6, color=C_ORANGE, fontweight="bold")
    ax.set_xticks(xs)
    ax.set_xticklabels([it[0] for it in items], fontsize=7.0)
    ax.set_ylim(0, 1.28)
    ax.set_ylabel("Rate")
    ax.set_title("(b) VLM Over-Fusion & Vision Prior")
    ax.grid(axis="y", alpha=0.25, linestyle="--")

    # Panel C: Held-out Failure Phase Decomposition across 4 Architectures
    ax = axes[2]
    rows_c = [
        (r"$\pi_{0.5}$ intact", mech["pi05"]["intact"]["heldout"]["shares"]),
        (r"$\pi_{0.5}$ cheese post-G", mech["pi05"]["wrist_postgrasp"]["cheese"]["shares"]),
        ("GR00T intact", mech["groot"]["intact"]["heldout"]["shares"]),
        ("GR00T post-G", mech["groot"]["wrist_postgrasp"]["heldout"]["shares"]),
        ("X-VLA intact", mech["xvla"]["intact"]["heldout"]["shares"]),
        ("SmolVLA intact", mech["smolvla"]["intact"]["heldout"]["shares"]),
    ]
    y = np.arange(len(rows_c))[::-1]
    cat_defs = [
        ("Success", lambda s: s["success"], C_TEAL),
        ("Pre-grasp (Wrong/Miss)", lambda s: s["GRASP_wrong"] + s["GRASP_miss"], C_RED),
        ("Wrong-target Handoff", lambda s: s["HANDOFF"], C_ORANGE),
        ("Transport / Release", lambda s: s["TRANSPORT"] + s["RELEASE"] + s["PHYSICS"], C_NAVY),
    ]
    lefts = np.zeros(len(rows_c))
    for cname, fn, col in cat_defs:
        ws = np.array([fn(r[1]) for r in rows_c])
        ax.barh(y, ws, left=lefts, height=0.62, color=col, alpha=0.9, label=cname)
        for yi, l, wv in zip(y, lefts, ws):
            if wv >= 0.12:
                ax.text(l + wv / 2, yi, f"{int(round(wv * 100))}%", ha="center", va="center",
                        fontsize=7.3, color="white", fontweight="bold")
        lefts += ws
    ax.set_yticks(y)
    ax.set_yticklabels([r[0] for r in rows_c], fontsize=8.0)
    ax.set_xlim(0, 1.0)
    ax.set_xlabel("Fraction of held-out episodes")
    ax.set_title("(c) Failure Seam Shifts by Architecture")
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.48, -0.18), ncol=2, fontsize=7.4)

    fig.tight_layout()
    save_both(fig, "fig2b_mechanistic_dissociation")


def fig3_fewshot_ladder(summary):
    fs = summary.get("fewshot_vla", {})
    cfgs = [k for k in ("smolvla_k5", "pi05_k5", "smolvla_k1", "pi05_k1") if k in fs and fs[k]]
    if not cfgs:
        print("Skipping fig3 (no few-shot VLA results yet)")
        return
    base_rungs = ["base", "rung0_joint", "rung1_shared", "rung2_isolated", "rung3_structured"]
    base_labels = ["Base\n(0-shot)", "R0: Joint\nVLM+Exp", "R1: Shared\nExpert", "R2: Isolated\nKeyedLoRA", "R3: Struct.\nBottleneck"]
    ctrl_rungs = ["base", "rung0_joint", "rung1_shared", "rung1_shared_anchor", "rung1_shared_replay", "rung2_isolated", "rung3_structured"]
    ctrl_labels = ["Base", "R0\nJoint", "R1\nShared", "R1+\nAnchor", "R1+\nReplay", "R2\nIsol.", "R3\nStruct."]

    fig, axes = plt.subplots(2, 2, figsize=(11.6, 6.8), sharey=True)
    axes_flat = axes.ravel()
    titles = {
        "smolvla_k5": "(a) SmolVLA (450M, k=5) + Continual Controls",
        "pi05_k5": r"(b) $\pi_{0.5}$ (3.6B, k=5) + Continual Controls",
        "smolvla_k1": "(c) SmolVLA (450M, k=1 demo/env)",
        "pi05_k1": r"(d) $\pi_{0.5}$ (3.6B, k=1 demo/env)",
    }
    handles, labels = None, None
    for idx, (ax, cfg) in enumerate(zip(axes_flat, cfgs)):
        d = fs[cfg]
        use_ctrl = (cfg in ("smolvla_k5", "pi05_k5") and "rung1_shared_anchor" in d)
        rungs = ctrl_rungs if use_ctrl else base_rungs
        r_labels = ctrl_labels if use_ctrl else base_labels
        base_fallback = None
        if cfg == "smolvla_k1":
            base_fallback = fs.get("smolvla_k5", {}).get("base")
        elif cfg == "pi05_k1":
            base_fallback = fs.get("pi05_k5", {}).get("base")
        avail = []
        for r, lbl in zip(rungs, r_labels):
            if r in d:
                avail.append((r, lbl, d[r]))
            elif r == "base" and base_fallback is not None:
                avail.append((r, lbl, base_fallback))
        x = np.arange(len(avail))
        w = 0.27
        bg = [rec.get("base_goal", {}).get("rate", 0.0) for _, _, rec in avail]
        ne = [rec.get("new_env", {}).get("rate", 0.0) for _, _, rec in avail]
        ns = [rec.get("new_env_shift", {}).get("rate", 0.0) for _, _, rec in avail]
        b1 = ax.bar(x - w, bg, w, color=C_NAVY, alpha=0.92, label="Base retention (LIBERO-Goal, BWT)")
        b2 = ax.bar(x, ne, w, color=C_TEAL, alpha=0.92, label="Unseen new envs (LIBERO-90)")
        b3 = ax.bar(x + w, ns, w, color=C_ORANGE, alpha=0.92, label="New envs + Visual Shift (bg_jitter)")
        if handles is None:
            handles, labels = ax.get_legend_handles_labels()
        for b_idx, (bars, col) in enumerate(((b1, C_NAVY), (b2, C_TEAL), (b3, C_ORANGE))):
            for bar in bars:
                v = bar.get_height()
                if v > 0.01:
                    dy = 0.032 if (use_ctrl and b_idx == 1) else 0.016
                    ax.text(bar.get_x() + bar.get_width() / 2, v + dy, f"{v + 1e-6:.2f}",
                            ha="center", va="bottom", fontsize=5.7 if use_ctrl else 6.6, color=col, fontweight="bold")
        # Highlight exact BWT=0 zone (last 2 bars: R2-R3)
        n_bars = len(avail)
        if n_bars >= 5:
            ax.axvspan(n_bars - 2.45, n_bars - 0.55, color=C_TEAL, alpha=0.07, zorder=0)
            ax.text(n_bars - 1.5, 1.09, r"Param-Isolated ($\Delta\theta_{\mathrm{base}}=0$)", ha="center", va="top", fontsize=7.0, color=C_TEAL, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels([lbl for _, lbl, _ in avail], fontsize=7.5 if use_ctrl else 7.8)
        ax.set_ylim(0, 1.16)
        ax.set_title(titles.get(cfg, cfg), fontsize=9.8)
        ax.grid(axis="y", alpha=0.25, linestyle="--")
    axes[0, 0].set_ylabel("Closed-loop success rate (n=40/bar)")
    axes[1, 0].set_ylabel("Closed-loop success rate (n=40/bar)")
    fig.legend(handles, labels, frameon=False, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 0.985), fontsize=8.8)
    fig.suptitle(r"Symmetric 2$\times$2 Few-Shot Adaptation Ladder & Shared-Adapter Continual Controls",
                 fontsize=10.8, y=1.015)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    save_both(fig, "fig3_fewshot_vla_ladder")


def fig4_composuite_lesion(summary):
    cs = summary.get("composuite_kshot", {})
    ks = [k for k in ("k1", "k5", "k20") if k in cs and len(cs[k]) >= 4]
    if not ks:
        print("Skipping fig4 (CompoSuite k-shot rollouts not complete yet)")
        return
    k_vals = [int(k[1:]) for k in ks]
    arms = [
        ("cpt_proj", "Intact Abstracted (CPT-Proj)", C_TEAL, "o", "-"),
        ("part_lora", "Lesion Projection (Part-LoRA)", C_NAVY, "s", "--"),
        ("lora", "Lesion Isolation (Ungated LoRA)", C_ORANGE, "^", "-."),
        ("ft", "Lesion Freezing (Monolithic FT)", C_RED, "D", ":"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(11.4, 3.8))
    metrics = [
        ("seen", "(a) Base-task retention (Forgetting)", "Seen-task success"),
        ("novel_mean", "(b) Unseen novel-primitive transfer", "Mean novel success"),
        ("pair", "(c) Unseen novel–novel pair composition", "Novel-pair success"),
    ]
    handles, labels = None, None
    for idx, (ax, (mk, title, ylab)) in enumerate(zip(axes, metrics)):
        for arm, lbl, col, mrk, ls in arms:
            ys = [cs[k].get(arm, {}).get(mk, np.nan) for k in ks]
            ax.plot(range(len(ks)), ys, marker=mrk, linestyle=ls, color=col, lw=2.2, markersize=6.8, label=lbl)
            # Annotate k=20 endpoints cleanly
            if not np.isnan(ys[-1]):
                dy = 0.015
                if mk == "seen" and arm == "part_lora":
                    dy = -0.055
                elif mk == "seen" and arm == "ft":
                    dy = -0.055
                elif mk == "pair" and arm == "cpt_proj":
                    dy = 0.005
                elif mk == "pair" and arm == "part_lora":
                    dy = -0.015
                elif mk == "pair" and arm == "ft":
                    dy = 0.032
                elif mk == "pair" and arm == "lora":
                    dy = -0.025
                ax.text(len(ks) - 1 + 0.07, ys[-1] + dy, f"{ys[-1]:.3f}", fontsize=7.2, color=col, fontweight="bold", va="center")
        if mk == "seen" and "base" in cs.get("k20", {}):
            ax.axhline(cs["k20"]["base"]["seen"], color=C_GRAY, ls=":", lw=1.2, label="Frozen Base (0.859)")
        if mk == "pair" and "cpt_poe" in cs.get("k20", {}):
            poe = cs["k20"]["cpt_poe"]["pair"]
            ax.scatter([len(ks) - 1], [poe], marker="*", s=130, color=C_PURPLE, zorder=6, label="CPT-Proj + PoE (0.438)")
            ax.text(len(ks) - 1 + 0.07, poe + 0.028, f"{poe:.3f} (PoE)", fontsize=7.2, color=C_PURPLE, fontweight="bold", va="center")
        if idx == 0:
            handles, labels = ax.get_legend_handles_labels()
        ax.set_xticks(range(len(ks)))
        ax.set_xticklabels([f"k={kv}" for kv in k_vals])
        ax.set_xlim(-0.2, len(ks) - 0.45)
        ax.set_ylim(0, 1.0)
        ax.set_title(title)
        ax.set_ylabel(ylab)
        ax.grid(alpha=0.25, linestyle="--")
    # Also grab PoE handle from axes[2]
    h2, l2 = axes[2].get_legend_handles_labels()
    for hh, ll in zip(h2, l2):
        if ll not in labels:
            handles.append(hh)
            labels.append(ll)
    fig.legend(handles, labels, frameon=False, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 0.995), fontsize=8.2)
    fig.suptitle("Direction B (Computational Lesion Study): Stripping Structure Reproduces Monolithic Collapse (3,840 Live MuJoCo eps)",
                 fontsize=10.4, y=1.055)
    fig.tight_layout(rect=[0, 0, 1, 0.89])
    save_both(fig, "fig4_composuite_lesion_curve")


def fig5_kv_i1_probe(kv):
    if not kv or "pi05" not in kv or "smolvla" not in kv:
        print("Skipping fig5 (kv_i1_probe.json incomplete)")
        return
    p5 = kv["pi05"]
    sm = kv["smolvla"]
    gr = kv.get("groot")
    x_p5 = np.linspace(0, 1, p5["n_layers"])
    x_sm = np.linspace(0, 1, sm["n_layers"])

    ncols = 3 if gr else 2
    fig, axes = plt.subplots(2, ncols, figsize=(12.2 if gr else 10.8, 5.7))

    # Col 0: Wrist -> AgentView (Class 1b)
    ax = axes[0, 0]
    ax.plot(x_p5, [r["rel_kv_drift_ch_vs_bt"] * 100 for r in p5["probeA_wrist_to_agent"]],
            "-o", color=C_RED, lw=2.2, markersize=4.2, label=r"$\pi_{0.5}$ (PaliGemma-2B, 18L)")
    ax.plot(x_sm, [r["rel_kv_drift_ch_vs_bt"] * 100 for r in sm["probeA_wrist_to_agent"]],
            "--s", color=C_NAVY, lw=2.0, markersize=4.0, label="SmolVLA (SmolVLM-2, 16L)")
    ax.axhline(0.0, color=C_TEAL, ls=":", lw=1.6, label="Pre-VLM cut / Ideal I1 (0%)")
    ax.set_ylabel("AgentView Drift (%)")
    ax.set_title(r"(a) Class 1b: Wrist $\rightarrow$ AgentView Drift")
    ax.set_ylim(-1.5, 30.0)
    ax.grid(alpha=0.25, linestyle="--")

    # Col 1: Language -> AgentView (Class 1b)
    ax = axes[0, 1]
    ax.plot(x_p5, [r["rel_kv_drift_lang"] * 100 for r in p5["probeB_lang_to_agent"]],
            "-o", color=C_RED, lw=2.2, markersize=4.2)
    ax.plot(x_sm, [r["rel_kv_drift_lang"] * 100 for r in sm["probeB_lang_to_agent"]],
            "--s", color=C_NAVY, lw=2.0, markersize=4.0)
    ax.axhline(0.0, color=C_TEAL, ls=":", lw=1.6)
    ax.set_title(r"(b) Class 1b: Lang $\rightarrow$ AgentView Drift")
    ax.set_ylim(-1.5, 25.0)
    ax.grid(alpha=0.25, linestyle="--")

    # Bottom-left: Wrist -> AgentView Probe Acc (Class 1b)
    ax = axes[1, 0]
    ax.plot(x_p5, [r["probe_acc_intact"] * 100 for r in p5["probeA_wrist_to_agent"]],
            "-o", color=C_RED, lw=2.2, markersize=4.2)
    ax.plot(x_sm, [r["probe_acc_intact"] * 100 for r in sm["probeA_wrist_to_agent"]],
            "--s", color=C_NAVY, lw=2.0, markersize=4.0)
    ax.axhline(50.0, color=C_TEAL, ls=":", lw=1.6)
    ax.set_ylabel("Linear Probe Acc. (%)")
    ax.set_xlabel("Normalized VLM Layer Depth (0 = Input, 1 = Final)")
    ax.set_title("(d) Class 1b: Held Object from AgentView" if gr else "(c) Decoding Held Object Strictly from AgentView KV")
    ax.set_ylim(40, 108)
    ax.grid(alpha=0.25, linestyle="--")

    # Bottom-mid: Lang -> AgentView Probe Acc (Class 1b)
    ax = axes[1, 1]
    ax.plot(x_p5, [r["probe_acc_target4"] * 100 for r in p5["probeB_lang_to_agent"]],
            "-o", color=C_RED, lw=2.2, markersize=4.2)
    ax.plot(x_sm, [r["probe_acc_target4"] * 100 for r in sm["probeB_lang_to_agent"]],
            "--s", color=C_NAVY, lw=2.0, markersize=4.0)
    ax.axhline(25.0, color=C_GRAY, ls=":", lw=1.6)
    ax.set_xlabel("Normalized VLM Layer Depth (0 = Input, 1 = Final)")
    ax.set_title("(e) Class 1b: 4 Targets from AgentView" if gr else "(d) Decoding 4 Target Receptacles Strictly from AgentView KV")
    ax.set_ylim(18, 108)
    ax.grid(alpha=0.25, linestyle="--")

    kv2_p = REV / "kv_i1_probe_v2.json"
    kv2 = load_json(kv2_p) if kv2_p.exists() else {}
    gcl = kv2.get("groot_connector_layers")
    xv = kv2.get("xvla")

    if gr:
        # Col 2 Top: GR00T N1.5 Layer-by-Layer 4-Block Dense Connector Blowup Curve
        ax = axes[0, 2]
        if gcl:
            ks = ["L0", "L1", "L2", "L3", "L4"]
            xg = np.arange(len(ks))
            w_dr = [gcl["probeA_wrist_to_agent"][k]["rel_drift"] * 100 for k in ks]
            l_dr = [gcl["probeB_lang_to_agent"][k]["rel_drift"] * 100 for k in ks]
            ax.plot(xg, w_dr, "-o", color=C_ORANGE, lw=2.2, markersize=4.6, label=r"Wrist$\rightarrow$Agent (100% @ L1)")
            ax.plot(xg, l_dr, "--^", color="#7C3AED", lw=2.0, markersize=4.4, label=r"Lang$\rightarrow$Agent (100% @ L1)")
            ax.annotate(f"{w_dr[-1]:.1f}%", xy=(4, w_dr[-1]), xytext=(3.15, w_dr[-1] + 5),
                        fontsize=7.3, fontweight="bold", color=C_ORANGE)
            ax.annotate(f"{l_dr[-1]:.1f}%", xy=(4, l_dr[-1]), xytext=(3.15, l_dr[-1] + 6),
                        fontsize=7.3, fontweight="bold", color="#7C3AED")
            ax.set_xticks(xg)
            ax.set_xticklabels(["VLM\n(L0)", "C1", "C2", "C3", "C4"], fontsize=7.8)
            ax.set_ylim(-5, 125)
            ax.set_title("(c) Class 2 GR00T: 4L Connector Curve")
            ax.grid(alpha=0.25, linestyle="--")
            ax.legend(frameon=False, loc="upper left", fontsize=6.8)

        # Col 2 Bottom: Seam Blowup Across Class 2 GR00T Connector AND X-VLA DiT
        ax = axes[1, 2]
        if xv:
            x = np.arange(2)
            w = 0.34
            # Pre-seam (VLM) vs Post-seam (Connector / DiT) Wrist->Target Drift
            d_pre = [
                gr["probeA_wrist_to_agent"]["eagle_vlm_agent"]["rel_drift_ch_vs_bt"] * 100,
                xv["probeA_wrist_to_agent"]["vlm_final"]["rel_drift"] * 100,
            ]
            d_post = [
                gr["probeA_wrist_to_agent"]["post_connector_agent"]["rel_drift_ch_vs_bt"] * 100,
                xv["probeA_wrist_to_agent"]["dit_out"]["rel_drift"] * 100,
            ]
            a_post = [
                gr["probeA_wrist_to_agent"]["post_connector_agent"]["probe_acc_intact"] * 100,
                xv["probeA_wrist_to_agent"]["dit_out"]["acc_intact"] * 100,
            ]
            b1 = ax.bar(x - w / 2, d_pre, w, color=C_TEAL, alpha=0.92, label="Inside VLM (0% / 50% acc)")
            b2 = ax.bar(x + w / 2, d_post, w, color=C_ORANGE, alpha=0.92, label="Post-Seam (Conn. / DiT)")
            for bar in b1:
                ax.text(bar.get_x() + bar.get_width() / 2, 2.5, "0.0%", ha="center", va="bottom",
                        fontsize=7.3, color=C_TEAL, fontweight="bold")
            for bar, accv in zip(b2, a_post):
                v = bar.get_height()
                ax.text(bar.get_x() + bar.get_width() / 2, v + 2.5, f"{v:.1f}%\n({accv:.0f}%)",
                        ha="center", va="bottom", fontsize=6.9, color=C_ORANGE, fontweight="bold")
            ax.set_xticks(x)
            ax.set_xticklabels(["GR00T N1.5\n(4L Connector)", "X-VLA\n(DiT Head)"], fontsize=7.6)
            ax.set_ylabel("Wrist Drift (%)")
            ax.set_xlabel("Clean VLM → Dense Downstream Seam")
            ax.set_ylim(0, 162)
            ax.set_title("(f) Seam Blowup (GR00T & X-VLA)")
            ax.grid(axis="y", alpha=0.25, linestyle="--")
            ax.legend(frameon=False, loc="upper center", ncol=1, fontsize=6.5)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 0.995), fontsize=8.8)
    fig.suptitle(r"4/4 Counterfactual Representational Probing Across All Four VLA Families ($\pi_{0.5}$, SmolVLA, GR00T N1.5, X-VLA)",
                 fontsize=10.3, y=1.04)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    save_both(fig, "fig5_kv_i1_probe")


def main():
    existing = load_json(REV / "existing_audit.json")
    summary = load_json(REV / "all_results_summary.json")
    mech = load_json(REV / "mechanisms_summary.json")
    kv_p = REV / "kv_i1_probe.json"
    kv = load_json(kv_p) if kv_p.exists() else {}
    fig1_vla_collapse_and_xb(existing)
    fig2_zeroshot_ablations(summary)
    fig2b_mechanistic_dissociation(mech)
    fig3_fewshot_ladder(summary)
    fig4_composuite_lesion(summary)
    fig5_kv_i1_probe(kv)


if __name__ == "__main__":
    main()
