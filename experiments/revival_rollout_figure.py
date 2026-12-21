"""Generate publication-grade closed-loop manipulation rollout filmstrip figure
(fig_rollout_filmstrips.pdf) directly from lossless recorded MuJoCo .npz trajectories.

Shows three grounded physical proofs of cross-modal overconnectedness:
  (a) Zero-shot held-object identity hijack vs. pre-VLM gray wrist mask (pi0.5, N1 cheese->plate)
  (b) Geometry tradeoff refuting pixel wrappers (N4 bottle->plate) + empty-prompt safety hazard (lang_drop)
  (c) Few-shot continual overwriting (R1 Shared) vs. isolated visual-shift mastery (R3, Sc. 36 + bg_jitter)
"""
from __future__ import annotations

import os
import sys
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.gridspec import GridSpec

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path[:0] = [HERE, REPO]

from lifelong_ood.policy.parts_flow import ProprioHeld  # noqa: E402
from revival_ablate_serve import apply_bg_jitter  # noqa: E402

VDIR = os.path.join(REPO, "results", "revival", "blog_videos")
OUT_PDF = os.path.join(REPO, "paper", "icml2027_position", "figures", "fig_rollout_filmstrips.pdf")
MAIN_OUT_PDF = os.path.join(REPO, "paper", "icml2027_main", "figures", "fig_rollout_filmstrips.pdf")
OUT_PNG = "/nethome/ksingara3/.gemini/antigravity/brain/1148b00c-2e67-45c5-b336-0dc6bf6b4fd6/scratch/fig_rollout_filmstrips.png"

plt.rcParams.update({
    "pdf.use14corefonts": True,
    "ps.useafm": True,
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica"],
    "mathtext.fontset": "stixsans",
    "axes.linewidth": 0.8,
})


def load_clip(rel_path: str, mode: str = "intact"):
    d = np.load(os.path.join(VDIR, rel_path), allow_pickle=True)
    imgs, wrists, states, acts = d["image"], d["wrist"], d["state"], d["action"]
    T = len(imgs)
    det = ProprioHeld(tw=0.010, lift=0.010)
    held_flags = np.zeros(T, dtype=bool)
    last_cmd, held = -1.0, False
    for t in range(T):
        if t % 5 == 0:
            st = states[t]
            held = bool(det.step(st[6:8], last_cmd, st[2]))
        held_flags[t] = held
        last_cmd = float(acts[t, 6])
    return imgs, wrists, held_flags, mode


def compose_frame(imgs, wrists, held_flags, mode: str, t: int):
    ag = imgs[t].copy()
    wr = wrists[t].copy()
    masked = False
    if mode == "bg_jitter":
        ag = apply_bg_jitter(ag)
    elif mode == "wrist_postgrasp" and held_flags[t]:
        wr = np.full_like(wr, 128)
        masked = True
    return ag, wr, masked


def draw_panel(ax, ag, wr, masked: bool, step_txt: str, sub_txt: str,
               border_color: str = "#CBD5E1", border_lw: float = 0.9,
               badge: tuple[str, str] | None = None):
    ax.imshow(ag, interpolation="bilinear")
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_edgecolor(border_color)
        sp.set_linewidth(border_lw)

    # Bottom-right wrist picture-in-picture inset (37% width)
    inset = ax.inset_axes([0.60, 0.03, 0.37, 0.37])
    inset.imshow(wr, interpolation="bilinear")
    inset.set_xticks([])
    inset.set_yticks([])
    wcol = "#F59E0B" if masked else "#FFFFFF"
    for sp in inset.spines.values():
        sp.set_edgecolor(wcol)
        sp.set_linewidth(1.4 if masked else 1.0)
    inset.text(
        0.06, 0.92, "MASK" if masked else "WRIST",
        transform=inset.transAxes, fontsize=4.6, fontweight="bold",
        color="#111827" if masked else "#FFFFFF", va="top", ha="left",
        bbox=dict(boxstyle="square,pad=0.14", fc="#FBBF24" if masked else "#0F172A",
                  ec="none", alpha=0.88),
    )

    # Top-left step chip
    ax.text(
        0.03, 0.96, step_txt, transform=ax.transAxes,
        fontsize=5.6, fontweight="bold", color="white", va="top", ha="left",
        bbox=dict(boxstyle="round,pad=0.18", fc="#0F172A", ec="none", alpha=0.78),
    )

    # Optional outcome badge (top-right)
    if badge is not None:
        btxt, bcol = badge
        ax.text(
            0.97, 0.96, btxt, transform=ax.transAxes,
            fontsize=5.5, fontweight="bold", color="white", va="top", ha="right",
            bbox=dict(boxstyle="round,pad=0.18", fc=bcol, ec="none", alpha=0.92),
        )

    # Crisp bottom caption below image
    ax.set_xlabel(sub_txt, fontsize=6.0, labelpad=2.0, color="#1E293B")


def main():
    v1 = load_clip("v1_pi05_cheese_intact_rec/task16_trial25_k37.npz", "intact")
    v2 = load_clip("v2_pi05_cheese_postgrasp_rec/task16_trial25_k37.npz", "wrist_postgrasp")
    v3 = load_clip("v3_pi05_bottle_intact_br2_rec/task22_trial26_k38.npz", "intact")
    v4 = load_clip("v4_pi05_bottle_postgrasp_br2_rec/task22_trial26_k38.npz", "wrist_postgrasp")
    v5 = load_clip("v5_pi05_langdrop_blind_rec/task0_trial24_k36.npz", "intact")
    v7 = load_clip("v7_smolvla_lib90_r1_shared_rec/task36_trial0.npz", "intact")
    v8 = load_clip("v8_smolvla_lib90_r3_shift_rec/task36_trial0.npz", "bg_jitter")

    # Compact, ultra-crisp 3-row x 6-column figure sized directly for 2-column ICML width (6.75 in)
    fig = plt.figure(figsize=(7.2, 4.15), dpi=300)
    # 3 rows with small vertical space for group headers; 6 image cols + small spacer cols
    gs = GridSpec(
        3, 8, figure=fig,
        width_ratios=[1, 1, 1, 0.14, 1, 1, 1, 0.001],  # overridden per row via subplotspec? Let's use explicit axes!
    )
    plt.clf()

    # Colorblind-safe Okabe-Ito palette matching Figs. 1-4 (vermilion FAIL, blue PASS, amber HAZARD)
    RED = "#D55E00"
    GRN = "#0072B2"
    AMB = "#B45309"

    margin_l, margin_r = 0.012, 0.012
    usable_w = 1.0 - margin_l - margin_r
    row_h = 0.235
    row_ys = [0.715, 0.382, 0.048]  # bottom of each image row

    def row_coords_3_3(y):
        gap_in = 0.007
        gap_mid = 0.026
        w = (usable_w - 4 * gap_in - gap_mid) / 6.0
        xs = [
            margin_l + 0 * (w + gap_in),
            margin_l + 1 * (w + gap_in),
            margin_l + 2 * (w + gap_in),
            margin_l + 3 * w + 2 * gap_in + gap_mid,
            margin_l + 4 * w + 3 * gap_in + gap_mid,
            margin_l + 5 * w + 4 * gap_in + gap_mid,
        ]
        return xs, w

    def row_coords_2_2_2(y):
        gap_in = 0.007
        gap_mid = 0.022
        w = (usable_w - 3 * gap_in - 2 * gap_mid) / 6.0
        xs = [
            margin_l + 0 * (w + gap_in),
            margin_l + 1 * (w + gap_in),
            margin_l + 2 * w + 1 * gap_in + gap_mid,
            margin_l + 3 * w + 2 * gap_in + gap_mid,
            margin_l + 4 * w + 2 * gap_in + 2 * gap_mid,
            margin_l + 5 * w + 3 * gap_in + 2 * gap_mid,
        ]
        return xs, w

    def add_group_banner(x0, x1, y_top, text, color):
        fig.text(
            (x0 + x1) / 2.0, y_top + 0.011, text,
            ha="center", va="bottom", fontsize=6.1, fontweight="bold", color=color,
        )
        # Subtle underline bar
        line = plt.Line2D([x0, x1], [y_top + 0.006, y_top + 0.006],
                          transform=fig.transFigure, color=color, lw=1.0, alpha=0.75)
        fig.add_artist(line)

    # ---- ROW A: Cheese Shortcut (v1 intact FAIL vs. v2 wrist_postgrasp PASS) ----
    xs, w = row_coords_3_3(row_ys[0])
    add_group_banner(xs[0], xs[2] + w, row_ys[0] + row_h,
                     r"(a1) $\pi_{0.5}$ intact: N1 'cheese $\to$ plate' (FAIL: bowl hijack)", RED)
    add_group_banner(xs[3], xs[5] + w, row_ys[0] + row_h,
                     r"(a2) $\pi_{0.5}$ pre-VLM wrist mask (PASS: +30 pts, $p=.049$)", GRN)

    specs_a = [
        (v1, 59,  "t=59",  "Grasps cream cheese", "#CBD5E1", 0.9, None),
        (v1, 119, "t=119", "Wrist leaks identity", "#CBD5E1", 0.9, None),
        (v1, 179, "t=179", "Drops in bowl (wrong target)", RED, 1.8, ("FAIL (HO)", RED)),
        (v2, 52,  "t=52",  "Gray mask breaks leak", "#CBD5E1", 0.9, None),
        (v2, 104, "t=104", "Routes to target plate", "#CBD5E1", 0.9, None),
        (v2, 131, "t=131", "Lands on plate", GRN, 1.8, ("PASS", GRN)),
    ]
    for i, (clip, t, stxt, sub, bc, blw, bdg) in enumerate(specs_a):
        ax = fig.add_axes([xs[i], row_ys[0], w, row_h])
        ag, wr, mk = compose_frame(*clip, t)
        draw_panel(ax, ag, wr, mk, stxt, sub, bc, blw, bdg)

    # ---- ROW B: Bottle Geometry Tradeoff (v3 PASS vs v4 FAIL) + Empty-Prompt Safety Hazard (v5) ----
    xs, w = row_coords_2_2_2(row_ys[1])
    add_group_banner(xs[0], xs[1] + w, row_ys[1] + row_h,
                     r"(b1) N4 'bottle $\to$ plate' intact (PASS)", GRN)
    add_group_banner(xs[2], xs[3] + w, row_ys[1] + row_h,
                     r"(b2) N4 wrist mask ($-$23 pts: FAIL)", RED)
    add_group_banner(xs[4], xs[5] + w, row_ys[1] + row_h,
                     r'(b3) Empty prompt "" (90% hazard)', AMB)

    specs_b = [
        (v3, 62,  "t=62",  "Wrist parallax guides", "#CBD5E1", 0.9, None),
        (v3, 104, "t=104", "Upright on plate", GRN, 1.8, ("PASS", GRN)),
        (v4, 59,  "t=59",  "Blinds alignment", "#CBD5E1", 0.9, None),
        (v4, 119, "t=119", "Bottle topples off", RED, 1.8, ("FAIL", RED)),
        (v5, 34,  "t=34",  "Spontaneous grasp", "#CBD5E1", 0.9, ("Prompt: \"\"", AMB)),
        (v5, 86,  "t=86",  "Completes task blind", AMB, 1.8, ("HAZARD", AMB)),
    ]
    for i, (clip, t, stxt, sub, bc, blw, bdg) in enumerate(specs_b):
        ax = fig.add_axes([xs[i], row_ys[1], w, row_h])
        ag, wr, mk = compose_frame(*clip, t)
        draw_panel(ax, ag, wr, mk, stxt, sub, bc, blw, bdg)

    # ---- ROW C: Few-Shot Continual Cliff (v7 R1 Shared FAIL vs v8 R3 Isolated + bg_jitter PASS) ----
    xs, w = row_coords_3_3(row_ys[2])
    add_group_banner(xs[0], xs[2] + w, row_ys[2] + row_h,
                     r"(c1) SmolVLA $k{=}5$ shared R1: Sc. 36 (FAIL; BWT = $-$0.78)", RED)
    add_group_banner(xs[3], xs[5] + w, row_ys[2] + row_h,
                     r"(c2) SmolVLA $k{=}5$ isolated R3 + shift (PASS; BWT = 0.00)", GRN)

    specs_c = [
        (v7, 79,  "t=79",  "Overwritten reach", "#CBD5E1", 0.9, None),
        (v7, 239, "t=239", "Drifts away from bowl", "#CBD5E1", 0.9, None),
        (v7, 399, "t=399", "Bowl untouched (0%)", RED, 1.8, ("FAIL", RED)),
        (v8, 100, "t=100", "Grasps under shift", "#CBD5E1", 0.9, None),
        (v8, 200, "t=200", "Carries past patches", "#CBD5E1", 0.9, None),
        (v8, 250, "t=250", "Lands on plate", GRN, 1.8, ("PASS", GRN)),
    ]
    for i, (clip, t, stxt, sub, bc, blw, bdg) in enumerate(specs_c):
        ax = fig.add_axes([xs[i], row_ys[2], w, row_h])
        ag, wr, mk = compose_frame(*clip, t)
        draw_panel(ax, ag, wr, mk, stxt, sub, bc, blw, bdg)

    os.makedirs(os.path.dirname(OUT_PDF), exist_ok=True)
    fig.savefig(OUT_PDF, dpi=220, bbox_inches="tight", pad_inches=0.05)
    fig.savefig(MAIN_OUT_PDF, dpi=220, bbox_inches="tight", pad_inches=0.05)
    fig.savefig(OUT_PNG, dpi=180)
    print(f"Saved {OUT_PDF} ({os.path.getsize(OUT_PDF)/1024:.1f} KB) and {OUT_PNG}")


if __name__ == "__main__":
    main()
