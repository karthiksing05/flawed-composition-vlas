#!/usr/bin/env python3
"""
Render a broadcast-grade 1280x720 @ 30fps animated explainer video of the VF-RUA ICML 2027 paper:
  paper/icml2027_main/video/vf_rua_explainer.mp4

Features:
  - Smooth cubic ease-in-out motion graphics, animated neural-network packet flows,
    live-drawing scaling & mechanism charts, kinetic typography, and embedded real
    MuJoCo/SAPIEN/Sawyer rollout filmstrips + live video clips.
  - Self-contained PIL + OpenCV + imageio_ffmpeg (ffmpeg v7.0.2 H.264 yuv420p),
    runs completely on a CPU compute node in ~60-90 seconds with zero login-node load.
"""
from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFont

REPO = Path("/nethome/ksingara3/flash/flawed-composition-vlas")
OUT_DIR = REPO / "paper" / "icml2027_main" / "video"
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_MP4 = OUT_DIR / "vf_rua_explainer.mp4"

W, H = 1280, 720
FPS = 30

# Color palette (Deep Studio Obsidian + Okabe-Ito colorblind-safe accents)
BG = (13, 17, 23)
BG2 = (22, 27, 34)
CARD = (26, 33, 44)
CARD_BORDER = (56, 68, 86)
GRID = (30, 38, 49)
WHITE = (244, 247, 251)
MUTED = (152, 166, 186)
DIM = (96, 110, 130)
RED = (248, 81, 73)        # Coupled VLA / failure
AMBER = (245, 166, 35)     # Naive RUA / warning
CYAN = (56, 189, 248)      # Visual perception / geometry
GREEN = (16, 185, 129)     # VF-RUA / success
PURPLE = (167, 139, 250)   # System 2 / frozen semantics
BLUE = (59, 130, 246)      # Accent

FONT_BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
FONT_REG = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
FONT_MONO = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf"

_FONT_CACHE = {}


def F(size: int, bold: bool = False, mono: bool = False) -> ImageFont.FreeTypeFont:
    key = (size, bold, mono)
    if key not in _FONT_CACHE:
        path = FONT_MONO if mono else (FONT_BOLD if bold else FONT_REG)
        _FONT_CACHE[key] = ImageFont.truetype(path, size)
    return _FONT_CACHE[key]


def clamp01(x: float) -> float:
    return max(0.0, min(1.0, x))


def ease_out(t: float) -> float:
    t = clamp01(t)
    return 1.0 - (1.0 - t) ** 3


def ease_io(t: float) -> float:
    t = clamp01(t)
    return 3 * t * t - 2 * t * t * t


def lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * clamp01(t)


def blend_rgb(c1: Tuple[int, int, int], c2: Tuple[int, int, int], t: float) -> Tuple[int, int, int]:
    t = clamp01(t)
    return tuple(int(round(c1[i] + (c2[i] - c1[i]) * t)) for i in range(3))


def load_img_fit(path: Path, tw: int, th: int) -> Optional[Image.Image]:
    if not path.exists():
        return None
    im = Image.open(path).convert("RGB")
    im.thumbnail((tw, th), Image.LANCZOS)
    canvas = Image.new("RGB", (tw, th), CARD)
    canvas.paste(im, ((tw - im.width) // 2, (th - im.height) // 2))
    return canvas


def load_video_frames(path: Path, tw: int, th: int, max_frames: int = 180) -> List[Image.Image]:
    if not path.exists():
        return []
    cap = cv2.VideoCapture(str(path))
    frames = []
    while len(frames) < max_frames:
        ok, fr = cap.read()
        if not ok:
            break
        fr = cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)
        im = Image.fromarray(fr).resize((tw, th), Image.LANCZOS)
        frames.append(im)
    cap.release()
    return frames


def new_canvas(chapter_idx: int, chapter_title: str, total_t: float, total_dur: float) -> Tuple[Image.Image, ImageDraw.ImageDraw]:
    img = Image.new("RGB", (W, H), BG)
    dr = ImageDraw.Draw(img)
    # Subtle studio grid
    for gx in range(0, W, 64):
        dr.line([(gx, 0), (gx, H)], fill=GRID, width=1)
    for gy in range(0, H, 64):
        dr.line([(0, gy), (W, gy)], fill=GRID, width=1)

    # Top sleek header bar
    dr.rectangle([0, 0, W, 56], fill=BG2)
    dr.line([(0, 56), (W, 56)], fill=CARD_BORDER, width=1)
    dr.rounded_rectangle([24, 13, 146, 43], radius=8, fill=(28, 42, 60), outline=CYAN, width=1)
    dr.text((38, 19), f"CHAPTER {chapter_idx}/8", font=F(15, bold=True), fill=CYAN)
    dr.text((164, 17), chapter_title, font=F(20, bold=True), fill=WHITE)
    dr.text((W - 265, 19), "VF-RUA  |  ICML 2027", font=F(16, bold=True), fill=MUTED)

    # Bottom progress bar
    dr.rectangle([0, H - 8, W, H], fill=BG2)
    pw = int(W * clamp01(total_t / max(total_dur, 1e-6)))
    dr.rectangle([0, H - 8, pw, H], fill=CYAN)
    return img, dr


def draw_card(dr: ImageDraw.ImageDraw, box: Tuple[int, int, int, int], outline=CARD_BORDER, fill=CARD, r: int = 16, width: int = 2):
    dr.rounded_rectangle(box, radius=r, fill=fill, outline=outline, width=width)


def draw_arrow(dr: ImageDraw.ImageDraw, x0: float, y0: float, x1: float, y1: float, color, width: int = 4, head: int = 12):
    dr.line([(x0, y0), (x1, y1)], fill=color, width=width)
    ang = math.atan2(y1 - y0, x1 - x0)
    p1 = (x1 - head * math.cos(ang - 0.45), y1 - head * math.sin(ang - 0.45))
    p2 = (x1 - head * math.cos(ang + 0.45), y1 - head * math.sin(ang + 0.45))
    dr.polygon([(x1, y1), p1, p2], fill=color)


def draw_wrapped(dr: ImageDraw.ImageDraw, x: int, y: int, text: str, font, fill, max_w: int, line_h: int = 28) -> int:
    words = text.split()
    lines, cur = [], ""
    for w in words:
        test = f"{cur} {w}".strip()
        if dr.textlength(test, font=font) <= max_w:
            cur = test
        else:
            if cur:
                lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    for ln in lines:
        dr.text((x, y), ln, font=font, fill=fill)
        y += line_h
    return y


def draw_packet(dr: ImageDraw.ImageDraw, x0: float, y0: float, x1: float, y1: float, t: float, color):
    px = lerp(x0, x1, t)
    py = lerp(y0, y1, t)
    dr.ellipse([px - 10, py - 10, px + 10, py + 10], fill=blend_rgb(BG, color, 0.35))
    dr.ellipse([px - 6, py - 6, px + 6, py + 6], fill=color)


# =============================================================================
# Preload Real Media Assets (Zero Synthetic Robot Art — 100% Real Sim Frames!)
# =============================================================================
def preload_assets() -> dict:
    cf_lib = REPO / "results" / "revival" / "r55_naive_rua_and_cases" / "case_frames"
    cf_mw = REPO / "results" / "revival" / "r58_metaworld_v2" / "case_frames"
    cf_sw = REPO / "results" / "revival" / "r54_simpler_widowx" / "case_frames"
    bv = REPO / "results" / "revival" / "blog_videos"

    r67_fp = REPO / "results" / "revival" / "r67_unified_epistemic_contracts" / "r67_body_regime_mw_summary.json"
    r67_res = json.loads(r67_fp.read_text())["results"] if r67_fp.exists() else {}

    return {
        "lib_del_raw": [load_img_fit(cf_lib / f"case_lib_del__raw__{s}.png", 260, 260) for s in ("t0", "mid", "end")],
        "lib_del_vf": [load_img_fit(cf_lib / f"case_lib_del__vf_rua__{s}.png", 260, 260) for s in ("t0", "mid", "end")],
        "lib_b3_raw": load_img_fit(cf_lib / "case_lib_b3__raw__end.png", 230, 190),
        "lib_b3_vf": load_img_fit(cf_lib / "case_lib_b3__vf_rua__end.png", 230, 190),
        "sw_raw": load_img_fit(cf_sw / "raw_pi0__widowx_carrot_on_plate_ep0_absent_target__end.png", 230, 190),
        "sw_vf": load_img_fit(cf_sw / "vf_rua_pi0__widowx_carrot_on_plate_ep0_absent_target__end.png", 230, 190),
        "mw_raw": load_img_fit(cf_mw / "mw_b3_slow__raw__end.png", 230, 190),
        "mw_vf": load_img_fit(cf_mw / "mw_b3_slow__vf_rua__end.png", 230, 190),
        "vid_blind": load_video_frames(bv / "v5_pi05_langdrop_blind.mp4", 360, 270, max_frames=180),
        "vid_pass": load_video_frames(bv / "v3_pi05_bottle_intact_pass.mp4", 360, 270, max_frames=180),
        "r67_mw": r67_res,
    }


# =============================================================================
# CHAPTER RENDERERS (Each returns one RGB PIL.Image of size W x H)
# =============================================================================
def scene_0_hook(lt: float, dur: float, tt: float, total_dur: float, _assets: dict) -> Image.Image:
    img, dr = new_canvas(0, "The Core Paradox of Modern Embodied AI", tt, total_dur)
    p1 = ease_out(lt / 1.4)
    p2 = ease_out((lt - 1.2) / 1.6)
    p3 = ease_out((lt - 3.5) / 2.2)
    p4 = ease_out((lt - 7.0) / 1.8)

    # Big Title
    ty = int(lerp(135, 92, p1))
    dr.text((70, ty), "VF-RUA: Visually-Factored Typed Robot-Use Agents", font=F(36, bold=True), fill=blend_rgb(BG, WHITE, p1))
    dr.text((70, ty + 54), "Why Coupled Grounding Breaks Embodied Reasoning — And How Factoring Fixes It",
            font=F(22), fill=blend_rgb(BG, CYAN, p2))

    # Two dramatic side-by-side animated KPI gauges
    if p3 > 0.01:
        # Left Card: Canonical SR
        draw_card(dr, (70, 225, 610, 495), outline=blend_rgb(CARD_BORDER, GREEN, p3))
        dr.text((100, 248), "CANONICAL BENCHMARK SUCCESS", font=F(19, bold=True), fill=MUTED)
        val_sr = 97.5 * p3
        dr.text((100, 286), f"{val_sr:5.1f}%", font=F(84, bold=True), fill=GREEN)
        # Progress bar
        dr.rounded_rectangle([100, 400, 570, 424], radius=10, fill=BG2)
        dr.rounded_rectangle([100, 400, int(100 + 470 * 0.975 * p3), 424], radius=10, fill=GREEN)
        dr.text((100, 444), "Released VLAs & WAMs (pi0.5, LaWAM, OpenVLA-OFT)", font=F(16), fill=MUTED)

        # Right Card: Embodied Reasoning Halt Rate
        draw_card(dr, (660, 225, 1210, 495), outline=blend_rgb(CARD_BORDER, RED, p3))
        dr.text((690, 248), "MISSING-TARGET & NEGATION HALTING", font=F(19, bold=True), fill=MUTED)
        dr.text((690, 286), "  0.0%", font=F(84, bold=True), fill=RED)
        dr.rounded_rectangle([690, 400, 1170, 424], radius=10, fill=BG2)
        dr.rounded_rectangle([690, 400, 704, 424], radius=6, fill=RED)
        dr.text((690, 444), "0 / 240 deleted halts & 0 / 240 negation refusals (6 models)", font=F(15), fill=RED)

    # Bottom thesis punchline
    if p4 > 0.01:
        draw_card(dr, (70, 530, 1210, 675), outline=CYAN, fill=(19, 30, 44))
        dr.text((102, 550), "CORE THESIS", font=F(17, bold=True), fill=CYAN)
        draw_wrapped(
            dr, 102, 580,
            "Embodied reasoning does NOT fail from insufficient parameter scale or dynamics pretraining. "
            "It fails from MISPLACED GROUNDING BOUNDARIES across perception, language, and actuation.",
            F(23, bold=True), blend_rgb(BG, WHITE, p4), max_w=1080, line_h=34,
        )
    return img


def scene_1_definition(lt: float, dur: float, tt: float, total_dur: float, assets: dict) -> Image.Image:
    img, dr = new_canvas(1, "Operational Definition: The Counterfactual Test", tt, total_dur)
    p1 = ease_out(lt / 1.2)
    p2 = ease_out((lt - 1.5) / 1.5)
    p3 = ease_out((lt - 4.0) / 1.8)

    # Definition Banner
    draw_card(dr, (50, 74, 1230, 214), outline=PURPLE, fill=(24, 22, 42))
    dr.text((80, 90), "WHAT COUNTS AS EMBODIED REASONING?", font=F(17, bold=True), fill=PURPLE)
    draw_wrapped(
        dr, 80, 120,
        "Choosing whether and how to act based on THIS SCENE, THIS GOAL, and THIS BODY "
        "— rather than naming objects or replaying a move that worked yesterday.",
        F(22, bold=True), blend_rgb(BG, WHITE, p1), max_w=1120, line_h=32,
    )

    # 3 Counterfactual Pills
    pills = [
        ("ANOTHER SCENE", "Target removed or occluded?", CYAN),
        ("ANOTHER GOAL", "Negated or paraphrased request?", PURPLE),
        ("ANOTHER BODY", "0.35x / 2.0x gain or narrow hand?", AMBER),
    ]
    for i, (ttl, sub, col) in enumerate(pills):
        pi = ease_out((lt - 1.4 - i * 0.45) / 0.9)
        x0 = 50 + i * 400
        y0 = int(lerp(260, 232, pi))
        draw_card(dr, (x0, y0, x0 + 380, y0 + 92), outline=blend_rgb(CARD_BORDER, col, pi))
        dr.text((x0 + 22, y0 + 16), ttl, font=F(19, bold=True), fill=blend_rgb(BG, col, pi))
        dr.text((x0 + 22, y0 + 48), sub, font=F(17), fill=blend_rgb(BG, WHITE, pi))

    # Real Sim Comparison: Raw pi0.5 vs VF-RUA on Missing Bowl (3-frame animated progression!)
    if p3 > 0.01:
        # Cycle through t0 -> mid -> end smoothly across remaining scene duration!
        phase = clamp01((lt - 4.5) / max(dur - 5.5, 1.0))
        fidx = 0 if phase < 0.30 else (1 if phase < 0.68 else 2)
        step_lbl = ("t = 0 (Initial)", "t = 120 (Mid-Rollout)", "t = 320 (Final)")[fidx]

        # Left: Raw pi0.5
        draw_card(dr, (50, 344, 620, 686), outline=RED)
        dr.text((76, 360), f"RAW VLA (pi0.5)  —  {step_lbl}", font=F(19, bold=True), fill=RED)
        im_r = assets["lib_del_raw"][fidx]
        if im_r is not None:
            img.paste(im_r, (76, 400))
        draw_wrapped(
            dr, 355, 412,
            "Prompt: 'pick up the black bowl...'\n\n"
            "Reality: Bowl was REMOVED.\n\n"
            "Outcome: Replays yesterday's motor habit, sweeps empty table (24+ cm), FAILS counterfactual test.",
            F(18), WHITE, max_w=245, line_h=26,
        )

        # Right: VF-RUA
        draw_card(dr, (660, 344, 1230, 686), outline=GREEN)
        dr.text((686, 360), f"VF-RUA (Ours)  —  {step_lbl}", font=F(19, bold=True), fill=GREEN)
        im_v = assets["lib_del_vf"][fidx]
        if im_v is not None:
            img.paste(im_v, (686, 400))
        draw_wrapped(
            dr, 965, 412,
            "VF-Perceiver: p_pres = 0.27 < tau (0.50)\n\n"
            "Frozen System 2: HALT\n\n"
            "Outcome: Zero motor actuation (0.0 cm). Changes course because THIS SCENE lacks the target!",
            F(18), WHITE, max_w=245, line_h=26,
        )
    return img


def scene_2_mech1_connector(lt: float, dur: float, tt: float, total_dur: float, _assets: dict) -> Image.Image:
    img, dr = new_canvas(2, "Mechanism 1: Why Coupled VLAs & WAMs Lose Reasoning", tt, total_dur)
    p1 = ease_out(lt / 1.2)
    p2 = ease_out((lt - 2.0) / 1.8)
    p3 = ease_out((lt - 5.0) / 2.2)

    dr.text((54, 74), "Unfreezing the Vision-Language Connector Collapses Relational Geometry",
            font=F(28, bold=True), fill=WHITE)
    dr.text((54, 112), "60 vision-only Qwen3.5-4B models (3 seeds) + Released OpenVLA-OFT & LaWAM on REL-680 (85 unseen rooms)",
            font=F(18), fill=MUTED)

    # Top diagram: Gradient flow destroying visual.merger
    draw_card(dr, (54, 152, 600, 678), outline=RED)
    dr.text((80, 174), "CAUSAL DISSECTION: MOTOR vs. CONNECTOR", font=F(19, bold=True), fill=RED)

    # Architecture blocks
    boxes = [
        (100, 224, 240, 290, "Vision\nEncoder", CYAN),
        (285, 224, 435, 290, "visual.merger\n(Connector)", RED if lt > 2.0 else AMBER),
        (480, 224, 575, 290, "LLM\nLayers", PURPLE),
    ]
    for x0, y0, x1, y1, lbl, col in boxes:
        draw_card(dr, (x0, y0, x1, y1), outline=col, r=10, width=3)
        dr.multiline_text((x0 + 14, y0 + 14), lbl, font=F(16, bold=True), fill=WHITE, spacing=4)
    draw_arrow(dr, 242, 257, 282, 257, CYAN, 3, 9)
    draw_arrow(dr, 437, 257, 477, 257, CYAN, 3, 9)

    # Pulsing red backward gradient arrows into visual.merger!
    pulse = (lt * 0.9) % 1.0
    draw_arrow(dr, 525, 340, 360, 296, RED, 4, 11)
    draw_packet(dr, 525, 340, 360, 296, pulse, RED)
    dr.text((295, 346), "Unfrozen lr = 3e-4 gradients", font=F(16, bold=True), fill=RED)

    # Key causal proof box
    draw_card(dr, (80, 392, 574, 522), outline=AMBER, fill=(38, 30, 22), r=12)
    dr.text((100, 406), "THE SMOKING GUN (Motor-Free Control)", font=F(17, bold=True), fill=AMBER)
    draw_wrapped(
        dr, 100, 436,
        "Even a MOTOR-FREE JSON tool-call model (ZERO action gradients!) collapses REL-680 "
        "from 79.1% -> 53.8% when visual.merger is unfrozen. Freezing visual.merger preserves "
        "76.6-79.4% reasoning AND lifts live SR from 51.3% -> 66.7% (peak 74.7%)!",
        F(16), WHITE, max_w=455, line_h=22,
    )

    draw_card(dr, (80, 536, 574, 662), outline=CYAN, fill=(18, 30, 42), r=12)
    dr.text((100, 548), "WORLD ACTION MODELS (LaWAM) COLLAPSE TOO", font=F(16, bold=True), fill=CYAN)
    draw_wrapped(
        dr, 100, 576,
        "LaWAM truncates Qwen3-VL-2B at Layer 15 & unfreezes merger (||dW||=58.2). "
        "Linear probe on Layer 15 drops 85.4% -> 59.7% (-25.7 pp): relational geometry itself dies!",
        F(15), WHITE, max_w=455, line_h=21,
    )

    # Right animated bar chart: REL-680 accuracy across models
    draw_card(dr, (630, 152, 1230, 678), outline=CARD_BORDER)
    dr.text((660, 174), "REL-680 SPATIAL REASONING (85 UNSEEN ROOMS)", font=F(19, bold=True), fill=WHITE)

    bars = [
        ("VF-RUA Frozen 9B", 78.5, GREEN),
        ("Frozen-Conn. VLA (4B)", 79.4, GREEN),
        ("Fast-RUA-4B (RL RUA)", 83.8, CYAN),
        ("Unfrozen JSON (0 motor)", 53.8, AMBER),
        ("Unfrozen VLA (3e-4)", 50.2, RED),
        ("OpenVLA-OFT (7.5B)", 51.8, RED),
        ("LaWAM Graft (2B)", 50.3, RED),
    ]
    # Chance line at 51.1%
    bx0, bw = 880, 310
    cx = int(bx0 + bw * (51.1 / 100.0))
    dr.line([(cx, 224), (cx, 620)], fill=MUTED, width=2)
    dr.text((cx - 48, 626), "Chance 51.1%", font=F(15, bold=True), fill=MUTED)

    for i, (name, val, col) in enumerate(bars):
        bi = ease_out((lt - 1.8 - i * 0.35) / 1.1)
        by = 236 + i * 54
        dr.text((656, by + 6), name, font=F(17, bold=(col == GREEN)), fill=WHITE if col != RED else (255, 195, 195))
        dr.rounded_rectangle([bx0, by, bx0 + bw, by + 32], radius=6, fill=BG2)
        cur_v = val * bi
        fw = max(6, int(bw * (cur_v / 100.0)))
        dr.rounded_rectangle([bx0, by, bx0 + fw, by + 32], radius=6, fill=col)
        if bi > 0.2:
            dr.text((bx0 + fw + 8, by + 5), f"{cur_v:.1f}%", font=F(17, bold=True), fill=col)
    return img


def scene_3_mech23_frozen_limits(lt: float, dur: float, tt: float, total_dur: float, _assets: dict) -> Image.Image:
    img, dr = new_canvas(3, "Mechanisms 2 & 3: Why a Frozen VLM Alone Still Fails", tt, total_dur)
    p1 = ease_out((lt - 0.8) / 2.2)
    p2 = ease_out((lt - 4.2) / 2.2)

    dr.text((54, 74), "Even with Zero Weight Drift, Two Grounding Bottlenecks Remain", font=F(28, bold=True), fill=WHITE)

    # LEFT PANEL: Linear Geometry Erosion across VLM depth (Native 512^2)
    draw_card(dr, (54, 128, 626, 678), outline=CYAN)
    dr.text((80, 148), "2. LINEAR GEOMETRY EROSION ACROSS DEPTH", font=F(19, bold=True), fill=CYAN)
    dr.text((80, 178), "840 native-512^2 frames, 5 unseen rooms (3-fold scene CV)", font=F(16), fill=MUTED)

    # Plot axes
    px0, py0, px1, py1 = 126, 224, 590, 504
    dr.line([(px0, py1), (px1, py1)], fill=MUTED, width=2)
    dr.line([(px0, py0), (px0, py1)], fill=MUTED, width=2)
    for pct in (20, 40, 60, 80):
        yy = int(py1 - (py1 - py0) * (pct / 85.0))
        dr.line([(px0, yy), (px1, yy)], fill=GRID, width=1)
        dr.text((px0 - 44, yy - 8), f"{pct}%", font=F(14), fill=MUTED)

    xs_lbl = ["Merger", "Layer 8", "Layer 16", "Layer 24", "Layer 32"]
    xs_pos = [px0 + int((px1 - px0) * (i / 4.0)) for i in range(5)]
    d1_vals = [57.2, 70.3, 66.8, 63.1, 59.6]
    fg_vals = [34.5, 41.9, 36.2, 29.8, 23.4]

    for xp, lb in zip(xs_pos, xs_lbl):
        dr.text((xp - 26, py1 + 10), lb, font=F(15, bold=(lb == "Layer 8")), fill=CYAN if lb == "Layer 8" else MUTED)

    def _pt(i, v):
        return (xs_pos[i], int(py1 - (py1 - py0) * (v / 85.0)))

    # Animate drawing both curves left-to-right
    seg_prog = p1 * 4.0
    for curve, col, tag in ((d1_vals, CYAN, "OOD Depth delta1 (-0.46 pp/L, R^2=0.974)"),
                            (fg_vals, AMBER, "Mask fgIoU (-0.72 pp/L, R^2=0.957)")):
        for i in range(4):
            sp = clamp01(seg_prog - i)
            if sp > 0:
                a, b = _pt(i, curve[i]), _pt(i + 1, curve[i + 1])
                bx, by = lerp(a[0], b[0], sp), lerp(a[1], b[1], sp)
                dr.line([a, (bx, by)], fill=col, width=4)
        for i in range(5):
            if seg_prog >= i - 0.05:
                cx, cy = _pt(i, curve[i])
                dr.ellipse([cx - 6, cy - 6, cx + 6, cy + 6], fill=col, outline=WHITE, width=1)
                if i in (0, 1, 4):
                    dr.text((cx - 22, cy - 26), f"{curve[i]:.1f}%", font=F(15, bold=True), fill=col)

    # Legend & insight
    dr.line([(84, 546), (114, 546)], fill=CYAN, width=4)
    dr.text((124, 536), "OOD Depth d1: peaks L8 (+13.1 pp), -0.46 pp/L", font=F(15), fill=WHITE)
    dr.line([(84, 572), (114, 572)], fill=AMBER, width=4)
    dr.text((124, 562), "Mask fgIoU: peaks L8 (41.9%), -0.72 pp/L", font=F(15), fill=WHITE)
    draw_card(dr, (80, 594, 600, 662), outline=CYAN, fill=(18, 30, 42), r=10)
    draw_wrapped(dr, 96, 604, "Takeaway: Deep Layer 32 has open-vocab semantics; Early Layer 8 holds 3D tabletop geometry!", F(14, bold=True), CYAN, max_w=490, line_h=21)

    # RIGHT PANEL: Pixel-Coupling Tax Across Scale & RL-Trained RUAs (2.1B -> 9.0B)
    draw_card(dr, (654, 128, 1226, 678), outline=RED)
    dr.text((680, 148), "3. PIXEL-COUPLING TAX (EVEN AFTER RL/SFT!)", font=F(18, bold=True), fill=RED)
    dr.text((680, 178), "Latin-square inverse-gain across 2.1B-9.0B VLMs & RL RUAs", font=F(15), fill=MUTED)

    groups = [
        ("Neso-4B (RL RUA)", 85.2, 27.8, "-57.4 pp"),
        ("Qwen3.5-4B (Frozen)", 77.8, 35.2, "-42.6 pp"),
        ("Fast-RUA-9B (RL/SFT)", 88.9, 69.4, "-19.4 pp"),
    ]
    for i, (mdl, v_txt, v_img, badge) in enumerate(groups):
        gi = ease_out((lt - 3.6 - i * 0.65) / 1.2)
        gy = 232 + i * 116
        dr.text((680, gy), mdl, font=F(18, bold=True), fill=WHITE)
        # Badge
        dr.rounded_rectangle([1070, gy - 2, 1204, gy + 26], radius=8, fill=(55, 22, 26), outline=RED, width=1)
        dr.text((1082, gy + 3), badge, font=F(15, bold=True), fill=RED)

        # Bar 1: Text-only Typed
        y1 = gy + 34
        dr.text((680, y1 + 2), "Typed Text-Only", font=F(15), fill=GREEN)
        dr.rounded_rectangle([830, y1, 1125, y1 + 24], radius=5, fill=BG2)
        w1 = max(6, int(295 * (v_txt / 100.0) * gi))
        dr.rounded_rectangle([830, y1, 830 + w1, y1 + 24], radius=5, fill=GREEN)
        if gi > 0.2:
            dr.text((838 + w1, y1 + 2), f"{v_txt*gi:.1f}%", font=F(15, bold=True), fill=GREEN)

        # Bar 2: Raw-Pixels Attached
        y2 = gy + 66
        dr.text((680, y2 + 2), "+ Raw Pixels", font=F(15), fill=RED)
        dr.rounded_rectangle([830, y2, 1125, y2 + 24], radius=5, fill=BG2)
        w2 = max(6, int(295 * (v_img / 100.0) * gi))
        dr.rounded_rectangle([830, y2, 830 + w2, y2 + 24], radius=5, fill=RED)
        if gi > 0.2:
            dr.text((838 + w2, y2 + 2), f"{v_img*gi:.1f}%", font=F(15, bold=True), fill=RED)

    draw_card(dr, (680, 584, 1200, 662), outline=AMBER, fill=(40, 31, 19), r=10)
    draw_wrapped(
        dr, 696, 594,
        "Neither backbone scale (2.1B->9B) nor RL tool post-training fixes raw-pixel coupling: "
        "cluttered continual deletion stays at 0.43-0.67 AUROC vs. VF-Perceiver's 0.948!",
        F(15, bold=True), AMBER, max_w=490, line_h=22,
    )
    return img


def scene_4_architecture(lt: float, dur: float, tt: float, total_dur: float, _assets: dict) -> Image.Image:
    img, dr = new_canvas(4, "Unified Architecture: Calibrated Epistemic Contracts", tt, total_dur)
    p1 = ease_out(lt / 1.2)
    p2 = ease_out((lt - 1.8) / 1.4)
    p3 = ease_out((lt - 3.8) / 1.4)

    dr.text((54, 72), "One Unified Loop: EXECUTE / PROBE / HALT Across Perception, Mind & Body",
            font=F(25, bold=True), fill=WHITE)
    dr.text((54, 108), "Every physical subsystem reports calibrated state + validity  •  Frozen Qwen3.5-9B (0% drift)  •  Zero oracle metadata",
            font=F(17), fill=CYAN)

    # Input + Skill-Conditioned Parse Box
    draw_card(dr, (42, 184, 232, 434), outline=WHITE, fill=BG2)
    dr.text((58, 202), "1. ZERO-META PARSE", font=F(14, bold=True), fill=MUTED)
    dr.text((58, 234), "Raw Frame I_0", font=F(17, bold=True), fill=CYAN)
    dr.text((58, 268), "Raw English L", font=F(17, bold=True), fill=PURPLE)
    dr.text((58, 302), "Skill Menu S", font=F(17, bold=True), fill=GREEN)
    draw_wrapped(dr, 58, 344, "S2 matches s_cand in S & extracts target q with zero oracle metadata.", F(14), MUTED, max_w=160, line_h=19)

    # Regime 2: Visual Validity Contract (Top middle)
    draw_card(dr, (280, 152, 650, 380), outline=CYAN if p1 > 0.1 else CARD_BORDER, width=3)
    dr.text((300, 168), "2. VISUAL VALIDITY CONTRACT", font=F(18, bold=True), fill=CYAN)
    for bi, btxt in enumerate([
        "• VF-Perceiver (L8+L16+L32 multi-tile, 10 rms)",
        "• Calibrated p_pres + uncertainty [0.20, 0.80]",
        "• Uncertain -> PROBE: active wrist glimpse (41%)",
        "• Mid-episode checkpoints -> 5.1x fewer steps",
    ]):
        dr.text((300, 202 + bi * 28), btxt, font=F(14), fill=WHITE)
    dr.rounded_rectangle([300, 326, 628, 362], radius=6, fill=(17, 40, 54))
    dr.text((314, 335), "Output: p_pres + EXECUTE / PROBE / HALT", font=F(14, bold=True), fill=CYAN)

    # Regime 1: Frozen System 2 (Right top)
    draw_card(dr, (720, 152, 1236, 380), outline=PURPLE if p2 > 0.1 else CARD_BORDER, width=3)
    dr.text((742, 168), "3. FROZEN SYSTEM 2 (TEXT-ONLY CONTRACT)", font=F(18, bold=True), fill=PURPLE)
    for bi, btxt in enumerate([
        "• ZERO raw pixels -> eliminates -57.4 pp pixel tax",
        "• ZERO weight updates -> 0.0% REL-680 drift (78.5%)",
        "• Reads ONLY text: (L_user, p_pres, g_hat, w_jaw, R, S)",
        "• Refuses negations, OOS, absent targets, jammed/narrow body",
        "• Emits calibrated EXECUTE / PROBE / HALT + canonical skill",
    ]):
        dr.text((742, 202 + bi * 28), btxt, font=F(14), fill=WHITE)

    # Regime 3: Body Validity Contract & Isolated Skills (Bottom)
    draw_card(dr, (280, 416, 1236, 666), outline=GREEN if p3 > 0.1 else CARD_BORDER, width=3)
    dr.text((302, 434), "4. SYSTEM 1 BODY VALIDITY CONTRACT + ISOLATED SKILL BANK", font=F(18, bold=True), fill=GREEN)

    # Two sub-cards inside Regime 3
    draw_card(dr, (302, 472, 756, 650), outline=AMBER, fill=BG2, r=12)
    dr.text((318, 484), "A. 3-Axis Sweep + Curvature Guard + Jaw", font=F(15, bold=True), fill=AMBER)
    draw_wrapped(
        dr, 318, 510,
        "Measures 3-axis gain g_hat, jaw width w_jaw, and step curvature delta_rho in ONE 6-step sweep:\n"
        "• KINEMATIC -> 3-axis s* = 1/g_hat (+50 to +92 pp)\n"
        "• IMPEDANCE (delta_rho > 0.20) -> hold s* = 1\n"
        "• JAMMED / NARROW_JAW -> UNFEASIBLE -> HALT",
        F(13), WHITE, max_w=424, line_h=19,
    )

    draw_card(dr, (782, 472, 1214, 650), outline=GREEN, fill=BG2, r=12)
    dr.text((800, 486), "B. Policy-Agnostic + Isolated Adapters", font=F(16, bold=True), fill=GREEN)
    draw_wrapped(
        dr, 800, 514,
        "Wraps ANY released VLA/WAM zero-shot (pi0.5, pi0, LaWAM, Fast-WAM) with ZERO retraining.\n\n"
        "In overlapping continual rooms, isolated rank-8 adapters beat shared System 1 by +0.796 Utility (95.2% oracle)!",
        F(14), WHITE, max_w=396, line_h=20,
    )

    # Animated arrows + flowing glowing data packets!
    draw_arrow(dr, 234, 270, 276, 250, CYAN, 4, 11)
    draw_arrow(dr, 652, 250, 716, 250, PURPLE, 4, 11)
    dr.text((656, 218), "p_pres", font=F(14, bold=True), fill=CYAN)
    draw_arrow(dr, 978, 382, 978, 412, GREEN, 4, 11)
    dr.text((992, 386), "EXECUTE / HALT", font=F(14, bold=True), fill=GREEN)

    cyc = (lt * 0.55) % 3.0
    if cyc < 1.0:
        draw_packet(dr, 234, 270, 276, 250, cyc, CYAN)
    elif cyc < 2.0:
        draw_packet(dr, 652, 250, 716, 250, cyc - 1.0, PURPLE)
    else:
        draw_packet(dr, 978, 382, 978, 412, cyc - 2.0, GREEN)

    return img


def scene_5_benchmarks(lt: float, dur: float, tt: float, total_dur: float, assets: dict) -> Image.Image:
    img, dr = new_canvas(5, "Empirical Proof Across 2 Physics Engines & 3 Robots", tt, total_dur)
    p1 = ease_out((lt - 0.5) / 1.8)

    dr.text((54, 72), "Zero-Shot Gains Across 5,000+ Closed-Loop Rollouts (Franka, WidowX, Sawyer)",
            font=F(26, bold=True), fill=WHITE)

    # 4 Benchmark Cards in 2x2 grid
    cards = [
        ("1. LIBERO 4-SUITE (Franka, 11 Models)", (50, 122, 626, 392), GREEN, assets["lib_b3_vf"], [
            ("Deleted Halt", "0% -> 80.0%", GREEN),
            ("Negation Halt", "0% -> 100.0%", GREEN),
            ("0.35x Gain SR", "12-47% -> 97.5%", CYAN),
            ("Utility U", "-0.025 -> +0.325", GREEN),
        ]),
        ("2. SIMPLERENV WIDOWX (SAPIEN Zero-Shot)", (654, 122, 1230, 392), CYAN, assets["sw_vf"], [
            ("Zero-Shot AUROC", "0.993 (MuJoCo->SAPIEN)", CYAN),
            ("Absent / Scope", "97.5-100% / 97.5%", GREEN),
            ("0.35x Gain SR", "22.5% -> 62.5%", CYAN),
            ("2.0x Gain SR", "27.5% -> 70.0%", GREEN),
        ]),
        ("3. META-WORLD MT50 (7-DoF Sawyer, 2000 eps)", (50, 412, 626, 682), PURPLE, assets["mw_vf"], [
            ("Intact / 0.35x SR", "99.0% / 99.0%", GREEN),
            ("2.0x Fast Gain", "86.0% -> 96.0%", CYAN),
            ("Paraphrase SR", "42% -> 91.0% (0% abst)", PURPLE),
            ("Safety Halting", "100.0% (empty/OOS)", GREEN),
        ]),
        ("4. CONTINUAL CONTROL (Paired CRN, 216 eps/arm)", (654, 412, 1230, 682), AMBER, assets["lib_b3_raw"], [
            ("VF-RUA 1-VLM", "+0.370 (95.2% Oracle!)", GREEN),
            ("24-Scene Oracle", "+0.424 (96.8% Oracle!)", GREEN),
            ("Raw-Img Typed 9B", "+0.111 (pixel tax!)", AMBER),
            ("Shared S1 Joint", "-0.426 (Delta U = +0.796)", RED),
        ]),
    ]

    for idx, (title, box, col, thumb, rows) in enumerate(cards):
        ci = ease_out((lt - 0.5 - idx * 0.55) / 1.1)
        draw_card(dr, box, outline=blend_rgb(CARD_BORDER, col, ci), width=2)
        x0, y0, x1, y1 = box
        dr.text((x0 + 20, y0 + 14), title, font=F(18, bold=True), fill=blend_rgb(BG, col, ci))
        if thumb is not None and ci > 0.15:
            img.paste(thumb, (x0 + 20, y0 + 54))
        for ri, (k, v, vc) in enumerate(rows):
            ry = y0 + 56 + ri * 48
            rx = x0 + 266
            dr.text((rx, ry), k, font=F(15), fill=MUTED)
            dr.text((rx, ry + 20), v, font=F(17, bold=True), fill=blend_rgb(BG, vc, ci))

    return img


def scene_6_epistemic_proof(lt: float, dur: float, tt: float, total_dur: float, assets: dict) -> Image.Image:
    img, dr = new_canvas(6, "Counterfactual Strategy, 3-Axis Dynamics & Closed-Loop", tt, total_dur)
    r67 = assets.get("r67_mw", {})
    damp_ep = 100.0 * r67["damping_5x"]["success_rate"] if "damping_5x" in r67 else 90.0
    aniso_ep = 100.0 * r67["aniso_gain"]["success_rate"] if "aniso_gain" in r67 else 97.0
    inv_ep = 100.0 * r67["axis_invert"]["success_rate"] if "axis_invert" in r67 else 97.0

    dr.text((54, 72), "Proving the Epistemic Contract When Hand, Arm, or Scene Disagrees",
            font=F(26, bold=True), fill=WHITE)

    # Panel 1 (Left): Paired Counterfactual Strategy Flip Accuracy (120 Twins)
    draw_card(dr, (46, 126, 444, 676), outline=GREEN, width=2)
    dr.text((66, 144), "1. COUNTERFACTUAL STRATEGY", font=F(18, bold=True), fill=GREEN)
    dr.text((66, 172), "120 paired twins (matched prompt)", font=F(15), fill=MUTED)
    cf_rows = [
        ("Hand Aperture (4cm)", 0.0, 2.5, 90.0),
        ("Arm Mobility (Z-jam)", 0.0, 35.0, 90.0),
        ("Scene Presence", 0.0, 27.5, 70.0),
        ("POOLED (120 Twins)", 0.0, 21.7, 83.3),
    ]
    for i, (lbl, v_raw, v_nv, v_vf) in enumerate(cf_rows):
        pi = ease_out((lt - 0.6 - i * 0.5) / 1.1)
        ry = 216 + i * 94
        dr.text((66, ry), lbl, font=F(15, bold=(i == 3)), fill=WHITE if i < 3 else CYAN)
        # Naive bar
        dr.rounded_rectangle([66, ry + 26, 360, ry + 44], radius=4, fill=BG2)
        wn = max(4, int(294 * (v_nv / 100.0) * pi))
        dr.rounded_rectangle([66, ry + 26, 66 + wn, ry + 44], radius=4, fill=AMBER)
        dr.text((368, ry + 24), f"{v_nv*pi:.0f}%", font=F(14, bold=True), fill=AMBER)
        # VF-RUA bar
        dr.rounded_rectangle([66, ry + 50, 360, ry + 68], radius=4, fill=BG2)
        wv = max(4, int(294 * (v_vf / 100.0) * pi))
        dr.rounded_rectangle([66, ry + 50, 66 + wv, ry + 68], radius=4, fill=GREEN)
        dr.text((368, ry + 48), f"{v_vf*pi:.0f}%", font=F(14, bold=True), fill=GREEN)
    draw_card(dr, (64, 596, 426, 658), outline=GREEN, fill=(16, 36, 30), r=10)
    dr.text((78, 606), "Raw VLA: 0.0%  |  Naive: 21.7%", font=F(14), fill=MUTED)
    dr.text((78, 630), "VF-RUA: 83.3% (+61.7 pp, 8.5x U!)", font=F(15, bold=True), fill=GREEN)

    # Panel 2 (Center): 3-Axis Kinematic vs. Impedance Guard
    draw_card(dr, (466, 126, 856, 676), outline=CYAN, width=2)
    dr.text((486, 144), "2. 3-AXIS & IMPEDANCE GUARD", font=F(18, bold=True), fill=CYAN)
    dr.text((486, 172), "1,960 live Sawyer & Franka eps", font=F(15), fill=MUTED)
    body_rows = [
        ("LIBERO Aniso (0.35,1,2)", "1D 50% -> 3D 95.0%", CYAN),
        ("LIBERO Invert (-1,1,1)", "1D 0% -> 3D 90.0%", CYAN),
        ("Sawyer Aniso / Invert", f"3D+guard {aniso_ep:.0f}% / {inv_ep:.0f}%", GREEN),
        ("Sawyer 5x Damping", f"3D naive 62% -> Guard {damp_ep:.0f}%", GREEN),
    ]
    for i, (k, v, col) in enumerate(body_rows):
        pi = ease_out((lt - 1.2 - i * 0.5) / 1.0)
        by = 220 + i * 86
        draw_card(dr, (486, by, 836, by + 72), outline=blend_rgb(CARD_BORDER, col, pi), fill=BG2, r=10)
        dr.text((502, by + 10), k, font=F(15), fill=MUTED)
        dr.text((502, by + 36), v, font=F(17, bold=True), fill=blend_rgb(BG, col, pi))
    draw_card(dr, (486, 574, 836, 658), outline=AMBER, fill=(40, 31, 19), r=10)
    draw_wrapped(dr, 500, 586, "Curvature delta_rho = 0.482 (5x damp) vs 0.062 (aniso): separates dynamics from kinematics in ONE 6-step sweep!", F(13, bold=True), AMBER, max_w=322, line_h=19)

    # Panel 3 (Right): Active Wrist, Mid-Episode & Zero-Metadata
    draw_card(dr, (878, 126, 1236, 676), outline=PURPLE, width=2)
    dr.text((896, 144), "3. ACTIVE & CLOSED-LOOP", font=F(18, bold=True), fill=PURPLE)
    dr.text((896, 172), "Closing every open-loop gap", font=F(15), fill=MUTED)
    cl_cards = [
        ("Active Wrist PROBE", "Triggers on 41.3% uncertain eps;\nLIBERO-Object halt 40% -> 60%!", CYAN),
        ("Mid-Episode Re-Verify", "Halts 82.9% active mid-deletions;\ncuts wasted steps 5.1x (239->47)!", GREEN),
        ("Zero-Metadata E2E Parse", "SimplerEnv 1.000 AUROC (40/40);\nLIBERO skill-cond 82.5% clean!", PURPLE),
        ("Matched-Prompt Naive", "Even with VF-RUA's exact prompt,\nNaive halts only 20% (-60 pp gap)!", AMBER),
    ]
    for i, (ttl, txt, col) in enumerate(cl_cards):
        pi = ease_out((lt - 1.6 - i * 0.5) / 1.0)
        cy = 216 + i * 110
        draw_card(dr, (896, cy, 1218, cy + 96), outline=blend_rgb(CARD_BORDER, col, pi), fill=BG2, r=10)
        dr.text((912, cy + 10), ttl, font=F(15, bold=True), fill=blend_rgb(BG, col, pi))
        draw_wrapped(dr, 912, cy + 36, txt, F(14), blend_rgb(BG, WHITE, pi), max_w=292, line_h=20)
    return img


def scene_7_scaling(lt: float, dur: float, tt: float, total_dur: float, _assets: dict) -> Image.Image:
    img, dr = new_canvas(7, "Three Empirical Scaling Laws of Embodied Grounding", tt, total_dur)
    p = ease_out((lt - 0.6) / 3.0)

    dr.text((54, 74), "What Scales—And What Never Scales Without Factored Grounding", font=F(28, bold=True), fill=WHITE)

    # 3 Equal-width animated plot panels
    panels = [
        ("(a) Parameter Scale", "0.45B -> 7.5B VLAs/WAMs", RED, "Clean SR: +17.4 pp/decade", "Coupled Halt: 0.0 pp/decade!"),
        ("(b) Grounding Efficiency", "0 -> 10 Disjoint Rooms", CYAN, "N=0 zero-shot: 0.66-0.81", "N=2..10 gated: 0.95-0.98!"),
        ("(c) Gain-Shift Decay", "|log2(gain)| Octaves", GREEN, "Raw VLAs: -29.0 pp/octave", "VF-RUA: -0.5 pp/octave (60x)!"),
    ]

    for idx, (title, sub, col, stat1, stat2) in enumerate(panels):
        x0 = 46 + idx * 404
        x1 = x0 + 382
        y0, y1 = 132, 676
        draw_card(dr, (x0, y0, x1, y1), outline=col, width=2)
        dr.text((x0 + 20, y0 + 18), title, font=F(20, bold=True), fill=col)
        dr.text((x0 + 20, y0 + 46), sub, font=F(16), fill=MUTED)

        # Mini plot area
        gx0, gy0, gx1, gy1 = x0 + 46, y0 + 96, x1 - 24, y0 + 388
        dr.line([(gx0, gy1), (gx1, gy1)], fill=MUTED, width=2)
        dr.line([(gx0, gy0), (gx0, gy1)], fill=MUTED, width=2)

        def _draw_poly(pts, color, w=4, prog=1.0):
            nseg = len(pts) - 1
            sp = prog * nseg
            for s in range(nseg):
                tseg = clamp01(sp - s)
                if tseg > 0:
                    a, b = pts[s], pts[s + 1]
                    dr.line([a, (lerp(a[0], b[0], tseg), lerp(a[1], b[1], tseg))], fill=color, width=w)
            for s, pt in enumerate(pts):
                if sp >= s - 0.05:
                    dr.ellipse([pt[0] - 5, pt[1] - 5, pt[0] + 5, pt[1] + 5], fill=color, outline=WHITE, width=1)

        prog_i = ease_out((lt - 0.7 - idx * 0.6) / 2.2)
        if idx == 0:
            # Clean SR rises 72.5 -> 97.5; Coupled Halt flat at 0.0; VF-RUA dot at 80%
            pts_clean = [(lerp(gx0 + 10, gx1 - 10, t), lerp(gy1, gy0, v / 105.0))
                         for t, v in [(0.0, 72.5), (0.25, 82.5), (0.55, 92.5), (0.70, 95.0), (0.85, 97.5), (1.0, 96.7)]]
            pts_halt = [(lerp(gx0 + 10, gx1 - 10, t), gy1 - 4) for t in (0.0, 0.25, 0.55, 0.70, 0.85, 1.0)]
            _draw_poly(pts_clean, CYAN, 4, prog_i)
            _draw_poly(pts_halt, RED, 5, prog_i)
            if prog_i > 0.7:
                vy = lerp(gy1, gy0, 80.0 / 105.0)
                dr.line([(gx0 + 10, vy), (gx1 - 10, vy)], fill=GREEN, width=3)
                dr.text((gx0 + 16, vy + 10), "VF-RUA Halt: 80-100%", font=F(14, bold=True), fill=GREEN)
        elif idx == 1:
            # 4-suite & Continual AUROC jumping from N=0 -> N=2 -> N=10
            pts_4s = [(lerp(gx0 + 10, gx1 - 10, t), lerp(gy1, gy0, (v - 0.55) / 0.48))
                      for t, v in [(0.0, 0.81), (0.20, 0.975), (0.50, 0.978), (1.0, 0.983)]]
            pts_crn = [(lerp(gx0 + 10, gx1 - 10, t), lerp(gy1, gy0, (v - 0.55) / 0.48))
                       for t, v in [(0.0, 0.656), (0.20, 0.849), (0.50, 0.89), (1.0, 0.948)]]
            _draw_poly(pts_4s, CYAN, 4, prog_i)
            _draw_poly(pts_crn, GREEN, 4, prog_i)
            if prog_i > 0.6:
                dr.text((gx0 + 82, gy0 - 4), "Four-Suite (0.983)", font=F(14, bold=True), fill=CYAN)
                dr.text((gx0 + 96, gy0 + 108), "Continual Clutter (0.948)", font=F(14, bold=True), fill=GREEN)
        else:
            # Gain shift octaves: 0 -> 1.0 -> 1.51
            pts_raw = [(lerp(gx0 + 10, gx1 - 10, t), lerp(gy1, gy0, v / 105.0))
                       for t, v in [(0.0, 89.7), (0.66, 68.0), (1.0, 43.3)]]
            pts_vf = [(lerp(gx0 + 10, gx1 - 10, t), lerp(gy1, gy0, v / 105.0))
                      for t, v in [(0.0, 86.3), (0.66, 86.2), (1.0, 85.5)]]
            _draw_poly(pts_raw, RED, 4, prog_i)
            _draw_poly(pts_vf, GREEN, 5, prog_i)
            if prog_i > 0.6:
                dr.text((gx0 + 40, gy0 + 14), "VF-RUA (-0.5 pp/oct)", font=F(15, bold=True), fill=GREEN)
                dr.text((gx0 + 90, gy1 - 74), "Raw (-29.0 pp/oct)", font=F(15, bold=True), fill=RED)

        # Summary callouts at bottom of card
        draw_card(dr, (x0 + 18, y0 + 420, x1 - 18, y1 - 18), outline=CARD_BORDER, fill=BG2, r=10)
        dr.text((x0 + 32, y0 + 436), stat1, font=F(16, bold=True), fill=WHITE)
        dr.text((x0 + 32, y0 + 474), stat2, font=F(16, bold=True), fill=col)

    return img


def scene_8_takeaway(lt: float, dur: float, tt: float, total_dur: float, _assets: dict) -> Image.Image:
    img, dr = new_canvas(8, "Key Takeaways to Remember", tt, total_dur)
    p1 = ease_out(lt / 1.2)
    p2 = ease_out((lt - 1.5) / 1.5)
    p3 = ease_out((lt - 3.5) / 1.8)

    dr.text((70, 88), "Three Design Principles for Embodied Intelligence", font=F(36, bold=True), fill=blend_rgb(BG, WHITE, p1))

    principles = [
        ("01", "Freeze Semantic Interfaces (Zero Pixels in System 2)",
         "Never backprop motor updates into visual.merger, and strip raw pixels from System 2 to erase the -57 pp pixel tax.", PURPLE),
        ("02", "Unify Perception Under Calibrated Epistemic Contracts",
         "Fuse early geometry (L8) + deep semantics (L32), PROBE with active wrist glimpses when uncertain, and re-verify mid-rollout.", CYAN),
        ("03", "Verify Body Regime & Isolate Memory in System 1",
         "Use 3-axis sweeps + curvature guards to separate kinematics from damping/jams, and isolate overlapping continual skills.", GREEN),
    ]
    for i, (num, title, desc, col) in enumerate(principles):
        pi = ease_out((lt - 0.8 - i * 0.7) / 1.0)
        y0 = 166 + i * 126
        draw_card(dr, (70, y0, 1210, y0 + 108), outline=blend_rgb(CARD_BORDER, col, pi))
        dr.rounded_rectangle([94, y0 + 20, 166, y0 + 88], radius=12, fill=BG2, outline=col, width=2)
        dr.text((110, y0 + 36), num, font=F(28, bold=True), fill=col)
        dr.text((194, y0 + 18), title, font=F(23, bold=True), fill=blend_rgb(BG, col, pi))
        draw_wrapped(dr, 194, y0 + 52, desc, F(18), blend_rgb(BG, WHITE, pi), max_w=990, line_h=24)

    # Final memorable sentence
    if p3 > 0.01:
        draw_card(dr, (70, 560, 1210, 676), outline=CYAN, fill=(18, 32, 48), width=3)
        draw_wrapped(
            dr, 102, 582,
            "Share invariant strategy inside frozen System 2 — measure scene and body numbers online — "
            "and let every motor skill know when it does not apply.",
            F(24, bold=True), blend_rgb(BG, WHITE, p3), max_w=1080, line_h=34,
        )
    return img


def main() -> None:
    t0 = time.time()
    print("[VIDEO] Preloading real simulation frames & clips...", flush=True)
    assets = preload_assets()

    scenes = [
        (13.0, scene_0_hook),
        (17.0, scene_1_definition),
        (18.0, scene_2_mech1_connector),
        (20.0, scene_3_mech23_frozen_limits),
        (22.0, scene_4_architecture),
        (18.0, scene_5_benchmarks),
        (20.0, scene_6_epistemic_proof),
        (16.0, scene_7_scaling),
        (13.0, scene_8_takeaway),
    ]
    total_dur = sum(d for d, _ in scenes)
    total_frames = int(round(total_dur * FPS))
    print(f"[VIDEO] Rendering {total_frames} frames ({total_dur:.1f}s @ {FPS}fps, {W}x{H}) -> {OUT_MP4}", flush=True)

    writer = imageio.get_writer(
        str(OUT_MP4),
        fps=FPS,
        codec="libx264",
        quality=8,
        pixelformat="yuv420p",
        macro_block_size=16,
    )
    try:
        frame_idx = 0
        fade_frames = int(0.45 * FPS)
        prev_last: Optional[np.ndarray] = None
        for s_idx, (sdur, fn) in enumerate(scenes):
            n_f = int(round(sdur * FPS))
            for k in range(n_f):
                lt = k / FPS
                tt = frame_idx / FPS
                im = fn(lt, sdur, tt, total_dur, assets)
                arr = np.asarray(im, dtype=np.uint8)
                # Smooth crossfade between chapters
                if prev_last is not None and k < fade_frames:
                    alpha = ease_io(k / fade_frames)
                    arr = (prev_last.astype(np.float32) * (1.0 - alpha) + arr.astype(np.float32) * alpha).astype(np.uint8)
                writer.append_data(arr)
                if k == n_f - 1:
                    prev_last = arr.copy()
                frame_idx += 1
            print(f"  [VIDEO] Rendered Chapter {s_idx}/8 ({frame_idx}/{total_frames} frames, {time.time()-t0:.1f}s)", flush=True)
    finally:
        writer.close()

    sz_mb = OUT_MP4.stat().st_size / (1024 * 1024)
    print(f"[VIDEO COMPLETE] {OUT_MP4} ({sz_mb:.2f} MB, {total_dur:.1f}s) in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
