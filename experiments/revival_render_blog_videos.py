"""Render recorded LIBERO .npz rollouts (image + wrist + state + action) into compact,
browser-compatible H.264 MP4 videos showing side-by-side [3rd-Person Camera | Wrist Camera]
with crisp policy-view overlays (ProprioHeld wrist mask, bg_jitter visual shift, and status banner).
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path[:0] = [HERE, REPO]

from lifelong_ood.policy.parts_flow import ProprioHeld  # noqa: E402
from revival_ablate_serve import apply_bg_jitter  # noqa: E402


def render_clip(
    npz_path: Path,
    out_mp4: Path,
    title: str,
    mode: str = "intact",
    stride: int = 2,
    fps: int = 12,
    ffmpeg_bin: str = "ffmpeg",
):
    d = np.load(npz_path, allow_pickle=True)
    imgs = d["image"]      # (T, H, W, 3) uint8
    wrists = d["wrist"]    # (T, H, W, 3) uint8
    states = d["state"]    # (T, 8) float32
    acts = d["action"]     # (T, 7) float32
    success = bool(d["success"])

    T = len(imgs)
    # Track ProprioHeld using exact server logic (replan=5 steps)
    det = ProprioHeld(tw=0.010, lift=0.010)
    held_flags = np.zeros(T, dtype=bool)
    last_cmd = -1.0
    held = False
    for t in range(T):
        if t % 5 == 0:
            st = states[t]
            held = bool(det.step(st[6:8], last_cmd, st[2]))
        held_flags[t] = held
        last_cmd = float(acts[t, 6])

    # Output frame size: 2x 200x200 side-by-side + 4px divider = 404x228 (even dims for H.264!)
    tile = 200
    bar_h = 28
    gap = 4
    W = tile * 2 + gap
    H = tile + bar_h
    if W % 2 != 0:
        W += 1
    if H % 2 != 0:
        H += 1

    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 11)
        font_sm = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 10)
    except Exception:
        font = ImageFont.load_default()
        font_sm = font

    indices = list(range(0, T, stride))
    # Hold final frame briefly so viewers see the outcome
    indices.extend([T - 1] * max(6, fps // 2))

    raw_frames = []
    for t in indices:
        ag = imgs[t]
        wr = wrists[t]
        if mode == "bg_jitter":
            ag = apply_bg_jitter(ag)
        elif mode == "wrist_postgrasp" and held_flags[t]:
            wr = np.full_like(wr, 128)

        ag_im = Image.fromarray(ag).resize((tile, tile), Image.BILINEAR)
        wr_im = Image.fromarray(wr).resize((tile, tile), Image.BILINEAR)

        canvas = Image.new("RGB", (W, H), (22, 24, 30))
        canvas.paste(ag_im, (0, bar_h))
        canvas.paste(wr_im, (tile + gap, bar_h))
        draw = ImageDraw.Draw(canvas)

        # Header banner
        draw.text((8, 7), title, fill=(240, 244, 248), font=font)
        # Right badge: outcome at end, or live status during rollout
        if t >= T - 1:
            badge = "SUCCESS" if success else "FAILURE"
            bcol = (22, 163, 74) if success else (220, 38, 38)
        elif mode == "wrist_postgrasp" and held_flags[t]:
            badge = "WRIST MASKED"
            bcol = (217, 119, 6)
        elif mode == "lang_drop":
            badge = 'PROMPT: ""'
            bcol = (147, 51, 234)
        elif mode == "attn_mask_lang":
            badge = "LANG KV = 0"
            bcol = (147, 51, 234)
        elif mode == "lang_swap":
            badge = "LANG SWAPPED"
            bcol = (13, 148, 136)
        elif mode == "bg_jitter":
            badge = "VISUAL SHIFT"
            bcol = (217, 119, 6)
        else:
            badge = f"t={t:03d}"
            bcol = (55, 65, 81)
        bw = 96
        draw.rectangle([W - bw - 6, 5, W - 6, bar_h - 5], fill=bcol)
        draw.text((W - bw + 2, 7), badge, fill=(255, 255, 255), font=font_sm)

        # Sub-labels at bottom of each camera tile
        draw.rectangle([4, H - 18, 108, H - 3], fill=(15, 18, 24))
        draw.text((8, H - 16), "3rd-Person View", fill=(225, 230, 238), font=font_sm)

        w_lbl = "Wrist (MASKED)" if (mode == "wrist_postgrasp" and held_flags[t]) else "Wrist Camera"
        w_fg = (253, 186, 116) if (mode == "wrist_postgrasp" and held_flags[t]) else (225, 230, 238)
        draw.rectangle([tile + gap + 4, H - 18, tile + gap + 112, H - 3], fill=(15, 18, 24))
        draw.text((tile + gap + 8, H - 16), w_lbl, fill=w_fg, font=font_sm)

        raw_frames.append(np.asarray(canvas, dtype=np.uint8))

    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        ffmpeg_bin, "-y",
        "-f", "rawvideo", "-vcodec", "rawvideo",
        "-s", f"{W}x{H}", "-pix_fmt", "rgb24", "-r", str(fps),
        "-i", "-",
        "-an", "-vcodec", "libx264", "-pix_fmt", "yuv420p",
        "-preset", "slow", "-crf", "28", "-movflags", "+faststart",
        str(out_mp4),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    for fr in raw_frames:
        proc.stdin.write(fr.tobytes())
    proc.stdin.close()
    err = proc.stderr.read().decode(errors="ignore")
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"ffmpeg failed ({rc}): {err[-400:]}")
    kb = out_mp4.stat().st_size / 1024.0
    print(f"[video] {out_mp4.name}: T={T} steps, success={success}, {kb:.1f} KB")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--title", required=True)
    ap.add_argument("--mode", default="intact")
    ap.add_argument("--stride", type=int, default=2)
    ap.add_argument("--fps", type=int, default=12)
    ap.add_argument(
        "--ffmpeg",
        default="/coc/flash10/ksingara3/robot/openpi/examples/libero/.venv/lib/python3.8/site-packages/imageio_ffmpeg/binaries/ffmpeg-linux64-v4.2.2",
    )
    a = ap.parse_args()
    render_clip(Path(a.npz), Path(a.out), a.title, mode=a.mode, stride=a.stride, fps=a.fps, ffmpeg_bin=a.ffmpeg)


if __name__ == "__main__":
    main()
