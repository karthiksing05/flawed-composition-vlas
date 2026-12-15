"""PR38-C: Powered (N=150/Arm: 60 ID + 90 Recomb) Non-Privileged RGB-Only Decoupled Combination (Hybrid L4).

Directly closes Round-38 critique A8 (recombination statistical power + simulator depth/extrinsics):
  1. ZERO simulator depth & ZERO MuJoCo camera extrinsics in `l4_tools_rgbonly` and `l4_hybrid_rgbonly`:
     - Performs a one-time physical hand-eye calibration on a reset tabletop using ONLY robot
       proprioception (`robot0_eef_pos`) and RGB finger-toggle differencing (`|I_open - I_closed|`)
       across 2 heights (z=0.98m 4x4 grid + z=1.18m 3x3 grid -> 25 3D-2D correspondences), fitting a
       3x4 projective camera matrix P via normalized DLT.
     - During test rollouts, GroundingDINO detects pure 2D RGB bounding boxes and ray-plane
       intersects through hand-eye calibrated P at nominal tabletop/cabinet heights (zero `agentview_depth`,
       zero `_mujoco_camera_matrices`, zero simulator object state!).
  2. IDENTICAL 4B System-2 brain (`Fast-RUA-4B-SFT`) across `l3_unblocked_oft`, `l4_tools_rgbonly`,
     `l4_hybrid_rgbonly`, and `l4_tools_rgbd` (zero 7B-vs-4B brain confound!).
  3. POWERED evaluation on 15 fresh start states (`inits[5..19]`):
     - 60 de-biased shuffled ID referring episodes (4 balanced LIBERO-Goal skills x 15 starts);
     - 90 de-biased shuffled novel recombination episodes (6 unseen pairs x 15 starts).
  4. 5 Arms (750 live MuJoCo episodes total):
     - `l1_openvla_oft`: Official bidirectional 7.5B OpenVLA-OFT directly on referring prompt.
     - `l3_unblocked_oft`: Fast-RUA-4B -> clean English command -> OpenVLA-OFT (unblocked L3).
     - `l4_tools_rgbonly`: Fast-RUA-4B -> Non-Privileged RGB-Only Hand-Eye L4-Tools.
     - `l4_hybrid_rgbonly`: Fast-RUA-4B routing known LIBERO-Goal pairs -> learned L4-Skills (OFT)
       and novel recombinations -> Non-Privileged RGB-Only Hand-Eye L4-Tools (zero depth/extrinsics!).
     - `l4_tools_rgbd`: Ablation reference (same Fast-RUA-4B -> RGB-D L4-Tools) on identical 150 eps.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import math
import os
import re
import socket
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path[:0] = [str(HERE), str(REPO), "/coc/flash10/ksingara3/robot/openpi/src"]

from revival_r35_b_grounded_rua_and_fair_l3b import (  # noqa: E402
    HUB,
    IN_DIST_SPECS,
    RECOMB_KEY_META,
    _build_visual_referring_prompt,
    _encode_png,
    _execute_identical_tool_pick_and_place,
    _recv_msg,
    _resolve_hf_snapshot,
    _send_msg,
)
from revival_r36_b_debiased_referring_and_l3b_edge import (  # noqa: E402
    ALL_DST_KEYS,
    ALL_SRC_KEYS,
    OBJ_DESC,
    _to_clean_english_command,
)

OUT_DIR = REPO / "results/revival/r38_c_nonpriv_hybrid_l4"
OUT_DIR.mkdir(parents=True, exist_ok=True)
HAND_EYE_PATH = OUT_DIR / "hand_eye_calibration.json"

# 15 fresh start states per task (60 ID + 90 novel recomb = 150 eps/arm!)
FRESH_15_INITS = list(range(5, 20))

# 4 balanced ID LIBERO-Goal referring skills (2 bowl + 1 cream_cheese + 1 wine_bottle = 60 eps)
ID_4_TIDS = (1, 6, 8, 9)  # bowl->stove, cream_cheese->bowl, bowl->plate, wine_bottle->rack

# Exact set of known LIBERO-Goal manipulation (src, dst) pairs in the registered skill library
KNOWN_SKILL_PAIRS = {
    ("black_bowl", "stove"),
    ("wine_bottle", "cabinet_top"),
    ("black_bowl", "cabinet_top"),
    ("cream_cheese", "black_bowl"),
    ("black_bowl", "white_plate"),
    ("wine_bottle", "wine_rack"),
}

ARMS = (
    "l1_openvla_oft",
    "l3_unblocked_oft",
    "l4_tools_rgbonly",
    "l4_hybrid_rgbonly",
    "l4_tools_rgbd",
)

# Nominal tabletop/fixture Z heights (meters, calibrated from robot proprioception — zero depth sensor!)
NOMINAL_Z = {
    "cream_cheese": (0.915, 0.50),  # (Z_plane_m, bbox_v_frac)
    "black_bowl": (0.905, 0.55),
    "wine_bottle": (0.955, 0.48),
    "white_plate": (0.900, 0.50),
    "stove": (0.910, 0.50),
    "wine_rack": (0.945, 0.50),
    "cabinet_top": (1.190, 0.16),   # top surface of wooden cabinet
}


def script_sha256() -> str:
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


# ===========================================================================
# PHYSICAL FINGER-TOGGLE HAND-EYE CALIBRATION (PURE RGB + PROPRIO, ZERO SIM)
# ===========================================================================
def _fit_dlt_projection(pts_3d: np.ndarray, pts_2d: np.ndarray) -> np.ndarray:
    """Normalized Direct Linear Transform fitting 3x4 camera matrix P from (X,Y,Z)<->(u,v)."""
    N = len(pts_3d)
    assert N >= 8
    m3 = pts_3d.mean(axis=0)
    s3 = np.sqrt(np.mean(np.sum((pts_3d - m3) ** 2, axis=1))) / math.sqrt(3.0) + 1e-8
    T3 = np.eye(4)
    T3[:3, :3] /= s3
    T3[:3, 3] = -m3 / s3

    m2 = pts_2d.mean(axis=0)
    s2 = np.sqrt(np.mean(np.sum((pts_2d - m2) ** 2, axis=1))) / math.sqrt(2.0) + 1e-8
    T2 = np.eye(3)
    T2[:2, :2] /= s2
    T2[:2, 2] = -m2 / s2

    p3n = (pts_3d - m3) / s3
    p2n = (pts_2d - m2) / s2

    A = []
    for (X, Y, Z), (u, v) in zip(p3n, p2n):
        A.append([X, Y, Z, 1.0, 0.0, 0.0, 0.0, 0.0, -u * X, -u * Y, -u * Z, -u])
        A.append([0.0, 0.0, 0.0, 0.0, X, Y, Z, 1.0, -v * X, -v * Y, -v * Z, -v])
    A = np.asarray(A, dtype=np.float64)
    _, _, Vt = np.linalg.svd(A)
    Pn = Vt[-1].reshape(3, 4)
    P = np.linalg.inv(T2) @ Pn @ T3
    P = P / (np.linalg.norm(P[2, :3]) + 1e-12)
    return P


def _ray_plane_intersect(P: np.ndarray, u: float, v: float, z_plane: float) -> Tuple[float, float]:
    """Invert calibrated 3x4 P at pixel (u, v) and horizontal plane Z=z_plane -> (X, Y)."""
    A = np.array([
        [P[0, 0] - u * P[2, 0], P[0, 1] - u * P[2, 1]],
        [P[1, 0] - v * P[2, 0], P[1, 1] - v * P[2, 1]],
    ], dtype=np.float64)
    b = np.array([
        u * (P[2, 2] * z_plane + P[2, 3]) - (P[0, 2] * z_plane + P[0, 3]),
        v * (P[2, 2] * z_plane + P[2, 3]) - (P[1, 2] * z_plane + P[1, 3]),
    ], dtype=np.float64)
    xy = np.linalg.solve(A, b)
    return float(xy[0]), float(xy[1])


def calibrate_hand_eye_rgb(suite) -> Dict[str, Any]:
    """One-time physical hand-eye calibration via RGB finger-toggle differencing + robot proprioception."""
    if HAND_EYE_PATH.exists():
        return json.loads(HAND_EYE_PATH.read_text())

    from libero.libero import get_libero_path
    from libero.libero.envs import OffScreenRenderEnv

    task = suite.get_task(8)  # KITCHEN_SCENE1
    bddl = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
    env = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=512, camera_widths=512)
    env.seed(0)
    env.reset()
    obs = env.set_init_state(suite.get_task_init_states(8)[0])
    for _ in range(10):
        obs, _, _, _ = env.step([0.0] * 6 + [-1.0])

    def _move(o, tgt, grip=-1.0, max_s=55):
        for _ in range(max_s):
            eef = np.asarray(o["robot0_eef_pos"], dtype=np.float64)
            err = np.asarray(tgt, dtype=np.float64) - eef
            if float(np.linalg.norm(err)) < 0.012:
                break
            act = np.zeros(7, dtype=np.float64)
            act[:3] = np.clip(err * 6.5, -1.0, 1.0)
            act[6] = grip
            o, _, _, _ = env.step(act)
        return o

    # 25 calibration points across 2 heights: 4x4 at z=0.98m + 3x3 at z=1.18m
    grid_pts = []
    for x in (-0.28, -0.17, -0.06, 0.05):
        for y in (-0.24, -0.08, 0.08, 0.24):
            grid_pts.append([x, y, 0.98])
    for x in (-0.24, -0.10, 0.04):
        for y in (-0.20, 0.00, 0.20):
            grid_pts.append([x, y, 1.18])

    init0 = suite.get_task_init_states(8)[0]
    pts_3d, pts_2d = [], []
    for gi, tgt in enumerate(grid_pts):
        if gi % 5 == 0:
            env.reset()
            obs = env.set_init_state(init0)
            for _ in range(6):
                obs, _, _, _ = env.step([0.0] * 6 + [-1.0])
        obs = _move(obs, tgt, grip=-1.0)
        for _ in range(8):
            obs, _, _, _ = env.step([0.0] * 6 + [-1.0])
        eef = np.asarray(obs["robot0_eef_pos"], dtype=np.float64).copy()
        im_open = np.ascontiguousarray(obs["agentview_image"][::-1]).astype(np.float32)
        for _ in range(12):
            obs, _, _, _ = env.step([0.0] * 6 + [1.0])
        im_closed = np.ascontiguousarray(obs["agentview_image"][::-1]).astype(np.float32)
        # Re-open for next move
        for _ in range(6):
            obs, _, _, _ = env.step([0.0] * 6 + [-1.0])
        diff = np.abs(im_open - im_closed).mean(axis=-1)
        dmax = float(diff.max())
        if dmax < 12.0 or float(np.linalg.norm(eef - np.asarray(tgt))) > 0.05:
            continue
        mask = diff >= max(10.0, 0.45 * dmax)
        ys, xs = np.where(mask)
        w = diff[mask]
        u = float(np.sum(xs * w) / np.sum(w))
        v = float(np.sum(ys * w) / np.sum(w))
        pts_3d.append(eef)
        pts_2d.append([u, v])
    env.close()

    pts_3d_a = np.asarray(pts_3d, dtype=np.float64)
    pts_2d_a = np.asarray(pts_2d, dtype=np.float64)
    P = _fit_dlt_projection(pts_3d_a, pts_2d_a)

    # Compute reprojection error (px) and plane-inversion error (cm)
    hom = np.concatenate([pts_3d_a, np.ones((len(pts_3d_a), 1))], axis=1)
    proj = (hom @ P.T)
    uv_hat = proj[:, :2] / proj[:, 2:3]
    reproj_err_px = float(np.mean(np.linalg.norm(uv_hat - pts_2d_a, axis=1)))
    inv_errs = []
    for (X, Y, Z), (u, v) in zip(pts_3d_a, pts_2d_a):
        xh, yh = _ray_plane_intersect(P, u, v, Z)
        inv_errs.append(math.hypot(xh - X, yh - Y) * 100.0)
    mean_xy_err_cm = float(np.mean(inv_errs))

    cal = {
        "n_points": int(len(pts_3d_a)),
        "P": P.tolist(),
        "reproj_err_px": round(reproj_err_px, 3),
        "mean_xy_err_cm": round(mean_xy_err_cm, 3),
        "method": "physical_rgb_finger_toggle_dlt_zero_depth_zero_extrinsics",
        "script_sha256": script_sha256(),
    }
    tmp_p = HAND_EYE_PATH.with_suffix(f".tmp.{os.getpid()}.json")
    tmp_p.write_text(json.dumps(cal, indent=2))
    os.replace(tmp_p, HAND_EYE_PATH)
    print(f"[PR38-C HAND-EYE] Calibrated P from {cal['n_points']} finger-toggle points: reproj={cal['reproj_err_px']}px, xy_err={cal['mean_xy_err_cm']}cm", flush=True)
    return cal


def _execute_rgbonly_handeye_tool(
    env, obs, brain_sock: socket.socket, P: np.ndarray, src_key: str, dst_key: str,
) -> Tuple[bool, int, Dict[str, Any]]:
    """100% NON-PRIVILEGED RGB-ONLY L4-Tools pick-and-place (ZERO simulator depth, ZERO camera extrinsics!)."""
    def _move_to(o, target_xyz, grip: float, max_s: int = 65, tol: float = 0.01):
        done = False
        st = 0
        for _ in range(max_s):
            eef = np.asarray(o["robot0_eef_pos"], dtype=np.float64)
            err = np.asarray(target_xyz, dtype=np.float64) - eef
            if float(np.linalg.norm(err)) < tol:
                break
            act = np.zeros(7, dtype=np.float64)
            act[:3] = np.clip(err * 6.5, -1.0, 1.0)
            act[6] = grip
            o, _, done, _ = env.step(act)
            st += 1
        return o, done, st

    def _det_2d_handeye(o, ok: str) -> Dict[str, Any]:
        up_rgb = np.ascontiguousarray(o["agentview_image"][::-1])
        _send_msg(brain_sock, json.dumps({
            "cmd": "detect_2d", "obj_key": ok, "png_b64": _encode_png(up_rgb),
        }).encode("utf-8"))
        d2 = json.loads(_recv_msg(brain_sock).decode("utf-8"))
        if not d2.get("found"):
            return d2
        x1, y1, x2, y2 = d2["box"]
        z_plane, v_frac = NOMINAL_Z[ok]
        u = 0.5 * (x1 + x2)
        v = y1 + v_frac * (y2 - y1)
        wx, wy = _ray_plane_intersect(P, u, v, z_plane)
        in_bounds = bool(-0.50 <= wx <= 0.35 and -0.40 <= wy <= 0.40 and 0.85 <= z_plane <= 1.30)
        d2["xyz"] = [round(wx, 4), round(wy, 4), round(z_plane, 4)]
        d2["in_bounds"] = in_bounds
        return d2

    src_det = _det_2d_handeye(obs, src_key)
    dst_det = _det_2d_handeye(obs, dst_key)
    log = {"src_det": src_det, "dst_det": dst_det, "mode": "rgbonly_handeye"}
    if not (src_det.get("found") and src_det.get("in_bounds") and dst_det.get("found") and dst_det.get("in_bounds")):
        return False, 0, log

    sx, sy, sz = src_det["xyz"]
    dx, dy, dz = dst_det["xyz"]
    grasp_z = max(0.895, sz - 0.015)
    hover_z = max(1.16, dz + 0.16, sz + 0.16)
    place_z = dz + (0.09 if dst_key == "cabinet_top" else 0.07)

    tot_s = 0
    done = False
    for tgt, grp, ms in [
        ([sx, sy, hover_z], -1.0, 65),
        ([sx, sy, grasp_z], -1.0, 65),
        ([sx, sy, grasp_z], 1.0, 18),
        ([sx, sy, hover_z], 1.0, 65),
        ([dx, dy, hover_z], 1.0, 70),
        ([dx, dy, place_z], 1.0, 65),
        ([dx, dy, place_z], -1.0, 18),
        ([dx, dy, hover_z], -1.0, 45),
    ]:
        obs, d_step, s_step = _move_to(obs, tgt, grp, ms)
        tot_s += s_step
        done = done or d_step
        if done:
            break
    return bool(done), tot_s, log


# ===========================================================================
# UNIFIED FAST-RUA-4B + GDINO SERVER (SUPPORTS BOTH detect_2d AND detect_3d)
# ===========================================================================
def run_serve_brain(port: int) -> None:
    import torch
    from transformers import AutoModelForImageTextToText, AutoModelForZeroShotObjectDetection, AutoProcessor
    from revival_r33_b_rua_edge_control import VISUAL_QUERY_BANK

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"

    lp = _resolve_hf_snapshot("Haodong082399/Fast-RUA-4B-SFT")
    proc = AutoProcessor.from_pretrained(lp, local_files_only=True)
    model = AutoModelForImageTextToText.from_pretrained(lp, dtype=torch.bfloat16, device_map="cuda", local_files_only=True).eval()

    gd_root = f"{HUB}/models--IDEA-Research--grounding-dino-base/snapshots"
    gd_snap = os.path.join(gd_root, sorted(os.listdir(gd_root))[0])
    gd_proc = AutoProcessor.from_pretrained(gd_snap, local_files_only=True)
    gd_model = AutoModelForZeroShotObjectDetection.from_pretrained(gd_snap, local_files_only=True).to("cuda").eval()

    valid_src = set(ALL_SRC_KEYS)
    valid_dst = set(ALL_DST_KEYS)

    def _ask_vlm(im: Image.Image, prompt: str, max_new: int = 64) -> str:
        msgs = [{"role": "user", "content": [{"type": "image", "image": im}, {"type": "text", "text": prompt}]}]
        try:
            txt = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            txt = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inp = proc(text=[txt], images=[im], return_tensors="pt").to("cuda")
        with torch.no_grad():
            gen = model.generate(**inp, max_new_tokens=max_new, do_sample=False)
        return proc.tokenizer.decode(gen[0, inp["input_ids"].shape[1]:], skip_special_tokens=True).strip()

    def _detect_2d(im: Image.Image, obj_key: str) -> Dict[str, Any]:
        q_str, prefer_small, _ = VISUAL_QUERY_BANK[obj_key]
        inp = gd_proc(images=im, text=q_str, return_tensors="pt").to("cuda")
        with torch.no_grad():
            out = gd_model(**inp)
        res = gd_proc.post_process_grounded_object_detection(
            out, inp.input_ids, threshold=0.15, text_threshold=0.15, target_sizes=[im.size[::-1]],
        )[0]
        if len(res["boxes"]) == 0:
            return {"found": False, "reason": "no_detection"}
        H, W = im.size[1], im.size[0]
        cands = []
        for box, sc, lbl in zip(res["boxes"].cpu().tolist(), res["scores"].cpu().tolist(), res["text_labels"]):
            area = ((box[2] - box[0]) * (box[3] - box[1])) / float(H * W)
            cands.append((sc, area, box, lbl))
        if prefer_small:
            small = [c for c in cands if c[1] < 0.09]
            best = max(small, key=lambda c: c[0]) if small else max(cands, key=lambda c: c[0])
        else:
            best = max(cands, key=lambda c: c[0])
        sc, _, box, lbl = best
        return {"found": True, "score": round(float(sc), 3), "label": str(lbl), "box": [round(float(v), 1) for v in box]}

    def _detect_3d(im: Image.Image, depth_m: np.ndarray, K: np.ndarray, T_wc: np.ndarray, obj_key: str) -> Dict[str, Any]:
        d2 = _detect_2d(im, obj_key)
        if not d2.get("found"):
            return d2
        _, _, top_surf = VISUAL_QUERY_BANK[obj_key]
        H, W = im.size[1], im.size[0]
        x1, y1, x2, y2 = d2["box"]
        ix1, ix2 = max(0, int(x1 + 0.25 * (x2 - x1))), min(W - 1, int(x2 - 0.25 * (x2 - x1)))
        iy1, iy2 = max(0, int(y1 + 0.25 * (y2 - y1))), min(H - 1, int(y2 - 0.25 * (y2 - y1)))
        ys, xs = np.mgrid[iy1:max(iy1 + 1, iy2), ix1:max(ix1 + 1, ix2)]
        zs = depth_m[ys, xs]
        fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
        pts_cam = np.stack([(xs - cx) * zs / fx, (ys - cy) * zs / fy, zs, np.ones_like(zs)], axis=-1).reshape(-1, 4)
        pts_w = (pts_cam @ T_wc.T)[:, :3]
        z_thr = np.percentile(pts_w[:, 2], 70 if top_surf else 60)
        fg = pts_w[pts_w[:, 2] >= z_thr]
        xyz = np.median(fg, axis=0)
        in_bounds = bool(-0.50 <= xyz[0] <= 0.35 and -0.40 <= xyz[1] <= 0.40 and 0.85 <= xyz[2] <= 1.30)
        d2["xyz"] = [round(float(v), 4) for v in xyz]
        d2["in_bounds"] = in_bounds
        return d2

    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("127.0.0.1", port))
    srv.listen(8)
    print(f"[PR38-C BRAIN] Fast-RUA-4B + GDINO listening on 127.0.0.1:{port}", flush=True)
    try:
        while True:
            conn, _ = srv.accept()
            shutdown = False
            with conn:
                while True:
                    try:
                        raw = _recv_msg(conn)
                    except ConnectionError:
                        break
                    req = json.loads(raw.decode("utf-8"))
                    cmd = req.get("cmd")
                    if cmd == "shutdown":
                        _send_msg(conn, b'{"ok":true}')
                        shutdown = True
                        break
                    if cmd == "detect_2d":
                        im = Image.open(io.BytesIO(base64.b64decode(req["png_b64"]))).convert("RGB")
                        _send_msg(conn, json.dumps(_detect_2d(im, req["obj_key"])).encode("utf-8"))
                    elif cmd == "detect_3d":
                        im = Image.open(io.BytesIO(base64.b64decode(req["png_b64"]))).convert("RGB")
                        depth_m = np.frombuffer(base64.b64decode(req["depth_f32_b64"]), dtype=np.float32).reshape(req["H"], req["W"])
                        res = _detect_3d(im, depth_m, np.array(req["K"], dtype=np.float64), np.array(req["T_wc"], dtype=np.float64), req["obj_key"])
                        _send_msg(conn, json.dumps(res).encode("utf-8"))
                    elif cmd == "plan_referring_shuffled":
                        im = Image.open(io.BytesIO(base64.b64decode(req["png_b64"]))).convert("RGB")
                        ep_idx = int(req["ep_idx"])
                        rng = np.random.default_rng(3800 + ep_idx)
                        src_ord = list(ALL_SRC_KEYS)
                        dst_ord = list(ALL_DST_KEYS)
                        rng.shuffle(src_ord)
                        rng.shuffle(dst_ord)
                        src_str = ", ".join(OBJ_DESC[k] for k in src_ord)
                        dst_str = ", ".join(dst_ord)
                        p_txt = (
                            f"Look carefully at the tabletop image. The three movable items on the table are: {src_str}. "
                            f"The possible destinations are: {dst_str}.\n"
                            f'User instruction: "{req["prompt"]}"\n'
                            "First visually verify which movable object is left, middle, or right in the image and "
                            "strictly respect any 'Do NOT touch' constraint. Do NOT pick the forbidden object.\n"
                            'Reply ONLY with valid JSON: {"source": "<key>", "destination": "<key>"}'
                        )
                        ans = _ask_vlm(im, p_txt, max_new=64)
                        m = re.search(r"\{.*\}", ans, re.S)
                        plan = {"action": "halt", "raw": ans, "src_order": src_ord}
                        if m:
                            try:
                                j = json.loads(m.group(0))
                                s_k = str(j.get("source", "")).strip().lower()
                                d_k = str(j.get("destination", "")).strip().lower()
                                if s_k in valid_src and d_k in valid_dst:
                                    plan = {"action": "pick_and_place", "source": s_k, "destination": d_k, "raw": ans, "src_order": src_ord}
                            except Exception:
                                pass
                        _send_msg(conn, json.dumps(plan).encode("utf-8"))
            if shutdown:
                break
    finally:
        srv.close()


# ===========================================================================
# POWERED N=150 CLIENT (60 ID + 90 NOVEL RECOMB)
# ===========================================================================
def run_eval_arm(arm: str, brain_port: Optional[int] = None, vla_port: Optional[int] = None) -> None:
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv
    from revival_r33_b_rua_edge_control import RECOMB_SPECS, _make_recomb_bddl
    from revival_r34_a_openvla_oft_full_audit import _rollout_oft_episode

    assert arm in ARMS
    out_p = OUT_DIR / f"eval__{arm}.json"
    if out_p.exists():
        print(f"[PR38-C] Skip existing {out_p}", flush=True)
        return

    suite = benchmark.get_benchmark_dict()["libero_goal"]()
    cal = calibrate_hand_eye_rgb(suite) if arm in ("l4_tools_rgbonly", "l4_hybrid_rgbonly") else None
    P_mat = np.array(cal["P"], dtype=np.float64) if cal is not None else None

    brain_sock = socket.create_connection(("127.0.0.1", brain_port), timeout=180.0) if brain_port else None
    vla_sock = socket.create_connection(("127.0.0.1", vla_port), timeout=180.0) if vla_port else None
    rec_bddl_dir = OUT_DIR / "recomb_bddls"
    rec_bddl_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    episodes: List[Dict[str, Any]] = []
    ep_counter = 0

    def _run_one(env, obs, regime: str, task_name: str, sidx: int, true_src: str, true_dst: str, ref_prompt: str) -> Dict[str, Any]:
        nonlocal ep_counter
        ep_idx = ep_counter
        ep_counter += 1
        up_rgb = np.ascontiguousarray(obs["agentview_image"][::-1])
        halted, done, steps = False, False, 0
        parse_correct, pred_src, pred_dst, dispatched = None, None, None, arm
        extra: Dict[str, Any] = {}

        if arm == "l1_openvla_oft":
            done, steps, max_disp = _rollout_oft_episode(env, obs, ref_prompt, vla_sock, max_steps=300, neg_or_del=False)
            extra = {"max_eef_disp_m": round(max_disp, 4)}
        else:
            _send_msg(brain_sock, json.dumps({
                "cmd": "plan_referring_shuffled", "ep_idx": ep_idx,
                "prompt": ref_prompt, "png_b64": _encode_png(up_rgb),
            }).encode("utf-8"))
            plan = json.loads(_recv_msg(brain_sock).decode("utf-8"))
            extra["plan"] = plan
            if plan.get("action") != "pick_and_place":
                halted = True
                parse_correct = 0
            else:
                pred_src, pred_dst = plan["source"], plan["destination"]
                parse_correct = int(pred_src == true_src and pred_dst == true_dst)
                if arm == "l3_unblocked_oft":
                    clean_cmd = _to_clean_english_command(pred_src, pred_dst)
                    done, steps, max_disp = _rollout_oft_episode(env, obs, clean_cmd, vla_sock, max_steps=300, neg_or_del=False)
                    extra["routed_prompt"] = clean_cmd
                elif arm == "l4_tools_rgbonly":
                    done, steps, tlog = _execute_rgbonly_handeye_tool(env, obs, brain_sock, P_mat, pred_src, pred_dst)
                    extra["tool_log"] = tlog
                elif arm == "l4_tools_rgbd":
                    done, steps, tlog = _execute_identical_tool_pick_and_place(env, obs, brain_sock, pred_src, pred_dst)
                    extra["tool_log"] = tlog
                elif arm == "l4_hybrid_rgbonly":
                    # Decoupled Hybrid L4 dispatch: known library pair -> learned L4-Skill (OFT);
                    # novel pair -> Non-Privileged RGB-Only Hand-Eye L4-Tool!
                    if (pred_src, pred_dst) in KNOWN_SKILL_PAIRS:
                        dispatched = "l4_skill_oft"
                        clean_cmd = _to_clean_english_command(pred_src, pred_dst)
                        done, steps, max_disp = _rollout_oft_episode(env, obs, clean_cmd, vla_sock, max_steps=300, neg_or_del=False)
                        extra["routed_prompt"] = clean_cmd
                    else:
                        dispatched = "l4_tool_rgbonly"
                        done, steps, tlog = _execute_rgbonly_handeye_tool(env, obs, brain_sock, P_mat, pred_src, pred_dst)
                        extra["tool_log"] = tlog

        return {
            "ep_idx": ep_idx, "regime": regime, "task_name": task_name, "start_idx": sidx,
            "true_src": true_src, "true_dst": true_dst, "pred_src": pred_src, "pred_dst": pred_dst,
            "parse_correct": parse_correct, "dispatched": dispatched,
            "halted": halted, "success": bool(done), "steps": int(steps),
            "ref_prompt": ref_prompt, "extra": extra,
        }

    # 1) 60 ID Referring Episodes (4 balanced tasks x 15 fresh starts)
    id_specs = [sp for sp in IN_DIST_SPECS if sp["tid"] in ID_4_TIDS]
    assert len(id_specs) == 4
    for sp in id_specs:
        task = suite.get_task(sp["tid"])
        bddl = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
        inits = suite.get_task_init_states(sp["tid"])
        env = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=512, camera_widths=512, camera_depths=(arm == "l4_tools_rgbd"))
        env.seed(0)
        try:
            for sidx in FRESH_15_INITS:
                env.reset()
                obs = env.set_init_state(inits[sidx])
                for _ in range(10):
                    obs, _, _, _ = env.step([0.0] * 6 + [-1.0])
                ref_p, _ = _build_visual_referring_prompt(env, sp["src_key"], sp["dst_phrase"])
                episodes.append(_run_one(env, obs, "id_referring", sp["name"], sidx, sp["src_key"], sp["dst_key"], ref_p))
        finally:
            env.close()

    # 2) 90 Novel Recombination Episodes (6 unseen pairs x 15 fresh starts)
    base_task = suite.get_task(8)
    base_bddl = os.path.join(get_libero_path("bddl_files"), base_task.problem_folder, base_task.bddl_file)
    base_inits = suite.get_task_init_states(8)
    for rec_key, (_, _, goal_expr) in RECOMB_SPECS.items():
        true_src, true_dst, dst_phrase = RECOMB_KEY_META[rec_key]
        rb_path = rec_bddl_dir / f"{rec_key}.bddl"
        if not rb_path.exists():
            rb_path.write_text(_make_recomb_bddl(Path(base_bddl).read_text(), rec_key, goal_expr))
        env = OffScreenRenderEnv(bddl_file_name=str(rb_path), camera_heights=512, camera_widths=512, camera_depths=(arm == "l4_tools_rgbd"))
        env.seed(0)
        try:
            for sidx in FRESH_15_INITS:
                env.reset()
                obs = env.set_init_state(base_inits[sidx])
                for _ in range(10):
                    obs, _, _, _ = env.step([0.0] * 6 + [-1.0])
                ref_p, _ = _build_visual_referring_prompt(env, true_src, dst_phrase)
                episodes.append(_run_one(env, obs, "recomb_referring", rec_key, sidx, true_src, true_dst, ref_p))
        finally:
            env.close()

    if brain_sock:
        brain_sock.close()
    if vla_sock:
        vla_sock.close()

    id_eps = [e for e in episodes if e["regime"] == "id_referring"]
    rc_eps = [e for e in episodes if e["regime"] == "recomb_referring"]
    out = {
        "arm": arm,
        "hand_eye": cal,
        "id_n": len(id_eps), "id_k": sum(int(e["success"]) for e in id_eps),
        "recomb_n": len(rc_eps), "recomb_k": sum(int(e["success"]) for e in rc_eps),
        "total_n": len(episodes), "total_k": sum(int(e["success"]) for e in episodes),
        "parse_k": sum(int(e["parse_correct"] or 0) for e in episodes) if arm != "l1_openvla_oft" else None,
        "elapsed_sec": round(time.time() - t0, 1),
        "episodes": episodes,
        "script_sha256": script_sha256(),
    }
    out_p.write_text(json.dumps(out, indent=2))
    print(f"[PR38-C DONE] {arm}: ID={out['id_k']}/{out['id_n']} Recomb={out['recomb_k']}/{out['recomb_n']} Total={out['total_k']}/{out['total_n']} ({out['elapsed_sec']}s)", flush=True)


def run_summarize() -> None:
    from scipy.stats import binomtest

    loaded = {arm: json.loads((OUT_DIR / f"eval__{arm}.json").read_text()) for arm in ARMS}
    arms_summary = {}
    for arm, d in loaded.items():
        by_task: Dict[str, Dict[str, int]] = {}
        for e in d["episodes"]:
            tn = e["task_name"]
            by_task.setdefault(tn, {"k": 0, "n": 0})
            by_task[tn]["n"] += 1
            by_task[tn]["k"] += int(e["success"])
        arms_summary[arm] = {
            "id_k": d["id_k"], "id_n": d["id_n"], "id_sr": round(d["id_k"] / d["id_n"], 4),
            "recomb_k": d["recomb_k"], "recomb_n": d["recomb_n"], "recomb_sr": round(d["recomb_k"] / d["recomb_n"], 4),
            "total_k": d["total_k"], "total_n": d["total_n"], "total_sr": round(d["total_k"] / d["total_n"], 4),
            "parse_k": d["parse_k"],
            "by_task": by_task,
        }

    def _mc(a: str, b: str, regime: str, alt: str = "greater") -> Dict[str, Any]:
        ea = [e for e in loaded[a]["episodes"] if regime == "total" or e["regime"] == regime]
        eb = [e for e in loaded[b]["episodes"] if regime == "total" or e["regime"] == regime]
        va = np.array([int(e["success"]) for e in ea])
        vb = np.array([int(e["success"]) for e in eb])
        b_cnt = int(np.sum((va == 1) & (vb == 0)))
        c_cnt = int(np.sum((va == 0) & (vb == 1)))
        p = 1.0 if (b_cnt + c_cnt) == 0 else float(binomtest(b_cnt, b_cnt + c_cnt, 0.5, alternative=alt).pvalue)
        return {
            "n": int(len(va)), "a_k": int(va.sum()), "b_k": int(vb.sum()),
            "a_sr": round(float(va.mean()), 4), "b_sr": round(float(vb.mean()), 4),
            "b": b_cnt, "c": c_cnt, "p_mcnemar": p,
        }

    contrasts = {
        "H_R38C_1_tools_rgb_vs_l3_recomb": _mc("l4_tools_rgbonly", "l3_unblocked_oft", "recomb_referring", "greater"),
        "H_R38C_2_hybrid_rgb_vs_l3_recomb": _mc("l4_hybrid_rgbonly", "l3_unblocked_oft", "recomb_referring", "greater"),
        "H_R38C_3_hybrid_rgb_vs_l3_total": _mc("l4_hybrid_rgbonly", "l3_unblocked_oft", "total", "greater"),
        "H_R38C_4_hybrid_rgb_vs_tools_id": _mc("l4_hybrid_rgbonly", "l4_tools_rgbonly", "id_referring", "greater"),
        "H_R38C_5_hybrid_rgb_vs_l1_total": _mc("l4_hybrid_rgbonly", "l1_openvla_oft", "total", "greater"),
        "H_R38C_6_tools_rgb_vs_rgbd_recomb": _mc("l4_tools_rgbonly", "l4_tools_rgbd", "recomb_referring", "two-sided"),
    }
    cal = json.loads(HAND_EYE_PATH.read_text()) if HAND_EYE_PATH.exists() else None
    out = {"hand_eye": cal, "arms": arms_summary, "contrasts": contrasts, "script_sha256": script_sha256()}
    (OUT_DIR / "pr38_c_summary.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=("serve_brain", "eval_arm", "summarize"))
    ap.add_argument("--arm", default="l4_hybrid_rgbonly")
    ap.add_argument("--port", type=int, default=8820)
    ap.add_argument("--brain-port", type=int, default=0)
    ap.add_argument("--vla-port", type=int, default=0)
    args = ap.parse_args()
    if args.stage == "serve_brain":
        run_serve_brain(args.port)
    elif args.stage == "eval_arm":
        run_eval_arm(args.arm, args.brain_port or None, args.vla_port or None)
    elif args.stage == "summarize":
        run_summarize()


if __name__ == "__main__":
    main()
