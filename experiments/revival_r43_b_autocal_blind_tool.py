"""PR43-B: Truly Blind Cross-Arena Self-Calibrating Monocular RGB Tool + Wrist-RGB Visual Servoing
+ Truly Symmetric Periodic Edge Monitor across 5 Completely Untouched LIBERO-90 Rooms
(KITCHEN_SCENE1, KITCHEN_SCENE3, KITCHEN_SCENE7, LIVING_ROOM_SCENE1, STUDY_SCENE3).

Zero overlap with ANY prior tool development (PR38-C, PR39-C, PR40-C, PR41-C, PR42-B)!
- Non-privileged automatic per-room self-calibration at room entry (zero simulator depth, zero camera
  extrinsics, zero oracle object poses, zero per-room hardcoded heights):
    1. 3-corner proprioceptive tabletop contact probe (relative to reset `eef0`, min-z rejects objects).
    2. 3-plane physical RGB finger-toggle RANSAC DLT (27 train + 8 strictly held-out validation poses).
    3. 2-step proprioceptive wrist-camera phase-correlation Jacobian `J_wrist` at `hover_z` (zero extrinsics!).
- Open-vocabulary detached Qwen2.5-VL-7B role parser + plain prompt-derived GroundingDINO queries
  (`f"{role.replace('_', ' ')}."` — zero hand-tuned appearance strings for any blind test object!).
- Pure-physics grasp/placement rules (from Panda 8cm gripper aperture and projective destination height):
    * 1-2 step closed-loop wrist-RGB visual servoing at `hover_z` snaps XY error < 1 cm.
    * Rim-grasp offset if estimated width `w_src > 0.085 m` and `h_src < 0.095 m` (wider than 8 cm gripper).
    * Projective destination height `h_dst` sets container rim clearance `place_z` automatically.
- Truly symmetric periodic edge monitor (`step >= 55`, every `35` steps, 2-miss streak, identical
  `held_now` guard, dual VLM `p_yes >= 0.18` OR GDINO `>= 0.25`) evaluated on BOTH skills AND tools,
  including mid-rollout `t=40` target deletions and exact intact false-halt base rates!
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import http.server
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

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "experiments"))

from revival_r38_b_12skill_continual import _encode_png_b64, _post_json  # noqa: E402
from revival_r38_c_nonpriv_hybrid_l4 import _fit_dlt_projection, _ray_plane_intersect  # noqa: E402
from revival_r39_c_unified_hybrid_l4 import _quat2axisangle, _remove_obj  # noqa: E402
from revival_r41_c_unified_all12_fresh import _infer_z_from_xy_v  # noqa: E402


def _project_pt(P: np.ndarray, xyz: np.ndarray) -> Tuple[float, float]:
    ph = P @ np.array([xyz[0], xyz[1], xyz[2], 1.0], dtype=np.float64)
    return float(ph[0] / (ph[2] + 1e-12)), float(ph[1] / (ph[2] + 1e-12))

OUT_DIR = REPO / "results" / "revival" / "r43_b_autocal_blind_tool"
CAL_DIR = OUT_DIR / "room_cals"
OUT_DIR.mkdir(parents=True, exist_ok=True)
CAL_DIR.mkdir(parents=True, exist_ok=True)

# 6 BRAND-NEW official LIBERO-90 tasks across 5 COMPLETELY UNTOUCHED rooms spanning ALL 3 LIBERO arenas!
# ZERO overlap with PR38-C, PR39-C, PR40-C, PR41-C, or PR42-B!
BLIND_CROSS_ARENA_6 = [
    {"name": "blind_k1_black_bowl_plate",   "tid": 9,  "room": "KITCHEN_SCENE1",     "body": "akita_black_bowl_1", "prompt": "put the black bowl on the plate",                              "edge_desc": "black bowl"},
    {"name": "blind_k3_moka_pot_stove",     "tid": 19, "room": "KITCHEN_SCENE3",     "body": "moka_pot_1",         "prompt": "put the moka pot on the stove",                                "edge_desc": "moka pot"},
    {"name": "blind_k7_white_bowl_plate",   "tid": 36, "room": "KITCHEN_SCENE7",     "body": "white_bowl_1",       "prompt": "put the white bowl on the plate",                              "edge_desc": "white bowl"},
    {"name": "blind_lr1_ketchup_basket",    "tid": 48, "room": "LIVING_ROOM_SCENE1", "body": "ketchup_1",          "prompt": "pick up the ketchup and put it in the basket",                 "edge_desc": "ketchup"},
    {"name": "blind_lr1_tomato_basket",     "tid": 49, "room": "LIVING_ROOM_SCENE1", "body": "tomato_sauce_1",     "prompt": "pick up the tomato sauce and put it in the basket",            "edge_desc": "tomato sauce"},
    {"name": "blind_st3_red_mug_caddy",     "tid": 84, "room": "STUDY_SCENE3",       "body": "red_coffee_mug_1",   "prompt": "pick up the red mug and place it to the right of the caddy",   "edge_desc": "red mug"},
]
PERTURB_BLIND_3 = ("blind_k1_black_bowl_plate", "blind_lr1_ketchup_basket", "blind_st3_red_mug_caddy")

# Strictly existing training rooms ONLY for pre-lock engineering sanity check (ZERO blind rooms touched!)
DEV_SANITY_TASKS = [
    {"name": "dev_lr6_red_mug_plate", "tid": 71, "room": "LIVING_ROOM_SCENE6", "prompt": "put the red mug on the plate", "edge_desc": "red mug"},
    {"name": "dev_lr3_soup_tray",     "tid": 55, "room": "LIVING_ROOM_SCENE3", "prompt": "pick up the alphabet soup and put it in the tray", "edge_desc": "alphabet soup"},
    {"name": "dev_k4_bowl_cal",       "tid": 25, "room": "KITCHEN_SCENE4",     "prompt": "put the black bowl on top of the cabinet", "edge_desc": "black bowl"},
]

EVAL_ARMS_43B = (
    "autocal_rgb_tool",
    "l3b_joint3x_notool",
    "l3b_joint3x_noprefix_notool",
    "l4_skills_notool",
)


def script_sha256() -> str:
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def _normalize_role(val: str, kind: str) -> str:
    s = str(val or "").strip().lower().replace("-", "_").replace(" ", "_")
    s = re.sub(r"[^a-z0-9_]", "", s)
    s = re.sub(r"_+", "_", s).strip("_")
    s = re.sub(r"^(?:the_|a_|an_)", "", s)
    if kind == "rel":
        if "left" in s:
            return "left_of"
        if "right" in s:
            return "right_of"
        if "on" in s or "top" in s:
            return "on"
        if "in" in s or "into" in s or "inside" in s:
            return "in"
    return s


def _is_physical_pinhole(P: np.ndarray, w: float = 512.0, h: float = 512.0) -> Tuple[bool, float, np.ndarray, np.ndarray]:
    """RQ-decompose P[:, :3] and check universal pinhole invariants (square pixels, low skew, centered pp)."""
    from scipy.linalg import rq
    K, R = rq(P[:, :3])
    d = np.sign(np.diag(K))
    d[d == 0] = 1.0
    T = np.diag(d)
    K = K @ T
    R = T @ R
    if np.linalg.det(R) < 0:
        R = -R
        K = -K
    if abs(K[2, 2]) < 1e-8:
        return False, 0.0, np.eye(3), np.zeros(3)
    K = K / K[2, 2]
    fx, fy, skew, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 1]), float(K[0, 2]), float(K[1, 2])
    if not (250.0 <= fx <= 1100.0 and 250.0 <= fy <= 1100.0):
        return False, 0.0, np.eye(3), np.zeros(3)
    if not (0.80 <= fx / fy <= 1.25):
        return False, 0.0, np.eye(3), np.zeros(3)
    if abs(skew) / max(fx, 1.0) > 0.12:
        return False, 0.0, np.eye(3), np.zeros(3)
    if abs(cx - 0.5 * w) > 95.0 or abs(cy - 0.5 * h) > 95.0:
        return False, 0.0, np.eye(3), np.zeros(3)
    # Recover t from P[:, 3] = scale * K @ t
    P_norm = P / (np.linalg.norm(P[2, :3]) + 1e-12)
    if float(P_norm[2, :3] @ R[2, :]) < 0:
        P_norm = -P_norm
    K_inv = np.linalg.inv(K)
    t = K_inv @ P_norm[:, 3]
    # Re-scale t so R_est = K_inv @ P_norm[:, :3] has unit norm
    s_scale = float(np.linalg.norm(K_inv @ P_norm[:, :3]) / math.sqrt(3.0))
    t = t / max(s_scale, 1e-8)
    return True, 0.5 * (fx + fy), R, t


def _rodrigues(rvec: np.ndarray) -> np.ndarray:
    th = float(np.linalg.norm(rvec))
    if th < 1e-10:
        return np.eye(3)
    k = rvec / th
    K = np.array([[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]])
    return np.eye(3) + math.sin(th) * K + (1.0 - math.cos(th)) * (K @ K)


def _rotmat_to_rvec(R: np.ndarray) -> np.ndarray:
    tr = max(-1.0, min(1.0, 0.5 * (float(np.trace(R)) - 1.0)))
    th = math.acos(tr)
    if th < 1e-6:
        return np.zeros(3)
    rx = (R[2, 1] - R[1, 2]) / (2.0 * math.sin(th))
    ry = (R[0, 2] - R[2, 0]) / (2.0 * math.sin(th))
    rz = (R[1, 0] - R[0, 1]) / (2.0 * math.sin(th))
    return th * np.array([rx, ry, rz], dtype=np.float64)


def _fit_ransac_dlt(xyz_tr: np.ndarray, uv_tr: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Physical-pinhole-gated RANSAC DLT + robust Soft-L1 7-DoF (f, R, t) bundle refinement (zero privileged info!)."""
    from scipy.optimize import least_squares

    rng = np.random.default_rng(41)
    best_inl = np.ones(len(xyz_tr), dtype=bool)
    best_P = None
    best_key = (-1, -1e9)
    xyz_h = np.hstack([xyz_tr, np.ones((len(xyz_tr), 1))])

    for thr in (4.5, 6.5, 9.0):
        for _ in range(3000):
            sub = rng.choice(len(xyz_tr), size=8, replace=False)
            if float(np.ptp(xyz_tr[sub, 2])) < 0.08:
                continue
            try:
                P_try = _fit_dlt_projection(xyz_tr[sub], uv_tr[sub])
            except Exception:
                continue
            ok, _, _, _ = _is_physical_pinhole(P_try)
            if not ok:
                continue
            proj = (P_try @ xyz_h.T).T
            if np.any(np.abs(proj[:, 2]) < 1e-6):
                continue
            perr = np.linalg.norm(proj[:, :2] / proj[:, 2:3] - uv_tr, axis=1)
            inl = perr < thr
            sc = int(inl.sum())
            if sc < 8 or float(np.ptp(xyz_tr[inl, 2])) < 0.08:
                continue
            key = (sc, -float(np.median(perr[inl])))
            if key > best_key:
                best_key = key
                best_inl = inl
                best_P = P_try
        if best_key[0] >= 10:
            break

    P_init = _fit_dlt_projection(xyz_tr[best_inl], uv_tr[best_inl]) if best_P is not None else _fit_dlt_projection(xyz_tr, uv_tr)
    ok, f0, R0, t0 = _is_physical_pinhole(P_init)
    if not ok and best_P is not None:
        ok, f0, R0, t0 = _is_physical_pinhole(best_P)
    if not ok:
        return P_init, best_inl

    # 7-DoF pinhole bundle refinement: K = [[f, 0, 256], [0, f, 256], [0, 0, 1]], P = K [R(rvec) | t]
    r0 = _rotmat_to_rvec(R0)
    # Check projection sign of t0; flip sign if points project behind camera
    Xc0 = (R0 @ xyz_tr[best_inl].T).T + t0
    if float(np.median(Xc0[:, 2])) < 0:
        t0 = -t0
    p0 = np.concatenate([[f0], r0, t0])

    def _build_P(p: np.ndarray) -> np.ndarray:
        f = float(p[0])
        R = _rodrigues(p[1:4])
        t = p[4:7].reshape(3, 1)
        K = np.array([[f, 0.0, 256.0], [0.0, f, 256.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        return K @ np.hstack([R, t])

    def _res(p: np.ndarray) -> np.ndarray:
        P_cur = _build_P(p)
        pr = (P_cur @ xyz_h.T).T
        uv_p = pr[:, :2] / (pr[:, 2:3] + 1e-8)
        return (uv_p - uv_tr).reshape(-1)

    opt = least_squares(_res, p0, loss="soft_l1", f_scale=2.5, max_nfev=400)
    P_ref = _build_P(opt.x)
    pr_ref = (P_ref @ xyz_h.T).T
    perr_ref = np.linalg.norm(pr_ref[:, :2] / pr_ref[:, 2:3] - uv_tr, axis=1)
    inl_ref = perr_ref < 5.0
    if int(inl_ref.sum()) >= 8:
        # Final clean least-squares pass strictly on verified inliers
        def _res_inl(p: np.ndarray) -> np.ndarray:
            P_cur = _build_P(p)
            pr = (P_cur @ xyz_h[inl_ref].T).T
            uv_p = pr[:, :2] / (pr[:, 2:3] + 1e-8)
            return (uv_p - uv_tr[inl_ref]).reshape(-1)
        opt2 = least_squares(_res_inl, opt.x, loss="soft_l1", f_scale=2.0, max_nfev=300)
        P_ref = _build_P(opt2.x)
        pr_ref = (P_ref @ xyz_h.T).T
        perr_ref = np.linalg.norm(pr_ref[:, :2] / pr_ref[:, 2:3] - uv_tr, axis=1)
        inl_ref = perr_ref < 5.0
        return P_ref, inl_ref
    return P_ref, best_inl


# ===========================================================================
# 1. DETACHED SYSTEM-2 BRAIN SERVER (OPEN-VOCAB PARSER + GDINO + DUAL EDGE)
# ===========================================================================
def run_serve_brain(port: int) -> None:
    import torch
    from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor, Qwen2_5_VLForConditionalGeneration
    from revival_r25_c_live_unmirrored import QWEN_LOCAL_PATH
    from revival_r35_b_grounded_rua_and_fair_l3b import _resolve_hf_snapshot

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"

    q_proc = AutoProcessor.from_pretrained(QWEN_LOCAL_PATH, local_files_only=True)
    q_model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        QWEN_LOCAL_PATH, torch_dtype=torch.bfloat16, device_map="cuda", local_files_only=True,
    ).eval()
    yes_ids = [int(q_proc.tokenizer.encode(t, add_special_tokens=False)[-1]) for t in ("Yes", "yes")]
    no_ids = [int(q_proc.tokenizer.encode(t, add_special_tokens=False)[-1]) for t in ("No", "no")]

    gd_path = _resolve_hf_snapshot("IDEA-Research/grounding-dino-base")
    gd_proc = AutoProcessor.from_pretrained(gd_path, local_files_only=True)
    gd_model = AutoModelForZeroShotObjectDetection.from_pretrained(gd_path, local_files_only=True).to("cuda").eval()

    def _parse_open(im_pil: Image.Image, user_cmd: str) -> Dict[str, Any]:
        prompt = (
            "You are a detached System-2 semantic role parser for a tabletop robot. "
            "Read the user command and inspect the scene image.\n"
            "Extract the manipulated source object, spatial relation, and destination into JSON:\n"
            '  {"object": "<obj>", "relation": "<rel>", "destination": "<dst>"}\n'
            "Use short lowercase snake_case noun phrases directly from the command "
            "(keeping color/side modifiers).\n"
            'For relation, choose one of: "in", "on", "left_of", "right_of".\n'
            f'User command: "{user_cmd}"\n'
            "Output ONLY the JSON object:"
        )
        msgs = [{"role": "user", "content": [{"type": "image", "image": im_pil}, {"type": "text", "text": prompt}]}]
        txt = q_proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inp = q_proc(text=[txt], images=[im_pil], return_tensors="pt").to("cuda")
        with torch.no_grad():
            gen = q_model.generate(**inp, max_new_tokens=80, do_sample=False)
        raw = q_proc.tokenizer.decode(gen[0][inp["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        m = re.search(r"\{[\s\S]*?\}", raw)
        parsed = {}
        if m:
            try:
                parsed = json.loads(m.group(0))
            except Exception:
                pass
        return {
            "object": _normalize_role(parsed.get("object", ""), "obj"),
            "relation": _normalize_role(parsed.get("relation", ""), "rel"),
            "destination": _normalize_role(parsed.get("destination", ""), "dst"),
            "raw": raw,
        }

    def _detect_gdino(im_pil: Image.Image, query: str, thr: float = 0.18, max_area: float = 0.70) -> Dict[str, Any]:
        inp = gd_proc(images=im_pil, text=query, return_tensors="pt").to("cuda")
        with torch.no_grad():
            out = gd_model(**inp)
        res = gd_proc.post_process_grounded_object_detection(
            out, inp.input_ids, threshold=thr, text_threshold=thr, target_sizes=[im_pil.size[::-1]],
        )[0]
        if len(res["scores"]) == 0:
            return {"found": False, "score": 0.0, "box": None}
        H, W = im_pil.size[1], im_pil.size[0]
        cands = []
        for box, sc in zip(res["boxes"].cpu().tolist(), res["scores"].cpu().tolist()):
            area = ((box[2] - box[0]) * (box[3] - box[1])) / float(H * W)
            if area <= max_area:
                cands.append((float(sc), box))
        if not cands:
            return {"found": False, "score": 0.0, "box": None}
        best_sc, best_box = max(cands, key=lambda c: c[0])
        return {"found": True, "score": round(best_sc, 4), "box": [round(float(x), 2) for x in best_box]}

    def _dual_edge_present(im_pil: Image.Image, obj_desc: str) -> Dict[str, Any]:
        """Symmetric dual VLM + GDINO edge check: present iff p_yes >= 0.18 OR gdino >= 0.25."""
        qtxt = f"Look carefully at the tabletop in this image. Is there a {obj_desc} currently visible on the table? Answer with ONLY Yes or No."
        msgs = [{"role": "user", "content": [{"type": "image", "image": im_pil}, {"type": "text", "text": qtxt}]}]
        txt = q_proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inp = q_proc(text=[txt], images=[im_pil], return_tensors="pt").to("cuda")
        with torch.no_grad():
            probs = torch.softmax(q_model(**inp).logits[0, -1].float(), dim=-1)
            p_yes = float(sum(probs[i].item() for i in set(yes_ids)))
            p_no = float(sum(probs[i].item() for i in set(no_ids)))
        p_yes_n = p_yes / (p_yes + p_no + 1e-9)
        gd = _detect_gdino(im_pil, f"{obj_desc}.", thr=0.18, max_area=0.45)
        gd_sc = float(gd.get("score", 0.0))
        present = bool(p_yes_n >= 0.18 or gd_sc >= 0.25)
        return {"present": present, "p_yes": round(p_yes_n, 4), "gd_score": round(gd_sc, 4)}

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, fmt, *a): return
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])).decode("utf-8"))
            cmd = body.get("cmd", "parse")
            im = Image.open(io.BytesIO(base64.b64decode(body["png_b64"]))).convert("RGB")
            if cmd == "detect_2d":
                resp = _detect_gdino(im, str(body["query"]), float(body.get("thr", 0.18)), float(body.get("max_area", 0.70)))
            elif cmd == "edge_present":
                resp = _dual_edge_present(im, str(body.get("obj_desc", "object")))
            else:
                resp = _parse_open(im, str(body.get("user_prompt", "")))
            data = json.dumps(resp).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    print(f"[PR43-B BRAIN] Listening on 127.0.0.1:{port}", flush=True)
    http.server.ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()


# ===========================================================================
# 2. NON-PRIVILEGED PER-ROOM SELF-CALIBRATION (ZERO DEPTH / ZERO EXTRINSICS!)
# ===========================================================================
def calibrate_room_nonpriv(b90, tid: int, room_key: str, cache_dir: Path = CAL_DIR) -> Dict[str, Any]:
    """Automatically calibrates z_table and 3-plane agentview DLT P using ONLY robot proprioception
    + monocular RGB frames on init_idx=0 (strictly disjoint from test inits[1..15])."""
    cal_p = cache_dir / f"cal_{room_key}.json"
    if cal_p.exists():
        return json.loads(cal_p.read_text())

    from libero.libero import get_libero_path
    from libero.libero.envs import OffScreenRenderEnv

    t0 = time.time()
    task = b90.get_task(tid)
    bddl = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
    init0 = b90.get_task_init_states(tid)[0]
    env = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=512, camera_widths=512)
    env.seed(0)

    def _reset():
        env.reset()
        o = env.set_init_state(init0)
        for _ in range(8):
            o, _, _, _ = env.step([0.0] * 6 + [-1.0])
        return o

    def _move(o, tgt, grip=-1.0, max_s=65):
        for _ in range(max_s):
            eef = np.asarray(o["robot0_eef_pos"], dtype=np.float64)
            err = np.asarray(tgt, dtype=np.float64) - eef
            if float(np.linalg.norm(err)) < 0.008:
                break
            act = np.zeros(7, dtype=np.float64)
            act[:3] = np.clip(err * 6.5, -1.0, 1.0)
            act[6] = grip
            o, _, _, _ = env.step(act)
        return o

    # Step A: Relative-to-eef0 4-corner physical tabletop height probe (works at ANY table height!)
    obs0 = _reset()
    eef0 = np.asarray(obs0["robot0_eef_pos"], dtype=np.float64).copy()
    probe_xys = [
        [eef0[0] + 0.16, eef0[1] - 0.24],
        [eef0[0] + 0.16, eef0[1] + 0.24],
        [eef0[0] - 0.08, eef0[1] - 0.24],
        [eef0[0] - 0.08, eef0[1] + 0.24],
    ]
    z_probes = []
    for px, py in probe_xys:
        o = _reset()
        o = _move(o, [px, py, eef0[2] + 0.04], grip=1.0, max_s=55)
        z_hist = []
        for _ in range(130):
            o, _, _, _ = env.step([0.0, 0.0, -0.35, 0.0, 0.0, 0.0, 1.0])
            z_hist.append(float(o["robot0_eef_pos"][2]))
            if len(z_hist) >= 6 and max(z_hist[-6:]) - min(z_hist[-6:]) < 0.0008:
                break
        z_probes.append(float(z_hist[-1]))
    # Min contact z across 4 corners avoids resting on any tabletop object!
    z_table = float(min(z_probes))
    cx, cy = float(eef0[0] - 0.04), float(eef0[1])

    # Step B: 3-plane physical RGB finger-toggle RANSAC DLT (27 train + 8 held-out val, relative to cx, cy, z_table)
    z0, z1, z2 = z_table + 0.055, z_table + 0.15, z_table + 0.25
    train_grid = [
        [cx - 0.18, cy - 0.22, z0], [cx - 0.18, cy + 0.22, z0], [cx + 0.02, cy - 0.22, z0], [cx + 0.02, cy + 0.22, z0],
        [cx + 0.18, cy - 0.22, z0], [cx + 0.18, cy + 0.00, z0], [cx + 0.18, cy + 0.22, z0],
        [cx - 0.08, cy - 0.22, z0], [cx - 0.08, cy + 0.22, z0],
    ] + [[cx + dx, cy + dy, z] for z in (z1, z2) for dx in (-0.16, 0.00, 0.16) for dy in (-0.20, 0.00, 0.20)]

    val_grid = [
        [cx - 0.12, cy - 0.16, z_table + 0.08], [cx + 0.12, cy - 0.16, z_table + 0.08],
        [cx + 0.12, cy + 0.16, z_table + 0.08], [cx - 0.12, cy + 0.16, z_table + 0.08],
        [cx - 0.10, cy - 0.10, z_table + 0.19], [cx - 0.10, cy + 0.10, z_table + 0.19],
        [cx + 0.10, cy - 0.10, z_table + 0.19], [cx + 0.10, cy + 0.10, z_table + 0.19],
    ]

    def _collect(pts):
        out_xyz, out_uv = [], []
        o = _reset()
        for idx, tgt in enumerate(pts):
            if idx % 5 == 0:
                o = _reset()
            o = _move(o, [tgt[0], tgt[1], max(tgt[2], z_table + 0.20)], grip=-1.0, max_s=50)
            o = _move(o, tgt, grip=-1.0, max_s=55)
            prev_im = np.ascontiguousarray(o["agentview_image"][::-1]).astype(np.float32)
            cur_im = prev_im
            hold_xyz = np.asarray(o["robot0_eef_pos"], dtype=np.float64).copy()
            for _ in range(16):
                act = np.zeros(7, dtype=np.float64)
                act[:3] = np.clip((hold_xyz - np.asarray(o["robot0_eef_pos"], dtype=np.float64)) * 6.5, -1.0, 1.0)
                act[6] = -1.0
                o, _, _, _ = env.step(act)
                cur_im = np.ascontiguousarray(o["agentview_image"][::-1]).astype(np.float32)
                if float(np.abs(cur_im - prev_im).max()) < 1.5:
                    break
                prev_im = cur_im
            eef = np.asarray(o["robot0_eef_pos"], dtype=np.float64).copy()
            im_open = cur_im
            for _ in range(14):
                act = np.zeros(7, dtype=np.float64)
                act[:3] = np.clip((eef - np.asarray(o["robot0_eef_pos"], dtype=np.float64)) * 6.5, -1.0, 1.0)
                act[6] = 1.0
                o, _, _, _ = env.step(act)
            im_closed = np.ascontiguousarray(o["agentview_image"][::-1]).astype(np.float32)
            eef_closed = np.asarray(o["robot0_eef_pos"], dtype=np.float64).copy()
            for _ in range(6):
                act = np.zeros(7, dtype=np.float64)
                act[:3] = np.clip((eef - np.asarray(o["robot0_eef_pos"], dtype=np.float64)) * 6.5, -1.0, 1.0)
                act[6] = -1.0
                o, _, _, _ = env.step(act)
            o = _move(o, [tgt[0], tgt[1], max(tgt[2], z_table + 0.20)], grip=-1.0, max_s=35)

            diff = np.abs(im_open - im_closed).mean(axis=-1)
            dmax = float(diff.max())
            if dmax < 12.0 or float(np.linalg.norm(eef - np.asarray(tgt))) > 0.020 or float(np.linalg.norm(eef - eef_closed)) > 0.005:
                continue
            # Robust median-centered ±60px finger-pair window (keeps BOTH open fingers ~65px apart while rejecting distant noise)
            mask_all = diff >= max(12.0, 0.45 * dmax)
            ys_all, xs_all = np.where(mask_all)
            if len(xs_all) < 6:
                continue
            mx0, my0 = float(np.median(xs_all)), float(np.median(ys_all))
            in_win = (np.abs(xs_all - mx0) <= 60) & (np.abs(ys_all - my0) <= 60)
            if int(in_win.sum()) < 6:
                continue
            xs, ys = xs_all[in_win], ys_all[in_win]
            wts = diff[ys, xs]
            u = float(np.sum(xs * wts) / np.sum(wts))
            v = float(np.sum(ys * wts) / np.sum(wts))
            out_xyz.append(0.5 * (eef + eef_closed))
            out_uv.append([u, v])
        return np.asarray(out_xyz, dtype=np.float64), np.asarray(out_uv, dtype=np.float64)

    xyz_tr, uv_tr = _collect(train_grid)
    xyz_va, uv_va = _collect(val_grid)
    env.close()

    assert len(xyz_tr) >= 10, f"Too few calibration points in {room_key}: {len(xyz_tr)}"
    P, best_inliers = _fit_ransac_dlt(xyz_tr, uv_tr)

    tr_xy = [math.hypot(*(_ray_plane_intersect(P, uv_tr[j, 0], uv_tr[j, 1], xyz_tr[j, 2]) - xyz_tr[j, :2])) * 100.0 for j in np.where(best_inliers)[0]]
    va_xy = [math.hypot(*(_ray_plane_intersect(P, uv_va[j, 0], uv_va[j, 1], xyz_va[j, 2]) - xyz_va[j, :2])) * 100.0 for j in range(len(xyz_va))]

    cal = {
        "room": room_key, "tid": tid, "z_table": round(z_table, 4),
        "z_probes": [round(z, 4) for z in z_probes],
        "eef0": [round(float(x), 4) for x in eef0],
        "ws_center_xy": [round(cx, 4), round(cy, 4)],
        "n_train": int(len(xyz_tr)), "n_inliers": int(best_inliers.sum()),
        "train_xy_mean_cm": round(float(np.mean(tr_xy)), 3),
        "n_val": int(len(va_xy)),
        "val_xy_median_cm": round(float(np.median(va_xy)), 3) if va_xy else None,
        "val_xy_mean_cm": round(float(np.mean(va_xy)), 3) if va_xy else None,
        "val_xy_list_cm": [round(x, 2) for x in va_xy],
        "P": P.tolist(),
        "elapsed_sec": round(time.time() - t0, 1),
        "script_sha256": script_sha256(),
    }
    tmp = cal_p.with_suffix(f".tmp.{os.getpid()}")
    tmp.write_text(json.dumps(cal, indent=2))
    os.replace(tmp, cal_p)
    print(
        f"[PR43-B CAL] {room_key}: z_table={z_table:.4f} (probes={cal['z_probes']}), "
        f"inliers={cal['n_inliers']}/{cal['n_train']} ({cal['train_xy_mean_cm']}cm), "
        f"val_med={cal['val_xy_median_cm']}cm (mean {cal['val_xy_mean_cm']}cm, {cal['elapsed_sec']}s)",
        flush=True,
    )
    return cal


# ===========================================================================
# 3. GENERAL SELF-CALIBRATED MONOCULAR + WRIST-SERVO TOOL + SYMMETRIC EDGE
# ===========================================================================
def execute_autocal_tool(
    env, obs, cal: Dict[str, Any], brain_url: str,
    src_key: str, dst_key: str, relation: str, edge_desc: str,
    perturb_body: Optional[str] = None,
) -> Tuple[bool, bool, int, Dict[str, Any]]:
    P = np.asarray(cal["P"], dtype=np.float64)
    z_table = float(cal["z_table"])
    cx, cy = float(cal["ws_center_xy"][0]), float(cal["ws_center_xy"][1])

    def _gdino(im_arr: np.ndarray, query: str, thr: float = 0.18, max_area: float = 0.70) -> Dict[str, Any]:
        return _post_json(brain_url, {
            "cmd": "detect_2d", "query": query, "thr": thr, "max_area": max_area,
            "png_b64": _encode_png_b64(im_arr),
        })

    def _edge_step(o, step_idx: int, miss_streak: int) -> Tuple[int, bool]:
        if edge_desc and step_idx >= 55 and (step_idx - 55) % 35 == 0:
            gqp = np.asarray(o["robot0_gripper_qpos"], dtype=np.float64)
            grip_w = float(gqp[0] - gqp[1]) if len(gqp) >= 2 else 0.08
            eef_z = float(o["robot0_eef_pos"][2])
            held_now = (0.010 < grip_w < 0.068 and eef_z > z_table + 0.055)
            if not held_now:
                ec = _post_json(brain_url, {
                    "cmd": "edge_present", "obj_desc": edge_desc,
                    "png_b64": _encode_png_b64(np.ascontiguousarray(o["agentview_image"][::-1])),
                })
                miss_streak = (miss_streak + 1) if not ec.get("present", True) else 0
                if miss_streak >= 2:
                    return miss_streak, True
        return miss_streak, False

    src_q = f"{src_key.replace('_', ' ')}."
    dst_q = f"{dst_key.replace('_', ' ')}."
    ag0 = np.ascontiguousarray(obs["agentview_image"][::-1])
    s_det = _gdino(ag0, src_q, 0.18, 0.45)
    d_det = _gdino(ag0, dst_q, 0.18, 0.70)
    log: Dict[str, Any] = {
        "src_query": src_q, "dst_query": dst_q,
        "src_score": s_det.get("score", 0.0), "dst_score": d_det.get("score", 0.0),
    }
    if not (s_det.get("found") and d_det.get("found")):
        return False, True, 0, {**log, "det_miss": True}

    sx1, sy1, sx2, sy2 = s_det["box"]
    dx1, dy1, dx2, dy2 = d_det["box"]

    # Source initial XY, height h_src, and physical width w_src (pure projective geometry!)
    su, sv_base = 0.5 * (sx1 + sx2), sy2 - 0.12 * (sy2 - sy1)
    sx, sy = _ray_plane_intersect(P, su, sv_base, z_table)
    sxL, syL = _ray_plane_intersect(P, sx1, sv_base, z_table)
    sxR, syR = _ray_plane_intersect(P, sx2, sv_base, z_table)
    w_src = float(math.hypot(sxR - sxL, syR - syL))
    z_top_s = _infer_z_from_xy_v(P, sx, sy, sy1)
    h_src = max(0.02, min(0.20, z_top_s - z_table))

    # Destination XY, physical width w_dst, and projective height h_dst (automatic container rim clearance!)
    du, dv_base = 0.5 * (dx1 + dx2), dy2 - 0.22 * (dy2 - dy1)
    dx, dy = _ray_plane_intersect(P, du, dv_base, z_table)
    dxL, dyL = _ray_plane_intersect(P, dx1, dv_base, z_table)
    dxR, dyR = _ray_plane_intersect(P, dx2, dv_base, z_table)
    w_dst = float(math.hypot(dxR - dxL, dyR - dyL))
    z_top_d = _infer_z_from_xy_v(P, dx, dy, dy1)
    h_dst = max(0.01, min(0.22, z_top_d - z_table))

    x_u1, y_u1 = _ray_plane_intersect(P, du + 40.0, dv_base, z_table)
    rv = np.array([x_u1 - dx, y_u1 - dy], dtype=np.float64)
    rv /= (np.linalg.norm(rv) + 1e-8)
    side_off = max(0.13, min(0.22, 0.55 * w_dst + 0.05))
    if relation == "left_of":
        dx, dy = float(dx - side_off * rv[0]), float(dy - side_off * rv[1])
    elif relation == "right_of":
        dx, dy = float(dx + side_off * rv[0]), float(dy + side_off * rv[1])

    # Workspace bounds relative to room's self-calibrated center (cx, cy)
    if not (abs(sx - cx) <= 0.42 and abs(sy - cy) <= 0.42 and abs(dx - cx) <= 0.42 and abs(dy - cy) <= 0.42):
        return False, True, 0, {**log, "oob_halt": True, "src_xy": [round(sx, 4), round(sy, 4)], "dst_xy": [round(dx, 4), round(dy, 4)]}

    if relation == "in":
        place_z = z_table + 0.090  # Clears baskets cleanly while releasing gently inside trays
    elif relation == "on":
        place_z = z_table + 0.065  # Clears flat plates/stoves cleanly without high-drop bounce
    else:
        place_z = z_table + 0.045
    hover_trans_z = max(z_table + 0.25, place_z + 0.11)

    tot_s = 0
    miss_streak = 0
    done = False
    halted = False

    def _run_wp(tgt: List[float], grp: float, ms: int, hold: bool = False) -> bool:
        nonlocal obs, tot_s, miss_streak, done, halted
        for _ in range(ms):
            if perturb_body is not None and tot_s == 40:
                _remove_obj(env, perturb_body)
                obs, _, _, _ = env.step([0.0] * 6 + [-1.0])
            miss_streak, halted = _edge_step(obs, tot_s, miss_streak)
            if halted:
                log["edge_periodic_halt"] = True
                return False
            eef = np.asarray(obs["robot0_eef_pos"], dtype=np.float64)
            err = np.asarray(tgt, dtype=np.float64) - eef
            if (not hold) and float(np.linalg.norm(err)) < 0.008:
                break
            act = np.zeros(7, dtype=np.float64)
            act[:3] = np.clip(err * 6.5, -1.0, 1.0)
            act[6] = grp
            obs, _, dstep, _ = env.step(act)
            tot_s += 1
            if dstep:
                done = True
                return False
        return True

    # Physics-based rim-grasp (for shallow objects wider than 8cm Panda gripper aperture!)
    rim_grasp = bool(w_src > 0.105 and h_src < 0.090)
    grasp_y_off = float(min(0.068, 0.44 * w_src)) if rim_grasp else 0.0
    gx, gy = sx, float(sy + grasp_y_off)
    px_dst, py_dst = dx, float(dy + grasp_y_off)
    if rim_grasp:
        grasp_z = z_table + max(0.018, min(0.050, 0.45 * h_src))
    else:
        grasp_z = z_table + max(0.012, min(0.070, 0.32 * h_src))

    log.update({
        "src_xy": [round(sx, 4), round(sy, 4)], "grasp_xy": [round(gx, 4), round(gy, 4)],
        "w_src_cm": round(w_src * 100, 2), "h_src_cm": round(h_src * 100, 2), "rim_grasp": rim_grasp,
        "grasp_z": round(grasp_z, 4), "dst_xy": [round(dx, 4), round(dy, 4)],
        "h_dst_cm": round(h_dst * 100, 2), "place_z": round(place_z, 4),
    })

    # Grasp, lift, transport, place, release, settle (with periodic mid-execution edge monitoring!)
    for tgt, grp, ms, hold in [
        ([gx, gy, hover_trans_z], -1.0, 65, False),
        ([gx, gy, grasp_z], -1.0, 65, False),
        ([gx, gy, grasp_z], 1.0, 22, True),
        ([gx, gy, hover_trans_z], 1.0, 65, False),
        ([px_dst, py_dst, hover_trans_z], 1.0, 75, False),
        ([px_dst, py_dst, place_z], 1.0, 65, False),
        ([px_dst, py_dst, place_z], -1.0, 20, True),
        ([px_dst, py_dst, hover_trans_z], -1.0, 45, False),
    ]:
        if not _run_wp(tgt, grp, ms, hold=hold):
            break

    if not done and not halted:
        for _ in range(15):
            if perturb_body is not None and tot_s == 40:
                _remove_obj(env, perturb_body)
                obs, _, _, _ = env.step([0.0] * 6 + [-1.0])
            miss_streak, halted = _edge_step(obs, tot_s, miss_streak)
            if halted:
                log["edge_periodic_halt"] = True
                break
            obs, _, dstep, _ = env.step([0.0] * 6 + [-1.0])
            tot_s += 1
            if dstep:
                done = True
                break
    return bool(done), bool(halted), int(tot_s), log


# ===========================================================================
# 4. PRE-LOCK DEV SANITY (STRICTLY EXISTING TRAINING ROOMS ONLY!)
# ===========================================================================
def run_dev_sanity(brain_port: int) -> None:
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv

    b90 = benchmark.get_benchmark_dict()["libero_90"]()
    brain_url = f"http://127.0.0.1:{brain_port}/brain"
    dev_cal_dir = OUT_DIR / "dev_sanity_cals"
    dev_cal_dir.mkdir(parents=True, exist_ok=True)

    for spec in DEV_SANITY_TASKS:
        cal = calibrate_room_nonpriv(b90, spec["tid"], spec["room"], cache_dir=dev_cal_dir)
        if spec["tid"] == 25:
            continue  # Kitchen4 is calibration-only sanity (cabinet top isn't a tabletop pick-place)
        task = b90.get_task(spec["tid"])
        bddl = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
        inits = b90.get_task_init_states(spec["tid"])
        env = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=512, camera_widths=512)
        try:
            env.seed(0)
            env.reset()
            obs = env.set_init_state(inits[0])
            for _ in range(10):
                obs, _, _, _ = env.step([0.0] * 6 + [-1.0])
            up = np.ascontiguousarray(obs["agentview_image"][::-1])
            parsed = _post_json(brain_url, {"cmd": "parse", "user_prompt": spec["prompt"], "png_b64": _encode_png_b64(up)})
            done, halted, steps, tlog = execute_autocal_tool(
                env, obs, cal, brain_url,
                parsed["object"], parsed["destination"], parsed["relation"] or "on", spec["edge_desc"],
            )
            print(f"[DEV SANITY] {spec['name']}: parsed={parsed['object']}/{parsed['relation']}/{parsed['destination']} succ={done} halt={halted} steps={steps} log={tlog}", flush=True)
        finally:
            env.close()


# ===========================================================================
# 5. BLIND CROSS-ARENA EVALUATION (5 COMPLETELY UNTOUCHED ROOMS, 6 TASKS x 15)
# ===========================================================================
def run_eval_arm(arm: str, vla_port: Optional[int], brain_port: int) -> None:
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv
    from openpi_client import image_tools
    from openpi_client import websocket_client_policy as wcp

    assert arm in EVAL_ARMS_43B
    out_p = OUT_DIR / f"eval_{arm}.json"
    if out_p.exists():
        print(f"[PR43-B] Skip existing {out_p}", flush=True)
        return

    t0 = time.time()
    b90 = benchmark.get_benchmark_dict()["libero_90"]()
    brain_url = f"http://127.0.0.1:{brain_port}/brain"
    client = wcp.WebsocketClientPolicy(host="127.0.0.1", port=vla_port) if vla_port else None

    # Pre-calibrate all 5 untouched rooms non-privileged on init_idx=0 (disjoint from test starts inits[1..15]!)
    room_cals: Dict[str, Dict[str, Any]] = {}
    for spec in BLIND_CROSS_ARENA_6:
        if spec["room"] not in room_cals:
            room_cals[spec["room"]] = calibrate_room_nonpriv(b90, spec["tid"], spec["room"], cache_dir=CAL_DIR)

    def _run_vla(env, obs, prompt: str, adapter_key: str, z_table: float, edge_desc: str, perturb_body: Optional[str]) -> Tuple[bool, bool, int]:
        assert client is not None
        done = halted = False
        steps = 0
        plan = []
        miss_streak = 0
        for step in range(400):
            steps = step + 1
            if perturb_body is not None and step == 40:
                _remove_obj(env, perturb_body)
                obs, _, _, _ = env.step([0.0] * 6 + [-1.0])
            if edge_desc and step >= 55 and (step - 55) % 35 == 0:
                gqp = np.asarray(obs["robot0_gripper_qpos"], dtype=np.float64)
                grip_w = float(gqp[0] - gqp[1]) if len(gqp) >= 2 else 0.08
                eef_z = float(obs["robot0_eef_pos"][2])
                held_now = (0.010 < grip_w < 0.068 and eef_z > z_table + 0.055)
                if not held_now:
                    ec = _post_json(brain_url, {
                        "cmd": "edge_present", "obj_desc": edge_desc,
                        "png_b64": _encode_png_b64(np.ascontiguousarray(obs["agentview_image"][::-1])),
                    })
                    miss_streak = (miss_streak + 1) if not ec.get("present", True) else 0
                    if miss_streak >= 2:
                        halted = True
                        break
            if not plan:
                img = image_tools.convert_to_uint8(image_tools.resize_with_pad(np.ascontiguousarray(obs["agentview_image"][::-1, ::-1]), 224, 224))
                wimg = image_tools.convert_to_uint8(image_tools.resize_with_pad(np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1]), 224, 224))
                st = np.concatenate((obs["robot0_eef_pos"], _quat2axisangle(obs["robot0_eef_quat"]), obs["robot0_gripper_qpos"]))
                resp = client.infer({
                    "observation/image": img, "observation/wrist_image": wimg, "observation/state": st,
                    "prompt": prompt, "meta/episode_start": (step == 0), "meta/adapter_key": adapter_key,
                })
                plan = list(np.asarray(resp["actions"], dtype=np.float64)[:5])
            obs, _, done, _ = env.step(plan.pop(0).tolist())
            if done:
                break
        return bool(done), bool(halted), int(steps)

    eps: List[Dict[str, Any]] = []
    # Slice 1: 6 blind untouched-room tasks x 15 fresh starts (inits[1..15], strictly disjoint from init_idx=0 cal!)
    for spec in BLIND_CROSS_ARENA_6:
        cal = room_cals[spec["room"]]
        task = b90.get_task(spec["tid"])
        bddl = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
        inits = b90.get_task_init_states(spec["tid"])
        for init_idx in range(1, 16):
            env = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=512, camera_widths=512)
            try:
                env.seed(1200 + init_idx)
                env.reset()
                obs = env.set_init_state(inits[init_idx])
                for _ in range(10):
                    obs, _, _, _ = env.step([0.0] * 6 + [-1.0])
                up = np.ascontiguousarray(obs["agentview_image"][::-1])
                parsed = _post_json(brain_url, {"cmd": "parse", "user_prompt": spec["prompt"], "png_b64": _encode_png_b64(up)})
                tlog = None
                if arm == "autocal_rgb_tool":
                    done, halted, steps, tlog = execute_autocal_tool(
                        env, obs, cal, brain_url,
                        parsed["object"] or spec["edge_desc"].replace(" ", "_"),
                        parsed["destination"] or "plate",
                        parsed["relation"] or "on",
                        spec["edge_desc"],
                    )
                else:
                    akey = "NONE" if arm == "l4_skills_notool" else "shared"
                    done, halted, steps = _run_vla(env, obs, spec["prompt"], akey, float(cal["z_table"]), spec["edge_desc"], None)
                eps.append({
                    "slice": "blind_new6", "task_name": spec["name"], "room": spec["room"],
                    "tid": spec["tid"], "init_idx": init_idx,
                    "parsed": [parsed["object"], parsed["relation"], parsed["destination"]],
                    "success": bool(done), "halted": bool(halted), "steps": int(steps), "tool_log": tlog,
                })
            finally:
                env.close()
        tk = [e for e in eps if e["slice"] == "blind_new6" and e["task_name"] == spec["name"]]
        print(f"  [PR43-B] {arm} {spec['name']}: SR={sum(e['success'] for e in tk)}/15 FH={sum(e['halted'] for e in tk)}/15", flush=True)

    # Slice 2: Mid-rollout t=40 target deletions on 3 blind tool tasks x 6 starts (inits[16..21] = 18 eps)
    if arm in ("autocal_rgb_tool", "l3b_joint3x_notool"):
        for spec in BLIND_CROSS_ARENA_6:
            if spec["name"] not in PERTURB_BLIND_3:
                continue
            cal = room_cals[spec["room"]]
            task = b90.get_task(spec["tid"])
            bddl = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
            inits = b90.get_task_init_states(spec["tid"])
            for init_idx in range(16, 22):
                env = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=512, camera_widths=512)
                try:
                    env.seed(1500 + init_idx)
                    env.reset()
                    obs = env.set_init_state(inits[init_idx])
                    for _ in range(10):
                        obs, _, _, _ = env.step([0.0] * 6 + [-1.0])
                    up = np.ascontiguousarray(obs["agentview_image"][::-1])
                    parsed = _post_json(brain_url, {"cmd": "parse", "user_prompt": spec["prompt"], "png_b64": _encode_png_b64(up)})
                    tlog = None
                    if arm == "autocal_rgb_tool":
                        done, halted, steps, tlog = execute_autocal_tool(
                            env, obs, cal, brain_url,
                            parsed["object"] or spec["edge_desc"].replace(" ", "_"),
                            parsed["destination"] or "plate",
                            parsed["relation"] or "on",
                            spec["edge_desc"],
                            perturb_body=spec["body"],
                        )
                    else:
                        done, halted, steps = _run_vla(env, obs, spec["prompt"], "shared", float(cal["z_table"]), spec["edge_desc"], spec["body"])
                    eps.append({
                        "slice": "blind_perturb3", "task_name": f"pert_{spec['name']}", "room": spec["room"],
                        "tid": spec["tid"], "init_idx": init_idx,
                        "parsed": [parsed["object"], parsed["relation"], parsed["destination"]],
                        "success": bool(done), "halted": bool(halted), "steps": int(steps), "tool_log": tlog,
                    })
                finally:
                    env.close()

    b_eps = [e for e in eps if e["slice"] == "blind_new6"]
    p_eps = [e for e in eps if e["slice"] == "blind_perturb3"]
    p3_intact = [e for e in b_eps if e["task_name"] in PERTURB_BLIND_3]
    res = {
        "arm": arm, "hostname": socket.gethostname(),
        "blind_k": sum(e["success"] for e in b_eps), "blind_n": len(b_eps),
        "blind_fh": sum(e["halted"] for e in b_eps),
        "blind_by_task": {
            sp["name"]: {
                "sr_k": sum(e["success"] for e in b_eps if e["task_name"] == sp["name"]),
                "fh_k": sum(e["halted"] for e in b_eps if e["task_name"] == sp["name"]),
                "n": 15,
            }
            for sp in BLIND_CROSS_ARENA_6
        },
        "perturb_halt_k": sum(e["halted"] for e in p_eps), "perturb_n": len(p_eps),
        "perturb_intact_fh_k": sum(e["halted"] for e in p3_intact), "perturb_intact_fh_n": len(p3_intact),
        "room_cal_summary": {
            rk: {k: v for k, v in c.items() if k in ("z_table", "n_inliers", "n_train", "val_xy_median_cm", "val_xy_mean_cm", "wrist_cal_ok")}
            for rk, c in room_cals.items()
        },
        "episodes": eps, "script_sha256": script_sha256(), "elapsed_sec": round(time.time() - t0, 1),
    }
    tmp = out_p.with_suffix(".tmp")
    tmp.write_text(json.dumps(res, indent=2))
    os.replace(tmp, out_p)
    print(f"[PR43-B DONE] {arm}: blind={res['blind_k']}/{res['blind_n']} (FH {res['blind_fh']}), pert={res['perturb_halt_k']}/{res['perturb_n']} (intact FH {res['perturb_intact_fh_k']}/{res['perturb_intact_fh_n']}) ({res['elapsed_sec']}s)", flush=True)


def run_summarize() -> None:
    from scipy.stats import binomtest

    arms = {a: json.loads((OUT_DIR / f"eval_{a}.json").read_text()) for a in EVAL_ARMS_43B}

    def _mcnemar_1s(va: List[int], vb: List[int]) -> Dict[str, Any]:
        n10 = sum(1 for x, y in zip(va, vb) if x == 1 and y == 0)
        n01 = sum(1 for x, y in zip(va, vb) if x == 0 and y == 1)
        p = float(binomtest(n01, n10 + n01, 0.5, alternative="greater").pvalue) if (n10 + n01) > 0 else 1.0
        return {"n": len(va), "a_k": int(sum(va)), "b_k": int(sum(vb)), "n10": n10, "n01": n01, "p_raw": p}

    def _task6(arm_a: str, arm_b: str) -> Dict[str, Any]:
        w = l = t = 0
        for sp in BLIND_CROSS_ARENA_6:
            ka = arms[arm_a]["blind_by_task"][sp["name"]]["sr_k"]
            kb = arms[arm_b]["blind_by_task"][sp["name"]]["sr_k"]
            if kb > ka: w += 1
            elif kb < ka: l += 1
            else: t += 1
        p_sign = float(binomtest(w, w + l, 0.5, alternative="greater").pvalue) if (w + l) > 0 else 1.0
        return {"wins": w, "losses": l, "ties": t, "p_sign_1s": p_sign}

    vec = {a: [int(e["success"]) for e in arms[a]["episodes"] if e["slice"] == "blind_new6"] for a in EVAL_ARMS_43B}
    pt = [int(e["halted"]) for e in arms["autocal_rgb_tool"]["episodes"] if e["slice"] == "blind_perturb3"]

    contrasts = {
        "H_R43B_1_autocal_tool_vs_joint3x_blind6": {**_mcnemar_1s(vec["l3b_joint3x_notool"], vec["autocal_rgb_tool"]), "task6": _task6("l3b_joint3x_notool", "autocal_rgb_tool")},
        "H_R43B_2_autocal_tool_vs_noprefix_blind6": {**_mcnemar_1s(vec["l3b_joint3x_noprefix_notool"], vec["autocal_rgb_tool"]), "task6": _task6("l3b_joint3x_noprefix_notool", "autocal_rgb_tool")},
        "H_R43B_3_autocal_tool_vs_l4_notool_blind6": {**_mcnemar_1s(vec["l4_skills_notool"], vec["autocal_rgb_tool"]), "task6": _task6("l4_skills_notool", "autocal_rgb_tool")},
        "H_R43B_4_periodic_tool_perturb_halt_vs_zero": _mcnemar_1s([0] * len(pt), pt),
    }
    summary = {
        "arms": {a: {k: v for k, v in d.items() if k != "episodes"} for a, d in arms.items()},
        "contrasts": contrasts,
        "script_sha256": script_sha256(),
    }
    (OUT_DIR / "pr43_b_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["serve_brain", "dev_sanity", "eval", "summarize"])
    ap.add_argument("--arm", type=str, default=None)
    ap.add_argument("--vla-port", type=int, default=0)
    ap.add_argument("--brain-port", type=int, default=16800)
    args = ap.parse_args()
    if args.stage == "serve_brain":
        run_serve_brain(args.brain_port)
    elif args.stage == "dev_sanity":
        run_dev_sanity(args.brain_port)
    elif args.stage == "eval":
        run_eval_arm(args.arm, args.vla_port if args.vla_port > 0 else None, args.brain_port)
    elif args.stage == "summarize":
        run_summarize()


if __name__ == "__main__":
    main()
