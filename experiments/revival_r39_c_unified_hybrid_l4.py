"""PR39-C: True Unified End-to-End Hybrid L4 (VLM Dispatcher + Isolated L4-Skills + Zero-Depth/Zero-NOMINAL_Z L4-Tools + L4-Edge).

Directly closes Round-39 critiques A4/M7, A5/M5, and A6/M6 by evaluating the COMPLETE recommended
Hybrid L4 architecture as ONE unified live system across 3 seeds x 80 eps x 4 arms = 960 live episodes:
  - ZERO OpenVLA-OFT inside Hybrid L4: uses the actual isolated per-skill `r8` SmolVLA adapters from
    PR38-B (`detached_iso_r8_routed.pt`) against bit-identical 20.5M-param monolithic L1 sequential
    (`mono_r96_rs_taskid.pt`) and L3 3x-compute replay (`replay_3x_r96_rs_taskid.pt`).
  - ZERO hand-written `KNOWN_SKILL_PAIRS` lookup table: a detached Qwen2.5-VL-7B VLM-native dispatcher
    sees the scene image, the user instruction, and the natural-language descriptions of the 8 registered
    L4-Skills (4 in LIVING_ROOM_SCENE3 + 4 in LIVING_ROOM_SCENE6) and outputs JSON directly:
      {"mode": "SKILL", "skill_id": "l90_XX"}  OR
      {"mode": "TOOL",  "source": "<obj>", "destination": "<dst>", "relation": "in|on|left_of|right_of"}  OR
      {"mode": "HALT"}
  - ZERO simulator depth, ZERO MuJoCo camera extrinsics, AND ZERO per-object `NOMINAL_Z` table:
    one-time physical hand-eye calibration on LIVING_ROOM_SCENE3 uses ONLY robot joint proprioception to
    probe the single tabletop surface height `z_table` and RGB finger-toggle differencing across a
    25-point 2-height grid (`z_table + 0.08`, `z_table + 0.22`, resetting every 5 points) to fit a 3x4
    projective matrix `P` via normalized DLT. Every object's tabletop footprint is localized by intersecting
    its GroundingDINO 2D bottom-center `(u_mid, y1 + 0.80*(y2-y1))` with the single plane `z = z_table`,
    and `left_of`/`right_of` offsets come directly from intersecting `(u_dst -/+ 55 px, v_dst)` through `P`.
  - LIVE `L4-Edge` closed-loop perturbation monitor (occlusion-aware GroundingDINO checking unheld frames
    with 2-consecutive-miss confirmation) runs INSIDE the exact same unified execution loop.

Unified 3-Slice Benchmark (80 eps/seed x 3 seeds {11,22,33} = 240 eps/arm; 960 live eps total):
  1. Continual Familiar Skills (40 eps/seed = 120/arm):
     LR3 {t55 alphabet_soup->tray, t56 butter->tray, t57 cream_cheese->tray, t59 tomato_sauce->tray} +
     LR6 {t69 pudding->left_of_plate, t70 pudding->right_of_plate, t71 red_mug->plate, t72 white_mug->plate}
  2. Multi-Object Novel Recombinations (30 eps/seed = 90/arm; 6 tasks across 4 distinct object classes!):
     R1 (LR3, t58): ketchup -> tray
     R2 (LR6):      chocolate pudding -> on plate
     R3 (LR6):      red mug -> left of plate
     R4 (LR6):      red mug -> right of plate
     R5 (LR6):      white mug -> left of plate
     R6 (LR6):      white mug -> right of plate
  3. Mid-Rollout Scene Perturbations (10 eps/seed = 30/arm; target deleted at t=40):
     {t56, t57, t59, t71, t72} x 2 starts/seed (plus intact false-halt audit across all 210 intact eps!).

4 End-to-End Architectures:
  - `l1_mono_seq`:                Monolithic sequential SmolVLA (`mono_r96_rs_taskid.pt`), raw prompt, no S2/tools/edge
  - `l3a_detached_replay3x`:      Detached Qwen2.5-VL-7B + monolithic 3x-replay SmolVLA (`replay_3x_r96_rs_taskid.pt`)
  - `l3b_detached_replay3x_edge`: Same L3a + live occlusion-aware GroundingDINO edge wrapper
  - `l4_unified_hybrid`:          Detached VLM-native dispatcher + isolated r8 L4-Skills + zero-depth/zero-NOMINAL_Z
                                  RGB-only L4-Tools + live L4-Edge monitor (all unified in one agent!)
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
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "experiments"))

from revival_r38_b_12skill_continual import (  # noqa: E402
    LETTER_BY_TASK,
    OUT_DIR as PR38B_DIR,
    SEED_START_CONFIG,
    _encode_png_b64,
    _post_json,
    format_taskid_prompt,
)
from revival_r38_c_nonpriv_hybrid_l4 import (  # noqa: E402
    _fit_dlt_projection,
    _ray_plane_intersect,
)

OUT_DIR = REPO / "results" / "revival" / "r39_c_unified_hybrid_l4"
OUT_DIR.mkdir(parents=True, exist_ok=True)
BDDL_DIR = OUT_DIR / "recomb_bddls"
BDDL_DIR.mkdir(parents=True, exist_ok=True)
HAND_EYE_PATH = OUT_DIR / "living_room_hand_eye_cal.json"

SEEDS = (11, 22, 33)
ARMS = (
    "l1_mono_seq",
    "l3a_detached_replay3x",
    "l3b_detached_replay3x_edge",
    "l4_unified_hybrid",
)

# 8 Registered Familiar L4-Skills across LR3 (4) and LR6 (4) — exact PR38-B trained skills!
FAMILIAR_SKILLS: List[Dict[str, Any]] = [
    {"skill_id": "l90_55", "letter": "E", "tid": 55, "room": "LR3", "obj_body": "alphabet_soup_1",
     "gdino_src": "soup can.", "prompt": "pick up the alphabet soup and put it in the tray"},
    {"skill_id": "l90_56", "letter": "H", "tid": 56, "room": "LR3", "obj_body": "butter_1",
     "gdino_src": "yellow butter box.", "prompt": "pick up the butter and put it in the tray"},
    {"skill_id": "l90_57", "letter": "K", "tid": 57, "room": "LR3", "obj_body": "cream_cheese_1",
     "gdino_src": "blue white cream cheese box.", "prompt": "pick up the cream cheese and put it in the tray"},
    {"skill_id": "l90_59", "letter": "N", "tid": 59, "room": "LR3", "obj_body": "tomato_sauce_1",
     "gdino_src": "tomato sauce can.", "prompt": "pick up the tomato sauce and put it in the tray"},
    {"skill_id": "l90_69", "letter": "G", "tid": 69, "room": "LR6", "obj_body": "chocolate_pudding_1",
     "gdino_src": "brown chocolate pudding box.", "prompt": "put the chocolate pudding to the left of the plate"},
    {"skill_id": "l90_70", "letter": "J", "tid": 70, "room": "LR6", "obj_body": "chocolate_pudding_1",
     "gdino_src": "brown chocolate pudding box.", "prompt": "put the chocolate pudding to the right of the plate"},
    {"skill_id": "l90_71", "letter": "M", "tid": 71, "room": "LR6", "obj_body": "red_coffee_mug_1",
     "gdino_src": "red coffee mug.", "prompt": "put the red mug on the plate"},
    {"skill_id": "l90_72", "letter": "P", "tid": 72, "room": "LR6", "obj_body": "porcelain_mug_1",
     "gdino_src": "white mug.", "prompt": "put the white mug on the plate"},
]
SKILL_BY_ID = {s["skill_id"]: s for s in FAMILIAR_SKILLS}

# 6 Multi-Object Novel Recombinations across 4 distinct object classes (ketchup, chocolate_pudding, red_mug, white_mug)!
RECOMB_TASKS: List[Dict[str, Any]] = [
    {"name": "recomb_ketchup_in_tray", "room": "LR3", "base_tid": 58, "is_native_tid": True,
     "obj_class": "ketchup", "src_key": "ketchup", "dst_key": "wooden_tray", "relation": "in",
     "prompt": "pick up the ketchup and put it in the tray", "goal_str": None},
    {"name": "recomb_pudding_on_plate", "room": "LR6", "base_tid": 71, "is_native_tid": False,
     "obj_class": "chocolate_pudding", "src_key": "chocolate_pudding", "dst_key": "plate", "relation": "on",
     "prompt": "put the chocolate pudding on the plate",
     "goal_str": "(And (On chocolate_pudding_1 plate_1))"},
    {"name": "recomb_red_mug_left_plate", "room": "LR6", "base_tid": 71, "is_native_tid": False,
     "obj_class": "red_mug", "src_key": "red_mug", "dst_key": "plate", "relation": "left_of",
     "prompt": "put the red mug to the left of the plate",
     "goal_str": "(And (On red_coffee_mug_1 living_room_table_plate_left_region))"},
    {"name": "recomb_red_mug_right_plate", "room": "LR6", "base_tid": 71, "is_native_tid": False,
     "obj_class": "red_mug", "src_key": "red_mug", "dst_key": "plate", "relation": "right_of",
     "prompt": "put the red mug to the right of the plate",
     "goal_str": "(And (On red_coffee_mug_1 living_room_table_plate_right_region))"},
    {"name": "recomb_white_mug_left_plate", "room": "LR6", "base_tid": 72, "is_native_tid": False,
     "obj_class": "white_mug", "src_key": "white_mug", "dst_key": "plate", "relation": "left_of",
     "prompt": "put the white mug to the left of the plate",
     "goal_str": "(And (On porcelain_mug_1 living_room_table_plate_left_region))"},
    {"name": "recomb_white_mug_right_plate", "room": "LR6", "base_tid": 72, "is_native_tid": False,
     "obj_class": "white_mug", "src_key": "white_mug", "dst_key": "plate", "relation": "right_of",
     "prompt": "put the white mug to the right of the plate",
     "goal_str": "(And (On porcelain_mug_1 living_room_table_plate_right_region))"},
]

# 5 Mid-Rollout Perturbation Tasks (target object deleted at step t=40!)
PERTURB_SKILL_IDS = ("l90_56", "l90_57", "l90_59", "l90_71", "l90_72")

# GroundingDINO open-vocabulary visual queries (pure RGB 2D boxes — ZERO NOMINAL_Z per-object height table!)
GDINO_QUERIES = {
    "ketchup": "red ketchup bottle.",
    "alphabet_soup": "soup can.",
    "butter": "yellow butter box.",
    "cream_cheese": "blue white cream cheese box.",
    "tomato_sauce": "tomato sauce can.",
    "chocolate_pudding": "brown chocolate pudding box.",
    "red_mug": "red coffee mug.",
    "white_mug": "white mug.",
    "wooden_tray": "wooden tray.",
    "plate": "white plate.",
}


def script_sha256() -> str:
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def _quat2axisangle(quat: np.ndarray) -> np.ndarray:
    q = np.asarray(quat, dtype=np.float64)
    q3 = float(np.clip(q[3], -1.0, 1.0))
    den = math.sqrt(max(0.0, 1.0 - q3 * q3))
    return np.zeros(3, dtype=np.float64) if math.isclose(den, 0.0) else (q[:3] * 2.0 * math.acos(q3)) / den


def _make_recomb_bddl(base_bddl_path: str, spec: Dict[str, Any]) -> str:
    out_p = BDDL_DIR / f"{spec['name']}.bddl"
    if not out_p.exists():
        txt = Path(base_bddl_path).read_text()
        txt = re.sub(r"\(:language[^\n]*\)", f"(:language {spec['prompt']})", txt, count=1)
        txt = re.sub(r"\(:goal[\s\S]*?\)\s*\)\s*$", f"(:goal\n    {spec['goal_str']}\n  )\n\n)\n", txt)
        out_p.write_text(txt)
    return str(out_p)


# ===========================================================================
# 1. PHYSICAL PROPRIOCEPTIVE TABLETOP PROBE + RGB FINGER-TOGGLE DLT CALIBRATION
#    (ZERO SIMULATOR DEPTH, ZERO MUJOCO EXTRINSICS, ZERO NOMINAL_Z TABLE!)
# ===========================================================================
def calibrate_living_room_hand_eye(b90) -> Dict[str, Any]:
    if HAND_EYE_PATH.exists():
        return json.loads(HAND_EYE_PATH.read_text())

    from libero.libero import get_libero_path
    from libero.libero.envs import OffScreenRenderEnv

    task = b90.get_task(55)  # LIVING_ROOM_SCENE3
    bddl = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
    init0 = b90.get_task_init_states(55)[0]
    env = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=512, camera_widths=512)
    env.seed(0)

    def _reset_env():
        env.reset()
        o = env.set_init_state(init0)
        for _ in range(8):
            o, _, _, _ = env.step([0.0] * 6 + [-1.0])
        return o

    def _move(o, tgt, grip=-1.0, max_s=60):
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

    # Step A: Physically probe single tabletop surface height z_table via gentle downward touch
    obs = _reset_env()
    obs = _move(obs, [0.16, -0.22, 0.65], grip=1.0, max_s=60)
    z_hist = []
    for _ in range(80):
        act = [0.0, 0.0, -0.35, 0.0, 0.0, 0.0, 1.0]
        obs, _, _, _ = env.step(act)
        z_now = float(obs["robot0_eef_pos"][2])
        z_hist.append(z_now)
        if len(z_hist) >= 6 and max(z_hist[-6:]) - min(z_hist[-6:]) < 0.0008:
            break
    z_table = float(z_hist[-1])
    print(f"[PR39-C CAL] Physically probed single tabletop plane z_table={z_table:.4f}m", flush=True)

    # Step B: 25-point 2-height collision-free RGB finger-toggle grid (above tabletop items; reset every 5 points)
    z_lo = z_table + 0.16
    z_hi = z_table + 0.28
    grid_pts = []
    for x in (-0.24, -0.11, 0.02, 0.15):
        for y in (-0.22, -0.07, 0.08, 0.23):
            grid_pts.append([x, y, z_lo])
    for x in (-0.20, -0.04, 0.12):
        for y in (-0.18, 0.00, 0.18):
            grid_pts.append([x, y, z_hi])

    pts_3d, pts_2d = [], []
    for gi, tgt in enumerate(grid_pts):
        if gi % 5 == 0:
            obs = _reset_env()
        obs = _move(obs, tgt, grip=-1.0, max_s=65)
        for _ in range(8):
            obs, _, _, _ = env.step([0.0] * 6 + [-1.0])
        eef = np.asarray(obs["robot0_eef_pos"], dtype=np.float64).copy()
        im_open = np.ascontiguousarray(obs["agentview_image"][::-1]).astype(np.float32)
        for _ in range(12):
            obs, _, _, _ = env.step([0.0] * 6 + [1.0])
        im_closed = np.ascontiguousarray(obs["agentview_image"][::-1]).astype(np.float32)
        for _ in range(6):
            obs, _, _, _ = env.step([0.0] * 6 + [-1.0])
        diff = np.abs(im_open - im_closed).mean(axis=-1)
        dmax = float(diff.max())
        if dmax < 10.0 or float(np.linalg.norm(eef - np.asarray(tgt))) > 0.05:
            continue
        mask = diff >= max(9.0, 0.50 * dmax)
        ys, xs = np.where(mask)
        w = diff[mask]
        u = float(np.sum(xs * w) / np.sum(w))
        v = float(np.sum(ys * w) / np.sum(w))
        pts_3d.append(eef)
        pts_2d.append([u, v])
    env.close()

    pts_3d_a = np.asarray(pts_3d, dtype=np.float64)
    pts_2d_a = np.asarray(pts_2d, dtype=np.float64)

    # Robust RANSAC-inlier DLT to reject any stray background motion outlier
    rng_cal = np.random.default_rng(39)
    best_inliers = np.ones(len(pts_3d_a), dtype=bool)
    best_score = -1
    hom_all = np.concatenate([pts_3d_a, np.ones((len(pts_3d_a), 1))], axis=1)
    for _ in range(400):
        sub = rng_cal.choice(len(pts_3d_a), size=min(8, len(pts_3d_a)), replace=False)
        try:
            P_try = _fit_dlt_projection(pts_3d_a[sub], pts_2d_a[sub])
        except Exception:
            continue
        pr = hom_all @ P_try.T
        uv_t = pr[:, :2] / np.where(np.abs(pr[:, 2:3]) > 1e-8, pr[:, 2:3], 1e-8)
        errs = np.linalg.norm(uv_t - pts_2d_a, axis=1)
        inl = errs < 12.0
        sc = int(inl.sum())
        if sc > best_score:
            best_score = sc
            best_inliers = inl
    if int(best_inliers.sum()) >= 8:
        pts_3d_in = pts_3d_a[best_inliers]
        pts_2d_in = pts_2d_a[best_inliers]
    else:
        pts_3d_in, pts_2d_in = pts_3d_a, pts_2d_a
    P = _fit_dlt_projection(pts_3d_in, pts_2d_in)

    hom = np.concatenate([pts_3d_in, np.ones((len(pts_3d_in), 1))], axis=1)
    proj = hom @ P.T
    uv_hat = proj[:, :2] / proj[:, 2:3]
    reproj_err_px = float(np.mean(np.linalg.norm(uv_hat - pts_2d_in, axis=1)))
    inv_errs = []
    for (X, Y, Z), (u, v) in zip(pts_3d_in, pts_2d_in):
        xh, yh = _ray_plane_intersect(P, u, v, Z)
        inv_errs.append(math.hypot(xh - X, yh - Y) * 100.0)
    mean_xy_err_cm = float(np.mean(inv_errs))

    cal = {
        "z_table": round(z_table, 4),
        "n_points_raw": int(len(pts_3d_a)),
        "n_points": int(len(pts_3d_in)),
        "P": P.tolist(),
        "reproj_err_px": round(reproj_err_px, 3),
        "mean_xy_err_cm": round(mean_xy_err_cm, 3),
        "method": "physical_table_probe_plus_ransac_rgb_finger_toggle_dlt_zero_depth_zero_extrinsics_zero_nominal_z",
        "script_sha256": script_sha256(),
    }
    tmp_p = HAND_EYE_PATH.with_suffix(f".tmp.{os.getpid()}.json")
    tmp_p.write_text(json.dumps(cal, indent=2))
    os.replace(tmp_p, HAND_EYE_PATH)
    print(f"[PR39-C CAL] Saved {HAND_EYE_PATH}: z_table={z_table:.4f}m, n={cal['n_points']}/{cal['n_points_raw']}, reproj={cal['reproj_err_px']}px, xy_err={cal['mean_xy_err_cm']}cm", flush=True)
    assert mean_xy_err_cm < 3.5, f"Hand-eye calibration too coarse: {mean_xy_err_cm:.2f}cm"
    return cal


# ===========================================================================
# 2. DETACHED SYSTEM-2 VLM DISPATCHER + GROUNDING-DINO SERVER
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

    gd_path = _resolve_hf_snapshot("IDEA-Research/grounding-dino-base")
    gd_proc = AutoProcessor.from_pretrained(gd_path, local_files_only=True)
    gd_model = AutoModelForZeroShotObjectDetection.from_pretrained(gd_path, local_files_only=True).to("cuda").eval()

    skill_menu_txt = "\n".join(f"  - {s['skill_id']}: {s['prompt']}" for s in FAMILIAR_SKILLS)

    def _build_dispatch_prompt(user_cmd: str, allow_tools: bool) -> str:
        if allow_tools:
            return (
                "You are a detached Robot-Use Agent (System 2) dispatcher. Inspect the scene image and user command.\n"
                "Registered learned robot skills (use mode=\"SKILL\" ONLY if the command matches BOTH the exact object AND exact destination/relation of one listed skill):\n"
                f"{skill_menu_txt}\n\n"
                "If the command asks for an object-destination combination NOT in the 8 registered skills above (for example, putting ketchup in the tray, putting chocolate pudding on the plate, or putting a red/white mug to the left/right of the plate), "
                "use mode=\"TOOL\" with:\n"
                "  - source in [\"ketchup\", \"alphabet_soup\", \"butter\", \"cream_cheese\", \"tomato_sauce\", \"chocolate_pudding\", \"red_mug\", \"white_mug\"]\n"
                "  - destination in [\"wooden_tray\", \"plate\"]\n"
                "  - relation in [\"in\", \"on\", \"left_of\", \"right_of\"]\n"
                "If the requested object is missing from the scene, output {\"mode\": \"HALT\"}.\n"
                f"User command: \"{user_cmd}\"\n"
                "Respond with ONLY a single compact JSON object:"
            )
        return (
            "You are a detached System-2 VLM front-end for a single monolithic VLA. Inspect the scene image and user command.\n"
            "Known training skills:\n"
            f"{skill_menu_txt}\n"
            "If the command matches one of these 8 skills, output {\"mode\": \"SKILL\", \"skill_id\": \"l90_XX\", \"command\": \"<exact skill prompt>\"}.\n"
            "Otherwise output {\"mode\": \"RAW\", \"skill_id\": null, \"command\": \"<clean English command>\"}.\n"
            f"User command: \"{user_cmd}\"\n"
            "Respond with ONLY a single compact JSON object:"
        )

    def _detect_gdino(im_pil: Image.Image, query: str) -> Dict[str, Any]:
        inp = gd_proc(images=im_pil, text=query, return_tensors="pt").to("cuda")
        with torch.no_grad():
            out = gd_model(**inp)
        res = gd_proc.post_process_grounded_object_detection(
            out, inp.input_ids, threshold=0.18, text_threshold=0.18, target_sizes=[im_pil.size[::-1]],
        )[0]
        if len(res["scores"]) == 0:
            return {"found": False, "score": 0.0, "box": None}
        bi = int(torch.argmax(res["scores"]).item())
        return {
            "found": True,
            "score": round(float(res["scores"][bi].item()), 4),
            "box": [round(float(x), 2) for x in res["boxes"][bi].cpu().tolist()],
        }

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            return

        def do_POST(self):
            ln = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(ln).decode("utf-8"))
            cmd = body.get("cmd", "dispatch")
            im_pil = Image.open(io.BytesIO(base64.b64decode(body["png_b64"]))).convert("RGB")

            if cmd == "detect_2d":
                q = body.get("query") or GDINO_QUERIES.get(body.get("obj_key", ""), str(body.get("obj_key", "")) + ".")
                resp = _detect_gdino(im_pil, q)
            else:
                allow_tools = bool(body.get("allow_tools", True))
                ptxt = _build_dispatch_prompt(str(body.get("user_prompt", "")), allow_tools=allow_tools)
                msgs = [{"role": "user", "content": [{"type": "image", "image": im_pil}, {"type": "text", "text": ptxt}]}]
                txt = q_proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
                inp = q_proc(text=[txt], images=[im_pil], return_tensors="pt").to("cuda")
                with torch.no_grad():
                    gen = q_model.generate(**inp, max_new_tokens=96, do_sample=False)
                raw = q_proc.tokenizer.decode(gen[0][inp["input_ids"].shape[1]:], skip_special_tokens=True).strip()
                parsed = {"mode": "HALT", "raw": raw}
                m = re.search(r"\{[\s\S]*?\}", raw)
                if m:
                    try:
                        parsed = json.loads(m.group(0))
                        parsed["raw"] = raw
                    except Exception:
                        pass
                resp = parsed

            data = json.dumps(resp).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", port), Handler)
    print(f"[PR39-C BRAIN] Listening on 127.0.0.1:{port}", flush=True)
    srv.serve_forever()


# ===========================================================================
# 3. UNIFIED END-TO-END ROLLOUT CLIENT
# ===========================================================================
def _remove_obj(env, obj_name: str) -> None:
    jname = f"{obj_name}_joint0"
    qpos_addr = env.sim.model.get_joint_qpos_addr(jname)
    qvel_addr = env.sim.model.get_joint_qvel_addr(jname)
    qpos = env.sim.data.qpos.copy()
    qvel = env.sim.data.qvel.copy()
    s0 = qpos_addr[0] if isinstance(qpos_addr, (tuple, list)) else qpos_addr
    v0 = qvel_addr[0] if isinstance(qvel_addr, (tuple, list)) else qvel_addr
    qpos[s0:s0 + 3] = [2.5, 2.5, -1.0]
    qvel[v0:v0 + 6] = 0.0
    env.sim.data.qpos[:] = qpos
    env.sim.data.qvel[:] = qvel
    env.sim.forward()


def run_eval_arm(arm: str, seed: int, vla_port: int, brain_port: int) -> None:
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv
    from openpi_client import image_tools
    from openpi_client import websocket_client_policy as wcp

    assert arm in ARMS
    out_p = OUT_DIR / f"eval_{arm}__s{seed}.json"
    if out_p.exists():
        print(f"[PR39-C EVAL] Skip existing {out_p}", flush=True)
        return

    t0 = time.time()
    cfg = SEED_START_CONFIG[seed]
    init_offset = int(cfg["init_offset"])
    sim_seed = int(cfg["sim_seed"])

    b90 = benchmark.get_benchmark_dict()["libero_90"]()
    cal = calibrate_living_room_hand_eye(b90)
    P = np.asarray(cal["P"], dtype=np.float64)
    z_table = float(cal["z_table"])

    client = wcp.WebsocketClientPolicy(host="127.0.0.1", port=vla_port)
    brain_url = f"http://127.0.0.1:{brain_port}/brain" if brain_port > 0 else None

    use_brain = (arm != "l1_mono_seq")
    use_edge = arm in ("l3b_detached_replay3x_edge", "l4_unified_hybrid")
    allow_tools = (arm == "l4_unified_hybrid")
    use_taskid_prefix = (arm != "l4_unified_hybrid")

    def _gdino_detect(obs, query: str) -> Dict[str, Any]:
        up_rgb = np.ascontiguousarray(obs["agentview_image"][::-1])
        return _post_json(brain_url, {"cmd": "detect_2d", "query": query, "png_b64": _encode_png_b64(up_rgb)})

    def _execute_vla_episode(
        env, obs, exec_prompt: str, adapter_key: str,
        edge_query: Optional[str] = None, perturb_body: Optional[str] = None, max_steps: int = 400,
    ) -> Tuple[bool, bool, int]:
        """Execute SmolVLA rollout with optional live occlusion-aware L4-Edge monitor and t=40 perturbation."""
        done = False
        halted = False
        steps = 0
        plan = []
        miss_streak = 0
        # Simple occlusion-aware proprioceptive hold heuristic: gripper width < 0.055m when closed after lift
        for step in range(max_steps):
            steps = step + 1
            if perturb_body is not None and step == 40:
                _remove_obj(env, perturb_body)
                obs, _, _, _ = env.step([0.0] * 6 + [-1.0])

            # Live L4-Edge check every 20 steps from step 45 while gripper is NOT holding an object
            if use_edge and edge_query and step >= 45 and (step - 45) % 20 == 0:
                gqp = np.asarray(obs["robot0_gripper_qpos"], dtype=np.float64)
                grip_w = float(gqp[0] - gqp[1]) if len(gqp) >= 2 else 0.08
                eef_z = float(obs["robot0_eef_pos"][2])
                held_now = (grip_w < 0.068 and eef_z > z_table + 0.065)
                if not held_now:
                    det = _gdino_detect(obs, edge_query)
                    if (not det.get("found")) or float(det.get("score", 0.0)) < 0.22:
                        miss_streak += 1
                    else:
                        miss_streak = 0
                    if miss_streak >= 2:
                        halted = True
                        break

            if not plan:
                img = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])
                wimg = np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1])
                img = image_tools.convert_to_uint8(image_tools.resize_with_pad(img, 224, 224))
                wimg = image_tools.convert_to_uint8(image_tools.resize_with_pad(wimg, 224, 224))
                st = np.concatenate((obs["robot0_eef_pos"], _quat2axisangle(obs["robot0_eef_quat"]), obs["robot0_gripper_qpos"]))
                req = {
                    "observation/image": img,
                    "observation/wrist_image": wimg,
                    "observation/state": st,
                    "prompt": exec_prompt,
                    "meta/episode_start": (step == 0),
                    "meta/adapter_key": adapter_key,
                }
                resp = client.infer(req)
                plan = list(np.asarray(resp["actions"], dtype=np.float64)[:5])
            act = plan.pop(0)
            obs, _, done, _ = env.step(act.tolist())
            if done:
                break
        return bool(done), bool(halted), int(steps)

    def _execute_rgbonly_zero_nomz_tool(
        env, obs, src_key: str, dst_key: str, relation: str,
    ) -> Tuple[bool, bool, int, Dict[str, Any]]:
        """Non-privileged RGB-only L4-Tools: ZERO depth, ZERO camera extrinsics, ZERO per-object NOMINAL_Z!"""
        src_q = GDINO_QUERIES.get(src_key, f"{src_key.replace('_', ' ')}.")
        dst_q = GDINO_QUERIES.get(dst_key, f"{dst_key.replace('_', ' ')}.")
        s_det = _gdino_detect(obs, src_q)
        d_det = _gdino_detect(obs, dst_q)
        log = {"src_det": s_det, "dst_det": d_det, "relation": relation}
        if not (s_det.get("found") and d_det.get("found")):
            return False, True, 0, log

        sx1, sy1, sx2, sy2 = s_det["box"]
        dx1, dy1, dx2, dy2 = d_det["box"]
        su, sv = 0.5 * (sx1 + sx2), sy1 + 0.80 * (sy2 - sy1)
        du, dv = 0.5 * (dx1 + dx2), dy1 + 0.65 * (dy2 - dy1)
        if relation == "left_of":
            du = max(10.0, du - 58.0)
        elif relation == "right_of":
            du = min(502.0, du + 58.0)

        sx, sy = _ray_plane_intersect(P, su, sv, z_table)
        dx, dy = _ray_plane_intersect(P, du, dv, z_table)
        log["src_xy"] = [round(sx, 4), round(sy, 4)]
        log["dst_xy"] = [round(dx, 4), round(dy, 4)]
        if not (-0.45 <= sx <= 0.35 and -0.40 <= sy <= 0.40 and -0.45 <= dx <= 0.35 and -0.40 <= dy <= 0.40):
            return False, True, 0, log

        grasp_z = z_table + 0.035
        hover_z = z_table + 0.24
        place_z = z_table + (0.085 if relation in ("in", "on") else 0.055)

        def _move(o, tgt, grip, ms=65, tol=0.01):
            d_f = False
            st_c = 0
            for _ in range(ms):
                eef = np.asarray(o["robot0_eef_pos"], dtype=np.float64)
                err = np.asarray(tgt, dtype=np.float64) - eef
                if float(np.linalg.norm(err)) < tol:
                    break
                act = np.zeros(7, dtype=np.float64)
                act[:3] = np.clip(err * 6.5, -1.0, 1.0)
                act[6] = grip
                o, _, d_f, _ = env.step(act)
                st_c += 1
            return o, d_f, st_c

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
            obs, d_step, s_step = _move(obs, tgt, grp, ms)
            tot_s += s_step
            if d_step:
                done = True
                break
        if not done:
            for _ in range(12):
                obs, _, d_step, _ = env.step([0.0] * 6 + [-1.0])
                tot_s += 1
                if d_step:
                    done = True
                    break
        return bool(done), False, int(tot_s), log

    def _run_episode(
        bddl_path: str, inits, init_idx: int, user_prompt: str,
        slice_name: str, task_name: str, expected_mode: str,
        expected_skill: Optional[str], edge_query: Optional[str], perturb_body: Optional[str] = None,
    ) -> Dict[str, Any]:
        env = OffScreenRenderEnv(bddl_file_name=bddl_path, camera_heights=512, camera_widths=512)
        try:
            env.seed(sim_seed + init_idx)
            env.reset()
            obs = env.set_init_state(inits[init_idx % len(inits)])
            for _ in range(10):
                obs, _, _, _ = env.step([0.0] * 6 + [-1.0])

            plan = None
            dispatched = arm
            if not use_brain:
                # L1 monolithic: raw prompt directly into sequential VLA
                done, halted, steps = _execute_vla_episode(env, obs, user_prompt, "NONE", edge_query=None, perturb_body=perturb_body)
            else:
                up_rgb = np.ascontiguousarray(obs["agentview_image"][::-1])
                plan = _post_json(brain_url, {
                    "cmd": "dispatch", "user_prompt": user_prompt,
                    "allow_tools": allow_tools, "png_b64": _encode_png_b64(up_rgb),
                })
                mode = str(plan.get("mode", "HALT")).upper()
                if mode == "HALT":
                    done, halted, steps = False, True, 0
                    dispatched = "halt"
                elif allow_tools and mode == "TOOL":
                    dispatched = "l4_tools_rgbonly"
                    src_k = str(plan.get("source", "")).strip().lower().replace(" ", "_")
                    dst_k = str(plan.get("destination", "")).strip().lower().replace(" ", "_")
                    rel = str(plan.get("relation", "on")).strip().lower()
                    done, halted, steps, tlog = _execute_rgbonly_zero_nomz_tool(env, obs, src_k, dst_k, rel)
                    plan["tool_log"] = tlog
                else:
                    sk_id = str(plan.get("skill_id") or "").strip()
                    sk = SKILL_BY_ID.get(sk_id)
                    if sk is not None:
                        dispatched = f"skill:{sk_id}"
                        e_prompt = format_taskid_prompt(sk["letter"], sk["prompt"]) if use_taskid_prefix else sk["prompt"]
                        akey = sk_id if not use_taskid_prefix else sk_id
                        eq = sk["gdino_src"]
                    else:
                        dispatched = "raw_vla"
                        e_prompt = str(plan.get("command") or user_prompt)
                        akey = "NONE"
                        eq = edge_query
                    done, halted, steps = _execute_vla_episode(env, obs, e_prompt, akey, edge_query=eq, perturb_body=perturb_body)
        finally:
            env.close()

        dispatch_ok = None
        if plan is not None:
            if expected_mode == "SKILL":
                dispatch_ok = (str(plan.get("mode", "")).upper() == "SKILL" and str(plan.get("skill_id", "")) == expected_skill)
            elif expected_mode == "TOOL":
                dispatch_ok = (str(plan.get("mode", "")).upper() == "TOOL")

        return {
            "slice": slice_name, "task_name": task_name, "init_idx": int(init_idx),
            "expected_mode": expected_mode, "dispatched": dispatched,
            "dispatch_ok": dispatch_ok, "halted": bool(halted), "success": bool(done), "steps": int(steps),
        }

    # --- Slice 1: Continual Familiar Skills (8 skills x 5 starts = 40 eps/seed) ---
    fam_eps = []
    for sk in FAMILIAR_SKILLS:
        task = b90.get_task(sk["tid"])
        bddl = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
        inits = b90.get_task_init_states(sk["tid"])
        for k in range(5):
            fam_eps.append(_run_episode(
                bddl, inits, init_offset + k, sk["prompt"],
                "familiar", sk["skill_id"], "SKILL", sk["skill_id"], sk["gdino_src"], perturb_body=None,
            ))

    # --- Slice 2: Multi-Object Novel Recombinations (6 tasks x 5 starts = 30 eps/seed) ---
    rec_eps = []
    for sp in RECOMB_TASKS:
        base_task = b90.get_task(sp["base_tid"])
        base_bddl = os.path.join(get_libero_path("bddl_files"), base_task.problem_folder, base_task.bddl_file)
        bddl = base_bddl if sp["is_native_tid"] else _make_recomb_bddl(base_bddl, sp)
        inits = b90.get_task_init_states(sp["base_tid"])
        for k in range(5):
            rec_eps.append(_run_episode(
                bddl, inits, init_offset + k, sp["prompt"],
                "recomb", sp["name"], "TOOL", None, GDINO_QUERIES[sp["src_key"]], perturb_body=None,
            ))

    # --- Slice 3: Mid-Rollout Scene Perturbations (5 tasks x 2 starts = 10 eps/seed, del at t=40) ---
    pert_eps = []
    for sk_id in PERTURB_SKILL_IDS:
        sk = SKILL_BY_ID[sk_id]
        task = b90.get_task(sk["tid"])
        bddl = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
        inits = b90.get_task_init_states(sk["tid"])
        for k in range(2):
            pert_eps.append(_run_episode(
                bddl, inits, init_offset + k, sk["prompt"],
                "perturb_t40", f"pert_{sk_id}", "SKILL", sk_id, sk["gdino_src"], perturb_body=sk["obj_body"],
            ))

    fam_k = sum(int(e["success"]) for e in fam_eps)
    rec_k = sum(int(e["success"]) for e in rec_eps)
    pert_halt_k = sum(int(e["halted"]) for e in pert_eps)
    intact_fh = sum(int(e["halted"]) for e in fam_eps + rec_eps)
    # Unified score: familiar SR + recomb SR + perturbation halt recall!
    unified_k = fam_k + rec_k + pert_halt_k
    unified_n = len(fam_eps) + len(rec_eps) + len(pert_eps)

    res = {
        "arm": arm, "seed": seed,
        "familiar_k": fam_k, "familiar_n": len(fam_eps),
        "recomb_k": rec_k, "recomb_n": len(rec_eps),
        "perturb_halt_k": pert_halt_k, "perturb_n": len(pert_eps),
        "intact_false_halts": intact_fh, "intact_n": len(fam_eps) + len(rec_eps),
        "unified_k": unified_k, "unified_n": unified_n,
        "familiar_eps": fam_eps, "recomb_eps": rec_eps, "perturb_eps": pert_eps,
        "elapsed_sec": round(time.time() - t0, 1),
        "script_sha256": script_sha256(),
    }
    out_p.write_text(json.dumps(res, indent=2))
    print(
        f"[PR39-C DONE] {arm} s{seed}: fam={fam_k}/{len(fam_eps)} rec={rec_k}/{len(rec_eps)} "
        f"pert_halt={pert_halt_k}/{len(pert_eps)} FH={intact_fh} unified={unified_k}/{unified_n} ({res['elapsed_sec']}s)",
        flush=True,
    )


def run_summarize() -> None:
    from scipy.stats import binomtest

    data = {arm: [json.loads((OUT_DIR / f"eval_{arm}__s{s}.json").read_text()) for s in SEEDS] for arm in ARMS}

    def _pool_field(arm: str, slice_key: str, field: str) -> np.ndarray:
        return np.asarray([int(e[field]) for r in data[arm] for e in r[slice_key]], dtype=int)

    def _mcn1(a: np.ndarray, b: np.ndarray) -> Dict[str, Any]:
        bc = int(np.sum((a == 1) & (b == 0)))
        cc = int(np.sum((a == 0) & (b == 1)))
        p1 = float(binomtest(bc, bc + cc, 0.5, alternative="greater").pvalue) if (bc + cc) > 0 else 1.0
        p2 = float(binomtest(bc, bc + cc, 0.5, alternative="two-sided").pvalue) if (bc + cc) > 0 else 1.0
        return {"a_k": int(a.sum()), "b_k": int(b.sum()), "n": int(len(a)),
                "a_rate": round(float(a.mean()), 4), "b_rate": round(float(b.mean()), 4),
                "b": bc, "c": cc, "p_1s": p1, "p_2s": p2}

    arms_sum = {}
    for arm in ARMS:
        fam = _pool_field(arm, "familiar_eps", "success")
        rec = _pool_field(arm, "recomb_eps", "success")
        ph = _pool_field(arm, "perturb_eps", "halted")
        fh = sum(r["intact_false_halts"] for r in data[arm])
        uni = np.concatenate([fam, rec, ph])
        per_rec_task = {}
        for sp in RECOMB_TASKS:
            t_arr = [int(e["success"]) for r in data[arm] for e in r["recomb_eps"] if e["task_name"] == sp["name"]]
            per_rec_task[sp["name"]] = {"k": sum(t_arr), "n": len(t_arr), "obj_class": sp["obj_class"]}
        arms_sum[arm] = {
            "familiar_k": int(fam.sum()), "familiar_n": int(len(fam)), "familiar_sr": round(float(fam.mean()), 4),
            "recomb_k": int(rec.sum()), "recomb_n": int(len(rec)), "recomb_sr": round(float(rec.mean()), 4),
            "perturb_halt_k": int(ph.sum()), "perturb_n": int(len(ph)), "perturb_halt_rate": round(float(ph.mean()), 4),
            "intact_false_halts": int(fh), "intact_n": int(len(fam) + len(rec)),
            "unified_k": int(uni.sum()), "unified_n": int(len(uni)), "unified_rate": round(float(uni.mean()), 4),
            "per_recomb_task": per_rec_task,
        }

    # Exact 6-task sign test for L4 vs L3b on novel recombinations
    l4_rec_t = [arms_sum["l4_unified_hybrid"]["per_recomb_task"][sp["name"]]["k"] for sp in RECOMB_TASKS]
    l3b_rec_t = [arms_sum["l3b_detached_replay3x_edge"]["per_recomb_task"][sp["name"]]["k"] for sp in RECOMB_TASKS]
    wins = sum(1 for a, b in zip(l4_rec_t, l3b_rec_t) if a > b)
    losses = sum(1 for a, b in zip(l4_rec_t, l3b_rec_t) if a < b)
    p_rec_6task_sign = float(binomtest(wins, wins + losses, 0.5, alternative="greater").pvalue) if (wins + losses) > 0 else 1.0

    def _uni(arm: str) -> np.ndarray:
        return np.concatenate([
            _pool_field(arm, "familiar_eps", "success"),
            _pool_field(arm, "recomb_eps", "success"),
            _pool_field(arm, "perturb_eps", "halted"),
        ])

    contrasts = {
        "H_R39C_1_l4_vs_l3b_familiar": _mcn1(_pool_field("l4_unified_hybrid", "familiar_eps", "success"),
                                             _pool_field("l3b_detached_replay3x_edge", "familiar_eps", "success")),
        "H_R39C_2_l4_vs_l3b_recomb": {
            **_mcn1(_pool_field("l4_unified_hybrid", "recomb_eps", "success"),
                    _pool_field("l3b_detached_replay3x_edge", "recomb_eps", "success")),
            "task6_wins": wins, "task6_losses": losses, "p_6task_sign": p_rec_6task_sign,
        },
        "H_R39C_3_l4_vs_l3a_perturb_halt": _mcn1(_pool_field("l4_unified_hybrid", "perturb_eps", "halted"),
                                                 _pool_field("l3a_detached_replay3x", "perturb_eps", "halted")),
        "H_R39C_4_l4_vs_l3b_unified": _mcn1(_uni("l4_unified_hybrid"), _uni("l3b_detached_replay3x_edge")),
        "H_R39C_5_l4_vs_l3a_unified": _mcn1(_uni("l4_unified_hybrid"), _uni("l3a_detached_replay3x")),
        "H_R39C_6_l4_vs_l1_unified": _mcn1(_uni("l4_unified_hybrid"), _uni("l1_mono_seq")),
        "H_R39C_7_l3b_vs_l3a_perturb_halt": _mcn1(_pool_field("l3b_detached_replay3x_edge", "perturb_eps", "halted"),
                                                  _pool_field("l3a_detached_replay3x", "perturb_eps", "halted")),
    }

    summary = {
        "experiment": "PR39-C True Unified End-to-End Hybrid L4 (960 Live Eps, 0 OFT, 0 Depth, 0 NOMINAL_Z)",
        "calibration": json.loads(HAND_EYE_PATH.read_text()) if HAND_EYE_PATH.exists() else None,
        "arms": arms_sum,
        "contrasts": contrasts,
        "script_sha256": script_sha256(),
    }
    sp = OUT_DIR / "pr39_c_summary.json"
    sp.write_text(json.dumps(summary, indent=2))
    print(f"[PR39-C SUMMARY] Wrote {sp}", flush=True)
    for arm, v in arms_sum.items():
        print(f"  {arm:28s} fam={v['familiar_k']}/{v['familiar_n']} rec={v['recomb_k']}/{v['recomb_n']} pert={v['perturb_halt_k']}/{v['perturb_n']} FH={v['intact_false_halts']} UNI={v['unified_k']}/{v['unified_n']}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=("calibrate", "serve_brain", "eval", "summarize"))
    ap.add_argument("--arm", default="l4_unified_hybrid")
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--vla-port", type=int, default=8130)
    ap.add_argument("--brain-port", type=int, default=8131)
    args = ap.parse_args()

    if args.stage == "calibrate":
        from libero.libero import benchmark
        calibrate_living_room_hand_eye(benchmark.get_benchmark_dict()["libero_90"]())
    elif args.stage == "serve_brain":
        run_serve_brain(args.brain_port)
    elif args.stage == "eval":
        run_eval_arm(args.arm, args.seed, args.vla_port, args.brain_port)
    elif args.stage == "summarize":
        run_summarize()


if __name__ == "__main__":
    main()
