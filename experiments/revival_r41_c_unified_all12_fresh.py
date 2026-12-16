"""PR41-C: Fresh-Start All-12-Skill Unified Hybrid L4 vs. L3b-Joint-3x & L3b-Replay-3x.

Directly resolves every remaining methodological question on the unified system:
  1. 100% FRESH UNSEEN TEST STARTS (`inits[25..29]` s11, `[30..34]` s22, `[35..39]` s33; sim_seed
     401/502/603) — zero overlap with PR38-B / PR39-C / PR40-C's `inits[10..24]`!
  2. ALL 12 CONTINUAL SKILLS across ALL 3 rooms (Kitchen4 `t24..27`, LivingRoom3 `t55,56,57,59`,
     LivingRoom6 `t69..72`; 12 x 5 x 3 = 180 familiar eps/arm) — no favorable subset omission!
  3. STRONGEST SHARED BASELINE: `l3b_joint3x_edge` using PR41-A's 9,000-step 3x-compute simultaneous
     Joint-12 checkpoint (`20.5M` r96 rsLoRA), alongside `l3b_replay3x_edge` (`Replay 3x`) and
     `l4_unified_hybrid` (zero-replay `12x r8` `L4-Skills` + monocular projective-height RGB tool).
  4. IDENTICAL SYSTEM-2 PARSER + SYMBOLIC 12-SKILL MANIFEST across all 3 arms:
     Detached `Qwen2.5-VL-7B` parses `(image, command)` into structured `(object, relation, destination)`,
     then checks exact membership in the 12-skill registry (fixing PR40-C's `l90_69` 0/15 and 62/90
     novel-recombination mis-dispatch with zero hardcoded novel-pair lists!).
  5. MONOCULAR PROJECTIVE-HEIGHT ZERO-DEPTH / ZERO-NOMINAL_Z RGB TOOL:
     Static-settled 3-plane physical RGB finger-toggle DLT (`P`) calibrated in `LIVING_ROOM_SCENE6`
     (task 71, `init_idx=0`) with explicit HELD-OUT validation error (8 held-out 3D points). Intersects
     bottom-contact edge `(u_mid, y2 - 0.10*h)` with physically probed `z = z_table` (zero tall-object
     parallax), infers object height `h_est = z_top - z_table` from `y1` along the vertical ray, and
     grasps at `z_table + clamp(0.32 * h_est, 0.010, 0.075)` (zero simulator depth, zero camera
     extrinsics, zero per-object `NOMINAL_Z` table!).
  6. SYMMETRIC EDGE MONITORING on BOTH `SKILL` and `TOOL` episodes (live occlusion-aware `Qwen2.5-VL-7B`
     presence check), with familiar SR, recombination SR (split by TOOL vs. SKILL dispatch), perturbation
     recall, and familiar vs. recombination false halts ALL reported separately alongside the unified total.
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
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "experiments"))

from revival_r38_b_12skill_continual import (  # noqa: E402
    LETTER_BY_TASK,
    ROOM_OF_TASK,
    SAME_ROOM_12_TASKS,
    _encode_png_b64,
    _post_json,
    format_taskid_prompt,
)
from revival_r38_c_nonpriv_hybrid_l4 import (  # noqa: E402
    _fit_dlt_projection,
    _ray_plane_intersect,
)
from revival_r39_c_unified_hybrid_l4 import (  # noqa: E402
    GDINO_QUERIES,
    RECOMB_TASKS,
    _quat2axisangle,
    _remove_obj,
)
from revival_r41_a_joint3x_fresh import FRESH_START_CONFIG  # noqa: E402

OUT_DIR = REPO / "results" / "revival" / "r41_c_unified_all12_fresh"
OUT_DIR.mkdir(parents=True, exist_ok=True)
BDDL_DIR = OUT_DIR / "recomb_bddls"
BDDL_DIR.mkdir(parents=True, exist_ok=True)
HAND_EYE_PATH = OUT_DIR / "living_room_3plane_hand_eye_cal.json"

SEEDS = (11, 22, 33)
ARMS = (
    "l3b_replay3x_edge",
    "l3b_joint3x_edge",
    "l4_unified_hybrid",
)

# Canonical 12-skill registry manifest: each registered adapter declares its own (object, relation, destination)
SKILL_MANIFEST_12 = [
    {"skill_id": "l90_55", "tid": 55, "letter": "E", "obj": "alphabet_soup",     "rel": "in",       "dst": "wooden_tray",   "edge_desc": "alphabet soup can",         "body": "alphabet_soup_1_main",     "prompt": "pick up the alphabet soup and put it in the tray"},
    {"skill_id": "l90_24", "tid": 24, "letter": "F", "obj": "black_bowl",        "rel": "in",       "dst": "bottom_drawer", "edge_desc": "black ceramic bowl",        "body": "akita_black_bowl_1_main",  "prompt": "put the black bowl in the bottom drawer of the cabinet"},
    {"skill_id": "l90_69", "tid": 69, "letter": "G", "obj": "chocolate_pudding", "rel": "left_of",  "dst": "plate",         "edge_desc": "brown chocolate pudding box","body": "chocolate_pudding_1_main", "prompt": "put the chocolate pudding to the left of the plate"},
    {"skill_id": "l90_56", "tid": 56, "letter": "H", "obj": "butter",            "rel": "in",       "dst": "wooden_tray",   "edge_desc": "yellow butter box",         "body": "butter_1_main",            "prompt": "pick up the butter and put it in the tray"},
    {"skill_id": "l90_25", "tid": 25, "letter": "I", "obj": "black_bowl",        "rel": "on",       "dst": "cabinet_top",   "edge_desc": "black ceramic bowl",        "body": "akita_black_bowl_1_main",  "prompt": "put the black bowl on top of the cabinet"},
    {"skill_id": "l90_70", "tid": 70, "letter": "J", "obj": "chocolate_pudding", "rel": "right_of", "dst": "plate",         "edge_desc": "brown chocolate pudding box","body": "chocolate_pudding_1_main", "prompt": "put the chocolate pudding to the right of the plate"},
    {"skill_id": "l90_57", "tid": 57, "letter": "K", "obj": "cream_cheese",      "rel": "in",       "dst": "wooden_tray",   "edge_desc": "cream cheese box",          "body": "cream_cheese_1_main",      "prompt": "pick up the cream cheese and put it in the tray"},
    {"skill_id": "l90_26", "tid": 26, "letter": "L", "obj": "wine_bottle",       "rel": "in",       "dst": "bottom_drawer", "edge_desc": "green wine bottle",         "body": "wine_bottle_1_main",       "prompt": "put the wine bottle in the bottom drawer of the cabinet"},
    {"skill_id": "l90_71", "tid": 71, "letter": "M", "obj": "red_mug",           "rel": "on",       "dst": "plate",         "edge_desc": "red coffee mug",            "body": "red_coffee_mug_1_main",    "prompt": "put the red mug on the plate"},
    {"skill_id": "l90_59", "tid": 59, "letter": "N", "obj": "tomato_sauce",      "rel": "in",       "dst": "wooden_tray",   "edge_desc": "tomato sauce can",          "body": "tomato_sauce_1_main",      "prompt": "pick up the tomato sauce and put it in the tray"},
    {"skill_id": "l90_27", "tid": 27, "letter": "O", "obj": "wine_bottle",       "rel": "on",       "dst": "wine_rack",     "edge_desc": "green wine bottle",         "body": "wine_bottle_1_main",       "prompt": "put the wine bottle on the wine rack"},
    {"skill_id": "l90_72", "tid": 72, "letter": "P", "obj": "white_mug",         "rel": "on",       "dst": "plate",         "edge_desc": "white porcelain mug",       "body": "porcelain_mug_1_main",     "prompt": "put the white mug on the plate"},
]
SKILL_BY_SIG = {(s["obj"], s["rel"], s["dst"]): s for s in SKILL_MANIFEST_12}
SKILL_BY_ID = {s["skill_id"]: s for s in SKILL_MANIFEST_12}

# 6 mid-rollout t=40 target deletions spanning ALL 3 rooms (2 Kitchen4, 2 LR3, 2 LR6) x 2 starts x 3 seeds = 36 eps/arm
PERTURB_SKILL_IDS_6 = ["l90_24", "l90_27", "l90_56", "l90_57", "l90_71", "l90_72"]

OBJ_EDGE_DESC = {
    "ketchup": "red ketchup bottle",
    "chocolate_pudding": "brown chocolate pudding box",
    "red_mug": "red coffee mug",
    "white_mug": "white porcelain mug",
    "alphabet_soup": "alphabet soup can",
    "butter": "yellow butter box",
    "cream_cheese": "cream cheese box",
    "tomato_sauce": "tomato sauce can",
    "black_bowl": "black ceramic bowl",
    "wine_bottle": "green wine bottle",
}


def script_sha256() -> str:
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def _make_recomb_bddl(base_bddl_path: str, spec: Dict[str, Any]) -> str:
    if spec.get("goal_str") is None:
        return base_bddl_path
    out_p = BDDL_DIR / f"{spec['name']}.bddl"
    if not out_p.exists():
        txt = Path(base_bddl_path).read_text()
        txt = re.sub(r"\(:language[^\n]*\)", f"(:language {spec['prompt']})", txt, count=1)
        txt = re.sub(r"\(:goal[\s\S]*?\)\s*\)\s*$", f"(:goal\n    {spec['goal_str']}\n  )\n\n)\n", txt)
        out_p.write_text(txt)
    return str(out_p)


def _infer_z_from_xy_v(P: np.ndarray, x: float, y: float, v_target: float) -> float:
    num = v_target * (P[2, 0] * x + P[2, 1] * y + P[2, 3]) - (P[1, 0] * x + P[1, 1] * y + P[1, 3])
    den = P[1, 2] - v_target * P[2, 2]
    return float(num / den) if abs(den) > 1e-9 else 0.0


# ===========================================================================
# 1. STATIC-SETTLED 3-PLANE RGB FINGER-TOGGLE DLT CALIBRATION WITH HELD-OUT VAL
# ===========================================================================
def calibrate_3plane_hand_eye(b90) -> Dict[str, Any]:
    if HAND_EYE_PATH.exists():
        return json.loads(HAND_EYE_PATH.read_text())

    from libero.libero import get_libero_path
    from libero.libero.envs import OffScreenRenderEnv

    task = b90.get_task(71)  # LIVING_ROOM_SCENE6 (init_idx=0, disjoint from test starts 25..39)
    bddl = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
    init0 = b90.get_task_init_states(71)[0]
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

    # Step A: Physical tabletop height probe
    obs = _reset()
    obs = _move(obs, [0.18, -0.24, 0.72], grip=1.0, max_s=60)
    z_hist = []
    for _ in range(95):
        obs, _, _, _ = env.step([0.0, 0.0, -0.35, 0.0, 0.0, 0.0, 1.0])
        z_hist.append(float(obs["robot0_eef_pos"][2]))
        if len(z_hist) >= 6 and max(z_hist[-6:]) - min(z_hist[-6:]) < 0.0008:
            break
    z_table = float(z_hist[-1])

    # Step B: 3-plane train grid (27 poses) + 8 interior HELD-OUT validation poses (never used to fit P!)
    z0, z1, z2 = z_table + 0.04, z_table + 0.14, z_table + 0.25
    train_grid = [
        [-0.26, -0.24, z0], [-0.26, 0.24, z0], [0.02, -0.24, z0], [0.02, 0.24, z0],
        [0.18, -0.24, z0], [0.18, 0.00, z0], [0.18, 0.24, z0], [-0.12, -0.24, z0], [-0.12, 0.24, z0],
    ] + [[x, y, z] for z in (z1, z2) for x in (-0.22, -0.05, 0.12) for y in (-0.20, 0.00, 0.20)]

    val_grid = [
        [-0.18, -0.22, z_table + 0.06], [0.10, -0.22, z_table + 0.06],
        [0.10, 0.22, z_table + 0.06], [-0.18, 0.22, z_table + 0.06],
        [-0.14, -0.10, z_table + 0.18], [-0.14, 0.10, z_table + 0.18],
        [0.04, -0.10, z_table + 0.18], [0.04, 0.10, z_table + 0.18],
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
            for _ in range(16):
                o, _, _, _ = env.step([0.0] * 6 + [-1.0])
                cur_im = np.ascontiguousarray(o["agentview_image"][::-1]).astype(np.float32)
                if float(np.abs(cur_im - prev_im).max()) < 1.5:
                    break
                prev_im = cur_im
            eef = np.asarray(o["robot0_eef_pos"], dtype=np.float64).copy()
            im_open = cur_im
            for _ in range(14):
                o, _, _, _ = env.step([0.0] * 6 + [1.0])
            im_closed = np.ascontiguousarray(o["agentview_image"][::-1]).astype(np.float32)
            eef_closed = np.asarray(o["robot0_eef_pos"], dtype=np.float64).copy()
            for _ in range(6):
                o, _, _, _ = env.step([0.0] * 6 + [-1.0])
            o = _move(o, [tgt[0], tgt[1], max(tgt[2], z_table + 0.20)], grip=-1.0, max_s=35)

            diff = np.abs(im_open - im_closed).mean(axis=-1)
            dmax = float(diff.max())
            if dmax < 12.0 or float(np.linalg.norm(eef - np.asarray(tgt))) > 0.020 or float(np.linalg.norm(eef - eef_closed)) > 0.005:
                continue
            mask = diff >= max(10.0, 0.40 * dmax)
            ys, xs = np.where(mask)
            w = diff[mask]
            out_xyz.append(0.5 * (eef + eef_closed))
            out_uv.append([float(np.sum(xs * w) / np.sum(w)), float(np.sum(ys * w) / np.sum(w))])
        return np.asarray(out_xyz, dtype=np.float64), np.asarray(out_uv, dtype=np.float64)

    tr_xyz, tr_uv = _collect(train_grid)
    va_xyz, va_uv = _collect(val_grid)
    env.close()

    rng = np.random.default_rng(41)
    best_inl, best_sc = np.ones(len(tr_xyz), dtype=bool), -1
    for _ in range(1500):
        sub = rng.choice(len(tr_xyz), size=8, replace=False)
        try:
            P_try = _fit_dlt_projection(tr_xyz[sub], tr_uv[sub])
        except Exception:
            continue
        proj = (P_try @ np.hstack([tr_xyz, np.ones((len(tr_xyz), 1))]).T).T
        perr = np.linalg.norm(proj[:, :2] / proj[:, 2:3] - tr_uv, axis=1)
        inl = perr < 4.5
        if int(inl.sum()) > best_sc:
            best_sc, best_inl = int(inl.sum()), inl
    P = _fit_dlt_projection(tr_xyz[best_inl], tr_uv[best_inl])

    tr_proj = (P @ np.hstack([tr_xyz[best_inl], np.ones((int(best_inl.sum()), 1))]).T).T
    tr_px = float(np.mean(np.linalg.norm(tr_proj[:, :2] / tr_proj[:, 2:3] - tr_uv[best_inl], axis=1)))
    tr_xy = [math.hypot(*(_ray_plane_intersect(P, u, v, xyz[2])[0] - xyz[0], _ray_plane_intersect(P, u, v, xyz[2])[1] - xyz[1])) * 100.0 for xyz, (u, v) in zip(tr_xyz[best_inl], tr_uv[best_inl])]

    va_proj = (P @ np.hstack([va_xyz, np.ones((len(va_xyz), 1))]).T).T
    va_px_list = np.linalg.norm(va_proj[:, :2] / va_proj[:, 2:3] - va_uv, axis=1)
    va_xy = [math.hypot(*(_ray_plane_intersect(P, u, v, xyz[2])[0] - xyz[0], _ray_plane_intersect(P, u, v, xyz[2])[1] - xyz[1])) * 100.0 for xyz, (u, v) in zip(va_xyz, va_uv)]

    cal = {
        "calibration_room": "LIVING_ROOM_SCENE6", "calibration_tid": 71, "calibration_init_idx": 0,
        "z_table": round(z_table, 4),
        "n_train_raw": int(len(tr_xyz)), "n_train_inliers": int(best_inl.sum()),
        "train_inlier_px": round(tr_px, 3), "train_inlier_xy_cm": round(float(np.mean(tr_xy)), 3),
        "n_heldout": int(len(va_xyz)),
        "heldout_px_mean": round(float(np.mean(va_px_list)), 3),
        "heldout_px_median": round(float(np.median(va_px_list)), 3),
        "heldout_xy_mean_cm": round(float(np.mean(va_xy)), 3),
        "heldout_xy_median_cm": round(float(np.median(va_xy)), 3),
        "heldout_xy_all_cm": [round(float(x), 3) for x in va_xy],
        "P": P.tolist(),
        "method": "static_settled_3plane_rgb_finger_toggle_ransac_dlt_with_heldout_val",
        "script_sha256": script_sha256(),
    }
    tmp = HAND_EYE_PATH.with_suffix(f".tmp.{os.getpid()}.json")
    tmp.write_text(json.dumps(cal, indent=2))
    os.replace(tmp, HAND_EYE_PATH)
    print(f"[PR41-C CAL] Saved {HAND_EYE_PATH}: inl={cal['n_train_inliers']}/{cal['n_train_raw']} tr_xy={cal['train_inlier_xy_cm']}cm | HELDOUT (n={cal['n_heldout']}): med={cal['heldout_xy_median_cm']}cm mean={cal['heldout_xy_mean_cm']}cm", flush=True)
    return cal


# ===========================================================================
# 2. DETACHED VLM SYSTEM-2 ROLE PARSER + VLM EDGE MONITOR + GROUNDING-DINO
# ===========================================================================
def _normalize_role(val: str, kind: str) -> str:
    s = str(val or "").strip().lower().replace("-", "_").replace(" ", "_")
    s = re.sub(r"^(?:the_|a_|an_)", "", s)
    if kind == "obj":
        if "soup" in s: return "alphabet_soup"
        if "butter" in s: return "butter"
        if "cream" in s or "cheese" in s: return "cream_cheese"
        if "tomato" in s: return "tomato_sauce"
        if "ketchup" in s: return "ketchup"
        if "pudding" in s: return "chocolate_pudding"
        if "red" in s and "mug" in s: return "red_mug"
        if ("white" in s or "porcelain" in s) and "mug" in s: return "white_mug"
        if "bowl" in s: return "black_bowl"
        if "wine" in s or "bottle" in s: return "wine_bottle"
        return s
    if kind == "rel":
        if "left" in s: return "left_of"
        if "right" in s: return "right_of"
        if "on" in s or "top" in s: return "on"
        if "in" in s or "into" in s or "inside" in s: return "in"
        return s
    if kind == "dst":
        if "tray" in s: return "wooden_tray"
        if "plate" in s or "dish" in s: return "plate"
        if "drawer" in s: return "bottom_drawer"
        if "rack" in s: return "wine_rack"
        if "cabinet" in s: return "cabinet_top"
        return s
    return s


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

    def _parse_roles(im_pil: Image.Image, user_cmd: str) -> Dict[str, Any]:
        prompt = (
            "You are a detached System-2 semantic role parser for a tabletop robot. "
            "Read the user command and inspect the scene image.\n"
            "Extract the exact manipulated source object, spatial relation, and destination into JSON:\n"
            '  {"object": "<obj>", "relation": "<rel>", "destination": "<dst>"}\n'
            "Allowed canonical values:\n"
            '  object: ["alphabet_soup", "butter", "cream_cheese", "tomato_sauce", "ketchup", '
            '"chocolate_pudding", "red_mug", "white_mug", "black_bowl", "wine_bottle"]\n'
            '  relation: ["in", "on", "left_of", "right_of"]\n'
            '  destination: ["wooden_tray", "plate", "bottom_drawer", "cabinet_top", "wine_rack"]\n'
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
        obj = _normalize_role(parsed.get("object", ""), "obj")
        rel = _normalize_role(parsed.get("relation", ""), "rel")
        dst = _normalize_role(parsed.get("destination", ""), "dst")
        return {"object": obj, "relation": rel, "destination": dst, "raw": raw}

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
        return {"found": True, "score": round(float(res["scores"][bi].item()), 4), "box": [round(float(x), 2) for x in res["boxes"][bi].cpu().tolist()]}

    def _vlm_edge_present(im_pil: Image.Image, obj_desc: str) -> Dict[str, Any]:
        qtxt = f"Look carefully at the tabletop in this image. Is there a {obj_desc} currently visible on the table? Answer with ONLY Yes or No."
        msgs = [{"role": "user", "content": [{"type": "image", "image": im_pil}, {"type": "text", "text": qtxt}]}]
        txt = q_proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inp = q_proc(text=[txt], images=[im_pil], return_tensors="pt").to("cuda")
        with torch.no_grad():
            probs = torch.softmax(q_model(**inp).logits[0, -1].float(), dim=-1)
            p_yes = float(sum(probs[i].item() for i in set(yes_ids)))
            p_no = float(sum(probs[i].item() for i in set(no_ids)))
        p_yes_n = p_yes / (p_yes + p_no + 1e-9)
        return {"present": bool(p_yes_n >= 0.35), "p_yes": round(p_yes_n, 4)}

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, fmt, *a): return
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])).decode("utf-8"))
            cmd = body.get("cmd", "parse")
            im = Image.open(io.BytesIO(base64.b64decode(body["png_b64"]))).convert("RGB")
            if cmd == "detect_2d":
                resp = _detect_gdino(im, str(body["query"]))
            elif cmd == "edge_present":
                resp = _vlm_edge_present(im, str(body.get("obj_desc", "object")))
            else:
                resp = _parse_roles(im, str(body.get("user_prompt", "")))
            data = json.dumps(resp).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    print(f"[PR41-C BRAIN] Listening on 127.0.0.1:{port}", flush=True)
    http.server.ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()


# ===========================================================================
# 3. FRESH-START ALL-12-SKILL UNIFIED EVALUATION CLIENT
# ===========================================================================
def run_eval_arm(arm: str, seed: int, vla_port: int, brain_port: int) -> None:
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv
    from openpi_client import image_tools
    from openpi_client import websocket_client_policy as wcp

    assert arm in ARMS
    out_p = OUT_DIR / f"eval_{arm}__s{seed}.json"
    if out_p.exists():
        print(f"[PR41-C EVAL] Skip existing {out_p}", flush=True)
        return

    t0 = time.time()
    cfg = FRESH_START_CONFIG[seed]
    init_offset, sim_seed = int(cfg["init_offset"]), int(cfg["sim_seed"])

    b90 = benchmark.get_benchmark_dict()["libero_90"]()
    cal = calibrate_3plane_hand_eye(b90)
    P = np.asarray(cal["P"], dtype=np.float64)
    z_table = float(cal["z_table"])

    client = wcp.WebsocketClientPolicy(host="127.0.0.1", port=vla_port)
    brain_url = f"http://127.0.0.1:{brain_port}/brain"
    allow_tools = (arm == "l4_unified_hybrid")
    use_taskid_prefix = (arm != "l4_unified_hybrid")

    def _gdino_detect(obs, query: str) -> Dict[str, Any]:
        return _post_json(brain_url, {"cmd": "detect_2d", "query": query, "png_b64": _encode_png_b64(np.ascontiguousarray(obs["agentview_image"][::-1]))})

    def _vlm_edge_check(obs, obj_desc: str) -> Dict[str, Any]:
        return _post_json(brain_url, {"cmd": "edge_present", "obj_desc": obj_desc, "png_b64": _encode_png_b64(np.ascontiguousarray(obs["agentview_image"][::-1]))})

    def _execute_vla_episode(
        env, obs, exec_prompt: str, adapter_key: str,
        edge_desc: str, perturb_body: Optional[str] = None, max_steps: int = 400,
    ) -> Tuple[bool, bool, int]:
        done = False
        halted = False
        steps = 0
        plan = []
        miss_streak = 0
        for step in range(max_steps):
            steps = step + 1
            if perturb_body is not None and step == 40:
                _remove_obj(env, perturb_body)
                obs, _, _, _ = env.step([0.0] * 6 + [-1.0])

            # Identical occlusion-aware live VLM L4-Edge monitor across ALL 3 arms!
            if edge_desc and step >= 55 and (step - 55) % 35 == 0:
                gqp = np.asarray(obs["robot0_gripper_qpos"], dtype=np.float64)
                grip_w = float(gqp[0] - gqp[1]) if len(gqp) >= 2 else 0.08
                eef_z = float(obs["robot0_eef_pos"][2])
                held_now = (0.010 < grip_w < 0.068 and eef_z > z_table + 0.055)
                if not held_now:
                    ec = _vlm_edge_check(obs, edge_desc)
                    miss_streak = (miss_streak + 1) if not ec.get("present", True) else 0
                    if miss_streak >= 2:
                        halted = True
                        break

            if not plan:
                img = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])
                wimg = np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1])
                img = image_tools.convert_to_uint8(image_tools.resize_with_pad(img, 224, 224))
                wimg = image_tools.convert_to_uint8(image_tools.resize_with_pad(wimg, 224, 224))
                st = np.concatenate((obs["robot0_eef_pos"], _quat2axisangle(obs["robot0_eef_quat"]), obs["robot0_gripper_qpos"]))
                resp = client.infer({
                    "observation/image": img, "observation/wrist_image": wimg, "observation/state": st,
                    "prompt": exec_prompt, "meta/episode_start": (step == 0), "meta/adapter_key": adapter_key,
                })
                plan = list(np.asarray(resp["actions"], dtype=np.float64)[:5])
            obs, _, done, _ = env.step(plan.pop(0).tolist())
            if done:
                break
        return bool(done), bool(halted), int(steps)

    def _execute_monocular_projective_tool(
        env, obs, src_key: str, dst_key: str, relation: str, edge_desc: str,
    ) -> Tuple[bool, bool, int, Dict[str, Any]]:
        """Monocular projective-height RGB-only L4-Tools + symmetric VLM edge check (zero depth/extrinsics/NOMINAL_Z)."""
        # Symmetric VLM edge presence check before executing tool (2-check confirmation matching SKILL loop!)
        if edge_desc:
            ec1 = _vlm_edge_check(obs, edge_desc)
            if not ec1.get("present", True):
                obs, _, _, _ = env.step([0.0] * 6 + [-1.0])
                ec2 = _vlm_edge_check(obs, edge_desc)
                if not ec2.get("present", True):
                    return False, True, 1, {"edge_pre_halt": True}

        src_q = GDINO_QUERIES.get(src_key, f"{src_key.replace('_', ' ')}.")
        dst_q = GDINO_QUERIES.get(dst_key, f"{dst_key.replace('_', ' ')}.")
        s_det = _gdino_detect(obs, src_q)
        d_det = _gdino_detect(obs, dst_q)
        log: Dict[str, Any] = {"src_score": s_det.get("score", 0.0), "dst_score": d_det.get("score", 0.0)}
        if not (s_det.get("found") and d_det.get("found")):
            return False, True, 0, log

        sx1, sy1, sx2, sy2 = s_det["box"]
        dx1, dy1, dx2, dy2 = d_det["box"]
        # 1) Bottom-contact footprint on physically probed tabletop z = z_table (eliminates tall-object parallax)
        su, sv_base = 0.5 * (sx1 + sx2), sy2 - 0.10 * (sy2 - sy1)
        sx, sy = _ray_plane_intersect(P, su, sv_base, z_table)
        # 2) Pure projective monocular height estimation along vertical line (sx, sy, z) -> sy1
        z_top = _infer_z_from_xy_v(P, sx, sy, sy1)
        h_est = max(0.02, min(0.20, z_top - z_table))
        grasp_z = z_table + max(0.010, min(0.075, 0.32 * h_est))

        du, dv_base = 0.5 * (dx1 + dx2), dy2 - 0.25 * (dy2 - dy1)
        dx, dy = _ray_plane_intersect(P, du, dv_base, z_table)
        x_u1, y_u1 = _ray_plane_intersect(P, du + 40.0, dv_base, z_table)
        rv = np.array([x_u1 - dx, y_u1 - dy], dtype=np.float64)
        rv /= (np.linalg.norm(rv) + 1e-8)
        if relation == "left_of":
            dx, dy = float(dx - 0.14 * rv[0]), float(dy - 0.14 * rv[1])
        elif relation == "right_of":
            dx, dy = float(dx + 0.14 * rv[0]), float(dy + 0.14 * rv[1])

        log.update({"src_xy": [round(sx, 4), round(sy, 4)], "h_est_cm": round(h_est * 100.0, 2), "grasp_z": round(grasp_z, 4), "dst_xy": [round(dx, 4), round(dy, 4)]})
        if not (-0.45 <= sx <= 0.35 and -0.40 <= sy <= 0.40 and -0.45 <= dx <= 0.35 and -0.40 <= dy <= 0.40):
            return False, True, 0, log

        hover_z = z_table + 0.24
        place_z = z_table + (0.060 if relation in ("in", "on") else 0.040)

        def _mv(o, tgt, grp, ms=65):
            df = False
            sc = 0
            for _ in range(ms):
                eef = np.asarray(o["robot0_eef_pos"], dtype=np.float64)
                err = np.asarray(tgt, dtype=np.float64) - eef
                if float(np.linalg.norm(err)) < 0.008:
                    break
                act = np.zeros(7, dtype=np.float64)
                act[:3] = np.clip(err * 6.5, -1.0, 1.0)
                act[6] = grp
                o, _, df, _ = env.step(act)
                sc += 1
            return o, df, sc

        tot_s = 0
        done = False
        for tgt, grp, ms in [
            ([sx, sy, hover_z], -1.0, 65), ([sx, sy, grasp_z], -1.0, 65), ([sx, sy, grasp_z], 1.0, 22),
            ([sx, sy, hover_z], 1.0, 65), ([dx, dy, hover_z], 1.0, 70), ([dx, dy, place_z], 1.0, 65),
            ([dx, dy, place_z], -1.0, 18), ([dx, dy, hover_z], -1.0, 45),
        ]:
            obs, dstep, stc = _mv(obs, tgt, grp, ms)
            tot_s += stc
            if dstep:
                done = True
                break
        if not done:
            for _ in range(15):
                obs, _, dstep, _ = env.step([0.0] * 6 + [-1.0])
                tot_s += 1
                if dstep:
                    done = True
                    break
        return bool(done), False, int(tot_s), log

    def _run_ep(
        bddl_path: str, inits, init_idx: int, user_prompt: str,
        slice_name: str, task_name: str, expected_mode: str,
        expected_skill: Optional[str], default_edge_desc: str, perturb_body: Optional[str] = None,
    ) -> Dict[str, Any]:
        env = OffScreenRenderEnv(bddl_file_name=bddl_path, camera_heights=512, camera_widths=512)
        try:
            env.seed(sim_seed + init_idx)
            env.reset()
            obs = env.set_init_state(inits[init_idx % len(inits)])
            for _ in range(10):
                obs, _, _, _ = env.step([0.0] * 6 + [-1.0])

            # Identical detached VLM role parse + exact symbolic 12-skill manifest lookup across ALL 3 arms!
            up_rgb = np.ascontiguousarray(obs["agentview_image"][::-1])
            parsed = _post_json(brain_url, {"cmd": "parse", "user_prompt": user_prompt, "png_b64": _encode_png_b64(up_rgb)})
            sig = (parsed.get("object", ""), parsed.get("relation", ""), parsed.get("destination", ""))
            sk = SKILL_BY_SIG.get(sig)
            tool_log = None

            if sk is not None:
                dispatched = f"skill:{sk['skill_id']}"
                e_prompt = format_taskid_prompt(sk["letter"], sk["prompt"]) if use_taskid_prefix else sk["prompt"]
                akey = sk["skill_id"] if arm == "l4_unified_hybrid" else "shared"
                done, halted, steps = _execute_vla_episode(env, obs, e_prompt, akey, sk["edge_desc"], perturb_body=perturb_body)
            elif allow_tools and sig[0] and sig[2]:
                dispatched = "l4_tools_monocular"
                ed = OBJ_EDGE_DESC.get(sig[0], default_edge_desc)
                done, halted, steps, tool_log = _execute_monocular_projective_tool(env, obs, sig[0], sig[2], sig[1] or "on", ed)
            else:
                dispatched = "raw_vla"
                ed = OBJ_EDGE_DESC.get(sig[0], default_edge_desc)
                done, halted, steps = _execute_vla_episode(env, obs, user_prompt, "shared", ed, perturb_body=perturb_body)

            dispatch_ok = (dispatched == f"skill:{expected_skill}") if expected_mode == "SKILL" else (dispatched == "l4_tools_monocular" if allow_tools else dispatched == "raw_vla")
            return {
                "slice": slice_name, "task_name": task_name, "init_idx": int(init_idx),
                "expected_mode": expected_mode, "parsed": list(sig), "dispatched": dispatched,
                "dispatch_ok": bool(dispatch_ok), "halted": bool(halted), "success": bool(done),
                "steps": int(steps), "tool_log": tool_log,
            }
        finally:
            env.close()

    # Slice 1: ALL 12 continual familiar skills x 5 fresh starts = 60 eps/seed
    fam_eps = []
    for sk in SKILL_MANIFEST_12:
        t = b90.get_task(sk["tid"])
        bddl = os.path.join(get_libero_path("bddl_files"), t.problem_folder, t.bddl_file)
        inits = b90.get_task_init_states(sk["tid"])
        for k in range(5):
            fam_eps.append(_run_ep(bddl, inits, init_offset + k, sk["prompt"], "familiar", sk["skill_id"], "SKILL", sk["skill_id"], sk["edge_desc"]))
        sr = sum(int(e["success"]) for e in fam_eps[-5:])
        fh = sum(int(e["halted"]) for e in fam_eps[-5:])
        dk = sum(int(e["dispatch_ok"]) for e in fam_eps[-5:])
        print(f"  [PR41-C FAM] {arm} s{seed} {sk['skill_id']} SR={sr}/5 FH={fh}/5 disp_ok={dk}/5", flush=True)

    # Slice 2: 6 multi-object novel recombinations x 5 fresh starts = 30 eps/seed
    rec_eps = []
    for spec in RECOMB_TASKS:
        t = b90.get_task(spec["base_tid"])
        base_bddl = os.path.join(get_libero_path("bddl_files"), t.problem_folder, t.bddl_file)
        rbddl = _make_recomb_bddl(base_bddl, spec)
        inits = b90.get_task_init_states(spec["base_tid"])
        ed = OBJ_EDGE_DESC.get(spec["src_key"], spec["src_key"].replace("_", " "))
        for k in range(5):
            rec_eps.append(_run_ep(rbddl, inits, init_offset + k, spec["prompt"], "recomb", spec["name"], "TOOL", None, ed))
        sr = sum(int(e["success"]) for e in rec_eps[-5:])
        fh = sum(int(e["halted"]) for e in rec_eps[-5:])
        tk = sum(int(e["dispatched"] == "l4_tools_monocular") for e in rec_eps[-5:])
        print(f"  [PR41-C REC] {arm} s{seed} {spec['name']} SR={sr}/5 FH={fh}/5 tool={tk}/5", flush=True)

    # Slice 3: 6 mid-rollout t=40 perturbations across all 3 rooms x 2 fresh starts = 12 eps/seed
    pert_eps = []
    for sid in PERTURB_SKILL_IDS_6:
        sk = SKILL_BY_ID[sid]
        t = b90.get_task(sk["tid"])
        bddl = os.path.join(get_libero_path("bddl_files"), t.problem_folder, t.bddl_file)
        inits = b90.get_task_init_states(sk["tid"])
        for k in range(2):
            pert_eps.append(_run_ep(bddl, inits, init_offset + k, sk["prompt"], "perturb", f"pert_{sid}", "SKILL", sid, sk["edge_desc"], perturb_body=sk["body"]))
        hk = sum(int(e["halted"]) for e in pert_eps[-2:])
        print(f"  [PR41-C PERT] {arm} s{seed} {sid} halted={hk}/2", flush=True)

    fam_k = sum(int(e["success"]) for e in fam_eps)
    rec_k = sum(int(e["success"]) for e in rec_eps)
    pert_k = sum(int(e["halted"]) for e in pert_eps)
    fam_fh = sum(int(e["halted"]) for e in fam_eps)
    rec_fh = sum(int(e["halted"]) for e in rec_eps)
    tool_eps = [e for e in rec_eps if e["dispatched"] == "l4_tools_monocular"]
    res = {
        "arm": arm, "seed": seed, "init_offset": init_offset, "sim_seed": sim_seed,
        "familiar_k": fam_k, "familiar_n": len(fam_eps), "familiar_fh": fam_fh,
        "recomb_k": rec_k, "recomb_n": len(rec_eps), "recomb_fh": rec_fh,
        "recomb_tool_k": sum(int(e["success"]) for e in tool_eps), "recomb_tool_n": len(tool_eps),
        "recomb_tool_fh": sum(int(e["halted"]) for e in tool_eps),
        "perturb_halt_k": pert_k, "perturb_n": len(pert_eps),
        "intact_false_halts": fam_fh + rec_fh, "intact_n": len(fam_eps) + len(rec_eps),
        "unified_k": fam_k + rec_k + pert_k, "unified_n": len(fam_eps) + len(rec_eps) + len(pert_eps),
        "familiar_eps": fam_eps, "recomb_eps": rec_eps, "perturb_eps": pert_eps,
        "elapsed_sec": round(time.time() - t0, 1), "script_sha256": script_sha256(),
    }
    tmp = out_p.with_suffix(f".tmp.{os.getpid()}.json")
    tmp.write_text(json.dumps(res, indent=2))
    os.replace(tmp, out_p)
    print(f"[PR41-C DONE] {arm} s{seed}: fam={fam_k}/60(fh={fam_fh}) rec={rec_k}/30(tool={res['recomb_tool_k']}/{res['recomb_tool_n']},fh={rec_fh}) pert={pert_k}/12 unified={res['unified_k']}/102", flush=True)


def _exact_mcnemar(a: List[int], b: List[int], one_sided_b_gt_a: bool = True) -> Dict[str, Any]:
    n10 = sum(1 for x, y in zip(a, b) if x == 1 and y == 0)
    n01 = sum(1 for x, y in zip(a, b) if x == 0 and y == 1)
    n = n10 + n01
    if n == 0:
        p_1s, p_2s = 1.0, 1.0
    else:
        p_1s = sum(math.comb(n, k) for k in range(n01, n + 1)) / (2 ** n)
        lo = min(n10, n01)
        p_2s = min(1.0, 2.0 * sum(math.comb(n, k) for k in range(0, lo + 1)) / (2 ** n))
    return {"n": len(a), "a_k": sum(a), "b_k": sum(b), "n10": n10, "n01": n01, "p_raw": p_1s if one_sided_b_gt_a else p_2s, "p_2s": p_2s}


def run_summarize() -> None:
    by_arm = {}
    for arm in ARMS:
        fam_v, rec_v, pert_v, uni_v = [], [], [], []
        fam_fh, rec_fh, tool_k, tool_n, tool_fh = 0, 0, 0, 0, 0
        per_seed, rec_by_task = {}, {}
        for seed in SEEDS:
            d = json.loads((OUT_DIR / f"eval_{arm}__s{seed}.json").read_text())
            per_seed[str(seed)] = {
                "familiar_k": d["familiar_k"], "recomb_k": d["recomb_k"],
                "recomb_tool_k": d["recomb_tool_k"], "recomb_tool_n": d["recomb_tool_n"],
                "perturb_halt_k": d["perturb_halt_k"], "familiar_fh": d["familiar_fh"],
                "recomb_fh": d["recomb_fh"], "unified_k": d["unified_k"],
            }
            fam_fh += int(d["familiar_fh"]); rec_fh += int(d["recomb_fh"])
            tool_k += int(d["recomb_tool_k"]); tool_n += int(d["recomb_tool_n"]); tool_fh += int(d["recomb_tool_fh"])
            for e in d["familiar_eps"]:
                v = int(e["success"]); fam_v.append(v); uni_v.append(v)
            for e in d["recomb_eps"]:
                v = int(e["success"]); rec_v.append(v); uni_v.append(v)
                rec_by_task.setdefault(e["task_name"], [0, 0])
                rec_by_task[e["task_name"]][0] += v
                rec_by_task[e["task_name"]][1] += 1
            for e in d["perturb_eps"]:
                v = int(e["halted"]); pert_v.append(v); uni_v.append(v)
        by_arm[arm] = {
            "familiar_k": sum(fam_v), "familiar_n": len(fam_v), "familiar_fh": fam_fh,
            "recomb_k": sum(rec_v), "recomb_n": len(rec_v), "recomb_fh": rec_fh,
            "recomb_tool_k": tool_k, "recomb_tool_n": tool_n, "recomb_tool_fh": tool_fh,
            "perturb_halt_k": sum(pert_v), "perturb_n": len(pert_v),
            "intact_false_halts": fam_fh + rec_fh, "intact_n": len(fam_v) + len(rec_v),
            "unified_k": sum(uni_v), "unified_n": len(uni_v),
            "recomb_by_task": {k: f"{v[0]}/{v[1]}" for k, v in rec_by_task.items()},
            "per_seed": per_seed,
            "fam_v": fam_v, "rec_v": rec_v, "pert_v": pert_v, "uni_v": uni_v,
        }

    # 6-task exact sign test on recombination (L4 vs L3b-Joint-3x)
    rec_wins = rec_losses = 0
    for spec in RECOMB_TASKS:
        tn = spec["name"]
        k_l4 = int(by_arm["l4_unified_hybrid"]["recomb_by_task"][tn].split("/")[0])
        k_j3 = int(by_arm["l3b_joint3x_edge"]["recomb_by_task"][tn].split("/")[0])
        if k_l4 > k_j3: rec_wins += 1
        elif k_l4 < k_j3: rec_losses += 1
    nt = rec_wins + rec_losses
    rec_sign_p = sum(math.comb(nt, k) for k in range(rec_wins, nt + 1)) / (2 ** nt) if nt > 0 else 1.0

    contrasts = {
        "H_R41C_1_l4_vs_l3b_joint3x_recomb": {**_exact_mcnemar(by_arm["l3b_joint3x_edge"]["rec_v"], by_arm["l4_unified_hybrid"]["rec_v"], True), "task6_wins": rec_wins, "task6_losses": rec_losses, "task6_sign_p_1s": rec_sign_p},
        "H_R41C_2_l4_vs_l3b_replay3x_recomb": _exact_mcnemar(by_arm["l3b_replay3x_edge"]["rec_v"], by_arm["l4_unified_hybrid"]["rec_v"], True),
        "H_R41C_3_l4_vs_l3b_replay3x_familiar": _exact_mcnemar(by_arm["l3b_replay3x_edge"]["fam_v"], by_arm["l4_unified_hybrid"]["fam_v"], True),
        "H_R41C_4_l4_vs_l3b_joint3x_familiar": _exact_mcnemar(by_arm["l3b_joint3x_edge"]["fam_v"], by_arm["l4_unified_hybrid"]["fam_v"], False),
        "H_R41C_5_l4_vs_l3b_joint3x_unified": _exact_mcnemar(by_arm["l3b_joint3x_edge"]["uni_v"], by_arm["l4_unified_hybrid"]["uni_v"], True),
        "H_R41C_6_l4_vs_l3b_replay3x_unified": _exact_mcnemar(by_arm["l3b_replay3x_edge"]["uni_v"], by_arm["l4_unified_hybrid"]["uni_v"], True),
    }
    cal = json.loads(HAND_EYE_PATH.read_text()) if HAND_EYE_PATH.exists() else {}
    out = {
        "calibration": {k: v for k, v in cal.items() if k != "P"},
        "arms": {a: {k: v for k, v in d.items() if not k.endswith("_v")} for a, d in by_arm.items()},
        "contrasts": contrasts,
        "script_sha256": script_sha256(),
    }
    (OUT_DIR / "pr41_c_summary.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["calibrate", "serve_brain", "eval", "summarize"])
    ap.add_argument("--arm", default="")
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--vla-port", type=int, default=15500)
    ap.add_argument("--brain-port", type=int, default=15900)
    args = ap.parse_args()
    if args.stage == "calibrate":
        from libero.libero import benchmark
        calibrate_3plane_hand_eye(benchmark.get_benchmark_dict()["libero_90"]())
    elif args.stage == "serve_brain":
        run_serve_brain(args.brain_port)
    elif args.stage == "eval":
        run_eval_arm(args.arm, args.seed, args.vla_port, args.brain_port)
    else:
        run_summarize()
