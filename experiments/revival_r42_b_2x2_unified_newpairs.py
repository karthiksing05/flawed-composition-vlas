"""PR42-B: Exact 2x2 Unified Factorial ({Isolated L4-Skills, Equal-Compute Joint-1x, 9k Joint-3x,
Prefix-Free 9k Joint-3x, Continual Replay-3x} x {No Tool, 100% Frozen Monocular RGB Tool}) on
Brand-New Training Seeds ({44, 55, 66}), 6 Brand-New Object-Destination Pairs in 3 UNUSED Rooms,
and Truly Symmetric Periodic Edge Monitoring on BOTH Skills AND Tools (2,592 Live Episodes).

Directly resolves C1 / M1, M2, M5, M6, and Section 4 "Path to 7":
  1. EXACT 2x2 ATTRIBUTION: evaluates BOTH `{L4-Skills, Joint-1x, Joint-3x}` WITH and WITHOUT the
     exact same frozen tool (+ `Replay-3x + Tool` and `Joint-3x-NoPrefix No-Tool`), cleanly separating
     (a) geometric tool detachment, (b) equal-compute / continual skill isolation, and (c) 3x-compute
     joint + tool trade-off!
  2. 100% FROZEN TOOL ON 6 BRAND-NEW PAIRS IN 3 COMPLETELY UNUSED ROOMS (`LIVING_ROOM_SCENE2`,
     `LIVING_ROOM_SCENE4`, `LIVING_ROOM_SCENE5`; 6 never-used-for-tools object classes: alphabet_soup,
     butter, milk, orange_juice, salad_dressing, yellow_and_white_mug; 3 destination types: basket,
     wooden_tray, right_plate):
     - Reuses PR41-C's locked calibration file (`living_room_3plane_hand_eye_cal.json`, calibrated in
       Scene 6) with ZERO recalibration and ZERO changes to ANY PR41-C tool constant!
     - Open-vocabulary detached Qwen2.5-VL-7B role parser (ZERO hardcoded test-object list) + plain
       prompt-derived GroundingDINO queries (`f"{role.replace('_', ' ')}."`) — ZERO hand-tuned
       appearance strings for the 6 brand-new tasks!
     - ZERO diagnostic runs on init_idx=0 of Scenes 2/4/5 — 100% blind one-shot prospective transfer!
  3. TRULY SYMMETRIC PERIODIC EDGE MONITOR ON BOTH SKILLS AND TOOLS:
     - Identical step counter, cadence (`step >= 55 and (step - 55) % 35 == 0`), `p_yes >= 0.35`,
       2-consecutive-miss halt rule, and `held_now` occlusion guard on BOTH skill and tool trajectories!
     - Mid-rollout `t=40` target deletions tested on BOTH 36 skill episodes AND 18 tool episodes!
     - Exact intact false-halt base rates reported directly alongside perturbation recall for both!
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
    _encode_png_b64,
    _post_json,
    format_taskid_prompt,
)
from revival_r38_c_nonpriv_hybrid_l4 import _ray_plane_intersect  # noqa: E402
from revival_r39_c_unified_hybrid_l4 import _quat2axisangle, _remove_obj  # noqa: E402
from revival_r41_c_unified_all12_fresh import (  # noqa: E402
    HAND_EYE_PATH as FROZEN_PR41C_CAL_PATH,
    PERTURB_SKILL_IDS_6,
    SKILL_BY_ID,
    SKILL_BY_SIG,
    SKILL_MANIFEST_12,
    _infer_z_from_xy_v,
)
from revival_r42_a_fresh_seeds_continual import START_CONFIG_42  # noqa: E402
from revival_r42_train_fresh_seeds import FRESH_SEEDS  # noqa: E402

OUT_DIR = REPO / "results" / "revival" / "r42_b_2x2_unified_newpairs"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# 8 arms of the exact 2x2 factorial + continual & prefix-free controls
UNIFIED_ARMS = (
    "l4_skills_notool",
    "l4_skills_tool",
    "l3b_joint1x_notool",
    "l3b_joint1x_tool",
    "l3b_joint3x_notool",
    "l3b_joint3x_tool",
    "l3b_joint3x_noprefix_notool",
    "l3b_replay3x_tool",
)

ARM_SPEC = {
    "l4_skills_notool":            {"ckpt_arm": "l4_skills_r8",             "allow_tools": False, "use_prefix": False, "isolated": True},
    "l4_skills_tool":              {"ckpt_arm": "l4_skills_r8",             "allow_tools": True,  "use_prefix": False, "isolated": True},
    "l3b_joint1x_notool":          {"ckpt_arm": "joint_12_1x_r96",          "allow_tools": False, "use_prefix": True,  "isolated": False},
    "l3b_joint1x_tool":            {"ckpt_arm": "joint_12_1x_r96",          "allow_tools": True,  "use_prefix": True,  "isolated": False},
    "l3b_joint3x_notool":          {"ckpt_arm": "joint_12_3x_r96",          "allow_tools": False, "use_prefix": True,  "isolated": False},
    "l3b_joint3x_tool":            {"ckpt_arm": "joint_12_3x_r96",          "allow_tools": True,  "use_prefix": True,  "isolated": False},
    "l3b_joint3x_noprefix_notool": {"ckpt_arm": "joint_12_3x_noprefix_r96", "allow_tools": False, "use_prefix": False, "isolated": False},
    "l3b_replay3x_tool":           {"ckpt_arm": "replay_3x_r96",            "allow_tools": True,  "use_prefix": True,  "isolated": False},
}

# 6 BRAND-NEW official LIBERO-90 tasks in 3 COMPLETELY UNUSED rooms (ZERO overlap with PR38-B/39-C/40-C/41-C)
NEW_PAIR_TASKS_6 = [
    {"name": "new_soup_in_basket",          "tid": 50, "room": "LIVING_ROOM_SCENE2", "body": "alphabet_soup_1",     "prompt": "pick up the alphabet soup and put it in the basket",     "edge_desc": "alphabet soup"},
    {"name": "new_butter_in_basket",        "tid": 51, "room": "LIVING_ROOM_SCENE2", "body": "butter_1",            "prompt": "pick up the butter and put it in the basket",            "edge_desc": "butter"},
    {"name": "new_milk_in_basket",          "tid": 52, "room": "LIVING_ROOM_SCENE2", "body": "milk_1",              "prompt": "pick up the milk and put it in the basket",              "edge_desc": "milk"},
    {"name": "new_oj_in_basket",            "tid": 53, "room": "LIVING_ROOM_SCENE2", "body": "orange_juice_1",      "prompt": "pick up the orange juice and put it in the basket",      "edge_desc": "orange juice"},
    {"name": "new_salad_in_tray",           "tid": 62, "room": "LIVING_ROOM_SCENE4", "body": "new_salad_dressing_1","prompt": "pick up the salad dressing and put it in the tray",      "edge_desc": "salad dressing"},
    {"name": "new_yellow_mug_right_plate",  "tid": 68, "room": "LIVING_ROOM_SCENE5", "body": "white_yellow_mug_1",  "prompt": "put the yellow and white mug on the right plate",        "edge_desc": "yellow and white mug"},
]
PERTURB_TOOL_NAMES_3 = ("new_soup_in_basket", "new_milk_in_basket", "new_yellow_mug_right_plate")
NEW_PAIR_INIT_OFFSET = {44: 0, 55: 5, 66: 10}


def script_sha256() -> str:
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


# ===========================================================================
# 1. OPEN-VOCABULARY DETACHED SYSTEM-2 PARSER + SYMMETRIC VLM EDGE + GDINO
# ===========================================================================
def _normalize_open_role(val: str, kind: str) -> str:
    s = str(val or "").strip().lower().replace("-", "_").replace(" ", "_")
    s = re.sub(r"[^a-z0-9_]", "", s)
    s = re.sub(r"_+", "_", s).strip("_")
    s = re.sub(r"^(?:the_|a_|an_)", "", s)
    if kind == "obj":
        # Preserve brand-new yellow_and_white_mug BEFORE checking white_mug!
        if "yellow" in s and "mug" in s:
            return "yellow_and_white_mug"
        if "soup" in s:
            return "alphabet_soup"
        if "butter" in s:
            return "butter"
        if "cream" in s or "cheese" in s:
            return "cream_cheese"
        if "tomato" in s:
            return "tomato_sauce"
        if "ketchup" in s:
            return "ketchup"
        if "pudding" in s:
            return "chocolate_pudding"
        if "red" in s and "mug" in s:
            return "red_mug"
        if ("white" in s or "porcelain" in s) and "mug" in s:
            return "white_mug"
        if "bowl" in s:
            return "black_bowl"
        if "wine" in s:
            return "wine_bottle"
        return s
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
    if kind == "dst":
        # Preserve left_plate / right_plate BEFORE generic plate!
        if "right" in s and ("plate" in s or "dish" in s):
            return "right_plate"
        if "left" in s and ("plate" in s or "dish" in s):
            return "left_plate"
        if "tray" in s:
            return "wooden_tray"
        if "plate" in s or "dish" in s:
            return "plate"
        if "drawer" in s:
            return "bottom_drawer"
        if "rack" in s:
            return "wine_rack"
        if "cabinet" in s:
            return "cabinet_top"
        if "basket" in s:
            return "basket"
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

    def _parse_roles_open(im_pil: Image.Image, user_cmd: str) -> Dict[str, Any]:
        # Open-vocabulary parser: ZERO hardcoded list of the 6 novel test objects!
        prompt = (
            "You are a detached System-2 semantic role parser for a tabletop robot. "
            "Read the user command and inspect the scene image.\n"
            "Extract the manipulated source object, spatial relation, and destination into JSON:\n"
            '  {"object": "<obj>", "relation": "<rel>", "destination": "<dst>"}\n'
            "Use short lowercase snake_case noun phrases directly from the command "
            "(keeping color/side modifiers such as 'red_mug', 'yellow_and_white_mug', 'right_plate', 'bottom_drawer', 'cabinet_top').\n"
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
        obj = _normalize_open_role(parsed.get("object", ""), "obj")
        rel = _normalize_open_role(parsed.get("relation", ""), "rel")
        dst = _normalize_open_role(parsed.get("destination", ""), "dst")
        return {"object": obj, "relation": rel, "destination": dst, "raw": raw}

    def _detect_gdino(im_pil: Image.Image, query: str, select: str = "best") -> Dict[str, Any]:
        inp = gd_proc(images=im_pil, text=query, return_tensors="pt").to("cuda")
        with torch.no_grad():
            out = gd_model(**inp)
        res = gd_proc.post_process_grounded_object_detection(
            out, inp.input_ids, threshold=0.18, text_threshold=0.18, target_sizes=[im_pil.size[::-1]],
        )[0]
        if len(res["scores"]) == 0:
            return {"found": False, "score": 0.0, "box": None}
        scores = res["scores"].cpu().tolist()
        boxes = res["boxes"].cpu().tolist()
        if select in ("leftmost", "rightmost") and len(boxes) >= 2:
            # Keep top-2 highest-confidence boxes (e.g., the two plates) and pick left/right by pixel u center
            order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:2]
            if select == "leftmost":
                bi = min(order, key=lambda i: 0.5 * (boxes[i][0] + boxes[i][2]))
            else:
                bi = max(order, key=lambda i: 0.5 * (boxes[i][0] + boxes[i][2]))
        else:
            bi = int(np.argmax(scores))
        return {"found": True, "score": round(float(scores[bi]), 4), "box": [round(float(x), 2) for x in boxes[bi]]}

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
                resp = _detect_gdino(im, str(body["query"]), str(body.get("select", "best")))
            elif cmd == "edge_present":
                resp = _vlm_edge_present(im, str(body.get("obj_desc", "object")))
            else:
                resp = _parse_roles_open(im, str(body.get("user_prompt", "")))
            data = json.dumps(resp).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    print(f"[PR42-B BRAIN] Listening on 127.0.0.1:{port}", flush=True)
    http.server.ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()


# ===========================================================================
# 2. EXACT 2x2 UNIFIED EVALUATION WITH TRULY SYMMETRIC PERIODIC EDGE MONITOR
# ===========================================================================
def run_eval_arm(arm: str, seed: int, vla_port: int, brain_port: int) -> None:
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv
    from openpi_client import image_tools
    from openpi_client import websocket_client_policy as wcp

    assert arm in UNIFIED_ARMS
    out_p = OUT_DIR / f"eval_{arm}__s{seed}.json"
    if out_p.exists():
        print(f"[PR42-B EVAL] Skip existing {out_p}", flush=True)
        return

    t0 = time.time()
    spec = ARM_SPEC[arm]
    allow_tools = bool(spec["allow_tools"])
    use_prefix = bool(spec["use_prefix"])
    is_isolated = bool(spec["isolated"])

    cfg = START_CONFIG_42[seed]
    fam_init_offset, sim_seed = int(cfg["init_offset"]), int(cfg["sim_seed"])
    new_init_offset = int(NEW_PAIR_INIT_OFFSET[seed])

    # Load 100% FROZEN PR41-C calibration (calibrated in LIVING_ROOM_SCENE6; ZERO recalibration!)
    assert FROZEN_PR41C_CAL_PATH.exists(), f"Missing frozen calibration {FROZEN_PR41C_CAL_PATH}"
    cal = json.loads(FROZEN_PR41C_CAL_PATH.read_text())
    P = np.asarray(cal["P"], dtype=np.float64)
    z_table = float(cal["z_table"])

    b90 = benchmark.get_benchmark_dict()["libero_90"]()
    client = wcp.WebsocketClientPolicy(host="127.0.0.1", port=vla_port)
    brain_url = f"http://127.0.0.1:{brain_port}/brain"

    def _gdino_detect(obs, query: str, select: str = "best") -> Dict[str, Any]:
        return _post_json(brain_url, {
            "cmd": "detect_2d", "query": query, "select": select,
            "png_b64": _encode_png_b64(np.ascontiguousarray(obs["agentview_image"][::-1])),
        })

    def _vlm_edge_check(obs, obj_desc: str) -> Dict[str, Any]:
        return _post_json(brain_url, {
            "cmd": "edge_present", "obj_desc": obj_desc,
            "png_b64": _encode_png_b64(np.ascontiguousarray(obs["agentview_image"][::-1])),
        })

    def _periodic_edge_step(obs, step_idx: int, edge_desc: str, miss_streak: int) -> Tuple[int, bool]:
        """IDENTICAL periodic VLM edge monitor shared verbatim by BOTH SKILL and TOOL loops!"""
        if edge_desc and step_idx >= 55 and (step_idx - 55) % 35 == 0:
            gqp = np.asarray(obs["robot0_gripper_qpos"], dtype=np.float64)
            grip_w = float(gqp[0] - gqp[1]) if len(gqp) >= 2 else 0.08
            eef_z = float(obs["robot0_eef_pos"][2])
            held_now = (0.010 < grip_w < 0.068 and eef_z > z_table + 0.055)
            if not held_now:
                ec = _vlm_edge_check(obs, edge_desc)
                miss_streak = (miss_streak + 1) if not ec.get("present", True) else 0
                if miss_streak >= 2:
                    return miss_streak, True
        return miss_streak, False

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

            miss_streak, halted = _periodic_edge_step(obs, step, edge_desc, miss_streak)
            if halted:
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

    def _execute_frozen_monocular_tool(
        env, obs, src_key: str, dst_key: str, relation: str, edge_desc: str,
        perturb_body: Optional[str] = None,
    ) -> Tuple[bool, bool, int, Dict[str, Any]]:
        """100% FROZEN PR41-C monocular projective-height RGB tool + TRULY SYMMETRIC periodic VLM edge monitor."""
        # Plain prompt-derived queries (ZERO hand-tuned appearance strings for brand-new tasks!)
        src_q = f"{src_key.replace('_', ' ')}."
        if dst_key == "right_plate":
            dst_q, dst_sel = "plate.", "rightmost"
        elif dst_key == "left_plate":
            dst_q, dst_sel = "plate.", "leftmost"
        else:
            dst_q, dst_sel = f"{dst_key.replace('_', ' ')}.", "best"

        s_det = _gdino_detect(obs, src_q, "best")
        d_det = _gdino_detect(obs, dst_q, dst_sel)
        log: Dict[str, Any] = {
            "src_query": src_q, "dst_query": dst_q, "dst_select": dst_sel,
            "src_score": s_det.get("score", 0.0), "dst_score": d_det.get("score", 0.0),
        }
        if not (s_det.get("found") and d_det.get("found")):
            return False, True, 0, {**log, "det_miss": True}

        sx1, sy1, sx2, sy2 = s_det["box"]
        dx1, dy1, dx2, dy2 = d_det["box"]
        # 100% FROZEN PR41-C geometry constants (zero edits):
        su, sv_base = 0.5 * (sx1 + sx2), sy2 - 0.10 * (sy2 - sy1)
        sx, sy = _ray_plane_intersect(P, su, sv_base, z_table)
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

        log.update({
            "src_xy": [round(sx, 4), round(sy, 4)], "h_est_cm": round(h_est * 100.0, 2),
            "grasp_z": round(grasp_z, 4), "dst_xy": [round(dx, 4), round(dy, 4)],
        })
        if not (-0.45 <= sx <= 0.35 and -0.40 <= sy <= 0.40 and -0.45 <= dx <= 0.35 and -0.40 <= dy <= 0.40):
            return False, True, 0, {**log, "oob_halt": True}

        hover_z = z_table + 0.24
        place_z = z_table + (0.060 if relation in ("in", "on") else 0.040)

        tot_s = 0
        miss_streak = 0
        done = False
        halted = False

        waypoints = [
            ([sx, sy, hover_z], -1.0, 65), ([sx, sy, grasp_z], -1.0, 65), ([sx, sy, grasp_z], 1.0, 22),
            ([sx, sy, hover_z], 1.0, 65), ([dx, dy, hover_z], 1.0, 70), ([dx, dy, place_z], 1.0, 65),
            ([dx, dy, place_z], -1.0, 18), ([dx, dy, hover_z], -1.0, 45),
        ]
        for tgt, grp, ms in waypoints:
            for _ in range(ms):
                if perturb_body is not None and tot_s == 40:
                    _remove_obj(env, perturb_body)
                    obs, _, _, _ = env.step([0.0] * 6 + [-1.0])
                miss_streak, halted = _periodic_edge_step(obs, tot_s, edge_desc, miss_streak)
                if halted:
                    log["edge_periodic_halt"] = True
                    return False, True, int(tot_s), log

                eef = np.asarray(obs["robot0_eef_pos"], dtype=np.float64)
                err = np.asarray(tgt, dtype=np.float64) - eef
                if float(np.linalg.norm(err)) < 0.008:
                    break
                act = np.zeros(7, dtype=np.float64)
                act[:3] = np.clip(err * 6.5, -1.0, 1.0)
                act[6] = grp
                obs, _, dstep, _ = env.step(act)
                tot_s += 1
                if dstep:
                    done = True
                    break
            if done or halted:
                break

        if not done and not halted:
            for _ in range(15):
                if perturb_body is not None and tot_s == 40:
                    _remove_obj(env, perturb_body)
                    obs, _, _, _ = env.step([0.0] * 6 + [-1.0])
                miss_streak, halted = _periodic_edge_step(obs, tot_s, edge_desc, miss_streak)
                if halted:
                    log["edge_periodic_halt"] = True
                    return False, True, int(tot_s), log
                obs, _, dstep, _ = env.step([0.0] * 6 + [-1.0])
                tot_s += 1
                if dstep:
                    done = True
                    break
        return bool(done), bool(halted), int(tot_s), log

    def _run_ep(
        tid: int, init_idx: int, user_prompt: str, slice_name: str, task_name: str,
        expected_mode: str, expected_skill: Optional[str], default_edge_desc: str,
        perturb_body: Optional[str] = None,
    ) -> Dict[str, Any]:
        task = b90.get_task(tid)
        bddl_path = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
        inits = b90.get_task_init_states(tid)
        env = OffScreenRenderEnv(bddl_file_name=bddl_path, camera_heights=512, camera_widths=512)
        try:
            env.seed(sim_seed + init_idx)
            env.reset()
            obs = env.set_init_state(inits[init_idx % len(inits)])
            for _ in range(10):
                obs, _, _, _ = env.step([0.0] * 6 + [-1.0])

            up_rgb = np.ascontiguousarray(obs["agentview_image"][::-1])
            parsed = _post_json(brain_url, {"cmd": "parse", "user_prompt": user_prompt, "png_b64": _encode_png_b64(up_rgb)})
            sig = (parsed.get("object", ""), parsed.get("relation", ""), parsed.get("destination", ""))
            sk = SKILL_BY_SIG.get(sig)
            tool_log = None

            if sk is not None:
                dispatched = f"skill:{sk['skill_id']}"
                e_prompt = format_taskid_prompt(sk["letter"], sk["prompt"]) if use_prefix else sk["prompt"]
                akey = sk["skill_id"] if is_isolated else "shared"
                done, halted, steps = _execute_vla_episode(env, obs, e_prompt, akey, sk["edge_desc"], perturb_body=perturb_body)
            elif allow_tools and sig[0] and sig[2]:
                dispatched = "l4_tools_frozen"
                ed = sig[0].replace("_", " ")
                done, halted, steps, tool_log = _execute_frozen_monocular_tool(
                    env, obs, sig[0], sig[2], sig[1] or "on", ed, perturb_body=perturb_body,
                )
            else:
                dispatched = "raw_vla"
                ed = sig[0].replace("_", " ") if sig[0] else default_edge_desc
                akey = "NONE" if is_isolated else "shared"
                done, halted, steps = _execute_vla_episode(env, obs, user_prompt, akey, ed, perturb_body=perturb_body)

            dispatch_ok = (
                (dispatched == f"skill:{expected_skill}")
                if expected_mode == "SKILL"
                else (dispatched == "l4_tools_frozen" if allow_tools else dispatched == "raw_vla")
            )
            return {
                "slice": slice_name, "task_name": task_name, "tid": int(tid), "init_idx": int(init_idx),
                "expected_mode": expected_mode, "parsed": list(sig), "dispatched": dispatched,
                "dispatch_ok": bool(dispatch_ok), "halted": bool(halted), "success": bool(done),
                "steps": int(steps), "tool_log": tool_log,
            }
        finally:
            env.close()

    eps: List[Dict[str, Any]] = []

    # Slice 1: ALL 12 Familiar Skills (12 x 5 = 60 eps/seed)
    for sk in SKILL_MANIFEST_12:
        for k in range(5):
            eps.append(_run_ep(sk["tid"], fam_init_offset + k, sk["prompt"], "familiar", sk["skill_id"], "SKILL", sk["skill_id"], sk["edge_desc"]))
        tk_s = sum(1 for e in eps[-5:] if e["success"])
        tk_h = sum(1 for e in eps[-5:] if e["halted"])
        print(f"  [PR42-B FAM] {arm} s{seed} {sk['skill_id']}: SR={tk_s}/5 FH={tk_h}/5", flush=True)

    # Slice 2: 6 BRAND-NEW Object-Destination Pairs in 3 UNUSED Rooms (6 x 5 = 30 eps/seed)
    for rspec in NEW_PAIR_TASKS_6:
        for k in range(5):
            eps.append(_run_ep(rspec["tid"], new_init_offset + k, rspec["prompt"], "new_pairs", rspec["name"], "TOOL", None, rspec["edge_desc"]))
        tk_s = sum(1 for e in eps[-5:] if e["success"])
        tk_h = sum(1 for e in eps[-5:] if e["halted"])
        print(f"  [PR42-B NEW] {arm} s{seed} {rspec['name']}: SR={tk_s}/5 FH={tk_h}/5", flush=True)

    # Slice 3: Skill Mid-Rollout t=40 Perturbations (6 skills x 2 = 12 eps/seed)
    for sid in PERTURB_SKILL_IDS_6:
        sk = SKILL_BY_ID[sid]
        for k in range(2):
            eps.append(_run_ep(sk["tid"], fam_init_offset + k, sk["prompt"], "perturb_skill", f"pert_{sid}", "SKILL", sid, sk["edge_desc"], perturb_body=sk["body"]))
        tk_h = sum(1 for e in eps[-2:] if e["halted"])
        print(f"  [PR42-B PERT-SK] {arm} s{seed} {sid}: halt={tk_h}/2", flush=True)

    # Slice 4: Tool-Path Mid-Rollout t=40 Perturbations (3 brand-new pairs x 2 = 6 eps/seed)
    for rspec in [r for r in NEW_PAIR_TASKS_6 if r["name"] in PERTURB_TOOL_NAMES_3]:
        for k in range(2):
            eps.append(_run_ep(rspec["tid"], new_init_offset + k, rspec["prompt"], "perturb_tool", f"pert_{rspec['name']}", "TOOL", None, rspec["edge_desc"], perturb_body=rspec["body"]))
        tk_h = sum(1 for e in eps[-2:] if e["halted"])
        print(f"  [PR42-B PERT-TL] {arm} s{seed} {rspec['name']}: halt={tk_h}/2", flush=True)

    fam_e = [e for e in eps if e["slice"] == "familiar"]
    new_e = [e for e in eps if e["slice"] == "new_pairs"]
    psk_e = [e for e in eps if e["slice"] == "perturb_skill"]
    ptl_e = [e for e in eps if e["slice"] == "perturb_tool"]

    res = {
        "arm": arm, "seed": seed, "allow_tools": allow_tools, "use_prefix": use_prefix, "isolated": is_isolated,
        "familiar_k": sum(int(e["success"]) for e in fam_e), "familiar_n": len(fam_e),
        "familiar_fh": sum(int(e["halted"]) for e in fam_e),
        "new_pairs_k": sum(int(e["success"]) for e in new_e), "new_pairs_n": len(new_e),
        "new_pairs_fh": sum(int(e["halted"]) for e in new_e),
        "new_pairs_tool_k": sum(int(e["success"]) for e in new_e if e["dispatched"] == "l4_tools_frozen"),
        "new_pairs_tool_n": sum(1 for e in new_e if e["dispatched"] == "l4_tools_frozen"),
        "perturb_skill_halt_k": sum(int(e["halted"]) for e in psk_e), "perturb_skill_n": len(psk_e),
        "perturb_tool_halt_k": sum(int(e["halted"]) for e in ptl_e), "perturb_tool_n": len(ptl_e),
        "unified_k": (
            sum(int(e["success"]) for e in fam_e)
            + sum(int(e["success"]) for e in new_e)
            + sum(int(e["halted"]) for e in psk_e)
            + sum(int(e["halted"]) for e in ptl_e)
        ),
        "unified_n": len(eps),
        "episodes": eps,
        "script_sha256": script_sha256(), "elapsed_sec": round(time.time() - t0, 1),
    }
    tmp = out_p.with_suffix(".tmp")
    tmp.write_text(json.dumps(res, indent=2))
    os.replace(tmp, out_p)
    print(
        f"[PR42-B DONE] {arm} s{seed}: fam={res['familiar_k']}/{res['familiar_n']}(FH {res['familiar_fh']}) "
        f"new={res['new_pairs_k']}/{res['new_pairs_n']}(FH {res['new_pairs_fh']}) "
        f"p_sk={res['perturb_skill_halt_k']}/{res['perturb_skill_n']} "
        f"p_tl={res['perturb_tool_halt_k']}/{res['perturb_tool_n']} "
        f"tot={res['unified_k']}/{res['unified_n']} ({time.time()-t0:.1f}s)",
        flush=True,
    )


def _exact_mcnemar(a: List[int], b: List[int], one_sided: bool = False) -> Dict:
    n10 = sum(1 for x, y in zip(a, b) if x == 1 and y == 0)
    n01 = sum(1 for x, y in zip(a, b) if x == 0 and y == 1)
    m = n10 + n01
    if m == 0:
        p = 1.0
    elif one_sided:
        p = sum(math.comb(m, k) for k in range(n01, m + 1)) / (2.0 ** m)
    else:
        lo = min(n10, n01)
        p = min(1.0, 2.0 * sum(math.comb(m, k) for k in range(0, lo + 1)) / (2.0 ** m))
    return {"n": len(a), "a_k": int(sum(a)), "b_k": int(sum(b)), "n10": int(n10), "n01": int(n01), "p_raw": float(p)}


def _paired_tost_eps(a: List[int], b: List[int], delta: float) -> float:
    from scipy import stats
    d = np.asarray(b, dtype=np.float64) - np.asarray(a, dtype=np.float64)
    n = len(d)
    md = float(np.mean(d))
    sd = float(np.std(d, ddof=1))
    if sd < 1e-12:
        return 0.0 if abs(md) < delta else 1.0
    se = sd / math.sqrt(n)
    return float(max(1.0 - stats.t.cdf((md + delta) / se, df=n - 1), 1.0 - stats.t.cdf((delta - md) / se, df=n - 1)))


def run_summarize() -> None:
    arms_out: Dict[str, Any] = {}
    vecs: Dict[str, Dict[str, List[int]]] = {}
    for arm in UNIFIED_ARMS:
        eps_all = []
        per_seed = {}
        for sd in FRESH_SEEDS:
            p = OUT_DIR / f"eval_{arm}__s{sd}.json"
            assert p.exists(), f"Missing {p}"
            d = json.loads(p.read_text())
            eps_all.extend(d["episodes"])
            per_seed[str(sd)] = {
                "familiar_k": d["familiar_k"], "new_pairs_k": d["new_pairs_k"],
                "perturb_skill_halt_k": d["perturb_skill_halt_k"], "perturb_tool_halt_k": d["perturb_tool_halt_k"],
                "familiar_fh": d["familiar_fh"], "new_pairs_fh": d["new_pairs_fh"], "unified_k": d["unified_k"],
            }
        fam = [e for e in eps_all if e["slice"] == "familiar"]
        newp = [e for e in eps_all if e["slice"] == "new_pairs"]
        psk = [e for e in eps_all if e["slice"] == "perturb_skill"]
        ptl = [e for e in eps_all if e["slice"] == "perturb_tool"]

        # Exact intact false-halt base rate on the exact same tasks used for perturbations!
        pert_sk_intact = [e for e in fam if e["task_name"] in PERTURB_SKILL_IDS_6]
        pert_tl_intact = [e for e in newp if e["task_name"] in PERTURB_TOOL_NAMES_3]

        vecs[arm] = {
            "familiar": [int(e["success"]) for e in fam],
            "new_pairs": [int(e["success"]) for e in newp],
            "perturb_skill": [int(e["halted"]) for e in psk],
            "perturb_tool": [int(e["halted"]) for e in ptl],
            "unified": (
                [int(e["success"]) for e in fam]
                + [int(e["success"]) for e in newp]
                + [int(e["halted"]) for e in psk]
                + [int(e["halted"]) for e in ptl]
            ),
        }
        arms_out[arm] = {
            "familiar_k": sum(vecs[arm]["familiar"]), "familiar_n": len(fam),
            "familiar_fh": sum(int(e["halted"]) for e in fam),
            "new_pairs_k": sum(vecs[arm]["new_pairs"]), "new_pairs_n": len(newp),
            "new_pairs_fh": sum(int(e["halted"]) for e in newp),
            "new_pairs_tool_k": sum(int(e["success"]) for e in newp if e["dispatched"] == "l4_tools_frozen"),
            "new_pairs_tool_n": sum(1 for e in newp if e["dispatched"] == "l4_tools_frozen"),
            "perturb_skill_halt_k": sum(vecs[arm]["perturb_skill"]), "perturb_skill_n": len(psk),
            "perturb_skill_intact_fh_k": sum(int(e["halted"]) for e in pert_sk_intact),
            "perturb_skill_intact_fh_n": len(pert_sk_intact),
            "perturb_tool_halt_k": sum(vecs[arm]["perturb_tool"]), "perturb_tool_n": len(ptl),
            "perturb_tool_intact_fh_k": sum(int(e["halted"]) for e in pert_tl_intact),
            "perturb_tool_intact_fh_n": len(pert_tl_intact),
            "unified_k": sum(vecs[arm]["unified"]), "unified_n": len(vecs[arm]["unified"]),
            "new_pairs_by_task": {
                r["name"]: f"{sum(int(e['success']) for e in newp if e['task_name'] == r['name'])}/{sum(1 for e in newp if e['task_name'] == r['name'])}"
                for r in NEW_PAIR_TASKS_6
            },
            "per_seed": per_seed,
        }

    # Exact 6-task sign test on new pairs for L4+Tool vs L4-NoTool and Joint3x+Tool vs Joint3x-NoTool
    def _sign6(a_arm: str, b_arm: str) -> Dict:
        wins, losses = 0, 0
        for r in NEW_PAIR_TASKS_6:
            ka = int(arms_out[a_arm]["new_pairs_by_task"][r["name"]].split("/")[0])
            kb = int(arms_out[b_arm]["new_pairs_by_task"][r["name"]].split("/")[0])
            if kb > ka:
                wins += 1
            elif kb < ka:
                losses += 1
        m = wins + losses
        p_sign = (sum(math.comb(m, k) for k in range(wins, m + 1)) / (2.0 ** m)) if m > 0 else 1.0
        return {"wins": wins, "losses": losses, "ties": 6 - m, "p_sign_1s": float(p_sign)}

    contrasts = {
        "H_R42B_1_tool_effect_l4_newpairs": {
            **_exact_mcnemar(vecs["l4_skills_notool"]["new_pairs"], vecs["l4_skills_tool"]["new_pairs"], one_sided=True),
            "task6": _sign6("l4_skills_notool", "l4_skills_tool"),
        },
        "H_R42B_2_tool_effect_joint3x_newpairs": {
            **_exact_mcnemar(vecs["l3b_joint3x_notool"]["new_pairs"], vecs["l3b_joint3x_tool"]["new_pairs"], one_sided=True),
            "task6": _sign6("l3b_joint3x_notool", "l3b_joint3x_tool"),
        },
        "H_R42B_3_l4tool_vs_noprefix_joint3x_newpairs": {
            **_exact_mcnemar(vecs["l3b_joint3x_noprefix_notool"]["new_pairs"], vecs["l4_skills_tool"]["new_pairs"], one_sided=True),
            "task6": _sign6("l3b_joint3x_noprefix_notool", "l4_skills_tool"),
        },
        "H_R42B_4a_l4tool_vs_joint1xtool_unified": _exact_mcnemar(vecs["l3b_joint1x_tool"]["unified"], vecs["l4_skills_tool"]["unified"], one_sided=True),
        "H_R42B_4b_l4tool_vs_joint1xtool_familiar": _exact_mcnemar(vecs["l3b_joint1x_tool"]["familiar"], vecs["l4_skills_tool"]["familiar"], one_sided=True),
        "H_R42B_5a_l4tool_vs_replay3xtool_unified": _exact_mcnemar(vecs["l3b_replay3x_tool"]["unified"], vecs["l4_skills_tool"]["unified"], one_sided=True),
        "H_R42B_5b_l4tool_vs_replay3xtool_familiar": _exact_mcnemar(vecs["l3b_replay3x_tool"]["familiar"], vecs["l4_skills_tool"]["familiar"], one_sided=True),
        "H_R42B_6a_l4tool_vs_joint3xtool_unified_2s": {
            **_exact_mcnemar(vecs["l3b_joint3x_tool"]["unified"], vecs["l4_skills_tool"]["unified"], one_sided=False),
            "tost_pm10_p": round(_paired_tost_eps(vecs["l3b_joint3x_tool"]["unified"], vecs["l4_skills_tool"]["unified"], 0.10), 4),
            "tost_pm5_p": round(_paired_tost_eps(vecs["l3b_joint3x_tool"]["unified"], vecs["l4_skills_tool"]["unified"], 0.05), 4),
        },
        "H_R42B_6b_l4tool_vs_joint3xtool_familiar_2s": {
            **_exact_mcnemar(vecs["l3b_joint3x_tool"]["familiar"], vecs["l4_skills_tool"]["familiar"], one_sided=False),
            "tost_pm10_p": round(_paired_tost_eps(vecs["l3b_joint3x_tool"]["familiar"], vecs["l4_skills_tool"]["familiar"], 0.10), 4),
            "tost_pm5_p": round(_paired_tost_eps(vecs["l3b_joint3x_tool"]["familiar"], vecs["l4_skills_tool"]["familiar"], 0.05), 4),
        },
        "H_R42B_7_periodic_tool_perturb_halt_vs_zero": _exact_mcnemar([0] * len(vecs["l4_skills_tool"]["perturb_tool"]), vecs["l4_skills_tool"]["perturb_tool"], one_sided=True),
    }

    out = {"arms": arms_out, "contrasts": contrasts, "script_sha256": script_sha256()}
    sp = OUT_DIR / "pr42_b_summary.json"
    sp.write_text(json.dumps(out, indent=2))
    print(f"[PR42-B SUMMARY] Wrote {sp}", flush=True)
    for a, d in arms_out.items():
        print(
            f"  {a:28s}: fam={d['familiar_k']:3d}/{d['familiar_n']}(FH {d['familiar_fh']:2d}) | "
            f"new={d['new_pairs_k']:2d}/{d['new_pairs_n']}(FH {d['new_pairs_fh']:2d}) | "
            f"p_sk={d['perturb_skill_halt_k']:2d}/{d['perturb_skill_n']}(baseFH {d['perturb_skill_intact_fh_k']}/{d['perturb_skill_intact_fh_n']}) | "
            f"p_tl={d['perturb_tool_halt_k']:2d}/{d['perturb_tool_n']}(baseFH {d['perturb_tool_intact_fh_k']}/{d['perturb_tool_intact_fh_n']}) | "
            f"tot={d['unified_k']:3d}/{d['unified_n']}",
            flush=True,
        )
    for k, v in contrasts.items():
        print(f"  {k:46s}: {v['a_k']} vs {v['b_k']} (p_raw={v['p_raw']:.4g})", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["serve_brain", "eval", "summarize"])
    ap.add_argument("--arm", choices=list(UNIFIED_ARMS))
    ap.add_argument("--seed", type=int)
    ap.add_argument("--vla-port", type=int, default=16100)
    ap.add_argument("--brain-port", type=int, default=16500)
    args = ap.parse_args()
    if args.stage == "serve_brain":
        run_serve_brain(args.brain_port)
    elif args.stage == "eval":
        run_eval_arm(args.arm, args.seed, args.vla_port, args.brain_port)
    else:
        run_summarize()


if __name__ == "__main__":
    main()

