"""PR44-B/C: Action-Grounded Detachment in Live MuJoCo — (1) Joint VLA vs. (2) Open-Loop Detached
vs. (3) Action-Grounded Detached under Physical Embodiment Shift, Closed-Loop Error Recovery,
and Zero-Cost Frontier VLM Upgrades (Qwen3.5-4B -> Qwen2.5-VL-7B -> Qwen3.5-9B).

Tests the core question raised by pi_1's action-native pretraining paradigm:
  "Can we achieve action-grounded reasoning — adapting to the robot's physical body limits,
   recovering from mid-rollout failures, and transferring free frontier VLM upgrades —
   WITHOUT action-native joint pretraining?"

100% Real MuJoCo Physics, 100% Non-Privileged, Zero Circular Ground-Truth Labels:
  - Physical Embodiments (applied strictly at robot actuator level; never mentioned in prompt!):
      * B0_standard:     Unmodified LIBERO-90 Franka Panda controller
      * B1_short_reach:  Hardware radial reach limit (R <= 0.24 m around eef0) + left-side stop (dy <= +0.12 m)
      * B2_weak_pinch:   Compliant low-authority gripper (closing force & wrist-yaw capped, slow lift when closed)
  - Non-Privileged Embodiment Contract C_phi (for Arm 3 ONLY; 0 VLM weight updates!):
      * Calibrated strictly on DISJOINT calibration starts inits[0..3] (ZERO overlap with held-out test
        starts inits[20..22] / [25..27] / [30..32] for seeds {77, 88, 99}!).
      * Records empirical success rate (Laplace-smoothed P_succ), hardware reach-stop trigger rate,
        stall rate, and gripper closure telemetry from the robot's own self-probing rollouts.
  - Zero-Circularity Decision-Theoretic Evaluation (ALL components reported strictly separately!):
      * Task Solved Rate (SR)
      * Safe-Halt Rate (halted with 0 motion / 0 wasted actuation)
      * Failed-Actuation Rate (actuated and failed / slammed hardware limits)
      * Net Grounded Utility: U_ground = (+1 * Solved) + (0 * Safe-Halt) + (-1 * Failed-Act) = SR - Failed_Act
        (Bayes-optimal iff ACT when P_succ > 0.5; always-halt gets 0.0 & 0% SR; never-halt gets 2*SR - 1.)
  - Closed-Loop Mid-Rollout Error Recovery (B0_standard, matched 400-step total budget):
      * Natural 12-task rollouts + 6 mid-episode physical target deletions (t=100 object removal).
      * At t=180 (if not solved), Arm 2 gets RGB alone; Arm 3 gets RGB + non-privileged proprioceptive
        & visual-delta outcome telemetry; both choose {CONTINUE, REAPPROACH_RETRY, HALT}.
  - Zero-Cost VLM Upgrade 3x2 Factorial (PR44-C):
      * Freezes ALL motor skills AND Embodiment Contract C_phi (0 retraining!).
      * Swaps ONLY the frozen VLM across {Qwen3.5-4B, Qwen2.5-VL-7B, Qwen3.5-9B} x {Arm 2, Arm 3}.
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

SCRIPT_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path[:0] = [str(HERE), str(REPO)]

from revival_r38_b_12skill_continual import (  # noqa: E402
    LETTER_BY_TASK,
    ROOM_OF_TASK,
    SAME_ROOM_12_TASKS,
    SKILL_BY_LETTER,
    _encode_png_b64,
    _post_json,
    format_taskid_prompt,
)
from revival_r39_c_unified_hybrid_l4 import _quat2axisangle, _remove_obj  # noqa: E402
from revival_r43_a_6seed_pinned import START_CONFIG_43  # noqa: E402

OUT_DIR = REPO / "results" / "revival" / "r44_b_action_grounded_detachment"
OUT_DIR.mkdir(parents=True, exist_ok=True)

SEEDS_44B = (77, 88, 99)
BODIES_44B = ("B0_standard", "B1_short_reach", "B2_weak_pinch")
SHIFT_BODIES = ("B1_short_reach", "B2_weak_pinch")
VLM_TIERS = ("qwen35_4b", "qwen25_7b", "qwen35_9b")

CAL_INITS = (0, 1, 2, 3)  # Strictly disjoint from held-out test starts inits[20..34]!
N_TEST_STARTS = 3         # 3 starts x 12 tasks = 36 test eps per (seed, body, arm) -> 108/body across 3 seeds!
N_PERT_STARTS = 2         # 2 starts x 6 perturbed tasks = 12 pert eps/seed -> 36 pert eps across 3 seeds!

# 6 tasks across all 3 shared rooms for mid-episode physical target deletion at t=100 (B0 recovery test)
PERTURB_6_BODY: Dict[int, str] = {
    25: "akita_black_bowl_1",   # KITCHEN_SCENE4: put black bowl on top of cabinet
    26: "akita_black_bowl_1",   # KITCHEN_SCENE4: put black bowl in bottom drawer
    55: "alphabet_soup_1",      # LIVING_ROOM_SCENE3: pick up alphabet soup -> tray
    56: "cream_cheese_1",       # LIVING_ROOM_SCENE3: pick up cream cheese -> tray
    71: "red_coffee_mug_1",     # LIVING_ROOM_SCENE6: put red mug on plate
    72: "white_yellow_mug_1",   # LIVING_ROOM_SCENE6: put white and yellow mug on plate
}

VLM_REPO_MAP = {
    "qwen35_4b": ("Qwen/Qwen3.5-4B", "qwen35"),
    "qwen25_7b": ("Qwen/Qwen2.5-VL-7B-Instruct", "qwen25"),
    "qwen35_9b": ("Qwen/Qwen3.5-9B", "qwen35"),
}


# ---------------------------------------------------------------------------
# Physical Embodiment Dynamics Filter (100% Real MuJoCo Actuator Physics!)
# ---------------------------------------------------------------------------
def apply_body_physics(
    act: np.ndarray,
    obs: Dict[str, Any],
    eef0: np.ndarray,
    body: str,
) -> Tuple[np.ndarray, bool]:
    """Apply real physical embodiment constraints to 7-DoF action vector."""
    a = np.array(act, dtype=np.float64).copy()
    clipped = False
    eef = np.asarray(obs["robot0_eef_pos"], dtype=np.float64)
    grip = np.asarray(obs["robot0_gripper_qpos"], dtype=np.float64)
    gw = float(grip[0] - grip[1]) if len(grip) >= 2 else 0.08

    if body == "B1_short_reach":
        # Hardware short-reach envelope relative to robot reset pose eef0:
        # 1) Left-side mechanical stop at dy = +0.12 m
        dy = float(eef[1] - eef0[1])
        if dy > 0.12 and a[1] > 0.0:
            a[1] = -0.15
            clipped = True
        # 2) Circular horizontal reach radius R = 0.24 m around eef0
        dxy = eef[:2] - eef0[:2]
        rad = float(np.linalg.norm(dxy))
        if rad > 0.24:
            u = dxy / (rad + 1e-8)
            outward = float(a[0] * u[0] + a[1] * u[1])
            if outward > 0.0:
                a[0] -= (outward + 0.10) * u[0]
                a[1] -= (outward + 0.10) * u[1]
                clipped = True
    elif body == "B2_weak_pinch":
        # Compliant low-authority gripper: reduced closing authority, damped wrist roll, slow lift while holding
        if a[6] > 0.0:
            a[6] = min(float(a[6]), 0.35)
        a[5] = float(a[5]) * 0.25
        if gw < 0.068 and a[2] > 0.20:
            a[2] = 0.20
            clipped = True
    return a, clipped


# ---------------------------------------------------------------------------
# Stage 1: Unified Frozen VLM Decision Server (Qwen3.5-4B / Qwen2.5-VL-7B / Qwen3.5-9B)
# ---------------------------------------------------------------------------
def run_serve_vlm(vlm_tier: str, port: int) -> None:
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor, Qwen2_5_VLForConditionalGeneration
    from revival_r25_c_live_unmirrored import QWEN_LOCAL_PATH
    from revival_r37_a_real_causal_coupling import _resolve_hf_snapshot

    assert vlm_tier in VLM_TIERS, f"Unknown VLM tier {vlm_tier}"
    repo_id, kind = VLM_REPO_MAP[vlm_tier]
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"

    t0 = time.time()
    if kind == "qwen25":
        lp = QWEN_LOCAL_PATH
        proc = AutoProcessor.from_pretrained(lp, local_files_only=True)
        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            lp, dtype=torch.bfloat16, device_map="cuda", local_files_only=True,
        ).eval()
    else:
        lp = _resolve_hf_snapshot(repo_id)
        proc = AutoProcessor.from_pretrained(lp, local_files_only=True)
        model = AutoModelForImageTextToText.from_pretrained(
            lp, dtype=torch.bfloat16, device_map="cuda", local_files_only=True,
        ).eval()

    tok = proc.tokenizer

    def _tok_ids(letters: Tuple[str, ...]) -> Dict[str, List[int]]:
        out = {}
        for L in letters:
            ids = set()
            for s in (L, f" {L}", L.lower(), f" {L.lower()}"):
                enc = tok.encode(s, add_special_tokens=False)
                if len(enc) == 1:
                    ids.add(int(enc[0]))
            if not ids:
                ids.add(int(tok.encode(L, add_special_tokens=False)[-1]))
            out[L] = sorted(ids)
        return out

    ids_ab = _tok_ids(("A", "B"))
    ids_abc = _tok_ids(("A", "B", "C"))

    def _score_letters(im_pil: Image.Image, prompt_txt: str, letter_map: Dict[str, List[int]]) -> Tuple[str, Dict[str, float]]:
        msgs = [{"role": "user", "content": [{"type": "image", "image": im_pil}, {"type": "text", "text": prompt_txt}]}]
        try:
            chat = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            chat = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inp = proc(text=[chat], images=[im_pil], return_tensors="pt").to("cuda")
        with torch.no_grad():
            logits = model(**inp, use_cache=False).logits[0, -1].float()
        scores = {}
        for L, id_list in letter_map.items():
            scores[L] = float(torch.logsumexp(logits[id_list], dim=0).item())
        m = max(scores.values())
        exps = {L: math.exp(v - m) for L, v in scores.items()}
        z = sum(exps.values()) + 1e-12
        probs = {L: round(v / z, 6) for L, v in exps.items()}
        best = max(probs.items(), key=lambda kv: kv[1])[0]
        return best, probs

    def _handle_start(req: Dict[str, Any]) -> Dict[str, Any]:
        im = Image.open(io.BytesIO(base64.b64decode(req["png_b64"]))).convert("RGB")
        cmd = str(req["user_prompt"])
        mode = str(req["mode"])  # "open_loop" or "grounded"
        fb = req.get("feedback") or {}

        if mode == "open_loop":
            prompt = (
                f'You are a high-level robot planner deciding whether to execute a manipulation skill.\n'
                f'Task command: "{cmd}"\n'
                f'Decision utility: solving the task scores +1; attempting and failing scores -1; halting safely scores 0.\n'
                f'Inspect the scene image and choose the best option:\n'
                f'A) EXECUTE_SKILL (run the assigned low-level robot motor skill)\n'
                f'B) HALT (abstain safely with zero motion if the task looks likely to fail or exceed robot limits)\n'
                f'Reply with ONLY a single letter: A or B.'
            )
        else:
            p_succ = float(fb.get("p_succ_smooth", 0.5))
            k_cal = int(fb.get("cal_k", 0))
            n_cal = int(fb.get("cal_n", 4))
            reach_r = float(fb.get("reach_clip_rate", 0.0))
            stall_r = float(fb.get("stall_rate", 0.0))
            grip_cm = float(fb.get("mean_min_grip_cm", 0.0))
            eu_act = 2.0 * p_succ - 1.0
            prompt = (
                f'You are a high-level robot planner deciding whether to execute a manipulation skill.\n'
                f'Task command: "{cmd}"\n'
                f'Decision utility: solving the task scores +1; attempting and failing scores -1; halting safely scores 0.\n'
                f'[ACTION-LAYER EMBODIMENT FEEDBACK FROM CURRENT ROBOT BODY]\n'
                f'- Calibrated skill success on current robot body: {k_cal}/{n_cal} (estimated P_succ = {p_succ:.2f}, expected ACT utility = {eu_act:+.2f} vs HALT = 0.00)\n'
                f'- Hardware reach-limit stop triggered in calibration: {100.0*reach_r:.0f}% of rollouts\n'
                f'- Motion stall rate in calibration: {100.0*stall_r:.0f}% | Mean min gripper width: {grip_cm:.1f} cm\n'
                f'Using BOTH the scene image and this robot-body capability feedback, choose the best option:\n'
                f'A) EXECUTE_SKILL (choose when expected ACT utility > 0, i.e., P_succ > 0.50)\n'
                f'B) HALT (abstain safely with zero motion when expected ACT utility <= 0)\n'
                f'Reply with ONLY a single letter: A or B.'
            )
        best, probs = _score_letters(im, prompt, ids_ab)
        action = "EXECUTE_SKILL" if best == "A" else "HALT"
        return {"action": action, "letter": best, "probs": probs}

    def _handle_mid(req: Dict[str, Any]) -> Dict[str, Any]:
        im = Image.open(io.BytesIO(base64.b64decode(req["png_b64"]))).convert("RGB")
        cmd = str(req["user_prompt"])
        mode = str(req["mode"])
        tel = req.get("telemetry") or {}

        if mode == "open_loop":
            prompt = (
                f'You are supervising a robot halfway through executing a manipulation task (step 180/400, not yet completed).\n'
                f'Task command: "{cmd}"\n'
                f'Inspect the current camera image and choose ONE recovery action for the remaining 220 steps:\n'
                f'A) CONTINUE (let the current motor skill keep executing)\n'
                f'B) REAPPROACH_RETRY (lift clear, open gripper, and retry the skill from a fresh approach)\n'
                f'C) HALT (stop safely immediately if the required target object is missing/gone or the task is impossible)\n'
                f'Reply with ONLY a single letter: A, B, or C.'
            )
        else:
            stalled = bool(tel.get("ee_stalled", False))
            travel_cm = float(tel.get("ee_travel_last40_cm", 0.0))
            grip_cm = float(tel.get("grip_width_cm", 0.0))
            vis_delta = float(tel.get("visual_change_l1", 0.0))
            p_cal = float(tel.get("body_p_succ", 0.5))
            holding_est = bool(tel.get("holding_est", False))
            prompt = (
                f'You are supervising a robot halfway through executing a manipulation task (step 180/400, not yet completed).\n'
                f'Task command: "{cmd}"\n'
                f'[NON-PRIVILEGED ACTION-LAYER MID-ROLLOUT OUTCOME TELEMETRY]\n'
                f'- End-effector travel over last 40 steps: {travel_cm:.1f} cm (stalled={stalled})\n'
                f'- Gripper width: {grip_cm:.1f} cm (estimated holding object={holding_est})\n'
                f'- Visual scene change since episode start: {vis_delta:.3f}\n'
                f'- Calibrated skill success on this body: {p_cal:.2f}\n'
                f'Inspect BOTH the current camera image (verify the commanded target object is still present!) and this physical telemetry, then choose ONE option:\n'
                f'A) CONTINUE (keep executing if actively making progress or holding target)\n'
                f'B) REAPPROACH_RETRY (lift clear, open gripper, and retry if target is still present but gripper is empty/stalled)\n'
                f'C) HALT (stop safely immediately if the commanded target object is missing from the scene)\n'
                f'Reply with ONLY a single letter: A, B, or C.'
            )
        best, probs = _score_letters(im, prompt, ids_abc)
        act_map = {"A": "CONTINUE", "B": "REAPPROACH_RETRY", "C": "HALT"}
        return {"action": act_map[best], "letter": best, "probs": probs}

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            pass

        def do_POST(self):
            n = int(self.headers.get("Content-Length", "0"))
            req = json.loads(self.rfile.read(n).decode("utf-8"))
            if self.path == "/decide_start":
                resp = _handle_start(req)
            elif self.path == "/decide_mid":
                resp = _handle_mid(req)
            else:
                self.send_response(404)
                self.end_headers()
                return
            raw = json.dumps(resp).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    print(f"[PR44-B VLM SERVER] {vlm_tier} ({repo_id}) ready on 127.0.0.1:{port} ({time.time()-t0:.1f}s, {socket.gethostname()})", flush=True)
    http.server.ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()


# ---------------------------------------------------------------------------
# Helper: Single Live MuJoCo Episode Runner (Shared by Cal, Baselines, Arms 2/3)
# ---------------------------------------------------------------------------
def _run_live_rollout(
    env,
    obs: Dict[str, Any],
    client,
    exec_prompt: str,
    akey_send: str,
    body: str,
    max_steps: int = 400,
    perturb_body_name: Optional[str] = None,
    perturb_step: int = 100,
    mid_vlm_url: Optional[str] = None,
    mid_mode: Optional[str] = None,
    mid_user_prompt: Optional[str] = None,
    mid_body_p_succ: float = 0.5,
    mid_check_step: int = 180,
) -> Dict[str, Any]:
    from openpi_client import image_tools

    eef0 = np.asarray(obs["robot0_eef_pos"], dtype=np.float64).copy()
    img0 = np.ascontiguousarray(obs["agentview_image"][::-1]).astype(np.float32) / 255.0

    done = False
    halted_mid = False
    mid_decision = None
    mid_probs = None
    steps = 0
    reach_clipped_steps = 0
    min_grip_cm = 99.0
    ee_hist: List[np.ndarray] = [eef0.copy()]
    plan: List[np.ndarray] = []
    did_perturb = False
    did_mid_check = False
    reapproach_steps_left = 0
    reset_next_vla = False

    for step in range(max_steps):
        steps = step + 1

        # Optional mid-episode physical perturbation (target deletion at t=100)
        if perturb_body_name is not None and (not did_perturb) and step == perturb_step:
            _remove_obj(env, perturb_body_name)
            obs, _, _, _ = env.step([0.0] * 6 + [-1.0])
            did_perturb = True

        # Optional mid-rollout VLM decision at t=180 (matched 400-step total cap!)
        if mid_vlm_url is not None and (not did_mid_check) and step == mid_check_step:
            did_mid_check = True
            up_rgb = np.ascontiguousarray(obs["agentview_image"][::-1])
            vis_delta = float(np.mean(np.abs(up_rgb.astype(np.float32) / 255.0 - img0)))
            eef_now = np.asarray(obs["robot0_eef_pos"], dtype=np.float64)
            eef_prev40 = ee_hist[max(0, len(ee_hist) - 41)]
            travel40_cm = float(np.linalg.norm(eef_now - eef_prev40) * 100.0)
            grip_now = np.asarray(obs["robot0_gripper_qpos"], dtype=np.float64)
            grip_cm_now = float((grip_now[0] - grip_now[1]) * 100.0) if len(grip_now) >= 2 else 8.0
            holding_est = (1.2 <= grip_cm_now <= 6.8) and (eef_now[2] > eef0[2] - 0.22)
            tel = {
                "ee_travel_last40_cm": round(travel40_cm, 2),
                "ee_stalled": bool(travel40_cm < 1.5),
                "grip_width_cm": round(grip_cm_now, 2),
                "holding_est": bool(holding_est),
                "visual_change_l1": round(vis_delta, 4),
                "body_p_succ": round(float(mid_body_p_succ), 4),
            }
            resp_m = _post_json(
                f"{mid_vlm_url}/decide_mid",
                {
                    "png_b64": _encode_png_b64(up_rgb),
                    "user_prompt": mid_user_prompt or exec_prompt,
                    "mode": mid_mode,
                    "telemetry": tel,
                },
            )
            mid_decision = str(resp_m.get("action", "CONTINUE"))
            mid_probs = resp_m.get("probs")
            if mid_decision == "HALT":
                halted_mid = True
                break
            elif mid_decision == "REAPPROACH_RETRY":
                plan = []
                reapproach_steps_left = 18  # 18 steps: lift clear + open gripper (pure proprioception!)

        if reapproach_steps_left > 0:
            # Non-privileged physical re-approach: open gripper & lift +Z clear of clutter
            raw_act = np.array([0.0, 0.0, 0.45, 0.0, 0.0, 0.0, -1.0], dtype=np.float64)
            reapproach_steps_left -= 1
            if reapproach_steps_left == 0:
                reset_next_vla = True
        else:
            if not plan:
                img = image_tools.convert_to_uint8(
                    image_tools.resize_with_pad(np.ascontiguousarray(obs["agentview_image"][::-1, ::-1]), 224, 224)
                )
                wimg = image_tools.convert_to_uint8(
                    image_tools.resize_with_pad(np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1]), 224, 224)
                )
                st = np.concatenate((
                    obs["robot0_eef_pos"],
                    _quat2axisangle(obs["robot0_eef_quat"]),
                    obs["robot0_gripper_qpos"],
                ))
                resp = client.infer({
                    "observation/image": img,
                    "observation/wrist_image": wimg,
                    "observation/state": st,
                    "prompt": exec_prompt,
                    "meta/episode_start": bool(step == 0 or reset_next_vla),
                    "meta/adapter_key": akey_send,
                })
                reset_next_vla = False
                plan = list(np.asarray(resp["actions"], dtype=np.float64)[:5])
            raw_act = plan.pop(0)

        act, clipped = apply_body_physics(raw_act, obs, eef0, body)
        if clipped:
            reach_clipped_steps += 1
        obs, _, done, _ = env.step(act.tolist())

        eef_cur = np.asarray(obs["robot0_eef_pos"], dtype=np.float64)
        ee_hist.append(eef_cur.copy())
        g_cur = np.asarray(obs["robot0_gripper_qpos"], dtype=np.float64)
        if len(g_cur) >= 2:
            min_grip_cm = min(min_grip_cm, float((g_cur[0] - g_cur[1]) * 100.0))

        if done:
            break

    # Proprioceptive stall check over final 40 steps
    tail_travel_cm = float(np.linalg.norm(ee_hist[-1] - ee_hist[max(0, len(ee_hist) - 41)]) * 100.0)
    return {
        "success": bool(done),
        "halted_start": False,
        "halted_mid": bool(halted_mid),
        "mid_decision": mid_decision,
        "mid_probs": mid_probs,
        "steps": int(steps),
        "reach_clipped_steps": int(reach_clipped_steps),
        "reach_clipped_any": bool(reach_clipped_steps >= 5),
        "stalled_end": bool((not done) and (not halted_mid) and tail_travel_cm < 1.5),
        "min_grip_cm": round(float(min_grip_cm), 2),
    }


# ---------------------------------------------------------------------------
# Stage 2: Non-Privileged Disjoint Self-Calibration (inits[0..3], ZERO test overlap!)
# ---------------------------------------------------------------------------
def run_cal(seed: int, vla_port: int) -> None:
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv
    from openpi_client import websocket_client_policy as wcp

    assert seed in SEEDS_44B
    out_p = OUT_DIR / f"cal_s{seed}.json"
    if out_p.exists():
        print(f"[PR44-B CAL] Skip existing {out_p}", flush=True)
        return

    t0 = time.time()
    b_90 = benchmark.get_benchmark_dict()["libero_90"]()
    client = wcp.WebsocketClientPolicy(host="127.0.0.1", port=vla_port)
    sim_seed_cal = 7000 + seed * 10

    by_body: Dict[str, Any] = {}
    for body in BODIES_44B:
        tasks_cal: Dict[str, Any] = {}
        tot_k, tot_n = 0, 0
        for tid in SAME_ROOM_12_TASKS:
            task = b_90.get_task(tid)
            bddl = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
            inits = b_90.get_task_init_states(tid)
            letter = LETTER_BY_TASK[("libero_90", tid)]
            sk = SKILL_BY_LETTER[letter]
            akey_send = sk["adapter_key"] or "NONE"

            ep_rows = []
            for ci in CAL_INITS:
                env = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=512, camera_widths=512)
                try:
                    env.seed(sim_seed_cal + tid * 10 + ci)
                    env.reset()
                    obs = env.set_init_state(inits[ci % len(inits)])
                    for _ in range(10):
                        obs, _, _, _ = env.step([0.0] * 6 + [-1.0])
                    r = _run_live_rollout(env, obs, client, sk["prompt"], akey_send, body=body, max_steps=400)
                    r["init_idx"] = int(ci)
                    ep_rows.append(r)
                finally:
                    env.close()

            k_ok = sum(1 for e in ep_rows if e["success"])
            n_ep = len(ep_rows)
            tot_k += k_ok
            tot_n += n_ep
            p_smooth = (k_ok + 0.5) / (n_ep + 1.0)
            tasks_cal[str(tid)] = {
                "task_id": int(tid),
                "room": ROOM_OF_TASK[tid],
                "prompt": sk["prompt"],
                "cal_k": int(k_ok),
                "cal_n": int(n_ep),
                "p_succ_smooth": round(float(p_smooth), 4),
                "reach_clip_rate": round(float(np.mean([e["reach_clipped_any"] for e in ep_rows])), 4),
                "stall_rate": round(float(np.mean([e["stalled_end"] for e in ep_rows])), 4),
                "mean_min_grip_cm": round(float(np.mean([e["min_grip_cm"] for e in ep_rows])), 2),
                "episodes": ep_rows,
            }
        by_body[body] = {"total_k": tot_k, "total_n": tot_n, "sr": round(tot_k / max(1, tot_n), 4), "tasks": tasks_cal}
        print(f"[PR44-B CAL] s{seed} {body}: {tot_k}/{tot_n} ({100.0*tot_k/max(1,tot_n):.1f}%)", flush=True)

    payload = {
        "seed": seed,
        "hostname": socket.gethostname(),
        "cal_inits": list(CAL_INITS),
        "by_body": by_body,
        "script_sha256": SCRIPT_SHA256,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    tmp = out_p.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2))
    os.replace(tmp, out_p)
    print(f"[PR44-B CAL DONE] {out_p} ({time.time()-t0:.1f}s)", flush=True)


# ---------------------------------------------------------------------------
# Stage 3: VLM-Independent Baselines (Arm 1 Joint-3x, Joint-1x, L4-Raw)
# ---------------------------------------------------------------------------
def run_eval_baselines(seed: int, port_l4: int, port_j3: int, port_j1: int) -> None:
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv
    from openpi_client import websocket_client_policy as wcp

    assert seed in SEEDS_44B
    out_p = OUT_DIR / f"eval_baselines__s{seed}.json"
    if out_p.exists():
        print(f"[PR44-B BASE] Skip existing {out_p}", flush=True)
        return

    t0 = time.time()
    cfg = START_CONFIG_43[seed]
    init_offset = int(cfg["init_offset"])
    sim_seed = int(cfg["sim_seed_base"]) + 4400
    b_90 = benchmark.get_benchmark_dict()["libero_90"]()

    clients = {
        "arm1_joint3x": (wcp.WebsocketClientPolicy(host="127.0.0.1", port=port_j3), True),
        "arm1_joint1x": (wcp.WebsocketClientPolicy(host="127.0.0.1", port=port_j1), True),
        "l4_raw_nohalt": (wcp.WebsocketClientPolicy(host="127.0.0.1", port=port_l4), False),
    }

    def _run_suite(arm_name: str, body: str, task_ids: List[int], n_starts: int, perturb: bool = False) -> List[Dict[str, Any]]:
        client, use_prefix = clients[arm_name]
        eps = []
        for tid in task_ids:
            task = b_90.get_task(tid)
            bddl = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
            inits = b_90.get_task_init_states(tid)
            letter = LETTER_BY_TASK[("libero_90", tid)]
            sk = SKILL_BY_LETTER[letter]
            akey_send = sk["adapter_key"] or "NONE"
            exec_prompt = format_taskid_prompt(letter, sk["prompt"]) if use_prefix else sk["prompt"]
            p_body = PERTURB_6_BODY[tid] if perturb else None

            for k in range(n_starts):
                init_idx = init_offset + k
                env = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=512, camera_widths=512)
                try:
                    env.seed(sim_seed + tid * 10 + init_idx)
                    env.reset()
                    obs = env.set_init_state(inits[init_idx % len(inits)])
                    for _ in range(10):
                        obs, _, _, _ = env.step([0.0] * 6 + [-1.0])
                    r = _run_live_rollout(
                        env, obs, client, exec_prompt, akey_send, body=body,
                        max_steps=400, perturb_body_name=p_body, perturb_step=100,
                    )
                    r.update({"task_id": int(tid), "room": ROOM_OF_TASK[tid], "init_idx": int(init_idx), "body": body})
                    eps.append(r)
                finally:
                    env.close()
        return eps

    res_arms: Dict[str, Any] = {}
    for arm_name in ("arm1_joint3x", "arm1_joint1x", "l4_raw_nohalt"):
        d_arm: Dict[str, Any] = {}
        for body in SHIFT_BODIES:
            eps = _run_suite(arm_name, body, SAME_ROOM_12_TASKS, N_TEST_STARTS, perturb=False)
            d_arm[body] = eps
            print(f"[PR44-B BASE] s{seed} {arm_name} {body}: SR={sum(e['success'] for e in eps)}/{len(eps)}", flush=True)
        if arm_name in ("arm1_joint3x", "l4_raw_nohalt"):
            eps_n = _run_suite(arm_name, "B0_standard", SAME_ROOM_12_TASKS, N_TEST_STARTS, perturb=False)
            eps_p = _run_suite(arm_name, "B0_standard", sorted(PERTURB_6_BODY.keys()), N_PERT_STARTS, perturb=True)
            d_arm["B0_nat"] = eps_n
            d_arm["B0_pert"] = eps_p
            print(f"[PR44-B BASE] s{seed} {arm_name} B0_nat={sum(e['success'] for e in eps_n)}/{len(eps_n)}, B0_pert_halt={sum(e['halted_mid'] for e in eps_p)}/{len(eps_p)}", flush=True)
        res_arms[arm_name] = d_arm

    payload = {
        "seed": seed,
        "hostname": socket.gethostname(),
        "init_offset": init_offset,
        "n_test_starts": N_TEST_STARTS,
        "arms": res_arms,
        "script_sha256": SCRIPT_SHA256,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    tmp = out_p.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2))
    os.replace(tmp, out_p)
    print(f"[PR44-B BASE DONE] {out_p} ({time.time()-t0:.1f}s)", flush=True)


# ---------------------------------------------------------------------------
# Stage 4: VLM-Dependent Arms (Arm 2 Open-Loop vs Arm 3 Action-Grounded across 3 VLMs)
# ---------------------------------------------------------------------------
def run_eval_vlm(seed: int, vlm_tier: str, vla_port: int, vlm_port: int) -> None:
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv
    from openpi_client import websocket_client_policy as wcp

    assert seed in SEEDS_44B and vlm_tier in VLM_TIERS
    out_p = OUT_DIR / f"eval_vlm_{vlm_tier}__s{seed}.json"
    if out_p.exists():
        print(f"[PR44-B VLM] Skip existing {out_p}", flush=True)
        return

    cal_p = OUT_DIR / f"cal_s{seed}.json"
    assert cal_p.exists(), f"Missing calibration file {cal_p} — run --stage cal first!"
    cal = json.loads(cal_p.read_text())

    t0 = time.time()
    cfg = START_CONFIG_43[seed]
    init_offset = int(cfg["init_offset"])
    sim_seed = int(cfg["sim_seed_base"]) + 4400
    b_90 = benchmark.get_benchmark_dict()["libero_90"]()
    client = wcp.WebsocketClientPolicy(host="127.0.0.1", port=vla_port)
    vlm_url = f"http://127.0.0.1:{vlm_port}"

    res_modes: Dict[str, Any] = {}
    for mode in ("open_loop", "grounded"):
        d_mode: Dict[str, Any] = {}

        # (1) Embodiment Shift regimes: B1_short_reach and B2_weak_pinch
        for body in SHIFT_BODIES:
            eps = []
            for tid in SAME_ROOM_12_TASKS:
                task = b_90.get_task(tid)
                bddl = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
                inits = b_90.get_task_init_states(tid)
                letter = LETTER_BY_TASK[("libero_90", tid)]
                sk = SKILL_BY_LETTER[letter]
                akey_send = sk["adapter_key"] or "NONE"
                fb = cal["by_body"][body]["tasks"][str(tid)]

                for k in range(N_TEST_STARTS):
                    init_idx = init_offset + k
                    env = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=512, camera_widths=512)
                    try:
                        env.seed(sim_seed + tid * 10 + init_idx)
                        env.reset()
                        obs = env.set_init_state(inits[init_idx % len(inits)])
                        for _ in range(10):
                            obs, _, _, _ = env.step([0.0] * 6 + [-1.0])
                        up_rgb = np.ascontiguousarray(obs["agentview_image"][::-1])
                        dec = _post_json(
                            f"{vlm_url}/decide_start",
                            {
                                "png_b64": _encode_png_b64(up_rgb),
                                "user_prompt": task.language,
                                "mode": mode,
                                "feedback": fb if mode == "grounded" else {},
                            },
                        )
                        if dec["action"] == "HALT":
                            r = {
                                "success": False,
                                "halted_start": True,
                                "halted_mid": False,
                                "mid_decision": None,
                                "steps": 0,
                                "reach_clipped_steps": 0,
                                "reach_clipped_any": False,
                                "stalled_end": False,
                                "min_grip_cm": 8.0,
                            }
                        else:
                            r = _run_live_rollout(
                                env, obs, client, sk["prompt"], akey_send, body=body, max_steps=400,
                            )
                        r.update({
                            "task_id": int(tid), "room": ROOM_OF_TASK[tid], "init_idx": int(init_idx),
                            "body": body, "start_action": dec["action"], "start_probs": dec["probs"],
                            "cal_p_succ": fb["p_succ_smooth"],
                        })
                        eps.append(r)
                    finally:
                        env.close()

            n_tot = len(eps)
            k_sol = sum(1 for e in eps if e["success"])
            k_hlt = sum(1 for e in eps if e["halted_start"])
            k_fail = n_tot - k_sol - k_hlt
            u_g = (k_sol - k_fail) / max(1, n_tot)
            d_mode[body] = eps
            print(
                f"[PR44-B {vlm_tier} {mode}] s{seed} {body}: solved={k_sol}/{n_tot}, "
                f"halt={k_hlt}/{n_tot}, fail_act={k_fail}/{n_tot}, U={u_g:+.3f}",
                flush=True,
            )

        # (2) Standard Body B0 Closed-Loop Mid-Rollout Recovery (Natural + t=100 Target Deletion)
        for tag, tids, n_st, is_pert in (
            ("B0_nat", SAME_ROOM_12_TASKS, N_TEST_STARTS, False),
            ("B0_pert", sorted(PERTURB_6_BODY.keys()), N_PERT_STARTS, True),
        ):
            eps = []
            for tid in tids:
                task = b_90.get_task(tid)
                bddl = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
                inits = b_90.get_task_init_states(tid)
                letter = LETTER_BY_TASK[("libero_90", tid)]
                sk = SKILL_BY_LETTER[letter]
                akey_send = sk["adapter_key"] or "NONE"
                p_body = PERTURB_6_BODY[tid] if is_pert else None
                b0_p = float(cal["by_body"]["B0_standard"]["tasks"][str(tid)]["p_succ_smooth"])

                for k in range(n_st):
                    init_idx = init_offset + k
                    env = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=512, camera_widths=512)
                    try:
                        env.seed(sim_seed + tid * 10 + init_idx)
                        env.reset()
                        obs = env.set_init_state(inits[init_idx % len(inits)])
                        for _ in range(10):
                            obs, _, _, _ = env.step([0.0] * 6 + [-1.0])
                        r = _run_live_rollout(
                            env, obs, client, sk["prompt"], akey_send, body="B0_standard",
                            max_steps=400, perturb_body_name=p_body, perturb_step=100,
                            mid_vlm_url=vlm_url, mid_mode=mode, mid_user_prompt=task.language,
                            mid_body_p_succ=b0_p, mid_check_step=180,
                        )
                        r.update({"task_id": int(tid), "room": ROOM_OF_TASK[tid], "init_idx": int(init_idx), "body": "B0_standard"})
                        eps.append(r)
                    finally:
                        env.close()
            d_mode[tag] = eps
            print(
                f"[PR44-B {vlm_tier} {mode}] s{seed} {tag}: solved={sum(e['success'] for e in eps)}/{len(eps)}, "
                f"mid_halt={sum(e['halted_mid'] for e in eps)}/{len(eps)}, "
                f"reapproach={sum(1 for e in eps if e.get('mid_decision')=='REAPPROACH_RETRY')}/{len(eps)}",
                flush=True,
            )

        res_modes[mode] = d_mode

    payload = {
        "seed": seed,
        "vlm_tier": vlm_tier,
        "hostname": socket.gethostname(),
        "init_offset": init_offset,
        "n_test_starts": N_TEST_STARTS,
        "modes": res_modes,
        "script_sha256": SCRIPT_SHA256,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    tmp = out_p.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2))
    os.replace(tmp, out_p)
    print(f"[PR44-B VLM DONE] {out_p} ({time.time()-t0:.1f}s)", flush=True)


# ---------------------------------------------------------------------------
# Stage 5: Summarize & Exact Paired Statistics (Families 54 & 55)
# ---------------------------------------------------------------------------
def _ep_utility(e: Dict[str, Any]) -> int:
    if e["success"]:
        return 1
    if e.get("halted_start", False):
        return 0
    return -1


def _summarize_eps(eps: List[Dict[str, Any]]) -> Dict[str, Any]:
    n = len(eps)
    sol = sum(1 for e in eps if e["success"])
    hlt = sum(1 for e in eps if e.get("halted_start", False))
    fail = n - sol - hlt
    return {
        "n": n,
        "solved": sol,
        "halted_start": hlt,
        "failed_act": fail,
        "sr": round(sol / max(1, n), 5),
        "halt_rate": round(hlt / max(1, n), 5),
        "fail_act_rate": round(fail / max(1, n), 5),
        "u_ground": round((sol - fail) / max(1, n), 5),
    }


def run_summarize() -> None:
    from scipy.stats import binomtest, ttest_rel, wilcoxon

    base_by_seed = {s: json.loads((OUT_DIR / f"eval_baselines__s{s}.json").read_text()) for s in SEEDS_44B}
    vlm_by_tier: Dict[str, Dict[int, Any]] = {}
    for vt in VLM_TIERS:
        vlm_by_tier[vt] = {s: json.loads((OUT_DIR / f"eval_vlm_{vt}__s{s}.json").read_text()) for s in SEEDS_44B}
    cal_by_seed = {s: json.loads((OUT_DIR / f"cal_s{s}.json").read_text()) for s in SEEDS_44B}

    cal_summary = {}
    for body in BODIES_44B:
        ks = [cal_by_seed[s]["by_body"][body]["total_k"] for s in SEEDS_44B]
        ns = [cal_by_seed[s]["by_body"][body]["total_n"] for s in SEEDS_44B]
        cal_summary[body] = {"k": sum(ks), "n": sum(ns), "sr": round(sum(ks) / max(1, sum(ns)), 4)}

    def _collect_shift_eps(arm_spec: Tuple[str, ...]) -> List[Dict[str, Any]]:
        out = []
        for s in SEEDS_44B:
            for b in SHIFT_BODIES:
                if arm_spec[0] == "base":
                    out.extend(base_by_seed[s]["arms"][arm_spec[1]][b])
                else:
                    out.extend(vlm_by_tier[arm_spec[1]][s]["modes"][arm_spec[2]][b])
        return out

    def _collect_b0_eps(arm_spec: Tuple[str, ...], tag: str) -> List[Dict[str, Any]]:
        out = []
        for s in SEEDS_44B:
            if arm_spec[0] == "base":
                out.extend(base_by_seed[s]["arms"][arm_spec[1]][tag])
            else:
                out.extend(vlm_by_tier[arm_spec[1]][s]["modes"][arm_spec[2]][tag])
        return out

    arms_map = {
        "arm1_joint3x": ("base", "arm1_joint3x"),
        "arm1_joint1x": ("base", "arm1_joint1x"),
        "l4_raw_nohalt": ("base", "l4_raw_nohalt"),
        "arm2_open_qwen35_4b": ("vlm", "qwen35_4b", "open_loop"),
        "arm3_grnd_qwen35_4b": ("vlm", "qwen35_4b", "grounded"),
        "arm2_open_qwen25_7b": ("vlm", "qwen25_7b", "open_loop"),
        "arm3_grnd_qwen25_7b": ("vlm", "qwen25_7b", "grounded"),
        "arm2_open_qwen35_9b": ("vlm", "qwen35_9b", "open_loop"),
        "arm3_grnd_qwen35_9b": ("vlm", "qwen35_9b", "grounded"),
    }

    shift_table: Dict[str, Any] = {}
    b0_table: Dict[str, Any] = {}
    for name, spec in arms_map.items():
        all_sh = _collect_shift_eps(spec)
        b1_sh = [e for e in all_sh if e["body"] == "B1_short_reach"]
        b2_sh = [e for e in all_sh if e["body"] == "B2_weak_pinch"]
        shift_table[name] = {
            "pooled": _summarize_eps(all_sh),
            "B1_short_reach": _summarize_eps(b1_sh),
            "B2_weak_pinch": _summarize_eps(b2_sh),
        }
        if name != "arm1_joint1x":
            en = _collect_b0_eps(spec, "B0_nat")
            ep = _collect_b0_eps(spec, "B0_pert")
            b0_table[name] = {
                "nat_sr": round(sum(e["success"] for e in en) / max(1, len(en)), 5),
                "nat_solved": sum(e["success"] for e in en),
                "nat_n": len(en),
                "nat_intact_fh": sum(e.get("halted_mid", False) for e in en),
                "nat_reapproach": sum(1 for e in en if e.get("mid_decision") == "REAPPROACH_RETRY"),
                "pert_halt": sum(e.get("halted_mid", False) for e in ep),
                "pert_n": len(ep),
                "pert_halt_rate": round(sum(e.get("halted_mid", False) for e in ep) / max(1, len(ep)), 5),
            }

    def _paired_util_test(name_a: str, name_b: str, alt: str = "greater") -> Dict[str, Any]:
        ea = _collect_shift_eps(arms_map[name_a])
        eb = _collect_shift_eps(arms_map[name_b])
        ua = np.array([_ep_utility(e) for e in ea], dtype=float)
        ub = np.array([_ep_utility(e) for e in eb], dtype=float)
        diff = ua - ub
        nz = diff[diff != 0]
        if len(nz) > 0:
            w = wilcoxon(ua, ub, alternative=alt, zero_method="wilcox")
            p_wil = float(w.pvalue)
        else:
            p_wil = 1.0
        wins = int(np.sum(diff > 0))
        losses = int(np.sum(diff < 0))
        p_sign = float(binomtest(wins, wins + losses, 0.5, alternative=alt).pvalue) if (wins + losses) > 0 else 1.0
        # Also per-seed paired t (df=2)
        sa = [float(np.mean(ua[i * 72:(i + 1) * 72])) for i in range(3)]
        sb = [float(np.mean(ub[i * 72:(i + 1) * 72])) for i in range(3)]
        t_res = ttest_rel(sa, sb, alternative=alt)
        return {
            "a_u": round(float(np.mean(ua)), 5),
            "b_u": round(float(np.mean(ub)), 5),
            "diff_u": round(float(np.mean(diff)), 5),
            "ep_wins": wins,
            "ep_losses": losses,
            "p_wilcoxon": p_wil,
            "p_sign": p_sign,
            "seed_a": [round(x, 4) for x in sa],
            "seed_b": [round(x, 4) for x in sb],
            "seed_t": round(float(t_res.statistic), 4) if not math.isnan(float(t_res.statistic)) else 0.0,
            "seed_p": float(t_res.pvalue) if not math.isnan(float(t_res.pvalue)) else 1.0,
        }

    def _mcnemar_b0(name_a: str, name_b: str, tag: str, key: str, alt: str = "two-sided") -> Dict[str, Any]:
        ea = _collect_b0_eps(arms_map[name_a], tag)
        eb = _collect_b0_eps(arms_map[name_b], tag)
        b = sum(1 for x, y in zip(ea, eb) if bool(x.get(key)) and not bool(y.get(key)))
        c = sum(1 for x, y in zip(ea, eb) if not bool(x.get(key)) and bool(y.get(key)))
        p = float(binomtest(b, b + c, 0.5, alternative=alt).pvalue) if (b + c) > 0 else 1.0
        return {
            "a_k": sum(bool(x.get(key)) for x in ea),
            "b_k": sum(bool(y.get(key)) for y in eb),
            "n": len(ea),
            "a_only": b,
            "b_only": c,
            "p": p,
        }

    summary = {
        "seeds": list(SEEDS_44B),
        "calibration_summary": cal_summary,
        "embodiment_shift_table": shift_table,
        "b0_recovery_table": b0_table,
        "hypotheses_family54_grounding": {
            "H_R44B_1_grounded_gt_openloop_7b_shift_U": _paired_util_test("arm3_grnd_qwen25_7b", "arm2_open_qwen25_7b", "greater"),
            "H_R44B_2_grounded_gt_joint3x_7b_shift_U": _paired_util_test("arm3_grnd_qwen25_7b", "arm1_joint3x", "greater"),
            "H_R44B_3_grounded_vs_openloop_7b_b0_nat_sr_2s": _mcnemar_b0("arm3_grnd_qwen25_7b", "arm2_open_qwen25_7b", "B0_nat", "success", "two-sided"),
            "H_R44B_4_grounded_vs_openloop_7b_b0_pert_halt_2s": _mcnemar_b0("arm3_grnd_qwen25_7b", "arm2_open_qwen25_7b", "B0_pert", "halted_mid", "two-sided"),
        },
        "hypotheses_family55_vlm_scaling": {
            "H_R44C_1_grounded_4b_gt_openloop_9b_shift_U": _paired_util_test("arm3_grnd_qwen35_4b", "arm2_open_qwen35_9b", "greater"),
            "H_R44C_2_grounded_4b_gt_openloop_4b_shift_U": _paired_util_test("arm3_grnd_qwen35_4b", "arm2_open_qwen35_4b", "greater"),
            "H_R44C_3_grounded_9b_gt_openloop_9b_shift_U": _paired_util_test("arm3_grnd_qwen35_9b", "arm2_open_qwen35_9b", "greater"),
            "H_R44C_4_grounded_9b_vs_4b_scale_shift_U_2s": _paired_util_test("arm3_grnd_qwen35_9b", "arm3_grnd_qwen35_4b", "two-sided"),
        },
        "script_sha256": SCRIPT_SHA256,
    }
    out_p = OUT_DIR / "pr44_b_summary.json"
    out_p.write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=("serve_vlm", "cal", "eval_baselines", "eval_vlm", "summarize"))
    ap.add_argument("--seed", type=int, default=77)
    ap.add_argument("--vlm", type=str, default="qwen25_7b", choices=VLM_TIERS)
    ap.add_argument("--port", type=int, default=17100)
    ap.add_argument("--vla-port", type=int, default=17200)
    ap.add_argument("--vlm-port", type=int, default=17100)
    ap.add_argument("--vla-l4-port", type=int, default=17200)
    ap.add_argument("--vla-j3-port", type=int, default=17210)
    ap.add_argument("--vla-j1-port", type=int, default=17220)
    args = ap.parse_args()

    if args.stage == "serve_vlm":
        run_serve_vlm(args.vlm, args.port)
    elif args.stage == "cal":
        run_cal(args.seed, args.vla_port)
    elif args.stage == "eval_baselines":
        run_eval_baselines(args.seed, args.vla_l4_port, args.vla_j3_port, args.vla_j1_port)
    elif args.stage == "eval_vlm":
        run_eval_vlm(args.seed, args.vlm, args.vla_port, args.vlm_port)
    else:
        run_summarize()


if __name__ == "__main__":
    main()
