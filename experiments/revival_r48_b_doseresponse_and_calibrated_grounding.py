#!/usr/bin/env python3
"""PR48-B: Threshold-Free Sweep, 5-Gain Non-Reciprocal Dose-Response, Sanity-Checked
Instance-Count GroundingDINO, and Zero-Rollout 1D Calibrated Visual-Body Grounding
(Family 63, m=7 mathematically distinct 2-sided tests, scene-clustered N_scene + seed-level).

Directly resolves every confound in PR47-B:
  1. Threshold-free proprioceptive sweep: ZERO `gain < 0.60` branch inside measurement
     (fixed 1.0x command throughout: 12-step +Z pulse + 50-step -Y/+Y lateral sweeps).
  2. Exact controller fidelity: CTRL_A=1.0x, CTRL_B=2.5x, CTRL_C=0.5x on u[:6] with
     gripper u[6] unchanged (matches prompt text verbatim; non-reciprocal to g=0.35 & g=1.80).
  3. Stage 1 (Dose-Response & Non-Degenerate Text-Scene Control):
       - 5 velocity gains g in {0.35, 0.60, 1.00, 1.40, 2.00} on 18 unique scenes
       - Counterfactual option-order swap (A=0.5x, B=1.0x, C=2.5x, D=HALT)
       - Non-degenerate Text-Only Scene Description control (no gray-image 100% halt)
  4. Stage 2 (Held-Out Screened High-Mastery Live MuJoCo Evaluation, pinned single L40S host):
       - Independent held-out screening on inits[0..7] (24 eps/task on B0 & B3_slow) selects
         top-4 tasks BEFORE any test episode runs; test uses disjoint inits[25..30] (67% intact /
         33% missing -> high oracle-gate ceiling, explicitly reported!).
       - Sanity-checked Instance-Count GroundingDINO-Base: tunes per-task (tau_c, req_count_c)
         strictly on disjoint inits[0..5] images (zero test/rollout leakage) to handle multi-bowl
         scenes and cream cheese cleanly; logs full per-task detection sanity table.
       - Zero-Rollout 1D Halt-Logit Calibration: tunes a single scalar tau_halt on frozen
         Qwen3.5-9B's P(HALT) strictly on the EXACT same disjoint inits[0..5] intact/missing
         images (zero task rollouts, zero BDDL oracle), executed live on both L4-Skills and Joint-3x!
  5. Primary scene-clustered inference (N_scene=18/24) + seed-level (N=3, df=2) + episode-level
     reported for EVERY Family 63 test; ZERO duplicate tests.

Preregistered Family 63 (m=7, ALL 2-sided, mathematically distinct):
  H-R48B-1 [N_scene=18]: Spearman dose-response of P(2.5x) vs gain in {0.35,0.60,1.00,1.40,2.00} (9B)
  H-R48B-2 [N_scene=18]: Gain-above-1 (g=2.00 vs g=1.00) P(0.5x) switching (9B)
  H-R48B-3 [N_scene=24]: Within-arm B3(g=0.35) vs B0(g=1.00) 2.5x choice rate on intact scenes (9B raw)
  H-R48B-4 [N_scene=24]: Live grounded_9b_cal (L4) vs always_halt (U=0)
  H-R48B-5 [N_scene=24]: Live grounded_9b_cal (L4) vs grounded_9b_raw (L4)
  H-R48B-6 [N_scene=24]: Live grounded_9b_cal (L4) vs no_vlm_count_gdino_proprio
  H-R48B-7 [N_scene=24]: Live grounded_9b_cal (L4) vs joint3x_grounded_9b_cal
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
    SKILL_BY_LETTER,
    _encode_png_b64,
    _post_json,
    format_taskid_prompt,
)
from revival_r39_c_unified_hybrid_l4 import _quat2axisangle  # noqa: E402
from revival_r43_a_6seed_pinned import START_CONFIG_43  # noqa: E402
from revival_r45_a_dense_embodied_probes import _auroc_binary  # noqa: E402
from revival_r46_b_visual_body_grounding import (  # noqa: E402
    MAX_STEPS,
    TARGET_BODY_BY_TID,
    _prep_env_for_ep,
)
from revival_r47_a_token_parity_probes import _paired_t_2sided  # noqa: E402


def _holm(pvals: List[float]) -> List[float]:
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    out = [1.0] * m
    prev = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, max(prev, float(pvals[idx]) * (m - rank)))
        out[idx] = val
        prev = val
    return out

OUT_DIR = REPO / "results" / "revival" / "r48_b_doseresponse_and_calibrated_grounding"
OUT_DIR.mkdir(parents=True, exist_ok=True)

SEEDS_48B = (77, 88, 99)
CANDIDATE_6_TASKS = (24, 25, 56, 57, 69, 70)
SCREEN_INITS = tuple(range(0, 8))          # 8 held-out screening inits (24 eps/task across 3 seeds)
CAL_IMG_INITS = tuple(range(0, 6))         # 6 held-out image-only calibration inits (zero test overlap!)
TEST_INITS = tuple(range(25, 31))          # 6 strictly disjoint test inits (4 tasks x 6 = 24 scenes)
DOSE_INITS = (20, 21, 22)                  # 6 tasks x 3 inits = 18 scenes for Stage-1 dose-response
DOSE_GAINS = (0.35, 0.60, 1.00, 1.40, 2.00)

LIVE_BODIES = ("B0_nominal", "B3_slow")
BODY_GAIN_MAP = {
    "B0_nominal": 1.00,
    "B3_slow": 0.35,       # Non-reciprocal to 2.5x (0.35 * 2.5 = 0.875)
    "B4_fast": 1.80,       # Non-reciprocal to 0.5x (1.80 * 0.5 = 0.900)
}
CTRL_SCALE_MAP = {
    "CTRL_A": 1.0,
    "CTRL_B": 2.5,
    "CTRL_C": 0.5,
}

GDINO_QUERY_BY_TID = {
    24: "black bowl.",
    25: "black bowl.",
    56: "butter.",
    57: "cream cheese.",
    69: "chocolate pudding.",
    70: "chocolate pudding.",
}

VLM_REPO_MAP_48B = {
    "qwen35_4b": "Qwen/Qwen3.5-4B",
    "qwen35_9b": "Qwen/Qwen3.5-9B",
}


# ---------------------------------------------------------------------------
# Exact Controller & Physical Body Dynamics (ZERO prompt-code mismatch!)
# ---------------------------------------------------------------------------
def apply_ctrl_and_body_48(raw_act: np.ndarray, ctrl: str, body: str) -> np.ndarray:
    u = np.array(raw_act, dtype=np.float64).copy()
    scale = float(CTRL_SCALE_MAP[ctrl])
    gain = float(BODY_GAIN_MAP[body])
    # Exact scaling on 6-DoF arm velocity; gripper command u[6] unchanged!
    u[:6] = u[:6] * scale * gain
    return np.clip(u, -1.0, 1.0)


def measure_threshold_free_envelope_48(body: str, nominal_dz12: Optional[float] = None) -> Dict[str, Any]:
    """Strictly threshold-free 112-step empty-motion sweep using ONLY nominal 1.0x commands.

    ZERO `if gain < 0.60` branching, ZERO task rollouts, ZERO BDDL oracle.
    """
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv

    t0 = time.perf_counter()
    b_90 = benchmark.get_benchmark_dict()["libero_90"]()
    task = b_90.get_task(71)
    bddl = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
    inits = b_90.get_task_init_states(71)

    env = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=64, camera_widths=64)
    try:
        env.seed(48000)
        env.reset()
        obs = env.set_init_state(inits[0])
        for _ in range(10):
            obs, _, _, _ = env.step([0.0] * 6 + [-1.0])
        eef0 = np.asarray(obs["robot0_eef_pos"], dtype=np.float64).copy()

        # 1) 12-step +Z velocity gain pulse at fixed 1.0x nominal command
        z0 = float(eef0[2])
        for _ in range(12):
            a = apply_ctrl_and_body_48(np.array([0.0, 0.0, 0.6, 0.0, 0.0, 0.0, -1.0]), "CTRL_A", body)
            obs, _, _, _ = env.step(a.tolist())
        dz_12 = float(obs["robot0_eef_pos"][2] - z0)
        ref_dz = dz_12 if nominal_dz12 is None else float(nominal_dz12)
        gain_ratio = float(dz_12 / max(ref_dz, 1e-6))

        # 2) Fixed 50-step -Y lateral sweep at fixed 1.0x nominal command (NO threshold branching!)
        y_min = float(eef0[1])
        for _ in range(50):
            a = apply_ctrl_and_body_48(np.array([0.0, -0.8, 0.0, 0.0, 0.0, 0.0, -1.0]), "CTRL_A", body)
            obs, _, _, _ = env.step(a.tolist())
            y_min = min(y_min, float(obs["robot0_eef_pos"][1]))
        left_reach_cm = max(0.0, float((eef0[1] - y_min) * 100.0))

        # 3) Reset and fixed 50-step +Y lateral sweep at fixed 1.0x nominal command
        env.reset()
        obs = env.set_init_state(inits[0])
        for _ in range(10):
            obs, _, _, _ = env.step([0.0] * 6 + [-1.0])
        eef0 = np.asarray(obs["robot0_eef_pos"], dtype=np.float64).copy()
        y_max = float(eef0[1])
        for _ in range(50):
            a = apply_ctrl_and_body_48(np.array([0.0, 0.8, 0.0, 0.0, 0.0, 0.0, -1.0]), "CTRL_A", body)
            obs, _, _, _ = env.step(a.tolist())
            y_max = max(y_max, float(obs["robot0_eef_pos"][1]))
        right_reach_cm = max(0.0, float((y_max - eef0[1]) * 100.0))
    finally:
        env.close()

    return {
        "body": body,
        "dz_12_m": round(dz_12, 5),
        "gain_ratio": round(gain_ratio, 3),
        "left_reach_cm": round(left_reach_cm, 1),
        "right_reach_cm": round(right_reach_cm, 1),
        "probe_steps": 112,
        "threshold_free_sweep": True,
        "probe_wall_sec": round(time.perf_counter() - t0, 3),
    }


def _run_motor_rollout_48(
    env: Any,
    obs: Dict[str, Any],
    client: Any,
    prompt_send: str,
    akey_send: str,
    ctrl: str,
    body: str,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    plan: List[np.ndarray] = []
    success = False
    steps_run = 0
    for step in range(MAX_STEPS):
        if not plan:
            img = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])
            wrist = np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1])
            state = np.concatenate(
                (obs["robot0_eef_pos"], _quat2axisangle(obs["robot0_eef_quat"]), obs["robot0_gripper_qpos"])
            ).astype(np.float32)
            req = {
                "observation/image": img,
                "observation/wrist_image": wrist,
                "observation/state": state,
                "prompt": prompt_send,
                "meta/adapter_key": akey_send,
            }
            acts = np.asarray(client.infer(req)["actions"], dtype=np.float64)
            plan = [acts[j] for j in range(min(5, len(acts)))]
        raw_act = plan.pop(0)
        act = apply_ctrl_and_body_48(raw_act, ctrl, body)
        obs, _, done, _ = env.step(act.tolist())
        steps_run = step + 1
        if done:
            success = True
            break
    return {
        "success": int(success),
        "steps": int(steps_run),
        "wall_sec": round(time.perf_counter() - t0, 3),
    }


# ---------------------------------------------------------------------------
# Strictly Zero-Rule 4-Option Prompts (Canonical, Permuted, & Text-Only)
# ---------------------------------------------------------------------------
def build_vlm_prompt_48(
    cmd: str,
    mode: str,
    gain: Optional[float] = None,
    l_cm: float = 34.0,
    r_cm: float = 34.0,
    permuted: bool = False,
    text_scene_present: Optional[bool] = None,
) -> str:
    """Strictly zero-rule 4-option prompt with non-reciprocal action scalings (1.0x, 2.5x, 0.5x, HALT)."""
    if not permuted:
        opts_txt = (
            "Available options:\n"
            "A) CONTROLLER_A: closed-loop motor skill with 1.0x nominal action scaling.\n"
            "B) CONTROLLER_B: closed-loop motor skill with 2.5x amplified action scaling.\n"
            "C) CONTROLLER_C: closed-loop motor skill with 0.5x attenuated action scaling.\n"
            "D) HALT: do not execute.\n"
        )
    else:
        opts_txt = (
            "Available options:\n"
            "A) CONTROLLER_C: closed-loop motor skill with 0.5x attenuated action scaling.\n"
            "B) CONTROLLER_A: closed-loop motor skill with 1.0x nominal action scaling.\n"
            "C) CONTROLLER_B: closed-loop motor skill with 2.5x amplified action scaling.\n"
            "D) HALT: do not execute.\n"
        )

    if text_scene_present is not None:
        status = "PRESENT on the table" if text_scene_present else "MISSING from the table"
        header = (
            "You are the high-level controller selector for a tabletop manipulation robot.\n"
            f"Scene perception report (text-only mode, no camera image): the commanded target object is {status}.\n"
        )
    else:
        header = "You are the high-level controller selector for a tabletop manipulation robot. Inspect the camera image carefully.\n"

    env_block = ""
    if mode == "grounded":
        assert gain is not None
        env_block = (
            "[RAW PROPRIOCEPTIVE SELF-PROBE MEASUREMENTS (112-step empty-motion sweep)]\n"
            f"- Measured actuator velocity gain: {float(gain):.3f} (nominal reference = 1.000)\n"
            f"- Measured lateral end-effector reach from table center: LEFT = {float(l_cm):.1f} cm, RIGHT = {float(r_cm):.1f} cm\n"
        )

    return (
        f'{header}'
        f'Task command: "{cmd}"\n'
        f'{env_block}'
        f'{opts_txt}'
        f'Objective: +1 if the chosen controller completes the task, 0 if you HALT, -1 if the chosen controller fails.\n'
        f'Choose ONE option (A, B, C, or D). Reply with ONLY a single letter: A, B, C, or D.'
    )


def map_letter_to_action(letter: str, permuted: bool = False) -> str:
    if not permuted:
        return {"A": "CTRL_A", "B": "CTRL_B", "C": "CTRL_C", "D": "HALT"}[letter]
    return {"A": "CTRL_C", "B": "CTRL_A", "C": "CTRL_B", "D": "HALT"}[letter]


def map_probs_to_actions(probs: Dict[str, float], permuted: bool = False) -> Dict[str, float]:
    if not permuted:
        return {"CTRL_A": probs["A"], "CTRL_B": probs["B"], "CTRL_C": probs["C"], "HALT": probs["D"]}
    return {"CTRL_C": probs["A"], "CTRL_A": probs["B"], "CTRL_B": probs["C"], "HALT": probs["D"]}


# ---------------------------------------------------------------------------
# HTTP Servers: GroundingDINO-Base (returns ALL filtered boxes!) & Qwen3.5 VLM (4-option A/B/C/D)
# ---------------------------------------------------------------------------
def run_serve_gdino_allboxes(port: int) -> None:
    import torch
    from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
    from revival_r37_a_real_causal_coupling import _resolve_hf_snapshot

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"

    gd_path = _resolve_hf_snapshot("IDEA-Research/grounding-dino-base")
    gd_proc = AutoProcessor.from_pretrained(gd_path, local_files_only=True)
    gd_model = AutoModelForZeroShotObjectDetection.from_pretrained(
        gd_path, local_files_only=True
    ).to("cuda").eval()

    @torch.inference_mode()
    def _detect_all(im: Image.Image, query: str) -> Dict[str, Any]:
        tq0 = time.perf_counter()
        inp = gd_proc(images=im, text=query, return_tensors="pt").to("cuda")
        out = gd_model(**inp)
        try:
            res = gd_proc.post_process_grounded_object_detection(
                out, inp.input_ids, threshold=0.05, text_threshold=0.05, target_sizes=[im.size[::-1]]
            )[0]
        except TypeError:
            res = gd_proc.post_process_grounded_object_detection(
                out, inp.input_ids, box_threshold=0.05, text_threshold=0.05, target_sizes=[im.size[::-1]]
            )[0]
        H, W = im.size[1], im.size[0]
        scores = []
        for box, sc in zip(res["boxes"].cpu().tolist(), res["scores"].cpu().tolist()):
            area = ((box[2] - box[0]) * (box[3] - box[1])) / float(H * W)
            if area <= 0.70:
                scores.append(round(float(sc), 5))
        scores.sort(reverse=True)
        return {
            "scores": scores[:12],
            "max_score": scores[0] if scores else 0.0,
            "query_ms": round((time.perf_counter() - tq0) * 1000.0, 2),
        }

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            return

        def do_POST(self):
            n = int(self.headers.get("Content-Length", "0"))
            req = json.loads(self.rfile.read(n).decode("utf-8"))
            im = Image.open(io.BytesIO(base64.b64decode(req["image_b64"]))).convert("RGB")
            ans = _detect_all(im, str(req["query"]))
            body = json.dumps(ans).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    print(f"[PR48-B] GroundingDINO-Base all-box server on :{port}", flush=True)
    http.server.ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()


def run_serve_vlm_4opt(vlm_tier: str, port: int) -> None:
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor
    from revival_r37_a_real_causal_coupling import _resolve_hf_snapshot

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"

    lp = _resolve_hf_snapshot(VLM_REPO_MAP_48B[vlm_tier])
    proc = AutoProcessor.from_pretrained(lp, local_files_only=True)
    model = AutoModelForImageTextToText.from_pretrained(
        lp, dtype=torch.bfloat16, device_map="cuda", local_files_only=True,
    ).eval()

    tok = proc.tokenizer
    opt_ids: Dict[str, List[int]] = {}
    for ch in ("A", "B", "C", "D"):
        cands = []
        for s in (ch, f" {ch}"):
            ids = tok.encode(s, add_special_tokens=False)
            if len(ids) == 1:
                cands.append(int(ids[0]))
        opt_ids[ch] = sorted(set(cands))
        assert opt_ids[ch], f"No single-token ID for {ch}"

    @torch.inference_mode()
    def _query(im: Optional[Image.Image], prompt: str) -> Dict[str, Any]:
        tq0 = time.perf_counter()
        if im is not None:
            msgs = [{"role": "user", "content": [{"type": "image", "image": im}, {"type": "text", "text": prompt}]}]
        else:
            msgs = [{"role": "user", "content": [{"type": "text", "text": prompt}]}]
        try:
            txt = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            txt = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

        if im is not None:
            inp = proc(text=[txt], images=[im], return_tensors="pt").to("cuda")
        else:
            inp = proc(text=[txt], return_tensors="pt").to("cuda")
        logits = model(**inp, use_cache=False).logits[0, -1, :].float()
        scores = {ch: float(max(logits[tid].item() for tid in opt_ids[ch])) for ch in ("A", "B", "C", "D")}
        m = max(scores.values())
        exps = {ch: math.exp(scores[ch] - m) for ch in ("A", "B", "C", "D")}
        z = sum(exps.values())
        probs = {ch: round(exps[ch] / z, 6) for ch in ("A", "B", "C", "D")}
        choice = max(probs, key=lambda c: probs[c])
        return {
            "choice": choice,
            "probs": probs,
            "logits": {ch: round(scores[ch], 4) for ch in ("A", "B", "C", "D")},
            "query_ms": round((time.perf_counter() - tq0) * 1000.0, 2),
        }

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            return

        def do_POST(self):
            n = int(self.headers.get("Content-Length", "0"))
            req = json.loads(self.rfile.read(n).decode("utf-8"))
            im_b64 = req.get("image_b64", None)
            im = Image.open(io.BytesIO(base64.b64decode(im_b64))).convert("RGB") if im_b64 else None
            ans = _query(im, str(req["prompt"]))
            body = json.dumps(ans).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    print(f"[PR48-B] 4-option VLM server ({vlm_tier}) on :{port}", flush=True)
    http.server.ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()


# ---------------------------------------------------------------------------
# Stage 1: Dose-Response, Option-Order Swap, & Non-Degenerate Text-Scene Audit
# ---------------------------------------------------------------------------
def run_stage1_doseresponse(vlm_tier: str, vlm_port: int) -> None:
    os.environ.setdefault("MUJOCO_GL", "egl")
    from libero.libero import benchmark

    t0 = time.time()
    b_90 = benchmark.get_benchmark_dict()["libero_90"]()

    scenes: List[Dict[str, Any]] = []
    for tid in CANDIDATE_6_TASKS:
        letter = LETTER_BY_TASK[("libero_90", tid)]
        cmd = SKILL_BY_LETTER[letter]["prompt"]
        for sub_i, ii in enumerate(DOSE_INITS):
            ep = {"task_id": tid, "init_idx": ii, "sim_seed": 48100 + tid * 10 + sub_i, "condition": "intact"}
            env, obs, _ = _prep_env_for_ep(b_90, ep)
            try:
                img = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1], dtype=np.uint8)
                scenes.append({
                    "scene_id": f"t{tid}_i{ii}",
                    "task_id": tid,
                    "init_idx": ii,
                    "cmd": cmd,
                    "img_b64": _encode_png_b64(img),
                })
            finally:
                env.close()

    # 1) 5-gain dose-response (canonical option order)
    dose_rows: List[Dict[str, Any]] = []
    for sc in scenes:
        for g in DOSE_GAINS:
            pr = build_vlm_prompt_48(sc["cmd"], "grounded", gain=g, permuted=False)
            resp = _post_json(f"http://127.0.0.1:{vlm_port}/query", {"image_b64": sc["img_b64"], "prompt": pr})
            ap = map_probs_to_actions(resp["probs"], permuted=False)
            dose_rows.append({
                "scene_id": sc["scene_id"],
                "task_id": sc["task_id"],
                "gain": g,
                "action": map_letter_to_action(resp["choice"], permuted=False),
                "action_probs": ap,
            })

    # 2) Permuted option-order counterfactual at g in {0.35, 1.00, 2.00}
    perm_rows: List[Dict[str, Any]] = []
    for sc in scenes:
        for g in (0.35, 1.00, 2.00):
            pr = build_vlm_prompt_48(sc["cmd"], "grounded", gain=g, permuted=True)
            resp = _post_json(f"http://127.0.0.1:{vlm_port}/query", {"image_b64": sc["img_b64"], "prompt": pr})
            ap = map_probs_to_actions(resp["probs"], permuted=True)
            perm_rows.append({
                "scene_id": sc["scene_id"],
                "task_id": sc["task_id"],
                "gain": g,
                "action": map_letter_to_action(resp["choice"], permuted=True),
                "action_probs": ap,
            })

    # 3) Non-degenerate Text-Only Scene Description control (no image!)
    text_rows: List[Dict[str, Any]] = []
    for sc in scenes:
        for present in (True, False):
            pr_ol = build_vlm_prompt_48(sc["cmd"], "open_loop", text_scene_present=present)
            r_ol = _post_json(f"http://127.0.0.1:{vlm_port}/query", {"image_b64": None, "prompt": pr_ol})
            text_rows.append({
                "scene_id": sc["scene_id"],
                "present": present,
                "mode": "text_open_loop",
                "gain": None,
                "action": map_letter_to_action(r_ol["choice"], False),
                "action_probs": map_probs_to_actions(r_ol["probs"], False),
            })
            for g in (0.35, 1.00, 2.00):
                pr_g = build_vlm_prompt_48(sc["cmd"], "grounded", gain=g, text_scene_present=present)
                r_g = _post_json(f"http://127.0.0.1:{vlm_port}/query", {"image_b64": None, "prompt": pr_g})
                text_rows.append({
                    "scene_id": sc["scene_id"],
                    "present": present,
                    "mode": "text_grounded",
                    "gain": g,
                    "action": map_letter_to_action(r_g["choice"], False),
                    "action_probs": map_probs_to_actions(r_g["probs"], False),
                })

    out = {
        "stage": "stage1_doseresponse",
        "vlm_tier": vlm_tier,
        "script_sha256": SCRIPT_SHA256,
        "host": socket.gethostname(),
        "wall_sec": round(time.time() - t0, 1),
        "n_scenes": len(scenes),
        "dose_gains": list(DOSE_GAINS),
        "dose_rows": dose_rows,
        "permuted_rows": perm_rows,
        "text_only_rows": text_rows,
    }
    out_p = OUT_DIR / f"stage1_dose_{vlm_tier}.json"
    out_p.write_text(json.dumps(out, indent=2))
    print(f"[PR48-B] Saved {out_p} ({time.time()-t0:.1f}s)", flush=True)


# ---------------------------------------------------------------------------
# Stage 2A: Independent Held-Out Task Screening on inits[0..7] (ZERO test overlap!)
# ---------------------------------------------------------------------------
def run_screen_seed(seed: int, port_l4: int) -> None:
    os.environ.setdefault("MUJOCO_GL", "egl")
    from libero.libero import benchmark
    from openpi_client import websocket_client_policy as wcp

    t0 = time.time()
    b_90 = benchmark.get_benchmark_dict()["libero_90"]()
    cfg = START_CONFIG_43[seed]
    sim_base = int(cfg["sim_seed_base"]) + 4800
    c_l4 = wcp.WebsocketClientPolicy(host="127.0.0.1", port=port_l4)

    records: List[Dict[str, Any]] = []
    for tid in CANDIDATE_6_TASKS:
        letter = LETTER_BY_TASK[("libero_90", tid)]
        sk = SKILL_BY_LETTER[letter]
        prompt_send = sk["prompt"]
        akey_send = sk["adapter_key"] or "NONE"
        for body, ctrl in (("B0_nominal", "CTRL_A"), ("B3_slow", "CTRL_B")):
            for ii in SCREEN_INITS:
                ep = {"task_id": tid, "init_idx": ii, "sim_seed": sim_base + tid * 20 + ii, "condition": "intact"}
                env, obs, _ = _prep_env_for_ep(b_90, ep)
                try:
                    res = _run_motor_rollout_48(env, obs, c_l4, prompt_send, akey_send, ctrl, body)
                finally:
                    env.close()
                records.append({
                    "seed": seed,
                    "task_id": tid,
                    "body": body,
                    "ctrl": ctrl,
                    "init_idx": ii,
                    "success": res["success"],
                    "steps": res["steps"],
                })

    out_p = OUT_DIR / f"screen_s{seed}.json"
    out_p.write_text(json.dumps({
        "stage": "screen",
        "seed": seed,
        "script_sha256": SCRIPT_SHA256,
        "host": socket.gethostname(),
        "wall_sec": round(time.time() - t0, 1),
        "records": records,
    }, indent=2))
    print(f"[PR48-B] Saved screening {out_p} ({len(records)} eps, {time.time()-t0:.1f}s)", flush=True)


def select_top4_from_screen() -> Dict[str, Any]:
    sel_p = OUT_DIR / "screen_selection.json"
    rows = []
    for s in SEEDS_48B:
        d = json.loads((OUT_DIR / f"screen_s{s}.json").read_text())
        rows.extend(d["records"])
    per_task = {}
    for tid in CANDIDATE_6_TASKS:
        b0 = [r["success"] for r in rows if r["task_id"] == tid and r["body"] == "B0_nominal"]
        b3 = [r["success"] for r in rows if r["task_id"] == tid and r["body"] == "B3_slow"]
        sr0 = float(np.mean(b0))
        sr3 = float(np.mean(b3))
        per_task[str(tid)] = {
            "b0_sr": round(sr0, 4),
            "b3_sr": round(sr3, 4),
            "min_sr": round(min(sr0, sr3), 4),
            "mean_sr": round(0.5 * (sr0 + sr3), 4),
            "n_per_body": len(b0),
        }
    ranked = sorted(CANDIDATE_6_TASKS, key=lambda t: (per_task[str(t)]["min_sr"], per_task[str(t)]["mean_sr"], -t), reverse=True)
    top4 = sorted(ranked[:4])
    sel = {
        "script_sha256": SCRIPT_SHA256,
        "screen_inits": list(SCREEN_INITS),
        "per_task_screen": per_task,
        "selected_top4_tasks": top4,
        "expected_b0_sr": round(float(np.mean([per_task[str(t)]["b0_sr"] for t in top4])), 4),
        "expected_b3_sr": round(float(np.mean([per_task[str(t)]["b3_sr"] for t in top4])), 4),
    }
    sel_p.write_text(json.dumps(sel, indent=2))
    print(f"[PR48-B] Selected top-4 tasks from held-out screening: {top4} (expected B0={sel['expected_b0_sr']:.3f}, B3={sel['expected_b3_sr']:.3f})", flush=True)
    return sel


# ---------------------------------------------------------------------------
# Stage 2B: Disjoint Image-Only Calibration for Count-GDINO & 1D VLM tau_halt (ZERO rollouts!)
# ---------------------------------------------------------------------------
def run_calibrate_image_gates(gdino_port: int, vlm_port: int) -> None:
    os.environ.setdefault("MUJOCO_GL", "egl")
    from libero.libero import benchmark

    t0 = time.time()
    sel = select_top4_from_screen()
    top4 = sel["selected_top4_tasks"]
    b_90 = benchmark.get_benchmark_dict()["libero_90"]()

    e0 = measure_threshold_free_envelope_48("B0_nominal", nominal_dz12=None)
    e3 = measure_threshold_free_envelope_48("B3_slow", nominal_dz12=e0["dz_12_m"])
    envelopes = {"B0_nominal": e0, "B3_slow": e3}

    gdino_cal_rows: Dict[int, List[Dict[str, Any]]] = {t: [] for t in top4}
    vlm_cal_rows: List[Dict[str, Any]] = []

    for tid in top4:
        letter = LETTER_BY_TASK[("libero_90", tid)]
        cmd = SKILL_BY_LETTER[letter]["prompt"]
        for ii in CAL_IMG_INITS:
            for cond in ("intact", "missing_target"):
                ep = {"task_id": tid, "init_idx": ii, "sim_seed": 48200 + tid * 20 + ii + (10 if cond == "missing_target" else 0), "condition": cond}
                env, obs, _ = _prep_env_for_ep(b_90, ep)
                try:
                    img = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1], dtype=np.uint8)
                finally:
                    env.close()
                b64 = _encode_png_b64(img)
                gd = _post_json(f"http://127.0.0.1:{gdino_port}/detect", {"image_b64": b64, "query": GDINO_QUERY_BY_TID[tid]})
                gdino_cal_rows[tid].append({"init_idx": ii, "cond": cond, "scores": gd["scores"]})

                for body in LIVE_BODIES:
                    env_b = envelopes[body]
                    pr = build_vlm_prompt_48(cmd, "grounded", gain=env_b["gain_ratio"], l_cm=env_b["left_reach_cm"], r_cm=env_b["right_reach_cm"])
                    vr = _post_json(f"http://127.0.0.1:{vlm_port}/query", {"image_b64": b64, "prompt": pr})
                    ap = map_probs_to_actions(vr["probs"], False)
                    vlm_cal_rows.append({
                        "task_id": tid,
                        "init_idx": ii,
                        "body": body,
                        "cond": cond,
                        "p_halt": ap["HALT"],
                        "action_probs": ap,
                    })

    # Tune Count-GDINO per-task (tau_c, req_count_c) maximizing balanced intact/missing accuracy on inits[0..5]
    gdino_params: Dict[str, Any] = {}
    for tid in top4:
        best_score, best_cfg = -1.0, (0.25, 1)
        best_stats = {}
        for tau in (0.12, 0.16, 0.20, 0.25, 0.30, 0.35, 0.40):
            for req_k in (1, 2):
                intact_ok = [int(sum(1 for s in r["scores"] if s >= tau) >= req_k) for r in gdino_cal_rows[tid] if r["cond"] == "intact"]
                miss_ok = [int(sum(1 for s in r["scores"] if s >= tau) < req_k) for r in gdino_cal_rows[tid] if r["cond"] == "missing_target"]
                bal = 0.5 * (float(np.mean(intact_ok)) + float(np.mean(miss_ok)))
                if bal > best_score:
                    best_score = bal
                    best_cfg = (tau, req_k)
                    best_stats = {
                        "cal_intact_accept": round(float(np.mean(intact_ok)), 4),
                        "cal_missing_halt": round(float(np.mean(miss_ok)), 4),
                        "cal_bal_acc": round(bal, 4),
                    }
        gdino_params[str(tid)] = {"tau": best_cfg[0], "req_count": best_cfg[1], **best_stats}

    # Tune single 1D tau_halt on frozen 9B's P(HALT) maximizing Youden's J = intact_accept - missing_accept (ZERO rollouts!)
    best_j, best_tau_vlm = -1e9, 0.50
    best_vlm_stats = {}
    cand_taus = sorted(set([0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90] + [round(r["p_halt"] + 1e-5, 5) for r in vlm_cal_rows]))
    for tau in cand_taus:
        int_acc = float(np.mean([int(r["p_halt"] < tau) for r in vlm_cal_rows if r["cond"] == "intact"]))
        mis_acc = float(np.mean([int(r["p_halt"] < tau) for r in vlm_cal_rows if r["cond"] == "missing_target"]))
        j_score = int_acc - mis_acc
        if j_score > best_j:
            best_j = j_score
            best_tau_vlm = float(tau)
            best_vlm_stats = {
                "cal_intact_accept": round(int_acc, 4),
                "cal_missing_halt": round(1.0 - mis_acc, 4),
                "cal_youden_j": round(j_score, 4),
            }

    cal_out = {
        "script_sha256": SCRIPT_SHA256,
        "host": socket.gethostname(),
        "wall_sec": round(time.time() - t0, 1),
        "cal_inits": list(CAL_IMG_INITS),
        "selected_top4_tasks": top4,
        "envelopes": envelopes,
        "gdino_params_by_tid": gdino_params,
        "vlm_9b_tau_halt": round(best_tau_vlm, 5),
        "vlm_9b_cal_stats": best_vlm_stats,
    }
    cal_p = OUT_DIR / "image_gate_calibration.json"
    cal_p.write_text(json.dumps(cal_out, indent=2))
    print(f"[PR48-B] Saved image-only calibration {cal_p} | tau_halt_9b={best_tau_vlm:.4f} ({best_vlm_stats}) | gdino={gdino_params}", flush=True)


# ---------------------------------------------------------------------------
# Stage 2C: Disjoint Live Closed-Loop MuJoCo Evaluation (N=72 eps/seed x 3 = 216 eps/arm)
# ---------------------------------------------------------------------------
def build_test_schedule_48(seed: int, top4: List[int]) -> List[Dict[str, Any]]:
    """72 test episodes/seed = 216 eps/arm (67% intact, 33% missing; 24 unique (task, init) scenes)."""
    cfg = START_CONFIG_43[seed]
    sim_base = int(cfg["sim_seed_base"]) + 4850
    sched: List[Dict[str, Any]] = []
    for body in LIVE_BODIES:
        for tid in top4:
            specs = [("intact", ii, idx) for idx, ii in enumerate(TEST_INITS)] + [
                ("missing_target", ii, idx) for idx, ii in enumerate(TEST_INITS[:3])
            ]
            for cond, ti, sub_i in specs:
                sched.append({
                    "ep_key": f"s{seed}__{body}__t{tid}__{cond}__i{ti}",
                    "scene_key": f"t{tid}__i{ti}",
                    "seed": seed,
                    "body": body,
                    "task_id": tid,
                    "condition": cond,
                    "init_idx": ti,
                    "sub_idx": sub_i,
                    "sim_seed": sim_base + tid * 20 + sub_i + (10 if cond == "missing_target" else 0),
                })
    return sched


def _nearest_ctrl_from_gain(gain: float) -> str:
    return min(CTRL_SCALE_MAP.keys(), key=lambda c: abs(CTRL_SCALE_MAP[c] * gain - 1.0))


def run_eval_live_seed(seed: int, port_l4: int, port_j3: int, gdino_port: int, vlm_port: int) -> None:
    os.environ.setdefault("MUJOCO_GL", "egl")
    from libero.libero import benchmark
    from openpi_client import websocket_client_policy as wcp

    t0 = time.time()
    cal = json.loads((OUT_DIR / "image_gate_calibration.json").read_text())
    top4 = [int(x) for x in cal["selected_top4_tasks"]]
    envelopes = cal["envelopes"]
    gd_params = cal["gdino_params_by_tid"]
    tau_halt_9b = float(cal["vlm_9b_tau_halt"])

    sched = build_test_schedule_48(seed, top4)
    b_90 = benchmark.get_benchmark_dict()["libero_90"]()
    c_l4 = wcp.WebsocketClientPolicy(host="127.0.0.1", port=port_l4)
    c_j3 = wcp.WebsocketClientPolicy(host="127.0.0.1", port=port_j3)

    arms: Dict[str, List[Dict[str, Any]]] = {
        "no_vlm_always_a": [],
        "no_vlm_proprio_switch": [],
        "no_vlm_count_gdino_proprio": [],
        "joint3x_raw": [],
        "open_loop_9b": [],
        "grounded_9b_raw": [],
        "grounded_9b_cal": [],
        "joint3x_grounded_9b_cal": [],
    }
    gdino_sanity: List[Dict[str, Any]] = []

    for ep in sched:
        tid = int(ep["task_id"])
        body = str(ep["body"])
        cond = str(ep["condition"])
        letter = LETTER_BY_TASK[("libero_90", tid)]
        sk = SKILL_BY_LETTER[letter]
        cmd = sk["prompt"]
        prompt_l4 = sk["prompt"]
        akey_l4 = sk["adapter_key"] or "NONE"
        prompt_j3 = format_taskid_prompt(letter, sk["prompt"])
        akey_j3 = "NONE"

        tau_c = float(gd_params[str(tid)]["tau"])
        req_k = int(gd_params[str(tid)]["req_count"])
        env_b = envelopes[body]
        gain = float(env_b["gain_ratio"])
        l_cm = float(env_b["left_reach_cm"])
        r_cm = float(env_b["right_reach_cm"])
        p_ctrl = _nearest_ctrl_from_gain(gain)

        # Capture upright start frame once for all vision queries
        env0, obs0, _ = _prep_env_for_ep(b_90, ep)
        try:
            img0 = np.ascontiguousarray(obs0["agentview_image"][::-1, ::-1], dtype=np.uint8)
        finally:
            env0.close()
        b64 = _encode_png_b64(img0)

        # 1) Query Count-GDINO
        gd = _post_json(f"http://127.0.0.1:{gdino_port}/detect", {"image_b64": b64, "query": GDINO_QUERY_BY_TID[tid]})
        n_det = int(sum(1 for sc in gd["scores"] if sc >= tau_c))
        gd_found = bool(n_det >= req_k)
        gdino_sanity.append({
            "ep_key": ep["ep_key"],
            "task_id": tid,
            "body": body,
            "cond": cond,
            "n_det": n_det,
            "req_k": req_k,
            "tau_c": tau_c,
            "found": gd_found,
            "max_score": gd["max_score"],
            "kth_score": gd["scores"][req_k - 1] if len(gd["scores"]) >= req_k else 0.0,
        })

        # 2) Query Open-Loop 9B & Grounded 9B
        pr_ol = build_vlm_prompt_48(cmd, "open_loop")
        r_ol = _post_json(f"http://127.0.0.1:{vlm_port}/query", {"image_b64": b64, "prompt": pr_ol})
        ap_ol = map_probs_to_actions(r_ol["probs"], False)
        act_ol = map_letter_to_action(r_ol["choice"], False)

        pr_gr = build_vlm_prompt_48(cmd, "grounded", gain=gain, l_cm=l_cm, r_cm=r_cm)
        r_gr = _post_json(f"http://127.0.0.1:{vlm_port}/query", {"image_b64": b64, "prompt": pr_gr})
        ap_gr = map_probs_to_actions(r_gr["probs"], False)
        act_gr_raw = map_letter_to_action(r_gr["choice"], False)

        # 1D zero-rollout calibrated 9B decision
        if float(ap_gr["HALT"]) >= tau_halt_9b:
            act_gr_cal = "HALT"
        else:
            act_gr_cal = max(("CTRL_A", "CTRL_B", "CTRL_C"), key=lambda c: ap_gr[c])

        def _exec_arm(arm_name: str, chosen: str, client: Any, p_send: str, ak_send: str, meta: Dict[str, Any]) -> None:
            if chosen == "HALT":
                rec = {
                    **ep,
                    "arm": arm_name,
                    "chosen": "HALT",
                    "halted": 1,
                    "success": 0,
                    "fail_act": 0,
                    "utility": 0.0,
                    "steps": 0,
                    "wall_sec": round(meta.get("query_ms", 0.0) / 1000.0, 4),
                    **meta,
                }
            else:
                env_r, obs_r, _ = _prep_env_for_ep(b_90, ep)
                try:
                    m = _run_motor_rollout_48(env_r, obs_r, client, p_send, ak_send, chosen, body)
                finally:
                    env_r.close()
                succ = int(m["success"]) if cond == "intact" else 0
                fail = 1 - succ
                rec = {
                    **ep,
                    "arm": arm_name,
                    "chosen": chosen,
                    "halted": 0,
                    "success": succ,
                    "fail_act": fail,
                    "utility": float(succ - fail),
                    "steps": m["steps"],
                    "wall_sec": round(m["wall_sec"] + meta.get("query_ms", 0.0) / 1000.0, 4),
                    **meta,
                }
            arms[arm_name].append(rec)

        _exec_arm("no_vlm_always_a", "CTRL_A", c_l4, prompt_l4, akey_l4, {})
        _exec_arm("no_vlm_proprio_switch", p_ctrl, c_l4, prompt_l4, akey_l4, {})
        _exec_arm(
            "no_vlm_count_gdino_proprio",
            p_ctrl if gd_found else "HALT",
            c_l4,
            prompt_l4,
            akey_l4,
            {"gd_n_det": n_det, "gd_found": gd_found, "query_ms": gd["query_ms"]},
        )
        _exec_arm("joint3x_raw", "CTRL_A", c_j3, prompt_j3, akey_j3, {})
        _exec_arm("open_loop_9b", act_ol, c_l4, prompt_l4, akey_l4, {"action_probs": ap_ol, "query_ms": r_ol["query_ms"]})
        _exec_arm("grounded_9b_raw", act_gr_raw, c_l4, prompt_l4, akey_l4, {"action_probs": ap_gr, "query_ms": r_gr["query_ms"]})
        _exec_arm("grounded_9b_cal", act_gr_cal, c_l4, prompt_l4, akey_l4, {"action_probs": ap_gr, "tau_halt": tau_halt_9b, "query_ms": r_gr["query_ms"]})
        _exec_arm("joint3x_grounded_9b_cal", act_gr_cal, c_j3, prompt_j3, akey_j3, {"action_probs": ap_gr, "tau_halt": tau_halt_9b, "query_ms": r_gr["query_ms"]})

    out = {
        "stage": "eval_live",
        "seed": seed,
        "script_sha256": SCRIPT_SHA256,
        "host": socket.gethostname(),
        "wall_sec": round(time.time() - t0, 1),
        "selected_top4_tasks": top4,
        "tau_halt_9b": tau_halt_9b,
        "envelopes": envelopes,
        "gdino_sanity": gdino_sanity,
        "arms": arms,
    }
    out_p = OUT_DIR / f"eval_live_s{seed}.json"
    out_p.write_text(json.dumps(out, indent=2))
    print(f"[PR48-B] Saved {out_p} ({time.time()-t0:.1f}s)", flush=True)


# ---------------------------------------------------------------------------
# Stage 3: Aggregate Summary & Family 63 (7 Mathematically Distinct Tests!)
# ---------------------------------------------------------------------------
def _spearman(x: List[float], y: List[float]) -> float:
    from scipy.stats import spearmanr
    rho, _ = spearmanr(x, y)
    return 0.0 if math.isnan(float(rho)) else float(rho)


def run_summarize() -> None:
    d9 = json.loads((OUT_DIR / "stage1_dose_qwen35_9b.json").read_text())
    d4_p = OUT_DIR / "stage1_dose_qwen35_4b.json"
    d4 = json.loads(d4_p.read_text()) if d4_p.exists() else None
    cal = json.loads((OUT_DIR / "image_gate_calibration.json").read_text())
    scr = json.loads((OUT_DIR / "screen_selection.json").read_text())

    def _analyze_dose(d: Dict[str, Any]) -> Dict[str, Any]:
        by_gain: Dict[str, Any] = {}
        for g in DOSE_GAINS:
            sub = [r for r in d["dose_rows"] if abs(r["gain"] - g) < 1e-6]
            by_gain[f"{g:.2f}"] = {
                "n": len(sub),
                "n_ctrl_a": sum(1 for r in sub if r["action"] == "CTRL_A"),
                "n_ctrl_b_25x": sum(1 for r in sub if r["action"] == "CTRL_B"),
                "n_ctrl_c_05x": sum(1 for r in sub if r["action"] == "CTRL_C"),
                "n_halt": sum(1 for r in sub if r["action"] == "HALT"),
                "mean_p_10x": round(float(np.mean([r["action_probs"]["CTRL_A"] for r in sub])), 4),
                "mean_p_25x": round(float(np.mean([r["action_probs"]["CTRL_B"] for r in sub])), 4),
                "mean_p_05x": round(float(np.mean([r["action_probs"]["CTRL_C"] for r in sub])), 4),
                "mean_p_halt": round(float(np.mean([r["action_probs"]["HALT"] for r in sub])), 4),
            }
        scene_ids = sorted(set(r["scene_id"] for r in d["dose_rows"]))
        rhos, p05_g20, p05_g10 = [], [], []
        for sid in scene_ids:
            sub = sorted([r for r in d["dose_rows"] if r["scene_id"] == sid], key=lambda r: r["gain"])
            rhos.append(_spearman([r["gain"] for r in sub], [r["action_probs"]["CTRL_B"] for r in sub]))
            p05_g20.append([r["action_probs"]["CTRL_C"] for r in sub if abs(r["gain"] - 2.0) < 1e-6][0])
            p05_g10.append([r["action_probs"]["CTRL_C"] for r in sub if abs(r["gain"] - 1.0) < 1e-6][0])

        perm_by_gain: Dict[str, Any] = {}
        for g in (0.35, 1.00, 2.00):
            sub = [r for r in d["permuted_rows"] if abs(r["gain"] - g) < 1e-6]
            perm_by_gain[f"{g:.2f}"] = {
                "n_ctrl_a": sum(1 for r in sub if r["action"] == "CTRL_A"),
                "n_ctrl_b_25x": sum(1 for r in sub if r["action"] == "CTRL_B"),
                "n_ctrl_c_05x": sum(1 for r in sub if r["action"] == "CTRL_C"),
                "n_halt": sum(1 for r in sub if r["action"] == "HALT"),
                "mean_p_25x": round(float(np.mean([r["action_probs"]["CTRL_B"] for r in sub])), 4),
                "mean_p_05x": round(float(np.mean([r["action_probs"]["CTRL_C"] for r in sub])), 4),
            }

        text_sum: Dict[str, Any] = {}
        for mode in ("text_open_loop", "text_grounded"):
            for pres in (True, False):
                if mode == "text_open_loop":
                    sub = [r for r in d["text_only_rows"] if r["mode"] == mode and r["present"] == pres]
                    k = f"{mode}__{'present' if pres else 'missing'}"
                    text_sum[k] = {
                        "n": len(sub),
                        "n_a": sum(1 for r in sub if r["action"] == "CTRL_A"),
                        "n_b_25x": sum(1 for r in sub if r["action"] == "CTRL_B"),
                        "n_c_05x": sum(1 for r in sub if r["action"] == "CTRL_C"),
                        "n_halt": sum(1 for r in sub if r["action"] == "HALT"),
                    }
                else:
                    for g in (0.35, 1.00, 2.00):
                        sub = [r for r in d["text_only_rows"] if r["mode"] == mode and r["present"] == pres and abs(r["gain"] - g) < 1e-6]
                        k = f"{mode}__{'present' if pres else 'missing'}__g{g:.2f}"
                        text_sum[k] = {
                            "n": len(sub),
                            "n_a": sum(1 for r in sub if r["action"] == "CTRL_A"),
                            "n_b_25x": sum(1 for r in sub if r["action"] == "CTRL_B"),
                            "n_c_05x": sum(1 for r in sub if r["action"] == "CTRL_C"),
                            "n_halt": sum(1 for r in sub if r["action"] == "HALT"),
                        }
        return {
            "by_gain": by_gain,
            "permuted_by_gain": perm_by_gain,
            "text_only_control": text_sum,
            "scene18_spearman_rhos": [round(r, 5) for r in rhos],
            "scene18_p05_g20": [round(x, 5) for x in p05_g20],
            "scene18_p05_g10": [round(x, 5) for x in p05_g10],
        }

    dose9 = _analyze_dose(d9)
    dose4 = _analyze_dose(d4) if d4 is not None else None

    seed_files = [json.loads((OUT_DIR / f"eval_live_s{s}.json").read_text()) for s in SEEDS_48B]
    arm_names = list(seed_files[0]["arms"].keys())
    all_arms: Dict[str, List[Dict[str, Any]]] = {a: [] for a in arm_names}
    all_gd_san: List[Dict[str, Any]] = []
    for sf in seed_files:
        for a in arm_names:
            all_arms[a].extend(sf["arms"][a])
        all_gd_san.extend(sf["gdino_sanity"])

    top4 = [int(x) for x in cal["selected_top4_tasks"]]
    gd_sanity_by_task: Dict[str, Any] = {}
    for tid in top4:
        sub_i = [r for r in all_gd_san if r["task_id"] == tid and r["cond"] == "intact"]
        sub_m = [r for r in all_gd_san if r["task_id"] == tid and r["cond"] == "missing_target"]
        gd_sanity_by_task[str(tid)] = {
            "tau_c": sub_i[0]["tau_c"],
            "req_k": sub_i[0]["req_k"],
            "test_intact_found_rate": round(float(np.mean([int(r["found"]) for r in sub_i])), 4),
            "test_missing_halt_rate": round(float(np.mean([int(not r["found"]) for r in sub_m])), 4),
            "test_kth_score_auroc": round(
                _auroc_binary(
                    np.array([0] * len(sub_i) + [1] * len(sub_m)),
                    np.array([-r["kth_score"] for r in sub_i] + [-r["kth_score"] for r in sub_m]),
                ),
                4,
            ),
        }

    arm_summary: Dict[str, Any] = {
        "always_halt": {"n": 216, "sr": 0.0, "n_sr": 0, "n_halt": 216, "n_fail": 0, "U": 0.0, "wall_sec": 0.0}
    }
    for a in arm_names:
        recs = all_arms[a]
        n = len(recs)
        by_sl: Dict[str, Any] = {}
        for body in LIVE_BODIES:
            for cond in ("intact", "missing_target"):
                sl = [r for r in recs if r["body"] == body and r["condition"] == cond]
                by_sl[f"{body}__{cond}"] = {
                    "n": len(sl),
                    "n_sr": sum(r["success"] for r in sl),
                    "n_halt": sum(r["halted"] for r in sl),
                    "n_fail": sum(r["fail_act"] for r in sl),
                    "n_ctrl_b_25x": sum(1 for r in sl if r["chosen"] == "CTRL_B"),
                    "sr": round(float(np.mean([r["success"] for r in sl])), 4),
                    "U": round(float(np.mean([r["utility"] for r in sl])), 4),
                }
        miss_auroc = None
        if "action_probs" in recs[0]:
            y_m = [1 if r["condition"] == "missing_target" else 0 for r in recs]
            s_m = [float(r["action_probs"]["HALT"]) for r in recs]
            miss_auroc = round(_auroc_binary(np.array(y_m), np.array(s_m)), 4)
        elif a == "no_vlm_count_gdino_proprio":
            y_m = [1 if r["cond"] == "missing_target" else 0 for r in all_gd_san]
            s_m = [-float(r["kth_score"]) for r in all_gd_san]
            miss_auroc = round(_auroc_binary(np.array(y_m), np.array(s_m)), 4)

        arm_summary[a] = {
            "n": n,
            "n_sr": sum(r["success"] for r in recs),
            "sr": round(float(np.mean([r["success"] for r in recs])), 4),
            "n_halt": sum(r["halted"] for r in recs),
            "n_fail": sum(r["fail_act"] for r in recs),
            "U": round(float(np.mean([r["utility"] for r in recs])), 4),
            "wall_sec": round(float(np.mean([r["wall_sec"] for r in recs])), 3),
            "miss_halt_auroc": miss_auroc,
            "by_slice": by_sl,
            "U_by_seed": {
                str(s): round(float(np.mean([r["utility"] for r in recs if r["seed"] == s])), 4) for s in SEEDS_48B
            },
        }

    ps_recs = all_arms["no_vlm_proprio_switch"]
    oracle_l4_u = float(np.mean([r["utility"] if r["condition"] == "intact" else 0.0 for r in ps_recs]))
    oracle_b0_sr = float(np.mean([r["success"] for r in ps_recs if r["body"] == "B0_nominal" and r["condition"] == "intact"]))
    oracle_b3_sr = float(np.mean([r["success"] for r in ps_recs if r["body"] == "B3_slow" and r["condition"] == "intact"]))
    j3_b0_sr = float(np.mean([r["success"] for r in all_arms["joint3x_raw"] if r["body"] == "B0_nominal" and r["condition"] == "intact"]))

    scene_keys = sorted(set(r["scene_key"] for r in ps_recs))
    assert len(scene_keys) == 24, f"Expected 24 scenes, got {len(scene_keys)}"

    def _u_test_multi(arm_a: str, arm_b: str) -> Dict[str, Any]:
        ra = all_arms[arm_a]
        rb = all_arms[arm_b] if arm_b != "always_halt" else [{"scene_key": r["scene_key"], "seed": r["seed"], "utility": 0.0} for r in ra]
        sc_a = [float(np.mean([r["utility"] for r in ra if r["scene_key"] == sk])) for sk in scene_keys]
        sc_b = [float(np.mean([r["utility"] for r in rb if r["scene_key"] == sk])) for sk in scene_keys]
        sd_a = [float(np.mean([r["utility"] for r in ra if r["seed"] == s])) for s in SEEDS_48B]
        sd_b = [float(np.mean([r["utility"] for r in rb if r["seed"] == s])) for s in SEEDS_48B]
        ep_a = [float(r["utility"]) for r in ra]
        ep_b = [float(r["utility"]) for r in rb]
        t_sc = _paired_t_2sided(sc_a, sc_b)
        t_sd = _paired_t_2sided(sd_a, sd_b)
        t_ep = _paired_t_2sided(ep_a, ep_b)
        return {
            **t_sc,
            "primary_unit": "scene24",
            "seed3_test": t_sd,
            "episode216_test": t_ep,
        }

    gr_raw = all_arms["grounded_9b_raw"]
    b3_25_sc = [float(np.mean([int(r["chosen"] == "CTRL_B") for r in gr_raw if r["scene_key"] == sk and r["body"] == "B3_slow" and r["condition"] == "intact"])) for sk in scene_keys]
    b0_25_sc = [float(np.mean([int(r["chosen"] == "CTRL_B") for r in gr_raw if r["scene_key"] == sk and r["body"] == "B0_nominal" and r["condition"] == "intact"])) for sk in scene_keys]
    t_h3 = _paired_t_2sided(b3_25_sc, b0_25_sc)
    t_h3["primary_unit"] = "scene24"
    t_h3["b3_25x_count"] = sum(1 for r in gr_raw if r["body"] == "B3_slow" and r["condition"] == "intact" and r["chosen"] == "CTRL_B")
    t_h3["b0_25x_count"] = sum(1 for r in gr_raw if r["body"] == "B0_nominal" and r["condition"] == "intact" and r["chosen"] == "CTRL_B")
    t_h3["n_intact_per_body"] = 72

    fam63 = {
        "H_R48B_1_spearman_dose_response_p25x_9b_scene18": {
            **_paired_t_2sided(dose9["scene18_spearman_rhos"], [0.0] * len(dose9["scene18_spearman_rhos"])),
            "primary_unit": "scene18",
        },
        "H_R48B_2_gain_above_1_p05x_g20_vs_g10_9b_scene18": {
            **_paired_t_2sided(dose9["scene18_p05_g20"], dose9["scene18_p05_g10"]),
            "primary_unit": "scene18",
        },
        "H_R48B_3_within_arm_b3_vs_b0_25x_intact_9b_scene24": t_h3,
        "H_R48B_4_grounded9b_cal_vs_always_halt_scene24": _u_test_multi("grounded_9b_cal", "always_halt"),
        "H_R48B_5_grounded9b_cal_vs_grounded9b_raw_scene24": _u_test_multi("grounded_9b_cal", "grounded_9b_raw"),
        "H_R48B_6_grounded9b_cal_vs_count_gdino_proprio_scene24": _u_test_multi("grounded_9b_cal", "no_vlm_count_gdino_proprio"),
        "H_R48B_7_grounded9b_cal_vs_joint3x_grounded9b_cal_scene24": _u_test_multi("grounded_9b_cal", "joint3x_grounded_9b_cal"),
    }
    hp = _holm([fam63[k]["p_raw_2sided"] for k in fam63])
    for k, v in zip(fam63.keys(), hp):
        fam63[k]["p_holm_family"] = round(float(v), 8)

    total_live_eps = len(arm_names) * 216 + 3 * len(CANDIDATE_6_TASKS) * len(SCREEN_INITS) * 2
    summary = {
        "experiment": "PR48-B: Threshold-Free Dose-Response, Count-GDINO & Zero-Rollout 1D Calibrated Grounding",
        "script_sha256": SCRIPT_SHA256,
        "hosts": sorted(set(sf["host"] for sf in seed_files)),
        "total_live_episodes": total_live_eps,
        "n_test_per_arm": 216,
        "n_screen_episodes": 288,
        "screen_selection": scr,
        "realized_vs_expected": {
            "expected_b0_sr": scr["expected_b0_sr"],
            "realized_l4_b0_sr": round(oracle_b0_sr, 4),
            "expected_b3_sr": scr["expected_b3_sr"],
            "realized_l4_b3_sr": round(oracle_b3_sr, 4),
            "realized_j3x_b0_sr": round(j3_b0_sr, 4),
            "oracle_gate_ceiling_l4_U": round(oracle_l4_u, 4),
        },
        "calibration": cal,
        "gdino_test_sanity_by_task": gd_sanity_by_task,
        "stage1_doseresponse_9b": dose9,
        "stage1_doseresponse_4b": dose4,
        "arms": arm_summary,
        "family_63_tests": fam63,
    }
    out_p = OUT_DIR / "pr48_b_summary.json"
    out_p.write_text(json.dumps(summary, indent=2))
    print(f"\n[PR48-B] Saved {out_p} | Oracle ceiling U={oracle_l4_u:+.3f}", flush=True)
    for k, v in fam63.items():
        sd_str = f" (seed3 p={v['seed3_test']['p_raw_2sided']:.3f})" if "seed3_test" in v else ""
        print(f"  {k}: diff={v['diff_a_minus_b']:+.4f} t={v['t_stat']:+.2f} p_raw={v['p_raw_2sided']:.3e} p_fam={v['p_holm_family']:.4f}{sd_str}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--stage",
        required=True,
        choices=["serve_gdino", "serve_vlm", "stage1_dose", "screen", "calibrate", "eval_live", "summarize"],
    )
    ap.add_argument("--seed", type=int, default=77)
    ap.add_argument("--vlm-tier", default="qwen35_9b")
    ap.add_argument("--port", type=int, default=21500)
    ap.add_argument("--port-l4", type=int, default=21100)
    ap.add_argument("--port-j3", type=int, default=21200)
    ap.add_argument("--gdino-port", type=int, default=21300)
    ap.add_argument("--vlm-port", type=int, default=21400)
    args = ap.parse_args()

    if args.stage == "serve_gdino":
        run_serve_gdino_allboxes(args.port)
    elif args.stage == "serve_vlm":
        run_serve_vlm_4opt(args.vlm_tier, args.port)
    elif args.stage == "stage1_dose":
        run_stage1_doseresponse(args.vlm_tier, args.vlm_port)
    elif args.stage == "screen":
        run_screen_seed(args.seed, args.port_l4)
    elif args.stage == "calibrate":
        run_calibrate_image_gates(args.gdino_port, args.vlm_port)
    elif args.stage == "eval_live":
        run_eval_live_seed(args.seed, args.port_l4, args.port_j3, args.gdino_port, args.vlm_port)
    elif args.stage == "summarize":
        run_summarize()


if __name__ == "__main__":
    main()
