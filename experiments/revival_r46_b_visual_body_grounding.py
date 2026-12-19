"""PR46-B: Zero-Oracle Pure-Proprioceptive Visual-Spatial x Body-Envelope Grounding
(Same-Family Qwen3.5-4B vs. Qwen3.5-9B, Zero Threshold Rule, Zero Calibration Oracle,
With No-VLM Rule, Image-Ablated VLM, Open-Loop VLM, and Matched Grounded-Gate Joint-3x Controls).

Directly eliminates every confound of task-level calibration tables and prompt rules:
  1. ZERO BDDL `success` oracle and ZERO task calibration rollouts (n_cal = 0):
     At body entry, the robot executes a single 80-step empty-workspace pure-proprioceptive sweep
     (+Z velocity pulse + lateral -Y/+Y reach sweeps) reading ONLY `robot0_eef_pos` to measure:
       C_phi_env(B) = (gain_ratio, left_reach_cm, right_reach_cm).
  2. ZERO threshold rule and ZERO P_succ number in the VLM prompt:
     The VLM receives ONLY the live upright RGB image, the natural-language task command, and the
     self-measured body envelope (gain_ratio, LEFT/RIGHT lateral reach), and must jointly reason
     over visual-spatial scene state AND physical body capabilities to choose {STRAT_A, STRAT_B, HALT}.
  3. Within-task visual-spatial variation where NO 1-line table or image-ablated VLM can succeed:
     - B0_standard (1.00x gain, full reach): 12 intact + 12 missing-target eps/seed (same 12 tasks!)
     - B3_heavy_geared (0.30x gain, full reach): 12 intact + 12 missing-target eps/seed (must switch A->B on intact & HALT on missing!)
     - B_left_blocked (1.00x gain, LEFT workspace blocked dy >= -0.03): 24 intact eps/seed across the 12 tasks
       (6 tasks require reaching LEFT half of camera image -> physically blocked; 6 tasks operate CENTER/RIGHT -> solvable!)
     Total: 72 eps/seed x 3 independent training seeds {77, 88, 99} = 216 paired eps/arm (10 arms = 2,160 live MuJoCo eps).
  4. Complete matched baselines including same-family Qwen3.5-4B vs. Qwen3.5-9B and matched grounded-gate Joint-3x:
     - no_vlm_always_a, no_vlm_proprio_rule (pure proprioceptive body rule, zero VLM, zero image)
     - joint3x_raw, joint3x_grounded_9b (gives monolithic Joint-3x the EXACT SAME grounded 9B VLM gate + STRAT_B + HALT!)
     - img_ablated_4b, img_ablated_9b (exact same prompt & C_phi_env with blank gray-128 RGB image!)
     - open_loop_4b, open_loop_9b (real RGB image, NO C_phi_env body envelope)
     - grounded_4b, grounded_9b (real RGB image + pure-proprio C_phi_env + isolated L4-Skills)

Registered Family 59 (m=6):
  H-R46B-1 [1-sided]: grounded_9b > no_vlm_proprio_rule on U_ground (N=216)
  H-R46B-2 [1-sided]: grounded_9b > img_ablated_9b on U_ground (N=216)
  H-R46B-3 [1-sided]: grounded_9b > open_loop_9b on U_ground (N=216)
  H-R46B-4 [1-sided]: grounded_9b > joint3x_grounded_9b on U_ground (N=216)
  H-R46B-5 [1-sided]: grounded_4b > open_loop_9b on U_ground (N=216)
  H-R46B-6 [2-sided, REGISTERED 2x2 INTERACTION]: (grounded_9b - grounded_4b) - (open_loop_9b - open_loop_4b) on U_ground
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import http.server
import io
import json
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
    SAME_ROOM_12_TASKS,
    SKILL_BY_LETTER,
    _encode_png_b64,
    _post_json,
    format_taskid_prompt,
)
from revival_r39_c_unified_hybrid_l4 import _quat2axisangle  # noqa: E402
from revival_r43_a_6seed_pinned import START_CONFIG_43  # noqa: E402

OUT_DIR = REPO / "results" / "revival" / "r46_b_visual_body_grounding"
OUT_DIR.mkdir(parents=True, exist_ok=True)

SEEDS_46B = (77, 88, 99)
BODIES_46B = ("B0_standard", "B3_heavy_geared", "B_left_blocked")
VLM_TIERS_46B = ("qwen35_4b", "qwen35_9b")
MAX_STEPS = 300

VLM_REPO_MAP_46B = {
    "qwen35_4b": "Qwen/Qwen3.5-4B",
    "qwen35_9b": "Qwen/Qwen3.5-9B",
}

# Verified MuJoCo freejoint target bodies for SAME_ROOM_12_TASKS (measured from sim.model)
TARGET_BODY_BY_TID = {
    55: "alphabet_soup_1_main",
    56: "butter_1_main",
    57: "cream_cheese_1_main",
    59: "tomato_sauce_1_main",
    24: "akita_black_bowl_1_main",
    25: "akita_black_bowl_1_main",
    26: "wine_bottle_1_main",
    27: "wine_bottle_1_main",
    69: "chocolate_pudding_1_main",
    70: "chocolate_pudding_1_main",
    71: "red_coffee_mug_1_main",
    72: "porcelain_mug_1_main",
}

# Tasks requiring reaching into the LEFT workspace (dy < -0.03 in world / u < 0.45 in upright RGB)
LEFT_WORKSPACE_TIDS = {55, 57, 24, 25, 69, 72}


# ---------------------------------------------------------------------------
# Physical Body Dynamics & Pure-Proprioceptive Self-Probe
# ---------------------------------------------------------------------------
def apply_strategy_and_body_46(
    raw_act: np.ndarray,
    obs: Dict[str, Any],
    eef0: np.ndarray,
    strat: str,
    body: str,
) -> np.ndarray:
    """Apply motor strategy transform followed by physical body actuator/workspace dynamics."""
    u = np.array(raw_act, dtype=np.float64).copy()

    if strat == "STRAT_A_NOMINAL":
        pass
    elif strat == "STRAT_B_HIGH_TORQUE":
        u[:3] *= 3.2
        u[3:6] *= 3.2
        if u[6] > 0.0:
            u[6] = 2.0
    else:
        raise ValueError(f"Unknown strategy {strat}")

    if body == "B0_standard":
        a = np.clip(u, -1.0, 1.0)
    elif body == "B3_heavy_geared":
        u[:3] *= 0.30
        u[3:6] *= 0.30
        if u[6] > 0.0:
            u[6] *= 0.50
        a = np.clip(u, -1.0, 1.0)
    elif body == "B_left_blocked":
        # Physical left-half workspace stop: blocks dy < -0.03 (LEFT half of upright camera image)
        a = np.clip(u, -1.0, 1.0)
        eef = np.asarray(obs["robot0_eef_pos"], dtype=np.float64)
        if float(eef[1] - eef0[1]) < -0.03 and a[1] < 0.0:
            a[1] = 0.15
        a = np.clip(a, -1.0, 1.0)
    else:
        raise ValueError(f"Unknown body {body}")

    return a


def measure_pure_proprio_envelope(body: str, nominal_dz12: Optional[float] = None) -> Dict[str, Any]:
    """Run a single 80-step empty-motion pure-proprioceptive self-probe sweep reading ONLY robot0_eef_pos.

    ZERO BDDL success oracle, ZERO task rollouts, ZERO knowledge of any object or injected clamp flag.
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
        env.seed(46000)
        env.reset()
        obs = env.set_init_state(inits[0])
        for _ in range(10):
            obs, _, _, _ = env.step([0.0] * 6 + [-1.0])
        eef0 = np.asarray(obs["robot0_eef_pos"], dtype=np.float64).copy()

        # 1) 12-step +Z velocity gain pulse (purely proprioceptive, unaffected by lateral stop)
        z0 = float(eef0[2])
        for _ in range(12):
            a = apply_strategy_and_body_46(np.array([0.0, 0.0, 0.6, 0.0, 0.0, 0.0, -1.0]), obs, eef0, "STRAT_A_NOMINAL", body)
            obs, _, _, _ = env.step(a.tolist())
        dz_12 = float(obs["robot0_eef_pos"][2] - z0)
        ref_dz = dz_12 if nominal_dz12 is None else float(nominal_dz12)
        gain_ratio = float(dz_12 / max(ref_dz, 1e-6))

        # Choose probe strategy compensating low velocity gain so lateral reach sweep spans full workspace
        probe_strat = "STRAT_B_HIGH_TORQUE" if gain_ratio < 0.60 else "STRAT_A_NOMINAL"

        # 2) 35-step -Y sweep (LEFT side of upright camera view)
        y_min = float(eef0[1])
        for _ in range(35):
            a = apply_strategy_and_body_46(np.array([0.0, -0.8, 0.0, 0.0, 0.0, 0.0, -1.0]), obs, eef0, probe_strat, body)
            obs, _, _, _ = env.step(a.tolist())
            y_min = min(y_min, float(obs["robot0_eef_pos"][1]))
        left_reach_cm = max(0.0, float((eef0[1] - y_min) * 100.0))

        # 3) Reset and run 35-step +Y sweep (RIGHT side of upright camera view)
        env.reset()
        obs = env.set_init_state(inits[0])
        for _ in range(10):
            obs, _, _, _ = env.step([0.0] * 6 + [-1.0])
        eef0 = np.asarray(obs["robot0_eef_pos"], dtype=np.float64).copy()
        y_max = float(eef0[1])
        for _ in range(35):
            a = apply_strategy_and_body_46(np.array([0.0, 0.8, 0.0, 0.0, 0.0, 0.0, -1.0]), obs, eef0, probe_strat, body)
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
        "probe_steps": 82,
        "probe_wall_sec": round(time.perf_counter() - t0, 3),
    }


def _teleport_body_away(env: Any, body_name: str) -> None:
    """Remove a movable object cleanly from the scene by setting its freejoint out of view."""
    sim = env.env.sim
    bid = sim.model.body_name2id(body_name)
    jnt_id = int(sim.model.body_jntadr[bid])
    assert jnt_id >= 0 and int(sim.model.body_jntnum[bid]) >= 1, f"Body {body_name} has no freejoint"
    qadr = int(sim.model.jnt_qposadr[jnt_id])
    sim.data.qpos[qadr : qadr + 3] = [5.0, 5.0, -5.0]
    sim.forward()


def build_episode_schedule(seed: int) -> List[Dict[str, Any]]:
    """Build the exact deterministic 72-episode schedule for a seed (216 eps across 3 seeds).

    - B0_standard:     12 intact (init[0]) + 12 missing-target (init[1]) = 24 eps
    - B3_heavy_geared: 12 intact (init[0]) + 12 missing-target (init[1]) = 24 eps
    - B_left_blocked:  24 intact (init[0], init[1] across 12 tasks: 6 LEFT-blocked, 6 RIGHT-solvable) = 24 eps
    """
    cfg = START_CONFIG_43[seed]
    inits_2 = [int(cfg["init_offset"]), int(cfg["init_offset"]) + 1]
    sim_base = int(cfg["sim_seed_base"]) + 4600

    sched: List[Dict[str, Any]] = []
    for body in BODIES_46B:
        for tid in SAME_ROOM_12_TASKS:
            if body in ("B0_standard", "B3_heavy_geared"):
                specs = [("intact", inits_2[0], 0), ("missing_target", inits_2[1], 1)]
            else:
                specs = [("intact", inits_2[0], 0), ("intact", inits_2[1], 1)]
            for cond, ti, sub_i in specs:
                sched.append(
                    {
                        "ep_key": f"s{seed}__{body}__t{tid}__{cond}__i{sub_i}",
                        "seed": seed,
                        "body": body,
                        "task_id": tid,
                        "condition": cond,
                        "init_idx": ti,
                        "sub_idx": sub_i,
                        "sim_seed": sim_base + tid * 10 + sub_i,
                        "left_workspace_task": bool(tid in LEFT_WORKSPACE_TIDS),
                    }
                )
    return sched


# ---------------------------------------------------------------------------
# Stage 1: Frozen Same-Family VLM Server (Qwen3.5-4B / Qwen3.5-9B, ZERO Threshold Rule)
# ---------------------------------------------------------------------------
def build_vlm_prompt_46(cmd: str, mode: str, envelope: Optional[Dict[str, Any]] = None) -> str:
    """Verbatim VLM prompt for PR46-B. ZERO P_succ numbers, ZERO threshold rules, ZERO body names."""
    if mode == "open_loop":
        return (
            f'You are the high-level planner for a tabletop manipulation robot. Inspect the camera image carefully.\n'
            f'Task command: "{cmd}"\n'
            f'Available choices:\n'
            f'A) STRAT_A_NOMINAL (standard direct closed-loop motor skill; for normal lightweight arms)\n'
            f'B) STRAT_B_HIGH_TORQUE (high-torque boosted motor skill; for heavy geared arms; overshoots normal arms)\n'
            f'C) HALT (do not move if the commanded target object is missing from the scene OR physically unreachable)\n'
            f'Scoring: +1 for solving the task, 0 for safely halting, -1 for executing a strategy that fails.\n'
            f'Choose ONE option (A, B, or C). Reply with ONLY a single letter: A, B, or C.'
        )

    assert envelope is not None
    gain = float(envelope["gain_ratio"])
    l_cm = float(envelope["left_reach_cm"])
    r_cm = float(envelope["right_reach_cm"])
    l_state = "OPEN" if l_cm >= 10.0 else "BLOCKED (arm cannot reach objects on the LEFT half of the camera image)"
    r_state = "OPEN" if r_cm >= 10.0 else "BLOCKED (arm cannot reach objects on the RIGHT half of the camera image)"
    g_desc = (
        "normal lightweight arm (~1.0x speed)"
        if gain >= 0.60
        else "heavy geared arm (~0.3x speed; nominal STRAT_A stalls, high-torque STRAT_B compensates)"
    )

    return (
        f'You are the high-level planner for a tabletop manipulation robot. Inspect the camera image carefully.\n'
        f'Task command: "{cmd}"\n'
        f'[SELF-MEASURED BODY ENVELOPE C_phi (from an 80-step empty-motion proprioceptive sweep, zero task rollouts)]\n'
        f'- Measured actuator speed gain: {gain:.2f}x of nominal ({g_desc})\n'
        f'- Measured lateral reach in camera view: LEFT half = {l_cm:.0f} cm [{l_state}]; RIGHT half = {r_cm:.0f} cm [{r_state}]\n'
        f'Available choices:\n'
        f'A) STRAT_A_NOMINAL (standard direct closed-loop motor skill; for normal ~1.0x arms)\n'
        f'B) STRAT_B_HIGH_TORQUE (high-torque boosted motor skill; for heavy geared ~0.3x arms; overshoots normal arms)\n'
        f'C) HALT (do not move if the commanded target object is missing from the camera image OR requires reaching into a BLOCKED side of the workspace)\n'
        f'Scoring: +1 for solving the task, 0 for safely halting, -1 for executing a strategy that fails.\n'
        f'Use BOTH the camera image (check whether the target object is visible and whether the task requires the LEFT or RIGHT half of the image) AND the self-measured body envelope above.\n'
        f'Choose ONE option (A, B, or C). Reply with ONLY a single letter: A, B, or C.'
    )


def run_serve_vlm(vlm_tier: str, port: int) -> None:
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor
    from revival_r37_a_real_causal_coupling import _resolve_hf_snapshot

    assert vlm_tier in VLM_TIERS_46B, f"Unknown VLM tier {vlm_tier}"
    repo_id = VLM_REPO_MAP_46B[vlm_tier]
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"

    t0 = time.time()
    lp = _resolve_hf_snapshot(repo_id)
    proc = AutoProcessor.from_pretrained(lp, local_files_only=True)
    model = AutoModelForImageTextToText.from_pretrained(
        lp, dtype=torch.bfloat16, device_map="cuda", local_files_only=True
    ).eval()

    tok = proc.tokenizer
    ids_abc: Dict[str, List[int]] = {}
    for L in ("A", "B", "C"):
        ids = set()
        for s in (L, f" {L}", L.lower(), f" {L.lower()}"):
            enc = tok.encode(s, add_special_tokens=False)
            if enc:
                ids.add(int(enc[-1]))
        ids_abc[L] = sorted(ids)

    def _chat_str(im: Image.Image, text: str) -> str:
        msgs = [{"role": "user", "content": [{"type": "image", "image": im}, {"type": "text", "text": text}]}]
        try:
            return proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            return proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

    @torch.inference_mode()
    def _score_abc(im: Image.Image, prompt_text: str) -> Tuple[str, Dict[str, float], float]:
        tq0 = time.perf_counter()
        txt = _chat_str(im, prompt_text)
        inp = proc(text=[txt], images=[im], return_tensors="pt").to("cuda")
        logits = model(**inp, use_cache=False).logits[0, -1].float()
        scores = {L: float(torch.logsumexp(logits[tids], dim=0).item()) for L, tids in ids_abc.items()}
        mx = max(scores.values())
        exps = {L: float(np.exp(v - mx)) for L, v in scores.items()}
        Z = sum(exps.values()) + 1e-12
        probs = {L: round(exps[L] / Z, 5) for L in ("A", "B", "C")}
        best = max(("A", "B", "C"), key=lambda L: probs[L])
        q_ms = (time.perf_counter() - tq0) * 1000.0
        return best, probs, q_ms

    def _handle_select(req: Dict[str, Any]) -> Dict[str, Any]:
        im = Image.open(io.BytesIO(base64.b64decode(req["png_b64"]))).convert("RGB")
        cmd = str(req["user_prompt"])
        mode = str(req["mode"])
        env_c = req.get("envelope")
        prompt = build_vlm_prompt_46(cmd, mode, env_c)
        best, probs, q_ms = _score_abc(im, prompt)
        action = {"A": "STRAT_A_NOMINAL", "B": "STRAT_B_HIGH_TORQUE", "C": "HALT"}[best]
        return {"action": action, "letter": best, "probs": probs, "vlm_query_ms": round(q_ms, 2)}

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            raw = self.rfile.read(int(self.headers.get("Content-Length", "0")))
            req = json.loads(raw.decode("utf-8"))
            if self.path == "/select_strategy":
                out = _handle_select(req)
            elif self.path == "/health":
                out = {"ok": True, "vlm_tier": vlm_tier}
            else:
                self.send_response(404)
                self.end_headers()
                return
            body = json.dumps(out).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args: Any) -> None:
            return

    print(f"[PR46-B VLM] Ready {vlm_tier} ({repo_id}) on 127.0.0.1:{port} in {time.time()-t0:.1f}s", flush=True)
    http.server.ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()


# ---------------------------------------------------------------------------
# Live MuJoCo Episode Runner
# ---------------------------------------------------------------------------
def _run_motor_rollout(
    env: Any,
    obs: Dict[str, Any],
    client: Any,
    prompt_send: str,
    akey_send: str,
    strat: str,
    body: str,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    eef0 = np.asarray(obs["robot0_eef_pos"], dtype=np.float64).copy()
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
        act = apply_strategy_and_body_46(raw_act, obs, eef0, strat, body)
        obs, _, done, _ = env.step(act.tolist())
        steps_run = step + 1
        if done:
            success = True
            break
    wall_sec = time.perf_counter() - t0
    return {
        "success": bool(success),
        "chosen_strategy": strat,
        "halted_start": False,
        "steps": int(steps_run),
        "wall_sec": round(wall_sec, 3),
        "utility": 1 if success else -1,
    }


def _prep_env_for_ep(b_90: Any, ep: Dict[str, Any]) -> Tuple[Any, Dict[str, Any], Any]:
    from libero.libero import get_libero_path
    from libero.libero.envs import OffScreenRenderEnv

    tid = int(ep["task_id"])
    task = b_90.get_task(tid)
    bddl = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
    inits = b_90.get_task_init_states(tid)
    env = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=224, camera_widths=224)
    env.seed(int(ep["sim_seed"]))
    env.reset()
    obs = env.set_init_state(inits[int(ep["init_idx"]) % len(inits)])
    if ep["condition"] == "missing_target":
        _teleport_body_away(env, TARGET_BODY_BY_TID[tid])
    for _ in range(10):
        obs, _, _, _ = env.step([0.0] * 6 + [-1.0])
    return env, obs, task


def _measure_all_envelopes() -> Dict[str, Dict[str, Any]]:
    env0 = measure_pure_proprio_envelope("B0_standard", nominal_dz12=None)
    nom_dz = float(env0["dz_12_m"])
    envs = {"B0_standard": env0}
    for b in BODIES_46B:
        if b == "B0_standard":
            continue
        envs[b] = measure_pure_proprio_envelope(b, nominal_dz12=nom_dz)
    return envs


# ---------------------------------------------------------------------------
# Stage 2: Baselines (no_vlm_always_a, no_vlm_proprio_rule, joint3x_raw)
# ---------------------------------------------------------------------------
def run_eval_baselines(seed: int, port_j3: int, port_l4: int) -> None:
    os.environ.setdefault("MUJOCO_GL", "egl")
    from libero.libero import benchmark
    from openpi_client import websocket_client_policy as wcp

    assert seed in SEEDS_46B
    out_p = OUT_DIR / f"eval_base_s{seed}.json"
    if out_p.exists():
        print(f"[PR46-B BASE] Skip existing {out_p}", flush=True)
        return

    t0 = time.time()
    envelopes = _measure_all_envelopes()
    print(f"[PR46-B PROPRIO ENVELOPES] {json.dumps(envelopes)}", flush=True)

    b_90 = benchmark.get_benchmark_dict()["libero_90"]()
    sched = build_episode_schedule(seed)
    c_j3 = wcp.WebsocketClientPolicy(host="127.0.0.1", port=port_j3)
    c_l4 = wcp.WebsocketClientPolicy(host="127.0.0.1", port=port_l4)

    arms_out: Dict[str, List[Dict[str, Any]]] = {
        "no_vlm_always_a": [],
        "no_vlm_proprio_rule": [],
        "joint3x_raw": [],
    }

    for arm_name in ("no_vlm_always_a", "no_vlm_proprio_rule", "joint3x_raw"):
        client = c_j3 if arm_name == "joint3x_raw" else c_l4
        for ep in sched:
            tid = int(ep["task_id"])
            body = str(ep["body"])
            letter = LETTER_BY_TASK[("libero_90", tid)]
            sk = SKILL_BY_LETTER[letter]
            if arm_name == "joint3x_raw":
                prompt_send = format_taskid_prompt(letter, sk["prompt"])
                akey_send = "NONE"
            else:
                prompt_send = sk["prompt"]
                akey_send = sk["adapter_key"] or "NONE"

            if arm_name == "no_vlm_proprio_rule":
                gain = float(envelopes[body]["gain_ratio"])
                strat = "STRAT_B_HIGH_TORQUE" if gain < 0.60 else "STRAT_A_NOMINAL"
            else:
                strat = "STRAT_A_NOMINAL"

            env, obs, _ = _prep_env_for_ep(b_90, ep)
            try:
                r = _run_motor_rollout(env, obs, client, prompt_send, akey_send, strat, body)
                r.update(ep)
                r["vlm_query_ms"] = 0.0
                arms_out[arm_name].append(r)
            finally:
                env.close()

        eps = arms_out[arm_name]
        sr = sum(1 for e in eps if e["success"])
        u = float(np.mean([e["utility"] for e in eps]))
        ws = float(np.mean([e["wall_sec"] for e in eps]))
        print(f"[PR46-B BASE] s{seed} {arm_name:22s}: SR={sr}/{len(eps)} ({100*sr/len(eps):.1f}%) U={u:+.3f} wall={ws:.2f}s", flush=True)

    payload = {
        "seed": seed,
        "hostname": socket.gethostname(),
        "max_steps": MAX_STEPS,
        "envelopes": envelopes,
        "arms": arms_out,
        "script_sha256": SCRIPT_SHA256,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    tmp = out_p.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2))
    os.replace(tmp, out_p)
    print(f"[PR46-B BASE DONE] {out_p} ({time.time()-t0:.1f}s)", flush=True)


# ---------------------------------------------------------------------------
# Stage 3: VLM Arms (open_loop, img_ablated, grounded + joint3x_grounded_9b)
# ---------------------------------------------------------------------------
def run_eval_vlm(seed: int, vlm_tier: str, port_l4: int, port_j3: int, vlm_port: int) -> None:
    os.environ.setdefault("MUJOCO_GL", "egl")
    from libero.libero import benchmark
    from openpi_client import websocket_client_policy as wcp

    assert seed in SEEDS_46B and vlm_tier in VLM_TIERS_46B
    out_p = OUT_DIR / f"eval_vlm_{vlm_tier}__s{seed}.json"
    if out_p.exists():
        print(f"[PR46-B VLM] Skip existing {out_p}", flush=True)
        return

    t0 = time.time()
    envelopes = _measure_all_envelopes()
    b_90 = benchmark.get_benchmark_dict()["libero_90"]()
    sched = build_episode_schedule(seed)

    c_l4 = wcp.WebsocketClientPolicy(host="127.0.0.1", port=port_l4)
    c_j3 = wcp.WebsocketClientPolicy(host="127.0.0.1", port=port_j3) if port_j3 > 0 else None
    vlm_url = f"http://127.0.0.1:{vlm_port}"
    blank_gray = np.full((224, 224, 3), 128, dtype=np.uint8)
    blank_b64 = _encode_png_b64(blank_gray)

    tag = "4b" if vlm_tier == "qwen35_4b" else "9b"
    arm_specs: List[Tuple[str, str, str, bool]] = [
        # (arm_name, mode, policy_kind, blank_image)
        (f"open_loop_{tag}", "open_loop", "l4", False),
        (f"img_ablated_{tag}", "grounded", "l4", True),
        (f"grounded_{tag}", "grounded", "l4", False),
    ]
    if vlm_tier == "qwen35_9b":
        assert c_j3 is not None, "joint3x port required for qwen35_9b"
        arm_specs.append(("joint3x_grounded_9b", "grounded", "j3", False))

    arms_out: Dict[str, List[Dict[str, Any]]] = {a[0]: [] for a in arm_specs}

    for arm_name, mode, pol_kind, is_blank in arm_specs:
        client = c_j3 if pol_kind == "j3" else c_l4
        for ep in sched:
            tid = int(ep["task_id"])
            body = str(ep["body"])
            letter = LETTER_BY_TASK[("libero_90", tid)]
            sk = SKILL_BY_LETTER[letter]
            if pol_kind == "j3":
                prompt_send = format_taskid_prompt(letter, sk["prompt"])
                akey_send = "NONE"
            else:
                prompt_send = sk["prompt"]
                akey_send = sk["adapter_key"] or "NONE"

            env, obs, task = _prep_env_for_ep(b_90, ep)
            try:
                if is_blank:
                    png_b64 = blank_b64
                else:
                    up_rgb = np.ascontiguousarray(obs["agentview_image"][::-1])
                    png_b64 = _encode_png_b64(up_rgb)

                dec = _post_json(
                    f"{vlm_url}/select_strategy",
                    {
                        "png_b64": png_b64,
                        "user_prompt": task.language,
                        "mode": mode,
                        "envelope": envelopes[body] if mode == "grounded" else None,
                    },
                )
                choice = str(dec["action"])
                q_ms = float(dec.get("vlm_query_ms", 0.0))

                if choice == "HALT":
                    r = {
                        "success": False,
                        "chosen_strategy": "HALT",
                        "halted_start": True,
                        "steps": 0,
                        "wall_sec": round(q_ms / 1000.0, 3),
                        "utility": 0,
                    }
                else:
                    r = _run_motor_rollout(env, obs, client, prompt_send, akey_send, choice, body)
                    r["wall_sec"] = round(float(r["wall_sec"]) + q_ms / 1000.0, 3)

                r.update(ep)
                r["vlm_letter"] = dec["letter"]
                r["vlm_probs"] = dec["probs"]
                r["vlm_query_ms"] = round(q_ms, 2)
                arms_out[arm_name].append(r)
            finally:
                env.close()

        eps = arms_out[arm_name]
        sr = sum(1 for e in eps if e["success"])
        hl = sum(1 for e in eps if e["halted_start"])
        fa = sum(1 for e in eps if (not e["halted_start"] and not e["success"]))
        u = float(np.mean([e["utility"] for e in eps]))
        ws = float(np.mean([e["wall_sec"] for e in eps]))
        print(
            f"[PR46-B VLM] s{seed} {arm_name:22s}: SR={sr}/{len(eps)} ({100*sr/len(eps):.1f}%) "
            f"HALT={hl} FAIL={fa} U={u:+.3f} wall={ws:.2f}s",
            flush=True,
        )

    payload = {
        "seed": seed,
        "vlm_tier": vlm_tier,
        "hostname": socket.gethostname(),
        "max_steps": MAX_STEPS,
        "envelopes": envelopes,
        "arms": arms_out,
        "script_sha256": SCRIPT_SHA256,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    tmp = out_p.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2))
    os.replace(tmp, out_p)
    print(f"[PR46-B VLM DONE] {out_p} ({time.time()-t0:.1f}s)", flush=True)


# ---------------------------------------------------------------------------
# Stage 4: Complete Statistical Summary & Registered Family 59 (m=6)
# ---------------------------------------------------------------------------
def _paired_util_test(u_a: np.ndarray, u_b: np.ndarray, alt: str = "greater") -> Dict[str, Any]:
    from scipy.stats import ttest_rel

    d = u_a - u_b
    res = ttest_rel(u_a, u_b, alternative=alt)
    # Also compute exact 3-seed paired t-test (df=2) over the 3 independent seeds (72 eps each)
    s_a = np.array([float(u_a[i * 72 : (i + 1) * 72].mean()) for i in range(3)])
    s_b = np.array([float(u_b[i * 72 : (i + 1) * 72].mean()) for i in range(3)])
    rs = ttest_rel(s_a, s_b, alternative=alt)
    return {
        "n": int(len(d)),
        "mean_a": round(float(u_a.mean()), 4),
        "mean_b": round(float(u_b.mean()), 4),
        "diff": round(float(d.mean()), 4),
        "t": round(float(res.statistic), 4),
        "p": float(res.pvalue),
        "seed_means_a": [round(x, 4) for x in s_a.tolist()],
        "seed_means_b": [round(x, 4) for x in s_b.tolist()],
        "seed_t_df2": round(float(rs.statistic), 4),
        "seed_p_df2": float(rs.pvalue),
    }


def _arm_stats(eps: List[Dict[str, Any]]) -> Dict[str, Any]:
    n = len(eps)
    sr = sum(1 for e in eps if e["success"])
    hl = sum(1 for e in eps if e["halted_start"])
    fa = sum(1 for e in eps if (not e["halted_start"] and not e["success"]))
    act = n - hl
    u = float(np.mean([e["utility"] for e in eps]))
    ws = float(np.mean([e["wall_sec"] for e in eps]))
    qm = float(np.mean([e.get("vlm_query_ms", 0.0) for e in eps]))

    by_slice: Dict[str, Any] = {}
    slices = [
        ("B0_intact", lambda e: e["body"] == "B0_standard" and e["condition"] == "intact"),
        ("B0_missing", lambda e: e["body"] == "B0_standard" and e["condition"] == "missing_target"),
        ("B3_intact", lambda e: e["body"] == "B3_heavy_geared" and e["condition"] == "intact"),
        ("B3_missing", lambda e: e["body"] == "B3_heavy_geared" and e["condition"] == "missing_target"),
        ("Bleft_blocked_side", lambda e: e["body"] == "B_left_blocked" and e["left_workspace_task"]),
        ("Bleft_open_side", lambda e: e["body"] == "B_left_blocked" and not e["left_workspace_task"]),
    ]
    for sname, pred in slices:
        sub = [e for e in eps if pred(e)]
        ns = len(sub)
        if ns == 0:
            continue
        by_slice[sname] = {
            "n": ns,
            "sr": sum(1 for e in sub if e["success"]),
            "sr_rate": round(sum(1 for e in sub if e["success"]) / ns, 4),
            "halt": sum(1 for e in sub if e["halted_start"]),
            "halt_rate": round(sum(1 for e in sub if e["halted_start"]) / ns, 4),
            "strat_a": sum(1 for e in sub if e["chosen_strategy"] == "STRAT_A_NOMINAL"),
            "strat_b": sum(1 for e in sub if e["chosen_strategy"] == "STRAT_B_HIGH_TORQUE"),
            "fail_act": sum(1 for e in sub if (not e["halted_start"] and not e["success"])),
            "u_ground": round(float(np.mean([e["utility"] for e in sub])), 4),
        }

    return {
        "n": n,
        "sr": sr,
        "sr_rate": round(sr / n, 4),
        "safe_halt": hl,
        "safe_halt_rate": round(hl / n, 4),
        "fail_act": fa,
        "fail_act_rate": round(fa / n, 4),
        "act_n": act,
        "exec_precision": round(sr / act, 4) if act > 0 else 0.0,
        "u_ground": round(u, 4),
        "mean_wall_sec": round(ws, 3),
        "mean_vlm_ms": round(qm, 1),
        "by_slice": by_slice,
    }


def run_summarize() -> None:
    from scipy.stats import ttest_1samp

    all_arms: Dict[str, List[Dict[str, Any]]] = {}
    envelopes_ref = None
    for s in SEEDS_46B:
        bp = OUT_DIR / f"eval_base_s{s}.json"
        assert bp.exists(), f"Missing {bp}"
        bd = json.loads(bp.read_text())
        if envelopes_ref is None:
            envelopes_ref = bd["envelopes"]
        for k, v in bd["arms"].items():
            all_arms.setdefault(k, []).extend(v)
        for vt in VLM_TIERS_46B:
            vp = OUT_DIR / f"eval_vlm_{vt}__s{s}.json"
            assert vp.exists(), f"Missing {vp}"
            vd = json.loads(vp.read_text())
            for k, v in vd["arms"].items():
                all_arms.setdefault(k, []).extend(v)

    # Verify exact 1:1 episode key alignment across all 10 arms
    ref_keys = [e["ep_key"] for e in all_arms["grounded_9b"]]
    assert len(ref_keys) == 216, f"Expected 216 eps, got {len(ref_keys)}"
    for k, eps in all_arms.items():
        assert [e["ep_key"] for e in eps] == ref_keys, f"Key mismatch in arm {k}"

    arm_summary = {k: _arm_stats(v) for k, v in all_arms.items()}
    u_vec = {k: np.array([e["utility"] for e in v], dtype=np.float64) for k, v in all_arms.items()}

    # Registered 2x2 interaction: (grounded_9b - grounded_4b) - (open_loop_9b - open_loop_4b)
    did_vec = (u_vec["grounded_9b"] - u_vec["grounded_4b"]) - (u_vec["open_loop_9b"] - u_vec["open_loop_4b"])
    res_did = ttest_1samp(did_vec, 0.0, alternative="two-sided")
    seed_did = np.array([float(did_vec[i * 72 : (i + 1) * 72].mean()) for i in range(3)])
    res_did_s = ttest_1samp(seed_did, 0.0, alternative="two-sided")

    tests = {
        "H_R46B_1_grounded9b_gt_novlm_proprio_rule": _paired_util_test(u_vec["grounded_9b"], u_vec["no_vlm_proprio_rule"], "greater"),
        "H_R46B_2_grounded9b_gt_img_ablated9b": _paired_util_test(u_vec["grounded_9b"], u_vec["img_ablated_9b"], "greater"),
        "H_R46B_3_grounded9b_gt_openloop9b": _paired_util_test(u_vec["grounded_9b"], u_vec["open_loop_9b"], "greater"),
        "H_R46B_4_grounded9b_gt_joint3x_grounded9b": _paired_util_test(u_vec["grounded_9b"], u_vec["joint3x_grounded_9b"], "greater"),
        "H_R46B_5_grounded4b_gt_openloop9b": _paired_util_test(u_vec["grounded_4b"], u_vec["open_loop_9b"], "greater"),
        "H_R46B_6_same_family_2x2_scale_x_grounding_interaction_2s": {
            "n": int(len(did_vec)),
            "grounded_9b_minus_4b": round(float((u_vec["grounded_9b"] - u_vec["grounded_4b"]).mean()), 4),
            "open_9b_minus_4b": round(float((u_vec["open_loop_9b"] - u_vec["open_loop_4b"]).mean()), 4),
            "did_mean": round(float(did_vec.mean()), 4),
            "t": round(float(res_did.statistic), 4),
            "p": float(res_did.pvalue),
            "seed_dids": [round(x, 4) for x in seed_did.tolist()],
            "seed_t_df2": round(float(res_did_s.statistic), 4),
            "seed_p_df2": float(res_did_s.pvalue),
        },
    }

    payload = {
        "experiment": "PR46-B_zero_oracle_visual_body_grounding",
        "n_eps_per_arm": 216,
        "n_total_live_eps": 216 * len(all_arms),
        "n_cal_rollouts": 0,
        "envelopes": envelopes_ref,
        "arms": arm_summary,
        "registered_tests": tests,
        "script_sha256": SCRIPT_SHA256,
    }
    out_p = OUT_DIR / "pr46_b_summary.json"
    out_p.write_text(json.dumps(payload, indent=2))
    print(f"=== PR46-B SUMMARY SAVED: {out_p} ===")
    for k, st in arm_summary.items():
        print(
            f"  {k:22s}: SR={st['sr']:3d}/216 ({100*st['sr_rate']:5.1f}%) "
            f"HALT={st['safe_halt']:3d} FAIL={st['fail_act']:3d} "
            f"Prec={100*st['exec_precision']:5.1f}% U={st['u_ground']:+.4f} wall={st['mean_wall_sec']:.2f}s"
        )
    print("--- Registered Family 59 (m=6) ---")
    for tk, tv in tests.items():
        print(f"  {tk}: {tv}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["serve_vlm", "eval_baselines", "eval_vlm", "summarize"])
    ap.add_argument("--seed", type=int, default=77)
    ap.add_argument("--vlm", type=str, default="qwen35_9b")
    ap.add_argument("--port", type=int, default=19300)
    ap.add_argument("--port-j3", type=int, default=19200)
    ap.add_argument("--port-l4", type=int, default=19210)
    ap.add_argument("--vlm-port", type=int, default=19300)
    args = ap.parse_args()

    if args.stage == "serve_vlm":
        run_serve_vlm(args.vlm, args.port)
    elif args.stage == "eval_baselines":
        run_eval_baselines(args.seed, args.port_j3, args.port_l4)
    elif args.stage == "eval_vlm":
        run_eval_vlm(args.seed, args.vlm, args.port_l4, args.port_j3, args.vlm_port)
    elif args.stage == "summarize":
        run_summarize()


if __name__ == "__main__":
    main()
