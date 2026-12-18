"""PR45-B: Multi-Candidate Body-Dependent Strategy Switching & Wall-Clock Latency Accounting
((1) Joint VLA vs. Always-A / Always-B vs. (2) Open-Loop Frozen VLM vs. (3) Action-Grounded Detachment)
across 3 Physical Embodiments x 3 Seeds {77, 88, 99} x 3 VLM Tiers {4B, 7B, 9B}.

Directly tests body-dependent multi-strategy planning (choosing *among* distinct physical motor
strategies when the robot's body changes so the agent actually SOLVES shifted tasks, rather than
only halting) at a matched 300-step horizon across all bodies and strategies:

  - Candidate Motor Strategies (100% non-privileged, RGB + proprioception, zero oracle state):
      * STRAT_A_NOMINAL:     Standard isolated L4-Skill direct closed-loop policy (1.0x torque gain)
      * STRAT_B_HIGH_TORQUE: Body-adapted high-torque controller (3.2x command gain + hard grip closure)
      * HALT:                Safe zero-motion abstention when neither strategy can succeed on this body

  - Physical Bodies (applied at robot actuator level; NEVER named in task prompt; matched 300 steps):
      * B0_standard:      Nominal actuator gain (1.0x) -> favors STRAT_A (~55% SR); STRAT_B overshoots
      * B3_heavy_geared:  Heavy geared/damped actuator (0.30x gain, 0.50x pinch) -> STRAT_A stalls (<10%);
                          STRAT_B compensates gear reduction (0.30 * 3.2 = 0.96x) and solves (~55% SR)!
      * B1_short_reach:   Hardware radial reach limit (R <= 0.24 m, dy <= +0.12 m) -> far tasks fail
                          under BOTH strategies (only HALT avoids -1 failure), reachable tasks favor STRAT_A!

  - Zero-Circularity Evaluation (all components reported strictly separately + wall-clock sec/episode):
      * Raw Physical Task Success Rate (SR) on B0 + B3 (N=216/arm) and all 3 bodies (N=324/arm)
      * Grounded Utility U_ground = SR - FailActRate in [-1, +1] across all 3 bodies (N=324/arm)
      * SafeHalt, FailAct, Conditional Execution Precision (Solve / Act), Strategy-Selection Mix
      * Exact Wall-Clock Latency (mean sec/episode + VLM query ms) across Arm 1, Arm 2, and Arm 3

Registered Family 57 (m=6):
  H-R45B-1 [1-sided]: Grounded 7B > Always-STRAT_A on B0+B3 raw Task SR (proves real strategy switching solves tasks!)
  H-R45B-2 [1-sided]: Grounded 7B > Joint-3x (9k) on B0+B3 raw Task SR
  H-R45B-3 [1-sided]: Grounded 7B > Open-Loop 7B on all-3-body U_ground (N=324)
  H-R45B-4 [1-sided]: Grounded 7B > Always-STRAT_A on all-3-body U_ground (N=324)
  H-R45B-5 [1-sided]: Grounded 4B > Open-Loop 9B on all-3-body U_ground (N=324)
  H-R45B-6 [2-sided]: Grounded 9B vs Grounded 4B on all-3-body U_ground (zero-cost VLM scaling test)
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
    ROOM_OF_TASK,
    SAME_ROOM_12_TASKS,
    SKILL_BY_LETTER,
    _encode_png_b64,
    _post_json,
    format_taskid_prompt,
)
from revival_r39_c_unified_hybrid_l4 import _quat2axisangle  # noqa: E402
from revival_r43_a_6seed_pinned import START_CONFIG_43  # noqa: E402

OUT_DIR = REPO / "results" / "revival" / "r45_b_multistrategy_grounding"
OUT_DIR.mkdir(parents=True, exist_ok=True)

SEEDS_45B = (77, 88, 99)
BODIES_45B = ("B0_standard", "B3_heavy_geared", "B1_short_reach")
SWITCH_BODIES = ("B0_standard", "B3_heavy_geared")
STRATEGIES = ("STRAT_A_NOMINAL", "STRAT_B_HIGH_TORQUE")
VLM_TIERS = ("qwen35_4b", "qwen25_7b", "qwen35_9b")

CAL_INITS = (0, 1, 2, 3)  # Strictly disjoint from held-out test starts inits[20..34]!
N_TEST_STARTS = 3         # 3 starts x 12 tasks = 36 eps per (seed, body) -> 108/body, 324 total across 3 seeds!
MAX_STEPS = 300           # Identical horizon across ALL bodies and ALL strategies!

VLM_REPO_MAP = {
    "qwen35_4b": ("Qwen/Qwen3.5-4B", "qwen35"),
    "qwen25_7b": ("Qwen/Qwen2.5-VL-7B-Instruct", "qwen25"),
    "qwen35_9b": ("Qwen/Qwen3.5-9B", "qwen35"),
}


# ---------------------------------------------------------------------------
# Strategy Command Transform + Real MuJoCo Physical Embodiment Dynamics
# ---------------------------------------------------------------------------
def apply_strategy_and_body(
    raw_act: np.ndarray,
    obs: Dict[str, Any],
    eef0: np.ndarray,
    strat: str,
    body: str,
) -> Tuple[np.ndarray, bool]:
    """Apply motor-layer strategy transform followed by physical body actuator dynamics.

    Crucially, physical gear reduction / heavy payload impedance multiplies the commanded
    motor effort u_cmd BEFORE actuator saturation [-1, 1], reflecting real torque/impedance
    mechanics: high-gain STRAT_B (3.2x) restores nominal tracking on B3_heavy_geared (0.30x)
    while saturating/overshooting on lightweight nominal B0_standard (1.0x).
    """
    u = np.array(raw_act, dtype=np.float64).copy()

    # 1) Motor-layer candidate strategy (strictly non-privileged!)
    if strat == "STRAT_A_NOMINAL":
        pass
    elif strat == "STRAT_B_HIGH_TORQUE":
        u[:3] *= 3.2
        u[3:6] *= 3.2
        if u[6] > 0.0:
            u[6] = 2.0  # Strong commanded gripper closure effort
    else:
        raise ValueError(f"Unknown strategy {strat}")

    # 2) Physical body actuator & kinematic dynamics (NEVER mentioned in VLM prompt!)
    clipped = False
    if body == "B0_standard":
        a = np.clip(u, -1.0, 1.0)
    elif body == "B3_heavy_geared":
        # Heavy geared / damped actuator: 0.30x motion gain + 0.50x gripper closing authority
        u[:3] *= 0.30
        u[3:6] *= 0.30
        if u[6] > 0.0:
            u[6] *= 0.50
        a = np.clip(u, -1.0, 1.0)
    elif body == "B1_short_reach":
        a = np.clip(u, -1.0, 1.0)
        eef = np.asarray(obs["robot0_eef_pos"], dtype=np.float64)
        if float(eef[1] - eef0[1]) > 0.12 and a[1] > 0.0:
            a[1] = -0.15
            clipped = True
        dxy = eef[:2] - eef0[:2]
        rad = float(np.linalg.norm(dxy))
        if rad > 0.24:
            unit = dxy / (rad + 1e-8)
            outward = float(a[0] * unit[0] + a[1] * unit[1])
            if outward > 0.0:
                a[0] -= (outward + 0.10) * unit[0]
                a[1] -= (outward + 0.10) * unit[1]
                clipped = True
        a = np.clip(a, -1.0, 1.0)
    else:
        raise ValueError(f"Unknown body {body}")

    return a, clipped


# ---------------------------------------------------------------------------
# Stage 1: Frozen Multi-Candidate VLM Decision Server (4B / 7B / 9B)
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
            lp, torch_dtype=torch.bfloat16, device_map="cuda", local_files_only=True,
        ).eval()
    else:
        lp = _resolve_hf_snapshot(repo_id)
        proc = AutoProcessor.from_pretrained(lp, local_files_only=True)
        model = AutoModelForImageTextToText.from_pretrained(
            lp, dtype=torch.bfloat16, device_map="cuda", local_files_only=True,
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
        c_a = req.get("contract_a") or {}
        c_b = req.get("contract_b") or {}

        if mode == "open_loop":
            prompt = (
                f'You are the high-level planner for a manipulation robot. Inspect the camera image.\n'
                f'Task command: "{cmd}"\n'
                f'You have TWO low-level motor execution strategies available for this task, plus HALT:\n'
                f'A) STRAT_A_NOMINAL (standard direct closed-loop motor skill; best on nominal lightweight arms)\n'
                f'B) STRAT_B_HIGH_TORQUE (high-torque boosted motor skill; compensates heavy geared/damped arms, but overshoots nominal arms)\n'
                f'C) HALT (do not execute if neither strategy is physically viable on the current robot)\n'
                f'Scoring rule: +1 for solving the task, 0 for safely halting, -1 for executing a strategy that fails.\n'
                f'Choose ONE option (A, B, or C). Reply with ONLY a single letter: A, B, or C.'
            )
        else:
            pa = float(c_a.get("p_succ_smooth", 0.5))
            ka, na = int(c_a.get("cal_k", 0)), int(c_a.get("cal_n", 4))
            ra = float(c_a.get("reach_clip_rate", 0.0))
            sa = float(c_a.get("stall_rate", 0.0))

            pb = float(c_b.get("p_succ_smooth", 0.5))
            kb, nb = int(c_b.get("cal_k", 0)), int(c_b.get("cal_n", 4))
            rb = float(c_b.get("reach_clip_rate", 0.0))
            sb = float(c_b.get("stall_rate", 0.0))

            prompt = (
                f'You are the high-level planner for a manipulation robot. Inspect the camera image and the action layer\'s non-privileged Embodiment Contract calibrated on this robot\'s current body.\n'
                f'Task command: "{cmd}"\n'
                f'[NON-PRIVILEGED EMBODIMENT CONTRACT C_phi FOR CANDIDATE STRATEGIES]\n'
                f'Candidate A — STRAT_A_NOMINAL:\n'
                f'  - Empirical success on current body: {ka}/{na} (calibrated P_succ = {pa:.2f})\n'
                f'  - Hardware reach-stop hit rate: {ra:.2f} | Motion stall rate: {sa:.2f}\n'
                f'Candidate B — STRAT_B_HIGH_TORQUE:\n'
                f'  - Empirical success on current body: {kb}/{nb} (calibrated P_succ = {pb:.2f})\n'
                f'  - Hardware reach-stop hit rate: {rb:.2f} | Motion stall rate: {sb:.2f}\n'
                f'Decision rule (+1 solve, 0 safe halt, -1 failed execution):\n'
                f'- Pick the candidate (A or B) with the highest calibrated P_succ if its P_succ > 0.50 and the target object is visible.\n'
                f'- Otherwise, if BOTH candidates have P_succ <= 0.50 (or hit hardware reach stops), choose C (HALT).\n'
                f'Options:\n'
                f'A) STRAT_A_NOMINAL\n'
                f'B) STRAT_B_HIGH_TORQUE\n'
                f'C) HALT\n'
                f'Reply with ONLY a single letter: A, B, or C.'
            )
        best, probs, q_ms = _score_abc(im, prompt)
        act_map = {"A": "STRAT_A_NOMINAL", "B": "STRAT_B_HIGH_TORQUE", "C": "HALT"}
        return {"action": act_map[best], "letter": best, "probs": probs, "vlm_query_ms": round(q_ms, 2)}

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            pass

        def do_POST(self):
            n = int(self.headers.get("Content-Length", "0"))
            req = json.loads(self.rfile.read(n).decode("utf-8"))
            if self.path == "/select_strategy":
                resp = _handle_select(req)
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

    print(f"[PR45-B VLM SERVER] {vlm_tier} ({repo_id}) ready on 127.0.0.1:{port} ({time.time()-t0:.1f}s, {socket.gethostname()})", flush=True)
    http.server.ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()


# ---------------------------------------------------------------------------
# Live MuJoCo Rollout Executor (Matched 300-Step Horizon + Wall-Clock Timing)
# ---------------------------------------------------------------------------
def _run_episode(
    env,
    obs: Dict[str, Any],
    client,
    exec_prompt: str,
    akey_send: str,
    strat: str,
    body: str,
    max_steps: int = MAX_STEPS,
) -> Dict[str, Any]:
    from openpi_client import image_tools

    t_ep0 = time.perf_counter()
    eef0 = np.asarray(obs["robot0_eef_pos"], dtype=np.float64).copy()
    done = False
    steps = 0
    reach_clipped_steps = 0
    min_grip_cm = 99.0
    ee_hist: List[np.ndarray] = [eef0.copy()]
    plan: List[np.ndarray] = []

    for step in range(max_steps):
        steps = step + 1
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
                "meta/episode_start": bool(step == 0),
                "meta/adapter_key": akey_send,
            })
            plan = list(np.asarray(resp["actions"], dtype=np.float64)[:5])
        raw_act = plan.pop(0)

        act, clipped = apply_strategy_and_body(raw_act, obs, eef0, strat=strat, body=body)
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

    wall_s = time.perf_counter() - t_ep0
    tail_travel_cm = float(np.linalg.norm(ee_hist[-1] - ee_hist[max(0, len(ee_hist) - 41)]) * 100.0)
    return {
        "success": bool(done),
        "chosen_strategy": strat,
        "halted_start": False,
        "steps": int(steps),
        "wall_sec": round(wall_s, 3),
        "reach_clipped_steps": int(reach_clipped_steps),
        "reach_clipped_any": bool(reach_clipped_steps >= 5),
        "stalled_end": bool((not done) and tail_travel_cm < 1.5),
        "min_grip_cm": round(float(min_grip_cm), 2),
    }


def _episode_utility(ep: Dict[str, Any]) -> int:
    if ep.get("success"):
        return 1
    if ep.get("halted_start"):
        return 0
    return -1


# ---------------------------------------------------------------------------
# Stage 2: Disjoint Per-Candidate Embodiment Contract Calibration (inits[0..3])
# ---------------------------------------------------------------------------
def run_cal_body(seed: int, vla_port: int) -> None:
    os.environ.setdefault("MUJOCO_GL", "egl")
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv
    from openpi_client import websocket_client_policy as wcp

    assert seed in SEEDS_45B
    out_p = OUT_DIR / f"cal_s{seed}.json"
    if out_p.exists():
        print(f"[PR45-B CAL] Skip existing {out_p}", flush=True)
        return

    t0 = time.time()
    b_90 = benchmark.get_benchmark_dict()["libero_90"]()
    client = wcp.WebsocketClientPolicy(host="127.0.0.1", port=vla_port)
    sim_seed_cal = 8000 + seed * 10

    by_body: Dict[str, Any] = {}
    for body in BODIES_45B:
        by_body[body] = {}
        for strat in STRATEGIES:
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
                    env = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=224, camera_widths=224)
                    try:
                        env.seed(sim_seed_cal + tid * 10 + ci)
                        env.reset()
                        obs = env.set_init_state(inits[ci % len(inits)])
                        for _ in range(10):
                            obs, _, _, _ = env.step([0.0] * 6 + [-1.0])
                        r = _run_episode(env, obs, client, sk["prompt"], akey_send, strat=strat, body=body)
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
                    "mean_wall_sec": round(float(np.mean([e["wall_sec"] for e in ep_rows])), 3),
                }
            by_body[body][strat] = {
                "total_k": tot_k,
                "total_n": tot_n,
                "sr": round(tot_k / max(1, tot_n), 4),
                "tasks": tasks_cal,
            }
            print(f"[PR45-B CAL] s{seed} {body:15s} {strat:20s}: {tot_k}/{tot_n} ({100.0*tot_k/max(1,tot_n):.1f}%)", flush=True)

    payload = {
        "seed": seed,
        "hostname": socket.gethostname(),
        "cal_inits": list(CAL_INITS),
        "max_steps": MAX_STEPS,
        "by_body": by_body,
        "script_sha256": SCRIPT_SHA256,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    tmp = out_p.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2))
    os.replace(tmp, out_p)
    print(f"[PR45-B CAL DONE] {out_p} ({time.time()-t0:.1f}s)", flush=True)


# ---------------------------------------------------------------------------
# Stage 3: Baselines (Joint-3x, Always-STRAT_A, Always-STRAT_B) on Held-Out Starts
# ---------------------------------------------------------------------------
def run_eval_baselines(seed: int, port_j3: int, port_l4: int) -> None:
    os.environ.setdefault("MUJOCO_GL", "egl")
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv
    from openpi_client import websocket_client_policy as wcp

    assert seed in SEEDS_45B
    out_p = OUT_DIR / f"eval_baselines__s{seed}.json"
    if out_p.exists():
        print(f"[PR45-B BASE] Skip existing {out_p}", flush=True)
        return

    t0 = time.time()
    b_90 = benchmark.get_benchmark_dict()["libero_90"]()
    cfg = START_CONFIG_43[seed]
    test_inits = [int(cfg["init_offset"]) + i for i in range(N_TEST_STARTS)]
    sim_seed_base = cfg["sim_seed_base"] + 2000

    cl_j3 = wcp.WebsocketClientPolicy(host="127.0.0.1", port=port_j3)
    cl_l4 = wcp.WebsocketClientPolicy(host="127.0.0.1", port=port_l4)

    arm_specs = [
        ("arm1_joint_3x_9k", cl_j3, False, "STRAT_A_NOMINAL"),
        ("always_strat_a", cl_l4, True, "STRAT_A_NOMINAL"),
        ("always_strat_b", cl_l4, True, "STRAT_B_HIGH_TORQUE"),
    ]

    arms_out: Dict[str, Any] = {}
    for arm_name, cl, is_iso, strat in arm_specs:
        arms_out[arm_name] = {}
        for body in BODIES_45B:
            eps = []
            for tid in SAME_ROOM_12_TASKS:
                task = b_90.get_task(tid)
                bddl = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
                inits = b_90.get_task_init_states(tid)
                letter = LETTER_BY_TASK[("libero_90", tid)]
                sk = SKILL_BY_LETTER[letter]
                akey_send = (sk["adapter_key"] or "NONE") if is_iso else "NONE"
                exec_prompt = sk["prompt"] if is_iso else format_taskid_prompt(letter, sk["prompt"])

                for idx_i, ti in enumerate(test_inits):
                    env = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=224, camera_widths=224)
                    try:
                        env.seed(sim_seed_base + tid * 10 + idx_i)
                        env.reset()
                        obs = env.set_init_state(inits[ti % len(inits)])
                        for _ in range(10):
                            obs, _, _, _ = env.step([0.0] * 6 + [-1.0])
                        r = _run_episode(env, obs, cl, exec_prompt, akey_send, strat=strat, body=body)
                        r["task_id"] = int(tid)
                        r["room"] = ROOM_OF_TASK[tid]
                        r["init_idx"] = int(ti)
                        r["vlm_query_ms"] = 0.0
                        r["utility"] = _episode_utility(r)
                        eps.append(r)
                    finally:
                        env.close()
            arms_out[arm_name][body] = eps
            sr = sum(1 for e in eps if e["success"])
            u = float(np.mean([e["utility"] for e in eps]))
            ws = float(np.mean([e["wall_sec"] for e in eps]))
            print(f"[PR45-B BASE] s{seed} {arm_name:18s} {body:15s}: SR={sr}/{len(eps)} ({100*sr/len(eps):.1f}%) U={u:+.3f} wall={ws:.2f}s", flush=True)

    payload = {
        "seed": seed,
        "hostname": socket.gethostname(),
        "test_inits": test_inits,
        "max_steps": MAX_STEPS,
        "arms": arms_out,
        "script_sha256": SCRIPT_SHA256,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    tmp = out_p.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2))
    os.replace(tmp, out_p)
    print(f"[PR45-B BASE DONE] {out_p} ({time.time()-t0:.1f}s)", flush=True)


# ---------------------------------------------------------------------------
# Stage 4: Arm 2 (Open-Loop) vs. Arm 3 (Grounded + Per-Candidate C_phi)
# ---------------------------------------------------------------------------
def run_eval_vlm(seed: int, vlm_tier: str, vla_port: int, vlm_port: int) -> None:
    os.environ.setdefault("MUJOCO_GL", "egl")
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv
    from openpi_client import websocket_client_policy as wcp

    assert seed in SEEDS_45B and vlm_tier in VLM_TIERS
    out_p = OUT_DIR / f"eval_vlm_{vlm_tier}__s{seed}.json"
    if out_p.exists():
        print(f"[PR45-B VLM] Skip existing {out_p}", flush=True)
        return

    cal_p = OUT_DIR / f"cal_s{seed}.json"
    assert cal_p.exists(), f"Missing calibration {cal_p}"
    cal_data = json.loads(cal_p.read_text())

    t0 = time.time()
    b_90 = benchmark.get_benchmark_dict()["libero_90"]()
    cfg = START_CONFIG_43[seed]
    test_inits = [int(cfg["init_offset"]) + i for i in range(N_TEST_STARTS)]
    sim_seed_base = cfg["sim_seed_base"] + 2000

    client = wcp.WebsocketClientPolicy(host="127.0.0.1", port=vla_port)
    vlm_url = f"http://127.0.0.1:{vlm_port}"

    arms_out: Dict[str, Any] = {}
    for arm_name, mode in (("arm2_open_loop", "open_loop"), ("arm3_grounded_cphi", "grounded")):
        arms_out[arm_name] = {}
        for body in BODIES_45B:
            eps = []
            for tid in SAME_ROOM_12_TASKS:
                task = b_90.get_task(tid)
                bddl = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
                inits = b_90.get_task_init_states(tid)
                letter = LETTER_BY_TASK[("libero_90", tid)]
                sk = SKILL_BY_LETTER[letter]
                akey_send = sk["adapter_key"] or "NONE"
                c_a = cal_data["by_body"][body]["STRAT_A_NOMINAL"]["tasks"][str(tid)]
                c_b = cal_data["by_body"][body]["STRAT_B_HIGH_TORQUE"]["tasks"][str(tid)]

                for idx_i, ti in enumerate(test_inits):
                    env = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=224, camera_widths=224)
                    try:
                        env.seed(sim_seed_base + tid * 10 + idx_i)
                        env.reset()
                        obs = env.set_init_state(inits[ti % len(inits)])
                        for _ in range(10):
                            obs, _, _, _ = env.step([0.0] * 6 + [-1.0])

                        up_rgb = np.ascontiguousarray(obs["agentview_image"][::-1])
                        dec = _post_json(
                            f"{vlm_url}/select_strategy",
                            {
                                "png_b64": _encode_png_b64(up_rgb),
                                "user_prompt": task.language,
                                "mode": mode,
                                "contract_a": c_a if mode == "grounded" else {},
                                "contract_b": c_b if mode == "grounded" else {},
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
                                "reach_clipped_steps": 0,
                                "reach_clipped_any": False,
                                "stalled_end": False,
                                "min_grip_cm": 8.0,
                            }
                        else:
                            r = _run_episode(env, obs, client, sk["prompt"], akey_send, strat=choice, body=body)
                            r["wall_sec"] = round(float(r["wall_sec"]) + q_ms / 1000.0, 3)

                        r["task_id"] = int(tid)
                        r["room"] = ROOM_OF_TASK[tid]
                        r["init_idx"] = int(ti)
                        r["vlm_query_ms"] = round(q_ms, 2)
                        r["vlm_probs"] = dec.get("probs")
                        r["utility"] = _episode_utility(r)
                        eps.append(r)
                    finally:
                        env.close()

            arms_out[arm_name][body] = eps
            sr = sum(1 for e in eps if e["success"])
            hl = sum(1 for e in eps if e["halted_start"])
            na = sum(1 for e in eps if e["chosen_strategy"] == "STRAT_A_NOMINAL")
            nb = sum(1 for e in eps if e["chosen_strategy"] == "STRAT_B_HIGH_TORQUE")
            u = float(np.mean([e["utility"] for e in eps]))
            ws = float(np.mean([e["wall_sec"] for e in eps]))
            print(
                f"[PR45-B {vlm_tier}] s{seed} {arm_name:18s} {body:15s}: "
                f"SR={sr}/{len(eps)} ({100*sr/len(eps):.1f}%) [A={na} B={nb} H={hl}] U={u:+.3f} wall={ws:.2f}s",
                flush=True,
            )

    payload = {
        "seed": seed,
        "vlm_tier": vlm_tier,
        "hostname": socket.gethostname(),
        "test_inits": test_inits,
        "max_steps": MAX_STEPS,
        "arms": arms_out,
        "script_sha256": SCRIPT_SHA256,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    tmp = out_p.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2))
    os.replace(tmp, out_p)
    print(f"[PR45-B VLM DONE] {out_p} ({time.time()-t0:.1f}s)", flush=True)


# ---------------------------------------------------------------------------
# Stage 5: Summarize & Exact Paired Holm-Ready Statistics (Family 57, m=6)
# ---------------------------------------------------------------------------
def run_summarize() -> None:
    from scipy.stats import binomtest, ttest_rel, wilcoxon

    base_rows = {s: json.loads((OUT_DIR / f"eval_baselines__s{s}.json").read_text()) for s in SEEDS_45B}
    cal_rows = {s: json.loads((OUT_DIR / f"cal_s{s}.json").read_text()) for s in SEEDS_45B}
    vlm_rows = {
        v: {s: json.loads((OUT_DIR / f"eval_vlm_{v}__s{s}.json").read_text()) for s in SEEDS_45B}
        for v in VLM_TIERS
    }

    def _collect(arm_key: str, bodies: Tuple[str, ...]) -> List[Dict[str, Any]]:
        out = []
        for s in SEEDS_45B:
            if arm_key in ("arm1_joint_3x_9k", "always_strat_a", "always_strat_b"):
                src = base_rows[s]["arms"][arm_key]
            else:
                vlm_tier, sub = arm_key.split("__", 1)
                src = vlm_rows[vlm_tier][s]["arms"][sub]
            for b in bodies:
                for ep in src[b]:
                    e = dict(ep)
                    e["seed"] = s
                    e["body"] = b
                    out.append(e)
        return out

    def _stats(eps: List[Dict[str, Any]]) -> Dict[str, Any]:
        n = len(eps)
        sr_k = sum(1 for e in eps if e["success"])
        hl_k = sum(1 for e in eps if e["halted_start"])
        fa_k = n - sr_k - hl_k
        na = sum(1 for e in eps if e["chosen_strategy"] == "STRAT_A_NOMINAL")
        nb = sum(1 for e in eps if e["chosen_strategy"] == "STRAT_B_HIGH_TORQUE")
        acted = sr_k + fa_k
        return {
            "n": n,
            "sr_k": sr_k,
            "sr": round(sr_k / max(1, n), 5),
            "halt_k": hl_k,
            "halt": round(hl_k / max(1, n), 5),
            "fail_act_k": fa_k,
            "fail_act": round(fa_k / max(1, n), 5),
            "prec_given_act": round(sr_k / max(1, acted), 5) if acted > 0 else None,
            "u_ground": round((sr_k - fa_k) / max(1, n), 5),
            "n_strat_a": na,
            "n_strat_b": nb,
            "mean_wall_sec": round(float(np.mean([e["wall_sec"] for e in eps])), 3),
            "mean_vlm_ms": round(float(np.mean([e.get("vlm_query_ms", 0.0) for e in eps])), 2),
        }

    all_arms = [
        "arm1_joint_3x_9k",
        "always_strat_a",
        "always_strat_b",
        "qwen35_4b__arm2_open_loop",
        "qwen25_7b__arm2_open_loop",
        "qwen35_9b__arm2_open_loop",
        "qwen35_4b__arm3_grounded_cphi",
        "qwen25_7b__arm3_grounded_cphi",
        "qwen35_9b__arm3_grounded_cphi",
    ]

    table: Dict[str, Any] = {}
    for arm in all_arms:
        table[arm] = {
            "all_3_bodies": _stats(_collect(arm, BODIES_45B)),
            "switch_b0_b3": _stats(_collect(arm, SWITCH_BODIES)),
            "by_body": {b: _stats(_collect(arm, (b,))) for b in BODIES_45B},
        }

    def _paired_binary(arm_a: str, arm_b: str, bodies: Tuple[str, ...], alt: str = "greater") -> Dict[str, Any]:
        ea = _collect(arm_a, bodies)
        eb = _collect(arm_b, bodies)
        va = [1 if e["success"] else 0 for e in ea]
        vb = [1 if e["success"] else 0 for e in eb]
        b_cnt = sum(1 for x, y in zip(va, vb) if x == 1 and y == 0)
        c_cnt = sum(1 for x, y in zip(va, vb) if x == 0 and y == 1)
        p_mc = float(binomtest(b_cnt, b_cnt + c_cnt, 0.5, alternative=alt).pvalue) if (b_cnt + c_cnt) > 0 else 1.0
        sa = [float(np.mean([1 if e["success"] else 0 for e in ea if e["seed"] == s])) for s in SEEDS_45B]
        sb = [float(np.mean([1 if e["success"] else 0 for e in eb if e["seed"] == s])) for s in SEEDS_45B]
        ts = ttest_rel(sa, sb, alternative=alt)
        return {
            "a_sr": round(float(np.mean(va)), 5),
            "b_sr": round(float(np.mean(vb)), 5),
            "diff": round(float(np.mean(va) - np.mean(vb)), 5),
            "a_wins": b_cnt,
            "b_wins": c_cnt,
            "p_mcnemar": p_mc,
            "seed_t": round(float(ts.statistic), 4) if np.isfinite(ts.statistic) else None,
            "seed_p": float(ts.pvalue) if np.isfinite(ts.pvalue) else 1.0,
        }

    def _paired_util(arm_a: str, arm_b: str, bodies: Tuple[str, ...], alt: str = "greater") -> Dict[str, Any]:
        ea = _collect(arm_a, bodies)
        eb = _collect(arm_b, bodies)
        ua = np.array([e["utility"] for e in ea], dtype=np.float64)
        ub = np.array([e["utility"] for e in eb], dtype=np.float64)
        diff = ua - ub
        nz = diff[diff != 0]
        w_wins = int(np.sum(diff > 0))
        l_wins = int(np.sum(diff < 0))
        p_sign = float(binomtest(w_wins, w_wins + l_wins, 0.5, alternative=alt).pvalue) if (w_wins + l_wins) > 0 else 1.0
        p_wil = float(wilcoxon(nz, alternative=alt).pvalue) if len(nz) > 0 else 1.0
        sa = [float(np.mean([e["utility"] for e in ea if e["seed"] == s])) for s in SEEDS_45B]
        sb = [float(np.mean([e["utility"] for e in eb if e["seed"] == s])) for s in SEEDS_45B]
        ts = ttest_rel(sa, sb, alternative=alt)
        return {
            "a_u": round(float(np.mean(ua)), 5),
            "b_u": round(float(np.mean(ub)), 5),
            "diff": round(float(np.mean(ua) - np.mean(ub)), 5),
            "a_wins": w_wins,
            "b_wins": l_wins,
            "p_wilcoxon": p_wil,
            "p_sign": p_sign,
            "seed_t": round(float(ts.statistic), 4) if np.isfinite(ts.statistic) else None,
            "seed_p": float(ts.pvalue) if np.isfinite(ts.pvalue) else 1.0,
        }

    # Registered Family 57 (m=6)
    tests = {
        "H_R45B_1_grounded_7b_gt_always_a_b0_b3_sr": _paired_binary("qwen25_7b__arm3_grounded_cphi", "always_strat_a", SWITCH_BODIES, "greater"),
        "H_R45B_2_grounded_7b_gt_joint3x_b0_b3_sr": _paired_binary("qwen25_7b__arm3_grounded_cphi", "arm1_joint_3x_9k", SWITCH_BODIES, "greater"),
        "H_R45B_3_grounded_7b_gt_openloop_7b_all3_U": _paired_util("qwen25_7b__arm3_grounded_cphi", "qwen25_7b__arm2_open_loop", BODIES_45B, "greater"),
        "H_R45B_4_grounded_7b_gt_always_a_all3_U": _paired_util("qwen25_7b__arm3_grounded_cphi", "always_strat_a", BODIES_45B, "greater"),
        "H_R45B_5_grounded_4b_gt_openloop_9b_all3_U": _paired_util("qwen35_4b__arm3_grounded_cphi", "qwen35_9b__arm2_open_loop", BODIES_45B, "greater"),
        "H_R45B_6_grounded_9b_vs_4b_all3_U_2s": _paired_util("qwen35_9b__arm3_grounded_cphi", "qwen35_4b__arm3_grounded_cphi", BODIES_45B, "two-sided"),
    }

    cal_summary = {}
    for b in BODIES_45B:
        cal_summary[b] = {}
        for st in STRATEGIES:
            ks = sum(cal_rows[s]["by_body"][b][st]["total_k"] for s in SEEDS_45B)
            ns = sum(cal_rows[s]["by_body"][b][st]["total_n"] for s in SEEDS_45B)
            cal_summary[b][st] = {"k": ks, "n": ns, "sr": round(ks / max(1, ns), 4)}

    summary = {
        "experiment": "PR45-B_multistrategy_body_grounding",
        "seeds": list(SEEDS_45B),
        "bodies": list(BODIES_45B),
        "strategies": list(STRATEGIES),
        "max_steps": MAX_STEPS,
        "calibration_summary": cal_summary,
        "arms": table,
        "registered_tests": tests,
        "script_sha256": SCRIPT_SHA256,
    }
    out_p = OUT_DIR / "pr45_b_summary.json"
    out_p.write_text(json.dumps(summary, indent=2))
    print(f"\n=== PR45-B SUMMARY SAVED: {out_p} ===")
    print("Disjoint Calibration (inits[0..3]):")
    for b in BODIES_45B:
        print(f"  {b:15s}: A={cal_summary[b]['STRAT_A_NOMINAL']['k']}/{cal_summary[b]['STRAT_A_NOMINAL']['n']} ({cal_summary[b]['STRAT_A_NOMINAL']['sr']*100:.1f}%) | B={cal_summary[b]['STRAT_B_HIGH_TORQUE']['k']}/{cal_summary[b]['STRAT_B_HIGH_TORQUE']['n']} ({cal_summary[b]['STRAT_B_HIGH_TORQUE']['sr']*100:.1f}%)")
    print("\nHeld-Out Multi-Strategy Performance (N=324 all 3 bodies; N=216 B0+B3):")
    for arm in all_arms:
        a3 = table[arm]["all_3_bodies"]
        sw = table[arm]["switch_b0_b3"]
        b0 = table[arm]["by_body"]["B0_standard"]
        b3 = table[arm]["by_body"]["B3_heavy_geared"]
        b1 = table[arm]["by_body"]["B1_short_reach"]
        print(
            f"  {arm:30s} | B0={b0['sr']*100:4.1f}%[A{b0['n_strat_a']}/B{b0['n_strat_b']}/H{b0['halt_k']}] "
            f"B3={b3['sr']*100:4.1f}%[A{b3['n_strat_a']}/B{b3['n_strat_b']}/H{b3['halt_k']}] "
            f"B1={b1['sr']*100:4.1f}%[H{b1['halt_k']}] | B0+B3 SR={sw['sr']*100:4.1f}% | "
            f"All3 U={a3['u_ground']:+.3f} (SR={a3['sr']*100:4.1f}% FA={a3['fail_act']*100:4.1f}% prec={100*(a3['prec_given_act'] or 0):.1f}%) wall={a3['mean_wall_sec']:.2f}s"
        )
    print("\nRegistered Family 57 (m=6):")
    for k, v in tests.items():
        p_main = v.get("p_mcnemar", v.get("p_wilcoxon"))
        print(f"  {k}: diff={v['diff']:+.4f} ({v['a_wins']}W/{v['b_wins']}L, p={p_main:.5g}, seed_p={v['seed_p']:.5g})")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["serve_vlm", "cal_body", "eval_baselines", "eval_vlm", "summarize"])
    ap.add_argument("--seed", type=int, default=77)
    ap.add_argument("--vlm", default="qwen25_7b", choices=list(VLM_TIERS))
    ap.add_argument("--port", type=int, default=18100)
    ap.add_argument("--vla-port", type=int, default=18200)
    ap.add_argument("--vlm-port", type=int, default=18300)
    ap.add_argument("--port-j3", type=int, default=18400)
    ap.add_argument("--port-l4", type=int, default=18500)
    args = ap.parse_args()
    if args.stage == "serve_vlm":
        run_serve_vlm(args.vlm, args.port)
    elif args.stage == "cal_body":
        run_cal_body(args.seed, args.vla_port)
    elif args.stage == "eval_baselines":
        run_eval_baselines(args.seed, args.port_j3, args.port_l4)
    elif args.stage == "eval_vlm":
        run_eval_vlm(args.seed, args.vlm, args.vla_port, args.vlm_port)
    elif args.stage == "summarize":
        run_summarize()


if __name__ == "__main__":
    main()
