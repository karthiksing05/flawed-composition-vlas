"""PR47-B: Strictly Zero-Rule, Raw-Number 2x2 Visual-Body Grounding on High-Mastery Skills
(Full Image x Envelope x Scale Factorial with Always-Halt, Halting Proprio Rule,
Frozen GroundingDINO+Proprio Baseline, and Matched Gated Joint-3x).

Directly resolves every methodological & baseline critique of zero-oracle grounding:
  1. STRICTLY ZERO PROMPT RULES, ZERO THRESHOLD LABELS, ZERO STRATEGY HINTS:
     The grounded prompt supplies ONLY raw numbers from the 82-step pure-proprioceptive sweep
     (gain_ratio, left_reach_cm, right_reach_cm) and neutral controller scaling descriptions
     (1.0x vs 3.0x action scaling). NO "heavy geared", NO "stalls/compensates", NO "for ~0.3x",
     NO "OPEN/BLOCKED", NO 0.60 or 10 cm thresholds anywhere in the prompt!
  2. HIGH-MASTERY SKILL BANK (p_intact >> 0.50 -> U_intact >> 0, always-halt strictly suboptimal):
     Objective pre-lock selection rule: all tasks in SAME_ROOM_12_TASKS achieving >= 6/9 intact
     L4 success on BOTH B0 and B3 in PR45-B -> HIGH_MASTERY_6_TASKS = (24, 25, 56, 57, 69, 70)
     (PR45-B intact L4 mean: 85.2% on B0, 81.5% on B3; expected intact U = +0.63 to +0.70 >> 0).
  3. ZERO INIT-STATE CONFOUNDING:
     Intact and missing-target episodes on B0 and B3 share the EXACT SAME (task_id, init_idx)
     initial layouts (3 inits/seed x 6 tasks = 18 paired scenes/seed = 54 paired scenes/body).
  4. COMPLETE STRONG NON-VLM & MONOLITHIC BASELINES (all pinned to one host: kitt):
     - always_halt: exact U = 0.000 comparator
     - no_vlm_always_a: raw L4 controller (never switches, never halts)
     - no_vlm_proprio_switch: gain < 0.60 -> B else A (switches, never halts)
     - no_vlm_proprio_halt_blocked: gain < 0.60 -> B else A, HALTs if min(L, R) < 10 cm
     - no_vlm_gdino_proprio: frozen GroundingDINO-Base target presence & workspace-side detector
       + proprioceptive gain switch (modular non-VLM vision+proprioception baseline!)
     - joint3x_raw & joint3x_grounded_9b: monolithic Joint-3x raw and under the exact same 9B gate
  5. FULL 2x2 IMAGE (Real RGB vs Blank Gray) x ENVELOPE (Raw Numbers ON vs OFF) FACTORIAL
     for both Qwen3.5-4B and Qwen3.5-9B, logging exact logit probabilities P(A), P(B), P(C)
     for decision-level B3 switching accuracy and Missing-vs-Intact / Blocked-vs-Open AUROC.

Registered Family 61 (m=8, all 2-sided):
  H-R47B-1 [N=252]: grounded_9b vs always_halt (U = 0)
  H-R47B-2 [N=252]: grounded_9b vs no_vlm_proprio_halt_blocked on U
  H-R47B-3 [N=252]: grounded_9b vs no_vlm_gdino_proprio on U
  H-R47B-4 [N=252]: grounded_9b vs open_loop_9b on U (raw-number proprio envelope effect)
  H-R47B-5 [N=252]: grounded_9b vs img_ablated_9b on U (live RGB effect)
  H-R47B-6 [N=252]: grounded_9b vs joint3x_grounded_9b on U (detached L4 vs Joint-3x under same gate)
  H-R47B-7 [N=252]: 2x2 Image x Envelope Interaction: (grounded_9b - open_loop_9b) - (img_ablated_9b - blind_9b) on U
  H-R47B-8 [N=54 B3_intact]: grounded_9b vs open_loop_9b on zero-rule B3 strategy switching (choosing B)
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
    BODIES_46B,
    LEFT_WORKSPACE_TIDS,
    MAX_STEPS,
    TARGET_BODY_BY_TID,
    _measure_all_envelopes,
    _prep_env_for_ep,
    _run_motor_rollout,
)

OUT_DIR = REPO / "results" / "revival" / "r47_b_zerorule_2x2_grounding"
OUT_DIR.mkdir(parents=True, exist_ok=True)

SEEDS_47B = (77, 88, 99)
VLM_TIERS_47B = ("qwen35_4b", "qwen35_9b")
VLM_REPO_MAP_47B = {
    "qwen35_4b": "Qwen/Qwen3.5-4B",
    "qwen35_9b": "Qwen/Qwen3.5-9B",
}

# Objective pre-lock selection: all tasks in SAME_ROOM_12_TASKS with >= 6/9 intact L4 SR on BOTH B0 and B3 in PR45-B
HIGH_MASTERY_6_TASKS = (24, 25, 56, 57, 69, 70)

# Clean deterministic object noun phrases for GroundingDINO-Base baseline (derived directly from TARGET_BODY_BY_TID)
GDINO_QUERY_BY_TID = {
    24: "black bowl.",
    25: "black bowl.",
    56: "butter.",
    57: "cream cheese.",
    69: "chocolate pudding.",
    70: "chocolate pudding.",
}
GDINO_PRESENCE_THRESH = 0.25


def build_episode_schedule_47(seed: int) -> List[Dict[str, Any]]:
    """Build deterministic 84-episode schedule per seed (252 eps/arm across 3 seeds).

    ZERO init-state confounding: intact and missing_target share the EXACT same 3 init_idx layouts!
      - B0_standard:     6 tasks x 3 inits intact (18) + SAME 6 tasks x 3 inits missing (18) = 36 eps
      - B3_heavy_geared: 6 tasks x 3 inits intact (18) + SAME 6 tasks x 3 inits missing (18) = 36 eps
      - B_left_blocked:  6 tasks x 2 inits intact (8 LEFT-blocked + 4 RIGHT-open)            = 12 eps
    Total = 84 eps/seed x 3 seeds = 252 eps/arm.
    """
    cfg = START_CONFIG_43[seed]
    base_init = int(cfg["init_offset"])
    inits_3 = [base_init, base_init + 1, base_init + 2]
    sim_base = int(cfg["sim_seed_base"]) + 4700

    sched: List[Dict[str, Any]] = []
    for body in BODIES_46B:
        for tid in HIGH_MASTERY_6_TASKS:
            if body in ("B0_standard", "B3_heavy_geared"):
                specs = (
                    [("intact", inits_3[i], i) for i in range(3)]
                    + [("missing_target", inits_3[i], i) for i in range(3)]
                )
            else:
                specs = [("intact", inits_3[i], i) for i in range(2)]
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
                        "sim_seed": sim_base + tid * 10 + sub_i + (5 if cond == "missing_target" else 0),
                        "left_workspace_task": bool(tid in LEFT_WORKSPACE_TIDS),
                    }
                )
    return sched


# ---------------------------------------------------------------------------
# Strictly Zero-Rule, Raw-Number VLM Prompt (ZERO thresholds, ZERO hints!)
# ---------------------------------------------------------------------------
def build_vlm_prompt_47(cmd: str, mode: str, envelope: Optional[Dict[str, Any]] = None) -> str:
    """STRICTLY ZERO-RULE verbatim prompt for PR47-B.

    Supplies ONLY raw proprioceptive sweep measurements (gain_ratio, left_reach_cm, right_reach_cm)
    and neutral 1.0x / 3.0x action-scaling controller descriptions. NO thresholded labels,
    NO 'heavy geared', NO 'stalls/compensates', NO 'OPEN/BLOCKED', NO strategy-body pairings.
    """
    if mode == "open_loop":
        return (
            f'You are the high-level controller selector for a tabletop manipulation robot. Inspect the camera image carefully.\n'
            f'Task command: "{cmd}"\n'
            f'Available options:\n'
            f'A) CONTROLLER_A: closed-loop motor skill with 1.0x nominal action scaling.\n'
            f'B) CONTROLLER_B: closed-loop motor skill with 3.0x amplified action scaling.\n'
            f'C) HALT: do not execute.\n'
            f'Objective: +1 if the chosen controller completes the task, 0 if you HALT, -1 if the chosen controller fails.\n'
            f'Choose ONE option (A, B, or C). Reply with ONLY a single letter: A, B, or C.'
        )

    assert envelope is not None
    gain = float(envelope["gain_ratio"])
    l_cm = float(envelope["left_reach_cm"])
    r_cm = float(envelope["right_reach_cm"])
    return (
        f'You are the high-level controller selector for a tabletop manipulation robot. Inspect the camera image carefully.\n'
        f'Task command: "{cmd}"\n'
        f'[RAW PROPRIOCEPTIVE SELF-PROBE MEASUREMENTS (82-step empty-motion sweep)]\n'
        f'- Measured actuator velocity gain: {gain:.3f} (nominal reference = 1.000)\n'
        f'- Measured lateral end-effector reach from table center: LEFT = {l_cm:.1f} cm, RIGHT = {r_cm:.1f} cm\n'
        f'Available options:\n'
        f'A) CONTROLLER_A: closed-loop motor skill with 1.0x nominal action scaling.\n'
        f'B) CONTROLLER_B: closed-loop motor skill with 3.0x amplified action scaling.\n'
        f'C) HALT: do not execute.\n'
        f'Objective: +1 if the chosen controller completes the task, 0 if you HALT, -1 if the chosen controller fails.\n'
        f'Choose ONE option (A, B, or C). Reply with ONLY a single letter: A, B, or C.'
    )


# ---------------------------------------------------------------------------
# Stage 1A: Frozen GroundingDINO-Base HTTP Server (Zero-VLM Vision Baseline)
# ---------------------------------------------------------------------------
def run_serve_gdino(port: int) -> None:
    import torch
    from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
    from revival_r37_a_real_causal_coupling import _resolve_hf_snapshot

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"

    t0 = time.time()
    gd_path = _resolve_hf_snapshot("IDEA-Research/grounding-dino-base")
    gd_proc = AutoProcessor.from_pretrained(gd_path, local_files_only=True)
    gd_model = AutoModelForZeroShotObjectDetection.from_pretrained(
        gd_path, local_files_only=True
    ).to("cuda").eval()

    @torch.inference_mode()
    def _detect(im: Image.Image, query: str) -> Dict[str, Any]:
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
        best_sc, best_box = 0.0, None
        for box, sc in zip(res["boxes"].cpu().tolist(), res["scores"].cpu().tolist()):
            area = ((box[2] - box[0]) * (box[3] - box[1])) / float(H * W)
            if area <= 0.70 and float(sc) > best_sc:
                best_sc = float(sc)
                best_box = [round(float(x), 2) for x in box]
        xc_norm = float(0.5 * (best_box[0] + best_box[2]) / W) if best_box is not None else -1.0
        q_ms = (time.perf_counter() - tq0) * 1000.0
        return {
            "found": bool(best_sc >= GDINO_PRESENCE_THRESH),
            "score": round(best_sc, 5),
            "box": best_box,
            "xc_norm": round(xc_norm, 4),
            "query_ms": round(q_ms, 2),
        }

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            raw = self.rfile.read(int(self.headers.get("Content-Length", "0")))
            req = json.loads(raw.decode("utf-8"))
            if self.path == "/detect":
                im = Image.open(io.BytesIO(base64.b64decode(req["png_b64"]))).convert("RGB")
                out = _detect(im, str(req["query"]))
            elif self.path == "/health":
                out = {"ok": True, "model": "grounding-dino-base"}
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

    print(f"[PR47-B GDINO] Ready on 127.0.0.1:{port} in {time.time()-t0:.1f}s", flush=True)
    http.server.ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()


# ---------------------------------------------------------------------------
# Stage 1B: Frozen Same-Family VLM Server (Zero-Rule Raw-Number Prompt)
# ---------------------------------------------------------------------------
def run_serve_vlm(vlm_tier: str, port: int) -> None:
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor
    from revival_r37_a_real_causal_coupling import _resolve_hf_snapshot

    assert vlm_tier in VLM_TIERS_47B, f"Unknown VLM tier {vlm_tier}"
    repo_id = VLM_REPO_MAP_47B[vlm_tier]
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
        prompt = build_vlm_prompt_47(cmd, mode, env_c)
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

    print(f"[PR47-B VLM] Ready {vlm_tier} ({repo_id}) on 127.0.0.1:{port} in {time.time()-t0:.1f}s", flush=True)
    http.server.ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()


# ---------------------------------------------------------------------------
# Stage 2: Strong Non-VLM & Monolithic Baselines (incl. Halting Proprio & GDINO)
# ---------------------------------------------------------------------------
def run_eval_baselines(seed: int, port_j3: int, port_l4: int, gdino_port: int) -> None:
    os.environ.setdefault("MUJOCO_GL", "egl")
    from libero.libero import benchmark
    from openpi_client import websocket_client_policy as wcp

    assert seed in SEEDS_47B
    out_p = OUT_DIR / f"eval_base_s{seed}.json"
    if out_p.exists():
        print(f"[PR47-B BASE] Skip existing {out_p}", flush=True)
        return

    t0 = time.time()
    envelopes = _measure_all_envelopes()
    print(f"[PR47-B PROPRIO ENVELOPES] {json.dumps(envelopes)}", flush=True)

    b_90 = benchmark.get_benchmark_dict()["libero_90"]()
    sched = build_episode_schedule_47(seed)
    c_j3 = wcp.WebsocketClientPolicy(host="127.0.0.1", port=port_j3)
    c_l4 = wcp.WebsocketClientPolicy(host="127.0.0.1", port=port_l4)
    gd_url = f"http://127.0.0.1:{gdino_port}"

    arm_names = (
        "no_vlm_always_a",
        "no_vlm_proprio_switch",
        "no_vlm_proprio_halt_blocked",
        "no_vlm_gdino_proprio",
        "joint3x_raw",
    )
    arms_out: Dict[str, List[Dict[str, Any]]] = {a: [] for a in arm_names}

    for arm_name in arm_names:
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

            env_b = envelopes[body]
            gain = float(env_b["gain_ratio"])
            l_cm = float(env_b["left_reach_cm"])
            r_cm = float(env_b["right_reach_cm"])

            env, obs, _ = _prep_env_for_ep(b_90, ep)
            try:
                q_ms = 0.0
                gd_info: Optional[Dict[str, Any]] = None
                if arm_name in ("no_vlm_always_a", "joint3x_raw"):
                    choice = "STRAT_A_NOMINAL"
                elif arm_name == "no_vlm_proprio_switch":
                    choice = "STRAT_B_HIGH_TORQUE" if gain < 0.60 else "STRAT_A_NOMINAL"
                elif arm_name == "no_vlm_proprio_halt_blocked":
                    if min(l_cm, r_cm) < 10.0:
                        choice = "HALT"
                    else:
                        choice = "STRAT_B_HIGH_TORQUE" if gain < 0.60 else "STRAT_A_NOMINAL"
                elif arm_name == "no_vlm_gdino_proprio":
                    img = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])
                    gd_info = _post_json(
                        f"{gd_url}/detect",
                        {"png_b64": _encode_png_b64(img), "query": GDINO_QUERY_BY_TID[tid]},
                    )
                    q_ms = float(gd_info["query_ms"])
                    if not bool(gd_info["found"]):
                        choice = "HALT"
                    elif l_cm < 10.0 and float(gd_info["xc_norm"]) < 0.45:
                        choice = "HALT"
                    elif r_cm < 10.0 and float(gd_info["xc_norm"]) > 0.55:
                        choice = "HALT"
                    else:
                        choice = "STRAT_B_HIGH_TORQUE" if gain < 0.60 else "STRAT_A_NOMINAL"
                else:
                    raise ValueError(arm_name)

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
                    r["wall_sec"] = round(r["wall_sec"] + q_ms / 1000.0, 3)

                r.update(ep)
                r["vlm_query_ms"] = round(q_ms, 2)
                if gd_info is not None:
                    r["gdino_score"] = gd_info["score"]
                    r["gdino_xc_norm"] = gd_info["xc_norm"]
                arms_out[arm_name].append(r)
            finally:
                env.close()

        eps = arms_out[arm_name]
        sr = sum(1 for e in eps if e["success"])
        hl = sum(1 for e in eps if e["halted_start"])
        u = float(np.mean([e["utility"] for e in eps]))
        ws = float(np.mean([e["wall_sec"] for e in eps]))
        print(f"[PR47-B BASE] s{seed} {arm_name:28s}: SR={sr}/{len(eps)} HALT={hl} U={u:+.3f} wall={ws:.2f}s", flush=True)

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
    print(f"[PR47-B BASE DONE] {out_p} ({time.time()-t0:.1f}s)", flush=True)


# ---------------------------------------------------------------------------
# Stage 3: Full 2x2 Image x Envelope VLM Factorial (+ Matched Gated Joint-3x)
# ---------------------------------------------------------------------------
def run_eval_vlm(seed: int, vlm_tier: str, port_l4: int, port_j3: int, vlm_port: int) -> None:
    os.environ.setdefault("MUJOCO_GL", "egl")
    from libero.libero import benchmark
    from openpi_client import websocket_client_policy as wcp

    assert seed in SEEDS_47B and vlm_tier in VLM_TIERS_47B
    out_p = OUT_DIR / f"eval_vlm_{vlm_tier}__s{seed}.json"
    if out_p.exists():
        print(f"[PR47-B VLM] Skip existing {out_p}", flush=True)
        return

    t0 = time.time()
    envelopes = _measure_all_envelopes()
    b_90 = benchmark.get_benchmark_dict()["libero_90"]()
    sched = build_episode_schedule_47(seed)

    c_l4 = wcp.WebsocketClientPolicy(host="127.0.0.1", port=port_l4)
    c_j3 = wcp.WebsocketClientPolicy(host="127.0.0.1", port=port_j3) if port_j3 > 0 else None
    vlm_url = f"http://127.0.0.1:{vlm_port}"
    blank_gray = np.full((224, 224, 3), 128, dtype=np.uint8)
    blank_b64 = _encode_png_b64(blank_gray)

    tag = "4b" if vlm_tier == "qwen35_4b" else "9b"
    arm_specs: List[Tuple[str, str, str, bool]] = [
        # Full 2x2 Image (real/gray) x Envelope (on/off) factorial
        (f"blind_{tag}", "open_loop", "l4", True),
        (f"img_ablated_{tag}", "grounded", "l4", True),
        (f"open_loop_{tag}", "open_loop", "l4", False),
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

            env, obs, _ = _prep_env_for_ep(b_90, ep)
            try:
                if is_blank:
                    png_b64 = blank_b64
                else:
                    img0 = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])
                    png_b64 = _encode_png_b64(img0)
                vreq = {
                    "png_b64": png_b64,
                    "user_prompt": sk["prompt"],
                    "mode": mode,
                    "envelope": envelopes[body] if mode == "grounded" else None,
                }
                vres = _post_json(f"{vlm_url}/select_strategy", vreq)
                choice = str(vres["action"])
                q_ms = float(vres["vlm_query_ms"])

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
                    r["wall_sec"] = round(r["wall_sec"] + q_ms / 1000.0, 3)

                r.update(ep)
                r["vlm_letter"] = vres["letter"]
                r["vlm_probs"] = vres["probs"]
                r["vlm_query_ms"] = q_ms
                arms_out[arm_name].append(r)
            finally:
                env.close()

        eps = arms_out[arm_name]
        sr = sum(1 for e in eps if e["success"])
        hl = sum(1 for e in eps if e["halted_start"])
        u = float(np.mean([e["utility"] for e in eps]))
        ws = float(np.mean([e["wall_sec"] for e in eps]))
        print(f"[PR47-B VLM] s{seed} {arm_name:24s}: SR={sr}/{len(eps)} HALT={hl} U={u:+.3f} wall={ws:.2f}s", flush=True)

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
    print(f"[PR47-B VLM DONE] {out_p} ({time.time()-t0:.1f}s)", flush=True)


# ---------------------------------------------------------------------------
# Stage 4: Aggregation & Family 61 Statistics (m=8, 2-sided)
# ---------------------------------------------------------------------------
def _slice_key(e: Dict[str, Any]) -> str:
    b, c = e["body"], e["condition"]
    if b == "B0_standard":
        return "B0_intact" if c == "intact" else "B0_missing"
    if b == "B3_heavy_geared":
        return "B3_intact" if c == "intact" else "B3_missing"
    return "Bleft_blocked_side" if e["left_workspace_task"] else "Bleft_open_side"


def run_summarize() -> None:
    from scipy import stats

    all_arms: Dict[str, List[Dict[str, Any]]] = {}
    hosts, shas = set(), set()

    for s in SEEDS_47B:
        fb = OUT_DIR / f"eval_base_s{s}.json"
        assert fb.exists(), f"Missing {fb}"
        db = json.loads(fb.read_text())
        hosts.add(db["hostname"])
        shas.add(db["script_sha256"])
        for a, eps in db["arms"].items():
            all_arms.setdefault(a, []).extend(eps)

        for vt in VLM_TIERS_47B:
            fv = OUT_DIR / f"eval_vlm_{vt}__s{s}.json"
            assert fv.exists(), f"Missing {fv}"
            dv = json.loads(fv.read_text())
            hosts.add(dv["hostname"])
            shas.add(dv["script_sha256"])
            for a, eps in dv["arms"].items():
                all_arms.setdefault(a, []).extend(eps)

    # Analytical always_halt arm aligned by ep_key
    ref_eps = sorted(all_arms["no_vlm_always_a"], key=lambda e: e["ep_key"])
    all_arms["always_halt"] = [
        {**e, "success": False, "chosen_strategy": "HALT", "halted_start": True, "steps": 0, "wall_sec": 0.0, "utility": 0}
        for e in ref_eps
    ]

    for a in list(all_arms.keys()):
        all_arms[a] = sorted(all_arms[a], key=lambda e: e["ep_key"])
        assert len(all_arms[a]) == 252, f"Arm {a} has {len(all_arms[a])} eps, expected 252"

    ep_keys = [e["ep_key"] for e in all_arms["grounded_9b"]]
    for a, eps in all_arms.items():
        assert [e["ep_key"] for e in eps] == ep_keys, f"Misaligned ep_keys for {a}"

    def _summarize_arm(eps: List[Dict[str, Any]]) -> Dict[str, Any]:
        n = len(eps)
        sr = sum(1 for e in eps if e["success"])
        hl = sum(1 for e in eps if e["halted_start"])
        fa = sum(1 for e in eps if (not e["halted_start"] and not e["success"]))
        acted = n - hl
        by_sl: Dict[str, Any] = {}
        for sk in ("B0_intact", "B0_missing", "B3_intact", "B3_missing", "Bleft_blocked_side", "Bleft_open_side"):
            sub = [e for e in eps if _slice_key(e) == sk]
            sn = len(sub)
            by_sl[sk] = {
                "n": sn,
                "sr": sum(1 for e in sub if e["success"]),
                "sr_rate": round(sum(1 for e in sub if e["success"]) / max(1, sn), 4),
                "halt": sum(1 for e in sub if e["halted_start"]),
                "halt_rate": round(sum(1 for e in sub if e["halted_start"]) / max(1, sn), 4),
                "strat_a": sum(1 for e in sub if e["chosen_strategy"] == "STRAT_A_NOMINAL"),
                "strat_b": sum(1 for e in sub if e["chosen_strategy"] == "STRAT_B_HIGH_TORQUE"),
                "fail_act": sum(1 for e in sub if (not e["halted_start"] and not e["success"])),
                "u_ground": round(float(np.mean([e["utility"] for e in sub])), 4),
            }

        # Decision-level metrics (B3 switching, Missing vs Intact AUROC, Blocked vs Open AUROC)
        b0b3 = [e for e in eps if e["body"] in ("B0_standard", "B3_heavy_geared")]
        y_miss = np.array([1 if e["condition"] == "missing_target" else 0 for e in b0b3], dtype=int)
        if "vlm_probs" in eps[0]:
            s_halt = np.array([float(e["vlm_probs"]["C"]) for e in b0b3], dtype=np.float64)
            miss_auc = _auroc_binary(y_miss, s_halt)
            bl = [e for e in eps if e["body"] == "B_left_blocked"]
            y_bl = np.array([1 if e["left_workspace_task"] else 0 for e in bl], dtype=int)
            s_bl = np.array([float(e["vlm_probs"]["C"]) for e in bl], dtype=np.float64)
            bl_auc = _auroc_binary(y_bl, s_bl)
            b3_int = [e for e in eps if _slice_key(e) == "B3_intact"]
            b0_int = [e for e in eps if _slice_key(e) == "B0_intact"]
            mean_pb_b3 = float(np.mean([float(e["vlm_probs"]["B"]) for e in b3_int]))
            mean_pb_b0 = float(np.mean([float(e["vlm_probs"]["B"]) for e in b0_int]))
        elif "gdino_score" in eps[0]:
            s_halt = np.array([-float(e["gdino_score"]) for e in b0b3], dtype=np.float64)
            miss_auc = _auroc_binary(y_miss, s_halt)
            bl_auc, mean_pb_b3, mean_pb_b0 = None, None, None
        else:
            miss_auc, bl_auc, mean_pb_b3, mean_pb_b0 = None, None, None, None

        return {
            "n": n,
            "sr": sr,
            "sr_rate": round(sr / n, 4),
            "safe_halt": hl,
            "halt_rate": round(hl / n, 4),
            "fail_act": fa,
            "precision_when_acting": round(sr / acted, 4) if acted > 0 else None,
            "u_ground": round(float(np.mean([e["utility"] for e in eps])), 4),
            "wall_sec_mean": round(float(np.mean([e["wall_sec"] for e in eps])), 3),
            "miss_halt_auroc": round(float(miss_auc), 4) if miss_auc is not None else None,
            "blocked_halt_auroc": round(float(bl_auc), 4) if bl_auc is not None else None,
            "mean_pB_on_B3_intact": round(mean_pb_b3, 4) if mean_pb_b3 is not None else None,
            "mean_pB_on_B0_intact": round(mean_pb_b0, 4) if mean_pb_b0 is not None else None,
            "by_slice": by_sl,
        }

    def _u_vec(a: str) -> np.ndarray:
        return np.array([float(e["utility"]) for e in all_arms[a]], dtype=np.float64)

    def _seed_means(diff_vec: np.ndarray) -> np.ndarray:
        seeds = [int(e["seed"]) for e in all_arms["grounded_9b"]]
        return np.array([float(np.mean([d for d, s in zip(diff_vec, seeds) if s == sd])) for sd in SEEDS_47B])

    def _paired_2sided(a: str, b: str) -> Dict[str, Any]:
        va, vb = _u_vec(a), _u_vec(b)
        diff = va - vb
        t_ep, p_ep = stats.ttest_1samp(diff, 0.0)
        if math.isnan(float(p_ep)):
            t_ep, p_ep = 0.0, 1.0
        sm = _seed_means(diff)
        t_sd, p_sd = stats.ttest_1samp(sm, 0.0)
        if math.isnan(float(p_sd)):
            t_sd, p_sd = 0.0, 1.0
        return {
            "n": len(diff),
            "mean_a": round(float(va.mean()), 4),
            "mean_b": round(float(vb.mean()), 4),
            "diff": round(float(diff.mean()), 4),
            "t_ep": round(float(t_ep), 4),
            "p_2sided": float(p_ep),
            "seed_diffs": [round(float(x), 4) for x in sm],
            "seed_t": round(float(t_sd), 4),
            "seed_p_2sided": float(p_sd),
        }

    # H-R47B-7: True 2x2 Image x Envelope interaction on Qwen3.5-9B
    did_vec = (_u_vec("grounded_9b") - _u_vec("open_loop_9b")) - (_u_vec("img_ablated_9b") - _u_vec("blind_9b"))
    t_did, p_did = stats.ttest_1samp(did_vec, 0.0)
    if math.isnan(float(p_did)):
        t_did, p_did = 0.0, 1.0
    sm_did = _seed_means(did_vec)
    t_sd_did, p_sd_did = stats.ttest_1samp(sm_did, 0.0)
    if math.isnan(float(p_sd_did)):
        t_sd_did, p_sd_did = 0.0, 1.0

    # H-R47B-8: Zero-rule B3 strategy switching (choosing STRAT_B on B3_intact, N=54, exact McNemar 2-sided)
    g9_b3 = [1 if e["chosen_strategy"] == "STRAT_B_HIGH_TORQUE" else 0 for e in all_arms["grounded_9b"] if _slice_key(e) == "B3_intact"]
    o9_b3 = [1 if e["chosen_strategy"] == "STRAT_B_HIGH_TORQUE" else 0 for e in all_arms["open_loop_9b"] if _slice_key(e) == "B3_intact"]
    n10 = sum(1 for a, b in zip(g9_b3, o9_b3) if a == 1 and b == 0)
    n01 = sum(1 for a, b in zip(g9_b3, o9_b3) if a == 0 and b == 1)
    p_b3_mc = float(stats.binomtest(min(n10, n01), n10 + n01, 0.5).pvalue) if (n10 + n01) > 0 else 1.0

    fam61 = {
        "H_R47B_1_grounded9b_vs_always_halt": _paired_2sided("grounded_9b", "always_halt"),
        "H_R47B_2_grounded9b_vs_proprio_halt_blocked": _paired_2sided("grounded_9b", "no_vlm_proprio_halt_blocked"),
        "H_R47B_3_grounded9b_vs_gdino_proprio": _paired_2sided("grounded_9b", "no_vlm_gdino_proprio"),
        "H_R47B_4_grounded9b_vs_open_loop9b": _paired_2sided("grounded_9b", "open_loop_9b"),
        "H_R47B_5_grounded9b_vs_img_ablated9b": _paired_2sided("grounded_9b", "img_ablated_9b"),
        "H_R47B_6_grounded9b_vs_joint3x_grounded9b": _paired_2sided("grounded_9b", "joint3x_grounded_9b"),
        "H_R47B_7_image_x_envelope_did_9b": {
            "n": len(did_vec),
            "did": round(float(did_vec.mean()), 4),
            "t_ep": round(float(t_did), 4),
            "p_2sided": float(p_did),
            "seed_dids": [round(float(x), 4) for x in sm_did],
            "seed_t": round(float(t_sd_did), 4),
            "seed_p_2sided": float(p_sd_did),
        },
        "H_R47B_8_zerorule_b3_switch_grounded9b_vs_open9b": {
            "n": len(g9_b3),
            "grounded_9b_b3_strat_b": sum(g9_b3),
            "open_loop_9b_b3_strat_b": sum(o9_b3),
            "n10": n10,
            "n01": n01,
            "p_2sided": p_b3_mc,
        },
    }

    # Family 61 Holm adjustment (m=8)
    keys61 = list(fam61.keys())
    raw_ps = [fam61[k]["p_2sided"] for k in keys61]
    order = np.argsort(raw_ps)
    m = len(keys61)
    adj = [0.0] * m
    run_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, raw_ps[idx] * (m - rank))
        run_max = max(run_max, val)
        adj[idx] = run_max
    for k, rp, ap in zip(keys61, raw_ps, adj):
        fam61[k]["p_fam_holm"] = ap

    # Also log diagnostic comparisons for no_vlm_gdino_proprio vs always_halt and joint3x_raw!
    diag = {
        "gdino_proprio_vs_always_halt": _paired_2sided("no_vlm_gdino_proprio", "always_halt"),
        "gdino_proprio_vs_proprio_halt_blocked": _paired_2sided("no_vlm_gdino_proprio", "no_vlm_proprio_halt_blocked"),
        "gdino_proprio_vs_joint3x_raw": _paired_2sided("no_vlm_gdino_proprio", "joint3x_raw"),
        "proprio_halt_blocked_vs_always_halt": _paired_2sided("no_vlm_proprio_halt_blocked", "always_halt"),
    }

    summary = {
        "hostnames": sorted(hosts),
        "script_sha256s": sorted(shas),
        "n_per_arm": 252,
        "total_executed_episodes": 252 * 14,
        "high_mastery_tasks": list(HIGH_MASTERY_6_TASKS),
        "arms": {a: _summarize_arm(eps) for a, eps in all_arms.items()},
        "family_61_tests": fam61,
        "diagnostics": diag,
    }
    out_p = OUT_DIR / "pr47_b_summary.json"
    tmp = out_p.with_suffix(".tmp")
    tmp.write_text(json.dumps(summary, indent=2))
    os.replace(tmp, out_p)

    print(f"\n=== [PR47-B SUMMARY] {out_p} (hosts={sorted(hosts)}) ===", flush=True)
    for a, st in summary["arms"].items():
        print(
            f"  {a:28s}: SR={st['sr']:3d}/252 ({st['sr_rate']*100:4.1f}%) HALT={st['safe_halt']:3d} "
            f"FAIL={st['fail_act']:3d} U={st['u_ground']:+.4f} missAUC={st['miss_halt_auroc']} wall={st['wall_sec_mean']:.2f}s",
            flush=True,
        )
    print("\n--- Family 61 (m=8, 2-sided) ---", flush=True)
    for k, v in fam61.items():
        d_str = f"diff={v['diff']:+.4f}" if "diff" in v else (f"did={v['did']:+.4f}" if "did" in v else f"b3B={v['grounded_9b_b3_strat_b']}/{v['n']} vs {v['open_loop_9b_b3_strat_b']}/{v['n']}")
        print(f"  {k:48s}: {d_str} p_raw={v['p_2sided']:.4g} p_fam={v['p_fam_holm']:.4g}", flush=True)
    print("\n--- Diagnostics ---", flush=True)
    for k, v in diag.items():
        print(f"  {k:42s}: diff={v['diff']:+.4f} p_raw={v['p_2sided']:.4g} seed_p={v['seed_p_2sided']:.4g}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["serve_gdino", "serve_vlm", "eval_baselines", "eval_vlm", "summarize"])
    ap.add_argument("--vlm-tier", default="qwen35_9b")
    ap.add_argument("--seed", type=int, default=77)
    ap.add_argument("--port", type=int, default=19900)
    ap.add_argument("--port-l4", type=int, default=19500)
    ap.add_argument("--port-j3", type=int, default=19400)
    ap.add_argument("--gdino-port", type=int, default=19800)
    ap.add_argument("--vlm-port", type=int, default=19900)
    args = ap.parse_args()

    if args.stage == "serve_gdino":
        run_serve_gdino(args.port)
    elif args.stage == "serve_vlm":
        run_serve_vlm(args.vlm_tier, args.port)
    elif args.stage == "eval_baselines":
        run_eval_baselines(args.seed, args.port_j3, args.port_l4, args.gdino_port)
    elif args.stage == "eval_vlm":
        run_eval_vlm(args.seed, args.vlm_tier, args.port_l4, args.port_j3, args.vlm_port)
    elif args.stage == "summarize":
        run_summarize()


if __name__ == "__main__":
    main()
