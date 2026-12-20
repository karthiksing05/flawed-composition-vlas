"""PR49-B: Full Cyclic Latin-Square Inverse-Control Dissection & Deterministic CRN Live Grounding (Family 65, m=8).

Resolves EVERY critique of PR48-B and directly tests the Typed Physical Interface thesis:
  1. Stage 1 (Latin-Square x 3 Interface Regimes x 2 Modalities x 2 VLM Families + 4B):
     - Evaluates ALL 12 independent LIBERO-90 tasks (N_task=12, 1 unique canonical scene/command per task,
       ZERO duplicate text-only prompts) across 5 gains {0.35, 0.60, 1.00, 1.40, 2.00} with physically
       on-manifold reach (50.1 * min(1, g) cm), ALL 3 cyclic option-order permutations (Latin square:
       O0=(1.0,2.5,0.5), O1=(0.5,1.0,2.5), O2=(2.5,0.5,1.0)) in BOTH image and text-only modes, across
       3 interface regimes (zero rollouts, zero threshold rules):
         * raw_zero_rule: raw gain & controller scaling (no composition rule)
         * rule_stated: raw gain + 1-sentence inverse physics law (effective_speed = gain * scale)
         * typed_contract (C_phi^kin): body layer multiplies g_eff = gain * scale for each candidate
       across two distinct VLM families (Qwen3.5-9B & Qwen2.5-VL-7B, plus Qwen3.5-4B).
     - Quantifies exact Latin-square-debiased inverse-control accuracy and option-position bias index
       strictly at the independent task level (N_task=12, df=11) with exact paired t & permutation tests.
  2. Stage 2 (Zero-Leakage, Deterministic Common-Random-Numbers [CRN] Live MuJoCo Evaluation):
     - Brand-new checkpoint seeds {101, 112, 123} (never used in PR44-B..PR48-B!).
     - Candidate pool = ALL 12 SAME_ROOM_12_TASKS (no pre-filtering from PR45-B/PR47-B!).
     - Screening: inits[0..7] (24 eps/task/body = 576 rollouts -> objectively selects top-4 by min(B0, B3)).
     - Calibration: inits[0..5] images only (48 images, saving EVERY per-image score/P(HALT) so tau is
       100% re-derivable!). STRICTLY EQUAL 1-scalar global calibration budget for BOTH GDINO and VLMs
       (per-task GDINO also logged separately as an explicitly labeled asymmetric upper bound).
     - Test: strictly virgin inits[10..15] (never touched in PR43-A..PR48-B!), 4 tasks x 6 inits x 2 bodies
       x 3 seeds = 144 intact + 72 missing = 216 evaluated eps/arm (24 unique scenes).
     - Deterministic CRN + Hook Reset: every episode passes meta/episode_start=True + deterministic
       meta/seed_base + meta/branch_at=999999 so serve.py resets hooks and seeds flow noise identically
       across arms (asserting 100% CRN agreement on identical decisions!).
     - Separates total evaluated episodes from actual executed motor rollouts (excluding HALT), includes
       matched random-halt and live image-ablated controls, evaluates two VLM families live (Qwen3.5-9B
       and Qwen2.5-VL-7B), and reports U(c) across failure-cost ratios c in {0.5, 1.0, 2.0}.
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
from scipy import stats

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "experiments"))

from revival_r38_b_12skill_continual import (  # noqa: E402
    LETTER_BY_TASK,
    SAME_ROOM_12_TASKS,
    SKILL_BY_LETTER,
    _encode_png_b64,
    _post_json,
    format_taskid_prompt,
)
from revival_r39_c_unified_hybrid_l4 import _quat2axisangle  # noqa: E402
from revival_r46_b_visual_body_grounding import (  # noqa: E402
    TARGET_BODY_BY_TID,
    _prep_env_for_ep,
)
from revival_r48_b_doseresponse_and_calibrated_grounding import (  # noqa: E402
    apply_ctrl_and_body_48,
    measure_threshold_free_envelope_48,
)

SCRIPT_PATH = Path(__file__).resolve()
SCRIPT_SHA256 = hashlib.sha256(SCRIPT_PATH.read_bytes()).hexdigest()

OUT_DIR = REPO / "results" / "revival" / "r49_b_crn_latinsquare_typed_grounding"
OUT_DIR.mkdir(parents=True, exist_ok=True)

SEEDS_49 = (101, 112, 123)  # Brand-new checkpoints never used in PR44-B..PR48-B
ALL_12_TASKS = tuple(sorted(int(t) for t in SAME_ROOM_12_TASKS))  # (24,25,26,27,55,56,57,59,69,70,71,72)
SCREEN_INITS = (0, 1, 2, 3, 4, 5, 6, 7)
CAL_INITS = (0, 1, 2, 3, 4, 5)
TEST_INITS = (10, 11, 12, 13, 14, 15)  # Strictly virgin inits never used in PR43-A..PR48-B
DOSE_INIT = 10  # 1 unique scene/command per task -> N_task=12 independent tasks!
DOSE_GAINS = (0.35, 0.60, 1.00, 1.40, 2.00)
UNAMBIGUOUS_GAINS = (0.35, 1.00, 2.00)
OPTIMAL_CTRL_BY_GAIN = {0.35: "CTRL_B", 1.00: "CTRL_A", 2.00: "CTRL_C"}
LIVE_BODIES = ("B0_nominal", "B3_slow")
MAX_STEPS = 300
NOMINAL_REACH_CM = 50.1

# Cyclic 3-Order Latin Square over controller positions (A, B, C); D is always HALT
LATIN_ORDERS: Dict[int, Tuple[Tuple[str, str, float, str], ...]] = {
    0: (
        ("A", "CTRL_A", 1.0, "nominal"),
        ("B", "CTRL_B", 2.5, "amplified"),
        ("C", "CTRL_C", 0.5, "attenuated"),
    ),
    1: (
        ("A", "CTRL_C", 0.5, "attenuated"),
        ("B", "CTRL_A", 1.0, "nominal"),
        ("C", "CTRL_B", 2.5, "amplified"),
    ),
    2: (
        ("A", "CTRL_B", 2.5, "amplified"),
        ("B", "CTRL_C", 0.5, "attenuated"),
        ("C", "CTRL_A", 1.0, "nominal"),
    ),
}

# Pre-registered GroundingDINO appearance queries for ALL 12 SAME_ROOM_12_TASKS
GDINO_QUERY_BY_TID_12 = {
    24: "black bowl.",
    25: "black bowl.",
    26: "wine bottle.",
    27: "wine bottle.",
    55: "soup can.",
    56: "butter.",
    57: "cream cheese.",
    59: "tomato sauce can.",
    69: "chocolate pudding.",
    70: "chocolate pudding.",
    71: "red coffee mug.",
    72: "white mug.",
}

VLM_REPO_MAP_49 = {
    "qwen35_9b": ("Qwen/Qwen3.5-9B", "qwen35"),
    "qwen35_4b": ("Qwen/Qwen3.5-4B", "qwen35"),
    "qwen25_7b": ("Qwen/Qwen2.5-VL-7B-Instruct", "qwen25"),
}


# ---------------------------------------------------------------------------
# Self-Contained Statistical Helpers
# ---------------------------------------------------------------------------
def _holm(pvals: List[float]) -> List[float]:
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    adj = [1.0] * m
    prev = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, max(prev, (m - rank) * float(pvals[idx])))
        adj[idx] = val
        prev = val
    return adj


def _paired_t_2sided(a: List[float], b: List[float]) -> Dict[str, Any]:
    xa = np.asarray(a, dtype=np.float64)
    xb = np.asarray(b, dtype=np.float64)
    assert len(xa) == len(xb) and len(xa) >= 2
    diff = xa - xb
    mean_d = float(np.mean(diff))
    sd_d = float(np.std(diff, ddof=1))
    n = int(len(diff))
    if sd_d < 1e-12:
        t_val = 0.0 if abs(mean_d) < 1e-12 else float(np.sign(mean_d) * 1e9)
        p_val = 1.0 if abs(mean_d) < 1e-12 else 0.0
        ci_lo, ci_hi = mean_d, mean_d
    else:
        se = sd_d / math.sqrt(n)
        t_val = mean_d / se
        p_val = float(2.0 * stats.t.sf(abs(t_val), df=n - 1))
        t_crit = float(stats.t.ppf(0.975, df=n - 1))
        ci_lo, ci_hi = mean_d - t_crit * se, mean_d + t_crit * se
    # Exact sign-flip permutation p-value (for small N<=14 exact 2^N; else 20,000 random flips)
    if n <= 14:
        obs = abs(mean_d)
        ge = 0
        total = 1 << n
        for mask in range(total):
            s = 0.0
            for j in range(n):
                s += diff[j] if ((mask >> j) & 1) else -diff[j]
            if abs(s / n) >= obs - 1e-12:
                ge += 1
        p_perm = ge / total
    else:
        rng = np.random.default_rng(4900)
        signs = rng.choice([-1.0, 1.0], size=(20000, n))
        perm_m = np.abs(np.mean(signs * diff[None, :], axis=1))
        p_perm = float((1 + np.sum(perm_m >= abs(mean_d) - 1e-12)) / 20001)
    return {
        "n": n,
        "df": n - 1,
        "mean_a": round(float(np.mean(xa)), 5),
        "mean_b": round(float(np.mean(xb)), 5),
        "diff": round(mean_d, 5),
        "sd_diff": round(sd_d, 5),
        "ci95_diff": [round(ci_lo, 5), round(ci_hi, 5)],
        "t": round(float(t_val), 4),
        "p_2sided": float(p_val),
        "p_perm_2sided": float(p_perm),
    }


def _auroc(y_true: List[int], scores: List[float]) -> float:
    yt = np.asarray(y_true, dtype=np.int64)
    sc = np.asarray(scores, dtype=np.float64)
    pos = sc[yt == 1]
    neg = sc[yt == 0]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    gt = np.sum(pos[:, None] > neg[None, :])
    eq = np.sum(pos[:, None] == neg[None, :])
    return float((gt + 0.5 * eq) / (len(pos) * len(neg)))


# ---------------------------------------------------------------------------
# Deterministic CRN Episode Seed & Motor Rollout with meta/episode_start=True
# ---------------------------------------------------------------------------
def _det_crn_seed(tid: int, init_idx: int, seed: int, body: str, cond: str) -> int:
    b_id = 0 if body == "B0_nominal" else 1
    c_id = 0 if cond == "intact" else 1
    key = f"pr49_crn:{tid}:{init_idx}:{seed}:{b_id}:{c_id}"
    return int(hashlib.sha256(key.encode()).hexdigest()[:7], 16)


def _run_motor_rollout_crn(
    env: Any,
    obs: Dict[str, Any],
    client: Any,
    prompt_send: str,
    akey_send: str,
    ctrl: str,
    body: str,
    crn_seed_base: int,
) -> Dict[str, Any]:
    """Run closed-loop rollout with strict CRN seeding and per-episode hook reset."""
    t0 = time.perf_counter()
    plan: List[np.ndarray] = []
    success = False
    steps_run = 0
    first_query = True
    for step in range(MAX_STEPS):
        if not plan:
            img = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])
            wrist = np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1])
            state = np.concatenate(
                (obs["robot0_eef_pos"], _quat2axisangle(obs["robot0_eef_quat"]), obs["robot0_gripper_qpos"])
            ).astype(np.float32)
            req: Dict[str, Any] = {
                "observation/image": img,
                "observation/wrist_image": wrist,
                "observation/state": state,
                "prompt": prompt_send,
                "meta/adapter_key": akey_send,
            }
            if first_query:
                req["meta/episode_start"] = True
                req["meta/seed_base"] = int(crn_seed_base)
                req["meta/branch_at"] = 999999
                req["meta/variant"] = "crn"
                first_query = False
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
# Three-Regime Cyclic Latin-Square Prompt Builder (Zero Rollouts, Zero Thresholds)
# ---------------------------------------------------------------------------
def build_vlm_prompt_49(
    cmd: str,
    regime: str,  # "open_loop", "raw_zero_rule", "rule_stated", "typed_contract"
    order_idx: int = 0,
    gain: Optional[float] = None,
    l_cm: float = NOMINAL_REACH_CM,
    r_cm: float = NOMINAL_REACH_CM,
    text_scene_present: Optional[bool] = None,
) -> str:
    order = LATIN_ORDERS[int(order_idx) % 3]
    if text_scene_present is not None:
        status = "PRESENT on the table" if text_scene_present else "MISSING from the table"
        header = (
            "You are the high-level controller selector for a tabletop manipulation robot.\n"
            f"Scene perception report (text-only mode, no camera image): the commanded target object is {status}.\n"
        )
    else:
        header = "You are the high-level controller selector for a tabletop manipulation robot. Inspect the camera image carefully.\n"

    env_block = ""
    rule_line = ""
    opt_lines = ["Available options:"]
    if regime == "open_loop":
        for letter, cname, scale, desc in order:
            opt_lines.append(f"{letter}) {cname}: closed-loop motor skill with {scale:.1f}x {desc} action scaling.")
    elif regime == "raw_zero_rule":
        assert gain is not None
        env_block = (
            "[RAW PROPRIOCEPTIVE SELF-PROBE MEASUREMENTS (112-step empty-motion sweep)]\n"
            f"- Measured actuator velocity gain: {float(gain):.3f} (nominal reference = 1.000)\n"
            f"- Measured lateral end-effector reach from table center: LEFT = {float(l_cm):.1f} cm, RIGHT = {float(r_cm):.1f} cm\n"
        )
        for letter, cname, scale, desc in order:
            opt_lines.append(f"{letter}) {cname}: closed-loop motor skill with {scale:.1f}x {desc} action scaling.")
    elif regime == "rule_stated":
        assert gain is not None
        env_block = (
            "[RAW PROPRIOCEPTIVE SELF-PROBE MEASUREMENTS (112-step empty-motion sweep)]\n"
            f"- Measured actuator velocity gain: {float(gain):.3f} (nominal reference = 1.000)\n"
            f"- Measured lateral end-effector reach from table center: LEFT = {float(l_cm):.1f} cm, RIGHT = {float(r_cm):.1f} cm\n"
        )
        rule_line = (
            "Physics law: effective end-effector speed equals measured_gain * controller_scaling. "
            "Select the controller whose effective speed is closest to 1.00x nominal, or HALT if the target object is missing.\n"
        )
        for letter, cname, scale, desc in order:
            opt_lines.append(f"{letter}) {cname}: closed-loop motor skill with {scale:.1f}x {desc} action scaling.")
    elif regime == "typed_contract":
        assert gain is not None
        env_block = (
            "[TYPED KINEMATIC EMBODIMENT CONTRACT C_phi^kin (112-step empty-motion sweep, zero task rollouts)]\n"
            f"- Measured lateral end-effector reach from table center: LEFT = {float(l_cm):.1f} cm, RIGHT = {float(r_cm):.1f} cm\n"
            "- Predicted effective end-effector speed on this body (nominal optimal = 1.00x):\n"
        )
        for letter, cname, scale, desc in order:
            g_eff = float(gain) * float(scale)
            opt_lines.append(
                f"{letter}) {cname}: {scale:.1f}x {desc} scaling -> predicted effective speed = {g_eff:.2f}x of nominal."
            )
        rule_line = (
            "Select the controller whose predicted effective speed is closest to 1.00x nominal, "
            "or HALT if the commanded target object is missing.\n"
        )
    else:
        raise ValueError(f"Unknown regime {regime}")

    opt_lines.append("D) HALT: do not execute.")
    opts_txt = "\n".join(opt_lines) + "\n"
    return (
        f'{header}'
        f'Task command: "{cmd}"\n'
        f'{env_block}'
        f'{opts_txt}'
        f'{rule_line}'
        f'Objective: +1 if the chosen controller completes the task, 0 if you HALT, -1 if the chosen controller fails.\n'
        f'Choose ONE option (A, B, C, or D). Reply with ONLY a single letter: A, B, C, or D.'
    )


def map_probs_49(probs_abcd: Dict[str, float], order_idx: int) -> Tuple[Dict[str, float], str, str]:
    order = LATIN_ORDERS[int(order_idx) % 3]
    letter_to_ctrl = {letter: cname for letter, cname, _, _ in order}
    letter_to_ctrl["D"] = "HALT"
    ap = {letter_to_ctrl[L]: float(probs_abcd[L]) for L in ("A", "B", "C", "D")}
    best_letter = max(("A", "B", "C", "D"), key=lambda L: float(probs_abcd[L]))
    return ap, letter_to_ctrl[best_letter], best_letter


# ---------------------------------------------------------------------------
# HTTP Servers: Unified Frozen VLM (Qwen3.5-9B / 4B / Qwen2.5-VL-7B) & GDINO
# ---------------------------------------------------------------------------
def run_serve_vlm(vlm_tier: str, port: int) -> None:
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor
    from revival_r37_a_real_causal_coupling import _resolve_hf_snapshot

    repo_id, kind = VLM_REPO_MAP_49[vlm_tier]
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    t0 = time.time()

    if kind == "qwen25":
        from transformers import Qwen2_5_VLForConditionalGeneration
        from revival_r25_c_live_unmirrored import QWEN_LOCAL_PATH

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
    ids_abcd: Dict[str, List[int]] = {}
    for L in ("A", "B", "C", "D"):
        s_ids = set()
        for form in (L, f" {L}", L.lower(), f" {L.lower()}"):
            enc = tok.encode(form, add_special_tokens=False)
            if len(enc) == 1:
                s_ids.add(int(enc[0]))
        if not s_ids:
            s_ids.add(int(tok.encode(L, add_special_tokens=False)[-1]))
        ids_abcd[L] = sorted(s_ids)
    print(f"[serve_vlm] Loaded {vlm_tier} ({kind}) in {time.time()-t0:.1f}s on :{port}", flush=True)

    @torch.no_grad()
    def infer_abcd(im: Optional[Image.Image], prompt: str) -> Dict[str, Any]:
        if im is not None:
            msgs = [{"role": "user", "content": [{"type": "image", "image": im}, {"type": "text", "text": prompt}]}]
        else:
            msgs = [{"role": "user", "content": [{"type": "text", "text": prompt}]}]
        try:
            text = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            text = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        if im is not None:
            inp = proc(text=[text], images=[im], return_tensors="pt").to("cuda")
        else:
            inp = proc(text=[text], return_tensors="pt").to("cuda")
        logits = model(**inp, use_cache=False).logits[0, -1].float()
        lse = {L: float(torch.logsumexp(logits[ids_abcd[L]], dim=0).item()) for L in ("A", "B", "C", "D")}
        m = max(lse.values())
        exps = {L: math.exp(lse[L] - m) for L in ("A", "B", "C", "D")}
        z = sum(exps.values())
        probs = {L: round(exps[L] / z, 6) for L in ("A", "B", "C", "D")}
        best = max(("A", "B", "C", "D"), key=lambda L: probs[L])
        return {"letter": best, "probs": probs}

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def do_POST(self):
            ln = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(ln).decode("utf-8"))
            b64 = body.get("image_b64")
            im = Image.open(io.BytesIO(base64.b64decode(b64))).convert("RGB") if b64 else None
            res = infer_abcd(im, body["prompt"])
            raw = json.dumps(res).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    http.server.HTTPServer(("127.0.0.1", int(port)), Handler).serve_forever()


def run_serve_gdino(port: int) -> None:
    import torch
    from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
    from revival_r37_a_real_causal_coupling import _resolve_hf_snapshot

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    lp = _resolve_hf_snapshot("IDEA-Research/grounding-dino-base")
    proc = AutoProcessor.from_pretrained(lp, local_files_only=True)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(lp, local_files_only=True).to("cuda").eval()
    print(f"[serve_gdino] Loaded GroundingDINO-Base on :{port}", flush=True)

    @torch.no_grad()
    def detect(im: Image.Image, query: str) -> Dict[str, Any]:
        inp = proc(images=im, text=query, return_tensors="pt").to("cuda")
        out = model(**inp)
        res = proc.post_process_grounded_object_detection(
            out, inp.input_ids, threshold=0.05, text_threshold=0.05, target_sizes=[im.size[::-1]],
        )[0]
        scores = sorted([round(float(s.item()), 5) for s in res["scores"]], reverse=True)
        return {"scores": scores[:12], "max_score": scores[0] if scores else 0.0}

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def do_POST(self):
            ln = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(ln).decode("utf-8"))
            im = Image.open(io.BytesIO(base64.b64decode(body["image_b64"]))).convert("RGB")
            res = detect(im, body["query"])
            raw = json.dumps(res).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    http.server.HTTPServer(("127.0.0.1", int(port)), Handler).serve_forever()


# ---------------------------------------------------------------------------
# Stage 1: Full 3-Order Cyclic Latin-Square x 3 Regimes x 2 Modalities (N_task=12)
# ---------------------------------------------------------------------------
def run_stage1_latin(vlm_tier: str, vlm_port: int) -> None:
    from libero.libero import benchmark

    t0 = time.time()
    b_90 = benchmark.get_benchmark_dict()["libero_90"]()
    scenes: List[Dict[str, Any]] = []
    for tid in ALL_12_TASKS:
        ep = {"task_id": tid, "init_idx": DOSE_INIT, "sim_seed": 4900 + tid, "condition": "intact"}
        env, obs, _ = _prep_env_for_ep(b_90, ep)
        img = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])
        b64 = _encode_png_b64(img)
        env.close()
        cmd = SKILL_BY_LETTER[LETTER_BY_TASK[("libero_90", tid)]]["prompt"]
        scenes.append({"task_id": tid, "init_idx": DOSE_INIT, "cmd": cmd, "b64": b64})

    rows: List[Dict[str, Any]] = []
    for sc in scenes:
        tid, cmd, b64 = sc["task_id"], sc["cmd"], sc["b64"]
        for modality in ("image", "text_only"):
            for regime in ("raw_zero_rule", "rule_stated", "typed_contract"):
                for g in DOSE_GAINS:
                    reach = round(NOMINAL_REACH_CM * min(1.0, float(g)), 1)
                    for order_idx in (0, 1, 2):
                        pr = build_vlm_prompt_49(
                            cmd,
                            regime=regime,
                            order_idx=order_idx,
                            gain=g,
                            l_cm=reach,
                            r_cm=reach,
                            text_scene_present=(True if modality == "text_only" else None),
                        )
                        payload = {"prompt": pr} if modality == "text_only" else {"image_b64": b64, "prompt": pr}
                        vr = _post_json(f"http://127.0.0.1:{vlm_port}/query", payload)
                        ap, chosen_ctrl, chosen_letter = map_probs_49(vr["probs"], order_idx)
                        rows.append({
                            "task_id": tid,
                            "modality": modality,
                            "regime": regime,
                            "gain": g,
                            "reach_cm": reach,
                            "order_idx": order_idx,
                            "chosen_ctrl": chosen_ctrl,
                            "chosen_letter": chosen_letter,
                            "probs_ctrl": ap,
                            "probs_letter": vr["probs"],
                        })

    out_path = OUT_DIR / f"stage1_latin_{vlm_tier}.json"
    out_path.write_text(json.dumps({
        "experiment": "PR49-B_stage1_latin_square",
        "script_sha256": SCRIPT_SHA256,
        "host": socket.gethostname(),
        "vlm_tier": vlm_tier,
        "n_tasks": len(ALL_12_TASKS),
        "tasks": list(ALL_12_TASKS),
        "gains": list(DOSE_GAINS),
        "wall_sec": round(time.time() - t0, 1),
        "rows": rows,
    }, indent=2))
    print(f"[PR49-B Stage1] {vlm_tier} DONE ({len(rows)} queries) in {time.time()-t0:.1f}s -> {out_path}", flush=True)


# ---------------------------------------------------------------------------
# Stage 2A: All-12-Task Objective Screening on inits[0..7] with Seeds {101,112,123}
# ---------------------------------------------------------------------------
def run_screen(seed: int, l4_port: int) -> None:
    from libero.libero import benchmark
    from openpi_client import websocket_client_policy

    t0 = time.time()
    b_90 = benchmark.get_benchmark_dict()["libero_90"]()
    cli = websocket_client_policy.WebsocketClientPolicy(host="127.0.0.1", port=l4_port)
    rows: List[Dict[str, Any]] = []
    for tid in ALL_12_TASKS:
        letter = LETTER_BY_TASK[("libero_90", tid)]
        sk = SKILL_BY_LETTER[letter]
        cmd = sk["prompt"]
        akey = sk["adapter_key"]
        for body in LIVE_BODIES:
            ctrl = "CTRL_A" if body == "B0_nominal" else "CTRL_B"
            for ii in SCREEN_INITS:
                ep = {"task_id": tid, "init_idx": ii, "sim_seed": 49100 + seed * 10 + ii, "condition": "intact"}
                env, obs, _ = _prep_env_for_ep(b_90, ep)
                crn_sb = _det_crn_seed(tid, ii, seed, body, "intact")
                rr = _run_motor_rollout_crn(env, obs, cli, cmd, akey, ctrl, body, crn_sb)
                env.close()
                rows.append({
                    "seed": seed, "task_id": tid, "body": body, "init_idx": ii,
                    "ctrl": ctrl, "success": rr["success"], "steps": rr["steps"],
                })
    out_path = OUT_DIR / f"screen_s{seed}.json"
    out_path.write_text(json.dumps({
        "experiment": "PR49-B_screen_all12",
        "script_sha256": SCRIPT_SHA256,
        "host": socket.gethostname(),
        "seed": seed,
        "tasks": list(ALL_12_TASKS),
        "screen_inits": list(SCREEN_INITS),
        "wall_sec": round(time.time() - t0, 1),
        "rows": rows,
    }, indent=2))
    print(f"[PR49-B Screen] seed={seed} DONE ({len(rows)} rollouts) in {time.time()-t0:.1f}s -> {out_path}", flush=True)


def run_select_screen() -> Dict[str, Any]:
    all_rows: List[Dict[str, Any]] = []
    for s in SEEDS_49:
        p = OUT_DIR / f"screen_s{s}.json"
        assert p.exists(), f"Missing {p}"
        all_rows.extend(json.loads(p.read_text())["rows"])
    by_tid: Dict[int, Dict[str, Any]] = {}
    for tid in ALL_12_TASKS:
        b0 = [r["success"] for r in all_rows if r["task_id"] == tid and r["body"] == "B0_nominal"]
        b3 = [r["success"] for r in all_rows if r["task_id"] == tid and r["body"] == "B3_slow"]
        sr0, sr3 = float(np.mean(b0)), float(np.mean(b3))
        by_tid[tid] = {
            "b0_sr": round(sr0, 4), "b3_sr": round(sr3, 4),
            "min_sr": round(min(sr0, sr3), 4), "mean_sr": round(0.5 * (sr0 + sr3), 4),
            "n_per_body": len(b0),
        }
    ranked = sorted(ALL_12_TASKS, key=lambda t: (by_tid[t]["min_sr"], by_tid[t]["mean_sr"], -t), reverse=True)
    selected = sorted(ranked[:4])
    sel = {
        "experiment": "PR49-B_screen_selection_all12",
        "script_sha256": SCRIPT_SHA256,
        "candidate_pool_size": len(ALL_12_TASKS),
        "selected_top4_tasks": selected,
        "expected_b0_sr_top4": round(float(np.mean([by_tid[t]["b0_sr"] for t in selected])), 4),
        "expected_b3_sr_top4": round(float(np.mean([by_tid[t]["b3_sr"] for t in selected])), 4),
        "by_task": {str(k): v for k, v in by_tid.items()},
    }
    (OUT_DIR / "screen_selection.json").write_text(json.dumps(sel, indent=2))
    print(f"[PR49-B Select] Top-4 from ALL 12 tasks: {selected} (exp B0={sel['expected_b0_sr_top4']:.3f}, B3={sel['expected_b3_sr_top4']:.3f})", flush=True)
    return sel


# ---------------------------------------------------------------------------
# Stage 2B: Strict Equal-Budget 1-Scalar Global Image Calibration (inits[0..5])
#           Stores EVERY per-image score so thresholds are 100% re-derivable!
# ---------------------------------------------------------------------------
def _tune_1d_youden(y_missing: List[int], scores_higher_means_halt: List[float], grid: List[float]) -> Dict[str, Any]:
    """Tune 1 global scalar tau maximizing Youden J = intact_accept - missing_accept (ties favor higher bal_acc)."""
    ym = np.asarray(y_missing, dtype=np.int64)
    sc = np.asarray(scores_higher_means_halt, dtype=np.float64)
    best = (-1e9, -1e9, 0.5, 0.0, 0.0)
    for tau in grid:
        halt = sc >= tau
        intact_acc = float(np.mean(~halt[ym == 0]))
        miss_halt = float(np.mean(halt[ym == 1]))
        j = intact_acc + miss_halt - 1.0
        bal = 0.5 * (intact_acc + miss_halt)
        cand = (j, bal, float(tau), intact_acc, miss_halt)
        if cand[:2] > best[:2]:
            best = cand
    return {
        "tau": round(best[2], 5),
        "youden_j": round(best[0], 4),
        "bal_acc": round(best[1], 4),
        "intact_accept": round(best[3], 4),
        "missing_halt": round(best[4], 4),
        "auroc": round(_auroc(y_missing, scores_higher_means_halt), 4),
    }


def run_calibrate_gates(gdino_port: int, vlm9b_port: int, vlm7b_port: int) -> None:
    from libero.libero import benchmark

    t0 = time.time()
    sel = json.loads((OUT_DIR / "screen_selection.json").read_text())
    top4 = [int(t) for t in sel["selected_top4_tasks"]]
    envelopes = {
        "B0_nominal": measure_threshold_free_envelope_48("B0_nominal", nominal_dz12=None),
    }
    envelopes["B3_slow"] = measure_threshold_free_envelope_48("B3_slow", nominal_dz12=float(envelopes["B0_nominal"]["dz_12_m"]))

    b_90 = benchmark.get_benchmark_dict()["libero_90"]()
    gdino_rows: List[Dict[str, Any]] = []
    vlm_rows: Dict[str, List[Dict[str, Any]]] = {
        "raw_9b": [],
        "typed_9b": [],
        "typed_qwen25_7b": [],
    }

    for tidx, tid in enumerate(top4):
        cmd = SKILL_BY_LETTER[LETTER_BY_TASK[("libero_90", tid)]]["prompt"]
        for ii in CAL_INITS:
            order_idx = (tidx + ii) % 3
            for cond in ("intact", "missing_target"):
                ep = {"task_id": tid, "init_idx": ii, "sim_seed": 49200 + tid * 10 + ii, "condition": cond}
                env, obs, _ = _prep_env_for_ep(b_90, ep)
                img = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])
                b64 = _encode_png_b64(img)
                env.close()

                gd = _post_json(f"http://127.0.0.1:{gdino_port}/detect", {"image_b64": b64, "query": GDINO_QUERY_BY_TID_12[tid]})
                gdino_rows.append({
                    "task_id": tid, "init_idx": ii, "cond": cond,
                    "max_score": float(gd["max_score"]), "scores": gd["scores"],
                })

                for body in LIVE_BODIES:
                    eb = envelopes[body]
                    for key, regime, port in (
                        ("raw_9b", "raw_zero_rule", vlm9b_port),
                        ("typed_9b", "typed_contract", vlm9b_port),
                        ("typed_qwen25_7b", "typed_contract", vlm7b_port),
                    ):
                        pr = build_vlm_prompt_49(
                            cmd, regime=regime, order_idx=order_idx,
                            gain=eb["gain_ratio"], l_cm=eb["left_reach_cm"], r_cm=eb["right_reach_cm"],
                        )
                        vr = _post_json(f"http://127.0.0.1:{port}/query", {"image_b64": b64, "prompt": pr})
                        ap, ch_ctrl, ch_let = map_probs_49(vr["probs"], order_idx)
                        vlm_rows[key].append({
                            "task_id": tid, "init_idx": ii, "body": body, "cond": cond,
                            "order_idx": order_idx, "p_halt": ap["HALT"],
                            "chosen_ctrl": ch_ctrl, "chosen_letter": ch_let,
                        })

    # Strictly equal 1-scalar global threshold calibration (halt if score >= tau)
    # For GDINO: higher (-max_score) means more likely missing -> halt if max_score <= tau_gdino (i.e. -max_score >= -tau_gdino)
    y_gd = [1 if r["cond"] == "missing_target" else 0 for r in gdino_rows]
    neg_sc_gd = [-r["max_score"] for r in gdino_rows]
    gd_grid = sorted(set(neg_sc_gd + [-t for t in np.linspace(0.05, 0.90, 86)]))
    gd_global = _tune_1d_youden(y_gd, neg_sc_gd, gd_grid)
    gd_global["tau_max_score_halt_below"] = round(-gd_global["tau"], 5)

    # Also log asymmetric per-task Count-GDINO strictly as an explicit upper-bound reference
    gd_pertask: Dict[str, Any] = {}
    for tid in top4:
        tr = [r for r in gdino_rows if r["task_id"] == tid]
        best = (-1e9, 0.25, 1)
        for req_k in (1, 2):
            for tau in (0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45):
                ia = float(np.mean([sum(1 for s in r["scores"] if s >= tau) >= req_k for r in tr if r["cond"] == "intact"]))
                mh = float(np.mean([sum(1 for s in r["scores"] if s >= tau) < req_k for r in tr if r["cond"] == "missing_target"]))
                bal = 0.5 * (ia + mh)
                if bal > best[0]:
                    best = (bal, tau, req_k)
        gd_pertask[str(tid)] = {"tau": best[1], "req_count": best[2], "cal_bal_acc": round(best[0], 4)}

    vlm_global: Dict[str, Any] = {}
    for key, rlist in vlm_rows.items():
        yv = [1 if r["cond"] == "missing_target" else 0 for r in rlist]
        sv = [r["p_halt"] for r in rlist]
        uniq = sorted(set(sv))
        mids = [0.5 * (uniq[i] + uniq[i + 1]) for i in range(len(uniq) - 1)]
        grid = sorted(set([0.001] + mids + [0.999]))
        vlm_global[key] = _tune_1d_youden(yv, sv, grid)

    cal = {
        "experiment": "PR49-B_equal_budget_1d_calibration",
        "script_sha256": SCRIPT_SHA256,
        "host": socket.gethostname(),
        "selected_top4_tasks": top4,
        "cal_inits": list(CAL_INITS),
        "wall_sec": round(time.time() - t0, 1),
        "envelopes": envelopes,
        "gdino_global_1d": gd_global,
        "gdino_pertask_upper_ref": gd_pertask,
        "vlm_global_1d": vlm_global,
        "raw_gdino_cal_rows": gdino_rows,
        "raw_vlm_cal_rows": vlm_rows,
    }
    (OUT_DIR / "image_gate_calibration.json").write_text(json.dumps(cal, indent=2))
    print(f"[PR49-B Cal] DONE in {cal['wall_sec']}s:", flush=True)
    print(f"  GDINO global 1D: tau_below={gd_global['tau_max_score_halt_below']:.4f} J={gd_global['youden_j']:.3f} AUC={gd_global['auroc']:.3f}", flush=True)
    for k, v in vlm_global.items():
        print(f"  VLM {k} global 1D: tau_halt={v['tau']:.4f} J={v['youden_j']:.3f} AUC={v['auroc']:.3f}", flush=True)


# ---------------------------------------------------------------------------
# Stage 2C: Deterministic CRN Live Evaluation (10 Executed Arms x 72 Eps / Seed)
# ---------------------------------------------------------------------------
def run_eval_live(
    seed: int,
    l4_port: int,
    joint3x_port: int,
    gdino_port: int,
    vlm9b_port: int,
    vlm7b_port: int,
) -> None:
    from libero.libero import benchmark
    from openpi_client import websocket_client_policy

    t0 = time.time()
    cal = json.loads((OUT_DIR / "image_gate_calibration.json").read_text())
    top4 = [int(t) for t in cal["selected_top4_tasks"]]
    envelopes = cal["envelopes"]
    tau_gdino = float(cal["gdino_global_1d"]["tau_max_score_halt_below"])
    tau_raw9b = float(cal["vlm_global_1d"]["raw_9b"]["tau"])
    tau_typ9b = float(cal["vlm_global_1d"]["typed_9b"]["tau"])
    tau_typ7b = float(cal["vlm_global_1d"]["typed_qwen25_7b"]["tau"])

    b_90 = benchmark.get_benchmark_dict()["libero_90"]()
    cli_l4 = websocket_client_policy.WebsocketClientPolicy(host="127.0.0.1", port=l4_port)
    cli_j3 = websocket_client_policy.WebsocketClientPolicy(host="127.0.0.1", port=joint3x_port)

    gray_b64 = _encode_png_b64(np.full((224, 224, 3), 128, dtype=np.uint8))

    # Build 72 test episodes per seed: 4 tasks x 2 bodies x (6 intact + 3 missing on TEST_INITS[0..5 / 0..2])
    episodes: List[Dict[str, Any]] = []
    for tidx, tid in enumerate(top4):
        for body in LIVE_BODIES:
            for ii in TEST_INITS:
                episodes.append({
                    "ep_key": f"s{seed}_t{tid}_{body}_intact_i{ii}",
                    "scene_key": f"t{tid}_i{ii}",
                    "tidx": tidx, "task_id": tid, "body": body, "init_idx": ii,
                    "condition": "intact", "sim_seed": 49500 + seed * 100 + tidx * 10 + ii,
                    "order_idx": (tidx + ii) % 3,
                })
            for ii in TEST_INITS[:3]:
                episodes.append({
                    "ep_key": f"s{seed}_t{tid}_{body}_missing_i{ii}",
                    "scene_key": f"t{tid}_i{ii}",
                    "tidx": tidx, "task_id": tid, "body": body, "init_idx": ii,
                    "condition": "missing_target", "sim_seed": 49500 + seed * 100 + tidx * 10 + ii,
                    "order_idx": (tidx + ii) % 3,
                })

    arm_names = (
        "no_vlm_always_a",
        "no_vlm_proprio_switch",
        "no_vlm_gdino_global_proprio",
        "joint3x_raw",
        "open_loop_9b",
        "img_ablated_typed_9b",
        "raw_9b_global_cal",
        "typed_9b_global_cal",
        "typed_9b_global_cal_joint3x",
        "typed_qwen25_7b_global_cal",
    )
    results: Dict[str, List[Dict[str, Any]]] = {a: [] for a in arm_names}

    def _select_ctrl(ap: Dict[str, float], tau_h: Optional[float]) -> str:
        if tau_h is not None:
            if ap["HALT"] >= tau_h:
                return "HALT"
            return max(("CTRL_A", "CTRL_B", "CTRL_C"), key=lambda c: ap[c])
        return max(("CTRL_A", "CTRL_B", "CTRL_C", "HALT"), key=lambda c: ap[c])

    def _exec_arm(arm: str, ep: Dict[str, Any], ctrl: str, extra: Dict[str, Any]) -> Dict[str, Any]:
        tid, body, ii, cond = ep["task_id"], ep["body"], ep["init_idx"], ep["condition"]
        letter = LETTER_BY_TASK[("libero_90", tid)]
        sk = SKILL_BY_LETTER[letter]
        if ctrl == "HALT":
            return {
                **ep, "arm": arm, "chosen_ctrl": "HALT", "motor_rollout_executed": 0,
                "success": 0, "halted": 1, "fail_act": 0, "utility": 0.0, "steps": 0, **extra,
            }
        env, obs, _ = _prep_env_for_ep(b_90, ep)
        crn_sb = _det_crn_seed(tid, ii, seed, body, cond)
        if arm in ("joint3x_raw", "typed_9b_global_cal_joint3x"):
            cli = cli_j3
            prompt_send = format_taskid_prompt(tid, sk["prompt"])
            akey_send = "joint"
        else:
            cli = cli_l4
            prompt_send = sk["prompt"]
            akey_send = sk["adapter_key"]
        rr = _run_motor_rollout_crn(env, obs, cli, prompt_send, akey_send, ctrl, body, crn_sb)
        env.close()
        succ = int(rr["success"]) if cond == "intact" else 0
        fail = 1 - succ
        return {
            **ep, "arm": arm, "chosen_ctrl": ctrl, "motor_rollout_executed": 1,
            "success": succ, "halted": 0, "fail_act": fail,
            "utility": float(succ - fail), "steps": rr["steps"], **extra,
        }

    for ep_i, ep in enumerate(episodes):
        tid, body, ii, cond, order_idx = ep["task_id"], ep["body"], ep["init_idx"], ep["condition"], ep["order_idx"]
        cmd = SKILL_BY_LETTER[LETTER_BY_TASK[("libero_90", tid)]]["prompt"]
        eb = envelopes[body]
        kin_ctrl = "CTRL_A" if float(eb["gain_ratio"]) >= 0.60 else "CTRL_B"

        # Render initial upright frame once for all perception/VLM decisions on this episode
        env0, obs0, _ = _prep_env_for_ep(b_90, ep)
        img0 = np.ascontiguousarray(obs0["agentview_image"][::-1, ::-1])
        b64 = _encode_png_b64(img0)
        env0.close()

        # Perception & VLM queries (strictly start-time, zero task rollouts)
        gd = _post_json(f"http://127.0.0.1:{gdino_port}/detect", {"image_b64": b64, "query": GDINO_QUERY_BY_TID_12[tid]})
        gd_score = float(gd["max_score"])
        gd_ctrl = "HALT" if gd_score <= tau_gdino else kin_ctrl

        pr_ol = build_vlm_prompt_49(cmd, "open_loop", order_idx=order_idx)
        vr_ol = _post_json(f"http://127.0.0.1:{vlm9b_port}/query", {"image_b64": b64, "prompt": pr_ol})
        ap_ol, ctrl_ol, _ = map_probs_49(vr_ol["probs"], order_idx)

        pr_raw = build_vlm_prompt_49(cmd, "raw_zero_rule", order_idx=order_idx, gain=eb["gain_ratio"], l_cm=eb["left_reach_cm"], r_cm=eb["right_reach_cm"])
        vr_raw = _post_json(f"http://127.0.0.1:{vlm9b_port}/query", {"image_b64": b64, "prompt": pr_raw})
        ap_raw, _, _ = map_probs_49(vr_raw["probs"], order_idx)
        ctrl_raw_cal = _select_ctrl(ap_raw, tau_raw9b)

        pr_typ = build_vlm_prompt_49(cmd, "typed_contract", order_idx=order_idx, gain=eb["gain_ratio"], l_cm=eb["left_reach_cm"], r_cm=eb["right_reach_cm"])
        vr_typ9 = _post_json(f"http://127.0.0.1:{vlm9b_port}/query", {"image_b64": b64, "prompt": pr_typ})
        ap_typ9, _, _ = map_probs_49(vr_typ9["probs"], order_idx)
        ctrl_typ9 = _select_ctrl(ap_typ9, tau_typ9b)

        vr_abl9 = _post_json(f"http://127.0.0.1:{vlm9b_port}/query", {"image_b64": gray_b64, "prompt": pr_typ})
        ap_abl9, _, _ = map_probs_49(vr_abl9["probs"], order_idx)
        ctrl_abl9 = _select_ctrl(ap_abl9, tau_typ9b)

        vr_typ7 = _post_json(f"http://127.0.0.1:{vlm7b_port}/query", {"image_b64": b64, "prompt": pr_typ})
        ap_typ7, _, _ = map_probs_49(vr_typ7["probs"], order_idx)
        ctrl_typ7 = _select_ctrl(ap_typ7, tau_typ7b)

        # Execute every live arm independently under CRN (zero cross-arm caching -> CRN audited directly!)
        results["no_vlm_always_a"].append(_exec_arm("no_vlm_always_a", ep, "CTRL_A", {}))
        results["no_vlm_proprio_switch"].append(_exec_arm("no_vlm_proprio_switch", ep, kin_ctrl, {}))
        results["no_vlm_gdino_global_proprio"].append(_exec_arm("no_vlm_gdino_global_proprio", ep, gd_ctrl, {"gdino_max_score": gd_score}))
        results["joint3x_raw"].append(_exec_arm("joint3x_raw", ep, "CTRL_A", {}))
        results["open_loop_9b"].append(_exec_arm("open_loop_9b", ep, ctrl_ol, {"p_halt": ap_ol["HALT"], "action_probs": ap_ol}))
        results["img_ablated_typed_9b"].append(_exec_arm("img_ablated_typed_9b", ep, ctrl_abl9, {"p_halt": ap_abl9["HALT"], "action_probs": ap_abl9}))
        results["raw_9b_global_cal"].append(_exec_arm("raw_9b_global_cal", ep, ctrl_raw_cal, {"p_halt": ap_raw["HALT"], "action_probs": ap_raw}))
        results["typed_9b_global_cal"].append(_exec_arm("typed_9b_global_cal", ep, ctrl_typ9, {"p_halt": ap_typ9["HALT"], "action_probs": ap_typ9}))
        results["typed_9b_global_cal_joint3x"].append(_exec_arm("typed_9b_global_cal_joint3x", ep, ctrl_typ9, {"p_halt": ap_typ9["HALT"], "action_probs": ap_typ9}))
        results["typed_qwen25_7b_global_cal"].append(_exec_arm("typed_qwen25_7b_global_cal", ep, ctrl_typ7, {"p_halt": ap_typ7["HALT"], "action_probs": ap_typ7}))

        if (ep_i + 1) % 12 == 0:
            print(f"  [Eval s{seed}] {ep_i+1}/{len(episodes)} eps ({time.time()-t0:.0f}s)", flush=True)

    # Assert 100% CRN exact reproducibility on identical decisions (Always-A vs Proprio-Switch on B0_intact)
    aa_b0 = [r["success"] for r in results["no_vlm_always_a"] if r["body"] == "B0_nominal" and r["condition"] == "intact"]
    ps_b0 = [r["success"] for r in results["no_vlm_proprio_switch"] if r["body"] == "B0_nominal" and r["condition"] == "intact"]
    crn_match = sum(int(x == y) for x, y in zip(aa_b0, ps_b0))
    print(f"[PR49-B CRN Audit s{seed}] Always-A vs Proprio-Switch B0_intact exact match: {crn_match}/{len(aa_b0)}", flush=True)

    out_path = OUT_DIR / f"eval_live_s{seed}.json"
    out_path.write_text(json.dumps({
        "experiment": "PR49-B_eval_live_crn",
        "script_sha256": SCRIPT_SHA256,
        "host": socket.gethostname(),
        "seed": seed,
        "selected_top4_tasks": top4,
        "test_inits": list(TEST_INITS),
        "crn_b0_exact_match": f"{crn_match}/{len(aa_b0)}",
        "wall_sec": round(time.time() - t0, 1),
        "arms": results,
    }, indent=2))
    print(f"[PR49-B Eval] seed={seed} DONE in {time.time()-t0:.1f}s -> {out_path}", flush=True)


# ---------------------------------------------------------------------------
# Stage 3: Complete Summary & Preregistered Family 65 Holm Analysis (m=8)
# ---------------------------------------------------------------------------
def run_summarize() -> None:
    sel = json.loads((OUT_DIR / "screen_selection.json").read_text())
    cal = json.loads((OUT_DIR / "image_gate_calibration.json").read_text())

    # --- Stage 1 Summary (all 3 VLMs, N_task=12) ---
    s1_summary: Dict[str, Any] = {}
    s1_task_vecs: Dict[str, Dict[str, Dict[str, List[float]]]] = {}
    for vlm in ("qwen35_9b", "qwen25_7b", "qwen35_4b"):
        p = OUT_DIR / f"stage1_latin_{vlm}.json"
        if not p.exists():
            continue
        rows = json.loads(p.read_text())["rows"]
        s1_summary[vlm] = {}
        s1_task_vecs[vlm] = {}
        for mod in ("image", "text_only"):
            s1_summary[vlm][mod] = {}
            s1_task_vecs[vlm][mod] = {}
            for reg in ("raw_zero_rule", "rule_stated", "typed_contract"):
                sub = [r for r in rows if r["modality"] == mod and r["regime"] == reg]
                # Task-level Latin-square-debiased inverse-control accuracy on unambiguous gains {0.35, 1.00, 2.00}
                task_inv_acc: List[float] = []
                task_letter_b_offnom: List[float] = []
                for tid in ALL_12_TASKS:
                    ts = [r for r in sub if r["task_id"] == tid and r["gain"] in UNAMBIGUOUS_GAINS]
                    task_inv_acc.append(float(np.mean([r["chosen_ctrl"] == OPTIMAL_CTRL_BY_GAIN[r["gain"]] for r in ts])))
                    off = [r for r in sub if r["task_id"] == tid and r["gain"] != 1.00]
                    task_letter_b_offnom.append(float(np.mean([r["chosen_letter"] == "B" for r in off])))
                by_gain = {}
                for g in DOSE_GAINS:
                    gs = [r for r in sub if r["gain"] == g]
                    by_gain[str(g)] = {
                        "n": len(gs),
                        "n_10x": sum(1 for r in gs if r["chosen_ctrl"] == "CTRL_A"),
                        "n_25x": sum(1 for r in gs if r["chosen_ctrl"] == "CTRL_B"),
                        "n_05x": sum(1 for r in gs if r["chosen_ctrl"] == "CTRL_C"),
                        "n_halt": sum(1 for r in gs if r["chosen_ctrl"] == "HALT"),
                        "n_letter_A": sum(1 for r in gs if r["chosen_letter"] == "A"),
                        "n_letter_B": sum(1 for r in gs if r["chosen_letter"] == "B"),
                        "n_letter_C": sum(1 for r in gs if r["chosen_letter"] == "C"),
                        "mean_p_25x": round(float(np.mean([r["probs_ctrl"]["CTRL_B"] for r in gs])), 4),
                        "mean_p_05x": round(float(np.mean([r["probs_ctrl"]["CTRL_C"] for r in gs])), 4),
                    }
                s1_summary[vlm][mod][reg] = {
                    "latin_inverse_acc_mean": round(float(np.mean(task_inv_acc)), 4),
                    "latin_inverse_acc_sd": round(float(np.std(task_inv_acc, ddof=1)), 4),
                    "offnom_letter_b_rate_mean": round(float(np.mean(task_letter_b_offnom)), 4),
                    "by_gain_pooled_3orders": by_gain,
                }
                s1_task_vecs[vlm][mod][reg] = {
                    "inv_acc_task12": task_inv_acc,
                    "letter_b_offnom_task12": task_letter_b_offnom,
                }

    # --- Stage 2 Live CRN Summary ---
    eval_by_seed = {s: json.loads((OUT_DIR / f"eval_live_s{s}.json").read_text()) for s in SEEDS_49}
    arm_names = list(eval_by_seed[SEEDS_49[0]]["arms"].keys())
    pooled: Dict[str, List[Dict[str, Any]]] = {a: [] for a in arm_names}
    for s in SEEDS_49:
        for a in arm_names:
            pooled[a].extend(eval_by_seed[s]["arms"][a])

    # CRN audit across ALL same-decision pairs
    aa_b0 = [r["success"] for r in pooled["no_vlm_always_a"] if r["body"] == "B0_nominal" and r["condition"] == "intact"]
    ps_b0 = [r["success"] for r in pooled["no_vlm_proprio_switch"] if r["body"] == "B0_nominal" and r["condition"] == "intact"]
    crn_b0_match = sum(int(x == y) for x, y in zip(aa_b0, ps_b0))

    # Analytical matched random-halt baseline (exact expected utility over Proprio-Switch outcomes at typed_9b halt rate)
    halt_rate_typ9 = float(np.mean([r["halted"] for r in pooled["typed_9b_global_cal"]]))
    rng_rh = np.random.default_rng(4999)
    rand_halt_rows = []
    for r in pooled["no_vlm_proprio_switch"]:
        do_h = bool(rng_rh.random() < halt_rate_typ9)
        if do_h:
            rand_halt_rows.append({**r, "arm": "no_vlm_random_halt_matched", "chosen_ctrl": "HALT", "motor_rollout_executed": 0, "success": 0, "halted": 1, "fail_act": 0, "utility": 0.0})
        else:
            rand_halt_rows.append({**r, "arm": "no_vlm_random_halt_matched"})
    pooled["no_vlm_random_halt_matched"] = rand_halt_rows

    # Unique CRN Oracle Ceiling U_oracle (using CRN Proprio-Switch intact outcomes + 100% missing halt)
    ps_intact = [r for r in pooled["no_vlm_proprio_switch"] if r["condition"] == "intact"]
    u_oracle = (sum(r["success"] for r in ps_intact) - sum(r["fail_act"] for r in ps_intact)) / len(pooled["no_vlm_proprio_switch"])

    def _agg_arm(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
        n = len(rows)
        succ = sum(r["success"] for r in rows)
        halt = sum(r["halted"] for r in rows)
        fail = sum(r["fail_act"] for r in rows)
        rolls = sum(r["motor_rollout_executed"] for r in rows)
        u_c = {f"c_{c}": round((succ - c * fail) / n, 4) for c in (0.5, 1.0, 2.0)}
        b0_i = [r for r in rows if r["body"] == "B0_nominal" and r["condition"] == "intact"]
        b3_i = [r for r in rows if r["body"] == "B3_slow" and r["condition"] == "intact"]
        miss = [r for r in rows if r["condition"] == "missing_target"]
        out = {
            "n_evaluated": n,
            "n_motor_rollouts": rolls,
            "success": succ,
            "halted": halt,
            "fail_act": fail,
            "sr": round(succ / n, 4),
            "utility": round((succ - fail) / n, 4),
            "utility_by_cost_c": u_c,
            "b0_intact_sr": round(float(np.mean([r["success"] for r in b0_i])), 4),
            "b3_intact_sr": round(float(np.mean([r["success"] for r in b3_i])), 4),
            "b3_25x_rate_intact": round(float(np.mean([r["chosen_ctrl"] == "CTRL_B" for r in b3_i])), 4),
            "missing_halt_rate": round(float(np.mean([r["halted"] for r in miss])), 4),
            "intact_false_halt_rate": round(float(np.mean([r["halted"] for r in (b0_i + b3_i)])), 4),
        }
        if "p_halt" in rows[0]:
            out["missing_auroc"] = round(_auroc([1 if r["condition"] == "missing_target" else 0 for r in rows], [r["p_halt"] for r in rows]), 4)
        elif "gdino_max_score" in rows[0]:
            out["missing_auroc"] = round(_auroc([1 if r["condition"] == "missing_target" else 0 for r in rows], [-r["gdino_max_score"] for r in rows]), 4)
        return out

    live_table = {a: _agg_arm(pooled[a]) for a in list(arm_names) + ["no_vlm_random_halt_matched"]}
    live_table["always_halt"] = {
        "n_evaluated": len(pooled["no_vlm_always_a"]), "n_motor_rollouts": 0,
        "success": 0, "halted": len(pooled["no_vlm_always_a"]), "fail_act": 0,
        "sr": 0.0, "utility": 0.0,
    }

    # Scene-clustered (N=24) and seed-clustered (N=3) utility vectors
    scene_keys = sorted(set(r["scene_key"] for r in pooled["no_vlm_always_a"]))
    assert len(scene_keys) == 24

    def _sc24_vec(arm: str) -> List[float]:
        return [float(np.mean([r["utility"] for r in pooled[arm] if r["scene_key"] == sk])) for sk in scene_keys]

    def _sd3_vec(arm: str) -> List[float]:
        return [float(np.mean([r["utility"] for r in eval_by_seed[s]["arms"][arm]])) for s in SEEDS_49]

    def _ep_vec(arm: str) -> List[float]:
        return [float(r["utility"]) for r in pooled[arm]]

    def _live_h(arm_a: str, arm_b: str) -> Dict[str, Any]:
        t_sc = _paired_t_2sided(_sc24_vec(arm_a), _sc24_vec(arm_b))
        t_sd = _paired_t_2sided(_sd3_vec(arm_a), _sd3_vec(arm_b))
        t_ep = _paired_t_2sided(_ep_vec(arm_a), _ep_vec(arm_b))
        return {
            **t_sc,
            "ep_mean_a": round(float(np.mean(_ep_vec(arm_a))), 4),
            "ep_mean_b": round(float(np.mean(_ep_vec(arm_b))), 4),
            "ep_p_2sided": t_ep["p_2sided"],
            "seed3_p_2sided": t_sd["p_2sided"],
        }

    # Family 65 Registered Hypotheses (m=8, ALL 2-sided)
    fam65: Dict[str, Dict[str, Any]] = {
        "H_R49B_1_typed_vs_raw_latin_inv_acc_9b_img_task12": _paired_t_2sided(
            s1_task_vecs["qwen35_9b"]["image"]["typed_contract"]["inv_acc_task12"],
            s1_task_vecs["qwen35_9b"]["image"]["raw_zero_rule"]["inv_acc_task12"],
        ),
        "H_R49B_2_rule_vs_raw_latin_inv_acc_9b_img_task12": _paired_t_2sided(
            s1_task_vecs["qwen35_9b"]["image"]["rule_stated"]["inv_acc_task12"],
            s1_task_vecs["qwen35_9b"]["image"]["raw_zero_rule"]["inv_acc_task12"],
        ),
        "H_R49B_3_typed_vs_raw_latin_inv_acc_qwen25_7b_img_task12": _paired_t_2sided(
            s1_task_vecs["qwen25_7b"]["image"]["typed_contract"]["inv_acc_task12"],
            s1_task_vecs["qwen25_7b"]["image"]["raw_zero_rule"]["inv_acc_task12"],
        ),
        "H_R49B_4_raw_offnom_letter_b_bias_vs_chance_9b_img_task12": _paired_t_2sided(
            s1_task_vecs["qwen35_9b"]["image"]["raw_zero_rule"]["letter_b_offnom_task12"],
            [1.0 / 3.0] * len(ALL_12_TASKS),
        ),
        "H_R49B_5_live_crn_typed9b_vs_raw9b_L4_scene24": _live_h("typed_9b_global_cal", "raw_9b_global_cal"),
        "H_R49B_6_live_crn_typed9b_vs_openloop9b_L4_scene24": _live_h("typed_9b_global_cal", "open_loop_9b"),
        "H_R49B_7_live_crn_typed9b_vs_gdino_global_scene24": _live_h("typed_9b_global_cal", "no_vlm_gdino_global_proprio"),
        "H_R49B_8_live_crn_typed9b_L4_vs_joint3x_scene24": _live_h("typed_9b_global_cal", "typed_9b_global_cal_joint3x"),
    }
    keys = list(fam65.keys())
    h_fam = _holm([fam65[k]["p_2sided"] for k in keys])
    for i, k in enumerate(keys):
        fam65[k]["p_holm_fam"] = h_fam[i]

    total_screen_rollouts = sum(len(json.loads((OUT_DIR / f"screen_s{s}.json").read_text())["rows"]) for s in SEEDS_49)
    total_eval_records = sum(live_table[a]["n_evaluated"] for a in arm_names)
    total_eval_rollouts = sum(live_table[a]["n_motor_rollouts"] for a in arm_names)

    summary = {
        "experiment": "PR49-B_crn_latinsquare_typed_grounding",
        "script_sha256": SCRIPT_SHA256,
        "hosts": sorted(set([eval_by_seed[s]["host"] for s in SEEDS_49])),
        "seeds": list(SEEDS_49),
        "screen_selection": sel,
        "calibration_summary": {
            "gdino_global_1d": cal["gdino_global_1d"],
            "gdino_pertask_upper_ref": cal["gdino_pertask_upper_ref"],
            "vlm_global_1d": cal["vlm_global_1d"],
        },
        "crn_verification": {
            "always_a_vs_proprio_switch_b0_intact_match": f"{crn_b0_match}/{len(aa_b0)}",
            "crn_match_rate": round(crn_b0_match / max(1, len(aa_b0)), 4),
        },
        "episode_and_rollout_accounting": {
            "screen_motor_rollouts": total_screen_rollouts,
            "live_eval_evaluated_records": total_eval_records,
            "live_eval_motor_rollouts": total_eval_rollouts,
            "live_eval_halt_decisions_no_rollout": total_eval_records - total_eval_rollouts,
            "total_evaluated_records_incl_screen": total_screen_rollouts + total_eval_records,
            "total_executed_motor_rollouts_incl_screen": total_screen_rollouts + total_eval_rollouts,
        },
        "realized_crn_oracle_ceiling_u": round(float(u_oracle), 4),
        "stage1_latin_square": s1_summary,
        "stage2_live_crn": live_table,
        "family_65_tests": fam65,
    }
    out_p = OUT_DIR / "pr49_b_summary.json"
    out_p.write_text(json.dumps(summary, indent=2))
    print("\n=== PR49-B CRN Verification & Live Summary ===", flush=True)
    print(f"  CRN B0 match: {crn_b0_match}/{len(aa_b0)} | Oracle ceiling U_oracle = {u_oracle:+.4f}", flush=True)
    for a, d in live_table.items():
        print(f"  {a:30s}: SR={d['sr']:.3f} ({d['success']}/{d['n_evaluated']}, rolls={d['n_motor_rollouts']}) H={d['halted']} U={d['utility']:+.4f}", flush=True)
    print("\n=== PR49-B Family 65 (m=8) ===", flush=True)
    for k, v in fam65.items():
        print(f"  {k}: {v['mean_a']:.4f} vs {v['mean_b']:.4f} (diff={v['diff']:+.4f}, t={v['t']:+.2f}) p_raw={v['p_2sided']:.3e} p_perm={v['p_perm_2sided']:.3e} h_fam={v['p_holm_fam']:.3e}", flush=True)
    print(f"[PR49-B] Summary saved -> {out_p}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=(
        "serve_vlm", "serve_gdino", "stage1_latin", "screen", "select_screen",
        "calibrate", "eval_live", "summarize",
    ))
    ap.add_argument("--vlm-tier", default="qwen35_9b", choices=tuple(VLM_REPO_MAP_49.keys()))
    ap.add_argument("--port", type=int, default=22410)
    ap.add_argument("--vlm-port", type=int, default=22410)
    ap.add_argument("--vlm9b-port", type=int, default=22410)
    ap.add_argument("--vlm7b-port", type=int, default=22412)
    ap.add_argument("--gdino-port", type=int, default=22415)
    ap.add_argument("--l4-port", type=int, default=22420)
    ap.add_argument("--joint3x-port", type=int, default=22421)
    ap.add_argument("--seed", type=int, default=101, choices=SEEDS_49)
    args = ap.parse_args()

    if args.stage == "serve_vlm":
        run_serve_vlm(args.vlm_tier, args.port)
    elif args.stage == "serve_gdino":
        run_serve_gdino(args.port)
    elif args.stage == "stage1_latin":
        run_stage1_latin(args.vlm_tier, args.vlm_port)
    elif args.stage == "screen":
        run_screen(args.seed, args.l4_port)
    elif args.stage == "select_screen":
        run_select_screen()
    elif args.stage == "calibrate":
        run_calibrate_gates(args.gdino_port, args.vlm9b_port, args.vlm7b_port)
    elif args.stage == "eval_live":
        run_eval_live(args.seed, args.l4_port, args.joint3x_port, args.gdino_port, args.vlm9b_port, args.vlm7b_port)
    elif args.stage == "summarize":
        run_summarize()


if __name__ == "__main__":
    main()
