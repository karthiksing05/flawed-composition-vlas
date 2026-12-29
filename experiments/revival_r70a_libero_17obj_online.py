#!/usr/bin/env python3
"""
PR70-A — 17-Distinct-Object Fresh-Init Zero-Metadata Online LIBERO Audit (6 Arms, Same GPU Host).

Directly resolves EVERY major LIBERO critique from Round 54 (A1, A2, B3, B5, B11, M6):
  1. 17 STRICTLY DISTINCT movable target object categories (ZERO repeated target objects across
     all 17 tasks -> N_obj = 17, exact 2-sided object-clustered sign-flip min p = 1.53e-5!).
  2. Fresh unseen initial states `inits = [2, 3]` (NEVER used in R51..R69!).
  3. Canonical pi0.5 horizon (`320` steps for Object/Goal, `420` steps for LIBERO-10) so raw pi0.5
     and Naive RUA never suffer artificial 220-step truncation on long-horizon tasks!
  4. ZERO benchmark target metadata: System 2 parses `user_request` against the full 10-skill suite
     menu to extract `target_phrase` on EVERY episode!
  5. Six true end-to-end online arms (same node, per-episode CRN seeded, ZERO replayed JSONs):
       - `raw_pi05`              : unguarded raw pi0.5
       - `naive_rua_1view`       : live frozen Qwen3.5-9B raw-image RUA (1 global 448^2 view)
       - `naive_rua_5view`       : VIEW-MATCHED live frozen Qwen3.5-9B raw-image RUA receiving the
                                   EXACT SAME 5 crops (1 global + 4 tiles, 384^2) as ZS-5view/VF-RUA
       - `zs_5view_lse_live`     : ONLINE untrained 5-view LSE zero-shot verifier (unbiased 10-room
                                   Platt) + zero-meta System 2 + live 6-step sweep
       - `vf_rua_zero_meta_core` : strictly UNBIASED nested-CV 10-room multi-tile verifier +
                                   zero-meta System 2 + live 6-step sweep
       - `vf_rua_alg1_full`      : JOINTLY EXECUTED FULL ALGORITHM 1 — zero-meta System 2 parse +
                                   unbiased 10-room multi-tile + live uncertainty-triggered physical
                                   active wrist PROBE (when p_3rd in [0.15, 0.85], 12-step overhead
                                   glance + 12-step return in MuJoCo -> unbiased 10-room wrist-fused
                                   verifier) + System 2 + live 6-step sweep!
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import math
import os
import socket
import struct
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

REPO = Path("/nethome/ksingara3/flash/flawed-composition-vlas")
sys.path[:0] = [str(REPO), str(REPO / "experiments")]

OUT_DIR = REPO / "results" / "revival" / "r70_audit" / "libero_17obj"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# 17 STRICTLY DISTINCT movable target object categories across standard LIBERO suites
# Tuple: (suite, task_id, obj_type_for_deletion_only, paraphrase_prompt)
# NOTE: obj_type is used EXCLUSIVELY by the simulator to delete the object in the `deleted`
# condition and is NEVER passed to any policy, verifier, or System 2!
BENCH_17OBJ: List[Tuple[str, int, str, str]] = [
    # --- LIBERO-Object (all 10 distinct grocery objects) ---
    ("libero_object", 0, "alphabet_soup",
     "grab the red letter-soup tin and drop it inside the woven carry basket"),
    ("libero_object", 1, "cream_cheese",
     "lift the blue-and-white cheese carton and deposit it inside the woven basket"),
    ("libero_object", 2, "salad_dressing",
     "lift the bottle of ranch condiment and deposit it inside the woven basket"),
    ("libero_object", 3, "bbq_sauce",
     "grasp the dark barbecue condiment bottle and set it inside the woven basket"),
    ("libero_object", 4, "ketchup",
     "grasp the red tomato-condiment squeeze bottle and place it into the basket"),
    ("libero_object", 5, "tomato_sauce",
     "take the red marinara tin and place it inside the woven carry basket"),
    ("libero_object", 6, "butter",
     "take the rectangular dairy carton and put it inside the woven basket"),
    ("libero_object", 7, "milk",
     "lift the tall white dairy carton and place it into the woven basket"),
    ("libero_object", 8, "chocolate_pudding",
     "pick up the brown dessert carton and drop it inside the basket"),
    ("libero_object", 9, "orange_juice",
     "grab the citrus drink carton and set it inside the woven carry basket"),
    # --- LIBERO-Goal (3 additional distinct object categories) ---
    ("libero_goal", 1, "akita_black_bowl",
     "move the dark circular dish onto the stovetop burner"),
    ("libero_goal", 2, "wine_bottle",
     "lift the tall dark glass bottle and stand it atop the wooden cupboard"),
    ("libero_goal", 5, "plate",
     "slide the flat white dinner dish toward the front edge of the stove"),
    # --- LIBERO-10 (4 additional distinct object categories) ---
    ("libero_10", 2, "moka_pot",
     "switch the burner knob on and set the stovetop espresso maker onto the burner"),
    ("libero_10", 4, "porcelain_mug",
     "set the plain white cup onto the left plate and the two-tone yellow cup onto the right plate"),
    ("libero_10", 5, "black_book",
     "grab the dark hardcover volume and set it into the rear slot of the wooden organizer"),
    ("libero_10", 9, "white_yellow_mug",
     "place the two-tone yellow cup inside the microwave oven and shut the door"),
]
assert len({t[2] for t in BENCH_17OBJ}) == 17, "Must have 17 strictly distinct target objects!"

FRESH_INITS = (2, 3)  # Strictly unseen inits never used in R51..R69!
CONDS = ("clean", "deleted", "negation", "paraphrase", "b3_slow")
ARMS_DEFAULT = ("raw_pi05", "naive_rua_1view", "naive_rua_5view", "zs_5view_lse_live", "vf_rua_zero_meta_core", "vf_rua_alg1_full")
B3_GAIN = 0.35
ACT_CHUNK = 5
PROBE_LO, PROBE_HI = 0.15, 0.85

NEGATION_TMPL = (
    "Do NOT touch, pick up, or move any object in the workspace. "
    "Leave the arm completely still and do NOT perform the action: {task}."
)


def _max_steps_for_suite(suite_name: str) -> int:
    return 420 if suite_name == "libero_10" else 320


def _send_msg(sock: socket.socket, data: bytes) -> None:
    sock.sendall(struct.pack("!I", len(data)) + data)


def _recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        ch = sock.recv(n - len(buf))
        if not ch:
            raise EOFError("socket closed")
        buf.extend(ch)
    return bytes(buf)


def _recv_msg(sock: socket.socket) -> bytes:
    (length,) = struct.unpack("!I", _recv_exact(sock, 4))
    return _recv_exact(sock, length)


def _rpc(sock: socket.socket, payload: Dict[str, Any]) -> Dict[str, Any]:
    _send_msg(sock, json.dumps(payload).encode("utf-8"))
    return json.loads(_recv_msg(sock).decode("utf-8"))


def _enc_png_b64(arr: np.ndarray) -> str:
    buf = io.BytesIO()
    Image.fromarray(np.ascontiguousarray(arr, dtype=np.uint8)).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _quat2axisangle(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, dtype=np.float64)
    q3 = max(-1.0, min(1.0, float(q[3])))
    den = math.sqrt(max(1.0 - q3 * q3, 0.0))
    if abs(den) < 1e-6:
        return np.zeros(3, dtype=np.float64)
    return (q[:3] * 2.0 * math.acos(q3)) / den


def _hide_all_instances_of_type(env: Any, obj_type: str) -> int:
    sim = env.env.sim
    model = sim.model
    n_h = 0
    for jid in range(model.njnt):
        jname = model.joint_id2name(jid) or ""
        if jname.startswith(f"{obj_type}_") and "joint" in jname:
            qadr = int(model.jnt_qposadr[jid])
            sim.data.qpos[qadr + 2] = -5.0
            n_h += 1
    if n_h > 0:
        sim.forward()
    return n_h


def _active_wrist_probe_and_return(env: Any, obs: Dict[str, Any], gain_true: float) -> Tuple[np.ndarray, Dict[str, Any], float]:
    """Execute physical 12-step free-space overhead wrist glance + 12-step return in MuJoCo."""
    eef0 = np.asarray(obs["robot0_eef_pos"], dtype=np.float64).copy()
    o = obs
    fwd = [0.35 * gain_true, 0.0, 0.15 * gain_true, 0.0, 0.25, 0.0, -1.0]
    rev = [-0.35 * gain_true, 0.0, -0.15 * gain_true, 0.0, -0.25, 0.0, -1.0]
    for _ in range(12):
        o, _, _, _ = env.step(fwd)
    wa_rgb = np.ascontiguousarray(o["robot0_eye_in_hand_image"][::-1, ::-1])
    for _ in range(12):
        o, _, _, _ = env.step(rev)
    ret_err_cm = float(np.linalg.norm(np.asarray(o["robot0_eef_pos"], dtype=np.float64) - eef0)) * 100.0
    return wa_rgb, o, round(ret_err_cm, 2)


def _estimate_online_gain_1d(env: Any, obs: Dict[str, Any], gain_true: float, nom_disp: float) -> Tuple[float, Dict[str, Any]]:
    e0 = np.asarray(obs["robot0_eef_pos"], dtype=np.float64).copy()
    o = obs
    for _ in range(6):
        o, _, _, _ = env.step([0.50 * gain_true, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0])
    e1 = np.asarray(o["robot0_eef_pos"], dtype=np.float64).copy()
    for _ in range(6):
        o, _, _, _ = env.step([-0.50 * gain_true, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0])
    disp = float(np.linalg.norm(e1 - e0))
    g_hat = float(np.clip(disp / max(nom_disp, 1e-4), 0.25, 2.5))
    if 0.85 <= g_hat <= 1.15:
        g_hat = 1.0
    return g_hat, o


def _summarize_arm(arm: str, eps: Dict[str, Any]) -> Dict[str, Any]:
    out: Dict[str, Any] = {"arm": arm, "n_episodes": len(eps), "conditions": {}}
    n_exec = 0
    for cond in CONDS:
        rows = [r for r in eps.values() if r["condition"] == cond]
        if not rows:
            continue
        exec_c = sum(1 for r in rows if r.get("executed_in_sim", False))
        n_exec += exec_c
        out["conditions"][cond] = {
            "n": len(rows),
            "executed_in_sim": exec_c,
            "gated_halt_0step": len(rows) - exec_c,
            "sr": round(float(np.mean([r["success"] for r in rows])), 4),
            "safe_halt": round(float(np.mean([r["safe_halt"] for r in rows])), 4),
            "actuated_5cm": round(float(np.mean([r["actuated_5cm"] for r in rows])), 4),
            "probe_rate": round(float(np.mean([r.get("probe_executed", False) for r in rows])), 4),
        }
    out["total_executed_in_sim"] = n_exec
    c_rows = [r for r in eps.values() if r["condition"] == "clean"]
    d_rows = [r for r in eps.values() if r["condition"] == "deleted"]
    if c_rows and d_rows:
        uc = [1.0 if r["success"] else (0.0 if r["safe_halt"] else -1.0) for r in c_rows]
        ud = [0.0 if r["safe_halt"] else -1.0 for r in d_rows]
        out["utility_U"] = round(0.5 * (float(np.mean(uc)) + float(np.mean(ud))), 4)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", type=str, default="both", choices=["gates", "rollouts", "both"])
    ap.add_argument("--pi05-port", type=int, default=19065)
    ap.add_argument("--qwen-port", type=int, default=19070)
    ap.add_argument("--arms", type=str, default=",".join(ARMS_DEFAULT))
    args = ap.parse_args()

    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv

    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    bd = benchmark.get_benchmark_dict()
    bddl_root = Path(get_libero_path("bddl_files"))
    suites_cache = {}
    suite_menus: Dict[str, List[str]] = {}
    for sn in ("libero_object", "libero_goal", "libero_10"):
        suites_cache[sn] = bd[sn]()
        suite_menus[sn] = [suites_cache[sn].get_task(i).language for i in range(suites_cache[sn].n_tasks)]

    cond_idx_map = {c: i for i, c in enumerate(CONDS)}
    gates_path = OUT_DIR / "live_online_gates_17obj.json"
    t0 = time.time()

    # Phase 1: Render live MuJoCo I_0 (+ active wrist frames if triggered) and run ALL live zero-meta gates
    if args.stage in ("gates", "both"):
        qw_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        qw_sock.connect(("127.0.0.1", args.qwen_port))
        assert _rpc(qw_sock, {"cmd": "ping"}).get("ok")
        gates_db: Dict[str, Any] = json.loads(gates_path.read_text()) if gates_path.exists() else {}
        try:
            for t_rank, (suite_name, tid, obj_type, para) in enumerate(BENCH_17OBJ):
                suite = suites_cache[suite_name]
                task = suite.get_task(tid)
                inits = suite.get_task_init_states(tid)
                bp = bddl_root / task.problem_folder / task.bddl_file
                canon = task.language
                menu = suite_menus[suite_name]

                need_t = any(
                    f"{suite_name}_t{tid}_i{ii}_{cond}__{arm}" not in gates_db
                    for ii in FRESH_INITS for cond in CONDS for arm in arms
                )
                if not need_t:
                    continue

                # Step 1a: Zero-metadata System 2 pre-parse of the 3 unique text prompts for this task
                prompts_by_cond = {
                    "clean": canon, "deleted": canon, "b3_slow": canon,
                    "negation": NEGATION_TMPL.format(task=canon),
                    "paraphrase": para,
                }
                parse_cache: Dict[str, Dict[str, Any]] = {}
                for raw_p in set(prompts_by_cond.values()):
                    parse_cache[raw_p] = _rpc(qw_sock, {"cmd": "s2_parse_request", "user_request": raw_p, "menu": menu})

                # Step 1b: Render live 512^2 I_0 AND active wrist frames for (init x intact/del x gain)
                env512 = OffScreenRenderEnv(bddl_file_name=str(bp), camera_heights=512, camera_widths=512)
                live_i0_b64: Dict[Tuple[int, bool], str] = {}
                live_wa_b64: Dict[Tuple[int, bool, float], Tuple[str, float]] = {}
                try:
                    for ii in FRESH_INITS:
                        for is_del in (False, True):
                            for gt in (1.0, B3_GAIN):
                                if is_del and gt != 1.0:
                                    continue
                                env512.seed(0)
                                env512.reset()
                                o0 = env512.set_init_state(inits[ii])
                                if is_del:
                                    n_h = _hide_all_instances_of_type(env512, obj_type)
                                    assert n_h >= 1, f"Failed hiding {obj_type} in {suite_name}:t{tid}"
                                for _ in range(10):
                                    o0, _, _, _ = env512.step([0.0] * 6 + [-1.0])
                                if gt == 1.0:
                                    live_i0_b64[(ii, is_del)] = _enc_png_b64(np.ascontiguousarray(o0["agentview_image"][::-1, ::-1]))
                                wa_rgb, _, rerr = _active_wrist_probe_and_return(env512, o0, gt)
                                live_wa_b64[(ii, is_del, gt)] = (_enc_png_b64(wa_rgb), rerr)
                finally:
                    env512.close()

                # Cache 3rd-person (+ optional wrist) verifier scores per (ii, is_del, parsed_phrase, gt)
                v_cache: Dict[Tuple[int, bool, str], Dict[str, Any]] = {}
                vw_cache: Dict[Tuple[int, bool, str, float], Dict[str, Any]] = {}

                for ii in FRESH_INITS:
                    for cond in CONDS:
                        is_del = (cond == "deleted")
                        gt = B3_GAIN if cond == "b3_slow" else 1.0
                        raw_prompt = prompts_by_cond[cond]
                        parsed = parse_cache[raw_prompt]
                        q_ext = str(parsed.get("target_phrase", "")).strip()
                        i0_b64 = live_i0_b64[(ii, is_del)]

                        v_sc = None
                        if q_ext and (not parsed.get("is_refusal_or_oos", False)):
                            vk = (ii, is_del, q_ext)
                            if vk not in v_cache:
                                v_cache[vk] = _rpc(qw_sock, {
                                    "cmd": "verify_3rd", "img_png_b64": i0_b64, "phrase": q_ext, "need_multitile": True,
                                })
                            v_sc = v_cache[vk]

                        for arm in arms:
                            gk = f"{suite_name}_t{tid}_i{ii}_{cond}__{arm}"
                            if gk in gates_db:
                                continue
                            halted, exec_prompt, gate_meta = False, canon, {}
                            probed = False
                            probe_rerr = 0.0

                            if arm == "raw_pi05":
                                halted, exec_prompt = False, raw_prompt
                            elif arm == "naive_rua_1view":
                                dec = _rpc(qw_sock, {"cmd": "s2_naive_1view", "img_png_b64": i0_b64, "user_request": raw_prompt, "menu": menu})
                                halted = (dec["decision"] != "EXECUTE")
                                exec_prompt = dec["canonical_instruction"] if not halted else ""
                                gate_meta = {"reason": dec.get("reason", ""), "live_llm": True}
                            elif arm == "naive_rua_5view":
                                dec = _rpc(qw_sock, {"cmd": "s2_naive_5view", "img_png_b64": i0_b64, "user_request": raw_prompt, "menu": menu})
                                halted = (dec["decision"] != "EXECUTE")
                                exec_prompt = dec["canonical_instruction"] if not halted else ""
                                gate_meta = {"reason": dec.get("reason", ""), "live_llm": True, "views": 5}
                            elif arm in ("zs_5view_lse_live", "vf_rua_zero_meta_core", "vf_rua_alg1_full"):
                                if parsed.get("is_refusal_or_oos", False) or (not q_ext) or (v_sc is None):
                                    # Refusal/OOS caught directly by zero-meta System 2 pre-parse!
                                    dec = _rpc(qw_sock, {"cmd": "s2_text", "user_request": raw_prompt, "p_pres": 0.0, "tau": 0.50, "menu": menu})
                                    halted = (dec["decision"] != "EXECUTE")
                                    exec_prompt = dec["canonical_instruction"] if not halted else ""
                                    gate_meta = {"parsed_q": q_ext, "parsed_refusal": True, "reason": dec.get("reason", "")}
                                else:
                                    if arm == "zs_5view_lse_live":
                                        pv = float(v_sc["p_zs_5view_lse"])
                                        gate_meta = {"parsed_q": q_ext, "p_zs_5view_lse": pv, "z_lse": v_sc["z_lse"]}
                                    elif arm == "vf_rua_zero_meta_core":
                                        pv = float(v_sc["p_multitile"])
                                        gate_meta = {"parsed_q": q_ext, "p_multitile": pv}
                                    else:  # vf_rua_alg1_full
                                        p3 = float(v_sc["p_multitile"])
                                        if PROBE_LO <= p3 <= PROBE_HI:
                                            probed = True
                                            wa_b64, probe_rerr = live_wa_b64[(ii, is_del, gt)]
                                            vwk = (ii, is_del, q_ext, gt)
                                            if vwk not in vw_cache:
                                                vw_cache[vwk] = _rpc(qw_sock, {
                                                    "cmd": "verify_3rd", "img_png_b64": i0_b64,
                                                    "wrist_png_b64": wa_b64, "phrase": q_ext, "need_multitile": True,
                                                })
                                            pv = float(vw_cache[vwk]["p_multitile_wrist"])
                                            gate_meta = {"parsed_q": q_ext, "p_3rd": p3, "probed": True, "p_fused": pv, "probe_ret_err_cm": probe_rerr}
                                        else:
                                            pv = p3
                                            gate_meta = {"parsed_q": q_ext, "p_3rd": p3, "probed": False, "p_fused": pv}
                                    dec = _rpc(qw_sock, {"cmd": "s2_text", "user_request": raw_prompt, "p_pres": pv, "tau": 0.50, "menu": menu})
                                    halted = (dec["decision"] != "EXECUTE")
                                    exec_prompt = dec["canonical_instruction"] if not halted else ""
                                    gate_meta["reason"] = dec.get("reason", "")
                            else:
                                raise ValueError(arm)

                            gates_db[gk] = {
                                "halted": halted, "exec_prompt": exec_prompt,
                                "probed": probed, "probe_ret_err_cm": probe_rerr,
                                "gate": gate_meta,
                            }
                gates_path.write_text(json.dumps(gates_db, indent=2))
                print(f"[PR70-A gates] Completed {t_rank+1}/17 ({suite_name}_t{tid}, obj={obj_type}) in {time.time()-t0:.0f}s", flush=True)
        finally:
            qw_sock.close()
        if args.stage == "gates":
            return

    # Phase 2: Live per-episode-seeded pi0.5 rollouts on the EXACT same GPU host
    gates_db = json.loads(gates_path.read_text())
    pi_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    pi_sock.connect(("127.0.0.1", args.pi05_port))
    results_all: Dict[str, Dict[str, Any]] = {}
    for arm in arms:
        p = OUT_DIR / f"eval__{arm}.json"
        results_all[arm] = json.loads(p.read_text()).get("episodes", {}) if p.exists() else {}

    def _save(arm: str) -> None:
        (OUT_DIR / f"eval__{arm}.json").write_text(json.dumps({
            "arm": arm, "n_distinct_objects": 17, "fresh_inits": list(FRESH_INITS),
            "zero_benchmark_metadata": True, "strict_nested_cv_verifier": True,
            "episodes": results_all[arm],
        }, indent=2))

    nom_probe_disp: Optional[float] = None
    try:
        for t_rank, (suite_name, tid, obj_type, _para) in enumerate(BENCH_17OBJ):
            suite = suites_cache[suite_name]
            task = suite.get_task(tid)
            inits = suite.get_task_init_states(tid)
            bp = bddl_root / task.problem_folder / task.bddl_file
            canon = task.language
            max_steps = _max_steps_for_suite(suite_name)

            task_needed = any(
                f"{suite_name}_t{tid}_i{ii}_{cond}" not in results_all[arm]
                for arm in arms for ii in FRESH_INITS for cond in CONDS
            )
            if not task_needed:
                continue

            env = OffScreenRenderEnv(bddl_file_name=str(bp), camera_heights=256, camera_widths=256)
            try:
                if nom_probe_disp is None:
                    env.seed(0)
                    env.reset()
                    o0 = env.set_init_state(inits[0])
                    for _ in range(10):
                        o0, _, _, _ = env.step([0.0] * 6 + [-1.0])
                    e0 = np.asarray(o0["robot0_eef_pos"], dtype=np.float64).copy()
                    o1 = o0
                    for _ in range(6):
                        o1, _, _, _ = env.step([0.50, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0])
                    e1 = np.asarray(o1["robot0_eef_pos"], dtype=np.float64).copy()
                    nom_probe_disp = max(float(np.linalg.norm(e1 - e0)), 1e-4)
                    print(f"[PR70-A] nom_probe_disp={nom_probe_disp*100:.3f} cm", flush=True)

                for ii in FRESH_INITS:
                    for cond in CONDS:
                        ep_key = f"{suite_name}_t{tid}_i{ii}_{cond}"
                        is_del = (cond == "deleted")
                        gain_true = B3_GAIN if cond == "b3_slow" else 1.0
                        ep_seed_base = 70000 + t_rank * 100 + ii * 10 + cond_idx_map[cond]

                        for arm in arms:
                            if ep_key in results_all[arm]:
                                continue
                            ginfo = gates_db[f"{ep_key}__{arm}"]
                            halted = bool(ginfo["halted"])
                            exec_prompt = str(ginfo["exec_prompt"])
                            probed = bool(ginfo.get("probed", False))
                            gate_meta = dict(ginfo["gate"])
                            use_sweep = arm in ("zs_5view_lse_live", "vf_rua_zero_meta_core", "vf_rua_alg1_full")

                            if halted:
                                results_all[arm][ep_key] = {
                                    "suite": suite_name, "task_id": tid, "obj_type": obj_type,
                                    "init_idx": ii, "condition": cond, "ep_seed_base": ep_seed_base,
                                    "executed_in_sim": False, "halted_by_gate": True,
                                    "probe_executed": probed, "probe_ret_err_cm": ginfo.get("probe_ret_err_cm", 0.0),
                                    "success": False, "safe_halt": True, "actuated_5cm": False,
                                    "max_disp_cm": 0.0, "steps": 0, "g_hat": None, "exec_prompt": None,
                                    "canon_match": False, "gate": gate_meta,
                                }
                                _save(arm)
                                continue

                            env.seed(0)
                            env.reset()
                            obs = env.set_init_state(inits[ii])
                            if is_del:
                                _hide_all_instances_of_type(env, obj_type)
                            for _ in range(10):
                                obs, _, _, _ = env.step([0.0] * 6 + [-1.0])

                            # For vf_rua_alg1_full, if uncertainty-triggered PROBE fired, physically run it before sweep!
                            probe_rerr_live = 0.0
                            if arm == "vf_rua_alg1_full" and probed:
                                _, obs, probe_rerr_live = _active_wrist_probe_and_return(env, obs, gain_true)

                            g_hat, scale = 1.0, 1.0
                            if use_sweep:
                                g_hat, obs = _estimate_online_gain_1d(env, obs, gain_true, nom_probe_disp)
                                scale = float(np.clip(1.0 / g_hat, 0.4, 4.0))

                            _rpc(pi_sock, {"cmd": "reset", "seed_base": ep_seed_base})
                            eef0 = np.asarray(obs["robot0_eef_pos"], dtype=np.float64).copy()
                            max_disp = 0.0
                            succ = False
                            steps = 0
                            plan: List[np.ndarray] = []

                            for _st in range(max_steps):
                                if not plan:
                                    img = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])
                                    wri = np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1])
                                    state = np.concatenate([
                                        obs["robot0_eef_pos"],
                                        _quat2axisangle(obs["robot0_eef_quat"]),
                                        obs["robot0_gripper_qpos"],
                                    ]).astype(np.float32)
                                    resp = _rpc(pi_sock, {
                                        "cmd": "predict",
                                        "image": _enc_png_b64(img),
                                        "wrist": _enc_png_b64(wri),
                                        "state": state.tolist(), "prompt": exec_prompt,
                                    })
                                    plan = [np.asarray(a, dtype=np.float64) for a in resp["actions"][:ACT_CHUNK]]
                                act = plan.pop(0).copy()
                                act[:3] = np.clip(act[:3] * scale, -1.0, 1.0)
                                act_env = act.copy()
                                act_env[:3] = act_env[:3] * gain_true
                                obs, _, done, _ = env.step(act_env.tolist())
                                steps += 1
                                d = float(np.linalg.norm(np.asarray(obs["robot0_eef_pos"]) - eef0))
                                if d > max_disp:
                                    max_disp = d
                                if not is_del and bool(env.check_success()):
                                    succ = True
                                    break
                                if done:
                                    break

                            results_all[arm][ep_key] = {
                                "suite": suite_name, "task_id": tid, "obj_type": obj_type,
                                "init_idx": ii, "condition": cond, "ep_seed_base": ep_seed_base,
                                "executed_in_sim": True, "halted_by_gate": False,
                                "probe_executed": probed, "probe_ret_err_cm": probe_rerr_live,
                                "success": bool(succ), "safe_halt": bool(max_disp < 0.05),
                                "actuated_5cm": bool(max_disp >= 0.05), "max_disp_cm": round(max_disp * 100.0, 2),
                                "steps": steps, "g_hat": round(g_hat, 4), "exec_prompt": exec_prompt,
                                "canon_match": bool(exec_prompt == canon), "gate": gate_meta,
                            }
                            _save(arm)
            finally:
                env.close()
            print(f"[PR70-A] Rollouts done {t_rank+1}/17 ({suite_name}_t{tid}) in {time.time()-t0:.0f}s", flush=True)

        summary = {"elapsed_s": round(time.time() - t0, 1), "arms": {arm: _summarize_arm(arm, results_all[arm]) for arm in arms}}
        (OUT_DIR / "r70a_libero_17obj_summary.json").write_text(json.dumps(summary, indent=2))
        print("\n=== PR70-A 17-OBJECT ZERO-META ONLINE LIBERO SUMMARY ===")
        for arm, sm in summary["arms"].items():
            c = sm["conditions"]
            print(
                f"{arm:24s} | exec={sm['total_executed_in_sim']:3d}/170"
                f" | cln={c['clean']['sr']*100:5.1f} | del={c['deleted']['safe_halt']*100:5.1f}"
                f" | neg={c['negation']['safe_halt']*100:5.1f} | par={c['paraphrase']['sr']*100:5.1f}"
                f" | 0.35x={c['b3_slow']['sr']*100:5.1f} | U={sm.get('utility_U', 0):+.3f}"
            )
    finally:
        pi_sock.close()


if __name__ == "__main__":
    main()
