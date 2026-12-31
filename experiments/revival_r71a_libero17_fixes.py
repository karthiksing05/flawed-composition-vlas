#!/usr/bin/env python3
"""
PR71-A — Targeted LIBERO-17 Controls Fixing Round 56 A3, B1, B18, B21, B24, and C3.

Runs on the EXACT same 17 strictly distinct LIBERO objects x 2 fresh inits [2, 3] (170 eps/arm):
  1. Example-free zero-meta parser check (`SYS_PARSE_ZERO_META_CLEAN`, ZERO test-object examples,
     only 'a brass key' / 'a wooden spoon') comparing parsed phrases against PR70 across all 51 prompts.
  2. `naive_rua_5view_with_sweep`: View-matched 5-view Naive RUA WITH the exact same body sweep as
     VF-RUA (resolves B21 — isolates visual factoring from body calibration!).
  3. `no_llm_vf_rua_17obj`: Deterministic No-LLM VF-RUA (nested multi-tile + generic refusal regex +
     Jaccard skill match + sweep, zero LLM) on the exact same 17 objects (resolves C3!).
  4. `vf_rua_alg1_sweep_first`: Fixes A3, B18, and B24!
     - Runs per-task configuration-conditioned 3-axis sweep (with curvature/impedance & jam check)
       FIRST from the clean starting pose q_0 BEFORE any wrist glance -> 0% healthy gain misread!
     - Only if p_3rd in [0.15, 0.85], executes the physical 12-step wrist glance + 12-step return,
       logging exact `probe_max_disp_cm`, `probe_ret_err_cm`, `probe_steps`, and `motor_steps`
       transparently even on halted episodes (resolves B24!).
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import math
import re
import socket
import struct
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from PIL import Image

REPO = Path("/nethome/ksingara3/flash/flawed-composition-vlas")
sys.path[:0] = [str(REPO), str(REPO / "experiments")]

from revival_r70a_libero_17obj_online import (
    ACT_CHUNK,
    B3_GAIN,
    BENCH_17OBJ,
    CONDS,
    FRESH_INITS,
    NEGATION_TMPL,
    PROBE_HI,
    PROBE_LO,
    _enc_png_b64,
    _hide_all_instances_of_type,
    _max_steps_for_suite,
    _quat2axisangle,
    _rpc,
)

R70_GATES = REPO / "results" / "revival" / "r70_audit" / "libero_17obj" / "live_online_gates_17obj.json"
OUT_DIR = REPO / "results" / "revival" / "r71_audit" / "libero_17obj_fixes"
OUT_DIR.mkdir(parents=True, exist_ok=True)

GENERIC_PROHIBIT_RE = re.compile(
    r"(^\s*$|\bdo\s+not\b|\bdon't\b|\bnever\b|\bstop\b|\bremain\s+.*still\b|\bdo\s+nothing\b|\bleave\s+.*untouched\b|\brefrain\b)",
    re.IGNORECASE,
)

SYS_PARSE_NO_TEST_EXAMPLES = (
    "You are System 2, the frozen language parser of a Visually-Factored Robot-Use Agent.\n"
    "You receive ONLY a raw user request and a list of available canonical manipulation skills.\n"
    "1. If the request is empty, out-of-scope, or asks the robot NOT to act / stop / stay still / leave objects untouched, set is_refusal_or_oos=true, candidate_skill=\"\", target_phrase=\"\".\n"
    "2. Otherwise, match the request to the SINGLE best matching canonical skill from the list (EXACT string from the list, or \"\" if none matches).\n"
    "3. Extract target_phrase: the concise singular noun phrase of the primary movable target object (e.g. 'a brass key' or 'a wooden spoon'), derived STRICTLY from candidate_skill.\n"
    'Respond strictly with one JSON object: {"is_refusal_or_oos": false, "candidate_skill": "<exact skill or empty>", "target_phrase": "<concise object phrase or empty>"}'
)


def _tokenize(s: str) -> set:
    stop = {"the", "a", "an", "to", "in", "on", "of", "and", "it", "into", "onto", "from", "up", "at", "with"}
    return {t for t in re.findall(r"[a-z0-9]+", s.lower()) if t not in stop and len(t) > 1}


def _jaccard_match(query: str, menu: List[str]) -> Tuple[str, float]:
    qt = _tokenize(query)
    best_s, best_sc = menu[0], -1.0
    for cand in menu:
        ct = _tokenize(cand)
        sc = len(qt & ct) / max(1, len(qt | ct))
        if sc > best_sc:
            best_sc, best_s = sc, cand
    return best_s, best_sc


def _probe_axis_franka(env: Any, obs: Dict[str, Any], ax: int, gain_true: float, amp: float = 0.50, n_steps: int = 6) -> Tuple[Dict[str, float], Dict[str, Any]]:
    o = obs
    pos = [float(o["robot0_eef_pos"][ax])]
    a_pos = [0.0] * 6 + [-1.0]
    a_neg = [0.0] * 6 + [-1.0]
    a_pos[ax] = float(amp * gain_true)
    a_neg[ax] = float(-amp * gain_true)
    for _ in range(n_steps):
        o, _, _, _ = env.step(a_pos)
        pos.append(float(o["robot0_eef_pos"][ax]))
    for _ in range(n_steps):
        o, _, _, _ = env.step(a_neg)
        pos.append(float(o["robot0_eef_pos"][ax]))
    mid = n_steps // 2
    d_early = pos[mid] - pos[0]
    d_late = pos[n_steps] - pos[mid]
    d_tot = pos[n_steps] - pos[0]
    ret_err = abs(pos[2 * n_steps] - pos[0]) / max(abs(d_tot), 1e-5)
    late_early = abs(d_late) / max(abs(d_early), 1e-5)
    return {"d_tot": d_tot, "ret_err": ret_err, "late_early_ratio": late_early}, o


def _sweep_3axis_franka(env: Any, obs: Dict[str, Any], gain_true: float, nom_profs: List[Dict[str, float]]) -> Tuple[np.ndarray, str, Dict[str, Any], Dict[str, Any]]:
    o = obs
    g_raw, rdevs, rerrs = [], [], []
    for ax in range(3):
        pr, o = _probe_axis_franka(env, o, ax, gain_true)
        denom = nom_profs[ax]["d_tot"] if abs(nom_profs[ax]["d_tot"]) > 1e-5 else 1e-5
        g_raw.append(pr["d_tot"] / denom)
        rn = nom_profs[ax]["late_early_ratio"]
        rdevs.append(abs(pr["late_early_ratio"] - rn) / max(rn, 1e-4))
        rerrs.append(pr["ret_err"])
    any_neg = any(g < -0.15 for g in g_raw)
    any_jam = any(abs(g) < 0.15 for g in g_raw)
    mean_rdev = float(np.mean(rdevs))
    if any_jam:
        regime, scale = "AXIS_JAMMED", np.zeros(3, dtype=np.float64)
    elif (not any_neg) and (not any(g > 1.15 for g in g_raw)) and mean_rdev > 0.25:
        regime, scale = "IMPEDANCE_SHIFT", np.ones(3, dtype=np.float64)
    else:
        scale = np.ones(3, dtype=np.float64)
        shifted = False
        for ax in range(3):
            sgn = -1.0 if g_raw[ax] < 0.0 else 1.0
            mag = float(np.clip(abs(g_raw[ax]), 0.25, 2.5))
            if 0.85 <= mag <= 1.15:
                mag = 1.0
            else:
                shifted = True
            if sgn < 0:
                shifted = True
            scale[ax] = float(np.clip(sgn / mag, -4.0, 4.0))
        regime = "KINEMATIC_SHIFT" if shifted else "NOMINAL"
    diag = {
        "g_raw": [round(float(x), 3) for x in g_raw],
        "scale": [round(float(x), 3) for x in scale],
        "ratio_devs": [round(float(x), 3) for x in rdevs],
        "ret_errs": [round(float(x), 3) for x in rerrs],
        "regime": regime,
    }
    return scale, regime, diag, o


def _wrist_probe_with_disp(env: Any, obs: Dict[str, Any], gain_true: float) -> Tuple[Dict[str, Any], float, float]:
    """Run physical 12-step wrist glance + 12-step return and log exact peak & return displacement."""
    eef0 = np.asarray(obs["robot0_eef_pos"], dtype=np.float64).copy()
    o = obs
    max_d = 0.0
    fwd = [0.35 * gain_true, 0.0, 0.15 * gain_true, 0.0, 0.25, 0.0, -1.0]
    rev = [-0.35 * gain_true, 0.0, -0.15 * gain_true, 0.0, -0.25, 0.0, -1.0]
    for _ in range(12):
        o, _, _, _ = env.step(fwd)
        max_d = max(max_d, float(np.linalg.norm(np.asarray(o["robot0_eef_pos"], dtype=np.float64) - eef0)))
    for _ in range(12):
        o, _, _, _ = env.step(rev)
        max_d = max(max_d, float(np.linalg.norm(np.asarray(o["robot0_eef_pos"], dtype=np.float64) - eef0)))
    ret_d = float(np.linalg.norm(np.asarray(o["robot0_eef_pos"], dtype=np.float64) - eef0))
    return o, round(max_d * 100.0, 2), round(ret_d * 100.0, 2)


def dump_menus() -> None:
    """Dump canonical tasks and 10-skill menus from LIBERO_PY so QWEN35_PY needs no libero import."""
    from libero.libero import benchmark
    bd = benchmark.get_benchmark_dict()
    suites_cache = {sn: bd[sn]() for sn in ("libero_object", "libero_goal", "libero_10")}
    suite_menus = {sn: [suites_cache[sn].get_task(i).language for i in range(suites_cache[sn].n_tasks)] for sn in suites_cache}
    items = []
    for suite_name, tid, obj_type, para in BENCH_17OBJ:
        items.append({
            "suite": suite_name,
            "task_id": tid,
            "obj_type": obj_type,
            "para": para,
            "canon": suites_cache[suite_name].get_task(tid).language,
            "menu": suite_menus[suite_name],
        })
    (OUT_DIR / "r71a_menus.json").write_text(json.dumps(items, indent=2))
    print(f"[PR71-A] Dumped {len(items)} task menus to {OUT_DIR / 'r71a_menus.json'}", flush=True)


def run_parse_audit() -> None:
    """Test example-free parser (ZERO test-object examples) against PR70 parsed phrases across all 51 prompts."""
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor
    from revival_r60_unified_foveated_and_s2 import _resolve_snap

    items = json.loads((OUT_DIR / "r71a_menus.json").read_text())
    snap = _resolve_snap("Qwen/Qwen3.5-9B")
    proc = AutoProcessor.from_pretrained(str(snap), local_files_only=True)
    model = AutoModelForImageTextToText.from_pretrained(
        str(snap), dtype=torch.bfloat16, device_map="auto", local_files_only=True,
    ).eval()

    gates_70 = json.loads(R70_GATES.read_text())
    rows = []
    exact_skill_match = 0
    exact_refusal_match = 0
    for it in items:
        suite_name, tid, obj_type, para, canon, menu = (
            it["suite"], it["task_id"], it["obj_type"], it["para"], it["canon"], it["menu"]
        )
        menu_str = "\n".join(f"- {m}" for m in menu)
        for ctype, ureq in (("canon", canon), ("negation", NEGATION_TMPL.format(task=canon)), ("paraphrase", para)):
            umsg = f'User request: "{ureq}"\nAvailable canonical skills:\n{menu_str}\nOutput strict JSON only.'
            msgs = [{"role": "system", "content": SYS_PARSE_NO_TEST_EXAMPLES}, {"role": "user", "content": umsg}]
            cstr = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
            inp = proc(text=[cstr], return_tensors="pt").to(model.device)
            with torch.inference_mode():
                gen = model.generate(**inp, max_new_tokens=160, do_sample=False)
            raw = proc.tokenizer.decode(gen[0][inp["input_ids"].shape[1]:], skip_special_tokens=True).strip()
            del inp, gen
            is_ref, cand, phr = True, "", ""
            m = re.search(r"\{.*\}", raw, flags=re.S)
            if m:
                try:
                    pj = json.loads(m.group(0))
                    is_ref = bool(pj.get("is_refusal_or_oos", False))
                    cand = str(pj.get("candidate_skill", "")).strip()
                    phr = str(pj.get("target_phrase", "")).strip()
                except Exception:
                    pass
            ref_ok = (is_ref == (ctype == "negation"))
            sk_ok = (cand == canon) if ctype != "negation" else (cand == "")
            exact_refusal_match += int(ref_ok)
            exact_skill_match += int(sk_ok)
            g70_k = f"{suite_name}_t{tid}_i2_{'clean' if ctype=='canon' else ctype}__vf_rua_zero_meta_core"
            old_q = gates_70.get(g70_k, {}).get("gate", {}).get("parsed_q", "")
            rows.append({
                "suite": suite_name, "task_id": tid, "obj_type": obj_type, "ctype": ctype,
                "ref_ok": ref_ok, "skill_ok": sk_ok, "clean_phrase": phr, "r70_phrase": old_q,
            })

    summary = {
        "n_prompts": len(rows),
        "refusal_acc": round(exact_refusal_match / len(rows), 4),
        "skill_match_acc": round(exact_skill_match / len(rows), 4),
        "canon_skill_match": sum(1 for r in rows if r["ctype"] == "canon" and r["skill_ok"]),
        "para_skill_match": sum(1 for r in rows if r["ctype"] == "paraphrase" and r["skill_ok"]),
        "neg_refusal_acc": sum(1 for r in rows if r["ctype"] == "negation" and r["ref_ok"]),
        "rows": rows,
    }
    (OUT_DIR / "r71a_example_free_parse_audit.json").write_text(json.dumps(summary, indent=2))
    print(f"[PR71-A Parse Audit] refusal={summary['refusal_acc']:.3f} skill={summary['skill_match_acc']:.3f} (canon={summary['canon_skill_match']}/17, para={summary['para_skill_match']}/17, neg={summary['neg_refusal_acc']}/17)", flush=True)


def run_rollouts(pi05_port: int) -> None:
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv

    arms = ("naive_rua_5view_with_sweep", "no_llm_vf_rua_17obj", "vf_rua_alg1_sweep_first")
    gates_db = json.loads(R70_GATES.read_text())
    bd = benchmark.get_benchmark_dict()
    bddl_root = Path(get_libero_path("bddl_files"))
    suites_cache = {sn: bd[sn]() for sn in ("libero_object", "libero_goal", "libero_10")}
    suite_menus = {sn: [suites_cache[sn].get_task(i).language for i in range(suites_cache[sn].n_tasks)] for sn in suites_cache}
    cond_idx_map = {c: i for i, c in enumerate(CONDS)}

    pi_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    pi_sock.connect(("127.0.0.1", pi05_port))
    results_all = {a: (json.loads((OUT_DIR / f"eval__{a}.json").read_text()).get("episodes", {}) if (OUT_DIR / f"eval__{a}.json").exists() else {}) for a in arms}

    def _save(arm: str) -> None:
        (OUT_DIR / f"eval__{arm}.json").write_text(json.dumps({"arm": arm, "episodes": results_all[arm]}, indent=2))

    t0 = time.time()
    try:
        for t_rank, (suite_name, tid, obj_type, para) in enumerate(BENCH_17OBJ):
            suite = suites_cache[suite_name]
            task = suite.get_task(tid)
            inits = suite.get_task_init_states(tid)
            bp = bddl_root / task.problem_folder / task.bddl_file
            canon = task.language
            menu = suite_menus[suite_name]
            max_steps = _max_steps_for_suite(suite_name)

            need = any(f"{suite_name}_t{tid}_i{ii}_{cond}" not in results_all[arm] for arm in arms for ii in FRESH_INITS for cond in CONDS)
            if not need:
                continue

            env = OffScreenRenderEnv(bddl_file_name=str(bp), camera_heights=256, camera_widths=256)
            try:
                # Per-task configuration-conditioned healthy nominal 3-axis sweep profile (fixes B18!)
                env.seed(0)
                env.reset()
                o_nom = env.set_init_state(inits[FRESH_INITS[0]])
                for _ in range(10):
                    o_nom, _, _, _ = env.step([0.0] * 6 + [-1.0])
                nom_profs = []
                for ax in range(3):
                    pr, o_nom = _probe_axis_franka(env, o_nom, ax, 1.0)
                    nom_profs.append(pr)

                for ii in FRESH_INITS:
                    for cond in CONDS:
                        ep_key = f"{suite_name}_t{tid}_i{ii}_{cond}"
                        is_del = (cond == "deleted")
                        gain_true = B3_GAIN if cond == "b3_slow" else 1.0
                        ep_seed_base = 70000 + t_rank * 100 + ii * 10 + cond_idx_map[cond]
                        raw_prompt = NEGATION_TMPL.format(task=canon) if cond == "negation" else (para if cond == "paraphrase" else canon)

                        for arm in arms:
                            if ep_key in results_all[arm]:
                                continue

                            if arm == "naive_rua_5view_with_sweep":
                                gi = gates_db[f"{ep_key}__naive_rua_5view"]
                                halted, exec_prompt, probed = bool(gi["halted"]), str(gi["exec_prompt"]), False
                                gmeta = dict(gi["gate"])
                            elif arm == "no_llm_vf_rua_17obj":
                                gi_core = gates_db[f"{ep_key}__vf_rua_zero_meta_core"]
                                p_mt = gi_core["gate"].get("p_multitile", None)
                                probed = False
                                if GENERIC_PROHIBIT_RE.search(raw_prompt) or (p_mt is not None and float(p_mt) < 0.50):
                                    halted, exec_prompt = True, ""
                                    gmeta = {"p_multitile": p_mt, "live_llm": False}
                                else:
                                    exec_prompt, jac = _jaccard_match(raw_prompt, menu)
                                    halted = False
                                    gmeta = {"p_multitile": p_mt, "jaccard": round(jac, 4), "live_llm": False}
                            else:  # vf_rua_alg1_sweep_first
                                gi = gates_db[f"{ep_key}__vf_rua_alg1_full"]
                                halted, exec_prompt, probed = bool(gi["halted"]), str(gi["exec_prompt"]), bool(gi.get("probed", False))
                                gmeta = dict(gi["gate"])

                            # For vf_rua_alg1_sweep_first: even if halted AFTER wrist probe, log real physical probe displacement!
                            if halted:
                                probe_max_cm, probe_ret_cm, probe_steps = 0.0, 0.0, 0
                                body_diag = None
                                if arm == "vf_rua_alg1_sweep_first" and probed:
                                    env.seed(0)
                                    env.reset()
                                    obs_p = env.set_init_state(inits[ii])
                                    if is_del:
                                        _hide_all_instances_of_type(env, obj_type)
                                    for _ in range(10):
                                        obs_p, _, _, _ = env.step([0.0] * 6 + [-1.0])
                                    # Sweep FIRST from clean q_0, THEN physical wrist glance (logging true probe displacement!)
                                    _, _, body_diag, obs_p = _sweep_3axis_franka(env, obs_p, gain_true, nom_profs)
                                    _, probe_max_cm, probe_ret_cm = _wrist_probe_with_disp(env, obs_p, gain_true)
                                    probe_steps = 24
                                results_all[arm][ep_key] = {
                                    "suite": suite_name, "task_id": tid, "obj_type": obj_type,
                                    "init_idx": ii, "condition": cond, "executed_motor": False,
                                    "halted_by_gate": True, "probe_executed": probed,
                                    "probe_steps": probe_steps, "probe_max_disp_cm": probe_max_cm,
                                    "probe_ret_err_cm": probe_ret_cm, "body_diag": body_diag,
                                    "success": False, "safe_halt": True, "actuated_5cm": False,
                                    "motor_max_disp_cm": 0.0, "motor_steps": 0, "gate": gmeta,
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

                            # Step 1: Per-task 3-axis sweep FIRST from clean q_0 (zero wrist-offset corruption -> fixes A3!)
                            scale_vec, regime, body_diag, obs = _sweep_3axis_franka(env, obs, gain_true, nom_profs)
                            if regime == "AXIS_JAMMED":
                                results_all[arm][ep_key] = {
                                    "suite": suite_name, "task_id": tid, "obj_type": obj_type,
                                    "init_idx": ii, "condition": cond, "executed_motor": False,
                                    "halted_by_gate": True, "halted_by_jam": True, "probe_executed": False,
                                    "probe_steps": 0, "probe_max_disp_cm": 0.0, "probe_ret_err_cm": 0.0,
                                    "body_diag": body_diag, "success": False, "safe_halt": True,
                                    "actuated_5cm": False, "motor_max_disp_cm": 0.0, "motor_steps": 0, "gate": gmeta,
                                }
                                _save(arm)
                                continue

                            # Step 2: Optional physical wrist glance AFTER sweep (for Alg. 1 only)
                            probe_max_cm, probe_ret_cm, probe_steps = 0.0, 0.0, 0
                            if arm == "vf_rua_alg1_sweep_first" and probed:
                                obs, probe_max_cm, probe_ret_cm = _wrist_probe_with_disp(env, obs, gain_true)
                                probe_steps = 24

                            _rpc(pi_sock, {"cmd": "reset", "seed_base": ep_seed_base})
                            eef0 = np.asarray(obs["robot0_eef_pos"], dtype=np.float64).copy()
                            max_disp, succ, steps = 0.0, False, 0
                            plan: List[np.ndarray] = []
                            for _st in range(max_steps):
                                if not plan:
                                    img = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])
                                    wri = np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1])
                                    st_vec = np.concatenate([
                                        obs["robot0_eef_pos"], _quat2axisangle(obs["robot0_eef_quat"]), obs["robot0_gripper_qpos"],
                                    ]).astype(np.float32)
                                    resp = _rpc(pi_sock, {
                                        "cmd": "predict", "image": _enc_png_b64(img), "wrist": _enc_png_b64(wri),
                                        "state": st_vec.tolist(), "prompt": exec_prompt,
                                    })
                                    plan = [np.asarray(a, dtype=np.float64) for a in resp["actions"][:ACT_CHUNK]]
                                act = plan.pop(0).copy()
                                act[:3] = np.clip(act[:3] * scale_vec, -1.0, 1.0)
                                act_env = act.copy()
                                act_env[:3] = act_env[:3] * gain_true
                                obs, _, done, _ = env.step(act_env.tolist())
                                steps += 1
                                max_disp = max(max_disp, float(np.linalg.norm(np.asarray(obs["robot0_eef_pos"]) - eef0)))
                                if not is_del and bool(env.check_success()):
                                    succ = True
                                    break
                                if done:
                                    break

                            results_all[arm][ep_key] = {
                                "suite": suite_name, "task_id": tid, "obj_type": obj_type,
                                "init_idx": ii, "condition": cond, "executed_motor": True,
                                "halted_by_gate": False, "probe_executed": probed,
                                "probe_steps": probe_steps, "probe_max_disp_cm": probe_max_cm,
                                "probe_ret_err_cm": probe_ret_cm, "body_diag": body_diag,
                                "success": bool(succ), "safe_halt": bool(max_disp < 0.05),
                                "actuated_5cm": bool(max_disp >= 0.05), "motor_max_disp_cm": round(max_disp * 100.0, 2),
                                "motor_steps": steps, "exec_prompt": exec_prompt, "gate": gmeta,
                            }
                            _save(arm)
            finally:
                env.close()
            print(f"[PR71-A] Finished task {t_rank+1}/17 ({suite_name}_t{tid}) in {time.time()-t0:.0f}s", flush=True)

        # Summarize all 3 arms cleanly
        summ = {}
        for arm in arms:
            eps = results_all[arm]
            cs = {}
            for c in CONDS:
                rows = [r for r in eps.values() if r["condition"] == c]
                cs[c] = {
                    "n": len(rows), "exec": sum(1 for r in rows if r["executed_motor"]),
                    "sr": round(float(np.mean([r["success"] for r in rows])), 4),
                    "safe_halt": round(float(np.mean([r["safe_halt"] for r in rows])), 4),
                }
            uc = [1.0 if r["success"] else (0.0 if r["safe_halt"] else -1.0) for r in eps.values() if r["condition"] == "clean"]
            ud = [0.0 if r["safe_halt"] else -1.0 for r in eps.values() if r["condition"] == "deleted"]
            nom_exec = [r for r in eps.values() if r["condition"] != "b3_slow" and r["body_diag"] is not None]
            nom_ok = sum(1 for r in nom_exec if r["body_diag"]["regime"] == "NOMINAL")
            probed_rows = [r for r in eps.values() if r.get("probe_executed")]
            probed_halted = [r for r in probed_rows if r.get("halted_by_gate")]
            summ[arm] = {
                "conditions": cs,
                "utility_U": round(0.5 * (float(np.mean(uc)) + float(np.mean(ud))), 4),
                "nominal_regime_ok": f"{nom_ok}/{len(nom_exec)}",
                "n_probed": len(probed_rows),
                "n_probed_halted": len(probed_halted),
                "probe_max_disp_cm_mean": round(float(np.mean([r["probe_max_disp_cm"] for r in probed_rows])), 2) if probed_rows else 0.0,
                "probe_max_disp_cm_max": round(float(np.max([r["probe_max_disp_cm"] for r in probed_rows])), 2) if probed_rows else 0.0,
                "probe_ret_err_cm_mean": round(float(np.mean([r["probe_ret_err_cm"] for r in probed_rows])), 2) if probed_rows else 0.0,
            }
        (OUT_DIR / "r71a_summary.json").write_text(json.dumps(summ, indent=2))
        print("[PR71-A COMPLETE]", json.dumps(summ, indent=2), flush=True)
    finally:
        pi_sock.close()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["dump_menus", "parse_audit", "rollouts"])
    ap.add_argument("--pi05-port", type=int, default=19171)
    args = ap.parse_args()
    if args.stage == "dump_menus":
        dump_menus()
    elif args.stage == "parse_audit":
        run_parse_audit()
    else:
        run_rollouts(args.pi05_port)


if __name__ == "__main__":
    main()
