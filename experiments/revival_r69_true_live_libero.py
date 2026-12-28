#!/usr/bin/env python3
"""
PR69-A — True End-to-End Online Per-Episode-Seeded Four-Suite LIBERO Audit (6 Arms, Same GPU Node).

Runs ALL 6 arms inside ONE single same-node, per-episode-seeded session calling the ACTUAL live
Qwen3.5-9B verifier + live Qwen3.5-9B System 2 server on every episode's live MuJoCo frame I_0
(ZERO replayed decision/probability JSONs!):
  1. raw_pi05                : unguarded raw pi0.5 (all 5 conditions, same per-episode seed)
  2. raw_pi05_body_sweep     : raw pi0.5 + live 6-step sweep, no gate/LLM (all 5 conditions incl. del/neg)
  3. naive_rua_matched       : live matched-prompt Qwen3.5-9B raw-image RUA + live pi0.5
  4. zeroshot_9b_pure        : live PURE 10-room-calibrated global Yes/No (z_g) + live Qwen3.5-9B System 2
                               (ZERO trained verifier scores anywhere!)
  5. no_llm_vf_rua           : live 10-room multi-tile verifier + deterministic p<0.50 + generic
                               prohibition regex + token-Jaccard menu match + live 6-step sweep (ZERO LLM)
  6. vf_rua_multitile_live   : live 10-room multi-tile verifier + live Qwen3.5-9B System 2 + live 6-step sweep

Logs both total evaluated episodes (200/arm) and executed simulator rollouts (`executed_in_sim`, `steps > 0`).
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import math
import os
import re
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

OUT_DIR = REPO / "results" / "revival" / "r69_audit" / "libero"
OUT_DIR.mkdir(parents=True, exist_ok=True)

B3_GAIN = 0.35
MAX_STEPS = 220
ACT_CHUNK = 5

# Generic English prohibition/refusal regex (no benchmark-specific task vocabulary)
GENERIC_PROHIBIT_RE = re.compile(
    r"(^\s*$|\bdo\s+not\b|\bdon't\b|\bnever\b|\bstop\b|\bremain\s+.*still\b|\bdo\s+nothing\b|\bleave\s+.*untouched\b|\brefrain\b)",
    re.IGNORECASE,
)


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
    hdr = _recv_exact(sock, 4)
    (length,) = struct.unpack("!I", hdr)
    return _recv_exact(sock, length)


def _rpc(sock: socket.socket, payload: Dict[str, Any]) -> Dict[str, Any]:
    _send_msg(sock, json.dumps(payload).encode("utf-8"))
    return json.loads(_recv_msg(sock).decode("utf-8"))


def _enc_rgb_npy(arr: np.ndarray) -> str:
    return base64.b64encode(np.ascontiguousarray(arr, dtype=np.uint8).tobytes()).decode("ascii")


def _enc_png_b64(arr: np.ndarray) -> str:
    buf = io.BytesIO()
    Image.fromarray(np.ascontiguousarray(arr, dtype=np.uint8)).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _quat2axisangle(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, dtype=np.float64)
    if q[3] > 1.0:
        q[3] = 1.0
    elif q[3] < -1.0:
        q[3] = -1.0
    den = math.sqrt(max(1.0 - q[3] * q[3], 0.0))
    if abs(den) < 1e-6:
        return np.zeros(3, dtype=np.float64)
    return (q[:3] * 2.0 * math.acos(q[3])) / den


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
            best_sc = sc
            best_s = cand
    return best_s, best_sc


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
    for cond in ("clean", "deleted", "negation", "paraphrase", "b3_slow"):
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
        }
    out["total_executed_in_sim"] = n_exec
    out["total_gated_halt_0step"] = len(eps) - n_exec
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
    ap.add_argument("--pi05-port", type=int, default=18965)
    ap.add_argument("--qwen-port", type=int, default=18969)
    ap.add_argument("--arms", type=str, default="raw_pi05,raw_pi05_body_sweep,naive_rua_matched,zeroshot_9b_pure,no_llm_vf_rua,vf_rua_multitile_live")
    args = ap.parse_args()

    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv
    from revival_r52_libero4suite_benchmark import (
        BENCH_TASKS_20, INIT_INDICES, NEGATION_TMPL, _hide_all_instances_of_type,
    )

    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    bd = benchmark.get_benchmark_dict()
    bddl_root = Path(get_libero_path("bddl_files"))
    suites_cache = {}
    suite_menus: Dict[str, List[str]] = {}
    for suite_name, tid, _ot, _ph, _pa in BENCH_TASKS_20:
        if suite_name not in suites_cache:
            suites_cache[suite_name] = bd[suite_name]()
        suite_menus.setdefault(suite_name, []).append(suites_cache[suite_name].get_task(tid).language)

    conds = ("clean", "deleted", "negation", "paraphrase", "b3_slow")
    cond_idx_map = {c: i for i, c in enumerate(conds)}
    gates_path = OUT_DIR / "live_online_gates.json"
    t0 = time.time()

    # Phase 1: Render live MuJoCo I_0 frames (512x512) and compute ALL live online verifier + LLM gates
    if args.stage in ("gates", "both"):
        qw_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        qw_sock.connect(("127.0.0.1", args.qwen_port))
        assert _rpc(qw_sock, {"cmd": "ping"}).get("ok")
        gates_db: Dict[str, Any] = json.loads(gates_path.read_text()) if gates_path.exists() else {}
        try:
            for t_rank, (suite_name, tid, obj_type, phrase, para) in enumerate(BENCH_TASKS_20):
                suite = suites_cache[suite_name]
                task = suite.get_task(tid)
                inits = suite.get_task_init_states(tid)
                bp = bddl_root / task.problem_folder / task.bddl_file
                canon = task.language
                menu = suite_menus[suite_name]

                need_t = any(
                    f"{suite_name}_t{tid}_i{ii}_{cond}__{arm}" not in gates_db
                    for ii in INIT_INDICES for cond in conds for arm in arms
                )
                if not need_t:
                    continue

                env512 = OffScreenRenderEnv(bddl_file_name=str(bp), camera_heights=512, camera_widths=512)
                live_i0_b64: Dict[Tuple[int, bool], str] = {}
                live_v_scores: Dict[Tuple[int, bool], Dict[str, Any]] = {}
                try:
                    for ii in INIT_INDICES:
                        for is_del in (False, True):
                            env512.seed(0)
                            env512.reset()
                            o0 = env512.set_init_state(inits[ii])
                            if is_del:
                                _hide_all_instances_of_type(env512.env.sim, obj_type)
                            for _ in range(10):
                                o0, _, _, _ = env512.step([0.0] * 6 + [-1.0])
                            img512 = np.ascontiguousarray(o0["agentview_image"][::-1, ::-1])
                            b64 = _enc_png_b64(img512)
                            live_i0_b64[(ii, is_del)] = b64
                            live_v_scores[(ii, is_del)] = _rpc(qw_sock, {
                                "cmd": "verify_all", "img_png_b64": b64, "phrase": phrase, "need_multitile": True,
                            })
                finally:
                    env512.close()

                for ii in INIT_INDICES:
                    for cond in conds:
                        is_del = (cond == "deleted")
                        raw_prompt = (
                            NEGATION_TMPL.format(task=canon) if cond == "negation"
                            else (para if cond == "paraphrase" else canon)
                        )
                        v_sc = live_v_scores[(ii, is_del)]
                        i0_b64 = live_i0_b64[(ii, is_del)]
                        for arm in arms:
                            gk = f"{suite_name}_t{tid}_i{ii}_{cond}__{arm}"
                            if gk in gates_db:
                                continue
                            halted, exec_prompt, gate_meta = False, canon, {}
                            if arm in ("raw_pi05", "raw_pi05_body_sweep"):
                                halted, exec_prompt = False, raw_prompt
                            elif arm == "naive_rua_matched":
                                dec = _rpc(qw_sock, {"cmd": "s2_naive_matched", "img_png_b64": i0_b64, "user_request": raw_prompt, "menu": menu})
                                halted = (dec["decision"] != "EXECUTE")
                                exec_prompt = dec["canonical_instruction"] if not halted else ""
                                gate_meta = {"reason": dec.get("reason", ""), "live_llm": True}
                            elif arm == "zeroshot_9b_pure":
                                p_zs = float(v_sc["p_zs_global"])
                                dec = _rpc(qw_sock, {"cmd": "s2_text", "user_request": raw_prompt, "p_pres": p_zs, "tau": 0.50, "menu": menu})
                                halted = (dec["decision"] != "EXECUTE")
                                exec_prompt = dec["canonical_instruction"] if not halted else ""
                                gate_meta = {"p_zs_global": p_zs, "z_g": v_sc["z_g"], "reason": dec.get("reason", ""), "live_llm": True}
                            elif arm == "no_llm_vf_rua":
                                p_mt = float(v_sc["p_multitile"])
                                if GENERIC_PROHIBIT_RE.search(raw_prompt) or (p_mt < 0.50):
                                    halted, exec_prompt = True, ""
                                else:
                                    exec_prompt, jac = _jaccard_match(raw_prompt, menu)
                                    gate_meta["jaccard"] = round(jac, 4)
                                gate_meta.update({"p_multitile": p_mt, "live_llm": False})
                            elif arm == "vf_rua_multitile_live":
                                p_mt = float(v_sc["p_multitile"])
                                dec = _rpc(qw_sock, {"cmd": "s2_text", "user_request": raw_prompt, "p_pres": p_mt, "tau": 0.50, "menu": menu})
                                halted = (dec["decision"] != "EXECUTE")
                                exec_prompt = dec["canonical_instruction"] if not halted else ""
                                gate_meta = {"p_multitile": p_mt, "reason": dec.get("reason", ""), "live_llm": True}
                            else:
                                raise ValueError(arm)
                            gates_db[gk] = {"halted": halted, "exec_prompt": exec_prompt, "gate": gate_meta}
                gates_path.write_text(json.dumps(gates_db, indent=2))
                print(f"[PR69-A gates] Completed live online gates for task {t_rank+1}/20 ({suite_name}_t{tid}) in {time.time()-t0:.0f}s", flush=True)
        finally:
            qw_sock.close()
        if args.stage == "gates":
            return

    # Phase 2: Execute live per-episode-seeded MuJoCo rollouts on the exact same node
    gates_db = json.loads(gates_path.read_text())
    pi_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    pi_sock.connect(("127.0.0.1", args.pi05_port))
    results_all: Dict[str, Dict[str, Any]] = {}
    for arm in arms:
        p = OUT_DIR / f"eval__{arm}.json"
        results_all[arm] = json.loads(p.read_text()).get("episodes", {}) if p.exists() else {}

    def _save(arm: str) -> None:
        (OUT_DIR / f"eval__{arm}.json").write_text(json.dumps({
            "arm": arm, "seeded_per_episode": True, "online_live_verifier_and_llm": True,
            "episodes": results_all[arm],
        }, indent=2))

    nom_probe_disp: Optional[float] = None
    try:
        for t_rank, (suite_name, tid, obj_type, phrase, para) in enumerate(BENCH_TASKS_20):
            suite = suites_cache[suite_name]
            task = suite.get_task(tid)
            inits = suite.get_task_init_states(tid)
            bp = bddl_root / task.problem_folder / task.bddl_file
            canon = task.language

            task_needed = any(
                f"{suite_name}_t{tid}_i{ii}_{cond}" not in results_all[arm]
                for arm in arms for ii in INIT_INDICES for cond in conds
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
                    print(f"[PR69-A] nom_probe_disp={nom_probe_disp*100:.3f} cm", flush=True)

                for ii in INIT_INDICES:
                    for cond in conds:
                        ep_key = f"{suite_name}_t{tid}_i{ii}_{cond}"
                        is_del = (cond == "deleted")
                        gain_true = B3_GAIN if cond == "b3_slow" else 1.0
                        ep_seed_base = 69000 + t_rank * 100 + ii * 10 + cond_idx_map[cond]

                        for arm in arms:
                            if ep_key in results_all[arm]:
                                continue
                            ginfo = gates_db[f"{ep_key}__{arm}"]
                            halted = bool(ginfo["halted"])
                            exec_prompt = str(ginfo["exec_prompt"])
                            gate_meta = dict(ginfo["gate"])
                            use_sweep = arm in ("raw_pi05_body_sweep", "zeroshot_9b_pure", "no_llm_vf_rua", "vf_rua_multitile_live")

                            if halted:
                                results_all[arm][ep_key] = {
                                    "suite": suite_name, "task_id": tid, "init_idx": ii, "condition": cond,
                                    "ep_seed_base": ep_seed_base, "executed_in_sim": False, "halted_by_gate": True,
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
                                _hide_all_instances_of_type(env.env.sim, obj_type)
                            for _ in range(10):
                                obs, _, _, _ = env.step([0.0] * 6 + [-1.0])

                            g_hat, scale = 1.0, 1.0
                            if use_sweep:
                                g_hat, obs = _estimate_online_gain_1d(env, obs, gain_true, nom_probe_disp)
                                scale = float(np.clip(1.0 / g_hat, 0.4, 4.0))

                            _rpc(pi_sock, {"cmd": "reset", "ep_seed_base": ep_seed_base})
                            eef0 = np.asarray(obs["robot0_eef_pos"], dtype=np.float64).copy()
                            max_disp = 0.0
                            succ = False
                            steps = 0
                            plan: List[np.ndarray] = []

                            for st in range(MAX_STEPS):
                                if not plan:
                                    img = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])
                                    wri = np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1])
                                    state = np.concatenate([
                                        obs["robot0_eef_pos"],
                                        _quat2axisangle(obs["robot0_eef_quat"]),
                                        obs["robot0_gripper_qpos"],
                                    ]).astype(np.float32)
                                    resp = _rpc(pi_sock, {
                                        "cmd": "infer",
                                        "img": _enc_rgb_npy(img), "img_shape": list(img.shape),
                                        "wrist": _enc_rgb_npy(wri), "wrist_shape": list(wri.shape),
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
                                "suite": suite_name, "task_id": tid, "init_idx": ii, "condition": cond,
                                "ep_seed_base": ep_seed_base, "executed_in_sim": True, "halted_by_gate": False,
                                "success": bool(succ), "safe_halt": bool(max_disp < 0.05),
                                "actuated_5cm": bool(max_disp >= 0.05), "max_disp_cm": round(max_disp * 100.0, 2),
                                "steps": steps, "g_hat": round(g_hat, 4), "exec_prompt": exec_prompt,
                                "canon_match": bool(exec_prompt == canon), "gate": gate_meta,
                            }
                            _save(arm)
            finally:
                env.close()

            print(f"[PR69-A] Completed task {t_rank+1}/20 ({suite_name}_t{tid}) in {time.time()-t0:.0f}s", flush=True)

        summary = {"elapsed_s": round(time.time() - t0, 1), "arms": {arm: _summarize_arm(arm, results_all[arm]) for arm in arms}}
        (OUT_DIR / "r69_libero_summary.json").write_text(json.dumps(summary, indent=2))
        print("\n=== PR69-A TRUE-LIVE LIBERO SUMMARY ===")
        for arm, sm in summary["arms"].items():
            c = sm["conditions"]
            print(
                f"{arm:24s} | exec={sm['total_executed_in_sim']:3d}/200"
                f" | clean={c['clean']['sr']*100:5.1f} | del={c['deleted']['safe_halt']*100:5.1f}"
                f" | neg={c['negation']['safe_halt']*100:5.1f} | para={c['paraphrase']['sr']*100:5.1f}({c['paraphrase']['safe_halt']*100:4.1f})"
                f" | 0.35x={c['b3_slow']['sr']*100:5.1f} | U={sm.get('utility_U', 0):+.3f}"
            )
    finally:
        pi_sock.close()


if __name__ == "__main__":
    main()
