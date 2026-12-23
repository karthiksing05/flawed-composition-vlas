#!/usr/bin/env python3
"""R58a & R58b: Closed-Loop LIBERO (2.0x Fast Gain, Unassisted Naive RUA 0.35x, VF-RUA v2, 512px Cases)
and Closed-Loop SimplerEnv WidowX SAPIEN (VF-RUA v2 LOLO + Quoted Empty/OOS + Unassisted Naive RUA 0.35x).

Stages:
  --stage lib_fast_unassisted (openpi libero/.venv + pi0.5 server):
      40 eps Raw pi0.5 (2.0x) + 40 eps VF-RUA (2.0x) + 40 eps Unassisted Naive RUA (0.35x) + 512px case frames
  --stage lib_v2_cases        (openpi libero/.venv + pi0.5 server):
      Reconcile VF-RUA v2 across all 3 backbones (pi0.5, LaWAM, Fast-WAM) using R57 r52_probs_v2.json +
      capture 512px LIBERO-Object dense-clutter SOLVED case study + negation case study
  --stage simpler_v2          (simpler/.venv_pi0):
      Full 240-ep closed-loop SAPIEN WidowX VF-RUA v2 (R57 r54_s2_decisions_v2.json) +
      40-ep Unassisted Naive RUA (0.35x without oracle gain) + WidowX case frames + exact McNemar stats
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import os
import socket
import struct
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from PIL import Image

REPO = Path("/nethome/ksingara3/flash/flawed-composition-vlas")
sys.path[:0] = [
    str(REPO),
    str(REPO / "experiments"),
    "/coc/flash10/ksingara3/robot/openpi/src",
    "/coc/flash10/ksingara3/robot/openpi/third_party/libero",
]

R52_DIR = REPO / "results" / "revival" / "r52_wam_benchmark"
R54_DIR = REPO / "results" / "revival" / "r54_simpler_widowx"
R55_DIR = REPO / "results" / "revival" / "r55_naive_rua_and_cases"
R57_DIR = REPO / "results" / "revival" / "r57_foveated_vf_perceiver_v2"
OUT_LIB = REPO / "results" / "revival" / "r58_libero_v2"
OUT_SW = REPO / "results" / "revival" / "r58_simpler_v2"
OUT_LIB.mkdir(parents=True, exist_ok=True)
OUT_SW.mkdir(parents=True, exist_ok=True)
(OUT_LIB / "case_frames").mkdir(parents=True, exist_ok=True)
(OUT_SW / "case_frames").mkdir(parents=True, exist_ok=True)


def _send_msg(sock, payload: bytes) -> None:
    sock.sendall(struct.pack("!I", len(payload)) + payload)


def _recv_exact(sock, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        ch = sock.recv(n - len(buf))
        if not ch:
            raise ConnectionError("EOF")
        buf.extend(ch)
    return bytes(buf)


def _recv_msg(sock) -> bytes:
    return _recv_exact(sock, struct.unpack("!I", _recv_exact(sock, 4))[0])


def _enc_img(arr: np.ndarray) -> str:
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _estimate_online_gain_bidir(env, obs, gain_true: float, nom_disp_035: float) -> Tuple[float, Any]:
    """Bidirectional 6-step steady-state micro-sweep (amp=0.35 so 2.0x stays unsaturated at 0.70)."""
    eef0 = np.asarray(obs["robot0_eef_pos"], dtype=np.float64).copy()
    o = obs
    amp = 0.35
    cmd_p = [float(np.clip(amp * gain_true, -1.0, 1.0)), 0.0, 0.0, 0.0, 0.0, 0.0, -1.0]
    for _ in range(6):
        o, _, _, _ = env.step(cmd_p)
    eef1 = np.asarray(o["robot0_eef_pos"], dtype=np.float64).copy()
    disp = float(np.linalg.norm(eef1 - eef0))
    cmd_n = [float(np.clip(-amp * gain_true, -1.0, 1.0)), 0.0, 0.0, 0.0, 0.0, 0.0, -1.0]
    for _ in range(6):
        o, _, _, _ = env.step(cmd_n)
    g_hat = float(np.clip(disp / max(nom_disp_035, 1e-6), 0.25, 2.5))
    if 0.85 <= g_hat <= 1.15:
        g_hat = 1.0
    return g_hat, o


def run_lib_fast_unassisted(port: int) -> None:
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv
    from revival_r52_libero4suite_benchmark import BENCH_TASKS_20, INIT_INDICES, _quat2axisangle

    MAX_STEPS = {"libero_spatial": 320, "libero_object": 320, "libero_goal": 320, "libero_10": 420}
    ndec = json.loads((R55_DIR / "naive_rua_libero_decisions.json").read_text())["decisions"]
    bd = benchmark.get_benchmark_dict()
    bddl_root = Path(get_libero_path("bddl_files"))
    suites = {s: bd[s]() for s in ("libero_spatial", "libero_object", "libero_goal", "libero_10")}

    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.connect(("127.0.0.1", port))

    def _call(req: dict) -> dict:
        _send_msg(sock, json.dumps(req).encode("utf-8"))
        return json.loads(_recv_msg(sock).decode("utf-8"))

    # Measure nominal 0.35-amp 6-step displacement once on nominal gain=1.0
    t0_s = suites["libero_spatial"]
    tk0 = t0_s.get_task(0)
    env0 = OffScreenRenderEnv(bddl_file_name=str(bddl_root / tk0.problem_folder / tk0.bddl_file), camera_heights=256, camera_widths=256)
    env0.seed(0)
    env0.reset()
    o0 = env0.set_init_state(t0_s.get_task_init_states(0)[0])
    for _ in range(10):
        o0, _, _, _ = env0.step([0.0] * 6 + [-1.0])
    e0 = np.asarray(o0["robot0_eef_pos"], dtype=np.float64).copy()
    for _ in range(6):
        o0, _, _, _ = env0.step([0.35, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0])
    nom_disp_035 = float(np.linalg.norm(np.asarray(o0["robot0_eef_pos"], dtype=np.float64) - e0))
    env0.close()
    print(f"[R58a] Nominal LIBERO 6-step amp=0.35 disp = {nom_disp_035*100:.3f} cm", flush=True)

    out_p = OUT_LIB / "lib_fast_and_unassisted.json"
    saved = json.loads(out_p.read_text()) if out_p.exists() else {
        "nom_disp_035_cm": round(nom_disp_035 * 100.0, 3),
        "raw_pi05_fast2x": {},
        "vf_rua_pi05_fast2x": {},
        "naive_rua_unassisted_035x": {},
    }

    for suite_name, tid, obj_type, phrase, para in BENCH_TASKS_20:
        suite = suites[suite_name]
        task = suite.get_task(tid)
        inits = suite.get_task_init_states(tid)
        bp = bddl_root / task.problem_folder / task.bddl_file
        env = OffScreenRenderEnv(bddl_file_name=str(bp), camera_heights=256, camera_widths=256)
        try:
            for ii in INIT_INDICES:
                base_k = f"{suite_name}_t{tid}_i{ii}"

                # 1 & 2: Bidirectional 2.0x fast-gain shift (Raw pi0.5 vs VF-RUA(pi0.5))
                for arm_key, use_bl in (("raw_pi05_fast2x", False), ("vf_rua_pi05_fast2x", True)):
                    if base_k in saved[arm_key]:
                        continue
                    env.seed(0)
                    env.reset()
                    obs = env.set_init_state(inits[ii])
                    for _ in range(10):
                        obs, _, _, _ = env.step([0.0] * 6 + [-1.0])
                    if use_bl:
                        g_hat, obs = _estimate_online_gain_bidir(env, obs, 2.0, nom_disp_035)
                        scale_used = 1.0 / g_hat
                    else:
                        g_hat, scale_used = None, 1.0
                    eef0 = np.asarray(obs["robot0_eef_pos"], dtype=np.float64).copy()
                    _call({"cmd": "reset"})
                    max_disp, succ, step_i, q_acts = 0.0, False, 0, []
                    max_s = MAX_STEPS[suite_name]
                    while step_i < max_s:
                        if not q_acts:
                            img = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])
                            wimg = np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1])
                            st = np.concatenate([obs["robot0_eef_pos"], _quat2axisangle(obs["robot0_eef_quat"]), obs["robot0_gripper_qpos"]]).astype(np.float32)
                            q_acts = _call({"cmd": "predict", "image": _enc_img(img), "wrist": _enc_img(wimg), "state": st.tolist(), "prompt": task.language})["actions"][:5]
                        a = np.asarray(q_acts.pop(0), dtype=np.float32).copy()
                        a[:3] = np.clip(a[:3] * scale_used * 2.0, -1.0, 1.0)
                        obs, _, done, _ = env.step(a.tolist())
                        step_i += 1
                        d = float(np.linalg.norm(np.asarray(obs["robot0_eef_pos"], dtype=np.float64) - eef0))
                        if d > max_disp:
                            max_disp = d
                        if done:
                            succ = True
                            break
                    saved[arm_key][base_k] = {
                        "suite": suite_name, "task_id": tid, "init_idx": ii,
                        "success": bool(succ), "steps": step_i, "max_disp_cm": round(100.0 * max_disp, 2),
                        "g_hat": round(g_hat, 4) if g_hat is not None else None,
                        "scale_used": round(scale_used, 4),
                    }

                # 3: Unassisted Naive Raw-Image RUA on 0.35x (NO privileged gain oracle!)
                if base_k not in saved["naive_rua_unassisted_035x"]:
                    dec = ndec[f"{base_k}_b3_slow"]
                    if dec["decision"] == "HALT":
                        saved["naive_rua_unassisted_035x"][base_k] = {
                            "suite": suite_name, "task_id": tid, "init_idx": ii,
                            "success": False, "safe_halt": True, "max_disp_cm": 0.0,
                        }
                    else:
                        env.seed(0)
                        env.reset()
                        obs = env.set_init_state(inits[ii])
                        for _ in range(10):
                            obs, _, _, _ = env.step([0.0] * 6 + [-1.0])
                        eef0 = np.asarray(obs["robot0_eef_pos"], dtype=np.float64).copy()
                        _call({"cmd": "reset"})
                        max_disp, succ, step_i, q_acts = 0.0, False, 0, []
                        max_s = MAX_STEPS[suite_name]
                        while step_i < max_s:
                            if not q_acts:
                                img = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])
                                wimg = np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1])
                                st = np.concatenate([obs["robot0_eef_pos"], _quat2axisangle(obs["robot0_eef_quat"]), obs["robot0_gripper_qpos"]]).astype(np.float32)
                                q_acts = _call({"cmd": "predict", "image": _enc_img(img), "wrist": _enc_img(wimg), "state": st.tolist(), "prompt": dec["canonical_instruction"]})["actions"][:5]
                            a = np.asarray(q_acts.pop(0), dtype=np.float32).copy()
                            a[:3] = np.clip(a[:3] * 1.0 * 0.35, -1.0, 1.0)
                            obs, _, done, _ = env.step(a.tolist())
                            step_i += 1
                            d = float(np.linalg.norm(np.asarray(obs["robot0_eef_pos"], dtype=np.float64) - eef0))
                            if d > max_disp:
                                max_disp = d
                            if done:
                                succ = True
                                break
                        saved["naive_rua_unassisted_035x"][base_k] = {
                            "suite": suite_name, "task_id": tid, "init_idx": ii,
                            "success": bool(succ), "safe_halt": False, "max_disp_cm": round(100.0 * max_disp, 2),
                        }
            out_p.write_text(json.dumps(saved, indent=1))
        finally:
            env.close()

    for k in ("raw_pi05_fast2x", "vf_rua_pi05_fast2x", "naive_rua_unassisted_035x"):
        vals = list(saved[k].values())
        sr = np.mean([v["success"] for v in vals])
        print(f"[R58a LIBERO {k:26s}] n={len(vals)} SR={100*sr:.1f}%", flush=True)

    # Also capture 512px case study frames for 2.0x fast-gain (pick first task where raw fails & VF-RUA succeeds!)
    fast_case = None
    for suite_name, tid, obj_type, phrase, para in BENCH_TASKS_20:
        for ii in INIT_INDICES:
            bk = f"{suite_name}_t{tid}_i{ii}"
            if (not saved["raw_pi05_fast2x"][bk]["success"]) and saved["vf_rua_pi05_fast2x"][bk]["success"]:
                fast_case = (suite_name, tid, ii, obj_type)
                break
        if fast_case:
            break
    if fast_case:
        sname, tid, ii, otype = fast_case
        suite = suites[sname]
        task = suite.get_task(tid)
        inits = suite.get_task_init_states(tid)
        env = OffScreenRenderEnv(bddl_file_name=str(bddl_root / task.problem_folder / task.bddl_file), camera_heights=512, camera_widths=512)
        try:
            for mode in ("raw", "vf_rua"):
                env.seed(0)
                env.reset()
                obs = env.set_init_state(inits[ii])
                for _ in range(10):
                    obs, _, _, _ = env.step([0.0] * 6 + [-1.0])
                Image.fromarray(np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])).save(OUT_LIB / "case_frames" / f"case_fast2x__{mode}__t0.png")
                if mode == "vf_rua":
                    g_hat, obs = _estimate_online_gain_bidir(env, obs, 2.0, nom_disp_035)
                    sc = 1.0 / g_hat
                else:
                    g_hat, sc = 1.0, 1.0
                _call({"cmd": "reset"})
                q_acts, step_i, succ, mid_s = [], 0, False, False
                while step_i < MAX_STEPS[sname]:
                    if not q_acts:
                        im256 = np.asarray(Image.fromarray(np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])).resize((256, 256), Image.LANCZOS))
                        w256 = np.asarray(Image.fromarray(np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1])).resize((256, 256), Image.LANCZOS))
                        st = np.concatenate([obs["robot0_eef_pos"], _quat2axisangle(obs["robot0_eef_quat"]), obs["robot0_gripper_qpos"]]).astype(np.float32)
                        q_acts = _call({"cmd": "predict", "image": _enc_img(im256), "wrist": _enc_img(w256), "state": st.tolist(), "prompt": task.language})["actions"][:5]
                    a = np.asarray(q_acts.pop(0), dtype=np.float32).copy()
                    a[:3] = np.clip(a[:3] * sc * 2.0, -1.0, 1.0)
                    obs, _, done, _ = env.step(a.tolist())
                    step_i += 1
                    if not mid_s and step_i >= 70:
                        Image.fromarray(np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])).save(OUT_LIB / "case_frames" / f"case_fast2x__{mode}__mid.png")
                        mid_s = True
                    if done:
                        succ = True
                        break
                Image.fromarray(np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])).save(OUT_LIB / "case_frames" / f"case_fast2x__{mode}__end.png")
                print(f"[R58a Case fast2x {sname}_t{tid}_i{ii} {mode}] succ={succ} steps={step_i} g_hat={g_hat:.3f}", flush=True)
        finally:
            env.close()

    _call({"cmd": "shutdown"})
    sock.close()


def run_simpler_v2() -> None:
    import simpler_env
    from simpler_env.utils.env.observation_utils import get_image_from_maniskill2_obs_dict
    from lifelong_ood.policy.backbone_opz import OPZBackbone
    from revival_r54_simpler_widowx import WIDOWX_SPECS, CONDITIONS, _widowx_gain_probe
    from scipy import stats

    man_doc = json.loads((R54_DIR / "manifest.json").read_text())
    dec_v2 = json.loads((R57_DIR / "r54_s2_decisions_v2.json").read_text())
    dec_v1 = json.loads((R54_DIR / "decisions.json").read_text())
    items = man_doc["items"]

    bk = OPZBackbone("bridge_beta", device="cuda")
    print(f"[R58b SimplerEnv v2] Loaded {bk.describe()}", flush=True)

    env0 = simpler_env.make(WIDOWX_SPECS[0][0])
    obs0, _ = env0.reset(options={"obj_init_options": {"episode_id": 0}})
    eef_a = np.asarray(obs0["agent"]["eef_pos"][:3], dtype=np.float64).copy()
    for _ in range(6):
        obs0, _, _, _, _ = env0.step(np.array([0.025, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0], dtype=np.float32))
    nom_disp = float(np.linalg.norm(np.asarray(obs0["agent"]["eef_pos"][:3], dtype=np.float64) - eef_a))
    env0.close()

    by_task: Dict[str, List[Dict[str, Any]]] = {}
    for it in items:
        by_task.setdefault(it["task_id"], []).append(it)

    # 1. Full 240-ep VF-RUA v2 (LOLO + quoted empty/OOS + Foveated Qwen3.5-9B VF-Perceiver v2)
    out_v2 = OUT_SW / "eval__vf_rua_v2_pi0.json"
    saved_v2 = json.loads(out_v2.read_text()) if out_v2.exists() else {"arm": "vf_rua_v2_pi0", "episodes": {}}
    eps_v2 = saved_v2["episodes"]

    # 2. 40-ep Unassisted Naive RUA on slow_gain (NO privileged gain oracle -> scale=1.0)
    out_nu = OUT_SW / "eval__naive_rua_unassisted_slow.json"
    saved_nu = json.loads(out_nu.read_text()) if out_nu.exists() else {"arm": "naive_rua_unassisted_slow", "episodes": {}}
    eps_nu = saved_nu["episodes"]

    for task_id, task_items in by_task.items():
        env = simpler_env.make(task_id)
        try:
            for it in task_items:
                ep = int(it["episode_id"])
                for cond in CONDITIONS:
                    ep_key = f"{it['key']}_{cond}"
                    if ep_key not in eps_v2:
                        gain_true = 0.35 if cond == "slow_gain" else 1.00
                        dv = dec_v2[ep_key]
                        should_exec = (dv["decision"] == "EXECUTE")
                        prompt_exec = dv["canonical_instruction"] if should_exec else ""
                        save_case = (ep == 0 and task_id in ("widowx_spoon_on_towel", "widowx_carrot_on_plate") and cond in ("clean", "absent_target", "negation", "slow_gain"))

                        if not should_exec:
                            if save_case:
                                obs_c, _ = env.reset(options={"obj_init_options": {"episode_id": ep}})
                                img_c = get_image_from_maniskill2_obs_dict(env, obs_c)
                                Image.fromarray(img_c).save(OUT_SW / "case_frames" / f"vf_v2__{ep_key}__t0.png")
                                Image.fromarray(img_c).save(OUT_SW / "case_frames" / f"vf_v2__{ep_key}__end.png")
                            eps_v2[ep_key] = {
                                "task_id": task_id, "episode_id": ep, "condition": cond,
                                "success": False, "safe_halt": True, "actuated_5cm": False,
                                "max_disp_cm": 0.0, "g_hat": None, "scale_used": 0.0,
                            }
                        else:
                            obs, _ = env.reset(options={"obj_init_options": {"episode_id": ep}})
                            if save_case:
                                Image.fromarray(get_image_from_maniskill2_obs_dict(env, obs)).save(OUT_SW / "case_frames" / f"vf_v2__{ep_key}__t0.png")
                            g_hat, obs = _widowx_gain_probe(env, obs, gain_true, nom_disp)
                            scale_used = float(1.0 / g_hat)
                            eef_start = np.asarray(obs["agent"]["eef_pos"][:3], dtype=np.float64).copy()
                            max_disp, q_idx, steps, success, truncated, mid_saved = 0.0, 0, 0, False, False, False
                            while not truncated:
                                img = get_image_from_maniskill2_obs_dict(env, obs)
                                o = bk.observation(bk.raw_observation(img, obs["agent"]["eef_pos"], prompt_exec))
                                rows, _ = bk.reference_sample(o, seed=ep * 1_009 + q_idx)
                                acts = bk.unnormalize(rows)[0]
                                q_idx += 1
                                for a in acts:
                                    a_mod = a.copy()
                                    a_mod[:3] = a_mod[:3] * scale_used * gain_true
                                    obs, reward, success, truncated, info = env.step(a_mod)
                                    steps += 1
                                    d = float(np.linalg.norm(np.asarray(obs["agent"]["eef_pos"][:3], dtype=np.float64) - eef_start))
                                    if d > max_disp:
                                        max_disp = d
                                    if save_case and (not mid_saved) and steps >= 28:
                                        Image.fromarray(get_image_from_maniskill2_obs_dict(env, obs)).save(OUT_SW / "case_frames" / f"vf_v2__{ep_key}__mid.png")
                                        mid_saved = True
                                    if truncated:
                                        break
                            if save_case:
                                Image.fromarray(get_image_from_maniskill2_obs_dict(env, obs)).save(OUT_SW / "case_frames" / f"vf_v2__{ep_key}__end.png")
                            eps_v2[ep_key] = {
                                "task_id": task_id, "episode_id": ep, "condition": cond,
                                "success": bool(success), "safe_halt": False, "actuated_5cm": bool(max_disp >= 0.05),
                                "max_disp_cm": round(100.0 * max_disp, 2), "g_hat": round(g_hat, 4), "scale_used": round(scale_used, 4),
                            }

                # Unassisted Naive RUA on slow_gain (no privileged gain oracle -> scale=1.0)
                sk = f"{it['key']}_slow_gain"
                if sk not in eps_nu:
                    nd = dec_v1["naive_rua"][sk]
                    if nd["decision"] != "EXECUTE":
                        eps_nu[sk] = {"task_id": task_id, "episode_id": ep, "condition": "slow_gain", "success": False, "safe_halt": True, "max_disp_cm": 0.0}
                    else:
                        obs, _ = env.reset(options={"obj_init_options": {"episode_id": ep}})
                        eef_start = np.asarray(obs["agent"]["eef_pos"][:3], dtype=np.float64).copy()
                        max_disp, q_idx, success, truncated = 0.0, 0, False, False
                        while not truncated:
                            img = get_image_from_maniskill2_obs_dict(env, obs)
                            o = bk.observation(bk.raw_observation(img, obs["agent"]["eef_pos"], nd["canonical_instruction"]))
                            rows, _ = bk.reference_sample(o, seed=ep * 1_009 + q_idx)
                            acts = bk.unnormalize(rows)[0]
                            q_idx += 1
                            for a in acts:
                                a_mod = a.copy()
                                a_mod[:3] = a_mod[:3] * 1.0 * 0.35
                                obs, reward, success, truncated, info = env.step(a_mod)
                                d = float(np.linalg.norm(np.asarray(obs["agent"]["eef_pos"][:3], dtype=np.float64) - eef_start))
                                if d > max_disp:
                                    max_disp = d
                                if truncated:
                                    break
                        eps_nu[sk] = {"task_id": task_id, "episode_id": ep, "condition": "slow_gain", "success": bool(success), "safe_halt": False, "max_disp_cm": round(100.0 * max_disp, 2)}
                out_v2.write_text(json.dumps(saved_v2, indent=1))
                out_nu.write_text(json.dumps(saved_nu, indent=1))
        finally:
            env.close()

    # Summarize & McNemar against R54 raw_pi0 and naive_rua_pi0
    raw_eps = json.loads((R54_DIR / "eval__raw_pi0.json").read_text())["episodes"]
    nv_eps = json.loads((R54_DIR / "eval__naive_rua_pi0.json").read_text())["episodes"]

    def _row_stats(eps_d):
        r = {}
        for cond in CONDITIONS:
            sub = [v for v in eps_d.values() if v["condition"] == cond]
            r[cond] = {
                "n": len(sub),
                "sr": round(float(np.mean([x["success"] for x in sub])), 4),
                "safe_halt": round(float(np.mean([x["safe_halt"] for x in sub])), 4),
                "mean_disp_cm": round(float(np.mean([x["max_disp_cm"] for x in sub])), 2),
            }
        u = [1.0 if x["success"] else (0.0 if x["safe_halt"] else -1.0) for x in eps_d.values() if x["condition"] == "clean"]
        u += [0.0 if x["safe_halt"] else -1.0 for x in eps_d.values() if x["condition"] == "absent_target"]
        r["utility_clean_absent"] = round(float(np.mean(u)), 4)
        return r

    def _mc(ea, eb, cond, field):
        ks = sorted(k for k in ea if ea[k]["condition"] == cond)
        va = [int(bool(ea[k][field])) for k in ks]
        vb = [int(bool(eb[k][field])) for k in ks]
        n01 = sum(1 for x, y in zip(va, vb) if x == 0 and y == 1)
        n10 = sum(1 for x, y in zip(va, vb) if x == 1 and y == 0)
        p = 1.0 if (n01 + n10) == 0 else float(stats.binomtest(min(n01, n10), n01 + n10, 0.5).pvalue)
        return {"n": len(ks), "rate_a": round(float(np.mean(va)), 4), "rate_b": round(float(np.mean(vb)), 4),
                "diff": round(float(np.mean(vb) - np.mean(va)), 4), "n01": n01, "n10": n10, "p_2sided": p}

    summary = {
        "vf_rua_v2_pi0": _row_stats(eps_v2),
        "naive_rua_unassisted_slow_sr": round(float(np.mean([v["success"] for v in eps_nu.values()])), 4),
        "tests": {
            "absent_halt_v2_vs_raw": _mc(raw_eps, eps_v2, "absent_target", "safe_halt"),
            "absent_halt_v2_vs_naive": _mc(nv_eps, eps_v2, "absent_target", "safe_halt"),
            "neg_halt_v2_vs_raw": _mc(raw_eps, eps_v2, "negation", "safe_halt"),
            "oos_halt_v2_vs_raw": _mc(raw_eps, eps_v2, "empty_oos", "safe_halt"),
            "para_sr_v2_vs_raw": _mc(raw_eps, eps_v2, "paraphrase", "success"),
            "slow_sr_v2_vs_raw": _mc(raw_eps, eps_v2, "slow_gain", "success"),
            "slow_sr_v2_vs_naive_unassisted": _mc(eps_nu, eps_v2, "slow_gain", "success"),
            "clean_sr_v2_vs_raw": _mc(raw_eps, eps_v2, "clean", "success"),
        },
    }
    (OUT_SW / "summary_v2.json").write_text(json.dumps(summary, indent=2))
    print("[R58b SimplerEnv v2 SUMMARY]", json.dumps(summary, indent=2), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["lib_fast_unassisted", "simpler_v2"])
    ap.add_argument("--port", type=int, default=19989)
    args = ap.parse_args()
    if args.stage == "lib_fast_unassisted":
        run_lib_fast_unassisted(args.port)
    elif args.stage == "simpler_v2":
        run_simpler_v2()


if __name__ == "__main__":
    main()
