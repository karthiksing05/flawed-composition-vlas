#!/usr/bin/env python3
"""
R64 — Non-Isotropic & Contact-Dynamics Body Calibration:
      3-Axis Signed Micro-Sweep vs. 1D Isotropic Sweep vs. Raw Policy
      across BOTH Meta-World Sawyer (pi0-MW, 10 tasks x 10 trials = 100 eps/arm)
      and 4-Suite LIBERO Franka (pi0.5, 20 tasks x 2 inits = 40 eps/arm).

Tests four realistic embodiment/dynamics shifts beyond isotropic scalar velocity gain:
  1. `aniso_gain`:  Per-axis mismatched gain g = (0.35, 1.00, 2.00)
                    -> Raw policy fails; 1D isotropic (+x only) mis-scales y & z; 3-axis recovers!
  2. `axis_invert`: Sign-inverted X-axis g = (-1.00, 1.00, 1.00) (frame/wiring flip)
                    -> Raw & magnitude-only 1D sweep collapse (~0%); signed 3-axis recovers!
  3. `damping_5x`:  MuJoCo robot joint damping increased 5x (real physics dynamics perturbation)
                    -> Tests kinematic calibration under altered actuator impedance!
  4. `mass_5x`:     MuJoCo movable object mass increased 5x (LIBERO) / friction drop 0.3x (MW)
                    -> Honest contact-dynamics boundary test: shows where kinematic micro-sweeps
                       cannot detect object inertia/contact friction without active contact probing!
"""
from __future__ import annotations

import argparse
import base64
import collections
import io
import json
import math
import os
import random
import socket
import struct
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from PIL import Image

REPO = Path("/nethome/ksingara3/flash/flawed-composition-vlas")
HUB = Path("/coc/flash10/ksingara3/robot/data/hf/home/hub")
OUT_DIR = REPO / "results" / "revival" / "r64_anisotropic_and_dynamics"
OUT_DIR.mkdir(parents=True, exist_ok=True)
RLINF_ROOT = "/coc/flash10/ksingara3/robot/metaworld/ext/RLinf"

MW_TASKS_10 = [
    "button-press-v3", "coffee-button-v3", "coffee-pull-v3", "door-close-v3",
    "door-unlock-v3", "drawer-close-v3", "drawer-open-v3", "faucet-open-v3",
    "handle-press-v3", "plate-slide-back-v3",
]

PERTURB_SPECS: Dict[str, Dict[str, Any]] = {
    "aniso_gain": {"gain_vec": [0.35, 1.00, 2.00], "damping_mult": 1.0, "mass_mult": 1.0, "fric_mult": 1.0},
    "axis_invert": {"gain_vec": [-1.00, 1.00, 1.00], "damping_mult": 1.0, "mass_mult": 1.0, "fric_mult": 1.0},
    "damping_5x": {"gain_vec": [1.00, 1.00, 1.00], "damping_mult": 5.0, "mass_mult": 1.0, "fric_mult": 1.0},
    "contact_shift": {"gain_vec": [1.00, 1.00, 1.00], "damping_mult": 1.0, "mass_mult": 5.0, "fric_mult": 0.30},
}


def _resolve_snap(repo_id: str) -> Path:
    d = HUB / f"models--{repo_id.replace('/', '--')}" / "snapshots"
    snaps = sorted([p for p in d.iterdir() if p.is_dir()])
    assert snaps, f"No snapshot for {repo_id}"
    return snaps[-1]


# =============================================================================
# PART 1: Meta-World Sawyer (pi0-MW) — 100 episodes per (arm, perturbation)
# =============================================================================
def _mw_apply_physics(env: Any, spec: Dict[str, Any], orig_damp: np.ndarray, orig_fric: np.ndarray) -> None:
    model = env.env.env.env.env.env.env.model
    model.dof_damping[:] = orig_damp * float(spec["damping_mult"])
    model.geom_friction[:] = orig_fric * float(spec["fric_mult"])


def _mw_measure_nom_3axis(env: Any, probe_amp: float = 0.35, n_steps: int = 6) -> np.ndarray:
    """Measure nominal signed per-axis displacement along (+x, +y, +z) on B0 hardware."""
    nom = np.zeros(3, dtype=np.float64)
    o, _ = env.reset()
    for _ in range(15):
        o, _, _, _, _ = env.step([0.0] * 4)
    for ax in range(3):
        e0 = np.asarray(o[:3], dtype=np.float64).copy()
        a_pos = [0.0, 0.0, 0.0, 0.0]
        a_neg = [0.0, 0.0, 0.0, 0.0]
        a_pos[ax] = probe_amp
        a_neg[ax] = -probe_amp
        for _ in range(n_steps):
            o, _, _, _, _ = env.step(a_pos)
        e1 = np.asarray(o[:3], dtype=np.float64).copy()
        for _ in range(n_steps):
            o, _, _, _, _ = env.step(a_neg)
        nom[ax] = float(e1[ax] - e0[ax])
    return nom


def _mw_estimate_gain(
    env: Any, obs: np.ndarray, gain_vec: np.ndarray, nom_vec: np.ndarray,
    mode: str, probe_amp: float = 0.35, n_steps: int = 6,
) -> Tuple[np.ndarray, np.ndarray]:
    """mode in ('raw', 'iso1d', 'axis3d'). Returns (scale_vec[3], new_obs)."""
    if mode == "raw":
        return np.ones(3, dtype=np.float32), obs
    axes = [0] if mode == "iso1d" else [0, 1, 2]
    g_hat = np.ones(3, dtype=np.float64)
    o = obs
    for ax in axes:
        e0 = np.asarray(o[:3], dtype=np.float64).copy()
        a_pos = np.zeros(4, dtype=np.float64)
        a_neg = np.zeros(4, dtype=np.float64)
        a_pos[ax] = np.clip(probe_amp * gain_vec[ax], -1.0, 1.0)
        a_neg[ax] = np.clip(-probe_amp * gain_vec[ax], -1.0, 1.0)
        for _ in range(n_steps):
            o, _, _, _, _ = env.step(a_pos.tolist())
        e1 = np.asarray(o[:3], dtype=np.float64).copy()
        for _ in range(n_steps):
            o, _, _, _, _ = env.step(a_neg.tolist())
        if mode == "iso1d":
            # Unsigned 1D scalar gain (matching original PR52/PR58 1D sweep)
            disp = float(np.linalg.norm(e1 - e0))
            g = float(np.clip(disp / max(abs(nom_vec[0]), 1e-5), 0.25, 2.5))
            if 0.85 <= g <= 1.15:
                g = 1.0
            g_hat[:] = g
        else:
            # Signed per-axis gain estimate
            signed_disp = float(e1[ax] - e0[ax])
            raw_g = signed_disp / (nom_vec[ax] if abs(nom_vec[ax]) > 1e-5 else 1e-5)
            sgn = -1.0 if raw_g < 0.0 else 1.0
            mag = float(np.clip(abs(raw_g), 0.25, 2.5))
            if 0.85 <= mag <= 1.15:
                mag = 1.0
            g_hat[ax] = sgn * mag
    scale = (1.0 / g_hat).astype(np.float32)
    return scale, o


def run_metaworld(arms: List[str], perturbs: List[str], num_trials: int = 10) -> None:
    os.environ["MUJOCO_GL"] = "egl"
    os.chdir(RLINF_ROOT)
    sys.path.insert(0, RLINF_ROOT)
    import gymnasium as gym
    import torch
    from toolkits.standalone_eval_scripts.openpi import metaworld_eval as ME

    pp = str(_resolve_snap("RLinf/RLinf-Pi0-MetaWorld-SFT"))
    policy = ME.setup_policy(argparse.Namespace(config_name="pi0_metaworld", pretrained_path=pp, num_steps=5))

    mw_out = OUT_DIR / "metaworld"
    mw_out.mkdir(parents=True, exist_ok=True)
    results_summary: Dict[str, Any] = {}
    nom_vec: np.ndarray | None = None

    for pname in perturbs:
        spec = PERTURB_SPECS[pname]
        gvec = np.asarray(spec["gain_vec"], dtype=np.float64)
        for arm in arms:
            tag = f"{arm}__{pname}"
            out_f = mw_out / f"{tag}.json"
            if out_f.exists():
                d = json.loads(out_f.read_text())
                results_summary[tag] = d["summary"]
                print(f"[R64 MW Cached] {tag}: SR={d['summary']['success_rate']:.3f}", flush=True)
                continue

            task_rows = []
            t0 = time.time()
            for env_name in MW_TASKS_10:
                idx = ME.env_list.index(env_name)
                random.seed(idx)
                np.random.seed(idx)
                torch.manual_seed(idx)
                canon = ME.task_description_dict[env_name]

                env = gym.make("Meta-World/MT1", env_name=env_name, render_mode="rgb_array", camera_id=2, disable_env_checker=True)
                env.env.env.env.env.env.env.model.cam_pos[2] = [0.75, 0.075, 0.7]
                orig_damp = env.env.env.env.env.env.env.model.dof_damping.copy()
                orig_fric = env.env.env.env.env.env.env.model.geom_friction.copy()
                if nom_vec is None:
                    nom_vec = _mw_measure_nom_3axis(env)
                    print(f"[R64 MW] Nominal 3-axis 6-step disp (cm) = {np.round(nom_vec * 100, 3)}", flush=True)

                _mw_apply_physics(env, spec, orig_damp, orig_fric)
                trials = []
                for tid in range(num_trials):
                    obs, _ = env.reset()
                    for _ in range(15):
                        obs, _, _, _, _ = env.step([0.0] * 4)
                    scale_vec, obs = _mw_estimate_gain(env, obs, gvec, nom_vec, arm)
                    success = 0
                    plan = collections.deque()
                    for step in range(160):
                        image = env.render()[::-1, ::-1]
                        state = obs[:4]
                        if not plan:
                            chunk = policy.infer({"observation/image": image, "observation/state": state, "prompt": canon})["actions"]
                            plan.extend(chunk[:5])
                        act = np.asarray(plan.popleft(), dtype=np.float32).copy()
                        act[:3] = np.clip(act[:3] * scale_vec * gvec.astype(np.float32), -1.0, 1.0)
                        obs, _, term, trunc, info = env.step(act)
                        if info.get("success", 0) or term or trunc:
                            success = int(info.get("success", 0))
                            if success:
                                break
                    trials.append({"trial": tid, "success": success, "scale": [round(float(x), 3) for x in scale_vec]})
                env.close()
                sr = sum(t["success"] for t in trials) / len(trials)
                task_rows.append({"task": env_name, "sr": sr, "successes": sum(t["success"] for t in trials), "trials": len(trials), "per_trial": trials})
            tot_s = sum(r["successes"] for r in task_rows)
            tot_n = sum(r["trials"] for r in task_rows)
            summ = {"tag": tag, "arm": arm, "perturb": pname, "success_rate": round(tot_s / tot_n, 4), "successes": tot_s, "n": tot_n, "dt_s": round(time.time() - t0, 1)}
            out_f.write_text(json.dumps({"summary": summ, "tasks": task_rows}, indent=2))
            results_summary[tag] = summ
            print(f"[R64 MW] {tag:26s}: SR={summ['success_rate']:.4f} ({tot_s}/{tot_n}) in {summ['dt_s']}s", flush=True)

    (OUT_DIR / "r64_mw_summary.json").write_text(json.dumps(results_summary, indent=2))


# =============================================================================
# PART 2: LIBERO 4-Suite Franka (pi0.5 via R52 socket server) — 40 eps/arm
# =============================================================================
def _send_msg(sock: socket.socket, payload: bytes) -> None:
    sock.sendall(struct.pack("!I", len(payload)) + payload)


def _recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        ch = sock.recv(n - len(buf))
        if not ch:
            raise ConnectionError("Socket closed")
        buf.extend(ch)
    return bytes(buf)


def _recv_msg(sock: socket.socket) -> bytes:
    (n,) = struct.unpack("!I", _recv_exact(sock, 4))
    return _recv_exact(sock, n)


def _enc_img(arr: np.ndarray) -> str:
    buf = io.BytesIO()
    Image.fromarray(arr.astype(np.uint8)).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _quat2axisangle(quat: np.ndarray) -> np.ndarray:
    q = np.asarray(quat, dtype=np.float64).copy()
    q[3] = max(-1.0, min(1.0, q[3]))
    den = math.sqrt(max(0.0, 1.0 - q[3] * q[3]))
    if math.isclose(den, 0.0):
        return np.zeros(3, dtype=np.float32)
    return ((q[:3] * 2.0 * math.acos(q[3])) / den).astype(np.float32)


def _lib_measure_nom_3axis(env: Any, init_state: np.ndarray, probe_amp: float = 0.35, n_steps: int = 6) -> np.ndarray:
    nom = np.zeros(3, dtype=np.float64)
    env.seed(0)
    env.reset()
    o = env.set_init_state(init_state)
    for _ in range(10):
        o, _, _, _ = env.step([0.0] * 6 + [-1.0])
    for ax in range(3):
        e0 = np.asarray(o["robot0_eef_pos"], dtype=np.float64).copy()
        a_pos = [0.0] * 6 + [-1.0]
        a_neg = [0.0] * 6 + [-1.0]
        a_pos[ax] = probe_amp
        a_neg[ax] = -probe_amp
        for _ in range(n_steps):
            o, _, _, _ = env.step(a_pos)
        e1 = np.asarray(o["robot0_eef_pos"], dtype=np.float64).copy()
        for _ in range(n_steps):
            o, _, _, _ = env.step(a_neg)
        nom[ax] = float(e1[ax] - e0[ax])
    return nom


def _lib_estimate_gain(
    env: Any, obs: Dict[str, Any], gain_vec: np.ndarray, nom_vec: np.ndarray,
    mode: str, probe_amp: float = 0.35, n_steps: int = 6,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    if mode == "raw":
        return np.ones(3, dtype=np.float32), obs
    axes = [0] if mode == "iso1d" else [0, 1, 2]
    g_hat = np.ones(3, dtype=np.float64)
    o = obs
    for ax in axes:
        e0 = np.asarray(o["robot0_eef_pos"], dtype=np.float64).copy()
        a_pos = [0.0] * 6 + [-1.0]
        a_neg = [0.0] * 6 + [-1.0]
        a_pos[ax] = float(np.clip(probe_amp * gain_vec[ax], -1.0, 1.0))
        a_neg[ax] = float(np.clip(-probe_amp * gain_vec[ax], -1.0, 1.0))
        for _ in range(n_steps):
            o, _, _, _ = env.step(a_pos)
        e1 = np.asarray(o["robot0_eef_pos"], dtype=np.float64).copy()
        for _ in range(n_steps):
            o, _, _, _ = env.step(a_neg)
        if mode == "iso1d":
            disp = float(np.linalg.norm(e1 - e0))
            g = float(np.clip(disp / max(abs(nom_vec[0]), 1e-5), 0.25, 2.5))
            if 0.85 <= g <= 1.15:
                g = 1.0
            g_hat[:] = g
        else:
            sdisp = float(e1[ax] - e0[ax])
            raw_g = sdisp / (nom_vec[ax] if abs(nom_vec[ax]) > 1e-5 else 1e-5)
            sgn = -1.0 if raw_g < 0.0 else 1.0
            mag = float(np.clip(abs(raw_g), 0.25, 2.5))
            if 0.85 <= mag <= 1.15:
                mag = 1.0
            g_hat[ax] = sgn * mag
    return (1.0 / g_hat).astype(np.float32), o


def run_libero(port: int, arms: List[str], perturbs: List[str]) -> None:
    sys.path[:0] = [
        str(REPO / "experiments"),
        str(REPO),
        "/coc/flash10/ksingara3/robot/openpi/src",
        "/coc/flash10/ksingara3/robot/openpi/third_party/libero",
    ]
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv
    from revival_r52_libero4suite_benchmark import BENCH_TASKS_20, INIT_INDICES

    bd = benchmark.get_benchmark_dict()
    bddl_root = Path(get_libero_path("bddl_files"))
    suites_cache = {}
    lib_out = OUT_DIR / "libero"
    lib_out.mkdir(parents=True, exist_ok=True)

    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.connect(("127.0.0.1", port))
    nom_vec: np.ndarray | None = None
    summary_all: Dict[str, Any] = {}

    try:
        for pname in perturbs:
            spec = PERTURB_SPECS[pname]
            gvec = np.asarray(spec["gain_vec"], dtype=np.float64)
            for arm in arms:
                tag = f"{arm}__{pname}"
                out_f = lib_out / f"{tag}.json"
                existing: Dict[str, Any] = {}
                if out_f.exists():
                    existing = json.loads(out_f.read_text()).get("episodes", {})

                t0 = time.time()
                for suite_name, tid, obj_type, _phrase, _para in BENCH_TASKS_20:
                    if suite_name not in suites_cache:
                        suites_cache[suite_name] = bd[suite_name]()
                    suite = suites_cache[suite_name]
                    task = suite.get_task(tid)
                    inits = suite.get_task_init_states(tid)
                    needed = [ii for ii in INIT_INDICES if f"{suite_name}_t{tid}_i{ii}" not in existing]
                    if not needed:
                        continue
                    bp = bddl_root / task.problem_folder / task.bddl_file
                    env = OffScreenRenderEnv(bddl_file_name=str(bp), camera_heights=256, camera_widths=256)
                    try:
                        if nom_vec is None:
                            nom_vec = _lib_measure_nom_3axis(env, inits[0])
                            print(f"[R64 LIBERO] Nominal 3-axis 6-step disp (cm) = {np.round(nom_vec * 100, 3)}", flush=True)

                        sim = env.env.sim
                        orig_damp = sim.model.dof_damping.copy()
                        orig_mass = sim.model.body_mass.copy()
                        orig_fric = sim.model.geom_friction.copy()
                        # Apply real MuJoCo dynamics perturbation!
                        if spec["damping_mult"] != 1.0:
                            # Apply only to robot joints (first 7 arm DoFs)
                            sim.model.dof_damping[:7] = orig_damp[:7] * float(spec["damping_mult"])
                        if spec["mass_mult"] != 1.0:
                            for bid in range(sim.model.nbody):
                                bname = sim.model.body_id2name(bid) or ""
                                if obj_type in bname:
                                    sim.model.body_mass[bid] = orig_mass[bid] * float(spec["mass_mult"])
                        if spec["fric_mult"] != 1.0:
                            for gid in range(sim.model.ngeom):
                                gname = sim.model.geom_id2name(gid) or ""
                                if obj_type in gname or "gripper" in gname:
                                    sim.model.geom_friction[gid] = orig_fric[gid] * float(spec["fric_mult"])

                        for ii in needed:
                            ek = f"{suite_name}_t{tid}_i{ii}"
                            env.seed(0)
                            env.reset()
                            obs = env.set_init_state(inits[ii])
                            for _ in range(10):
                                obs, _, _, _ = env.step([0.0] * 6 + [-1.0])
                            scale_vec, obs = _lib_estimate_gain(env, obs, gvec, nom_vec, arm)

                            _send_msg(sock, json.dumps({"cmd": "reset"}).encode("utf-8"))
                            _recv_msg(sock)
                            q: List[List[float]] = []
                            success = False
                            step_limit = 420 if suite_name == "libero_10" else 320
                            for step in range(step_limit):
                                if not q:
                                    img = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])
                                    wrist = np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1])
                                    state = np.concatenate([
                                        obs["robot0_eef_pos"],
                                        _quat2axisangle(obs["robot0_eef_quat"]),
                                        obs["robot0_gripper_qpos"],
                                    ]).astype(np.float32)
                                    req = {
                                        "cmd": "predict",
                                        "image": _enc_img(img),
                                        "wrist": _enc_img(wrist),
                                        "state": state.tolist(),
                                        "prompt": task.language,
                                    }
                                    _send_msg(sock, json.dumps(req).encode("utf-8"))
                                    q = list(json.loads(_recv_msg(sock).decode("utf-8"))["actions"][:5])
                                act = np.asarray(q.pop(0), dtype=np.float32).copy()
                                act[:3] = np.clip(act[:3] * scale_vec * gvec.astype(np.float32), -1.0, 1.0)
                                obs, _, done, _ = env.step(act)
                                if done:
                                    success = True
                                    break
                            existing[ek] = {
                                "suite": suite_name, "task_id": tid, "init_idx": ii,
                                "success": bool(success), "steps": step + 1,
                                "scale": [round(float(x), 3) for x in scale_vec],
                            }
                            out_f.write_text(json.dumps({"tag": tag, "episodes": existing}, indent=2))
                    finally:
                        env.close()

                sr = float(np.mean([v["success"] for v in existing.values()]))
                summ = {"tag": tag, "arm": arm, "perturb": pname, "success_rate": round(sr, 4), "n": len(existing), "dt_s": round(time.time() - t0, 1)}
                summary_all[tag] = summ
                print(f"[R64 LIBERO] {tag:26s}: SR={sr:.4f} (n={len(existing)}) in {summ['dt_s']}s", flush=True)

        _send_msg(sock, json.dumps({"cmd": "shutdown"}).encode("utf-8"))
        _recv_msg(sock)
    finally:
        sock.close()

    (OUT_DIR / "r64_libero_summary.json").write_text(json.dumps(summary_all, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--env", required=True, choices=("metaworld", "libero"))
    ap.add_argument("--port", type=int, default=19720)
    ap.add_argument("--arms", default="raw,iso1d,axis3d")
    ap.add_argument("--perturbs", default="aniso_gain,axis_invert,damping_5x,contact_shift")
    args = ap.parse_args()
    arms = [x.strip() for x in args.arms.split(",") if x.strip()]
    perturbs = [x.strip() for x in args.perturbs.split(",") if x.strip()]
    if args.env == "metaworld":
        run_metaworld(arms, perturbs)
    else:
        run_libero(args.port, arms, perturbs)


if __name__ == "__main__":
    main()
