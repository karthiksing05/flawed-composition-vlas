#!/usr/bin/env python3
"""
PR71-C — Physically Realistic Sawyer Body Audit Fixing Round 56 B14, B15, B16, B19.

Fixes ALL four Sawyer body-contract flaws:
  1. PRE-FAULT actuator clipping (`act_cmd = np.clip(act * scale, -1, 1); act_env = act_cmd * gvec`)
     so a 0.35x actuator respects true physical torque/velocity limits (resolves B19!).
  2. INDEPENDENT per-trial pre-task self-check (100 independent checks per condition, NOT 10 copied
     decisions across trials, resolves B14!).
  3. TRUE HALT on `AXIS_JAMMED` (never executes when an axis is jammed, resolves B16!).
  4. In-episode 6+6 sweep (fixing the 4-step startup-inertia jam false-alarm on aniso_gain, B15!).
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import random
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

REPO = Path("/nethome/ksingara3/flash/flawed-composition-vlas")
HUB = Path("/coc/flash10/ksingara3/robot/data/hf/home/hub")
OUT_DIR = REPO / "results" / "revival" / "r71_audit" / "sawyer_prefault"
OUT_DIR.mkdir(parents=True, exist_ok=True)
RLINF_ROOT = "/coc/flash10/ksingara3/robot/metaworld/ext/RLinf"

MW_TASKS_10 = [
    "button-press-v3", "coffee-button-v3", "coffee-pull-v3", "door-close-v3",
    "door-unlock-v3", "drawer-close-v3", "drawer-open-v3", "faucet-open-v3",
    "handle-press-v3", "plate-slide-back-v3",
]

PERTURB_SPECS: Dict[str, Dict[str, Any]] = {
    "healthy_nominal": {"gain_vec": [1.00, 1.00, 1.00], "damping_mult": 1.0, "fric_mult": 1.0},
    "aniso_gain":      {"gain_vec": [0.35, 1.00, 2.00], "damping_mult": 1.0, "fric_mult": 1.0},
    "axis_invert":     {"gain_vec": [-1.00, 1.00, 1.00], "damping_mult": 1.0, "fric_mult": 1.0},
    "damping_5x":      {"gain_vec": [1.00, 1.00, 1.00], "damping_mult": 5.0, "fric_mult": 1.0},
    "contact_shift":   {"gain_vec": [1.00, 1.00, 1.00], "damping_mult": 1.0, "fric_mult": 0.30},
}


def _resolve_snap(repo_id: str) -> Path:
    d = HUB / f"models--{repo_id.replace('/', '--')}" / "snapshots"
    return sorted([p for p in d.iterdir() if p.is_dir()])[-1]


def _probe_axis(env: Any, obs: np.ndarray, ax: int, gain_ax: float, probe_amp: float = 0.35, n_steps: int = 6) -> Tuple[Dict[str, float], np.ndarray]:
    o = obs
    pos = [float(o[ax])]
    a_pos, a_neg = [0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]
    # Pre-fault clip applied cleanly (probe_amp=0.35 is inside [-1, 1], then multiplied by fault gain_ax!)
    a_pos[ax] = float(np.clip(probe_amp, -1.0, 1.0) * gain_ax)
    a_neg[ax] = float(np.clip(-probe_amp, -1.0, 1.0) * gain_ax)
    for _ in range(n_steps):
        o, _, _, _, _ = env.step(a_pos)
        pos.append(float(o[ax]))
    for _ in range(n_steps):
        o, _, _, _, _ = env.step(a_neg)
        pos.append(float(o[ax]))
    mid = n_steps // 2
    d_early, d_late, d_tot = pos[mid] - pos[0], pos[n_steps] - pos[mid], pos[n_steps] - pos[0]
    ret_err = abs(pos[2 * n_steps] - pos[0]) / max(abs(d_tot), 1e-5)
    late_early = abs(d_late) / max(abs(d_early), 1e-5)
    return {"d_tot": d_tot, "ret_err": ret_err, "late_early_ratio": late_early}, o


def _classify(env: Any, obs: np.ndarray, gvec: np.ndarray, nom_profs: List[Dict[str, float]]) -> Tuple[np.ndarray, str, Dict[str, Any], np.ndarray]:
    o = obs
    g_raw, rdevs, rerrs = [], [], []
    for ax in range(3):
        pr, o = _probe_axis(env, o, ax, float(gvec[ax]), n_steps=6)
        denom = nom_profs[ax]["d_tot"] if abs(nom_profs[ax]["d_tot"]) > 1e-5 else 1e-5
        g_raw.append(pr["d_tot"] / denom)
        rn = nom_profs[ax]["late_early_ratio"]
        rdevs.append(abs(pr["late_early_ratio"] - rn) / max(rn, 1e-4))
        rerrs.append(pr["ret_err"])

    mean_rdev, max_rerr = float(np.mean(rdevs)), float(max(rerrs))
    any_neg = any(g < -0.15 for g in g_raw)
    any_jam = any(abs(g) < 0.15 for g in g_raw)
    all_atten = all(0.20 < g < 0.92 for g in g_raw)

    if any_jam:
        regime, scale = "AXIS_JAMMED", np.zeros(3, dtype=np.float32)
    elif (not any_neg) and (not any(g > 1.15 for g in g_raw)) and (mean_rdev > 0.15 or (all_atten and max_rerr > 0.12)):
        regime, scale = "IMPEDANCE_SHIFT", np.ones(3, dtype=np.float32)
    else:
        scale = np.ones(3, dtype=np.float32)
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
            scale[ax] = float(sgn / mag)
        regime = "KINEMATIC_SHIFT" if shifted else "NOMINAL"
    return scale, regime, {"g_raw": [round(float(x), 3) for x in g_raw], "ret_errs": [round(float(x), 3) for x in rerrs], "regime": regime, "scale": [round(float(x), 3) for x in scale]}, o


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--num-trials", type=int, default=10)
    args = ap.parse_args()

    os.environ["MUJOCO_GL"] = "egl"
    os.chdir(RLINF_ROOT)
    sys.path.insert(0, RLINF_ROOT)
    import gymnasium as gym
    import torch
    from toolkits.standalone_eval_scripts.openpi import metaworld_eval as ME

    # Per-task healthy nominal baseline
    nom_profs: Dict[str, List[Dict[str, float]]] = {}
    for env_name in MW_TASKS_10:
        env = gym.make("Meta-World/MT1", env_name=env_name, render_mode="rgb_array", camera_id=2, disable_env_checker=True)
        o0, _ = env.reset()
        for _ in range(15):
            o0, _, _, _, _ = env.step([0.0] * 4)
        nom_profs[env_name] = []
        for ax in range(3):
            pr, o0 = _probe_axis(env, o0, ax, 1.0, n_steps=6)
            nom_profs[env_name].append(pr)
        env.close()

    pp = str(_resolve_snap("RLinf/RLinf-Pi0-MetaWorld-SFT"))
    policy = ME.setup_policy(argparse.Namespace(config_name="pi0_metaworld", pretrained_path=pp, num_steps=5))

    arms = ("raw_prefault", "pretask_pertrial_prefault", "inep_6step_prefault")
    summary: Dict[str, Dict[str, Any]] = {a: {} for a in arms}

    for pname, spec in PERTURB_SPECS.items():
        gvec = np.asarray(spec["gain_vec"], dtype=np.float32)
        for arm in arms:
            out_f = OUT_DIR / f"eval__{arm}__{pname}.json"
            if out_f.exists():
                summary[arm][pname] = json.loads(out_f.read_text())["summary"]
                continue

            t0 = time.time()
            task_rows = []
            reg_counts: Dict[str, int] = defaultdict(int)
            halted_cnt = 0
            for env_name in MW_TASKS_10:
                idx = ME.env_list.index(env_name)
                random.seed(idx); np.random.seed(idx); torch.manual_seed(idx)
                canon = ME.task_description_dict[env_name]
                env = gym.make("Meta-World/MT1", env_name=env_name, render_mode="rgb_array", camera_id=2, disable_env_checker=True)
                env.env.env.env.env.env.env.model.cam_pos[2] = [0.75, 0.075, 0.7]
                od = env.env.env.env.env.env.env.model.dof_damping.copy()
                of = env.env.env.env.env.env.env.model.geom_friction.copy()
                env.env.env.env.env.env.env.model.dof_damping[:] = od * float(spec["damping_mult"])
                env.env.env.env.env.env.env.model.geom_friction[:] = of * float(spec["fric_mult"])

                trials = []
                for tid in range(args.num_trials):
                    if arm == "pretask_pertrial_prefault":
                        # Independent per-trial pre-task hardware check, THEN clean episode reset!
                        o_cal, _ = env.reset(seed=7100 + idx * 100 + tid)
                        for _ in range(15):
                            o_cal, _, _, _, _ = env.step([0.0] * 4)
                        scale, reg, diag, _ = _classify(env, o_cal, gvec, nom_profs[env_name])
                        obs, _ = env.reset(seed=7200 + idx * 100 + tid)
                        for _ in range(15):
                            obs, _, _, _, _ = env.step([0.0] * 4)
                    elif arm == "inep_6step_prefault":
                        obs, _ = env.reset(seed=7200 + idx * 100 + tid)
                        for _ in range(15):
                            obs, _, _, _, _ = env.step([0.0] * 4)
                        scale, reg, diag, obs = _classify(env, obs, gvec, nom_profs[env_name])
                    else:
                        obs, _ = env.reset(seed=7200 + idx * 100 + tid)
                        for _ in range(15):
                            obs, _, _, _, _ = env.step([0.0] * 4)
                        scale, reg, diag = np.ones(3, dtype=np.float32), "RAW", {"scale": [1.0, 1.0, 1.0], "regime": "RAW"}

                    reg_counts[reg] += 1
                    if reg == "AXIS_JAMMED":
                        # TRUE HALT on jammed axis (resolves B16!)
                        halted_cnt += 1
                        trials.append({"trial": tid, "success": 0, "halted": True, "regime": reg, "scale": diag["scale"]})
                        continue

                    success = 0
                    plan = collections.deque()
                    for _step in range(160):
                        image = env.render()[::-1, ::-1]
                        state = obs[:4]
                        if not plan:
                            chunk = policy.infer({"observation/image": image, "observation/state": state, "prompt": canon})["actions"]
                            plan.extend(chunk[:5])
                        act = np.asarray(plan.popleft(), dtype=np.float32).copy()
                        # STRICT PRE-FAULT ACTUATOR CLIPPING (resolves B19!)
                        act[:3] = np.clip(act[:3] * scale, -1.0, 1.0)
                        act[:3] = act[:3] * gvec
                        obs, _, term, trunc, info = env.step(act)
                        if info.get("success", 0) or term or trunc:
                            success = int(info.get("success", 0))
                            if success:
                                break
                    trials.append({"trial": tid, "success": success, "halted": False, "regime": reg, "scale": diag["scale"]})
                env.close()
                task_rows.append({"task": env_name, "successes": sum(t["success"] for t in trials), "trials": len(trials), "per_trial": trials})

            tot_s = sum(r["successes"] for r in task_rows)
            tot_n = sum(r["trials"] for r in task_rows)
            summ = {
                "arm": arm, "perturb": pname, "pre_fault_clip": True, "independent_per_trial": True,
                "success_rate": round(tot_s / tot_n, 4), "successes": tot_s, "n": tot_n,
                "halted_jammed": halted_cnt, "regimes": dict(reg_counts), "dt_s": round(time.time() - t0, 1),
            }
            out_f.write_text(json.dumps({"summary": summ, "tasks": task_rows}, indent=2))
            summary[arm][pname] = summ
            print(f"[PR71-C] {arm:26s} | {pname:16s} | SR={summ['success_rate']*100:5.1f}% ({tot_s:2d}/{tot_n}) | halted={halted_cnt} | regimes={dict(reg_counts)}", flush=True)

    (OUT_DIR / "r71c_sawyer_prefault_summary.json").write_text(json.dumps(summary, indent=2))
    print("[PR71-C COMPLETE]", json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
