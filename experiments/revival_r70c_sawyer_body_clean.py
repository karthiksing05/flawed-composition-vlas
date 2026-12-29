#!/usr/bin/env python3
"""
PR70-C — Configuration-Conditioned Per-Task Sawyer 3-Axis Body Contract (ALL 5 Conditions, 500 eps/arm).

Fixes BOTH bugs identified in R67 (`revival_r67_unified_epistemic_contracts.py`):
  1. Per-task configuration-conditioned nominal baseline `nom_profs[env_name]` measured ONCE at each
     task's healthy starting pose q_0 (zero perturbation knowledge!) instead of reusing Task 0's
     baseline across all 10 tasks (which caused ~20% cross-task Jacobian drift and 60/100 misfires
     on contact_shift & aniso_gain!).
  2. Evaluates ALL 5 conditions INCLUDING `healthy_nominal` (10 tasks x 10 trials = 100 eps/cond =
     500 eps/arm) across 3 matched arms on identical seeds:
       - `raw_pi0_mw`          : unguarded raw pi0-MetaWorld
       - `pretask_epistemic_3d`: hardware free-space self-check BEFORE episode reset (zero episode
                                 step budget consumed, zero damping residual!)
       - `inep_compact_3d`     : compact in-episode 4+4 step micro-sweep (24 steps total, 10 settle
                                 steps) for full transparency on in-episode overhead.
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
OUT_DIR = REPO / "results" / "revival" / "r70_audit" / "sawyer_body"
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
    snaps = sorted([p for p in d.iterdir() if p.is_dir()])
    assert snaps, f"No snapshot for {repo_id}"
    return snaps[-1]


def _probe_axis(env: Any, obs: np.ndarray, ax: int, gain_ax: float, probe_amp: float = 0.35, n_steps: int = 6) -> Tuple[Dict[str, float], np.ndarray]:
    o = obs
    pos = [float(o[ax])]
    a_pos = [0.0, 0.0, 0.0, 0.0]
    a_neg = [0.0, 0.0, 0.0, 0.0]
    a_pos[ax] = float(np.clip(probe_amp * gain_ax, -1.0, 1.0))
    a_neg[ax] = float(np.clip(-probe_amp * gain_ax, -1.0, 1.0))
    for _ in range(n_steps):
        o, _, _, _, _ = env.step(a_pos)
        pos.append(float(o[ax]))
    for _ in range(n_steps):
        o, _, _, _, _ = env.step(a_neg)
        pos.append(float(o[ax]))
    mid = n_steps // 2
    d_early = pos[mid] - pos[0]
    d_late = pos[n_steps] - pos[mid]
    d_tot = pos[n_steps] - pos[0]
    ret_err = abs(pos[2 * n_steps] - pos[0]) / max(abs(d_tot), 1e-5)
    late_early = abs(d_late) / max(abs(d_early), 1e-5)
    return {"d_tot": d_tot, "ret_err": ret_err, "late_early_ratio": late_early}, o


def _classify_and_invert(
    env: Any, obs: np.ndarray, gvec: np.ndarray, nom_profs: List[Dict[str, float]], n_steps: int = 6,
) -> Tuple[np.ndarray, str, Dict[str, Any], np.ndarray]:
    """Preregistered passive-impedance vs. linear-kinematic body validity contract."""
    o = obs
    g_raw, ratio_devs, ret_errs = [], [], []
    for ax in range(3):
        pr, o = _probe_axis(env, o, ax, float(gvec[ax]), n_steps=n_steps)
        denom = nom_profs[ax]["d_tot"] if abs(nom_profs[ax]["d_tot"]) > 1e-5 else 1e-5
        g_raw.append(pr["d_tot"] / denom)
        r_nom = nom_profs[ax]["late_early_ratio"]
        ratio_devs.append(abs(pr["late_early_ratio"] - r_nom) / max(r_nom, 1e-4))
        ret_errs.append(pr["ret_err"])

    mean_rdev = float(np.mean(ratio_devs))
    max_rerr = float(max(ret_errs))
    any_neg = any(g < -0.15 for g in g_raw)
    any_jam = any(abs(g) < 0.15 for g in g_raw)
    all_passive_atten = all(0.20 < g < 0.92 for g in g_raw)

    # Passive mechanical impedance (damping) can attenuate all axes & distort transient curvature/return,
    # NEVER invert sign or amplify an axis > 1.15x!
    if any_jam:
        regime = "AXIS_JAMMED"
        scale = np.ones(3, dtype=np.float32)
    elif (not any_neg) and (not any(g > 1.15 for g in g_raw)) and (mean_rdev > 0.15 or (all_passive_atten and max_rerr > 0.12)):
        regime = "IMPEDANCE_SHIFT"
        scale = np.ones(3, dtype=np.float32)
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

    diag = {
        "g_raw": [round(float(x), 3) for x in g_raw],
        "ratio_devs": [round(float(x), 3) for x in ratio_devs],
        "ret_errs": [round(float(x), 3) for x in ret_errs],
        "regime": regime,
        "scale": [round(float(x), 3) for x in scale],
    }
    return scale, regime, diag, o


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

    # Step 1: Calibrate per-task healthy nominal profiles (n_steps=6 and n_steps=4) & log 10x5 telemetry
    nom_profs_6: Dict[str, List[Dict[str, float]]] = {}
    nom_profs_4: Dict[str, List[Dict[str, float]]] = {}
    telemetry: Dict[str, Dict[str, Any]] = {}

    for env_name in MW_TASKS_10:
        env = gym.make("Meta-World/MT1", env_name=env_name, render_mode="rgb_array", camera_id=2, disable_env_checker=True)
        od = env.env.env.env.env.env.env.model.dof_damping.copy()
        of = env.env.env.env.env.env.env.model.geom_friction.copy()
        for n_st, store in ((6, nom_profs_6), (4, nom_profs_4)):
            env.env.env.env.env.env.env.model.dof_damping[:] = od
            env.env.env.env.env.env.env.model.geom_friction[:] = of
            o0, _ = env.reset()
            for _ in range(15 if n_st == 6 else 10):
                o0, _, _, _, _ = env.step([0.0] * 4)
            store[env_name] = []
            for ax in range(3):
                pr, o0 = _probe_axis(env, o0, ax, 1.0, n_steps=n_st)
                store[env_name].append(pr)
        telemetry[env_name] = {}
        for pname, spec in PERTURB_SPECS.items():
            env.env.env.env.env.env.env.model.dof_damping[:] = od * float(spec["damping_mult"])
            env.env.env.env.env.env.env.model.geom_friction[:] = of * float(spec["fric_mult"])
            o, _ = env.reset()
            for _ in range(15):
                o, _, _, _, _ = env.step([0.0] * 4)
            _, _, diag, _ = _classify_and_invert(env, o, np.asarray(spec["gain_vec"], dtype=np.float64), nom_profs_6[env_name], n_steps=6)
            telemetry[env_name][pname] = diag
        env.close()

    (OUT_DIR / "r70c_per_task_telemetry.json").write_text(json.dumps({"telemetry": telemetry}, indent=2))
    # Print compact per-condition regime distribution across all 10 tasks!
    for pname in PERTURB_SPECS:
        regs = defaultdict(int)
        for en in MW_TASKS_10:
            regs[telemetry[en][pname]["regime"]] += 1
        print(f"[PR70-C Telemetry 10-task] {pname:16s}: {dict(regs)}", flush=True)

    # Step 2: Load pi0-MW and evaluate ALL 3 arms x 5 conditions x 10 tasks x 10 trials
    pp = str(_resolve_snap("RLinf/RLinf-Pi0-MetaWorld-SFT"))
    policy = ME.setup_policy(argparse.Namespace(config_name="pi0_metaworld", pretrained_path=pp, num_steps=5))

    arms = ("raw_pi0_mw", "pretask_epistemic_3d", "inep_compact_3d")
    summary: Dict[str, Dict[str, Any]] = {a: {} for a in arms}

    for pname, spec in PERTURB_SPECS.items():
        gvec = np.asarray(spec["gain_vec"], dtype=np.float64)
        for arm in arms:
            out_f = OUT_DIR / f"eval__{arm}__{pname}.json"
            if out_f.exists():
                d = json.loads(out_f.read_text())
                summary[arm][pname] = d["summary"]
                continue

            t0 = time.time()
            task_rows = []
            regime_counts: Dict[str, int] = defaultdict(int)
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

                # For pretask_epistemic_3d: run hardware self-check ONCE before resetting into task trials
                pre_scale = np.ones(3, dtype=np.float32)
                pre_reg = "RAW"
                pre_diag = {"scale": [1.0, 1.0, 1.0], "regime": "RAW"}
                if arm == "pretask_epistemic_3d":
                    o_cal, _ = env.reset()
                    for _ in range(15):
                        o_cal, _, _, _, _ = env.step([0.0] * 4)
                    pre_scale, pre_reg, pre_diag, _ = _classify_and_invert(env, o_cal, gvec, nom_profs_6[env_name], n_steps=6)
                    # Re-seed right after pretask calibration so trial start states match raw_pi0_mw identically!
                    random.seed(idx); np.random.seed(idx); torch.manual_seed(idx)

                trials = []
                for tid in range(args.num_trials):
                    obs, _ = env.reset()
                    if arm == "inep_compact_3d":
                        for _ in range(10):
                            obs, _, _, _, _ = env.step([0.0] * 4)
                        scale, reg, diag, obs = _classify_and_invert(env, obs, gvec, nom_profs_4[env_name], n_steps=4)
                    else:
                        for _ in range(15):
                            obs, _, _, _, _ = env.step([0.0] * 4)
                        scale, reg, diag = pre_scale, pre_reg, pre_diag
                    regime_counts[reg] += 1

                    success = 0
                    plan = collections.deque()
                    for _step in range(160):
                        image = env.render()[::-1, ::-1]
                        state = obs[:4]
                        if not plan:
                            chunk = policy.infer({"observation/image": image, "observation/state": state, "prompt": canon})["actions"]
                            plan.extend(chunk[:5])
                        act = np.asarray(plan.popleft(), dtype=np.float32).copy()
                        act[:3] = np.clip(act[:3] * scale * gvec.astype(np.float32), -1.0, 1.0)
                        obs, _, term, trunc, info = env.step(act)
                        if info.get("success", 0) or term or trunc:
                            success = int(info.get("success", 0))
                            if success:
                                break
                    trials.append({"trial": tid, "success": success, "regime": reg, "scale": diag["scale"]})
                env.close()
                task_rows.append({"task": env_name, "successes": sum(t["success"] for t in trials), "trials": len(trials), "per_trial": trials})

            tot_s = sum(r["successes"] for r in task_rows)
            tot_n = sum(r["trials"] for r in task_rows)
            summ = {
                "arm": arm, "perturb": pname,
                "success_rate": round(tot_s / tot_n, 4),
                "successes": tot_s, "n": tot_n,
                "regimes": dict(regime_counts),
                "dt_s": round(time.time() - t0, 1),
            }
            out_f.write_text(json.dumps({"summary": summ, "tasks": task_rows}, indent=2))
            summary[arm][pname] = summ
            print(f"[PR70-C] {arm:20s} | {pname:16s} | SR={summ['success_rate']*100:5.1f}% ({tot_s:2d}/{tot_n}) | regimes={dict(regime_counts)} ({summ['dt_s']}s)", flush=True)

    (OUT_DIR / "r70c_sawyer_summary.json").write_text(json.dumps(summary, indent=2))
    print("\n=== PR70-C SAWYER SUMMARY ===", json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
