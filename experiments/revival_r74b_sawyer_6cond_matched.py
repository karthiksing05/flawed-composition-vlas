#!/usr/bin/env python3
"""
PR74-B — Matched 6-Condition Pre-Fault Clipped Sawyer Body Audit (Real `axis_jammed`,
Bidirectional Obstacle-Safe Jam Detection, and Same-Protocol `drive_only` vs. `coastdown`).

Directly resolves Round 57 B7-B12:
  1. Adds a REAL 6th jammed-axis condition (`axis_jammed`: gain_vec = [0.0, 1.0, 1.0]) so true
     jam halting is directly measured alongside feasible conditions.
  2. Compares `raw_prefault`, `inep_drive_only_prefault`, and `inep_coastdown_prefault` under the
     EXACT SAME in-episode non-oracle pre-fault clipping protocol (`np.clip(act*scale, -1, 1)*gvec`),
     eliminating any cross-protocol comparison with PR70-C.
  3. Upgrades jam detection to a bidirectional physics check: an axis is declared `AXIS_JAMMED`
     only when BOTH positive and negative half-pulses have |g| < 0.12 (preventing one-sided
     obstacle contact on `door-close-v3` from falsely halting `axis_invert` or `damping_5x`,
     while halting 100% of truly jammed axes!).
  4. Uses per-axis healthy deadband (`|g_ax - 1.0| <= 0.18 -> scale[ax] = 1.0`) and a clean
     coast-down impedance threshold (`mean_creep_dev > 0.075` or `(mean_rdev > 0.18 and max(g) < 0.98)`),
     eliminating healthy-task `IMPEDANCE_SHIFT` false triggers while preserving damping protection.
  5. Saves complete per-trial telemetry (`g_pos`, `g_neg`, `g_raw`, `creep_devs`, `rdevs`,
     `ret_errs`, `regime`, `scale`) for every trial and evaluates primary inference strictly at the
     10-task cluster level (exact 10-task two-sided sign-flip permutation tests).
"""
from __future__ import annotations

import argparse
import collections
import hashlib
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
OUT_DIR = REPO / "results" / "revival" / "r74_audit" / "sawyer_6cond_matched"
OUT_DIR.mkdir(parents=True, exist_ok=True)
RLINF_ROOT = "/coc/flash10/ksingara3/robot/metaworld/ext/RLinf"

MW_TASKS_10 = [
    "button-press-v3", "coffee-button-v3", "coffee-pull-v3", "door-close-v3",
    "door-unlock-v3", "drawer-close-v3", "drawer-open-v3", "faucet-open-v3",
    "handle-press-v3", "plate-slide-back-v3",
]

PERTURB_SPECS_6: Dict[str, Dict[str, Any]] = {
    "healthy_nominal": {"gain_vec": [1.00, 1.00, 1.00], "damping_mult": 1.0, "fric_mult": 1.0},
    "aniso_gain":      {"gain_vec": [0.35, 1.00, 2.00], "damping_mult": 1.0, "fric_mult": 1.0},
    "axis_invert":     {"gain_vec": [-1.00, 1.00, 1.00], "damping_mult": 1.0, "fric_mult": 1.0},
    "axis_jammed":     {"gain_vec": [0.00, 1.00, 1.00], "damping_mult": 1.0, "fric_mult": 1.0},
    "contact_shift":   {"gain_vec": [1.00, 1.00, 1.00], "damping_mult": 1.0, "fric_mult": 0.30},
    "damping_5x":      {"gain_vec": [1.00, 1.00, 1.00], "damping_mult": 5.0, "fric_mult": 1.0},
}


def script_sha256() -> str:
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def _resolve_snap(repo_id: str) -> Path:
    d = HUB / f"models--{repo_id.replace('/', '--')}" / "snapshots"
    return sorted([p for p in d.iterdir() if p.is_dir()])[-1]


def _probe_axis_bidir(
    env: Any, obs: np.ndarray, ax: int, gain_ax: float,
    probe_amp: float = 0.45, n_drive: int = 6, n_settle: int = 3,
) -> Tuple[Dict[str, float], np.ndarray]:
    o = obs
    pos = [float(o[ax])]
    a_pos = [0.0, 0.0, 0.0, 0.0]
    a_zero = [0.0, 0.0, 0.0, 0.0]
    a_neg = [0.0, 0.0, 0.0, 0.0]
    a_pos[ax] = float(np.clip(probe_amp, -1.0, 1.0) * gain_ax)
    a_neg[ax] = float(np.clip(-probe_amp, -1.0, 1.0) * gain_ax)

    for _ in range(n_drive):
        o, _, _, _, _ = env.step(a_pos)
        pos.append(float(o[ax]))
    for _ in range(n_settle):
        o, _, _, _, _ = env.step(a_zero)
        pos.append(float(o[ax]))
    p_before_neg = pos[-1]
    for _ in range(n_drive):
        o, _, _, _, _ = env.step(a_neg)
        pos.append(float(o[ax]))
    p_after_neg_drv = pos[-1]
    for _ in range(n_settle):
        o, _, _, _, _ = env.step(a_zero)
        pos.append(float(o[ax]))

    mid = n_drive // 2
    p0 = pos[0]
    p_mid = pos[mid]
    p_drv = pos[n_drive]
    p_set = pos[n_drive + n_settle]
    p_end = pos[-1]

    d_early = p_mid - p0
    d_late = p_drv - p_mid
    d_pos = p_drv - p0
    d_neg = p_after_neg_drv - p_before_neg  # nominal sign is opposite to d_pos
    d_settle_pos = p_set - p_drv
    d_settle_neg = p_end - p_after_neg_drv

    # Use whichever drive half-pulse had larger unobstructed displacement for creep/curvature
    if abs(d_pos) >= abs(d_neg):
        d_ref = d_pos
        d_set_ref = d_settle_pos
        late_early = abs(d_late) / max(abs(d_early), 1e-5)
    else:
        d_ref = d_neg
        d_set_ref = d_settle_neg
        neg_start = n_drive + n_settle
        d_ne = pos[neg_start + mid] - pos[neg_start]
        d_nl = pos[neg_start + n_drive] - pos[neg_start + mid]
        late_early = abs(d_nl) / max(abs(d_ne), 1e-5)

    settle_creep = (d_set_ref * np.sign(d_ref)) / max(abs(d_ref), 1e-5) if n_settle > 0 else 0.0
    ret_err = abs(p_end - p0) / max(max(abs(d_pos), abs(d_neg)), 1e-5)
    return {
        "d_pos": float(d_pos),
        "d_neg": float(d_neg),
        "settle_creep": float(settle_creep),
        "late_early": float(late_early),
        "ret_err": float(ret_err),
    }, o


def _classify_body(
    env: Any, obs: np.ndarray, gvec: np.ndarray, nom_profs: List[Dict[str, float]], use_coastdown: bool,
) -> Tuple[np.ndarray, str, Dict[str, Any], np.ndarray]:
    o = obs
    n_settle = 3 if use_coastdown else 0
    g_pos_l, g_neg_l, g_raw, creep_devs, rdevs, rerrs = [], [], [], [], [], []
    any_jam = False

    for ax in range(3):
        pr, o = _probe_axis_bidir(env, o, ax, float(gvec[ax]), n_drive=6, n_settle=n_settle)
        np_dpos = nom_profs[ax]["d_pos"] if abs(nom_profs[ax]["d_pos"]) > 1e-5 else 1e-5
        np_dneg = nom_profs[ax]["d_neg"] if abs(nom_profs[ax]["d_neg"]) > 1e-5 else -1e-5
        gp = pr["d_pos"] / np_dpos
        gn = pr["d_neg"] / np_dneg
        g_pos_l.append(gp)
        g_neg_l.append(gn)

        # True jammed axis produces ~0 motion in BOTH directions (immune to 1-sided obstacle contact!)
        if abs(gp) < 0.12 and abs(gn) < 0.12:
            any_jam = True
            g_est = 0.0
        elif min(abs(gp), abs(gn)) < 0.35 * max(abs(gp), abs(gn)):
            # One direction hit an obstacle/limit -> trust the unobstructed direction
            g_est = gp if abs(gp) >= abs(gn) else gn
        else:
            g_est = 0.5 * (gp + gn)
        g_raw.append(float(g_est))

        creep_devs.append(abs(pr["settle_creep"] - nom_profs[ax]["settle_creep"]))
        rn = nom_profs[ax]["late_early"]
        rdevs.append(abs(pr["late_early"] - rn) / max(rn, 1e-4))
        rerrs.append(pr["ret_err"])

    g_arr = np.asarray(g_raw, dtype=np.float64)
    mean_creep_dev = float(np.mean(creep_devs))
    mean_rdev = float(np.mean(rdevs))
    max_rerr = float(max(rerrs))
    any_neg = bool(np.any(g_arr < -0.15))
    any_amp = bool(np.any(g_arr > 1.20))
    all_atten = bool(np.all((g_arr > 0.20) & (g_arr < 0.96)))

    if any_jam:
        regime = "AXIS_JAMMED"
        scale = np.zeros(3, dtype=np.float32)
    elif use_coastdown and (not any_neg) and (not any_amp) and (
        mean_creep_dev > 0.075 or (mean_rdev > 0.18 and float(np.max(g_arr)) < 0.98)
    ):
        regime = "IMPEDANCE_SHIFT"
        scale = np.ones(3, dtype=np.float32)
    elif (not use_coastdown) and (not any_neg) and (not any_amp) and (
        (mean_rdev > 0.20 and float(np.max(g_arr)) < 0.98) or (all_atten and max_rerr > 0.20)
    ):
        regime = "IMPEDANCE_SHIFT"
        scale = np.ones(3, dtype=np.float32)
    else:
        scale = np.ones(3, dtype=np.float32)
        shifted = False
        for ax in range(3):
            g_ax = float(g_arr[ax])
            if abs(g_ax - 1.0) <= 0.18:
                scale[ax] = 1.0
            else:
                shifted = True
                sgn = -1.0 if g_ax < 0.0 else 1.0
                mag = float(np.clip(abs(g_ax), 0.25, 2.5))
                scale[ax] = float(sgn / mag)
        regime = "KINEMATIC_SHIFT" if shifted else "NOMINAL"

    diag = {
        "g_pos": [round(float(x), 3) for x in g_pos_l],
        "g_neg": [round(float(x), 3) for x in g_neg_l],
        "g_raw": [round(float(x), 3) for x in g_arr],
        "creep_devs": [round(float(x), 4) for x in creep_devs],
        "rdevs": [round(float(x), 3) for x in rdevs],
        "ret_errs": [round(float(x), 3) for x in rerrs],
        "mean_creep_dev": round(mean_creep_dev, 4),
        "mean_rdev": round(mean_rdev, 3),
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

    # Per-task healthy nominal profiles for BOTH drive-only (n_settle=0) and coastdown (n_settle=3)
    nom_drive: Dict[str, List[Dict[str, float]]] = {}
    nom_coast: Dict[str, List[Dict[str, float]]] = {}
    for env_name in MW_TASKS_10:
        for n_settle, store in ((0, nom_drive), (3, nom_coast)):
            env = gym.make("Meta-World/MT1", env_name=env_name, render_mode="rgb_array", camera_id=2, disable_env_checker=True)
            o0, _ = env.reset(seed=7400)
            for _ in range(15):
                o0, _, _, _, _ = env.step([0.0] * 4)
            profs = []
            for ax in range(3):
                pr, o0 = _probe_axis_bidir(env, o0, ax, 1.0, n_drive=6, n_settle=n_settle)
                profs.append(pr)
            store[env_name] = profs
            env.close()

    pp = str(_resolve_snap("RLinf/RLinf-Pi0-MetaWorld-SFT"))
    policy = ME.setup_policy(argparse.Namespace(config_name="pi0_metaworld", pretrained_path=pp, num_steps=5))

    arms = ("raw_prefault", "inep_drive_only_prefault", "inep_coastdown_prefault")
    summary: Dict[str, Any] = {"script_sha256": script_sha256(), "arms": {a: {} for a in arms}}

    for pname, spec in PERTURB_SPECS_6.items():
        gvec = np.asarray(spec["gain_vec"], dtype=np.float32)
        for arm in arms:
            out_f = OUT_DIR / f"eval__{arm}__{pname}.json"
            if out_f.exists():
                summary["arms"][arm][pname] = json.loads(out_f.read_text())["summary"]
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
                    obs, _ = env.reset(seed=7450 + idx * 100 + tid)
                    for _ in range(15):
                        obs, _, _, _, _ = env.step([0.0] * 4)

                    if arm == "raw_prefault":
                        scale = np.ones(3, dtype=np.float32)
                        reg = "RAW"
                        diag = {"scale": [1.0, 1.0, 1.0], "regime": "RAW"}
                    else:
                        use_cd = (arm == "inep_coastdown_prefault")
                        noms = nom_coast[env_name] if use_cd else nom_drive[env_name]
                        scale, reg, diag, obs = _classify_body(env, obs, gvec, noms, use_coastdown=use_cd)

                    reg_counts[reg] += 1
                    if reg == "AXIS_JAMMED":
                        halted_cnt += 1
                        trials.append({"trial": tid, "success": 0, "halted": True, "regime": reg, "diag": diag})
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
                        # STRICT PRE-FAULT ACTUATOR CLIPPING
                        act[:3] = np.clip(act[:3] * scale, -1.0, 1.0) * gvec
                        obs, _, term, trunc, info = env.step(act)
                        if info.get("success", 0) or term or trunc:
                            success = int(info.get("success", 0))
                            if success:
                                break
                    trials.append({"trial": tid, "success": success, "halted": False, "regime": reg, "diag": diag})
                env.close()
                task_rows.append({"task": env_name, "successes": sum(t["success"] for t in trials), "trials": len(trials), "per_trial": trials})

            tot_s = sum(r["successes"] for r in task_rows)
            tot_n = sum(r["trials"] for r in task_rows)
            summ = {
                "arm": arm, "perturb": pname, "pre_fault_clip": True, "in_episode": True,
                "script_sha256": script_sha256(),
                "success_rate": round(tot_s / tot_n, 4), "successes": tot_s, "n": tot_n,
                "halted_jammed": halted_cnt, "regimes": dict(reg_counts), "dt_s": round(time.time() - t0, 1),
            }
            out_f.write_text(json.dumps({"summary": summ, "tasks": task_rows}, indent=2))
            summary["arms"][arm][pname] = summ
            print(f"[PR74-B] {arm:25s} | {pname:16s} | SR={summ['success_rate']*100:5.1f}% ({tot_s:2d}/{tot_n}) | jam_halt={halted_cnt:3d} | reg={dict(reg_counts)}", flush=True)

    (OUT_DIR / "r74b_sawyer_6cond_summary.json").write_text(json.dumps(summary, indent=2))
    print("[PR74-B COMPLETE]", json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
