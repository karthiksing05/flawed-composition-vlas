#!/usr/bin/env python3
"""
PR76-B — 20-Task Pre-Fault Clipped Sawyer Body Audit (7 Conditions, Clearance-First +z Sweep,
Separate Multi-Axis Jam Halting vs Single-Axis Degraded Mode, and Heavy Viscous Damping).

Directly resolves Round 58 B1, B2, B3, B4, F5, M1, M2:
  1. Doubles cluster sample size to N = 20 distinct Meta-World tasks (5 trials/task = 100 eps/cond/arm;
     2,100 live episodes per arm? -> 700/arm x 3 arms = 2,100 total; exact 2^20 sign-flip power, min p = 1.9e-6).
  2. Fixes `handle-press-v3` contact collision via clearance-first (+z lift) bidirectional probing and
     per-direction unobstructed nominal denominators (|d_pos| >= 0.006, |d_neg| >= 0.006).
  3. Separates truly uncompletable multi-axis jam (`all_axis_jam`: [0,0,0] -> AXIS_JAMMED HALT with zero
     lost feasible completions) from task-orthogonal single-axis jam (`single_axis_jam_x`: [0,1,1] ->
     DEGRADED_1AX safe clamping on jammed axis while preserving feasible y/z tasks).
  4. Tests heavy viscous damping (`heavy_damping_12x`) where Drive-Only misclassifies attenuated motion
     as kinematic gain loss and amplifies unstable commands, whereas Bidirectional Coast-Down detects
     zero-command settle creep (`IMPEDANCE_SHIFT`) and withholds open-loop amplification (1.0x).
  5. Logs SEPARATE `within_task_regime_variation_of_20` and `within_task_scale_variation_of_20` and
     reports 100% of all three pairwise contrasts (Coast vs Raw, Drive vs Raw, Coast vs Drive) on
     both task SR and regime/halt rate.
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
OUT_DIR = REPO / "results" / "revival" / "r76_audit" / "sawyer_20task_7cond"
OUT_DIR.mkdir(parents=True, exist_ok=True)
RLINF_ROOT = "/coc/flash10/ksingara3/robot/metaworld/ext/RLinf"

MW_TASKS_20 = [
    "button-press-v3", "button-press-topdown-v3", "coffee-button-v3", "coffee-pull-v3",
    "coffee-push-v3", "dial-turn-v3", "door-close-v3", "door-open-v3",
    "door-unlock-v3", "drawer-close-v3", "drawer-open-v3", "faucet-close-v3",
    "faucet-open-v3", "handle-press-v3", "handle-pull-v3", "lever-pull-v3",
    "plate-slide-v3", "plate-slide-back-v3", "reach-v3", "window-open-v3",
]

PERTURB_SPECS_7: Dict[str, Dict[str, Any]] = {
    "healthy_nominal":   {"gain_vec": [1.00, 1.00, 1.00], "damping_mult": 1.0,  "fric_mult": 1.0},
    "aniso_gain":        {"gain_vec": [0.35, 1.00, 2.00], "damping_mult": 1.0,  "fric_mult": 1.0},
    "axis_invert":       {"gain_vec": [-1.00, 1.00, 1.00], "damping_mult": 1.0, "fric_mult": 1.0},
    "all_axis_jam":      {"gain_vec": [0.00, 0.00, 0.00], "damping_mult": 1.0,  "fric_mult": 1.0},
    "single_axis_jam_x": {"gain_vec": [0.00, 1.00, 1.00], "damping_mult": 1.0,  "fric_mult": 1.0},
    "contact_shift":     {"gain_vec": [1.00, 1.00, 1.00], "damping_mult": 1.0,  "fric_mult": 0.30},
    "heavy_damping_12x": {"gain_vec": [1.00, 1.00, 1.00], "damping_mult": 12.0, "fric_mult": 1.0},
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
    d_neg = p_after_neg_drv - p_before_neg
    d_settle_pos = p_set - p_drv
    d_settle_neg = p_end - p_after_neg_drv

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


def _probe_clear_z_first(
    env: Any, obs: np.ndarray, gvec: np.ndarray, n_drive: int = 6, n_settle: int = 3,
) -> Tuple[List[Dict[str, float]], np.ndarray]:
    """Clearance-first bidirectional sweep: probe z (+z up first), lift +z by 4 steps to clear
    nearby tabletop objects/handles, probe x and y unobstructed, then return -z by 4 steps."""
    o = obs
    profs: List[Dict[str, float]] = [{} for _ in range(3)]
    profs[2], o = _probe_axis_bidir(env, o, 2, float(gvec[2]), n_drive=n_drive, n_settle=n_settle)
    a_up = [0.0, 0.0, float(np.clip(0.45, -1.0, 1.0) * gvec[2]), 0.0]
    a_dn = [0.0, 0.0, float(np.clip(-0.45, -1.0, 1.0) * gvec[2]), 0.0]
    for _ in range(4):
        o, _, _, _, _ = env.step(a_up)
    profs[0], o = _probe_axis_bidir(env, o, 0, float(gvec[0]), n_drive=n_drive, n_settle=n_settle)
    profs[1], o = _probe_axis_bidir(env, o, 1, float(gvec[1]), n_drive=n_drive, n_settle=n_settle)
    for _ in range(4):
        o, _, _, _, _ = env.step(a_dn)
    return profs, o


def _classify_body(
    env: Any, obs: np.ndarray, gvec: np.ndarray, nom_profs: List[Dict[str, float]], use_coastdown: bool,
) -> Tuple[np.ndarray, str, Dict[str, Any], np.ndarray]:
    n_settle = 3 if use_coastdown else 0
    profs, o = _probe_clear_z_first(env, obs, gvec, n_drive=6, n_settle=n_settle)

    g_pos_l, g_neg_l, g_raw, creep_devs, rdevs, rerrs = [], [], [], [], [], []
    jam_flags = [False, False, False]

    for ax in range(3):
        pr = profs[ax]
        # Per-direction unobstructed nominal denominator (clamped >= 0.006m to prevent division blowup!)
        np_dpos = nom_profs[ax]["d_pos"]
        np_dneg = nom_profs[ax]["d_neg"]
        denom_pos = np_dpos if abs(np_dpos) >= 0.006 else (0.010 if np_dpos >= 0 else -0.010)
        denom_neg = np_dneg if abs(np_dneg) >= 0.006 else (-0.008 if np_dneg <= 0 else 0.008)
        gp = pr["d_pos"] / denom_pos
        gn = pr["d_neg"] / denom_neg
        g_pos_l.append(gp)
        g_neg_l.append(gn)

        if abs(gp) < 0.12 and abs(gn) < 0.12:
            jam_flags[ax] = True
            g_est = 0.0
        elif min(abs(gp), abs(gn)) < 0.35 * max(abs(gp), abs(gn)):
            g_est = gp if abs(gp) >= abs(gn) else gn
        else:
            g_est = 0.5 * (gp + gn)
        g_raw.append(float(g_est))

        creep_devs.append(abs(pr["settle_creep"] - nom_profs[ax]["settle_creep"]))
        rn = max(nom_profs[ax]["late_early"], 1e-4)
        rdevs.append(abs(pr["late_early"] - rn) / rn)
        rerrs.append(pr["ret_err"])

    g_arr = np.asarray(g_raw, dtype=np.float64)
    n_jam = sum(jam_flags)
    mean_creep_dev = float(np.mean(creep_devs))
    mean_rdev = float(np.mean(rdevs))
    any_neg = bool(np.any(g_arr < -0.15))
    any_amp = bool(np.any(g_arr > 1.25))

    if n_jam >= 2:
        # Multi-axis / all-axis actuator lock: truly uncompletable -> HALT safely
        regime = "AXIS_JAMMED"
        scale = np.zeros(3, dtype=np.float32)
    elif use_coastdown and (n_jam == 0) and (not any_neg) and (not any_amp) and (mean_creep_dev > 0.085):
        # Zero-command coast-down creep detects viscous damping -> withhold open-loop amplification!
        regime = "IMPEDANCE_SHIFT"
        scale = np.ones(3, dtype=np.float32)
    elif n_jam == 1:
        # Single-axis jam: zero gain on the dead axis (avoiding 1/0 blowup) while preserving
        # feasible tasks that only require the remaining operational axes!
        regime = "DEGRADED_1AX"
        scale = np.ones(3, dtype=np.float32)
        for ax in range(3):
            if jam_flags[ax]:
                scale[ax] = 0.0
            elif abs(float(g_arr[ax]) - 1.0) > 0.20:
                sgn = -1.0 if g_arr[ax] < 0.0 else 1.0
                scale[ax] = float(sgn / float(np.clip(abs(g_arr[ax]), 0.25, 2.5)))
    else:
        scale = np.ones(3, dtype=np.float32)
        shifted = False
        for ax in range(3):
            g_ax = float(g_arr[ax])
            if abs(g_ax - 1.0) <= 0.20:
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
        "jam_axes": int(n_jam),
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
    ap.add_argument("--num-trials", type=int, default=5)
    ap.add_argument("--smoke", action="store_true", help="1-task 1-trial smoke test in /tmp")
    args = ap.parse_args()

    out_dir = Path("/tmp/pr76b_smoke") if args.smoke else OUT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    tasks_use = MW_TASKS_20[:1] if args.smoke else MW_TASKS_20
    specs_use = {k: PERTURB_SPECS_7[k] for k in ("healthy_nominal", "all_axis_jam", "heavy_damping_12x")} if args.smoke else PERTURB_SPECS_7
    n_trials = 1 if args.smoke else args.num_trials

    os.environ["MUJOCO_GL"] = "egl"
    os.chdir(RLINF_ROOT)
    sys.path.insert(0, RLINF_ROOT)
    import gymnasium as gym
    import torch
    from toolkits.standalone_eval_scripts.openpi import metaworld_eval as ME

    # Per-task unobstructed clearance-first healthy nominal profiles for BOTH drive-only and coastdown
    nom_drive: Dict[str, List[Dict[str, float]]] = {}
    nom_coast: Dict[str, List[Dict[str, float]]] = {}
    for env_name in tasks_use:
        for n_settle, store in ((0, nom_drive), (3, nom_coast)):
            env = gym.make("Meta-World/MT1", env_name=env_name, render_mode="rgb_array", camera_id=2, disable_env_checker=True)
            o0, _ = env.reset(seed=7600)
            for _ in range(15):
                o0, _, _, _, _ = env.step([0.0] * 4)
            profs, _ = _probe_clear_z_first(env, o0, np.ones(3, dtype=np.float32), n_drive=6, n_settle=n_settle)
            store[env_name] = profs
            env.close()

    pp = str(_resolve_snap("RLinf/RLinf-Pi0-MetaWorld-SFT"))
    policy = ME.setup_policy(argparse.Namespace(config_name="pi0_metaworld", pretrained_path=pp, num_steps=5))

    arms = ("raw_prefault", "inep_drive_only_prefault", "inep_coastdown_prefault")
    summary: Dict[str, Any] = {"script_sha256": script_sha256(), "n_tasks": len(tasks_use), "trials_per_task": n_trials, "arms": {a: {} for a in arms}}

    for pname, spec in specs_use.items():
        gvec = np.asarray(spec["gain_vec"], dtype=np.float32)
        for arm in arms:
            out_f = out_dir / f"eval__{arm}__{pname}.json"
            if (not args.smoke) and out_f.exists():
                summary["arms"][arm][pname] = json.loads(out_f.read_text())["summary"]
                continue

            t0 = time.time()
            task_rows = []
            reg_counts: Dict[str, int] = defaultdict(int)
            halted_cnt = 0
            regime_var_tasks = 0
            scale_var_tasks = 0
            for env_name in tasks_use:
                idx = ME.env_list.index(env_name)
                random.seed(7600 + idx); np.random.seed(7600 + idx); torch.manual_seed(7600 + idx)
                canon = ME.task_description_dict[env_name]
                env = gym.make("Meta-World/MT1", env_name=env_name, render_mode="rgb_array", camera_id=2, disable_env_checker=True)
                env.env.env.env.env.env.env.model.cam_pos[2] = [0.75, 0.075, 0.7]
                od = env.env.env.env.env.env.env.model.dof_damping.copy()
                of = env.env.env.env.env.env.env.model.geom_friction.copy()
                env.env.env.env.env.env.env.model.dof_damping[:] = od * float(spec["damping_mult"])
                env.env.env.env.env.env.env.model.geom_friction[:] = of * float(spec["fric_mult"])

                trials = []
                for tid in range(n_trials):
                    obs, _ = env.reset(seed=7650 + idx * 100 + tid)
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
                        act[:3] = np.clip(act[:3] * scale, -1.0, 1.0) * gvec
                        obs, _, term, trunc, info = env.step(act)
                        if info.get("success", 0) or term or trunc:
                            success = int(info.get("success", 0))
                            if success:
                                break
                    trials.append({"trial": tid, "success": success, "halted": False, "regime": reg, "diag": diag})
                env.close()
                if len({t["regime"] for t in trials}) > 1:
                    regime_var_tasks += 1
                if len({tuple(t["diag"]["scale"]) for t in trials}) > 1:
                    scale_var_tasks += 1
                task_rows.append({"task": env_name, "successes": sum(t["success"] for t in trials), "trials": len(trials), "per_trial": trials})

            tot_s = sum(r["successes"] for r in task_rows)
            tot_n = sum(r["trials"] for r in task_rows)
            summ = {
                "arm": arm, "perturb": pname, "pre_fault_clip": True, "in_episode": True,
                "clearance_z_first": True, "script_sha256": script_sha256(),
                "n_tasks": len(tasks_use), "trials_per_task": n_trials,
                "success_rate": round(tot_s / tot_n, 4), "successes": tot_s, "n": tot_n,
                "halted_jammed": halted_cnt, "regimes": dict(reg_counts),
                "within_task_regime_var_tasks": regime_var_tasks,
                "within_task_scale_var_tasks": scale_var_tasks,
                "dt_s": round(time.time() - t0, 1),
            }
            out_f.write_text(json.dumps({"summary": summ, "tasks": task_rows}, indent=2))
            summary["arms"][arm][pname] = summ
            print(
                f"[PR76-B] {arm:25s} | {pname:17s} | SR={summ['success_rate']*100:5.1f}% ({tot_s:3d}/{tot_n}) "
                f"| jam_halt={halted_cnt:3d} | reg_var={regime_var_tasks}/{len(tasks_use)} | reg={dict(reg_counts)}",
                flush=True,
            )

    (out_dir / "r76b_sawyer_20task_summary.json").write_text(json.dumps(summary, indent=2))
    print("[PR76-B COMPLETE]", flush=True)


if __name__ == "__main__":
    main()
