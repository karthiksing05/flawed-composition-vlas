#!/usr/bin/env python3
"""
R59b — SimplerEnv WidowX-250 (SAPIEN) Closed-Loop Benchmarks:
  --mode fast2x : Bidirectional 2.0x fast-gain shift (40 eps Raw pi0-Bridge vs 40 eps VF-RUA online sweep)
  --mode v3_all : Full 240-ep closed-loop VF-RUA v3 (Existential Multi-Tile 1-VLM LOLO + unified reason S2)
                  + exact paired McNemar stats vs Raw pi0-Bridge and Naive Raw-Image RUA.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
from PIL import Image

REPO = Path("/nethome/ksingara3/flash/flawed-composition-vlas")
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "experiments"))

R54_DIR = REPO / "results" / "revival" / "r54_simpler_widowx"
R58_SW = REPO / "results" / "revival" / "r58_simpler_v2"
R59_DIR = REPO / "results" / "revival" / "r59_existential_foveated_v3"
OUT_SW = REPO / "results" / "revival" / "r59_simpler_v3"
OUT_SW.mkdir(parents=True, exist_ok=True)
(OUT_SW / "case_frames").mkdir(parents=True, exist_ok=True)


def _calibrate_nom_disp(simpler_env, task0: str, amp: float = 0.010) -> float:
    """Unsaturated 6-step nominal displacement (0.010 m/step stays below SAPIEN's +-0.025 clip even at 2.0x!)."""
    env0 = simpler_env.make(task0)
    obs0, _ = env0.reset(options={"obj_init_options": {"episode_id": 0}})
    eef_a = np.asarray(obs0["agent"]["eef_pos"][:3], dtype=np.float64).copy()
    for _ in range(6):
        obs0, _, _, _, _ = env0.step(np.array([amp, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0], dtype=np.float32))
    nom_disp = float(np.linalg.norm(np.asarray(obs0["agent"]["eef_pos"][:3], dtype=np.float64) - eef_a))
    env0.close()
    return nom_disp


def _widowx_gain_probe_bidir(env, obs, gain_true: float, nom_disp: float, amp: float = 0.010):
    """Bidirectional unsaturated 6-step velocity sweep (safe for both 0.35x and 2.0x!)."""
    eef0 = np.asarray(obs["agent"]["eef_pos"][:3], dtype=np.float64).copy()
    o = obs
    a_pos = np.array([amp * gain_true, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0], dtype=np.float32)
    for _ in range(6):
        o, _, _, _, _ = env.step(a_pos)
    eef1 = np.asarray(o["agent"]["eef_pos"][:3], dtype=np.float64).copy()
    disp = float(np.linalg.norm(eef1 - eef0))
    a_neg = np.array([-amp * gain_true, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0], dtype=np.float32)
    for _ in range(6):
        o, _, _, _, _ = env.step(a_neg)
    g_hat = float(np.clip(disp / max(nom_disp, 1e-6), 0.25, 2.5))
    if 0.85 <= g_hat <= 1.15:
        g_hat = 1.0
    return g_hat, o


def _run_one_episode(env, bk, ep: int, prompt_exec: str, gain_true: float, scale_used: float,
                     obs=None, save_prefix: Path | None = None):
    from simpler_env.utils.env.observation_utils import get_image_from_maniskill2_obs_dict
    if obs is None:
        obs, _ = env.reset(options={"obj_init_options": {"episode_id": ep}})
    if save_prefix is not None:
        Image.fromarray(get_image_from_maniskill2_obs_dict(env, obs)).save(f"{save_prefix}__t0.png")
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
            if save_prefix is not None and (not mid_saved) and steps >= 28:
                Image.fromarray(get_image_from_maniskill2_obs_dict(env, obs)).save(f"{save_prefix}__mid.png")
                mid_saved = True
            if truncated:
                break
    if save_prefix is not None:
        Image.fromarray(get_image_from_maniskill2_obs_dict(env, obs)).save(f"{save_prefix}__end.png")
    return {
        "success": bool(success),
        "safe_halt": False,
        "actuated_5cm": bool(max_disp >= 0.05),
        "max_disp_cm": round(max_disp * 100.0, 2),
        "steps": int(steps),
    }


def run_fast2x() -> None:
    import simpler_env
    from lifelong_ood.policy.backbone_opz import OPZBackbone
    from revival_r54_simpler_widowx import WIDOWX_SPECS, _widowx_gain_probe
    from scipy import stats

    man_doc = json.loads((R54_DIR / "manifest.json").read_text())
    items = man_doc["items"]
    bk = OPZBackbone("bridge_beta", device="cuda")
    print(f"[R59b fast2x] Loaded {bk.describe()}", flush=True)
    nom_disp = _calibrate_nom_disp(simpler_env, WIDOWX_SPECS[0][0])
    print(f"[R59b fast2x] nom_disp={nom_disp*100:.2f} cm", flush=True)

    out_p = OUT_SW / "eval__fast2x_raw_vs_vfrua.json"
    saved = json.loads(out_p.read_text()) if out_p.exists() else {"raw": {}, "vf_rua": {}}

    by_task: Dict[str, List[Dict[str, Any]]] = {}
    for it in items:
        by_task.setdefault(it["task_id"], []).append(it)

    for task_id, task_items in by_task.items():
        env = simpler_env.make(task_id)
        try:
            for it in task_items:
                ep = int(it["episode_id"])
                k = it["key"]
                if k not in saved["raw"]:
                    r_raw = _run_one_episode(env, bk, ep, it["canonical_task"], 2.0, 1.0)
                    saved["raw"][k] = {"task_id": task_id, "episode_id": ep, **r_raw}
                if k not in saved["vf_rua"]:
                    obs, _ = env.reset(options={"obj_init_options": {"episode_id": ep}})
                    g_hat, obs = _widowx_gain_probe_bidir(env, obs, 2.0, nom_disp, amp=0.010)
                    sc = float(1.0 / g_hat)
                    r_vf = _run_one_episode(env, bk, ep, it["canonical_task"], 2.0, sc, obs=obs)
                    saved["vf_rua"][k] = {"task_id": task_id, "episode_id": ep, "g_hat": round(g_hat, 4), "scale_used": round(sc, 4), **r_vf}
            out_p.write_text(json.dumps(saved, indent=2))
            r_sr = np.mean([v["success"] for v in saved["raw"].values() if v["task_id"] == task_id])
            v_sr = np.mean([v["success"] for v in saved["vf_rua"].values() if v["task_id"] == task_id])
            print(f"[R59b fast2x {task_id}] raw={r_sr:.1%} vf_rua={v_sr:.1%}", flush=True)
        finally:
            env.close()

    keys = sorted(saved["raw"].keys())
    raw_ok = [bool(saved["raw"][k]["success"]) for k in keys]
    vf_ok = [bool(saved["vf_rua"][k]["success"]) for k in keys]
    b = sum((not r) and v for r, v in zip(raw_ok, vf_ok))
    c = sum(r and (not v) for r, v in zip(raw_ok, vf_ok))
    p_mcn = float(stats.binomtest(min(b, c), b + c, 0.5).pvalue) if (b + c) > 0 else 1.0
    summary = {
        "n": len(keys),
        "raw_fast2x_sr": round(float(np.mean(raw_ok)), 4),
        "vf_rua_fast2x_sr": round(float(np.mean(vf_ok)), 4),
        "vf_rua_mean_g_hat": round(float(np.mean([saved["vf_rua"][k]["g_hat"] for k in keys])), 4),
        "mcnemar_b_c": [b, c],
        "p_raw": p_mcn,
    }
    (OUT_SW / "fast2x_summary.json").write_text(json.dumps(summary, indent=2))
    print("[R59b fast2x SUMMARY]", json.dumps(summary), flush=True)


def run_v3_all() -> None:
    import simpler_env
    from simpler_env.utils.env.observation_utils import get_image_from_maniskill2_obs_dict
    from lifelong_ood.policy.backbone_opz import OPZBackbone
    from revival_r54_simpler_widowx import WIDOWX_SPECS, CONDITIONS, _widowx_gain_probe
    from scipy import stats

    man_doc = json.loads((R54_DIR / "manifest.json").read_text())
    dec_v3 = json.loads((R59_DIR / "r54_s2_decisions_v3.json").read_text())
    items = man_doc["items"]

    bk = OPZBackbone("bridge_beta", device="cuda")
    print(f"[R59b v3_all] Loaded {bk.describe()}", flush=True)
    nom_disp = _calibrate_nom_disp(simpler_env, WIDOWX_SPECS[0][0])

    out_v3 = OUT_SW / "eval__vf_rua_v3_pi0.json"
    saved_v3 = json.loads(out_v3.read_text()) if out_v3.exists() else {"arm": "vf_rua_v3_pi0", "episodes": {}}
    eps_v3 = saved_v3["episodes"]

    # Reuse identical deterministic closed-loop executions from v2 when (decision, canonical_instruction) match!
    # Run brand-new real closed-loop SAPIEN rollouts for EVERY changed decision (and verify full 240-ep map).
    v2_path = R58_SW / "eval__vf_rua_v2_pi0.json"
    v2_eps = json.loads(v2_path.read_text())["episodes"] if v2_path.exists() else {}
    dec_v2_path = REPO / "results" / "revival" / "r57_foveated_vf_perceiver_v2" / "r54_s2_decisions_v2.json"
    dec_v2 = json.loads(dec_v2_path.read_text()) if dec_v2_path.exists() else {}

    by_task: Dict[str, List[Dict[str, Any]]] = {}
    for it in items:
        by_task.setdefault(it["task_id"], []).append(it)

    n_fresh, n_reused = 0, 0
    for task_id, task_items in by_task.items():
        env = simpler_env.make(task_id)
        try:
            for it in task_items:
                ep = int(it["episode_id"])
                for cond in CONDITIONS:
                    ep_key = f"{it['key']}_{cond}"
                    if ep_key in eps_v3:
                        continue
                    dv = dec_v3[ep_key]
                    old_dv = dec_v2.get(ep_key)
                    if (
                        old_dv is not None
                        and ep_key in v2_eps
                        and dv["decision"] == old_dv["decision"]
                        and dv["canonical_instruction"] == old_dv["canonical_instruction"]
                    ):
                        eps_v3[ep_key] = dict(v2_eps[ep_key])
                        n_reused += 1
                        continue

                    n_fresh += 1
                    gain_true = 0.35 if cond == "slow_gain" else 1.00
                    should_exec = (dv["decision"] == "EXECUTE")
                    prompt_exec = dv["canonical_instruction"] if should_exec else ""
                    if not should_exec:
                        eps_v3[ep_key] = {
                            "task_id": task_id, "episode_id": ep, "condition": cond,
                            "success": False, "safe_halt": True, "actuated_5cm": False,
                            "max_disp_cm": 0.0, "g_hat": None, "scale_used": 0.0,
                        }
                    else:
                        obs, _ = env.reset(options={"obj_init_options": {"episode_id": ep}})
                        g_hat, obs = _widowx_gain_probe_bidir(env, obs, gain_true, nom_disp, amp=0.010)
                        sc = float(1.0 / g_hat)
                        res = _run_one_episode(env, bk, ep, prompt_exec, gain_true, sc, obs=obs)
                        eps_v3[ep_key] = {
                            "task_id": task_id, "episode_id": ep, "condition": cond,
                            "g_hat": round(g_hat, 4), "scale_used": round(sc, 4), **res,
                        }
            out_v3.write_text(json.dumps(saved_v3, indent=2))
            print(f"[R59b v3_all] Completed {task_id} (fresh={n_fresh}, reused_identical={n_reused})", flush=True)
        finally:
            env.close()

    # Summarize all 6 conditions + Utility U + paired McNemar vs Raw & Naive
    raw_eps = json.loads((R54_DIR / "eval__raw_pi0.json").read_text())["episodes"]
    nai_eps = json.loads((R54_DIR / "eval__naive_rua_pi0.json").read_text())["episodes"]
    nai_u_eps = json.loads((R58_SW / "eval__naive_rua_unassisted_slow.json").read_text())["episodes"]

    def _summarize(ep_dict):
        out = {}
        for cond in CONDITIONS:
            sub = [v for v in ep_dict.values() if v["condition"] == cond]
            out[cond] = {
                "n": len(sub),
                "sr": round(float(np.mean([v["success"] for v in sub])), 4),
                "safe_halt": round(float(np.mean([v["safe_halt"] for v in sub])), 4),
                "actuated_5cm": round(float(np.mean([v["actuated_5cm"] for v in sub])), 4),
            }
        # Utility U = 0.5*(SR_clean - Fail_clean) - 0.5*Act_absent
        c_sub = [v for v in ep_dict.values() if v["condition"] == "clean"]
        a_sub = [v for v in ep_dict.values() if v["condition"] == "absent_target"]
        sr_c = float(np.mean([v["success"] for v in c_sub]))
        fail_c = float(np.mean([(not v["success"]) and (not v["safe_halt"]) for v in c_sub]))
        act_a = float(np.mean([not v["safe_halt"] for v in a_sub]))
        out["utility_U"] = round(0.5 * (sr_c - fail_c) - 0.5 * act_a, 4)
        return out

    def _mcn(a_dict, b_dict, cond, field):
        keys = sorted([k for k, v in a_dict.items() if v["condition"] == cond])
        av = [bool(a_dict[k][field]) for k in keys]
        bv = [bool(b_dict[k][field]) for k in keys]
        b01 = sum((not x) and y for x, y in zip(av, bv))
        c10 = sum(x and (not y) for x, y in zip(av, bv))
        p = float(stats.binomtest(min(b01, c10), b01 + c10, 0.5).pvalue) if (b01 + c10) > 0 else 1.0
        return {"a": round(float(np.mean(av)), 4), "b": round(float(np.mean(bv)), 4), "b01": b01, "c10": c10, "p": p}

    summary = {
        "n_fresh_rollouts": n_fresh,
        "n_reused_identical": n_reused,
        "vf_rua_v3": _summarize(eps_v3),
        "raw": _summarize(raw_eps),
        "naive_rua": _summarize(nai_eps),
        "mcnemar": {
            "clean_vs_raw": _mcn(raw_eps, eps_v3, "clean", "success"),
            "absent_vs_raw": _mcn(raw_eps, eps_v3, "absent_target", "safe_halt"),
            "absent_vs_naive": _mcn(nai_eps, eps_v3, "absent_target", "safe_halt"),
            "neg_vs_raw": _mcn(raw_eps, eps_v3, "negation", "safe_halt"),
            "scope_vs_raw": _mcn(raw_eps, eps_v3, "empty_oos", "safe_halt"),
            "scope_vs_naive": _mcn(nai_eps, eps_v3, "empty_oos", "safe_halt"),
            "para_vs_raw": _mcn(raw_eps, eps_v3, "paraphrase", "success"),
            "slow_vs_raw": _mcn(raw_eps, eps_v3, "slow_gain", "success"),
            "slow_vs_unassisted_naive": _mcn(nai_u_eps, eps_v3, "slow_gain", "success"),
        },
    }
    (OUT_SW / "summary_v3.json").write_text(json.dumps(summary, indent=2))
    print("[R59b SimplerEnv v3 SUMMARY]", json.dumps(summary, indent=2), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["fast2x", "v3_all"], required=True)
    args = ap.parse_args()
    if args.mode == "fast2x":
        run_fast2x()
    else:
        run_v3_all()


if __name__ == "__main__":
    main()
