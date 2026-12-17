"""PR42-A: Brand-New Training Seeds ({44, 55, 66}) Bug-Free Continual, Equal-Compute Joint-1x, 9k Joint-3x,
Replay-3x, and Prefix-Free Joint-3x Evaluation (1,200 Live Episodes).

Directly resolves C2 / C3 / M2 / M4:
  - 3 BRAND-NEW training seeds `{44, 55, 66}` (distinct checkpoints AND fresh starts `inits[25..39]`,
    sim_seeds `701/802/903`), enabling both clean new-seed primary tests AND a 6-seed pooled task-level
    analysis with PR41-A's `{11, 22, 33}`!
  - Bug-free base prompt handling (matching PR38-B line 493 verbatim): `[TASK_X]` prefix is applied ONLY
    when `use_taskid_prefix and adapter_key is not None` (never to base LIBERO-Goal tasks A..D!).
  - Registered primary `H-R42A-1`: Equal-compute `L4-Skills (3k, 0-replay)` > `Joint-12 1x (3k)`.
  - Registered primary `H-R42A-2`: Continual `L4-Skills (3k, 0-replay)` > `Replay-3x (9k continual)`.
  - Registered `H-R42A-3`: `L4-Skills (3k)` vs. `Joint-12 3x (9k)` (2-sided + paired TOST ±10 / ±5 pts).
  - Registered `H-R42A-4`: `Joint-12 3x (9k)` > `Joint-12 1x (3k)` compute-scaling lift.
  - Registered `H-R42A-5`: Bug-free base-4 retention (`L4-Skills` vs. `Replay-3x` and `Joint-3x`).
  - Registered `H-R42A-6`: Prefix-free `Joint-12 3x (no-prefix)` vs. prefixed `Joint-12 3x` on same-12.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "experiments"))

from revival_r38_b_12skill_continual import (  # noqa: E402
    BASE_GOAL_TASKS,
    LETTER_BY_TASK,
    ROOM_OF_TASK,
    SAME_ROOM_12_TASKS,
    SKILL_BY_LETTER,
    _encode_png_b64,
    _post_json,
    format_taskid_prompt,
)
from revival_r42_train_fresh_seeds import (  # noqa: E402
    FRESH_SEEDS,
    TRAIN_ARMS,
)

OUT_DIR = REPO / "results" / "revival" / "r42_a_fresh_seeds_continual"
OUT_DIR.mkdir(parents=True, exist_ok=True)

START_CONFIG_42 = {
    44: {"init_offset": 25, "sim_seed": 701},
    55: {"init_offset": 30, "sim_seed": 802},
    66: {"init_offset": 35, "sim_seed": 903},
}


def script_sha256() -> str:
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def run_eval(arm: str, seed: int, vla_port: int, router_port: int) -> None:
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv
    from openpi_client import image_tools
    from openpi_client import websocket_client_policy as wcp
    from revival_r39_c_unified_hybrid_l4 import _quat2axisangle

    assert arm in TRAIN_ARMS
    out_p = OUT_DIR / f"eval_{arm}__s{seed}.json"
    if out_p.exists():
        print(f"[PR42-A EVAL] Skip existing {out_p}", flush=True)
        return

    t0 = time.time()
    cfg = START_CONFIG_42[seed]
    init_offset = int(cfg["init_offset"])
    sim_seed = int(cfg["sim_seed"])
    use_taskid_prefix = arm in ("joint_12_1x_r96", "joint_12_3x_r96", "replay_3x_r96")

    b_goal = benchmark.get_benchmark_dict()["libero_goal"]()
    b_90 = benchmark.get_benchmark_dict()["libero_90"]()
    client = wcp.WebsocketClientPolicy(host="127.0.0.1", port=vla_port)
    router_url = f"http://127.0.0.1:{router_port}/route"

    def _eval_suite(bench, suite_name: str, task_ids: List[int]) -> List[Dict]:
        eps = []
        for tid in task_ids:
            task = bench.get_task(tid)
            bddl = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
            inits = bench.get_task_init_states(tid)
            gt_letter = LETTER_BY_TASK[(suite_name, tid)]
            for k in range(5):
                init_idx = init_offset + k
                env = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=512, camera_widths=512)
                try:
                    env.seed(sim_seed + init_idx)
                    env.reset()
                    obs = env.set_init_state(inits[init_idx % len(inits)])
                    for _ in range(10):
                        obs, _, _, _ = env.step([0.0] * 6 + [-1.0])
                    up_rgb = np.ascontiguousarray(obs["agentview_image"][::-1])
                    r_out = _post_json(router_url, {"user_prompt": task.language, "png_b64": _encode_png_b64(up_rgb)})
                    pred_letter = str(r_out.get("letter", "HALT")).strip().upper()
                    routed_ok = (pred_letter == gt_letter)
                    sk = SKILL_BY_LETTER.get(pred_letter)
                    done = False
                    steps = 0
                    if sk is not None:
                        adapter_key = sk["adapter_key"]
                        # Exact PR38-B line 493: NEVER prefix base tasks (adapter_key is None)!
                        exec_prompt = (
                            format_taskid_prompt(pred_letter, sk["prompt"])
                            if (use_taskid_prefix and adapter_key is not None)
                            else sk["prompt"]
                        )
                        akey_send = adapter_key if adapter_key is not None else "NONE"
                        plan = []
                        for step in range(400):
                            steps = step + 1
                            if not plan:
                                img = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])
                                wimg = np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1])
                                img = image_tools.convert_to_uint8(image_tools.resize_with_pad(img, 224, 224))
                                wimg = image_tools.convert_to_uint8(image_tools.resize_with_pad(wimg, 224, 224))
                                st = np.concatenate((obs["robot0_eef_pos"], _quat2axisangle(obs["robot0_eef_quat"]), obs["robot0_gripper_qpos"]))
                                resp = client.infer({
                                    "observation/image": img,
                                    "observation/wrist_image": wimg,
                                    "observation/state": st,
                                    "prompt": exec_prompt,
                                    "meta/episode_start": (step == 0),
                                    "meta/adapter_key": akey_send,
                                })
                                plan = list(np.asarray(resp["actions"], dtype=np.float64)[:5])
                            obs, _, done, _ = env.step(plan.pop(0).tolist())
                            if done:
                                break
                    eps.append({
                        "suite": suite_name, "task_id": tid, "room": ROOM_OF_TASK.get(tid, "base_goal"),
                        "init_idx": init_idx, "gt_letter": gt_letter, "pred_letter": pred_letter,
                        "routed_ok": bool(routed_ok), "success": bool(done), "steps": int(steps),
                    })
                finally:
                    env.close()
            tk_k = sum(1 for e in eps[-5:] if e["success"])
            tk_r = sum(1 for e in eps[-5:] if e["routed_ok"])
            print(f"  [PR42-A] {arm} s{seed} {suite_name}:{tid} SR={tk_k}/5 route={tk_r}/5", flush=True)
        return eps

    base_eps = _eval_suite(b_goal, "libero_goal", BASE_GOAL_TASKS)
    same12_eps = _eval_suite(b_90, "libero_90", SAME_ROOM_12_TASKS)
    res = {
        "arm": arm, "seed": seed, "init_offset": init_offset, "sim_seed": sim_seed,
        "use_taskid_prefix": bool(use_taskid_prefix),
        "base_k": sum(1 for e in base_eps if e["success"]), "base_n": len(base_eps),
        "base_route_k": sum(1 for e in base_eps if e["routed_ok"]),
        "same12_k": sum(1 for e in same12_eps if e["success"]), "same12_n": len(same12_eps),
        "same12_route_k": sum(1 for e in same12_eps if e["routed_ok"]),
        "base_episodes": base_eps, "same12_episodes": same12_eps,
        "script_sha256": script_sha256(), "elapsed_sec": round(time.time() - t0, 1),
    }
    tmp = out_p.with_suffix(".tmp")
    tmp.write_text(json.dumps(res, indent=2))
    os.replace(tmp, out_p)
    print(f"[PR42-A DONE] {arm} s{seed}: same12={res['same12_k']}/{res['same12_n']} (route {res['same12_route_k']}), base={res['base_k']}/{res['base_n']} ({time.time()-t0:.1f}s)", flush=True)


def _exact_mcnemar(a: List[int], b: List[int], one_sided: bool = False) -> Dict:
    n10 = sum(1 for x, y in zip(a, b) if x == 1 and y == 0)
    n01 = sum(1 for x, y in zip(a, b) if x == 0 and y == 1)
    m = n10 + n01
    if m == 0:
        p = 1.0
    elif one_sided:
        p = sum(math.comb(m, k) for k in range(n01, m + 1)) / (2.0 ** m)
    else:
        lo = min(n10, n01)
        p = min(1.0, 2.0 * sum(math.comb(m, k) for k in range(0, lo + 1)) / (2.0 ** m))
    return {"n": len(a), "a_k": int(sum(a)), "b_k": int(sum(b)), "n10": int(n10), "n01": int(n01), "p_raw": float(p)}


def _paired_tost_eps(a: List[int], b: List[int], delta: float) -> float:
    from scipy import stats
    d = np.asarray(b, dtype=np.float64) - np.asarray(a, dtype=np.float64)
    n = len(d)
    md = float(np.mean(d))
    sd = float(np.std(d, ddof=1))
    if sd < 1e-12:
        return 0.0 if abs(md) < delta else 1.0
    se = sd / math.sqrt(n)
    t_lo = (md + delta) / se
    t_hi = (delta - md) / se
    p_lo = float(1.0 - stats.t.cdf(t_lo, df=n - 1))
    p_hi = float(1.0 - stats.t.cdf(t_hi, df=n - 1))
    return float(max(p_lo, p_hi))


def _task12_perm(eps_a: List[Dict], eps_b: List[Dict], one_sided: bool = False) -> Dict:
    diffs = []
    for tid in SAME_ROOM_12_TASKS:
        va = [int(e["success"]) for e in eps_a if e["task_id"] == tid]
        vb = [int(e["success"]) for e in eps_b if e["task_id"] == tid]
        diffs.append(float(np.mean(vb) - np.mean(va)))
    arr = np.asarray(diffs, dtype=np.float64)
    obs = float(np.mean(arr))
    cnt = 0
    for mask in range(1 << len(arr)):
        signs = np.array([1.0 if (mask >> i) & 1 else -1.0 for i in range(len(arr))])
        val = float(np.mean(arr * signs))
        if one_sided:
            if val >= obs - 1e-12:
                cnt += 1
        else:
            if abs(val) >= abs(obs) - 1e-12:
                cnt += 1
    wins = int(np.sum(arr > 1e-9))
    losses = int(np.sum(arr < -1e-9))
    ties = int(len(arr) - wins - losses)
    # Also task-level paired TOST over 12 tasks
    from scipy import stats
    sd = float(np.std(arr, ddof=1))
    tost10 = 1.0
    tost05 = 1.0
    if sd > 1e-12:
        se = sd / math.sqrt(len(arr))
        for delta, name in ((0.10, "10"), (0.05, "05")):
            p_lo = float(1.0 - stats.t.cdf((obs + delta) / se, df=len(arr) - 1))
            p_hi = float(1.0 - stats.t.cdf((delta - obs) / se, df=len(arr) - 1))
            if name == "10":
                tost10 = max(p_lo, p_hi)
            else:
                tost05 = max(p_lo, p_hi)
    return {
        "mean_diff": round(obs, 4), "wins": wins, "losses": losses, "ties": ties,
        "p_perm": float(cnt / (1 << len(arr))),
        "tost_pm10_task12_p": round(tost10, 4), "tost_pm5_task12_p": round(tost05, 4),
    }


def run_summarize() -> None:
    data: Dict[str, Dict] = {}
    for arm in TRAIN_ARMS:
        s_eps, b_eps = [], []
        per_seed = {}
        for sd in FRESH_SEEDS:
            p = OUT_DIR / f"eval_{arm}__s{sd}.json"
            assert p.exists(), f"Missing {p}"
            d = json.loads(p.read_text())
            s_eps.extend(d["same12_episodes"])
            b_eps.extend(d["base_episodes"])
            per_seed[str(sd)] = {
                "same12_k": d["same12_k"], "base_k": d["base_k"],
                "route_same12": d["same12_route_k"], "route_base": d["base_route_k"],
            }
        data[arm] = {
            "same12_k": sum(int(e["success"]) for e in s_eps), "same12_n": len(s_eps),
            "same12_sr": round(sum(int(e["success"]) for e in s_eps) / len(s_eps), 4),
            "base_k": sum(int(e["success"]) for e in b_eps), "base_n": len(b_eps),
            "base_sr": round(sum(int(e["success"]) for e in b_eps) / len(b_eps), 4),
            "per_seed": per_seed,
            "per_task_k": {str(tid): sum(int(e["success"]) for e in s_eps if e["task_id"] == tid) for tid in SAME_ROOM_12_TASKS},
            "_s_eps": s_eps, "_b_eps": b_eps,
        }

    def _vec(arm: str, key: str) -> List[int]:
        return [int(e["success"]) for e in data[arm][key]]

    contrasts = {
        "H_R42A_1_l4_vs_joint1x_equal_compute": {
            **_exact_mcnemar(_vec("joint_12_1x_r96", "_s_eps"), _vec("l4_skills_r8", "_s_eps"), one_sided=True),
            "task12": _task12_perm(data["joint_12_1x_r96"]["_s_eps"], data["l4_skills_r8"]["_s_eps"], one_sided=True),
        },
        "H_R42A_2_l4_vs_replay3x_continual": {
            **_exact_mcnemar(_vec("replay_3x_r96", "_s_eps"), _vec("l4_skills_r8", "_s_eps"), one_sided=True),
            "task12": _task12_perm(data["replay_3x_r96"]["_s_eps"], data["l4_skills_r8"]["_s_eps"], one_sided=True),
        },
        "H_R42A_3_l4_vs_joint3x_2s_tost": {
            **_exact_mcnemar(_vec("joint_12_3x_r96", "_s_eps"), _vec("l4_skills_r8", "_s_eps"), one_sided=False),
            "tost_pm10_ep_p": round(_paired_tost_eps(_vec("joint_12_3x_r96", "_s_eps"), _vec("l4_skills_r8", "_s_eps"), 0.10), 4),
            "tost_pm5_ep_p": round(_paired_tost_eps(_vec("joint_12_3x_r96", "_s_eps"), _vec("l4_skills_r8", "_s_eps"), 0.05), 4),
            "task12": _task12_perm(data["joint_12_3x_r96"]["_s_eps"], data["l4_skills_r8"]["_s_eps"], one_sided=False),
        },
        "H_R42A_4_joint3x_vs_joint1x_lift": {
            **_exact_mcnemar(_vec("joint_12_1x_r96", "_s_eps"), _vec("joint_12_3x_r96", "_s_eps"), one_sided=True),
            "task12": _task12_perm(data["joint_12_1x_r96"]["_s_eps"], data["joint_12_3x_r96"]["_s_eps"], one_sided=True),
        },
        "H_R42A_5a_l4_vs_replay3x_base_clean": _exact_mcnemar(_vec("replay_3x_r96", "_b_eps"), _vec("l4_skills_r8", "_b_eps"), one_sided=False),
        "H_R42A_5b_l4_vs_joint3x_base_clean": _exact_mcnemar(_vec("joint_12_3x_r96", "_b_eps"), _vec("l4_skills_r8", "_b_eps"), one_sided=False),
        "H_R42A_6_noprefix_vs_prefixed_joint3x": {
            **_exact_mcnemar(_vec("joint_12_3x_r96", "_s_eps"), _vec("joint_12_3x_noprefix_r96", "_s_eps"), one_sided=False),
            "task12": _task12_perm(data["joint_12_3x_r96"]["_s_eps"], data["joint_12_3x_noprefix_r96"]["_s_eps"], one_sided=False),
        },
    }

    # Pooled 6-seed fresh-start analysis combining PR41-A (s11,22,33) + PR42-A (s44,55,66) on inits[25..39]
    pr41_dir = REPO / "results" / "revival" / "r41_a_joint3x_fresh"
    pooled_6s = {}
    if all((pr41_dir / f"eval_{a}__s{sd}.json").exists() for a in ("l4_skills_r8", "replay_3x_r96", "joint_12_1x_r96", "joint_12_3x_r96") for sd in (11, 22, 33)):
        p_eps = {}
        for a in ("l4_skills_r8", "replay_3x_r96", "joint_12_1x_r96", "joint_12_3x_r96"):
            lst = []
            for sd in (11, 22, 33):
                d41 = json.loads((pr41_dir / f"eval_{a}__s{sd}.json").read_text())
                lst.extend(d41.get("same12_episodes", d41.get("same12_eps", [])))
            lst.extend(data[a]["_s_eps"])
            p_eps[a] = lst
        for name, a_arm, b_arm, osd in [
            ("pooled6s_l4_vs_joint1x", "joint_12_1x_r96", "l4_skills_r8", True),
            ("pooled6s_l4_vs_replay3x", "replay_3x_r96", "l4_skills_r8", True),
            ("pooled6s_l4_vs_joint3x", "joint_12_3x_r96", "l4_skills_r8", False),
            ("pooled6s_joint3x_vs_joint1x", "joint_12_1x_r96", "joint_12_3x_r96", True),
        ]:
            va = [int(e["success"]) for e in p_eps[a_arm]]
            vb = [int(e["success"]) for e in p_eps[b_arm]]
            pooled_6s[name] = {
                **_exact_mcnemar(va, vb, one_sided=osd),
                "tost_pm10_ep_p": round(_paired_tost_eps(va, vb, 0.10), 4),
                "tost_pm5_ep_p": round(_paired_tost_eps(va, vb, 0.05), 4),
                "task12": _task12_perm(p_eps[a_arm], p_eps[b_arm], one_sided=osd),
            }

    out = {
        "arms": {a: {k: v for k, v in d.items() if not k.startswith("_")} for a, d in data.items()},
        "contrasts": contrasts,
        "pooled_6seed_fresh": pooled_6s,
        "script_sha256": script_sha256(),
    }
    sp = OUT_DIR / "pr42_a_summary.json"
    sp.write_text(json.dumps(out, indent=2))
    print(f"[PR42-A SUMMARY] Wrote {sp}", flush=True)
    for a, d in out["arms"].items():
        print(f"  {a:28s}: same12={d['same12_k']:3d}/{d['same12_n']} ({d['same12_sr']*100:5.1f}%) | base={d['base_k']:2d}/{d['base_n']} ({d['base_sr']*100:5.1f}%)", flush=True)
    for k, v in contrasts.items():
        print(f"  {k:40s}: {v['a_k']} vs {v['b_k']} (p_raw={v['p_raw']:.4g})", flush=True)
    for k, v in pooled_6s.items():
        print(f"  {k:40s}: {v['a_k']} vs {v['b_k']} (p_raw={v['p_raw']:.4g}, tk12={v['task12']['p_perm']:.4g})", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["eval", "summarize"])
    ap.add_argument("--arm", choices=list(TRAIN_ARMS))
    ap.add_argument("--seed", type=int)
    ap.add_argument("--vla-port", type=int, default=16100)
    ap.add_argument("--router-port", type=int, default=16500)
    args = ap.parse_args()
    if args.stage == "eval":
        run_eval(args.arm, args.seed, args.vla_port, args.router_port)
    else:
        run_summarize()


if __name__ == "__main__":
    main()

