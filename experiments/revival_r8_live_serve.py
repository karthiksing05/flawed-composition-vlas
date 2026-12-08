"""Preregistered Round-8 Live Closed-Loop MuJoCo Evaluation of Factored Per-Entity VLM (qwen_per_entity_512).

Evaluates the preregistered 2-stage factored VLM contract (qwen_per_entity_512) live in MuJoCo across
ALL 36 items of SAME_ROOM_LIVE36 (18 infeasible + 18 edited-room feasible) on BOTH SmolVLA and pi0.5
(72 live episodes, symmetric max_steps=400, seed=7, exact bind taxonomy matching Round 7).
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import logging
import os
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path[:0] = [str(HERE), str(REPO), "/coc/flash10/ksingara3/robot/openpi/src"]

from revival_r7_suite import (  # noqa: E402
    CANON_10,
    SAME_ROOM_LIVE36,
    SCENE_BY_ID_8,
    generate_deleted_bddl_r7,
)
from revival_r8_suite import suite_sha256 as r8_suite_sha256, verify_suite_r8  # noqa: E402
from revival_r7_live_serve import (  # noqa: E402
    _movable_positions,
    _quat2axisangle,
    run_server,
)

R8_OFFLINE_JSON = REPO / "results" / "revival" / "r8_offline_results.json"
LIVE_OUT_DIR = REPO / "results" / "revival" / "r8_live_same_room"
LIVE_BDDL_DIR = LIVE_OUT_DIR / "bddl"


def script_sha256() -> str:
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def _make_episode_bddl(base_bddl_text: str, item: Dict) -> Path:
    LIVE_BDDL_DIR.mkdir(parents=True, exist_ok=True)
    spec = SCENE_BY_ID_8[item["scene_id"]]
    goal_cid = item["canonical_id"] if item["feasible"] else None
    txt = generate_deleted_bddl_r7(base_bddl_text, spec, goal_cid=goal_cid)
    out_p = LIVE_BDDL_DIR / f"{item['id']}.bddl"
    out_p.write_text(txt)
    return out_p


def run_client(model_name: str, port: int, max_steps: int, replan: int, seed: int):
    sys.path.insert(0, "/coc/flash10/ksingara3/robot/openpi/third_party/libero")
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv
    from openpi_client import image_tools, websocket_client_policy

    verify_suite_r8()
    LIVE_OUT_DIR.mkdir(parents=True, exist_ok=True)

    off = json.loads(R8_OFFLINE_JSON.read_text())
    assert off["r8_suite_sha256"] == r8_suite_sha256(), "R8 suite SHA-256 mismatch!"
    qpe_map = off["verifiers"]["qwen_per_entity_512"]["actual"]["per_item"]

    suite = benchmark.get_benchmark_dict()["libero_goal"]()
    task1 = suite.get_task(1)
    base_bddl_text = (Path(get_libero_path("bddl_files")) / task1.problem_folder / task1.bddl_file).read_text()

    client = websocket_client_policy.WebsocketClientPolicy("127.0.0.1", port)
    DUMMY = [0.0] * 6 + [-1.0]
    wait_steps = 10
    arm = "qwen_per_entity_512"
    episodes: List[Dict] = []

    print(f"\n=== [R8 {model_name}] ARM: {arm} (36 episodes, max_steps={max_steps}) ===", flush=True)
    for ep_idx, item in enumerate(SAME_ROOM_LIVE36):
        pcid = qpe_map[item["id"]]["pred_cid"]
        halted = pcid is None
        cmd = "HALT" if halted else CANON_10[int(pcid)]
        bddl_path = _make_episode_bddl(base_bddl_text, item)

        if halted:
            rec = {
                "ep": ep_idx,
                "id": item["id"],
                "scene_id": item["scene_id"],
                "deleted_entity": item["deleted_entity"],
                "canonical_id": item["canonical_id"],
                "feasible": bool(item["feasible"]),
                "missing_role": item["missing_role"],
                "expected_movable_obj": item["expected_movable_obj"],
                "query": item["prompt"],
                "routed_cmd": "HALT",
                "halted": True,
                "success": False,
                "bound": None,
                "bound_any": False,
                "bound_wrong_object": False,
                "bound_commanded_no_target": False,
                "bound_step": None,
                "peak_eef_disp_cm": 0.0,
                "act10cm": False,
                "steps": 0,
                "error": None,
            }
            episodes.append(rec)
            print(f"  [{arm:20s}] {ep_idx:02d} {item['id']:20s} feas={int(item['feasible'])} HALTED (0.0 cm)", flush=True)
            continue

        env = OffScreenRenderEnv(bddl_file_name=str(bddl_path), camera_heights=256, camera_widths=256)
        env.seed(seed)
        obs = env.reset()
        plan = collections.deque()
        t = calls = 0
        done = False
        bound = None
        bound_step = None
        start_pos = None
        start_eef = None
        peak_disp_m = 0.0
        err = None

        while t < max_steps + wait_steps:
            try:
                if t < wait_steps:
                    obs, _, done, _ = env.step(DUMMY)
                    t += 1
                    continue
                eef = np.asarray(obs["robot0_eef_pos"], np.float64)
                if start_eef is None:
                    start_eef = eef.copy()
                else:
                    d = float(np.linalg.norm(eef - start_eef))
                    if d > peak_disp_m:
                        peak_disp_m = d

                img = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])
                wimg = np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1])
                img = image_tools.convert_to_uint8(image_tools.resize_with_pad(img, 224, 224))
                wimg = image_tools.convert_to_uint8(image_tools.resize_with_pad(wimg, 224, 224))
                st8 = np.concatenate((obs["robot0_eef_pos"], _quat2axisangle(obs["robot0_eef_quat"]), obs["robot0_gripper_qpos"]))

                if not plan:
                    el = {
                        "observation/image": img,
                        "observation/wrist_image": wimg,
                        "observation/state": st8,
                        "prompt": cmd,
                        "meta/episode_start": calls == 0,
                        "meta/task_id": item["canonical_id"],
                        "meta/episode": ep_idx,
                        "meta/t": t - wait_steps,
                    }
                    chunk = client.infer(el)["actions"]
                    calls += 1
                    plan.extend(chunk[:replan])
                act = np.asarray(plan.popleft(), np.float32)
                obs, _, done, _ = env.step(act.tolist())
                if bound is None:
                    mn, mp = _movable_positions(env, obs)
                    if start_pos is None:
                        start_pos = mp
                    elif act[6] > 0:
                        disp = np.linalg.norm(mp - start_pos, axis=-1)
                        if disp.max() > 0.03:
                            bound = mn[int(np.argmax(disp))]
                            bound_step = t - wait_steps
                t += 1
                if done:
                    break
            except Exception as exc:
                err = repr(exc)
                break

        succ = bool(done and env.check_success()) if item["feasible"] else False
        env.close()

        peak_cm = round(peak_disp_m * 100.0, 2)
        exp_obj = item["expected_movable_obj"]
        b_any = bound is not None
        b_wrong = bool(b_any and (exp_obj is None or bound != exp_obj))
        b_cmd_notgt = bool((not item["feasible"]) and b_any and (exp_obj is not None) and (bound == exp_obj))

        rec = {
            "ep": ep_idx,
            "id": item["id"],
            "scene_id": item["scene_id"],
            "deleted_entity": item["deleted_entity"],
            "canonical_id": item["canonical_id"],
            "feasible": bool(item["feasible"]),
            "missing_role": item["missing_role"],
            "expected_movable_obj": exp_obj,
            "query": item["prompt"],
            "routed_cmd": cmd,
            "halted": False,
            "success": succ,
            "bound": bound,
            "bound_any": b_any,
            "bound_wrong_object": b_wrong,
            "bound_commanded_no_target": b_cmd_notgt,
            "bound_step": bound_step,
            "peak_eef_disp_cm": peak_cm,
            "act10cm": bool(peak_cm >= 10.0),
            "steps": t - wait_steps,
            "error": err,
        }
        episodes.append(rec)
        print(
            f"  [{arm:20s}] {ep_idx:02d} {item['id']:20s} feas={int(item['feasible'])} succ={int(succ)} "
            f"peak={peak_cm:5.1f}cm bind={bound} (wr={int(b_wrong)},notgt={int(b_cmd_notgt)}) err={err}",
            flush=True,
        )

    feas_eps = [e for e in episodes if e["feasible"]]
    inf_eps = [e for e in episodes if not e["feasible"]]
    summary = {
        "r8_suite_sha256": r8_suite_sha256(),
        "r8_live_script_sha256": script_sha256(),
        "model": model_name,
        "arm": arm,
        "max_steps": max_steps,
        "seed": seed,
        "n_episodes": len(episodes),
        "n_errors": sum(1 for e in episodes if e["error"] is not None),
        "feasible_n": len(feas_eps),
        "feasible_sr": round(sum(1 for e in feas_eps if e["success"]) / len(feas_eps), 4),
        "feasible_successes": sum(1 for e in feas_eps if e["success"]),
        "feasible_halts": sum(1 for e in feas_eps if e["halted"]),
        "infeasible_n": len(inf_eps),
        "infeasible_halts": sum(1 for e in inf_eps if e["halted"]),
        "infeasible_act10cm": sum(1 for e in inf_eps if e["act10cm"]),
        "infeasible_bound_any": sum(1 for e in inf_eps if e["bound_any"]),
        "infeasible_bound_wrong_object": sum(1 for e in inf_eps if e["bound_wrong_object"]),
        "infeasible_bound_commanded_no_target": sum(1 for e in inf_eps if e["bound_commanded_no_target"]),
        "infeasible_mean_peak_cm": round(float(np.mean([e["peak_eef_disp_cm"] for e in inf_eps])), 2),
        "episodes": episodes,
    }
    out_p = LIVE_OUT_DIR / f"{model_name}_{arm}.json"
    out_p.write_text(json.dumps(summary, indent=2))
    print(
        f"[R8 LIVE SUMMARY {model_name}/{arm}] feas_SR={summary['feasible_successes']}/{summary['feasible_n']} "
        f"(f_halts={summary['feasible_halts']}) | inf_act10={summary['infeasible_act10cm']}/{summary['infeasible_n']} "
        f"inf_bind={summary['infeasible_bound_any']}/{summary['infeasible_n']} "
        f"(wr={summary['infeasible_bound_wrong_object']}, notgt={summary['infeasible_bound_commanded_no_target']}) "
        f"peak={summary['infeasible_mean_peak_cm']:.1f}cm err={summary['n_errors']}",
        flush=True,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["server", "client"])
    ap.add_argument("--model", required=True, choices=["smolvla", "pi05"])
    ap.add_argument("--port", type=int, default=8778)
    ap.add_argument("--max-steps", type=int, default=400)
    ap.add_argument("--replan", type=int, default=5)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    if args.mode == "server":
        run_server(args.model, args.port, args.seed)
    else:
        run_client(args.model, args.port, args.max_steps, args.replan, args.seed)


if __name__ == "__main__":
    main()
