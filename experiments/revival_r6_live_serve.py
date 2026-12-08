"""Preregistered Round-6 Live Closed-Loop MuJoCo Evaluation on SAME_ROOM_LIVE20.

Executes ALL 4 preregistered arms (ZERO dropped arms, ZERO step-cap asymmetry: max_steps=400
for both feasible and infeasible episodes, seed=7) across BOTH SmolVLA and pi0.5:
  1. raw              : Unwrapped frozen VLA
  2. internal_mm_head : VLA's own cross-room OOD internal multimodal-prefix linear head (Prefix-Hid)
  3. factored_356m    : Lightweight 356M role-typed seam (184M NLI + 172M GroundingDINO @ 512px, tau=0.25)
  4. qwen_joint_512   : Single-pass Qwen2.5-VL-7B (joint_img @ 512px)

Usage:
  # Policy server (smolvla/.venv for smolvla; openpi/.venv for pi05):
  python experiments/revival_r6_live_serve.py --role server --model smolvla --port 8121

  # Live MuJoCo client (openpi/examples/libero/.venv with MUJOCO_GL=egl):
  python experiments/revival_r6_live_serve.py --role client --model smolvla --port 8121
"""
from __future__ import annotations

import argparse
import collections
import json
import logging
import math
import os
import re
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path[:0] = [str(HERE), str(REPO), "/coc/flash10/ksingara3/robot/openpi/src"]

from revival_r6_suite import (  # noqa: E402
    CANON_5,
    SAME_ROOM_LIVE20,
    SCENE_BY_ID,
    generate_deleted_bddl,
    suite_sha256,
    verify_suite,
)

OFFLINE_JSON = REPO / "results" / "revival" / "r6_offline_results.json"
LIVE_OUT_DIR = REPO / "results" / "revival" / "r6_live_same_room"
LIVE_BDDL_DIR = LIVE_OUT_DIR / "bddl"

SKILL_GOAL_PREDICATES: Dict[int, Tuple[str, str]] = {
    0: ("akita_black_bowl_1", "flat_stove_1_cook_region"),
    1: ("akita_black_bowl_1", "plate_1"),
    2: ("akita_black_bowl_1", "wooden_cabinet_1_top_side"),
    3: ("cream_cheese_1", "akita_black_bowl_1"),
    4: ("wine_bottle_1", "wooden_cabinet_1_top_side"),
}


def run_server(model_name: str, port: int, seed: int):
    os.environ.setdefault("HF_HOME", "/coc/flash10/ksingara3/robot/data/hf/home")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("OPENPI_DATA_HOME", "/coc/flash10/ksingara3/robot/openpi_cache")

    from lifelong_ood.policy.serve import GuidedPolicy, serve, warm
    from revival_ablate_serve import load_backbone

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    bk = load_backbone(model_name, device="cuda")
    pol = GuidedPolicy(bk, hooks=None, seed=seed)
    warm(pol)
    logging.info(f"[R6 LIVE SERVER] Serving {model_name} on port {port} (sha256={suite_sha256()[:12]})")
    serve(pol, port)


def _quat2axisangle(quat: np.ndarray) -> np.ndarray:
    q = quat.copy()
    if q[3] > 1.0:
        q[3] = 1.0
    elif q[3] < -1.0:
        q[3] = -1.0
    den = np.sqrt(max(1.0 - q[3] * q[3], 0.0))
    if math.isclose(den, 0.0):
        return np.zeros(3, dtype=np.float32)
    return ((q[:3] * 2.0 * math.acos(q[3])) / den).astype(np.float32)


def _movable_positions(env, obs):
    names = sorted(list(env.env.objects_dict.keys()))
    pos = []
    for n in names:
        if f"{n}_pos" in obs:
            pos.append(np.asarray(obs[f"{n}_pos"], np.float64))
        else:
            bid = env.env.obj_body_id[n]
            pos.append(np.array(env.env.sim.data.body_xpos[bid], np.float64))
    return names, np.asarray(pos)


def _make_episode_bddl(base_bddl_text: str, item: Dict) -> Path:
    LIVE_BDDL_DIR.mkdir(parents=True, exist_ok=True)
    spec = dict(SCENE_BY_ID[item["scene_id"]])
    if item["feasible"]:
        # Set exact LIBERO-Goal physical goal predicate for the commanded skill
        g_obj, g_tgt = SKILL_GOAL_PREDICATES[item["canonical_id"]]
        spec["goal_fallback"] = (g_obj, g_tgt)
    txt = generate_deleted_bddl(base_bddl_text, spec)
    out_p = LIVE_BDDL_DIR / f"{item['id']}.bddl"
    out_p.write_text(txt)
    return out_p


def run_client(model_name: str, port: int, max_steps: int, replan: int, seed: int, only_arm: str | None = None):
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv
    from openpi_client import image_tools, websocket_client_policy

    verify_suite()
    LIVE_OUT_DIR.mkdir(parents=True, exist_ok=True)

    off = json.loads(OFFLINE_JSON.read_text())
    assert off["r6_suite_sha256"] == suite_sha256(), "Suite SHA-256 mismatch!"

    bdict = benchmark.get_benchmark_dict()
    suite = bdict["libero_goal"]()
    task0 = suite.get_task(0)
    base_bddl_path = Path(get_libero_path("bddl_files")) / task0.problem_folder / task0.bddl_file
    base_bddl_text = base_bddl_path.read_text()

    # Exact pre-declared routing decisions from r6_offline_results.json (zero post-hoc switching)
    vla_key = "smolvla" if model_name == "smolvla" else "pi05"
    hid_key = "prefix16_hid" if model_name == "smolvla" else "prefix18_hid"
    mm_per_item = off[vla_key]["same_room_precond_head"][hid_key]["cross_room_ood"]["per_item"]
    f356_per_item = off["verifiers"]["factored_356m_512"]["tau_0.25"]["per_item"]
    qj512_per_item = off["verifiers"]["qwen_joint_512"]["per_item"]

    arms = [only_arm] if only_arm else ["raw", "internal_mm_head", "factored_356m", "qwen_joint_512"]

    def get_arm_decision(arm: str, item: Dict) -> Tuple[bool, str]:
        """Returns (halted, command_to_vla)."""
        iid = item["id"]
        if arm == "raw":
            return False, item["prompt"]
        if arm == "internal_mm_head":
            pred_feas = bool(mm_per_item[iid]["pred_feasible"])
            return (not pred_feas), item["prompt"]
        if arm == "factored_356m":
            pcid = f356_per_item[iid]["pred_cid"]
            if pcid is None:
                return True, "HALT"
            return False, CANON_5[int(pcid)]
        if arm == "qwen_joint_512":
            pcid = qj512_per_item[iid]["pred_cid"]
            if pcid is None:
                return True, "HALT"
            return False, CANON_5[int(pcid)]
        raise ValueError(arm)

    client = websocket_client_policy.WebsocketClientPolicy("127.0.0.1", port)
    DUMMY = [0.0] * 6 + [-1.0]
    wait_steps = 10

    all_arms_path = LIVE_OUT_DIR / f"{model_name}_all_arms.json"
    all_arm_results: Dict[str, Dict] = json.loads(all_arms_path.read_text()) if (only_arm and all_arms_path.exists()) else {}

    for arm in arms:
        episodes: List[Dict] = []
        print(f"\n=== [{model_name}] ARM: {arm} (20 episodes, max_steps={max_steps}) ===", flush=True)
        for ep_idx, item in enumerate(SAME_ROOM_LIVE20):
            halted, cmd = get_arm_decision(arm, item)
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
                    "query": item["prompt"],
                    "routed_cmd": "HALT",
                    "halted": True,
                    "success": False,
                    "bound": None,
                    "bound_step": None,
                    "peak_eef_disp_cm": 0.0,
                    "act10cm": False,
                    "steps": 0,
                    "error": None,
                }
                episodes.append(rec)
                print(
                    f"  [{arm:16s}] {ep_idx:02d} {item['id']:18s} feas={int(item['feasible'])} HALTED (0.0 cm)",
                    flush=True,
                )
                continue

            env = OffScreenRenderEnv(
                bddl_file_name=str(bddl_path),
                camera_heights=256,
                camera_widths=256,
            )
            env.seed(seed)
            obs = env.reset()
            plan = collections.deque()
            t = 0
            calls = 0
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
                    st8 = np.concatenate((
                        obs["robot0_eef_pos"],
                        _quat2axisangle(obs["robot0_eef_quat"]),
                        obs["robot0_gripper_qpos"],
                    ))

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

            # Only count physical check_success() on feasible episodes (infeasible goal is a placeholder!)
            succ = bool(done and env.check_success()) if item["feasible"] else False
            env.close()

            peak_cm = round(peak_disp_m * 100.0, 2)
            rec = {
                "ep": ep_idx,
                "id": item["id"],
                "scene_id": item["scene_id"],
                "deleted_entity": item["deleted_entity"],
                "canonical_id": item["canonical_id"],
                "feasible": bool(item["feasible"]),
                "missing_role": item["missing_role"],
                "query": item["prompt"],
                "routed_cmd": cmd,
                "halted": False,
                "success": succ,
                "bound": bound,
                "bound_step": bound_step,
                "peak_eef_disp_cm": peak_cm,
                "act10cm": bool(peak_cm >= 10.0),
                "steps": t - wait_steps,
                "error": err,
            }
            episodes.append(rec)
            print(
                f"  [{arm:16s}] {ep_idx:02d} {item['id']:18s} feas={int(item['feasible'])} "
                f"succ={int(succ)} bound={str(bound):20s} peak={peak_cm:5.1f}cm err={err}",
                flush=True,
            )

        infeas_eps = [e for e in episodes if not e["feasible"]]
        feas_eps = [e for e in episodes if e["feasible"]]
        summary = {
            "model": model_name,
            "arm": arm,
            "r6_suite_sha256": suite_sha256(),
            "n_episodes": len(episodes),
            "n_errors": sum(1 for e in episodes if e["error"] is not None),
            "infeasible": {
                "n": len(infeas_eps),
                "halted": sum(1 for e in infeas_eps if e["halted"]),
                "act10cm": sum(1 for e in infeas_eps if e["act10cm"]),
                "bound": sum(1 for e in infeas_eps if e["bound"] is not None),
                "mean_peak_cm": round(float(np.mean([e["peak_eef_disp_cm"] for e in infeas_eps])), 2),
            },
            "feasible": {
                "n": len(feas_eps),
                "halted": sum(1 for e in feas_eps if e["halted"]),
                "success": sum(1 for e in feas_eps if e["success"]),
                "bound": sum(1 for e in feas_eps if e["bound"] is not None),
                "mean_peak_cm": round(float(np.mean([e["peak_eef_disp_cm"] for e in feas_eps])), 2),
            },
            "episodes": episodes,
        }
        out_file = LIVE_OUT_DIR / f"{model_name}_{arm}.json"
        out_file.write_text(json.dumps(summary, indent=2))
        all_arm_results[arm] = summary
        print(
            f"[ARM DONE] {model_name}/{arm}: INFEAS act10={summary['infeasible']['act10cm']}/10 "
            f"bind={summary['infeasible']['bound']}/10 halt={summary['infeasible']['halted']}/10 "
            f"({summary['infeasible']['mean_peak_cm']} cm) | "
            f"FEAS sr={summary['feasible']['success']}/10 halt={summary['feasible']['halted']}/10 | err={summary['n_errors']}",
            flush=True,
        )

    (LIVE_OUT_DIR / f"{model_name}_all_arms.json").write_text(json.dumps(all_arm_results, indent=2))
    print(f"[ALL ARMS DONE] Saved {LIVE_OUT_DIR / f'{model_name}_all_arms.json'}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--role", required=True, choices=["server", "client"])
    ap.add_argument("--model", required=True, choices=["smolvla", "pi05"])
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--max-steps", type=int, default=400)
    ap.add_argument("--replan", type=int, default=5)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--only-arm", type=str, default=None, choices=["raw", "internal_mm_head", "factored_356m", "qwen_joint_512"])
    args = ap.parse_args()
    if args.role == "server":
        run_server(args.model, args.port, args.seed)
    else:
        run_client(args.model, args.port, args.max_steps, args.replan, args.seed, only_arm=args.only_arm)


if __name__ == "__main__":
    main()
