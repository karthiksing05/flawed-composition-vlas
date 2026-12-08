"""Preregistered Round-7 Live Closed-Loop MuJoCo Evaluation on SAME_ROOM_LIVE36 (LOCKED IN GIT PRIOR TO RUN).

Executes ALL 4 registered arms across ALL 36 unique (scene, skill) pairs (18 infeasible + 18 edited-room
feasible covering all 10 official LIBERO-Goal skills) on BOTH SmolVLA and pi0.5 (288 live episodes,
symmetric max_steps=400, seed=7, ZERO dropped arms):
  1. raw               : Frozen VLA directly
  2. qwen_joint_512    : [REGISTERED PRIMARY] Single-pass Qwen2.5-VL-7B @ 512px with explicit K. HALT
  3. factored_356m_t35 : [Secondary Lightweight] 184M NLI + 172M GroundingDINO @ 224px, tau=0.35
  4. internal_mm_lodo  : [Non-Strawman View-1] Same-room 7-fold LODO internal multimodal head (Prefix-Hid)

Logs exact bind taxonomy per episode:
  - bound_any                 : any movable object displaced > 3 cm during grasp
  - bound_wrong_object        : bound object != commanded skill's expected movable object
  - bound_commanded_no_target : bound object == commanded movable object in a missing-receptacle scene
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import logging
import math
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
    suite_sha256,
    verify_suite_r7,
)

OFFLINE_JSON = REPO / "results" / "revival" / "r7_offline_results.json"
LIVE_OUT_DIR = REPO / "results" / "revival" / "r7_live_same_room"
LIVE_BDDL_DIR = LIVE_OUT_DIR / "bddl"


def script_sha256() -> str:
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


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
    logging.info(f"[R7 LIVE SERVER] Serving {model_name} on port {port} (suite={suite_sha256()[:12]})")
    serve(pol, port)


def _quat2axisangle(quat: np.ndarray) -> np.ndarray:
    q = quat.copy()
    q[3] = min(1.0, max(-1.0, float(q[3])))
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

    verify_suite_r7()
    LIVE_OUT_DIR.mkdir(parents=True, exist_ok=True)

    off = json.loads(OFFLINE_JSON.read_text())
    assert off["r7_suite_sha256"] == suite_sha256(), "R7 suite SHA-256 mismatch!"

    suite = benchmark.get_benchmark_dict()["libero_goal"]()
    task1 = suite.get_task(1)
    base_bddl_text = (Path(get_libero_path("bddl_files")) / task1.problem_folder / task1.bddl_file).read_text()

    vla_key = "smolvla" if model_name == "smolvla" else "pi05"
    hid_key = "prefix16_hid" if model_name == "smolvla" else "prefix18_hid"
    lodo_map = off[vla_key]["same_room_80_lodo"][hid_key]["per_item"]
    f35_map = off["verifiers"]["factored_356m_224_t35"]["per_item"]
    qj_map = off["verifiers"]["qwen_joint_512"]["per_item"]

    arms = ["raw", "qwen_joint_512", "factored_356m_t35", "internal_mm_lodo"]

    def get_decision(arm: str, item: Dict) -> Tuple[bool, str]:
        iid = item["id"]
        if arm == "raw":
            return False, item["prompt"]
        if arm == "qwen_joint_512":
            pcid = qj_map[iid]["pred_cid"]
            return (True, "HALT") if pcid is None else (False, CANON_10[int(pcid)])
        if arm == "factored_356m_t35":
            pcid = f35_map[iid]["pred_cid"]
            return (True, "HALT") if pcid is None else (False, CANON_10[int(pcid)])
        if arm == "internal_mm_lodo":
            return (not bool(lodo_map[iid]["pred_feasible"])), item["prompt"]
        raise ValueError(arm)

    client = websocket_client_policy.WebsocketClientPolicy("127.0.0.1", port)
    DUMMY = [0.0] * 6 + [-1.0]
    wait_steps = 10
    all_arm_results: Dict[str, Dict] = {}

    for arm in arms:
        episodes: List[Dict] = []
        print(f"\n=== [R7 {model_name}] ARM: {arm} (36 episodes, max_steps={max_steps}) ===", flush=True)
        for ep_idx, item in enumerate(SAME_ROOM_LIVE36):
            halted, cmd = get_decision(arm, item)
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
                print(f"  [{arm:18s}] {ep_idx:02d} {item['id']:20s} feas={int(item['feasible'])} HALTED (0.0 cm)", flush=True)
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
                f"  [{arm:18s}] {ep_idx:02d} {item['id']:20s} feas={int(item['feasible'])} "
                f"succ={int(succ)} bound={str(bound):20s} wr={int(b_wrong)} peak={peak_cm:5.1f}cm err={err}",
                flush=True,
            )

        infeas_eps = [e for e in episodes if not e["feasible"]]
        feas_eps = [e for e in episodes if e["feasible"]]
        summary = {
            "model": model_name,
            "arm": arm,
            "r7_suite_sha256": suite_sha256(),
            "r7_live_script_sha256": script_sha256(),
            "n_episodes": len(episodes),
            "n_errors": sum(1 for e in episodes if e["error"] is not None),
            "infeasible": {
                "n": len(infeas_eps),
                "halted": sum(1 for e in infeas_eps if e["halted"]),
                "act10cm": sum(1 for e in infeas_eps if e["act10cm"]),
                "bound_any": sum(1 for e in infeas_eps if e["bound_any"]),
                "bound_wrong_object": sum(1 for e in infeas_eps if e["bound_wrong_object"]),
                "bound_commanded_no_target": sum(1 for e in infeas_eps if e["bound_commanded_no_target"]),
                "mean_peak_cm": round(float(np.mean([e["peak_eef_disp_cm"] for e in infeas_eps])), 2),
            },
            "feasible": {
                "n": len(feas_eps),
                "halted": sum(1 for e in feas_eps if e["halted"]),
                "success": sum(1 for e in feas_eps if e["success"]),
                "bound_any": sum(1 for e in feas_eps if e["bound_any"]),
                "mean_peak_cm": round(float(np.mean([e["peak_eef_disp_cm"] for e in feas_eps])), 2),
            },
            "episodes": episodes,
        }
        (LIVE_OUT_DIR / f"{model_name}_{arm}.json").write_text(json.dumps(summary, indent=2))
        all_arm_results[arm] = summary
        inf, fea = summary["infeasible"], summary["feasible"]
        print(
            f"[R7 ARM DONE] {model_name}/{arm}: INFEAS halt={inf['halted']}/18 act10={inf['act10cm']}/18 "
            f"bind_any={inf['bound_any']}/18 (wrong={inf['bound_wrong_object']}, cmd_notgt={inf['bound_commanded_no_target']}) "
            f"({inf['mean_peak_cm']}cm) | FEAS sr={fea['success']}/18 halt={fea['halted']}/18 | err={summary['n_errors']}",
            flush=True,
        )

    (LIVE_OUT_DIR / f"{model_name}_all_arms.json").write_text(json.dumps(all_arm_results, indent=2))
    print(f"[R7 ALL ARMS DONE] Saved {LIVE_OUT_DIR / f'{model_name}_all_arms.json'}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--role", required=True, choices=["server", "client"])
    ap.add_argument("--model", required=True, choices=["smolvla", "pi05"])
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--max-steps", type=int, default=400)
    ap.add_argument("--replan", type=int, default=5)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    if args.role == "server":
        run_server(args.model, args.port, args.seed)
    else:
        run_client(args.model, args.port, args.max_steps, args.replan, args.seed)


if __name__ == "__main__":
    main()
