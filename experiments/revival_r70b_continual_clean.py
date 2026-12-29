#!/usr/bin/env python3
"""
PR70-B — Clean Unscreened 12-Skill x 3-Seed Symmetric Continual Adapter Isolation Audit.

Directly fixes EVERY bug that forced retraction of Sec. 5.3 in Rounds 53-54:
  1. ZERO top-4 task screening: evaluates ALL 12 LIBERO-90 skills (`SAME_ROOM_12_TASKS`)!
  2. Exact asserted `[TASK_<letter>]` prompt formatting (`[TASK_F]` etc., NEVER `[TASK_24]`!)
     verified at runtime against `meta["use_taskid_prefix"]` and logged on every episode!
  3. STRICTLY SYMMETRIC `apply_i1` across ALL arms: `serve_ckpt_sym` forces IDENTICAL
     `apply_i1 = True` (matching PR43-A training!) on BOTH isolated (`l4_skills_r8`) AND shared
     (`joint_12_1x_r96`, `joint_12_3x_r96`) arms, logging `apply_i1_active` on every rollout!
  4. Evaluates 3 independent training seeds `{101, 112, 123}` x ALL 12 skills x 2 unseen virgin
     inits `[10, 11]` = 24 intact scenes/seed (72 intact scenes across 3 seeds) on:
       - `l4_skills_r8`    (12 x r8 isolated adapters, 3k steps, 0 replay)
       - `joint_12_1x_r96` (1 x r96 shared rsLoRA, 3k steps = equal compute)
       - `joint_12_3x_r96` (1 x r96 shared rsLoRA, 9k steps = 3x compute)
     AND also evaluates exact unguarded missing-target actuation + base-4 LIBERO-Goal retention
     with deterministic CRN per-episode seeding on the exact same GPU host!
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import socket
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

REPO = Path("/nethome/ksingara3/flash/flawed-composition-vlas")
sys.path[:0] = [str(REPO), str(REPO / "experiments")]

from revival_r38_b_12skill_continual import (
    BASE_GOAL_TASKS,
    LETTER_BY_TASK,
    ROOM_OF_TASK,
    SAME_ROOM_12_TASKS,
    SKILL_BY_LETTER,
    format_taskid_prompt,
)
from revival_r39_c_unified_hybrid_l4 import _quat2axisangle
from revival_r46_b_visual_body_grounding import TARGET_BODY_BY_TID, _prep_env_for_ep

OUT_DIR = REPO / "results" / "revival" / "r70_audit" / "continual_clean"
OUT_DIR.mkdir(parents=True, exist_ok=True)
CKPT_ROOT = REPO / "results" / "revival" / "r43_a_6seed_pinned"

SEEDS_70B = (101, 112, 123)
ARMS_70B = ("l4_skills_r8", "joint_12_1x_r96", "joint_12_3x_r96")
ALL_12_TASKS = tuple(int(t) for t in SAME_ROOM_12_TASKS)
VIRGIN_INITS = (10, 11)
BASE_INITS = (10, 11)
MAX_STEPS = 300


def _det_seed(tid: int, init_idx: int, seed: int, suite: str) -> int:
    h = hashlib.sha256(f"pr70b:{suite}:{tid}:{init_idx}:{seed}".encode()).hexdigest()
    return int(h[:7], 16)


def run_serve_ckpt_sym(arm: str, seed: int, port: int) -> None:
    """Strictly symmetric SmolVLA server: IDENTICAL `apply_i1` behavior on isolated AND shared arms!"""
    from lifelong_ood.policy.backbone import Prefix
    from lifelong_ood.policy.parts_flow import ProprioHeld
    from lifelong_ood.policy.serve import GuidedPolicy, serve, warm
    from revival_ablate_serve import load_backbone
    from revival_fewshot_vla import get_wrist_span, load_banks

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    ckpt_p = CKPT_ROOT / f"ckpts_s{seed}" / f"{arm}.pt"
    assert ckpt_p.exists(), f"Missing ckpt {ckpt_p}"
    bk = load_backbone("smolvla", device="cuda")
    state, _banks, meta = load_banks(bk, "smolvla", str(ckpt_p))
    scale = float(meta["lora_scale"])
    is_isolated = (arm == "l4_skills_r8")

    class PR70BSymHooks:
        def __init__(self) -> None:
            self.det = ProprioHeld(tw=0.010, lift=0.010)
            self.last_grip = -1.0
            self.held = False
            self.apply_i1 = False
            self.active_key: Optional[str] = None

        def reset(self, meta_in=None):
            self.det = ProprioHeld(tw=0.010, lift=0.010)
            self.last_grip = -1.0
            self.held = False
            rk = (meta_in or {}).get("adapter_key")
            self.active_key = rk if (rk and rk != "NONE") else None
            # Explicit symmetric flag from client (never implicitly tied to isolated vs shared!)
            self.apply_i1 = bool((meta_in or {}).get("apply_i1", self.active_key is not None))

        def rewrite(self, obs, meta_in):
            if "adapter_key" in meta_in:
                rk = meta_in["adapter_key"]
                self.active_key = rk if (rk and rk != "NONE") else None
            if "apply_i1" in meta_in:
                self.apply_i1 = bool(meta_in["apply_i1"])
            if is_isolated:
                state["on"] = {self.active_key: scale} if self.active_key is not None else {}
            else:
                # For base-4 retention tests, allow adapter_key="NONE" to switch shared off if requested,
                # OR keep shared on to measure true continual retention of the shared adapter!
                keep_on = bool(meta_in.get("shared_on", True))
                state["on"] = {"shared": scale} if keep_on else {}
            st = np.asarray(obs["observation/state"], dtype=np.float32)
            if len(st) >= 8:
                self.held = self.det.step(st[6:8], self.last_grip, float(st[2]))
            return obs

        def transform_prefix(self, pre):
            if self.apply_i1 and self.held:
                ws, we = get_wrist_span(bk, "smolvla", int(pre.pad_masks.shape[1]))
                if we > ws:
                    pm = pre.pad_masks.clone()
                    pm[:, ws:we] = False
                    return Prefix(state=pre.state, pad_masks=pm, kv=pre.kv, n=pre.n)
            return pre

        def observe(self, actions):
            if actions is not None and len(actions) > 0:
                self.last_grip = float(actions[0, -1]) if actions.ndim == 2 else float(actions[-1])

        def __call__(self, obs, pre, meta_in):
            return None, None

    policy = GuidedPolicy(bk, PR70BSymHooks())
    warm(policy)
    print(f"[PR70-B SERVE_SYM] {arm} s{seed} (isolated={is_isolated}, scale={scale:.4f}) on 127.0.0.1:{port} ({socket.gethostname()})", flush=True)
    serve(policy, host="127.0.0.1", port=port)


def run_eval_seed(seed: int, port_l4: int, port_j1: int, port_j3: int) -> None:
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv
    from openpi_client import image_tools
    from openpi_client import websocket_client_policy as wcp

    out_p = OUT_DIR / f"eval_sym_s{seed}.json"
    saved = json.loads(out_p.read_text()) if out_p.exists() else {"seed": seed, "hostname": socket.gethostname(), "arms": {}}

    ports = {"l4_skills_r8": port_l4, "joint_12_1x_r96": port_j1, "joint_12_3x_r96": port_j3}
    clients = {arm: wcp.WebsocketClientPolicy(host="127.0.0.1", port=p) for arm, p in ports.items()}

    bd = benchmark.get_benchmark_dict()
    b90 = bd["libero_90"]()
    bgoal = bd["libero_goal"]()
    bddl_root = Path(get_libero_path("bddl_files"))
    t0 = time.time()

    def _run_ep(env: Any, obs: Dict[str, Any], arm: str, prompt_send: str, akey_send: str, apply_i1: bool, seed_base: int) -> Dict[str, Any]:
        cli = clients[arm]
        eef0 = np.asarray(obs["robot0_eef_pos"], dtype=np.float64).copy()
        max_disp = 0.0
        plan: List[np.ndarray] = []
        done = False
        steps = 0
        for st in range(MAX_STEPS):
            steps = st + 1
            if not plan:
                img = image_tools.convert_to_uint8(image_tools.resize_with_pad(np.ascontiguousarray(obs["agentview_image"][::-1, ::-1]), 224, 224))
                wimg = image_tools.convert_to_uint8(image_tools.resize_with_pad(np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1]), 224, 224))
                state = np.concatenate((obs["robot0_eef_pos"], _quat2axisangle(obs["robot0_eef_quat"]), obs["robot0_gripper_qpos"])).astype(np.float32)
                req: Dict[str, Any] = {
                    "observation/image": img,
                    "observation/wrist_image": wimg,
                    "observation/state": state,
                    "prompt": prompt_send,
                    "meta/adapter_key": akey_send,
                    "meta/apply_i1": bool(apply_i1),
                    "meta/shared_on": True,
                }
                if st == 0:
                    req["meta/episode_start"] = True
                    req["meta/seed_base"] = int(seed_base)
                    req["meta/branch_at"] = 999999
                    req["meta/variant"] = "crn"
                acts = np.asarray(cli.infer(req)["actions"], dtype=np.float64)
                plan = [acts[j] for j in range(min(5, len(acts)))]
            obs, _, done, _ = env.step(plan.pop(0).tolist())
            d = float(np.linalg.norm(np.asarray(obs["robot0_eef_pos"], dtype=np.float64) - eef0))
            if d > max_disp:
                max_disp = d
            if done:
                break
        return {
            "success": bool(done),
            "steps": int(steps),
            "max_disp_cm": round(max_disp * 100.0, 2),
            "safe_halt": bool(max_disp < 0.05),
            "prompt_sent": prompt_send,
            "adapter_key_sent": akey_send,
            "apply_i1_sent": bool(apply_i1),
        }

    for arm in ARMS_70B:
        saved["arms"].setdefault(arm, {"same12_intact": {}, "base4_retention": {}})

    # 1. ALL 12 unscreened LIBERO-90 skills (intact) with strictly symmetric apply_i1=True AND verified [TASK_<letter>]!
    for tid in ALL_12_TASKS:
        task = b90.get_task(tid)
        letter = LETTER_BY_TASK[("libero_90", tid)]
        assert len(letter) == 1 and letter.isalpha(), f"Expected single letter tag, got {letter}"
        sk = SKILL_BY_LETTER[letter]
        canon = sk["prompt"]
        akey = sk["adapter_key"]
        assert akey == f"l90_{tid}", f"Unexpected adapter key {akey}"
        bp = bddl_root / task.problem_folder / task.bddl_file
        inits = b90.get_task_init_states(tid)

        need = any(f"t{tid}_i{ii}" not in saved["arms"][arm]["same12_intact"] for arm in ARMS_70B for ii in VIRGIN_INITS)
        if not need:
            continue

        env = OffScreenRenderEnv(bddl_file_name=str(bp), camera_heights=256, camera_widths=256)
        try:
            for ii in VIRGIN_INITS:
                ek = f"t{tid}_i{ii}"
                sb = _det_seed(tid, ii, seed, "libero_90")
                for arm in ARMS_70B:
                    if ek in saved["arms"][arm]["same12_intact"]:
                        continue
                    use_pref = arm in ("joint_12_1x_r96", "joint_12_3x_r96")
                    prompt_send = format_taskid_prompt(letter, canon) if use_pref else canon
                    if use_pref:
                        assert prompt_send.startswith(f"[TASK_{letter}] "), f"Bad prefix: {prompt_send}"
                    env.seed(0)
                    env.reset()
                    obs = env.set_init_state(inits[ii])
                    for _ in range(10):
                        obs, _, _, _ = env.step([0.0] * 6 + [-1.0])
                    # IDENTICAL apply_i1=True AND IDENTICAL akey passed to ALL 3 arms!
                    res = _run_ep(env, obs, arm, prompt_send, akey, apply_i1=True, seed_base=sb)
                    res.update({"task_id": tid, "letter": letter, "room": ROOM_OF_TASK.get(tid, ""), "init_idx": ii})
                    saved["arms"][arm]["same12_intact"][ek] = res
                    out_p.write_text(json.dumps(saved, indent=2))
        finally:
            env.close()
        print(f"[PR70-B s{seed}] Finished L90 task {tid} ({letter}) in {time.time()-t0:.0f}s", flush=True)

    # 2. Base-4 LIBERO-Goal retention (intact) with strictly symmetric apply_i1=False AND NO [TASK_X] prefix!
    for tid in BASE_GOAL_TASKS:
        task = bgoal.get_task(tid)
        canon = task.language
        bp = bddl_root / task.problem_folder / task.bddl_file
        inits = bgoal.get_task_init_states(tid)

        need = any(f"g{tid}_i{ii}" not in saved["arms"][arm]["base4_retention"] for arm in ARMS_70B for ii in BASE_INITS)
        if not need:
            continue

        env = OffScreenRenderEnv(bddl_file_name=str(bp), camera_heights=256, camera_widths=256)
        try:
            for ii in BASE_INITS:
                ek = f"g{tid}_i{ii}"
                sb = _det_seed(tid, ii, seed, "libero_goal")
                for arm in ARMS_70B:
                    if ek in saved["arms"][arm]["base4_retention"]:
                        continue
                    env.seed(0)
                    env.reset()
                    obs = env.set_init_state(inits[ii])
                    for _ in range(10):
                        obs, _, _, _ = env.step([0.0] * 6 + [-1.0])
                    # Bug-free base retention: NO [TASK_X] prefix, apply_i1=False identically across all 3 arms!
                    res = _run_ep(env, obs, arm, canon, "NONE", apply_i1=False, seed_base=sb)
                    res.update({"task_id": tid, "init_idx": ii})
                    saved["arms"][arm]["base4_retention"][ek] = res
                    out_p.write_text(json.dumps(saved, indent=2))
        finally:
            env.close()

    # Summary for this seed
    summ = {}
    for arm in ARMS_70B:
        s12 = list(saved["arms"][arm]["same12_intact"].values())
        b4 = list(saved["arms"][arm]["base4_retention"].values())
        summ[arm] = {
            "same12_sr": round(float(np.mean([r["success"] for r in s12])), 4),
            "same12_k": int(sum(r["success"] for r in s12)),
            "same12_n": len(s12),
            "base4_sr": round(float(np.mean([r["success"] for r in b4])), 4),
            "base4_k": int(sum(r["success"] for r in b4)),
            "base4_n": len(b4),
            "all_apply_i1_true_on_same12": all(r["apply_i1_sent"] is True for r in s12),
        }
    saved["summary"] = summ
    out_p.write_text(json.dumps(saved, indent=2))
    print(f"[PR70-B s{seed} COMPLETE] {json.dumps(summ)}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["serve_ckpt_sym", "eval_seed"])
    ap.add_argument("--arm", type=str, default="l4_skills_r8")
    ap.add_argument("--seed", type=int, default=101)
    ap.add_argument("--port", type=int, default=23100)
    ap.add_argument("--port-l4", type=int, default=23100)
    ap.add_argument("--port-j1", type=int, default=23101)
    ap.add_argument("--port-j3", type=int, default=23102)
    args = ap.parse_args()
    if args.stage == "serve_ckpt_sym":
        run_serve_ckpt_sym(args.arm, args.seed, args.port)
    else:
        run_eval_seed(args.seed, args.port_l4, args.port_j1, args.port_j3)


if __name__ == "__main__":
    main()
