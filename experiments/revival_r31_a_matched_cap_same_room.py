"""Preregistered Round 31-A (`PR31-A`): Matched-Capacity, Task-ID-Matched Same-Room Continual Control (T=8 Skills, 24 Blocks).

Directly tests whether isolated KeyedLoRA adapters (`8 x rank-8`, zero replay) still beat
matched-parameter-budget shared-weight replay (`1 x rank-64`, EXACT identical trainable parameter count)
and a tuned 2x-step balanced-replay baseline (`1 x rank-64`, 500 steps/task, cosine LR) across
T=8 sequential skills inside TWO shared rooms (4 skills in LIVING_ROOM_SCENE3 + 4 skills in KITCHEN_SCENE4)
when EVERY arm receives the EXACT SAME canonical task prompt (zero routing or task-ID confound).

  - Tasks (interleaved across 2 shared rooms, 4 tasks/room, zero room-level separability within each room):
      Room 1 (LIVING_ROOM_SCENE3): 55 (alphabet soup->tray), 56 (butter->tray), 57 (cream cheese->tray), 58 (ketchup->tray)
      Room 2 (KITCHEN_SCENE4):     24 (bowl->bottom drawer), 25 (bowl->top of cabinet), 26 (wine bottle->bottom drawer), 27 (wine bottle->wine rack)
      Interleaved sequential order: [55, 24, 56, 25, 57, 26, 58, 27]
  - Four strictly capacity-matched arms on 450M SmolVLA (all wrap identical bk.expert modules; exact trainable param parity asserted):
      1. mono_matched_r64    (1 x rank-64 shared LoRA, 250 steps/task, 0 replay)
      2. replay_matched_r64  (1 x rank-64 shared LoRA, 250 steps/task, 50% base + 50% uniform prior-task replay)
      3. replay_tuned_r64    (1 x rank-64 shared LoRA, 500 steps/task [2x budget], 1:1:1 current/prior/base balanced replay + cosine LR)
      4. detached_iso_r8     (8 x rank-8 isolated KeyedLoRA adapters, 250 steps/task, 0 replay; exact same param count as 1 x rank-64)
  - Strictly disjoint fresh start states across 3 seeds ({11, 22, 33}):
      s11 -> inits[10..14] (sim_seed=101), s22 -> inits[15..19] (sim_seed=202), s33 -> inits[20..24] (sim_seed=303)
      - same_room_8: 8 tasks x 5 starts x 3 seeds = 120 paired episodes across 24 (seed x task) blocks & 8 task means
      - base_goal:   4 tasks x 5 starts x 3 seeds = 60 paired episodes across 12 (seed x task) blocks
  - Primary tests: 24-block (seed x task) paired permutation + 8-task exact 2^8 permutation + exact episode McNemar.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import os
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
if str(REPO / "experiments") not in sys.path:
    sys.path.insert(0, str(REPO / "experiments"))

OUT_DIR = REPO / "results" / "revival" / "r31_a_matched_cap_same_room"
OUT_DIR.mkdir(parents=True, exist_ok=True)

BASE_GOAL_TASKS = [0, 1, 2, 5]
# Interleaved across 2 shared rooms (4 skills in LIVING_ROOM_SCENE3 + 4 skills in KITCHEN_SCENE4)
SAME_ROOM_8_TASKS = [55, 24, 56, 25, 57, 26, 58, 27]
ROOM_OF_TASK = {
    55: "LIVING_ROOM_SCENE3", 56: "LIVING_ROOM_SCENE3", 57: "LIVING_ROOM_SCENE3", 58: "LIVING_ROOM_SCENE3",
    24: "KITCHEN_SCENE4", 25: "KITCHEN_SCENE4", 26: "KITCHEN_SCENE4", 27: "KITCHEN_SCENE4",
}

ARMS = ["mono_matched_r64", "replay_matched_r64", "replay_tuned_r64", "detached_iso_r8"]

SEED_START_CONFIG = {
    11: {"init_offset": 10, "n_trials": 5, "sim_seed": 101},
    22: {"init_offset": 15, "n_trials": 5, "sim_seed": 202},
    33: {"init_offset": 20, "n_trials": 5, "sim_seed": 303},
}


def script_sha256() -> str:
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def run_train(seed: int) -> None:
    """Train all 4 exact-parameter-matched arms for one seed on 8 interleaved same-room tasks."""
    import torch
    from lifelong_ood.experts.lora import add_node, keys_on
    from lifelong_ood.policy import adapt as AD
    from lifelong_ood.policy import data as D
    from lifelong_ood.policy.backbone import Prefix
    from revival_ablate_serve import load_backbone
    from revival_fewshot_vla import (
        get_wrist_span,
        inject_rung_lora,
        load_anchor_data,
        load_l90_task_data,
        save_banks,
    )

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"

    ckpt_dir = OUT_DIR / f"ckpts_s{seed}"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    param_counts: Dict[str, int] = {}
    for arm in ARMS:
        ckpt_p = ckpt_dir / f"{arm}.pt"
        if ckpt_p.exists():
            print(f"[PR31-A TRAIN] Skip existing {ckpt_p}", flush=True)
            continue

        t0 = time.time()
        bk = load_backbone("smolvla", device="cuda")
        norm = D.Norm.for_backbone(bk)
        demos90 = D.Demos90()

        is_isolated = arm == "detached_iso_r8"
        is_replay = arm in ("replay_matched_r64", "replay_tuned_r64")
        is_tuned = arm == "replay_tuned_r64"
        rank = 8 if is_isolated else 64
        steps = 500 if is_tuned else 250
        lr = 1e-4
        batch = 16
        k = 5
        lora_rung = "rung3_structured" if is_isolated else "rung1_shared_replay"

        task_bundles = []
        task_text_to_key = {}
        for tid in SAME_ROOM_8_TASKS:
            obs_l, chunks_f, held_a, txt = load_l90_task_data(
                bk, norm, demos90, tid, k_demos=k, stride=2,
                augment_jitter=True, seed=seed,
            )
            key = f"l90_{tid}"
            task_text_to_key[txt.strip().lower()] = key
            task_bundles.append((tid, key, txt, obs_l, chunks_f, held_a))
        print(f"[PR31-A TRAIN] {arm} s{seed}: loaded {len(task_bundles)} tasks (rank={rank}, steps={steps})", flush=True)

        anchor_bank, anchor_chunks = None, None
        if is_replay:
            a_obs, anchor_chunks = load_anchor_data(bk, norm, n_frames=96, seed=seed)
            anchor_bank = AD.LazyPrefixBank(bk, a_obs)

        state, banks = inject_rung_lora(bk, "smolvla", lora_rung)
        shared_mode = not is_isolated
        keys_saved = ["shared"] if shared_mode else [b[1] for b in task_bundles]

        total_trainable = 0
        if shared_mode:
            shared_params = add_node(banks, "shared", rank=rank)
            total_trainable = sum(p.numel() for p in shared_params)
            opt_shared = torch.optim.AdamW(shared_params, lr=lr, weight_decay=1e-4)

        rng = np.random.default_rng(seed)
        gen = torch.Generator(device="cpu").manual_seed(seed)
        torch.manual_seed(seed)

        # Keep per-task prior banks so replay samples UNIFORMLY across prior tasks (preventing frame-count skew)
        prior_task_banks: List[tuple] = []

        for t_idx, (tid, key, txt, obs_l, chunks_f, held_a) in enumerate(task_bundles):
            if shared_mode:
                active_key = "shared"
                params = shared_params
                if is_tuned:
                    # Fresh cosine schedule per task on tuned replay arm
                    opt = torch.optim.AdamW(shared_params, lr=lr, weight_decay=1e-4)
                    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1e-5)
                else:
                    opt = opt_shared
                    sched = None
            else:
                active_key = key
                params = add_node(banks, active_key, rank=rank)
                total_trainable += sum(p.numel() for p in params)
                opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
                sched = None

            A_t = torch.as_tensor(chunks_f, dtype=torch.float32, device=bk.device)
            bank = AD.LazyPrefixBank(bk, obs_l)

            on = keys_on(state, {active_key})
            losses = []
            for _ in range(steps):
                idx = rng.integers(0, len(obs_l), size=min(batch, len(obs_l)))
                a = A_t[idx]
                t_f, eps = AD._flow_batch(len(idx), bk.H, bk.A, gen, bk.device)
                xt = t_f[:, None, None] * eps + (1.0 - t_f[:, None, None]) * a
                u = (eps - a).reshape(len(idx), -1)

                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    with on():
                        pre = bank.take(idx)
                        h_batch = held_a[idx]
                        if h_batch.any():
                            ws, we = get_wrist_span(bk, "smolvla", int(pre.pad_masks.shape[1]))
                            if we > ws:
                                pm = pre.pad_masks.clone()
                                pm[torch.as_tensor(h_batch, device=pm.device), ws:we] = False
                                pre = Prefix(state=pre.state, pad_masks=pm, kv=pre.kv, n=pre.n)
                        v = bk.v_full(xt, t_f, pre)
                    loss_cur = ((v.reshape(len(idx), -1) - u) ** 2).mean()
                    loss = loss_cur

                    if is_replay:
                        # 1. Base LIBERO-Goal replay
                        rb_sz = min(8, len(anchor_chunks))
                        rb_i = rng.integers(0, len(anchor_chunks), size=rb_sz)
                        ra = torch.as_tensor(anchor_chunks[rb_i], dtype=torch.float32, device=bk.device)
                        rt_f, reps = AD._flow_batch(rb_sz, bk.H, bk.A, gen, bk.device)
                        rxt = rt_f[:, None, None] * reps + (1.0 - rt_f[:, None, None]) * ra
                        ru = (reps - ra).reshape(rb_sz, -1)
                        with on():
                            rv = bk.v_full(rxt, rt_f, anchor_bank.take(rb_i))
                        loss_base = ((rv.reshape(rb_sz, -1) - ru) ** 2).mean()

                        if prior_task_banks:
                            # 2. Task-uniform prior same-room replay
                            # For tuned replay: sample across up to 2 prior tasks per step for lower variance
                            n_pick = min(2, len(prior_task_banks)) if is_tuned else 1
                            picks = rng.choice(len(prior_task_banks), size=n_pick, replace=False)
                            loss_prior = 0.0
                            for pi in picks:
                                pb, pA, pH = prior_task_banks[int(pi)]
                                sz_p = min(8, len(pA))
                                pi_idx = rng.integers(0, len(pA), size=sz_p)
                                pa = pA[pi_idx]
                                pt_f, peps = AD._flow_batch(sz_p, bk.H, bk.A, gen, bk.device)
                                pxt = pt_f[:, None, None] * peps + (1.0 - pt_f[:, None, None]) * pa
                                pu = (peps - pa).reshape(sz_p, -1)
                                with on():
                                    ppre = pb.take(pi_idx)
                                    ph = pH[pi_idx]
                                    if ph.any():
                                        ws, we = get_wrist_span(bk, "smolvla", int(ppre.pad_masks.shape[1]))
                                        if we > ws:
                                            pm = ppre.pad_masks.clone()
                                            pm[torch.as_tensor(ph, device=pm.device), ws:we] = False
                                            ppre = Prefix(state=ppre.state, pad_masks=pm, kv=ppre.kv, n=ppre.n)
                                    pv = bk.v_full(pxt, pt_f, ppre)
                                loss_prior = loss_prior + ((pv.reshape(sz_p, -1) - pu) ** 2).mean() / n_pick
                            if is_tuned:
                                # 1:1:1 balanced weight across current, prior tasks, and base
                                loss = (loss_cur + loss_prior + loss_base) / 3.0
                            else:
                                loss = 0.5 * loss_cur + 0.25 * loss_base + 0.25 * loss_prior
                        else:
                            loss = 0.5 * loss_cur + 0.5 * loss_base

                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                if sched is not None:
                    sched.step()
                losses.append(float(loss.detach()))

            print(f"[PR31-A TRAIN] {arm} s{seed} ({t_idx+1}/8) tid={tid} loss {losses[0]:.4f}->{losses[-1]:.4f}", flush=True)
            if is_replay:
                prior_task_banks.append((bank, A_t, held_a))

        param_counts[arm] = int(total_trainable)
        meta = {
            "arm": arm, "rung": lora_rung, "k": k, "rank": rank, "steps": steps, "lr": lr, "seed": seed,
            "tasks": SAME_ROOM_8_TASKS, "task_text_to_key": task_text_to_key,
            "total_trainable_params": int(total_trainable),
            "script_sha256": script_sha256(),
            "elapsed_sec": round(time.time() - t0, 1),
        }
        save_banks(banks, keys_saved, str(ckpt_p), meta)
        print(f"[PR31-A TRAIN] Saved {ckpt_p} (params={total_trainable:,}, {time.time() - t0:.1f}s)", flush=True)
        del bk, state, banks, prior_task_banks
        torch.cuda.empty_cache()

    if len(param_counts) == len(ARMS):
        uniq = set(param_counts.values())
        assert len(uniq) == 1, f"Parameter budget mismatch across arms: {param_counts}"
        print(f"[PR31-A PARAM PARITY VERIFIED] All 4 arms have exact trainable params = {next(iter(uniq)):,}", flush=True)


def run_serve_vla(arm: str, port: int, seed: int) -> None:
    """Serve any of the 4 capacity-matched SmolVLA arms with identical canonical-prompt conditioning."""
    from lifelong_ood.policy.backbone import Prefix
    from lifelong_ood.policy.parts_flow import ProprioHeld
    from lifelong_ood.policy.serve import GuidedPolicy, serve, warm
    from revival_ablate_serve import load_backbone
    from revival_fewshot_vla import get_wrist_span, load_banks

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"

    ckpt_p = OUT_DIR / f"ckpts_s{seed}" / f"{arm}.pt"
    assert ckpt_p.exists(), f"Missing PR31-A checkpoint: {ckpt_p}"

    bk = load_backbone("smolvla", device="cuda")
    state, _banks, meta = load_banks(bk, "smolvla", str(ckpt_p))
    canon_to_key = dict(meta["task_text_to_key"])
    is_isolated = arm == "detached_iso_r8"

    class PR31Hooks:
        def __init__(self) -> None:
            self.det = ProprioHeld(tw=0.010, lift=0.010)
            self.last_grip = -1.0
            self.held = False
            self.apply_i1 = False

        def reset(self, meta_in=None):
            self.det = ProprioHeld(tw=0.010, lift=0.010)
            self.last_grip = -1.0
            self.held = False

        def rewrite(self, obs, meta_in):
            p = obs["prompt"].strip().lower()
            key = canon_to_key.get(p)
            if is_isolated:
                state["on"] = frozenset({key}) if key is not None else frozenset()
            else:
                state["on"] = frozenset({"shared"})
            self.apply_i1 = key is not None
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

    policy = GuidedPolicy(bk, hooks=PR31Hooks())
    warm(policy)
    print(f"[PR31-A VLA] Serving {arm} s{seed} (params={meta.get('total_trainable_params')}) on 127.0.0.1:{port}", flush=True)
    serve(policy, host="127.0.0.1", port=port)


def run_client(arm: str, seed: int, vla_port: int) -> None:
    """Evaluate one capacity-matched arm across base_goal (20 eps) + same_room_8 (40 eps) on disjoint starts."""
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv
    from openpi_client import image_tools
    from openpi_client import websocket_client_policy as wcp

    out_p = OUT_DIR / f"eval_{arm}__s{seed}.json"
    if out_p.exists():
        print(f"[PR31-A CLIENT] Skip existing {out_p}", flush=True)
        return

    cfg = SEED_START_CONFIG[seed]
    init_offset = int(cfg["init_offset"])
    n_trials = int(cfg["n_trials"])
    sim_seed = int(cfg["sim_seed"])

    client = wcp.WebsocketClientPolicy(host="127.0.0.1", port=vla_port)
    b_goal = benchmark.get_benchmark_dict()["libero_goal"]()
    b_90 = benchmark.get_benchmark_dict()["libero_90"]()

    def _quat2axisangle(quat):
        q = np.asarray(quat, dtype=np.float64)
        q3 = float(np.clip(q[3], -1.0, 1.0))
        den = math.sqrt(max(0.0, 1.0 - q3 * q3))
        if math.isclose(den, 0.0):
            return np.zeros(3, dtype=np.float64)
        return (q[:3] * 2.0 * math.acos(q3)) / den

    def _eval_ep(suite_obj, tid: int, init_idx: int, max_steps: int = 400) -> Dict:
        task = suite_obj.get_task(tid)
        init_states = suite_obj.get_task_init_states(tid)
        bddl = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
        env = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=256, camera_widths=256)
        env.seed(sim_seed + init_idx)
        env.reset()
        obs = env.set_init_state(init_states[init_idx % len(init_states)])
        for _ in range(10):
            obs, _, _, _ = env.step([0.0] * 6 + [-1.0])

        prompt = task.language
        plan: List[np.ndarray] = []
        done = False
        steps = 0
        for step in range(max_steps):
            steps = step + 1
            if not plan:
                img_a = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])
                img_w = np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1])
                img_a_224 = image_tools.convert_to_uint8(image_tools.resize_with_pad(img_a, 224, 224))
                img_w_224 = image_tools.convert_to_uint8(image_tools.resize_with_pad(img_w, 224, 224))
                state_vec = np.concatenate((
                    obs["robot0_eef_pos"],
                    _quat2axisangle(obs["robot0_eef_quat"]),
                    obs["robot0_gripper_qpos"],
                ))
                el = {
                    "observation/image": img_a_224,
                    "observation/wrist_image": img_w_224,
                    "observation/state": state_vec,
                    "prompt": prompt,
                    "meta/episode_start": (step == 0),
                }
                chunk = np.asarray(client.infer(el)["actions"], dtype=np.float64)
                plan = list(chunk[:5])
            act = plan.pop(0).tolist()
            obs, _, done, _ = env.step(act)
            if done:
                break
        env.close()
        return {
            "task_id": int(tid),
            "room": ROOM_OF_TASK.get(int(tid), "LIBERO_GOAL"),
            "init_idx": int(init_idx),
            "prompt": prompt,
            "success": bool(done),
            "steps": int(steps),
        }

    t0 = time.time()
    eps_by_reg: Dict[str, List[Dict]] = {"base_goal": [], "same_room_8": []}
    for tid in BASE_GOAL_TASKS:
        for k in range(n_trials):
            eps_by_reg["base_goal"].append(_eval_ep(b_goal, tid, init_offset + k))
    for tid in SAME_ROOM_8_TASKS:
        for k in range(n_trials):
            eps_by_reg["same_room_8"].append(_eval_ep(b_90, tid, init_offset + k))

    metrics = {
        reg: {
            "n": len(el),
            "sr_k": sum(int(e["success"]) for e in el),
            "sr_rate": round(sum(int(e["success"]) for e in el) / len(el), 4),
        }
        for reg, el in eps_by_reg.items()
    }
    payload = {
        "arm": arm, "seed": seed, "init_offset": init_offset, "sim_seed": sim_seed,
        "script_sha256": script_sha256(), "elapsed_sec": round(time.time() - t0, 1),
        "metrics": metrics, "episodes_by_regime": eps_by_reg,
    }
    out_p.write_text(json.dumps(payload, indent=2))
    print(f"[PR31-A SAVED] {out_p} | metrics={metrics}", flush=True)


def run_summarize() -> None:
    """Summarize PR31-A across all 3 seeds with 24-block (seed x task), 8-task exact 2^8, and McNemar tests."""
    from scipy.stats import binomtest

    seeds = [11, 22, 33]
    by_arm = {arm: [json.loads((OUT_DIR / f"eval_{arm}__s{s}.json").read_text()) for s in seeds] for arm in ARMS}

    def _contrast(arm_a: str, arm_b: str, reg: str) -> Dict:
        va, vb = [], []
        ba, bb = {}, {}
        ta, tb = {}, {}
        for da, db in zip(by_arm[arm_a], by_arm[arm_b]):
            sd = da["seed"]
            for ea, eb in zip(da["episodes_by_regime"][reg], db["episodes_by_regime"][reg]):
                xa, xb = int(ea["success"]), int(eb["success"])
                tid = int(ea["task_id"])
                va.append(xa); vb.append(xb)
                ba.setdefault((sd, tid), []).append(xa)
                bb.setdefault((sd, tid), []).append(xb)
                ta.setdefault(tid, []).append(xa)
                tb.setdefault(tid, []).append(xb)
        b = sum(1 for x, y in zip(va, vb) if x == 1 and y == 0)
        c = sum(1 for x, y in zip(va, vb) if x == 0 and y == 1)
        p_mcn = float(binomtest(b, b + c, 0.5).pvalue) if (b + c) else 1.0

        # Block permutation (seed x task): exact if <= 14 blocks, else 100k paired sign flips
        bkeys = sorted(ba.keys())
        bdiffs = np.array([np.mean(ba[k]) - np.mean(bb[k]) for k in bkeys])
        if len(bdiffs) <= 14:
            signs = ((np.arange(1 << len(bdiffs))[:, None] >> np.arange(len(bdiffs))) & 1) * 2 - 1
            p_blk = float((np.abs((signs * bdiffs).mean(axis=1)) >= abs(float(bdiffs.mean())) - 1e-12).mean())
        else:
            rng = np.random.default_rng(42)
            signs = rng.choice([-1, 1], size=(100000, len(bdiffs)))
            p_blk = float((np.abs((signs * bdiffs).mean(axis=1)) >= abs(float(bdiffs.mean())) - 1e-12).mean())

        # Exact task-level 2^T permutation
        tkeys = sorted(ta.keys())
        tdiffs = np.array([np.mean(ta[k]) - np.mean(tb[k]) for k in tkeys])
        tsigns = ((np.arange(1 << len(tdiffs))[:, None] >> np.arange(len(tdiffs))) & 1) * 2 - 1
        p_task = float((np.abs((tsigns * tdiffs).mean(axis=1)) >= abs(float(tdiffs.mean())) - 1e-12).mean())

        per_task = {
            f"t{k}": {"a": f"{sum(ta[k])}/{len(ta[k])}", "b": f"{sum(tb[k])}/{len(tb[k])}"}
            for k in tkeys
        }
        return {
            "n": len(va), "arm_a": arm_a, "arm_b": arm_b, "regime": reg,
            "k_a": sum(va), "k_b": sum(vb),
            "rate_a": round(sum(va) / len(va), 4), "rate_b": round(sum(vb) / len(vb), 4),
            "b": b, "c": c, "p_mcnemar": p_mcn,
            "n_blocks": len(bdiffs), "p_block_perm": round(p_blk, 6),
            "n_tasks": len(tdiffs), "p_task_perm_exact": round(p_task, 6),
            "per_task": per_task,
        }

    arm_summary = {}
    for arm in ARMS:
        arm_summary[arm] = {}
        for reg in ("base_goal", "same_room_8"):
            eps = [e for d in by_arm[arm] for e in d["episodes_by_regime"][reg]]
            by_t = {}
            by_r = {}
            for e in eps:
                by_t.setdefault(int(e["task_id"]), []).append(int(e["success"]))
                by_r.setdefault(e["room"], []).append(int(e["success"]))
            arm_summary[arm][reg] = {
                "n": len(eps),
                "sr_k": sum(int(e["success"]) for e in eps),
                "sr_rate": round(sum(int(e["success"]) for e in eps) / len(eps), 4),
                "by_room": {r: f"{sum(v)}/{len(v)}" for r, v in sorted(by_r.items())},
                "by_task": {f"t{k}": f"{sum(v)}/{len(v)}" for k, v in sorted(by_t.items())},
            }

    contrasts = {
        "H_R31_1_det_vs_replay_matched_r64_same8": _contrast("detached_iso_r8", "replay_matched_r64", "same_room_8"),
        "H_R31_2_det_vs_replay_tuned_r64_same8": _contrast("detached_iso_r8", "replay_tuned_r64", "same_room_8"),
        "H_R31_3_det_vs_mono_matched_r64_same8": _contrast("detached_iso_r8", "mono_matched_r64", "same_room_8"),
        "H_R31_4_det_vs_replay_matched_r64_base": _contrast("detached_iso_r8", "replay_matched_r64", "base_goal"),
        "H_R31_5_det_vs_replay_tuned_r64_base": _contrast("detached_iso_r8", "replay_tuned_r64", "base_goal"),
        "expl_det_vs_mono_matched_r64_base": _contrast("detached_iso_r8", "mono_matched_r64", "base_goal"),
        "expl_tuned_vs_matched_replay_same8": _contrast("replay_tuned_r64", "replay_matched_r64", "same_room_8"),
    }
    summary = {
        "script_sha256": script_sha256(), "seeds": seeds,
        "tasks": SAME_ROOM_8_TASKS, "arm_summary": arm_summary, "contrasts": contrasts,
    }
    out_p = OUT_DIR / "pr31_a_matched_cap_summary.json"
    out_p.write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["train", "serve_vla", "client", "summarize"])
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--arm", type=str, default="detached_iso_r8")
    ap.add_argument("--vla-port", type=int, default=9911)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if args.stage == "train":
        run_train(args.seed)
    elif args.stage == "serve_vla":
        run_serve_vla(args.arm, args.vla_port, args.seed)
    elif args.stage == "client":
        run_client(args.arm, args.seed, args.vla_port)
    elif args.stage == "summarize":
        run_summarize()


if __name__ == "__main__":
    main()
