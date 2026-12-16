"""PR39-B: PR38-B Single-Task r96 rsLoRA Sanity Check (t55) + 3-Seed 12-Skill Joint Multi-Task Upper Bound.

Directly closes Round-39 critique M10 + adversarial reviewer request:
  1. Single-task r96 rsLoRA sanity check on LIBERO-90 task t55 (`alphabet_soup -> tray`, 250 steps,
     10 live rollouts, seed 11) confirming rank-96 rsLoRA trains cleanly in isolation.
  2. Joint Multi-Task `r96 rsLoRA` Upper Bound (`joint_12task_r96_rs_taskid`, bit-identical 20,496,384
     trainable params, simultaneous uniform sampling over all 12 LIBERO-90 tasks + LIBERO-Goal anchor
     replay for 3,000 total steps = matched to 12 x 250 steps, 3 seeds {11, 22, 33}), evaluated through
     the EXACT same live 16-skill Qwen2.5-VL-7B router on the exact same 180 same-12 + 60 base episodes
     (240 live episodes total) to establish the simultaneous-training ceiling alongside PR38-B's
     continual arms (Sequential 8/180, 1x Replay 60/180, 3x Replay 62/180, Zero-Replay L4-Skills 90/180).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "experiments"))

from revival_r38_b_12skill_continual import (  # noqa: E402
    BASE_GOAL_TASKS,
    LETTER_BY_TASK,
    OUT_DIR as PR38B_DIR,
    ROOM_OF_TASK,
    SAME_ROOM_12_TASKS,
    SEED_START_CONFIG,
    SKILL_BY_LETTER,
    SKILL_LIBRARY,
    _encode_png_b64,
    _post_json,
    format_taskid_prompt,
    rslora_scale,
    run_serve_router,
)

OUT_DIR = REPO / "results" / "revival" / "r39_b_sanity_and_joint_upper"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def script_sha256() -> str:
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def run_train_t55_sanity(seed: int = 11) -> None:
    import torch
    from lifelong_ood.experts.lora import add_node, keys_on
    from lifelong_ood.policy import adapt as AD
    from lifelong_ood.policy import data as D
    from lifelong_ood.policy.backbone import Prefix
    from revival_ablate_serve import load_backbone
    from revival_fewshot_vla import get_wrist_span, inject_rung_lora, load_l90_task_data, save_banks

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    ckpt_p = OUT_DIR / f"sanity_t55_r96_s{seed}.pt"
    if ckpt_p.exists():
        print(f"[PR39-B SANITY TRAIN] Skip existing {ckpt_p}", flush=True)
        return
    t0 = time.time()
    rank = 96
    scale = rslora_scale(rank)
    steps = 250
    lr = 1e-4
    batch = 16

    bk = load_backbone("smolvla", device="cuda")
    norm = D.Norm.for_backbone(bk)
    demos90 = D.Demos90()
    obs_l, chunks_f, held_a, txt = load_l90_task_data(bk, norm, demos90, 55, k_demos=5, stride=2, augment_jitter=True, seed=seed)
    pref_txt = format_taskid_prompt("E", txt)
    obs_l = [{**o, "prompt": pref_txt} for o in obs_l]

    state, banks = inject_rung_lora(bk, "smolvla", "rung1_shared")
    shared_params = add_node(banks, "shared", rank=rank)
    total_trainable = sum(p.numel() for p in shared_params)
    opt = torch.optim.AdamW(shared_params, lr=lr, weight_decay=1e-4)
    rng = np.random.default_rng(seed)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    torch.manual_seed(seed)

    bank = AD.LazyPrefixBank(bk, obs_l)
    A_t = torch.as_tensor(chunks_f, dtype=torch.float32, device=bk.device)
    on = keys_on(state, {"shared": scale})
    losses = []
    for _ in range(steps):
        idx = rng.integers(0, len(obs_l), size=min(batch, len(obs_l)))
        a = A_t[idx]
        t_f, eps = AD._flow_batch(len(idx), bk.H, bk.A, gen, bk.device)
        xt = t_f[:, None, None] * eps + (1.0 - t_f[:, None, None]) * a
        u = (eps - a).reshape(len(idx), -1)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            pre = bank.take(idx)
            h_batch = held_a[idx]
            if h_batch.any():
                ws, we = get_wrist_span(bk, "smolvla", int(pre.pad_masks.shape[1]))
                if we > ws:
                    pm = pre.pad_masks.clone()
                    pm[torch.as_tensor(h_batch, device=pm.device), ws:we] = False
                    pre = Prefix(state=pre.state, pad_masks=pm, kv=pre.kv, n=pre.n)
            with on():
                v = bk.v_full(xt, t_f, pre)
            loss = AD.flow_loss(bk, v, u, xt, t_f)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(shared_params, 1.0)
        opt.step()
        losses.append(float(loss.detach()))

    meta = {
        "arm": "sanity_t55_r96_rs", "rung": "rung1_shared", "task_id": 55, "rank": rank, "lora_scale": scale,
        "steps": steps, "lr": lr, "seed": seed, "total_trainable_params": int(total_trainable),
        "loss_start": round(losses[0], 4), "loss_end": round(losses[-1], 4),
        "script_sha256": script_sha256(), "elapsed_sec": round(time.time() - t0, 1),
    }
    save_banks(banks, ["shared"], str(ckpt_p), meta)
    print(f"[PR39-B SANITY TRAIN] Saved {ckpt_p} params={total_trainable:,} loss={losses[0]:.4f}->{losses[-1]:.4f}", flush=True)


def run_train_joint(seed: int) -> None:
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
    ckpt_p = ckpt_dir / "joint_12task_r96_rs_taskid.pt"
    if ckpt_p.exists():
        print(f"[PR39-B JOINT] Skip existing {ckpt_p}", flush=True)
        return

    t0 = time.time()
    rank = 96
    scale = rslora_scale(rank)
    total_steps = 3000  # Exact match to 12 tasks x 250 steps (simultaneous multi-task upper bound!)
    lr = 1e-4
    batch = 16

    bk = load_backbone("smolvla", device="cuda")
    norm = D.Norm.for_backbone(bk)
    demos90 = D.Demos90()

    task_banks = []
    for tid in SAME_ROOM_12_TASKS:
        obs_l, chunks_f, held_a, txt = load_l90_task_data(bk, norm, demos90, tid, k_demos=5, stride=2, augment_jitter=True, seed=seed)
        letter = LETTER_BY_TASK[("libero_90", tid)]
        pref_txt = format_taskid_prompt(letter, txt)
        obs_l = [{**o, "prompt": pref_txt} for o in obs_l]
        task_banks.append((tid, letter, AD.LazyPrefixBank(bk, obs_l), torch.as_tensor(chunks_f, dtype=torch.float32, device=bk.device), held_a))

    a_obs, anchor_chunks = load_anchor_data(bk, norm, n_frames=96, seed=seed)
    anchor_bank = AD.LazyPrefixBank(bk, a_obs)

    state, banks = inject_rung_lora(bk, "smolvla", "rung1_shared")
    shared_params = add_node(banks, "shared", rank=rank)
    total_trainable = sum(p.numel() for p in shared_params)
    opt = torch.optim.AdamW(shared_params, lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=1e-5)

    rng = np.random.default_rng(seed)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    torch.manual_seed(seed)
    on = keys_on(state, {"shared": scale})
    losses = []

    for st in range(total_steps):
        # Sample one of the 12 LIBERO-90 tasks uniformly + anchor batch
        t_pick = int(rng.integers(0, len(task_banks)))
        _, _, bank, A_t, held_a = task_banks[t_pick]
        idx = rng.integers(0, bank.n, size=min(batch, bank.n))
        a = A_t[idx]
        t_f, eps = AD._flow_batch(len(idx), bk.H, bk.A, gen, bk.device)
        xt = t_f[:, None, None] * eps + (1.0 - t_f[:, None, None]) * a
        u = (eps - a).reshape(len(idx), -1)

        rb_sz = max(6, batch // 2)
        jr = rng.integers(0, anchor_bank.n, size=min(rb_sz, anchor_bank.n))
        ra = torch.as_tensor(anchor_chunks[jr], dtype=torch.float32, device=bk.device)
        tr, er = AD._flow_batch(len(jr), bk.H, bk.A, gen, bk.device)
        xr = tr[:, None, None] * er + (1.0 - tr[:, None, None]) * ra
        ur = (er - ra).reshape(len(jr), -1)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            pre = bank.take(idx)
            h_batch = held_a[idx]
            if h_batch.any():
                ws, we = get_wrist_span(bk, "smolvla", int(pre.pad_masks.shape[1]))
                if we > ws:
                    pm = pre.pad_masks.clone()
                    pm[torch.as_tensor(h_batch, device=pm.device), ws:we] = False
                    pre = Prefix(state=pre.state, pad_masks=pm, kv=pre.kv, n=pre.n)
            rpre = anchor_bank.take(jr)
            with on():
                v = bk.v_full(xt, t_f, pre)
                vr = bk.v_full(xr, tr, rpre)
            loss = 0.75 * AD.flow_loss(bk, v, u, xt, t_f) + 0.25 * AD.flow_loss(bk, vr, ur, xr, tr)

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(shared_params, 1.0)
        opt.step()
        sched.step()
        losses.append(float(loss.detach()))
        if (st + 1) % 600 == 0:
            print(f"[PR39-B JOINT] s{seed} step {st+1}/{total_steps} loss={float(np.mean(losses[-100:])):.4f}", flush=True)

    meta = {
        "arm": "joint_12task_r96_rs_taskid", "rung": "rung1_shared", "k": 5, "rank": rank,
        "lora_scale": scale, "steps": total_steps, "lr": lr, "seed": seed,
        "use_taskid_prefix": True, "tasks": SAME_ROOM_12_TASKS,
        "total_trainable_params": int(total_trainable),
        "script_sha256": script_sha256(), "elapsed_sec": round(time.time() - t0, 1),
    }
    save_banks(banks, ["shared"], str(ckpt_p), meta)
    print(f"[PR39-B JOINT] Saved {ckpt_p} params={total_trainable:,} ({time.time()-t0:.1f}s)", flush=True)


def run_serve_ckpt(ckpt_path: str, port: int) -> None:
    from lifelong_ood.policy.backbone import Prefix
    from lifelong_ood.policy.parts_flow import ProprioHeld
    from lifelong_ood.policy.serve import GuidedPolicy, serve, warm
    from revival_ablate_serve import load_backbone
    from revival_fewshot_vla import get_wrist_span, load_banks

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    bk = load_backbone("smolvla", device="cuda")
    state, _banks, meta = load_banks(bk, "smolvla", ckpt_path)
    scale = float(meta["lora_scale"])

    class SharedHooks:
        def __init__(self) -> None:
            self.det = ProprioHeld(tw=0.010, lift=0.010)
            self.last_grip = -1.0
            self.held = False
            self.apply_i1 = False

        def reset(self, meta_in=None):
            self.det = ProprioHeld(tw=0.010, lift=0.010)
            self.last_grip = -1.0
            self.held = False
            self.apply_i1 = bool((meta_in or {}).get("adapter_key"))

        def rewrite(self, obs, meta_in):
            if "adapter_key" in meta_in:
                rk = meta_in["adapter_key"]
                self.apply_i1 = bool(rk and rk != "NONE")
            state["on"] = {"shared": scale}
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

    gp = GuidedPolicy(bk, hooks=SharedHooks())
    warm(gp)
    print(f"[PR39-B VLA] Serving {ckpt_path} on 127.0.0.1:{port} (scale={scale:.4f})", flush=True)
    serve(gp, port, host="127.0.0.1")


def run_eval_sanity(vla_port: int, seed: int = 11) -> None:
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv
    from openpi_client import image_tools
    from openpi_client.websocket_client_policy import WebsocketClientPolicy

    t0 = time.time()
    policy = WebsocketClientPolicy(host="127.0.0.1", port=vla_port)
    b90 = benchmark.get_benchmark_dict()["libero_90"]()
    task = b90.get_task(55)
    bddl = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
    inits = b90.get_task_init_states(55)
    prompt = format_taskid_prompt("E", task.language)

    eps = []
    for k in range(10):
        s_idx = 10 + k
        env = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=256, camera_widths=256)
        try:
            env.seed(101 + s_idx)
            env.reset()
            obs = env.set_init_state(inits[s_idx % len(inits)])
            for _ in range(10):
                obs, _, _, _ = env.step([0.0] * 6 + [-1.0])
            done = False
            steps = 0
            chunk = []
            for step in range(400):
                steps = step + 1
                if not chunk:
                    img = image_tools.convert_to_uint8(image_tools.resize_with_pad(np.ascontiguousarray(obs["agentview_image"][::-1, ::-1]), 224, 224))
                    wimg = image_tools.convert_to_uint8(image_tools.resize_with_pad(np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1]), 224, 224))
                    st = np.concatenate((obs["robot0_eef_pos"], _quat2axisangle(obs["robot0_eef_quat"]), obs["robot0_gripper_qpos"]))
                    out = policy.infer({
                        "observation/image": img, "observation/wrist_image": wimg, "observation/state": st,
                        "prompt": prompt, "meta/episode_start": (step == 0), "meta/adapter_key": "l90_55",
                    })
                    chunk = list(np.asarray(out["actions"], dtype=np.float64)[:5])
                act = chunk.pop(0)
                obs, _, done, _ = env.step(act.tolist())
                if done:
                    break
            eps.append({"init_idx": s_idx, "success": bool(done), "steps": int(steps)})
        finally:
            env.close()

    res = {
        "arm": "sanity_t55_r96_rs", "task_id": 55, "seed": seed,
        "k": sum(int(e["success"]) for e in eps), "n": len(eps),
        "sr": round(sum(int(e["success"]) for e in eps) / len(eps), 4),
        "episodes": eps, "elapsed_sec": round(time.time() - t0, 1),
        "script_sha256": script_sha256(),
    }
    p = OUT_DIR / f"eval_sanity_t55_r96_s{seed}.json"
    p.write_text(json.dumps(res, indent=2))
    print(f"[PR39-B SANITY EVAL] t55 r96 rsLoRA: {res['k']}/{res['n']} ({res['sr']*100:.1f}%)", flush=True)


def _quat2axisangle(quat: np.ndarray) -> np.ndarray:
    import math
    q = np.asarray(quat, dtype=np.float64)
    q3 = float(np.clip(q[3], -1.0, 1.0))
    den = math.sqrt(max(0.0, 1.0 - q3 * q3))
    if math.isclose(den, 0.0):
        return np.zeros(3, dtype=np.float64)
    return (q[:3] * 2.0 * math.acos(q3)) / den


def run_eval_joint(vla_port: int, router_port: int, seed: int) -> None:
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv
    from openpi_client import image_tools
    from openpi_client.websocket_client_policy import WebsocketClientPolicy

    t0 = time.time()
    cfg = SEED_START_CONFIG[seed]
    init_offset = cfg["init_offset"]
    n_trials = cfg["n_trials"]
    sim_seed = cfg["sim_seed"]

    policy = WebsocketClientPolicy(host="127.0.0.1", port=vla_port)
    router_url = f"http://127.0.0.1:{router_port}/route"
    b_goal = benchmark.get_benchmark_dict()["libero_goal"]()
    b_90 = benchmark.get_benchmark_dict()["libero_90"]()

    def _eval_group(suite_name: str, bench, tids: List[int]) -> List[Dict]:
        eps = []
        for tid in tids:
            task = bench.get_task(tid)
            bddl = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
            inits = bench.get_task_init_states(tid)
            true_letter = LETTER_BY_TASK[(suite_name, tid)]
            for k in range(n_trials):
                s_idx = init_offset + k
                env = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=256, camera_widths=256)
                try:
                    env.seed(sim_seed + s_idx)
                    env.reset()
                    obs = env.set_init_state(inits[s_idx % len(inits)])
                    for _ in range(10):
                        obs, _, _, _ = env.step([0.0] * 6 + [-1.0])
                    up_rgb = np.ascontiguousarray(obs["agentview_image"][::-1])
                    r = _post_json(router_url, {"png_b64": _encode_png_b64(up_rgb), "user_prompt": task.language})
                    routed_ok = (r["letter"] == true_letter)
                    if r["decision"] == "HALT":
                        eps.append({
                            "suite": suite_name, "task_id": tid, "init_idx": s_idx,
                            "room": ROOM_OF_TASK.get(tid, "BASE"),
                            "expected_letter": true_letter, "gate_letter": r["letter"],
                            "routing_correct": False, "halted": True, "success": False, "steps": 0,
                        })
                        continue
                    akey = r["adapter_key"] if r["adapter_key"] is not None else "NONE"
                    prompt = format_taskid_prompt(r["letter"], r["canon_prompt"]) if r["adapter_key"] is not None else r["canon_prompt"]
                    done = False
                    steps = 0
                    chunk = []
                    for step in range(400):
                        steps = step + 1
                        if not chunk:
                            img = image_tools.convert_to_uint8(image_tools.resize_with_pad(np.ascontiguousarray(obs["agentview_image"][::-1, ::-1]), 224, 224))
                            wimg = image_tools.convert_to_uint8(image_tools.resize_with_pad(np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1]), 224, 224))
                            st = np.concatenate((obs["robot0_eef_pos"], _quat2axisangle(obs["robot0_eef_quat"]), obs["robot0_gripper_qpos"]))
                            out = policy.infer({
                                "observation/image": img, "observation/wrist_image": wimg, "observation/state": st,
                                "prompt": prompt, "meta/episode_start": (step == 0), "meta/adapter_key": akey,
                            })
                            chunk = list(np.asarray(out["actions"], dtype=np.float64)[:5])
                        act = chunk.pop(0)
                        obs, _, done, _ = env.step(act.tolist())
                        if done:
                            break
                    eps.append({
                        "suite": suite_name, "task_id": tid, "init_idx": s_idx,
                        "room": ROOM_OF_TASK.get(tid, "BASE"),
                        "expected_letter": true_letter, "gate_letter": r["letter"],
                        "routing_correct": bool(routed_ok), "halted": False, "success": bool(done), "steps": int(steps),
                    })
                finally:
                    env.close()
        return eps

    base4 = _eval_group("libero_goal", b_goal, BASE_GOAL_TASKS)
    same12 = _eval_group("libero_90", b_90, SAME_ROOM_12_TASKS)
    res = {
        "arm": "joint_12task_r96_rs_taskid", "seed": seed,
        "same12_k": sum(int(e["success"]) for e in same12), "same12_n": len(same12),
        "same12_route_ok": sum(int(e["routing_correct"]) for e in same12),
        "base_k": sum(int(e["success"]) for e in base4), "base_n": len(base4),
        "base_route_ok": sum(int(e["routing_correct"]) for e in base4),
        "same12_eps": same12, "base_eps": base4,
        "elapsed_sec": round(time.time() - t0, 1),
        "script_sha256": script_sha256(),
    }
    p = OUT_DIR / f"eval_joint_12task_r96_rs_taskid__s{seed}.json"
    p.write_text(json.dumps(res, indent=2))
    print(f"[PR39-B JOINT EVAL] s{seed}: same12={res['same12_k']}/{res['same12_n']} (route {res['same12_route_ok']}) base={res['base_k']}/{res['base_n']}", flush=True)


def run_summarize() -> None:
    from scipy.stats import binomtest

    san = json.loads((OUT_DIR / "eval_sanity_t55_r96_s11.json").read_text())
    joint_runs = [json.loads((OUT_DIR / f"eval_joint_12task_r96_rs_taskid__s{s}.json").read_text()) for s in (11, 22, 33)]
    l4_runs = [json.loads((PR38B_DIR / f"eval_detached_iso_r8_routed__s{s}.json").read_text()) for s in (11, 22, 33)]

    j_s12 = np.asarray([int(e["success"]) for r in joint_runs for e in r["same12_eps"]], dtype=int)
    j_b4 = np.asarray([int(e["success"]) for r in joint_runs for e in r["base_eps"]], dtype=int)
    l4_s12_a = np.asarray([int(e["success"]) for r in l4_runs for e in r["same12_eps"]], dtype=int)
    l4_b4_a = np.asarray([int(e["success"]) for r in l4_runs for e in r["base_eps"]], dtype=int)

    def _mcn(a, b):
        bc = int(np.sum((a == 1) & (b == 0)))
        cc = int(np.sum((a == 0) & (b == 1)))
        p2 = float(binomtest(bc, bc + cc, 0.5, alternative="two-sided").pvalue) if (bc + cc) > 0 else 1.0
        return {"a_k": int(a.sum()), "b_k": int(b.sum()), "n": int(len(a)), "b": bc, "c": cc, "p_2s": p2}

    summary = {
        "sanity_t55_r96": {"k": san["k"], "n": san["n"], "sr": san["sr"]},
        "joint_12task_r96": {
            "same12_k": int(j_s12.sum()), "same12_n": int(len(j_s12)), "same12_sr": round(float(j_s12.mean()), 4),
            "base_k": int(j_b4.sum()), "base_n": int(len(j_b4)), "base_sr": round(float(j_b4.mean()), 4),
            "per_seed_same12": [r["same12_k"] for r in joint_runs],
            "per_seed_base": [r["base_k"] for r in joint_runs],
            "route_ok_same12": sum(r["same12_route_ok"] for r in joint_runs),
        },
        "l4_vs_joint_same12": _mcn(l4_s12_a, j_s12),
        "l4_vs_joint_base": _mcn(l4_b4_a, j_b4),
        "script_sha256": script_sha256(),
    }
    sp = OUT_DIR / "pr39_b_summary.json"
    sp.write_text(json.dumps(summary, indent=2))
    print(f"[PR39-B SUMMARY] {json.dumps(summary, indent=2)}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=("train_sanity", "train_joint", "serve_router", "serve_ckpt", "eval_sanity", "eval_joint", "summarize"))
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--port", type=int, default=8120)
    ap.add_argument("--router-port", type=int, default=8121)
    ap.add_argument("--ckpt", default="")
    args = ap.parse_args()

    if args.stage == "train_sanity":
        run_train_t55_sanity(seed=args.seed)
    elif args.stage == "train_joint":
        run_train_joint(seed=args.seed)
    elif args.stage == "serve_router":
        run_serve_router(args.port)
    elif args.stage == "serve_ckpt":
        run_serve_ckpt(args.ckpt, args.port)
    elif args.stage == "eval_sanity":
        run_eval_sanity(args.port, seed=args.seed)
    elif args.stage == "eval_joint":
        run_eval_joint(args.port, args.router_port, seed=args.seed)
    elif args.stage == "summarize":
        run_summarize()


if __name__ == "__main__":
    main()
