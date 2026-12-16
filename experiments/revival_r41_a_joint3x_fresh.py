"""PR41-A: Converged 3x-Compute Joint-12 Baseline (9,000 Steps) & Fresh-Start All-12-Skill Continual Evaluation.

Directly addresses the matched-compute vs. 3x-compute joint-training question:
  1. Trains `joint_12task_3x_r96_rs_taskid` (20,496,384 trainable params, rank-96 rsLoRA, 9,000 total
     steps = 750 steps/task matching Replay 3x's exact compute budget, cosine LR 1e-4->1e-5, 6 LIBERO-Goal
     anchor frames/step, 3 seeds {11, 22, 33}).
  2. Evaluates ALL 4 architectures on 100% FRESH UNSEEN start indices (`inits[25..29]` s11, `[30..34]` s22,
     `[35..39]` s33; zero overlap with PR38-B/PR39-B/PR40-C's `inits[10..24]`) across ALL 12 continual
     skills (Kitchen4 + LivingRoom3 + LivingRoom6 = 180 eps/arm) + 4 Base skills (60 eps/arm = 240 eps/arm;
     960 live episodes total) behind the EXACT same live 16-skill Qwen2.5-VL-7B router:
       - `l4_skills_r8`      (zero-replay, 250 steps/task, 12x r8 isolated adapters)
       - `replay_3x_r96`     (750 steps/task, 3x-compute replay, 1x r96)
       - `joint_12_1x_r96`   (3,000 steps = 250/task simultaneous joint + anchor, 1x r96)
       - `joint_12_3x_r96`   (9,000 steps = 750/task simultaneous joint + anchor, 1x r96)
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
    OUT_DIR as PR38B_DIR,
    ROOM_OF_TASK,
    SAME_ROOM_12_TASKS,
    SKILL_BY_LETTER,
    _encode_png_b64,
    _post_json,
    format_taskid_prompt,
    rslora_scale,
)
from revival_r39_b_sanity_and_joint_upper import (  # noqa: E402
    OUT_DIR as PR39B_DIR,
    run_serve_ckpt,
)

OUT_DIR = REPO / "results" / "revival" / "r41_a_joint3x_fresh"
OUT_DIR.mkdir(parents=True, exist_ok=True)

SEEDS = (11, 22, 33)
FRESH_START_CONFIG = {
    11: {"init_offset": 25, "sim_seed": 401},
    22: {"init_offset": 30, "sim_seed": 502},
    33: {"init_offset": 35, "sim_seed": 603},
}
ARMS = (
    "l4_skills_r8",
    "replay_3x_r96",
    "joint_12_1x_r96",
    "joint_12_3x_r96",
)


def script_sha256() -> str:
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def ckpt_for_arm(arm: str, seed: int) -> Path:
    if arm == "l4_skills_r8":
        return PR38B_DIR / f"ckpts_s{seed}" / "detached_iso_r8_routed.pt"
    if arm == "replay_3x_r96":
        return PR38B_DIR / f"ckpts_s{seed}" / "replay_3x_r96_rs_taskid.pt"
    if arm == "joint_12_1x_r96":
        return PR39B_DIR / f"ckpts_s{seed}" / "joint_12task_r96_rs_taskid.pt"
    if arm == "joint_12_3x_r96":
        return OUT_DIR / f"ckpts_s{seed}" / "joint_12task_3x_r96_rs_taskid.pt"
    raise ValueError(f"Unknown arm {arm}")


def run_train_joint3x(seed: int) -> None:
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
    ckpt_p = ckpt_for_arm("joint_12_3x_r96", seed)
    ckpt_p.parent.mkdir(parents=True, exist_ok=True)
    if ckpt_p.exists():
        print(f"[PR41-A JOINT3X] Skip existing {ckpt_p}", flush=True)
        return

    t0 = time.time()
    rank = 96
    scale = rslora_scale(rank)
    total_steps = 9000  # Exact 3x compute parity with Replay 3x (12 tasks x 750 steps)!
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
        if (st + 1) % 1500 == 0:
            print(f"[PR41-A JOINT3X] s{seed} step {st+1}/{total_steps} loss={float(np.mean(losses[-100:])):.4f}", flush=True)

    meta = {
        "arm": "joint_12task_3x_r96_rs_taskid", "rung": "rung1_shared", "k": 5, "rank": rank,
        "lora_scale": scale, "steps": total_steps, "lr": lr, "seed": seed,
        "use_taskid_prefix": True, "tasks": SAME_ROOM_12_TASKS,
        "total_trainable_params": int(total_trainable),
        "loss_start": round(float(np.mean(losses[:50])), 4),
        "loss_end": round(float(np.mean(losses[-100:])), 4),
        "script_sha256": script_sha256(), "elapsed_sec": round(time.time() - t0, 1),
    }
    save_banks(banks, ["shared"], str(ckpt_p), meta)
    print(f"[PR41-A JOINT3X] Saved {ckpt_p} params={total_trainable:,} ({time.time()-t0:.1f}s)", flush=True)


def run_eval_fresh(arm: str, seed: int, vla_port: int, router_port: int) -> None:
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv
    from openpi_client import image_tools
    from openpi_client import websocket_client_policy as wcp
    from revival_r39_c_unified_hybrid_l4 import _quat2axisangle

    assert arm in ARMS
    out_p = OUT_DIR / f"eval_{arm}__s{seed}.json"
    if out_p.exists():
        print(f"[PR41-A EVAL] Skip existing {out_p}", flush=True)
        return

    t0 = time.time()
    cfg = FRESH_START_CONFIG[seed]
    init_offset = int(cfg["init_offset"])
    sim_seed = int(cfg["sim_seed"])
    use_taskid_prefix = (arm != "l4_skills_r8")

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
                        exec_prompt = format_taskid_prompt(pred_letter, sk["prompt"]) if use_taskid_prefix else sk["prompt"]
                        akey = sk["adapter_key"] if arm == "l4_skills_r8" else "shared"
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
                                    "meta/adapter_key": akey,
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
            print(f"  [PR41-A] {arm} s{seed} {suite_name}:{tid} SR={tk_k}/5 route={tk_r}/5", flush=True)
        return eps

    base_eps = _eval_suite(b_goal, "libero_goal", BASE_GOAL_TASKS)
    same12_eps = _eval_suite(b_90, "libero_90", SAME_ROOM_12_TASKS)
    res = {
        "arm": arm, "seed": seed, "init_offset": init_offset, "sim_seed": sim_seed,
        "base_k": sum(int(e["success"]) for e in base_eps), "base_n": len(base_eps),
        "base_route_k": sum(int(e["routed_ok"]) for e in base_eps),
        "same12_k": sum(int(e["success"]) for e in same12_eps), "same12_n": len(same12_eps),
        "same12_route_k": sum(int(e["routed_ok"]) for e in same12_eps),
        "base_eps": base_eps, "same12_eps": same12_eps,
        "elapsed_sec": round(time.time() - t0, 1), "script_sha256": script_sha256(),
    }
    tmp = out_p.with_suffix(f".tmp.{os.getpid()}.json")
    tmp.write_text(json.dumps(res, indent=2))
    os.replace(tmp, out_p)
    print(f"[PR41-A DONE] {arm} s{seed}: same12={res['same12_k']}/{res['same12_n']} base={res['base_k']}/{res['base_n']}", flush=True)


def _exact_mcnemar(a: List[int], b: List[int], one_sided_b_gt_a: bool = False) -> Dict:
    n10 = sum(1 for x, y in zip(a, b) if x == 1 and y == 0)
    n01 = sum(1 for x, y in zip(a, b) if x == 0 and y == 1)
    n = n10 + n01
    if n == 0:
        p = 1.0
    elif one_sided_b_gt_a:
        p = sum(math.comb(n, k) for k in range(n01, n + 1)) / (2 ** n)
    else:
        lo = min(n10, n01)
        p = min(1.0, 2.0 * sum(math.comb(n, k) for k in range(0, lo + 1)) / (2 ** n))
    return {"n": len(a), "a_k": sum(a), "b_k": sum(b), "n10": n10, "n01": n01, "p_raw": p}


def _exact_task12_perm(vec_a: List[float], vec_b: List[float], two_sided: bool = True) -> Dict:
    diffs = [b - a for a, b in zip(vec_a, vec_b)]
    obs = sum(diffs) / len(diffs)
    m = len(diffs)
    cnt = 0
    for mask in range(1 << m):
        val = sum(diffs[i] if (mask >> i) & 1 else -diffs[i] for i in range(m)) / m
        if two_sided:
            if abs(val) >= abs(obs) - 1e-12:
                cnt += 1
        else:
            if val >= obs - 1e-12:
                cnt += 1
    wins = sum(1 for d in diffs if d > 1e-12)
    losses = sum(1 for d in diffs if d < -1e-12)
    ties = m - wins - losses
    return {"mean_diff": round(obs, 4), "wins": wins, "losses": losses, "ties": ties, "p_perm": cnt / (1 << m)}


def run_summarize() -> None:
    by_arm = {}
    for arm in ARMS:
        s12, base, per_seed = [], [], {}
        by_task = {tid: [] for tid in SAME_ROOM_12_TASKS}
        for seed in SEEDS:
            d = json.loads((OUT_DIR / f"eval_{arm}__s{seed}.json").read_text())
            per_seed[str(seed)] = {"same12_k": d["same12_k"], "base_k": d["base_k"], "route_same12": d["same12_route_k"]}
            for e in d["same12_eps"]:
                s12.append(int(e["success"]))
                by_task[int(e["task_id"])].append(int(e["success"]))
            for e in d["base_eps"]:
                base.append(int(e["success"]))
        by_arm[arm] = {
            "same12_k": sum(s12), "same12_n": len(s12), "same12_sr": round(sum(s12) / len(s12), 4),
            "base_k": sum(base), "base_n": len(base), "base_sr": round(sum(base) / len(base), 4),
            "per_seed": per_seed,
            "per_task_k": {str(tid): sum(v) for tid, v in by_task.items()},
            "s12_vec": s12, "base_vec": base,
            "task12_rates": [sum(by_task[tid]) / len(by_task[tid]) for tid in SAME_ROOM_12_TASKS],
        }

    contrasts = {
        "H_R41A_1_l4_vs_rep3x_same12_fresh": {
            **_exact_mcnemar(by_arm["replay_3x_r96"]["s12_vec"], by_arm["l4_skills_r8"]["s12_vec"], one_sided_b_gt_a=True),
            "task12": _exact_task12_perm(by_arm["replay_3x_r96"]["task12_rates"], by_arm["l4_skills_r8"]["task12_rates"], two_sided=False),
        },
        "H_R41A_2_l4_vs_joint3x_same12_fresh": {
            **_exact_mcnemar(by_arm["joint_12_3x_r96"]["s12_vec"], by_arm["l4_skills_r8"]["s12_vec"], one_sided_b_gt_a=False),
            "task12": _exact_task12_perm(by_arm["joint_12_3x_r96"]["task12_rates"], by_arm["l4_skills_r8"]["task12_rates"], two_sided=True),
        },
        "H_R41A_3_l4_vs_joint3x_base_fresh": _exact_mcnemar(by_arm["joint_12_3x_r96"]["base_vec"], by_arm["l4_skills_r8"]["base_vec"], one_sided_b_gt_a=False),
        "H_R41A_4_joint3x_vs_joint1x_same12_fresh": {
            **_exact_mcnemar(by_arm["joint_12_1x_r96"]["s12_vec"], by_arm["joint_12_3x_r96"]["s12_vec"], one_sided_b_gt_a=False),
            "task12": _exact_task12_perm(by_arm["joint_12_1x_r96"]["task12_rates"], by_arm["joint_12_3x_r96"]["task12_rates"], two_sided=True),
        },
        "H_R41A_5_l4_vs_rep3x_base_fresh": _exact_mcnemar(by_arm["replay_3x_r96"]["base_vec"], by_arm["l4_skills_r8"]["base_vec"], one_sided_b_gt_a=True),
    }
    out = {
        "arms": {a: {k: v for k, v in d.items() if k not in ("s12_vec", "base_vec", "task12_rates")} for a, d in by_arm.items()},
        "contrasts": contrasts,
        "script_sha256": script_sha256(),
    }
    (OUT_DIR / "pr41_a_summary.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["train_joint3x", "serve_ckpt", "eval_fresh", "summarize"])
    ap.add_argument("--arm", default="")
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--port", type=int, default=15500)
    ap.add_argument("--vla-port", type=int, default=15500)
    ap.add_argument("--router-port", type=int, default=15900)
    args = ap.parse_args()
    if args.stage == "train_joint3x":
        run_train_joint3x(args.seed)
    elif args.stage == "serve_ckpt":
        run_serve_ckpt(str(ckpt_for_arm(args.arm, args.seed)), args.port)
    elif args.stage == "eval_fresh":
        run_eval_fresh(args.arm, args.seed, args.vla_port, args.router_port)
    else:
        run_summarize()
