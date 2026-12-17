"""PR43-A: Definitive 6-New-Seed Pinned-Node Continual & Equal-Compute Confirmation (3,840 Live Eps).

Directly resolves Round-42 D2, D3, and Section 4 "Path to 7":
  - 6 BRAND-NEW independent training seeds `{77, 88, 99, 101, 112, 123}` trained 100% from scratch
    on 450M SmolVLA at bit-identical 20,496,384 trainable parameters across all 4 arms:
      1. `l4_skills_r8`    (12 x r8 isolated adapters, 3,000 steps, 0 replay)
      2. `joint_12_1x_r96` (1 x r96 rsLoRA, 3,000 steps = EQUAL COMPUTE, [TASK_X] prefix)
      3. `replay_3x_r96`   (1 x r96 rsLoRA, 9,000 steps = 3x compute continual replay, [TASK_X] prefix)
      4. `joint_12_3x_r96` (1 x r96 rsLoRA, 9,000 steps = 3x compute simultaneous joint, [TASK_X] prefix)
  - 100% DISJOINT START STATES ACROSS ALL 6 SEEDS (0 shared starts between any two seeds!):
      s77 -> inits[20..24], s88 -> [25..29], s99 -> [30..34], s101 -> [35..39], s112 -> [40..44], s123 -> [45..49].
  - PINNED SINGLE PHYSICAL GPU HOST PER SEED + 2 INDEPENDENT EVAL REPLICATES PER CHECKPOINT:
      * Seeds {77, 88, 99} pinned to identical 8xL40S host `dynamics`; seeds {101, 112, 123} pinned to identical 8xL40S host `grom`.
      * Every checkpoint is evaluated TWICE (`rep=0`, `rep=1`) back-to-back on the exact same physical GPU,
        quantifying the exact single-node same-checkpoint noise floor AND halving evaluation variance!
  - BUG-FREE BASE PROMPTS (prefix applied ONLY when `use_taskid_prefix and adapter_key is not None`).
  - REGISTERED SEED-LEVEL PRIMARIES (Family 51, m=4, paired t-tests across N=6 independent seeds, df=5):
      * H-R43A-1 [PRIMARY, 1-sided seed-level t]: L4-Skills (3k) > equal-compute Joint-12 1x (3k)
      * H-R43A-2 [PRIMARY, 1-sided seed-level t]: L4-Skills (3k) > continual Replay-3x (9k)
      * H-R43A-3 [2-sided seed-level t + TOST ±5/±10]: L4-Skills (3k) vs. 9k Joint-12 3x
      * H-R43A-4 [2-sided seed-level t]: Bug-free base-4 retention (L4-Skills vs. 9k Joint-12 3x)
  - SECONDARY 12-SEED META-ANALYSIS combining all 12 independent training seeds {11,22,33,44,55,66,77,88,99,101,112,123} (df=11).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import socket
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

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
    rslora_scale,
)

OUT_DIR = REPO / "results" / "revival" / "r43_a_6seed_pinned"
OUT_DIR.mkdir(parents=True, exist_ok=True)

SEEDS_43 = (77, 88, 99, 101, 112, 123)
ARMS_43 = (
    "l4_skills_r8",
    "joint_12_1x_r96",
    "replay_3x_r96",
    "joint_12_3x_r96",
)
EXPECTED_PARAMS = 20_496_384

# 100% disjoint 5-start blocks across all 6 seeds (covering inits[20..49] with zero overlap!)
START_CONFIG_43 = {
    77:  {"init_offset": 20, "sim_seed_base": 1100},
    88:  {"init_offset": 25, "sim_seed_base": 1200},
    99:  {"init_offset": 30, "sim_seed_base": 1300},
    101: {"init_offset": 35, "sim_seed_base": 1400},
    112: {"init_offset": 40, "sim_seed_base": 1500},
    123: {"init_offset": 45, "sim_seed_base": 1600},
}


def script_sha256() -> str:
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def ckpt_path_for(arm: str, seed: int) -> Path:
    assert arm in ARMS_43, f"Unknown arm {arm}"
    return OUT_DIR / f"ckpts_s{seed}" / f"{arm}.pt"


def run_train(arm: str, seed: int) -> None:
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
    ckpt_p = ckpt_path_for(arm, seed)
    ckpt_p.parent.mkdir(parents=True, exist_ok=True)
    if ckpt_p.exists():
        print(f"[PR43-A TRAIN] Skip existing {ckpt_p}", flush=True)
        return

    t0 = time.time()
    bk = load_backbone("smolvla", device="cuda")
    norm = D.Norm.for_backbone(bk)
    demos90 = D.Demos90()

    is_isolated = (arm == "l4_skills_r8")
    is_replay = (arm == "replay_3x_r96")
    use_taskid_prefix = arm in ("joint_12_1x_r96", "joint_12_3x_r96", "replay_3x_r96")
    rank = 8 if is_isolated else 96
    scale = 1.0 if is_isolated else rslora_scale(rank)

    all_tids = list(SAME_ROOM_12_TASKS)
    all_demos = {}
    for tid in all_tids:
        letter = LETTER_BY_TASK[("libero_90", tid)]
        items = load_l90_task_data(demos90, norm, tid, k=5, seed=seed)
        if use_taskid_prefix:
            items = [{**it, "prompt": format_taskid_prompt(letter, it["prompt"])} for it in items]
        all_demos[tid] = items

    if is_isolated:
        banks = {}
        total_trainable = 0
        for tid in all_tids:
            torch.manual_seed(seed * 100 + tid)
            np.random.seed(seed * 100 + tid)
            bk_i = load_backbone("smolvla", device="cuda") if tid != all_tids[0] else bk
            mod_i = inject_rung_lora(bk_i, rank=rank, key=f"l90_{tid}", target_mode="all")
            n_tr = sum(p.numel() for p in mod_i.parameters() if p.requires_grad)
            total_trainable += n_tr
            ws = get_wrist_span(bk_i)
            AD.train_lora(
                bk_i, mod_i, all_demos[tid], steps=250, bs=16, lr=1e-4,
                seed=seed * 100 + tid, active_key=f"l90_{tid}",
                wrist_span=ws, prefix_fn=Prefix.from_batch,
            )
            banks[f"l90_{tid}"] = {k: v.detach().cpu() for k, v in mod_i.state_dict().items() if f".l90_{tid}." in k}
            if tid != all_tids[0]:
                del bk_i, mod_i
                torch.cuda.empty_cache()
        assert total_trainable == EXPECTED_PARAMS, f"Param mismatch: {total_trainable} != {EXPECTED_PARAMS}"
        save_banks(ckpt_p, banks, {"arm": arm, "seed": seed, "rank": rank, "scale": scale, "params": total_trainable, "steps": 3000})
    elif is_replay:
        torch.manual_seed(seed * 1000 + 3)
        np.random.seed(seed * 1000 + 3)
        anchor = load_anchor_data(norm, n_frames=96, seed=seed)
        mod = inject_rung_lora(bk, rank=rank, key="shared", target_mode="all")
        total_trainable = sum(p.numel() for p in mod.parameters() if p.requires_grad)
        assert total_trainable == EXPECTED_PARAMS, f"Param mismatch: {total_trainable} != {EXPECTED_PARAMS}"
        ws = get_wrist_span(bk)
        seen_tids: List[int] = []
        for step_idx, tid in enumerate(all_tids):
            seen_tids.append(tid)
            replay_pool = [it for prev in seen_tids[:-1] for it in all_demos[prev]]
            AD.train_lora(
                bk, mod, all_demos[tid], steps=750, bs=16, lr=1e-4,
                seed=seed * 1000 + step_idx * 37, active_key="shared",
                anchor_items=anchor, replay_items=replay_pool,
                scale_override=scale, wrist_span=ws, prefix_fn=Prefix.from_batch,
            )
        banks = {"shared": {k: v.detach().cpu() for k, v in mod.state_dict().items() if ".shared." in k}}
        save_banks(ckpt_p, banks, {"arm": arm, "seed": seed, "rank": rank, "scale": scale, "params": total_trainable, "steps": 9000})
    else:
        steps = 3000 if arm == "joint_12_1x_r96" else 9000
        torch.manual_seed(seed * 1000 + (11 if steps == 3000 else 33))
        np.random.seed(seed * 1000 + (11 if steps == 3000 else 33))
        anchor = load_anchor_data(norm, n_frames=96, seed=seed)
        mod = inject_rung_lora(bk, rank=rank, key="shared", target_mode="all")
        total_trainable = sum(p.numel() for p in mod.parameters() if p.requires_grad)
        assert total_trainable == EXPECTED_PARAMS, f"Param mismatch: {total_trainable} != {EXPECTED_PARAMS}"
        ws = get_wrist_span(bk)
        pooled = [it for tid in all_tids for it in all_demos[tid]]
        AD.train_lora(
            bk, mod, pooled, steps=steps, bs=16, lr=1e-4,
            seed=seed * 1000 + steps, active_key="shared",
            anchor_items=anchor, scale_override=scale,
            wrist_span=ws, prefix_fn=Prefix.from_batch,
        )
        banks = {"shared": {k: v.detach().cpu() for k, v in mod.state_dict().items() if ".shared." in k}}
        save_banks(ckpt_p, banks, {"arm": arm, "seed": seed, "rank": rank, "scale": scale, "params": total_trainable, "steps": steps})
    print(f"[PR43-A TRAIN DONE] {arm} s{seed}: params={EXPECTED_PARAMS:,} ({time.time()-t0:.1f}s) -> {ckpt_p}", flush=True)


def run_serve_ckpt(arm: str, seed: int, port: int) -> None:
    import torch
    from revival_ablate_serve import load_backbone
    from revival_r38_b_12skill_continual import PR38BHooks
    from lifelong_ood.policy import serve as S

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    ckpt_p = ckpt_path_for(arm, seed)
    assert ckpt_p.exists(), f"Missing ckpt {ckpt_p}"
    bk = load_backbone("smolvla", device="cuda")
    payload = torch.load(ckpt_p, map_location="cpu", weights_only=False)
    is_iso = (arm == "l4_skills_r8")
    hooks = PR38BHooks(bk, payload["banks"], payload["meta"], is_isolated=is_iso)
    print(f"[PR43-A SERVE] {arm} s{seed} on port {port} ({socket.gethostname()})", flush=True)
    S.serve_policy(bk, port=port, hooks=hooks)


def run_eval_2rep(arm: str, seed: int, vla_port: int, router_port: int) -> None:
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv
    from openpi_client import image_tools
    from openpi_client import websocket_client_policy as wcp
    from revival_r39_c_unified_hybrid_l4 import _quat2axisangle

    assert arm in ARMS_43 and seed in SEEDS_43
    out_p = OUT_DIR / f"eval_{arm}__s{seed}.json"
    if out_p.exists():
        print(f"[PR43-A EVAL] Skip existing {out_p}", flush=True)
        return

    t0 = time.time()
    cfg = START_CONFIG_43[seed]
    init_offset = int(cfg["init_offset"])
    sim_seed_base = int(cfg["sim_seed_base"])
    use_taskid_prefix = arm in ("joint_12_1x_r96", "joint_12_3x_r96", "replay_3x_r96")

    b_goal = benchmark.get_benchmark_dict()["libero_goal"]()
    b_90 = benchmark.get_benchmark_dict()["libero_90"]()
    client = wcp.WebsocketClientPolicy(host="127.0.0.1", port=vla_port)
    router_url = f"http://127.0.0.1:{router_port}/route"

    def _eval_one_rep(rep_idx: int) -> Dict[str, Any]:
        sim_seed = sim_seed_base + rep_idx * 500

        def _eval_suite(bench, suite_name: str, task_ids: List[int]) -> List[Dict[str, Any]]:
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
                            # Bug-free: NEVER prefix base LIBERO-Goal tasks (adapter_key is None)!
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
                                    img = image_tools.convert_to_uint8(image_tools.resize_with_pad(np.ascontiguousarray(obs["agentview_image"][::-1, ::-1]), 224, 224))
                                    wimg = image_tools.convert_to_uint8(image_tools.resize_with_pad(np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1]), 224, 224))
                                    st = np.concatenate((obs["robot0_eef_pos"], _quat2axisangle(obs["robot0_eef_quat"]), obs["robot0_gripper_qpos"]))
                                    resp = client.infer({
                                        "observation/image": img, "observation/wrist_image": wimg, "observation/state": st,
                                        "prompt": exec_prompt, "meta/episode_start": (step == 0), "meta/adapter_key": akey_send,
                                    })
                                    plan = list(np.asarray(resp["actions"], dtype=np.float64)[:5])
                                obs, _, done, _ = env.step(plan.pop(0).tolist())
                                if done:
                                    break
                        eps.append({
                            "rep": rep_idx, "suite": suite_name, "task_id": tid,
                            "room": ROOM_OF_TASK.get(tid, "base_goal"),
                            "init_idx": init_idx, "gt_letter": gt_letter, "pred_letter": pred_letter,
                            "routed_ok": bool(routed_ok), "success": bool(done), "steps": int(steps),
                        })
                    finally:
                        env.close()
            return eps

        base_eps = _eval_suite(b_goal, "libero_goal", BASE_GOAL_TASKS)
        same12_eps = _eval_suite(b_90, "libero_90", SAME_ROOM_12_TASKS)
        rep_res = {
            "rep": rep_idx, "sim_seed": sim_seed,
            "base_k": sum(e["success"] for e in base_eps), "base_n": len(base_eps),
            "base_route_k": sum(e["routed_ok"] for e in base_eps),
            "same12_k": sum(e["success"] for e in same12_eps), "same12_n": len(same12_eps),
            "same12_route_k": sum(e["routed_ok"] for e in same12_eps),
            "base_episodes": base_eps, "same12_episodes": same12_eps,
        }
        print(f"  [PR43-A] {arm} s{seed} rep={rep_idx}: same12={rep_res['same12_k']}/60 (route {rep_res['same12_route_k']}), base={rep_res['base_k']}/20", flush=True)
        return rep_res

    rep0 = _eval_one_rep(0)
    rep1 = _eval_one_rep(1)

    # Exact single-node same-checkpoint replicate discordance (measures exact noise floor!)
    s12_flips = sum(1 for a, b in zip(rep0["same12_episodes"], rep1["same12_episodes"]) if a["success"] != b["success"])
    base_flips = sum(1 for a, b in zip(rep0["base_episodes"], rep1["base_episodes"]) if a["success"] != b["success"])
    mean_s12_sr = 0.5 * (rep0["same12_k"] + rep1["same12_k"]) / 60.0
    mean_base_sr = 0.5 * (rep0["base_k"] + rep1["base_k"]) / 20.0

    res = {
        "arm": arm, "seed": seed, "hostname": socket.gethostname(),
        "init_offset": init_offset, "use_taskid_prefix": bool(use_taskid_prefix),
        "rep0_same12_k": rep0["same12_k"], "rep1_same12_k": rep1["same12_k"],
        "same12_mean_sr": round(mean_s12_sr, 6),
        "rep0_base_k": rep0["base_k"], "rep1_base_k": rep1["base_k"],
        "base_mean_sr": round(mean_base_sr, 6),
        "same12_rep_flips": int(s12_flips), "same12_rep_n": 60,
        "base_rep_flips": int(base_flips), "base_rep_n": 20,
        "reps": [rep0, rep1],
        "script_sha256": script_sha256(), "elapsed_sec": round(time.time() - t0, 1),
    }
    tmp = out_p.with_suffix(".tmp")
    tmp.write_text(json.dumps(res, indent=2))
    os.replace(tmp, out_p)
    print(
        f"[PR43-A DONE] {arm} s{seed} on {res['hostname']}: same12={rep0['same12_k']}/{rep1['same12_k']} "
        f"(mean {mean_s12_sr*100:.1f}%, flips {s12_flips}/60), base={rep0['base_k']}/{rep1['base_k']} ({res['elapsed_sec']}s)",
        flush=True,
    )


def _seed_paired_t(a_vals: List[float], b_vals: List[float], alternative: str = "greater") -> Dict[str, Any]:
    from scipy.stats import t as t_dist
    diffs = np.asarray(b_vals, dtype=np.float64) - np.asarray(a_vals, dtype=np.float64)
    n = len(diffs)
    mean_d = float(np.mean(diffs))
    sd_d = float(np.std(diffs, ddof=1))
    se_d = sd_d / math.sqrt(n) if n > 1 else 0.0
    t_stat = mean_d / se_d if se_d > 1e-12 else (float("inf") if mean_d > 0 else 0.0)
    if se_d <= 1e-12:
        p_1s = 0.0 if mean_d > 0 else 1.0
        p_2s = 0.0 if abs(mean_d) > 1e-12 else 1.0
    else:
        p_1s = float(1.0 - t_dist.cdf(t_stat, df=n - 1))
        p_2s = float(2.0 * t_dist.sf(abs(t_stat), df=n - 1))
    tost = {}
    for m in (0.05, 0.10):
        if se_d <= 1e-12:
            tost[f"tost_pm{int(m*100)}_p"] = 0.0 if abs(mean_d) < m else 1.0
        else:
            p_lo = float(1.0 - t_dist.cdf((mean_d + m) / se_d, df=n - 1))
            p_hi = float(t_dist.cdf((mean_d - m) / se_d, df=n - 1))
            tost[f"tost_pm{int(m*100)}_p"] = round(max(p_lo, p_hi), 5)
    wins = int(np.sum(diffs > 1e-9))
    losses = int(np.sum(diffs < -1e-9))
    ties = int(n - wins - losses)
    return {
        "n_seeds": n, "df": n - 1,
        "rate_a": round(float(np.mean(a_vals)), 4),
        "rate_b": round(float(np.mean(b_vals)), 4),
        "diff": round(mean_d, 4),
        "sd_diff": round(sd_d, 4),
        "seed_diffs": [round(float(x), 4) for x in diffs],
        "wins": wins, "losses": losses, "ties": ties,
        "t_stat": round(float(t_stat), 4),
        "p_1s": p_1s, "p_2s": p_2s,
        "p_raw": p_1s if alternative == "greater" else p_2s,
        **tost,
    }


def run_summarize() -> None:
    data = {arm: {s: json.loads((OUT_DIR / f"eval_{arm}__s{s}.json").read_text()) for s in SEEDS_43} for arm in ARMS_43}

    arms_out = {}
    total_s12_flips = total_s12_n = total_base_flips = total_base_n = 0
    for arm in ARMS_43:
        s12_srs = [data[arm][s]["same12_mean_sr"] for s in SEEDS_43]
        base_srs = [data[arm][s]["base_mean_sr"] for s in SEEDS_43]
        flips = sum(data[arm][s]["same12_rep_flips"] for s in SEEDS_43)
        bflips = sum(data[arm][s]["base_rep_flips"] for s in SEEDS_43)
        total_s12_flips += flips
        total_s12_n += 60 * len(SEEDS_43)
        total_base_flips += bflips
        total_base_n += 20 * len(SEEDS_43)
        arms_out[arm] = {
            "same12_mean_sr": round(float(np.mean(s12_srs)), 4),
            "same12_sd_seeds": round(float(np.std(s12_srs, ddof=1)), 4),
            "base_mean_sr": round(float(np.mean(base_srs)), 4),
            "same12_rep_flips": flips, "same12_rep_n": 60 * len(SEEDS_43),
            "same12_flip_rate": round(flips / (60.0 * len(SEEDS_43)), 4),
            "per_seed": {
                str(s): {
                    "hostname": data[arm][s]["hostname"],
                    "rep0_s12": data[arm][s]["rep0_same12_k"], "rep1_s12": data[arm][s]["rep1_same12_k"],
                    "mean_s12_sr": round(data[arm][s]["same12_mean_sr"], 4),
                    "rep0_base": data[arm][s]["rep0_base_k"], "rep1_base": data[arm][s]["rep1_base_k"],
                    "s12_flips": data[arm][s]["same12_rep_flips"],
                }
                for s in SEEDS_43
            },
        }

    s12_vec = {arm: [data[arm][s]["same12_mean_sr"] for s in SEEDS_43] for arm in ARMS_43}
    base_vec = {arm: [data[arm][s]["base_mean_sr"] for s in SEEDS_43] for arm in ARMS_43}

    contrasts = {
        "H_R43A_1_l4_vs_joint1x_seed_t": _seed_paired_t(s12_vec["joint_12_1x_r96"], s12_vec["l4_skills_r8"], "greater"),
        "H_R43A_2_l4_vs_replay3x_seed_t": _seed_paired_t(s12_vec["replay_3x_r96"], s12_vec["l4_skills_r8"], "greater"),
        "H_R43A_3_l4_vs_joint3x_seed_t_2s": _seed_paired_t(s12_vec["joint_12_3x_r96"], s12_vec["l4_skills_r8"], "two-sided"),
        "H_R43A_4_l4_vs_joint3x_base_seed_t_2s": _seed_paired_t(base_vec["joint_12_3x_r96"], base_vec["l4_skills_r8"], "two-sided"),
    }

    # Secondary 12-seed meta-analysis across ALL 12 independent training seeds {11,22,33,44,55,66,77,88,99,101,112,123}
    prev6 = {
        "l4_skills_r8":    [27/60, 32/60, 27/60, 32/60, 29/60, 24/60],
        "joint_12_1x_r96": [20/60, 24/60, 21/60, 21/60, 27/60, 24/60],
        "replay_3x_r96":   [22/60, 24/60, 25/60, 19/60, 24/60, 19/60],
        "joint_12_3x_r96": [25/60, 29/60, 27/60, 24/60, 27/60, 21/60],
    }
    meta12 = {
        "meta12_l4_vs_joint1x": _seed_paired_t(prev6["joint_12_1x_r96"] + s12_vec["joint_12_1x_r96"], prev6["l4_skills_r8"] + s12_vec["l4_skills_r8"], "two-sided"),
        "meta12_l4_vs_replay3x": _seed_paired_t(prev6["replay_3x_r96"] + s12_vec["replay_3x_r96"], prev6["l4_skills_r8"] + s12_vec["l4_skills_r8"], "two-sided"),
        "meta12_l4_vs_joint3x": _seed_paired_t(prev6["joint_12_3x_r96"] + s12_vec["joint_12_3x_r96"], prev6["l4_skills_r8"] + s12_vec["l4_skills_r8"], "two-sided"),
    }

    summary = {
        "arms": arms_out,
        "noise_floor": {
            "same12_flips": total_s12_flips, "same12_n": total_s12_n,
            "same12_flip_rate": round(total_s12_flips / total_s12_n, 4),
            "base_flips": total_base_flips, "base_n": total_base_n,
            "base_flip_rate": round(total_base_flips / total_base_n, 4),
        },
        "contrasts": contrasts,
        "secondary_12seed_meta": meta12,
        "script_sha256": script_sha256(),
    }
    (OUT_DIR / "pr43_a_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["train", "serve_ckpt", "eval", "summarize"])
    ap.add_argument("--arm", type=str, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--port", type=int, default=16100)
    ap.add_argument("--vla-port", type=int, default=16100)
    ap.add_argument("--router-port", type=int, default=16500)
    args = ap.parse_args()
    if args.stage == "train":
        run_train(args.arm, args.seed)
    elif args.stage == "serve_ckpt":
        run_serve_ckpt(args.arm, args.seed, args.port)
    elif args.stage == "eval":
        run_eval_2rep(args.arm, args.seed, args.vla_port, args.router_port)
    elif args.stage == "summarize":
        run_summarize()


if __name__ == "__main__":
    main()
