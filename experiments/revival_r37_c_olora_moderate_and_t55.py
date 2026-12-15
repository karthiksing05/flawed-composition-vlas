"""PR37-C: Moderate-Lambda Active-Orthogonality Scale=1.0 O-LoRA + Valid Single-Task t55 Sanity Control.

Two sequential 8-skill shared-room continual-learning arms at bit-identical 13,664,256 trainable
parameters behind the live Qwen2.5-VL-7B 12-skill router (3 seeds: 11, 22, 33):
  1. `olora_s1_mod_0rep_taskid`: scale=1.0 per rank-8 adapter, moderate Frobenius-sum orthogonality
     `lambda_orth = 0.05` (calibrated to match EWC's 0.35-0.75 penalty-to-flow ratio rather than
     over-regularized lambda=1.0 where orth/flow reached 7-15x).
  2. `olora_s1_mod_replay_taskid`: identical moderate-lambda O-LoRA + experience replay (anchor +
     uniform prior-task buffer).
  3. `sanity_t55_olora_s1`: valid single-task rank-8 scale=1.0 sanity check on `libero_90` task
     `t55` (10 live episodes, matching PR32-A's `sanity_t55_r64_rs` control where L4-Skills scores
     9/15 = 60% and r64 rsLoRA scores 7/10 = 70%).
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

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path[:0] = [str(HERE), str(REPO), "/coc/flash10/ksingara3/robot/openpi/src"]

SCRIPT_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()

OUT_DIR = REPO / "results/revival/r37_c_olora_moderate_and_t55"
OUT_DIR.mkdir(parents=True, exist_ok=True)
CKPT_DIR = OUT_DIR / "ckpts"
CKPT_DIR.mkdir(parents=True, exist_ok=True)

ARMS = (
    "olora_s1_mod_0rep_taskid",
    "olora_s1_mod_replay_taskid",
)
SEEDS = (11, 22, 33)
LAMBDA_ORTH = 0.05     # Moderate Frobenius-sum orthogonality (target orth/flow ~ 0.35-0.75)
OLORA_SCALE = 1.0      # Exact Wang et al. 2023 per-adapter scale matching L4-Skills


def _orth_loss_frobenius_sum(banks, cur_key: str, prior_keys: List[str]):
    import torch

    if not prior_keys:
        return None
    total = None
    for b in banks:
        A_cur = b.A[cur_key].weight.reshape(b.A[cur_key].weight.shape[0], -1).float()
        for pk in prior_keys:
            A_prev = b.A[pk].weight.detach().reshape(b.A[pk].weight.shape[0], -1).float()
            gram = A_cur @ A_prev.T
            frob_sq = (gram * gram).sum()
            total = frob_sq if total is None else (total + frob_sq)
    return total


def run_train_sanity_t55(seed: int = 11) -> None:
    """Single-task rank-8 scale=1.0 sanity check on libero_90 task t55."""
    import torch
    from lifelong_ood.experts.lora import add_node, keys_on
    from lifelong_ood.policy import adapt as AD
    from lifelong_ood.policy import data as D
    from lifelong_ood.policy.backbone import Prefix
    from revival_ablate_serve import load_backbone
    from revival_fewshot_vla import get_wrist_span, inject_rung_lora, load_l90_task_data, save_banks
    from revival_r32_a_routed_scaled_continual import LETTER_BY_TASK, format_taskid_prompt

    ckpt_p = CKPT_DIR / f"sanity_t55_olora_s1__s{seed}.pt"
    log_p = OUT_DIR / f"trainlog_sanity_t55_olora_s1__s{seed}.json"
    if ckpt_p.exists() and log_p.exists():
        print(f"[PR37-C SANITY TRAIN] Skip existing {ckpt_p}", flush=True)
        return

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    t0 = time.time()
    tid = 55
    bk = load_backbone("smolvla", device="cuda")
    norm = D.Norm.for_backbone(bk)
    demos90 = D.Demos90()

    obs_l, chunks_f, held_a, txt = load_l90_task_data(
        bk, norm, demos90, tid, k_demos=5, stride=2, augment_jitter=True, seed=seed,
    )
    letter = LETTER_BY_TASK[("libero_90", tid)]
    key = f"l90_{tid}"
    pref_txt = format_taskid_prompt(letter, txt)
    obs_l = [{**o, "prompt": pref_txt} for o in obs_l]

    state, banks = inject_rung_lora(bk, "smolvla", "rung2_isolated")
    params = add_node(banks, key, rank=8)
    n_params = sum(p.numel() for p in params)
    opt = torch.optim.AdamW(params, lr=1e-4, weight_decay=1e-4)
    on = keys_on(state, {key: OLORA_SCALE})

    bank = AD.LazyPrefixBank(bk, obs_l)
    A_t = torch.as_tensor(chunks_f, dtype=torch.float32, device=bk.device)
    rng = np.random.default_rng(seed)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    torch.manual_seed(seed)

    losses = []
    for _ in range(250):
        idx = rng.integers(0, len(obs_l), size=min(16, len(obs_l)))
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
            loss = AD.flow_loss(bk, v, u, xt, t_f).float()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        losses.append(float(loss.item()))

    save_banks(
        banks, [key], str(ckpt_p),
        {
            "arm": "sanity_t55_olora_s1", "seed": seed, "tid": tid,
            "total_trainable_params": n_params, "olora_scale": OLORA_SCALE,
            "keys_order": [key], "script_sha256": SCRIPT_SHA256,
        },
    )
    log_p.write_text(json.dumps({
        "arm": "sanity_t55_olora_s1", "seed": seed, "tid": tid,
        "trainable_params": n_params, "flow_start": round(losses[0], 4),
        "flow_end": round(float(np.mean(losses[-20:])), 4),
        "elapsed_sec": round(time.time() - t0, 1), "script_sha256": SCRIPT_SHA256,
    }, indent=2))
    print(f"[PR37-C SANITY TRAIN] t55 rank-8 scale=1.0 flow {losses[0]:.4f}->{float(np.mean(losses[-20:])):.4f} ({time.time()-t0:.1f}s)", flush=True)


def run_train_arm(arm: str, seed: int) -> None:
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
    from revival_r32_a_routed_scaled_continual import (
        LETTER_BY_TASK,
        SAME_ROOM_8_TASKS,
        format_taskid_prompt,
    )

    assert arm in ARMS, f"Unknown arm {arm}"
    ckpt_p = CKPT_DIR / f"{arm}__s{seed}.pt"
    log_p = OUT_DIR / f"trainlog_{arm}__s{seed}.json"
    if ckpt_p.exists() and log_p.exists():
        print(f"[PR37-C TRAIN] Skip existing {ckpt_p}", flush=True)
        return

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    t0 = time.time()
    is_replay = ("replay" in arm)
    lr = 1e-4
    batch = 16
    k = 5
    steps = 250

    bk = load_backbone("smolvla", device="cuda")
    norm = D.Norm.for_backbone(bk)
    demos90 = D.Demos90()

    task_bundles = []
    task_text_to_key: Dict[str, str] = {}
    for tid in SAME_ROOM_8_TASKS:
        obs_l, chunks_f, held_a, txt = load_l90_task_data(
            bk, norm, demos90, tid, k_demos=k, stride=2,
            augment_jitter=True, seed=seed,
        )
        letter = LETTER_BY_TASK[("libero_90", tid)]
        key = f"l90_{tid}"
        task_text_to_key[txt.strip().lower()] = key
        pref_txt = format_taskid_prompt(letter, txt)
        obs_l = [{**o, "prompt": pref_txt} for o in obs_l]
        task_bundles.append((tid, letter, key, txt, obs_l, chunks_f, held_a))

    anchor_bank, anchor_chunks = None, None
    if is_replay:
        a_obs, anchor_chunks = load_anchor_data(bk, norm, n_frames=96, seed=seed)
        anchor_bank = AD.LazyPrefixBank(bk, a_obs)

    rng = np.random.default_rng(seed)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    torch.manual_seed(seed)
    task_logs = []

    state, banks = inject_rung_lora(bk, "smolvla", "rung2_isolated")
    keys_saved = [b[2] for b in task_bundles]
    prior_keys: List[str] = []
    prior_task_banks: List[tuple] = []
    total_trainable = 0

    for t_idx, (tid, letter, key, txt, obs_l, chunks_f, held_a) in enumerate(task_bundles):
        bank = AD.LazyPrefixBank(bk, obs_l)
        A_t = torch.as_tensor(chunks_f, dtype=torch.float32, device=bk.device)

        for pk in prior_keys:
            for b in banks:
                for p in list(b.A[pk].parameters()) + list(b.B[pk].parameters()):
                    p.requires_grad_(False)

        params = add_node(banks, key, rank=8)
        total_trainable += sum(p.numel() for p in params)
        opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)

        active_keys = prior_keys + [key]
        on = keys_on(state, {ak: OLORA_SCALE for ak in active_keys})

        losses, orth_vals = [], []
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
                loss_cur = AD.flow_loss(bk, v, u, xt, t_f)

                if is_replay and anchor_bank is not None:
                    rb_sz = max(4, batch // 2)
                    jr = rng.integers(0, anchor_bank.n, size=min(rb_sz, anchor_bank.n))
                    rpre = anchor_bank.take(jr)
                    ra = torch.as_tensor(anchor_chunks[jr], dtype=torch.float32, device=bk.device)
                    tr, er = AD._flow_batch(len(jr), bk.H, bk.A, gen, bk.device)
                    xr = tr[:, None, None] * er + (1.0 - tr[:, None, None]) * ra
                    ur = (er - ra).reshape(len(jr), -1)
                    with on():
                        vr = bk.v_full(xr, tr, rpre)
                    loss_anc = AD.flow_loss(bk, vr, ur, xr, tr)
                    if prior_task_banks:
                        pb_bank, pb_A, pb_held = prior_task_banks[int(rng.integers(0, len(prior_task_banks)))]
                        jp = rng.integers(0, pb_bank.n, size=min(rb_sz, pb_bank.n))
                        ppre = pb_bank.take(jp)
                        ph = pb_held[jp]
                        if ph.any():
                            ws, we = get_wrist_span(bk, "smolvla", int(ppre.pad_masks.shape[1]))
                            if we > ws:
                                pm = ppre.pad_masks.clone()
                                pm[torch.as_tensor(ph, device=pm.device), ws:we] = False
                                ppre = Prefix(state=ppre.state, pad_masks=pm, kv=ppre.kv, n=ppre.n)
                        pa = pb_A[jp]
                        tp, ep = AD._flow_batch(len(jp), bk.H, bk.A, gen, bk.device)
                        xp = tp[:, None, None] * ep + (1.0 - tp[:, None, None]) * pa
                        up = (ep - pa).reshape(len(jp), -1)
                        with on():
                            vp = bk.v_full(xp, tp, ppre)
                        loss_prev = AD.flow_loss(bk, vp, up, xp, tp)
                        flow_l = 0.5 * loss_cur + 0.25 * loss_anc + 0.25 * loss_prev
                    else:
                        flow_l = 0.7 * loss_cur + 0.3 * loss_anc
                else:
                    flow_l = loss_cur

            orth_l = _orth_loss_frobenius_sum(banks, key, prior_keys)
            if orth_l is not None:
                orth_pen = LAMBDA_ORTH * orth_l
                loss = flow_l.float() + orth_pen
                orth_vals.append(float(orth_pen.item()))
            else:
                loss = flow_l.float()
                orth_vals.append(0.0)

            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            losses.append(float(flow_l.item()))

        prior_keys.append(key)
        if is_replay:
            prior_task_banks.append((bank, A_t, held_a))
        mean_end_flow = float(np.mean(losses[-20:]))
        mean_orth = float(np.mean(orth_vals))
        ratio = mean_orth / max(1e-6, mean_end_flow)
        task_logs.append({
            "tid": tid, "letter": letter, "flow_start": round(losses[0], 4),
            "flow_end": round(mean_end_flow, 4), "mean_orth_pen": round(mean_orth, 5),
            "orth_to_flow_ratio": round(ratio, 4),
        })
        print(
            f"[PR37-C O-LoRA mod] {arm} s{seed} ({t_idx+1}/8) tid={tid} ({letter}) "
            f"flow {losses[0]:.4f}->{mean_end_flow:.4f} orth_pen={mean_orth:.5f} (ratio={ratio:.3f})",
            flush=True,
        )

    assert total_trainable == 13_664_256, f"Param count mismatch: {total_trainable}"
    save_banks(
        banks, keys_saved, str(ckpt_p),
        {
            "arm": arm, "seed": seed, "total_trainable_params": total_trainable,
            "lambda_orth": LAMBDA_ORTH, "olora_scale": OLORA_SCALE,
            "task_text_to_key": task_text_to_key, "keys_order": keys_saved,
            "script_sha256": SCRIPT_SHA256,
        },
    )
    log_p.write_text(json.dumps({
        "arm": arm, "seed": seed, "lambda_orth": LAMBDA_ORTH, "olora_scale": OLORA_SCALE,
        "elapsed_sec": round(time.time() - t0, 1),
        "task_logs": task_logs, "script_sha256": SCRIPT_SHA256,
    }, indent=2))
    print(f"[PR37-C TRAIN] Saved {ckpt_p} and {log_p} ({time.time()-t0:.1f}s)", flush=True)


def run_serve_vla(arm: str, port: int, seed: int) -> None:
    import torch
    from lifelong_ood.policy.backbone import Prefix
    from lifelong_ood.policy.parts_flow import ProprioHeld
    from lifelong_ood.policy.serve import GuidedPolicy, serve, warm
    from revival_ablate_serve import load_backbone
    from revival_fewshot_vla import add_node, get_wrist_span, inject_rung_lora

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    ckpt_p = CKPT_DIR / f"{arm}__s{seed}.pt"
    assert ckpt_p.exists(), f"Missing PR37-C checkpoint: {ckpt_p}"

    bk = load_backbone("smolvla", device="cuda")
    payload = torch.load(str(ckpt_p), map_location="cpu", weights_only=False)
    meta = payload["meta"]
    state, banks = inject_rung_lora(bk, "smolvla", "rung2_isolated")
    for key in payload["keys"]:
        add_node(banks, key, rank=8)
        wmap = payload["weights"][key]
        with torch.no_grad():
            for i_s, wb in wmap.items():
                bank = banks[int(i_s)]
                bank.A[key].weight.copy_(wb["A"].to(bank.A[key].weight.device, bank.A[key].weight.dtype))
                bank.B[key].weight.copy_(wb["B"].to(bank.B[key].weight.device, bank.B[key].weight.dtype))

    all_keys = list(meta["keys_order"])
    weights_dict = {k: float(meta.get("olora_scale", OLORA_SCALE)) for k in all_keys}

    class PR37CHooks:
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
            self.active_key = (meta_in or {}).get("adapter_key") or None

        def rewrite(self, obs, meta_in):
            if "adapter_key" in meta_in:
                rk = meta_in["adapter_key"]
                self.active_key = rk if (rk and rk != "NONE") else None
            state["on"] = weights_dict
            self.apply_i1 = self.active_key is not None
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

    policy = GuidedPolicy(bk, hooks=PR37CHooks())
    warm(policy)
    print(f"[PR37-C VLA] Serving {arm} s{seed} weights={weights_dict} on 127.0.0.1:{port}", flush=True)
    serve(policy, port, host="127.0.0.1")


def run_client(arm: str, seed: int, vla_port: int, router_port: Optional[int], is_sanity: bool = False) -> None:
    import revival_r32_a_routed_scaled_continual as pr32a

    pr32a.OUT_DIR = OUT_DIR
    pr32a.run_client(arm=arm, seed=seed, vla_port=vla_port, router_port=router_port, is_sanity=is_sanity)


def run_summarize() -> None:
    from scipy.stats import binomtest
    from revival_r32_a_routed_scaled_continual import SAME_ROOM_8_TASKS

    r32_dir = REPO / "results/revival/r32_a_routed_scaled_continual"

    def _load_arm(base_dir: Path, arm: str) -> Dict[tuple, int]:
        m = {}
        for s in SEEDS:
            p = base_dir / f"eval_{arm}__s{s}.json"
            if not p.exists():
                continue
            d = json.loads(p.read_text())
            for reg in ("base_goal", "same_room_8"):
                for ep in d["episodes_by_regime"][reg]:
                    m[(reg, s, int(ep["task_id"]), int(ep["init_idx"]))] = int(ep["success"])
        return m

    det_m = _load_arm(r32_dir, "detached_iso_r8_routed")
    arms_out = {}
    contrasts = {}

    for arm in ARMS:
        am = _load_arm(OUT_DIR, arm)
        if not am:
            continue
        s8 = [v for k, v in am.items() if k[0] == "same_room_8"]
        bg = [v for k, v in am.items() if k[0] == "base_goal"]
        by_t = {}
        for tid in SAME_ROOM_8_TASKS:
            tv = [v for k, v in am.items() if k[0] == "same_room_8" and k[2] == tid]
            by_t[str(tid)] = {"k": sum(tv), "n": len(tv)}
        ratios = []
        for s in SEEDS:
            lp = OUT_DIR / f"trainlog_{arm}__s{s}.json"
            if lp.exists():
                tl = json.loads(lp.read_text())["task_logs"]
                ratios.extend([float(x["orth_to_flow_ratio"]) for x in tl[1:]])
        arms_out[arm] = {
            "same_room_8": {"k": sum(s8), "n": len(s8), "rate": round(sum(s8) / max(1, len(s8)), 4)},
            "base_goal": {"k": sum(bg), "n": len(bg), "rate": round(sum(bg) / max(1, len(bg)), 4)},
            "by_task": by_t,
            "orth_to_flow_ratio_tasks2_8_mean": round(float(np.mean(ratios)), 4) if ratios else None,
            "orth_to_flow_ratio_tasks2_8_min": round(float(np.min(ratios)), 4) if ratios else None,
            "orth_to_flow_ratio_tasks2_8_max": round(float(np.max(ratios)), 4) if ratios else None,
        }

        common = sorted(k for k in det_m if k[0] == "same_room_8" and k in am)
        b = sum(1 for k in common if det_m[k] == 1 and am[k] == 0)
        c = sum(1 for k in common if det_m[k] == 0 and am[k] == 1)
        p_mc = float(binomtest(min(b, c), b + c, 0.5).pvalue) if (b + c) > 0 else 1.0
        blk_diffs = []
        for s in SEEDS:
            for tid in SAME_ROOM_8_TASKS:
                ks = [k for k in common if k[1] == s and k[2] == tid]
                blk_diffs.append(sum(det_m[k] - am[k] for k in ks))
        bd = np.array(blk_diffs, dtype=np.float64)
        rng = np.random.default_rng(42)
        null24 = np.abs(rng.choice([-1.0, 1.0], size=(20000, len(bd))) @ bd)
        p_24 = float((np.sum(null24 >= abs(float(bd.sum())) - 1e-12) + 1) / (len(null24) + 1))

        t_diffs = np.array([sum(det_m[k] - am[k] for k in common if k[2] == tid) for tid in SAME_ROOM_8_TASKS], dtype=np.float64)
        obs_t = abs(float(t_diffs.sum()))
        cnt = 0
        for mask in range(1 << len(t_diffs)):
            sgn = np.array([1.0 if (mask & (1 << i)) else -1.0 for i in range(len(t_diffs))])
            if abs(float(sgn @ t_diffs)) >= obs_t - 1e-12:
                cnt += 1
        p_8t = cnt / float(1 << len(t_diffs))

        cmap = {
            "olora_s1_mod_0rep_taskid": "H_R37_11_l4_skills_vs_olora_s1_mod_0rep",
            "olora_s1_mod_replay_taskid": "H_R37_12_l4_skills_vs_olora_s1_mod_replay",
        }
        contrasts[cmap[arm]] = {
            "det_k": sum(det_m[k] for k in common), "comp_k": sum(am[k] for k in common), "n": len(common),
            "b": b, "c": c, "p_mcnemar": p_mc, "p_24blk": p_24, "p_8task": p_8t,
        }

    sanity_p = OUT_DIR / "eval_sanity_t55_olora_s1.json"
    sanity_out = None
    if sanity_p.exists():
        sd = json.loads(sanity_p.read_text())
        sanity_out = {
            "arm": "sanity_t55_olora_s1", "tid": 55, "sr_k": sd["sr_k"], "n": sd["n"],
            "sr_rate": sd["sr_rate"], "non_degenerate": bool(sd["sr_k"] >= 4),
            "script_sha256": SCRIPT_SHA256,
        }
        (OUT_DIR / "sanity_t55_olora_s1.json").write_text(json.dumps(sanity_out, indent=2))

    summary = {
        "lambda_orth": LAMBDA_ORTH, "olora_scale": OLORA_SCALE,
        "arms": arms_out, "sanity_t55": sanity_out, "contrasts": contrasts,
        "script_sha256": SCRIPT_SHA256,
    }
    (OUT_DIR / "pr37_c_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--stage", required=True,
        choices=["train", "train_sanity_t55", "serve_vla", "client", "client_sanity_t55", "summarize"],
    )
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--arm", type=str, default="olora_s1_mod_0rep_taskid")
    ap.add_argument("--port", type=int, default=21700)
    ap.add_argument("--vla-port", type=int, default=21700)
    ap.add_argument("--router-port", type=int, default=21750)
    args = ap.parse_args()

    if args.stage == "train":
        run_train_arm(args.arm, args.seed)
    elif args.stage == "train_sanity_t55":
        run_train_sanity_t55(args.seed)
    elif args.stage == "serve_vla":
        run_serve_vla(args.arm, args.port, args.seed)
    elif args.stage == "client":
        run_client(args.arm, args.seed, args.vla_port, args.router_port, is_sanity=False)
    elif args.stage == "client_sanity_t55":
        run_client("sanity_t55_olora_s1", args.seed, args.vla_port, None, is_sanity=True)
    elif args.stage == "summarize":
        run_summarize()


if __name__ == "__main__":
    main()
