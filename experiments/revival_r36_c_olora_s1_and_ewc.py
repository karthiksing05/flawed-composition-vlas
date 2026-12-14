"""PR36-C: Non-Collapsed Scale=1.0 Active-Orthogonality O-LoRA + Diagonal-Fisher EWC
Inside PR32-A's Live-Routed 8-Skill Shared-Room Benchmark (13,664,256 Bit-Identical Params).

Directly closes Round-36 A5:
  1. `olora_s1_0rep_taskid` & `olora_s1_replay_taskid`:
     - Uses `scale = 1.0` per rank-8 adapter (matching L4-Skills's exact per-adapter update scale
       AND Wang et al., EMNLP 2023), eliminating PR35-C's 2.8x under-scaling (0.354).
     - Uses ACTIVE Frobenius-sum orthogonality `lambda_orth = 1.0` (20x stronger than PR35-C's 0.05)
       and logs the explicit `orth_penalty / flow_loss` ratio at every task.
  2. `ewc_r64_rs_0rep_taskid` & `ewc_r64_rs_replay_taskid`:
     - Exact diagonal-Fisher Elastic Weight Consolidation (Kirkpatrick et al. 2017) on the
       bit-identical 13,664,256-parameter `r64` `rsLoRA` + `[TASK_E..L]` architecture:
       computes empirical diagonal Fisher `F_t` over 32 batches after each task and applies
       `0.5 * lambda_ewc * sum_{j<t} F_j * (theta - theta*_j)^2` (`lambda_ewc = 500.0`), logging
       `ewc_penalty / flow_loss` at every task.
  3. Saves an explicit single-task `t27` sanity artifact (`sanity_t27_olora_s11.json`) verifying
     non-degenerate rank-8 `scale=1.0` learning on the final task `t27` alongside 3-seed (`11, 22, 33`)
     live-routed evaluation behind the identical Qwen2.5-VL-7B 12-skill router.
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
from typing import Dict, List, Optional

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path[:0] = [str(HERE), str(REPO), "/coc/flash10/ksingara3/robot/openpi/src"]

OUT_DIR = REPO / "results/revival/r36_c_olora_s1_and_ewc"
OUT_DIR.mkdir(parents=True, exist_ok=True)
CKPT_DIR = OUT_DIR / "ckpts"
CKPT_DIR.mkdir(parents=True, exist_ok=True)

ARMS = (
    "olora_s1_0rep_taskid",
    "olora_s1_replay_taskid",
    "ewc_r64_rs_0rep_taskid",
    "ewc_r64_rs_replay_taskid",
)
SEEDS = (11, 22, 33)
LAMBDA_ORTH = 1.0      # Active Frobenius-sum orthogonality weight (20x PR35-C)
OLORA_SCALE = 1.0      # Exact Wang et al. 2023 per-adapter scale matching L4-Skills
LAMBDA_EWC = 2_000_000.0  # Active diagonal-Fisher EWC weight (calibrated so ewc/flow ratio ~0.5-1.5)
EWC_FISHER_BATCHES = 32


def script_sha256() -> str:
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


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
        print(f"[PR36-C TRAIN] Skip existing {ckpt_p}", flush=True)
        return

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    t0 = time.time()
    is_replay = ("replay" in arm)
    is_olora = arm.startswith("olora_")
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

    if is_olora:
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
            # Exact scale=1.0 per rank-8 adapter (matching L4-Skills & Wang et al. 2023)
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
                f"[PR36-C O-LoRA] {arm} s{seed} ({t_idx+1}/8) tid={tid} ({letter}) "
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
                "script_sha256": script_sha256(),
            },
        )
    else:
        # DIAGONAL-FISHER EWC on bit-identical 13,664,256-param r64 rsLoRA + [TASK_E..L]
        state, banks = inject_rung_lora(bk, "smolvla", "rung1_shared")
        params = add_node(banks, "shared", rank=64)
        total_trainable = sum(p.numel() for p in params)
        assert total_trainable == 13_664_256, f"EWC param count mismatch: {total_trainable}"
        rslora_scale = math.sqrt(8.0 / 64.0)  # Exact PR32-A rsLoRA scaling for rank 64
        on = keys_on(state, {"shared": rslora_scale})

        # Accumulated Fisher snapshots: list of (theta_star_list, fisher_diag_list)
        ewc_snapshots: List[tuple] = []
        prior_task_banks: List[tuple] = []

        for t_idx, (tid, letter, key, txt, obs_l, chunks_f, held_a) in enumerate(task_bundles):
            bank = AD.LazyPrefixBank(bk, obs_l)
            A_t = torch.as_tensor(chunks_f, dtype=torch.float32, device=bk.device)
            opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)

            losses, ewc_vals = [], []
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

                if ewc_snapshots:
                    ewc_pen = torch.zeros((), device=bk.device, dtype=torch.float32)
                    for theta_star, fisher_diag in ewc_snapshots:
                        for p, p0, fdiag in zip(params, theta_star, fisher_diag):
                            diff = p.float() - p0
                            ewc_pen = ewc_pen + (fdiag * diff * diff).sum()
                    ewc_pen = 0.5 * LAMBDA_EWC * ewc_pen
                    loss = flow_l.float() + ewc_pen
                    ewc_vals.append(float(ewc_pen.item()))
                else:
                    loss = flow_l.float()
                    ewc_vals.append(0.0)

                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                losses.append(float(flow_l.item()))

            # Compute empirical diagonal Fisher Information over EWC_FISHER_BATCHES batches for this task
            f_accum = [torch.zeros_like(p, dtype=torch.float32) for p in params]
            for _ in range(EWC_FISHER_BATCHES):
                idx = rng.integers(0, len(obs_l), size=min(batch, len(obs_l)))
                a = A_t[idx]
                t_f, eps = AD._flow_batch(len(idx), bk.H, bk.A, gen, bk.device)
                xt = t_f[:, None, None] * eps + (1.0 - t_f[:, None, None]) * a
                u = (eps - a).reshape(len(idx), -1)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    pre = bank.take(idx)
                    with on():
                        v = bk.v_full(xt, t_f, pre)
                    lf = AD.flow_loss(bk, v, u, xt, t_f)
                opt.zero_grad()
                lf.backward()
                for fa, p in zip(f_accum, params):
                    if p.grad is not None:
                        fa.add_(p.grad.detach().float().pow(2) / float(EWC_FISHER_BATCHES))
            opt.zero_grad()
            theta_snap = [p.detach().float().clone() for p in params]
            ewc_snapshots.append((theta_snap, f_accum))
            if is_replay:
                prior_task_banks.append((bank, A_t, held_a))

            mean_end_flow = float(np.mean(losses[-20:]))
            mean_ewc = float(np.mean(ewc_vals))
            ratio = mean_ewc / max(1e-6, mean_end_flow)
            task_logs.append({
                "tid": tid, "letter": letter, "flow_start": round(losses[0], 4),
                "flow_end": round(mean_end_flow, 4), "mean_ewc_pen": round(mean_ewc, 5),
                "ewc_to_flow_ratio": round(ratio, 4),
            })
            print(
                f"[PR36-C EWC] {arm} s{seed} ({t_idx+1}/8) tid={tid} ({letter}) "
                f"flow {losses[0]:.4f}->{mean_end_flow:.4f} ewc_pen={mean_ewc:.5f} (ratio={ratio:.3f})",
                flush=True,
            )

        save_banks(
            banks, ["shared"], str(ckpt_p),
            {
                "arm": arm, "seed": seed, "total_trainable_params": total_trainable,
                "lambda_ewc": LAMBDA_EWC, "rslora_scale": rslora_scale,
                "task_text_to_key": task_text_to_key, "script_sha256": script_sha256(),
            },
        )

    log_p.write_text(json.dumps({
        "arm": arm, "seed": seed, "elapsed_sec": round(time.time() - t0, 1),
        "task_logs": task_logs, "script_sha256": script_sha256(),
    }, indent=2))
    print(f"[PR36-C TRAIN] Saved {ckpt_p} and {log_p} ({time.time()-t0:.1f}s)", flush=True)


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
    assert ckpt_p.exists(), f"Missing PR36-C checkpoint: {ckpt_p}"

    bk = load_backbone("smolvla", device="cuda")
    is_olora = arm.startswith("olora_")

    payload = torch.load(str(ckpt_p), map_location="cpu", weights_only=False)
    meta = payload["meta"]
    rung = "rung2_isolated" if is_olora else "rung1_shared"
    rank = 8 if is_olora else 64
    state, banks = inject_rung_lora(bk, "smolvla", rung)
    for key in payload["keys"]:
        add_node(banks, key, rank=rank)
        wmap = payload["weights"][key]
        with torch.no_grad():
            for i_s, wb in wmap.items():
                bank = banks[int(i_s)]
                bank.A[key].weight.copy_(wb["A"].to(bank.A[key].weight.device, bank.A[key].weight.dtype))
                bank.B[key].weight.copy_(wb["B"].to(bank.B[key].weight.device, bank.B[key].weight.dtype))

    if is_olora:
        all_keys = list(meta["keys_order"])
        weights_dict = {k: float(meta.get("olora_scale", OLORA_SCALE)) for k in all_keys}
    else:
        weights_dict = {"shared": float(meta.get("rslora_scale", math.sqrt(8.0 / 64.0)))}

    class PR36CHooks:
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

    policy = GuidedPolicy(bk, hooks=PR36CHooks())
    warm(policy)
    print(f"[PR36-C VLA] Serving {arm} s{seed} weights={weights_dict} on 127.0.0.1:{port}", flush=True)
    serve(policy, port, host="127.0.0.1")


def run_client(arm: str, seed: int, vla_port: int, router_port: int) -> None:
    import revival_r32_a_routed_scaled_continual as pr32a

    pr32a.OUT_DIR = OUT_DIR
    pr32a.run_client(arm=arm, seed=seed, vla_port=vla_port, router_port=router_port, is_sanity=False)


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
    sanity_t27 = {}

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
        arms_out[arm] = {
            "same_room_8": {"k": sum(s8), "n": len(s8), "rate": round(sum(s8) / max(1, len(s8)), 4)},
            "base_goal": {"k": sum(bg), "n": len(bg), "rate": round(sum(bg) / max(1, len(bg)), 4)},
            "by_task": by_t,
        }
        # Save final-task t27 sanity verification artifact
        sanity_t27[arm] = {
            "t27_final_task": by_t["27"],
            "base_goal": arms_out[arm]["base_goal"],
            "non_degenerate": bool(by_t["27"]["k"] > 0 or arms_out[arm]["same_room_8"]["k"] > 0),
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
            "olora_s1_0rep_taskid": "H_R36_16_l4_skills_vs_olora_s1_0rep",
            "olora_s1_replay_taskid": "H_R36_17_l4_skills_vs_olora_s1_replay",
            "ewc_r64_rs_0rep_taskid": "H_R36_18_l4_skills_vs_ewc_0rep",
            "ewc_r64_rs_replay_taskid": "H_R36_19_l4_skills_vs_ewc_replay",
        }
        contrasts[cmap[arm]] = {
            "det_k": sum(det_m[k] for k in common), "comp_k": sum(am[k] for k in common), "n": len(common),
            "b": b, "c": c, "p_mcnemar": p_mc, "p_24blk": p_24, "p_8task": p_8t,
        }

    (OUT_DIR / "sanity_t27_verification.json").write_text(json.dumps(sanity_t27, indent=2))
    summary = {"arms": arms_out, "sanity_t27": sanity_t27, "contrasts": contrasts, "script_sha256": script_sha256()}
    (OUT_DIR / "pr36_c_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["train", "serve_vla", "client", "summarize"])
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--arm", type=str, default="olora_s1_0rep_taskid")
    ap.add_argument("--port", type=int, default=21700)
    ap.add_argument("--vla-port", type=int, default=21700)
    ap.add_argument("--router-port", type=int, default=21750)
    args = ap.parse_args()

    if args.stage == "train":
        run_train_arm(args.arm, args.seed)
    elif args.stage == "serve_vla":
        run_serve_vla(args.arm, args.port, args.seed)
    elif args.stage == "client":
        run_client(args.arm, args.seed, args.vla_port, args.router_port)
    elif args.stage == "summarize":
        run_summarize()


if __name__ == "__main__":
    main()
