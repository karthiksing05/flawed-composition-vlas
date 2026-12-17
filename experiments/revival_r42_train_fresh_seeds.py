"""PR42 Fresh-Seed Training & Unified Checkpoint Server (Brand-New Seeds {44, 55, 66}).

Trains 5 architectures at bit-identical 20,496,384 trainable parameters on 450M SmolVLA across
3 brand-new training seeds (never trained in PR38-B / PR39-B / PR41-A):
  1. `l4_skills_r8`             : 12 x r8 isolated adapters, 250 steps/task = 3,000 total steps, ZERO replay.
  2. `joint_12_1x_r96`          : 1 x r96 rsLoRA, 3,000 total steps (EXACT EQUAL COMPUTE), [TASK_X] prefix.
  3. `joint_12_3x_r96`          : 1 x r96 rsLoRA, 9,000 total steps (3x compute), [TASK_X] prefix.
  4. `replay_3x_r96`            : 1 x r96 rsLoRA, sequential 750 steps/task = 9,000 steps, balanced replay, [TASK_X] prefix.
  5. `joint_12_3x_noprefix_r96` : 1 x r96 rsLoRA, 9,000 total steps, NO [TASK_X] prefix (answers M2 prefix-mismatch control).

Also provides `--stage serve_ckpt` serving ANY of the 5 arms cleanly (with exact PR38-B `PR38BHooks` logic:
isolated activates `{active_key: scale}` or `{}` on `"NONE"`, shared activates `{"shared": scale}`, `apply_i1`
matches `active_key is not None`).
"""
from __future__ import annotations

import argparse
import hashlib
import os
import sys
import time
from pathlib import Path
from typing import List, Optional

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "experiments"))

from revival_r38_b_12skill_continual import (  # noqa: E402
    LETTER_BY_TASK,
    SAME_ROOM_12_TASKS,
    format_taskid_prompt,
    rslora_scale,
)

OUT_DIR = REPO / "results" / "revival" / "r42_fresh_seeds"
OUT_DIR.mkdir(parents=True, exist_ok=True)

FRESH_SEEDS = (44, 55, 66)
TRAIN_ARMS = (
    "l4_skills_r8",
    "joint_12_1x_r96",
    "joint_12_3x_r96",
    "replay_3x_r96",
    "joint_12_3x_noprefix_r96",
)
EXPECTED_PARAMS = 20_496_384


def script_sha256() -> str:
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def ckpt_path_for(arm: str, seed: int) -> Path:
    assert arm in TRAIN_ARMS, f"Unknown arm {arm}"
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
        print(f"[PR42 TRAIN] Skip existing {ckpt_p}", flush=True)
        return

    t0 = time.time()
    bk = load_backbone("smolvla", device="cuda")
    norm = D.Norm.for_backbone(bk)
    demos90 = D.Demos90()

    is_isolated = (arm == "l4_skills_r8")
    is_replay = (arm == "replay_3x_r96")
    is_joint = arm in ("joint_12_1x_r96", "joint_12_3x_r96", "joint_12_3x_noprefix_r96")
    use_taskid_prefix = arm in ("joint_12_1x_r96", "joint_12_3x_r96", "replay_3x_r96")

    rank = 8 if is_isolated else 96
    scale = 1.0 if is_isolated else rslora_scale(rank)
    lora_rung = "rung3_structured" if is_isolated else "rung1_shared"
    lr = 1e-4
    batch = 16

    task_bundles = []
    task_text_to_key = {}
    for tid in SAME_ROOM_12_TASKS:
        obs_l, chunks_f, held_a, txt = load_l90_task_data(
            bk, norm, demos90, tid, k_demos=5, stride=2, augment_jitter=True, seed=seed,
        )
        letter = LETTER_BY_TASK[("libero_90", tid)]
        key = f"l90_{tid}"
        task_text_to_key[txt.strip().lower()] = key
        if use_taskid_prefix:
            pref_txt = format_taskid_prompt(letter, txt)
            obs_l = [{**o, "prompt": pref_txt} for o in obs_l]
        task_bundles.append((tid, letter, key, txt, obs_l, chunks_f, held_a))

    state, banks = inject_rung_lora(bk, "smolvla", lora_rung)
    rng = np.random.default_rng(seed)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    torch.manual_seed(seed)

    if is_joint:
        total_steps = 3000 if arm == "joint_12_1x_r96" else 9000
        task_banks = [
            (tid, letter, AD.LazyPrefixBank(bk, obs_l), torch.as_tensor(chunks_f, dtype=torch.float32, device=bk.device), held_a)
            for tid, letter, _key, _txt, obs_l, chunks_f, held_a in task_bundles
        ]
        a_obs, anchor_chunks = load_anchor_data(bk, norm, n_frames=96, seed=seed)
        anchor_bank = AD.LazyPrefixBank(bk, a_obs)

        shared_params = add_node(banks, "shared", rank=rank)
        total_trainable = sum(p.numel() for p in shared_params)
        assert total_trainable == EXPECTED_PARAMS, f"Param mismatch: {total_trainable} != {EXPECTED_PARAMS}"
        opt = torch.optim.AdamW(shared_params, lr=lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=1e-5)
        on = keys_on(state, {"shared": scale})
        losses: List[float] = []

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
                print(f"[PR42 TRAIN] {arm} s{seed} step {st+1}/{total_steps} loss={float(np.mean(losses[-100:])):.4f}", flush=True)

        keys_saved = ["shared"]
        steps_meta = total_steps
    else:
        # Exact PR38-B logic for l4_skills_r8 (250 steps/task, 0 replay) and replay_3x_r96 (750 steps/task, 3x replay)
        steps_per_task = 250 if is_isolated else 750
        anchor_bank, anchor_chunks = None, None
        if is_replay:
            a_obs, anchor_chunks = load_anchor_data(bk, norm, n_frames=96, seed=seed)
            anchor_bank = AD.LazyPrefixBank(bk, a_obs)

        keys_saved = [b[2] for b in task_bundles] if is_isolated else ["shared"]
        total_trainable = 0
        if not is_isolated:
            shared_params = add_node(banks, "shared", rank=rank)
            total_trainable = sum(p.numel() for p in shared_params)
            opt_shared = torch.optim.AdamW(shared_params, lr=lr, weight_decay=1e-4)

        prior_task_banks = []
        losses = []
        for t_idx, (tid, letter, key, _txt, obs_l, chunks_f, held_a) in enumerate(task_bundles):
            bank = AD.LazyPrefixBank(bk, obs_l)
            A_t = torch.as_tensor(chunks_f, dtype=torch.float32, device=bk.device)
            if is_isolated:
                params = add_node(banks, key, rank=rank)
                total_trainable += sum(p.numel() for p in params)
                opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
                sched = None
                on = keys_on(state, {key: scale})
            else:
                params = shared_params
                for pg in opt_shared.param_groups:
                    pg["lr"] = lr
                sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt_shared, T_max=steps_per_task, eta_min=1e-5)
                opt = opt_shared
                on = keys_on(state, {"shared": scale})

            t_losses = []
            for _ in range(steps_per_task):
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
                        rb_sz = max(6, batch // 2)
                        jr = rng.integers(0, anchor_bank.n, size=min(rb_sz, anchor_bank.n))
                        rpre = anchor_bank.take(jr)
                        ra = torch.as_tensor(anchor_chunks[jr], dtype=torch.float32, device=bk.device)
                        tr, er = AD._flow_batch(len(jr), bk.H, bk.A, gen, bk.device)
                        xr = tr[:, None, None] * er + (1.0 - tr[:, None, None]) * ra
                        ur = (er - ra).reshape(len(jr), -1)
                        with on():
                            vr = bk.v_full(xr, tr, rpre)
                        loss_base = AD.flow_loss(bk, vr, ur, xr, tr)

                        if prior_task_banks:
                            p_pick = int(rng.integers(0, len(prior_task_banks)))
                            p_bank, p_A, p_held = prior_task_banks[p_pick]
                            jl = rng.integers(0, p_bank.n, size=min(rb_sz, p_bank.n))
                            lpre = p_bank.take(jl)
                            lh = p_held[jl]
                            if lh.any():
                                ws, we = get_wrist_span(bk, "smolvla", int(lpre.pad_masks.shape[1]))
                                if we > ws:
                                    lpm = lpre.pad_masks.clone()
                                    lpm[torch.as_tensor(lh, device=lpm.device), ws:we] = False
                                    lpre = Prefix(state=lpre.state, pad_masks=lpm, kv=lpre.kv, n=lpre.n)
                            la_t = p_A[jl]
                            tl, el = AD._flow_batch(len(jl), bk.H, bk.A, gen, bk.device)
                            xl = tl[:, None, None] * el + (1.0 - tl[:, None, None]) * la_t
                            ul = (el - la_t).reshape(len(jl), -1)
                            with on():
                                vl = bk.v_full(xl, tl, lpre)
                            loss_prior = AD.flow_loss(bk, vl, ul, xl, tl)
                            loss = (loss_cur + loss_base + loss_prior) / 3.0
                        else:
                            loss = 0.5 * (loss_cur + loss_base)
                    else:
                        loss = loss_cur

                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                if sched is not None:
                    sched.step()
                t_losses.append(float(loss.detach()))
            losses.extend(t_losses)
            print(f"[PR42 TRAIN] {arm} s{seed} ({t_idx+1}/12) tid={tid} ({letter}) loss {t_losses[0]:.4f}->{t_losses[-1]:.4f}", flush=True)
            if is_replay:
                prior_task_banks.append((bank, A_t, held_a))

        assert total_trainable == EXPECTED_PARAMS, f"Param mismatch: {total_trainable} != {EXPECTED_PARAMS}"
        steps_meta = steps_per_task * len(task_bundles)

    meta = {
        "arm": arm, "rung": lora_rung, "k": 5, "rank": rank, "lora_scale": scale,
        "total_steps": int(steps_meta), "lr": lr, "seed": int(seed),
        "use_taskid_prefix": bool(use_taskid_prefix), "tasks": SAME_ROOM_12_TASKS,
        "task_text_to_key": task_text_to_key, "total_trainable_params": int(total_trainable),
        "loss_start": round(float(np.mean(losses[:50])), 4),
        "loss_end": round(float(np.mean(losses[-100:])), 4),
        "script_sha256": script_sha256(), "elapsed_sec": round(time.time() - t0, 1),
    }
    save_banks(banks, keys_saved, str(ckpt_p), meta)
    print(f"[PR42 TRAIN] Saved {ckpt_p} params={total_trainable:,} steps={steps_meta} ({time.time()-t0:.1f}s)", flush=True)


def run_serve_ckpt(arm: str, seed: int, port: int) -> None:
    from lifelong_ood.policy.backbone import Prefix
    from lifelong_ood.policy.parts_flow import ProprioHeld
    from lifelong_ood.policy.serve import GuidedPolicy, serve, warm
    from revival_ablate_serve import load_backbone
    from revival_fewshot_vla import get_wrist_span, load_banks

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    ckpt_p = ckpt_path_for(arm, seed)
    assert ckpt_p.exists(), f"Missing {ckpt_p}"

    bk = load_backbone("smolvla", device="cuda")
    state, _banks, meta = load_banks(bk, "smolvla", str(ckpt_p))
    scale = float(meta["lora_scale"])
    is_isolated = (arm == "l4_skills_r8")

    class PR42Hooks:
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

        def rewrite(self, obs, meta_in):
            if "adapter_key" in meta_in:
                rk = meta_in["adapter_key"]
                self.active_key = rk if (rk and rk != "NONE") else None
            if is_isolated:
                state["on"] = {self.active_key: scale} if self.active_key is not None else {}
            else:
                state["on"] = {"shared": scale}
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

    policy = GuidedPolicy(bk, PR42Hooks())
    warm(policy)
    print(f"[PR42 SERVE] Serving {arm} s{seed} (isolated={is_isolated}, scale={scale:.4f}) on 127.0.0.1:{port}", flush=True)
    serve(policy, host="127.0.0.1", port=port)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["train", "serve_ckpt"])
    ap.add_argument("--arm", required=True, choices=list(TRAIN_ARMS))
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--port", type=int, default=16100)
    args = ap.parse_args()
    if args.stage == "train":
        run_train(args.arm, args.seed)
    else:
        run_serve_ckpt(args.arm, args.seed, args.port)


if __name__ == "__main__":
    main()

