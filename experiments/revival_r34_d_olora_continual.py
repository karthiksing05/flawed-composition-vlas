"""PR34-D: Continual Learning Orthogonal Regularizer Baseline (O-LoRA) Inside PR32-A's Live-Routed Benchmark.

Directly audits O-LoRA (Wang et al., EMNLP 2023) inside PR32-A's exact live-routed 8-skill shared-room
SmolVLA benchmark (3 seeds: 11, 22, 33; bit-identical 13,664,256 adapter params = 8 x rank-8 subspaces;
equalized router-emitted `[TASK_E..L]` tokens; identical live Qwen2.5-VL-7B 12-skill router; 0 oracle keys):
  1. `olora_r64_rs_taskid`: Zero-replay O-LoRA — freezes prior task subspaces (A_{<t}, B_{<t}), applies
     orthogonal subspace loss `lambda_orth * sum_{j<t} ||A_t A_j^T||_F^2` (lambda_orth=0.5), and sums all
     active subspaces densely at inference (`state["on"] = {k: 1.0 for k in all_8_keys}`).
  2. `olora_replay_r64_rs_taskid`: O-LoRA + balanced 1x experience replay (96-frame LIBERO-Goal anchor +
     prior same-room tasks).

Directly tests whether SPARSE modular isolation (`L4-Skills`, 53/120 same-8, 56/60 base) beats DENSE
summed orthogonal subspaces (`O-LoRA` and `O-LoRA + Replay`) inside shared visual rooms (`H-R34-11/12`).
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
from typing import Any, Dict, List, Optional

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path[:0] = [str(HERE), str(REPO), "/coc/flash10/ksingara3/robot/openpi/src"]

OUT_DIR = REPO / "results/revival/r34_d_olora_continual"
OUT_DIR.mkdir(parents=True, exist_ok=True)
CKPT_DIR = OUT_DIR / "ckpts"
CKPT_DIR.mkdir(parents=True, exist_ok=True)

ARMS = ("olora_r64_rs_taskid", "olora_replay_r64_rs_taskid")
SEEDS = (11, 22, 33)
LAMBDA_ORTH = 0.5


def script_sha256() -> str:
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def _orth_loss(banks, cur_key: str, prior_keys: List[str]):
    import torch

    if not prior_keys:
        return None
    losses = []
    for b in banks:
        A_cur = b.A[cur_key].weight.reshape(b.A[cur_key].weight.shape[0], -1).float()
        for pk in prior_keys:
            A_prev = b.A[pk].weight.detach().reshape(b.A[pk].weight.shape[0], -1).float()
            gram = A_cur @ A_prev.T
            losses.append((gram * gram).mean())
    if not losses:
        return None
    return torch.stack(losses).mean()


def run_train(seed: int) -> None:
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

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"

    for arm in ARMS:
        ckpt_p = CKPT_DIR / f"{arm}__s{seed}.pt"
        if ckpt_p.exists():
            print(f"[PR34-D TRAIN] Skip existing {ckpt_p}", flush=True)
            continue

        t0 = time.time()
        is_replay = ("replay" in arm)
        rank = 8  # 8 x rank-8 = 13,664,256 bit-identical params!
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

        state, banks = inject_rung_lora(bk, "smolvla", "rung2_isolated")
        keys_saved = [b[2] for b in task_bundles]

        rng = np.random.default_rng(seed)
        gen = torch.Generator(device="cpu").manual_seed(seed)
        torch.manual_seed(seed)
        prior_keys: List[str] = []
        prior_task_banks: List[tuple] = []
        total_trainable = 0

        for t_idx, (tid, letter, key, txt, obs_l, chunks_f, held_a) in enumerate(task_bundles):
            bank = AD.LazyPrefixBank(bk, obs_l)
            A_t = torch.as_tensor(chunks_f, dtype=torch.float32, device=bk.device)

            # Freeze all previously learned O-LoRA subspaces before adding new task subspace
            for pk in prior_keys:
                for b in banks:
                    for p in list(b.A[pk].parameters()) + list(b.B[pk].parameters()):
                        p.requires_grad_(False)

            params = add_node(banks, key, rank=rank)
            total_trainable += sum(p.numel() for p in params)
            opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)

            # O-LoRA forward pass sums ALL active subspaces densely (prior frozen + current trainable)
            active_keys = prior_keys + [key]
            on = keys_on(state, {ak: 1.0 for ak in active_keys})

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
                            loss = loss_cur + 0.5 * loss_base + 0.5 * loss_prior
                        else:
                            loss = loss_cur + 0.5 * loss_base
                    else:
                        loss = loss_cur

                oloss = _orth_loss(banks, key, prior_keys)
                if oloss is not None:
                    loss = loss + LAMBDA_ORTH * oloss
                    orth_vals.append(float(oloss.detach()))

                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                losses.append(float(loss.detach()))

            print(
                f"[PR34-D TRAIN] {arm} s{seed} ({t_idx+1}/8) tid={tid} ({letter}) "
                f"loss {losses[0]:.4f}->{losses[-1]:.4f} orth={orth_vals[-1] if orth_vals else 0.0:.5f}",
                flush=True,
            )
            prior_keys.append(key)
            if is_replay:
                prior_task_banks.append((bank, A_t, held_a))

        assert total_trainable == 13_664_256, f"Expected 13,664,256 params, got {total_trainable}"
        meta = {
            "arm": arm, "rung": "rung2_isolated", "method": "o_lora_dense_sum", "lambda_orth": LAMBDA_ORTH,
            "k": k, "rank": rank, "rank_per_task": rank, "effective_rank": 64, "lora_scale": 1.0,
            "steps": steps, "lr": lr, "seed": seed, "use_taskid_prefix": True,
            "tasks": SAME_ROOM_8_TASKS, "task_text_to_key": task_text_to_key,
            "total_trainable_params": int(total_trainable),
            "script_sha256": script_sha256(),
            "elapsed_sec": round(time.time() - t0, 1),
        }
        save_banks(banks, keys_saved, str(ckpt_p), meta)
        print(f"[PR34-D TRAIN] Saved {ckpt_p} (params={total_trainable:,}, {time.time() - t0:.1f}s)", flush=True)
        del bk, state, banks, prior_task_banks
        torch.cuda.empty_cache()


def run_serve_vla(arm: str, port: int, seed: int) -> None:
    """Serve O-LoRA arm with ALL 8 orthogonal subspaces summed densely at inference (exact O-LoRA inference)."""
    from lifelong_ood.policy.backbone import Prefix
    from lifelong_ood.policy.parts_flow import ProprioHeld
    from lifelong_ood.policy.serve import GuidedPolicy, serve, warm
    from revival_ablate_serve import load_backbone
    from revival_fewshot_vla import get_wrist_span, load_banks
    from revival_r32_a_routed_scaled_continual import SAME_ROOM_8_TASKS

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"

    ckpt_p = CKPT_DIR / f"{arm}__s{seed}.pt"
    assert ckpt_p.exists(), f"Missing PR34-D checkpoint: {ckpt_p}"

    bk = load_backbone("smolvla", device="cuda")
    state, _banks, meta = load_banks(bk, "smolvla", str(ckpt_p))
    scale = float(meta["lora_scale"])
    all_8_on = {f"l90_{tid}": scale for tid in SAME_ROOM_8_TASKS}

    class PR34OLoRAHooks:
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
            # O-LoRA sums ALL 8 orthogonal subspaces densely at inference!
            state["on"] = all_8_on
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

    policy = GuidedPolicy(bk, hooks=PR34OLoRAHooks())
    warm(policy)
    print(f"[PR34-D O-LoRA VLA] Serving {arm} s{seed} (8 dense orthogonal subspaces) on 127.0.0.1:{port}", flush=True)
    serve(policy, port, host="127.0.0.1")


def run_client(arm: str, seed: int, vla_port: int, router_port: int) -> None:
    """Reuse PR32-A's exact live-routed LIBERO client, writing to PR34-D OUT_DIR."""
    import revival_r32_a_routed_scaled_continual as pr32a

    pr32a.OUT_DIR = OUT_DIR
    pr32a.run_client(arm=arm, seed=seed, vla_port=vla_port, router_port=router_port, is_sanity=False)


def run_summarize() -> None:
    from scipy.stats import binomtest
    from revival_r32_a_routed_scaled_continual import BASE_GOAL_TASKS, SAME_ROOM_8_TASKS

    r32_dir = REPO / "results/revival/r32_a_routed_scaled_continual"

    def _load_arm(base_dir: Path, arm: str) -> Dict[tuple, int]:
        m = {}
        for s in SEEDS:
            p = base_dir / f"eval_{arm}__s{s}.json"
            if not p.exists():
                return {}
            d = json.loads(p.read_text())
            for reg in ("base_goal", "same_room_8"):
                for e in d["episodes_by_regime"][reg]:
                    m[(reg, s, int(e["task_id"]), int(e["init_idx"]))] = int(bool(e["success"]))
        return m

    def _compare(m_a: Dict[tuple, int], m_b: Dict[tuple, int], split: str, tasks: List[int]) -> Dict[str, Any]:
        ks = sorted(k for k in (set(m_a) & set(m_b)) if k[0] == split)
        va = [m_a[k] for k in ks]
        vb = [m_b[k] for k in ks]
        b_cnt = sum(1 for x, y in zip(va, vb) if x == 1 and y == 0)
        c_cnt = sum(1 for x, y in zip(va, vb) if x == 0 and y == 1)
        p_mc = float(binomtest(min(b_cnt, c_cnt), b_cnt + c_cnt, 0.5).pvalue) if (b_cnt + c_cnt) > 0 else 1.0

        blocks = []
        for s in SEEDS:
            for tid in tasks:
                blocks.append(sum(m_a[k] - m_b[k] for k in ks if k[1] == s and k[2] == tid))
        bd = np.array(blocks, dtype=np.float64)
        obs = abs(float(bd.sum()))
        if obs == 0.0:
            p_blk = 1.0
        else:
            rng = np.random.default_rng(42)
            signs = rng.choice([-1.0, 1.0], size=(20000, len(bd)))
            p_blk = float((int(np.sum(np.abs(signs @ bd) >= obs - 1e-12)) + 1) / 20001.0)

        tdiffs = [sum(m_a[k] - m_b[k] for k in ks if k[2] == tid) for tid in tasks]
        tobs = abs(sum(tdiffs))
        if tobs == 0:
            p_task = 1.0
        else:
            T = len(tdiffs)
            ge = sum(1 for mask in range(1 << T) if abs(sum(tdiffs[i] if ((mask >> i) & 1) else -tdiffs[i] for i in range(T))) >= tobs - 1e-12)
            p_task = float(ge / (1 << T))

        return {
            "a_k": sum(va), "b_k": sum(vb), "n": len(ks),
            "b_a_only": b_cnt, "c_b_only": c_cnt,
            "p_mcnemar_two_sided": p_mc, "p_block_perm": p_blk, "p_exact_task_perm": p_task,
        }

    m_l4 = _load_arm(r32_dir, "detached_iso_r8_routed")
    out: Dict[str, Any] = {"script_sha256": script_sha256(), "arms": {}, "contrasts": {}}
    for arm in ARMS:
        m = _load_arm(OUT_DIR, arm)
        if not m:
            continue
        b_ks = [k for k in m if k[0] == "base_goal"]
        s_ks = [k for k in m if k[0] == "same_room_8"]
        out["arms"][arm] = {
            "base_k": sum(m[k] for k in b_ks), "base_n": len(b_ks),
            "same8_k": sum(m[k] for k in s_ks), "same8_n": len(s_ks),
        }
        if m_l4:
            tag = "H_R34_11_l4_vs_olora" if arm == "olora_r64_rs_taskid" else "H_R34_12_l4_vs_olora_replay"
            out["contrasts"][f"{tag}_same8"] = _compare(m_l4, m, "same_room_8", list(SAME_ROOM_8_TASKS))
            out["contrasts"][f"{tag}_base60"] = _compare(m_l4, m, "base_goal", list(BASE_GOAL_TASKS))

    (OUT_DIR / "pr34_d_summary.json").write_text(json.dumps(out, indent=2))
    print("[PR34-D SUMMARY]", json.dumps(out, indent=2), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["train", "serve_vla", "client", "summarize"])
    ap.add_argument("--arm", default="olora_r64_rs_taskid")
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--vla-port", type=int, default=18945)
    ap.add_argument("--router-port", type=int, default=18946)
    args = ap.parse_args()
    if args.stage == "train":
        run_train(args.seed)
    elif args.stage == "serve_vla":
        run_serve_vla(args.arm, args.vla_port, args.seed)
    elif args.stage == "client":
        run_client(args.arm, args.seed, args.vla_port, args.router_port)
    elif args.stage == "summarize":
        run_summarize()


if __name__ == "__main__":
    main()
