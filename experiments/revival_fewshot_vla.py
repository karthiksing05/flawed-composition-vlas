"""Direction A (Few-Shot): Structural Adaptation Ladder for Monolithic VLAs in New Environments.

Adapts a frozen monolithic VLA (SmolVLA or pi0.5) sequentially across 4 unseen LIBERO-90 environments
with k in {1, 5, 10} demonstrations per environment, comparing 4 structural rungs:
  - base              : zero-shot frozen VLA (no adaptation)
  - rung0_joint       : Monolithic shared LoRA across BOTH VLM (vision+language) and Action Expert
                        (unconstrained cross-modal coupling -> forgetting + context overfitting)
  - rung1_shared      : Frozen VLM + shared unkeyed LoRA on Action Expert
                        (stops VLM drift, keeps sequential motor interference)
  - rung2_isolated    : Frozen VLM + task-isolated KeyedLoRA on Action Expert
                        (exact BWT=0 by construction; still vulnerable to k-shot visual shortcutting)
  - rung3_structured  : Frozen VLM + isolated KeyedLoRA + Cross-Modal Bottleneck:
                        (a) base-velocity anchor (zero-spillover regularization),
                        (b) appearance-jitter augmentation (breaks background/lighting shortcuts),
                        (c) proprioceptive post-grasp wrist-token attention masking (enforces I1).

Evaluated in live closed-loop LIBERO simulation on:
  1. Base retention (LIBERO-Goal tasks 0, 1, 2, 5 -> exact BWT)
  2. New-environment few-shot success (LIBERO-90 unseen scenes 36, 41, 57, 86)
  3. Zero-shot visual-shift transfer (LIBERO-90 unseen scenes + bg_jitter)

Memory discipline: saves ONLY compact LoRA A/B weights (~5-25 MB per rung), never full checkpoints.
"""
from __future__ import annotations

import argparse
import logging
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path[:0] = [HERE, REPO, "/coc/flash10/ksingara3/robot/openpi/src"]

from lifelong_ood.experts.lora import add_node, inject_keyed_lora, keys_on  # noqa: E402
from lifelong_ood.policy import adapt as AD  # noqa: E402
from lifelong_ood.policy import data as D  # noqa: E402
from lifelong_ood.policy.backbone import Prefix  # noqa: E402
from lifelong_ood.policy.parts_flow import ProprioHeld  # noqa: E402
from lifelong_ood.policy.serve import GuidedPolicy, serve, warm  # noqa: E402
from revival_ablate_serve import apply_bg_jitter, load_backbone  # noqa: E402

# 4 genuinely distinct unseen LIBERO-90 scenes (Kitchen-7, Kitchen-9, LivingRoom, Study-4)
NEW_ENV_TASKS = [36, 41, 57, 86]
# 4 base LIBERO-Goal tasks for backward-transfer (BWT) evaluation
BASE_GOAL_TASKS = [0, 1, 2, 5]


def random_appearance_jitter(img_u8: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Randomized lighting/color-cast/contrast augmentation (geometry untouched) to break
    visual-appearance shortcuts during few-shot adaptation."""
    x = img_u8.astype(np.float32)
    contrast = float(rng.uniform(0.85, 1.18))
    gains = rng.uniform(0.84, 1.16, size=(1, 1, 3)).astype(np.float32)
    bias = rng.uniform(-14.0, 14.0, size=(1, 1, 3)).astype(np.float32)
    x = np.clip((x - 128.0) * contrast + 128.0, 0.0, 255.0)
    x = np.clip(x * gains + bias, 0.0, 255.0).astype(np.uint8)
    return x


def load_l90_task_data(bk, norm, demos90, tid: int, k_demos: int, stride: int = 2,
                       augment_jitter: bool = False, seed: int = 0):
    """Load k demonstrations of an unseen LIBERO-90 task into (obs_dicts, chunks_full, held_flags)."""
    eps = demos90.episodes_of_task(tid)[:k_demos]
    rng = np.random.default_rng(seed + tid * 100)
    obs_list, chunk_list, held_list = [], [], []
    task_text = None
    for ei in eps:
        ep = demos90.load(ei)
        task_text = ep["task"]
        img_a, img_w = demos90.frames(ei)
        T = len(ep["actions"])
        idx, _ = D.chunk_indices(T, bk.H)
        # Compute proprioceptive held phase along the demo
        det = ProprioHeld(tw=0.010, lift=0.010)
        held_ep = np.zeros(T, dtype=bool)
        last_cmd = -1.0
        for t in range(T):
            st = ep["state"][t]
            held_ep[t] = det.step(st[6:8], last_cmd, st[2])
            last_cmd = float(ep["actions"][t, -1])

        sel = np.arange(0, T, stride)
        chunks_raw = ep["actions"][idx[sel]]  # [n, H, 7]
        states_sel = ep["state"][sel]
        rows = D.to_rows(chunks_raw, norm)
        full = D.pad_rows(rows, bk.H, bk.a, bk.A).reshape(len(sel), bk.H, bk.A)

        for j, t in enumerate(sel):
            ob = {
                "observation/image": img_a[t],
                "observation/wrist_image": img_w[t],
                "observation/state": ep["state"][t],
                "prompt": task_text,
            }
            obs_list.append(ob)
            chunk_list.append(full[j])
            held_list.append(bool(held_ep[t]))
            if augment_jitter:
                # One appearance-jittered twin per frame (breaks background/color shortcutting)
                ob_j = dict(ob)
                ob_j["observation/image"] = random_appearance_jitter(img_a[t], rng)
                obs_list.append(ob_j)
                chunk_list.append(full[j])
                held_list.append(bool(held_ep[t]))

    chunks_full = np.stack(chunk_list, axis=0).astype(np.float32)
    held_arr = np.asarray(held_list, dtype=bool)
    return obs_list, chunks_full, held_arr, task_text


def load_anchor_data(bk, norm, n_frames: int = 128, seed: int = 0):
    """Sample reference observations from LIBERO-Goal training demos for zero-spillover anchoring."""
    demos = D.Demos()
    rng = np.random.default_rng(seed)
    goal_eps = [e["episode_index"] for e in demos.eps if int(e["episode_index"]) >= 0
                and demos.tasks[e.get("task_index", 0) if "task_index" in e else 0] is not None]
    # Pick episodes from LIBERO-Goal suite (task_index 10..19)
    goal_tids = set(D.SUITES["libero_goal"])
    sel_eps = []
    for tid in sorted(goal_tids):
        te = demos.episodes(tid)
        if te:
            sel_eps.append(te[0])
    obs_list, chunk_list = [], []
    per_ep = max(4, n_frames // max(1, len(sel_eps)))
    for ei in sel_eps:
        ep = demos.load(ei, images=True)
        T = len(ep["actions"])
        idx, _ = D.chunk_indices(T, bk.H)
        picks = rng.choice(T, size=min(per_ep, T), replace=False)
        chunks_raw = ep["actions"][idx[picks]]
        rows = D.to_rows(chunks_raw, norm)
        full = D.pad_rows(rows, bk.H, bk.a, bk.A).reshape(len(picks), bk.H, bk.A)
        for j, t in enumerate(picks):
            obs_list.append(demos.observation(ep, int(t)))
            chunk_list.append(full[j])
    return obs_list, np.stack(chunk_list, axis=0).astype(np.float32)


def get_wrist_span(bk, model_name: str, P: int):
    if model_name == "pi05":
        return (256, 512)
    if model_name == "smolvla":
        m = bk.model
        img_tok = int(bk._img_tok) if getattr(bk, "_img_tok", None) else 64
        sp = (m.global_image_start_token.numel() + m.image_end_token.numel()) if m.add_image_special_tokens else 0
        per_img = img_tok + sp
        return (per_img, 2 * per_img)
    return (0, 0)


def prefix_with_grad(bk, model_name: str, obs_dicts):
    """Compute VLM prefix WITH gradients enabled (for rung0_joint monolithic VLM+Expert adaptation)."""
    o = bk.observations(obs_dicts)
    if model_name == "smolvla":
        from lerobot.policies.smolvla.modeling_smolvla import make_att_2d_masks
        m = bk.model
        embs, pad, att = m.embed_prefix(o.images, o.img_masks, o.lang_tokens, o.lang_masks, state=o.state)
        att2d = make_att_2d_masks(pad, att)
        pos = torch.cumsum(pad, dim=1) - 1
        _, kv = m.vlm_with_expert.forward(
            attention_mask=att2d, position_ids=pos, past_key_values=None,
            inputs_embeds=[embs, None], use_cache=bk.cfg.use_cache, fill_kv_cache=True,
        )
        return Prefix(state=o.state, pad_masks=pad, kv=kv, n=int(o.state.shape[0]))
    if model_name == "pi05":
        from openpi.models_pytorch.pi0_pytorch import make_att_2d_masks
        m = bk.model
        imgs, imasks, lang, lmask, state = m._preprocess_observation(o, train=False)
        embs, pad, att = m.embed_prefix(imgs, imasks, lang, lmask)
        att2d = make_att_2d_masks(pad, att)
        att2d_4d = m._prepare_attention_masks_4d(att2d)
        pos = torch.cumsum(pad, dim=1) - 1
        _, kv = m.paligemma_with_expert.forward(
            attention_mask=att2d_4d, position_ids=pos, past_key_values=None,
            inputs_embeds=[embs, None], use_cache=True,
        )
        return Prefix(state=state, pad_masks=pad, kv=kv, n=int(state.shape[0]))
    raise ValueError(f"Unsupported model for joint VLM grad: {model_name}")


def inject_rung_lora(bk, model_name: str, rung: str):
    """Inject KeyedLoRA banks according to structural rung."""
    state = {"on": frozenset()}
    if rung == "rung0_joint":
        # Monolithic cross-modal coupling: LoRA on BOTH VLM (vision + language) and Action Expert!
        root_mod = bk.model.vlm_with_expert if model_name == "smolvla" else bk.model.paligemma_with_expert
        banks = inject_keyed_lora(root_mod, state, exclude=("lm_head", "embed_tokens"))
    else:
        # VLM frozen: LoRA strictly inside Action Expert
        banks = inject_keyed_lora(bk.expert, state, exclude=("lm_head", "embed_tokens"))
    return state, banks


def save_banks(banks, keys, path, meta):
    """Save ONLY compact LoRA A/B weights (a few MBs) + metadata."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    payload = {
        "meta": meta,
        "keys": list(keys),
        "weights": {
            key: {
                str(i): {
                    "A": bank.A[key].weight.detach().cpu().to(torch.float16),
                    "B": bank.B[key].weight.detach().cpu().to(torch.float16),
                }
                for i, bank in enumerate(banks)
                if key in bank.A
            }
            for key in keys
        },
    }
    torch.save(payload, path)
    sz_mb = os.path.getsize(path) / (1024 * 1024)
    logging.info(f"[fewshot] Saved compact LoRA adapter ({sz_mb:.1f} MB) -> {path}")


def load_banks(bk, model_name: str, path: str):
    payload = torch.load(path, map_location="cpu", weights_only=False)
    meta = payload["meta"]
    rung = meta["rung"]
    rank = int(meta["rank"])
    state, banks = inject_rung_lora(bk, model_name, rung)
    for key in payload["keys"]:
        add_node(banks, key, rank=rank)
        wmap = payload["weights"][key]
        with torch.no_grad():
            for i_s, wb in wmap.items():
                bank = banks[int(i_s)]
                bank.A[key].weight.copy_(wb["A"].to(bank.A[key].weight.device, bank.A[key].weight.dtype))
                bank.B[key].weight.copy_(wb["B"].to(bank.B[key].weight.device, bank.B[key].weight.dtype))
    return state, banks, meta


def train_rung(args):
    t0 = time.time()
    bk = load_backbone(args.model, device="cuda")
    norm = D.Norm.for_backbone(bk)
    demos90 = D.Demos90()

    # Load all 4 unseen LIBERO-90 tasks
    aug_jitter = args.rung in ("rung3_structured", "rung1_shared_anchor")
    stride = 1 if args.k == 1 else (2 if args.k <= 5 else 3)
    task_bundles = []
    task_text_to_key = {}
    for tid in NEW_ENV_TASKS:
        obs_l, chunks_f, held_a, txt = load_l90_task_data(
            bk, norm, demos90, tid, k_demos=args.k, stride=stride,
            augment_jitter=aug_jitter, seed=args.seed,
        )
        key = f"l90_{tid}"
        task_text_to_key[txt.strip().lower()] = key
        task_bundles.append((tid, key, txt, obs_l, chunks_f, held_a))
        logging.info(f"[fewshot] Loaded l90 tid={tid} k={args.k} frames={len(obs_l)} held={int(held_a.sum())} | {txt}")

    # Load reference anchor / replay bank for structured & continual-learning control rungs
    anchor_bank, anchor_chunks = None, None
    if args.rung in ("rung3_structured", "rung1_shared_anchor", "rung1_shared_replay"):
        a_obs, anchor_chunks = load_anchor_data(bk, norm, n_frames=96, seed=args.seed)
        if args.model == "smolvla":
            anchor_bank = AD.LazyPrefixBank(bk, a_obs)
        else:
            anchor_bank = AD.PrefixBank(bk, a_obs, block=16, store="cpu")
        logging.info(f"[fewshot] Prepared anchor/replay bank ({len(a_obs)} base LIBERO-Goal frames)")

    state, banks = inject_rung_lora(bk, args.model, args.rung)
    shared_mode = args.rung in ("rung0_joint", "rung1_shared", "rung1_shared_anchor", "rung1_shared_replay")
    keys_saved = ["shared"] if shared_mode else [b[1] for b in task_bundles]

    # For Experience Replay control (rung1_shared_replay), accumulate seen LIBERO-90 frames too
    replay_l90_obs: list[dict] = []
    replay_l90_chunks: list[np.ndarray] = []

    if shared_mode:
        shared_params = add_node(banks, "shared", rank=args.rank)
        opt_shared = torch.optim.AdamW(shared_params, lr=args.lr, weight_decay=1e-4)
        logging.info(f"[fewshot] {args.rung}: injected shared LoRA ({AD.n_params(shared_params):,} params)")

    batch_sz = args.batch if args.rung != "rung0_joint" else min(args.batch, 8 if args.model == "pi05" else 16)
    rng = np.random.default_rng(args.seed)
    gen = torch.Generator(device="cpu").manual_seed(args.seed)
    torch.manual_seed(args.seed)

    for tid, key, txt, obs_l, chunks_f, held_a in task_bundles:
        t_task = time.time()
        if shared_mode:
            active_key = "shared"
            params = shared_params
            opt = opt_shared
        else:
            active_key = key
            params = add_node(banks, active_key, rank=args.rank)
            opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=1e-4)

        A_t = torch.as_tensor(chunks_f, dtype=torch.float32, device=bk.device)
        bank = None
        if args.rung != "rung0_joint":
            if args.model == "smolvla":
                bank = AD.LazyPrefixBank(bk, obs_l)
            else:
                bank = AD.PrefixBank(bk, obs_l, block=16, store="cpu")
                # For pi05 rung3_structured / rung1_shared_anchor, pre-apply proprioceptive wrist-token masking
                if args.rung in ("rung3_structured", "rung1_shared_anchor"):
                    ws, we = get_wrist_span(bk, args.model, int(bank.pad.shape[1]))
                    if we > ws:
                        held_idx = np.nonzero(held_a)[0]
                        if len(held_idx) > 0:
                            bank.pad[held_idx, ws:we] = False

        replay_l90_bank = None
        replay_l90_A = None
        if args.rung == "rung1_shared_replay" and replay_l90_obs:
            replay_l90_bank = AD.LazyPrefixBank(bk, replay_l90_obs) if args.model == "smolvla" else AD.PrefixBank(bk, replay_l90_obs, block=16, store="cpu")
            replay_l90_A = torch.as_tensor(np.concatenate(replay_l90_chunks, axis=0), dtype=torch.float32, device=bk.device)

        on = keys_on(state, {active_key})
        losses = []
        for s in range(1, args.steps + 1):
            idx = rng.integers(0, len(obs_l), size=min(batch_sz, len(obs_l)))
            a = A_t[idx]
            t_f, eps = AD._flow_batch(len(idx), bk.H, bk.A, gen, bk.device)
            xt = t_f[:, None, None] * eps + (1.0 - t_f[:, None, None]) * a
            u = (eps - a).reshape(len(idx), -1)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                with on():
                    if args.rung == "rung0_joint":
                        pre = prefix_with_grad(bk, args.model, [obs_l[int(i)] for i in idx])
                    else:
                        pre = bank.take(idx)
                        if args.rung in ("rung3_structured", "rung1_shared_anchor") and args.model == "smolvla":
                            h_batch = held_a[idx]
                            if h_batch.any():
                                ws, we = get_wrist_span(bk, args.model, int(pre.pad_masks.shape[1]))
                                if we > ws:
                                    pm = pre.pad_masks.clone()
                                    pm[torch.as_tensor(h_batch, device=pm.device), ws:we] = False
                                    pre = Prefix(state=pre.state, pad_masks=pm, kv=pre.kv, n=pre.n)
                    v = bk.v_full(xt, t_f, pre)
                loss = AD.flow_loss(bk, v, u, xt, t_f)

                if args.rung in ("rung3_structured", "rung1_shared_anchor") and anchor_bank is not None:
                    j = rng.integers(0, anchor_bank.n, size=min(batch_sz, anchor_bank.n))
                    apre = anchor_bank.take(j)
                    aa = torch.as_tensor(anchor_chunks[j], dtype=torch.float32, device=bk.device)
                    ta, ea = AD._flow_batch(len(j), bk.H, bk.A, gen, bk.device)
                    xa = ta[:, None, None] * ea + (1.0 - ta[:, None, None]) * aa
                    with torch.no_grad():
                        v_off = bk.v_full(xa, ta, apre)
                    with on():
                        v_on = bk.v_full(xa, ta, apre)
                    la = ((v_on - v_off) ** 2).mean()
                    loss = loss + args.anchor_weight * la

                if args.rung == "rung1_shared_replay" and anchor_bank is not None:
                    jr = rng.integers(0, anchor_bank.n, size=min(max(4, batch_sz // 2), anchor_bank.n))
                    rpre = anchor_bank.take(jr)
                    ra = torch.as_tensor(anchor_chunks[jr], dtype=torch.float32, device=bk.device)
                    tr, er = AD._flow_batch(len(jr), bk.H, bk.A, gen, bk.device)
                    xr = tr[:, None, None] * er + (1.0 - tr[:, None, None]) * ra
                    ur = (er - ra).reshape(len(jr), -1)
                    with on():
                        vr = bk.v_full(xr, tr, rpre)
                    loss = loss + 0.5 * AD.flow_loss(bk, vr, ur, xr, tr)
                    if replay_l90_bank is not None and replay_l90_A is not None:
                        jl = rng.integers(0, replay_l90_bank.n, size=min(max(4, batch_sz // 2), replay_l90_bank.n))
                        lpre = replay_l90_bank.take(jl)
                        la_t = replay_l90_A[jl]
                        tl, el = AD._flow_batch(len(jl), bk.H, bk.A, gen, bk.device)
                        xl = tl[:, None, None] * el + (1.0 - tl[:, None, None]) * la_t
                        ul = (el - la_t).reshape(len(jl), -1)
                        with on():
                            vl = bk.v_full(xl, tl, lpre)
                        loss = loss + 0.5 * AD.flow_loss(bk, vl, ul, xl, tl)

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            losses.append(float(loss.detach().cpu()))

        logging.info(
            f"[fewshot] {args.model}/{args.rung} k={args.k} task={tid} ({args.steps} steps, "
            f"{time.time() - t_task:.1f}s) loss {losses[0]:.4f} -> {np.mean(losses[-20:]):.4f}"
        )
        if args.rung == "rung1_shared_replay":
            replay_l90_obs.extend(obs_l)
            replay_l90_chunks.append(chunks_f)
        del bank, A_t, replay_l90_bank, replay_l90_A
        torch.cuda.empty_cache()

    out_path = os.path.join(args.out_dir, f"{args.rung}.pt")
    meta = {
        "model": args.model,
        "rung": args.rung,
        "k": args.k,
        "rank": args.rank,
        "steps": args.steps,
        "seed": args.seed,
        "tasks": NEW_ENV_TASKS,
        "task_text_to_key": task_text_to_key,
        "train_secs": round(time.time() - t0, 1),
    }
    save_banks(banks, keys_saved, out_path, meta)


class FewShotServeHooks:
    """Serves a trained few-shot structural rung with optional bg_jitter shift."""

    def __init__(self, bk, model_name: str, rung: str, state: dict | None,
                 task_text_to_key: dict, bg_jitter: bool = False):
        self.bk = bk
        self.model_name = model_name
        self.rung = rung
        self.state = state
        self.task_text_to_key = task_text_to_key
        self.bg_jitter = bg_jitter
        self.det = ProprioHeld(tw=0.010, lift=0.010)
        self.last_cmd = -1.0
        self.held = False
        self.active_keys = frozenset()

    def rewrite(self, obs, meta):
        if meta.get("episode_start"):
            self.det = ProprioHeld(tw=0.010, lift=0.010)
            self.last_cmd = -1.0
            self.held = False
        st = np.asarray(obs["observation/state"], dtype=np.float32)
        self.held = bool(self.det.step(st[6:8], self.last_cmd, st[2]))

        # Select active LoRA key(s) BEFORE prefix() runs (so rung0_joint VLM LoRA is active during prefix!)
        if self.state is not None:
            if self.rung in ("rung0_joint", "rung1_shared", "rung1_shared_anchor", "rung1_shared_replay"):
                self.active_keys = frozenset({"shared"})
            elif self.rung in ("rung2_isolated", "rung3_structured"):
                p = str(obs["prompt"]).strip().lower()
                k = self.task_text_to_key.get(p)
                self.active_keys = frozenset({k}) if k is not None else frozenset()
            else:
                self.active_keys = frozenset()
            self.state["on"] = self.active_keys

        if not self.bg_jitter:
            return obs
        out = dict(obs)
        out["observation/image"] = apply_bg_jitter(np.asarray(obs["observation/image"]))
        return out

    def transform_prefix(self, pre):
        # For rung3_structured / rung1_shared_anchor on active new-env tasks, mask wrist tokens during carry/place
        if self.rung in ("rung3_structured", "rung1_shared_anchor") and self.held and self.active_keys:
            ws, we = get_wrist_span(self.bk, self.model_name, int(pre.pad_masks.shape[1]))
            if we > ws:
                pm = pre.pad_masks.clone()
                pm[:, ws:we] = False
                return Prefix(state=pre.state, pad_masks=pm, kv=pre.kv, n=pre.n)
        return pre

    def observe(self, actions):
        a = np.asarray(actions, dtype=np.float32)
        self.last_cmd = float(a[min(4, len(a) - 1), -1])

    def __call__(self, obs, pre, meta):
        return None, None


def serve_rung(args):
    bk = load_backbone(args.model, device="cuda")
    if args.rung == "base":
        state, task_map = None, {}
    else:
        ckpt = os.path.join(args.out_dir, f"{args.rung}.pt")
        state, _, meta = load_banks(bk, args.model, ckpt)
        task_map = meta["task_text_to_key"]
    hooks = FewShotServeHooks(bk, args.model, args.rung, state, task_map, bg_jitter=args.bg_jitter)
    policy = GuidedPolicy(bk, hooks=hooks, num_steps=bk.num_steps, seed=args.seed)
    logging.info(f"[fewshot_serve] model={args.model} rung={args.rung} bg_jitter={args.bg_jitter} | {bk.describe()}")
    warm(policy)
    serve(policy, args.port)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=("train", "serve"))
    ap.add_argument("--model", required=True, choices=("smolvla", "pi05"))
    ap.add_argument(
        "--rung",
        required=True,
        choices=(
            "base", "rung0_joint", "rung1_shared",
            "rung1_shared_anchor", "rung1_shared_replay",
            "rung2_isolated", "rung3_structured",
        ),
    )
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--rank", type=int, default=8)
    ap.add_argument("--steps", type=int, default=250)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--anchor-weight", type=float, default=0.5)
    ap.add_argument("--port", type=int, default=9200)
    ap.add_argument("--bg-jitter", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    if args.stage == "train":
        train_rung(args)
    else:
        serve_rung(args)


if __name__ == "__main__":
    main()
