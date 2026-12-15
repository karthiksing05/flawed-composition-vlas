"""PR37-A2: Clean 3-Seed Same-Base Qwen3.5-4B Validated Visuomotor + Real Driess et al. L2-KI Factorial.

Registered as PR37 Amendment #11 after PR37-A's own preregistered visuomotor fit gate revealed two
concrete architectural flaws in PR37-A:
  1. Single-token readout without direct continuous proprioception in `act_head` prevented stop-grad
     `l2_ki_real` from learning motor control (0.318 L1 = constant median) and left all motor arms
     above `frame_aware_median_l1` (0.1431).
  2. Training VLM LoRA at high lr=3e-4 exclusively on 4 binary Yes/No LIBERO-arm questions poisoned
     Yes/No calibration even with zero motor gradients (`l2_ki_real` ZS=51.7%).

PR37-A2 fixes BOTH cleanly while preserving 100% matched 1-line causal isolation across 3 seeds (11, 22, 33):
  - Action head (shared identically by l1_cont_0vqa, l1_cont_50sem, l2_ki_real):
      reads `[mean_pool(h_vlm_last), proj(proprio_8d)]` (mirroring real VLAs / Driess et al. KI
      where the action expert receives VLM features + continuous proprioception) at `lr_head = 1e-3`.
  - VLM LoRA (rank 16, alpha 32) trains at realistic `lr_lora = 1e-4` (cosine -> 1e-5, 1,000 steps, bs=8).
  - Semantic co-training (shared identically by l1_cont_50sem, l2_ki_real, l4_tool_grounded):
      non-trivial 5-field image-dependent grounded-state JSON SFT (`tool, grip, quad, height, stage`),
      eliminating narrow binary Yes/No calibration poisoning while ensuring ||Delta_theta_B||_2 > 0!
  - Hard visuomotor fit & visual-reliance gates:
      (a) Pre-computes a proprioception+task-ID-only MLP baseline on the exact same 10,000 train / 300 val split;
      (b) Every continuous motor arm logs BOTH real-image held-out L1 AND blank-image held-out L1
          (verifying genuine visual VLM feature usage beyond proprioception!).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

SCRIPT_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path[:0] = [str(HERE), str(REPO)]

from revival_r37_a_real_causal_coupling import (  # noqa: E402
    BASELINES_PATH,
    DEPTH_NAMES,
    LIBERO_GOAL_SLUGS,
    PACK_PATH,
    REL680_PATH,
    _auroc_binary,
    _eval_qwen35_rel680,
    _make_grounded_tool_json,
    _resolve_hf_snapshot,
    _wrap_qwen35_lora,
)

OUT_DIR = REPO / "results/revival/r37_a2_clean_ki_factorial"
OUT_DIR.mkdir(parents=True, exist_ok=True)
PROPRIO_BASE_PATH = OUT_DIR / "pr37_a2_proprio_baseline.json"

SEEDS = (11, 22, 33)
CAUSAL_ARMS = (
    "l1_cont_0vqa",
    "l1_acttok_0vqa",
    "l1_cont_50sem",
    "l2_ki_real",
    "l4_tool_grounded",
)


def _norm_proprio(ee: np.ndarray, ori: np.ndarray, gr: np.ndarray, mu: np.ndarray, sd: np.ndarray) -> np.ndarray:
    raw = np.concatenate([ee, ori, gr], axis=-1).astype(np.float32)  # (..., 8)
    return (raw - mu) / sd


def run_proprio_baseline() -> None:
    """Train a matched 3-seed proprioception+task-ID-only MLP baseline (zero vision!) on the exact 10k/300 split."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    pack = np.load(PACK_PATH, allow_pickle=True)
    baselines = json.loads(BASELINES_PATH.read_text())
    tr_acts, tr_tids = pack["tr_acts"], pack["tr_tids"]
    tr_ee, tr_ori, tr_grip = pack["tr_ee"], pack["tr_ori"], pack["tr_grip"]
    va_acts, va_tids = pack["va_acts"], pack["va_tids"]
    va_ee, va_ori, va_grip = pack["va_ee"], pack["va_ori"], pack["va_grip"]
    q01, span = pack["q01"], pack["span"]
    val_eval_idxs = np.array(baselines["val_eval_idxs"], dtype=int)

    tr_raw_p = np.concatenate([tr_ee, tr_ori, tr_grip], axis=1).astype(np.float32)
    p_mu = tr_raw_p.mean(axis=0)
    p_sd = tr_raw_p.std(axis=0) + 1e-5
    tr_p = (tr_raw_p - p_mu) / p_sd
    va_p = (np.concatenate([va_ee, va_ori, va_grip], axis=1).astype(np.float32) - p_mu) / p_sd

    tr_oh = np.eye(10, dtype=np.float32)[tr_tids]
    va_oh = np.eye(10, dtype=np.float32)[va_tids]
    X_tr = torch.tensor(np.concatenate([tr_p, tr_oh], axis=1), device="cuda")
    Y_tr = torch.tensor(np.clip(2.0 * (tr_acts - q01) / span - 1.0, -1.0, 1.0).astype(np.float32), device="cuda")
    X_va = torch.tensor(np.concatenate([va_p[val_eval_idxs], va_oh[val_eval_idxs]], axis=1), device="cuda")
    Y_va = np.clip(2.0 * (va_acts[val_eval_idxs] - q01) / span - 1.0, -1.0, 1.0).astype(np.float32)

    seed_l1s = []
    for s in SEEDS:
        torch.manual_seed(s)
        rng = np.random.default_rng(s)
        mlp = nn.Sequential(
            nn.Linear(18, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, 7),
        ).to("cuda")
        opt = torch.optim.AdamW(mlp.parameters(), lr=1e-3, weight_decay=1e-4)
        for _ in range(1000):
            idx = rng.integers(0, len(X_tr), size=8)
            opt.zero_grad()
            loss = F.l1_loss(mlp(X_tr[idx]), Y_tr[idx])
            loss.backward()
            opt.step()
        mlp.eval()
        with torch.no_grad():
            pred = mlp(X_va).cpu().numpy()
        seed_l1s.append(round(float(np.mean(np.abs(pred - Y_va))), 4))

    out = {
        "proprio_taskid_mlp_l1_mean": round(float(np.mean(seed_l1s)), 4),
        "proprio_taskid_mlp_l1_per_seed": seed_l1s,
        "constant_median_l1": baselines["constant_median_l1"],
        "pertask_median_l1": baselines["pertask_median_l1"],
        "frame_aware_median_l1": baselines["frame_aware_median_l1"],
        "script_sha256": SCRIPT_SHA256,
    }
    PROPRIO_BASE_PATH.write_text(json.dumps(out, indent=2))
    print(f"[PR37-A2 PROPRIO BASELINE] {json.dumps(out, indent=2)}", flush=True)


def run_causal_arm(arm: str, seed: int, steps: int = 1000, batch_size: int = 8) -> None:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from PIL import Image
    from transformers import AutoModelForImageTextToText, AutoProcessor

    assert arm in CAUSAL_ARMS
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"

    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)

    pack = np.load(PACK_PATH, allow_pickle=True)
    baselines = json.loads(BASELINES_PATH.read_text())
    tr_imgs, tr_acts, tr_tids = pack["tr_imgs"], pack["tr_acts"], pack["tr_tids"]
    tr_ee, tr_ori, tr_grip, tr_slot = pack["tr_ee"], pack["tr_ori"], pack["tr_grip"], pack["tr_slot"]
    va_imgs, va_acts, va_tids = pack["va_imgs"], pack["va_acts"], pack["va_tids"]
    va_ee, va_ori, va_grip, va_slot = pack["va_ee"], pack["va_ori"], pack["va_grip"], pack["va_slot"]
    task_names = [str(s) for s in pack["task_names"]]
    q01, span = pack["q01"], pack["span"]
    task_med_ee, task_med_gw = pack["task_med_ee"], pack["task_med_gw"]
    tr_gw = tr_grip[:, 0] - tr_grip[:, 1]
    va_gw = va_grip[:, 0] - va_grip[:, 1]
    val_eval_idxs = np.array(baselines["val_eval_idxs"], dtype=int)

    tr_raw_p = np.concatenate([tr_ee, tr_ori, tr_grip], axis=1).astype(np.float32)
    p_mu = tr_raw_p.mean(axis=0)
    p_sd = tr_raw_p.std(axis=0) + 1e-5
    tr_p = (tr_raw_p - p_mu) / p_sd
    va_p = (np.concatenate([va_ee, va_ori, va_grip], axis=1).astype(np.float32) - p_mu) / p_sd

    def _norm_act(a: np.ndarray) -> np.ndarray:
        return np.clip(2.0 * (a - q01) / span - 1.0, -1.0, 1.0).astype(np.float32)

    def _bin_act(a_norm: np.ndarray) -> np.ndarray:
        return np.clip(np.round((a_norm + 1.0) * 0.5 * 255.0).astype(np.int64), 0, 255)

    tr_acts_n = _norm_act(tr_acts)
    va_acts_n = _norm_act(va_acts)

    lp = _resolve_hf_snapshot("Qwen/Qwen3.5-4B")
    proc = AutoProcessor.from_pretrained(lp, local_files_only=True)
    model = AutoModelForImageTextToText.from_pretrained(lp, dtype=torch.bfloat16, device_map="cuda", local_files_only=True)
    vocab_size = int(model.get_input_embeddings().weight.shape[0])
    hid_dim = int(model.config.text_config.hidden_size)
    act_tok_offset = vocab_size - 2048

    lora_params = _wrap_qwen35_lora(model, rank=16, alpha=32.0)

    is_cont = arm in ("l1_cont_0vqa", "l1_cont_50sem", "l2_ki_real")
    is_ki = (arm == "l2_ki_real")
    has_sem = arm in ("l1_cont_50sem", "l2_ki_real")
    is_acttok = (arm == "l1_acttok_0vqa")
    is_tool = (arm == "l4_tool_grounded")

    class VLAFactoredActionHead(nn.Module):
        """Standard VLA/KI action head reading pooled VLM features + continuous 8D proprioception."""
        def __init__(self, d_vlm: int, d_prop: int = 8):
            super().__init__()
            self.vlm_proj = nn.Sequential(nn.LayerNorm(d_vlm), nn.Linear(d_vlm, 512), nn.GELU())
            self.prop_proj = nn.Sequential(nn.Linear(d_prop, 64), nn.GELU())
            self.head = nn.Sequential(
                nn.Linear(512 + 64, 512), nn.GELU(), nn.Linear(512, 256), nn.GELU(), nn.Linear(256, 7),
            )

        def forward(self, h_pool: torch.Tensor, prop: torch.Tensor) -> torch.Tensor:
            return self.head(torch.cat([self.vlm_proj(h_pool), self.prop_proj(prop)], dim=-1))

    act_head = None
    param_groups = [{"params": lora_params, "lr": 1e-4}]
    train_params = list(lora_params)
    if is_cont:
        act_head = VLAFactoredActionHead(hid_dim, 8).to("cuda", dtype=torch.float32)
        param_groups.append({"params": list(act_head.parameters()), "lr": 1e-3})
        train_params.extend(list(act_head.parameters()))

    opt = torch.optim.AdamW(param_groups, weight_decay=1e-4)

    def _lr_lambda(st: int) -> float:
        if st < 50:
            return float(st + 1) / 50.0
        prog = float(st - 50) / max(1, steps - 50)
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, _lr_lambda)

    def _motor_prompt(tid: int, ee: np.ndarray, ori: np.ndarray, gr: np.ndarray) -> str:
        canon = LIBERO_GOAL_SLUGS[task_names[tid]][0]
        if is_acttok:
            return (
                f"Robot state: ee=({ee[0]:+.2f},{ee[1]:+.2f},{ee[2]:+.2f}), "
                f"ori=({ori[0]:+.2f},{ori[1]:+.2f},{ori[2]:+.2f}), "
                f"grip=({gr[0]:+.3f},{gr[1]:+.3f}). "
                f"What 7D action should the robot take to {canon}?"
            )
        return f"What 7D action should the robot take to {canon}?"

    def _chat_str(im: Image.Image, user_txt: str) -> str:
        msgs = [{"role": "user", "content": [{"type": "image", "image": im}, {"type": "text", "text": user_txt}]}]
        try:
            return proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            return proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

    def _encode_batch_prompts(ims: List[Image.Image], txts: List[str]):
        proc.tokenizer.padding_side = "left"
        pstrs = [_chat_str(im, t) for im, t in zip(ims, txts)]
        return proc(text=pstrs, images=ims, padding=True, return_tensors="pt").to("cuda")

    def _encode_batch_sft(ims: List[Image.Image], txts: List[str], targets: List[str]):
        proc.tokenizer.padding_side = "right"
        eos = proc.tokenizer.eos_token or ""
        pstrs = [_chat_str(im, t) for im, t in zip(ims, txts)]
        fstrs = [p + tg + eos for p, tg in zip(pstrs, targets)]
        p_lens = [int(proc(text=[p], images=[im], return_tensors="pt")["input_ids"].shape[1]) for p, im in zip(pstrs, ims)]
        inp_f = proc(text=fstrs, images=ims, padding=True, return_tensors="pt").to("cuda")
        labels = inp_f["input_ids"].clone()
        labels[inp_f["attention_mask"] == 0] = -100
        for bi, pl in enumerate(p_lens):
            labels[bi, :pl] = -100
        return inp_f, labels

    def _pool_last_hidden(out, attn_mask: torch.Tensor) -> torch.Tensor:
        h = out.hidden_states[-1].float()  # (B, L, D)
        m = attn_mask.unsqueeze(-1).float()  # (B, L, 1)
        return (h * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0)

    def _sem_prompt(canon: str) -> str:
        return (
            f"You are a Robot-Use Agent. User instruction: \"{canon}\". "
            "Inspect the image and output ONLY the grounded JSON state and tool call."
        )

    t0 = time.time()
    motor_losses, aux_losses = [], []
    model.train()
    if act_head is not None:
        act_head.train()
    opt.zero_grad()

    n_tr = len(tr_imgs)
    for step in range(1, steps + 1):
        idxs = rng.integers(0, n_tr, size=batch_size)
        ims = [Image.fromarray(tr_imgs[i]).resize((224, 224), Image.BICUBIC) for i in idxs]
        step_m, step_a = 0.0, 0.0

        if is_acttok:
            txts = [_motor_prompt(int(tr_tids[i]), tr_ee[i], tr_ori[i], tr_grip[i]) for i in idxs]
            inp = _encode_batch_prompts(ims, txts)
            bins = np.stack([_bin_act(tr_acts_n[i]) for i in idxs], axis=0)
            act_ids = torch.tensor(act_tok_offset + bins, device="cuda", dtype=torch.long)
            full_ids = torch.cat([inp["input_ids"], act_ids], dim=1)
            full_mask = torch.cat([inp["attention_mask"], torch.ones_like(act_ids)], dim=1)
            labels = torch.full_like(full_ids, -100)
            labels[:, -7:] = act_ids
            fwd_kw = {k: v for k, v in inp.items() if k not in ("input_ids", "attention_mask")}
            for tk in ("token_type_ids", "mm_token_type_ids"):
                if tk in fwd_kw and fwd_kw[tk] is not None:
                    fwd_kw[tk] = torch.cat([fwd_kw[tk], torch.zeros_like(act_ids)], dim=1)
            out = model(input_ids=full_ids, attention_mask=full_mask, labels=labels, use_cache=False, **fwd_kw)
            out.loss.backward()
            step_m = float(out.loss.item())

        elif is_cont:
            if has_sem:
                m_idxs = idxs[: batch_size // 2]
                v_idxs = idxs[batch_size // 2 :]
                m_ims = ims[: batch_size // 2]
                v_ims = ims[batch_size // 2 :]

                m_txts = [_motor_prompt(int(tr_tids[i]), tr_ee[i], tr_ori[i], tr_grip[i]) for i in m_idxs]
                inp_m = _encode_batch_prompts(m_ims, m_txts)
                if is_ki:
                    with torch.no_grad():
                        out_m = model(**inp_m, output_hidden_states=True, use_cache=False)
                    h_pool = _pool_last_hidden(out_m, inp_m["attention_mask"]).detach()
                else:
                    out_m = model(**inp_m, output_hidden_states=True, use_cache=False)
                    h_pool = _pool_last_hidden(out_m, inp_m["attention_mask"])
                prop_t = torch.tensor(tr_p[m_idxs], device="cuda", dtype=torch.float32)
                pred_a = act_head(h_pool, prop_t)
                tgt_a = torch.tensor(tr_acts_n[m_idxs], device="cuda", dtype=torch.float32)
                l_m = F.l1_loss(pred_a, tgt_a)
                (0.5 * l_m).backward()
                step_m = float(l_m.item())

                # Exact matched grounded-state JSON SFT on BOTH l1_cont_50sem and l2_ki_real!
                v_txts, v_js = [], []
                for i in v_idxs:
                    tid = int(tr_tids[i])
                    slug = task_names[tid]
                    v_txts.append(_sem_prompt(LIBERO_GOAL_SLUGS[slug][0]))
                    v_js.append(_make_grounded_tool_json(slug, tr_ee[i], float(tr_gw[i]), int(tr_slot[i]), task_med_ee[tid], float(task_med_gw[tid])))
                inp_v, lbl_v = _encode_batch_sft(v_ims, v_txts, v_js)
                out_v = model(**inp_v, labels=lbl_v, use_cache=False)
                (0.5 * out_v.loss).backward()
                step_a = float(out_v.loss.item())
            else:
                m_txts = [_motor_prompt(int(tr_tids[i]), tr_ee[i], tr_ori[i], tr_grip[i]) for i in idxs]
                inp_m = _encode_batch_prompts(ims, m_txts)
                out_m = model(**inp_m, output_hidden_states=True, use_cache=False)
                h_pool = _pool_last_hidden(out_m, inp_m["attention_mask"])
                prop_t = torch.tensor(tr_p[idxs], device="cuda", dtype=torch.float32)
                pred_a = act_head(h_pool, prop_t)
                tgt_a = torch.tensor(tr_acts_n[idxs], device="cuda", dtype=torch.float32)
                l_m = F.l1_loss(pred_a, tgt_a)
                l_m.backward()
                step_m = float(l_m.item())

        elif is_tool:
            t_txts, t_js = [], []
            for i in idxs:
                tid = int(tr_tids[i])
                slug = task_names[tid]
                t_txts.append(_sem_prompt(LIBERO_GOAL_SLUGS[slug][0]))
                t_js.append(_make_grounded_tool_json(slug, tr_ee[i], float(tr_gw[i]), int(tr_slot[i]), task_med_ee[tid], float(task_med_gw[tid])))
            inp_t, lbl_t = _encode_batch_sft(ims, t_txts, t_js)
            out_t = model(**inp_t, labels=lbl_t, use_cache=False)
            out_t.loss.backward()
            step_m = float(out_t.loss.item())

        torch.nn.utils.clip_grad_norm_(train_params, 1.0)
        opt.step()
        sched.step()
        opt.zero_grad()
        motor_losses.append(step_m)
        if has_sem:
            aux_losses.append(step_a)
        if step in (1, 100, 250, 500, 750, steps):
            print(f"[PR37-A2 {arm} s{seed}] step {step}/{steps} m_loss={step_m:.4f} sem={step_a:.4f} ({time.time()-t0:.1f}s)", flush=True)

    b_norm = float(sum(p.detach().float().norm().item() ** 2 for i, p in enumerate(lora_params) if i % 2 == 1) ** 0.5)

    model.eval()
    if act_head is not None:
        act_head.eval()
    val_metrics: Dict[str, Any] = {"n_val": int(len(val_eval_idxs))}
    gray_im = Image.new("RGB", (224, 224), (128, 128, 128))

    if is_cont:
        l1_errs, l1_blank_errs = [], []
        with torch.no_grad():
            for st in range(0, len(val_eval_idxs), 8):
                b_idx = val_eval_idxs[st : st + 8]
                b_ims = [Image.fromarray(va_imgs[i]).resize((224, 224), Image.BICUBIC) for i in b_idx]
                b_txts = [_motor_prompt(int(va_tids[i]), va_ee[i], va_ori[i], va_grip[i]) for i in b_idx]
                prop_t = torch.tensor(va_p[b_idx], device="cuda", dtype=torch.float32)

                inp = _encode_batch_prompts(b_ims, b_txts)
                out = model(**inp, output_hidden_states=True, use_cache=False)
                pred_a = act_head(_pool_last_hidden(out, inp["attention_mask"]), prop_t).cpu().numpy()
                for pa, i in zip(pred_a, b_idx):
                    l1_errs.append(float(np.mean(np.abs(pa - va_acts_n[i]))))

                inp_b = _encode_batch_prompts([gray_im] * len(b_idx), b_txts)
                out_b = model(**inp_b, output_hidden_states=True, use_cache=False)
                pred_b = act_head(_pool_last_hidden(out_b, inp_b["attention_mask"]), prop_t).cpu().numpy()
                for pb, i in zip(pred_b, b_idx):
                    l1_blank_errs.append(float(np.mean(np.abs(pb - va_acts_n[i]))))

        val_metrics["heldout_action_l1_mean"] = round(float(np.mean(l1_errs)), 4)
        val_metrics["heldout_action_l1_std"] = round(float(np.std(l1_errs)), 4)
        val_metrics["heldout_action_l1_blank_img"] = round(float(np.mean(l1_blank_errs)), 4)
        val_metrics["visual_reliance_gain_l1"] = round(float(np.mean(l1_blank_errs) - np.mean(l1_errs)), 4)
        val_metrics["beats_constant_median"] = bool(val_metrics["heldout_action_l1_mean"] < baselines["constant_median_l1"])
        val_metrics["beats_pertask_median"] = bool(val_metrics["heldout_action_l1_mean"] < baselines["pertask_median_l1"])
        val_metrics["beats_frame_aware_median"] = bool(val_metrics["heldout_action_l1_mean"] < baselines["frame_aware_median_l1"])
        val_metrics["heldout_action_l1_vec"] = [round(x, 5) for x in l1_errs]

    elif is_acttok:
        l1_errs = []
        with torch.no_grad():
            for st in range(0, len(val_eval_idxs), 8):
                b_idx = val_eval_idxs[st : st + 8]
                b_ims = [Image.fromarray(va_imgs[i]).resize((224, 224), Image.BICUBIC) for i in b_idx]
                b_txts = [_motor_prompt(int(va_tids[i]), va_ee[i], va_ori[i], va_grip[i]) for i in b_idx]
                inp = _encode_batch_prompts(b_ims, b_txts)
                bins = np.stack([_bin_act(va_acts_n[i]) for i in b_idx], axis=0)
                act_ids = torch.tensor(act_tok_offset + bins, device="cuda", dtype=torch.long)
                full_ids = torch.cat([inp["input_ids"], act_ids], dim=1)
                full_mask = torch.cat([inp["attention_mask"], torch.ones_like(act_ids)], dim=1)
                fwd_kw = {k: v for k, v in inp.items() if k not in ("input_ids", "attention_mask")}
                for tk in ("token_type_ids", "mm_token_type_ids"):
                    if tk in fwd_kw and fwd_kw[tk] is not None:
                        fwd_kw[tk] = torch.cat([fwd_kw[tk], torch.zeros_like(act_ids)], dim=1)
                out = model(input_ids=full_ids, attention_mask=full_mask, use_cache=False, **fwd_kw)
                act_logits = out.logits[:, -8:-1, act_tok_offset : act_tok_offset + 256]
                pred_bins = act_logits.argmax(dim=-1).cpu().numpy()
                pred_a = (pred_bins.astype(np.float32) / 255.0) * 2.0 - 1.0
                for pa, i in zip(pred_a, b_idx):
                    l1_errs.append(float(np.mean(np.abs(pa - va_acts_n[i]))))
        val_metrics["heldout_action_l1_mean"] = round(float(np.mean(l1_errs)), 4)
        val_metrics["heldout_action_l1_std"] = round(float(np.std(l1_errs)), 4)
        val_metrics["beats_constant_median"] = bool(val_metrics["heldout_action_l1_mean"] < baselines["constant_median_l1"])
        val_metrics["beats_pertask_median"] = bool(val_metrics["heldout_action_l1_mean"] < baselines["pertask_median_l1"])
        val_metrics["beats_frame_aware_median"] = bool(val_metrics["heldout_action_l1_mean"] < baselines["frame_aware_median_l1"])
        val_metrics["heldout_action_l1_vec"] = [round(x, 5) for x in l1_errs]

    if is_tool or has_sem:
        # Stratified 100 unseen val frames (10 per task!) for grounded 5-field JSON audit
        f_ok = {"tool": 0, "grip": 0, "quad": 0, "height": 0, "stage": 0, "exact_all": 0}
        with torch.no_grad():
            for i in val_eval_idxs[::3]:
                tid = int(va_tids[i])
                slug = task_names[tid]
                canon = LIBERO_GOAL_SLUGS[slug][0]
                gt_d = json.loads(_make_grounded_tool_json(slug, va_ee[i], float(va_gw[i]), int(va_slot[i]), task_med_ee[tid], float(task_med_gw[tid])))
                im = Image.fromarray(va_imgs[i]).resize((224, 224), Image.BICUBIC)
                inp = _encode_batch_prompts([im], [_sem_prompt(canon)])
                gen = model.generate(**inp, max_new_tokens=64, do_sample=False)
                out_str = proc.tokenizer.decode(gen[0, inp["input_ids"].shape[1] :], skip_special_tokens=True).strip()
                try:
                    m = re.search(r"\{.*\}", out_str, re.S)
                    pd = json.loads(m.group(0)) if m else {}
                except Exception:
                    pd = {}
                all_m = True
                for fk in ("tool", "grip", "quad", "height", "stage"):
                    ok = (pd.get(fk) == gt_d[fk])
                    f_ok[fk] += int(ok)
                    all_m = all_m and ok
                f_ok["exact_all"] += int(all_m)
        val_metrics["heldout_grounded_json_n"] = 100
        val_metrics["heldout_grounded_json_acc"] = {k: round(v / 100.0, 4) for k, v in f_ok.items()}

    items = json.loads(REL680_PATH.read_text())["items"]
    proc.tokenizer.padding_side = "left"
    rel_res = _eval_qwen35_rel680(model, proc, items, blank_image=False)

    out_obj = {
        "arm": arm,
        "seed": seed,
        "base_model": "Qwen/Qwen3.5-4B",
        "steps": steps,
        "batch_size": batch_size,
        "lr_lora": 1e-4,
        "lr_head": 1e-3 if is_cont else None,
        "elapsed_sec": round(time.time() - t0, 1),
        "training": {
            "motor_or_tool_loss_start": round(float(np.mean(motor_losses[:20])), 4),
            "motor_or_tool_loss_end": round(float(np.mean(motor_losses[-20:])), 4),
            "aux_sem_loss_start": round(float(np.mean(aux_losses[:20])), 4) if aux_losses else None,
            "aux_sem_loss_end": round(float(np.mean(aux_losses[-20:])), 4) if aux_losses else None,
            "lora_B_l2_norm_moved": round(b_norm, 4),
            "val_metrics": val_metrics,
        },
        **rel_res,
        "script_sha256": SCRIPT_SHA256,
    }
    out_p = OUT_DIR / f"causal__{arm}__s{seed}.json"
    out_p.write_text(json.dumps(out_obj, indent=2))
    print(
        f"[PR37-A2 DONE {arm} s{seed}] CV={rel_res['rel680_probe']['nested_acc']:.4f} "
        f"sel={rel_res['rel680_probe']['selectivity']:+.4f} "
        f"ZS={rel_res['rel680_zeroshot']['strict_acc']:.4f} "
        f"AUC={rel_res['rel680_zeroshot']['logodds_auroc']:.4f} "
        f"B_norm={b_norm:.3f} val={ {k:v for k,v in val_metrics.items() if k!='heldout_action_l1_vec'} }",
        flush=True,
    )


def run_summarize() -> None:
    from scipy.stats import binomtest, t as t_dist

    items = json.loads(REL680_PATH.read_text())["items"]
    rooms = np.array([int(it["room_ord"]) for it in items], dtype=int)
    baselines = json.loads(BASELINES_PATH.read_text())
    prop_base = json.loads(PROPRIO_BASE_PATH.read_text()) if PROPRIO_BASE_PATH.exists() else None
    base_d = json.loads((REPO / "results/revival/r36_a_causal_coupling/ext__base_qwen35_4b.json").read_text())

    def _mcnemar_and_room(va: List[int], vb: List[int], seed_diffs: List[float], n_perm: int = 20000) -> Dict[str, Any]:
        a = np.asarray(va, dtype=int)
        b = np.asarray(vb, dtype=int)
        n = len(a)
        b10 = int(np.sum((a == 1) & (b == 0)))
        c01 = int(np.sum((a == 0) & (b == 1)))
        p_mcn = float(binomtest(min(b10, c01), b10 + c01, 0.5).pvalue) if (b10 + c01) > 0 else 1.0
        n_seeds = n // 680
        room_rep = np.tile(rooms, n_seeds)
        r_diffs = np.array([float(np.mean(a[room_rep == r] - b[room_rep == r])) for r in range(85)])
        obs = float(np.mean(r_diffs))
        prng = np.random.default_rng(2027)
        signs = prng.choice([-1.0, 1.0], size=(n_perm, 85))
        nulls = (signs * r_diffs[None, :]).mean(axis=1)
        p_rm = float((np.sum(np.abs(nulls) >= abs(obs) - 1e-12) + 1) / (n_perm + 1))

        sd_arr = np.asarray(seed_diffs, dtype=float)
        sd_mean = float(np.mean(sd_arr))
        sd_std = float(np.std(sd_arr, ddof=1)) if len(sd_arr) > 1 else 0.0
        if len(sd_arr) > 1 and sd_std > 1e-12:
            t_stat = sd_mean / (sd_std / math.sqrt(len(sd_arr)))
            p_seed_t = float(2.0 * (1.0 - t_dist.cdf(abs(t_stat), df=len(sd_arr) - 1)))
        else:
            p_seed_t = 1.0 if abs(sd_mean) < 1e-12 else 0.0

        b_idx = prng.integers(0, 85, size=(10000, 85))
        boot_m = r_diffs[b_idx].mean(axis=1)
        tost_p = max(float(np.mean(boot_m <= -0.05)), float(np.mean(boot_m >= 0.05)))
        return {
            "k_a": int(np.sum(a)), "k_b": int(np.sum(b)), "n": n,
            "rate_a": round(float(np.mean(a)), 4), "rate_b": round(float(np.mean(b)), 4),
            "diff": round(float(np.mean(a) - np.mean(b)), 4),
            "b": b10, "c": c01, "p_mcnemar": p_mcn, "p_85room": p_rm,
            "seed_diffs": [round(float(x), 4) for x in sd_arr],
            "seed_diff_mean": round(sd_mean, 4), "seed_diff_sd": round(sd_std, 4),
            "p_seed_t": round(p_seed_t, 5), "tost_pm5pt_p": round(tost_p, 5),
            "tost_equiv_pm5pt": bool(tost_p < 0.05),
        }

    arms_data: Dict[str, List[dict]] = {}
    arms_summary: Dict[str, Any] = {}
    for arm in CAUSAL_ARMS:
        slist = [json.loads((OUT_DIR / f"causal__{arm}__s{s}.json").read_text()) for s in SEEDS if (OUT_DIR / f"causal__{arm}__s{s}.json").exists()]
        if not slist:
            continue
        arms_data[arm] = slist
        cvs = [d["rel680_probe"]["nested_acc"] for d in slist]
        sels = [d["rel680_probe"]["selectivity"] for d in slist]
        zss = [d["rel680_zeroshot"]["strict_acc"] for d in slist]
        aucs = [d["rel680_zeroshot"]["logodds_auroc"] for d in slist]
        bnorms = [d["training"]["lora_B_l2_norm_moved"] for d in slist]
        l1s = [d["training"]["val_metrics"]["heldout_action_l1_mean"] for d in slist if "heldout_action_l1_mean" in d["training"]["val_metrics"]]
        blanks = [d["training"]["val_metrics"]["heldout_action_l1_blank_img"] for d in slist if "heldout_action_l1_blank_img" in d["training"]["val_metrics"]]
        jsons = [d["training"]["val_metrics"]["heldout_grounded_json_acc"] for d in slist if "heldout_grounded_json_acc" in d["training"]["val_metrics"]]
        arms_summary[arm] = {
            "n_seeds": len(slist),
            "nested_acc_mean": round(float(np.mean(cvs)), 4), "nested_acc_sd": round(float(np.std(cvs, ddof=1)) if len(cvs) > 1 else 0.0, 4),
            "nested_acc_per_seed": cvs,
            "selectivity_mean": round(float(np.mean(sels)), 4), "selectivity_sd": round(float(np.std(sels, ddof=1)) if len(sels) > 1 else 0.0, 4),
            "zs_strict_mean": round(float(np.mean(zss)), 4), "zs_strict_sd": round(float(np.std(zss, ddof=1)) if len(zss) > 1 else 0.0, 4),
            "zs_strict_per_seed": zss,
            "zs_auroc_mean": round(float(np.mean(aucs)), 4), "zs_auroc_sd": round(float(np.std(aucs, ddof=1)) if len(aucs) > 1 else 0.0, 4),
            "lora_B_norm_mean": round(float(np.mean(bnorms)), 4),
            "action_l1_mean": round(float(np.mean(l1s)), 4) if l1s else None,
            "action_l1_sd": round(float(np.std(l1s, ddof=1)) if len(l1s) > 1 else 0.0, 4) if l1s else None,
            "action_l1_per_seed": l1s if l1s else None,
            "action_l1_blank_img_mean": round(float(np.mean(blanks)), 4) if blanks else None,
            "visual_reliance_gain_l1": round(float(np.mean(blanks) - np.mean(l1s)), 4) if blanks else None,
            "all_seeds_beat_frame_aware": bool(all(x < baselines["frame_aware_median_l1"] for x in l1s)) if l1s else None,
            "heldout_grounded_json_mean": {k: round(float(np.mean([t[k] for t in jsons])), 4) for k in jsons[0]} if jsons else None,
        }

    def _pool_cv(arm: str) -> List[int]:
        return [x for d in arms_data[arm] for x in d["rel680_probe"]["nested_ok_vec"]]

    def _pool_zs(arm: str) -> List[int]:
        return [x for d in arms_data[arm] for x in d["rel680_zeroshot"]["strict_ok_vec"]]

    base_cv_3 = base_d["rel680_probe"].get("nested_ok_vec", base_d["rel680_probe"]["ok_vec"]) * len(SEEDS)
    base_cv_r = base_d["rel680_probe"]["nested_acc"]
    contrasts: Dict[str, Any] = {}
    if all(a in arms_data and len(arms_data[a]) == 3 for a in CAUSAL_ARMS):
        contrasts["H_R37A2_1_ki_real_vs_l1_50sem_cv"] = _mcnemar_and_room(
            _pool_cv("l2_ki_real"), _pool_cv("l1_cont_50sem"),
            [a - b for a, b in zip(arms_summary["l2_ki_real"]["nested_acc_per_seed"], arms_summary["l1_cont_50sem"]["nested_acc_per_seed"])],
        )
        contrasts["H_R37A2_2_ki_real_vs_l1_50sem_zs"] = _mcnemar_and_room(
            _pool_zs("l2_ki_real"), _pool_zs("l1_cont_50sem"),
            [a - b for a, b in zip(arms_summary["l2_ki_real"]["zs_strict_per_seed"], arms_summary["l1_cont_50sem"]["zs_strict_per_seed"])],
        )
        contrasts["H_R37A2_3_l4_tool_vs_l1_cont_0vqa_cv"] = _mcnemar_and_room(
            _pool_cv("l4_tool_grounded"), _pool_cv("l1_cont_0vqa"),
            [a - b for a, b in zip(arms_summary["l4_tool_grounded"]["nested_acc_per_seed"], arms_summary["l1_cont_0vqa"]["nested_acc_per_seed"])],
        )
        contrasts["H_R37A2_4_l4_tool_vs_l1_cont_0vqa_zs"] = _mcnemar_and_room(
            _pool_zs("l4_tool_grounded"), _pool_zs("l1_cont_0vqa"),
            [a - b for a, b in zip(arms_summary["l4_tool_grounded"]["zs_strict_per_seed"], arms_summary["l1_cont_0vqa"]["zs_strict_per_seed"])],
        )
        contrasts["H_R37A2_5_l4_tool_vs_l1_acttok_zs"] = _mcnemar_and_room(
            _pool_zs("l4_tool_grounded"), _pool_zs("l1_acttok_0vqa"),
            [a - b for a, b in zip(arms_summary["l4_tool_grounded"]["zs_strict_per_seed"], arms_summary["l1_acttok_0vqa"]["zs_strict_per_seed"])],
        )
        contrasts["H_R37A2_6_l4_tool_vs_l1_acttok_cv"] = _mcnemar_and_room(
            _pool_cv("l4_tool_grounded"), _pool_cv("l1_acttok_0vqa"),
            [a - b for a, b in zip(arms_summary["l4_tool_grounded"]["nested_acc_per_seed"], arms_summary["l1_acttok_0vqa"]["nested_acc_per_seed"])],
        )
        contrasts["H_R37A2_7_l4_tool_vs_base_cv"] = _mcnemar_and_room(
            _pool_cv("l4_tool_grounded"), base_cv_3,
            [a - base_cv_r for a in arms_summary["l4_tool_grounded"]["nested_acc_per_seed"]],
        )
        contrasts["H_R37A2_8_ki_real_vs_base_cv"] = _mcnemar_and_room(
            _pool_cv("l2_ki_real"), base_cv_3,
            [a - base_cv_r for a in arms_summary["l2_ki_real"]["nested_acc_per_seed"]],
        )
        contrasts["H_R37A2_9_base_vs_l1_50sem_cv"] = _mcnemar_and_room(
            base_cv_3, _pool_cv("l1_cont_50sem"),
            [base_cv_r - b for b in arms_summary["l1_cont_50sem"]["nested_acc_per_seed"]],
        )
        v_ki = np.concatenate([d["training"]["val_metrics"]["heldout_action_l1_vec"] for d in arms_data["l2_ki_real"]])
        v_l1 = np.concatenate([d["training"]["val_metrics"]["heldout_action_l1_vec"] for d in arms_data["l1_cont_50sem"]])
        diff_m = v_ki - v_l1
        obs_m = float(np.mean(diff_m))
        prng = np.random.default_rng(2027)
        null_m = (prng.choice([-1.0, 1.0], size=(20000, len(diff_m))) * diff_m[None, :]).mean(axis=1)
        p_m = float((np.sum(np.abs(null_m) >= abs(obs_m) - 1e-12) + 1) / 20001)
        contrasts["H_R37A2_10_motor_ki_real_vs_l1_50sem_l1"] = {
            "mean_ki": round(float(np.mean(v_ki)), 4),
            "mean_l1_50sem": round(float(np.mean(v_l1)), 4),
            "diff_ki_minus_l1": round(obs_m, 4),
            "n": int(len(diff_m)),
            "p_perm": p_m,
        }

    summary = {
        "baselines": {k: v for k, v in baselines.items() if k != "val_eval_idxs"},
        "proprio_baseline": prop_base,
        "base_qwen35_4b": {
            "nested_acc": base_d["rel680_probe"]["nested_acc"],
            "selectivity": base_d["rel680_probe"]["selectivity"],
            "zs_strict_acc": base_d["rel680_zeroshot"]["strict_acc"],
            "zs_auroc": base_d["rel680_zeroshot"]["logodds_auroc"],
        },
        "arms": arms_summary,
        "contrasts": contrasts,
        "script_sha256": SCRIPT_SHA256,
    }
    (OUT_DIR / "pr37_a2_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["proprio_base", "causal", "summarize"])
    ap.add_argument("--arm", default="")
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--batch-size", type=int, default=8)
    args = ap.parse_args()
    if args.stage == "proprio_base":
        run_proprio_baseline()
    elif args.stage == "causal":
        run_causal_arm(args.arm, args.seed, steps=args.steps, batch_size=args.batch_size)
    elif args.stage == "summarize":
        run_summarize()


if __name__ == "__main__":
    main()
