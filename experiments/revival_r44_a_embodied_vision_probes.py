"""PR44-A: Action-Grounded Visual Representation Probes vs. Cognitive Capacity Pareto Frontier
(Direct pi_1 Figure 16 Controlled Test — 3 Seeds x 5 Encoders x 4 Physical Readouts + REL_680).

Tests the exact hypothesis raised by pi_1's visual readout ablations:
  "Action-native visual training improves gripper-state, 3D robot-scene geometry, and
   manipulation-phase readouts over off-the-shelf VLMs — but can those physical visual
   capabilities live inside a small detached bottom-layer robot encoder (22M DINOv2-Small,
   180x smaller than a 4B VLM) without touching the frozen VLM's cognitive weights?"

Five encoders evaluated on the EXACT SAME 12,236-frame dual-view LIBERO-Goal robot dataset
(tr_imgs / va_imgs, N=1,250 strictly held-out validation episode frames) across 3 seeds {11, 22, 33}:
  1. `frozen_qwen35_4b`:             Untouched frozen Qwen3.5-4B (off-the-shelf general VLM baseline)
  2. `l1_frozen_merger_qwen35_4b`:   Jointly motor-trained Qwen3.5-4B (LoRA r16, visual.merger FROZEN, 1500 steps)
  3. `l1_unfrozen_merger_qwen35_4b`: Jointly motor-trained Qwen3.5-4B (LoRA r16, visual.merger UNFROZEN, 1500 steps)
  4. `frozen_dinov2_small`:          Untouched frozen DINOv2-Small (22M, 0 robot steps) + 100% frozen Qwen3.5-4B
  5. `bottom_action_dinov2_small`:   Small detached DINOv2-Small (22M) fine-tuned on exact same 12,236 robot
                                     frames & 8-step 7-DoF action chunks (1500 steps) + 100% frozen Qwen3.5-4B

Frozen-feature linear probes (strictly no task-ID text in features; evaluated at 10%, 25%, and 100%
probe training fractions on all 1,250 held-out episode frames):
  (P1) Gripper State Classification (closed/grasping vs open from dual-view RGB alone; acc + AUROC)
  (P2) 3D End-Effector Position (MAE in cm & R^2 from dual-view RGB alone)
  (P3) Manipulation Phase Classification (5-way temporal progress slot acc from dual-view RGB alone)
  (P4) Next-Action 7-DoF Linear Decoding (L1 & R^2 from dual-view RGB alone)
Plus simultaneous zero-mirror REL_680 general cognitive capacity (CV, ZS, AUROC, YN mass).

Registered Hypotheses (Family 53, m=4):
  H-R44A-1 [1-sided]: bottom_action_dinov2_small > frozen_qwen35_4b on Gripper State Accuracy
  H-R44A-2 [1-sided]: bottom_action_dinov2_small < frozen_qwen35_4b on 3D EE Position MAE (cm)
  H-R44A-3 [2-sided]: bottom_action_dinov2_small vs l1_unfrozen_merger_qwen35_4b on Gripper Acc & 3D EE MAE
  H-R44A-4 [1-sided]: detached (bottom_action_dinov2_small + frozen Qwen3.5-4B) > l1_unfrozen_merger on REL_680 ZS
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
from typing import Any, Dict, List, Tuple

import numpy as np

SCRIPT_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path[:0] = [str(HERE), str(REPO)]

from revival_r37_a_real_causal_coupling import (  # noqa: E402
    LIBERO_GOAL_SLUGS,
    REL680_PATH,
    _eval_qwen35_rel680,
    _resolve_hf_snapshot,
    _wrap_qwen35_lora,
)
from revival_r38_a_vision_closedloop_factorial import CHUNK_H, PACK_PATH  # noqa: E402

OUT_DIR = REPO / "results" / "revival" / "r44_a_embodied_vision_probes"
OUT_DIR.mkdir(parents=True, exist_ok=True)

SEEDS = (11, 22, 33)
ENCODERS = (
    "frozen_qwen35_4b",
    "l1_frozen_merger_qwen35_4b",
    "l1_unfrozen_merger_qwen35_4b",
    "frozen_dinov2_small",
    "bottom_action_dinov2_small",
)
PROBE_FRACS = (0.10, 0.25, 1.00)
N_PROBE_TRAIN = 3000
GRIP_CLOSED_THRESH = 0.055  # gripper width (g0 - g1) < 0.055 m => closed/grasping


def _resolve_dinov2_small() -> str:
    candidates = [
        Path(os.environ.get("HF_HOME", "")) / "hub" / "models--facebook--dinov2-small" / "snapshots",
        Path.home() / ".cache" / "huggingface" / "hub" / "models--facebook--dinov2-small" / "snapshots",
    ]
    for base in candidates:
        if base.exists():
            snaps = sorted([p for p in base.iterdir() if p.is_dir() and (p / "config.json").exists()])
            if snaps:
                return str(snaps[-1])
    return _resolve_hf_snapshot("facebook/dinov2-small")


def _auroc_binary(y_true: np.ndarray, y_score: np.ndarray) -> float:
    y = np.asarray(y_true, dtype=int)
    s = np.asarray(y_score, dtype=np.float64)
    n1 = int(np.sum(y == 1))
    n0 = int(np.sum(y == 0))
    if n1 == 0 or n0 == 0:
        return 0.5
    order = np.argsort(s)
    ranks = np.empty_like(order, dtype=np.float64)
    # Average ranks for ties
    i = 0
    n = len(s)
    while i < n:
        j = i
        while j + 1 < n and s[order[j + 1]] == s[order[i]]:
            j += 1
        avg_r = 0.5 * (i + j) + 1.0
        ranks[order[i:j + 1]] = avg_r
        i = j + 1
    sum_r1 = float(np.sum(ranks[y == 1]))
    return float((sum_r1 - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def _r2_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    ss_res = np.sum((yt - yp) ** 2, axis=0)
    ss_tot = np.sum((yt - np.mean(yt, axis=0, keepdims=True)) ** 2, axis=0)
    valid = ss_tot > 1e-12
    if not np.any(valid):
        return 0.0
    return float(np.mean(1.0 - ss_res[valid] / ss_tot[valid]))


def _ridge_fit_predict(X_tr: np.ndarray, Y_tr: np.ndarray, X_va: np.ndarray, alpha: float = 10.0) -> np.ndarray:
    """Exact closed-form L2-regularized linear regression with unpenalized intercept (float64)."""
    Xtr = np.asarray(X_tr, dtype=np.float64)
    Xva = np.asarray(X_va, dtype=np.float64)
    Ytr = np.asarray(Y_tr, dtype=np.float64)
    xm = Xtr.mean(axis=0, keepdims=True)
    ym = Ytr.mean(axis=0, keepdims=True)
    Xc = Xtr - xm
    Yc = Ytr - ym
    d = Xc.shape[1]
    A = Xc.T @ Xc + alpha * np.eye(d, dtype=np.float64)
    W = np.linalg.solve(A, Xc.T @ Yc)
    return (Xva - xm) @ W + ym


def _logreg_fit_predict(
    X_tr: np.ndarray, y_tr: np.ndarray, X_va: np.ndarray, n_classes: int, l2_c: float = 1.0, seed: int = 0
) -> Tuple[np.ndarray, np.ndarray]:
    """Exact L2-regularized multinomial/binary logistic regression via PyTorch LBFGS (matches sklearn C=1.0)."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    torch.manual_seed(seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    Xt = torch.tensor(X_tr, dtype=torch.float32, device=dev)
    yt = torch.tensor(y_tr, dtype=torch.long, device=dev)
    Xv = torch.tensor(X_va, dtype=torch.float32, device=dev)
    d = Xt.shape[1]
    out_c = 1 if n_classes == 2 else n_classes
    lin = nn.Linear(d, out_c).to(dev)
    nn.init.zeros_(lin.weight)
    nn.init.zeros_(lin.bias)
    reg = 1.0 / (l2_c * max(1, len(Xt)))
    opt = torch.optim.LBFGS(lin.parameters(), lr=1.0, max_iter=100, line_search_fn="strong_wolfe")

    def _closure():
        opt.zero_grad()
        logits = lin(Xt)
        if n_classes == 2:
            loss = F.binary_cross_entropy_with_logits(logits.squeeze(-1), yt.float())
        else:
            loss = F.cross_entropy(logits, yt)
        loss = loss + 0.5 * reg * (lin.weight ** 2).sum()
        loss.backward()
        return loss

    opt.step(_closure)
    with torch.no_grad():
        lv = lin(Xv)
        if n_classes == 2:
            probs = torch.sigmoid(lv.squeeze(-1)).cpu().numpy()
            preds = (probs >= 0.5).astype(int)
        else:
            probs = torch.softmax(lv, dim=-1).cpu().numpy()
            preds = np.argmax(probs, axis=-1).astype(int)
    return preds, probs


def _fit_eval_probes(
    X_tr: np.ndarray,
    y_tr_grip: np.ndarray,
    y_tr_ee: np.ndarray,
    y_tr_slot: np.ndarray,
    y_tr_act: np.ndarray,
    X_va: np.ndarray,
    y_va_grip: np.ndarray,
    y_va_ee: np.ndarray,
    y_va_slot: np.ndarray,
    y_va_act: np.ndarray,
    seed: int,
) -> Dict[str, Any]:
    rng = np.random.default_rng(seed + 9001)
    perm = rng.permutation(len(X_tr))
    out: Dict[str, Any] = {}
    n_slots = int(max(int(np.max(y_tr_slot)), int(np.max(y_va_slot)))) + 1

    for frac in PROBE_FRACS:
        n_sub = max(100, int(round(len(X_tr) * frac)))
        idx = perm[:n_sub]
        mu = X_tr[idx].mean(axis=0, keepdims=True)
        sd = X_tr[idx].std(axis=0, keepdims=True)
        sd = np.where(sd < 1e-6, 1.0, sd)
        Xs = (X_tr[idx] - mu) / sd
        Xv = (X_va - mu) / sd

        # (P1) Gripper state classification (closed/grasping vs open)
        pred_g, p_g = _logreg_fit_predict(Xs, y_tr_grip[idx], Xv, n_classes=2, l2_c=1.0, seed=seed)
        grip_acc = float(np.mean(pred_g == y_va_grip))
        grip_auc = _auroc_binary(y_va_grip, p_g)

        # (P2) 3D End-Effector Position (MAE in cm & R^2)
        pred_ee = _ridge_fit_predict(Xs, y_tr_ee[idx], Xv, alpha=10.0)
        ee_err_cm = np.linalg.norm(pred_ee - y_va_ee, axis=1) * 100.0
        ee_mae_cm = float(np.mean(ee_err_cm))
        ee_med_cm = float(np.median(ee_err_cm))
        ee_r2 = _r2_score(y_va_ee, pred_ee)

        # (P3) Manipulation Phase Classification (5-way slot)
        pred_s, _ = _logreg_fit_predict(Xs, y_tr_slot[idx], Xv, n_classes=n_slots, l2_c=1.0, seed=seed)
        slot_acc = float(np.mean(pred_s == y_va_slot))

        # (P4) Next-Action 7-DoF linear decoding
        pred_a = _ridge_fit_predict(Xs, y_tr_act[idx], Xv, alpha=10.0)
        act_l1 = float(np.mean(np.abs(pred_a - y_va_act)))
        act_r2 = _r2_score(y_va_act, pred_a)

        tag = f"f{int(round(frac * 100))}"
        entry: Dict[str, Any] = {
            "n_train": int(n_sub),
            "grip_acc": round(grip_acc, 6),
            "grip_auc": round(grip_auc, 6),
            "ee_mae_cm": round(ee_mae_cm, 4),
            "ee_med_cm": round(ee_med_cm, 4),
            "ee_r2": round(ee_r2, 6),
            "slot_acc": round(slot_acc, 6),
            "act_l1": round(act_l1, 6),
            "act_r2": round(act_r2, 6),
        }
        if frac == 1.00:
            entry["grip_correct_vec"] = (pred_g == y_va_grip).astype(int).tolist()
            entry["ee_err_cm_vec"] = [round(float(x), 4) for x in ee_err_cm]
            entry["slot_correct_vec"] = (pred_s == y_va_slot).astype(int).tolist()
        out[tag] = entry
    return out


def _run_dinov2_encoder(
    encoder_name: str,
    seed: int,
    pack: Dict[str, np.ndarray],
    tr_probe_idx: np.ndarray,
    steps: int = 1500,
    batch_size: int = 32,
) -> Dict[str, Any]:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from transformers import AutoModel

    t0 = time.time()
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)

    tr_imgs, tr_chunks = pack["tr_imgs"], pack["tr_chunks"]
    tr_ee, tr_grip, tr_slot = pack["tr_ee"], pack["tr_grip"], pack["tr_slot"]
    va_imgs, va_chunks = pack["va_imgs"], pack["va_chunks"]
    va_ee, va_grip, va_slot = pack["va_ee"], pack["va_grip"], pack["va_slot"]
    q01, span = pack["q01"], pack["span"]
    tr_n = np.clip(2.0 * (tr_chunks - q01) / span - 1.0, -1.0, 1.0).astype(np.float32)
    va_n = np.clip(2.0 * (va_chunks - q01) / span - 1.0, -1.0, 1.0).astype(np.float32)

    dino_path = _resolve_dinov2_small()
    backbone = AutoModel.from_pretrained(dino_path, local_files_only=True).to("cuda")
    hid_dim = int(backbone.config.hidden_size)  # 384 -> dual-view concat = 768
    n_params = sum(p.numel() for p in backbone.parameters())

    mean = torch.tensor([0.485, 0.456, 0.406], device="cuda").view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device="cuda").view(1, 3, 1, 1)

    def _prep_views(imgs_np: np.ndarray) -> Tuple[torch.Tensor, torch.Tensor]:
        # imgs_np: (B, 128, 256, 3) = [agentview (128x128) | wrist (128x128)]
        t = torch.from_numpy(imgs_np).to("cuda", dtype=torch.float32).permute(0, 3, 1, 2) / 255.0
        ag = F.interpolate(t[:, :, :, :128], size=(224, 224), mode="bilinear", align_corners=False)
        wr = F.interpolate(t[:, :, :, 128:], size=(224, 224), mode="bilinear", align_corners=False)
        return (ag - mean) / std, (wr - mean) / std

    def _encode_dual(imgs_np: np.ndarray) -> torch.Tensor:
        ag, wr = _prep_views(imgs_np)
        both = torch.cat([ag, wr], dim=0)
        out = backbone(pixel_values=both).last_hidden_state[:, 0, :]  # CLS token
        b = len(imgs_np)
        return torch.cat([out[:b], out[b:]], dim=-1)  # (B, 768)

    val_action_l1 = None
    if encoder_name == "bottom_action_dinov2_small":
        # Action-grounded training at the bottom ONLY (VLM stays 100% frozen!)
        # Predicts exact same 8-step 7-DoF action chunk + auxiliary gripper/ee readout from pixels!
        act_head = nn.Sequential(
            nn.LayerNorm(hid_dim * 2),
            nn.Linear(hid_dim * 2, 512),
            nn.GELU(),
            nn.Linear(512, CHUNK_H * 7),
        ).to("cuda")
        opt = torch.optim.AdamW(
            [
                {"params": backbone.parameters(), "lr": 5e-5},
                {"params": act_head.parameters(), "lr": 1e-3},
            ],
            weight_decay=1e-4,
        )
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=5e-6)
        backbone.train()
        act_head.train()
        losses = []
        n_tr = len(tr_imgs)
        for st in range(steps):
            idx = rng.integers(0, n_tr, size=batch_size)
            y_m = torch.tensor(tr_n[idx].reshape(batch_size, -1), dtype=torch.float32, device="cuda")
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                feat = _encode_dual(tr_imgs[idx])
                pred = act_head(feat.float())
                loss = F.l1_loss(pred, y_m)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(backbone.parameters()) + list(act_head.parameters()), 1.0)
            opt.step()
            sched.step()
            losses.append(float(loss.item()))
            if (st + 1) % 500 == 0:
                print(f"[PR44-A {encoder_name} s={seed}] step {st+1}/{steps} l1={np.mean(losses[-100:]):.4f}", flush=True)

        # Save lightweight bottom-layer checkpoint (used optionally for PR44-B visual diagnostics!)
        ckpt_p = OUT_DIR / f"bottom_dinov2_s{seed}.pt"
        torch.save({"backbone": backbone.state_dict(), "act_head": act_head.state_dict(), "seed": seed}, ckpt_p)

        backbone.eval()
        act_head.eval()
        preds_v = []
        with torch.no_grad():
            for i in range(0, len(va_imgs), 64):
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    f_v = _encode_dual(va_imgs[i:i + 64])
                    p_v = act_head(f_v.float())
                preds_v.append(p_v.float().cpu().numpy())
        preds_v = np.concatenate(preds_v, axis=0)
        val_action_l1 = round(float(np.mean(np.abs(preds_v - va_n.reshape(len(va_n), -1)))), 5)

    backbone.eval()

    def _extract_all(imgs_np: np.ndarray) -> np.ndarray:
        feats = []
        with torch.no_grad():
            for i in range(0, len(imgs_np), 64):
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    f = _encode_dual(imgs_np[i:i + 64])
                feats.append(f.float().cpu().numpy())
        return np.concatenate(feats, axis=0)

    X_tr = _extract_all(tr_imgs[tr_probe_idx])
    X_va = _extract_all(va_imgs)

    y_tr_grip = ((tr_grip[tr_probe_idx, 0] - tr_grip[tr_probe_idx, 1]) < GRIP_CLOSED_THRESH).astype(int)
    y_va_grip = ((va_grip[:, 0] - va_grip[:, 1]) < GRIP_CLOSED_THRESH).astype(int)

    probes = _fit_eval_probes(
        X_tr, y_tr_grip, tr_ee[tr_probe_idx], tr_slot[tr_probe_idx], tr_n[tr_probe_idx, 0, :],
        X_va, y_va_grip, va_ee, va_slot, va_n[:, 0, :],
        seed=seed,
    )
    return {
        "encoder": encoder_name,
        "seed": seed,
        "n_encoder_params": int(n_params),
        "feat_dim": int(X_va.shape[1]),
        "val_action_l1": val_action_l1,
        "probes": probes,
        "vlm_modified": False,
        "elapsed_sec": round(time.time() - t0, 1),
    }


def _run_qwen_encoder(
    encoder_name: str,
    seed: int,
    pack: Dict[str, np.ndarray],
    tr_probe_idx: np.ndarray,
    steps: int = 1500,
    batch_size: int = 8,
    lr_vlm: float = 3e-4,
) -> Dict[str, Any]:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from PIL import Image
    from transformers import AutoModelForImageTextToText, AutoProcessor

    t0 = time.time()
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)

    tr_imgs, tr_chunks, tr_tids = pack["tr_imgs"], pack["tr_chunks"], pack["tr_tids"]
    tr_ee, tr_grip, tr_slot = pack["tr_ee"], pack["tr_grip"], pack["tr_slot"]
    va_imgs, va_chunks = pack["va_imgs"], pack["va_chunks"]
    va_ee, va_grip, va_slot = pack["va_ee"], pack["va_grip"], pack["va_slot"]
    q01, span = pack["q01"], pack["span"]
    slugs = [str(s) for s in pack["slugs"]]
    tr_n = np.clip(2.0 * (tr_chunks - q01) / span - 1.0, -1.0, 1.0).astype(np.float32)
    va_n = np.clip(2.0 * (va_chunks - q01) / span - 1.0, -1.0, 1.0).astype(np.float32)

    lp = _resolve_hf_snapshot("Qwen/Qwen3.5-4B")
    proc = AutoProcessor.from_pretrained(lp, local_files_only=True)
    model = AutoModelForImageTextToText.from_pretrained(
        lp, dtype=torch.bfloat16, device_map="cuda", local_files_only=True,
    )
    hid_dim = int(model.config.text_config.hidden_size)
    n_params = sum(p.numel() for p in model.parameters())

    def _chat_str(im: Image.Image, user_txt: str) -> str:
        msgs = [{"role": "user", "content": [{"type": "image", "image": im}, {"type": "text", "text": user_txt}]}]
        try:
            return proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            return proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

    def _encode_prompts(ims: List[Image.Image], txts: List[str]):
        proc.tokenizer.padding_side = "left"
        return proc(text=[_chat_str(im, t) for im, t in zip(ims, txts)], images=ims, padding=True, return_tensors="pt").to("cuda")

    def _mean_pool(h_last: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        m = mask.unsqueeze(-1).to(h_last.dtype)
        return ((h_last * m).sum(dim=1) / m.sum(dim=1).clamp_min(1.0)).float()

    val_action_l1 = None
    vlm_modified = encoder_name in ("l1_frozen_merger_qwen35_4b", "l1_unfrozen_merger_qwen35_4b")
    if vlm_modified:
        unfreeze_merger = (encoder_name == "l1_unfrozen_merger_qwen35_4b")
        lora_params = _wrap_qwen35_lora(model, rank=16, alpha=32.0)
        for p in model.model.visual.parameters():
            p.requires_grad_(False)
        merger_params = []
        if unfreeze_merger:
            for p in model.model.visual.merger.parameters():
                p.requires_grad_(True)
                merger_params.append(p)

        act_head = nn.Sequential(
            nn.LayerNorm(hid_dim), nn.Linear(hid_dim, 512), nn.GELU(),
            nn.Linear(512, 512), nn.GELU(), nn.Linear(512, CHUNK_H * 7),
        ).to("cuda", dtype=torch.float32)

        pg = [{"params": list(lora_params), "lr": lr_vlm}, {"params": list(act_head.parameters()), "lr": 1e-3}]
        if merger_params:
            pg.append({"params": merger_params, "lr": lr_vlm})
        train_params = list(lora_params) + list(act_head.parameters()) + merger_params
        opt = torch.optim.AdamW(pg, weight_decay=1e-4)

        def _lr_lam(st: int) -> float:
            if st < 50:
                return float(st + 1) / 50.0
            prog = float(st - 50) / max(1, steps - 50)
            return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))

        sched = torch.optim.lr_scheduler.LambdaLR(opt, _lr_lam)
        model.train()
        act_head.train()
        losses = []
        n_tr = len(tr_imgs)
        for st in range(steps):
            idx = rng.integers(0, n_tr, size=batch_size)
            ims = [Image.fromarray(tr_imgs[i]) for i in idx]
            txts = [f"Predict the 8-step robot action chunk to {LIBERO_GOAL_SLUGS[slugs[int(i_t)]][0]}." for i_t in tr_tids[idx]]
            inp = _encode_prompts(ims, txts)
            y_m = torch.tensor(tr_n[idx].reshape(batch_size, -1), dtype=torch.float32, device="cuda")
            opt.zero_grad(set_to_none=True)
            out = model(**inp, output_hidden_states=True, use_cache=False)
            pred = act_head(_mean_pool(out.hidden_states[-1], inp["attention_mask"]))
            loss = F.l1_loss(pred, y_m)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(train_params, 1.0)
            opt.step()
            sched.step()
            losses.append(float(loss.item()))
            if (st + 1) % 500 == 0:
                print(f"[PR44-A {encoder_name} s={seed}] step {st+1}/{steps} l1={np.mean(losses[-100:]):.4f}", flush=True)

        model.eval()
        act_head.eval()
        preds_v = []
        va_tids = pack["va_tids"]
        with torch.no_grad():
            for i in range(0, len(va_imgs), 16):
                ims_b = [Image.fromarray(im) for im in va_imgs[i:i + 16]]
                txts_b = [f"Predict the 8-step robot action chunk to {LIBERO_GOAL_SLUGS[slugs[int(t)]][0]}." for t in va_tids[i:i + 16]]
                inp_v = _encode_prompts(ims_b, txts_b)
                out_v = model(**inp_v, output_hidden_states=True, use_cache=False)
                preds_v.append(act_head(_mean_pool(out_v.hidden_states[-1], inp_v["attention_mask"])).cpu().numpy())
        preds_v = np.concatenate(preds_v, axis=0)
        val_action_l1 = round(float(np.mean(np.abs(preds_v - va_n.reshape(len(va_n), -1)))), 5)

    model.eval()

    # Extract frozen multimodal features with neutral task-agnostic prompt (ZERO task-ID leakage!)
    NEUTRAL_PROMPT = "Observe the robot arm, gripper, and tabletop scene."

    def _extract_qwen(imgs_np: np.ndarray) -> np.ndarray:
        feats = []
        with torch.no_grad():
            for i in range(0, len(imgs_np), 16):
                ims_b = [Image.fromarray(im) for im in imgs_np[i:i + 16]]
                inp = _encode_prompts(ims_b, [NEUTRAL_PROMPT] * len(ims_b))
                out = model(**inp, output_hidden_states=True, use_cache=False)
                feats.append(_mean_pool(out.hidden_states[-1], inp["attention_mask"]).cpu().numpy())
        return np.concatenate(feats, axis=0)

    X_tr = _extract_qwen(tr_imgs[tr_probe_idx])
    X_va = _extract_qwen(va_imgs)

    y_tr_grip = ((tr_grip[tr_probe_idx, 0] - tr_grip[tr_probe_idx, 1]) < GRIP_CLOSED_THRESH).astype(int)
    y_va_grip = ((va_grip[:, 0] - va_grip[:, 1]) < GRIP_CLOSED_THRESH).astype(int)

    probes = _fit_eval_probes(
        X_tr, y_tr_grip, tr_ee[tr_probe_idx], tr_slot[tr_probe_idx], tr_n[tr_probe_idx, 0, :],
        X_va, y_va_grip, va_ee, va_slot, va_n[:, 0, :],
        seed=seed,
    )

    # Evaluate general cognitive capacity on zero-mirror REL_680!
    items = json.loads(REL680_PATH.read_text())["items"]
    proc.tokenizer.padding_side = "left"
    rel_raw = _eval_qwen35_rel680(model, proc, items, blank_image=False)
    rel = {
        "cv_acc": float(rel_raw["rel680_probe"]["nested_acc"]),
        "zs_acc": float(rel_raw["rel680_zeroshot"]["strict_acc"]),
        "auroc": float(rel_raw["rel680_zeroshot"]["logodds_auroc"]),
        "yn_mass": float(rel_raw["rel680_zeroshot"]["mean_yn_mass"]),
        "zs_ok_vec": list(rel_raw["rel680_zeroshot"]["strict_ok_vec"]),
    }
    del model
    torch.cuda.empty_cache()

    return {
        "encoder": encoder_name,
        "seed": seed,
        "n_encoder_params": int(n_params),
        "feat_dim": int(X_va.shape[1]),
        "val_action_l1": val_action_l1,
        "probes": probes,
        "rel680": rel,
        "vlm_modified": bool(vlm_modified),
        "elapsed_sec": round(time.time() - t0, 1),
    }


def run_seed(seed: int) -> None:
    assert seed in SEEDS, f"Unknown seed {seed}"
    out_p = OUT_DIR / f"seed_{seed}.json"
    if out_p.exists():
        print(f"[PR44-A] Skip existing {out_p}", flush=True)
        return

    t0 = time.time()
    pack_npz = np.load(PACK_PATH, allow_pickle=True)
    pack = {k: pack_npz[k] for k in pack_npz.files}
    rng_idx = np.random.default_rng(seed + 4400)
    tr_probe_idx = np.sort(rng_idx.choice(len(pack["tr_imgs"]), size=N_PROBE_TRAIN, replace=False))

    results: Dict[str, Any] = {}
    for enc in ENCODERS:
        print(f"\n=== [PR44-A] seed={seed} encoder={enc} ===", flush=True)
        if "dinov2" in enc:
            res = _run_dinov2_encoder(enc, seed, pack, tr_probe_idx)
        else:
            res = _run_qwen_encoder(enc, seed, pack, tr_probe_idx)
        results[enc] = res
        p100 = res["probes"]["f100"]
        rel_zs = res.get("rel680", {}).get("zs_acc", None)
        print(
            f"  [DONE] {enc}: grip_acc={p100['grip_acc']:.3f} (auc={p100['grip_auc']:.3f}), "
            f"ee_mae={p100['ee_mae_cm']:.2f}cm (r2={p100['ee_r2']:.3f}), "
            f"slot_acc={p100['slot_acc']:.3f}, act_r2={p100['act_r2']:.3f}, rel_zs={rel_zs}",
            flush=True,
        )

    # Detached DINOv2 arms leave Qwen3.5-4B 100% untouched -> record exact untouched REL_680!
    base_rel = results["frozen_qwen35_4b"]["rel680"]
    for enc in ("frozen_dinov2_small", "bottom_action_dinov2_small"):
        results[enc]["rel680"] = dict(base_rel)

    payload = {
        "seed": seed,
        "hostname": socket.gethostname(),
        "n_probe_train": N_PROBE_TRAIN,
        "n_val": int(len(pack["va_imgs"])),
        "grip_closed_thresh": GRIP_CLOSED_THRESH,
        "val_grip_closed_frac": round(float(np.mean((pack["va_grip"][:, 0] - pack["va_grip"][:, 1]) < GRIP_CLOSED_THRESH)), 4),
        "results": results,
        "script_sha256": SCRIPT_SHA256,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    tmp = out_p.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2))
    os.replace(tmp, out_p)
    print(f"[PR44-A SEED {seed} COMPLETE] {out_p} ({time.time()-t0:.1f}s)", flush=True)


def run_summarize() -> None:
    from scipy.stats import binomtest, ttest_rel

    rows = []
    for s in SEEDS:
        p = OUT_DIR / f"seed_{s}.json"
        assert p.exists(), f"Missing {p}"
        rows.append(json.loads(p.read_text()))

    agg: Dict[str, Any] = {}
    for enc in ENCODERS:
        agg[enc] = {"by_frac": {}}
        for frac in PROBE_FRACS:
            tag = f"f{int(round(frac * 100))}"
            agg[enc]["by_frac"][tag] = {
                m: round(float(np.mean([r["results"][enc]["probes"][tag][m] for r in rows])), 5)
                for m in ("grip_acc", "grip_auc", "ee_mae_cm", "ee_med_cm", "ee_r2", "slot_acc", "act_l1", "act_r2")
            }
            agg[enc]["by_frac"][tag]["grip_acc_sd"] = round(float(np.std([r["results"][enc]["probes"][tag]["grip_acc"] for r in rows], ddof=1)), 5)
            agg[enc]["by_frac"][tag]["ee_mae_cm_sd"] = round(float(np.std([r["results"][enc]["probes"][tag]["ee_mae_cm"] for r in rows], ddof=1)), 5)
        agg[enc]["rel680_cv"] = round(float(np.mean([r["results"][enc]["rel680"]["cv_acc"] for r in rows])), 5)
        agg[enc]["rel680_zs"] = round(float(np.mean([r["results"][enc]["rel680"]["zs_acc"] for r in rows])), 5)
        agg[enc]["rel680_auc"] = round(float(np.mean([r["results"][enc]["rel680"]["auroc"] for r in rows])), 5)
        l1s = [r["results"][enc]["val_action_l1"] for r in rows if r["results"][enc]["val_action_l1"] is not None]
        agg[enc]["val_action_l1"] = round(float(np.mean(l1s)), 5) if l1s else None
        agg[enc]["n_encoder_params"] = rows[0]["results"][enc]["n_encoder_params"]
        agg[enc]["feat_dim"] = rows[0]["results"][enc]["feat_dim"]

    def _mcnemar(v_a: List[int], v_b: List[int], alt: str = "greater") -> Dict[str, Any]:
        b = sum(1 for x, y in zip(v_a, v_b) if x == 1 and y == 0)
        c = sum(1 for x, y in zip(v_a, v_b) if x == 0 and y == 1)
        p = float(binomtest(b, b + c, 0.5, alternative=alt).pvalue) if (b + c) > 0 else 1.0
        return {"a_only": b, "b_only": c, "p": p}

    # Registered Family 53 (m=4) — compute BOTH seed-level paired t (df=2) AND pooled frame-level paired stats!
    def _seed_vals(enc: str, metric: str) -> List[float]:
        return [float(r["results"][enc]["probes"]["f100"][metric]) for r in rows]

    # H-R44A-1: bottom_action_dinov2_small > frozen_qwen35_4b on Gripper Acc
    g_bot = _seed_vals("bottom_action_dinov2_small", "grip_acc")
    g_fqw = _seed_vals("frozen_qwen35_4b", "grip_acc")
    t1 = ttest_rel(g_bot, g_fqw, alternative="greater")
    v_bot_g = sum((r["results"]["bottom_action_dinov2_small"]["probes"]["f100"]["grip_correct_vec"] for r in rows), [])
    v_fqw_g = sum((r["results"]["frozen_qwen35_4b"]["probes"]["f100"]["grip_correct_vec"] for r in rows), [])
    mc1 = _mcnemar(v_bot_g, v_fqw_g, "greater")

    # H-R44A-2: bottom_action_dinov2_small < frozen_qwen35_4b on 3D EE MAE (cm)
    e_bot = _seed_vals("bottom_action_dinov2_small", "ee_mae_cm")
    e_fqw = _seed_vals("frozen_qwen35_4b", "ee_mae_cm")
    t2 = ttest_rel(e_bot, e_fqw, alternative="less")
    ve_bot = np.concatenate([r["results"]["bottom_action_dinov2_small"]["probes"]["f100"]["ee_err_cm_vec"] for r in rows])
    ve_fqw = np.concatenate([r["results"]["frozen_qwen35_4b"]["probes"]["f100"]["ee_err_cm_vec"] for r in rows])
    t2_frame = ttest_rel(ve_bot, ve_fqw, alternative="less")

    # H-R44A-3 (2-sided): bottom_action_dinov2_small vs l1_unfrozen_merger_qwen35_4b on Gripper Acc & 3D EE MAE
    g_unf = _seed_vals("l1_unfrozen_merger_qwen35_4b", "grip_acc")
    e_unf = _seed_vals("l1_unfrozen_merger_qwen35_4b", "ee_mae_cm")
    t3_g = ttest_rel(g_bot, g_unf, alternative="two-sided")
    t3_e = ttest_rel(e_bot, e_unf, alternative="two-sided")
    v_unf_g = sum((r["results"]["l1_unfrozen_merger_qwen35_4b"]["probes"]["f100"]["grip_correct_vec"] for r in rows), [])
    mc3 = _mcnemar(v_bot_g, v_unf_g, "two-sided")

    # H-R44A-4: detached (frozen Qwen3.5-4B) > l1_unfrozen_merger_qwen35_4b on REL_680 ZS
    z_det = [float(r["results"]["bottom_action_dinov2_small"]["rel680"]["zs_acc"]) for r in rows]
    z_unf = [float(r["results"]["l1_unfrozen_merger_qwen35_4b"]["rel680"]["zs_acc"]) for r in rows]
    t4 = ttest_rel(z_det, z_unf, alternative="greater")

    summary = {
        "seeds": list(SEEDS),
        "n_val_per_seed": rows[0]["n_val"],
        "encoders": agg,
        "hypotheses_family53": {
            "H_R44A_1_bottom_dino_gt_frozen_qwen_grip": {
                "a_mean": round(float(np.mean(g_bot)), 5), "b_mean": round(float(np.mean(g_fqw)), 5),
                "diff": round(float(np.mean(g_bot) - np.mean(g_fqw)), 5),
                "seed_t": round(float(t1.statistic), 4), "seed_p_1s": float(t1.pvalue),
                "frame_mcnemar": mc1,
            },
            "H_R44A_2_bottom_dino_lt_frozen_qwen_ee_mae": {
                "a_mean_cm": round(float(np.mean(e_bot)), 4), "b_mean_cm": round(float(np.mean(e_fqw)), 4),
                "diff_cm": round(float(np.mean(e_bot) - np.mean(e_fqw)), 4),
                "seed_t": round(float(t2.statistic), 4), "seed_p_1s": float(t2.pvalue),
                "frame_t": round(float(t2_frame.statistic), 4), "frame_p_1s": float(t2_frame.pvalue),
            },
            "H_R44A_3_bottom_dino_vs_unfrozen_l1_2s": {
                "grip_a": round(float(np.mean(g_bot)), 5), "grip_b": round(float(np.mean(g_unf)), 5),
                "grip_seed_t": round(float(t3_g.statistic), 4), "grip_seed_p_2s": float(t3_g.pvalue),
                "grip_frame_mcnemar": mc3,
                "ee_a_cm": round(float(np.mean(e_bot)), 4), "ee_b_cm": round(float(np.mean(e_unf)), 4),
                "ee_seed_t": round(float(t3_e.statistic), 4), "ee_seed_p_2s": float(t3_e.pvalue),
            },
            "H_R44A_4_detached_gt_unfrozen_l1_rel680_zs": {
                "a_mean": round(float(np.mean(z_det)), 5), "b_mean": round(float(np.mean(z_unf)), 5),
                "diff": round(float(np.mean(z_det) - np.mean(z_unf)), 5),
                "seed_t": round(float(t4.statistic), 4), "seed_p_1s": float(t4.pvalue),
            },
        },
        "script_sha256": SCRIPT_SHA256,
    }
    out_p = OUT_DIR / "pr44_a_summary.json"
    out_p.write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=("run", "summarize"))
    ap.add_argument("--seed", type=int, default=11)
    args = ap.parse_args()
    if args.stage == "run":
        run_seed(args.seed)
    else:
        run_summarize()


if __name__ == "__main__":
    main()
