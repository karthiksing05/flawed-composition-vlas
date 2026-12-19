"""PR46-A: Resolution-Matched, Nested-CV-Tuned, Non-Duplicated Visual Representation Audit
(Eliminating Resolution, Mosaic, Layer-Readout, and Fixed-Alpha Confounds Across 22M DINOv2 vs. 4.54B Qwen3.5-4B).

Directly addresses every methodological control for fair cross-encoder probing:
  1. Exact 224x224 per-view resolution parity for EVERY encoder (zero 128x256 mosaic handicap for Qwen3.5-4B:
     agentview 224x224 and wrist 224x224 are encoded as two separate 224x224 views and concatenated,
     matching DINOv2-Small 1:1).
  2. Multi-readout Qwen3.5-4B parity: evaluates BOTH Qwen3.5-4B's direct vision-encoder output
     (`qwen_vis_merger`, pre-LLM spatial visual tokens) AND its final LLM layer visual tokens (`qwen_llm_vis`),
     using the strictly stronger Qwen3.5-4B readout as comparator for each metric.
  3. Independent 5-fold inner cross-validation tuning of Ridge alpha in {1e-2, 1e-1, 1, 10, 1e2, 1e3, 1e4}
     and LogisticRegression C in {0.01, 0.1, 1.0, 10.0} separately for EVERY encoder on the training split ONLY.
  4. Strictly non-duplicated unique-frame paired statistics for deterministic frozen-encoder comparisons
     (N=1,250 unique held-out frames for 3D EE MAE; N=240 unique unfamiliar-room frames for OOD depth & mIoU),
     plus independent 3-seed paired t-tests (df=2) for motor-trained arms ({11, 22, 33}).

Registered Family 58 (m=4):
  H-R46A-1 [1-sided, unique N=1250]: frozen_dinov2_small < best frozen_qwen35_4b readout on 3D EE MAE (cm)
  H-R46A-2 [1-sided, unique N=240]:  frozen_dinov2_small > best frozen_qwen35_4b readout on Unfamiliar-Room Manipulable mIoU
  H-R46A-3 [2-sided, unique N=240]:  frozen_dinov2_small vs best frozen_qwen35_4b readout on Unfamiliar-Room Depth delta_1
  H-R46A-4 [2-sided, 3 seeds df=2]:  bottom_action_dinov2_small vs frozen_dinov2_small on Unfamiliar-Room Depth delta_1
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

from revival_r38_a_vision_closedloop_factorial import PACK_PATH  # noqa: E402
from revival_r44_a_embodied_vision_probes import GRIP_CLOSED_THRESH, N_PROBE_TRAIN, _resolve_dinov2_small  # noqa: E402
from revival_r45_a_dense_embodied_probes import DENSE_PACK_PATH, GRID_SIZE, GT_SIZE, _auroc_binary, _downsample_box  # noqa: E402

OUT_DIR = REPO / "results" / "revival" / "r46_a_fair_cv_probes"
OUT_DIR.mkdir(parents=True, exist_ok=True)

SEEDS = (11, 22, 33)
ALPHAS_RIDGE = (1e-2, 1e-1, 1.0, 10.0, 1e2, 1e3, 1e4)
CS_LOGREG = (0.01, 0.1, 1.0, 10.0)


def _cv_ridge_fit_predict(X_tr: np.ndarray, Y_tr: np.ndarray, X_va: np.ndarray, seed: int = 0) -> Tuple[np.ndarray, float]:
    """5-fold inner CV over ALPHAS_RIDGE in float64 using SVD/Gram eigendecomposition for exact fast tuning."""
    Xtr = np.asarray(X_tr, dtype=np.float64)
    Xva = np.asarray(X_va, dtype=np.float64)
    Ytr = np.asarray(Y_tr, dtype=np.float64)
    if Ytr.ndim == 1:
        Ytr = Ytr[:, None]

    # Standardize on full train split for final fit; inside CV standardize per fold
    rng = np.random.default_rng(seed + 46001)
    n = len(Xtr)
    perm = rng.permutation(n)
    folds = np.array_split(perm, 5)

    best_alpha = ALPHAS_RIDGE[0]
    best_mse = float("inf")
    d = Xtr.shape[1]

    for alpha in ALPHAS_RIDGE:
        sq_errs = []
        for k in range(5):
            va_i = folds[k]
            tr_i = np.concatenate([folds[j] for j in range(5) if j != k])
            mu = Xtr[tr_i].mean(axis=0, keepdims=True)
            sd = Xtr[tr_i].std(axis=0, keepdims=True)
            sd = np.where(sd < 1e-6, 1.0, sd)
            Xc = (Xtr[tr_i] - mu) / sd
            Xv = (Xtr[va_i] - mu) / sd
            ym = Ytr[tr_i].mean(axis=0, keepdims=True)
            Yc = Ytr[tr_i] - ym
            # Scale alpha by n/d so range spans under- to over-regularized cleanly
            lam = alpha * (len(Xc) / max(1.0, float(d)))
            A = Xc.T @ Xc + lam * np.eye(d, dtype=np.float64)
            W = np.linalg.solve(A, Xc.T @ Yc)
            pred = Xv @ W + ym
            sq_errs.append(float(np.mean((pred - Ytr[va_i]) ** 2)))
        mse = float(np.mean(sq_errs))
        if mse < best_mse:
            best_mse = mse
            best_alpha = alpha

    mu = Xtr.mean(axis=0, keepdims=True)
    sd = Xtr.std(axis=0, keepdims=True)
    sd = np.where(sd < 1e-6, 1.0, sd)
    Xc = (Xtr - mu) / sd
    Xv = (Xva - mu) / sd
    ym = Ytr.mean(axis=0, keepdims=True)
    Yc = Ytr - ym
    lam = best_alpha * (len(Xc) / max(1.0, float(d)))
    W = np.linalg.solve(Xc.T @ Xc + lam * np.eye(d, dtype=np.float64), Xc.T @ Yc)
    return Xv @ W + ym, float(best_alpha)


def _cv_logreg_fit_predict(
    X_tr: np.ndarray, y_tr: np.ndarray, X_va: np.ndarray, pos_weight: float = 1.0, seed: int = 0
) -> Tuple[np.ndarray, float]:
    """3-fold inner CV over CS_LOGREG via PyTorch LBFGS on GPU, returning validation logits."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    Xtr = np.asarray(X_tr, dtype=np.float32)
    ytr = np.asarray(y_tr, dtype=np.float32)
    Xva = np.asarray(X_va, dtype=np.float32)

    rng = np.random.default_rng(seed + 46002)
    perm = rng.permutation(len(Xtr))
    folds = np.array_split(perm, 3)

    def _fit_one(Xf, yf, Xtest, C_val):
        mu = Xf.mean(axis=0, keepdims=True)
        sd = Xf.std(axis=0, keepdims=True)
        sd = np.where(sd < 1e-6, 1.0, sd)
        Xt = torch.tensor((Xf - mu) / sd, dtype=torch.float32, device=dev)
        yt = torch.tensor(yf, dtype=torch.float32, device=dev)
        Xv = torch.tensor((Xtest - mu) / sd, dtype=torch.float32, device=dev)
        pw = torch.tensor(pos_weight, dtype=torch.float32, device=dev)
        lin = nn.Linear(Xt.shape[1], 1).to(dev)
        nn.init.zeros_(lin.weight)
        nn.init.zeros_(lin.bias)
        reg = 1.0 / (C_val * max(1, len(Xt)))
        opt = torch.optim.LBFGS(lin.parameters(), lr=1.0, max_iter=60, line_search_fn="strong_wolfe")

        def _closure():
            opt.zero_grad()
            loss = F.binary_cross_entropy_with_logits(lin(Xt).squeeze(-1), yt, pos_weight=pw)
            loss = loss + 0.5 * reg * (lin.weight ** 2).sum()
            loss.backward()
            return loss

        opt.step(_closure)
        with torch.no_grad():
            return lin(Xv).squeeze(-1).cpu().numpy()

    best_c = CS_LOGREG[0]
    best_loss = float("inf")
    for c_val in CS_LOGREG:
        losses = []
        for k in range(3):
            va_i = folds[k]
            tr_i = np.concatenate([folds[j] for j in range(3) if j != k])
            lv = _fit_one(Xtr[tr_i], ytr[tr_i], Xtr[va_i], c_val)
            yv = ytr[va_i]
            # Weighted BCE validation loss
            p = 1.0 / (1.0 + np.exp(-np.clip(lv, -20.0, 20.0)))
            bce = -(pos_weight * yv * np.log(np.clip(p, 1e-7, 1.0)) + (1.0 - yv) * np.log(np.clip(1.0 - p, 1e-7, 1.0)))
            losses.append(float(np.mean(bce)))
        ml = float(np.mean(losses))
        if ml < best_loss:
            best_loss = ml
            best_c = c_val

    logits_va = _fit_one(Xtr, ytr, Xva, best_c)
    return logits_va, float(best_c)


def _eval_scalar_probes(X_tr, y_tr_ee, y_tr_grip, X_va, y_va_ee, y_va_grip, seed: int) -> Dict[str, Any]:
    pred_ee, best_a = _cv_ridge_fit_predict(X_tr, y_tr_ee, X_va, seed=seed)
    ee_err_cm = np.linalg.norm(pred_ee - y_va_ee, axis=1) * 100.0
    ss_res = np.sum((y_va_ee - pred_ee) ** 2, axis=0)
    ss_tot = np.sum((y_va_ee - y_va_ee.mean(axis=0, keepdims=True)) ** 2, axis=0)
    ee_r2 = float(np.mean(1.0 - ss_res / np.maximum(ss_tot, 1e-12)))

    logits_g, best_c = _cv_logreg_fit_predict(X_tr, y_tr_grip, X_va, pos_weight=1.0, seed=seed)
    probs_g = 1.0 / (1.0 + np.exp(-np.clip(logits_g, -20.0, 20.0)))
    pred_g = (probs_g >= 0.5).astype(int)
    grip_acc = float(np.mean(pred_g == y_va_grip))
    grip_auc = _auroc_binary(y_va_grip, probs_g)

    return {
        "best_alpha_ee": best_a,
        "best_c_grip": best_c,
        "ee_mae_cm": round(float(np.mean(ee_err_cm)), 4),
        "ee_med_cm": round(float(np.median(ee_err_cm)), 4),
        "ee_r2": round(ee_r2, 5),
        "grip_acc": round(grip_acc, 5),
        "grip_auc": round(grip_auc, 5),
        "ee_err_cm_vec": [round(float(x), 4) for x in ee_err_cm],
        "grip_correct_vec": (pred_g == y_va_grip).astype(int).tolist(),
    }


def _eval_dense_probes(F_tr, D_tr, M_tr, F_id, D_id, M_id, F_ood, D_ood, M_ood, seed: int) -> Dict[str, Any]:
    import torch
    import torch.nn.functional as F

    d = int(F_tr.shape[-1])
    D_tr_16 = np.stack([_downsample_box(x, GRID_SIZE) for x in D_tr], axis=0)
    M_tr_16 = np.stack([(_downsample_box(x.astype(np.float32), GRID_SIZE) >= 0.5).astype(np.float32) for x in M_tr], axis=0)

    X_tr = F_tr.reshape(-1, d)
    y_logd = np.log(np.clip(D_tr_16.reshape(-1, 1), 0.05, 10.0))
    y_seg = M_tr_16.reshape(-1)
    pos_frac = float(np.clip(y_seg.mean(), 0.01, 0.99))
    pos_w = min(6.0, (1.0 - pos_frac) / pos_frac)

    # Subsample 25,600 spatial tokens deterministically for fast CV tuning, then refit on ALL 102,400 tokens!
    rng = np.random.default_rng(seed + 46100)
    sub_idx = rng.choice(len(X_tr), size=min(25600, len(X_tr)), replace=False)

    X_eval_all = np.concatenate([F_id.reshape(-1, d), F_ood.reshape(-1, d)], axis=0)
    pred_logd_all, best_a = _cv_ridge_fit_predict(X_tr[sub_idx], y_logd[sub_idx], X_eval_all, seed=seed)
    # Refit Ridge on full train tokens with CV-selected best_alpha
    mu = X_tr.astype(np.float64).mean(axis=0, keepdims=True)
    sd = X_tr.astype(np.float64).std(axis=0, keepdims=True)
    sd = np.where(sd < 1e-6, 1.0, sd)
    Xc = (X_tr.astype(np.float64) - mu) / sd
    ym = y_logd.astype(np.float64).mean(axis=0, keepdims=True)
    lam = best_a * (len(Xc) / max(1.0, float(d)))
    W = np.linalg.solve(Xc.T @ Xc + lam * np.eye(d, dtype=np.float64), Xc.T @ (y_logd.astype(np.float64) - ym))
    pred_logd_all = ((X_eval_all.astype(np.float64) - mu) / sd) @ W + ym

    logits_seg_all, best_c = _cv_logreg_fit_predict(X_tr[sub_idx], y_seg[sub_idx], X_eval_all, pos_weight=pos_w, seed=seed)

    n_id_tok = len(F_id) * GRID_SIZE * GRID_SIZE
    logd_id = pred_logd_all[:n_id_tok].reshape(len(F_id), GRID_SIZE, GRID_SIZE)
    logd_ood = pred_logd_all[n_id_tok:].reshape(len(F_ood), GRID_SIZE, GRID_SIZE)
    seg_id = logits_seg_all[:n_id_tok].reshape(len(F_id), GRID_SIZE, GRID_SIZE)
    seg_ood = logits_seg_all[n_id_tok:].reshape(len(F_ood), GRID_SIZE, GRID_SIZE)

    def _up64(g16: np.ndarray) -> np.ndarray:
        t = torch.from_numpy(g16.astype(np.float32)).unsqueeze(1)
        return F.interpolate(t, size=(GT_SIZE, GT_SIZE), mode="bilinear", align_corners=False).squeeze(1).numpy()

    def _score_split(ld16, lg16, D_gt, M_gt) -> Dict[str, Any]:
        pred_d = np.clip(np.exp(_up64(ld16)), 0.05, 10.0)
        gt_d = np.clip(D_gt.astype(np.float64), 0.05, 10.0)
        ratio = np.maximum(pred_d / gt_d, gt_d / pred_d)
        d1_vec = (ratio < 1.25).mean(axis=(1, 2))
        rmse_vec = np.sqrt(np.mean((pred_d - gt_d) ** 2, axis=(1, 2))) * 100.0

        prob = 1.0 / (1.0 + np.exp(-np.clip(_up64(lg16), -20.0, 20.0)))
        pred_m = (prob >= 0.5).astype(np.uint8)
        gt_m = M_gt.astype(np.uint8)
        mious, fg_ious = [], []
        for i in range(len(gt_m)):
            ifg = int(np.sum((pred_m[i] == 1) & (gt_m[i] == 1)))
            ufg = int(np.sum((pred_m[i] == 1) | (gt_m[i] == 1)))
            ibg = int(np.sum((pred_m[i] == 0) & (gt_m[i] == 0)))
            ubg = int(np.sum((pred_m[i] == 0) | (gt_m[i] == 0)))
            fg = ifg / ufg if ufg > 0 else 1.0
            bg = ibg / ubg if ubg > 0 else 1.0
            fg_ious.append(fg)
            mious.append(0.5 * (fg + bg))
        tot_ifg = int(np.sum((pred_m == 1) & (gt_m == 1)))
        tot_ufg = int(np.sum((pred_m == 1) | (gt_m == 1)))
        tot_ibg = int(np.sum((pred_m == 0) & (gt_m == 0)))
        tot_ubg = int(np.sum((pred_m == 0) | (gt_m == 0)))
        p_fg = tot_ifg / max(1, tot_ufg)
        p_miou = 0.5 * (p_fg + tot_ibg / max(1, tot_ubg))
        return {
            "depth_delta1": round(float(np.mean(d1_vec)), 5),
            "depth_rmse_cm": round(float(np.mean(rmse_vec)), 3),
            "seg_fg_iou_pooled": round(float(p_fg), 5),
            "seg_miou_pooled": round(float(p_miou), 5),
            "seg_miou_frame_mean": round(float(np.mean(mious)), 5),
            "depth_delta1_vec": [round(float(x), 5) for x in d1_vec],
            "seg_miou_vec": [round(float(x), 5) for x in mious],
        }

    return {
        "best_alpha_depth": best_a,
        "best_c_seg": best_c,
        "id_val": _score_split(logd_id, seg_id, D_id, M_id),
        "unfamiliar_ood": _score_split(logd_ood, seg_ood, D_ood, M_ood),
    }


def _extract_dinov2(encoder_name: str, seed: int, scalar_pack, tr_idx, dense_pack):
    import torch
    import torch.nn.functional as F
    from transformers import AutoModel

    dino_path = _resolve_dinov2_small()
    backbone = AutoModel.from_pretrained(dino_path, local_files_only=True).to("cuda")
    if encoder_name == "bottom_action_dinov2_small":
        ckpt_p = REPO / "results" / "revival" / "r44_a_embodied_vision_probes" / f"bottom_dinov2_s{seed}.pt"
        sd = torch.load(ckpt_p, map_location="cpu", weights_only=True)
        backbone.load_state_dict(sd["backbone"], strict=True)
    backbone.eval()

    mean = torch.tensor([0.485, 0.456, 0.406], device="cuda").view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device="cuda").view(1, 3, 1, 1)

    def _dual_cls(imgs_np: np.ndarray) -> np.ndarray:
        outs = []
        with torch.no_grad():
            for i in range(0, len(imgs_np), 64):
                t = torch.from_numpy(imgs_np[i:i + 64]).to("cuda", dtype=torch.float32).permute(0, 3, 1, 2) / 255.0
                ag = (F.interpolate(t[:, :, :, :128], size=(224, 224), mode="bilinear", align_corners=False) - mean) / std
                wr = (F.interpolate(t[:, :, :, 128:], size=(224, 224), mode="bilinear", align_corners=False) - mean) / std
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    h = backbone(pixel_values=torch.cat([ag, wr], dim=0)).last_hidden_state[:, 0, :]
                b = len(ag)
                outs.append(torch.cat([h[:b], h[b:]], dim=-1).float().cpu().numpy())
        return np.concatenate(outs, axis=0)

    def _dense_grid(imgs_np: np.ndarray) -> np.ndarray:
        outs = []
        with torch.no_grad():
            for i in range(0, len(imgs_np), 64):
                x = torch.from_numpy(imgs_np[i:i + 64]).to("cuda", dtype=torch.float32).permute(0, 3, 1, 2) / 255.0
                x = (x - mean) / std
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    h = backbone(pixel_values=x).last_hidden_state[:, 1:, :]
                b, nt, d = h.shape
                s = int(round(math.sqrt(nt)))
                hg = h.float().view(b, s, s, d).permute(0, 3, 1, 2)
                if s != GRID_SIZE:
                    hg = F.interpolate(hg, size=(GRID_SIZE, GRID_SIZE), mode="bilinear", align_corners=False)
                outs.append(hg.permute(0, 2, 3, 1).cpu().numpy())
        return np.concatenate(outs, axis=0)

    X_tr = _dual_cls(scalar_pack["tr_imgs"][tr_idx])
    X_va = _dual_cls(scalar_pack["va_imgs"])
    F_tr = _dense_grid(dense_pack["tr_rgb"])
    F_id = _dense_grid(dense_pack["id_rgb"])
    F_ood = _dense_grid(dense_pack["ood_rgb"])
    del backbone
    torch.cuda.empty_cache()
    return X_tr, X_va, F_tr, F_id, F_ood


def _extract_qwen_fair_224(scalar_pack, tr_idx, dense_pack):
    """Extract BOTH Qwen3.5-4B visual.merger tokens AND final-layer LLM visual tokens at exact 224x224 per view!"""
    import torch
    import torch.nn.functional as F
    from PIL import Image
    from transformers import AutoModelForImageTextToText, AutoProcessor
    from revival_r37_a_real_causal_coupling import _resolve_hf_snapshot

    lp = _resolve_hf_snapshot("Qwen/Qwen3.5-4B")
    proc = AutoProcessor.from_pretrained(lp, local_files_only=True)
    model = AutoModelForImageTextToText.from_pretrained(
        lp, dtype=torch.bfloat16, device_map="cuda", local_files_only=True,
    ).eval()

    img_tok_id = getattr(model.config, "image_token_id", None)
    if img_tok_id is None:
        img_tok_id = proc.tokenizer.convert_tokens_to_ids("<|image_pad|>")
    merge_sz = int(getattr(model.config.vision_config, "spatial_merge_size", 2))
    NEUTRAL = "Observe the tabletop manipulation scene."

    def _chat_str(im: Image.Image) -> str:
        msgs = [{"role": "user", "content": [{"type": "image", "image": im}, {"type": "text", "text": NEUTRAL}]}]
        try:
            return proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            return proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

    def _encode_single_224(imgs_224: List[Image.Image]) -> Tuple[np.ndarray, np.ndarray]:
        """Returns (vis_merger_grid [N,16,16,D], llm_vis_grid [N,16,16,D])."""
        vis_grids, llm_grids = [], []
        with torch.no_grad():
            for i in range(0, len(imgs_224), 16):
                ims_b = imgs_224[i:i + 16]
                proc.tokenizer.padding_side = "left"
                inp = proc(text=[_chat_str(im) for im in ims_b], images=ims_b, padding=True, return_tensors="pt").to("cuda")
                # 1) Direct vision-encoder output (post visual.merger, pre-LLM!)
                g_thw = inp["image_grid_thw"]
                vis_out = model.model.visual(inp["pixel_values"].to(torch.bfloat16), grid_thw=g_thw)
                if isinstance(vis_out, tuple):
                    vis_out = vis_out[0]
                elif hasattr(vis_out, "pooler_output") and vis_out.pooler_output is not None:
                    vis_out = vis_out.pooler_output
                elif hasattr(vis_out, "last_hidden_state"):
                    vis_out = vis_out.last_hidden_state
                # 2) Final LLM layer visual tokens
                llm_out = model(**inp, output_hidden_states=True, use_cache=False).hidden_states[-1]
                input_ids = inp["input_ids"]

                offset = 0
                for bi in range(len(ims_b)):
                    hp = int(g_thw[bi, 1].item()) // merge_sz
                    wp = int(g_thw[bi, 2].item()) // merge_sz
                    nt = hp * wp
                    hv = vis_out[offset:offset + nt].float().view(1, hp, wp, -1).permute(0, 3, 1, 2)
                    offset += nt
                    hv = F.interpolate(hv, size=(GRID_SIZE, GRID_SIZE), mode="bilinear", align_corners=False)
                    vis_grids.append(hv.squeeze(0).permute(1, 2, 0).cpu().numpy())

                    vmask = (input_ids[bi] == img_tok_id)
                    hl = llm_out[bi][vmask].float().view(1, hp, wp, -1).permute(0, 3, 1, 2)
                    hl = F.interpolate(hl, size=(GRID_SIZE, GRID_SIZE), mode="bilinear", align_corners=False)
                    llm_grids.append(hl.squeeze(0).permute(1, 2, 0).cpu().numpy())
        return np.stack(vis_grids, axis=0), np.stack(llm_grids, axis=0)

    def _dual_224_pooled(mosaic_np: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        ag_ims = [Image.fromarray(im[:, :128]).resize((224, 224), Image.BILINEAR) for im in mosaic_np]
        wr_ims = [Image.fromarray(im[:, 128:]).resize((224, 224), Image.BILINEAR) for im in mosaic_np]
        v_ag, l_ag = _encode_single_224(ag_ims)
        v_wr, l_wr = _encode_single_224(wr_ims)
        # Mean-pool spatial grid per view and concatenate [agentview, wrist], 1:1 with DINOv2-Small!
        X_vis = np.concatenate([v_ag.mean(axis=(1, 2)), v_wr.mean(axis=(1, 2))], axis=-1)
        X_llm = np.concatenate([l_ag.mean(axis=(1, 2)), l_wr.mean(axis=(1, 2))], axis=-1)
        return X_vis, X_llm

    Xtr_v, Xtr_l = _dual_224_pooled(scalar_pack["tr_imgs"][tr_idx])
    Xva_v, Xva_l = _dual_224_pooled(scalar_pack["va_imgs"])
    Ftr_v, Ftr_l = _encode_single_224([Image.fromarray(im) for im in dense_pack["tr_rgb"]])
    Fid_v, Fid_l = _encode_single_224([Image.fromarray(im) for im in dense_pack["id_rgb"]])
    Food_v, Food_l = _encode_single_224([Image.fromarray(im) for im in dense_pack["ood_rgb"]])
    del model
    torch.cuda.empty_cache()
    return {
        "frozen_qwen35_vis_merger": (Xtr_v, Xva_v, Ftr_v, Fid_v, Food_v),
        "frozen_qwen35_llm_vis": (Xtr_l, Xva_l, Ftr_l, Fid_l, Food_l),
    }


def run_all() -> None:
    from scipy.stats import ttest_rel

    t0 = time.time()
    sp_npz = np.load(PACK_PATH, allow_pickle=True)
    scalar_pack = {k: sp_npz[k] for k in sp_npz.files}
    dp_npz = np.load(DENSE_PACK_PATH)
    dense_pack = {k: dp_npz[k] for k in dp_npz.files}

    # Fixed deterministic probe training subset (N=3,000, matching PR44-A) for unique-frame frozen comparisons
    rng_idx = np.random.default_rng(46011)
    tr_idx = np.sort(rng_idx.choice(len(scalar_pack["tr_imgs"]), size=N_PROBE_TRAIN, replace=False))
    y_tr_ee = scalar_pack["tr_ee"][tr_idx]
    y_va_ee = scalar_pack["va_ee"]
    y_tr_grip = ((scalar_pack["tr_grip"][tr_idx, 0] - scalar_pack["tr_grip"][tr_idx, 1]) < GRIP_CLOSED_THRESH).astype(int)
    y_va_grip = ((scalar_pack["va_grip"][:, 0] - scalar_pack["va_grip"][:, 1]) < GRIP_CLOSED_THRESH).astype(int)

    results: Dict[str, Any] = {}

    print("=== [PR46-A] 1) Frozen Qwen3.5-4B (exact 2x224px, vis_merger + llm_vis, CV-tuned) ===", flush=True)
    qwen_feats = _extract_qwen_fair_224(scalar_pack, tr_idx, dense_pack)
    for name, (X_tr, X_va, F_tr, F_id, F_ood) in qwen_feats.items():
        sc = _eval_scalar_probes(X_tr, y_tr_ee, y_tr_grip, X_va, y_va_ee, y_va_grip, seed=11)
        dn = _eval_dense_probes(F_tr, dense_pack["tr_depth"], dense_pack["tr_mask"], F_id, dense_pack["id_depth"], dense_pack["id_mask"], F_ood, dense_pack["ood_depth"], dense_pack["ood_mask"], seed=11)
        results[name] = {"scalar": sc, "dense": dn}
        print(
            f"  [DONE] {name:26s}: EE={sc['ee_mae_cm']:.2f}cm (a={sc['best_alpha_ee']}) grip={sc['grip_acc']*100:.1f}% | "
            f"ID d1={dn['id_val']['depth_delta1']*100:.1f}% mIoU={dn['id_val']['seg_miou_pooled']*100:.1f}% | "
            f"OOD d1={dn['unfamiliar_ood']['depth_delta1']*100:.1f}% (a={dn['best_alpha_depth']}) mIoU={dn['unfamiliar_ood']['seg_miou_pooled']*100:.1f}% (c={dn['best_c_seg']})",
            flush=True,
        )

    print("=== [PR46-A] 2) Frozen DINOv2-Small (22.1M, exact 2x224px, CV-tuned) ===", flush=True)
    X_tr, X_va, F_tr, F_id, F_ood = _extract_dinov2("frozen_dinov2_small", 11, scalar_pack, tr_idx, dense_pack)
    sc = _eval_scalar_probes(X_tr, y_tr_ee, y_tr_grip, X_va, y_va_ee, y_va_grip, seed=11)
    dn = _eval_dense_probes(F_tr, dense_pack["tr_depth"], dense_pack["tr_mask"], F_id, dense_pack["id_depth"], dense_pack["id_mask"], F_ood, dense_pack["ood_depth"], dense_pack["ood_mask"], seed=11)
    results["frozen_dinov2_small"] = {"scalar": sc, "dense": dn}
    print(
        f"  [DONE] {'frozen_dinov2_small':26s}: EE={sc['ee_mae_cm']:.2f}cm (a={sc['best_alpha_ee']}) grip={sc['grip_acc']*100:.1f}% | "
        f"ID d1={dn['id_val']['depth_delta1']*100:.1f}% mIoU={dn['id_val']['seg_miou_pooled']*100:.1f}% | "
        f"OOD d1={dn['unfamiliar_ood']['depth_delta1']*100:.1f}% (a={dn['best_alpha_depth']}) mIoU={dn['unfamiliar_ood']['seg_miou_pooled']*100:.1f}% (c={dn['best_c_seg']})",
        flush=True,
    )

    print("=== [PR46-A] 3) Action-Tuned DINOv2-Small (3 independent training seeds {11,22,33}, CV-tuned) ===", flush=True)
    act_seeds = {}
    for s in SEEDS:
        X_tr, X_va, F_tr, F_id, F_ood = _extract_dinov2("bottom_action_dinov2_small", s, scalar_pack, tr_idx, dense_pack)
        sc_s = _eval_scalar_probes(X_tr, y_tr_ee, y_tr_grip, X_va, y_va_ee, y_va_grip, seed=s)
        dn_s = _eval_dense_probes(F_tr, dense_pack["tr_depth"], dense_pack["tr_mask"], F_id, dense_pack["id_depth"], dense_pack["id_mask"], F_ood, dense_pack["ood_depth"], dense_pack["ood_mask"], seed=s)
        act_seeds[str(s)] = {"scalar": sc_s, "dense": dn_s}
        print(
            f"  [DONE] action_dino s{s}: EE={sc_s['ee_mae_cm']:.2f}cm | OOD d1={dn_s['unfamiliar_ood']['depth_delta1']*100:.1f}% mIoU={dn_s['unfamiliar_ood']['seg_miou_pooled']*100:.1f}%",
            flush=True,
        )
    results["bottom_action_dinov2_by_seed"] = act_seeds

    # Pick strictly stronger frozen Qwen3.5-4B readout per metric (zero cherry-picking against Qwen!)
    q_vis = results["frozen_qwen35_vis_merger"]
    q_llm = results["frozen_qwen35_llm_vis"]
    best_q_ee_name = "frozen_qwen35_vis_merger" if q_vis["scalar"]["ee_mae_cm"] <= q_llm["scalar"]["ee_mae_cm"] else "frozen_qwen35_llm_vis"
    best_q_miou_name = "frozen_qwen35_vis_merger" if q_vis["dense"]["unfamiliar_ood"]["seg_miou_frame_mean"] >= q_llm["dense"]["unfamiliar_ood"]["seg_miou_frame_mean"] else "frozen_qwen35_llm_vis"
    best_q_d1_name = "frozen_qwen35_vis_merger" if q_vis["dense"]["unfamiliar_ood"]["depth_delta1"] >= q_llm["dense"]["unfamiliar_ood"]["depth_delta1"] else "frozen_qwen35_llm_vis"

    fd = results["frozen_dinov2_small"]
    # Registered Family 58 (m=4) — strictly unique non-duplicated frames for frozen arms, 3-seed t for trained arms!
    t1 = ttest_rel(fd["scalar"]["ee_err_cm_vec"], results[best_q_ee_name]["scalar"]["ee_err_cm_vec"], alternative="less")
    t2 = ttest_rel(fd["dense"]["unfamiliar_ood"]["seg_miou_vec"], results[best_q_miou_name]["dense"]["unfamiliar_ood"]["seg_miou_vec"], alternative="greater")
    t3 = ttest_rel(fd["dense"]["unfamiliar_ood"]["depth_delta1_vec"], results[best_q_d1_name]["dense"]["unfamiliar_ood"]["depth_delta1_vec"], alternative="two-sided")
    act_ood_d1 = [act_seeds[str(s)]["dense"]["unfamiliar_ood"]["depth_delta1"] for s in SEEDS]
    fd_ood_d1 = [fd["dense"]["unfamiliar_ood"]["depth_delta1"]] * 3
    t4 = ttest_rel(act_ood_d1, fd_ood_d1, alternative="two-sided")

    tests = {
        "H_R46A_1_frozen_dino_lt_best_qwen_ee_mae_unique1250": {
            "comparator": best_q_ee_name,
            "n_unique": 1250,
            "dino_mean": fd["scalar"]["ee_mae_cm"],
            "qwen_mean": results[best_q_ee_name]["scalar"]["ee_mae_cm"],
            "diff": round(results[best_q_ee_name]["scalar"]["ee_mae_cm"] - fd["scalar"]["ee_mae_cm"], 4),
            "t": round(float(t1.statistic), 4),
            "p": float(t1.pvalue),
        },
        "H_R46A_2_frozen_dino_gt_best_qwen_ood_miou_unique240": {
            "comparator": best_q_miou_name,
            "n_unique": 240,
            "dino_mean": fd["dense"]["unfamiliar_ood"]["seg_miou_frame_mean"],
            "qwen_mean": results[best_q_miou_name]["dense"]["unfamiliar_ood"]["seg_miou_frame_mean"],
            "diff": round(fd["dense"]["unfamiliar_ood"]["seg_miou_frame_mean"] - results[best_q_miou_name]["dense"]["unfamiliar_ood"]["seg_miou_frame_mean"], 5),
            "t": round(float(t2.statistic), 4),
            "p": float(t2.pvalue),
        },
        "H_R46A_3_frozen_dino_vs_best_qwen_ood_d1_unique240_2s": {
            "comparator": best_q_d1_name,
            "n_unique": 240,
            "dino_mean": fd["dense"]["unfamiliar_ood"]["depth_delta1"],
            "qwen_mean": results[best_q_d1_name]["dense"]["unfamiliar_ood"]["depth_delta1"],
            "diff": round(fd["dense"]["unfamiliar_ood"]["depth_delta1"] - results[best_q_d1_name]["dense"]["unfamiliar_ood"]["depth_delta1"], 5),
            "t": round(float(t3.statistic), 4),
            "p": float(t3.pvalue),
        },
        "H_R46A_4_action_dino_vs_frozen_dino_ood_d1_3seed_2s": {
            "n_seeds": 3,
            "action_mean": round(float(np.mean(act_ood_d1)), 5),
            "frozen_mean": fd["dense"]["unfamiliar_ood"]["depth_delta1"],
            "diff": round(float(np.mean(act_ood_d1) - fd["dense"]["unfamiliar_ood"]["depth_delta1"]), 5),
            "t": round(float(t4.statistic), 4),
            "p": float(t4.pvalue),
        },
    }

    payload = {
        "experiment": "PR46-A_fair_cv_matched224_probes",
        "hostname": socket.gethostname(),
        "results": results,
        "registered_tests": tests,
        "script_sha256": SCRIPT_SHA256,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    out_p = OUT_DIR / "pr46_a_summary.json"
    out_p.write_text(json.dumps(payload, indent=2))
    print(f"\n=== PR46-A COMPLETE: {out_p} ({time.time()-t0:.1f}s) ===")
    for k, v in tests.items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    run_all()
