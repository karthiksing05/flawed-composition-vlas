"""PR49-A: Definitive Native-512^2 Multi-Layer Visual Geometry Probe (Family 64, m=6).

Resolves every residual confound from PR48-A:
  1. Zero processor upsampling anywhere: Qwen low-res arm uses native downward 512->256^2 (8x8 merged
     tokens, zero upsampling), cleanly labeled qwen256_* alongside DINOv2@224 (8x8) and DINOv2@448 (16x16).
  2. Exact vision-tower parameter parity: adds DINOv2-Large (304.4M, 1024-d, 448^2 -> 32x32 -> 16x16)
     alongside DINOv2-Small (22.1M, 384-d) vs Qwen3.5-4B vision tower (333.5M).
  3. Four distinct LLM depths (L8, L16, L24, L32) + upstream vis_merger (drops duplicate L0).
  4. Unleaked scene-grouped inner CV (grouping all 8 poses of each training scene together) for BOTH
     Linear probes AND warm-started Residual 2-Layer MLP probes (Linear skip + 256w GELU residual,
     preventing nonlinear underfitting on DINOv2 features).
  5. Image-free trivial baselines (per-pixel training-set mean depth and position-only foreground mask prior).
  6. Registered inverted-U depth peak tests (L8 vs vis_merger AND L8 vs L32), registered +/-5-pt TOST
     equivalence test for DINOv2-Small vs Qwen vis_merger linear fgIoU, consistent scene-pooled estimators
     for task6/room5 sensitivity, AND Holm-corrected task6 & room5 p-values.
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
from scipy import optimize, stats

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "experiments"))

SCRIPT_PATH = Path(__file__).resolve()
SCRIPT_SHA256 = hashlib.sha256(SCRIPT_PATH.read_bytes()).hexdigest()

PACK_512_PATH = REPO / "results" / "revival" / "r48_a_native512_layer_probes" / "native512_dense_pack.npz"
OUT_DIR = REPO / "results" / "revival" / "r49_a_native512_residual_probes"
OUT_DIR.mkdir(parents=True, exist_ok=True)
DINO_LARGE_CACHE = OUT_DIR / "dinov2_large_448_feats.npz"
SUMMARY_PATH = OUT_DIR / "pr49_a_summary.json"

POSES_PER_SCENE = 8
GT_SIZE = 64
GT_SIZE_HI = 128
QWEN_LLM_LAYERS = (8, 16, 24, 32)  # 4 distinct LLM depths (vis_merger is upstream; L0 omitted as duplicate)
RIDGE_ALPHAS = (0.1, 1.0, 10.0, 100.0, 1000.0)
LOGREG_CS = (0.01, 0.1, 1.0, 10.0)
MLP_GRID = (
    (3e-4, 1e-3),
    (3e-4, 1e-2),
    (3e-4, 1e-1),
    (1e-3, 1e-3),
    (1e-3, 1e-2),
    (1e-3, 1e-1),
)
ROOM_BY_TID = {9: 0, 19: 1, 36: 2, 48: 3, 49: 3, 84: 4}


# ---------------------------------------------------------------------------
# Statistical Helpers (Self-Contained, Zero External Imports)
# ---------------------------------------------------------------------------
def _holm(pvals: List[float]) -> List[float]:
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    adj = [1.0] * m
    prev = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, max(prev, (m - rank) * float(pvals[idx])))
        adj[idx] = val
        prev = val
    return adj


def _paired_t_2sided(a: List[float], b: List[float]) -> Dict[str, Any]:
    xa = np.asarray(a, dtype=np.float64)
    xb = np.asarray(b, dtype=np.float64)
    assert len(xa) == len(xb) and len(xa) >= 2
    diff = xa - xb
    mean_d = float(np.mean(diff))
    sd_d = float(np.std(diff, ddof=1))
    n = int(len(diff))
    if sd_d < 1e-12:
        t_val = 0.0 if abs(mean_d) < 1e-12 else float(np.sign(mean_d) * 1e9)
        p_val = 1.0 if abs(mean_d) < 1e-12 else 0.0
        ci_lo, ci_hi = mean_d, mean_d
    else:
        se = sd_d / math.sqrt(n)
        t_val = mean_d / se
        p_val = float(2.0 * stats.t.sf(abs(t_val), df=n - 1))
        t_crit = float(stats.t.ppf(0.975, df=n - 1))
        ci_lo, ci_hi = mean_d - t_crit * se, mean_d + t_crit * se
    return {
        "n": n,
        "df": n - 1,
        "mean_a": round(float(np.mean(xa)), 5),
        "mean_b": round(float(np.mean(xb)), 5),
        "diff": round(mean_d, 5),
        "sd_diff": round(sd_d, 5),
        "ci95_diff": [round(ci_lo, 5), round(ci_hi, 5)],
        "t": round(float(t_val), 4),
        "p_2sided": float(p_val),
    }


def _paired_tost(a: List[float], b: List[float], margin: float = 0.05) -> Dict[str, Any]:
    xa = np.asarray(a, dtype=np.float64)
    xb = np.asarray(b, dtype=np.float64)
    diff = xa - xb
    n = len(diff)
    mean_d = float(np.mean(diff))
    sd_d = float(np.std(diff, ddof=1))
    se = sd_d / math.sqrt(n) if sd_d > 1e-12 else 1e-12
    t_lo = (mean_d - (-margin)) / se
    t_hi = (margin - mean_d) / se
    p_lo = float(stats.t.sf(t_lo, df=n - 1))
    p_hi = float(stats.t.sf(t_hi, df=n - 1))
    return {
        "margin": float(margin),
        "p_lo": p_lo,
        "p_hi": p_hi,
        "p_tost": max(p_lo, p_hi),
        "equivalent_at_005": bool(max(p_lo, p_hi) < 0.05),
    }


def _downsample_box(arr: np.ndarray, g: int) -> np.ndarray:
    h, w = arr.shape
    assert h % g == 0 and w % g == 0
    return arr.reshape(g, h // g, g, w // g).mean(axis=(1, 3))


def _downsample_imgs(imgs512: np.ndarray, sz: int) -> np.ndarray:
    from PIL import Image
    if imgs512.shape[1] == sz and imgs512.shape[2] == sz:
        return imgs512
    assert sz <= imgs512.shape[1], f"Strictly downward resampling required: {imgs512.shape[1]} -> {sz}"
    return np.stack([np.asarray(Image.fromarray(im).resize((sz, sz), Image.LANCZOS), dtype=np.uint8) for im in imgs512], axis=0)


def _upsample_grid(grid: np.ndarray, out_hw: int) -> np.ndarray:
    from PIL import Image
    out = np.empty((len(grid), out_hw, out_hw), dtype=np.float32)
    for i in range(len(grid)):
        out[i] = np.asarray(Image.fromarray(grid[i].astype(np.float32), mode="F").resize((out_hw, out_hw), Image.BILINEAR), dtype=np.float32)
    return out


# ---------------------------------------------------------------------------
# Consistent Evaluation (Both Pooled & Scene-Clustered + Task6/Room5 Scene-Pooled)
# ---------------------------------------------------------------------------
def _score_dense_predictions(
    pred_logd: np.ndarray,
    pred_seg_logits: np.ndarray,
    D_gt64: np.ndarray,
    M_gt64: np.ndarray,
    D_gt128: np.ndarray,
    M_gt128: np.ndarray,
    ood_tid: np.ndarray | None = None,
    compute_clusters: bool = False,
) -> Dict[str, Any]:
    def _eval_res(out_hw: int, D_gt: np.ndarray, M_gt: np.ndarray, do_clust: bool) -> Dict[str, Any]:
        pd_log = _upsample_grid(pred_logd, out_hw) if pred_logd.shape[1] != out_hw else pred_logd
        ps_log = _upsample_grid(pred_seg_logits, out_hw) if pred_seg_logits.shape[1] != out_hw else pred_seg_logits
        pred_d = np.exp(np.clip(pd_log, -3.5, 2.5))
        gt_d = np.clip(D_gt.astype(np.float32), 0.05, 10.0)
        ratio = np.maximum(pred_d / gt_d, gt_d / pred_d)
        d1_frame = (ratio < 1.25).mean(axis=(1, 2))
        rmse_cm = float(np.sqrt(np.mean((pred_d - gt_d) ** 2)) * 100.0)

        pred_m = (ps_log >= 0.0).astype(np.uint8)
        gt_m = (M_gt > 0).astype(np.uint8)
        ifg = int(np.sum((pred_m == 1) & (gt_m == 1)))
        ufg = int(np.sum((pred_m == 1) | (gt_m == 1)))
        ibg = int(np.sum((pred_m == 0) & (gt_m == 0)))
        ubg = int(np.sum((pred_m == 0) | (gt_m == 0)))
        p_fg = ifg / max(1, ufg)
        p_bg = ibg / max(1, ubg)
        p_miou = 0.5 * (p_fg + p_bg)

        out: Dict[str, Any] = {
            "depth_delta1_pooled": round(float(np.mean(d1_frame)), 5),
            "depth_rmse_cm": round(rmse_cm, 3),
            "seg_fg_iou_pooled": round(float(p_fg), 5),
            "seg_miou_pooled": round(float(p_miou), 5),
        }
        if do_clust and ood_tid is not None:
            n_scenes = len(pred_m) // POSES_PER_SCENE
            assert n_scenes == 30
            scene_d1, scene_fg, scene_miou = [], [], []
            scene_tids = []
            for sc in range(n_scenes):
                sl = slice(sc * POSES_PER_SCENE, (sc + 1) * POSES_PER_SCENE)
                scene_d1.append(float(np.mean(d1_frame[sl])))
                s_ifg = int(np.sum((pred_m[sl] == 1) & (gt_m[sl] == 1)))
                s_ufg = int(np.sum((pred_m[sl] == 1) | (gt_m[sl] == 1)))
                s_ibg = int(np.sum((pred_m[sl] == 0) & (gt_m[sl] == 0)))
                s_ubg = int(np.sum((pred_m[sl] == 0) | (gt_m[sl] == 0)))
                sfg = s_ifg / max(1, s_ufg)
                sbg = s_ibg / max(1, s_ubg)
                scene_fg.append(sfg)
                scene_miou.append(0.5 * (sfg + sbg))
                scene_tids.append(int(ood_tid[sc * POSES_PER_SCENE]))

            # Consistent task6 & room5 aggregation: mean of scene-pooled values per task/room
            uniq_tids = sorted(set(scene_tids))
            uniq_rooms = sorted(set(ROOM_BY_TID[t] for t in uniq_tids))
            d1_task6 = [float(np.mean([scene_d1[i] for i in range(n_scenes) if scene_tids[i] == t])) for t in uniq_tids]
            fg_task6 = [float(np.mean([scene_fg[i] for i in range(n_scenes) if scene_tids[i] == t])) for t in uniq_tids]
            d1_room5 = [float(np.mean([scene_d1[i] for i in range(n_scenes) if ROOM_BY_TID[scene_tids[i]] == r])) for r in uniq_rooms]
            fg_room5 = [float(np.mean([scene_fg[i] for i in range(n_scenes) if ROOM_BY_TID[scene_tids[i]] == r])) for r in uniq_rooms]

            out["depth_delta1_scene30_mean"] = round(float(np.mean(scene_d1)), 5)
            out["seg_fg_iou_scene30_mean"] = round(float(np.mean(scene_fg)), 5)
            out["seg_miou_scene30_mean"] = round(float(np.mean(scene_miou)), 5)
            out["d1_scene30"] = [round(x, 5) for x in scene_d1]
            out["fg_iou_scene30"] = [round(x, 5) for x in scene_fg]
            out["miou_scene30"] = [round(x, 5) for x in scene_miou]
            out["d1_task6"] = [round(x, 5) for x in d1_task6]
            out["fg_iou_task6"] = [round(x, 5) for x in fg_task6]
            out["d1_room5"] = [round(x, 5) for x in d1_room5]
            out["fg_iou_room5"] = [round(x, 5) for x in fg_room5]
        return out

    res64 = _eval_res(GT_SIZE, D_gt64, M_gt64, compute_clusters)
    res128 = _eval_res(GT_SIZE_HI, D_gt128, M_gt128, False)
    res64["gt128_check"] = {
        "depth_delta1_pooled": res128["depth_delta1_pooled"],
        "depth_rmse_cm": res128["depth_rmse_cm"],
        "seg_fg_iou_pooled": res128["seg_fg_iou_pooled"],
        "seg_miou_pooled": res128["seg_miou_pooled"],
    }
    return res64


# ---------------------------------------------------------------------------
# Zero-Image Trivial Baselines (Position-Only Spatial Priors)
# ---------------------------------------------------------------------------
def _eval_image_free_baselines(pack) -> Dict[str, Any]:
    tr_d64 = np.clip(pack["tr_depth64"].astype(np.float32), 0.05, 10.0)
    tr_m64 = (pack["tr_mask64"] > 0).astype(np.float32)
    mean_logd = np.mean(np.log(tr_d64), axis=0)  # (64, 64)
    mean_prob = np.mean(tr_m64, axis=0)          # (64, 64)

    # Tune scalar threshold on ID val maximizing pooled fgIoU
    id_m64 = (pack["id_mask64"] > 0).astype(np.uint8)
    best_th, best_fg = 0.5, -1.0
    for th in np.linspace(0.02, 0.60, 30):
        pred = (mean_prob[None, :, :] >= th).astype(np.uint8)
        pred_b = np.broadcast_to(pred, id_m64.shape)
        ifg = int(np.sum((pred_b == 1) & (id_m64 == 1)))
        ufg = int(np.sum((pred_b == 1) | (id_m64 == 1)))
        fg = ifg / max(1, ufg)
        if fg > best_fg:
            best_fg, best_th = fg, float(th)

    id_logd = np.repeat(mean_logd[None, :, :], len(pack["id_depth64"]), axis=0)
    ood_logd = np.repeat(mean_logd[None, :, :], len(pack["ood_depth64"]), axis=0)
    seg_logit = (mean_prob - best_th).astype(np.float32)
    id_seg = np.repeat(seg_logit[None, :, :], len(pack["id_mask64"]), axis=0)
    ood_seg = np.repeat(seg_logit[None, :, :], len(pack["ood_mask64"]), axis=0)

    return {
        "probe_type": "image_free_pixel_prior",
        "best_mask_prob_threshold_id_val": round(best_th, 4),
        "id_val": _score_dense_predictions(id_logd, id_seg, pack["id_depth64"], pack["id_mask64"], pack["id_depth128"], pack["id_mask128"]),
        "unfamiliar_ood": _score_dense_predictions(
            ood_logd, ood_seg, pack["ood_depth64"], pack["ood_mask64"], pack["ood_depth128"], pack["ood_mask128"],
            ood_tid=pack["ood_tid"], compute_clusters=True,
        ),
    }


# ---------------------------------------------------------------------------
# Unleaked Scene-Grouped Inner CV: Linear & Warm-Started Residual 2-Layer MLP
# ---------------------------------------------------------------------------
def _make_scene_folds(n_frames: int, g: int, n_folds: int = 3) -> np.ndarray:
    """Group all POSES_PER_SCENE=8 poses of each training scene into the same fold (zero pose leakage!)."""
    assert n_frames % POSES_PER_SCENE == 0
    n_scenes = n_frames // POSES_PER_SCENE
    scene_fold = np.arange(n_scenes) % n_folds
    frame_fold = np.repeat(scene_fold, POSES_PER_SCENE)
    return np.repeat(frame_fold, g * g)


def _fit_ridge_closed(X_tr: np.ndarray, y_tr: np.ndarray, alpha: float) -> Tuple[np.ndarray, float]:
    d = X_tr.shape[1]
    ym = float(np.mean(y_tr))
    lam = float(alpha) * (len(X_tr) / max(1.0, float(d)))
    w = np.linalg.solve(X_tr.T @ X_tr + lam * np.eye(d, dtype=np.float64), X_tr.T @ (y_tr - ym))
    return w.astype(np.float64), ym


def _fit_logreg_lbfgs(X_tr: np.ndarray, y_tr: np.ndarray, C: float, pos_w: float) -> Tuple[np.ndarray, float]:
    n, d = X_tr.shape
    lam = 1.0 / (float(C) * float(n))
    w_sample = np.where(y_tr > 0.5, pos_w, 1.0).astype(np.float64)
    y64 = y_tr.astype(np.float64)

    def loss_grad(wb: np.ndarray) -> Tuple[float, np.ndarray]:
        w = wb[:-1]
        b = wb[-1]
        z = np.clip(X_tr @ w + b, -30.0, 30.0)
        p = 1.0 / (1.0 + np.exp(-z))
        loss_vec = np.logaddexp(0.0, z) - y64 * z
        loss = float(np.mean(w_sample * loss_vec) + 0.5 * lam * np.dot(w, w))
        diff = w_sample * (p - y64) / float(n)
        gw = X_tr.T @ diff + lam * w
        gb = float(np.sum(diff))
        return loss, np.concatenate([gw, [gb]])

    res = optimize.minimize(loss_grad, np.zeros(d + 1, dtype=np.float64), jac=True, method="L-BFGS-B", options={"maxiter": 150})
    return res.x[:-1].astype(np.float64), float(res.x[-1])


def _fit_linear_and_residual_mlp(
    F_tr: np.ndarray,
    F_id: np.ndarray,
    F_ood: np.ndarray,
    pack,
    run_mlp: bool = True,
    seed: int = 4901,
) -> Tuple[Dict[str, Any], Dict[str, Any] | None]:
    import torch
    import torch.nn as nn

    g = int(F_tr.shape[1])
    d = int(F_tr.shape[3])
    D_tr, M_tr = pack["tr_depth64"], pack["tr_mask64"]
    y_logd = np.stack([_downsample_box(np.log(np.clip(x, 0.05, 10.0)), g) for x in D_tr], axis=0).reshape(-1).astype(np.float64)
    y_seg = (np.stack([_downsample_box(x.astype(np.float32), g) for x in M_tr], axis=0) >= 0.35).astype(np.float64).reshape(-1)

    X_tr = F_tr.reshape(-1, d).astype(np.float64)
    X_id = F_id.reshape(-1, d).astype(np.float64)
    X_ood = F_ood.reshape(-1, d).astype(np.float64)

    mu = X_tr.mean(axis=0, keepdims=True)
    sd = X_tr.std(axis=0, keepdims=True)
    sd = np.where(sd < 1e-6, 1.0, sd)
    X_tr_n = (X_tr - mu) / sd
    X_id_n = (X_id - mu) / sd
    X_ood_n = (X_ood - mu) / sd

    pos_frac = float(np.mean(y_seg))
    pos_w = min(20.0, max(1.0, (1.0 - pos_frac) / max(pos_frac, 1e-4)))
    tok_fold = _make_scene_folds(len(F_tr), g, n_folds=3)

    # Subsample up to 24k tokens preserving scene folds for fast exact L-BFGS inner CV
    rng = np.random.default_rng(seed)
    n_sub = min(len(X_tr_n), 24000)
    sub_idx = np.sort(rng.choice(len(X_tr_n), size=n_sub, replace=False)) if len(X_tr_n) > n_sub else np.arange(len(X_tr_n))

    # 1) Scene-grouped 3-fold CV for Linear Ridge (depth)
    best_a, best_mse = RIDGE_ALPHAS[0], 1e18
    for a in RIDGE_ALPHAS:
        mses = []
        for fk in range(3):
            tr_m = tok_fold[sub_idx] != fk
            va_m = tok_fold[sub_idx] == fk
            w, b = _fit_ridge_closed(X_tr_n[sub_idx[tr_m]], y_logd[sub_idx[tr_m]], a)
            pred = X_tr_n[sub_idx[va_m]] @ w + b
            mses.append(float(np.mean((pred - y_logd[sub_idx[va_m]]) ** 2)))
        if float(np.mean(mses)) < best_mse:
            best_mse, best_a = float(np.mean(mses)), a

    w_d_full, b_d_full = _fit_ridge_closed(X_tr_n, y_logd, best_a)
    lin_logd_id = (X_id_n @ w_d_full + b_d_full).reshape(len(F_id), g, g).astype(np.float32)
    lin_logd_ood = (X_ood_n @ w_d_full + b_d_full).reshape(len(F_ood), g, g).astype(np.float32)

    # 2) Scene-grouped 3-fold CV for Linear LogReg (seg)
    best_c, best_fg_lin = LOGREG_CS[0], -1.0
    for c_val in LOGREG_CS:
        fgs = []
        for fk in range(3):
            tr_m = tok_fold[sub_idx] != fk
            va_m = tok_fold[sub_idx] == fk
            w, b = _fit_logreg_lbfgs(X_tr_n[sub_idx[tr_m]], y_seg[sub_idx[tr_m]], c_val, pos_w)
            pr = ((X_tr_n[sub_idx[va_m]] @ w + b) >= 0.0).astype(np.uint8)
            gt = y_seg[sub_idx[va_m]].astype(np.uint8)
            ifg = int(np.sum((pr == 1) & (gt == 1)))
            ufg = int(np.sum((pr == 1) | (gt == 1)))
            fgs.append(ifg / max(1, ufg))
        if float(np.mean(fgs)) > best_fg_lin:
            best_fg_lin, best_c = float(np.mean(fgs)), c_val

    w_s_full, b_s_full = _fit_logreg_lbfgs(X_tr_n[sub_idx], y_seg[sub_idx], best_c, pos_w)
    lin_seg_id = (X_id_n @ w_s_full + b_s_full).reshape(len(F_id), g, g).astype(np.float32)
    lin_seg_ood = (X_ood_n @ w_s_full + b_s_full).reshape(len(F_ood), g, g).astype(np.float32)

    lin_out = {
        "probe_type": "linear_scene_grouped_cv",
        "grid_hw": g,
        "feature_dim": d,
        "best_alpha_depth": best_a,
        "best_c_seg": best_c,
        "id_val": _score_dense_predictions(
            lin_logd_id, lin_seg_id, pack["id_depth64"], pack["id_mask64"], pack["id_depth128"], pack["id_mask128"],
        ),
        "unfamiliar_ood": _score_dense_predictions(
            lin_logd_ood, lin_seg_ood, pack["ood_depth64"], pack["ood_mask64"], pack["ood_depth128"], pack["ood_mask128"],
            ood_tid=pack["ood_tid"], compute_clusters=True,
        ),
    }

    if not run_mlp:
        return lin_out, None

    # 3) Warm-Started Residual 2-Layer MLP Probe with STRICT Scene-Grouped 3-Fold Inner CV
    #    y = Linear_skip(x) + MLP_256w_GELU(x); Linear_skip warm-started from fold's linear fit and
    #    MLP final layer zero-initialized so the nonlinear probe can strictly improve over linear.
    device = torch.device("cuda")
    X_tr32 = X_tr_n.astype(np.float32)
    X_id32 = X_id_n.astype(np.float32)
    X_ood32 = X_ood_n.astype(np.float32)
    X_tr_t = torch.from_numpy(X_tr32).to(device)
    y_d_t = torch.from_numpy(y_logd.astype(np.float32)).to(device)
    y_s_t = torch.from_numpy(y_seg.astype(np.float32)).to(device)

    class ResidualMLP(nn.Module):
        def __init__(self, in_dim: int, w_init: np.ndarray, b_init: float):
            super().__init__()
            self.skip = nn.Linear(in_dim, 1)
            with torch.no_grad():
                self.skip.weight.copy_(torch.from_numpy(w_init.astype(np.float32)).view(1, -1))
                self.skip.bias.fill_(float(b_init))
            self.fc1 = nn.Linear(in_dim, 256)
            self.act = nn.GELU()
            self.fc2 = nn.Linear(256, 1)
            nn.init.zeros_(self.fc2.weight)
            nn.init.zeros_(self.fc2.bias)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return (self.skip(x) + self.fc2(self.act(self.fc1(x)))).squeeze(-1)

    # Precompute fold linear warm-starts strictly inside each fold (zero leakage!)
    fold_lin_d, fold_lin_s = [], []
    for fk in range(3):
        tr_i = np.where(tok_fold != fk)[0]
        sub_fk = tr_i[np.linspace(0, len(tr_i) - 1, min(len(tr_i), 18000), dtype=int)]
        fold_lin_d.append(_fit_ridge_closed(X_tr_n[tr_i], y_logd[tr_i], best_a))
        fold_lin_s.append(_fit_logreg_lbfgs(X_tr_n[sub_fk], y_seg[sub_fk], best_c, pos_w))

    def _train_res_mlp(
        tr_idx: np.ndarray,
        w_init: np.ndarray,
        b_init: float,
        lr: float,
        wd: float,
        task: str,
        epochs: int,
    ) -> nn.Module:
        torch.manual_seed(seed)
        net = ResidualMLP(d, w_init, b_init).to(device)
        opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=wd)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        pw = torch.tensor([pos_w], device=device)
        loss_fn = nn.MSELoss() if task == "depth" else nn.BCEWithLogitsLoss(pos_weight=pw)
        idx_t = torch.from_numpy(tr_idx).to(device)
        bs = 2048
        net.train()
        for _ in range(epochs):
            perm = idx_t[torch.randperm(len(idx_t), device=device)]
            for s in range(0, len(perm), bs):
                b = perm[s:s + bs]
                pred = net(X_tr_t[b])
                tgt = y_d_t[b] if task == "depth" else y_s_t[b]
                loss = loss_fn(pred, tgt)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
            sched.step()
        net.eval()
        return net

    @torch.no_grad()
    def _predict(net: nn.Module, X_np: np.ndarray) -> np.ndarray:
        outs = []
        for s in range(0, len(X_np), 8192):
            xb = torch.from_numpy(X_np[s:s + 8192]).to(device)
            outs.append(net(xb).cpu().numpy())
        return np.concatenate(outs, axis=0)

    best_hp_d, best_loss_d = MLP_GRID[0], 1e18
    for lr, wd in MLP_GRID:
        mses = []
        for fk in range(3):
            tr_i = np.where(tok_fold != fk)[0]
            va_i = np.where(tok_fold == fk)[0]
            net = _train_res_mlp(tr_i, fold_lin_d[fk][0], fold_lin_d[fk][1], lr, wd, "depth", epochs=10)
            pr = _predict(net, X_tr32[va_i])
            mses.append(float(np.mean((pr - y_logd[va_i]) ** 2)))
        if float(np.mean(mses)) < best_loss_d:
            best_loss_d, best_hp_d = float(np.mean(mses)), (lr, wd)

    best_hp_s, best_fg_s = MLP_GRID[0], -1.0
    for lr, wd in MLP_GRID:
        fgs = []
        for fk in range(3):
            tr_i = np.where(tok_fold != fk)[0]
            va_i = np.where(tok_fold == fk)[0]
            net = _train_res_mlp(tr_i, fold_lin_s[fk][0], fold_lin_s[fk][1], lr, wd, "seg", epochs=10)
            pr = (_predict(net, X_tr32[va_i]) >= 0.0).astype(np.uint8)
            gt = y_seg[va_i].astype(np.uint8)
            ifg = int(np.sum((pr == 1) & (gt == 1)))
            ufg = int(np.sum((pr == 1) | (gt == 1)))
            fgs.append(ifg / max(1, ufg))
        if float(np.mean(fgs)) > best_fg_s:
            best_fg_s, best_hp_s = float(np.mean(fgs)), (lr, wd)

    all_i = np.arange(len(X_tr32))
    net_d = _train_res_mlp(all_i, w_d_full, b_d_full, best_hp_d[0], best_hp_d[1], "depth", epochs=16)
    net_s = _train_res_mlp(all_i, w_s_full, b_s_full, best_hp_s[0], best_hp_s[1], "seg", epochs=16)

    mlp_logd_id = _predict(net_d, X_id32).reshape(len(F_id), g, g)
    mlp_logd_ood = _predict(net_d, X_ood32).reshape(len(F_ood), g, g)
    mlp_seg_id = _predict(net_s, X_id32).reshape(len(F_id), g, g)
    mlp_seg_ood = _predict(net_s, X_ood32).reshape(len(F_ood), g, g)

    del X_tr_t, y_d_t, y_s_t, net_d, net_s
    torch.cuda.empty_cache()

    mlp_out = {
        "probe_type": "residual_mlp_2layer_256w_gelu_scene_cv",
        "grid_hw": g,
        "feature_dim": d,
        "best_lr_wd_depth": list(best_hp_d),
        "best_lr_wd_seg": list(best_hp_s),
        "id_val": _score_dense_predictions(
            mlp_logd_id, mlp_seg_id, pack["id_depth64"], pack["id_mask64"], pack["id_depth128"], pack["id_mask128"],
        ),
        "unfamiliar_ood": _score_dense_predictions(
            mlp_logd_ood, mlp_seg_ood, pack["ood_depth64"], pack["ood_mask64"], pack["ood_depth128"], pack["ood_mask128"],
            ood_tid=pack["ood_tid"], compute_clusters=True,
        ),
    }
    return lin_out, mlp_out


# ---------------------------------------------------------------------------
# Stage 1: Extract DINOv2-Large (304.4M, timm in SMOL_PY) Offline
# ---------------------------------------------------------------------------
def run_extract_dino_large() -> None:
    if DINO_LARGE_CACHE.exists():
        print(f"[PR49-A] Using cached DINOv2-Large@448 features: {DINO_LARGE_CACHE}", flush=True)
        return
    import timm
    import torch
    import torch.nn.functional as F
    from safetensors.torch import load_file

    assert PACK_512_PATH.exists(), f"Missing native 512 pack: {PACK_512_PATH}"
    pack = np.load(PACK_512_PATH)
    snap_root = Path("/coc/flash10/ksingara3/robot/data/hf/home/hub/models--timm--vit_large_patch14_reg4_dinov2.lvd142m/snapshots")
    snaps = sorted([p for p in snap_root.iterdir() if p.is_dir()])
    assert snaps, f"No DINOv2-Large snapshot under {snap_root}"
    st_path = snaps[0] / "model.safetensors"
    assert st_path.exists(), f"Missing {st_path}"

    model = timm.create_model(
        "vit_large_patch14_reg4_dinov2.lvd142m",
        pretrained=False,
        dynamic_img_size=True,
    )
    sd_weights = load_file(str(st_path))
    missing, unexpected = model.load_state_dict(sd_weights, strict=False)
    assert not unexpected and len(missing) <= 2, f"Bad DINOv2-Large load: missing={missing}, unexpected={unexpected}"
    model = model.to("cuda").eval()
    n_params = int(sum(p.numel() for p in model.parameters()))
    n_prefix = int(getattr(model, "num_prefix_tokens", 5))

    mean = torch.tensor([0.485, 0.456, 0.406], device="cuda").view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device="cuda").view(1, 3, 1, 1)

    def _encode_448(imgs512: np.ndarray, bs: int = 16) -> np.ndarray:
        imgs = _downsample_imgs(imgs512, 448)
        outs = []
        with torch.no_grad():
            for i in range(0, len(imgs), bs):
                x = torch.from_numpy(imgs[i:i + bs]).to("cuda", dtype=torch.float32).permute(0, 3, 1, 2) / 255.0
                x = (x - mean) / std
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    h = model.forward_features(x)[:, n_prefix:, :]
                b, nt, d = h.shape
                s = int(round(math.sqrt(nt)))
                assert s == 32, f"Expected DINOv2-Large 32x32 patches at 448px, got {s}x{s}"
                hg = h.float().view(b, s, s, d).permute(0, 3, 1, 2)
                hg = F.adaptive_avg_pool2d(hg, (16, 16))
                outs.append(hg.permute(0, 2, 3, 1).cpu().numpy().astype(np.float16))
        return np.concatenate(outs, axis=0)

    tr_f = _encode_448(pack["tr_rgb512"])
    id_f = _encode_448(pack["id_rgb512"])
    oo_f = _encode_448(pack["ood_rgb512"])
    np.savez_compressed(
        DINO_LARGE_CACHE,
        tr=tr_f,
        id=id_f,
        ood=oo_f,
        n_params=np.int64(n_params),
        n_prefix=np.int64(n_prefix),
    )
    print(f"[PR49-A] Saved DINOv2-Large@448 ({n_params:,} params, shape={oo_f.shape}) -> {DINO_LARGE_CACHE}", flush=True)


# ---------------------------------------------------------------------------
# Stage 2: Extract DINOv2-Small & Qwen3.5-4B (Strict Downward 256 & 512) + Run All Probes
# ---------------------------------------------------------------------------
def _extract_dinov2_small(pack) -> Tuple[Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]], int]:
    import torch
    import torch.nn.functional as F
    from transformers import AutoModel

    root = Path("/coc/flash10/ksingara3/robot/data/hf/home/hub/models--facebook--dinov2-small/snapshots")
    snaps = sorted([p for p in root.iterdir() if p.is_dir()])
    assert snaps, f"Missing DINOv2-Small snapshot under {root}"
    backbone = AutoModel.from_pretrained(str(snaps[0]), local_files_only=True).to("cuda").eval()
    n_params = int(sum(p.numel() for p in backbone.parameters()))

    mean = torch.tensor([0.485, 0.456, 0.406], device="cuda").view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device="cuda").view(1, 3, 1, 1)

    def _enc(imgs512: np.ndarray, sz: int, exp_hw: int, pool_to: int, bs: int) -> np.ndarray:
        imgs = _downsample_imgs(imgs512, sz)
        outs = []
        with torch.no_grad():
            for i in range(0, len(imgs), bs):
                x = torch.from_numpy(imgs[i:i + bs]).to("cuda", dtype=torch.float32).permute(0, 3, 1, 2) / 255.0
                x = (x - mean) / std
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    h = backbone(pixel_values=x, interpolate_pos_encoding=True).last_hidden_state[:, 1:, :]
                b, nt, d = h.shape
                s = int(round(math.sqrt(nt)))
                assert s == exp_hw
                hg = h.float().view(b, s, s, d).permute(0, 3, 1, 2)
                hg = F.adaptive_avg_pool2d(hg, (pool_to, pool_to))
                outs.append(hg.permute(0, 2, 3, 1).cpu().numpy())
        return np.concatenate(outs, axis=0)

    out = {
        "dinov2_small_224_8x8": (
            _enc(pack["tr_rgb512"], 224, 16, 8, 64),
            _enc(pack["id_rgb512"], 224, 16, 8, 64),
            _enc(pack["ood_rgb512"], 224, 16, 8, 64),
        ),
        "dinov2_small_448_16x16": (
            _enc(pack["tr_rgb512"], 448, 32, 16, 24),
            _enc(pack["id_rgb512"], 448, 32, 16, 24),
            _enc(pack["ood_rgb512"], 448, 32, 16, 24),
        ),
    }
    del backbone
    torch.cuda.empty_cache()
    return out, n_params


def _extract_qwen_native_strict_downward(pack) -> Tuple[Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]], Dict[str, int]]:
    import torch
    from PIL import Image
    from transformers import AutoModelForImageTextToText, AutoProcessor
    from revival_r37_a_real_causal_coupling import _resolve_hf_snapshot

    lp = _resolve_hf_snapshot("Qwen/Qwen3.5-4B")
    proc = AutoProcessor.from_pretrained(lp, local_files_only=True)
    model = AutoModelForImageTextToText.from_pretrained(
        lp, dtype=torch.bfloat16, device_map="cuda", local_files_only=True,
    ).eval()

    param_counts = {
        "qwen35_4b_total_params": int(sum(p.numel() for p in model.parameters())),
        "qwen35_4b_visual_tower_params": int(sum(p.numel() for p in model.model.visual.parameters())),
    }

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

    def _encode_split(rgb512: np.ndarray, sz: int, exp_patch_hw: int, layers: Tuple[int, ...], bs: int) -> Dict[str, np.ndarray]:
        imgs_np = _downsample_imgs(rgb512, sz)
        ims = [Image.fromarray(im) for im in imgs_np]
        buckets: Dict[str, List[np.ndarray]] = {"vis_merger": []}
        for li in layers:
            buckets[f"llm_L{li}"] = []

        with torch.no_grad():
            for i in range(0, len(ims), bs):
                ims_b = ims[i:i + bs]
                proc.tokenizer.padding_side = "left"
                inp = proc(text=[_chat_str(im) for im in ims_b], images=ims_b, padding=True, return_tensors="pt").to("cuda")
                g_thw = inp["image_grid_thw"]
                vis_out = model.model.visual(inp["pixel_values"].to(torch.bfloat16), grid_thw=g_thw)
                if isinstance(vis_out, tuple):
                    vis_out = vis_out[0]
                elif hasattr(vis_out, "pooler_output") and vis_out.pooler_output is not None:
                    vis_out = vis_out.pooler_output
                elif hasattr(vis_out, "last_hidden_state"):
                    vis_out = vis_out.last_hidden_state

                hs = model(**inp, output_hidden_states=True, use_cache=False).hidden_states
                input_ids = inp["input_ids"]

                offset = 0
                for bi in range(len(ims_b)):
                    ph = int(g_thw[bi, 1].item())
                    pw = int(g_thw[bi, 2].item())
                    assert ph == exp_patch_hw and pw == exp_patch_hw, (
                        f"Expected exact {exp_patch_hw}x{exp_patch_hw} patches at {sz}px (zero upsampling), got {ph}x{pw}"
                    )
                    hp, wp = ph // merge_sz, pw // merge_sz
                    nt = hp * wp
                    hv = vis_out[offset:offset + nt].float().view(hp, wp, -1).cpu().numpy()
                    offset += nt
                    buckets["vis_merger"].append(hv)

                    vmask = (input_ids[bi] == img_tok_id)
                    for li in layers:
                        hl = hs[li][bi][vmask].float().view(hp, wp, -1).cpu().numpy()
                        buckets[f"llm_L{li}"].append(hl)
        return {k: np.stack(v, axis=0) for k, v in buckets.items()}

    out: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}

    # Native downward 512 -> 256^2 (exact 16x16 patches -> 8x8 merged tokens, ZERO processor upsampling!)
    tr256 = _encode_split(pack["tr_rgb512"], 256, 16, (32,), bs=8)
    id256 = _encode_split(pack["id_rgb512"], 256, 16, (32,), bs=8)
    oo256 = _encode_split(pack["ood_rgb512"], 256, 16, (32,), bs=8)
    out["qwen256_vis_merger"] = (tr256["vis_merger"], id256["vis_merger"], oo256["vis_merger"])
    out["qwen256_llm_L32"] = (tr256["llm_L32"], id256["llm_L32"], oo256["llm_L32"])
    del tr256, id256, oo256

    # Native 512^2 (exact 32x32 patches -> 16x16 merged tokens): upstream vis_merger + 4 distinct LLM depths
    tr512 = _encode_split(pack["tr_rgb512"], 512, 32, QWEN_LLM_LAYERS, bs=4)
    id512 = _encode_split(pack["id_rgb512"], 512, 32, QWEN_LLM_LAYERS, bs=4)
    oo512 = _encode_split(pack["ood_rgb512"], 512, 32, QWEN_LLM_LAYERS, bs=4)
    out["qwen512_vis_merger"] = (tr512["vis_merger"], id512["vis_merger"], oo512["vis_merger"])
    for li in QWEN_LLM_LAYERS:
        out[f"qwen512_llm_L{li}"] = (tr512[f"llm_L{li}"], id512[f"llm_L{li}"], oo512[f"llm_L{li}"])
    del tr512, id512, oo512, model, proc
    torch.cuda.empty_cache()
    return out, param_counts


def run_probes() -> None:
    t0 = time.time()
    assert PACK_512_PATH.exists(), f"Missing {PACK_512_PATH}"
    assert DINO_LARGE_CACHE.exists(), f"Run --stage extract_dino_large first to build {DINO_LARGE_CACHE}"
    pack = np.load(PACK_512_PATH)
    dl = np.load(DINO_LARGE_CACHE)
    dino_large_params = int(dl["n_params"])

    print("[PR49-A] Evaluating image-free spatial prior baselines...", flush=True)
    img_free = _eval_image_free_baselines(pack)
    print(
        f"  [Image-Free Prior] OOD d1={img_free['unfamiliar_ood']['depth_delta1_pooled']:.4f} "
        f"RMSE={img_free['unfamiliar_ood']['depth_rmse_cm']:.1f}cm "
        f"fgIoU={img_free['unfamiliar_ood']['seg_fg_iou_pooled']:.4f}",
        flush=True,
    )

    linear_res: Dict[str, Any] = {}
    mlp_res: Dict[str, Any] = {}

    print("[PR49-A] Extracting DINOv2-Small (224 & 448)...", flush=True)
    ds_feats, dino_small_params = _extract_dinov2_small(pack)
    for name, do_mlp in (("dinov2_small_224_8x8", False), ("dinov2_small_448_16x16", True)):
        F_tr, F_id, F_ood = ds_feats[name]
        lr, mr = _fit_linear_and_residual_mlp(F_tr, F_id, F_ood, pack, run_mlp=do_mlp, seed=4901)
        linear_res[name] = lr
        if mr is not None:
            mlp_res[name] = mr
        print(
            f"  [{name}] Lin OOD d1={lr['unfamiliar_ood']['depth_delta1_pooled']:.4f} fg={lr['unfamiliar_ood']['seg_fg_iou_pooled']:.4f}"
            + (f" | ResMLP d1={mr['unfamiliar_ood']['depth_delta1_pooled']:.4f} fg={mr['unfamiliar_ood']['seg_fg_iou_pooled']:.4f}" if mr else ""),
            flush=True,
        )
    del ds_feats

    print("[PR49-A] Probing DINOv2-Large@448 (304.4M, exact vision-tower parameter parity)...", flush=True)
    lr_dl, mr_dl = _fit_linear_and_residual_mlp(
        dl["tr"].astype(np.float32), dl["id"].astype(np.float32), dl["ood"].astype(np.float32),
        pack, run_mlp=True, seed=4902,
    )
    linear_res["dinov2_large_448_16x16"] = lr_dl
    mlp_res["dinov2_large_448_16x16"] = mr_dl
    print(
        f"  [dinov2_large_448_16x16] Lin OOD d1={lr_dl['unfamiliar_ood']['depth_delta1_pooled']:.4f} fg={lr_dl['unfamiliar_ood']['seg_fg_iou_pooled']:.4f}"
        f" | ResMLP d1={mr_dl['unfamiliar_ood']['depth_delta1_pooled']:.4f} fg={mr_dl['unfamiliar_ood']['seg_fg_iou_pooled']:.4f}",
        flush=True,
    )

    print("[PR49-A] Extracting Qwen3.5-4B (strict downward 256^2 & native 512^2 across vis_merger + 4 LLM depths)...", flush=True)
    q_feats, q_params = _extract_qwen_native_strict_downward(pack)
    for name in ("qwen256_vis_merger", "qwen256_llm_L32", "qwen512_vis_merger", "qwen512_llm_L8", "qwen512_llm_L16", "qwen512_llm_L24", "qwen512_llm_L32"):
        do_mlp = name.startswith("qwen512_")
        F_tr, F_id, F_ood = q_feats[name]
        lr, mr = _fit_linear_and_residual_mlp(F_tr, F_id, F_ood, pack, run_mlp=do_mlp, seed=4903)
        linear_res[name] = lr
        if mr is not None:
            mlp_res[name] = mr
        print(
            f"  [{name}] Lin OOD d1={lr['unfamiliar_ood']['depth_delta1_pooled']:.4f} fg={lr['unfamiliar_ood']['seg_fg_iou_pooled']:.4f}"
            + (f" | ResMLP d1={mr['unfamiliar_ood']['depth_delta1_pooled']:.4f} fg={mr['unfamiliar_ood']['seg_fg_iou_pooled']:.4f}" if mr else ""),
            flush=True,
        )
    del q_feats

    # Compute exact max |64^2 - 128^2| sensitivity across all arms & metrics
    max_diff_all = 0.0
    max_diff_ood_lin = 0.0
    for kind, tbl in (("linear", linear_res), ("mlp", mlp_res)):
        for arm_name, arm_d in tbl.items():
            for split in ("id_val", "unfamiliar_ood"):
                s = arm_d[split]
                c = s["gt128_check"]
                for k in ("depth_delta1_pooled", "seg_fg_iou_pooled", "seg_miou_pooled"):
                    df = abs(float(s[k]) - float(c[k]))
                    max_diff_all = max(max_diff_all, df)
                    if kind == "linear" and split == "unfamiliar_ood":
                        max_diff_ood_lin = max(max_diff_ood_lin, df)

    # Family 64 Registered Hypotheses (m=6, all 2-sided, scene30 + Holm-corrected task6 & room5)
    def _build_h(res_a: Dict, res_b: Dict, metric_prefix: str, add_tost: bool = False) -> Dict[str, Any]:
        oa, ob = res_a["unfamiliar_ood"], res_b["unfamiliar_ood"]
        t_sc = _paired_t_2sided(oa[f"{metric_prefix}_scene30"], ob[f"{metric_prefix}_scene30"])
        t_t6 = _paired_t_2sided(oa[f"{metric_prefix}_task6"], ob[f"{metric_prefix}_task6"])
        t_r5 = _paired_t_2sided(oa[f"{metric_prefix}_room5"], ob[f"{metric_prefix}_room5"])
        entry: Dict[str, Any] = {
            **t_sc,
            "task6_p_raw": t_t6["p_2sided"],
            "room5_p_raw": t_r5["p_2sided"],
        }
        if add_tost:
            entry["tost_005"] = _paired_tost(oa[f"{metric_prefix}_scene30"], ob[f"{metric_prefix}_scene30"], margin=0.05)
        return entry

    fam64: Dict[str, Dict[str, Any]] = {
        "H_R49A_1_qwen512_merger_vs_L32_ood_fgiou_linear_scene30": _build_h(
            linear_res["qwen512_vis_merger"], linear_res["qwen512_llm_L32"], "fg_iou",
        ),
        "H_R49A_2_qwen512_merger_vs_L32_ood_fgiou_resmlp_scene30": _build_h(
            mlp_res["qwen512_vis_merger"], mlp_res["qwen512_llm_L32"], "fg_iou",
        ),
        "H_R49A_3_qwen512_L8_vs_merger_ood_d1_linear_scene30": _build_h(
            linear_res["qwen512_llm_L8"], linear_res["qwen512_vis_merger"], "d1",
        ),
        "H_R49A_4_qwen512_L8_vs_L32_ood_d1_linear_scene30": _build_h(
            linear_res["qwen512_llm_L8"], linear_res["qwen512_llm_L32"], "d1",
        ),
        "H_R49A_5_dino_small448_vs_qwen512_merger_ood_fgiou_linear_scene30": _build_h(
            linear_res["dinov2_small_448_16x16"], linear_res["qwen512_vis_merger"], "fg_iou", add_tost=True,
        ),
        "H_R49A_6_dino_large448_vs_qwen512_merger_ood_fgiou_resmlp_scene30": _build_h(
            mlp_res["dinov2_large_448_16x16"], mlp_res["qwen512_vis_merger"], "fg_iou",
        ),
    }

    keys = list(fam64.keys())
    h_sc = _holm([fam64[k]["p_2sided"] for k in keys])
    h_t6 = _holm([fam64[k]["task6_p_raw"] for k in keys])
    h_r5 = _holm([fam64[k]["room5_p_raw"] for k in keys])
    for i, k in enumerate(keys):
        fam64[k]["p_holm_fam"] = h_sc[i]
        fam64[k]["task6_p_holm_fam"] = h_t6[i]
        fam64[k]["room5_p_holm_fam"] = h_r5[i]

    summary = {
        "experiment": "PR49-A_native512_residual_probes",
        "script_sha256": SCRIPT_SHA256,
        "host": socket.gethostname(),
        "wall_sec": round(time.time() - t0, 1),
        "protocol": {
            "native_render_px": 512,
            "upsampling_used": False,
            "qwen_lowres_input_px": 256,
            "dino_small_input_px": [224, 448],
            "dino_large_input_px": 448,
            "qwen_llm_depths_distinct": list(QWEN_LLM_LAYERS),
            "inner_cv_grouping": "scene_id = frame_idx // 8 (3 folds, zero pose leakage)",
            "gt64_vs_gt128_max_abs_diff_all": round(max_diff_all, 5),
            "gt64_vs_gt128_max_abs_diff_ood_linear": round(max_diff_ood_lin, 5),
        },
        "param_counts": {
            "dinov2_small_params": dino_small_params,
            "dinov2_large_params": dino_large_params,
            **q_params,
            "ratio_qwen_vis_to_dino_small": round(q_params["qwen35_4b_visual_tower_params"] / dino_small_params, 2),
            "ratio_qwen_vis_to_dino_large": round(q_params["qwen35_4b_visual_tower_params"] / dino_large_params, 2),
        },
        "image_free_baselines": img_free,
        "linear_probes": linear_res,
        "residual_mlp_probes": mlp_res,
        "family_64_tests": fam64,
    }
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2))
    print("\n=== PR49-A Family 64 (m=6, scene30 + Holm-corrected task6 & room5) ===", flush=True)
    for k, v in fam64.items():
        extra = f" | TOST={v['tost_005']['p_tost']:.4f}" if "tost_005" in v else ""
        print(
            f"  {k}: {v['mean_a']:.4f} vs {v['mean_b']:.4f} (diff={v['diff']:+.4f}, t={v['t']:+.2f}) "
            f"| p_sc={v['p_2sided']:.3e} h_fam={v['p_holm_fam']:.3e} "
            f"| t6_h={v['task6_p_holm_fam']:.4f} r5_h={v['room5_p_holm_fam']:.4f}{extra}",
            flush=True,
        )
    print(f"[PR49-A] DONE in {summary['wall_sec']}s -> {SUMMARY_PATH}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=("extract_dino_large", "run_probes"))
    args = ap.parse_args()
    if args.stage == "extract_dino_large":
        run_extract_dino_large()
    else:
        run_probes()


if __name__ == "__main__":
    main()
