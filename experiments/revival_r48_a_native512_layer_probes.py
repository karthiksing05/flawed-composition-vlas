#!/usr/bin/env python3
"""PR48-A: Native 512x512 MuJoCo Renders, Exact 32x32 Pre-Merge Patch Parity (DINOv2@448),
and 5-Depth Linear vs. Nonlinear MLP LLM-Layer Probing (Family 62, m=6, N_scene=30).

Eliminates every visual-probing confound identified in PR47-A:
  1. ZERO 128->224->512 upsampling: renders all 840 MuJoCo frames natively at 512x512 RGB,
     metric depth, and manipulable-object segmentation, then ONLY downsamples cleanly
     (LANCZOS) to 448x448 / 224x224 for smaller-input encoders.
  2. Exact pre-merge AND post-merge patch/token parity at 16x16:
       - dinov2_448_16x16: 448x448 -> 32x32 native patches -> 2x2 avg-pool -> 16x16 (256 tok)
       - qwen512_vis_merger: 512x512 -> 32x32 native patches -> 2x2 merger -> 16x16 (256 tok)
     Plus exact 8x8 parity (dinov2_224_8x8 vs qwen224_vis_merger / qwen224_llm_final)
     and dinov2_224_16x16 continuity control.
  3. Exact 5-depth LLM layer trajectory at native 512x512 (vis_merger -> L0 -> L8 -> L16 -> L24 -> L32)
     probed with BOTH nested-CV Linear (Ridge/LogReg) AND 2-layer Nonlinear MLP (256w GELU,
     inner-CV weight decay) probes to separate linear re-indexing from true spatial loss.
  4. ZERO test-set comparator selection: every comparator in Family 62 is fixed pre-run.
  5. Exact parameter counts logged separately for vision tower vs. full VLM.
  6. Both 64x64 and 128x128 ground-truth resolution logged; primary GT_SIZE=64 matches PR45-47.

Preregistered Family 62 (m=6, all 2-sided paired t over N_scene=30, df=29 + task6/room5 checks):
  H-R48A-1: dinov2_224_8x8 vs qwen224_llm_final on OOD depth delta_1 (exact 224/8x8 parity)
  H-R48A-2: dinov2_448_16x16 vs qwen512_vis_merger on OOD depth delta_1 (exact 32x32->16x16 parity)
  H-R48A-3: dinov2_448_16x16 vs qwen512_vis_merger on OOD fgIoU (exact 32x32->16x16 parity)
  H-R48A-4: qwen512_vis_merger vs qwen512_llm_L32 on OOD fgIoU (Linear probe)
  H-R48A-5: qwen512_vis_merger vs qwen512_llm_L32 on OOD fgIoU (2-layer Nonlinear MLP probe)
  H-R48A-6: qwen512_llm_L32 vs qwen224_llm_final on OOD depth delta_1 (true native 512 vs 224)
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

from revival_r44_a_embodied_vision_probes import _resolve_dinov2_small  # noqa: E402
from revival_r45_a_dense_embodied_probes import (  # noqa: E402
    ID_GOAL_TIDS,
    UNFAMILIAR_90_TIDS,
    _downsample_box,
    _manip_mask_from_seg,
    _metric_depth_from_gl,
)
from revival_r46_a_fair_cv_probes import _cv_logreg_fit_predict, _cv_ridge_fit_predict  # noqa: E402
from revival_r47_a_token_parity_probes import (  # noqa: E402
    POSES_PER_SCENE,
    ROOM_BY_TID,
    _aggregate_clusters,
    _paired_t_2sided,
)


def _holm(pvals: List[float]) -> List[float]:
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    out = [1.0] * m
    prev = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, max(prev, float(pvals[idx]) * (m - rank)))
        out[idx] = val
        prev = val
    return out

OUT_DIR = REPO / "results" / "revival" / "r48_a_native512_layer_probes"
OUT_DIR.mkdir(parents=True, exist_ok=True)
PACK_512_PATH = OUT_DIR / "native512_dense_pack.npz"

GT_SIZE = 64
GT_SIZE_HI = 128
QWEN_LAYERS = (0, 8, 16, 24, 32)  # Qwen3.5-4B has 32 LLM layers (hidden_states 0..32)
MLP_WDS = (1e-4, 1e-3, 1e-2, 1e-1)


# ---------------------------------------------------------------------------
# Stage 1: Native 512x512 MuJoCo Rendering (ZERO upsampling!)
# ---------------------------------------------------------------------------
def run_render_native512() -> None:
    os.environ.setdefault("MUJOCO_GL", "egl")
    from PIL import Image
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv

    if PACK_512_PATH.exists():
        print(f"[PR48-A] Skip existing {PACK_512_PATH}", flush=True)
        return

    t0 = time.time()
    rng = np.random.default_rng(45001)  # Exact same exploration seed as PR45-A
    bm_goal = benchmark.get_benchmark_dict()["libero_goal"]()
    bm_90 = benchmark.get_benchmark_dict()["libero_90"]()

    def _collect(bm, tids: Tuple[int, ...], init_indices: Tuple[int, ...], n_poses: int = 8) -> Dict[str, np.ndarray]:
        rgb512s, dep64s, msk64s, dep128s, msk128s, task_ids = [], [], [], [], [], []
        for tid in tids:
            task = bm.get_task(tid)
            inits = bm.get_task_init_states(tid)
            bddl = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
            env = OffScreenRenderEnv(
                bddl_file_name=bddl,
                camera_heights=512,
                camera_widths=512,
                camera_depths=True,
                camera_segmentations="element",
            )
            env.seed(0)
            for ii in init_indices:
                env.reset()
                obs = env.set_init_state(inits[int(ii) % len(inits)])
                for _ in range(10):
                    obs, _, _, _ = env.step([0.0] * 6 + [-1.0])
                for p_idx in range(n_poses):
                    if p_idx > 0:
                        act_dir = rng.uniform(-0.65, 0.65, size=6)
                        act_dir[2] = rng.uniform(-0.45, 0.35)
                        grip_cmd = 1.0 if (p_idx % 2 == 1) else -1.0
                        a = np.concatenate([act_dir, [grip_cmd]]).tolist()
                        for _ in range(10):
                            obs, _, _, _ = env.step(a)
                    rgb512 = np.ascontiguousarray(obs["agentview_image"][::-1], dtype=np.uint8)
                    dep512 = _metric_depth_from_gl(obs["agentview_depth"][::-1], env.env.sim.model)
                    seg512 = _manip_mask_from_seg(obs["agentview_segmentation_element"][::-1], env.env.sim.model)
                    assert rgb512.shape == (512, 512, 3), f"Expected 512x512 RGB, got {rgb512.shape}"

                    dep64 = _downsample_box(dep512, GT_SIZE).astype(np.float32)
                    msk64 = (_downsample_box(seg512.astype(np.float32), GT_SIZE) >= 0.5).astype(np.uint8)
                    dep128 = _downsample_box(dep512, GT_SIZE_HI).astype(np.float32)
                    msk128 = (_downsample_box(seg512.astype(np.float32), GT_SIZE_HI) >= 0.5).astype(np.uint8)

                    rgb512s.append(rgb512)
                    dep64s.append(dep64)
                    msk64s.append(msk64)
                    dep128s.append(dep128)
                    msk128s.append(msk128)
                    task_ids.append(int(tid))
            env.close()
        return {
            "rgb512": np.stack(rgb512s, axis=0),
            "depth64": np.stack(dep64s, axis=0),
            "mask64": np.stack(msk64s, axis=0),
            "depth128": np.stack(dep128s, axis=0),
            "mask128": np.stack(msk128s, axis=0),
            "tid": np.asarray(task_ids, dtype=np.int32),
        }

    print("[PR48-A] Rendering NATIVE 512x512 ID Train (400 frames)...", flush=True)
    tr = _collect(bm_goal, ID_GOAL_TIDS, tuple(range(0, 10)), n_poses=8)
    print("[PR48-A] Rendering NATIVE 512x512 ID Val (200 frames)...", flush=True)
    va_id = _collect(bm_goal, ID_GOAL_TIDS, tuple(range(20, 25)), n_poses=8)
    print("[PR48-A] Rendering NATIVE 512x512 Unfamiliar OOD (240 frames, 30 scenes)...", flush=True)
    va_ood = _collect(bm_90, UNFAMILIAR_90_TIDS, tuple(range(0, 5)), n_poses=8)

    np.savez_compressed(
        PACK_512_PATH,
        tr_rgb512=tr["rgb512"], tr_depth64=tr["depth64"], tr_mask64=tr["mask64"],
        tr_depth128=tr["depth128"], tr_mask128=tr["mask128"], tr_tid=tr["tid"],
        id_rgb512=va_id["rgb512"], id_depth64=va_id["depth64"], id_mask64=va_id["mask64"],
        id_depth128=va_id["depth128"], id_mask128=va_id["mask128"], id_tid=va_id["tid"],
        ood_rgb512=va_ood["rgb512"], ood_depth64=va_ood["depth64"], ood_mask64=va_ood["mask64"],
        ood_depth128=va_ood["depth128"], ood_mask128=va_ood["mask128"], ood_tid=va_ood["tid"],
    )
    print(
        f"[PR48-A] Saved native 512x512 pack {PACK_512_PATH} ({time.time()-t0:.1f}s) | "
        f"manip_frac tr={tr['mask64'].mean():.3f} id={va_id['mask64'].mean():.3f} ood={va_ood['mask64'].mean():.3f}",
        flush=True,
    )


def _downsample_imgs(rgb512: np.ndarray, size: int) -> np.ndarray:
    from PIL import Image
    if size == 512:
        return rgb512
    assert size < 512, f"Strictly downward resampling only; got {size}"
    return np.stack(
        [np.asarray(Image.fromarray(im).resize((size, size), Image.LANCZOS), dtype=np.uint8) for im in rgb512],
        axis=0,
    )


# ---------------------------------------------------------------------------
# Stage 2: Scoring & Linear + 2-Layer Nonlinear MLP Probes
# ---------------------------------------------------------------------------
def _score_dense_predictions(
    ld_g: np.ndarray,
    lg_g: np.ndarray,
    D_gt64: np.ndarray,
    M_gt64: np.ndarray,
    D_gt128: np.ndarray,
    M_gt128: np.ndarray,
    ood_tid: np.ndarray | None = None,
    compute_clusters: bool = False,
) -> Dict[str, Any]:
    import torch
    import torch.nn.functional as F

    g = int(ld_g.shape[1])

    def _up(arr_g: np.ndarray, sz: int) -> np.ndarray:
        t = torch.from_numpy(arr_g.astype(np.float32)).unsqueeze(1)
        return F.interpolate(t, size=(sz, sz), mode="bilinear", align_corners=False).squeeze(1).numpy()

    def _eval_res(sz: int, D_gt: np.ndarray, M_gt: np.ndarray, do_clust: bool) -> Dict[str, Any]:
        pred_d = np.clip(np.exp(_up(ld_g, sz)), 0.05, 10.0)
        gt_d = np.clip(D_gt.astype(np.float64), 0.05, 10.0)
        ratio = np.maximum(pred_d / gt_d, gt_d / pred_d)
        d1_vec = (ratio < 1.25).mean(axis=(1, 2))
        rmse_vec = np.sqrt(np.mean((pred_d - gt_d) ** 2, axis=(1, 2))) * 100.0

        prob = 1.0 / (1.0 + np.exp(-np.clip(_up(lg_g, sz), -20.0, 20.0)))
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

        out: Dict[str, Any] = {
            "grid_hw": g,
            "gt_hw": sz,
            "depth_delta1": round(float(np.mean(d1_vec)), 5),
            "depth_rmse_cm": round(float(np.mean(rmse_vec)), 3),
            "seg_fg_iou_pooled": round(float(p_fg), 5),
            "seg_fg_iou_frame_mean": round(float(np.mean(fg_ious)), 5),
            "seg_miou_pooled": round(float(p_miou), 5),
            "seg_miou_frame_mean": round(float(np.mean(mious)), 5),
        }
        if do_clust and ood_tid is not None:
            scene_fg_pooled, scene_miou_pooled = [], []
            for sc in range(30):
                sl = slice(sc * POSES_PER_SCENE, (sc + 1) * POSES_PER_SCENE)
                s_ifg = int(np.sum((pred_m[sl] == 1) & (gt_m[sl] == 1)))
                s_ufg = int(np.sum((pred_m[sl] == 1) | (gt_m[sl] == 1)))
                s_ibg = int(np.sum((pred_m[sl] == 0) & (gt_m[sl] == 0)))
                s_ubg = int(np.sum((pred_m[sl] == 0) | (gt_m[sl] == 0)))
                sfg = s_ifg / max(1, s_ufg)
                sbg = s_ibg / max(1, s_ubg)
                scene_fg_pooled.append(sfg)
                scene_miou_pooled.append(0.5 * (sfg + sbg))
            out["d1_scene30"] = [round(float(x), 5) for x in _aggregate_clusters(d1_vec, ood_tid)["scene30"]]
            out["d1_task6"] = [round(float(x), 5) for x in _aggregate_clusters(d1_vec, ood_tid)["task6"]]
            out["d1_room5"] = [round(float(x), 5) for x in _aggregate_clusters(d1_vec, ood_tid)["room5"]]
            out["fg_iou_scene30"] = [round(float(x), 5) for x in scene_fg_pooled]
            out["miou_scene30"] = [round(float(x), 5) for x in scene_miou_pooled]
            out["fg_iou_task6"] = [round(float(x), 5) for x in _aggregate_clusters(np.array(fg_ious), ood_tid)["task6"]]
            out["fg_iou_room5"] = [round(float(x), 5) for x in _aggregate_clusters(np.array(fg_ious), ood_tid)["room5"]]
        return out

    res64 = _eval_res(GT_SIZE, D_gt64, M_gt64, compute_clusters)
    res128 = _eval_res(GT_SIZE_HI, D_gt128, M_gt128, False)
    res64["gt128_check"] = {
        "depth_delta1": res128["depth_delta1"],
        "depth_rmse_cm": res128["depth_rmse_cm"],
        "seg_fg_iou_pooled": res128["seg_fg_iou_pooled"],
        "seg_miou_pooled": res128["seg_miou_pooled"],
    }
    return res64


def _fit_eval_linear_probe(
    F_tr: np.ndarray,
    F_id: np.ndarray,
    F_ood: np.ndarray,
    pack,
    seed: int = 4801,
) -> Dict[str, Any]:
    g = int(F_tr.shape[1])
    d = int(F_tr.shape[3])
    assert F_tr.shape[2] == g and F_id.shape[1:3] == (g, g) and F_ood.shape[1:3] == (g, g)

    D_tr, M_tr = pack["tr_depth64"], pack["tr_mask64"]
    y_logd = np.stack([_downsample_box(np.log(np.clip(x, 0.05, 10.0)), g) for x in D_tr], axis=0).reshape(-1, 1)
    y_seg = (np.stack([_downsample_box(x.astype(np.float32), g) for x in M_tr], axis=0) >= 0.35).astype(np.int64).reshape(-1)

    X_tr = F_tr.reshape(-1, d)
    X_id = F_id.reshape(-1, d)
    X_ood = F_ood.reshape(-1, d)
    X_eval_all = np.concatenate([X_id, X_ood], axis=0)

    pos_frac = float(np.mean(y_seg))
    pos_w = min(20.0, max(1.0, (1.0 - pos_frac) / max(pos_frac, 1e-4)))

    rng = np.random.default_rng(seed)
    n_sub = min(len(X_tr), 16000)
    sub_idx = rng.choice(len(X_tr), size=n_sub, replace=False) if len(X_tr) > n_sub else np.arange(len(X_tr))

    _, best_a = _cv_ridge_fit_predict(X_tr[sub_idx], y_logd[sub_idx], X_eval_all[:8], seed=seed)

    mu = X_tr.astype(np.float64).mean(axis=0, keepdims=True)
    sd = X_tr.astype(np.float64).std(axis=0, keepdims=True)
    sd = np.where(sd < 1e-6, 1.0, sd)
    Xc = (X_tr.astype(np.float64) - mu) / sd
    ym = y_logd.astype(np.float64).mean(axis=0, keepdims=True)
    lam = best_a * (len(Xc) / max(1.0, float(d)))
    W = np.linalg.solve(Xc.T @ Xc + lam * np.eye(d, dtype=np.float64), Xc.T @ (y_logd.astype(np.float64) - ym))
    pred_logd_all = ((X_eval_all.astype(np.float64) - mu) / sd) @ W + ym

    logits_seg_all, best_c = _cv_logreg_fit_predict(X_tr[sub_idx], y_seg[sub_idx], X_eval_all, pos_weight=pos_w, seed=seed)

    n_id_tok = len(F_id) * g * g
    logd_id = pred_logd_all[:n_id_tok].reshape(len(F_id), g, g)
    logd_ood = pred_logd_all[n_id_tok:].reshape(len(F_ood), g, g)
    seg_id = logits_seg_all[:n_id_tok].reshape(len(F_id), g, g)
    seg_ood = logits_seg_all[n_id_tok:].reshape(len(F_ood), g, g)

    return {
        "probe_type": "linear_nested_cv",
        "grid_hw": g,
        "feature_dim": d,
        "best_alpha_depth": best_a,
        "best_c_seg": best_c,
        "id_val": _score_dense_predictions(
            logd_id, seg_id, pack["id_depth64"], pack["id_mask64"], pack["id_depth128"], pack["id_mask128"],
        ),
        "unfamiliar_ood": _score_dense_predictions(
            logd_ood, seg_ood, pack["ood_depth64"], pack["ood_mask64"], pack["ood_depth128"], pack["ood_mask128"],
            ood_tid=pack["ood_tid"], compute_clusters=True,
        ),
    }


def _fit_eval_mlp_probe(
    F_tr: np.ndarray,
    F_id: np.ndarray,
    F_ood: np.ndarray,
    pack,
    seed: int = 4802,
) -> Dict[str, Any]:
    """2-layer nonlinear MLP probe (hidden=256, GELU) on GPU with 3-fold inner CV over weight decay.

    Separates linear re-indexing in deep LLM layers from true spatial information loss.
    """
    import torch
    import torch.nn as nn

    g = int(F_tr.shape[1])
    d = int(F_tr.shape[3])
    D_tr, M_tr = pack["tr_depth64"], pack["tr_mask64"]
    y_logd = np.stack([_downsample_box(np.log(np.clip(x, 0.05, 10.0)), g) for x in D_tr], axis=0).reshape(-1).astype(np.float32)
    y_seg = (np.stack([_downsample_box(x.astype(np.float32), g) for x in M_tr], axis=0) >= 0.35).astype(np.float32).reshape(-1)

    X_tr = F_tr.reshape(-1, d).astype(np.float32)
    X_id = F_id.reshape(-1, d).astype(np.float32)
    X_ood = F_ood.reshape(-1, d).astype(np.float32)

    mu = X_tr.mean(axis=0, keepdims=True)
    sd = X_tr.std(axis=0, keepdims=True)
    sd = np.where(sd < 1e-6, 1.0, sd)
    X_tr_n = (X_tr - mu) / sd
    X_id_n = (X_id - mu) / sd
    X_ood_n = (X_ood - mu) / sd

    pos_frac = float(np.mean(y_seg))
    pos_w = min(20.0, max(1.0, (1.0 - pos_frac) / max(pos_frac, 1e-4)))

    # Group inner CV folds by training frame (400 frames -> 3 folds) so poses of same frame stay together
    n_frames = len(F_tr)
    tok_per_frame = g * g
    frame_fold = np.arange(n_frames) % 3
    tok_fold = np.repeat(frame_fold, tok_per_frame)

    device = torch.device("cuda")
    X_tr_t = torch.from_numpy(X_tr_n).to(device)
    y_d_t = torch.from_numpy(y_logd).to(device)
    y_s_t = torch.from_numpy(y_seg).to(device)

    def _train_mlp(tr_idx: np.ndarray, wd: float, task: str, epochs: int = 12) -> nn.Module:
        torch.manual_seed(seed)
        net = nn.Sequential(
            nn.Linear(d, 256),
            nn.GELU(),
            nn.Linear(256, 1),
        ).to(device)
        opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=wd)
        pw = torch.tensor([pos_w], device=device)
        loss_fn = nn.MSELoss() if task == "depth" else nn.BCEWithLogitsLoss(pos_weight=pw)
        idx_t = torch.from_numpy(tr_idx).to(device)
        bs = 2048
        net.train()
        for _ in range(epochs):
            perm = idx_t[torch.randperm(len(idx_t), device=device)]
            for s in range(0, len(perm), bs):
                b = perm[s:s + bs]
                pred = net(X_tr_t[b]).squeeze(-1)
                tgt = y_d_t[b] if task == "depth" else y_s_t[b]
                loss = loss_fn(pred, tgt)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
        net.eval()
        return net

    @torch.no_grad()
    def _predict(net: nn.Module, X_np: np.ndarray) -> np.ndarray:
        outs = []
        for s in range(0, len(X_np), 8192):
            xb = torch.from_numpy(X_np[s:s + 8192]).to(device)
            outs.append(net(xb).squeeze(-1).cpu().numpy())
        return np.concatenate(outs, axis=0)

    # 3-fold inner CV for weight decay separately for depth and seg
    best_wd_d, best_loss_d = MLP_WDS[0], 1e18
    for wd in MLP_WDS:
        val_mses = []
        for fk in range(3):
            tr_i = np.where(tok_fold != fk)[0]
            va_i = np.where(tok_fold == fk)[0]
            net = _train_mlp(tr_i, wd, "depth", epochs=8)
            pr = _predict(net, X_tr_n[va_i])
            val_mses.append(float(np.mean((pr - y_logd[va_i]) ** 2)))
        if float(np.mean(val_mses)) < best_loss_d:
            best_loss_d, best_wd_d = float(np.mean(val_mses)), wd

    best_wd_s, best_fg_s = MLP_WDS[0], -1.0
    for wd in MLP_WDS:
        fgs = []
        for fk in range(3):
            tr_i = np.where(tok_fold != fk)[0]
            va_i = np.where(tok_fold == fk)[0]
            net = _train_mlp(tr_i, wd, "seg", epochs=8)
            pr = (_predict(net, X_tr_n[va_i]) >= 0.0).astype(np.uint8)
            gt = y_seg[va_i].astype(np.uint8)
            ifg = int(np.sum((pr == 1) & (gt == 1)))
            ufg = int(np.sum((pr == 1) | (gt == 1)))
            fgs.append(ifg / max(1, ufg))
        if float(np.mean(fgs)) > best_fg_s:
            best_fg_s, best_wd_s = float(np.mean(fgs)), wd

    all_i = np.arange(len(X_tr_n))
    net_d = _train_mlp(all_i, best_wd_d, "depth", epochs=14)
    net_s = _train_mlp(all_i, best_wd_s, "seg", epochs=14)

    logd_id = _predict(net_d, X_id_n).reshape(len(F_id), g, g)
    logd_ood = _predict(net_d, X_ood_n).reshape(len(F_ood), g, g)
    seg_id = _predict(net_s, X_id_n).reshape(len(F_id), g, g)
    seg_ood = _predict(net_s, X_ood_n).reshape(len(F_ood), g, g)

    del X_tr_t, y_d_t, y_s_t, net_d, net_s
    torch.cuda.empty_cache()

    return {
        "probe_type": "mlp_2layer_256w_gelu_cv",
        "grid_hw": g,
        "feature_dim": d,
        "best_wd_depth": best_wd_d,
        "best_wd_seg": best_wd_s,
        "id_val": _score_dense_predictions(
            logd_id, seg_id, pack["id_depth64"], pack["id_mask64"], pack["id_depth128"], pack["id_mask128"],
        ),
        "unfamiliar_ood": _score_dense_predictions(
            logd_ood, seg_ood, pack["ood_depth64"], pack["ood_mask64"], pack["ood_depth128"], pack["ood_mask128"],
            ood_tid=pack["ood_tid"], compute_clusters=True,
        ),
    }


# ---------------------------------------------------------------------------
# Stage 3: Feature Extractors (DINOv2 @ 224 & 448; Qwen3.5-4B @ 224 & 512 5-depth)
# ---------------------------------------------------------------------------
def _extract_dinov2_native(pack) -> Tuple[Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]], int]:
    import torch
    import torch.nn.functional as F
    from transformers import AutoModel

    dino_path = _resolve_dinov2_small()
    backbone = AutoModel.from_pretrained(dino_path, local_files_only=True).to("cuda").eval()
    n_params = int(sum(p.numel() for p in backbone.parameters()))

    mean = torch.tensor([0.485, 0.456, 0.406], device="cuda").view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device="cuda").view(1, 3, 1, 1)

    def _encode_size(imgs512: np.ndarray, sz: int, expected_patch_hw: int, pool_to: int | None, bs: int) -> np.ndarray:
        imgs = _downsample_imgs(imgs512, sz)
        out_list = []
        with torch.no_grad():
            for i in range(0, len(imgs), bs):
                x = torch.from_numpy(imgs[i:i + bs]).to("cuda", dtype=torch.float32).permute(0, 3, 1, 2) / 255.0
                x = (x - mean) / std
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    h = backbone(pixel_values=x, interpolate_pos_encoding=True).last_hidden_state[:, 1:, :]
                b, nt, d = h.shape
                s = int(round(math.sqrt(nt)))
                assert s == expected_patch_hw, f"Expected DINOv2 {expected_patch_hw}x{expected_patch_hw} at {sz}px, got {s}x{s}"
                hg = h.float().view(b, s, s, d).permute(0, 3, 1, 2)
                if pool_to is not None:
                    hg = F.adaptive_avg_pool2d(hg, (pool_to, pool_to))
                out_list.append(hg.permute(0, 2, 3, 1).cpu().numpy())
        return np.concatenate(out_list, axis=0)

    out = {
        "dinov2_224_8x8": (
            _encode_size(pack["tr_rgb512"], 224, 16, 8, 64),
            _encode_size(pack["id_rgb512"], 224, 16, 8, 64),
            _encode_size(pack["ood_rgb512"], 224, 16, 8, 64),
        ),
        "dinov2_224_16x16": (
            _encode_size(pack["tr_rgb512"], 224, 16, None, 64),
            _encode_size(pack["id_rgb512"], 224, 16, None, 64),
            _encode_size(pack["ood_rgb512"], 224, 16, None, 64),
        ),
        "dinov2_448_16x16": (
            _encode_size(pack["tr_rgb512"], 448, 32, 16, 24),
            _encode_size(pack["id_rgb512"], 448, 32, 16, 24),
            _encode_size(pack["ood_rgb512"], 448, 32, 16, 24),
        ),
    }
    del backbone
    torch.cuda.empty_cache()
    return out, n_params


def _extract_qwen_native_multidepth(pack) -> Tuple[Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]], Dict[str, int]]:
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

    def _encode_split(rgb512: np.ndarray, sz: int, expected_hw: int, layers: Tuple[int, ...], bs: int) -> Dict[str, np.ndarray]:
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
                    hp = int(g_thw[bi, 1].item()) // merge_sz
                    wp = int(g_thw[bi, 2].item()) // merge_sz
                    assert hp == expected_hw and wp == expected_hw, (
                        f"Expected {expected_hw}x{expected_hw} merged grid at {sz}px, got {hp}x{wp}"
                    )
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

    # Native 224x224 (16x16 patches -> 8x8 merged): vis_merger + final layer L32
    tr224 = _encode_split(pack["tr_rgb512"], 224, 8, (32,), bs=8)
    id224 = _encode_split(pack["id_rgb512"], 224, 8, (32,), bs=8)
    oo224 = _encode_split(pack["ood_rgb512"], 224, 8, (32,), bs=8)
    out["qwen224_vis_merger"] = (tr224["vis_merger"], id224["vis_merger"], oo224["vis_merger"])
    out["qwen224_llm_final"] = (tr224["llm_L32"], id224["llm_L32"], oo224["llm_L32"])
    del tr224, id224, oo224

    # Native 512x512 (32x32 patches -> 16x16 merged): vis_merger + 5 LLM depths L0,L8,L16,L24,L32
    tr512 = _encode_split(pack["tr_rgb512"], 512, 16, QWEN_LAYERS, bs=4)
    id512 = _encode_split(pack["id_rgb512"], 512, 16, QWEN_LAYERS, bs=4)
    oo512 = _encode_split(pack["ood_rgb512"], 512, 16, QWEN_LAYERS, bs=4)
    out["qwen512_vis_merger"] = (tr512["vis_merger"], id512["vis_merger"], oo512["vis_merger"])
    for li in QWEN_LAYERS:
        out[f"qwen512_llm_L{li}"] = (tr512[f"llm_L{li}"], id512[f"llm_L{li}"], oo512[f"llm_L{li}"])
    del tr512, id512, oo512, model, proc
    torch.cuda.empty_cache()
    return out, param_counts


# ---------------------------------------------------------------------------
# Stage 4: Main Run & Preregistered Family 62 Analysis
# ---------------------------------------------------------------------------
def run_all() -> None:
    t0 = time.time()
    run_render_native512()
    pack = np.load(PACK_512_PATH)

    print("[PR48-A] Extracting DINOv2-Small native 224 (8x8, 16x16) & 448 (32x32->16x16)...", flush=True)
    dino_feats, dino_params = _extract_dinov2_native(pack)

    linear_res: Dict[str, Any] = {}
    mlp_res: Dict[str, Any] = {}

    for name in ("dinov2_224_8x8", "dinov2_224_16x16", "dinov2_448_16x16"):
        F_tr, F_id, F_ood = dino_feats[name]
        linear_res[name] = _fit_eval_linear_probe(F_tr, F_id, F_ood, pack, seed=4801)
        if name == "dinov2_448_16x16":
            mlp_res[name] = _fit_eval_mlp_probe(F_tr, F_id, F_ood, pack, seed=4802)
        u = linear_res[name]["unfamiliar_ood"]
        iv = linear_res[name]["id_val"]
        print(
            f"[PR48-A] {name:20s} LINEAR | ID d1={iv['depth_delta1']:.3f} | "
            f"OOD d1={u['depth_delta1']:.3f} ({u['depth_rmse_cm']:.1f}cm) "
            f"fg={u['seg_fg_iou_pooled']:.3f} mIoU={u['seg_miou_pooled']:.3f}",
            flush=True,
        )
    del dino_feats

    print("[PR48-A] Extracting Qwen3.5-4B native 224 & native 512 (vis_merger + L0/8/16/24/32)...", flush=True)
    qwen_feats, qwen_params = _extract_qwen_native_multidepth(pack)

    qwen_order = ["qwen224_vis_merger", "qwen224_llm_final", "qwen512_vis_merger"] + [f"qwen512_llm_L{li}" for li in QWEN_LAYERS]
    for name in qwen_order:
        F_tr, F_id, F_ood = qwen_feats[name]
        linear_res[name] = _fit_eval_linear_probe(F_tr, F_id, F_ood, pack, seed=4801)
        u = linear_res[name]["unfamiliar_ood"]
        iv = linear_res[name]["id_val"]
        print(
            f"[PR48-A] {name:20s} LINEAR | ID d1={iv['depth_delta1']:.3f} | "
            f"OOD d1={u['depth_delta1']:.3f} ({u['depth_rmse_cm']:.1f}cm) "
            f"fg={u['seg_fg_iou_pooled']:.3f} mIoU={u['seg_miou_pooled']:.3f}",
            flush=True,
        )
        if name.startswith("qwen512_"):
            mlp_res[name] = _fit_eval_mlp_probe(F_tr, F_id, F_ood, pack, seed=4802)
            um = mlp_res[name]["unfamiliar_ood"]
            print(
                f"[PR48-A] {name:20s} MLP2L  | ID d1={mlp_res[name]['id_val']['depth_delta1']:.3f} | "
                f"OOD d1={um['depth_delta1']:.3f} ({um['depth_rmse_cm']:.1f}cm) "
                f"fg={um['seg_fg_iou_pooled']:.3f} mIoU={um['seg_miou_pooled']:.3f}",
                flush=True,
            )
    del qwen_feats

    # Preregistered Family 62 (m=6, ALL 2-sided, ZERO test-set comparator selection!)
    def _clust_test(res_a: Dict[str, Any], res_b: Dict[str, Any], key_prefix: str) -> Dict[str, Any]:
        ua = res_a["unfamiliar_ood"]
        ub = res_b["unfamiliar_ood"]
        out = _paired_t_2sided(ua[f"{key_prefix}_scene30"], ub[f"{key_prefix}_scene30"])
        out["sensitivity_task6"] = _paired_t_2sided(ua[f"{key_prefix}_task6"], ub[f"{key_prefix}_task6"])
        out["sensitivity_room5"] = _paired_t_2sided(ua[f"{key_prefix}_room5"], ub[f"{key_prefix}_room5"])
        if key_prefix == "fg_iou":
            out["pooled_fg_a"] = ua["seg_fg_iou_pooled"]
            out["pooled_fg_b"] = ub["seg_fg_iou_pooled"]
            out["pooled_miou_a"] = ua["seg_miou_pooled"]
            out["pooled_miou_b"] = ub["seg_miou_pooled"]
        return out

    fam62 = {
        "H_R48A_1_dino224_8x8_vs_qwen224_llm_ood_d1_scene30": _clust_test(
            linear_res["dinov2_224_8x8"], linear_res["qwen224_llm_final"], "d1"
        ),
        "H_R48A_2_dino448_16x16_vs_qwen512_merger_ood_d1_scene30": _clust_test(
            linear_res["dinov2_448_16x16"], linear_res["qwen512_vis_merger"], "d1"
        ),
        "H_R48A_3_dino448_16x16_vs_qwen512_merger_ood_fgiou_scene30": _clust_test(
            linear_res["dinov2_448_16x16"], linear_res["qwen512_vis_merger"], "fg_iou"
        ),
        "H_R48A_4_qwen512_merger_vs_llm_L32_ood_fgiou_linear_scene30": _clust_test(
            linear_res["qwen512_vis_merger"], linear_res["qwen512_llm_L32"], "fg_iou"
        ),
        "H_R48A_5_qwen512_merger_vs_llm_L32_ood_fgiou_mlp_scene30": _clust_test(
            mlp_res["qwen512_vis_merger"], mlp_res["qwen512_llm_L32"], "fg_iou"
        ),
        "H_R48A_6_qwen512_llm_vs_qwen224_llm_ood_d1_scene30": _clust_test(
            linear_res["qwen512_llm_L32"], linear_res["qwen224_llm_final"], "d1"
        ),
    }
    holm_p = _holm([fam62[k]["p_raw_2sided"] for k in fam62])
    for k, hp in zip(fam62.keys(), holm_p):
        fam62[k]["p_holm_family"] = round(float(hp), 8)

    summary = {
        "experiment": "PR48-A: Native 512x512 Token/Patch-Parity & 5-Depth Linear vs MLP Probing",
        "script_sha256": SCRIPT_SHA256,
        "host": socket.gethostname(),
        "wall_sec": round(time.time() - t0, 1),
        "protocol": {
            "native_render_hw": 512,
            "upsampling_used": False,
            "primary_gt_hw": GT_SIZE,
            "secondary_gt_hw": GT_SIZE_HI,
            "n_train": 400,
            "n_id_val": 200,
            "n_ood": 240,
            "n_ood_scenes": 30,
            "n_ood_tasks": 6,
            "n_ood_rooms": 5,
            "qwen_layers_probed": list(QWEN_LAYERS),
            "fixed_comparators_no_ood_selection": True,
        },
        "param_counts": {
            "dinov2_small_params": dino_params,
            **qwen_params,
            "ratio_visual_tower_to_dino": round(qwen_params["qwen35_4b_visual_tower_params"] / dino_params, 2),
            "ratio_full_vlm_to_dino": round(qwen_params["qwen35_4b_total_params"] / dino_params, 2),
        },
        "linear_probes": linear_res,
        "mlp_probes": mlp_res,
        "family_62_tests": fam62,
    }
    out_p = OUT_DIR / "pr48_a_summary.json"
    out_p.write_text(json.dumps(summary, indent=2))
    print(f"\n[PR48-A] Saved {out_p} ({time.time()-t0:.1f}s)", flush=True)
    for k, v in fam62.items():
        print(
            f"  {k}: diff={v['diff_a_minus_b']:+.4f} t={v['t_stat']:+.2f} "
            f"p_raw={v['p_raw_2sided']:.3e} p_fam={v['p_holm_family']:.4f} "
            f"(t6={v['sensitivity_task6']['p_raw_2sided']:.3f}, r5={v['sensitivity_room5']['p_raw_2sided']:.3f})",
            flush=True,
        )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="all", choices=["render", "all"])
    args = ap.parse_args()
    if args.stage == "render":
        run_render_native512()
    else:
        run_all()


if __name__ == "__main__":
    main()
