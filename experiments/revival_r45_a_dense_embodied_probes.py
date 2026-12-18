"""PR45-A: Dense Embodied Scene Perception (Metric Depth delta_1 & Manipulable-Object Segmentation mIoU)
Across Held-Out In-Distribution Scenes and Completely Unfamiliar Untouched Rooms
(5 Encoders x 3 Seeds {11, 22, 33} x {10%, 100%} Probe Data).

Tests whether dense per-pixel embodied scene understanding (metric depth and manipulable-object
segmentation) requires jointly training a 4.54B VLM, or whether a 22.1M detached bottom-layer
vision encoder (DINOv2-Small, 205x smaller) achieves equal or stronger dense perception across
both held-out training rooms and completely unfamiliar untouched rooms (Kitchen, Living Room, Study)
at zero cognitive drift — while testing whether action fine-tuning creates a geometry-vs-dynamics
trade-off in dense spatial readouts.

Five encoders (identical to PR44-A):
  1. frozen_qwen35_4b             (4.54B untouched general VLM)
  2. l1_frozen_merger_qwen35_4b   (4.54B LoRA r16 motor-trained 1500 steps, visual.merger FROZEN)
  3. l1_unfrozen_merger_qwen35_4b (4.54B LoRA r16 motor-trained 1500 steps, visual.merger UNFROZEN)
  4. frozen_dinov2_small          (22.1M untouched DINOv2-Small + 100% frozen Qwen3.5-4B)
  5. bottom_action_dinov2_small   (22.1M PR44-A action-tuned DINOv2-Small + 100% frozen Qwen3.5-4B)

Registered Family 56 (m=4):
  H-R45A-1 [1-sided]: frozen_dinov2_small > frozen_qwen35_4b on Unfamiliar-Room Depth delta_1
  H-R45A-2 [1-sided]: frozen_dinov2_small > frozen_qwen35_4b on Unfamiliar-Room Manipulable-Object mIoU
  H-R45A-3 [2-sided]: bottom_action_dinov2_small vs frozen_dinov2_small on Unfamiliar-Room Depth delta_1
  H-R45A-4 [1-sided]: bottom_action_dinov2_small > l1_unfrozen_merger_qwen35_4b on Unfamiliar-Room Depth delta_1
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

OUT_DIR = REPO / "results" / "revival" / "r45_a_dense_embodied_probes"
OUT_DIR.mkdir(parents=True, exist_ok=True)
DENSE_PACK_PATH = OUT_DIR / "dense_scene_pack.npz"

SEEDS = (11, 22, 33)
ENCODERS = (
    "frozen_qwen35_4b",
    "l1_frozen_merger_qwen35_4b",
    "l1_unfrozen_merger_qwen35_4b",
    "frozen_dinov2_small",
    "bottom_action_dinov2_small",
)
PROBE_FRACS = (0.10, 1.00)
GRID_SIZE = 16
GT_SIZE = 64

# Exact 5 LIBERO-Goal training rooms (matched to PR44-A)
ID_GOAL_TIDS = (0, 1, 2, 3, 4)
# Exact 6 tasks across 5 completely untouched LIBERO-90 rooms spanning Kitchen, Living Room, and Study
UNFAMILIAR_90_TIDS = (9, 19, 36, 48, 49, 84)


def _metric_depth_from_gl(dep: np.ndarray, sim_model) -> np.ndarray:
    extent = float(sim_model.stat.extent)
    znear = float(sim_model.vis.map.znear) * extent
    zfar = float(sim_model.vis.map.zfar) * extent
    d = np.clip(np.asarray(dep, dtype=np.float64), 0.0, 0.999999)
    if d.ndim == 3:
        d = d[..., 0]
    return (znear / (1.0 - d * (1.0 - znear / zfar))).astype(np.float32)


def _manip_mask_from_seg(seg: np.ndarray, sim_model) -> np.ndarray:
    s = np.asarray(seg, dtype=np.int32)
    if s.ndim == 3:
        s = s[..., 0]
    mask = np.zeros(s.shape, dtype=np.uint8)
    for g in np.unique(s):
        gi = int(g)
        if gi < 0 or gi >= sim_model.ngeom:
            continue
        bid = int(sim_model.geom_bodyid[gi])
        bname = sim_model.body_id2name(bid) or ""
        gname = sim_model.geom_id2name(gi) or ""
        jnum = int(sim_model.body_jntnum[bid])
        is_robot = ("robot0" in bname or "gripper0" in bname or "robot0" in gname or "gripper0" in gname)
        if jnum > 0 and not is_robot:
            mask[s == gi] = 1
    return mask


def _downsample_box(arr: np.ndarray, out_hw: int) -> np.ndarray:
    h, w = arr.shape[:2]
    assert h % out_hw == 0 and w % out_hw == 0, f"Cannot box-pool {h}x{w} -> {out_hw}"
    fh, fw = h // out_hw, w // out_hw
    return arr.reshape(out_hw, fh, out_hw, fw).mean(axis=(1, 3))


def run_render_pack() -> None:
    """Render 840 aligned RGB(224) + metric depth(64) + manipulable-object mask(64) frames in MuJoCo."""
    os.environ.setdefault("MUJOCO_GL", "egl")
    from PIL import Image
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv

    if DENSE_PACK_PATH.exists():
        print(f"[PR45-A] Skip existing {DENSE_PACK_PATH}", flush=True)
        return

    t0 = time.time()
    rng = np.random.default_rng(45001)
    bm_goal = benchmark.get_benchmark_dict()["libero_goal"]()
    bm_90 = benchmark.get_benchmark_dict()["libero_90"]()

    def _collect_split(bm, tids: Tuple[int, ...], init_indices: Tuple[int, ...], n_poses: int = 8) -> Dict[str, np.ndarray]:
        rgbs, deps, masks, task_ids = [], [], [], []
        for tid in tids:
            task = bm.get_task(tid)
            inits = bm.get_task_init_states(tid)
            bddl = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
            env = OffScreenRenderEnv(
                bddl_file_name=bddl,
                camera_heights=128,
                camera_widths=128,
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
                        # Smooth random workspace exploration so gripper & arm visit diverse 3D poses
                        act_dir = rng.uniform(-0.65, 0.65, size=6)
                        act_dir[2] = rng.uniform(-0.45, 0.35)
                        grip_cmd = 1.0 if (p_idx % 2 == 1) else -1.0
                        a = np.concatenate([act_dir, [grip_cmd]]).tolist()
                        for _ in range(10):
                            obs, _, _, _ = env.step(a)
                    # Consistent upright orientation [::-1] across RGB, depth, and segmentation!
                    rgb128 = np.ascontiguousarray(obs["agentview_image"][::-1])
                    dep128 = _metric_depth_from_gl(obs["agentview_depth"][::-1], env.env.sim.model)
                    seg128 = _manip_mask_from_seg(obs["agentview_segmentation_element"][::-1], env.env.sim.model)

                    rgb224 = np.asarray(Image.fromarray(rgb128).resize((224, 224), Image.BILINEAR), dtype=np.uint8)
                    dep64 = _downsample_box(dep128, GT_SIZE).astype(np.float32)
                    msk64 = (_downsample_box(seg128.astype(np.float32), GT_SIZE) >= 0.5).astype(np.uint8)

                    rgbs.append(rgb224)
                    deps.append(dep64)
                    masks.append(msk64)
                    task_ids.append(int(tid))
            env.close()
        return {
            "rgb": np.stack(rgbs, axis=0),
            "depth": np.stack(deps, axis=0),
            "mask": np.stack(masks, axis=0),
            "tid": np.asarray(task_ids, dtype=np.int32),
        }

    print("[PR45-A] Rendering ID Train (5 rooms x 10 inits x 8 poses = 400 frames)...", flush=True)
    tr = _collect_split(bm_goal, ID_GOAL_TIDS, tuple(range(0, 10)), n_poses=8)
    print("[PR45-A] Rendering ID Held-Out Val (5 rooms x 5 disjoint inits x 8 poses = 200 frames)...", flush=True)
    va_id = _collect_split(bm_goal, ID_GOAL_TIDS, tuple(range(20, 25)), n_poses=8)
    print("[PR45-A] Rendering Unfamiliar Untouched Rooms (6 tasks / 5 rooms x 5 inits x 8 poses = 240 frames)...", flush=True)
    va_ood = _collect_split(bm_90, UNFAMILIAR_90_TIDS, tuple(range(0, 5)), n_poses=8)

    np.savez_compressed(
        DENSE_PACK_PATH,
        tr_rgb=tr["rgb"], tr_depth=tr["depth"], tr_mask=tr["mask"], tr_tid=tr["tid"],
        id_rgb=va_id["rgb"], id_depth=va_id["depth"], id_mask=va_id["mask"], id_tid=va_id["tid"],
        ood_rgb=va_ood["rgb"], ood_depth=va_ood["depth"], ood_mask=va_ood["mask"], ood_tid=va_ood["tid"],
    )
    print(
        f"[PR45-A] Saved {DENSE_PACK_PATH} ({time.time()-t0:.1f}s) | "
        f"tr={len(tr['rgb'])} (manip={tr['mask'].mean():.3f}), "
        f"id={len(va_id['rgb'])} (manip={va_id['mask'].mean():.3f}), "
        f"ood={len(va_ood['rgb'])} (manip={va_ood['mask'].mean():.3f})",
        flush=True,
    )


def _auroc_binary(y_true: np.ndarray, y_score: np.ndarray) -> float:
    y = np.asarray(y_true, dtype=int).ravel()
    s = np.asarray(y_score, dtype=np.float64).ravel()
    n1 = int(np.sum(y == 1))
    n0 = int(np.sum(y == 0))
    if n1 == 0 or n0 == 0:
        return 0.5
    order = np.argsort(s)
    ranks = np.empty_like(order, dtype=np.float64)
    i = 0
    n = len(s)
    while i < n:
        j = i
        while j + 1 < n and s[order[j + 1]] == s[order[i]]:
            j += 1
        ranks[order[i:j + 1]] = 0.5 * (i + j) + 1.0
        i = j + 1
    return float((float(np.sum(ranks[y == 1])) - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def _fit_eval_dense_probes(
    F_tr: np.ndarray,
    D_tr: np.ndarray,
    M_tr: np.ndarray,
    F_id: np.ndarray,
    D_id: np.ndarray,
    M_id: np.ndarray,
    F_ood: np.ndarray,
    D_ood: np.ndarray,
    M_ood: np.ndarray,
    seed: int,
) -> Dict[str, Any]:
    """Fit shared per-pixel linear probes on frozen (N, 16, 16, D) spatial tokens and evaluate on 64x64 GT."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    rng = np.random.default_rng(seed + 45000)
    perm = rng.permutation(len(F_tr))
    feat_dim = int(F_tr.shape[-1])
    out: Dict[str, Any] = {}

    # Downsample train GT from 64x64 -> 16x16 for exact patch-aligned supervision
    D_tr_16 = np.stack([_downsample_box(d, GRID_SIZE) for d in D_tr], axis=0)
    M_tr_16 = np.stack([(_downsample_box(m.astype(np.float32), GRID_SIZE) >= 0.5).astype(np.float32) for m in M_tr], axis=0)

    def _upsample_64(grid16: np.ndarray) -> np.ndarray:
        t = torch.from_numpy(grid16.astype(np.float32)).unsqueeze(1)  # (N, 1, 16, 16)
        up = F.interpolate(t, size=(GT_SIZE, GT_SIZE), mode="bilinear", align_corners=False)
        return up.squeeze(1).numpy()

    def _eval_split(F_ev: np.ndarray, D_ev: np.ndarray, M_ev: np.ndarray, mu, sd, W_dep, xm_dep, ym_dep, seg_lin, store_vecs: bool) -> Dict[str, Any]:
        N_ev = len(F_ev)
        Xv = ((F_ev.reshape(-1, feat_dim).astype(np.float64) - mu) / sd)

        # 1) Metric depth delta_1 and RMSE (cm)
        pred_log_16 = ((Xv - xm_dep) @ W_dep + ym_dep).reshape(N_ev, GRID_SIZE, GRID_SIZE)
        pred_d_64 = np.clip(np.exp(_upsample_64(pred_log_16)), 0.05, 10.0)
        gt_d = np.clip(D_ev.astype(np.float64), 0.05, 10.0)
        ratio = np.maximum(pred_d_64 / gt_d, gt_d / pred_d_64)
        d1_per_frame = (ratio < 1.25).mean(axis=(1, 2))
        d2_per_frame = (ratio < (1.25 ** 2)).mean(axis=(1, 2))
        rmse_cm_per_frame = np.sqrt(np.mean((pred_d_64 - gt_d) ** 2, axis=(1, 2))) * 100.0

        # 2) Manipulable-object segmentation (foreground IoU, 2-class mIoU, pixel AUROC)
        with torch.no_grad():
            dev = next(seg_lin.parameters()).device
            logits_16 = seg_lin(torch.tensor(Xv, dtype=torch.float32, device=dev)).squeeze(-1).cpu().numpy().reshape(N_ev, GRID_SIZE, GRID_SIZE)
        prob_64 = 1.0 / (1.0 + np.exp(-np.clip(_upsample_64(logits_16), -20.0, 20.0)))
        pred_m = (prob_64 >= 0.5).astype(np.uint8)
        gt_m = M_ev.astype(np.uint8)

        fg_ious, bg_ious, mious = [], [], []
        for i in range(N_ev):
            inter_fg = int(np.sum((pred_m[i] == 1) & (gt_m[i] == 1)))
            union_fg = int(np.sum((pred_m[i] == 1) | (gt_m[i] == 1)))
            inter_bg = int(np.sum((pred_m[i] == 0) & (gt_m[i] == 0)))
            union_bg = int(np.sum((pred_m[i] == 0) | (gt_m[i] == 0)))
            iou_fg = inter_fg / union_fg if union_fg > 0 else 1.0
            iou_bg = inter_bg / union_bg if union_bg > 0 else 1.0
            fg_ious.append(iou_fg)
            bg_ious.append(iou_bg)
            mious.append(0.5 * (iou_fg + iou_bg))

        # Dataset-level pooled IoU (standard segmentation benchmark mIoU)
        tot_inter_fg = int(np.sum((pred_m == 1) & (gt_m == 1)))
        tot_union_fg = int(np.sum((pred_m == 1) | (gt_m == 1)))
        tot_inter_bg = int(np.sum((pred_m == 0) & (gt_m == 0)))
        tot_union_bg = int(np.sum((pred_m == 0) | (gt_m == 0)))
        pooled_fg_iou = tot_inter_fg / max(1, tot_union_fg)
        pooled_bg_iou = tot_inter_bg / max(1, tot_union_bg)
        pooled_miou = 0.5 * (pooled_fg_iou + pooled_bg_iou)

        # Subsample 20,000 pixels deterministically for fast exact AUROC
        r_auc = np.random.default_rng(seed + 777)
        flat_gt = gt_m.ravel()
        flat_pr = prob_64.ravel()
        sub = r_auc.choice(len(flat_gt), size=min(25000, len(flat_gt)), replace=False)
        px_auroc = _auroc_binary(flat_gt[sub], flat_pr[sub])

        res: Dict[str, Any] = {
            "depth_delta1": round(float(np.mean(d1_per_frame)), 6),
            "depth_delta2": round(float(np.mean(d2_per_frame)), 6),
            "depth_rmse_cm": round(float(np.mean(rmse_cm_per_frame)), 4),
            "seg_fg_iou_pooled": round(float(pooled_fg_iou), 6),
            "seg_miou_pooled": round(float(pooled_miou), 6),
            "seg_fg_iou_frame_mean": round(float(np.mean(fg_ious)), 6),
            "seg_miou_frame_mean": round(float(np.mean(mious)), 6),
            "seg_px_auroc": round(float(px_auroc), 6),
        }
        if store_vecs:
            res["depth_delta1_vec"] = [round(float(x), 5) for x in d1_per_frame]
            res["seg_miou_vec"] = [round(float(x), 5) for x in mious]
            res["seg_fg_iou_vec"] = [round(float(x), 5) for x in fg_ious]
        return res

    for frac in PROBE_FRACS:
        n_sub = max(20, int(round(len(F_tr) * frac)))
        idx = perm[:n_sub]
        X_raw = F_tr[idx].reshape(-1, feat_dim).astype(np.float64)
        mu = X_raw.mean(axis=0, keepdims=True)
        sd = X_raw.std(axis=0, keepdims=True)
        sd = np.where(sd < 1e-6, 1.0, sd)
        Xs = (X_raw - mu) / sd

        # Closed-form float64 Ridge for log(depth)
        y_logd = np.log(np.clip(D_tr_16[idx].reshape(-1, 1).astype(np.float64), 0.05, 10.0))
        xm_dep = Xs.mean(axis=0, keepdims=True)
        ym_dep = y_logd.mean(axis=0, keepdims=True)
        Xc = Xs - xm_dep
        Yc = y_logd - ym_dep
        # Regularize proportionally to number of spatial tokens
        alpha_dep = 0.02 * len(Xc)
        A = Xc.T @ Xc + alpha_dep * np.eye(feat_dim, dtype=np.float64)
        W_dep = np.linalg.solve(A, Xc.T @ Yc)

        # Balanced L2-regularized logistic regression for manipulable-object segmentation (PyTorch LBFGS on GPU)
        y_seg = M_tr_16[idx].reshape(-1).astype(np.float32)
        pos_frac = float(np.clip(y_seg.mean(), 0.01, 0.99))
        pos_w = min(6.0, (1.0 - pos_frac) / pos_frac)
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        torch.manual_seed(seed)
        Xt_s = torch.tensor(Xs, dtype=torch.float32, device=dev)
        yt_s = torch.tensor(y_seg, dtype=torch.float32, device=dev)
        pw_t = torch.tensor(pos_w, dtype=torch.float32, device=dev)
        seg_lin = nn.Linear(feat_dim, 1).to(dev)
        nn.init.zeros_(seg_lin.weight)
        nn.init.zeros_(seg_lin.bias)
        reg = 1e-3
        opt = torch.optim.LBFGS(seg_lin.parameters(), lr=1.0, max_iter=80, line_search_fn="strong_wolfe")

        def _closure():
            opt.zero_grad()
            logits = seg_lin(Xt_s).squeeze(-1)
            loss = F.binary_cross_entropy_with_logits(logits, yt_s, pos_weight=pw_t)
            loss = loss + 0.5 * reg * (seg_lin.weight ** 2).sum()
            loss.backward()
            return loss

        opt.step(_closure)

        tag = f"f{int(round(frac * 100))}"
        store_vecs = (frac == 1.00)
        out[tag] = {
            "n_train_frames": int(n_sub),
            "id_val": _eval_split(F_id, D_id, M_id, mu, sd, W_dep, xm_dep, ym_dep, seg_lin, store_vecs),
            "unfamiliar_ood": _eval_split(F_ood, D_ood, M_ood, mu, sd, W_dep, xm_dep, ym_dep, seg_lin, store_vecs),
        }
    return out


def _extract_dinov2_spatial(encoder_name: str, seed: int, pack: Dict[str, np.ndarray]) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    import torch
    import torch.nn.functional as F
    from transformers import AutoModel
    from revival_r44_a_embodied_vision_probes import _resolve_dinov2_small

    dino_path = _resolve_dinov2_small()
    backbone = AutoModel.from_pretrained(dino_path, local_files_only=True).to("cuda")
    n_params = sum(p.numel() for p in backbone.parameters())

    if encoder_name == "bottom_action_dinov2_small":
        ckpt_p = REPO / "results" / "revival" / "r44_a_embodied_vision_probes" / f"bottom_dinov2_s{seed}.pt"
        assert ckpt_p.exists(), f"Missing PR44-A bottom DINOv2 checkpoint {ckpt_p}"
        sd = torch.load(ckpt_p, map_location="cpu", weights_only=True)
        backbone.load_state_dict(sd["backbone"], strict=True)
        print(f"  [PR45-A] Loaded exact PR44-A action-tuned DINOv2 checkpoint {ckpt_p}", flush=True)

    backbone.eval()
    mean = torch.tensor([0.485, 0.456, 0.406], device="cuda").view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device="cuda").view(1, 3, 1, 1)

    def _run_imgs(imgs_np: np.ndarray) -> np.ndarray:
        outs = []
        with torch.no_grad():
            for i in range(0, len(imgs_np), 64):
                x = torch.from_numpy(imgs_np[i:i + 64]).to("cuda", dtype=torch.float32).permute(0, 3, 1, 2) / 255.0
                x = (x - mean) / std
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    h = backbone(pixel_values=x).last_hidden_state[:, 1:, :]  # (B, 256, 384)
                b, n_tok, d = h.shape
                side = int(round(math.sqrt(n_tok)))
                assert side * side == n_tok, f"Unexpected DINOv2 token count {n_tok}"
                h_grid = h.float().view(b, side, side, d).permute(0, 3, 1, 2)  # (B, D, S, S)
                if side != GRID_SIZE:
                    h_grid = F.interpolate(h_grid, size=(GRID_SIZE, GRID_SIZE), mode="bilinear", align_corners=False)
                outs.append(h_grid.permute(0, 2, 3, 1).cpu().numpy())
        return np.concatenate(outs, axis=0)

    F_tr = _run_imgs(pack["tr_rgb"])
    F_id = _run_imgs(pack["id_rgb"])
    F_ood = _run_imgs(pack["ood_rgb"])
    del backbone
    torch.cuda.empty_cache()
    return F_tr, F_id, F_ood, int(n_params)


def _extract_qwen_spatial(encoder_name: str, seed: int, pack: Dict[str, np.ndarray], steps: int = 1500, batch_size: int = 8, lr_vlm: float = 3e-4) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from PIL import Image
    from transformers import AutoModelForImageTextToText, AutoProcessor
    from revival_r37_a_real_causal_coupling import LIBERO_GOAL_SLUGS, _resolve_hf_snapshot, _wrap_qwen35_lora
    from revival_r38_a_vision_closedloop_factorial import CHUNK_H, PACK_PATH

    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)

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

    # Exact same L1 motor training recipe as PR44-A (same seed, same dataset, same 1500 steps!)
    if encoder_name in ("l1_frozen_merger_qwen35_4b", "l1_unfrozen_merger_qwen35_4b"):
        motor_npz = np.load(PACK_PATH, allow_pickle=True)
        tr_imgs, tr_chunks, tr_tids = motor_npz["tr_imgs"], motor_npz["tr_chunks"], motor_npz["tr_tids"]
        q01, span = motor_npz["q01"], motor_npz["span"]
        slugs = [str(s) for s in motor_npz["slugs"]]
        tr_n = np.clip(2.0 * (tr_chunks - q01) / span - 1.0, -1.0, 1.0).astype(np.float32)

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
        n_tr = len(tr_imgs)
        losses = []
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
                print(f"  [PR45-A {encoder_name} s={seed}] step {st+1}/{steps} l1={np.mean(losses[-100:]):.4f}", flush=True)

    model.eval()
    img_tok_id = getattr(model.config, "image_token_id", None)
    if img_tok_id is None:
        img_tok_id = proc.tokenizer.convert_tokens_to_ids("<|image_pad|>")
    merge_sz = int(getattr(model.config.vision_config, "spatial_merge_size", 2))
    NEUTRAL = "Observe the tabletop manipulation scene."

    def _run_imgs(imgs_np: np.ndarray) -> np.ndarray:
        outs = []
        with torch.no_grad():
            for i in range(0, len(imgs_np), 16):
                ims_b = [Image.fromarray(im) for im in imgs_np[i:i + 16]]
                inp = _encode_prompts(ims_b, [NEUTRAL] * len(ims_b))
                out = model(**inp, output_hidden_states=True, use_cache=False)
                h_last = out.hidden_states[-1]  # (B, L, D)
                input_ids = inp["input_ids"]
                g_thw = inp["image_grid_thw"]  # (B, 3)
                for bi in range(len(ims_b)):
                    vis_mask = (input_ids[bi] == img_tok_id)
                    h_vis = h_last[bi][vis_mask].float()  # (H_p*W_p, D)
                    hp = int(g_thw[bi, 1].item()) // merge_sz
                    wp = int(g_thw[bi, 2].item()) // merge_sz
                    assert hp * wp == h_vis.shape[0], f"Grid mismatch {hp}x{wp} vs {h_vis.shape[0]}"
                    hg = h_vis.view(1, hp, wp, -1).permute(0, 3, 1, 2)  # (1, D, Hp, Wp)
                    hg = F.interpolate(hg, size=(GRID_SIZE, GRID_SIZE), mode="bilinear", align_corners=False)
                    outs.append(hg.squeeze(0).permute(1, 2, 0).cpu().numpy())
        return np.stack(outs, axis=0)

    F_tr = _run_imgs(pack["tr_rgb"])
    F_id = _run_imgs(pack["id_rgb"])
    F_ood = _run_imgs(pack["ood_rgb"])
    del model
    torch.cuda.empty_cache()
    return F_tr, F_id, F_ood, int(n_params)


def run_seed(seed: int) -> None:
    assert seed in SEEDS, f"Unknown seed {seed}"
    out_p = OUT_DIR / f"seed_{seed}.json"
    if out_p.exists():
        print(f"[PR45-A] Skip existing {out_p}", flush=True)
        return
    assert DENSE_PACK_PATH.exists(), f"Run --stage render_pack first ({DENSE_PACK_PATH})"

    t0 = time.time()
    p_npz = np.load(DENSE_PACK_PATH)
    pack = {k: p_npz[k] for k in p_npz.files}
    results: Dict[str, Any] = {}

    for enc in ENCODERS:
        te = time.time()
        print(f"\n=== [PR45-A] seed={seed} encoder={enc} ===", flush=True)
        if "dinov2" in enc:
            F_tr, F_id, F_ood, n_params = _extract_dinov2_spatial(enc, seed, pack)
        else:
            F_tr, F_id, F_ood, n_params = _extract_qwen_spatial(enc, seed, pack)
        probes = _fit_eval_dense_probes(
            F_tr, pack["tr_depth"], pack["tr_mask"],
            F_id, pack["id_depth"], pack["id_mask"],
            F_ood, pack["ood_depth"], pack["ood_mask"],
            seed=seed,
        )
        results[enc] = {
            "encoder": enc,
            "seed": seed,
            "n_encoder_params": int(n_params),
            "feat_dim": int(F_tr.shape[-1]),
            "probes": probes,
            "elapsed_sec": round(time.time() - te, 1),
        }
        p100_id = probes["f100"]["id_val"]
        p100_ood = probes["f100"]["unfamiliar_ood"]
        print(
            f"  [DONE] {enc}: ID d1={p100_id['depth_delta1']:.3f} rmse={p100_id['depth_rmse_cm']:.1f}cm mIoU={p100_id['seg_miou_pooled']:.3f} (fg={p100_id['seg_fg_iou_pooled']:.3f}) | "
            f"OOD d1={p100_ood['depth_delta1']:.3f} rmse={p100_ood['depth_rmse_cm']:.1f}cm mIoU={p100_ood['seg_miou_pooled']:.3f} (fg={p100_ood['seg_fg_iou_pooled']:.3f})",
            flush=True,
        )

    payload = {
        "seed": seed,
        "hostname": socket.gethostname(),
        "n_train": int(len(pack["tr_rgb"])),
        "n_id_val": int(len(pack["id_rgb"])),
        "n_unfamiliar_ood": int(len(pack["ood_rgb"])),
        "results": results,
        "script_sha256": SCRIPT_SHA256,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    tmp = out_p.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2))
    os.replace(tmp, out_p)
    print(f"[PR45-A SEED {seed} COMPLETE] {out_p} ({time.time()-t0:.1f}s)", flush=True)


def run_summarize() -> None:
    from scipy.stats import ttest_rel

    rows = []
    for s in SEEDS:
        p = OUT_DIR / f"seed_{s}.json"
        assert p.exists(), f"Missing {p}"
        rows.append(json.loads(p.read_text()))

    agg: Dict[str, Any] = {}
    metrics = ("depth_delta1", "depth_delta2", "depth_rmse_cm", "seg_fg_iou_pooled", "seg_miou_pooled", "seg_fg_iou_frame_mean", "seg_miou_frame_mean", "seg_px_auroc")
    for enc in ENCODERS:
        agg[enc] = {"n_encoder_params": rows[0]["results"][enc]["n_encoder_params"], "by_frac": {}}
        for frac in PROBE_FRACS:
            tag = f"f{int(round(frac * 100))}"
            agg[enc]["by_frac"][tag] = {}
            for split in ("id_val", "unfamiliar_ood"):
                agg[enc]["by_frac"][tag][split] = {
                    m: round(float(np.mean([r["results"][enc]["probes"][tag][split][m] for r in rows])), 5)
                    for m in metrics
                }
                agg[enc]["by_frac"][tag][split]["depth_delta1_sd"] = round(float(np.std([r["results"][enc]["probes"][tag][split]["depth_delta1"] for r in rows], ddof=1)), 5)
                agg[enc]["by_frac"][tag][split]["seg_miou_pooled_sd"] = round(float(np.std([r["results"][enc]["probes"][tag][split]["seg_miou_pooled"] for r in rows], ddof=1)), 5)

    def _pair_test(enc_a: str, enc_b: str, split: str, metric: str, vec_key: str, alt: str) -> Dict[str, Any]:
        sa = [float(r["results"][enc_a]["probes"]["f100"][split][metric]) for r in rows]
        sb = [float(r["results"][enc_b]["probes"]["f100"][split][metric]) for r in rows]
        va = np.concatenate([r["results"][enc_a]["probes"]["f100"][split][vec_key] for r in rows])
        vb = np.concatenate([r["results"][enc_b]["probes"]["f100"][split][vec_key] for r in rows])
        ts = ttest_rel(sa, sb, alternative=alt)
        tf = ttest_rel(va, vb, alternative=alt)
        return {
            "a_mean": round(float(np.mean(sa)), 5),
            "b_mean": round(float(np.mean(sb)), 5),
            "diff": round(float(np.mean(sa) - np.mean(sb)), 5),
            "seed_t": round(float(ts.statistic), 4) if np.isfinite(ts.statistic) else None,
            "seed_p": float(ts.pvalue) if np.isfinite(ts.pvalue) else 1.0,
            "frame_n": int(len(va)),
            "frame_t": round(float(tf.statistic), 4) if np.isfinite(tf.statistic) else None,
            "frame_p": float(tf.pvalue) if np.isfinite(tf.pvalue) else 1.0,
        }

    tests = {
        "H_R45A_1_frozen_dino_gt_frozen_qwen_ood_depth_d1": _pair_test("frozen_dinov2_small", "frozen_qwen35_4b", "unfamiliar_ood", "depth_delta1", "depth_delta1_vec", "greater"),
        "H_R45A_2_frozen_dino_gt_frozen_qwen_ood_seg_miou": _pair_test("frozen_dinov2_small", "frozen_qwen35_4b", "unfamiliar_ood", "seg_miou_frame_mean", "seg_miou_vec", "greater"),
        "H_R45A_3_action_dino_vs_frozen_dino_ood_depth_d1_2s": _pair_test("bottom_action_dinov2_small", "frozen_dinov2_small", "unfamiliar_ood", "depth_delta1", "depth_delta1_vec", "two-sided"),
        "H_R45A_4_action_dino_gt_unfrozen_l1_ood_depth_d1": _pair_test("bottom_action_dinov2_small", "l1_unfrozen_merger_qwen35_4b", "unfamiliar_ood", "depth_delta1", "depth_delta1_vec", "greater"),
    }

    summary = {
        "experiment": "PR45-A_dense_embodied_probes",
        "seeds": list(SEEDS),
        "n_train": rows[0]["n_train"],
        "n_id_val": rows[0]["n_id_val"],
        "n_unfamiliar_ood": rows[0]["n_unfamiliar_ood"],
        "encoders": agg,
        "registered_tests": tests,
        "script_sha256": SCRIPT_SHA256,
    }
    out_p = OUT_DIR / "pr45_a_summary.json"
    out_p.write_text(json.dumps(summary, indent=2))
    print(f"\n=== PR45-A SUMMARY SAVED: {out_p} ===")
    for enc in ENCODERS:
        oid = agg[enc]["by_frac"]["f100"]["id_val"]
        ood = agg[enc]["by_frac"]["f100"]["unfamiliar_ood"]
        ood10 = agg[enc]["by_frac"]["f10"]["unfamiliar_ood"]
        print(
            f"  {enc:30s} | ID d1={oid['depth_delta1']*100:5.1f}% mIoU={oid['seg_miou_pooled']*100:5.1f}% (fg={oid['seg_fg_iou_pooled']*100:4.1f}%) | "
            f"OOD(100%) d1={ood['depth_delta1']*100:5.1f}% rmse={ood['depth_rmse_cm']:4.1f}cm mIoU={ood['seg_miou_pooled']*100:5.1f}% (fg={ood['seg_fg_iou_pooled']*100:4.1f}%, auc={ood['seg_px_auroc']:.3f}) | "
            f"OOD(10%) d1={ood10['depth_delta1']*100:5.1f}% mIoU={ood10['seg_miou_pooled']*100:5.1f}%"
        )
    print("\nRegistered Family 56:")
    for k, v in tests.items():
        print(f"  {k}: {v['b_mean']:.4f} -> {v['a_mean']:.4f} (diff={v['diff']:+.4f}, seed_p={v['seed_p']:.5g}, frame_p={v['frame_p']:.5g})")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["render_pack", "run_seed", "summarize"])
    ap.add_argument("--seed", type=int, default=11)
    args = ap.parse_args()
    if args.stage == "render_pack":
        run_render_pack()
    elif args.stage == "run_seed":
        run_seed(args.seed)
    elif args.stage == "summarize":
        run_summarize()


if __name__ == "__main__":
    main()
