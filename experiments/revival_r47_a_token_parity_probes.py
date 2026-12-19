"""PR47-A: Exact Token-Parity & Pixel+Token-Parity Embodied Vision Probes
(With Cluster-Robust Scene/Task/Room Inference and Full Pooled + Foreground IoU Reporting).

Directly resolves every fairness & statistical-unit critique of dense cross-encoder probing:
  1. Exact 16x16 Native Token Parity (256 spatial tokens, ZERO interpolation on either encoder):
       - frozen_dinov2_small_16x16:   224x224, patch 14 -> native 16x16 = 256 tokens (22.1M)
       - frozen_qwen35_512_vis_merger / llm_vis: 512x512, patch 16 x merge 2 (stride 32) -> native 16x16 = 256 tokens (4.54B)
       - bottom_action_dinov2_small_16x16: 3 independent training seeds {11, 22, 33}, native 16x16
  2. Exact 8x8 Pixel + Token Parity (224x224 input, 64 spatial tokens, ZERO upsampling before probe):
       - frozen_dinov2_small_8x8:     224x224 -> avg_pool2d(2, 2) = 8x8 = 64 tokens
       - frozen_qwen35_224_vis_merger / llm_vis: 224x224 -> native 8x8 = 64 merged tokens
  3. Independent nested-CV tuning of Ridge alpha in {1e-2..1e4} and LogReg C in {0.01..10} per encoder on train ONLY.
  4. Full metric transparency: Depth delta_1, Depth RMSE (cm), Frame-mean mIoU, Pooled mIoU, AND Foreground (manipulable-object) IoU.
  5. Cluster-robust inference eliminating pseudo-replication:
       - Primary statistical unit: N_scene = 30 independent scenes (6 tasks x 5 distinct initial layouts, 8 poses averaged per scene; df=29).
       - Sensitivity checks reported alongside: N_task = 6 tasks (df=5) and N_room = 5 distinct rooms (df=4; tasks 48 & 49 share one room).

Registered Family 60 (m=6, all 2-sided; primary unit = N_scene=30 independent scenes, except H-R47A-6 at 3 seeds df=2):
  H-R47A-1 [2-sided, N_scene=30]: frozen_dinov2_small_16x16 vs best frozen_qwen35_512 readout on OOD Depth delta_1 (16x16 token parity)
  H-R47A-2 [2-sided, N_scene=30]: frozen_dinov2_small_16x16 vs best frozen_qwen35_512 readout on OOD Foreground IoU (16x16 token parity)
  H-R47A-3 [2-sided, N_scene=30]: frozen_dinov2_small_8x8   vs best frozen_qwen35_224 readout on OOD Depth delta_1 (8x8 pixel+token parity)
  H-R47A-4 [2-sided, N_scene=30]: frozen_dinov2_small_8x8   vs best frozen_qwen35_224 readout on OOD Foreground IoU (8x8 pixel+token parity)
  H-R47A-5 [2-sided, N_scene=30]: best frozen_qwen35_512 (16x16) vs best frozen_qwen35_224 (8x8) on OOD Depth delta_1 (grid-density effect)
  H-R47A-6 [2-sided, 3 seeds df=2]: bottom_action_dinov2_small_16x16 vs frozen_dinov2_small_16x16 on OOD Depth delta_1
"""
from __future__ import annotations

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
from revival_r45_a_dense_embodied_probes import DENSE_PACK_PATH, GT_SIZE  # noqa: E402
from revival_r46_a_fair_cv_probes import _cv_logreg_fit_predict, _cv_ridge_fit_predict  # noqa: E402

OUT_DIR = REPO / "results" / "revival" / "r47_a_token_parity_probes"
OUT_DIR.mkdir(parents=True, exist_ok=True)

SEEDS = (11, 22, 33)
POSES_PER_SCENE = 8
# Room ID mapping for UNFAMILIAR_90_TIDS = (9, 19, 36, 48, 49, 84) across 5 distinct rooms (48 & 49 share Kitchen Scene 10)
ROOM_BY_TID = {9: 0, 19: 1, 36: 2, 48: 3, 49: 3, 84: 4}


def _adaptive_pool_2d_np(arr: np.ndarray, out_hw: int) -> np.ndarray:
    import torch
    import torch.nn.functional as F

    t = torch.from_numpy(arr.astype(np.float32)).unsqueeze(1)
    y = F.adaptive_avg_pool2d(t, (out_hw, out_hw)).squeeze(1).numpy()
    return y


def _paired_t_2sided(a: np.ndarray, b: np.ndarray) -> Dict[str, Any]:
    from scipy import stats

    da = np.asarray(a, dtype=np.float64)
    db = np.asarray(b, dtype=np.float64)
    diff = da - db
    n = int(len(diff))
    t_stat, p_val = stats.ttest_rel(da, db)
    if math.isnan(float(p_val)):
        t_stat, p_val = 0.0, 1.0
    return {
        "n": n,
        "df": n - 1,
        "mean_a": round(float(np.mean(da)), 5),
        "mean_b": round(float(np.mean(db)), 5),
        "diff": round(float(np.mean(diff)), 5),
        "sd_diff": round(float(np.std(diff, ddof=1)) if n > 1 else 0.0, 5),
        "t": round(float(t_stat), 4),
        "p_2sided": float(p_val),
    }


def _aggregate_clusters(vec: np.ndarray, ood_tid: np.ndarray) -> Dict[str, np.ndarray]:
    """Aggregate N=240 OOD frames into N_scene=30 independent scenes, N_task=6 tasks, N_room=5 rooms."""
    v = np.asarray(vec, dtype=np.float64)
    assert len(v) == 240, f"Expected 240 OOD frames, got {len(v)}"
    # Exact scene ordering from revival_r45_a_dense_embodied_probes.py: 6 tasks x 5 starts x 8 poses
    scenes = v.reshape(30, POSES_PER_SCENE).mean(axis=1)
    tids_unique = sorted(set(int(x) for x in ood_tid.tolist()))
    tasks = np.array([float(v[ood_tid == t].mean()) for t in tids_unique], dtype=np.float64)
    rooms = []
    for r in sorted(set(ROOM_BY_TID.values())):
        mask = np.array([ROOM_BY_TID[int(t)] == r for t in ood_tid], dtype=bool)
        rooms.append(float(v[mask].mean()))
    return {"scene30": scenes, "task6": tasks, "room5": np.array(rooms, dtype=np.float64)}


def _eval_dense_native(
    F_tr: np.ndarray,
    D_tr: np.ndarray,
    M_tr: np.ndarray,
    F_id: np.ndarray,
    D_id: np.ndarray,
    M_id: np.ndarray,
    F_ood: np.ndarray,
    D_ood: np.ndarray,
    M_ood: np.ndarray,
    ood_tid: np.ndarray,
    seed: int,
) -> Dict[str, Any]:
    """Fit nested-CV Ridge (log-depth) and LogReg (manipulable mask) at the encoder's NATIVE grid size GxG."""
    import torch
    import torch.nn.functional as F

    g = int(F_tr.shape[1])
    assert F_tr.shape[2] == g, f"Non-square grid {F_tr.shape}"
    d = int(F_tr.shape[-1])

    D_tr_g = _adaptive_pool_2d_np(D_tr, g)
    M_tr_g = (_adaptive_pool_2d_np(M_tr.astype(np.float32), g) >= 0.5).astype(np.float32)

    X_tr = F_tr.reshape(-1, d)
    y_logd = np.log(np.clip(D_tr_g.reshape(-1, 1), 0.05, 10.0))
    y_seg = M_tr_g.reshape(-1)
    pos_frac = float(np.clip(y_seg.mean(), 0.01, 0.99))
    pos_w = min(6.0, (1.0 - pos_frac) / pos_frac)

    rng = np.random.default_rng(seed + 47100)
    sub_n = min(25600, len(X_tr))
    sub_idx = rng.choice(len(X_tr), size=sub_n, replace=False)

    X_eval_all = np.concatenate([F_id.reshape(-1, d), F_ood.reshape(-1, d)], axis=0)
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

    def _up64(arr_g: np.ndarray) -> np.ndarray:
        t = torch.from_numpy(arr_g.astype(np.float32)).unsqueeze(1)
        return F.interpolate(t, size=(GT_SIZE, GT_SIZE), mode="bilinear", align_corners=False).squeeze(1).numpy()

    def _score_split(ld_g, lg_g, D_gt, M_gt, compute_clusters: bool = False) -> Dict[str, Any]:
        pred_d = np.clip(np.exp(_up64(ld_g)), 0.05, 10.0)
        gt_d = np.clip(D_gt.astype(np.float64), 0.05, 10.0)
        ratio = np.maximum(pred_d / gt_d, gt_d / pred_d)
        d1_vec = (ratio < 1.25).mean(axis=(1, 2))
        rmse_vec = np.sqrt(np.mean((pred_d - gt_d) ** 2, axis=(1, 2))) * 100.0

        prob = 1.0 / (1.0 + np.exp(-np.clip(_up64(lg_g), -20.0, 20.0)))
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
            "depth_delta1": round(float(np.mean(d1_vec)), 5),
            "depth_rmse_cm": round(float(np.mean(rmse_vec)), 3),
            "seg_fg_iou_pooled": round(float(p_fg), 5),
            "seg_fg_iou_frame_mean": round(float(np.mean(fg_ious)), 5),
            "seg_miou_pooled": round(float(p_miou), 5),
            "seg_miou_frame_mean": round(float(np.mean(mious)), 5),
        }
        if compute_clusters:
            # Also compute scene-pooled foreground IoU (pooling pixels across the 8 poses of each scene)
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

    return {
        "grid_hw": g,
        "feature_dim": d,
        "best_alpha_depth": best_a,
        "best_c_seg": best_c,
        "id_val": _score_split(logd_id, seg_id, D_id, M_id, compute_clusters=False),
        "unfamiliar_ood": _score_split(logd_ood, seg_ood, D_ood, M_ood, compute_clusters=True),
    }


def _extract_dinov2_grids(encoder_name: str, seed: int, dense_pack) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return both native 16x16 AND adaptive-pooled 7x7 token grids from DINOv2-Small."""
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

    def _encode(imgs_np: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        g16_list, g7_list = [], []
        with torch.no_grad():
            for i in range(0, len(imgs_np), 64):
                x = torch.from_numpy(imgs_np[i:i + 64]).to("cuda", dtype=torch.float32).permute(0, 3, 1, 2) / 255.0
                x = (x - mean) / std
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    h = backbone(pixel_values=x).last_hidden_state[:, 1:, :]
                b, nt, d = h.shape
                s = int(round(math.sqrt(nt)))
                assert s == 16, f"Expected DINOv2 16x16 grid, got {s}x{s}"
                hg = h.float().view(b, s, s, d).permute(0, 3, 1, 2)
                g16_list.append(hg.permute(0, 2, 3, 1).cpu().numpy())
                hg8 = F.adaptive_avg_pool2d(hg, (8, 8))
                g7_list.append(hg8.permute(0, 2, 3, 1).cpu().numpy())
        return np.concatenate(g16_list, axis=0), np.concatenate(g7_list, axis=0)

    tr16, tr7 = _encode(dense_pack["tr_rgb"])
    id16, id7 = _encode(dense_pack["id_rgb"])
    ood16, ood7 = _encode(dense_pack["ood_rgb"])
    del backbone
    torch.cuda.empty_cache()
    return tr16, id16, ood16, tr7, id7, ood7


def _extract_qwen_native_grids(dense_pack, img_size: int, expected_hw: int, batch_size: int):
    """Extract BOTH Qwen3.5-4B visual.merger and final-layer llm_vis at NATIVE grid size without interpolation!"""
    import torch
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

    def _encode_split(rgb_np: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        ims = [Image.fromarray(im).resize((img_size, img_size), Image.BICUBIC) for im in rgb_np]
        vis_grids, llm_grids = [], []
        with torch.no_grad():
            for i in range(0, len(ims), batch_size):
                ims_b = ims[i:i + batch_size]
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

                llm_out = model(**inp, output_hidden_states=True, use_cache=False).hidden_states[-1]
                input_ids = inp["input_ids"]

                offset = 0
                for bi in range(len(ims_b)):
                    hp = int(g_thw[bi, 1].item()) // merge_sz
                    wp = int(g_thw[bi, 2].item()) // merge_sz
                    assert hp == expected_hw and wp == expected_hw, (
                        f"Expected {expected_hw}x{expected_hw} merged grid at {img_size}px, got {hp}x{wp}"
                    )
                    nt = hp * wp
                    hv = vis_out[offset:offset + nt].float().view(hp, wp, -1).cpu().numpy()
                    offset += nt
                    vis_grids.append(hv)

                    vmask = (input_ids[bi] == img_tok_id)
                    hl = llm_out[bi][vmask].float().view(hp, wp, -1).cpu().numpy()
                    llm_grids.append(hl)
        return np.stack(vis_grids, axis=0), np.stack(llm_grids, axis=0)

    tr_v, tr_l = _encode_split(dense_pack["tr_rgb"])
    id_v, id_l = _encode_split(dense_pack["id_rgb"])
    ood_v, ood_l = _encode_split(dense_pack["ood_rgb"])
    del model
    torch.cuda.empty_cache()
    return (tr_v, id_v, ood_v), (tr_l, id_l, ood_l)


def main() -> None:
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    t0 = time.time()

    dense_pack = np.load(DENSE_PACK_PATH)
    D_tr, M_tr = dense_pack["tr_depth"], dense_pack["tr_mask"]
    D_id, M_id = dense_pack["id_depth"], dense_pack["id_mask"]
    D_ood, M_ood = dense_pack["ood_depth"], dense_pack["ood_mask"]
    ood_tid = dense_pack["ood_tid"]

    results: Dict[str, Any] = {
        "hostname": socket.gethostname(),
        "script_sha256": SCRIPT_SHA256,
        "protocol": {
            "token_parity_16x16": "DINOv2-Small @ 224x224 (patch 14 -> 16x16) vs Qwen3.5-4B @ 512x512 (patch 16 x merge 2 -> 16x16), ZERO interpolation",
            "pixel_token_parity_8x8": "DINOv2-Small @ 224x224 (avg-pooled -> 8x8) vs Qwen3.5-4B @ 224x224 (native 8x8 = 64 merged tokens), ZERO upsampling before probe",
            "n_ood_frames": 240,
            "n_ood_scenes": 30,
            "n_ood_tasks": 6,
            "n_ood_rooms": 5,
            "cluster_primary_unit": "N_scene=30 independent scenes (df=29)",
        },
        "encoders": {},
    }

    print("=== [PR47-A] 1) Qwen3.5-4B @ 512x512 (NATIVE 16x16 = 256 tokens, exact token parity!) ===", flush=True)
    (tr_v512, id_v512, ood_v512), (tr_l512, id_l512, ood_l512) = _extract_qwen_native_grids(
        dense_pack, img_size=512, expected_hw=16, batch_size=4
    )
    for name, (ftr, fid, food) in [
        ("frozen_qwen35_512_vis_merger", (tr_v512, id_v512, ood_v512)),
        ("frozen_qwen35_512_llm_vis", (tr_l512, id_l512, ood_l512)),
    ]:
        dn = _eval_dense_native(ftr, D_tr, M_tr, fid, D_id, M_id, food, D_ood, M_ood, ood_tid, seed=11)
        results["encoders"][name] = dn
        o = dn["unfamiliar_ood"]
        print(
            f"  [DONE] {name:30s} (16x16): OOD d1={o['depth_delta1']*100:.1f}% RMSE={o['depth_rmse_cm']:.1f}cm "
            f"fgIoU={o['seg_fg_iou_pooled']*100:.1f}% mIoU_pool={o['seg_miou_pooled']*100:.1f}% mIoU_fm={o['seg_miou_frame_mean']*100:.1f}%",
            flush=True,
        )

    print("=== [PR47-A] 2) Qwen3.5-4B @ 224x224 (NATIVE 8x8 = 64 tokens, exact pixel+token parity!) ===", flush=True)
    (tr_v224, id_v224, ood_v224), (tr_l224, id_l224, ood_l224) = _extract_qwen_native_grids(
        dense_pack, img_size=224, expected_hw=8, batch_size=16
    )
    for name, (ftr, fid, food) in [
        ("frozen_qwen35_224_vis_merger", (tr_v224, id_v224, ood_v224)),
        ("frozen_qwen35_224_llm_vis", (tr_l224, id_l224, ood_l224)),
    ]:
        dn = _eval_dense_native(ftr, D_tr, M_tr, fid, D_id, M_id, food, D_ood, M_ood, ood_tid, seed=11)
        results["encoders"][name] = dn
        o = dn["unfamiliar_ood"]
        print(
            f"  [DONE] {name:30s} ( 8x8 ): OOD d1={o['depth_delta1']*100:.1f}% RMSE={o['depth_rmse_cm']:.1f}cm "
            f"fgIoU={o['seg_fg_iou_pooled']*100:.1f}% mIoU_pool={o['seg_miou_pooled']*100:.1f}% mIoU_fm={o['seg_miou_frame_mean']*100:.1f}%",
            flush=True,
        )

    print("=== [PR47-A] 3) Frozen DINOv2-Small (native 16x16 AND pooled 8x8) ===", flush=True)
    d_tr16, d_id16, d_ood16, d_tr8, d_id8, d_ood8 = _extract_dinov2_grids("frozen_dinov2_small", 11, dense_pack)
    for name, (ftr, fid, food) in [
        ("frozen_dinov2_small_16x16", (d_tr16, d_id16, d_ood16)),
        ("frozen_dinov2_small_8x8", (d_tr8, d_id8, d_ood8)),
    ]:
        dn = _eval_dense_native(ftr, D_tr, M_tr, fid, D_id, M_id, food, D_ood, M_ood, ood_tid, seed=11)
        results["encoders"][name] = dn
        o = dn["unfamiliar_ood"]
        print(
            f"  [DONE] {name:30s} ({dn['grid_hw']}x{dn['grid_hw']}): OOD d1={o['depth_delta1']*100:.1f}% RMSE={o['depth_rmse_cm']:.1f}cm "
            f"fgIoU={o['seg_fg_iou_pooled']*100:.1f}% mIoU_pool={o['seg_miou_pooled']*100:.1f}% mIoU_fm={o['seg_miou_frame_mean']*100:.1f}%",
            flush=True,
        )

    print("=== [PR47-A] 4) Action-Tuned DINOv2-Small (3 seeds {11,22,33}, native 16x16) ===", flush=True)
    act_seeds = {}
    for s in SEEDS:
        a_tr16, a_id16, a_ood16, _, _, _ = _extract_dinov2_grids("bottom_action_dinov2_small", s, dense_pack)
        dn = _eval_dense_native(a_tr16, D_tr, M_tr, a_id16, D_id, M_id, a_ood16, D_ood, M_ood, ood_tid, seed=s)
        act_seeds[str(s)] = dn
        o = dn["unfamiliar_ood"]
        print(
            f"  [DONE] action_dino_16x16 s{s}: OOD d1={o['depth_delta1']*100:.1f}% RMSE={o['depth_rmse_cm']:.1f}cm fgIoU={o['seg_fg_iou_pooled']*100:.1f}%",
            flush=True,
        )
    results["bottom_action_dinov2_16x16_by_seed"] = act_seeds

    # Helper to pick strictly stronger Qwen3.5-4B readout (vis_merger vs llm_vis) per metric
    enc = results["encoders"]
    def _best_qwen(prefix: str, key: str) -> str:
        k1, k2 = f"{prefix}_vis_merger", f"{prefix}_llm_vis"
        return k1 if enc[k1]["unfamiliar_ood"][key] >= enc[k2]["unfamiliar_ood"][key] else k2

    q512_d1 = _best_qwen("frozen_qwen35_512", "depth_delta1")
    q512_fg = _best_qwen("frozen_qwen35_512", "seg_fg_iou_pooled")
    q224_d1 = _best_qwen("frozen_qwen35_224", "depth_delta1")
    q224_fg = _best_qwen("frozen_qwen35_224", "seg_fg_iou_pooled")

    fd16 = enc["frozen_dinov2_small_16x16"]["unfamiliar_ood"]
    fd8 = enc["frozen_dinov2_small_8x8"]["unfamiliar_ood"]

    def _cluster_block(a_ood: Dict[str, Any], b_ood: Dict[str, Any], metric_prefix: str) -> Dict[str, Any]:
        return {
            "scene30": _paired_t_2sided(a_ood[f"{metric_prefix}_scene30"], b_ood[f"{metric_prefix}_scene30"]),
            "task6": _paired_t_2sided(a_ood[f"{metric_prefix}_task6"], b_ood[f"{metric_prefix}_task6"]),
            "room5": _paired_t_2sided(a_ood[f"{metric_prefix}_room5"], b_ood[f"{metric_prefix}_room5"]),
        }

    act_d1_seeds = np.array([act_seeds[str(s)]["unfamiliar_ood"]["depth_delta1"] for s in SEEDS], dtype=np.float64)
    from scipy import stats
    t_h6, p_h6 = stats.ttest_1samp(act_d1_seeds - fd16["depth_delta1"], 0.0)

    fam60 = {
        "H_R47A_1_dino16_vs_qwen512_ood_d1_scene30": {
            "best_qwen_readout": q512_d1,
            **_cluster_block(fd16, enc[q512_d1]["unfamiliar_ood"], "d1"),
        },
        "H_R47A_2_dino16_vs_qwen512_ood_fgiou_scene30": {
            "best_qwen_readout": q512_fg,
            "dino_pooled_fgiou": fd16["seg_fg_iou_pooled"],
            "qwen_pooled_fgiou": enc[q512_fg]["unfamiliar_ood"]["seg_fg_iou_pooled"],
            **_cluster_block(fd16, enc[q512_fg]["unfamiliar_ood"], "fg_iou"),
        },
        "H_R47A_3_dino8_vs_qwen224_ood_d1_scene30": {
            "best_qwen_readout": q224_d1,
            **_cluster_block(fd8, enc[q224_d1]["unfamiliar_ood"], "d1"),
        },
        "H_R47A_4_dino8_vs_qwen224_ood_fgiou_scene30": {
            "best_qwen_readout": q224_fg,
            "dino_pooled_fgiou": fd8["seg_fg_iou_pooled"],
            "qwen_pooled_fgiou": enc[q224_fg]["unfamiliar_ood"]["seg_fg_iou_pooled"],
            **_cluster_block(fd8, enc[q224_fg]["unfamiliar_ood"], "fg_iou"),
        },
        "H_R47A_5_qwen512_vs_qwen224_ood_d1_scene30": {
            "q512_readout": q512_d1,
            "q224_readout": q224_d1,
            **_cluster_block(enc[q512_d1]["unfamiliar_ood"], enc[q224_d1]["unfamiliar_ood"], "d1"),
        },
        "H_R47A_6_action_dino16_vs_frozen_dino16_ood_d1_3seed": {
            "action_mean": round(float(act_d1_seeds.mean()), 5),
            "action_by_seed": [round(float(x), 5) for x in act_d1_seeds],
            "frozen_mean": fd16["depth_delta1"],
            "diff": round(float(act_d1_seeds.mean() - fd16["depth_delta1"]), 5),
            "t": round(float(t_h6), 4),
            "df": 2,
            "p_2sided": float(p_h6),
        },
    }

    # Family 60 Holm adjustment (m=6)
    keys60 = list(fam60.keys())
    raw_ps = [
        fam60[k]["scene30"]["p_2sided"] if "scene30" in fam60[k] else fam60[k]["p_2sided"]
        for k in keys60
    ]
    order = np.argsort(raw_ps)
    m = len(keys60)
    adj = [0.0] * m
    run_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, raw_ps[idx] * (m - rank))
        run_max = max(run_max, val)
        adj[idx] = run_max
    for k, rp, ap in zip(keys60, raw_ps, adj):
        fam60[k]["p_raw_primary"] = rp
        fam60[k]["p_fam_holm"] = ap

    results["family_60_tests"] = fam60
    results["elapsed_sec"] = round(time.time() - t0, 1)

    out_p = OUT_DIR / "pr47_a_summary.json"
    tmp = out_p.with_suffix(".tmp")
    tmp.write_text(json.dumps(results, indent=2))
    os.replace(tmp, out_p)

    print(f"\n=== [PR47-A COMPLETE] {out_p} ({results['elapsed_sec']}s) ===", flush=True)
    for k, v in fam60.items():
        if "scene30" in v:
            s30 = v["scene30"]
            print(f"  {k}: diff={s30['diff']:+.4f} t={s30['t']:+.2f} p_raw={v['p_raw_primary']:.4g} p_fam={v['p_fam_holm']:.4g} | task6 p={v['task6']['p_2sided']:.4g} room5 p={v['room5']['p_2sided']:.4g}", flush=True)
        else:
            print(f"  {k}: diff={v['diff']:+.4f} t={v['t']:+.2f} p_raw={v['p_raw_primary']:.4g} p_fam={v['p_fam_holm']:.4g}", flush=True)


if __name__ == "__main__":
    main()
