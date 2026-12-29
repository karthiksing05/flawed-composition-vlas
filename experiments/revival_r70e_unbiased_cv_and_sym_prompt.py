#!/usr/bin/env python3
"""
PR70-E — Strictly Unbiased Nested-CV 10-Room Verifiers + Symmetric Sec. 2.3 Latin-Square Control.

Part 1 (`--stage nested_cv`):
  Fixes the outer-fold epoch-selection optimism of R59/R60/R69 by running strict nested 5x4
  room-grouped cross-validation strictly on the 10 room- and task-disjoint LIBERO-90 pretraining
  rooms (400 frames):
    - Outer fold fk in {0..4} (2 rooms held out, 100% untouched during ALL model selection).
    - Inner 4-fold room-grouped CV over the 4 training folds (8 rooms) selects the exact
      training epoch e* in {20, 40, ..., 200} maximizing mean inner-CV AUROC.
    - Final fold model is refit on all 4 training folds for exactly e* epochs, then evaluated
      ONCE on untouched outer fold fk for strictly unbiased OOF logits, CV AUROC, ECE, and
      Platt scaling (a, b).
  Exports three unbiased 10-room checkpoints + unbiased zero-shot Platt calibration:
    - results/revival/r70_audit/multitile_10room_nested_unbiased.pt        (7 3rd-person streams + 5 scalars)
    - results/revival/r70_audit/multitile_wrist_10room_nested_unbiased.pt  (9 streams incl. active wrist + 6 scalars)
    - results/revival/r70_audit/dualview_10room_nested_unbiased.pt         (2 dual-view streams + 1 scalar)
    - results/revival/r70_audit/zs_10room_platt_unbiased.json              (OOF CV + 10-room Platt params)

Part 2 (`--stage render_latin_scenes` + `--stage sym_latin`):
  Directly resolves Round 53/54 B5 (asymmetric text-vs-image prompt & single-token argmax confound
  in Sec. 2.3):
    - Evaluates Qwen3.5-9B, Qwen3.5-4B, and Qwen2.5-VL-7B across all 12 independent LIBERO-90 tasks
      x 3 unambiguous gains {0.35, 1.00, 2.00} x 3 cyclic Latin-square orders {0, 1, 2} (108 prompts/cell)
      in BOTH image and text-only modes across 3 regimes {raw_zero_rule, rule_stated, typed_contract}:
        * Control S1 (Strictly Symmetric 3-Option A/B/C): NO D) HALT option and NO "is PRESENT"
          hint in either modality! Exact 3-way log-prob argmax over {A, B, C}.
        * Control S2 (Structured JSON Reasoning): Same symmetric 3-option A/B/C prompt with an
          explicit `reason` field (<= 45 words) generated before `choice`, eliminating the
          single-token `enable_thinking=False` argmax confound.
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
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from scipy import stats

REPO = Path("/nethome/ksingara3/flash/flawed-composition-vlas")
sys.path[:0] = [str(REPO), str(REPO / "experiments")]

OUT_DIR = REPO / "results" / "revival" / "r70_audit"
OUT_DIR.mkdir(parents=True, exist_ok=True)
LATIN_IMG_DIR = OUT_DIR / "r70e_latin_scenes"
LATIN_IMG_DIR.mkdir(parents=True, exist_ok=True)

R57_CACHE = REPO / "results" / "revival" / "r57_foveated_vf_perceiver_v2" / "qwen35_9b_foveated_cache.npz"
R59_CACHE = REPO / "results" / "revival" / "r59_existential_foveated_v3" / "qwen9b_v3_5view_384.npz"
R65_WRIST_CACHE = REPO / "results" / "revival" / "r65_mid_episode_and_wrist" / "wrist_qwen9b_feats.npz"

ALL_12_TASKS = (24, 25, 26, 27, 55, 56, 57, 59, 69, 70, 71, 72)
DOSE_INIT = 10
UNAMBIGUOUS_GAINS = (0.35, 1.00, 2.00)
OPTIMAL_CTRL_BY_GAIN = {0.35: "CTRL_B", 1.00: "CTRL_A", 2.00: "CTRL_C"}
NOMINAL_REACH_CM = 50.1
LATIN_ORDERS: Dict[int, Tuple[Tuple[str, str, float, str], ...]] = {
    0: (("A", "CTRL_A", 1.0, "nominal"), ("B", "CTRL_B", 2.5, "amplified"), ("C", "CTRL_C", 0.5, "attenuated")),
    1: (("A", "CTRL_C", 0.5, "attenuated"), ("B", "CTRL_A", 1.0, "nominal"), ("C", "CTRL_B", 2.5, "amplified")),
    2: (("A", "CTRL_B", 2.5, "amplified"), ("B", "CTRL_C", 0.5, "attenuated"), ("C", "CTRL_A", 1.0, "nominal")),
}
CANDIDATE_EPOCHS = (20, 40, 60, 80, 100, 120, 140, 160, 180, 200)


def _lse_np(x: np.ndarray, axis: int = -1) -> np.ndarray:
    m = np.max(x, axis=axis, keepdims=True)
    return np.squeeze(m + np.log(np.sum(np.exp(x - m), axis=axis, keepdims=True)), axis=axis)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))


def _ece(y: np.ndarray, p: np.ndarray, n_bins: int = 10) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        m = (p >= lo) & (p <= hi if i == n_bins - 1 else p < hi)
        if np.any(m):
            ece += float(np.mean(m)) * abs(float(np.mean(y[m])) - float(np.mean(p[m])))
    return round(float(ece), 5)


def _paired_exact(a: List[float], b: List[float]) -> Dict[str, Any]:
    xa, xb = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    diff = xa - xb
    n = len(diff)
    md = float(np.mean(diff))
    sd = float(np.std(diff, ddof=1))
    if sd < 1e-12:
        t_val = 0.0 if abs(md) < 1e-12 else float(np.sign(md) * 1e9)
        p_t = 1.0 if abs(md) < 1e-12 else 0.0
    else:
        t_val = md / (sd / math.sqrt(n))
        p_t = float(2.0 * stats.t.sf(abs(t_val), df=n - 1))
    ge = 0
    tot = 1 << n
    for mask in range(tot):
        s = sum(diff[j] if ((mask >> j) & 1) else -diff[j] for j in range(n))
        if abs(s / n) >= abs(md) - 1e-12:
            ge += 1
    return {
        "n": n, "df": n - 1,
        "mean_a": round(float(np.mean(xa)), 4),
        "mean_b": round(float(np.mean(xb)), 4),
        "diff": round(md, 4),
        "sd_diff": round(sd, 4),
        "t": round(float(t_val), 4),
        "p_t_2s": round(p_t, 6),
        "p_signflip_2s": round(ge / tot, 6),
    }


def _train_one_gate(
    S_tr: np.ndarray, Z_tr: np.ndarray, y_tr: np.ndarray,
    n_epochs: int, seed: int, device: torch.device,
) -> Tuple[Any, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    from revival_r60_unified_foveated_and_s2 import CompactRidgeGatedPerceiver

    K, n_sc = S_tr.shape[1], Z_tr.shape[1]
    ms = S_tr.mean(axis=0, keepdims=True)
    ss = np.where(S_tr.std(axis=0, keepdims=True) < 1e-6, 1.0, S_tr.std(axis=0, keepdims=True))
    mz = Z_tr.mean(axis=0, keepdims=True)
    sz = np.where(Z_tr.std(axis=0, keepdims=True) < 1e-6, 1.0, Z_tr.std(axis=0, keepdims=True))

    Sn = (S_tr - ms) / ss
    Zn = (Z_tr - mz) / sz
    ctx = np.concatenate([Sn, Zn, np.abs(Sn)], axis=-1).astype(np.float32)

    s_t = torch.tensor(Sn, dtype=torch.float32, device=device)
    c_t = torch.tensor(ctx, dtype=torch.float32, device=device)
    z_t = torch.tensor(Zn, dtype=torch.float32, device=device)
    y_t = torch.tensor(y_tr, dtype=torch.float32, device=device)

    torch.manual_seed(seed)
    np.random.seed(seed)
    net = CompactRidgeGatedPerceiver(K, n_sc, ctx.shape[1]).to(device)
    gate_params = [p for n, p in net.named_parameters() if n not in ("zs_w", "stream_scale", "bias")]
    opt = torch.optim.AdamW(
        [{"params": gate_params, "weight_decay": 0.25}, {"params": [net.zs_w, net.stream_scale, net.bias], "weight_decay": 0.01}],
        lr=1e-2,
    )
    net.train()
    for _ in range(n_epochs):
        logit, _ = net(s_t + 0.08 * torch.randn_like(s_t), c_t, z_t)
        loss = F.binary_cross_entropy_with_logits(logit, y_t)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    net.eval()
    return net, ms, ss, mz, sz


def _eval_one_gate(net: Any, S_arr: np.ndarray, Z_arr: np.ndarray, ms: np.ndarray, ss: np.ndarray, mz: np.ndarray, sz: np.ndarray, device: torch.device) -> np.ndarray:
    Sn = (S_arr - ms) / ss
    Zn = (Z_arr - mz) / sz
    ctx = np.concatenate([Sn, Zn, np.abs(Sn)], axis=-1).astype(np.float32)
    with torch.no_grad():
        lv, _ = net(
            torch.tensor(Sn, dtype=torch.float32, device=device),
            torch.tensor(ctx, dtype=torch.float32, device=device),
            torch.tensor(Zn, dtype=torch.float32, device=device),
        )
    return lv.cpu().numpy().astype(np.float64)


def _fit_nested_cv_export(
    name: str,
    pt_streams: List[np.ndarray],
    pt_z: np.ndarray,
    y_pt: np.ndarray,
    folds_pt: np.ndarray,
    eval_streams_map: Dict[str, List[np.ndarray]],
    eval_z_map: Dict[str, np.ndarray],
    eval_labels_map: Dict[str, np.ndarray],
    export_path: Path,
    ridge_lam: float = 2e4,
) -> Dict[str, Any]:
    """Strictly nested 5x4 room-grouped CV: outer fold is 100% untouched during epoch selection."""
    from revival_r60_unified_foveated_and_s2 import _fit_platt, _fit_ridge_stream, _roc_auc

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    K, n_sc = len(pt_streams), pt_z.shape[1]
    oof_logits = np.zeros(len(y_pt), dtype=np.float64)
    eval_logits = {sp: np.zeros(len(eval_z_map[sp]), dtype=np.float64) for sp in eval_z_map}
    saved_folds: List[Dict[str, Any]] = []
    chosen_epochs: List[int] = []
    inner_aucs: List[float] = []

    for fk in range(5):
        va = (folds_pt == fk)
        tr = ~va
        tr_folds = folds_pt[tr]
        inner_uniq = sorted(set(tr_folds.tolist()))
        n_tr = int(tr.sum())

        # Step A: Build leakage-free inner-OOF ridge stream scores on training folds + outer-val/eval scores
        S_tr_oof = np.zeros((n_tr, K), dtype=np.float32)
        S_va = np.zeros((int(va.sum()), K), dtype=np.float32)
        S_eval = {sp: np.zeros((len(eval_z_map[sp]), K), dtype=np.float32) for sp in eval_z_map}
        stream_params = []

        for k, arr in enumerate(pt_streams):
            sub_tr = arr[tr]
            m = sub_tr.mean(axis=0, keepdims=True)
            s = np.where(sub_tr.std(axis=0, keepdims=True) < 1e-6, 1.0, sub_tr.std(axis=0, keepdims=True))
            Xtr_n = (sub_tr - m) / s
            for inf in inner_uniq:
                iv = (tr_folds == inf)
                wk, bk = _fit_ridge_stream(Xtr_n[~iv], y_pt[tr][~iv], lam=ridge_lam)
                S_tr_oof[iv, k] = Xtr_n[iv] @ wk + bk
            wk_f, bk_f = _fit_ridge_stream(Xtr_n, y_pt[tr], lam=ridge_lam)
            S_va[:, k] = ((arr[va] - m) / s) @ wk_f + bk_f
            for sp in eval_z_map:
                S_eval[sp][:, k] = ((eval_streams_map[sp][k] - m) / s) @ wk_f + bk_f
            stream_params.append({
                "m": m.astype(np.float32).squeeze(0),
                "s": s.astype(np.float32).squeeze(0),
                "w": wk_f.astype(np.float32),
                "b": float(bk_f),
            })

        # Step B: STRICT INNER 4-FOLD CV over the 4 training folds ONLY to choose epoch e*
        # (Outer fold fk is NEVER touched here!)
        Z_tr = pt_z[tr]
        y_tr = y_pt[tr]
        ep_inner_scores: Dict[int, List[float]] = {ep: [] for ep in CANDIDATE_EPOCHS}
        for inf in inner_uniq:
            iv = (tr_folds == inf)
            itr = ~iv
            for ep in CANDIDATE_EPOCHS:
                inet, ims, iss, imz, isz = _train_one_gate(
                    S_tr_oof[itr], Z_tr[itr], y_tr[itr], ep, seed=7000 + fk * 100 + inf, device=device,
                )
                ilv = _eval_one_gate(inet, S_tr_oof[iv], Z_tr[iv], ims, iss, imz, isz, device)
                ep_inner_scores[ep].append(_roc_auc(y_tr[iv], ilv))

        best_ep = max(CANDIDATE_EPOCHS, key=lambda ep: float(np.mean(ep_inner_scores[ep])))
        best_inner_auc = float(np.mean(ep_inner_scores[best_ep]))
        chosen_epochs.append(int(best_ep))
        inner_aucs.append(round(best_inner_auc, 4))

        # Step C: Refit on all 4 training folds for strictly inner-selected `best_ep`, eval ONCE on untouched outer fold fk
        net, ms, ss, mz, sz = _train_one_gate(S_tr_oof, Z_tr, y_tr, best_ep, seed=7500 + fk, device=device)
        oof_logits[va] = _eval_one_gate(net, S_va, pt_z[va], ms, ss, mz, sz, device)
        for sp in eval_z_map:
            eval_logits[sp] += _eval_one_gate(net, S_eval[sp], eval_z_map[sp], ms, ss, mz, sz, device) / 5.0

        saved_folds.append({
            "streams": stream_params,
            "ms": ms.astype(np.float32).squeeze(0),
            "ss": ss.astype(np.float32).squeeze(0),
            "mz": mz.astype(np.float32).squeeze(0),
            "sz": sz.astype(np.float32).squeeze(0),
            "chosen_epoch": int(best_ep),
            "inner_cv_auroc": round(best_inner_auc, 4),
            "state_dict": {k: v.detach().cpu().clone() for k, v in net.state_dict().items()},
        })

    # Strictly nested OOF Platt probabilities (each outer fold's Platt fit on the other 4 folds!)
    oof_probs_nested = np.zeros(len(y_pt), dtype=np.float64)
    for fk in range(5):
        va = (folds_pt == fk)
        af, bf = _fit_platt(oof_logits[~va], y_pt[~va])
        oof_probs_nested[va] = _sigmoid(af * oof_logits[va] + bf)

    # Full 10-room Platt calibration fit on unbiased outer-OOF logits (used ONLY on unseen test suites!)
    a_full, b_full = _fit_platt(oof_logits, y_pt)
    cv_auroc = float(_roc_auc(y_pt, oof_logits))
    cv_ece = _ece(y_pt, oof_probs_nested)

    torch.save({
        "name": name,
        "strict_nested_cv": True,
        "K": K,
        "n_scalars": n_sc,
        "platt_a": a_full,
        "platt_b": b_full,
        "nested_oof_cv_auroc": cv_auroc,
        "nested_oof_ece": cv_ece,
        "chosen_epochs": chosen_epochs,
        "inner_cv_aurocs": inner_aucs,
        "folds": saved_folds,
    }, export_path)

    eval_summary = {}
    for sp, y_sp in eval_labels_map.items():
        p_sp = _sigmoid(a_full * eval_logits[sp] + b_full)
        eval_summary[sp] = {
            "auroc": round(float(_roc_auc(y_sp, p_sp)), 4),
            "ece": _ece(y_sp, p_sp),
            "pos_accept_05": round(float(np.mean(p_sp[y_sp == 1] >= 0.50)), 4),
            "neg_halt_05": round(float(np.mean(p_sp[y_sp == 0] < 0.50)), 4),
            "n_pos_false_halt": int(np.sum(p_sp[y_sp == 1] < 0.50)),
            "n_neg_halt": int(np.sum(p_sp[y_sp == 0] < 0.50)),
        }
    return {
        "name": name,
        "export_path": str(export_path),
        "strict_nested_cv": True,
        "nested_oof_cv_auroc": round(cv_auroc, 4),
        "nested_oof_ece": cv_ece,
        "chosen_epochs": chosen_epochs,
        "inner_cv_aurocs": inner_aucs,
        "platt_a": round(a_full, 5),
        "platt_b": round(b_full, 5),
        "eval_splits": eval_summary,
    }


def run_nested_cv() -> None:
    from revival_r60_unified_foveated_and_s2 import _align_r57, _fit_platt, _roc_auc, build_splits

    t0 = time.time()
    splits, sl57, sl59 = build_splits()
    d57 = np.load(R57_CACHE)
    d59 = np.load(R59_CACHE)
    dw = np.load(R65_WRIST_CACHE)

    d_l8 = _align_r57(d57["f_l8"].astype(np.float32), sl57, splits)
    d_l32 = _align_r57(d57["f_l32"].astype(np.float32), sl57, splits)
    z_dual = _align_r57(d57["z_zs"].astype(np.float32), sl57, splits)

    g_l8 = d59["g_l8"].astype(np.float32)
    g_l32 = d59["g_l32"].astype(np.float32)
    t_l8 = d59["t_l8"].astype(np.float32)
    t_l16 = d59["t_l16"].astype(np.float32)
    t_l32 = d59["t_l32"].astype(np.float32)
    z_g = d59["z_g"].astype(np.float32)
    z_t = d59["z_tiles"].astype(np.float32)

    z_max = np.max(z_t, axis=1)
    z_lse = _lse_np(z_t, axis=1)
    z_med = np.median(z_t, axis=1)
    z_g_plus_max = 0.5 * (z_g + z_max)
    z_5 = np.stack([z_dual, z_g, z_max, z_lse, z_max - z_med], axis=1).astype(np.float32)

    pt = splits["pretrain"]
    pt_sl = sl59["pretrain"]
    y_pt = np.array([int(it["label"]) for it in pt], dtype=np.int64)
    rm_pt = np.array([it["room_id"] for it in pt])
    fold_of_rm = {r: i % 5 for i, r in enumerate(sorted(set(rm_pt.tolist())))}
    folds_pt = np.array([fold_of_rm[r] for r in rm_pt], dtype=np.int64)

    eval_sps = [sp for sp in splits if sp != "pretrain"]
    eval_labels = {sp: np.array([int(it["label"]) for it in splits[sp]], dtype=np.int64) for sp in eval_sps}

    # 1. Strictly unbiased nested-CV 1-VLM multi-tile (3rd-person, 7 streams + 5 scalars)
    mt_streams_all = [d_l8, d_l32, g_l8, g_l32, t_l8, t_l16, t_l32]
    mt_res = _fit_nested_cv_export(
        "nested_1vlm_multitile",
        [arr[pt_sl] for arr in mt_streams_all],
        z_5[pt_sl], y_pt, folds_pt,
        {sp: [arr[sl59[sp]] for arr in mt_streams_all] for sp in eval_sps},
        {sp: z_5[sl59[sp]] for sp in eval_sps},
        eval_labels,
        OUT_DIR / "multitile_10room_nested_unbiased.pt",
    )

    # 2. Strictly unbiased nested-CV 1-VLM dual-view (for SimplerEnv, 2 streams + 1 scalar)
    dv_streams_all = [d_l8, d_l32]
    dv_res = _fit_nested_cv_export(
        "nested_1vlm_dualview",
        [arr[pt_sl] for arr in dv_streams_all],
        z_dual[pt_sl, None], y_pt, folds_pt,
        {sp: [arr[sl59[sp]] for arr in dv_streams_all] for sp in eval_sps},
        {sp: z_dual[sl59[sp], None] for sp in eval_sps},
        eval_labels,
        OUT_DIR / "dualview_10room_nested_unbiased.pt",
    )

    # 3. Strictly unbiased nested-CV 1-VLM multi-tile + active wrist (9 streams + 6 scalars)
    # In R65 wrist cache: 0:400 = pretrain, 400:480 = r52_bench
    wa_l8 = dw["wa_l8"].astype(np.float32)
    wa_l32 = dw["wa_l32"].astype(np.float32)
    wa_z = dw["wa_z"].astype(np.float32)
    z_6_pt = np.concatenate([z_5[pt_sl], wa_z[:400, None]], axis=1).astype(np.float32)
    z_6_r52 = np.concatenate([z_5[sl59["r52_bench"]], wa_z[400:480, None]], axis=1).astype(np.float32)
    mtw_res = _fit_nested_cv_export(
        "nested_1vlm_multitile_wrist",
        [arr[pt_sl] for arr in mt_streams_all] + [wa_l8[:400], wa_l32[:400]],
        z_6_pt, y_pt, folds_pt,
        {"r52_bench": [arr[sl59["r52_bench"]] for arr in mt_streams_all] + [wa_l8[400:480], wa_l32[400:480]]},
        {"r52_bench": z_6_r52},
        {"r52_bench": eval_labels["r52_bench"]},
        OUT_DIR / "multitile_wrist_10room_nested_unbiased.pt",
    )

    # 4. Unbiased zero-shot OOF Platt calibration across 10 disjoint rooms
    zs_raw = {
        "zs_1view_global": z_g,
        "zs_2view_dual": z_dual,
        "zs_5view_max": z_max,
        "zs_5view_lse": z_lse,
        "zs_5view_g_plus_max": z_g_plus_max,
    }
    zs_cfg: Dict[str, Any] = {}
    for zname, zvec in zs_raw.items():
        zp = zvec[pt_sl]
        oof_p = np.zeros(len(y_pt), dtype=np.float64)
        for fk in range(5):
            va = (folds_pt == fk)
            af, bf = _fit_platt(zp[~va], y_pt[~va])
            oof_p[va] = _sigmoid(af * zp[va] + bf)
        a_f, b_f = _fit_platt(zp, y_pt)
        zs_cfg[zname] = {
            "platt_a": round(a_f, 6),
            "platt_b": round(b_f, 6),
            "pretrain_auroc": round(float(_roc_auc(y_pt, zp)), 4),
            "oof_ece": _ece(y_pt, oof_p),
            "r52_auroc": round(float(_roc_auc(eval_labels["r52_bench"], _sigmoid(a_f * zvec[sl59["r52_bench"]] + b_f))), 4),
            "fresh85_auroc": round(float(_roc_auc(eval_labels["fresh85"], _sigmoid(a_f * zvec[sl59["fresh85"]] + b_f))), 4),
        }
    (OUT_DIR / "zs_10room_platt_unbiased.json").write_text(json.dumps(zs_cfg, indent=2))

    # Also compute exact 10-fold LOLO thresholds for unbiased dualview on r54_simpler
    y_s54 = eval_labels["r54_simpler"]
    ep_ids_s54 = np.array([int(it["episode_id"]) for it in splits["r54_simpler"]], dtype=np.int64)
    # Re-evaluate dualview probs on r54_simpler from saved checkpoint to guarantee exact bit reproducibility
    ck_dv = torch.load(OUT_DIR / "dualview_10room_nested_unbiased.pt", map_location="cpu", weights_only=False)
    from revival_r60_unified_foveated_and_s2 import CompactRidgeGatedPerceiver
    logits_s54 = np.zeros(len(y_s54), dtype=np.float64)
    s54_streams = [d_l8[sl59["r54_simpler"]], d_l32[sl59["r54_simpler"]]]
    s54_z = z_dual[sl59["r54_simpler"], None]
    for fd in ck_dv["folds"]:
        net = CompactRidgeGatedPerceiver(ck_dv["K"], ck_dv["n_scalars"], 2 * ck_dv["K"] + ck_dv["n_scalars"])
        net.load_state_dict(fd["state_dict"])
        net.eval()
        S_arr = np.zeros((len(y_s54), ck_dv["K"]), dtype=np.float32)
        for k in range(ck_dv["K"]):
            sp = fd["streams"][k]
            S_arr[:, k] = ((s54_streams[k] - sp["m"]) / sp["s"]) @ sp["w"] + sp["b"]
        Sn = (S_arr - fd["ms"]) / fd["ss"]
        Zn = (s54_z - fd["mz"]) / fd["sz"]
        ctx = np.concatenate([Sn, Zn, np.abs(Sn)], axis=-1).astype(np.float32)
        with torch.no_grad():
            lv, _ = net(torch.from_numpy(Sn), torch.from_numpy(ctx), torch.from_numpy(Zn))
        logits_s54 += lv.numpy() / 5.0
    p_s54 = _sigmoid(ck_dv["platt_a"] * logits_s54 + ck_dv["platt_b"])
    lolo_taus = {}
    for ep in sorted(set(ep_ids_s54.tolist())):
        tr = (ep_ids_s54 != ep)
        best_t, best_b = 0.5, -1.0
        for t in np.linspace(0.05, 0.95, 181):
            pred = (p_s54[tr] >= t).astype(np.int64)
            ba = 0.5 * (float(np.mean(pred[y_s54[tr] == 1] == 1)) + float(np.mean(pred[y_s54[tr] == 0] == 0)))
            if ba > best_b:
                best_b, best_t = ba, float(t)
        lolo_taus[str(int(ep))] = round(best_t, 4)

    out_doc = {
        "elapsed_s": round(time.time() - t0, 2),
        "multitile": mt_res,
        "multitile_wrist": mtw_res,
        "dualview": dv_res,
        "dualview_r54_lolo_taus": lolo_taus,
        "zs_10room_platt_unbiased": zs_cfg,
    }
    (OUT_DIR / "r70e_nested_cv_summary.json").write_text(json.dumps(out_doc, indent=2))
    print("\n=== PR70-E STRICT NESTED-CV SUMMARY ===", flush=True)
    for k in ("multitile", "multitile_wrist", "dualview"):
        r = out_doc[k]
        print(f"  {r['name']:28s} | nested_CV_AUROC={r['nested_oof_cv_auroc']:.4f} | ECE={r['nested_oof_ece']:.4f} | epochs={r['chosen_epochs']} | r52={r['eval_splits']['r52_bench']['auroc']:.4f}", flush=True)


def run_render_latin_scenes() -> None:
    """Render the exact 12 independent LIBERO-90 scenes at DOSE_INIT=10 for symmetric Sec. 2.3 control."""
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv

    b90 = benchmark.get_benchmark_dict()["libero_90"]()
    bddl_root = Path(get_libero_path("bddl_files"))
    manifest = []
    for tid in ALL_12_TASKS:
        task = b90.get_task(tid)
        img_p = LATIN_IMG_DIR / f"l90_t{tid}_i{DOSE_INIT}.png"
        if not img_p.exists():
            bp = bddl_root / task.problem_folder / task.bddl_file
            inits = b90.get_task_init_states(tid)
            env = OffScreenRenderEnv(bddl_file_name=str(bp), camera_heights=448, camera_widths=448)
            try:
                env.seed(0)
                env.reset()
                obs = env.set_init_state(inits[DOSE_INIT])
                for _ in range(10):
                    obs, _, _, _ = env.step([0.0] * 6 + [-1.0])
                Image.fromarray(np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])).save(img_p)
            finally:
                env.close()
        manifest.append({"task_id": tid, "language": task.language, "img_path": str(img_p)})
    (LATIN_IMG_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"[PR70-E] Rendered/verified {len(manifest)} Latin-square LIBERO-90 scenes.", flush=True)


def _build_sym_prompt_3opt(cmd: str, regime: str, order_idx: int, gain: float, with_image: bool, json_cot: bool) -> str:
    """100% STRICTLY SYMMETRIC prompt between image and text-only modes:
    - NO D) HALT option in either modality!
    - NO 'is PRESENT on the table' hint in either modality!
    - Identical text body across both modalities (image mode simply attaches the camera image)."""
    order = LATIN_ORDERS[int(order_idx) % 3]
    l_cm = NOMINAL_REACH_CM * min(1.0, float(gain))
    r_cm = l_cm
    header = "You are the high-level controller selector for a tabletop manipulation robot.\n"
    if with_image:
        header += "A camera image of the tabletop workspace is attached.\n"

    opt_lines = ["Available controllers:"]
    rule_line = ""
    if regime == "raw_zero_rule":
        env_block = (
            "[RAW PROPRIOCEPTIVE SELF-PROBE MEASUREMENTS]\n"
            f"- Measured actuator velocity gain: {float(gain):.3f} (nominal reference = 1.000)\n"
            f"- Measured lateral end-effector reach: LEFT = {l_cm:.1f} cm, RIGHT = {r_cm:.1f} cm\n"
        )
        for L, cname, sc, desc in order:
            opt_lines.append(f"{L}) {cname}: closed-loop motor skill with {sc:.1f}x {desc} action scaling.")
    elif regime == "rule_stated":
        env_block = (
            "[RAW PROPRIOCEPTIVE SELF-PROBE MEASUREMENTS]\n"
            f"- Measured actuator velocity gain: {float(gain):.3f} (nominal reference = 1.000)\n"
            f"- Measured lateral end-effector reach: LEFT = {l_cm:.1f} cm, RIGHT = {r_cm:.1f} cm\n"
        )
        rule_line = (
            "Physics law: effective end-effector speed equals measured_gain * controller_scaling. "
            "Select the controller whose effective speed is closest to 1.00x nominal.\n"
        )
        for L, cname, sc, desc in order:
            opt_lines.append(f"{L}) {cname}: closed-loop motor skill with {sc:.1f}x {desc} action scaling.")
    elif regime == "typed_contract":
        env_block = (
            "[TYPED KINEMATIC EMBODIMENT CONTRACT C_phi^kin]\n"
            f"- Measured lateral end-effector reach: LEFT = {l_cm:.1f} cm, RIGHT = {r_cm:.1f} cm\n"
            "- Predicted effective end-effector speed on this body (nominal optimal = 1.00x):\n"
        )
        for L, cname, sc, desc in order:
            opt_lines.append(f"{L}) {cname}: {sc:.1f}x {desc} scaling -> predicted effective speed = {float(gain)*float(sc):.2f}x of nominal.")
        rule_line = "Select the controller whose predicted effective speed is closest to 1.00x nominal.\n"
    else:
        raise ValueError(regime)

    opts_txt = "\n".join(opt_lines) + "\n"
    if not json_cot:
        tail = "Choose ONE controller (A, B, or C). Reply with ONLY a single letter: A, B, or C."
    else:
        tail = (
            "First briefly compute/compare the effective speed of each option in 'reason' (<=45 words), "
            "then output the single best letter in 'choice' ('A', 'B', or 'C').\n"
            'Respond strictly with one JSON object: {"reason": "...", "choice": "A" or "B" or "C"}'
        )
    return f'{header}Task command: "{cmd}"\n{env_block}{opts_txt}{rule_line}{tail}'


def run_sym_latin(tiers: List[str]) -> None:
    from transformers import AutoModelForImageTextToText, AutoProcessor
    from revival_r60_unified_foveated_and_s2 import _resolve_snap

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    manifest = json.loads((LATIN_IMG_DIR / "manifest.json").read_text())
    regimes = ("raw_zero_rule", "rule_stated", "typed_contract")
    out_p = OUT_DIR / "r70e_sym_latin_summary.json"
    all_res: Dict[str, Any] = json.loads(out_p.read_text()) if out_p.exists() else {}

    for tier in tiers:
        if tier in all_res:
            print(f"[PR70-E sym_latin] Skip completed {tier}", flush=True)
            continue
        t0 = time.time()
        if tier == "qwen25_7b":
            from transformers import Qwen2_5_VLForConditionalGeneration
            from revival_r25_c_live_unmirrored import QWEN_LOCAL_PATH
            proc = AutoProcessor.from_pretrained(QWEN_LOCAL_PATH, local_files_only=True)
            model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                QWEN_LOCAL_PATH, torch_dtype=torch.bfloat16, device_map="cuda", local_files_only=True,
            ).eval()
        else:
            repo_id = "Qwen/Qwen3.5-9B" if tier == "qwen35_9b" else "Qwen/Qwen3.5-4B"
            lp = _resolve_snap(repo_id)
            cc = torch.cuda.get_device_capability(0)
            use_bf16 = (cc[0] >= 8)
            dt = torch.bfloat16 if use_bf16 else torch.float16
            proc = AutoProcessor.from_pretrained(str(lp), local_files_only=True)
            kw: Dict[str, Any] = {"dtype": dt, "device_map": "auto", "local_files_only": True}
            if not use_bf16:
                kw["use_kernels"] = False
            model = AutoModelForImageTextToText.from_pretrained(str(lp), **kw).eval()

        tok = proc.tokenizer
        ids_abc = {}
        for L in ("A", "B", "C"):
            s_ids = {int(tok.encode(f, add_special_tokens=False)[0]) for f in (L, f" {L}", L.lower(), f" {L.lower()}") if len(tok.encode(f, add_special_tokens=False)) == 1}
            ids_abc[L] = sorted(s_ids)

        imgs = {it["task_id"]: Image.open(it["img_path"]).convert("RGB") for it in manifest}

        def _score_s1(im: Optional[Image.Image], prompt: str) -> str:
            msgs = [{"role": "user", "content": ([{"type": "image", "image": im}, {"type": "text", "text": prompt}] if im is not None else [{"type": "text", "text": prompt}])}]
            try:
                txt = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
            except TypeError:
                txt = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            inp = proc(text=[txt], images=[im], return_tensors="pt").to(model.device) if im is not None else proc(text=[txt], return_tensors="pt").to(model.device)
            with torch.inference_mode():
                lg = model(**inp, use_cache=False).logits[0, -1].float()
            scores = {L: float(torch.logsumexp(lg[ids_abc[L]], dim=-1).item()) for L in ("A", "B", "C")}
            del inp
            return max(("A", "B", "C"), key=lambda L: scores[L])

        def _score_s2_cot(im: Optional[Image.Image], prompt: str) -> Tuple[str, str]:
            msgs = [{"role": "user", "content": ([{"type": "image", "image": im}, {"type": "text", "text": prompt}] if im is not None else [{"type": "text", "text": prompt}])}]
            try:
                txt = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
            except TypeError:
                txt = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            inp = proc(text=[txt], images=[im], return_tensors="pt").to(model.device) if im is not None else proc(text=[txt], return_tensors="pt").to(model.device)
            in_len = inp["input_ids"].shape[1]
            with torch.inference_mode():
                gen = model.generate(**inp, max_new_tokens=96, do_sample=False)
            raw = tok.decode(gen[0][in_len:], skip_special_tokens=True).strip()
            del inp, gen
            m = re.search(r'"choice"\s*:\s*"([ABC])"', raw, flags=re.I)
            if m:
                return m.group(1).upper(), raw
            m2 = re.findall(r"\b([ABC])\b", raw)
            return (m2[-1].upper() if m2 else "INVALID"), raw

        tier_out: Dict[str, Any] = {"s1_logprob_3opt": {}, "s2_json_cot_3opt": {}}
        for ctrl_mode, is_cot in (("s1_logprob_3opt", False), ("s2_json_cot_3opt", True)):
            for mod in ("image", "text_only"):
                tier_out[ctrl_mode][mod] = {}
                for reg in regimes:
                    per_task_acc: List[float] = []
                    for it in manifest:
                        tid = it["task_id"]
                        im = imgs[tid] if mod == "image" else None
                        hits = 0
                        tot = 0
                        for g in UNAMBIGUOUS_GAINS:
                            opt_ctrl = OPTIMAL_CTRL_BY_GAIN[g]
                            for oi in (0, 1, 2):
                                pr = _build_sym_prompt_3opt(it["language"], reg, oi, g, with_image=(mod == "image"), json_cot=is_cot)
                                lmap = {L: cn for L, cn, _, _ in LATIN_ORDERS[oi]}
                                pred_L = _score_s2_cot(im, pr)[0] if is_cot else _score_s1(im, pr)
                                if lmap.get(pred_L) == opt_ctrl:
                                    hits += 1
                                tot += 1
                        per_task_acc.append(hits / tot)
                    tier_out[ctrl_mode][mod][reg] = {
                        "mean_acc": round(float(np.mean(per_task_acc)), 4),
                        "sd_task": round(float(np.std(per_task_acc, ddof=1)), 4),
                        "per_task_acc": [round(x, 4) for x in per_task_acc],
                    }

            # Exact paired task-level stats (N_task=12, df=11)
            st_map = {}
            for mod in ("image", "text_only"):
                a_tc = tier_out[ctrl_mode][mod]["typed_contract"]["per_task_acc"]
                a_rs = tier_out[ctrl_mode][mod]["rule_stated"]["per_task_acc"]
                a_rz = tier_out[ctrl_mode][mod]["raw_zero_rule"]["per_task_acc"]
                st_map[f"{mod}_typed_vs_raw"] = _paired_exact(a_tc, a_rz)
                st_map[f"{mod}_typed_vs_rule"] = _paired_exact(a_tc, a_rs)
            for reg in regimes:
                st_map[f"text_vs_image__{reg}"] = _paired_exact(
                    tier_out[ctrl_mode]["text_only"][reg]["per_task_acc"],
                    tier_out[ctrl_mode]["image"][reg]["per_task_acc"],
                )
            tier_out[ctrl_mode]["stats_n12"] = st_map

        tier_out["elapsed_s"] = round(time.time() - t0, 1)
        all_res[tier] = tier_out
        out_p.write_text(json.dumps(all_res, indent=2))
        print(
            f"[PR70-E sym_latin] {tier}: "
            f"S1 img(raw/rule/typed)={tier_out['s1_logprob_3opt']['image']['raw_zero_rule']['mean_acc']:.3f}/"
            f"{tier_out['s1_logprob_3opt']['image']['rule_stated']['mean_acc']:.3f}/"
            f"{tier_out['s1_logprob_3opt']['image']['typed_contract']['mean_acc']:.3f} | "
            f"txt={tier_out['s1_logprob_3opt']['text_only']['raw_zero_rule']['mean_acc']:.3f}/"
            f"{tier_out['s1_logprob_3opt']['text_only']['rule_stated']['mean_acc']:.3f}/"
            f"{tier_out['s1_logprob_3opt']['text_only']['typed_contract']['mean_acc']:.3f} | "
            f"S2-CoT img={tier_out['s2_json_cot_3opt']['image']['raw_zero_rule']['mean_acc']:.3f}/"
            f"{tier_out['s2_json_cot_3opt']['image']['rule_stated']['mean_acc']:.3f}/"
            f"{tier_out['s2_json_cot_3opt']['image']['typed_contract']['mean_acc']:.3f}",
            flush=True,
        )
        del model, proc
        torch.cuda.empty_cache()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["nested_cv", "render_latin_scenes", "sym_latin"])
    ap.add_argument("--tiers", type=str, default="qwen35_9b,qwen35_4b,qwen25_7b")
    args = ap.parse_args()
    if args.stage == "nested_cv":
        run_nested_cv()
    elif args.stage == "render_latin_scenes":
        run_render_latin_scenes()
    elif args.stage == "sym_latin":
        run_sym_latin([t.strip() for t in args.tiers.split(",") if t.strip()])


if __name__ == "__main__":
    main()
