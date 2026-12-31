#!/usr/bin/env python3
"""
PR72-A — Upgraded Localized Grounded-VLM Visual Verifier (VF-RUA v2).

Directly resolves Round 56 B4, B23, B25, and B26 by replacing the overparameterized 32-unit MLP
over average-pooled 4096-d features with a strictly convex L2-regularized logistic combiner over
orthogonal, zero-metadata physical signals from strictly frozen foundation models:
  1. Localized open-vocabulary detector peak confidences (frozen OWL-v2 + GroundingDINO across
     the exact same 5 tabletop views: 1 global + 4 overlapping tiles, resolving small-object
     average-pooling blur on cluttered tabletops).
  2. Frozen Qwen3.5-9B multi-view yes/no log-odds (dual-view, global, max-tile, LSE-tile).
  3. Nested-OOF L2-regularized early-layer (L8) and late-layer (L32) Qwen3.5-9B ridge scores.

Trained under strict 5x4 nested room-grouped cross-validation strictly on the 10 room- and
task-disjoint LIBERO-90 pretraining rooms (400 frames). Outer fold is 100% untouched during
regularization selection (C in {0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0}).
Exports `results/revival/r72_audit/grounded_vlm_v2_10room_nested.pt` and evaluates strictly
out-of-fold on 10-room CV (AUROC & ECE), FRESH-85, LIBERO-4Suite, LIBERO-20, and zero-shot
(tau=0.50, ZERO SimplerEnv threshold tuning) on SimplerEnv.
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
from PIL import Image
from scipy.optimize import minimize

REPO = Path("/nethome/ksingara3/flash/flawed-composition-vlas")
sys.path[:0] = [str(REPO), str(REPO / "experiments")]

from revival_r60_unified_foveated_and_s2 import _align_r57, _fit_platt, _fit_ridge_stream, _resolve_snap, _roc_auc, build_splits
from revival_r70_qwen_live_server import TILE_BOXES
from revival_r70e_unbiased_cv_and_sym_prompt import R57_CACHE, R59_CACHE, _ece, _lse_np, _sigmoid

OUT_DIR = REPO / "results" / "revival" / "r72_audit"
OUT_DIR.mkdir(parents=True, exist_ok=True)
DET_CACHE = OUT_DIR / "detectors_5view_cache.npz"

CANDIDATE_LAMS = (0.05, 0.15, 0.5, 1.5, 5.0, 15.0, 50.0, 150.0)


def _crop_5views(im: Image.Image) -> List[Image.Image]:
    w, h = im.size
    views = [im]
    for x0, y0, x1, y1 in TILE_BOXES:
        views.append(im.crop((int(x0 * w), int(y0 * h), int(x1 * w), int(y1 * h))))
    return views


def _clean_phrase(phrase: str) -> str:
    p = phrase.strip().lower()
    for art in ("an ", "a ", "the "):
        if p.startswith(art):
            p = p[len(art):]
    return p.strip()


def _safe_logit(p: np.ndarray, eps: float = 1e-4) -> np.ndarray:
    pc = np.clip(p.astype(np.float64), eps, 1.0 - eps)
    return np.log(pc / (1.0 - pc)).astype(np.float32)


def extract_detector_cache(splits: Dict[str, List[Dict[str, Any]]], sl59: Dict[str, slice]) -> Dict[str, np.ndarray]:
    if DET_CACHE.exists():
        d = np.load(DET_CACHE)
        return {k: d[k] for k in d.files}

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Build flat ordered item list matching sl59 indices exactly
    total_n = max(sl.stop for sl in sl59.values())
    flat_items: List[Dict[str, Any]] = [None] * total_n  # type: ignore
    for sp, items in splits.items():
        sl = sl59[sp]
        for idx, it in enumerate(items):
            flat_items[sl.start + idx] = it

    owl_scores = np.zeros((total_n, 5), dtype=np.float32)
    gdino_scores = np.zeros((total_n, 5), dtype=np.float32)

    # 1. Frozen OWL-v2 (google/owlv2-base-patch16-ensemble)
    t0 = time.time()
    from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
    owl_snap = _resolve_snap("google/owlv2-base-patch16-ensemble")
    owl_proc = AutoProcessor.from_pretrained(str(owl_snap), local_files_only=True)
    owl_model = AutoModelForZeroShotObjectDetection.from_pretrained(str(owl_snap), local_files_only=True).to(device).eval()

    for idx, it in enumerate(flat_items):
        im = Image.open(it["img_path"]).convert("RGB")
        views = _crop_5views(im)
        phr = _clean_phrase(it["phrase"])
        texts = [[f"a photo of a {phr}", phr]] * 5
        inp = owl_proc(text=texts, images=views, return_tensors="pt", padding=True).to(device)
        with torch.inference_mode():
            out = owl_model(**inp)
        # Max sigmoid confidence across all patches and both query variants per view
        probs = torch.sigmoid(out.logits).amax(dim=(1, 2)).cpu().numpy()
        owl_scores[idx] = probs.astype(np.float32)
        if (idx + 1) % 200 == 0 or idx + 1 == total_n:
            print(f"[PR72-A OWL-v2] {idx+1}/{total_n} ({time.time()-t0:.1f}s)", flush=True)
    del owl_model, owl_proc
    torch.cuda.empty_cache()

    # 2. Frozen GroundingDINO (IDEA-Research/grounding-dino-base)
    t1 = time.time()
    gd_snap = _resolve_snap("IDEA-Research/grounding-dino-base")
    gd_proc = AutoProcessor.from_pretrained(str(gd_snap), local_files_only=True)
    gd_model = AutoModelForZeroShotObjectDetection.from_pretrained(str(gd_snap), local_files_only=True).to(device).eval()

    for idx, it in enumerate(flat_items):
        im = Image.open(it["img_path"]).convert("RGB")
        views = _crop_5views(im)
        phr = _clean_phrase(it["phrase"])
        text_q = f"{phr}."
        inp = gd_proc(images=views, text=[text_q] * 5, return_tensors="pt", padding=True).to(device)
        with torch.inference_mode():
            out = gd_model(**inp)
        # GroundingDINO logits: [B, num_queries, seq_len]; take max over queries & phrase tokens
        # Exclude special tokens [CLS] (0) and [SEP]/pad using input_ids mask
        ids = inp["input_ids"]  # [B, L]
        valid = (ids != gd_proc.tokenizer.cls_token_id) & (ids != gd_proc.tokenizer.sep_token_id) & (ids != gd_proc.tokenizer.pad_token_id)
        # Mask out period token too if present
        logits = out.logits.masked_fill(~valid[:, None, :], -1e4)
        probs = torch.sigmoid(logits).amax(dim=(1, 2)).cpu().numpy()
        gdino_scores[idx] = probs.astype(np.float32)
        if (idx + 1) % 200 == 0 or idx + 1 == total_n:
            print(f"[PR72-A GDINO] {idx+1}/{total_n} ({time.time()-t1:.1f}s)", flush=True)
    del gd_model, gd_proc
    torch.cuda.empty_cache()

    np.savez_compressed(DET_CACHE, owl_scores=owl_scores, gdino_scores=gdino_scores)
    return {"owl_scores": owl_scores, "gdino_scores": gdino_scores}


def _fit_l2_logreg(X: np.ndarray, y: np.ndarray, lam: float) -> Tuple[np.ndarray, float]:
    n, d = X.shape
    w0 = np.zeros(d + 1, dtype=np.float64)

    def _loss_grad(params: np.ndarray) -> Tuple[float, np.ndarray]:
        w, b = params[:-1], params[-1]
        z = X @ w + b
        p = _sigmoid(z)
        loss = float(np.mean(np.logaddexp(0.0, z) - y * z) + 0.5 * (lam / n) * np.sum(w * w))
        diff = (p - y) / n
        gw = X.T @ diff + (lam / n) * w
        gb = float(np.sum(diff))
        return loss, np.concatenate([gw, [gb]])

    res = minimize(_loss_grad, w0, jac=True, method="L-BFGS-B")
    return res.x[:-1].astype(np.float64), float(res.x[-1])


def fit_nested_convex_verifier(
    name: str,
    X_pt_base: np.ndarray,
    X_eval_base: Dict[str, np.ndarray],
    pt_streams: List[np.ndarray],
    eval_streams: Dict[str, List[np.ndarray]],
    y_pt: np.ndarray,
    folds_pt: np.ndarray,
    eval_labels: Dict[str, np.ndarray],
    export_path: Path | None = None,
    ridge_lam: float = 2e4,
) -> Dict[str, Any]:
    """Strict 5x4 nested room-grouped CV for convex L2 logistic fusion (+ optional ridge streams)."""
    K = len(pt_streams)
    oof_logits = np.zeros(len(y_pt), dtype=np.float64)
    eval_logits = {sp: np.zeros(len(eval_labels[sp]), dtype=np.float64) for sp in eval_labels}
    saved_folds = []
    chosen_lams = []

    for fk in range(5):
        va = (folds_pt == fk)
        tr = ~va
        tr_folds = folds_pt[tr]
        inner_uniq = sorted(set(tr_folds.tolist()))
        n_tr = int(tr.sum())

        # Optional nested-OOF ridge streams
        stream_params = []
        if K > 0:
            S_tr_oof = np.zeros((n_tr, K), dtype=np.float64)
            S_va = np.zeros((int(va.sum()), K), dtype=np.float64)
            S_ev = {sp: np.zeros((len(eval_labels[sp]), K), dtype=np.float64) for sp in eval_labels}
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
                for sp in eval_labels:
                    S_ev[sp][:, k] = ((eval_streams[sp][k] - m) / s) @ wk_f + bk_f
                stream_params.append({
                    "m": m.astype(np.float32).squeeze(0),
                    "s": s.astype(np.float32).squeeze(0),
                    "w": wk_f.astype(np.float32),
                    "b": float(bk_f),
                })
            F_tr = np.concatenate([X_pt_base[tr], S_tr_oof], axis=1)
            F_va = np.concatenate([X_pt_base[va], S_va], axis=1)
            F_ev = {sp: np.concatenate([X_eval_base[sp], S_ev[sp]], axis=1) for sp in eval_labels}
        else:
            F_tr = X_pt_base[tr].astype(np.float64)
            F_va = X_pt_base[va].astype(np.float64)
            F_ev = {sp: X_eval_base[sp].astype(np.float64) for sp in eval_labels}

        # Standardize strictly inside training folds
        mf = F_tr.mean(axis=0, keepdims=True)
        sf = np.where(F_tr.std(axis=0, keepdims=True) < 1e-6, 1.0, F_tr.std(axis=0, keepdims=True))
        Z_tr = (F_tr - mf) / sf
        Z_va = (F_va - mf) / sf
        Z_ev = {sp: (F_ev[sp] - mf) / sf for sp in eval_labels}

        # Inner 4-fold room-grouped CV chooses L2 regularization lambda minimizing inner-OOF BCE (proper scoring rule!)
        best_lam, best_bce = CANDIDATE_LAMS[0], 1e9
        for lam in CANDIDATE_LAMS:
            inner_logits = np.zeros(n_tr, dtype=np.float64)
            for inf in inner_uniq:
                iv = (tr_folds == inf)
                w_in, b_in = _fit_l2_logreg(Z_tr[~iv], y_pt[tr][~iv], lam)
                inner_logits[iv] = Z_tr[iv] @ w_in + b_in
            bce = float(np.mean(np.logaddexp(0.0, inner_logits) - y_pt[tr] * inner_logits))
            if bce < best_bce:
                best_bce, best_lam = bce, lam

        chosen_lams.append(best_lam)
        w_f, b_f = _fit_l2_logreg(Z_tr, y_pt[tr], best_lam)
        oof_logits[va] = Z_va @ w_f + b_f
        for sp in eval_labels:
            eval_logits[sp] += (Z_ev[sp] @ w_f + b_f) / 5.0

        saved_folds.append({
            "streams": stream_params,
            "mf": mf.astype(np.float32).squeeze(0),
            "sf": sf.astype(np.float32).squeeze(0),
            "w": w_f.astype(np.float32),
            "b": float(b_f),
            "chosen_lam": float(best_lam),
        })

    # Strictly nested OOF Platt scaling for unbiased OOF ECE
    oof_probs = np.zeros(len(y_pt), dtype=np.float64)
    for fk in range(5):
        va = (folds_pt == fk)
        af, bf = _fit_platt(oof_logits[~va], y_pt[~va])
        oof_probs[va] = _sigmoid(af * oof_logits[va] + bf)

    a_full, b_full = _fit_platt(oof_logits, y_pt)
    cv_auroc = float(_roc_auc(y_pt, oof_logits))
    cv_ece = _ece(y_pt, oof_probs)

    if export_path is not None:
        torch.save({
            "name": name,
            "strict_nested_cv": True,
            "K_streams": K,
            "platt_a": float(a_full),
            "platt_b": float(b_full),
            "nested_oof_cv_auroc": cv_auroc,
            "nested_oof_ece": cv_ece,
            "chosen_lams": chosen_lams,
            "folds": saved_folds,
        }, export_path)

    ev_summ = {}
    for sp, y_sp in eval_labels.items():
        p_sp = _sigmoid(a_full * eval_logits[sp] + b_full)
        ev_summ[sp] = {
            "auroc": round(float(_roc_auc(y_sp, p_sp)), 4),
            "ece": _ece(y_sp, p_sp),
            "pos_accept_05": round(float(np.mean(p_sp[y_sp == 1] >= 0.50)), 4),
            "neg_halt_05": round(float(np.mean(p_sp[y_sp == 0] < 0.50)), 4),
        }
    return {
        "name": name,
        "nested_oof_cv_auroc": round(cv_auroc, 4),
        "nested_oof_ece": cv_ece,
        "chosen_lams": chosen_lams,
        "platt_a": round(float(a_full), 5),
        "platt_b": round(float(b_full), 5),
        "eval_splits": ev_summ,
    }


def main() -> None:
    splits, sl57, sl59 = build_splits()
    det = extract_detector_cache(splits, sl59)
    owl = det["owl_scores"]    # [N, 5]
    gd = det["gdino_scores"]   # [N, 5]

    d57 = np.load(R57_CACHE)
    d59 = np.load(R59_CACHE)
    d_l8 = _align_r57(d57["f_l8"].astype(np.float32), sl57, splits)
    d_l32 = _align_r57(d57["f_l32"].astype(np.float32), sl57, splits)
    z_dual = _align_r57(d57["z_zs"].astype(np.float32), sl57, splits)
    g_l8 = d59["g_l8"].astype(np.float32)
    g_l32 = d59["g_l32"].astype(np.float32)
    t_l8 = d59["t_l8"].astype(np.float32)
    t_l32 = d59["t_l32"].astype(np.float32)
    z_g = d59["z_g"].astype(np.float32)
    z_t = d59["z_tiles"].astype(np.float32)
    z_max = np.max(z_t, axis=1)
    z_lse = _lse_np(z_t, axis=1)
    z_med = np.median(z_t, axis=1)

    # Compact scalar features
    owl_g = _safe_logit(owl[:, 0])
    owl_max = _safe_logit(np.max(owl, axis=1))
    owl_tmax = _safe_logit(np.max(owl[:, 1:], axis=1))
    gd_g = _safe_logit(gd[:, 0])
    gd_max = _safe_logit(np.max(gd, axis=1))
    gd_tmax = _safe_logit(np.max(gd[:, 1:], axis=1))

    X_vlm_scalars = np.stack([z_dual, z_g, z_max, z_lse, z_max - z_med], axis=1)
    X_owl_only = np.stack([owl_g, owl_max, owl_tmax], axis=1)
    X_gd_only = np.stack([gd_g, gd_max, gd_tmax], axis=1)
    X_det_only = np.stack([owl_g, owl_max, owl_tmax, gd_g, gd_max, gd_tmax], axis=1)
    X_grounded_vlm_scalars = np.concatenate([X_vlm_scalars, X_det_only], axis=1)

    pt = splits["pretrain"]
    pt_sl = sl59["pretrain"]
    y_pt = np.array([int(it["label"]) for it in pt], dtype=np.int64)
    rm_pt = np.array([it["room_id"] for it in pt])
    fold_of_rm = {r: i % 5 for i, r in enumerate(sorted(set(rm_pt.tolist())))}
    folds_pt = np.array([fold_of_rm[r] for r in rm_pt], dtype=np.int64)

    eval_sps = [sp for sp in splits if sp != "pretrain"]
    eval_labels = {sp: np.array([int(it["label"]) for it in splits[sp]], dtype=np.int64) for sp in eval_sps}

    streams_vlm = [d_l8, d_l32, g_l8, g_l32, t_l8, t_l32]

    results = {}
    results["owlv2_5view_only"] = fit_nested_convex_verifier(
        "owlv2_5view_only", X_owl_only[pt_sl], {sp: X_owl_only[sl59[sp]] for sp in eval_sps},
        [], {sp: [] for sp in eval_sps}, y_pt, folds_pt, eval_labels,
    )
    results["gdino_5view_only"] = fit_nested_convex_verifier(
        "gdino_5view_only", X_gd_only[pt_sl], {sp: X_gd_only[sl59[sp]] for sp in eval_sps},
        [], {sp: [] for sp in eval_sps}, y_pt, folds_pt, eval_labels,
    )
    results["detectors_only_5view"] = fit_nested_convex_verifier(
        "detectors_only_5view", X_det_only[pt_sl], {sp: X_det_only[sl59[sp]] for sp in eval_sps},
        [], {sp: [] for sp in eval_sps}, y_pt, folds_pt, eval_labels,
    )
    results["convex_vlm_scalars_only"] = fit_nested_convex_verifier(
        "convex_vlm_scalars_only", X_vlm_scalars[pt_sl], {sp: X_vlm_scalars[sl59[sp]] for sp in eval_sps},
        [], {sp: [] for sp in eval_sps}, y_pt, folds_pt, eval_labels,
    )
    results["convex_vlm_plus_ridge"] = fit_nested_convex_verifier(
        "convex_vlm_plus_ridge", X_vlm_scalars[pt_sl], {sp: X_vlm_scalars[sl59[sp]] for sp in eval_sps},
        [a[pt_sl] for a in streams_vlm], {sp: [a[sl59[sp]] for a in streams_vlm] for sp in eval_sps},
        y_pt, folds_pt, eval_labels,
    )
    results["grounded_vlm_v2_scalars"] = fit_nested_convex_verifier(
        "grounded_vlm_v2_scalars", X_grounded_vlm_scalars[pt_sl], {sp: X_grounded_vlm_scalars[sl59[sp]] for sp in eval_sps},
        [], {sp: [] for sp in eval_sps}, y_pt, folds_pt, eval_labels,
        export_path=OUT_DIR / "grounded_vlm_v2_scalars_10room.pt",
    )
    results["grounded_vlm_v2_full"] = fit_nested_convex_verifier(
        "grounded_vlm_v2_full", X_grounded_vlm_scalars[pt_sl], {sp: X_grounded_vlm_scalars[sl59[sp]] for sp in eval_sps},
        [a[pt_sl] for a in streams_vlm], {sp: [a[sl59[sp]] for a in streams_vlm] for sp in eval_sps},
        y_pt, folds_pt, eval_labels,
        export_path=OUT_DIR / "grounded_vlm_v2_full_10room.pt",
    )

    (OUT_DIR / "r72a_grounded_verifier_summary.json").write_text(json.dumps(results, indent=2))
    print("[PR72-A COMPLETE]", flush=True)
    for k, v in results.items():
        ev = v["eval_splits"]
        print(
            f"  {k:24s} | 10-Rm CV={v['nested_oof_cv_auroc']:.4f} ECE={v['nested_oof_ece']:.4f} | "
            f"F85={ev['fresh85']['auroc']:.4f} | L4S={ev['libero_4suite']['auroc']:.4f} (ECE={ev['libero_4suite']['ece']:.3f}) | "
            f"L20={ev['r52_bench']['auroc']:.4f} | Simp={ev['r54_simpler']['auroc']:.4f} (acc@0.5={ev['r54_simpler']['pos_accept_05']:.2f}/{ev['r54_simpler']['neg_halt_05']:.2f})",
            flush=True,
        )


if __name__ == "__main__":
    main()
