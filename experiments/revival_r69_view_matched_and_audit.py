#!/usr/bin/env python3
"""
PR69-D — View-Matched & Threshold-Matched Zero-Shot vs. Trained Multi-Depth Audit + 10-Room Model Export.

Fits ONLY on the 10 room- and task-disjoint LIBERO-90 pretraining rooms (400 frames):
  1. Exports exact 5-fold ensemble weights for `1-VLM multi-tile` (`multitile_10room_model.pt`)
     and `1-VLM dual-view` (`dualview_10room_model.pt`) plus 10-room Platt calibration for all
     zero-shot view aggregations (`zs_10room_platt.json`) so PR69-A/B/C run 100% live online.
  2. Compares 1-view global ZS (`z_g`), 2-view dual ZS (`z_dual`), 5-view multi-tile ZS
     (`max_t z_t`, `LSE(z_t)`, `0.5*(z_g + max_t z_t)`), and trained 1-VLM multi-tile across:
       - 20-task LIBERO benchmark (overall + per-suite: Spatial, Object, Goal, LIBERO-10)
       - 40-task LIBERO four-suite (overall + per-suite)
       - 85 unseen procedural rooms (FRESH-85)
       - SimplerEnv WidowX
       - Cluttered continual control (`crn_test`) at BOTH strictly disjoint 10-room tau=0.50
         AND in-room `crn_cal` tau (applied offline to stored `no_vlm_proprio_switch` rollouts,
         explicitly labeled offline/No-LLM).
"""
from __future__ import annotations

import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO = Path("/nethome/ksingara3/flash/flawed-composition-vlas")
sys.path[:0] = [str(REPO), str(REPO / "experiments")]

from revival_r60_unified_foveated_and_s2 import (
    CompactRidgeGatedPerceiver,
    _align_r57,
    _fit_platt,
    _fit_ridge_stream,
    _roc_auc,
    build_splits,
)

OUT_DIR = REPO / "results" / "revival" / "r69_audit"
OUT_DIR.mkdir(parents=True, exist_ok=True)

R57_CACHE = REPO / "results" / "revival" / "r57_foveated_vf_perceiver_v2" / "qwen35_9b_foveated_cache.npz"
R59_CACHE = REPO / "results" / "revival" / "r59_existential_foveated_v3" / "qwen9b_v3_5view_384.npz"
R49B_DIR = REPO / "results" / "revival" / "r49_b_crn_latinsquare_typed_grounding"


def _lse_np(x: np.ndarray, axis: int = -1) -> np.ndarray:
    m = np.max(x, axis=axis, keepdims=True)
    return np.squeeze(m + np.log(np.sum(np.exp(x - m), axis=axis, keepdims=True)), axis=axis)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))


def _best_bal_acc_tau(y: np.ndarray, p: np.ndarray) -> float:
    best_t, best_b = 0.5, -1.0
    for t in np.linspace(0.05, 0.95, 181):
        pred = (p >= t).astype(np.int64)
        tpr = float(np.mean(pred[y == 1] == 1)) if np.any(y == 1) else 0.0
        tnr = float(np.mean(pred[y == 0] == 0)) if np.any(y == 0) else 0.0
        ba = 0.5 * (tpr + tnr)
        if ba > best_b:
            best_b = ba
            best_t = float(t)
    return best_t


def _eval_crn_offline(probs_crn: np.ndarray, crn_items: List[Dict[str, Any]], tau: float) -> Dict[str, Any]:
    """Offline gate composition on stored No-VLM Proprio Switch rollouts (explicitly No-LLM)."""
    pmap = {(int(it["task_id"]), int(it["init_idx"]), it["condition"]): float(probs_crn[i]) for i, it in enumerate(crn_items)}
    ep_u, sc_u = [], defaultdict(list)
    n_int, n_del, fh, dh, sr_all = 0, 0, 0, 0, 0
    for sd in (101, 112, 123):
        ev = json.loads((R49B_DIR / f"eval_live_s{sd}.json").read_text())["arms"]["no_vlm_proprio_switch"]
        for r in ev:
            tid, ii, cond = int(r["task_id"]), int(r["init_idx"]), r["condition"]
            key = (tid, ii, "missing_target" if cond == "missing_target" else "intact")
            pv = pmap[key]
            halted = pv < tau
            if cond == "missing_target":
                n_del += 1
                if halted:
                    dh += 1
                    u = 0.0
                else:
                    u = -1.0
            else:
                n_int += 1
                if halted:
                    fh += 1
                    u = 0.0
                else:
                    ok = bool(r["success"])
                    sr_all += int(ok)
                    u = 1.0 if ok else -1.0
            ep_u.append(u)
            sc_u[f"t{tid}_i{ii}"].append(u)
    return {
        "tau": round(float(tau), 4),
        "n_eps": len(ep_u),
        "false_halt_rate": round(fh / max(1, n_int), 4),
        "deleted_halt_rate": round(dh / max(1, n_del), 4),
        "overall_sr": round(sr_all / max(1, len(ep_u)), 4),
        "utility_ep": round(float(np.mean(ep_u)), 4),
        "utility_24scene": round(float(np.mean([np.mean(v) for v in sc_u.values()])), 4),
        "source": "offline_on_stored_no_vlm_proprio_switch",
    }


def _fit_and_export_ridge_gated(
    name: str,
    streams_all: List[np.ndarray],
    z_all: np.ndarray,
    sl: Dict[str, slice],
    splits: Dict[str, List[Dict[str, Any]]],
    export_path: Path,
    ridge_lam: float = 2e4,
) -> Dict[str, Any]:
    pt = splits["pretrain"]
    y_pt = np.array([int(it["label"]) for it in pt], dtype=np.int64)
    rm_pt = np.array([it["room_id"] for it in pt])
    fold_of_rm = {r: i % 5 for i, r in enumerate(sorted(set(rm_pt.tolist())))}
    folds_pt = np.array([fold_of_rm[r] for r in rm_pt], dtype=np.int64)
    eval_splits = [sp for sp in splits if sp != "pretrain"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    oof_logits = np.zeros(len(y_pt), dtype=np.float64)
    eval_logits = {sp: np.zeros(len(splits[sp]), dtype=np.float64) for sp in eval_splits}
    pt_sl = sl["pretrain"]
    K, n_sc = len(streams_all), z_all.shape[1]

    saved_folds: List[Dict[str, Any]] = []
    for fk in range(5):
        torch.manual_seed(6000 + fk)
        np.random.seed(6000 + fk)
        va = (folds_pt == fk)
        tr = ~va
        tr_folds = folds_pt[tr]
        inner_uniq = sorted(set(tr_folds.tolist()))
        S_tr_oof = np.zeros((int(tr.sum()), K), dtype=np.float32)
        S_va = np.zeros((int(va.sum()), K), dtype=np.float32)
        S_eval = {sp: np.zeros((len(splits[sp]), K), dtype=np.float32) for sp in eval_splits}
        stream_params = []

        for k, arr in enumerate(streams_all):
            sub_tr = arr[pt_sl][tr]
            m = sub_tr.mean(axis=0, keepdims=True)
            s = np.where(sub_tr.std(axis=0, keepdims=True) < 1e-6, 1.0, sub_tr.std(axis=0, keepdims=True))
            Xtr_n = (sub_tr - m) / s
            for inf in inner_uniq:
                iv = (tr_folds == inf)
                wk, bk = _fit_ridge_stream(Xtr_n[~iv], y_pt[tr][~iv], lam=ridge_lam)
                S_tr_oof[iv, k] = Xtr_n[iv] @ wk + bk
            wk_f, bk_f = _fit_ridge_stream(Xtr_n, y_pt[tr], lam=ridge_lam)
            S_va[:, k] = ((arr[pt_sl][va] - m) / s) @ wk_f + bk_f
            for sp in eval_splits:
                S_eval[sp][:, k] = ((arr[sl[sp]] - m) / s) @ wk_f + bk_f
            stream_params.append({
                "m": m.astype(np.float32).squeeze(0),
                "s": s.astype(np.float32).squeeze(0),
                "w": wk_f.astype(np.float32),
                "b": float(bk_f),
            })

        ms = S_tr_oof.mean(axis=0, keepdims=True)
        ss = np.where(S_tr_oof.std(axis=0, keepdims=True) < 1e-6, 1.0, S_tr_oof.std(axis=0, keepdims=True))
        mz = z_all[pt_sl][tr].mean(axis=0, keepdims=True)
        sz = np.where(z_all[pt_sl][tr].std(axis=0, keepdims=True) < 1e-6, 1.0, z_all[pt_sl][tr].std(axis=0, keepdims=True))

        def _prep(S_arr, Z_arr):
            Sn = (S_arr - ms) / ss
            Zn = (Z_arr - mz) / sz
            ctx = np.concatenate([Sn, Zn, np.abs(Sn)], axis=-1).astype(np.float32)
            return (
                torch.tensor(Sn, dtype=torch.float32, device=device),
                torch.tensor(ctx, dtype=torch.float32, device=device),
                torch.tensor(Zn, dtype=torch.float32, device=device),
            )

        s_tr_t, c_tr_t, z_tr_t = _prep(S_tr_oof, z_all[pt_sl][tr])
        y_tr_t = torch.tensor(y_pt[tr], dtype=torch.float32, device=device)
        s_va_t, c_va_t, z_va_t = _prep(S_va, z_all[pt_sl][va])

        net = CompactRidgeGatedPerceiver(K, n_sc, c_tr_t.shape[1]).to(device)
        gate_params = [p for n, p in net.named_parameters() if n not in ("zs_w", "stream_scale", "bias")]
        opt = torch.optim.AdamW(
            [{"params": gate_params, "weight_decay": 0.25}, {"params": [net.zs_w, net.stream_scale, net.bias], "weight_decay": 0.01}],
            lr=1e-2,
        )
        best_auc, best_state = -1.0, None
        for ep in range(200):
            net.train()
            logit, _ = net(s_tr_t + 0.08 * torch.randn_like(s_tr_t), c_tr_t, z_tr_t)
            loss = F.binary_cross_entropy_with_logits(logit, y_tr_t)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            if (ep + 1) >= 20:
                net.eval()
                with torch.no_grad():
                    lv, _ = net(s_va_t, c_va_t, z_va_t)
                    auc = _roc_auc(y_pt[va], lv.cpu().numpy())
                if auc > best_auc:
                    best_auc = auc
                    best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}

        net.load_state_dict(best_state)
        net.eval()
        with torch.no_grad():
            lv, _ = net(s_va_t, c_va_t, z_va_t)
            oof_logits[va] = lv.cpu().numpy()
            for sp in eval_splits:
                se, ce, ze = _prep(S_eval[sp], z_all[sl[sp]])
                ls, _ = net(se, ce, ze)
                eval_logits[sp] += ls.cpu().numpy() / 5.0

        saved_folds.append({
            "streams": stream_params,
            "ms": ms.astype(np.float32).squeeze(0),
            "ss": ss.astype(np.float32).squeeze(0),
            "mz": mz.astype(np.float32).squeeze(0),
            "sz": sz.astype(np.float32).squeeze(0),
            "state_dict": best_state,
        })

    a, b = _fit_platt(oof_logits, y_pt)
    torch.save({
        "name": name,
        "K": K,
        "n_scalars": n_sc,
        "platt_a": a,
        "platt_b": b,
        "cv_auroc": _roc_auc(y_pt, oof_logits),
        "folds": saved_folds,
    }, export_path)
    eval_probs = {sp: _sigmoid(a * eval_logits[sp] + b) for sp in eval_splits}
    return {
        "name": name,
        "platt_a": round(a, 5),
        "platt_b": round(b, 5),
        "cv_auroc": round(_roc_auc(y_pt, oof_logits), 4),
        "eval_probs": eval_probs,
    }


def _suite_metrics(items: List[Dict[str, Any]], probs: np.ndarray, tau: float = 0.50) -> Dict[str, Any]:
    y = np.array([int(it["label"]) for it in items], dtype=np.int64)
    out: Dict[str, Any] = {
        "auroc": round(_roc_auc(y, probs), 4),
        "pos_accept_05": round(float(np.mean(probs[y == 1] >= tau)), 4),
        "neg_halt_05": round(float(np.mean(probs[y == 0] < tau)), 4),
        "n_pos_false_halt": int(np.sum(probs[y == 1] < tau)),
        "n_neg_halt": int(np.sum(probs[y == 0] < tau)),
    }
    if items and "suite" in items[0]:
        by_s = {}
        for su in sorted(set(it["suite"] for it in items)):
            idx = [i for i, it in enumerate(items) if it["suite"] == su]
            ys, ps = y[idx], probs[idx]
            by_s[su] = {
                "auroc": round(_roc_auc(ys, ps), 4),
                "pos_false_halt": int(np.sum(ps[ys == 1] < tau)),
                "neg_halt": int(np.sum(ps[ys == 0] < tau)),
                "n_pos": int(np.sum(ys == 1)),
                "n_neg": int(np.sum(ys == 0)),
            }
        out["by_suite"] = by_s
    return out


def main() -> None:
    t0 = time.time()
    splits, sl57, sl59 = build_splits()
    d57 = np.load(R57_CACHE)
    d59 = np.load(R59_CACHE)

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

    # 1. Export trained 1-VLM multi-tile and 1-VLM dual-view 10-room models
    mt = _fit_and_export_ridge_gated(
        "trained_1vlm_multitile",
        [d_l8, d_l32, g_l8, g_l32, t_l8, t_l16, t_l32],
        z_5,
        sl59,
        splits,
        OUT_DIR / "multitile_10room_model.pt",
    )
    dv = _fit_and_export_ridge_gated(
        "trained_1vlm_dualview",
        [d_l8, d_l32],
        z_dual[:, None],
        sl59,
        splits,
        OUT_DIR / "dualview_10room_model.pt",
    )

    # 2. Compute 10-room Platt calibration for all 5 zero-shot view aggregations (ZERO feature training)
    pt_sl = sl59["pretrain"]
    y_pt = np.array([int(it["label"]) for it in splits["pretrain"]], dtype=np.int64)
    zs_raw = {
        "zs_1view_global": z_g,
        "zs_2view_dual": z_dual,
        "zs_5view_max": z_max,
        "zs_5view_lse": z_lse,
        "zs_5view_g_plus_max": z_g_plus_max,
    }
    zs_platt_cfg: Dict[str, Any] = {}
    all_methods_probs: Dict[str, Dict[str, np.ndarray]] = {}
    for zname, zvec in zs_raw.items():
        a, b = _fit_platt(zvec[pt_sl], y_pt)
        zs_platt_cfg[zname] = {
            "platt_a": round(a, 6),
            "platt_b": round(b, 6),
            "pretrain_auroc": round(_roc_auc(y_pt, zvec[pt_sl]), 4),
        }
        all_methods_probs[zname] = {sp: _sigmoid(a * zvec[sl59[sp]] + b) for sp in splits if sp != "pretrain"}
    (OUT_DIR / "zs_10room_platt.json").write_text(json.dumps(zs_platt_cfg, indent=2))

    all_methods_probs["trained_1vlm_dualview"] = dv["eval_probs"]
    all_methods_probs["trained_1vlm_multitile"] = mt["eval_probs"]

    # 3. View-matched & threshold-matched comparison across ALL 5 evaluation splits
    y_crn_cal = np.array([int(it["label"]) for it in splits["crn_cal"]], dtype=np.int64)
    y_s54 = np.array([int(it["label"]) for it in splits["r54_simpler"]], dtype=np.int64)
    ep_ids_s54 = np.array([int(it["episode_id"]) for it in splits["r54_simpler"]], dtype=np.int64)

    summary: Dict[str, Any] = {
        "elapsed_s": 0.0,
        "trained_models": {
            "multitile": {"cv_auroc": mt["cv_auroc"], "platt_a": mt["platt_a"], "platt_b": mt["platt_b"]},
            "dualview": {"cv_auroc": dv["cv_auroc"], "platt_a": dv["platt_a"], "platt_b": dv["platt_b"]},
        },
        "zs_10room_platt": zs_platt_cfg,
        "methods": {},
    }

    for mname, sp_probs in all_methods_probs.items():
        entry: Dict[str, Any] = {}
        for sp in ("r52_bench", "libero_4suite", "fresh85", "r54_simpler", "crn_test"):
            entry[sp] = _suite_metrics(splits[sp], sp_probs[sp], tau=0.50)

        # Matched continual-control offline audit at BOTH 10-room disjoint tau=0.50 AND in-room crn_cal tau
        tau_inroom = _best_bal_acc_tau(y_crn_cal, sp_probs["crn_cal"])
        entry["crn_offline_disjoint_tau050"] = _eval_crn_offline(sp_probs["crn_test"], splits["crn_test"], tau=0.50)
        entry["crn_offline_inroom_cal"] = _eval_crn_offline(sp_probs["crn_test"], splits["crn_test"], tau=tau_inroom)

        # SimplerEnv 10-fold LOLO threshold audit (for exact threshold-matched comparison)
        lolo_accept, lolo_halt, lolo_taus, lolo_by_ep = 0, 0, [], {}
        for ep in sorted(set(ep_ids_s54.tolist())):
            tr = (ep_ids_s54 != ep)
            va = (ep_ids_s54 == ep)
            t_fold = _best_bal_acc_tau(y_s54[tr], sp_probs["r54_simpler"][tr])
            lolo_taus.append(round(t_fold, 4))
            lolo_by_ep[str(int(ep))] = round(t_fold, 4)
            lolo_accept += int(np.sum((sp_probs["r54_simpler"][va] >= t_fold) & (y_s54[va] == 1)))
            lolo_halt += int(np.sum((sp_probs["r54_simpler"][va] < t_fold) & (y_s54[va] == 0)))
        entry["r54_simpler_lolo"] = {
            "tau_min": min(lolo_taus),
            "tau_max": max(lolo_taus),
            "taus_by_ep": lolo_by_ep,
            "clean_accept": lolo_accept,
            "absent_halt": lolo_halt,
        }
        summary["methods"][mname] = entry

    summary["elapsed_s"] = round(time.time() - t0, 2)
    out_p = OUT_DIR / "r69_view_matched_audit.json"
    out_p.write_text(json.dumps(summary, indent=2))

    print("\n=== PR69-D VIEW-MATCHED & THRESHOLD-MATCHED AUDIT ===")
    for mname, e in summary["methods"].items():
        b20 = e["r52_bench"]
        b40 = e["libero_4suite"]
        crn_d = e["crn_offline_disjoint_tau050"]
        crn_i = e["crn_offline_inroom_cal"]
        print(
            f"{mname:24s} | LIB20={b20['auroc']:.3f} (Obj={b20['by_suite']['libero_object']['auroc']:.3f}, FH={b20['n_pos_false_halt']}, DH={b20['n_neg_halt']})"
            f" | LIB40={b40['auroc']:.3f} (Obj={b40['by_suite']['libero_object']['auroc']:.3f})"
            f" | F85={e['fresh85']['auroc']:.3f}"
            f" | Simp={e['r54_simpler']['auroc']:.3f}"
            f" | CRN={e['crn_test']['auroc']:.3f} [U_disj={crn_d['utility_ep']:+.3f}, U_inrm={crn_i['utility_ep']:+.3f}]"
        )
    print(f"Saved {out_p} and exported 10-room verifier weights in {summary['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
