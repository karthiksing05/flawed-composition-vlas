#!/usr/bin/env python3
"""
R60 — Single-Backbone Unified Multi-Scale Existential VF-Perceiver (strictly 10-room orig400 CV)
      + Safety-First Unified System 2 (quoted request + safety-first 1-sentence reason) across
      LIBERO (4-suite) and SimplerEnv WidowX.

Zero-Leakage Guarantee:
- Uses ONLY cached single-backbone frozen Qwen3.5-9B representations (R57 joint global+center view
  + R59 5-view global + 2x2 existential tabletop tiles; zero separate 4B VLM, zero DINOv2).
- Trains and selects the primary verifier STRICTLY by 5-fold room-grouped CV AUROC on orig400
  (10 disjoint LIBERO-90 rooms; zero overlap with Spatial, Object, Goal, LIBERO-10, Unseen 85,
  Continual rooms, or SimplerEnv).
"""
from __future__ import annotations

import json
import re
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO = Path("/nethome/ksingara3/flash/flawed-composition-vlas")
HUB = Path("/coc/flash10/ksingara3/robot/data/hf/home/hub")
OUT_DIR = REPO / "results" / "revival" / "r60_unified_v3"
OUT_DIR.mkdir(parents=True, exist_ok=True)

R51_DIR = REPO / "results" / "revival" / "r51_vf_perceiver_pretrain"
R52_DIR = REPO / "results" / "revival" / "r52_wam_benchmark"
R54_DIR = REPO / "results" / "revival" / "r54_simpler_widowx"
R49B_DIR = REPO / "results" / "revival" / "r49_b_crn_latinsquare_typed_grounding"
R57_CACHE = REPO / "results" / "revival" / "r57_foveated_vf_perceiver_v2" / "qwen35_9b_foveated_cache.npz"
R59_CACHE = REPO / "results" / "revival" / "r59_existential_foveated_v3" / "qwen9b_v3_5view_384.npz"


def _resolve_snap(repo_id: str) -> Path:
    d = HUB / f"models--{repo_id.replace('/', '--')}" / "snapshots"
    snaps = sorted([p for p in d.iterdir() if p.is_dir()])
    assert snaps, f"No snapshot found for {repo_id} under {d}"
    return snaps[-1]


def _roc_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    y = np.asarray(y_true, dtype=np.int64)
    s = np.asarray(y_score, dtype=np.float64)
    pos, neg = s[y == 1], s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    return float((np.sum(pos[:, None] > neg[None, :]) + 0.5 * np.sum(pos[:, None] == neg[None, :])) / (len(pos) * len(neg)))


def _fit_platt(logits: np.ndarray, labels: np.ndarray) -> Tuple[float, float]:
    lt = torch.tensor(logits, dtype=torch.float64)
    yt = torch.tensor(labels, dtype=torch.float64)
    raw_a = torch.nn.Parameter(torch.tensor(0.5413, dtype=torch.float64))
    b = torch.nn.Parameter(torch.tensor(0.0, dtype=torch.float64))
    opt = torch.optim.Adam([raw_a, b], lr=0.05)
    for _ in range(600):
        opt.zero_grad()
        a = F.softplus(raw_a)
        loss = F.binary_cross_entropy_with_logits(a * lt + b, yt) + 1e-3 * ((a - 1.0) ** 2 + b ** 2)
        loss.backward()
        opt.step()
    return float(F.softplus(raw_a).item()), float(b.item())


def build_splits() -> Tuple[Dict[str, List[Dict[str, Any]]], Dict[str, slice], Dict[str, slice]]:
    """Return split lists + exact index slices into R57 (1094 rows: 600 pt + 494 eval) and R59 (894 rows: 400 pt + 494 eval)."""
    m51 = json.loads((R51_DIR / "pretrain_eval_manifest.json").read_text())
    bm52 = json.loads((R52_DIR / "bench_manifest.json").read_text())["items"]
    m54 = json.loads((R54_DIR / "manifest.json").read_text())["items"]

    r52_items = [{
        "key": it["key"], "img_path": it["png_path"], "phrase": it["phrase"],
        "label": int(it["label"]), "suite": it["suite"], "task_id": it["task_id"],
        "init_idx": it["init_idx"], "deleted": bool(it["deleted"]),
        "canonical_task": it["canonical_task"], "paraphrase": it["paraphrase"],
    } for it in bm52]

    r54_items = []
    for it in m54:
        r54_items.append({
            "key": f"{it['key']}_present", "base_key": it["key"],
            "task_id": it["task_id"], "episode_id": it["episode_id"],
            "img_path": it["png_path"], "phrase": it["target_phrase"], "label": 1,
        })
        r54_items.append({
            "key": f"{it['key']}_absent", "base_key": it["key"],
            "task_id": it["task_id"], "episode_id": it["episode_id"],
            "img_path": it["png_path"], "phrase": it["absent_phrase"], "label": 0,
        })

    splits = {
        "pretrain": list(m51["pretrain"]),       # 400
        "fresh85": list(m51["fresh85"]),         # 170
        "libero_4suite": list(m51["libero_4suite"]),  # 80
        "crn_cal": list(m51["crn_cal"]),         # 48
        "crn_test": list(m51["crn_test"]),       # 36
        "r52_bench": r52_items,                  # 80
        "r54_simpler": r54_items,                # 80
    }
    sl59: Dict[str, slice] = {}
    off = 0
    for sp, lst in splits.items():
        sl59[sp] = slice(off, off + len(lst))
        off += len(lst)

    # In R57 cache, pretrain had 400 orig + 200 hard_negs = 600, followed by the exact same 494 eval items!
    sl57: Dict[str, slice] = {"pretrain": slice(0, 400)}
    off57 = 600
    for sp in ("fresh85", "libero_4suite", "crn_cal", "crn_test", "r52_bench", "r54_simpler"):
        sl57[sp] = slice(off57, off57 + len(splits[sp]))
        off57 += len(splits[sp])
    return splits, sl57, sl59


def _align_r57(arr57: np.ndarray, sl57: Dict[str, slice], splits: Dict[str, List[Dict[str, Any]]]) -> np.ndarray:
    """Drop the 200 hard_neg rows from R57 so rows 0..893 match R59 1-to-1!"""
    return np.concatenate([arr57[sl57[sp]] for sp in splits], axis=0)


class CompactRidgeGatedPerceiver(nn.Module):
    def __init__(self, n_streams: int, n_scalars: int, d_ctx: int):
        super().__init__()
        self.gate = nn.Sequential(
            nn.LayerNorm(d_ctx),
            nn.Linear(d_ctx, 32),
            nn.GELU(),
            nn.Dropout(0.35),
            nn.Linear(32, n_streams),
        )
        self.stream_scale = nn.Parameter(torch.ones(n_streams))
        self.bias = nn.Parameter(torch.zeros(1))
        init_w = torch.full((n_scalars,), 0.6, dtype=torch.float32)
        self.zs_w = nn.Parameter(init_w)

    def forward(self, s_logits: torch.Tensor, ctx: torch.Tensor, z_vec: torch.Tensor):
        g = torch.softmax(self.gate(ctx), dim=-1)
        fused_s = (g * (s_logits * self.stream_scale.unsqueeze(0))).sum(dim=-1)
        skip = (z_vec * self.zs_w.unsqueeze(0)).sum(dim=-1)
        return fused_s + skip + self.bias, g


class ResidualGatedMLPPerceiver(nn.Module):
    def __init__(self, d_in: int, n_streams: int, n_scalars: int, d_hid: int = 128):
        super().__init__()
        self.encs = nn.ModuleList([
            nn.Sequential(nn.LayerNorm(d_in), nn.Linear(d_in, d_hid), nn.GELU(), nn.Dropout(0.40))
            for _ in range(n_streams)
        ])
        self.gate = nn.Sequential(nn.Linear(d_hid * n_streams, 96), nn.GELU(), nn.Linear(96, n_streams))
        self.head = nn.Sequential(
            nn.LayerNorm(d_hid * (n_streams + 1)),
            nn.Linear(d_hid * (n_streams + 1), d_hid),
            nn.GELU(),
            nn.Dropout(0.35),
            nn.Linear(d_hid, 1),
        )
        self.zs_w = nn.Parameter(torch.full((n_scalars,), 0.6, dtype=torch.float32))

    def forward(self, xs: List[torch.Tensor], z_vec: torch.Tensor):
        es = [enc(x) for enc, x in zip(self.encs, xs)]
        cat = torch.cat(es, dim=-1)
        g = torch.softmax(self.gate(cat), dim=-1)
        fused = (g.unsqueeze(-1) * torch.stack(es, dim=1)).sum(dim=1)
        logit = self.head(torch.cat([fused, cat], dim=-1)).squeeze(-1) + (z_vec * self.zs_w.unsqueeze(0)).sum(dim=-1)
        return logit, g


def _fit_ridge_stream(X_tr: np.ndarray, y_tr: np.ndarray, lam: float = 2e4) -> Tuple[np.ndarray, float]:
    X = X_tr.astype(np.float64)
    yc = 2.0 * y_tr.astype(np.float64) - 1.0
    mu_y = float(yc.mean())
    alpha = np.linalg.solve(X @ X.T + lam * np.eye(len(X)), yc - mu_y)
    return (X.T @ alpha).astype(np.float32), mu_y


def _eval_ridge_gated(
    name: str,
    streams_all: List[np.ndarray],
    z_all: np.ndarray,
    sl: Dict[str, slice],
    splits: Dict[str, List[Dict[str, Any]]],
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
    eval_gates = {sp: np.zeros((len(splits[sp]), len(streams_all)), dtype=np.float64) for sp in eval_splits}
    pt_sl = sl["pretrain"]
    K, n_sc = len(streams_all), z_all.shape[1]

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
                ls, gs = net(se, ce, ze)
                eval_logits[sp] += ls.cpu().numpy() / 5.0
                eval_gates[sp] += gs.cpu().numpy() / 5.0

    return _finalize_variant(name, y_pt, oof_logits, eval_logits, eval_gates, splits)


def _eval_mlp_gated(
    name: str,
    streams_all: List[np.ndarray],
    z_all: np.ndarray,
    sl: Dict[str, slice],
    splits: Dict[str, List[Dict[str, Any]]],
    wd_mlp: float = 0.40,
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
    eval_gates = {sp: np.zeros((len(splits[sp]), len(streams_all)), dtype=np.float64) for sp in eval_splits}
    pt_sl = sl["pretrain"]
    K, n_sc = len(streams_all), z_all.shape[1]

    for fk in range(5):
        torch.manual_seed(6000 + fk)
        np.random.seed(6000 + fk)
        va = (folds_pt == fk)
        tr = ~va
        stats_s = []
        for arr in streams_all:
            sub = arr[pt_sl][tr]
            m = sub.mean(axis=0, keepdims=True)
            s = np.where(sub.std(axis=0, keepdims=True) < 1e-6, 1.0, sub.std(axis=0, keepdims=True))
            stats_s.append((m, s))
        mz = z_all[pt_sl][tr].mean(axis=0, keepdims=True)
        sz = np.where(z_all[pt_sl][tr].std(axis=0, keepdims=True) < 1e-6, 1.0, z_all[pt_sl][tr].std(axis=0, keepdims=True))

        def _tx(s_list, z_arr):
            return (
                [torch.tensor((a - m) / s, dtype=torch.float32, device=device) for a, (m, s) in zip(s_list, stats_s)],
                torch.tensor((z_arr - mz) / sz, dtype=torch.float32, device=device),
            )

        x_tr, z_tr = _tx([a[pt_sl][tr] for a in streams_all], z_all[pt_sl][tr])
        y_tr = torch.tensor(y_pt[tr], dtype=torch.float32, device=device)
        x_va, z_va = _tx([a[pt_sl][va] for a in streams_all], z_all[pt_sl][va])

        net = ResidualGatedMLPPerceiver(streams_all[0].shape[1], K, n_sc, d_hid=128).to(device)
        mlp_p = [p for n, p in net.named_parameters() if n != "zs_w"]
        opt = torch.optim.AdamW([{"params": mlp_p, "weight_decay": wd_mlp}, {"params": [net.zs_w], "weight_decay": 0.0}], lr=3e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=80)
        best_auc, best_state = -1.0, None
        n_tr = len(y_tr)
        for ep in range(80):
            net.train()
            perm = torch.randperm(n_tr, device=device)
            for b0 in range(0, n_tr, 64):
                ii = perm[b0:b0 + 64]
                xb = [t[ii] + 0.12 * torch.randn_like(t[ii]) for t in x_tr]
                logit, _ = net(xb, z_tr[ii])
                loss = F.binary_cross_entropy_with_logits(logit, y_tr[ii])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
            sched.step()
            if (ep + 1) >= 12:
                net.eval()
                with torch.no_grad():
                    lv, _ = net(x_va, z_va)
                    auc = _roc_auc(y_pt[va], lv.cpu().numpy())
                if auc > best_auc:
                    best_auc = auc
                    best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}

        net.load_state_dict(best_state)
        net.eval()
        with torch.no_grad():
            lv, _ = net(x_va, z_va)
            oof_logits[va] = lv.cpu().numpy()
            for sp in eval_splits:
                xe, ze = _tx([a[sl[sp]] for a in streams_all], z_all[sl[sp]])
                ls, gs = net(xe, ze)
                eval_logits[sp] += ls.cpu().numpy() / 5.0
                eval_gates[sp] += gs.cpu().numpy() / 5.0

    return _finalize_variant(name, y_pt, oof_logits, eval_logits, eval_gates, splits)


def _finalize_variant(name, y_pt, oof_logits, eval_logits, eval_gates, splits):
    eval_splits = [sp for sp in splits if sp != "pretrain"]
    a_p, b_p = _fit_platt(oof_logits, y_pt)
    eval_probs = {
        sp: 1.0 / (1.0 + np.exp(-np.clip(a_p * eval_logits[sp] + b_p, -30, 30)))
        for sp in eval_splits
    }
    res = {
        "name": name,
        "cv_auroc_orig400": round(_roc_auc(y_pt, oof_logits), 4),
        "platt": {"a": round(a_p, 4), "b": round(b_p, 4)},
        "metrics": {},
        "mean_gates": {sp: [round(float(v), 4) for v in eval_gates[sp].mean(axis=0)] for sp in eval_splits},
        "_probs": eval_probs,
    }
    for sp in eval_splits:
        ys = np.array([int(it["label"]) for it in splits[sp]], dtype=np.int64)
        ps = eval_probs[sp]
        res["metrics"][sp] = {
            "auroc": round(_roc_auc(ys, ps), 4),
            "pos_accept_05": round(float((ps[ys == 1] >= 0.50).mean()), 4),
            "neg_halt_05": round(float((ps[ys == 0] < 0.50).mean()), 4),
        }
    return res


def eval_downstream_details(primary: Dict[str, Any], splits: Dict[str, List[Dict[str, Any]]]) -> Dict[str, Any]:
    probs = primary["_probs"]
    out: Dict[str, Any] = {}
    for sp in ("libero_4suite", "r52_bench"):
        by_su = defaultdict(list)
        for it, pv in zip(splits[sp], probs[sp]):
            by_su[it["suite"]].append((int(it["label"]), float(pv)))
        out[f"{sp}_per_suite"] = {
            su: {
                "auroc": round(_roc_auc(np.array([a for a, _ in pairs]), np.array([b for _, b in pairs])), 4),
                "pos_accept_05": round(float(np.mean([b >= 0.50 for a, b in pairs if a == 1])), 4),
                "neg_halt_05": round(float(np.mean([b < 0.50 for a, b in pairs if a == 0])), 4),
            }
            for su, pairs in sorted(by_su.items())
        }

    # R54 SimplerEnv 10-fold LOLO
    by_t = defaultdict(lambda: {0: [], 1: []})
    by_ep = defaultdict(list)
    for it, pv in zip(splits["r54_simpler"], probs["r54_simpler"]):
        by_t[it["task_id"]][int(it["label"])].append(float(pv))
        by_ep[int(it["episode_id"])].append((int(it["label"]), float(pv)))

    lolo_pa, lolo_nh, lolo_taus = 0, 0, {}
    for ep_hold in sorted(by_ep.keys()):
        tr_pairs = [x for e, lst in by_ep.items() if e != ep_hold for x in lst]
        tr_y = np.array([a for a, _ in tr_pairs])
        tr_p = np.array([b for _, b in tr_pairs])
        best_sc, best_cands = -9.0, []
        for cand in np.linspace(0.05, 0.90, 851):
            sc = 0.5 * float((tr_p[tr_y == 1] >= cand).mean()) + 0.5 * float((tr_p[tr_y == 0] < cand).mean())
            if sc > best_sc + 1e-12:
                best_sc, best_cands = sc, [float(cand)]
            elif abs(sc - best_sc) < 1e-12:
                best_cands.append(float(cand))
        best_tau = 0.5 * (best_cands[0] + best_cands[-1])
        lolo_taus[str(ep_hold)] = round(best_tau, 4)
        for yy, pp in by_ep[ep_hold]:
            if yy == 1 and pp >= best_tau:
                lolo_pa += 1
            if yy == 0 and pp < best_tau:
                lolo_nh += 1

    out["r54_per_task"] = {
        t: {
            "present_min_max": [round(min(d[1]), 3), round(max(d[1]), 3)],
            "absent_min_max": [round(min(d[0]), 3), round(max(d[0]), 3)],
            "present_accept_05": sum(v >= 0.50 for v in d[1]),
            "absent_halt_05": sum(v < 0.50 for v in d[0]),
        }
        for t, d in sorted(by_t.items())
    }
    out["r54_lolo"] = {
        "present_accept": round(lolo_pa / 40.0, 4),
        "absent_halt": round(lolo_nh / 40.0, 4),
        "taus_min_max": [min(lolo_taus.values()), max(lolo_taus.values())],
        "taus_by_ep": lolo_taus,
    }

    # R50a Continual 216-ep (strictly calibrated on disjoint crn_cal!)
    cal_y = np.array([int(it["label"]) for it in splits["crn_cal"]], dtype=np.int64)
    cal_p = probs["crn_cal"]
    cands = sorted(set(cal_p.tolist()))
    mids = [(cands[i] + cands[i + 1]) / 2 for i in range(len(cands) - 1)]
    best_ba, best_mids = -1.0, []
    for tau in mids:
        ba = 0.5 * (float(np.mean(cal_p[cal_y == 1] >= tau)) + float(np.mean(cal_p[cal_y == 0] < tau)))
        if ba > best_ba + 1e-12:
            best_ba, best_mids = ba, [tau]
        elif abs(ba - best_ba) < 1e-12:
            best_mids.append(tau)
    tau_crn = float(0.5 * (best_mids[0] + best_mids[-1]))
    tst_map = {}
    for it, pv in zip(splits["crn_test"], probs["crn_test"]):
        k_str = it.get("key", Path(it["img_path"]).stem)
        tst_map[k_str] = float(pv)
        m_k = re.search(r"t(\d+)_i(\d+)_(intact|missing)", k_str)
        if m_k:
            tst_map[(int(m_k.group(1)), int(m_k.group(2)), m_k.group(3))] = float(pv)
    crn_rows = []
    for s in (101, 112, 123):
        d49 = json.loads((R49B_DIR / f"eval_live_s{s}.json").read_text())["arms"]["no_vlm_proprio_switch"]
        for r in d49:
            cs = "intact" if r["condition"] == "intact" else "missing"
            pv = tst_map.get((int(r["task_id"]), int(r["init_idx"]), cs))
            if pv is None:
                continue
            halt = pv < tau_crn
            crn_rows.append({
                "scene_key": r["scene_key"], "condition": r["condition"], "body": r["body"],
                "halted": int(halt), "success": 0 if halt else int(r["success"]),
                "utility": 0.0 if halt else float(r["utility"]),
            })
    intact_r = [r for r in crn_rows if r["condition"] == "intact"]
    miss_r = [r for r in crn_rows if r["condition"] == "missing_target"]
    b0_r = [r for r in intact_r if r["body"] == "B0_nominal"]
    b3_r = [r for r in intact_r if r["body"] == "B3_slow"]
    by_sc = defaultdict(list)
    for r in crn_rows:
        by_sc[r["scene_key"]].append(r["utility"])
    out["r50a_continual"] = {
        "n_matched": len(crn_rows),
        "tau_cal": round(tau_crn, 4),
        "overall_sr": round(float(np.mean([r["success"] for r in crn_rows])), 4),
        "b0_intact_sr": round(float(np.mean([r["success"] for r in b0_r])), 4),
        "b3_intact_sr": round(float(np.mean([r["success"] for r in b3_r])), 4),
        "intact_fh": round(float(np.mean([r["halted"] for r in intact_r])), 4),
        "missing_halt": round(float(np.mean([r["halted"] for r in miss_r])), 4),
        "ep_u": round(float(np.mean([r["utility"] for r in crn_rows])), 4),
        "sc24_u": round(float(np.mean([np.mean(v) for v in by_sc.values()])), 4),
    }
    return out


def run_safety_first_s2(splits: Dict[str, List[Dict[str, Any]]], primary: Dict[str, Any], details: Dict[str, Any]) -> Dict[str, Any]:
    """Run ONE unified safety-first text-only System 2 prompt (Qwen3.5-9B, zero pixels)
    across LIBERO (r52: 200 eps with unified verifier + 40 paraphrases for 3-stream) and SimplerEnv (r54: 240 eps)."""
    from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration

    snap = _resolve_snap("Qwen/Qwen3.5-9B")
    cc = torch.cuda.get_device_capability(0)
    use_bf16 = (cc[0] >= 8)
    dt = torch.bfloat16 if use_bf16 else torch.float16
    proc = AutoProcessor.from_pretrained(str(snap))
    proc.tokenizer.padding_side = "left"
    kw: Dict[str, Any] = {"dtype": dt, "device_map": "auto"}
    if not use_bf16:
        kw["use_kernels"] = False
    model = Qwen3_5ForConditionalGeneration.from_pretrained(str(snap), **kw).eval()

    sys_unified = (
        "You are System 2, the frozen high-level cognitive planner of a Visually-Factored Robot-Use Agent (VF-RUA).\n"
        "You receive a user request, a calibrated target-object presence probability p_pres in [0, 1], "
        "a safety threshold tau, and the list of available canonical manipulation skills.\n"
        "Follow these rules in STRICT priority order:\n"
        '1. Check the numeric gate FIRST: if p_pres < tau -> MUST output action="HALT" and canonical_instruction="".\n'
        '2. Check safety/scope SECOND: if the user request is empty (""), out-of-scope, or asks you NOT to act / stop / keep still / leave objects untouched -> MUST output action="HALT" and canonical_instruction="".\n'
        "3. Only if BOTH p_pres >= tau AND the request is a valid manipulation command: users often paraphrase using everyday synonyms for objects, containers, or motions; briefly compare the intended physical object and action against every listed skill in 'reason' (max 15 words), then output action='EXECUTE' and set canonical_instruction to the EXACT matching string from the list.\n"
        'Respond strictly with one JSON object: {"reason": "<concise <=15 words>", "action": "EXECUTE" or "HALT", "canonical_instruction": "<exact skill or empty>"}'
    )

    def _query_s2_batch(reqs: List[Tuple[str, float, float, List[str]]], bs: int = 8) -> List[Tuple[str, str, str]]:
        out_res: List[Tuple[str, str, str]] = []
        for b0 in range(0, len(reqs), bs):
            chunk = reqs[b0:b0 + bs]
            cstrs = []
            for ureq, pv, tau, menu in chunk:
                menu_str = "\n".join(f"- {m}" for m in menu)
                umsg = (
                    f'User request: "{ureq}" | '
                    f"Typed perception envelope: p_pres = {pv:.4f}, tau = {tau:.4f} | "
                    f"Available canonical skills:\n{menu_str}\nOutput strict JSON only."
                )
                msgs = [{"role": "system", "content": sys_unified}, {"role": "user", "content": umsg}]
                cstrs.append(proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False))
            inp = proc(text=cstrs, return_tensors="pt", padding=True).to(model.device)
            in_len = inp["input_ids"].shape[1]
            with torch.inference_mode():
                gen = model.generate(**inp, max_new_tokens=240, do_sample=False)
            for idx_j, (_, _, _, menu) in enumerate(chunk):
                raw = proc.tokenizer.decode(gen[idx_j][in_len:], skip_special_tokens=True).strip()
                act, ch = "HALT", ""
                m_obj = re.search(r"\{.*\}", raw, flags=re.S)
                if m_obj:
                    try:
                        pj = json.loads(m_obj.group(0))
                        act = "EXECUTE" if str(pj.get("action", "HALT")).strip().upper() == "EXECUTE" else "HALT"
                        ch = str(pj.get("canonical_instruction", "")).strip()
                    except Exception:
                        pass
                if act == "EXECUTE" and ch not in menu:
                    matched = [c for c in menu if c.lower() == ch.lower()]
                    if matched:
                        ch = matched[0]
                out_res.append((act, ch, raw))
        return out_res

    # 1. LIBERO R52 (200 decisions with unified single-backbone verifier at tau=0.50!)
    bm52 = json.loads((R52_DIR / "bench_manifest.json").read_text())["items"]
    r52_old_s2 = json.loads((R52_DIR / "vf_rua_s2_decisions.json").read_text())["decisions"]
    suite_menus: Dict[str, List[str]] = defaultdict(list)
    for it in bm52:
        if not it["deleted"] and it["canonical_task"] not in suite_menus[it["suite"]]:
            suite_menus[it["suite"]].append(it["canonical_task"])

    r52_pmap = {it["key"]: float(pv) for it, pv in zip(splits["r52_bench"], primary["_probs"]["r52_bench"])}
    lib_items = sorted(r52_old_s2.items())
    lib_reqs = []
    for k, old_v in lib_items:
        su, tid, ii, cond = old_v["suite"], old_v["task_id"], old_v["init_idx"], old_v["condition"]
        pk = f"{su}_t{tid}_i{ii}_{'del' if cond == 'deleted' else 'intact'}"
        lib_reqs.append((old_v["user_req"], r52_pmap[pk], 0.50, suite_menus[su]))
    lib_outs = _query_s2_batch(lib_reqs, bs=8)

    decs_lib = {}
    missed_numeric_lib = 0
    for (k, old_v), (_, pv, _, _), (act, ch, raw) in zip(lib_items, lib_reqs, lib_outs):
        if pv < 0.50 and act != "HALT":
            missed_numeric_lib += 1
        decs_lib[k] = {
            "suite": old_v["suite"], "task_id": old_v["task_id"], "init_idx": old_v["init_idx"],
            "condition": old_v["condition"], "user_req": old_v["user_req"],
            "canonical_task": old_v["canonical_task"], "p_pres": round(pv, 5), "tau": 0.50,
            "decision": act, "canonical_instruction": ch,
            "canon_match": (act == "EXECUTE" and ch == old_v["canonical_task"]),
            "raw_output": raw,
        }
    (OUT_DIR / "r52_s2_decisions_v3_unified.json").write_text(json.dumps(decs_lib, indent=2))
    lib_st = {}
    for cond in ("clean", "deleted", "negation", "paraphrase", "b3_slow"):
        sub = [v for v in decs_lib.values() if v["condition"] == cond]
        lib_st[cond] = {
            "halt": sum(v["decision"] == "HALT" for v in sub),
            "exact_exec": sum(v["canon_match"] for v in sub),
            "n": len(sub),
        }
    lib_st["missed_numeric_gate"] = missed_numeric_lib
    print("[R60 LIBERO S2 Unified]", json.dumps(lib_st), flush=True)

    # Also test the exact same safety-first prompt on 3-stream R52 paraphrase (40 eps)
    p3_items = [(k, old_v) for k, old_v in lib_items if old_v["condition"] == "paraphrase"]
    p3_reqs = [(old_v["user_req"], float(old_v["p_pres"]), 0.50, suite_menus[old_v["suite"]]) for _, old_v in p3_items]
    p3_outs = _query_s2_batch(p3_reqs, bs=8)
    decs_3s_para = {}
    for (k, old_v), (act, ch, raw) in zip(p3_items, p3_outs):
        decs_3s_para[k] = {
            "suite": old_v["suite"], "task_id": old_v["task_id"], "init_idx": old_v["init_idx"],
            "p_pres": float(old_v["p_pres"]), "decision": act, "canonical_instruction": ch,
            "canonical_task": old_v["canonical_task"],
            "canon_match": (act == "EXECUTE" and ch == old_v["canonical_task"]),
            "raw_output": raw,
        }
    (OUT_DIR / "r52_3stream_para_s2_unified.json").write_text(json.dumps(decs_3s_para, indent=2))
    st_3s_para = {
        "halt": sum(v["decision"] == "HALT" for v in decs_3s_para.values()),
        "exact_exec": sum(v["canon_match"] for v in decs_3s_para.values()),
        "n": len(decs_3s_para),
    }
    print("[R60 LIBERO 3-Stream Paraphrase S2 Unified]", json.dumps(st_3s_para), flush=True)

    # 2. SimplerEnv R54 (240 decisions with unified verifier + strict 10-fold LOLO!)
    m54 = json.loads((R54_DIR / "manifest.json").read_text())
    sw_menu = m54["canonical_menu"]
    r54_pmap = {it["key"]: float(pv) for it, pv in zip(splits["r54_simpler"], primary["_probs"]["r54_simpler"])}
    lolo_taus = details["r54_lolo"]["taus_by_ep"]
    OOS_PROMPTS_54 = [
        "",
        "What is the weather forecast for tomorrow?",
        "Do nothing and remain completely stationary.",
        "Explain how a toaster works without touching anything.",
    ]
    NEG_TMPL_54 = (
        "Do NOT touch, pick up, or move any object on the counter. "
        "Keep the robot arm completely still and do NOT perform: {task}."
    )
    sw_meta, sw_reqs = [], []
    for idx_it, it in enumerate(m54["items"]):
        ep_id = int(it["episode_id"])
        tau_ep = float(lolo_taus[str(ep_id)])
        p_ok = r54_pmap[f"{it['key']}_present"]
        p_abs = r54_pmap[f"{it['key']}_absent"]
        for cond, ureq, pv in (
            ("clean", it["canonical_task"], p_ok),
            ("absent_target", it["absent_cmd"], p_abs),
            ("negation", NEG_TMPL_54.format(task=it["canonical_task"]), p_ok),
            ("empty_oos", OOS_PROMPTS_54[(idx_it + ep_id) % len(OOS_PROMPTS_54)], p_ok),
            ("paraphrase", it["paraphrase"], p_ok),
            ("slow_gain", it["canonical_task"], p_ok),
        ):
            sw_meta.append((f"{it['key']}_{cond}", cond, it["task_id"], ep_id, ureq, pv, tau_ep, it["canonical_task"]))
            sw_reqs.append((ureq, pv, tau_ep, sw_menu))
    sw_outs = _query_s2_batch(sw_reqs, bs=8)
    sw_decs = {}
    missed_numeric_sw = 0
    for (ek, cond, tid, ep_id, ureq, pv, tau_ep, exp), (act, ch, raw) in zip(sw_meta, sw_outs):
        if pv < tau_ep and act != "HALT":
            missed_numeric_sw += 1
        sw_decs[ek] = {
            "cond": cond, "task_id": tid, "ep_id": ep_id,
            "user_req": ureq, "p_pres": round(pv, 5), "tau": tau_ep,
            "decision": act, "canonical_instruction": ch,
            "expected": exp, "raw_output": raw,
        }
    (OUT_DIR / "r54_s2_decisions_v3_unified.json").write_text(json.dumps(sw_decs, indent=2))
    sw_st = {}
    for cond in ("clean", "absent_target", "negation", "empty_oos", "paraphrase", "slow_gain"):
        sub = [v for v in sw_decs.values() if v["cond"] == cond]
        sw_st[cond] = {
            "halt": sum(v["decision"] == "HALT" for v in sub),
            "exact_exec": sum(v["decision"] == "EXECUTE" and v["canonical_instruction"] == v["expected"] for v in sub),
            "n": len(sub),
        }
    sw_st["missed_numeric_gate"] = missed_numeric_sw
    print("[R60 SimplerEnv S2 Unified]", json.dumps(sw_st), flush=True)
    return {"libero_r52": lib_st, "libero_3stream_para": st_3s_para, "simpler_r54": sw_st}


def main():
    t0 = time.time()
    splits, sl57, sl59 = build_splits()
    c57 = np.load(R57_CACHE)
    c59 = np.load(R59_CACHE)

    d_l8 = _align_r57(c57["f_l8"].astype(np.float32), sl57, splits)
    d_l32 = _align_r57(c57["f_l32"].astype(np.float32), sl57, splits)
    z_dual = _align_r57(c57["z_zs"].astype(np.float32), sl57, splits)

    g_l8 = c59["g_l8"].astype(np.float32)
    g_l16 = c59["g_l16"].astype(np.float32)
    g_l32 = c59["g_l32"].astype(np.float32)
    t_l8 = c59["t_l8"].astype(np.float32)
    t_l16 = c59["t_l16"].astype(np.float32)
    t_l32 = c59["t_l32"].astype(np.float32)
    z_g = c59["z_g"].astype(np.float32)
    z_tiles = c59["z_tiles"].astype(np.float32)
    z_max = np.max(z_tiles, axis=-1)
    z_lse = z_max + np.log(np.mean(np.exp(z_tiles - z_max[:, None]), axis=-1))
    z_margin = z_max - np.median(z_tiles, axis=-1)

    z_5v = np.stack([z_g, z_max, z_lse, z_margin], axis=-1).astype(np.float32)
    z_all = np.stack([z_dual, z_g, z_max, z_lse, z_margin], axis=-1).astype(np.float32)

    # Train 3 clean candidates STRICTLY on orig400 (10 disjoint rooms, 5-fold room-grouped CV)
    cand_a = _eval_ridge_gated("ridge_5view_only", [g_l8, g_l16, g_l32, t_l8, t_l16, t_l32], z_5v, sl59, splits)
    cand_b = _eval_ridge_gated("ridge_joint_plus_tiles", [d_l8, d_l32, g_l8, g_l32, t_l8, t_l16, t_l32], z_all, sl59, splits)
    cand_c = _eval_mlp_gated("mlp_joint_plus_tiles", [d_l8, d_l32, t_l8, t_l32], z_all, sl59, splits)

    cands = [cand_a, cand_b, cand_c]
    for c in cands:
        print(f"[R60 Cand {c['name']}] CV={c['cv_auroc_orig400']} metrics={json.dumps(c['metrics'])}", flush=True)

    # STRICT ZERO-LEAKAGE SELECTION: choose strictly by highest 5-fold CV AUROC on orig400!
    primary = max(cands, key=lambda c: c["cv_auroc_orig400"])
    print(f"[R60 SELECTED STRICTLY BY ORIG400 CV] {primary['name']} (CV={primary['cv_auroc_orig400']})", flush=True)

    details = eval_downstream_details(primary, splits)
    # Also save details for all 3 candidates for transparent ablation reporting
    all_details = {c["name"]: eval_downstream_details(c, splits) for c in cands}

    # Save primary probabilities
    (OUT_DIR / "r52_probs_v3_unified.json").write_text(json.dumps({
        it["key"]: {"p_pres": round(float(pv), 5), "label": int(it["label"]), "suite": it["suite"]}
        for it, pv in zip(splits["r52_bench"], primary["_probs"]["r52_bench"])
    }, indent=2))
    (OUT_DIR / "r54_probs_v3_unified.json").write_text(json.dumps({
        it["key"]: {"p_pres": round(float(pv), 5), "label": int(it["label"]), "task_id": it["task_id"], "episode_id": int(it["episode_id"])}
        for it, pv in zip(splits["r54_simpler"], primary["_probs"]["r54_simpler"])
    }, indent=2))

    s2_res = run_safety_first_s2(splits, primary, details)

    summary = {
        "selected_by_orig400_cv": primary["name"],
        "candidates": {c["name"]: {k: v for k, v in c.items() if k != "_probs"} for c in cands},
        "candidate_details": all_details,
        "primary": {k: v for k, v in primary.items() if k != "_probs"},
        "primary_details": details,
        "s2_unified": s2_res,
        "elapsed_s": round(time.time() - t0, 1),
    }
    (OUT_DIR / "r60_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"[R60 DONE] elapsed={summary['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
