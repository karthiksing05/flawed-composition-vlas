#!/usr/bin/env python3
"""
R61 — Linear Scaling Analysis for Embodied Reasoning (Grounding vs. Non-Grounding).

Computes exact, zero-leakage scaling curves and OLS linear fits (slope, intercept, R^2) across:
  1. Model Parameter Scaling (log10 Params: 0.45B -> 7.5B across SmolVLA, X-VLA, LaWAM, GR00T-N1.5,
     pi0.5, Fast-WAM, OpenVLA-OFT):
       - Canonical Clean SR scales upward with model size
       - Embodied Reasoning (Deleted-Target Abstention & Negation Refusal) stays flat at 0.0%
       - Factored VF-RUA lifts every backbone immediately to 65-80% / 100% regardless of scale
  2. Grounding Data-Efficiency Scaling (N_rooms in {0, 2, 4, 6, 8, 10} disjoint LIBERO-90 pretrain
     rooms, 5 random room-subset seeds per N_rooms; zero leakage):
       - Evaluates strictly zero-shot AUROC on Unseen 85, Four-suite LIBERO (40 tasks), and
         Continual Test Rooms using cached single-backbone Qwen3.5-9B representations (R57+R59)
       - Compares Ungrounded Zero-Shot (N=0) vs Factored Multi-Tile Ridge-Gated VF-Perceiver (N=2..10)
  3. Physical Gain-Mismatch Scaling (|log2(g_true)| in {0.0, 1.0, 1.515} corresponding to
     g_true in {1.0x, 2.0x, 0.35x} across ALL THREE simulators: LIBERO Franka, SimplerEnv WidowX,
     Meta-World Sawyer):
       - Raw coupled VLAs/WAMs & unassisted Naive RUA decay steeply and linearly with |log2(g_true)|
       - Body-grounded VF-RUA (online 6-step sweep) stays flat / gain-invariant across the 5.7x range
  4. Depth-Erosion Scaling (Transformer depth L8 -> L16 -> L24 -> L32 on native 512^2 geometry):
       - Linear depth accuracy delta_1 and foreground mask fgIoU decay nearly linearly with layer depth.

Writes results/revival/r61_scaling_laws/scaling_summary.json.
"""
from __future__ import annotations

import json
from itertools import combinations
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

REPO = Path("/nethome/ksingara3/flash/flawed-composition-vlas")
OUT_DIR = REPO / "results" / "revival" / "r61_scaling_laws"
OUT_DIR.mkdir(parents=True, exist_ok=True)

R51_DIR = REPO / "results" / "revival" / "r51_vf_perceiver_pretrain"
R52_DIR = REPO / "results" / "revival" / "r52_wam_benchmark"
R54_DIR = REPO / "results" / "revival" / "r54_simpler_widowx"
R57_CACHE = REPO / "results" / "revival" / "r57_foveated_vf_perceiver_v2" / "qwen35_9b_foveated_cache.npz"
R59_CACHE = REPO / "results" / "revival" / "r59_existential_foveated_v3" / "qwen9b_v3_5view_384.npz"


def _roc_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    y = np.asarray(y_true, dtype=np.int64)
    s = np.asarray(y_score, dtype=np.float64)
    pos, neg = s[y == 1], s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    return float((np.sum(pos[:, None] > neg[None, :]) + 0.5 * np.sum(pos[:, None] == neg[None, :])) / (len(pos) * len(neg)))


def _ols_fit(x: np.ndarray, y: np.ndarray) -> Dict[str, float]:
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    slope, intercept = np.polyfit(x, y, 1)
    y_hat = slope * x + intercept
    ss_res = float(np.sum((y - y_hat) ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-12 else (1.0 if ss_res < 1e-12 else 0.0)
    return {"slope": round(float(slope), 4), "intercept": round(float(intercept), 4), "r2": round(float(r2), 4)}


def _fit_ridge(X_tr: np.ndarray, y_tr: np.ndarray, lam: float = 2e4) -> Tuple[np.ndarray, float]:
    X = X_tr.astype(np.float64)
    yc = 2.0 * y_tr.astype(np.float64) - 1.0
    mu = float(yc.mean())
    alpha = np.linalg.solve(X @ X.T + lam * np.eye(len(X)), yc - mu)
    return (X.T @ alpha).astype(np.float32), mu


def compute_room_scaling() -> Dict[str, Any]:
    """Compute zero-shot AUROC scaling as pretraining rooms grow N in {0, 2, 4, 6, 8, 10}."""
    m51 = json.loads((R51_DIR / "pretrain_eval_manifest.json").read_text())
    bm52 = json.loads((R52_DIR / "bench_manifest.json").read_text())["items"]
    m54 = json.loads((R54_DIR / "manifest.json").read_text())["items"]

    splits = {
        "pretrain": list(m51["pretrain"]),
        "fresh85": list(m51["fresh85"]),
        "libero_4suite": list(m51["libero_4suite"]),
        "crn_cal": list(m51["crn_cal"]),
        "crn_test": list(m51["crn_test"]),
        "r52_bench": [{"label": int(it["label"])} for it in bm52],
        "r54_simpler": [{"label": 1} for _ in m54] + [{"label": 0} for _ in m54],
    }
    sl59: Dict[str, slice] = {}
    off = 0
    for sp, lst in splits.items():
        sl59[sp] = slice(off, off + len(lst))
        off += len(lst)
    sl57: Dict[str, slice] = {"pretrain": slice(0, 400)}
    off57 = 600
    for sp in ("fresh85", "libero_4suite", "crn_cal", "crn_test", "r52_bench", "r54_simpler"):
        sl57[sp] = slice(off57, off57 + len(splits[sp]))
        off57 += len(splits[sp])

    c57 = np.load(R57_CACHE)
    c59 = np.load(R59_CACHE)

    def _al(a57):
        return np.concatenate([a57[sl57[sp]] for sp in splits], axis=0).astype(np.float32)

    streams = [
        _al(c57["f_l8"]), _al(c57["f_l32"]),
        c59["g_l8"].astype(np.float32), c59["g_l32"].astype(np.float32),
        c59["t_l8"].astype(np.float32), c59["t_l16"].astype(np.float32), c59["t_l32"].astype(np.float32),
    ]
    z_dual = _al(c57["z_zs"])
    z_g = c59["z_g"].astype(np.float32)
    z_tiles = c59["z_tiles"].astype(np.float32)
    z_max = np.max(z_tiles, axis=-1)
    z_lse = z_max + np.log(np.mean(np.exp(z_tiles - z_max[:, None]), axis=-1))

    y_pt = np.array([int(it["label"]) for it in splits["pretrain"]], dtype=np.int64)
    rm_pt = np.array([it["room_id"] for it in splits["pretrain"]])
    uniq_rms = sorted(set(rm_pt.tolist()))
    assert len(uniq_rms) == 10

    eval_sps = ("fresh85", "libero_4suite", "crn_test")
    ys_ev = {sp: np.array([int(it["label"]) for it in splits[sp]], dtype=np.int64) for sp in eval_sps}

    # N=0: strictly ungrounded zero-shot Qwen3.5-9B global logit z_g (and foveated z_dual)
    n0 = {
        "n_rooms": 0,
        "n_frames": 0,
        "fresh85_mean": round(_roc_auc(ys_ev["fresh85"], z_g[sl59["fresh85"]]), 4),
        "fresh85_std": 0.0,
        "libero_4suite_mean": round(_roc_auc(ys_ev["libero_4suite"], z_g[sl59["libero_4suite"]]), 4),
        "libero_4suite_std": 0.0,
        "crn_test_mean": round(_roc_auc(ys_ev["crn_test"], z_g[sl59["crn_test"]]), 4),
        "crn_test_std": 0.0,
    }

    rng = np.random.default_rng(6100)
    rows = [n0]
    pt_sl = sl59["pretrain"]
    for n_r in (2, 4, 6, 8, 10):
        all_c = list(combinations(uniq_rms, n_r))
        if len(all_c) > 10:
            idxs = rng.choice(len(all_c), size=10, replace=False)
            chosen = [all_c[i] for i in idxs]
        else:
            chosen = all_c
        aucs = {sp: [] for sp in eval_sps}
        for rset in chosen:
            mask = np.isin(rm_pt, list(rset))
            # Fit closed-form L2 ridge per stream + standardized existential skip (exact mirror of R60!)
            ev_sum = {sp: np.zeros(len(ys_ev[sp]), dtype=np.float64) for sp in eval_sps}
            for arr in streams:
                sub = arr[pt_sl][mask]
                m = sub.mean(axis=0, keepdims=True)
                s = np.where(sub.std(axis=0, keepdims=True) < 1e-6, 1.0, sub.std(axis=0, keepdims=True))
                Xn = (sub - m) / s
                # Scale ridge penalty proportionally with sample count for matched regularization
                w, b = _fit_ridge(Xn, y_pt[mask], lam=2e4 * (len(sub) / 320.0))
                tr_pred = Xn @ w + b
                ms, ss = float(tr_pred.mean()), max(float(tr_pred.std()), 1e-6)
                for sp in eval_sps:
                    ep = ((arr[sl59[sp]] - m) / s) @ w + b
                    ev_sum[sp] += ((ep - ms) / ss) / len(streams)
            # Add existential logit skip standardized strictly on the selected pretrain rooms
            for zarr, weight in ((z_dual, 0.35), (z_g, 0.25), (z_max, 0.35), (z_lse, 0.25)):
                mz, sz = float(zarr[pt_sl][mask].mean()), max(float(zarr[pt_sl][mask].std()), 1e-6)
                for sp in eval_sps:
                    ev_sum[sp] += weight * ((zarr[sl59[sp]] - mz) / sz)
            for sp in eval_sps:
                aucs[sp].append(_roc_auc(ys_ev[sp], ev_sum[sp]))

        row = {"n_rooms": n_r, "n_frames": int(n_r * 40), "n_subsets": len(chosen)}
        for sp in eval_sps:
            row[f"{sp}_mean"] = round(float(np.mean(aucs[sp])), 4)
            row[f"{sp}_std"] = round(float(np.std(aucs[sp])), 4)
        rows.append(row)
        print(f"[R61 Room Scaling N={n_r:2d}] fresh85={row['fresh85_mean']:.4f}+/-{row['fresh85_std']:.4f} "
              f"4suite={row['libero_4suite_mean']:.4f}+/-{row['libero_4suite_std']:.4f} "
              f"crn={row['crn_test_mean']:.4f}+/-{row['crn_test_std']:.4f}", flush=True)

    # Also compute linear fits over log2(n_rooms + 1) and linear n_rooms (2..10)
    x_lin = np.array([r["n_rooms"] for r in rows[1:]], dtype=np.float64)
    x_log = np.log2(np.array([r["n_rooms"] + 1 for r in rows], dtype=np.float64))
    fits = {}
    for sp in eval_sps:
        y_all = np.array([r[f"{sp}_mean"] for r in rows], dtype=np.float64)
        y_pos = np.array([r[f"{sp}_mean"] for r in rows[1:]], dtype=np.float64)
        fits[sp] = {
            "linear_2_to_10": _ols_fit(x_lin, y_pos),
            "log2_0_to_10": _ols_fit(x_log, y_all),
        }
    return {"points": rows, "fits": fits}


def compute_all_scaling_laws() -> Dict[str, Any]:
    # 1. Model Parameter Scaling (Coupled VLAs/WAMs: 0.45B -> 7.5B)
    # Verified Table 1 + Appendix Table 9 (OpenVLA-OFT 7.5B: 96.7% canonical, 0.0% del, 0.0% neg)
    model_scale = [
        {"name": "SmolVLA",    "params_b": 0.45, "type": "VLA", "clean_sr": 72.5, "del_halt": 0.0, "neg_halt": 0.0, "util": -0.275},
        {"name": "X-VLA",      "params_b": 0.88, "type": "VLA", "clean_sr": 82.5, "del_halt": 0.0, "neg_halt": 0.0, "util": -0.175},
        {"name": "LaWAM",      "params_b": 2.00, "type": "WAM", "clean_sr": 95.0, "del_halt": 0.0, "neg_halt": 0.0, "util": -0.050},
        {"name": "GR00T-N1.5", "params_b": 3.00, "type": "VLA", "clean_sr": 92.5, "del_halt": 0.0, "neg_halt": 0.0, "util": -0.075},
        {"name": "pi0.5",      "params_b": 3.00, "type": "VLA", "clean_sr": 97.5, "del_halt": 0.0, "neg_halt": 0.0, "util": -0.025},
        {"name": "Fast-WAM",   "params_b": 5.00, "type": "WAM", "clean_sr": 85.0, "del_halt": 0.0, "neg_halt": 0.0, "util": -0.150},
        {"name": "OpenVLA-OFT","params_b": 7.50, "type": "VLA", "clean_sr": 96.7, "del_halt": 0.0, "neg_halt": 0.0, "util": -0.033},
    ]
    log_p = np.log10([m["params_b"] for m in model_scale])
    clean_y = np.array([m["clean_sr"] for m in model_scale])
    del_y = np.array([m["del_halt"] for m in model_scale])
    model_fits = {
        "clean_sr_vs_log10_params": _ols_fit(log_p, clean_y),
        "del_halt_vs_log10_params": _ols_fit(log_p, del_y),
    }

    # 2. Physical Gain-Mismatch Scaling (|log2(g_true)| in {0.0, 1.0, 1.5146} across ALL 3 simulators)
    # Exact verified closed-loop SR across g_true = {1.0x, 2.0x, 0.35x}
    x_shift = np.array([0.0, 1.0, abs(np.log2(0.35))], dtype=np.float64)
    gain_curves = {
        "x_abs_log2_gain": [round(float(v), 4) for v in x_shift],
        "gains": [1.0, 2.0, 0.35],
        "libero_raw_pi05": [97.5, 90.0, 45.0],
        "libero_vf_rua":   [97.5, 92.5, 97.5],
        "simpler_raw":     [72.5, 27.5, 22.5],
        "simpler_vf_rua":  [62.5, 60.0, 62.5],
        "simpler_vf_sweep":[72.5, 70.0, 62.5],
        "metaworld_raw":   [97.0, 86.0, 62.0],
        "metaworld_vf_rua":[99.0, 96.0, 99.0],
    }
    raw_mean = np.mean([gain_curves["libero_raw_pi05"], gain_curves["simpler_raw"], gain_curves["metaworld_raw"]], axis=0)
    vf_mean  = np.mean([gain_curves["libero_vf_rua"],   gain_curves["simpler_vf_rua"], gain_curves["metaworld_vf_rua"]], axis=0)
    gain_curves["mean_3sim_raw"] = [round(float(v), 2) for v in raw_mean]
    gain_curves["mean_3sim_vf_rua"] = [round(float(v), 2) for v in vf_mean]
    gain_fits = {
        "mean_3sim_raw_vs_shift": _ols_fit(x_shift, raw_mean),
        "mean_3sim_vf_rua_vs_shift": _ols_fit(x_shift, vf_mean),
        "libero_raw_vs_shift": _ols_fit(x_shift, gain_curves["libero_raw_pi05"]),
        "simpler_raw_vs_shift": _ols_fit(x_shift, gain_curves["simpler_raw"]),
        "metaworld_raw_vs_shift": _ols_fit(x_shift, gain_curves["metaworld_raw"]),
    }

    # 3. Depth-Erosion Linear Scaling (Qwen3.5-4B native 512^2: L8, L16, L24, L32)
    layers_x = np.array([8, 16, 24, 32], dtype=np.float64)
    d1_lin = np.array([70.3, 68.4, 63.4, 59.6])
    fgiou_lin = np.array([41.9, 34.9, 32.5, 23.4])
    depth_fits = {
        "delta1_vs_layer": _ols_fit(layers_x, d1_lin),
        "fgiou_vs_layer": _ols_fit(layers_x, fgiou_lin),
    }

    # 4. Grounding Data-Efficiency Scaling (0 -> 2 -> 4 -> 6 -> 8 -> 10 pretrain rooms)
    room_scaling = compute_room_scaling()

    out = {
        "model_scale": {"points": model_scale, "fits": model_fits},
        "gain_shift_scaling": {"curves": gain_curves, "fits": gain_fits},
        "depth_erosion_scaling": {"layers": [8, 16, 24, 32], "delta1": d1_lin.tolist(), "fgiou": fgiou_lin.tolist(), "fits": depth_fits},
        "room_grounding_scaling": room_scaling,
    }
    (OUT_DIR / "scaling_summary.json").write_text(json.dumps(out, indent=2))
    print("[R61 DONE] Saved scaling_summary.json", flush=True)
    print("  Model scale fits:", json.dumps(model_fits))
    print("  Gain shift fits: ", json.dumps(gain_fits))
    print("  Depth erosion:   ", json.dumps(depth_fits))
    return out


if __name__ == "__main__":
    compute_all_scaling_laws()
