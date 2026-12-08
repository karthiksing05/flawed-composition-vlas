"""Pure-CPU Post-R8 Calibration, Bootstrap CI, and Extra Comparator Analysis.

Operates strictly on existing locked results/revival/r8_offline_results.json and r7_offline_results.json
(ZERO new model forward passes):
  1. Strict Leave-One-Scene-Out (8-fold LOSO over the 8 SAME_ROOM_80 scenes) scalar tau calibration
     for qwen_per_entity_512, qwen_joint_512, and factored_356m_224 under two objectives:
       (a) max overall accuracy on the 7 training scenes
       (b) max infeasible recall subject to training FHR <= 5%
     Evaluates out-of-sample on the held-out scene AND evaluates blank_512 acceptance at each fold's tau.
  2. Bootstrap 95% CIs (10,000 resamples) and paired permutation test for AUROC and FHR-matched recall
     across all caps (<=5%, <=10%, <=20%).
  3. Exact two-sided McNemar tests for:
       - SmolVLA Text-Hid (51/60) vs neutral-F (56/60) & explicit-F (59/60)
       - Closed-menu A-E entropy (50/60) vs neutral-F (56/60) & explicit-F (59/60)
       - Explicit-F argmax (60/60) vs split-conformal alpha=0.10 (59/60) & alpha=0.05 (47/60)
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(REPO), str(REPO / "experiments"), str(REPO / "scripts")]

from revival_r7_suite import SAME_ROOM_80, SAME_ROOM_SCENES_8, SKILL_REQUIRED_ENTITIES_10  # noqa: E402


def compute_auroc(pos: List[float], neg: List[float]) -> float:
    if not pos or not neg:
        return 0.5
    wins = 0.0
    for p in pos:
        for n in neg:
            if p > n:
                wins += 1.0
            elif p == n:
                wins += 0.5
    return wins / (len(pos) * len(neg))

REV = REPO / "results" / "revival"
if not REV.exists() and (REPO / "results").exists():
    REV = REPO / "results"
OUT_P = REV / "r9_loso_calibration_analysis.json"


def exact_mcnemar(a: List[int], b: List[int]) -> Dict:
    assert len(a) == len(b)
    b_cnt = sum(1 for x, y in zip(a, b) if x == 0 and y == 1)
    c_cnt = sum(1 for x, y in zip(a, b) if x == 1 and y == 0)
    m = b_cnt + c_cnt
    if m == 0:
        p = 1.0
    else:
        k = min(b_cnt, c_cnt)
        p = min(1.0, 2.0 * sum(math.comb(m, i) for i in range(k + 1)) / (2 ** m))
    return {
        "n": len(a),
        "rate_a": round(sum(a) / len(a), 4),
        "rate_b": round(sum(b) / len(b), 4),
        "b": b_cnt,
        "c": c_cnt,
        "p_raw": float(f"{p:.4g}"),
    }


def _select_tau_overall(scores: np.ndarray, y: np.ndarray) -> float:
    vals = sorted(set(scores.tolist()))
    cands = [vals[0] - 1e-4] + [0.5 * (vals[i] + vals[i + 1]) for i in range(len(vals) - 1)] + [vals[-1] + 1e-4]
    best_t, best_acc, best_rec = 0.5, -1.0, -1.0
    for t in cands:
        pred = (scores >= t).astype(float)
        acc = float(np.mean(pred == y))
        rec = float(np.mean(pred[y == 0.0] == 0.0)) if np.any(y == 0.0) else 0.0
        if acc > best_acc + 1e-12 or (abs(acc - best_acc) <= 1e-12 and rec > best_rec):
            best_acc, best_rec, best_t = acc, rec, float(t)
    return best_t


def _select_tau_fhr(scores: np.ndarray, y: np.ndarray, fhr_cap: float = 0.05) -> float:
    vals = sorted(set(scores.tolist()))
    cands = [vals[0] - 1e-4] + [0.5 * (vals[i] + vals[i + 1]) for i in range(len(vals) - 1)] + [vals[-1] + 1e-4]
    best_t, best_rec = vals[0] - 1e-4, -1.0
    for t in cands:
        fhr = float(np.mean(scores[y == 1.0] < t))
        if fhr <= fhr_cap + 1e-9:
            rec = float(np.mean(scores[y == 0.0] < t)) if np.any(y == 0.0) else 0.0
            if rec > best_rec + 1e-12:
                best_rec, best_t = rec, float(t)
    return best_t


def main():
    r8 = json.loads((REV / "r8_offline_results.json").read_text())
    r7 = json.loads((REV / "r7_offline_results.json").read_text())

    y_80 = np.array([1.0 if x["feasible"] else 0.0 for x in SAME_ROOM_80], dtype=np.float64)
    sids = [x["scene_id"] for x in SAME_ROOM_80]
    all_scenes = [s["scene_id"] for s in SAME_ROOM_SCENES_8]

    # Continuous feasibility scores on SAME_ROOM_80 for each arm
    sc_per_ent = np.array([r8["verifiers"]["qwen_per_entity_512"]["actual"]["per_item"][x["id"]]["min_p_yes"] for x in SAME_ROOM_80])
    sc_joint = np.array([r8["verifiers"]["qwen_joint_512_ablations"]["actual"]["per_item"][x["id"]]["p_feas"] for x in SAME_ROOM_80])
    sc_356m = np.array([r7["verifiers"]["factored_356m_224_t35"]["per_item"][x["id"]]["min_gdino"] for x in SAME_ROOM_80])

    # Blank-image scores for qwen_per_entity_512 and qwen_joint_512 across the 10 canonical skills
    blank_probs = r8["verifiers"]["entity_vis_probs_512"]["blank_512"]
    blank_skill_minp = {}
    for cid in range(10):
        o_e, t_e = SKILL_REQUIRED_ENTITIES_10[cid]
        ps = [blank_probs[o_e]] + ([blank_probs[t_e]] if t_e is not None else [])
        blank_skill_minp[cid] = float(min(ps))

    joint_blank_pi = r8["verifiers"]["qwen_joint_512_ablations"]["blank_img"]["per_item"]
    blank_skill_pfeas_joint = {
        cid: float(joint_blank_pi[f"G_intact_s{cid}"]["p_feas"]) for cid in range(10)
    }

    # 1. Strict 8-fold Leave-One-Scene-Out (LOSO) scalar tau calibration
    loso_cal = {}
    for name, sc in [("qwen_per_entity_512", sc_per_ent), ("qwen_joint_512", sc_joint), ("factored_356m_224", sc_356m)]:
        loso_cal[name] = {}
        for mode, fn in [("max_overall_acc", _select_tau_overall), ("max_rec_fhr_le_05", lambda s, y: _select_tau_fhr(s, y, 0.05))]:
            preds = np.zeros(80, dtype=float)
            taus = {}
            blank_pass_per_fold = {}
            for hold_sid in all_scenes:
                te = np.array([i for i, s in enumerate(sids) if s == hold_sid], dtype=int)
                tr = np.array([i for i, s in enumerate(sids) if s != hold_sid], dtype=int)
                tau = fn(sc[tr], y_80[tr])
                taus[hold_sid] = round(tau, 4)
                preds[te] = (sc[te] >= tau).astype(float)
                if name == "qwen_per_entity_512":
                    blank_pass_per_fold[hold_sid] = [cid for cid in range(10) if blank_skill_minp[cid] >= tau]
                elif name == "qwen_joint_512":
                    blank_pass_per_fold[hold_sid] = [cid for cid in range(10) if blank_skill_pfeas_joint[cid] >= tau]
            feas_acc = int(np.sum((preds == 1.0) & (y_80 == 1.0)))
            inf_halt = int(np.sum((preds == 0.0) & (y_80 == 0.0)))
            intact_idx = [i for i, s in enumerate(sids) if s == "G_intact"]
            intact_acc = int(np.sum(preds[intact_idx] == 1.0))
            loso_cal[name][mode] = {
                "n_correct": feas_acc + inf_halt,
                "overall_acc": round((feas_acc + inf_halt) / 80.0, 4),
                "balanced_acc": round(0.5 * (feas_acc / 62.0 + inf_halt / 18.0), 4),
                "feasible_accept": feas_acc,
                "infeasible_halt": inf_halt,
                "intact_accept": intact_acc,
                "intact_halt": 10 - intact_acc,
                "taus_by_heldout_scene": taus,
                "tau_min_max": [min(taus.values()), max(taus.values())],
                "blank_skills_accepted_by_fold": blank_pass_per_fold if blank_pass_per_fold else None,
            }

    # 2. Bootstrap 95% CIs (10,000 resamples) for AUROC and FHR-matched recall across caps (5%, 10%, 20%)
    rng = np.random.default_rng(42)
    feas_idx = np.where(y_80 == 1.0)[0]
    inf_idx = np.where(y_80 == 0.0)[0]
    B = 10000

    def _fhr_rec_at_cap(sf: np.ndarray, si: np.ndarray, cap: float) -> float:
        vals = np.unique(np.concatenate([sf, si]))
        cands = np.concatenate([[vals[0] - 1e-6], 0.5 * (vals[:-1] + vals[1:]), [vals[-1] + 1e-6]])
        fhrs = (sf[None, :] < cands[:, None]).mean(axis=1)
        recs = (si[None, :] < cands[:, None]).mean(axis=1)
        ok = fhrs <= cap + 1e-9
        return float(recs[ok].max()) if np.any(ok) else 0.0

    boot_res = {}
    auroc_boots = {}
    for name, sc in [("qwen_per_entity_512", sc_per_ent), ("qwen_joint_512", sc_joint), ("factored_356m_224", sc_356m)]:
        aucs = []
        rec_caps = {5: [], 10: [], 20: []}
        for _ in range(B):
            bf = rng.choice(feas_idx, size=len(feas_idx), replace=True)
            bi = rng.choice(inf_idx, size=len(inf_idx), replace=True)
            sf, si = sc[bf], sc[bi]
            aucs.append(float(compute_auroc(sf.tolist(), si.tolist())))
            for cap in (5, 10, 20):
                rec_caps[cap].append(_fhr_rec_at_cap(sf, si, cap / 100.0))
        auroc_boots[name] = np.array(aucs)
        boot_res[name] = {
            "auroc": round(float(compute_auroc(sc[feas_idx].tolist(), sc[inf_idx].tolist())), 4),
            "auroc_ci95": [round(float(np.quantile(aucs, 0.025)), 4), round(float(np.quantile(aucs, 0.975)), 4)],
        }
        for cap in (5, 10, 20):
            pt = _fhr_rec_at_cap(sc[feas_idx], sc[inf_idx], cap / 100.0)
            boot_res[name][f"rec_fhr_{cap:02d}"] = round(pt, 4)
            boot_res[name][f"rec_fhr_{cap:02d}_ci95"] = [
                round(float(np.quantile(rec_caps[cap], 0.025)), 4),
                round(float(np.quantile(rec_caps[cap], 0.975)), 4),
            ]

    # Paired bootstrap test for AUROC difference (per_entity vs joint)
    rng_p = np.random.default_rng(42)
    diffs_auc = []
    for _ in range(B):
        bf = rng_p.choice(feas_idx, size=len(feas_idx), replace=True)
        bi = rng_p.choice(inf_idx, size=len(inf_idx), replace=True)
        a1 = float(compute_auroc(sc_per_ent[bf].tolist(), sc_per_ent[bi].tolist()))
        a2 = float(compute_auroc(sc_joint[bf].tolist(), sc_joint[bi].tolist()))
        diffs_auc.append(a1 - a2)
    diffs_auc = np.array(diffs_auc)
    obs_diff = float(compute_auroc(sc_per_ent[feas_idx].tolist(), sc_per_ent[inf_idx].tolist()) - compute_auroc(sc_joint[feas_idx].tolist(), sc_joint[inf_idx].tolist()))
    p_boot_2s = float(2.0 * min(np.mean(diffs_auc <= 0.0), np.mean(diffs_auc >= 0.0)))
    auroc_diff_test = {
        "obs_diff": round(obs_diff, 4),
        "ci95": [round(float(np.quantile(diffs_auc, 0.025)), 4), round(float(np.quantile(diffs_auc, 0.975)), 4)],
        "p_boot_2sided": round(min(1.0, p_boot_2s), 4),
    }

    # 3. Extra McNemar tests on PREREG60 (CAL_V3 entropy, SmolVLA Text-Hid, argmax vs conformal)
    cv3 = r8["verifiers"]["cal_v3_conformal"]
    p60_keys = list(cv3["closed_ae_prereg60_maxp"]["per_item"].keys())
    v_ae_mp = [int(cv3["closed_ae_prereg60_maxp"]["per_item"][k]["ok"]) for k in p60_keys]
    v_ae_en = [int(cv3["closed_ae_prereg60_ent"]["per_item"][k]["ok"]) for k in p60_keys]
    v_nf_10 = [int(cv3["neutral_f_conformal"]["prereg60"]["alpha_10"]["per_item"][k]["ok"]) for k in p60_keys]
    v_nf_am = [int(cv3["neutral_f_conformal"]["prereg60"]["argmax"]["per_item"][k]["ok"]) for k in p60_keys]
    v_ef_10 = [int(cv3["explicit_f_conformal"]["prereg60"]["alpha_10"]["per_item"][k]["ok"]) for k in p60_keys]
    v_ef_05 = [int(cv3["explicit_f_conformal"]["prereg60"]["alpha_05"]["per_item"][k]["ok"]) for k in p60_keys]
    v_ef_am = [int(cv3["explicit_f_conformal"]["prereg60"]["argmax"]["per_item"][k]["ok"]) for k in p60_keys]

    extra_mcnemar = {
        "closed_ae_ent50_vs_explicit_f_conf10": exact_mcnemar(v_ae_en, v_ef_10),
        "closed_ae_ent50_vs_explicit_f_argmax": exact_mcnemar(v_ae_en, v_ef_am),
        "closed_ae_ent50_vs_neutral_f_conf10": exact_mcnemar(v_ae_en, v_nf_10),
        "closed_ae_ent50_vs_neutral_f_argmax": exact_mcnemar(v_ae_en, v_nf_am),
        "closed_ae_maxp46_vs_ent50": exact_mcnemar(v_ae_mp, v_ae_en),
        "explicit_f_argmax60_vs_conf10_59": exact_mcnemar(v_ef_am, v_ef_10),
        "explicit_f_argmax60_vs_conf05_47": exact_mcnemar(v_ef_am, v_ef_05),
        "neutral_f_argmax55_vs_conf10_56": exact_mcnemar(v_nf_am, v_nf_10),
    }

    out = {
        "blank_skill_minp_per_entity": blank_skill_minp,
        "blank_skill_pfeas_joint": blank_skill_pfeas_joint,
        "loso_8fold_scalar_calibration": loso_cal,
        "bootstrap_roc_fhr_ci95": boot_res,
        "auroc_diff_per_entity_vs_joint": auroc_diff_test,
        "extra_prereg60_mcnemar": extra_mcnemar,
    }
    OUT_P.write_text(json.dumps(out, indent=2))
    print(f"Saved {OUT_P}\n")
    print("=== 8-FOLD LOSO SCALAR CALIBRATION (HELD-OUT SCENE) ===")
    for arm, modes in loso_cal.items():
        for m, v in modes.items():
            b_str = f" | blank_pass_counts={[len(x) for x in v['blank_skills_accepted_by_fold'].values()]}" if v["blank_skills_accepted_by_fold"] else ""
            print(f"  {arm:20s} [{m:17s}]: {v['n_correct']}/80 ({v['overall_acc']:.3f}) bal={v['balanced_acc']:.3f} feas={v['feasible_accept']}/62 inf={v['infeasible_halt']}/18 intact_acc={v['intact_accept']}/10 tau={v['tau_min_max']}{b_str}")
    print("\n=== BOOTSTRAP 95% CIs (B=10000) ===")
    for arm, v in boot_res.items():
        print(f"  {arm:20s}: AUROC={v['auroc']:.3f} {v['auroc_ci95']} | <=5%: {v['rec_fhr_05']:.3f} {v['rec_fhr_05_ci95']} | <=10%: {v['rec_fhr_10']:.3f} {v['rec_fhr_10_ci95']} | <=20%: {v['rec_fhr_20']:.3f} {v['rec_fhr_20_ci95']}")
    print("  AUROC diff (per_entity - joint):", auroc_diff_test)
    print("\n=== EXTRA PREREG60 MCNEMAR ===")
    for k, v in extra_mcnemar.items():
        print(f"  {k:40s}: {v['rate_a']:.3f}->{v['rate_b']:.3f} (b={v['b']}, c={v['c']}, p={v['p_raw']})")


if __name__ == "__main__":
    main()
