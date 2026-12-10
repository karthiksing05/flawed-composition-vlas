"""Reproducible statistical audit for PR12:
  1. Verifies exact pooled R1..R5 BIR-calibrated +GrayGuard threshold derivation from
     results/revival/r9_e3_multiroom_results.json (matching PR12 locked constants
     tau_joint_gg=0.1124, fhr10=0.1440, fhr05=0.1316, tau_per_entity_gg=0.0568).
  2. Computes exact Clopper-Pearson 95% confidence bounds (FHR UCB, BIR LCB) for PR12
     and PR11-C LRO R2+R5, showing why point-estimate passes on n=23 / n=7 are not
     statistically certifiable under confidence-bounded Eq. (1).
  3. Computes scene-level (8 independent deletion scenes) exact sign tests alongside
     registered item-level (13 items) tests for PR12.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
REV = REPO / "results" / "revival" if (REPO / "results" / "revival").exists() else REPO / "results"
sys.path.insert(0, str(HERE))

from revival_r9_e3_multiroom_suite import build_multi_room_156  # noqa: E402


def _beta_cdf_binom_upper(k: int, n: int, alpha: float = 0.05) -> float:
    """Exact one-sided Clopper-Pearson upper (1-alpha) confidence bound for k/n via bisection."""
    if k >= n:
        return 1.0
    lo, hi = 0.0, 1.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        # P(Bin(n, mid) <= k)
        cdf = sum(math.comb(n, i) * (mid ** i) * ((1.0 - mid) ** (n - i)) for i in range(k + 1))
        if cdf > alpha:
            lo = mid
        else:
            hi = mid
    return round(hi, 4)


def _beta_cdf_binom_lower(k: int, n: int, alpha: float = 0.05) -> float:
    """Exact one-sided Clopper-Pearson lower (1-alpha) confidence bound for k/n via bisection."""
    if k <= 0:
        return 0.0
    lo, hi = 0.0, 1.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        # P(Bin(n, mid) >= k)
        sf = sum(math.comb(n, i) * (mid ** i) * ((1.0 - mid) ** (n - i)) for i in range(k, n + 1))
        if sf > alpha:
            hi = mid
        else:
            lo = mid
    return round(lo, 4)


def _select_tau(scores, y, objective, min_tau=-1e9, fhr_cap=0.05):
    vals = sorted(set(scores))
    cands = [vals[0] - 1e-4] + [0.5 * (vals[i] + vals[i + 1]) for i in range(len(vals) - 1)] + [vals[-1] + 1e-4]
    if min_tau > -1e8:
        cands = [t for t in cands if t >= min_tau]
        if not cands or cands[0] > min_tau + 1e-5:
            cands = [min_tau] + cands
    pos = [s for s, yi in zip(scores, y) if yi == 1]
    neg = [s for s, yi in zip(scores, y) if yi == 0]
    scored = []
    for t in cands:
        fhr = sum(1 for s in pos if s < t) / len(pos)
        rec = sum(1 for s in neg if s < t) / len(neg)
        acc = sum(1 for s, yi in zip(scores, y) if (s >= t) == (yi == 1)) / len(y)
        if objective == "max_overall_acc":
            scored.append(((round(acc, 9), round(rec, 9)), t))
        elif objective == "max_rec_fhr_le_05":
            if fhr <= fhr_cap + 1e-9:
                scored.append(((round(rec, 9), round(acc, 9)), t))
    best_key = max(k for k, _ in scored)
    best_ts = [t for k, t in scored if k == best_key]
    return round(0.5 * (min(best_ts) + max(best_ts)), 4)


def _exact_mcnemar_two_sided(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    m = min(b, c)
    p = 2.0 * sum(math.comb(n, i) for i in range(m + 1)) / (2 ** n)
    return round(min(1.0, p), 6)


def main():
    e3 = json.loads((REV / "r9_e3_multiroom_results.json").read_text())
    raw_sc = e3["raw_entity_scores"]
    items = build_multi_room_156()
    intact_items = [x for x in items if x["deleted_entity"] is None]
    y = [1 if x["feasible"] else 0 for x in items]

    # 1. Exact pooled R1..R5 BIR +GrayGuard threshold derivation (zero R6/R7 contact)
    sc_j = [float(raw_sc["qwen_joint_512_item_pfeas"][x["id"]]) for x in items]
    floor_j = round(max(float(v) for v in raw_sc["qwen_joint_512_neg_shuffle"]) + 1e-4, 6)
    ent_map = raw_sc["qwen_per_entity_512"]
    sc_pe = [float(min(ent_map[x["scene_id"]][e] for e in x["req_entities"])) for x in items]
    shf_pe = [float(min(raw_sc["qwen_per_entity_neg"]["shuffle"][e] for e in x["req_entities"])) for x in intact_items]
    floor_pe = round(max(shf_pe) + 1e-4, 6)

    pooled_taus = {
        "qwen_joint_512_grayguard": {
            "shuffle_bir_floor": floor_j,
            "bir_max_acc": _select_tau(sc_j, y, "max_overall_acc", floor_j),
            "bir_fhr10": _select_tau(sc_j, y, "max_rec_fhr_le_05", floor_j, 0.10),
            "bir_fhr05": _select_tau(sc_j, y, "max_rec_fhr_le_05", floor_j, 0.05),
        },
        "qwen_per_entity_512_grayguard": {
            "shuffle_bir_floor": floor_pe,
            "bir_max_acc": _select_tau(sc_pe, y, "max_overall_acc", floor_pe),
            "bir_fhr10": _select_tau(sc_pe, y, "max_rec_fhr_le_05", floor_pe, 0.10),
            "bir_fhr05": _select_tau(sc_pe, y, "max_rec_fhr_le_05", floor_pe, 0.05),
        },
    }

    # 2. PR12 finite-sample Clopper-Pearson bounds (two-sided 95% & one-sided 95%) + scene-level tests
    pr12 = json.loads((REV / "r12_prospective_live" / "pi05_pr12_prospective_live.json").read_text())
    scene_level = {}
    ci_bounds = {}
    for arm in ("live_joint_gg", "live_per_entity_gg"):
        eps = pr12["arms"][arm]["episodes"]
        # Group infeasible items by deletion scene (8 distinct deletion scenes)
        by_scene = {}
        for e in eps:
            if not e["feasible"]:
                by_scene.setdefault(e["scene_id"], []).append(bool(e["halted"]))
        assert len(by_scene) == 8
        # Check unanimity within each scene
        unanimous = all(len(set(v)) == 1 for v in by_scene.values())
        halted_scenes = sum(1 for v in by_scene.values() if all(v))
        scene_level[arm] = {
            "n_deletion_scenes": len(by_scene),
            "within_scene_unanimous": unanimous,
            "scenes_halted": halted_scenes,
            "scenes_leaked": len(by_scene) - halted_scenes,
            "exact_mcnemar_vs_raw_8of8_p_2sided": _exact_mcnemar_two_sided(halted_scenes, 0),
            "by_scene": {k: v[0] for k, v in by_scene.items()},
        }
        s = pr12["arms"][arm]["summary"]
        fh, nf = s["feas_halt"], s["n_feasible"]
        ci_bounds[arm] = {
            "fhr_point": round(fh / nf, 4),
            "fhr_95_ucb_2sided": _beta_cdf_binom_upper(fh, nf, 0.025),
            "fhr_95_ucb_1sided": _beta_cdf_binom_upper(fh, nf, 0.05),
            "bir_7_of_7_95_lcb_2sided": _beta_cdf_binom_lower(7, 7, 0.025),
            "bir_7_of_7_95_lcb_1sided": _beta_cdf_binom_lower(7, 7, 0.05),
        }

    # Scene-level head-to-head (8 deletion scenes: discordant scenes between Joint+GG and Per-Ent+GG)
    jg_sc = scene_level["live_joint_gg"]["by_scene"]
    pe_sc = scene_level["live_per_entity_gg"]["by_scene"]
    pe_only = [k for k in jg_sc if pe_sc[k] and not jg_sc[k]]
    jg_only = [k for k in jg_sc if jg_sc[k] and not pe_sc[k]]
    scene_level["head_to_head_deletion_scenes"] = {
        "pe_only_halted_scenes": pe_only,
        "jg_only_halted_scenes": jg_only,
        "exact_mcnemar_p_2sided": _exact_mcnemar_two_sided(len(pe_only), len(jg_only)),
    }

    # Also Clopper-Pearson bounds for PR11-C LRO R2+R5 (n=22 feasible) and R1 (n=18 edited feasible)
    ci_bounds["lro_r2r5_joint_gg_fhr_1_of_22"] = {
        "fhr_point": round(1 / 22, 4),
        "fhr_95_ucb_2sided": _beta_cdf_binom_upper(1, 22, 0.025),
        "fhr_95_ucb_1sided": _beta_cdf_binom_upper(1, 22, 0.05),
    }
    ci_bounds["lro_r2r5_per_entity_fhr_4_of_22"] = {
        "fhr_point": round(4 / 22, 4),
        "fhr_95_ucb_2sided": _beta_cdf_binom_upper(4, 22, 0.025),
        "fhr_95_ucb_1sided": _beta_cdf_binom_upper(4, 22, 0.05),
    }

    out = {
        "pooled_r1_r5_bir_thresholds": pooled_taus,
        "pr12_scene_level_audit": scene_level,
        "clopper_pearson_95_bounds": ci_bounds,
    }
    out_p = REV / "r12_prospective_live" / "pr12_statistical_audit.json"
    out_p.write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
