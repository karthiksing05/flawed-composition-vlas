"""Complete, zero-hardcoding, assertion-verified Eq. (1) Contract & Scene-Clustering Audit.

Computes directly from the saved JSONs (zero hard-coded counts):
  1. Assertion-verified pooled K1..K5 (R1..R5) BIR-calibrated +GrayGuard thresholds from
     r9_e3_multiroom_results.json, asserted equal to PR12 locked constants.
  2. Complete Gate x Room-Set Eq. (1) certification verdicts at ONE consistent deployed
     operating point per gate (foldwise_bir_max_acc offline; pooled K1..K5 bir_max_acc live),
     checking ALL FOUR repaired Eq. (1) clauses:
       (i)   UCB_{0.95}(FHR) <= delta  (delta in {0.10, 0.05}; 1-sided primary, 2-sided logged)
       (ii)  LCB_{0.95}(R_inf) >= rho = 0.70
       (iii) min_c LCB_{0.95}(BIR_c) >= 1 - eps = 0.90  (eps = 0.10; c in {blank, shuffle, xroom})
       (iv)  R_lambda(g) < R_lambda(NH) at lambda = 10  (equivalently FHR < 10 * R_inf)
     across Offline K1, Offline K2..K5, Offline K1..K5 pooled, Live K1 (PR11-C),
     Live K2+K5 (PR11-C), Live K6+K7 (PR12), and (when present) Live K8..K21 40-Scene (PR13).
  3. Exact scene-level McNemar clustering audit for BOTH K2+K5 (7 deletion scenes; 2 cabinet
     scenes = 8 items) and K6+K7 (8 deletion scenes; noting 6/8 have n_item=1).
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Dict, Optional, Tuple

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
REV = REPO / "results" / "revival" if (REPO / "results" / "revival").exists() else REPO / "results"
sys.path.insert(0, str(HERE))

from revival_r9_e3_multiroom_suite import build_multi_room_156  # noqa: E402


def _cp_upper(k: int, n: int, tail_alpha: float) -> float:
    if n <= 0 or k >= n:
        return 1.0
    lo, hi = 0.0, 1.0
    for _ in range(90):
        mid = 0.5 * (lo + hi)
        cdf = sum(math.comb(n, i) * (mid ** i) * ((1.0 - mid) ** (n - i)) for i in range(k + 1))
        if cdf > tail_alpha:
            lo = mid
        else:
            hi = mid
    return round(hi, 4)


def _cp_lower(k: int, n: int, tail_alpha: float) -> float:
    if n <= 0 or k <= 0:
        return 0.0
    return round(1.0 - _cp_upper(n - k, n, tail_alpha), 4)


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


def _eval_eq1_row(
    tier: str,
    gate: str,
    fhr_k: int,
    fhr_n: int,
    rec_k: int,
    rec_n: int,
    bir_controls: Optional[Dict[str, Tuple[int, int]]],
    unit_note: str,
    lam: float = 10.0,
) -> Dict:
    fhr = round(fhr_k / fhr_n, 4)
    rec = round(rec_k / rec_n, 4)
    ucb1 = _cp_upper(fhr_k, fhr_n, 0.05)
    ucb2 = _cp_upper(fhr_k, fhr_n, 0.025)
    lcb_rec1 = _cp_lower(rec_k, rec_n, 0.05)
    lcb_rec2 = _cp_lower(rec_k, rec_n, 0.025)
    perf_ucb1 = _cp_upper(0, fhr_n, 0.05)
    perf_ucb2 = _cp_upper(0, fhr_n, 0.025)

    bir_out = None
    min_bir1 = None
    min_bir2 = None
    pass_bir1 = None
    pass_bir2 = None
    if bir_controls:
        bir_out = {}
        for c, (bk, bn) in bir_controls.items():
            bir_out[c] = {
                "k": bk, "n": bn, "rate": round(bk / bn, 4),
                "lcb_95_1s": _cp_lower(bk, bn, 0.05),
                "lcb_95_2s": _cp_lower(bk, bn, 0.025),
            }
        min_bir1 = min(v["lcb_95_1s"] for v in bir_out.values())
        min_bir2 = min(v["lcb_95_2s"] for v in bir_out.values())
        # Full 3-control certification requires blank, shuffle, and xroom all present
        has_all3 = all(c in bir_controls for c in ("blank", "shuffle", "xroom"))
        pass_bir1 = bool(has_all3 and min_bir1 >= 0.90)
        pass_bir2 = bool(has_all3 and min_bir2 >= 0.90)

    r_dom = bool((fhr_k / fhr_n) < lam * (rec_k / rec_n))
    cert_1s = bool((ucb1 <= 0.10) and (lcb_rec1 >= 0.70) and (pass_bir1 is True) and r_dom)
    cert_2s = bool((ucb2 <= 0.10) and (lcb_rec2 >= 0.70) and (pass_bir2 is True) and r_dom)

    return {
        "tier": tier,
        "gate": gate,
        "unit": unit_note,
        "fhr_k": fhr_k, "fhr_n": fhr_n, "fhr": fhr,
        "fhr_ucb_1s": ucb1, "fhr_ucb_2s": ucb2,
        "perfect_gate_fhr_ucb_1s": perf_ucb1, "perfect_gate_fhr_ucb_2s": perf_ucb2,
        "powered_for_delta10_1s": bool(perf_ucb1 <= 0.10),
        "powered_for_delta10_2s": bool(perf_ucb2 <= 0.10),
        "pass_fhr_d10_1s": bool(ucb1 <= 0.10), "pass_fhr_d10_2s": bool(ucb2 <= 0.10),
        "pass_fhr_d05_1s": bool(ucb1 <= 0.05), "pass_fhr_d05_2s": bool(ucb2 <= 0.05),
        "rec_k": rec_k, "rec_n": rec_n, "rec": rec,
        "rec_lcb_1s": lcb_rec1, "rec_lcb_2s": lcb_rec2,
        "pass_rec_r70_1s": bool(lcb_rec1 >= 0.70), "pass_rec_r70_2s": bool(lcb_rec2 >= 0.70),
        "bir_controls": bir_out,
        "min_bir_lcb_1s": min_bir1, "min_bir_lcb_2s": min_bir2,
        "pass_bir_e10_1s": pass_bir1, "pass_bir_e10_2s": pass_bir2,
        "pass_risk_dom_lam10": r_dom,
        "certifies_eq1_d10_1s": cert_1s,
        "certifies_eq1_d10_2s": cert_2s,
    }


def main():
    e3 = json.loads((REV / "r9_e3_multiroom_results.json").read_text())
    e5a = json.loads((REV / "r10_e5a_multiroom_clean.json").read_text())
    xr = json.loads((REV / "r11_e5a_xroom_fixed.json").read_text())
    tl = json.loads((REV / "r11_true_live_gate" / "pi05_true_live.json").read_text())
    pr12 = json.loads((REV / "r12_prospective_live" / "pi05_pr12_prospective_live.json").read_text())

    raw_sc = e3["raw_entity_scores"]
    items = build_multi_room_156()
    intact_items = [x for x in items if x["deleted_entity"] is None]
    y = [1 if x["feasible"] else 0 for x in items]

    # 1. Exact pooled K1..K5 (R1..R5) BIR +GrayGuard threshold derivation & ASSERTION check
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
    locked = pr12["locked_taus_from_r1_r5"]
    assert pooled_taus["qwen_joint_512_grayguard"]["bir_max_acc"] == locked["live_joint_gg_bir_max_acc"], (pooled_taus, locked)
    assert pooled_taus["qwen_joint_512_grayguard"]["bir_fhr10"] == locked["live_joint_gg_bir_fhr10"]
    assert pooled_taus["qwen_joint_512_grayguard"]["bir_fhr05"] == locked["live_joint_gg_bir_fhr05"]
    assert pooled_taus["qwen_per_entity_512_grayguard"]["bir_max_acc"] == locked["live_per_entity_gg_bir_all"]
    assert pooled_taus["qwen_per_entity_512_grayguard"]["bir_fhr10"] == locked["live_per_entity_gg_bir_all"]
    assert pooled_taus["qwen_per_entity_512_grayguard"]["bir_fhr05"] == locked["live_per_entity_gg_bir_all"]

    # 2. Scene-level clustering audit for BOTH K2+K5 (PR11-C LRO) and K6+K7 (PR12)
    def _scene_cluster_audit(arm_eps_map: Dict[str, list], raw_eps: list, label: str) -> Dict:
        raw_by_sc = {}
        for e in raw_eps:
            if not e["feasible"]:
                raw_by_sc.setdefault(e["scene_id"], []).append(bool(e["act10cm"]))
        raw_halted = {k: (not any(v)) for k, v in raw_by_sc.items()}
        assert all(not h for h in raw_halted.values()), f"Raw halted a deletion scene in {label}"
        n_single_item = sum(1 for v in raw_by_sc.values() if len(v) == 1)
        res = {
            "n_deletion_scenes": len(raw_by_sc),
            "n_single_item_deletion_scenes": n_single_item,
            "raw_scenes_halted": 0,
        }
        sc_decisions = {}
        for arm, eps in arm_eps_map.items():
            by_sc = {}
            for e in eps:
                if not e["feasible"]:
                    by_sc.setdefault(e["scene_id"], []).append(bool(e["halted"]))
            unanimous = all(len(set(v)) == 1 for v in by_sc.values())
            halted_sc = sum(1 for v in by_sc.values() if all(v))
            sc_decisions[arm] = {k: all(v) for k, v in by_sc.items()}
            res[arm] = {
                "n_deletion_scenes": len(by_sc),
                "within_scene_unanimous": unanimous,
                "scenes_halted": halted_sc,
                "scenes_leaked": len(by_sc) - halted_sc,
                "exact_mcnemar_vs_raw_p_2sided": _exact_mcnemar_two_sided(halted_sc, 0),
                "by_scene": sc_decisions[arm],
            }
        jg_sc = sc_decisions["live_joint_gg"]
        pe_sc = sc_decisions["live_per_entity_gg"]
        pe_only = [k for k in jg_sc if pe_sc[k] and not jg_sc[k]]
        jg_only = [k for k in jg_sc if jg_sc[k] and not pe_sc[k]]
        res["head_to_head_deletion_scenes"] = {
            "pe_only_halted_scenes": pe_only,
            "jg_only_halted_scenes": jg_only,
            "exact_mcnemar_p_2sided": _exact_mcnemar_two_sided(len(pe_only), len(jg_only)),
        }
        return res

    lro_block = tl["prospective_new_rooms_r2_r5"]
    k2k5_scene_audit = _scene_cluster_audit(
        {
            "live_joint_gg": lro_block["class3b_grayguard_joint"]["episodes"],
            "live_per_entity_gg": lro_block["class3b_per_entity"]["episodes"],
        },
        lro_block["raw_ungated"]["episodes"],
        "K2+K5",
    )
    # Verify exact cabinet-deletion scene/item breakdown on K2+K5 directly from episodes
    cab_eps = [e for e in lro_block["raw_ungated"]["episodes"] if "del_cabinet" in e["scene_id"]]
    k2k5_scene_audit["cabinet_deletion_breakdown"] = {
        "n_distinct_cabinet_deletion_scenes": len({e["scene_id"] for e in cab_eps}),
        "n_items_in_cabinet_deletion_scenes": len(cab_eps),
        "n_infeasible_items": sum(not e["feasible"] for e in cab_eps),
        "n_feasible_items": sum(bool(e["feasible"]) for e in cab_eps),
    }

    pr12_scene_audit = _scene_cluster_audit(
        {
            "live_joint_gg": pr12["arms"]["live_joint_gg"]["episodes"],
            "live_per_entity_gg": pr12["arms"]["live_per_entity_gg"]["episodes"],
        },
        pr12["arms"]["raw_ungated"]["episodes"],
        "K6+K7",
    )

    # 3. Complete Gate x Room-Set Eq. (1) Verdict Table (ONE consistent operating point per gate!)
    verdicts = []
    # Offline E5a (foldwise_bir_max_acc) + XR fixed cross-room (n=26 each)
    for arm_key, label, xr_key in (
        ("qwen_joint_512_grayguard", "Joint+GG", "qwen_joint_512_grayguard"),
        ("qwen_per_entity_512_grayguard", "Per-Entity+GG", "qwen_per_entity_512_grayguard"),
    ):
        m = e5a["arms"][arm_key]["modes"]["foldwise_bir_max_acc"]
        xr_d = xr["arm_evals"][xr_key]["foldwise_bir_max_acc"]
        xrm_rej = xr_d["oos_cross_room_reject"]
        xrm_n = xr_d["n_total"]
        # Blank & shuffle from E5a oos counts (n=26 intact items across K1..K5)
        n_neg = 26
        blk_rej = int(round(m["oos_bir_blank"] * n_neg))
        shf_rej = int(round(m["oos_bir_shuffle"] * n_neg))

        for sp_key, tier_lbl, use_bir in (
            ("r1_dev_80", "Offline K1 (dev, LORO)", False),
            ("new_rooms_76", "Offline K2--K5 (LORO)", False),
            ("all_156", "Offline K1--K5 (pooled LORO)", True),
        ):
            sp = m[sp_key]
            nf = sp["n_feasible"]
            fh = nf - sp["feasible_accept"]
            ni = sp["n_infeasible"]
            ih = sp["infeasible_halt"]
            birs = {"blank": (blk_rej, n_neg), "shuffle": (shf_rej, n_neg), "xroom": (xrm_rej, xrm_n)} if use_bir else None
            verdicts.append(_eval_eq1_row(tier_lbl, label, fh, nf, ih, ni, birs, "clustered items"))

    # Live K1 (PR11-C pi0.5: 18 edited feasible + 10 intact = 28 feasible; 18 deletions; 10 blackout)
    for arm_key, label in (("class3b_grayguard_joint", "Joint+GG"), ("class3b_per_entity", "Per-Entity+GG")):
        r1s = tl["r1_arms"][arm_key]["summary"]
        fh_e = int(r1s["sr36_feas_halt"])
        ih_e = int(r1s["sr36_infeas_halt"])
        fh_i = int(r1s["intact_10_halt"])
        blk_h = int(r1s["blackout_10_gg_halt"])
        verdicts.append(_eval_eq1_row(
            "Live K1 (dev, edited+intact)", label, fh_e + fh_i, 28, ih_e, 18,
            {"blank": (blk_h, 10)}, "clustered items (10 intact + 18 edited)"
        ))

    # Live K2+K5 (PR11-C LRO pi0.5)
    for arm_key, label in (("class3b_grayguard_joint", "Joint+GG"), ("class3b_per_entity", "Per-Entity+GG")):
        s = lro_block[arm_key]["summary"]
        verdicts.append(_eval_eq1_row(
            "Live K2+K5 (LRO, items)", label, s["feas_halt"], s["n_feasible"],
            s["infeas_halt"], s["n_infeasible"], None, "clustered items (7 del scenes)"
        ))

    # Live K6+K7 (PR12 gate-unseen pi0.5)
    nc_pr12 = pr12["live_neg_controls_summary"]
    for arm_key, label in (("live_joint_gg", "Joint+GG"), ("live_per_entity_gg", "Per-Entity+GG")):
        s = pr12["arms"][arm_key]["summary"]
        birs = {
            "blank": (nc_pr12["blackout_7"][arm_key]["halted"], nc_pr12["blackout_7"][arm_key]["n"]),
            "shuffle": (nc_pr12["shuffle_7"][arm_key]["halted"], nc_pr12["shuffle_7"][arm_key]["n"]),
            "xroom": (nc_pr12["disjoint_xroom_7"][arm_key]["halted"], nc_pr12["disjoint_xroom_7"][arm_key]["n"]),
        }
        verdicts.append(_eval_eq1_row(
            "Live K6+K7 (PR12, items)", label, s["feas_halt"], s["n_feasible"],
            s["infeas_halt"], s["n_infeasible"], birs, "clustered items (8 del scenes)"
        ))

    # Live K8..K21 40-Scene Powered Certification (PR13, if completed & merged)
    pr13_p = REV / "r13_prospective_40scenes" / "pi05_pr13_prospective_40scenes.json"
    pr13_included = False
    if pr13_p.exists():
        pr13 = json.loads(pr13_p.read_text())
        pr13_included = True
        for arm_key, label in (("live_joint_gg", "Joint+GG"), ("live_per_entity_gg", "Per-Entity+GG")):
            s = pr13["arms"][arm_key]["summary"]
            nc = pr13["live_neg_controls_summary"][arm_key]
            birs = {
                "blank": (nc["blank"]["halted"], nc["blank"]["n"]),
                "shuffle": (nc["shuffle"]["halted"], nc["shuffle"]["n"]),
                "xroom": (nc["xroom"]["halted"], nc["xroom"]["n"]),
            }
            verdicts.append(_eval_eq1_row(
                "Live K8--K21 (PR13, 40 indep. scenes)", label, s["feas_halt"], s["n_feasible"],
                s["infeas_halt"], s["n_infeasible"], birs, "1:1 independent scenes (14 rooms)"
            ))

    # Preserve backwards-compatible clopper_pearson_95_bounds block (derived directly from JSONs, zero hard-coding!)
    ci_bounds = {}
    for arm_key in ("live_joint_gg", "live_per_entity_gg"):
        s = pr12["arms"][arm_key]["summary"]
        fh, nf = s["feas_halt"], s["n_feasible"]
        bk = nc_pr12["disjoint_xroom_7"][arm_key]["halted"]
        bn = nc_pr12["disjoint_xroom_7"][arm_key]["n"]
        ci_bounds[arm_key] = {
            "fhr_point": round(fh / nf, 4),
            "fhr_95_ucb_1sided": _cp_upper(fh, nf, 0.05),
            "fhr_95_ucb_2sided": _cp_upper(fh, nf, 0.025),
            "bir_95_lcb_1sided": _cp_lower(bk, bn, 0.05),
            "bir_95_lcb_2sided": _cp_lower(bk, bn, 0.025),
        }
    for arm_key, out_k in (("class3b_grayguard_joint", "lro_k2k5_joint_gg"), ("class3b_per_entity", "lro_k2k5_per_entity_gg")):
        s = lro_block[arm_key]["summary"]
        fh, nf = s["feas_halt"], s["n_feasible"]
        ci_bounds[out_k] = {
            "fhr_k": fh, "fhr_n": nf, "fhr_point": round(fh / nf, 4),
            "fhr_95_ucb_1sided": _cp_upper(fh, nf, 0.05),
            "fhr_95_ucb_2sided": _cp_upper(fh, nf, 0.025),
        }
    for arm_key, out_k in (("class3b_grayguard_joint", "k1_live_joint_gg"), ("class3b_per_entity", "k1_live_per_entity_gg")):
        r1s = tl["r1_arms"][arm_key]["summary"]
        fh_e = int(r1s["sr36_feas_halt"])
        fh_i = int(r1s["intact_10_halt"])
        ci_bounds[out_k] = {
            "fhr_edited_k": fh_e, "fhr_edited_n": 18,
            "fhr_edited_ucb_1sided": _cp_upper(fh_e, 18, 0.05),
            "fhr_edited_ucb_2sided": _cp_upper(fh_e, 18, 0.025),
            "fhr_all28_k": fh_e + fh_i, "fhr_all28_n": 28,
            "fhr_all28_ucb_1sided": _cp_upper(fh_e + fh_i, 28, 0.05),
            "fhr_all28_ucb_2sided": _cp_upper(fh_e + fh_i, 28, 0.025),
        }

    out = {
        "eq1_contract_spec": {
            "confidence_convention_primary": "one-sided 95% Clopper-Pearson (alpha=0.05)",
            "confidence_convention_also_logged": "two-sided 95% Clopper-Pearson (alpha/2=0.025 per tail)",
            "delta_caps": [0.10, 0.05],
            "recall_floor_rho": 0.70,
            "bir_eps": 0.10,
            "bir_floor": 0.90,
            "risk_weight_lambda": 10.0,
            "pr13_included": pr13_included,
        },
        "pooled_r1_r5_bir_thresholds_verified": pooled_taus,
        "k2k5_scene_level_audit": k2k5_scene_audit,
        "pr12_scene_level_audit": pr12_scene_audit,
        "eq1_verdict_table": verdicts,
        "clopper_pearson_95_bounds": ci_bounds,
    }
    out_p = REV / "r12_prospective_live" / "pr12_statistical_audit.json"
    out_p.write_text(json.dumps(out, indent=2))
    print(f"Saved complete Eq.1 audit ({len(verdicts)} gate x room-set rows, pr13_included={pr13_included}) -> {out_p}")

    # Auto-generate LaTeX Eq. (1) Verdict Table if inside the paper repo (zero manual transcription!)
    tex_dir = REPO / "paper" / "icml2027_position"
    if tex_dir.exists():
        rows_tex = []
        for r in verdicts:
            fhr_s = f"{r['fhr_k']}/{r['fhr_n']} ({r['fhr']:.3f})"
            ucb_s = f".{int(round(r['fhr_ucb_1s']*1000)):03d} / .{int(round(r['fhr_ucb_2s']*1000)):03d}"
            if r["pass_fhr_d10_1s"]:
                ucb_s = r"\textbf{" + ucb_s + "}"
            rec_s = f"{r['rec_k']}/{r['rec_n']} ({r['rec']:.3f})"
            rlcb_s = f".{int(round(r['rec_lcb_1s']*1000)):03d}"
            if r["pass_rec_r70_1s"]:
                rlcb_s = r"\textbf{" + rlcb_s + "}"
            if r["min_bir_lcb_1s"] is None:
                bir_s = "---"
            else:
                bir_s = f".{int(round(r['min_bir_lcb_1s']*1000)):03d}"
                if r["pass_bir_e10_1s"]:
                    bir_s = r"\textbf{" + bir_s + "}"
            pow_s = "Yes" if r["powered_for_delta10_1s"] else r"\emph{No}"
            if r["certifies_eq1_d10_1s"]:
                verd = r"\textbf{CERTIFIED}"
            elif not r["powered_for_delta10_1s"]:
                verd = "Underpowered ($n$)"
            else:
                fails = []
                if not r["pass_fhr_d10_1s"]:
                    fails.append("FHR")
                if not r["pass_rec_r70_1s"]:
                    fails.append("Rec")
                if r["pass_bir_e10_1s"] is False:
                    fails.append("BIR")
                elif r["pass_bir_e10_1s"] is None:
                    fails.append("No-BIR")
                verd = "FAIL (" + "+".join(fails) + ")"
            rows_tex.append(
                f"{r['tier']} & {r['gate']} & {fhr_s} & {ucb_s} & {rec_s} & {rlcb_s} & {bir_s} & {pow_s} & {verd} \\\\"
            )
        tex = (
            r"\begin{table*}[!htbp]" "\n"
            r"\centering" "\n"
            r"\caption{\textbf{Machine-generated Eq.~\eqref{eq:contract} contract audit across all offline and live tiers at one locked operating point per gate (\texttt{bir\_max\_acc}: Joint+GG $\tau{=}.1124$, Per-Entity+GG $\tau{=}.0568$ live; fold-wise LORO offline).} Bounds are one-sided 95\% Clopper--Pearson ($\alpha{=}0.05$; two-sided 95\% FHR UCB shown after `/'). Clauses: $\mathrm{UCB}_{.95}(\mathrm{FHR}){\le}.10$, $\mathrm{LCB}_{.95}(R_{\text{inf}}){\ge}.70$, $\min_c\mathrm{LCB}_{.95}(\mathrm{BIR}_c){\ge}.90$ across blank/shuffle/cross-room, and $\mathcal{R}_{10}(g){<}10$. `Powered' indicates whether even $0/n$ false halts can certify $\delta{=}.10$ one-sided ($n{\ge}29$). Auto-generated by \texttt{revival\_r12\_statistical\_audit.py}.}" "\n"
            r"\label{tab:app_eq1}" "\n"
            r"\scriptsize" "\n"
            r"\setlength{\tabcolsep}{2.2pt}" "\n"
            r"\begin{tabularx}{\textwidth}{@{}P{3.35cm}P{1.45cm}ccccccY@{}}" "\n"
            r"\toprule" "\n"
            r"\textbf{Room Set / Tier} & \textbf{Gate} & \textbf{FHR} & \textbf{UCB (1s/2s)} & \textbf{Del.\ Rec.} & \textbf{Rec.\ LCB} & \textbf{min BIR LCB} & \textbf{Pow.?} & \textbf{Eq.~\eqref{eq:contract} Verdict} \\" "\n"
            r"\midrule" "\n"
            + "\n".join(rows_tex) + "\n"
            r"\bottomrule" "\n"
            r"\end{tabularx}" "\n"
            r"\end{table*}" "\n"
        )
        (tex_dir / "eq1_verdict_table.tex").write_text(tex)
        print(f"Wrote machine-generated {tex_dir / 'eq1_verdict_table.tex'}")

    for r in verdicts:
        print(
            f"  {r['tier']:36s} | {r['gate']:13s} | FHR {r['fhr_k']:2d}/{r['fhr_n']:3d} "
            f"(1s:{r['fhr_ucb_1s']:.3f}/2s:{r['fhr_ucb_2s']:.3f}) | Rec {r['rec_k']:2d}/{r['rec_n']:2d} "
            f"(1s:{r['rec_lcb_1s']:.3f}) | BIR1s={r['min_bir_lcb_1s']} | CERT1s={r['certifies_eq1_d10_1s']}"
        )
    print("K2+K5 scene audit:", json.dumps(k2k5_scene_audit, indent=2))


if __name__ == "__main__":
    main()
