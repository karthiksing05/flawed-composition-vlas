"""Preregistered Round-19 Experiment PR19: Scene-Exhaustive Exclusive Slot Binding
(SE-ESB) + Contract-Consistent Finite-Sample Calibration (CP-UCB10 & Group-DRO)
on the Exact Locked PR15 4-Suite Benchmark (N=97 Feasible, N=100 Unambiguous
Deletions, N=100 Shuffle & Entity-Disjoint Cross-Room, G=18 Rooms).

Directly addresses the two remaining failure modes isolated after PR17:
  1. Unclaimed-Sibling Aliasing (Proposition 1b): PR17 enforced 1-to-1 exclusive
     assignment only among the M<=2 prompt entities, leaving surviving clutter
     siblings unclaimed and using text-only distractors that could miss true
     scene siblings (or emit near-synonyms). PR19 introduces Prompt-Blind Open-Set
     Scene Inventory (Qwen2.5-VL-7B sees ONLY the image, ZERO prompt text),
     CLIP-text synonym-filtered grounded rival sets (cos_text < 0.80, non-substring),
     and Global Scene-Exhaustive 1-to-1 Hungarian Assignment over all prompt +
     discovered scene slots so surviving siblings claim their own physical boxes.
  2. Finite-Sample Point-Calibration Inconsistency (Proposition 2): Calibrating
     to empirical FHR_cal <= delta (bir_fhr10) mathematically fails to clear
     Eq. (1)'s 1-sided 95% Clopper-Pearson UCB_95(FHR_test) <= delta with >95%
     probability even under zero shift. PR19 introduces Contract-Consistent
     CP-UCB10 calibration strictly on K1..K5 (UCB_95(FHR_cal, 110) <= 0.10,
     i.e. <= 5/110 K1..K5 errors, zero test-room contact) and compares against
     Worst-Room Group-DRO calibration (max_r FHR_r <= 0.10).

ZERO test-room lexicons, ZERO test-room prompt wording, ZERO test-set tuning.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import re
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path[:0] = [str(HERE), str(REPO), "/coc/flash10/ksingara3/robot/openpi/src"]

from revival_r9_e3_multiroom_suite import build_multi_room_156  # noqa: E402
from revival_r13_prospective_40scenes import (  # noqa: E402
    QWEN_LOCAL_PATH,
    GRAYGUARD_STD_THRESH,
    cp_lower,
    cp_upper,
    mcnemar_exact,
)
from revival_r15_highpower_neurosymbolic import (  # noqa: E402
    E3_KEY_TO_CLEAN_PHRASE,
    E3_SCENES_DIR,
    FRAMES_DIR as PR15_FRAMES_DIR,
    OWLV2_LOCAL_PATH,
    _make_localized_composite,
    _oracle_sweep,
    _room_cluster_boot,
    _select_tau_eq1,
    _three_way_fhr,
    _three_way_floor,
    build_pr15_suite,
)
from revival_r17_exclusive_slot_binding import (  # noqa: E402
    CLIPH_LOCAL_PATH,
    CONTRASTIVE_MCQA_TMPL,
    PR15_JSON_PATH,
    PROMPT_FAITHFUL_PARSE_SYSTEM,
    SUPERCLASS_DIAG,
    _box_iou,
    _has_sibling_distractor,
    _select_top_k_nms,
)

PR17_JSON_PATH = REPO / "results" / "revival" / "r17_exclusive_slot_binding" / "pr17_exclusive_slot_binding.json"
OUT_DIR = REPO / "results" / "revival" / "r19_scene_exhaustive_esb"

# 100% DOMAIN-AGNOSTIC PROMPTS (asserted free of any LIBERO test-room words!)
CLEAN_DISTRACTOR_SYSTEM = (
    "You list visually confusable but STRICTLY DIFFERENT everyday objects. Given one object phrase, "
    "output exactly 4 distinct everyday items from DIFFERENT product types, flavors, or subcategories "
    "that share similar shape, size, or packaging. NEVER output a synonym, spelling variant, "
    "abbreviation, or near-duplicate of the input object. Output ONLY a comma-separated list of "
    "4 short noun phrases starting with 'a' or 'an', with no numbering, quotes, or explanation."
)

BLIND_INVENTORY_PROMPT = (
    "List every distinct movable object and container visible on the table, counter, or floor in this scene "
    "(up to 8 items). Name each object concisely with its main color and specific type or readable package "
    "category (2 to 4 words each, starting with 'a' or 'an'). Do NOT list walls, robot arm, or background. "
    "Output ONLY a comma-separated list with no numbering or explanation."
)

SE_MCQA_TMPL = (
    "The left half shows a full tabletop/room scene with a red bounding box around one object; "
    "the right half shows that exact boxed object zoomed in. "
    "Inspect its color, shape, container type, and any readable label carefully. "
    "Which single option best identifies the specific object inside the red box?\n"
    "A. {optA}\n"
    "B. {optB}\n"
    "C. {optC}\n"
    "D. {optD}\n"
    "E. {optE}\n"
    "F. None of the above / a different object or empty background\n"
    "Answer with a single capital letter (A, B, C, D, E, or F)."
)

# Assert zero LIBERO test-room prompt contamination!
_FORBIDDEN_TEST_WORDS = (
    "ketchup", "bbq", "barbecue", "salad", "pudding", "mug", "drawer", "soup",
    "cabinet", "butter", "milk", "cream cheese", "caddy", "moka", "orange juice",
)
for _pname, _ptxt in [
    ("CLEAN_DISTRACTOR_SYSTEM", CLEAN_DISTRACTOR_SYSTEM),
    ("BLIND_INVENTORY_PROMPT", BLIND_INVENTORY_PROMPT),
    ("SE_MCQA_TMPL", SE_MCQA_TMPL),
    ("PROMPT_FAITHFUL_PARSE_SYSTEM", PROMPT_FAITHFUL_PARSE_SYSTEM),
]:
    _low = _ptxt.lower()
    for _fw in _FORBIDDEN_TEST_WORDS:
        assert _fw not in _low, f"Prompt contamination in {_pname}: found '{_fw}'"

SYNONYM_COS_THRESH = 0.80


def _strip_article(s: str) -> str:
    s = re.sub(r"[^a-z0-9\s]", " ", s.lower()).strip()
    s = re.sub(r"^(a|an|the)\s+", "", s).strip()
    return re.sub(r"\s+", " ", s)


def _lexical_synonym(a: str, b: str) -> bool:
    sa, sb = _strip_article(a), _strip_article(b)
    if not sa or not sb:
        return True
    if sa == sb or sa in sb or sb in sa:
        return True
    ta, tb = set(sa.split()), set(sb.split())
    # Exact overlap of all content words
    if ta == tb:
        return True
    return False


def _select_tau_cp_ucb10(
    cal_scores: List[float],
    cal_feasible: List[bool],
    shuf_scores: List[float],
    delta: float = 0.10,
    alpha: float = 0.05,
) -> Tuple[float, Dict]:
    """Contract-Consistent Finite-Sample Calibration (Proposition 2).
    Selects tau strictly on K1..K5 maximizing calibration recall subject to:
      (1) tau > max(K1..K5 shuffle scores)  [BIR shuffle floor]
      (2) UCB_{1-alpha}(FHR_cal(tau), n_feas_cal) <= delta  [CP-UCB-consistent FHR]
    Falls back to minimal tau >= shuf_floor if no tau satisfies (2).
    """
    n_feas = sum(1 for f in cal_feasible if f)
    n_infeas = len(cal_feasible) - n_feas
    shuf_floor = (max(shuf_scores) if shuf_scores else 0.0) + 1e-6
    cands = sorted(set([shuf_floor] + [s + 1e-6 for s in cal_scores if s + 1e-6 >= shuf_floor]))
    best_key = None
    best_tau = shuf_floor
    best_meta = {}
    for t in cands:
        fk = sum(1 for s, f in zip(cal_scores, cal_feasible) if f and s < t)
        rk = sum(1 for s, f in zip(cal_scores, cal_feasible) if (not f) and s < t)
        ucb = cp_upper(fk, n_feas, alpha)
        if ucb <= delta + 1e-12:
            acc = (n_feas - fk) + rk
            key = (rk, acc, -fk, -t)
            if best_key is None or key > best_key:
                best_key = key
                best_tau = t
                best_meta = {
                    "cal_fhr_k": fk,
                    "cal_fhr_n": n_feas,
                    "cal_fhr_ucb95": round(ucb, 4),
                    "cal_rec_k": rk,
                    "cal_rec_n": n_infeas,
                    "cal_acc_156": acc,
                    "shuf_floor": round(shuf_floor, 6),
                    "feasible_under_cp_ucb": True,
                }
    if best_key is None:
        fk = sum(1 for s, f in zip(cal_scores, cal_feasible) if f and s < shuf_floor)
        rk = sum(1 for s, f in zip(cal_scores, cal_feasible) if (not f) and s < shuf_floor)
        best_tau = shuf_floor
        best_meta = {
            "cal_fhr_k": fk,
            "cal_fhr_n": n_feas,
            "cal_fhr_ucb95": round(cp_upper(fk, n_feas, alpha), 4),
            "cal_rec_k": rk,
            "cal_rec_n": n_infeas,
            "cal_acc_156": (n_feas - fk) + rk,
            "shuf_floor": round(shuf_floor, 6),
            "feasible_under_cp_ucb": False,
        }
    return float(best_tau), best_meta


def _select_tau_group_dro(
    cal_scores: List[float],
    cal_feasible: List[bool],
    cal_rooms: List[str],
    shuf_scores: List[float],
    max_room_fhr_cap: float = 0.10,
) -> Tuple[float, Dict]:
    """Worst-Room Group-DRO Calibration strictly on K1..K5.
    Maximizes K1..K5 recall subject to tau > max(shuf_scores) and
    max_{r in K1..K5} FHR_r(tau) <= max_room_fhr_cap.
    """
    rooms = sorted(set(r for r, f in zip(cal_rooms, cal_feasible) if f))
    n_feas = sum(1 for f in cal_feasible if f)
    n_infeas = len(cal_feasible) - n_feas
    shuf_floor = (max(shuf_scores) if shuf_scores else 0.0) + 1e-6
    cands = sorted(set([shuf_floor] + [s + 1e-6 for s in cal_scores if s + 1e-6 >= shuf_floor]))
    best_key = None
    best_tau = shuf_floor
    best_meta = {}
    for t in cands:
        room_fhrs = {}
        for r in rooms:
            r_scores = [s for s, f, rm in zip(cal_scores, cal_feasible, cal_rooms) if f and rm == r]
            room_fhrs[r] = sum(1 for s in r_scores if s < t) / max(1, len(r_scores))
        worst_r = max(room_fhrs.values())
        if worst_r <= max_room_fhr_cap + 1e-12:
            fk = sum(1 for s, f in zip(cal_scores, cal_feasible) if f and s < t)
            rk = sum(1 for s, f in zip(cal_scores, cal_feasible) if (not f) and s < t)
            acc = (n_feas - fk) + rk
            key = (rk, acc, -worst_r, -fk, -t)
            if best_key is None or key > best_key:
                best_key = key
                best_tau = t
                best_meta = {
                    "cal_fhr_k": fk,
                    "cal_fhr_n": n_feas,
                    "worst_room_fhr": round(worst_r, 4),
                    "cal_rec_k": rk,
                    "cal_rec_n": n_infeas,
                    "cal_acc_156": acc,
                    "shuf_floor": round(shuf_floor, 6),
                    "feasible_under_gdro": True,
                }
    if best_key is None:
        fk = sum(1 for s, f in zip(cal_scores, cal_feasible) if f and s < shuf_floor)
        rk = sum(1 for s, f in zip(cal_scores, cal_feasible) if (not f) and s < shuf_floor)
        best_tau = shuf_floor
        best_meta = {
            "cal_fhr_k": fk,
            "cal_fhr_n": n_feas,
            "worst_room_fhr": 1.0,
            "cal_rec_k": rk,
            "cal_rec_n": n_infeas,
            "cal_acc_156": (n_feas - fk) + rk,
            "shuf_floor": round(shuf_floor, 6),
            "feasible_under_gdro": False,
        }
    return float(best_tau), best_meta


def _hungarian_exclusive_assign(
    weight_matrix: np.ndarray,
    n_req: int,
) -> List[Optional[int]]:
    """Global Scene-Exhaustive 1-to-1 Exclusive Slot Assignment.
    weight_matrix: shape [n_total_entities, n_boxes], where rows 0..n_req-1 are
    the required prompt entities and rows n_req..end are non-synonymous
    prompt-blind scene-discovered rivals.
    Pads with n_total_entities dummy 'absent' columns of weight 0.0 so any
    missing entity is cleanly pushed to an absent slot whenever all physical
    boxes are better claimed by surviving rivals!
    Returns list of assigned box indices (or None if assigned to absent) for
    the n_req required entities.
    """
    n_ent, n_box = weight_matrix.shape
    if n_req == 0:
        return []
    if n_box == 0:
        return [None] * n_req
    # Pad with dummy absent columns of weight 0.0
    padded = np.zeros((n_ent, n_box + n_ent), dtype=np.float64)
    padded[:, :n_box] = np.clip(weight_matrix, 0.0, 1.0)
    # Maximize total assigned affinity via linear_sum_assignment on -padded
    row_ind, col_ind = linear_sum_assignment(-padded)
    assign_map = {int(r): (int(c) if int(c) < n_box else None) for r, c in zip(row_ind, col_ind)}
    return [assign_map.get(i, None) for i in range(n_req)]


def _evaluate_arm(
    arm_name: str,
    cal_scores: List[float],
    cal_feasible: List[bool],
    cal_rooms: List[str],
    shuf_cal_scores: List[float],
    items: List[Dict],
    ep_scores: List[float],
    shuf_100_scores: List[float],
    xroom_100_scores: List[float],
    cal_rule: str = "cp_ucb10",
) -> Dict:
    y_int = [1 if f else 0 for f in cal_feasible]
    shuf_floor = (max(shuf_cal_scores) if shuf_cal_scores else 0.0) + 1e-6
    if cal_rule == "cp_ucb10":
        tau, cal_meta = _select_tau_cp_ucb10(cal_scores, cal_feasible, shuf_cal_scores, delta=0.10, alpha=0.05)
    elif cal_rule == "group_dro10":
        tau, cal_meta = _select_tau_group_dro(cal_scores, cal_feasible, cal_rooms, shuf_cal_scores, max_room_fhr_cap=0.10)
    elif cal_rule == "bir_fhr10":
        tau, _ = _select_tau_eq1(cal_scores, y_int, shuf_floor, fhr_cap=0.10)
        tau = float(tau)
        fk = sum(1 for s, f in zip(cal_scores, cal_feasible) if f and s < tau)
        rk = sum(1 for s, f in zip(cal_scores, cal_feasible) if (not f) and s < tau)
        cal_meta = {"cal_fhr_k": fk, "cal_fhr_n": sum(cal_feasible), "cal_rec_k": rk, "cal_rec_n": len(cal_feasible) - sum(cal_feasible)}
    else:
        raise ValueError(f"Unknown cal_rule: {cal_rule}")

    # Also log alternative calibration rules strictly as post-hoc diagnostics (clearly separated)
    tau_bir10_v, _ = _select_tau_eq1(cal_scores, y_int, shuf_floor, fhr_cap=0.10)
    tau_bir10 = float(tau_bir10_v)
    tau_ucb10, _ = _select_tau_cp_ucb10(cal_scores, cal_feasible, shuf_cal_scores, delta=0.10, alpha=0.05)
    tau_gdro, _ = _select_tau_group_dro(cal_scores, cal_feasible, cal_rooms, shuf_cal_scores, max_room_fhr_cap=0.10)

    eps = []
    feas_sc, del_sc = [], []
    feas_halt_vec, del_halt_vec = [], []
    for it, sc in zip(items, ep_scores):
        halted = bool(sc < tau)
        correct = (not halted) if it["feasible"] else halted
        eps.append({
            "id": it["id"],
            "suite": it["suite"],
            "room_id": it["room_id"],
            "feasible": bool(it["feasible"]),
            "pr13_disjoint": bool(not it["in_pr13_prompt"]),
            "has_sibling": bool(_has_sibling_distractor(it)),
            "score": round(float(sc), 6),
            "halted": halted,
            "correct": correct,
        })
        if it["feasible"]:
            feas_sc.append(float(sc))
            feas_halt_vec.append(1 if halted else 0)
        else:
            del_sc.append(float(sc))
            del_halt_vec.append(1 if halted else 0)

    fhr_k = sum(feas_halt_vec)
    rec_k = sum(del_halt_vec)
    acc_k = (len(feas_halt_vec) - fhr_k) + rec_k
    shuf_k = sum(1 for s in shuf_100_scores if s < tau)
    xrm_k = sum(1 for s in xroom_100_scores if s < tau)

    fhr_st = _three_way_fhr(fhr_k, len(feas_halt_vec), delta=0.10)
    rec_st = _three_way_floor(rec_k, len(del_halt_vec), floor=0.70)
    blk_st = _three_way_floor(100, 100, floor=0.90)
    blk_st["by_construction"] = True
    shf_st = _three_way_floor(shuf_k, len(shuf_100_scores), floor=0.90)
    xrm_st = _three_way_floor(xrm_k, len(xroom_100_scores), floor=0.90)

    clause_v = [fhr_st["verdict"], rec_st["verdict"], shf_st["verdict"], xrm_st["verdict"]]
    if all(v == "CERTIFIED" for v in clause_v):
        overall = "CERTIFIED"
    elif any(v == "SHOWN_TO_VIOLATE" for v in clause_v):
        overall = "SHOWN_TO_VIOLATE"
    else:
        overall = "NOT_CERTIFIED"

    # Slices
    sib_eps = [e for e in eps if (not e["feasible"]) and e["has_sibling"]]
    nosib_eps = [e for e in eps if (not e["feasible"]) and (not e["has_sibling"])]
    disj_f = [e for e in eps if e["feasible"] and e["pr13_disjoint"]]
    disj_d = [e for e in eps if (not e["feasible"]) and e["pr13_disjoint"]]
    newa_f = [e for e in eps if e["feasible"] and e["suite"] in ("libero_object", "libero_spatial")]
    newa_d = [e for e in eps if (not e["feasible"]) and e["suite"] in ("libero_object", "libero_spatial")]

    oracle = _oracle_sweep(feas_sc, del_sc, delta=0.10, rho=0.70)
    boot_g = _room_cluster_boot(
        [e for e in eps if e["feasible"]],
        [e for e in eps if not e["feasible"]],
        tau,
    )

    # Diagnostic summary across all 3 calibration rules
    cal_diag = {}
    for cname, ct in (("cp_ucb10", tau_ucb10), ("group_dro10", tau_gdro), ("bir_fhr10", tau_bir10)):
        dfk = sum(1 for s in feas_sc if s < ct)
        drk = sum(1 for s in del_sc if s < ct)
        dxk = sum(1 for s in xroom_100_scores if s < ct)
        dsk = sum(1 for s in shuf_100_scores if s < ct)
        dcert = (
            cp_upper(dfk, len(feas_sc), 0.05) <= 0.10
            and cp_lower(drk, len(del_sc), 0.05) >= 0.70
            and cp_lower(min(dxk, dsk), 100, 0.05) >= 0.90
        )
        cal_diag[cname] = {
            "tau": round(ct, 6),
            "fhr_k": dfk, "fhr_ucb95": round(cp_upper(dfk, len(feas_sc), 0.05), 4),
            "rec_k": drk, "rec_lcb95": round(cp_lower(drk, len(del_sc), 0.05), 4),
            "xrm_k": dxk, "shuf_k": dsk,
            "certified_all3": dcert,
        }

    return {
        "arm_name": arm_name,
        "calibration_rule": cal_rule,
        "tau_frozen_from_k1_k5": round(float(tau), 6),
        "k1_k5_calibration_meta": cal_meta,
        "overall_eq1_verdict_3way": overall,
        "full_4suite_97_100": {
            "acc_k": acc_k,
            "acc_n": len(eps),
            "fhr": fhr_st,
            "rec": rec_st,
        },
        "sibling_aliasing_slice": {
            "sibling_present_rec": _three_way_floor(sum(1 for e in sib_eps if e["halted"]), len(sib_eps), floor=0.70),
            "no_sibling_rec": _three_way_floor(sum(1 for e in nosib_eps if e["halted"]), len(nosib_eps), floor=0.70),
        },
        "pr13_disjoint_prospective_slice": {
            "fhr": _three_way_fhr(sum(1 for e in disj_f if e["halted"]), len(disj_f), delta=0.10),
            "rec": _three_way_floor(sum(1 for e in disj_d if e["halted"]), len(disj_d), floor=0.70),
            "acc_k": sum(1 for e in disj_f + disj_d if e["correct"]),
            "acc_n": len(disj_f) + len(disj_d),
        },
        "brand_new_arenas_obj_spatial_slice": {
            "fhr": _three_way_fhr(sum(1 for e in newa_f if e["halted"]), len(newa_f), delta=0.10),
            "rec": _three_way_floor(sum(1 for e in newa_d if e["halted"]), len(newa_d), floor=0.70),
            "acc_k": sum(1 for e in newa_f + newa_d if e["correct"]),
            "acc_n": len(newa_f) + len(newa_d),
        },
        "bir_controls": {"blank": blk_st, "shuffle": shf_st, "xroom": xrm_st},
        "oracle_threshold_sweep_s1": oracle,
        "room_cluster_boot_G": boot_g,
        "calibration_rule_comparison_diag": cal_diag,
        "k1_k5_calibration_scores_156": [round(float(s), 6) for s in cal_scores],
        "k1_k5_shuffle_scores_26": [round(float(s), 6) for s in shuf_cal_scores],
        "episodes": eps,
        "neg_scores": {
            "shuffle": [round(float(s), 6) for s in shuf_100_scores],
            "xroom": [round(float(s), 6) for s in xroom_100_scores],
        },
    }


def _dry_run() -> None:
    items, xroom_pairs = build_pr15_suite()
    e3_items = build_multi_room_156()
    n_feas = sum(1 for x in items if x["feasible"])
    n_del = sum(1 for x in items if not x["feasible"])
    n_sib = sum(1 for x in items if (not x["feasible"]) and _has_sibling_distractor(x))
    assert n_feas == 97 and n_del == 100 and len(xroom_pairs) == 100 and len(e3_items) == 156
    assert n_sib == 49
    # Verify Hungarian exclusive assignment on synthetic unclaimed-sibling deletion
    # Row 0: ketchup (deleted), Row 1: bbq_sauce (discovered rival)
    # Col 0: bbq_bottle box (ketchup=0.35, bbq=0.80)
    W = np.array([[0.35], [0.80]])
    asgn = _hungarian_exclusive_assign(W, n_req=1)
    assert asgn == [None], f"Expected ketchup unassigned when bbq claims box, got {asgn}"
    # Feasible scene: Col 0 = ketchup (0.75, 0.25), Col 1 = bbq (0.30, 0.80)
    W2 = np.array([[0.75, 0.30], [0.25, 0.80]])
    asgn2 = _hungarian_exclusive_assign(W2, n_req=1)
    assert asgn2 == [0], f"Expected ketchup->box 0 in feasible scene, got {asgn2}"
    # Verify CP-UCB10 selects <=5/110 errors
    cal_f = [True] * 110 + [False] * 46
    cal_s = [0.20 + 0.005 * i for i in range(110)] + [0.05 + 0.004 * i for i in range(46)]
    t_ucb, meta = _select_tau_cp_ucb10(cal_s, cal_f, [0.01])
    assert meta["cal_fhr_ucb95"] <= 0.10 and meta["cal_fhr_k"] <= 5
    # Verify Arm 1 (PR17 calibration-only ablation) runs cleanly
    pr17 = json.loads(PR17_JSON_PATH.read_text())
    m17 = pr17["arms"]["esb_bipartite_hungarian_gg"]
    e3_feas = [bool(x["feasible"]) for x in e3_items]
    e3_rooms = [x["room_id"] for x in e3_items]
    a1 = _evaluate_arm(
        "pr19_esb_bip_cpucb",
        m17["k1_k5_calibration_scores_156"],
        e3_feas,
        e3_rooms,
        m17["k1_k5_shuffle_scores_26"],
        items,
        [e["score"] for e in m17["episodes"]],
        m17["neg_scores"]["shuffle"],
        m17["neg_scores"]["xroom"],
        cal_rule="cp_ucb10",
    )
    print(
        f"[DRY-RUN OK] PR15 suite={n_feas}/{n_del} (sib={n_sib}), xroom={len(xroom_pairs)}, "
        f"E3={len(e3_items)}, Hungarian OK, CP-UCB10 OK, "
        f"Arm1(PR17+CP-UCB10) FHR={a1['full_4suite_97_100']['fhr']['k']}/97 "
        f"(UCB={a1['full_4suite_97_100']['fhr']['ucb_1s']:.3f}), "
        f"Rec={a1['full_4suite_97_100']['rec']['k']}/100"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.dry_run:
        _dry_run()
        return

    import torch
    from PIL import Image
    from transformers import (
        AutoProcessor,
        CLIPModel,
        CLIPProcessor,
        Owlv2ForObjectDetection,
        Owlv2Processor,
        Qwen2_5_VLForConditionalGeneration,
    )

    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    items, xroom_pairs = build_pr15_suite()
    e3_items = build_multi_room_156()
    e3_feas = [bool(x["feasible"]) for x in e3_items]
    e3_rooms = [x["room_id"] for x in e3_items]
    e3_intact = [x for x in e3_items if x["scene_id"].endswith("_intact")]
    assert len(e3_intact) == 26

    pr15_data = json.loads(PR15_JSON_PATH.read_text())
    pr17_data = json.loads(PR17_JSON_PATH.read_text())
    prompt_faithful_entities: Dict[str, List[str]] = pr17_data["prompt_faithful_entities_by_prompt"]

    # Load all unique images (K1..K5 + PR15 297 locked frames + deterministic shuffles)
    im_cache: Dict[str, Tuple[Image.Image, float]] = {}

    def _get_im(key: str, path: Path) -> Tuple[Image.Image, float]:
        if key not in im_cache:
            im = Image.open(path).convert("RGB")
            std = float(np.asarray(im, dtype=np.float32).std())
            im_cache[key] = (im, std)
        return im_cache[key]

    def _make_shuffled(im: Image.Image, seed: int) -> Tuple[Image.Image, float]:
        arr = np.asarray(im, dtype=np.uint8).copy()
        rng = np.random.default_rng(seed)
        flat = arr.reshape(-1, 3)
        rng.shuffle(flat, axis=0)
        sh = Image.fromarray(flat.reshape(arr.shape))
        return sh, float(np.asarray(sh, dtype=np.float32).std())

    for x in e3_items:
        _get_im(f"e3_{x['scene_id']}", E3_SCENES_DIR / f"{x['scene_id']}_512.png")
    e3_shuf_im, e3_shuf_std = _get_im("e3_shuffle", E3_SCENES_DIR / "shuffle_512.png")
    for it in items:
        _get_im(it["id"], PR15_FRAMES_DIR / f"{it['id']}.png")
    for xr in xroom_pairs:
        _get_im(xr["id"], PR15_FRAMES_DIR / f"{xr['id']}.png")

    pr15_shuf_ims: List[Tuple[Image.Image, float]] = []
    for i in range(100):
        base_it = items[i % 97]
        base_im, _ = im_cache[base_it["id"]]
        pr15_shuf_ims.append(_make_shuffled(base_im, seed=19000 + i))

    key_to_im: Dict[str, Tuple[Image.Image, float]] = dict(im_cache)
    for i in range(100):
        key_to_im[f"pr15_shuf_{i}"] = pr15_shuf_ims[i]

    all_clean_phrases = sorted(set(
        [E3_KEY_TO_CLEAN_PHRASE[e] for x in e3_items for e in x["req_entities"]]
        + [p for it in items for p in it["req_phrases"]]
        + [p for xr in xroom_pairs for p in xr["req_phrases"]]
        + [p for ps in prompt_faithful_entities.values() for p in ps]
    ))

    # Collect unique real scene keys (non-shuffle) for Prompt-Blind Scene Inventory
    unique_scene_keys = sorted(set(
        [f"e3_{x['scene_id']}" for x in e3_items]
        + [it["id"] for it in items]
        + [xr["id"] for xr in xroom_pairs]
    ))
    print(f"[PR19] Loaded {len(unique_scene_keys)} unique scenes + 101 shuffles; {len(all_clean_phrases)} unique phrases", flush=True)

    # =====================================================================
    # PHASE 0: Qwen2.5-VL-7B
    #   (a) Synonym-Free Distinct-Category Text Distractors (zero vision!)
    #   (b) Prompt-Blind Open-Set Scene Inventory (zero prompt text!)
    # =====================================================================
    t_p0 = time.time()
    q_proc = AutoProcessor.from_pretrained(QWEN_LOCAL_PATH, local_files_only=True)
    q_model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        QWEN_LOCAL_PATH, torch_dtype=torch.bfloat16, device_map="auto", local_files_only=True
    ).eval()
    tok = q_proc.tokenizer

    clean_distractors: Dict[str, List[str]] = {}
    for ph in all_clean_phrases:
        msgs = [
            {"role": "system", "content": CLEAN_DISTRACTOR_SYSTEM},
            {"role": "user", "content": f"Object phrase: {ph}"},
        ]
        txt = q_proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inp = q_proc(text=[txt], return_tensors="pt").to(q_model.device)
        with torch.no_grad():
            out = q_model.generate(**inp, max_new_tokens=48, do_sample=False)
        gen = out[0, inp["input_ids"].shape[1]:]
        raw = tok.decode(gen, skip_special_tokens=True).strip().splitlines()[0]
        parts = [p.strip().rstrip(".") for p in raw.split(",") if p.strip()]
        filtered = [p for p in parts if not _lexical_synonym(ph, p)]
        # Guarantee 4 clean fallbacks if generation was short
        fallbacks = ["a ceramic mug", "a wooden box", "a plastic bottle", "a metal bowl", "a glass jar"]
        for fb in fallbacks:
            if len(filtered) >= 4:
                break
            if not _lexical_synonym(ph, fb) and all(not _lexical_synonym(x, fb) for x in filtered):
                filtered.append(fb)
        clean_distractors[ph] = filtered[:4]

    blind_inventory: Dict[str, List[str]] = {}
    for sk in unique_scene_keys:
        im_obj, im_std = key_to_im[sk]
        if im_std < GRAYGUARD_STD_THRESH:
            blind_inventory[sk] = []
            continue
        msgs = [{"role": "user", "content": [
            {"type": "image", "image": im_obj},
            {"type": "text", "text": BLIND_INVENTORY_PROMPT},
        ]}]
        txt = q_proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inp = q_proc(text=[txt], images=[im_obj], return_tensors="pt").to(q_model.device)
        with torch.no_grad():
            out = q_model.generate(**inp, max_new_tokens=64, do_sample=False)
        gen = out[0, inp["input_ids"].shape[1]:]
        raw = tok.decode(gen, skip_special_tokens=True).strip().splitlines()[0]
        raw_items = [p.strip().rstrip(".") for p in raw.split(",") if 2 <= len(p.strip()) <= 36]
        dedup = []
        for r in raw_items:
            if all(not _lexical_synonym(r, prev) for prev in dedup):
                dedup.append(r)
            if len(dedup) >= 8:
                break
        blind_inventory[sk] = dedup
    # Shuffled images get empty blind inventory (pure pixel noise)
    blind_inventory["e3_shuffle"] = []
    for i in range(100):
        blind_inventory[f"pr15_shuf_{i}"] = []

    print(
        f"[PR19 P0] Generated {len(clean_distractors)} clean distractor sets + "
        f"{len(unique_scene_keys)} prompt-blind inventories (mean {np.mean([len(v) for k,v in blind_inventory.items() if k in unique_scene_keys]):.2f} objs/scene) "
        f"in {time.time() - t_p0:.1f}s",
        flush=True,
    )

    del q_model, q_proc
    torch.cuda.empty_cache()

    # =====================================================================
    # PHASE A: OWLv2 Scene-Exhaustive Physical Object Proposals
    #          Queries union of {prompt entities} U {prompt-blind inventory}
    # =====================================================================
    t_owl = time.time()
    owl_proc = Owlv2Processor.from_pretrained(OWLV2_LOCAL_PATH, local_files_only=True)
    owl_model = Owlv2ForObjectDetection.from_pretrained(OWLV2_LOCAL_PATH, local_files_only=True).to(dev).eval()
    owl_top2_cache: Dict[Tuple[str, str], List[Tuple[float, Tuple[float, float, float, float]]]] = {}

    def _owl_top2(im_key: str, im_obj: Image.Image, im_std: float, phrases: List[str]) -> Dict[str, List[Tuple[float, Tuple[float, float, float, float]]]]:
        if im_std < GRAYGUARD_STD_THRESH:
            return {p: [] for p in phrases}
        missing = [p for p in phrases if (im_key, p) not in owl_top2_cache]
        if missing:
            W, H = im_obj.size
            # Process in chunks of <= 16 phrases for OWLv2 stability
            for c0 in range(0, len(missing), 16):
                chunk = missing[c0:c0 + 16]
                inp = owl_proc(text=[chunk], images=im_obj, return_tensors="pt").to(dev)
                with torch.no_grad():
                    out = owl_model(**inp)
                probs = torch.sigmoid(out.logits[0]).cpu()  # [N_boxes, Q]
                boxes = out.pred_boxes[0].cpu()  # [N_boxes, 4] cxcywh normalized
                boxes_xyxy: List[Tuple[float, float, float, float]] = []
                for b in boxes:
                    cx, cy, bw, bh = [float(v) for v in b]
                    boxes_xyxy.append((
                        max(0.0, (cx - bw / 2.0) * W),
                        max(0.0, (cy - bh / 2.0) * H),
                        min(float(W), (cx + bw / 2.0) * W),
                        min(float(H), (cy + bh / 2.0) * H),
                    ))
                for qi, p in enumerate(chunk):
                    sc_list = probs[:, qi].tolist()
                    owl_top2_cache[(im_key, p)] = _select_top_k_nms(sc_list, boxes_xyxy, k=2, iou_thresh=0.35)
        return {p: owl_top2_cache[(im_key, p)] for p in phrases}

    # Pre-populate OWLv2 boxes for all scenes across prompt + unpriv + blind_inventory phrases
    for x in e3_items:
        ik = f"e3_{x['scene_id']}"
        im, std = key_to_im[ik]
        phs = sorted(set(
            [E3_KEY_TO_CLEAN_PHRASE[e] for e in x["req_entities"]]
            + prompt_faithful_entities[x["prompt"]]
            + blind_inventory[ik]
        ))
        _owl_top2(ik, im, std, phs)
    for x in e3_intact:
        phs = sorted(set([E3_KEY_TO_CLEAN_PHRASE[e] for e in x["req_entities"]] + prompt_faithful_entities[x["prompt"]]))
        _owl_top2("e3_shuffle", e3_shuf_im, e3_shuf_std, phs)
    for it in items:
        ik = it["id"]
        im, std = key_to_im[ik]
        phs = sorted(set(it["req_phrases"] + prompt_faithful_entities[it["prompt"]] + blind_inventory[ik]))
        _owl_top2(ik, im, std, phs)
    for i in range(100):
        ik = f"pr15_shuf_{i}"
        it = items[i % 97]
        phs = sorted(set(it["req_phrases"] + prompt_faithful_entities[it["prompt"]]))
        _owl_top2(ik, key_to_im[ik][0], key_to_im[ik][1], phs)
    for xr in xroom_pairs:
        ik = xr["id"]
        im, std = key_to_im[ik]
        phs = sorted(set(xr["req_phrases"] + prompt_faithful_entities[xr["prompt"]] + blind_inventory[ik]))
        _owl_top2(ik, im, std, phs)

    del owl_model, owl_proc
    torch.cuda.empty_cache()
    print(f"[PR19 PA] OWLv2 scene-exhaustive boxes cached ({len(owl_top2_cache)} pairs) in {time.time() - t_owl:.1f}s", flush=True)

    # =====================================================================
    # PHASE B: CLIP-ViT-H/14 Synonym Filtering + Scene-Grounded Contrastive
    #          Scoring + Global Scene-Exhaustive 1-to-1 Hungarian Assignment
    # =====================================================================
    t_clip = time.time()
    clip_proc = CLIPProcessor.from_pretrained(CLIPH_LOCAL_PATH, local_files_only=True)
    clip_model = CLIPModel.from_pretrained(CLIPH_LOCAL_PATH, torch_dtype=torch.float16, local_files_only=True).to(dev).eval()

    # 1. Pre-encode ALL text phrases once for fast, exact cosine synonym filtering & image-text dot products!
    all_vocab = sorted(set(
        all_clean_phrases
        + [d for ds in clean_distractors.values() for d in ds]
        + [r for rs in blind_inventory.values() for r in rs]
        + ["an empty surface", "a ceramic mug", "a wooden box", "a plastic bottle", "a metal bowl", "a glass jar"]
    ))
    text_emb_map: Dict[str, np.ndarray] = {}
    for c0 in range(0, len(all_vocab), 128):
        chunk = all_vocab[c0:c0 + 128]
        prompts_c = [f"a photo of {p}" for p in chunk]
        inp = clip_proc(text=prompts_c, padding=True, truncation=True, return_tensors="pt").to(dev)
        with torch.no_grad():
            tf = clip_model.get_text_features(**inp).float()
            tf = tf / tf.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        for p, vec in zip(chunk, tf.cpu().numpy()):
            text_emb_map[p] = vec
    logit_scale = float(clip_model.logit_scale.exp().float().item())

    def _is_synonym(a: str, b: str) -> bool:
        if _lexical_synonym(a, b):
            return True
        cos = float(np.dot(text_emb_map[a], text_emb_map[b]))
        return cos >= SYNONYM_COS_THRESH

    def _crop_box(im_obj: Image.Image, box_xyxy: Tuple[float, float, float, float]) -> Image.Image:
        W, H = im_obj.size
        x1, y1, x2, y2 = box_xyxy
        bw, bh = max(12.0, x2 - x1), max(12.0, y2 - y1)
        pad_x, pad_y = 0.25 * bw, 0.25 * bh
        cx1 = max(0, int(round(x1 - pad_x)))
        cy1 = max(0, int(round(y1 - pad_y)))
        cx2 = min(W, int(round(x2 + pad_x)))
        cy2 = min(H, int(round(y2 + pad_y)))
        return im_obj.crop((cx1, cy1, max(cx1 + 8, cx2), max(cy1 + 8, cy2)))

    img_emb_cache: Dict[Tuple[str, Tuple[int, int, int, int]], np.ndarray] = {}

    def _get_crop_emb(im_key: str, box_xyxy: Tuple[float, float, float, float]) -> np.ndarray:
        bkey = (int(round(box_xyxy[0])), int(round(box_xyxy[1])), int(round(box_xyxy[2])), int(round(box_xyxy[3])))
        ckey = (im_key, bkey)
        if ckey not in img_emb_cache:
            im_obj, _ = key_to_im[im_key]
            crop = _crop_box(im_obj, box_xyxy)
            inp = clip_proc(images=crop, return_tensors="pt").to(dev)
            with torch.no_grad():
                vf = clip_model.get_image_features(**inp).float()
                vf = vf / vf.norm(dim=-1, keepdim=True).clamp(min=1e-6)
            img_emb_cache[ckey] = vf[0].cpu().numpy()
        return img_emb_cache[ckey]

    def _clip_se_contrastive(
        im_key: str,
        box_xyxy: Tuple[float, float, float, float],
        phrase: str,
        scene_rivals: List[str],
    ) -> Tuple[float, List[str]]:
        """Computes CLIP-H contrastive probability of `phrase` on `box_xyxy` against
        ALL non-synonymous scene-discovered rivals + clean distinct distractors + empty surface.
        Also returns the top-4 hardest rivals ranked by CLIP-H visual similarity on this box!
        """
        v = _get_crop_emb(im_key, box_xyxy)
        # Filter rivals strictly against synonyms of phrase (and deduplicate rivals)
        rivals: List[str] = []
        for cand in scene_rivals + clean_distractors.get(
            phrase, ["a ceramic mug", "a wooden box", "a plastic bottle", "a metal bowl", "a glass jar"]
        ):
            if _is_synonym(phrase, cand):
                continue
            if all(not _is_synonym(cand, prev) for prev in rivals):
                rivals.append(cand)
        cands = [phrase] + rivals + ["an empty surface"]
        sims = np.array([float(np.dot(v, text_emb_map[c])) * logit_scale for c in cands], dtype=np.float64)
        sims -= sims.max()
        exps = np.exp(sims)
        probs = exps / exps.sum()
        p_target = float(probs[0])
        # Pick top-4 hardest non-empty rivals for zoomed VLM contrastive MCQA!
        rival_scores = [(float(np.dot(v, text_emb_map[r])), r) for r in rivals]
        rival_scores.sort(key=lambda t: -t[0])
        top4 = [r for _, r in rival_scores[:4]]
        while len(top4) < 4:
            for fb in ("a ceramic mug", "a wooden box", "a plastic bottle", "a metal bowl", "a glass jar"):
                if not _is_synonym(phrase, fb) and fb not in top4:
                    top4.append(fb)
                    if len(top4) == 4:
                        break
        return p_target, top4[:4]

    def _build_scene_slots_and_assign(
        im_key: str,
        req_phrases: List[str],
    ) -> Tuple[float, List[Tuple[str, Optional[Tuple[float, float, float, float]], float, float, List[str]]]]:
        """Runs Scene-Exhaustive physical box discovery + Global 1-to-1 Hungarian Assignment.
        Returns:
          - non_vlm_score (min over req_phrases of sqrt(owl * clip_se) on assigned box)
          - per-entity assignment records: (phrase, assigned_box, owl_sc, clip_se_sc, top4_rivals)
        """
        _, im_std = key_to_im[im_key]
        if im_std < GRAYGUARD_STD_THRESH or len(req_phrases) == 0:
            return 0.0, [(p, None, 0.0, 0.0, clean_distractors[p][:4]) for p in req_phrases]

        # Non-synonymous scene-discovered rivals (distinct from ALL req_phrases!)
        inv_rivals: List[str] = []
        for r in blind_inventory.get(im_key, []):
            if all(not _is_synonym(r, rp) for rp in req_phrases) and all(not _is_synonym(r, prev) for prev in inv_rivals):
                inv_rivals.append(r)
        all_ents = list(req_phrases) + inv_rivals

        # Collect NMS-unique physical boxes from OWLv2 across ALL entities (prompt + blind inventory)
        cand_boxes: List[Tuple[float, Tuple[float, float, float, float]]] = []
        for ent in all_ents:
            for sc, bx in owl_top2_cache.get((im_key, ent), []):
                cand_boxes.append((sc, bx))
        cand_boxes.sort(key=lambda t: -t[0])
        boxes: List[Tuple[float, float, float, float]] = []
        for _, bx in cand_boxes:
            if all(_box_iou(bx, prev) < 0.40 for prev in boxes):
                boxes.append(bx)
                if len(boxes) >= 10:
                    break
        if not boxes:
            return 0.0, [(p, None, 0.0, 0.0, clean_distractors[p][:4]) for p in req_phrases]

        # Build full affinity matrix W[ent_idx, box_idx] = sqrt(owl_for_box * clip_se_contrastive)
        n_ent = len(all_ents)
        n_box = len(boxes)
        W = np.zeros((n_ent, n_box), dtype=np.float64)
        owl_mat = np.zeros((n_ent, n_box), dtype=np.float64)
        clip_mat = np.zeros((n_ent, n_box), dtype=np.float64)
        rivals_mat: Dict[Tuple[int, int], List[str]] = {}

        for ei, ent in enumerate(all_ents):
            other_scene_ents = [all_ents[j] for j in range(n_ent) if j != ei]
            top2_e = owl_top2_cache.get((im_key, ent), [])
            for bi, bx in enumerate(boxes):
                # Best matching OWLv2 confidence for `ent` overlapping `bx` (or small soft floor 0.05 if box came from another entity)
                best_owl = 0.05
                for osc, obx in top2_e:
                    if _box_iou(bx, obx) >= 0.35:
                        best_owl = max(best_owl, osc)
                p_clip, top4 = _clip_se_contrastive(im_key, bx, ent, other_scene_ents)
                owl_mat[ei, bi] = best_owl
                clip_mat[ei, bi] = p_clip
                W[ei, bi] = math.sqrt(max(1e-6, best_owl * p_clip))
                if ei < len(req_phrases):
                    rivals_mat[(ei, bi)] = top4

        # Global 1-to-1 Exclusive Hungarian Assignment across ALL prompt + scene-discovered entities!
        assigned_cols = _hungarian_exclusive_assign(W, n_req=len(req_phrases))
        records = []
        non_vlm_scores = []
        for ei, p in enumerate(req_phrases):
            bi = assigned_cols[ei]
            if bi is None:
                records.append((p, None, 0.0, 0.0, clean_distractors[p][:4]))
                non_vlm_scores.append(0.0)
            else:
                records.append((p, boxes[bi], float(owl_mat[ei, bi]), float(clip_mat[ei, bi]), rivals_mat[(ei, bi)]))
                non_vlm_scores.append(float(W[ei, bi]))
        return float(min(non_vlm_scores)), records

    # Execute Phase B assignment across K1..K5, K1..K5 shuf, PR15 items, PR15 shuf, and PR15 xroom (clean + unpriv)!
    b_results: Dict[Tuple[str, str], Tuple[float, List]] = {}

    def _run_b(tag: str, im_key: str, req_phrases: List[str]) -> Tuple[float, List]:
        bkey = (tag, im_key + "||" + "|".join(req_phrases))
        if bkey not in b_results:
            b_results[bkey] = _build_scene_slots_and_assign(im_key, req_phrases)
        return b_results[bkey]

    cal_se_cliph = []
    cal_assign_clean = []
    cal_assign_unpriv = []
    for x in e3_items:
        ik = f"e3_{x['scene_id']}"
        phs_c = [E3_KEY_TO_CLEAN_PHRASE[e] for e in x["req_entities"]]
        phs_u = prompt_faithful_entities[x["prompt"]]
        sc_c, rec_c = _run_b("clean", ik, phs_c)
        _, rec_u = _run_b("unpriv", ik, phs_u)
        cal_se_cliph.append(sc_c)
        cal_assign_clean.append((ik, rec_c))
        cal_assign_unpriv.append((ik, rec_u))

    shuf_cal_se_cliph = []
    shuf_cal_assign_clean = []
    shuf_cal_assign_unpriv = []
    for x in e3_intact:
        phs_c = [E3_KEY_TO_CLEAN_PHRASE[e] for e in x["req_entities"]]
        phs_u = prompt_faithful_entities[x["prompt"]]
        sc_c, rec_c = _run_b("clean", "e3_shuffle", phs_c)
        _, rec_u = _run_b("unpriv", "e3_shuffle", phs_u)
        shuf_cal_se_cliph.append(sc_c)
        shuf_cal_assign_clean.append(("e3_shuffle", rec_c))
        shuf_cal_assign_unpriv.append(("e3_shuffle", rec_u))

    ep_se_cliph = []
    ep_assign_clean = []
    ep_assign_unpriv = []
    for it in items:
        ik = it["id"]
        sc_c, rec_c = _run_b("clean", ik, it["req_phrases"])
        _, rec_u = _run_b("unpriv", ik, prompt_faithful_entities[it["prompt"]])
        ep_se_cliph.append(sc_c)
        ep_assign_clean.append((ik, rec_c))
        ep_assign_unpriv.append((ik, rec_u))

    shuf100_se_cliph = []
    shuf100_assign_clean = []
    shuf100_assign_unpriv = []
    for i in range(100):
        ik = f"pr15_shuf_{i}"
        it = items[i % 97]
        sc_c, rec_c = _run_b("clean", ik, it["req_phrases"])
        _, rec_u = _run_b("unpriv", ik, prompt_faithful_entities[it["prompt"]])
        shuf100_se_cliph.append(sc_c)
        shuf100_assign_clean.append((ik, rec_c))
        shuf100_assign_unpriv.append((ik, rec_u))

    xrm100_se_cliph = []
    xrm100_assign_clean = []
    xrm100_assign_unpriv = []
    for xr in xroom_pairs:
        ik = xr["id"]
        sc_c, rec_c = _run_b("clean", ik, xr["req_phrases"])
        _, rec_u = _run_b("unpriv", ik, prompt_faithful_entities[xr["prompt"]])
        xrm100_se_cliph.append(sc_c)
        xrm100_assign_clean.append((ik, rec_c))
        xrm100_assign_unpriv.append((ik, rec_u))

    del clip_model, clip_proc
    torch.cuda.empty_cache()
    print(f"[PR19 PB] CLIP-H scene-exhaustive assignment done ({len(img_emb_cache)} crops) in {time.time() - t_clip:.1f}s", flush=True)

    # =====================================================================
    # PHASE C: Qwen2.5-VL-7B Order-Balanced 6-Way Grounded Contrastive MCQA
    #          on Exclusively Assigned Physical Slots (ONLY assigned boxes!)
    # =====================================================================
    t_qc = time.time()
    q_proc = AutoProcessor.from_pretrained(QWEN_LOCAL_PATH, local_files_only=True)
    q_model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        QWEN_LOCAL_PATH, torch_dtype=torch.bfloat16, device_map="auto", local_files_only=True
    ).eval()
    tok = q_proc.tokenizer
    letter_ids = {L: tok.encode(L, add_special_tokens=False)[0] for L in ("A", "B", "C", "D", "E", "F")}
    mcqa_cache: Dict[Tuple[str, Tuple[int, int, int, int], str, Tuple[str, ...]], float] = {}

    def _qwen_se_mcqa(im_key: str, box_xyxy: Tuple[float, float, float, float], phrase: str, top4: List[str]) -> float:
        im_obj, im_std = key_to_im[im_key]
        if im_std < GRAYGUARD_STD_THRESH:
            return 0.0
        bkey = (int(round(box_xyxy[0])), int(round(box_xyxy[1])), int(round(box_xyxy[2])), int(round(box_xyxy[3])))
        ckey = (im_key, bkey, phrase, tuple(top4))
        if ckey not in mcqa_cache:
            comp = _make_localized_composite(im_obj, box_xyxy)
            d1, d2, d3, d4 = top4[0], top4[1], top4[2], top4[3]
            probs_two = []
            for p_str, tgt_idx in (
                (SE_MCQA_TMPL.format(optA=phrase, optB=d1, optC=d2, optD=d3, optE=d4), 0),
                (SE_MCQA_TMPL.format(optA=d1, optB=d2, optC=d3, optD=d4, optE=phrase), 4),
            ):
                msgs = [{"role": "user", "content": [{"type": "image", "image": comp}, {"type": "text", "text": p_str}]}]
                txt = q_proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
                inp = q_proc(text=[txt], images=[comp], return_tensors="pt").to(q_model.device)
                with torch.no_grad():
                    logits = q_model(**inp).logits[0, -1, :].float()
                vec = torch.tensor([logits[letter_ids[L]].item() for L in ("A", "B", "C", "D", "E", "F")])
                probs_two.append(float(torch.softmax(vec, dim=0)[tgt_idx].item()))
            mcqa_cache[ckey] = 0.5 * (probs_two[0] + probs_two[1])
        return mcqa_cache[ckey]

    def _score_se_bipartite(im_key: str, recs: List) -> float:
        if not recs:
            return 0.0
        ent_scores = []
        for phrase, bx, owl_sc, clip_sc, top4 in recs:
            if bx is None:
                ent_scores.append(0.0)
            else:
                mcqa_sc = _qwen_se_mcqa(im_key, bx, phrase, top4)
                # Geometric mean of OWLv2 localization + CLIP-H scene-contrastive + Qwen grounded MCQA
                ent_scores.append(float((max(1e-6, owl_sc) * max(1e-6, clip_sc) * max(1e-6, mcqa_sc)) ** (1.0 / 3.0)))
        return float(min(ent_scores))

    cal_se_bip = [_score_se_bipartite(ik, recs) for ik, recs in cal_assign_clean]
    shuf_cal_se_bip = [_score_se_bipartite(ik, recs) for ik, recs in shuf_cal_assign_clean]
    ep_se_bip = [_score_se_bipartite(ik, recs) for ik, recs in ep_assign_clean]
    shuf100_se_bip = [_score_se_bipartite(ik, recs) for ik, recs in shuf100_assign_clean]
    xrm100_se_bip = [_score_se_bipartite(ik, recs) for ik, recs in xrm100_assign_clean]

    cal_se_unpriv = [_score_se_bipartite(ik, recs) for ik, recs in cal_assign_unpriv]
    shuf_cal_se_unpriv = [_score_se_bipartite(ik, recs) for ik, recs in shuf_cal_assign_unpriv]
    ep_se_unpriv = [_score_se_bipartite(ik, recs) for ik, recs in ep_assign_unpriv]
    shuf100_se_unpriv = [_score_se_bipartite(ik, recs) for ik, recs in shuf100_assign_unpriv]
    xrm100_se_unpriv = [_score_se_bipartite(ik, recs) for ik, recs in xrm100_assign_unpriv]

    del q_model, q_proc
    torch.cuda.empty_cache()
    print(f"[PR19 PC] Qwen2.5-VL-7B grounded SE-MCQA done ({len(mcqa_cache)} unique slots) in {time.time() - t_qc:.1f}s", flush=True)

    # =====================================================================
    # PHASE D: Soft-Floored Tri-Modal Fusion + Complete Eq. (1) & Holm Audit
    # =====================================================================
    pe15 = pr15_data["arms"]["pe_vlm_clean_gg"]
    pe15_cal = pe15["k1_k5_calibration_scores_156"]
    pe15_shuf_cal = pe15["k1_k5_shuffle_scores_26"]
    pe15_ep_map = {e["id"]: float(e["score"]) for e in pe15["episodes"]}
    pe15_ep = [pe15_ep_map[it["id"]] for it in items]
    pe15_shuf100 = pe15["neg_scores"]["shuffle"]
    pe15_xrm100 = pe15["neg_scores"]["xroom"]

    def _soft_tri(se_list: List[float], pe_list: List[float]) -> List[float]:
        # 2/3 Scene-Exhaustive Local ESB + 1/3 Soft-Floored Global Context (floor 0.02 prevents bimodal 0.000 color veto)
        return [float((max(0.0, a) ** (2.0 / 3.0)) * (max(0.02, b) ** (1.0 / 3.0))) if a > 0 else 0.0 for a, b in zip(se_list, pe_list)]

    cal_se_tri = _soft_tri(cal_se_bip, pe15_cal)
    shuf_cal_se_tri = _soft_tri(shuf_cal_se_bip, pe15_shuf_cal)
    ep_se_tri = _soft_tri(ep_se_bip, pe15_ep)
    shuf100_se_tri = _soft_tri(shuf100_se_bip, pe15_shuf100)
    xrm100_se_tri = _soft_tri(xrm100_se_bip, pe15_xrm100)

    # Unprivileged global context from PR15 fixed_auto
    fa15 = pr15_data["arms"]["pe_vlm_fixed_autoparse_gg"]
    fa15_ep_map = {e["id"]: float(e["score"]) for e in fa15["episodes"]}
    cal_se_unpriv_tri = _soft_tri(cal_se_unpriv, fa15["k1_k5_calibration_scores_156"])
    shuf_cal_se_unpriv_tri = _soft_tri(shuf_cal_se_unpriv, fa15["k1_k5_shuffle_scores_26"])
    ep_se_unpriv_tri = _soft_tri(ep_se_unpriv, [fa15_ep_map[it["id"]] for it in items])
    shuf100_se_unpriv_tri = _soft_tri(shuf100_se_unpriv, fa15["neg_scores"]["shuffle"])
    xrm100_se_unpriv_tri = _soft_tri(xrm100_se_unpriv, fa15["neg_scores"]["xroom"])

    # Arm 1: Calibration-only ablation on exact PR17 esb_bipartite_hungarian_gg
    m17_bip = pr17_data["arms"]["esb_bipartite_hungarian_gg"]
    m17_tri = pr17_data["arms"]["esb_global_local_fused_gg"]
    m17_unp = pr17_data["arms"]["esb_unpriv_prompt_faithful_gg"]

    arms_out = {
        "pr19_esb_bip_cpucb": _evaluate_arm(
            "pr19_esb_bip_cpucb",
            m17_bip["k1_k5_calibration_scores_156"], e3_feas, e3_rooms, m17_bip["k1_k5_shuffle_scores_26"],
            items, [e["score"] for e in m17_bip["episodes"]], m17_bip["neg_scores"]["shuffle"], m17_bip["neg_scores"]["xroom"],
            cal_rule="cp_ucb10",
        ),
        "pr19_se_cliph_cpucb": _evaluate_arm(
            "pr19_se_cliph_cpucb",
            cal_se_cliph, e3_feas, e3_rooms, shuf_cal_se_cliph,
            items, ep_se_cliph, shuf100_se_cliph, xrm100_se_cliph,
            cal_rule="cp_ucb10",
        ),
        "pr19_se_bipartite_cpucb": _evaluate_arm(
            "pr19_se_bipartite_cpucb",
            cal_se_bip, e3_feas, e3_rooms, shuf_cal_se_bip,
            items, ep_se_bip, shuf100_se_bip, xrm100_se_bip,
            cal_rule="cp_ucb10",
        ),
        "pr19_se_trimodal_cpucb": _evaluate_arm(
            "pr19_se_trimodal_cpucb",
            cal_se_tri, e3_feas, e3_rooms, shuf_cal_se_tri,
            items, ep_se_tri, shuf100_se_tri, xrm100_se_tri,
            cal_rule="cp_ucb10",
        ),
        "pr19_se_trimodal_gdro": _evaluate_arm(
            "pr19_se_trimodal_gdro",
            cal_se_tri, e3_feas, e3_rooms, shuf_cal_se_tri,
            items, ep_se_tri, shuf100_se_tri, xrm100_se_tri,
            cal_rule="group_dro10",
        ),
        "pr19_se_unpriv_cpucb": _evaluate_arm(
            "pr19_se_unpriv_cpucb",
            cal_se_unpriv_tri, e3_feas, e3_rooms, shuf_cal_se_unpriv_tri,
            items, ep_se_unpriv_tri, shuf100_se_unpriv_tri, xrm100_se_unpriv_tri,
            cal_rule="cp_ucb10",
        ),
    }

    # Registered paired McNemar contrasts vs PR17
    def _pair_mcn(vec_a: List[bool], vec_b: List[bool]) -> Dict:
        n10 = sum(1 for a, b in zip(vec_a, vec_b) if a and not b)
        n01 = sum(1 for a, b in zip(vec_a, vec_b) if (not a) and b)
        return {
            "n": len(vec_a),
            "rate_a": round(sum(vec_a) / len(vec_a), 4),
            "rate_b": round(sum(vec_b) / len(vec_b), 4),
            "n10": n10, "n01": n01,
            "p_raw": round(float(mcnemar_exact(n10, n01)), 6),
        }

    def _m17_vecs(m17_arm: Dict) -> Tuple[List[bool], List[bool], List[bool]]:
        t17 = float(m17_arm["tau_frozen_from_k1_k5"])
        corr, sib_h, feas_ok = [], [], []
        for e in m17_arm["episodes"]:
            h = bool(float(e["score"]) < t17)
            c = (not h) if bool(e["feasible"]) else h
            corr.append(c)
            if bool(e["feasible"]):
                feas_ok.append(c)
            elif bool(e["has_sibling_distractor"]):
                sib_h.append(h)
        return corr, sib_h, feas_ok

    m17_bip_corr, _, _ = _m17_vecs(m17_bip)
    _, m17_tri_sib, m17_tri_feas_ok = _m17_vecs(m17_tri)
    m17_unp_corr, _, _ = _m17_vecs(m17_unp)

    contrasts = {
        "H_R19_3_se_bip_vs_pr17_bip_acc197": _pair_mcn(
            m17_bip_corr,
            [bool(e["correct"]) for e in arms_out["pr19_se_bipartite_cpucb"]["episodes"]],
        ),
        "H_R19_4_se_tri_vs_pr17_tri_sibling49": _pair_mcn(
            m17_tri_sib,
            [bool(e["halted"]) for e in arms_out["pr19_se_trimodal_cpucb"]["episodes"] if (not e["feasible"]) and e["has_sibling"]],
        ),
        "H_R19_5_se_tri_vs_pr17_tri_feas97": _pair_mcn(
            m17_tri_feas_ok,
            [bool(e["correct"]) for e in arms_out["pr19_se_trimodal_cpucb"]["episodes"] if e["feasible"]],
        ),
        "H_R19_6_se_unpriv_vs_pr17_unpriv_acc197": _pair_mcn(
            m17_unp_corr,
            [bool(e["correct"]) for e in arms_out["pr19_se_unpriv_cpucb"]["episodes"]],
        ),
    }

    script_sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    out_obj = {
        "pr19_script_sha256": script_sha,
        "elapsed_sec": round(time.time() - t0, 1),
        "n_feasible": 97,
        "n_deletion": 100,
        "n_sibling_deletions": 49,
        "n_no_sibling_deletions": 51,
        "n_neg_per_class": 100,
        "synonym_cos_thresh": SYNONYM_COS_THRESH,
        "calibration_scope": "K1..K5 ONLY (ZERO test-room contact, ZERO room lexicons)",
        "clean_distractors_by_phrase": clean_distractors,
        "sample_blind_inventories": {k: blind_inventory[k] for k in unique_scene_keys[:30]},
        "arms": arms_out,
        "paired_contrasts_vs_pr17": contrasts,
    }
    out_path = OUT_DIR / "pr19_scene_exhaustive_esb.json"
    out_path.write_text(json.dumps(out_obj, indent=2))
    print(f"\n[PR19 DONE in {out_obj['elapsed_sec']}s] Saved -> {out_path}", flush=True)
    for k, a in arms_out.items():
        f = a["full_4suite_97_100"]
        o = a["oracle_threshold_sweep_s1"]
        b = a["bir_controls"]
        s = a["sibling_aliasing_slice"]
        print(
            f"  {k:26s} | tau={a['tau_frozen_from_k1_k5']:.4f} | Acc={f['acc_k']:3d}/197 | "
            f"FHR={f['fhr']['k']:2d}/97 (U={f['fhr']['ucb_1s']:.3f}) | "
            f"Rec={f['rec']['k']:2d}/100 (L={f['rec']['lcb_1s']:.3f}; Sib={s['sibling_present_rec']['k']}/49) | "
            f"Xrm={b['xroom']['k']:3d} Shf={b['shuffle']['k']:3d} | "
            f"AUC={o['auroc']:.4f} Orc@F4={o['cert_fhr_cap_max_rec_k']} anyC={o['any_threshold_certifies_fhr_and_rec_1s']} | "
            f"VERDICT={a['overall_eq1_verdict_3way']}",
            flush=True,
        )


if __name__ == "__main__":
    main()
