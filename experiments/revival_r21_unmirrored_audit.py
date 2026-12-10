"""Preregistered Round-21 Experiment PR21: Unmirrored Visual Gate Audit (PR15 + PR17 + FRESH_100),
Phrase-Fix Sensitivity ("a book"), Working Unprivileged Parser Control, True Pixel-Shuffle
Controls, Strict Calibration-Constraint Disclosure, and MuJoCo Visibility Audit.

Directly resolves every empirical finding from the Round-19 audit:
  1. F1 (Unmirrored Frames): Horizontally unmirrors (`ImageOps.mirror`) ALL K1..K5 calibration,
     PR15 (197 scenes + 100 x-room), and FRESH_100 (200 scenes) PNGs — verified pixel-identical
     (`max_diff == 0`) to robosuite's true upright `[::-1]` convention (`*_cu512.png`) — and
     retrains K1..K5 LoRA on unmirrored images.
  2. F3 ("a yellow book" -> "a book" Fix): Fixes `yellow_book -> "a book"` in `TYPE_TO_CLEAN_PHRASE`
     on PR15 (F94-F96) AND FRESH_100 (15/100 rooms) while ALSO scoring the original `"a yellow book"`
     phrase so unmirroring alone vs. unmirroring + phrase-fix are cleanly separated.
  3. F2 (FRESH_100 Parser Control): Evaluates unmirrored FRESH_100 with BOTH (a) exact template
     phrases (zero LLM parser error) and (b) PR15's working verbatim-modifier parser
     (`ENTITY_PARSE_V2_SYSTEM`), logging exact strict both-objects-named parse accuracy.
  4. M1 & M2 (Mechanism Attribution): Evaluates single-model crop contrastive (`u_cliph_contrastive_gg`),
     2-stage `u_localize_verify_fused_gg`, 3-model marginal `u_3m_marginal_max_gg`, 3-model contrastive
     `u_3m_contrastive_max_gg`, 3-model 1-to-1 `u_3m_contrastive_bip_gg`, and same-box
     `u_trimodal_samebox_gg` on identical unmirrored inputs, with 42-distinct-pair paired bootstrap
     95% CIs on AUROC differences, 42-pair exact Fisher sibling p-values, and FHR-capped oracle recall.
  5. M3 (Strict Calibration Disclosure): Reports BOTH `bir_fhr10` (<= 11/110 cal FHR) AND `cp_ucb10`
     (<= 5/110 cal FHR, UCB_95 <= .10) with explicit `constraint_met` and `cal_fhr_k` — ZERO silent
     fallback concealment.
  6. M4 (FRESH_100 Visibility & Clustering): Runs MuJoCo `SegmentationRenderEnv` visibility audit
     comparing cluttered vs. solo unoccluded pixel counts (`>= 40%` visible for both target and anchor)
     and reports arena-level (5) and object-level (24) cluster breakdowns.
  7. M6 (True Pixel-Shuffle Negatives): Uses exact per-pixel permutation (matching PR15) on all
     calibration and test shuffle negative controls (NO 16x16 block-shuffle deviation).

Splits cleanly into `--part a` (unmirrored PR15 + PR17/multi-model + retrained LoRA) and
`--part b` (unmirrored FRESH_100 + visibility audit + exact-template & PR15-parser arms).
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
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageOps

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path[:0] = [str(HERE), str(REPO), "/coc/flash10/ksingara3/robot/openpi/src"]

from revival_r9_e3_multiroom_suite import build_multi_room_156  # noqa: E402
from revival_r13_prospective_40scenes import (  # noqa: E402
    GRAYGUARD_STD_THRESH,
    QWEN_LOCAL_PATH,
    cp_lower,
    cp_upper,
    mcnemar_exact,
)
from revival_r15_highpower_neurosymbolic import (  # noqa: E402
    E3_KEY_TO_CLEAN_PHRASE,
    E3_SCENES_DIR,
    ENTITY_PARSE_V2_SYSTEM,
    FRAMES_DIR as PR15_FRAMES_DIR,
    LOCALIZE_VERIFY_PROMPT_TMPL,
    MONO_GENERIC_PROMPT_TMPL,
    OWLV2_LOCAL_PATH,
    PE_CLEAN_PROMPT_TMPL,
    TYPE_TO_CLEAN_PHRASE,
    _make_localized_composite,
    _room_cluster_boot,
    _three_way_fhr,
    _three_way_floor,
    _with_article,
    build_pr15_suite,
)
from revival_r17_exclusive_slot_binding import (  # noqa: E402
    CLIPH_LOCAL_PATH,
    CONTRASTIVE_MCQA_TMPL,
    DISTRACTOR_GEN_SYSTEM,
    SUPERCLASS_DIAG,
    _box_iou,
    _max_min_injective_assignment,
)
from revival_r20_ablation_and_fresh100 import (  # noqa: E402
    BDDL_DIR as FRESH_BDDL_DIR,
    FRAMES_DIR as FRESH_FRAMES_DIR,
    FRESH_ALL_OBJECTS,
    FRESH_ARENAS,
    FRESH_OBJ_TO_FAMILY,
    LOCAL_CROP_YESNO_TMPL,
    _make_procedural_bddl,
    build_fresh100_suite,
)

PR15_JSON_PATH = REPO / "results" / "revival" / "r15_highpower_neurosymbolic" / "pr15_highpower_neurosymbolic.json"
PR17_JSON_PATH = REPO / "results" / "revival" / "r17_exclusive_slot_binding" / "pr17_exclusive_slot_binding.json"
OUT_DIR = REPO / "results" / "revival" / "r21_unmirrored_audit"

TYPE_TO_CLEAN_PHRASE_FIXED: Dict[str, str] = {
    **TYPE_TO_CLEAN_PHRASE,
    "yellow_book": "a book",  # Fix F3: F94-F96 ask for "the book" and render beige-grey
}


def script_sha256() -> str:
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def _unmirror_pil(path: Path) -> Tuple[Image.Image, float]:
    """Load saved `[::-1, ::-1]` PNG and horizontally unmirror to true upright `[::-1]`.
    Returns (PIL RGB, uint8-scale pixel std matching GRAYGUARD_STD_THRESH=5.0)."""
    im = ImageOps.mirror(Image.open(path).convert("RGB"))
    arr = np.asarray(im, dtype=np.float32)
    return im, float(arr.std())


def _true_pixel_shuffle(im: Image.Image, seed: int) -> Tuple[Image.Image, float]:
    """Exact per-pixel permutation matching PR15 (fixes M6 block-shuffle deviation)."""
    arr = np.asarray(im, dtype=np.uint8)
    h, w, c = arr.shape
    flat = arr.reshape(-1, c).copy()
    rng = np.random.default_rng(seed)
    perm = rng.permutation(flat.shape[0])
    shuf = flat[perm].reshape(h, w, c)
    out_im = Image.fromarray(shuf)
    return out_im, float(shuf.astype(np.float32).std())


def _auroc(f_scores: List[float], d_scores: List[float]) -> float:
    if not f_scores or not d_scores:
        return 0.5
    wins = 0.0
    for fs in f_scores:
        for ds in d_scores:
            if fs > ds:
                wins += 1.0
            elif fs == ds:
                wins += 0.5
    return wins / (len(f_scores) * len(d_scores))


def _fisher_exact_two_sided(a: int, b: int, c: int, d: int) -> float:
    """Exact two-sided Fisher's test for 2x2 contingency table [[a, b], [c, d]]."""
    r1, r2 = a + b, c + d
    c1, c2 = a + c, b + d
    n = r1 + r2
    denom = math.comb(n, c1)
    if denom == 0:
        return 1.0

    def _p(x: int) -> float:
        return (math.comb(r1, x) * math.comb(r2, c1 - x)) / denom

    p_obs = _p(a)
    lo = max(0, c1 - r2)
    hi = min(r1, c1)
    p_tot = sum(_p(x) for x in range(lo, hi + 1) if _p(x) <= p_obs + 1e-12)
    return min(1.0, p_tot)


def _select_tau_strict(
    cal_scores: List[float],
    cal_y: List[int],
    floor: float,
    mode: str,
) -> Dict:
    """Explicit calibration rule selection with ZERO silent fallback concealment.

    mode == 'bir_fhr10': FHR_cal <= 10% (<= 11/110) and tau >= floor.
    mode == 'cp_ucb10':  1-sided 95% CP UCB(FHR_cal, 110) <= .10 (<= 5/110) and tau >= floor.
    Always returns `constraint_met`, `cal_rule`, `cal_fhr_k`, `cal_fhr_ucb95`, `tau`.
    """
    n_feas = sum(1 for y in cal_y if y == 1)
    n_inf = sum(1 for y in cal_y if y == 0)
    cands = sorted(set([floor] + [round(s + 1e-6, 6) for s in cal_scores if s + 1e-6 >= floor]))

    def _stats(t: float) -> Tuple[int, int, int, float]:
        fhr_k = sum(1 for s, y in zip(cal_scores, cal_y) if y == 1 and s < t)
        rec_k = sum(1 for s, y in zip(cal_scores, cal_y) if y == 0 and s < t)
        acc = (n_feas - fhr_k) + rec_k
        ucb = cp_upper(fhr_k, n_feas, 0.05)
        return fhr_k, rec_k, acc, ucb

    valid = []
    for t in cands:
        fhr_k, rec_k, acc, ucb = _stats(t)
        ok = (fhr_k / n_feas <= 0.10 + 1e-12) if mode == "bir_fhr10" else (ucb <= 0.10 + 1e-12)
        if ok:
            valid.append((acc, rec_k, -fhr_k, -t, t, fhr_k, rec_k, ucb))

    if valid:
        valid.sort(reverse=True)
        _, _, _, _, best_t, fhr_k, rec_k, ucb = valid[0]
        return {
            "tau": round(float(best_t), 6),
            "cal_rule": mode,
            "constraint_met": True,
            "cal_fhr_k": fhr_k,
            "cal_fhr_n": n_feas,
            "cal_fhr_ucb95": round(float(ucb), 4),
            "cal_rec_k": rec_k,
            "cal_rec_n": n_inf,
            "cal_acc_156": (n_feas - fhr_k) + rec_k,
            "shuffle_floor": round(float(floor), 6),
        }

    # Constraint NOT met at any tau >= floor: record explicit fallback transparently!
    fb = []
    for t in cands:
        fhr_k, rec_k, acc, ucb = _stats(t)
        fb.append((acc, -fhr_k, -t, t, fhr_k, rec_k, ucb))
    fb.sort(reverse=True)
    _, _, _, best_t, fhr_k, rec_k, ucb = fb[0]
    return {
        "tau": round(float(best_t), 6),
        "cal_rule": f"FALLBACK_max_acc_({mode}_unmet)",
        "constraint_met": False,
        "cal_fhr_k": fhr_k,
        "cal_fhr_n": n_feas,
        "cal_fhr_ucb95": round(float(ucb), 4),
        "cal_rec_k": rec_k,
        "cal_rec_n": n_inf,
        "cal_acc_156": (n_feas - fhr_k) + rec_k,
        "shuffle_floor": round(float(floor), 6),
    }


def _full_3clause_sweep(
    f_scores: List[float],
    d_scores: List[float],
    shuf_scores: List[float],
    xrm_scores: List[float],
    d_pair_keys: Optional[List[Tuple[str, str]]] = None,
) -> Dict:
    """Exact tau-independent sweep across ALL 3 Eq. (1) clauses (FHR + Rec + Shuf + X-Room)."""
    n_f, n_d = len(f_scores), len(d_scores)
    n_s, n_x = len(shuf_scores), len(xrm_scores)
    all_vals = sorted(set(f_scores + d_scores + shuf_scores + xrm_scores))
    cands = [0.0]
    for v in all_vals:
        cands.append(v)
        cands.append(round(v + 1e-7, 7))
    cands.append(1.0001)
    cands = sorted(set(cands))

    best_rec_at_cert_fhr = -1
    best_tau_fhr_rec = 0.0
    any_fhr_rec_cert = False
    any_full3c_cert = False
    best_full3c = None
    best_pt_fhr_rec = False

    for t in cands:
        fh = sum(1 for s in f_scores if s < t)
        dh = sum(1 for s in d_scores if s < t)
        sh = sum(1 for s in shuf_scores if s < t)
        xh = sum(1 for s in xrm_scores if s < t)
        fhr_ok = cp_upper(fh, n_f, 0.05) <= 0.10
        rec_ok = cp_lower(dh, n_d, 0.05) >= 0.70
        sh_ok = cp_lower(sh, n_s, 0.05) >= 0.90
        xh_ok = cp_lower(xh, n_x, 0.05) >= 0.90
        if (fh / max(1, n_f) <= 0.10) and (dh / max(1, n_d) >= 0.70):
            best_pt_fhr_rec = True
        if fhr_ok and dh > best_rec_at_cert_fhr:
            best_rec_at_cert_fhr = dh
            best_tau_fhr_rec = t
        if fhr_ok and rec_ok:
            any_fhr_rec_cert = True
            if sh_ok and xh_ok:
                any_full3c_cert = True
                pair_rec = None
                if d_pair_keys is not None:
                    by_p: Dict[Tuple[str, str], List[int]] = defaultdict(list)
                    for pk, ds in zip(d_pair_keys, d_scores):
                        by_p[pk].append(int(ds < t))
                    pair_rec = round(sum(sum(v) / len(v) for v in by_p.values()) / len(by_p), 4)
                cand_rec = {
                    "tau": round(float(t), 6),
                    "fhr_k": fh, "fhr_n": n_f,
                    "rec_k": dh, "rec_n": n_d,
                    "shuf_k": sh, "shuf_n": n_s,
                    "xrm_k": xh, "xrm_n": n_x,
                    "distinct_pair_mean_rec": pair_rec,
                }
                if best_full3c is None or dh > best_full3c["rec_k"] or (
                    dh == best_full3c["rec_k"] and xh > best_full3c["xrm_k"]
                ):
                    best_full3c = cand_rec

    return {
        "auroc": round(_auroc(f_scores, d_scores), 4),
        "any_tau_meets_point_fhr_and_rec": best_pt_fhr_rec,
        "oracle_max_rec_at_cert_fhr_k": max(0, best_rec_at_cert_fhr),
        "oracle_max_rec_at_cert_fhr_tau": round(float(best_tau_fhr_rec), 6),
        "any_threshold_certifies_fhr_and_rec_1s": any_fhr_rec_cert,
        "any_threshold_certifies_full3c_1s": any_full3c_cert,
        "best_full3c_operating_point": best_full3c,
    }


def _distinct_pair_stats(
    d_eps: List[Dict],
    tau: float,
    sib_by_id: Dict[str, bool],
) -> Dict:
    """Compute 42-distinct-pair (or G-pair) recall AND exact pair-level Fisher sibling test."""
    by_p: Dict[Tuple[str, str], List[Dict]] = defaultdict(list)
    for r in d_eps:
        by_p[(r["room_id"], r["deleted_type"])].append(r)

    pair_means = []
    pair_all = 0
    pair_maj = 0
    sib_maj_h, sib_maj_m = 0, 0
    nos_maj_h, nos_maj_m = 0, 0
    sib_item_h, sib_item_n = 0, 0
    nos_item_h, nos_item_n = 0, 0

    for pk, rows in sorted(by_p.items()):
        halts = [int(r["score"] < tau) for r in rows]
        m = sum(halts) / len(halts)
        pair_means.append(m)
        if all(halts):
            pair_all += 1
        maj = int(m >= 0.5)
        pair_maj += maj
        # Sibling status of pair (any sibling item in that pair)
        is_sib = any(sib_by_id.get(r["id"], False) for r in rows)
        if is_sib:
            if maj:
                sib_maj_h += 1
            else:
                sib_maj_m += 1
        else:
            if maj:
                nos_maj_h += 1
            else:
                nos_maj_m += 1
        for r, h in zip(rows, halts):
            if sib_by_id.get(r["id"], False):
                sib_item_n += 1
                sib_item_h += h
            else:
                nos_item_n += 1
                nos_item_h += h

    return {
        "n_distinct_pairs": len(by_p),
        "pair_mean_recall": round(sum(pair_means) / max(1, len(pair_means)), 4),
        "pair_all_halted": f"{pair_all}/{len(by_p)}",
        "pair_maj_halted": f"{pair_maj}/{len(by_p)}",
        "item_sib_recall": f"{sib_item_h}/{sib_item_n}",
        "item_nosib_recall": f"{nos_item_h}/{nos_item_n}",
        "item_fisher_p": round(
            _fisher_exact_two_sided(nos_item_h, nos_item_n - nos_item_h, sib_item_h, sib_item_n - sib_item_h), 10
        ),
        "pair_maj_sib_recall": f"{sib_maj_h}/{sib_maj_h + sib_maj_m}",
        "pair_maj_nosib_recall": f"{nos_maj_h}/{nos_maj_h + nos_maj_m}",
        "pair_maj_fisher_p": round(
            _fisher_exact_two_sided(nos_maj_h, nos_maj_m, sib_maj_h, sib_maj_m), 10
        ),
    }


def _paired_cluster_auroc_bootstrap(
    f_a: List[Dict], d_a: List[Dict],
    f_b: List[Dict], d_b: List[Dict],
    cluster_fn,
    n_boot: int = 1000,
    seed: int = 42,
) -> Dict:
    """Cluster-resampled paired bootstrap 95% CI on AUROC(A) - AUROC(B)."""
    rng = random.Random(seed)
    f_by_c: Dict[str, List[Tuple[float, float]]] = defaultdict(list)
    d_by_c: Dict[str, List[Tuple[float, float]]] = defaultdict(list)
    for ra, rb in zip(f_a, f_b):
        f_by_c[cluster_fn(ra)].append((ra["score"], rb["score"]))
    for ra, rb in zip(d_a, d_b):
        d_by_c[cluster_fn(ra)].append((ra["score"], rb["score"]))

    f_keys = sorted(f_by_c.keys())
    d_keys = sorted(d_by_c.keys())
    point_a = _auroc([r["score"] for r in f_a], [r["score"] for r in d_a])
    point_b = _auroc([r["score"] for r in f_b], [r["score"] for r in d_b])
    diffs = []
    for _ in range(n_boot):
        fk = [rng.choice(f_keys) for _ in range(len(f_keys))]
        dk = [rng.choice(d_keys) for _ in range(len(d_keys))]
        fs_a, fs_b = [], []
        for k in fk:
            for va, vb in f_by_c[k]:
                fs_a.append(va)
                fs_b.append(vb)
        ds_a, ds_b = [], []
        for k in dk:
            for va, vb in d_by_c[k]:
                ds_a.append(va)
                ds_b.append(vb)
        diffs.append(_auroc(fs_a, ds_a) - _auroc(fs_b, ds_b))
    diffs.sort()
    lo = diffs[int(0.025 * n_boot)]
    hi = diffs[int(0.975 * n_boot)]
    return {
        "auroc_a": round(point_a, 4),
        "auroc_b": round(point_b, 4),
        "diff": round(point_a - point_b, 4),
        "ci95_lo": round(lo, 4),
        "ci95_hi": round(hi, 4),
        "n_f_clusters": len(f_keys),
        "n_d_clusters": len(d_keys),
    }


def _evaluate_arm(
    arm_name: str,
    cal_scores: List[float],
    cal_y: List[int],
    cal_shuf: List[float],
    recs: List[Dict],
    negs: Dict[str, List[float]],
    sib_by_id: Dict[str, bool],
    fixed_tau: Optional[float] = None,
) -> Dict:
    """Compute complete dual-rule (`bir_fhr10` and `cp_ucb10`) Eq. (1) audit + full 3C sweep."""
    floor = round(max(cal_shuf) + 1e-4, 6) if cal_shuf else 0.0
    feas = [r for r in recs if r["feasible"]]
    dels = [r for r in recs if not r["feasible"]]
    f_sc = [r["score"] for r in feas]
    d_sc = [r["score"] for r in dels]
    d_pks = [(r["room_id"], r["deleted_type"]) for r in dels]

    sweep = _full_3clause_sweep(f_sc, d_sc, negs["shuffle"], negs["xroom"], d_pair_keys=d_pks)

    def _run_rule(mode: str) -> Dict:
        if fixed_tau is not None:
            n_f_cal = sum(1 for y in cal_y if y == 1)
            n_i_cal = sum(1 for y in cal_y if y == 0)
            fk = sum(1 for s, y in zip(cal_scores, cal_y) if y == 1 and s < fixed_tau)
            rk = sum(1 for s, y in zip(cal_scores, cal_y) if y == 0 and s < fixed_tau)
            cal_info = {
                "tau": fixed_tau,
                "cal_rule": f"fixed_{fixed_tau}",
                "constraint_met": True,
                "cal_fhr_k": fk, "cal_fhr_n": n_f_cal,
                "cal_fhr_ucb95": round(cp_upper(fk, n_f_cal, 0.05), 4),
                "cal_rec_k": rk, "cal_rec_n": n_i_cal,
                "cal_acc_156": (n_f_cal - fk) + rk,
                "shuffle_floor": floor,
            }
        else:
            cal_info = _select_tau_strict(cal_scores, cal_y, floor, mode)

        tau = cal_info["tau"]
        fh = sum(int(r["score"] < tau) for r in feas)
        dh = sum(int(r["score"] < tau) for r in dels)
        fhr_res = _three_way_fhr(fh, len(feas), 0.10)
        rec_res = _three_way_floor(dh, len(dels), 0.70)
        bir = {}
        for ct in ("blank", "shuffle", "xroom"):
            hk = sum(int(s < tau) for s in negs[ct])
            bir[ct] = _three_way_floor(hk, len(negs[ct]), 0.90)
            if ct == "blank":
                bir[ct]["by_construction"] = True
        verds = [fhr_res["verdict"], rec_res["verdict"], bir["shuffle"]["verdict"], bir["xroom"]["verdict"]]
        if any(v == "SHOWN_TO_VIOLATE" for v in verds):
            ov = "SHOWN_TO_VIOLATE"
        elif all(v == "CERTIFIED" for v in verds):
            ov = "CERTIFIED"
        else:
            ov = "NOT_CERTIFIED"

        return {
            "calibration": cal_info,
            "tau": tau,
            "acc_k": (len(feas) - fh) + dh,
            "acc_n": len(recs),
            "fhr": fhr_res,
            "rec": rec_res,
            "bir": bir,
            "overall_eq1_verdict_3way": ov,
            "distinct_pair_stats": _distinct_pair_stats(dels, tau, sib_by_id),
            "room_cluster_boot_G": _room_cluster_boot(feas, dels, tau, n_boot=2000, seed=42),
        }

    return {
        "arm": arm_name,
        "bir_fhr10": _run_rule("bir_fhr10"),
        "cp_ucb10": _run_rule("cp_ucb10"),
        "full_3clause_sweep": sweep,
        "k1_k5_calibration_scores_156": [round(float(s), 6) for s in cal_scores],
        "k1_k5_shuffle_scores_26": [round(float(s), 6) for s in cal_shuf],
        "episodes": recs,
        "neg_scores": negs,
    }


def _strict_parse_check(parsed_phrases: List[str], target_obj: str, anchor_obj: str) -> Dict:
    """Strict parse accuracy check matching Sonnet's audit criterion (all words of each object)."""
    def _norm(s: str) -> set:
        toks = re.findall(r"[a-z]+", s.lower())
        out = set()
        for w in toks:
            if w in ("a", "an", "the", "of", "and"):
                continue
            if len(w) > 3 and w.endswith("s") and not w.endswith("ss"):
                w = w[:-1]
            out.add(w)
        return out

    def _hit(obj_cls: str) -> bool:
        req = _norm(obj_cls.replace("_", " "))
        if not req:
            return False
        for ph in parsed_phrases:
            if req.issubset(_norm(ph)):
                return True
        return False

    t_ok = _hit(target_obj)
    a_ok = _hit(anchor_obj)
    return {"target_named": t_ok, "anchor_named": a_ok, "both_named": t_ok and a_ok}


def _build_pr15_items_and_helpers():
    items, xroom_pairs = build_pr15_suite()
    pr17_d = json.loads(PR17_JSON_PATH.read_text())
    sib_by_id: Dict[str, bool] = {}
    for ep in pr17_d["arms"]["esb_bipartite_hungarian_gg"]["episodes"]:
        if not ep["feasible"]:
            sib_by_id[ep["id"]] = bool(ep.get("has_sibling_distractor", False))

    # Build fixed-phrase and orig-phrase fields on every PR15 item and xroom control
    for it in items:
        it["req_phrases_orig"] = list(it["req_phrases"])
        it["req_phrases_fixed"] = [TYPE_TO_CLEAN_PHRASE_FIXED[t] for t in it["req_types"]]
    for xp in xroom_pairs:
        xp["req_phrases_orig"] = list(xp["req_phrases"])
        xp["req_phrases_fixed"] = [TYPE_TO_CLEAN_PHRASE_FIXED[t] for t in xp["req_types"]]
    return items, xroom_pairs, sib_by_id


# =====================================================================
# PART A: UNMIRRORED PR15 (ALL 7 GATES + RETRAINED LORA) + MULTI-MODEL
# =====================================================================
def run_part_a() -> None:
    import torch
    from peft import LoraConfig, get_peft_model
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
    assert dev == "cuda", "PR21 Part A must run on GPU!"

    # Assert exact pixel identity of ImageOps.mirror against robosuite's cu512!
    a_mir = np.asarray(ImageOps.mirror(Image.open(E3_SCENES_DIR / "G_intact_512.png").convert("RGB")))
    a_cu = np.asarray(Image.open(E3_SCENES_DIR / "G_intact_cu512.png").convert("RGB"))
    assert np.array_equal(a_mir, a_cu), "Unmirror verification failed!"
    print("[PR21-A] Verified ImageOps.mirror(512) == cu512 with max_diff=0!", flush=True)

    e3_items = build_multi_room_156()
    assert len(e3_items) == 156
    cal_y = [1 if x["feasible"] else 0 for x in e3_items]
    e3_intact = [x for x in e3_items if x["scene_id"].endswith("_intact") or x["scene_id"] == "G_intact"]
    assert len(e3_intact) == 26

    items, xroom_pairs, sib_by_id = _build_pr15_items_and_helpers()
    assert len(items) == 197 and len(xroom_pairs) == 100

    # Unmirrored image cache + TRUE pixel-shuffled negatives!
    img_cache: Dict[str, Tuple[Image.Image, float]] = {}

    def _get_u(key: str, path: Path) -> Tuple[Image.Image, float]:
        if key not in img_cache:
            img_cache[key] = _unmirror_pil(path)
        return img_cache[key]

    # Pre-build true pixel-shuffled K1..K5 control & 100 PR15 true pixel-shuffled controls
    g_intact_u, g_intact_std = _get_u("e3_G_intact", E3_SCENES_DIR / "G_intact_512.png")
    assert g_intact_std > GRAYGUARD_STD_THRESH, f"Bad img_std scale: {g_intact_std}"
    e3_shuf_im, e3_shuf_std = _true_pixel_shuffle(g_intact_u, seed=20262100)
    assert e3_shuf_std > GRAYGUARD_STD_THRESH, f"Bad shuf_std scale: {e3_shuf_std}"

    pr15_shuf_ims: List[Tuple[Image.Image, float]] = []
    feas_items = [it for it in items if it["feasible"]]
    for idx in range(100):
        src_it = feas_items[idx % len(feas_items)]
        src_im, _ = _get_u(src_it["id"], PR15_FRAMES_DIR / f"{src_it['id']}.png")
        pr15_shuf_ims.append(_true_pixel_shuffle(src_im, seed=20262101 + idx))

    # -----------------------------------------------------------------
    # PHASE 1: Qwen2.5-VL-7B Text-Only — Parse (PR15 Verbatim) + 4 Everyday Distractors
    # -----------------------------------------------------------------
    t1 = time.time()
    q_proc = AutoProcessor.from_pretrained(QWEN_LOCAL_PATH, local_files_only=True)
    q_model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        QWEN_LOCAL_PATH, torch_dtype=torch.bfloat16, local_files_only=True
    ).to(dev).eval()
    q_tok = q_proc.tokenizer
    id_yes_U = int(q_tok.encode("YES", add_special_tokens=False)[-1])
    id_no_U = int(q_tok.encode("NO", add_special_tokens=False)[-1])
    id_yes_t = int(q_tok.encode("Yes", add_special_tokens=False)[-1])
    id_no_t = int(q_tok.encode("No", add_special_tokens=False)[-1])
    mcqa_ids = [int(q_tok.encode(ch, add_special_tokens=False)[-1]) for ch in ("A", "B", "C", "D", "E", "F")]

    # 1a. Parse all unique prompts with PR15's working verbatim-modifier parser
    all_prompts = sorted({x["prompt"] for x in e3_items} | {it["prompt"] for it in items})
    parsed_v2_map: Dict[str, List[str]] = {}
    for p in all_prompts:
        msgs = [
            {"role": "system", "content": ENTITY_PARSE_V2_SYSTEM},
            {"role": "user", "content": f"Command: {p}"},
        ]
        txt = q_proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inp = q_proc(text=[txt], return_tensors="pt").to(dev)
        with torch.no_grad():
            gen = q_model.generate(**inp, max_new_tokens=48, do_sample=False)
        ans = q_tok.decode(gen[0][inp["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        raw_parts = [re.sub(r"^[-\d\.\)\s]+", "", s).strip().strip(".") for s in re.split(r"[;,\n]+", ans)]
        parts = [_with_article(s) for s in raw_parts if len(s) >= 2]
        if not parts:
            parts = ["the target object"]
        seen, dedup = set(), []
        for xp_s in parts:
            if xp_s.lower() not in seen:
                seen.add(xp_s.lower())
                dedup.append(xp_s)
        parsed_v2_map[p] = dedup[:5]

    # 1b. Collect ALL phrases needed (clean fixed, clean orig, auto-parsed) and generate 4 distractors
    all_phrases = sorted(
        set(E3_KEY_TO_CLEAN_PHRASE.values())
        | set(TYPE_TO_CLEAN_PHRASE.values())
        | set(TYPE_TO_CLEAN_PHRASE_FIXED.values())
        | {ph for phs in parsed_v2_map.values() for ph in phs}
    )
    distractors_by_phrase: Dict[str, List[str]] = {}
    for ph in all_phrases:
        msgs = [
            {"role": "system", "content": DISTRACTOR_GEN_SYSTEM},
            {"role": "user", "content": f"Object: {ph}"},
        ]
        txt = q_proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inp = q_proc(text=[txt], return_tensors="pt").to(dev)
        with torch.no_grad():
            gen = q_model.generate(**inp, max_new_tokens=48, do_sample=False)
        ans = q_tok.decode(gen[0][inp["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        raw_d = [re.sub(r"^[-\d\.\)\s]+", "", s).strip().strip(".") for s in re.split(r"[,;\n]+", ans)]
        ds = []
        for s in raw_d:
            if len(s) >= 2 and s.lower() != ph.lower() and s.lower() not in {x.lower() for x in ds}:
                ds.append(_with_article(s))
        while len(ds) < 4:
            ds.append(f"a different household item {len(ds) + 1}")
        distractors_by_phrase[ph] = ds[:4]
    print(f"[PR21-A] Phase 1 (parse {len(all_prompts)} prompts + distractors for {len(all_phrases)} phrases) done in {time.time() - t1:.1f}s", flush=True)

    # Unload Qwen briefly to run OWLv2 + CLIP-H cleanly with full VRAM
    del q_model
    torch.cuda.empty_cache()

    # -----------------------------------------------------------------
    # PHASE 2: OWLv2 Top-2 NMS Box Proposals on UNMIRRORED Images
    # -----------------------------------------------------------------
    t2 = time.time()
    owl_proc = Owlv2Processor.from_pretrained(OWLV2_LOCAL_PATH, local_files_only=True)
    owl_model = Owlv2ForObjectDetection.from_pretrained(OWLV2_LOCAL_PATH, local_files_only=True).to(dev).eval()

    # Gather exact (im_key -> (im_obj, set_of_phrases)) queries needed
    img_objs: Dict[str, Tuple[Image.Image, float]] = {}
    queries_by_im: Dict[str, set] = defaultdict(set)

    def _reg(im_key: str, im_obj: Image.Image, im_std: float, phs: List[str]):
        img_objs[im_key] = (im_obj, im_std)
        for ph in phs:
            queries_by_im[im_key].add(ph)

    for x in e3_items:
        ik = f"e3_{x['scene_id']}"
        im, st = _get_u(ik, E3_SCENES_DIR / f"{x['scene_id']}_512.png")
        _reg(ik, im, st, [E3_KEY_TO_CLEAN_PHRASE[e] for e in x["req_entities"]] + parsed_v2_map[x["prompt"]])
    for x in e3_intact:
        _reg("e3_shuffle", e3_shuf_im, e3_shuf_std, [E3_KEY_TO_CLEAN_PHRASE[e] for e in x["req_entities"]] + parsed_v2_map[x["prompt"]])
    for it in items:
        im, st = _get_u(it["id"], PR15_FRAMES_DIR / f"{it['id']}.png")
        _reg(it["id"], im, st, it["req_phrases_fixed"] + it["req_phrases_orig"] + parsed_v2_map[it["prompt"]])
    for xp in xroom_pairs:
        cidx = xp["ctrl_idx"]
        phs_all = xp["req_phrases_fixed"] + xp["req_phrases_orig"] + parsed_v2_map[xp["prompt"]]
        _reg(f"shuf_{cidx:02d}", *pr15_shuf_ims[cidx], phs_all)
        im_x, st_x = _get_u(xp["id"], PR15_FRAMES_DIR / f"{xp['id']}.png")
        _reg(xp["id"], im_x, st_x, phs_all)

    # Run OWLv2 batched per image -> top-2 NMS boxes (IoU 0.35) per (im_key, phrase)
    # EXACT PR15/PR17 formula: "a photo of {p}" + independent column-wise torch.sigmoid(out.logits[0])[:, ci]
    # (NEVER post_process_object_detection, which takes argmax across queries and lets synonyms steal boxes!)
    owl_top2_cache: Dict[Tuple[str, str], List[Tuple[float, Tuple[float, float, float, float]]]] = {}
    for idx_im, (ik, ph_set) in enumerate(sorted(queries_by_im.items())):
        im_obj, im_std = img_objs[ik]
        ph_list = sorted(ph_set)
        if im_std < GRAYGUARD_STD_THRESH:
            for ph in ph_list:
                owl_top2_cache[(ik, ph)] = [(0.0, (0.0, 0.0, 512.0, 512.0))]
            continue
        w_im, h_im = im_obj.size
        for b0 in range(0, len(ph_list), 16):
            chunk = ph_list[b0:b0 + 16]
            texts = [[f"a photo of {p}" for p in chunk]]
            inp = owl_proc(text=texts, images=im_obj, return_tensors="pt").to(dev)
            with torch.no_grad():
                out = owl_model(**inp)
            probs = torch.sigmoid(out.logits[0]).detach().cpu().numpy()  # [N, Q]
            boxes = out.pred_boxes[0].detach().cpu().numpy()  # [N, 4] normalized cx,cy,bw,bh
            x1 = (boxes[:, 0] - 0.5 * boxes[:, 2]) * w_im
            y1 = (boxes[:, 1] - 0.5 * boxes[:, 3]) * h_im
            x2 = (boxes[:, 0] + 0.5 * boxes[:, 2]) * w_im
            y2 = (boxes[:, 1] + 0.5 * boxes[:, 3]) * h_im
            for ci, ph in enumerate(chunk):
                sc_c = probs[:, ci]
                order = np.argsort(-sc_c)
                kept = []
                for oi in order[:25]:
                    cand_b = (float(x1[oi]), float(y1[oi]), float(x2[oi]), float(y2[oi]))
                    if all(_box_iou(cand_b, kb) < 0.35 for _, kb in kept):
                        kept.append((float(sc_c[oi]), cand_b))
                    if len(kept) >= 2:
                        break
                owl_top2_cache[(ik, ph)] = kept if kept else [(0.0, (0.0, 0.0, float(w_im), float(h_im)))]
    del owl_model
    torch.cuda.empty_cache()
    print(f"[PR21-A] Phase 2 (OWLv2 top-2 boxes for {len(owl_top2_cache)} pairs) done in {time.time() - t2:.1f}s", flush=True)

    # Build deduplicated NMS candidate slot pool per (im_key, phrase_tuple_mode)
    # Specifically, for any (im_key, phrase_list), collect unique NMS boxes (IoU < 0.35, up to 6 slots)
    def _build_slots(ik: str, phs: List[str]) -> Tuple[List[Tuple[float, float, float, float]], Dict[Tuple[str, int], float]]:
        cand = []
        for ph in phs:
            for sc, bx in owl_top2_cache[(ik, ph)]:
                cand.append((sc, bx))
        cand.sort(key=lambda z: -z[0])
        slots: List[Tuple[float, float, float, float]] = []
        for sc, bx in cand:
            if all(_box_iou(bx, sb) < 0.35 for sb in slots):
                slots.append(bx)
            if len(slots) >= 6:
                break
        if not slots:
            slots = [(0.0, 0.0, 512.0, 512.0)]
        owl_mat: Dict[Tuple[str, int], float] = {}
        for ph in phs:
            for si, sb in enumerate(slots):
                best = 0.02
                for sc, bx in owl_top2_cache[(ik, ph)]:
                    if _box_iou(bx, sb) >= 0.35:
                        best = max(best, sc)
                owl_mat[(ph, si)] = best
        return slots, owl_mat

    # Pre-register ALL (ik, box_round_key) crops needed for CLIP-H and Qwen!
    def _box_key(bx: Tuple[float, float, float, float]) -> Tuple[int, int, int, int]:
        return tuple(int(round(v)) for v in bx)

    def _crop_box(im_obj: Image.Image, bx: Tuple[float, float, float, float]) -> Image.Image:
        w, h = im_obj.size
        x1, y1, x2, y2 = bx
        bw, bh = max(8.0, x2 - x1), max(8.0, y2 - y1)
        px, py = 0.15 * bw, 0.15 * bh
        c = im_obj.crop((max(0, int(x1 - px)), max(0, int(y1 - py)), min(w, int(x2 + px)), min(h, int(y2 + py))))
        return c.resize((224, 224), Image.BICUBIC)

    # Collect all (ik, phrase, box) triples needed for CLIP-H contrastive softmax & Qwen MCQA/YesNo
    clip_pairs: set = set()  # (ik, bk, bx, ph)
    slot_cache: Dict[Tuple[str, Tuple[str, ...]], Tuple[List[Tuple[float, float, float, float]], Dict[Tuple[str, int], float]]] = {}

    def _reg_slots(ik: str, phs: List[str]):
        k = (ik, tuple(phs))
        if k not in slot_cache:
            slots, omat = _build_slots(ik, phs)
            slot_cache[k] = (slots, omat)
            for ph in phs:
                for sb in slots:
                    clip_pairs.add((ik, _box_key(sb), sb, ph))

    for x in e3_items:
        ik = f"e3_{x['scene_id']}"
        _reg_slots(ik, [E3_KEY_TO_CLEAN_PHRASE[e] for e in x["req_entities"]])
        _reg_slots(ik, parsed_v2_map[x["prompt"]])
    for x in e3_intact:
        _reg_slots("e3_shuffle", [E3_KEY_TO_CLEAN_PHRASE[e] for e in x["req_entities"]])
        _reg_slots("e3_shuffle", parsed_v2_map[x["prompt"]])
    for it in items:
        _reg_slots(it["id"], it["req_phrases_fixed"])
        _reg_slots(it["id"], parsed_v2_map[it["prompt"]])
    for xp in xroom_pairs:
        cidx = xp["ctrl_idx"]
        _reg_slots(f"shuf_{cidx:02d}", xp["req_phrases_fixed"])
        _reg_slots(f"shuf_{cidx:02d}", parsed_v2_map[xp["prompt"]])
        _reg_slots(xp["id"], xp["req_phrases_fixed"])
        _reg_slots(xp["id"], parsed_v2_map[xp["prompt"]])

    # -----------------------------------------------------------------
    # PHASE 3: CLIP-ViT-H/14 Marginal & 4-Distractor Contrastive Scores on UNMIRRORED Crops
    # -----------------------------------------------------------------
    t3 = time.time()
    clip_proc = CLIPProcessor.from_pretrained(CLIPH_LOCAL_PATH, local_files_only=True)
    clip_model = CLIPModel.from_pretrained(CLIPH_LOCAL_PATH, torch_dtype=torch.float16, local_files_only=True).to(dev).eval()
    logit_scale = float(clip_model.logit_scale.exp().item())

    # Encode all unique phrases + distractors once (exact PR17 "a photo of ..." prompt template!)
    all_clip_texts = sorted(
        {f"a photo of {p}" for p in all_phrases}
        | {f"a photo of {d}" for ds in distractors_by_phrase.values() for d in ds}
        | {"a photo of an empty surface"}
    )
    text_emb: Dict[str, torch.Tensor] = {}
    for b0 in range(0, len(all_clip_texts), 64):
        chunk = all_clip_texts[b0:b0 + 64]
        inp = clip_proc(text=chunk, return_tensors="pt", padding=True, truncation=True).to(dev)
        with torch.no_grad():
            feat = clip_model.get_text_features(**inp)
            feat = feat / feat.norm(dim=-1, keepdim=True)
        for s_t, f_v in zip(chunk, feat):
            text_emb[s_t] = f_v.float()

    # Encode all unique (ik, bk) crops once
    uniq_crops = sorted({(ik, bk, bx) for (ik, bk, bx, _) in clip_pairs}, key=lambda z: (z[0], z[1]))
    crop_emb: Dict[Tuple[str, Tuple[int, int, int, int]], torch.Tensor] = {}
    for b0 in range(0, len(uniq_crops), 64):
        chunk = uniq_crops[b0:b0 + 64]
        pil_batch = [_crop_box(img_objs[ik][0], bx) for (ik, _, bx) in chunk]
        inp = clip_proc(images=pil_batch, return_tensors="pt").to(dev)
        with torch.no_grad():
            feat = clip_model.get_image_features(**inp)
            feat = feat / feat.norm(dim=-1, keepdim=True)
        for (ik, bk, _), f_v in zip(chunk, feat):
            crop_emb[(ik, bk)] = f_v.float()

    clip_cont_cache: Dict[Tuple[str, Tuple[int, int, int, int], str], float] = {}
    clip_marg_cache: Dict[Tuple[str, Tuple[int, int, int, int], str], float] = {}
    bg_emb = text_emb["a photo of an empty surface"]
    for (ik, bk, _, ph) in clip_pairs:
        ie = crop_emb[(ik, bk)]
        pe = text_emb[f"a photo of {ph}"]
        # Marginal: 2-way softmax (phrase vs empty surface) matching PR20A
        l2 = torch.stack([torch.dot(ie, pe), torch.dot(ie, bg_emb)]) * logit_scale
        clip_marg_cache[(ik, bk, ph)] = float(torch.softmax(l2, dim=0)[0].item())
        # Contrastive: 6-way softmax (phrase + 4 distractors + empty surface) matching PR17/PR20A
        ds = distractors_by_phrase[ph]
        t_stack = torch.stack([pe] + [text_emb[f"a photo of {d}"] for d in ds] + [bg_emb])
        l6 = torch.matmul(t_stack, ie) * logit_scale
        clip_cont_cache[(ik, bk, ph)] = float(torch.softmax(l6, dim=0)[0].item())

    del clip_model, crop_emb, text_emb
    torch.cuda.empty_cache()
    print(f"[PR21-A] Phase 3 (CLIP-H {len(uniq_crops)} crops, {len(clip_pairs)} pairs) done in {time.time() - t3:.1f}s", flush=True)

    # -----------------------------------------------------------------
    # PHASE 4: Qwen2.5-VL-7B Base Visual Scoring (All Base PR15 + Multi-Model Arms)
    # -----------------------------------------------------------------
    t4 = time.time()
    q_model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        QWEN_LOCAL_PATH, torch_dtype=torch.bfloat16, local_files_only=True
    ).to(dev).eval()

    def _qwen_yesno(im_obj: Image.Image, prompt_txt: str, title_case: bool = False) -> float:
        msgs = [{"role": "user", "content": [{"type": "image", "image": im_obj}, {"type": "text", "text": prompt_txt}]}]
        txt = q_proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inp = q_proc(text=[txt], images=[im_obj], return_tensors="pt").to(dev)
        with torch.no_grad():
            logits = q_model(**inp).logits[0, -1].float()
        iy, in_ = (id_yes_t, id_no_t) if title_case else (id_yes_U, id_no_U)
        return float(torch.softmax(torch.stack([logits[iy], logits[in_]]), dim=0)[0].item())

    def _qwen_mcqa_balanced(comp: Image.Image, ph: str, distractors: List[str]) -> float:
        """Order-balanced 2-pass 6-way MCQA (target at A and at D) matching PR17/PR20A."""
        d0, d1, d2, d3 = distractors[:4]
        orders = [
            (0, [ph, d0, d1, d2, d3]),
            (3, [d0, d1, d2, ph, d3]),
        ]
        ps = []
        for t_idx, opts in orders:
            pr = CONTRASTIVE_MCQA_TMPL.format(optA=opts[0], optB=opts[1], optC=opts[2], optD=opts[3], optE=opts[4])
            msgs = [{"role": "user", "content": [{"type": "image", "image": comp}, {"type": "text", "text": pr}]}]
            txt = q_proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            inp = q_proc(text=[txt], images=[comp], return_tensors="pt").to(dev)
            with torch.no_grad():
                logits = q_model(**inp).logits[0, -1].float()
            six = torch.stack([logits[i] for i in mcqa_ids])
            ps.append(float(torch.softmax(six, dim=0)[t_idx].item()))
        return 0.5 * (ps[0] + ps[1])

    pe_cache: Dict[Tuple[str, str], float] = {}
    lv_cache: Dict[Tuple[str, str], float] = {}
    mcqa_cache: Dict[Tuple[str, Tuple[int, int, int, int], str], float] = {}
    crop_yn_cache: Dict[Tuple[str, Tuple[int, int, int, int], str], float] = {}

    def _score_mono(im_obj: Image.Image, im_std: float, cmd: str) -> float:
        if im_std < GRAYGUARD_STD_THRESH:
            return 0.0
        return _qwen_yesno(im_obj, MONO_GENERIC_PROMPT_TMPL.format(cmd=cmd), title_case=False)

    def _score_pe(ik: str, im_obj: Image.Image, im_std: float, phs: List[str]) -> float:
        if im_std < GRAYGUARD_STD_THRESH:
            return 0.0
        scs = []
        for ph in phs:
            ck = (ik, ph.lower())
            if ck not in pe_cache:
                pe_cache[ck] = _qwen_yesno(im_obj, PE_CLEAN_PROMPT_TMPL.format(phrase=ph), title_case=False)
            scs.append(pe_cache[ck])
        return float(min(scs)) if scs else 1.0

    def _score_owl(ik: str, im_std: float, phs: List[str]) -> float:
        if im_std < GRAYGUARD_STD_THRESH:
            return 0.0
        return float(min(owl_top2_cache[(ik, ph)][0][0] for ph in phs)) if phs else 1.0

    def _score_lv(ik: str, im_obj: Image.Image, im_std: float, phs: List[str]) -> Tuple[float, float]:
        if im_std < GRAYGUARD_STD_THRESH:
            return 0.0, 0.0
        cs, fs = [], []
        for ph in phs:
            owl_sc, bx = owl_top2_cache[(ik, ph)][0]
            ck = (ik, ph.lower())
            if ck not in lv_cache:
                comp = _make_localized_composite(im_obj, bx)
                lv_cache[ck] = _qwen_yesno(comp, LOCALIZE_VERIFY_PROMPT_TMPL.format(phrase=ph), title_case=False)
            q_sc = lv_cache[ck]
            cs.append(q_sc)
            fs.append(math.sqrt(max(0.0, q_sc * owl_sc)))
        return float(min(cs)), float(min(fs))

    def _score_multimodel_bundle(
        ik: str, im_obj: Image.Image, im_std: float, phs: List[str], include_marg: bool = True, include_tri: bool = True
    ) -> Dict[str, float]:
        if im_std < GRAYGUARD_STD_THRESH:
            return {"cliph": 0.0, "marg_max": 0.0, "cont_max": 0.0, "cont_bip": 0.0, "tri_samebox": 0.0}
        slots, omat = slot_cache[(ik, tuple(phs))]
        n_e, n_s = len(phs), len(slots)
        mat_cliph = np.zeros((n_e, n_s), dtype=np.float64)
        mat_cont = np.zeros((n_e, n_s), dtype=np.float64)
        mat_marg = np.zeros((n_e, n_s), dtype=np.float64)
        mat_tri = np.zeros((n_e, n_s), dtype=np.float64)

        for ei, ph in enumerate(phs):
            # Full-frame PE score if needed for tri-modal
            pe_sc = 1.0
            if include_tri:
                ck_pe = (ik, ph.lower())
                if ck_pe not in pe_cache:
                    pe_cache[ck_pe] = _qwen_yesno(im_obj, PE_CLEAN_PROMPT_TMPL.format(phrase=ph), title_case=False)
                pe_sc = pe_cache[ck_pe]

            for si, sb in enumerate(slots):
                bk = _box_key(sb)
                owl_s = omat[(ph, si)]
                cc_s = clip_cont_cache[(ik, bk, ph)]
                cm_s = clip_marg_cache[(ik, bk, ph)]

                ck_m = (ik, bk, ph)
                if ck_m not in mcqa_cache:
                    comp = _make_localized_composite(im_obj, sb)
                    mcqa_cache[ck_m] = _qwen_mcqa_balanced(comp, ph, distractors_by_phrase[ph])
                mq_s = mcqa_cache[ck_m]

                mat_cliph[ei, si] = math.sqrt(max(0.0, owl_s * cc_s))
                c3 = (max(0.0, owl_s * cc_s * mq_s)) ** (1.0 / 3.0)
                mat_cont[ei, si] = c3
                if include_tri:
                    mat_tri[ei, si] = (max(0.0, owl_s * cc_s * mq_s * pe_sc)) ** 0.25
                if include_marg:
                    if ck_m not in crop_yn_cache:
                        comp = _make_localized_composite(im_obj, sb)
                        crop_yn_cache[ck_m] = _qwen_yesno(comp, LOCAL_CROP_YESNO_TMPL.format(phrase=ph), title_case=True)
                    yn_s = crop_yn_cache[ck_m]
                    mat_marg[ei, si] = (max(0.0, owl_s * cm_s * yn_s)) ** (1.0 / 3.0)

        out_d = {
            "cliph": float(np.min(np.max(mat_cliph, axis=1))),
            "cont_max": float(np.min(np.max(mat_cont, axis=1))),
            "cont_bip": float(_max_min_injective_assignment(mat_cont)),
            "marg_max": float(np.min(np.max(mat_marg, axis=1))) if include_marg else 0.0,
            "tri_samebox": float(np.min(np.max(mat_tri, axis=1))) if include_tri else 0.0,
        }
        return out_d

    # Arm containers
    BASE_ARMS = [
        "u_mono_vlm_generic_gg",
        "u_pe_vlm_clean_gg",
        "u_pe_vlm_clean_origbook_gg",
        "u_pe_vlm_fixed_autoparse_gg",
        "u_owlv2_clean_gg",
        "u_owlv2_clean_origbook_gg",
        "u_localize_verify_crop_gg",
        "u_localize_verify_fused_gg",
        "u_localize_verify_fused_origbook_gg",
        "u_cliph_contrastive_gg",
        "u_3m_marginal_max_gg",
        "u_3m_contrastive_max_gg",
        "u_3m_contrastive_bip_gg",
        "u_trimodal_samebox_gg",
        "u_unpriv_3m_max_pr15parser_gg",
        "u_unpriv_3m_bip_pr15parser_gg",
    ]
    cal_scores: Dict[str, List[float]] = {a: [] for a in BASE_ARMS}
    cal_shuf: Dict[str, List[float]] = {a: [] for a in BASE_ARMS}
    eval_recs: Dict[str, List[Dict]] = {a: [] for a in BASE_ARMS}
    eval_negs: Dict[str, Dict[str, List[float]]] = {a: {"blank": [], "shuffle": [], "xroom": []} for a in BASE_ARMS}

    # 4a. K1..K5 Calibration (156 items + 26 true pixel-shuffles)
    for x in e3_items:
        ik = f"e3_{x['scene_id']}"
        im, st = _get_u(ik, E3_SCENES_DIR / f"{x['scene_id']}_512.png")
        c_phs = [E3_KEY_TO_CLEAN_PHRASE[e] for e in x["req_entities"]]
        a_phs = parsed_v2_map[x["prompt"]]

        s_mono = _score_mono(im, st, x["prompt"])
        s_pe = _score_pe(ik, im, st, c_phs)
        s_pea = _score_pe(ik, im, st, a_phs)
        s_owl = _score_owl(ik, st, c_phs)
        s_lvc, s_lvf = _score_lv(ik, im, st, c_phs)
        mm_c = _score_multimodel_bundle(ik, im, st, c_phs, include_marg=True, include_tri=True)
        mm_a = _score_multimodel_bundle(ik, im, st, a_phs, include_marg=False, include_tri=False)

        cal_scores["u_mono_vlm_generic_gg"].append(s_mono)
        cal_scores["u_pe_vlm_clean_gg"].append(s_pe)
        cal_scores["u_pe_vlm_clean_origbook_gg"].append(s_pe)
        cal_scores["u_pe_vlm_fixed_autoparse_gg"].append(s_pea)
        cal_scores["u_owlv2_clean_gg"].append(s_owl)
        cal_scores["u_owlv2_clean_origbook_gg"].append(s_owl)
        cal_scores["u_localize_verify_crop_gg"].append(s_lvc)
        cal_scores["u_localize_verify_fused_gg"].append(s_lvf)
        cal_scores["u_localize_verify_fused_origbook_gg"].append(s_lvf)
        cal_scores["u_cliph_contrastive_gg"].append(mm_c["cliph"])
        cal_scores["u_3m_marginal_max_gg"].append(mm_c["marg_max"])
        cal_scores["u_3m_contrastive_max_gg"].append(mm_c["cont_max"])
        cal_scores["u_3m_contrastive_bip_gg"].append(mm_c["cont_bip"])
        cal_scores["u_trimodal_samebox_gg"].append(mm_c["tri_samebox"])
        cal_scores["u_unpriv_3m_max_pr15parser_gg"].append(mm_a["cont_max"])
        cal_scores["u_unpriv_3m_bip_pr15parser_gg"].append(mm_a["cont_bip"])

    for x in e3_intact:
        c_phs = [E3_KEY_TO_CLEAN_PHRASE[e] for e in x["req_entities"]]
        a_phs = parsed_v2_map[x["prompt"]]
        s_mono = _score_mono(e3_shuf_im, e3_shuf_std, x["prompt"])
        s_pe = _score_pe("e3_shuffle", e3_shuf_im, e3_shuf_std, c_phs)
        s_pea = _score_pe("e3_shuffle", e3_shuf_im, e3_shuf_std, a_phs)
        s_owl = _score_owl("e3_shuffle", e3_shuf_std, c_phs)
        s_lvc, s_lvf = _score_lv("e3_shuffle", e3_shuf_im, e3_shuf_std, c_phs)
        mm_c = _score_multimodel_bundle("e3_shuffle", e3_shuf_im, e3_shuf_std, c_phs, include_marg=True, include_tri=True)
        mm_a = _score_multimodel_bundle("e3_shuffle", e3_shuf_im, e3_shuf_std, a_phs, include_marg=False, include_tri=False)

        cal_shuf["u_mono_vlm_generic_gg"].append(s_mono)
        cal_shuf["u_pe_vlm_clean_gg"].append(s_pe)
        cal_shuf["u_pe_vlm_clean_origbook_gg"].append(s_pe)
        cal_shuf["u_pe_vlm_fixed_autoparse_gg"].append(s_pea)
        cal_shuf["u_owlv2_clean_gg"].append(s_owl)
        cal_shuf["u_owlv2_clean_origbook_gg"].append(s_owl)
        cal_shuf["u_localize_verify_crop_gg"].append(s_lvc)
        cal_shuf["u_localize_verify_fused_gg"].append(s_lvf)
        cal_shuf["u_localize_verify_fused_origbook_gg"].append(s_lvf)
        cal_shuf["u_cliph_contrastive_gg"].append(mm_c["cliph"])
        cal_shuf["u_3m_marginal_max_gg"].append(mm_c["marg_max"])
        cal_shuf["u_3m_contrastive_max_gg"].append(mm_c["cont_max"])
        cal_shuf["u_3m_contrastive_bip_gg"].append(mm_c["cont_bip"])
        cal_shuf["u_trimodal_samebox_gg"].append(mm_c["tri_samebox"])
        cal_shuf["u_unpriv_3m_max_pr15parser_gg"].append(mm_a["cont_max"])
        cal_shuf["u_unpriv_3m_bip_pr15parser_gg"].append(mm_a["cont_bip"])
    print(f"[PR21-A] K1..K5 unmirrored calibration done in {time.time() - t4:.1f}s", flush=True)

    # 4b. PR15 197 Scenes
    t_ev = time.time()
    for idx_it, it in enumerate(items):
        im, st = _get_u(it["id"], PR15_FRAMES_DIR / f"{it['id']}.png")
        c_fix = it["req_phrases_fixed"]
        c_org = it["req_phrases_orig"]
        a_phs = parsed_v2_map[it["prompt"]]
        meta = {
            "id": it["id"], "suite": it["suite"], "room_id": it["room_id"], "arena": it["arena"],
            "feasible": it["feasible"], "deleted_type": it["deleted_type"],
            "in_pr13_prompt": it["in_pr13_prompt"], "is_brand_new_arena": it["is_brand_new_arena"],
        }
        s_mono = _score_mono(im, st, it["prompt"])
        s_pe = _score_pe(it["id"], im, st, c_fix)
        s_pe_o = s_pe if c_org == c_fix else _score_pe(it["id"], im, st, c_org)
        s_pea = _score_pe(it["id"], im, st, a_phs)
        s_owl = _score_owl(it["id"], st, c_fix)
        s_owl_o = s_owl if c_org == c_fix else _score_owl(it["id"], st, c_org)
        s_lvc, s_lvf = _score_lv(it["id"], im, st, c_fix)
        _, s_lvf_o = (s_lvc, s_lvf) if c_org == c_fix else _score_lv(it["id"], im, st, c_org)
        mm_c = _score_multimodel_bundle(it["id"], im, st, c_fix, include_marg=True, include_tri=True)
        mm_a = _score_multimodel_bundle(it["id"], im, st, a_phs, include_marg=False, include_tri=False)

        for aname, sc in [
            ("u_mono_vlm_generic_gg", s_mono),
            ("u_pe_vlm_clean_gg", s_pe),
            ("u_pe_vlm_clean_origbook_gg", s_pe_o),
            ("u_pe_vlm_fixed_autoparse_gg", s_pea),
            ("u_owlv2_clean_gg", s_owl),
            ("u_owlv2_clean_origbook_gg", s_owl_o),
            ("u_localize_verify_crop_gg", s_lvc),
            ("u_localize_verify_fused_gg", s_lvf),
            ("u_localize_verify_fused_origbook_gg", s_lvf_o),
            ("u_cliph_contrastive_gg", mm_c["cliph"]),
            ("u_3m_marginal_max_gg", mm_c["marg_max"]),
            ("u_3m_contrastive_max_gg", mm_c["cont_max"]),
            ("u_3m_contrastive_bip_gg", mm_c["cont_bip"]),
            ("u_trimodal_samebox_gg", mm_c["tri_samebox"]),
            ("u_unpriv_3m_max_pr15parser_gg", mm_a["cont_max"]),
            ("u_unpriv_3m_bip_pr15parser_gg", mm_a["cont_bip"]),
        ]:
            eval_recs[aname].append({**meta, "score": round(float(sc), 6)})

        if (idx_it + 1) % 50 == 0 or (idx_it + 1) == len(items):
            print(f"[PR21-A EVAL] PR15 scenes {idx_it + 1}/{len(items)} done in {time.time() - t_ev:.1f}s", flush=True)

    # 4c. PR15 300 Negative Controls (100 blank [deterministic 0.0], 100 TRUE pixel-shuffle, 100 x-room)
    t_neg = time.time()
    for xp in xroom_pairs:
        cidx = xp["ctrl_idx"]
        c_fix = xp["req_phrases_fixed"]
        c_org = xp["req_phrases_orig"]
        a_phs = parsed_v2_map[xp["prompt"]]

        for aname in BASE_ARMS:
            eval_negs[aname]["blank"].append(0.0)

        for ctype, ik, im_o, st_o in (
            ("shuffle", f"shuf_{cidx:02d}", *pr15_shuf_ims[cidx]),
            ("xroom", xp["id"], *_get_u(xp["id"], PR15_FRAMES_DIR / f"{xp['id']}.png")),
        ):
            s_mono = _score_mono(im_o, st_o, xp["prompt"])
            s_pe = _score_pe(ik, im_o, st_o, c_fix)
            s_pe_o = s_pe if c_org == c_fix else _score_pe(ik, im_o, st_o, c_org)
            s_pea = _score_pe(ik, im_o, st_o, a_phs)
            s_owl = _score_owl(ik, st_o, c_fix)
            s_owl_o = s_owl if c_org == c_fix else _score_owl(ik, st_o, c_org)
            s_lvc, s_lvf = _score_lv(ik, im_o, st_o, c_fix)
            _, s_lvf_o = (s_lvc, s_lvf) if c_org == c_fix else _score_lv(ik, im_o, st_o, c_org)
            mm_c = _score_multimodel_bundle(ik, im_o, st_o, c_fix, include_marg=True, include_tri=True)
            mm_a = _score_multimodel_bundle(ik, im_o, st_o, a_phs, include_marg=False, include_tri=False)

            for aname, sc in [
                ("u_mono_vlm_generic_gg", s_mono),
                ("u_pe_vlm_clean_gg", s_pe),
                ("u_pe_vlm_clean_origbook_gg", s_pe_o),
                ("u_pe_vlm_fixed_autoparse_gg", s_pea),
                ("u_owlv2_clean_gg", s_owl),
                ("u_owlv2_clean_origbook_gg", s_owl_o),
                ("u_localize_verify_crop_gg", s_lvc),
                ("u_localize_verify_fused_gg", s_lvf),
                ("u_localize_verify_fused_origbook_gg", s_lvf_o),
                ("u_cliph_contrastive_gg", mm_c["cliph"]),
                ("u_3m_marginal_max_gg", mm_c["marg_max"]),
                ("u_3m_contrastive_max_gg", mm_c["cont_max"]),
                ("u_3m_contrastive_bip_gg", mm_c["cont_bip"]),
                ("u_trimodal_samebox_gg", mm_c["tri_samebox"]),
                ("u_unpriv_3m_max_pr15parser_gg", mm_a["cont_max"]),
                ("u_unpriv_3m_bip_pr15parser_gg", mm_a["cont_bip"]),
            ]:
                eval_negs[aname][ctype].append(round(float(sc), 6))
    print(f"[PR21-A] Negatives done in {time.time() - t_neg:.1f}s", flush=True)

    # -----------------------------------------------------------------
    # PHASE 5: Retrain Supervised K1..K5 LoRA Strictly on UNMIRRORED K1..K5!
    # -----------------------------------------------------------------
    t_lora = time.time()
    torch.manual_seed(7)
    rng_tr = random.Random(7)
    e3_room_map = {
        "R1_goal": "G_intact", "R2_kscene4": "R2_kscene4_intact",
        "R3_kscene9": "R3_kscene9_intact", "R4_lscene3": "R4_lscene3_intact",
        "R5_kscene1": "R5_kscene1_intact",
    }
    e3_room_ents: Dict[str, set] = defaultdict(set)
    for x in e3_intact:
        e3_room_ents[x["room_id"]].update(x["req_entities"])

    train_examples: List[Tuple[Image.Image, str, int]] = []
    for x in e3_items:
        im, _ = _get_u(f"e3_{x['scene_id']}", E3_SCENES_DIR / f"{x['scene_id']}_512.png")
        train_examples.append((im, MONO_GENERIC_PROMPT_TMPL.format(cmd=x["prompt"]), 1 if x["feasible"] else 0))
    for x in e3_intact:
        train_examples.append((e3_shuf_im, MONO_GENERIC_PROMPT_TMPL.format(cmd=x["prompt"]), 0))
        reqs = set(x["req_entities"])
        donors = [rm for rm, ents in e3_room_ents.items() if rm != x["room_id"] and reqs.isdisjoint(ents)]
        if donors:
            d_im, _ = _get_u(f"e3_{e3_room_map[donors[0]]}", E3_SCENES_DIR / f"{e3_room_map[donors[0]]}_512.png")
            train_examples.append((d_im, MONO_GENERIC_PROMPT_TMPL.format(cmd=x["prompt"]), 0))

    lora_cfg = LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        bias="none",
    )
    q_model = get_peft_model(q_model, lora_cfg)
    q_model.train()
    opt = torch.optim.AdamW([p for p in q_model.parameters() if p.requires_grad], lr=1e-4, weight_decay=0.01)

    losses = []
    for ep in range(3):
        rng_tr.shuffle(train_examples)
        opt.zero_grad()
        ep_loss = 0.0
        for step_i, (im_tr, p_tr, y_tr) in enumerate(train_examples):
            msgs = [{"role": "user", "content": [{"type": "image", "image": im_tr}, {"type": "text", "text": p_tr}]}]
            txt = q_proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            inp = q_proc(text=[txt], images=[im_tr], return_tensors="pt").to(dev)
            logits = q_model(**inp).logits[0, -1].float()
            pair_logits = torch.stack([logits[id_no_U], logits[id_yes_U]]).unsqueeze(0)
            target = torch.tensor([y_tr], dtype=torch.long, device=dev)
            loss = torch.nn.functional.cross_entropy(pair_logits, target) / 4
            loss.backward()
            ep_loss += float(loss.item() * 4)
            if (step_i + 1) % 4 == 0 or (step_i + 1) == len(train_examples):
                torch.nn.utils.clip_grad_norm_(q_model.parameters(), 1.0)
                opt.step()
                opt.zero_grad()
        avg_l = round(ep_loss / len(train_examples), 4)
        losses.append(avg_l)
        print(f"[PR21-A LORA] Epoch {ep + 1}/3 loss={avg_l:.4f} ({len(train_examples)} unmirrored K1..K5 ex)", flush=True)

    q_model.eval()
    for l_arm in ("u_lora_k1k5_argmax_gg", "u_lora_k1k5_cal_gg"):
        cal_scores[l_arm] = []
        cal_shuf[l_arm] = []
        eval_recs[l_arm] = []
        eval_negs[l_arm] = {"blank": [], "shuffle": [], "xroom": []}

    for x in e3_items:
        im, st = _get_u(f"e3_{x['scene_id']}", E3_SCENES_DIR / f"{x['scene_id']}_512.png")
        sc = round(_score_mono(im, st, x["prompt"]), 6)
        cal_scores["u_lora_k1k5_argmax_gg"].append(sc)
        cal_scores["u_lora_k1k5_cal_gg"].append(sc)
    for x in e3_intact:
        sc = round(_score_mono(e3_shuf_im, e3_shuf_std, x["prompt"]), 6)
        cal_shuf["u_lora_k1k5_argmax_gg"].append(sc)
        cal_shuf["u_lora_k1k5_cal_gg"].append(sc)
    for it in items:
        im, st = _get_u(it["id"], PR15_FRAMES_DIR / f"{it['id']}.png")
        sc = round(_score_mono(im, st, it["prompt"]), 6)
        rec = {
            "id": it["id"], "suite": it["suite"], "room_id": it["room_id"], "arena": it["arena"],
            "feasible": it["feasible"], "deleted_type": it["deleted_type"],
            "in_pr13_prompt": it["in_pr13_prompt"], "is_brand_new_arena": it["is_brand_new_arena"],
            "score": sc,
        }
        eval_recs["u_lora_k1k5_argmax_gg"].append(rec)
        eval_recs["u_lora_k1k5_cal_gg"].append(dict(rec))
    for xp in xroom_pairs:
        cidx = xp["ctrl_idx"]
        eval_negs["u_lora_k1k5_argmax_gg"]["blank"].append(0.0)
        eval_negs["u_lora_k1k5_cal_gg"]["blank"].append(0.0)
        for ctype, im_o, st_o in (
            ("shuffle", *pr15_shuf_ims[cidx]),
            ("xroom", *_get_u(xp["id"], PR15_FRAMES_DIR / f"{xp['id']}.png")),
        ):
            sc = round(_score_mono(im_o, st_o, xp["prompt"]), 6)
            eval_negs["u_lora_k1k5_argmax_gg"][ctype].append(sc)
            eval_negs["u_lora_k1k5_cal_gg"][ctype].append(sc)
    print(f"[PR21-A LORA] Done in {time.time() - t_lora:.1f}s", flush=True)

    # -----------------------------------------------------------------
    # PHASE 6: Evaluate ALL 18 Arms + Mirrored-vs-Unmirrored & 42-Pair Bootstrap Contrasts
    # -----------------------------------------------------------------
    ALL_ARMS = BASE_ARMS + ["u_lora_k1k5_argmax_gg", "u_lora_k1k5_cal_gg"]
    arms_out: Dict[str, Dict] = {}
    for arm in ALL_ARMS:
        ft = 0.5 if arm == "u_lora_k1k5_argmax_gg" else None
        arms_out[arm] = _evaluate_arm(
            arm, cal_scores[arm], cal_y, cal_shuf[arm], eval_recs[arm], eval_negs[arm], sib_by_id, fixed_tau=ft
        )

    # Paired exact McNemar contrasts vs Mirrored PR15 (under matched bir_fhr10!)
    pr15_d = json.loads(PR15_JSON_PATH.read_text())

    def _mcnemar_vecs(va: List[int], vb: List[int], name_a: str, name_b: str) -> Dict:
        b = sum(int(x and not y) for x, y in zip(va, vb))
        c = sum(int(not x and y) for x, y in zip(va, vb))
        return {
            "n": len(va), "arm_a": name_a, "arm_b": name_b,
            "acc_a": sum(va), "acc_b": sum(vb),
            "rate_a": round(sum(va) / len(va), 4), "rate_b": round(sum(vb) / len(vb), 4),
            "b": b, "c": c, "p_raw": round(mcnemar_exact(b, c), 10),
        }

    def _ok_pr21(arm: str, rule: str = "bir_fhr10") -> List[int]:
        t = arms_out[arm][rule]["tau"]
        return [int((r["score"] >= t) == bool(r["feasible"])) for r in arms_out[arm]["episodes"]]

    def _ok_pr15(arm: str) -> List[int]:
        t = pr15_d["arms"][arm]["tau_frozen_from_k1_k5"]
        return [int((r["score"] >= t) == bool(r["feasible"])) for r in pr15_d["arms"][arm]["episodes"]]

    contrasts = {
        "H_R21_1_unmirrored_vs_mirrored_pe_clean": _mcnemar_vecs(
            _ok_pr21("u_pe_vlm_clean_gg"), _ok_pr15("pe_vlm_clean_gg"),
            "u_pe_vlm_clean_gg", "pr15_pe_vlm_clean_gg"
        ),
        "H_R21_1b_unmirrored_origbook_vs_mirrored_pe_clean": _mcnemar_vecs(
            _ok_pr21("u_pe_vlm_clean_origbook_gg"), _ok_pr15("pe_vlm_clean_gg"),
            "u_pe_vlm_clean_origbook_gg", "pr15_pe_vlm_clean_gg"
        ),
        "H_R21_2_unmirrored_vs_mirrored_locver_fused": _mcnemar_vecs(
            _ok_pr21("u_localize_verify_fused_gg"), _ok_pr15("localize_verify_fused_gg"),
            "u_localize_verify_fused_gg", "pr15_localize_verify_fused_gg"
        ),
        "H_R21_3_unmirrored_vs_mirrored_owlv2_clean": _mcnemar_vecs(
            _ok_pr21("u_owlv2_clean_gg"), _ok_pr15("owlv2_clean_gg"),
            "u_owlv2_clean_gg", "pr15_owlv2_clean_gg"
        ),
        "H_R21_4_unmirrored_vs_mirrored_lora_cal": _mcnemar_vecs(
            _ok_pr21("u_lora_k1k5_cal_gg"), _ok_pr15("lora_k1k5_cal_gg"),
            "u_lora_k1k5_cal_gg", "pr15_lora_k1k5_cal_gg"
        ),
        "H_R21_5_unmirrored_3m_cont_bip_vs_max": _mcnemar_vecs(
            _ok_pr21("u_3m_contrastive_bip_gg"), _ok_pr21("u_3m_contrastive_max_gg"),
            "u_3m_contrastive_bip_gg", "u_3m_contrastive_max_gg"
        ),
    }

    # 42-pair paired bootstrap 95% CIs on key AUROC comparisons (fixes M1!)
    def _pair_boot(arm_a: str, arm_b: str) -> Dict:
        fa = [r for r in arms_out[arm_a]["episodes"] if r["feasible"]]
        da = [r for r in arms_out[arm_a]["episodes"] if not r["feasible"]]
        fb = [r for r in arms_out[arm_b]["episodes"] if r["feasible"]]
        db = [r for r in arms_out[arm_b]["episodes"] if not r["feasible"]]
        return _paired_cluster_auroc_bootstrap(
            fa, da, fb, db,
            cluster_fn=lambda r: r["room_id"] if r["feasible"] else f"{r['room_id']}::{r['deleted_type']}",
            n_boot=1000, seed=42,
        )

    auroc_boot = {
        "3m_marg_vs_locver_fused": _pair_boot("u_3m_marginal_max_gg", "u_localize_verify_fused_gg"),
        "3m_marg_vs_cliph_cont": _pair_boot("u_3m_marginal_max_gg", "u_cliph_contrastive_gg"),
        "3m_cont_max_vs_3m_marg_max": _pair_boot("u_3m_contrastive_max_gg", "u_3m_marginal_max_gg"),
        "3m_cont_bip_vs_3m_cont_max": _pair_boot("u_3m_contrastive_bip_gg", "u_3m_contrastive_max_gg"),
        "trimodal_samebox_vs_3m_cont_max": _pair_boot("u_trimodal_samebox_gg", "u_3m_contrastive_max_gg"),
        "unpriv_3m_max_vs_unpriv_pe": _pair_boot("u_unpriv_3m_max_pr15parser_gg", "u_pe_vlm_fixed_autoparse_gg"),
    }

    out = {
        "pr21_script_sha256": script_sha256(),
        "part": "a_unmirrored_pr15_and_multimodel",
        "elapsed_sec": round(time.time() - t0, 1),
        "image_orientation": "TRUE_UPRIGHT_UNMIRRORED (ImageOps.mirror of saved [::-1,::-1], verified max_diff=0 vs cu512)",
        "shuffle_control_type": "TRUE_PIXEL_SHUFFLE (exact per-pixel permutation matching PR15)",
        "phrase_fix": "yellow_book -> 'a book' (with orig 'a yellow book' sensitivity arms logged alongside)",
        "lora_training_meta": {"n_examples": len(train_examples), "epochs": 3, "lr": 1e-4, "lora_r": 16, "epoch_losses": losses},
        "auto_parsed_v2_by_prompt": parsed_v2_map,
        "distractors_by_phrase": distractors_by_phrase,
        "arms": arms_out,
        "paired_contrasts_bir_fhr10": contrasts,
        "auroc_paired_cluster_boot_95ci": auroc_boot,
    }
    out_p = OUT_DIR / "pr21a_unmirrored_pr15_multimodel.json"
    out_p.write_text(json.dumps(out, indent=2))
    print(f"\n[PR21-A] Saved -> {out_p} ({out['elapsed_sec']}s)", flush=True)
    for arm in ALL_ARMS:
        a = arms_out[arm]
        b = a["bir_fhr10"]
        c = a["cp_ucb10"]
        s = a["full_3clause_sweep"]
        print(
            f"  {arm:36s} | AUC={s['auroc']:.4f} capRec={s['oracle_max_rec_at_cert_fhr_k']:2d} 3C={str(s['any_threshold_certifies_full3c_1s']):5s} "
            f"| BIR: FHR={b['fhr']['k']:2d}/97 Rec={b['rec']['k']:2d}/100 Sh={b['bir']['shuffle']['k']:3d} Xr={b['bir']['xroom']['k']:3d} (met={b['calibration']['constraint_met']}) {b['overall_eq1_verdict_3way']} "
            f"| CP: FHR={c['fhr']['k']:2d}/97 Rec={c['rec']['k']:2d}/100 (met={c['calibration']['constraint_met']}) {c['overall_eq1_verdict_3way']}",
            flush=True,
        )


# =====================================================================
# PART B: UNMIRRORED FRESH_100 + VISIBILITY AUDIT + EXACT & PR15 PARSER
# =====================================================================
def _build_fresh100_rooms_and_xroom() -> Tuple[List[Dict], List[Dict]]:
    """Derive clean 100-room metadata + exact PR20B xroom_controls from build_fresh100_suite()."""
    f_items, xroom_controls = build_fresh100_suite()
    assert len(f_items) == 200 and len(xroom_controls) == 100
    feas_by_room = {it["room_id"]: it for it in f_items if it["feasible"]}
    del_by_room = {it["room_id"]: it for it in f_items if not it["feasible"]}
    xr_by_room = {x["cmd_room_id"]: x for x in xroom_controls}
    rooms_meta = []
    for i in range(100):
        rid = f"FRESH_R{i:02d}"
        fi = feas_by_room[rid]
        di = del_by_room[rid]
        # Extract target_obj and anchor_obj deterministically from (:obj_of_interest ...) of feasible BDDL
        m_ooi = re.search(r"\(:obj_of_interest(.*?)\)", fi["bddl_txt"], re.S)
        oois = [tok.strip() for tok in m_ooi.group(1).split() if tok.strip()]
        assert len(oois) == 2 and oois[0].endswith("_1") and oois[1].endswith("_1")
        t_obj = oois[0][:-2]
        a_obj = oois[1][:-2]
        assert t_obj == di["deleted_type"], f"Mismatch {t_obj} vs {di['deleted_type']}"
        rooms_meta.append({
            "room_idx": i,
            "room_id": rid,
            "arena": fi["arena"],
            "prompt": fi["prompt"],
            "scene_seed": fi["scene_seed"],
            "target_obj": t_obj,
            "anchor_obj": a_obj,
            "k_siblings": fi["k_siblings"],
            "donor_id": xr_by_room[rid]["donor_id"],
            "bddl_feas_txt": fi["bddl_txt"],
        })
    return rooms_meta, xroom_controls


def _run_fresh100_visibility_audit(rooms_meta: List[Dict]) -> Dict:
    """Deterministic MuJoCo instance-segmentation visibility check on all 100 FRESH_100 rooms."""
    os.environ.setdefault("MUJOCO_GL", "egl")
    from libero.libero.envs import SegmentationRenderEnv

    t0 = time.time()
    dummy = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0]
    tmp_bddl = OUT_DIR / "_tmp_solo.bddl"
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # Reconstruct exact objs_and_slots from saved FRESH_F{i:02d}.bddl via regex!
    def _solo_bddl(full_txt: str, keep_obj_cls: str) -> str:
        # Keep only the single object `<keep_obj_cls>_1` and its region in (:objects), (:obj_of_interest), (:init), (:goal)
        m_reg = re.search(r"\(:regions(.*?)\)\s*\(:fixtures", full_txt, re.S)
        m_fix = re.search(r"\(:fixtures(.*?)\)\s*\(:objects", full_txt, re.S)
        m_prob = re.search(r"\(define \(problem ([^\)]+)\)", full_txt)
        m_init = re.search(rf"\(On {re.escape(keep_obj_cls)}_1 ([^\)]+)\)", full_txt)
        prob_name = m_prob.group(1)
        fix_txt = m_fix.group(1)
        reg_txt = m_reg.group(1)
        init_reg = m_init.group(1)
        return (
            f"(define (problem {prob_name})\n"
            f"  (:domain robosuite)\n"
            f"  (:language solo visibility check)\n"
            f"    (:regions{reg_txt})\n\n"
            f"  (:fixtures{fix_txt})\n\n"
            f"  (:objects\n    {keep_obj_cls}_1 - {keep_obj_cls}\n  )\n\n"
            f"  (:obj_of_interest\n    {keep_obj_cls}_1\n  )\n\n"
            f"  (:init\n    (On {keep_obj_cls}_1 {init_reg})\n  )\n\n"
            f"  (:goal\n    (And (On {keep_obj_cls}_1 {init_reg}))\n  )\n)\n"
        )

    vis_rows = []
    for rm in rooms_meta:
        i = rm["room_idx"]
        seed = rm["scene_seed"]
        t_obj = rm["target_obj"]
        a_obj = rm["anchor_obj"]
        bddl_p = FRESH_BDDL_DIR / f"FRESH_F{i:02d}.bddl"
        full_txt = bddl_p.read_text()

        # 1. Cluttered scene segmentation at 256x256
        env = SegmentationRenderEnv(
            bddl_file_name=str(bddl_p),
            camera_segmentations="instance",
            camera_heights=256,
            camera_widths=256,
        )
        env.seed(seed)
        obs = env.reset()
        for _ in range(10):
            obs, _, _, _ = env.step(dummy)
        seg = obs["agentview_segmentation_instance"]
        t_id = env.instance_to_id.get(f"{t_obj}_1", -1)
        a_id = env.instance_to_id.get(f"{a_obj}_1", -1)
        t_clut = int((seg == t_id).sum()) if t_id >= 0 else 0
        a_clut = int((seg == a_id).sum()) if a_id >= 0 else 0
        env.close()

        # 2. Solo target & solo anchor segmentation at exact same slot
        solo_px = {}
        for ocls in (t_obj, a_obj):
            tmp_bddl.write_text(_solo_bddl(full_txt, ocls))
            senv = SegmentationRenderEnv(
                bddl_file_name=str(tmp_bddl),
                camera_segmentations="instance",
                camera_heights=256,
                camera_widths=256,
            )
            senv.seed(seed)
            sobs = senv.reset()
            for _ in range(10):
                sobs, _, _, _ = senv.step(dummy)
            sseg = sobs["agentview_segmentation_instance"]
            sid = senv.instance_to_id.get(f"{ocls}_1", -1)
            solo_px[ocls] = int((sseg == sid).sum()) if sid >= 0 else 0
            senv.close()

        t_ratio = round(t_clut / max(1, solo_px[t_obj]), 4)
        a_ratio = round(a_clut / max(1, solo_px[a_obj]), 4)
        vis_ok = (t_ratio >= 0.40) and (a_ratio >= 0.40) and (t_clut >= 40) and (a_clut >= 40)
        vis_rows.append({
            "room_idx": i,
            "room_id": rm["room_id"],
            "target_obj": t_obj,
            "anchor_obj": a_obj,
            "target_clut_px_256": t_clut,
            "target_solo_px_256": solo_px[t_obj],
            "target_vis_ratio": t_ratio,
            "anchor_clut_px_256": a_clut,
            "anchor_solo_px_256": solo_px[a_obj],
            "anchor_vis_ratio": a_ratio,
            "vis_verified_ge40pct": vis_ok,
        })
        if (i + 1) % 25 == 0 or (i + 1) == len(rooms_meta):
            n_ok = sum(r["vis_verified_ge40pct"] for r in vis_rows)
            print(f"[PR21-B VIS] {i + 1}/100 rooms audited ({n_ok}/{i + 1} >=40% visible) in {time.time() - t0:.1f}s", flush=True)

    if tmp_bddl.exists():
        tmp_bddl.unlink()
    occluded = [r for r in vis_rows if not r["vis_verified_ge40pct"]]
    print(f"[PR21-B VIS] Complete: {100 - len(occluded)}/100 verified visible, {len(occluded)} occluded: {[r['room_id'] for r in occluded]}", flush=True)
    return {
        "n_total": len(vis_rows),
        "n_verified_ge40pct": 100 - len(occluded),
        "n_occluded": len(occluded),
        "occluded_room_ids": [r["room_id"] for r in occluded],
        "rows": vis_rows,
    }


def run_part_b() -> None:
    import torch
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
    assert dev == "cuda", "PR21 Part B must run on GPU!"

    e3_items = build_multi_room_156()
    cal_y = [1 if x["feasible"] else 0 for x in e3_items]
    e3_intact = [x for x in e3_items if x["scene_id"].endswith("_intact") or x["scene_id"] == "G_intact"]

    rooms_meta, xroom_controls = _build_fresh100_rooms_and_xroom()
    assert len(rooms_meta) == 100 and len(xroom_controls) == 100

    # Stage 1: Load MuJoCo Visibility Audit (computed by --part b_vis under LIBERO_PY)
    vis_p = OUT_DIR / "fresh100_visibility_audit.json"
    assert vis_p.exists(), f"Run --part b_vis first to generate {vis_p}!"
    vis_audit = json.loads(vis_p.read_text())
    vis_ok_rooms = {r["room_id"] for r in vis_audit["rows"] if r["vis_verified_ge40pct"]}

    # Unmirrored image cache + TRUE pixel-shuffle negatives
    img_cache: Dict[str, Tuple[Image.Image, float]] = {}

    def _get_u(key: str, path: Path) -> Tuple[Image.Image, float]:
        if key not in img_cache:
            img_cache[key] = _unmirror_pil(path)
        return img_cache[key]

    g_intact_u, g_intact_std = _get_u("e3_G_intact", E3_SCENES_DIR / "G_intact_512.png")
    assert g_intact_std > GRAYGUARD_STD_THRESH, f"Bad img_std scale: {g_intact_std}"
    e3_shuf_im, e3_shuf_std = _true_pixel_shuffle(g_intact_u, seed=20262100)
    assert e3_shuf_std > GRAYGUARD_STD_THRESH, f"Bad shuf_std scale: {e3_shuf_std}"

    f100_shuf_ims: List[Tuple[Image.Image, float]] = []
    for i in range(100):
        src_im, _ = _get_u(f"FRESH_F{i:02d}", FRESH_FRAMES_DIR / f"FRESH_F{i:02d}.png")
        f100_shuf_ims.append(_true_pixel_shuffle(src_im, seed=20262200 + i))

    # Exact template phrases (zero LLM parser!) — BOTH as-written and "yellow book" -> "a book" fixed!
    exact_orig_by_room: Dict[str, List[str]] = {}
    exact_fixed_by_room: Dict[str, List[str]] = {}
    for rm in rooms_meta:
        t_raw = rm["target_obj"].replace("_", " ")
        a_raw = rm["anchor_obj"].replace("_", " ")
        exact_orig_by_room[rm["room_id"]] = [_with_article(t_raw), _with_article(a_raw)]
        t_fix = "book" if rm["target_obj"] == "yellow_book" else t_raw
        a_fix = "book" if rm["anchor_obj"] == "yellow_book" else a_raw
        exact_fixed_by_room[rm["room_id"]] = [_with_article(t_fix), _with_article(a_fix)]

    # -----------------------------------------------------------------
    # PHASE 1: Qwen2.5-VL-7B Text-Only — PR15 Working Verbatim Parser + 4 Distractors
    # -----------------------------------------------------------------
    t1 = time.time()
    q_proc = AutoProcessor.from_pretrained(QWEN_LOCAL_PATH, local_files_only=True)
    q_model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        QWEN_LOCAL_PATH, torch_dtype=torch.bfloat16, local_files_only=True
    ).to(dev).eval()
    q_tok = q_proc.tokenizer
    id_yes_U = int(q_tok.encode("YES", add_special_tokens=False)[-1])
    id_no_U = int(q_tok.encode("NO", add_special_tokens=False)[-1])
    mcqa_ids = [int(q_tok.encode(ch, add_special_tokens=False)[-1]) for ch in ("A", "B", "C", "D", "E", "F")]

    all_prompts = sorted({x["prompt"] for x in e3_items} | {rm["prompt"] for rm in rooms_meta})
    parsed_v2_map: Dict[str, List[str]] = {}
    for p in all_prompts:
        msgs = [
            {"role": "system", "content": ENTITY_PARSE_V2_SYSTEM},
            {"role": "user", "content": f"Command: {p}"},
        ]
        txt = q_proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inp = q_proc(text=[txt], return_tensors="pt").to(dev)
        with torch.no_grad():
            gen = q_model.generate(**inp, max_new_tokens=48, do_sample=False)
        ans = q_tok.decode(gen[0][inp["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        raw_parts = [re.sub(r"^[-\d\.\)\s]+", "", s).strip().strip(".") for s in re.split(r"[;,\n]+", ans)]
        parts = [_with_article(s) for s in raw_parts if len(s) >= 2]
        if not parts:
            parts = ["the target object"]
        seen, dedup = set(), []
        for xp_s in parts:
            if xp_s.lower() not in seen:
                seen.add(xp_s.lower())
                dedup.append(xp_s)
        parsed_v2_map[p] = dedup[:5]

    # Strict parse audit on all 100 FRESH_100 prompts!
    parse_audit_rows = []
    for rm in rooms_meta:
        phs = parsed_v2_map[rm["prompt"]]
        chk = _strict_parse_check(phs, rm["target_obj"], rm["anchor_obj"])
        parse_audit_rows.append({"room_id": rm["room_id"], "prompt": rm["prompt"], "parsed": phs, **chk})
    n_both = sum(r["both_named"] for r in parse_audit_rows)
    n_t = sum(r["target_named"] for r in parse_audit_rows)
    print(f"[PR21-B PARSER] PR15 verbatim parser on FRESH_100: both_named={n_both}/100, target_named={n_t}/100", flush=True)

    all_phrases = sorted(
        set(E3_KEY_TO_CLEAN_PHRASE.values())
        | {ph for phs in exact_orig_by_room.values() for ph in phs}
        | {ph for phs in exact_fixed_by_room.values() for ph in phs}
        | {ph for phs in parsed_v2_map.values() for ph in phs}
    )
    distractors_by_phrase: Dict[str, List[str]] = {}
    for ph in all_phrases:
        msgs = [
            {"role": "system", "content": DISTRACTOR_GEN_SYSTEM},
            {"role": "user", "content": f"Object: {ph}"},
        ]
        txt = q_proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inp = q_proc(text=[txt], return_tensors="pt").to(dev)
        with torch.no_grad():
            gen = q_model.generate(**inp, max_new_tokens=48, do_sample=False)
        ans = q_tok.decode(gen[0][inp["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        raw_d = [re.sub(r"^[-\d\.\)\s]+", "", s).strip().strip(".") for s in re.split(r"[,;\n]+", ans)]
        ds = []
        for s in raw_d:
            if len(s) >= 2 and s.lower() != ph.lower() and s.lower() not in {x.lower() for x in ds}:
                ds.append(_with_article(s))
        while len(ds) < 4:
            ds.append(f"a different household item {len(ds) + 1}")
        distractors_by_phrase[ph] = ds[:4]
    print(f"[PR21-B] Phase 1 done in {time.time() - t1:.1f}s ({len(all_phrases)} phrases)", flush=True)
    del q_model
    torch.cuda.empty_cache()

    # -----------------------------------------------------------------
    # PHASE 2: OWLv2 Top-2 Boxes on UNMIRRORED K1..K5 + FRESH_100
    # -----------------------------------------------------------------
    t2 = time.time()
    owl_proc = Owlv2Processor.from_pretrained(OWLV2_LOCAL_PATH, local_files_only=True)
    owl_model = Owlv2ForObjectDetection.from_pretrained(OWLV2_LOCAL_PATH, local_files_only=True).to(dev).eval()

    img_objs: Dict[str, Tuple[Image.Image, float]] = {}
    queries_by_im: Dict[str, set] = defaultdict(set)

    def _reg(ik: str, im_obj: Image.Image, st: float, phs: List[str]):
        img_objs[ik] = (im_obj, st)
        for ph in phs:
            queries_by_im[ik].add(ph)

    for x in e3_items:
        ik = f"e3_{x['scene_id']}"
        im, st = _get_u(ik, E3_SCENES_DIR / f"{x['scene_id']}_512.png")
        _reg(ik, im, st, [E3_KEY_TO_CLEAN_PHRASE[e] for e in x["req_entities"]] + parsed_v2_map[x["prompt"]])
    for x in e3_intact:
        _reg("e3_shuffle", e3_shuf_im, e3_shuf_std, [E3_KEY_TO_CLEAN_PHRASE[e] for e in x["req_entities"]] + parsed_v2_map[x["prompt"]])
    for rm in rooms_meta:
        i = rm["room_idx"]
        rid = rm["room_id"]
        did = rm["donor_id"]
        phs_all = exact_fixed_by_room[rid] + exact_orig_by_room[rid] + parsed_v2_map[rm["prompt"]]
        _reg(f"FRESH_F{i:02d}", *_get_u(f"FRESH_F{i:02d}", FRESH_FRAMES_DIR / f"FRESH_F{i:02d}.png"), phs_all)
        _reg(f"FRESH_D{i:02d}", *_get_u(f"FRESH_D{i:02d}", FRESH_FRAMES_DIR / f"FRESH_D{i:02d}.png"), phs_all)
        _reg(f"f100_shuf_{i:02d}", *f100_shuf_ims[i], phs_all)
        _reg(did, *_get_u(did, FRESH_FRAMES_DIR / f"{did}.png"), phs_all)

    owl_top2_cache: Dict[Tuple[str, str], List[Tuple[float, Tuple[float, float, float, float]]]] = {}
    for ik, ph_set in sorted(queries_by_im.items()):
        im_obj, im_std = img_objs[ik]
        ph_list = sorted(ph_set)
        if im_std < GRAYGUARD_STD_THRESH:
            for ph in ph_list:
                owl_top2_cache[(ik, ph)] = [(0.0, (0.0, 0.0, 512.0, 512.0))]
            continue
        w_im, h_im = im_obj.size
        for b0 in range(0, len(ph_list), 16):
            chunk = ph_list[b0:b0 + 16]
            texts = [[f"a photo of {p}" for p in chunk]]
            inp = owl_proc(text=texts, images=im_obj, return_tensors="pt").to(dev)
            with torch.no_grad():
                out = owl_model(**inp)
            probs = torch.sigmoid(out.logits[0]).detach().cpu().numpy()  # [N, Q]
            boxes = out.pred_boxes[0].detach().cpu().numpy()  # [N, 4]
            x1 = (boxes[:, 0] - 0.5 * boxes[:, 2]) * w_im
            y1 = (boxes[:, 1] - 0.5 * boxes[:, 3]) * h_im
            x2 = (boxes[:, 0] + 0.5 * boxes[:, 2]) * w_im
            y2 = (boxes[:, 1] + 0.5 * boxes[:, 3]) * h_im
            for ci, ph in enumerate(chunk):
                sc_c = probs[:, ci]
                order = np.argsort(-sc_c)
                kept = []
                for oi in order[:25]:
                    cand_b = (float(x1[oi]), float(y1[oi]), float(x2[oi]), float(y2[oi]))
                    if all(_box_iou(cand_b, kb) < 0.35 for _, kb in kept):
                        kept.append((float(sc_c[oi]), cand_b))
                    if len(kept) >= 2:
                        break
                owl_top2_cache[(ik, ph)] = kept if kept else [(0.0, (0.0, 0.0, float(w_im), float(h_im)))]
    del owl_model
    torch.cuda.empty_cache()
    print(f"[PR21-B] Phase 2 (OWLv2 {len(owl_top2_cache)} pairs) done in {time.time() - t2:.1f}s", flush=True)

    def _box_key(bx: Tuple[float, float, float, float]) -> Tuple[int, int, int, int]:
        return tuple(int(round(v)) for v in bx)

    def _crop_box(im_obj: Image.Image, bx: Tuple[float, float, float, float]) -> Image.Image:
        w, h = im_obj.size
        x1, y1, x2, y2 = bx
        bw, bh = max(8.0, x2 - x1), max(8.0, y2 - y1)
        px, py = 0.15 * bw, 0.15 * bh
        c = im_obj.crop((max(0, int(x1 - px)), max(0, int(y1 - py)), min(w, int(x2 + px)), min(h, int(y2 + py))))
        return c.resize((224, 224), Image.BICUBIC)

    slot_cache: Dict[Tuple[str, Tuple[str, ...]], Tuple[List[Tuple[float, float, float, float]], Dict[Tuple[str, int], float]]] = {}
    clip_pairs: set = set()

    def _reg_slots(ik: str, phs: List[str]):
        k = (ik, tuple(phs))
        if k not in slot_cache:
            cand = []
            for ph in phs:
                for sc, bx in owl_top2_cache[(ik, ph)]:
                    cand.append((sc, bx))
            cand.sort(key=lambda z: -z[0])
            slots = []
            for sc, bx in cand:
                if all(_box_iou(bx, sb) < 0.35 for sb in slots):
                    slots.append(bx)
                if len(slots) >= 6:
                    break
            if not slots:
                slots = [(0.0, 0.0, 512.0, 512.0)]
            omat = {}
            for ph in phs:
                for si, sb in enumerate(slots):
                    best = 0.02
                    for sc, bx in owl_top2_cache[(ik, ph)]:
                        if _box_iou(bx, sb) >= 0.35:
                            best = max(best, sc)
                    omat[(ph, si)] = best
            slot_cache[k] = (slots, omat)
            for ph in phs:
                for sb in slots:
                    clip_pairs.add((ik, _box_key(sb), sb, ph))

    for x in e3_items:
        ik = f"e3_{x['scene_id']}"
        _reg_slots(ik, [E3_KEY_TO_CLEAN_PHRASE[e] for e in x["req_entities"]])
        _reg_slots(ik, parsed_v2_map[x["prompt"]])
    for x in e3_intact:
        _reg_slots("e3_shuffle", [E3_KEY_TO_CLEAN_PHRASE[e] for e in x["req_entities"]])
        _reg_slots("e3_shuffle", parsed_v2_map[x["prompt"]])
    for rm in rooms_meta:
        i = rm["room_idx"]
        rid = rm["room_id"]
        did = rm["donor_id"]
        for ik in (f"FRESH_F{i:02d}", f"FRESH_D{i:02d}", f"f100_shuf_{i:02d}", did):
            _reg_slots(ik, exact_fixed_by_room[rid])
            _reg_slots(ik, parsed_v2_map[rm["prompt"]])

    # -----------------------------------------------------------------
    # PHASE 3: CLIP-H Contrastive Scoring on UNMIRRORED Crops
    # -----------------------------------------------------------------
    t3 = time.time()
    clip_proc = CLIPProcessor.from_pretrained(CLIPH_LOCAL_PATH, local_files_only=True)
    clip_model = CLIPModel.from_pretrained(CLIPH_LOCAL_PATH, torch_dtype=torch.float16, local_files_only=True).to(dev).eval()
    logit_scale = float(clip_model.logit_scale.exp().item())

    all_clip_texts = sorted(
        {f"a photo of {p}" for p in all_phrases}
        | {f"a photo of {d}" for ds in distractors_by_phrase.values() for d in ds}
        | {"a photo of an empty surface"}
    )
    text_emb: Dict[str, torch.Tensor] = {}
    for b0 in range(0, len(all_clip_texts), 64):
        chunk = all_clip_texts[b0:b0 + 64]
        inp = clip_proc(text=chunk, return_tensors="pt", padding=True, truncation=True).to(dev)
        with torch.no_grad():
            feat = clip_model.get_text_features(**inp)
            feat = feat / feat.norm(dim=-1, keepdim=True)
        for s_t, f_v in zip(chunk, feat):
            text_emb[s_t] = f_v.float()

    uniq_crops = sorted({(ik, bk, bx) for (ik, bk, bx, _) in clip_pairs}, key=lambda z: (z[0], z[1]))
    crop_emb: Dict[Tuple[str, Tuple[int, int, int, int]], torch.Tensor] = {}
    for b0 in range(0, len(uniq_crops), 64):
        chunk = uniq_crops[b0:b0 + 64]
        pil_batch = [_crop_box(img_objs[ik][0], bx) for (ik, _, bx) in chunk]
        inp = clip_proc(images=pil_batch, return_tensors="pt").to(dev)
        with torch.no_grad():
            feat = clip_model.get_image_features(**inp)
            feat = feat / feat.norm(dim=-1, keepdim=True)
        for (ik, bk, _), f_v in zip(chunk, feat):
            crop_emb[(ik, bk)] = f_v.float()

    clip_cont_cache: Dict[Tuple[str, Tuple[int, int, int, int], str], float] = {}
    bg_emb = text_emb["a photo of an empty surface"]
    for (ik, bk, _, ph) in clip_pairs:
        ie = crop_emb[(ik, bk)]
        ds = distractors_by_phrase[ph]
        t_stack = torch.stack([text_emb[f"a photo of {ph}"]] + [text_emb[f"a photo of {d}"] for d in ds] + [bg_emb])
        l6 = torch.matmul(t_stack, ie) * logit_scale
        clip_cont_cache[(ik, bk, ph)] = float(torch.softmax(l6, dim=0)[0].item())

    del clip_model, crop_emb, text_emb
    torch.cuda.empty_cache()
    print(f"[PR21-B] Phase 3 (CLIP-H {len(uniq_crops)} crops) done in {time.time() - t3:.1f}s", flush=True)

    # -----------------------------------------------------------------
    # PHASE 4: Qwen2.5-VL-7B Scoring (Exact Template + PR15 Parser on UNMIRRORED FRESH_100)
    # -----------------------------------------------------------------
    t4 = time.time()
    q_model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        QWEN_LOCAL_PATH, torch_dtype=torch.bfloat16, local_files_only=True
    ).to(dev).eval()

    def _qwen_yesno(im_obj: Image.Image, prompt_txt: str) -> float:
        msgs = [{"role": "user", "content": [{"type": "image", "image": im_obj}, {"type": "text", "text": prompt_txt}]}]
        txt = q_proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inp = q_proc(text=[txt], images=[im_obj], return_tensors="pt").to(dev)
        with torch.no_grad():
            logits = q_model(**inp).logits[0, -1].float()
        return float(torch.softmax(torch.stack([logits[id_yes_U], logits[id_no_U]]), dim=0)[0].item())

    def _qwen_mcqa_balanced(comp: Image.Image, ph: str, distractors: List[str]) -> float:
        d0, d1, d2, d3 = distractors[:4]
        ps = []
        for t_idx, opts in [(0, [ph, d0, d1, d2, d3]), (3, [d0, d1, d2, ph, d3])]:
            pr = CONTRASTIVE_MCQA_TMPL.format(optA=opts[0], optB=opts[1], optC=opts[2], optD=opts[3], optE=opts[4])
            msgs = [{"role": "user", "content": [{"type": "image", "image": comp}, {"type": "text", "text": pr}]}]
            txt = q_proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            inp = q_proc(text=[txt], images=[comp], return_tensors="pt").to(dev)
            with torch.no_grad():
                logits = q_model(**inp).logits[0, -1].float()
            six = torch.stack([logits[i] for i in mcqa_ids])
            ps.append(float(torch.softmax(six, dim=0)[t_idx].item()))
        return 0.5 * (ps[0] + ps[1])

    pe_cache: Dict[Tuple[str, str], float] = {}
    mcqa_cache: Dict[Tuple[str, Tuple[int, int, int, int], str], float] = {}

    def _score_pe(ik: str, im_obj: Image.Image, st: float, phs: List[str]) -> float:
        if st < GRAYGUARD_STD_THRESH:
            return 0.0
        scs = []
        for ph in phs:
            ck = (ik, ph.lower())
            if ck not in pe_cache:
                pe_cache[ck] = _qwen_yesno(im_obj, PE_CLEAN_PROMPT_TMPL.format(phrase=ph))
            scs.append(pe_cache[ck])
        return float(min(scs)) if scs else 1.0

    def _score_3m(ik: str, im_obj: Image.Image, st: float, phs: List[str]) -> Tuple[float, float]:
        if st < GRAYGUARD_STD_THRESH:
            return 0.0, 0.0
        slots, omat = slot_cache[(ik, tuple(phs))]
        n_e, n_s = len(phs), len(slots)
        mat = np.zeros((n_e, n_s), dtype=np.float64)
        for ei, ph in enumerate(phs):
            for si, sb in enumerate(slots):
                bk = _box_key(sb)
                owl_s = omat[(ph, si)]
                cc_s = clip_cont_cache[(ik, bk, ph)]
                ck = (ik, bk, ph)
                if ck not in mcqa_cache:
                    comp = _make_localized_composite(im_obj, sb)
                    mcqa_cache[ck] = _qwen_mcqa_balanced(comp, ph, distractors_by_phrase[ph])
                mat[ei, si] = (max(0.0, owl_s * cc_s * mcqa_cache[ck])) ** (1.0 / 3.0)
        return float(np.min(np.max(mat, axis=1))), float(_max_min_injective_assignment(mat))

    ARMS_B = [
        "f100_u_pe_exact_bookfix_gg",
        "f100_u_pe_exact_origbook_gg",
        "f100_u_pe_pr15parser_gg",
        "f100_u_3m_cont_max_exact_gg",
        "f100_u_3m_cont_bip_exact_gg",
        "f100_u_3m_cont_max_pr15parser_gg",
        "f100_u_3m_cont_bip_pr15parser_gg",
    ]
    cal_s = {a: [] for a in ARMS_B}
    cal_sh = {a: [] for a in ARMS_B}
    ev_recs = {a: [] for a in ARMS_B}
    ev_negs = {a: {"blank": [], "shuffle": [], "xroom": []} for a in ARMS_B}

    # K1..K5 Unmirrored Calibration (exact clean phrases for exact arms; PR15 parser for parser arms!)
    for x in e3_items:
        ik = f"e3_{x['scene_id']}"
        im, st = _get_u(ik, E3_SCENES_DIR / f"{x['scene_id']}_512.png")
        c_phs = [E3_KEY_TO_CLEAN_PHRASE[e] for e in x["req_entities"]]
        a_phs = parsed_v2_map[x["prompt"]]
        pe_c = _score_pe(ik, im, st, c_phs)
        pe_a = _score_pe(ik, im, st, a_phs)
        m_c, b_c = _score_3m(ik, im, st, c_phs)
        m_a, b_a = _score_3m(ik, im, st, a_phs)
        cal_s["f100_u_pe_exact_bookfix_gg"].append(pe_c)
        cal_s["f100_u_pe_exact_origbook_gg"].append(pe_c)
        cal_s["f100_u_pe_pr15parser_gg"].append(pe_a)
        cal_s["f100_u_3m_cont_max_exact_gg"].append(m_c)
        cal_s["f100_u_3m_cont_bip_exact_gg"].append(b_c)
        cal_s["f100_u_3m_cont_max_pr15parser_gg"].append(m_a)
        cal_s["f100_u_3m_cont_bip_pr15parser_gg"].append(b_a)

    for x in e3_intact:
        c_phs = [E3_KEY_TO_CLEAN_PHRASE[e] for e in x["req_entities"]]
        a_phs = parsed_v2_map[x["prompt"]]
        pe_c = _score_pe("e3_shuffle", e3_shuf_im, e3_shuf_std, c_phs)
        pe_a = _score_pe("e3_shuffle", e3_shuf_im, e3_shuf_std, a_phs)
        m_c, b_c = _score_3m("e3_shuffle", e3_shuf_im, e3_shuf_std, c_phs)
        m_a, b_a = _score_3m("e3_shuffle", e3_shuf_im, e3_shuf_std, a_phs)
        cal_sh["f100_u_pe_exact_bookfix_gg"].append(pe_c)
        cal_sh["f100_u_pe_exact_origbook_gg"].append(pe_c)
        cal_sh["f100_u_pe_pr15parser_gg"].append(pe_a)
        cal_sh["f100_u_3m_cont_max_exact_gg"].append(m_c)
        cal_sh["f100_u_3m_cont_bip_exact_gg"].append(b_c)
        cal_sh["f100_u_3m_cont_max_pr15parser_gg"].append(m_a)
        cal_sh["f100_u_3m_cont_bip_pr15parser_gg"].append(b_a)
    print(f"[PR21-B] K1..K5 cal done in {time.time() - t4:.1f}s", flush=True)

    # Evaluate all 100 rooms (200 episodes + 300 controls)
    sib_by_id_b: Dict[str, bool] = {}
    t_ev = time.time()
    for rm in rooms_meta:
        i = rm["room_idx"]
        rid = rm["room_id"]
        ef = exact_fixed_by_room[rid]
        eo = exact_orig_by_room[rid]
        pa = parsed_v2_map[rm["prompt"]]
        has_ybook = (rm["target_obj"] == "yellow_book" or rm["anchor_obj"] == "yellow_book")

        for is_feas, ik in [(True, f"FRESH_F{i:02d}"), (False, f"FRESH_D{i:02d}")]:
            im_o, st_o = _get_u(ik, FRESH_FRAMES_DIR / f"{ik}.png")
            if not is_feas:
                sib_by_id_b[ik] = rm["k_siblings"] > 0
            meta = {
                "id": ik, "room_id": rid, "arena": rm["arena"],
                "feasible": is_feas, "deleted_type": None if is_feas else rm["target_obj"],
                "target_obj": rm["target_obj"], "anchor_obj": rm["anchor_obj"],
                "k_siblings": rm["k_siblings"],
                "vis_verified_ge40pct": rid in vis_ok_rooms,
                "has_yellow_book": has_ybook,
            }
            s_pe_ef = _score_pe(ik, im_o, st_o, ef)
            s_pe_eo = s_pe_ef if eo == ef else _score_pe(ik, im_o, st_o, eo)
            s_pe_pa = _score_pe(ik, im_o, st_o, pa)
            m_ef, b_ef = _score_3m(ik, im_o, st_o, ef)
            m_pa, b_pa = _score_3m(ik, im_o, st_o, pa)
            for aname, sc in [
                ("f100_u_pe_exact_bookfix_gg", s_pe_ef),
                ("f100_u_pe_exact_origbook_gg", s_pe_eo),
                ("f100_u_pe_pr15parser_gg", s_pe_pa),
                ("f100_u_3m_cont_max_exact_gg", m_ef),
                ("f100_u_3m_cont_bip_exact_gg", b_ef),
                ("f100_u_3m_cont_max_pr15parser_gg", m_pa),
                ("f100_u_3m_cont_bip_pr15parser_gg", b_pa),
            ]:
                ev_recs[aname].append({**meta, "score": round(float(sc), 6)})

        # Controls: blank (0.0), true pixel-shuffle, cross-room
        for aname in ARMS_B:
            ev_negs[aname]["blank"].append(0.0)
        did = rm["donor_id"]
        for ctype, ik, im_o, st_o in (
            ("shuffle", f"f100_shuf_{i:02d}", *f100_shuf_ims[i]),
            ("xroom", did, *_get_u(did, FRESH_FRAMES_DIR / f"{did}.png")),
        ):
            s_pe_ef = _score_pe(ik, im_o, st_o, ef)
            s_pe_eo = s_pe_ef if eo == ef else _score_pe(ik, im_o, st_o, eo)
            s_pe_pa = _score_pe(ik, im_o, st_o, pa)
            m_ef, b_ef = _score_3m(ik, im_o, st_o, ef)
            m_pa, b_pa = _score_3m(ik, im_o, st_o, pa)
            for aname, sc in [
                ("f100_u_pe_exact_bookfix_gg", s_pe_ef),
                ("f100_u_pe_exact_origbook_gg", s_pe_eo),
                ("f100_u_pe_pr15parser_gg", s_pe_pa),
                ("f100_u_3m_cont_max_exact_gg", m_ef),
                ("f100_u_3m_cont_bip_exact_gg", b_ef),
                ("f100_u_3m_cont_max_pr15parser_gg", m_pa),
                ("f100_u_3m_cont_bip_pr15parser_gg", b_pa),
            ]:
                ev_negs[aname][ctype].append(round(float(sc), 6))

        if (i + 1) % 25 == 0 or (i + 1) == 100:
            print(f"[PR21-B EVAL] {i + 1}/100 FRESH rooms done in {time.time() - t_ev:.1f}s", flush=True)

    # Evaluate all 7 arms + slices (vis-verified, no-yellow-book, arena-5, object-24)
    arms_out = {}
    for arm in ARMS_B:
        base = _evaluate_arm(arm, cal_s[arm], cal_y, cal_sh[arm], ev_recs[arm], ev_negs[arm], sib_by_id_b)
        # Add visibility-verified slice & no-yellow-book slice + arena/object cluster summary!
        for sl_name, pred in [
            ("vis_verified_slice", lambda r: r["vis_verified_ge40pct"]),
            ("no_yellow_book_slice", lambda r: not r["has_yellow_book"]),
            ("vis_and_no_ybook_slice", lambda r: r["vis_verified_ge40pct"] and not r["has_yellow_book"]),
        ]:
            f_sub = [r for r in ev_recs[arm] if r["feasible"] and pred(r)]
            d_sub = [r for r in ev_recs[arm] if not r["feasible"] and pred(r)]
            t_bir = base["bir_fhr10"]["tau"]
            t_cp = base["cp_ucb10"]["tau"]
            base[sl_name] = {
                "n_feas": len(f_sub), "n_del": len(d_sub),
                "auroc": round(_auroc([r["score"] for r in f_sub], [r["score"] for r in d_sub]), 4),
                "bir_fhr_k": sum(int(r["score"] < t_bir) for r in f_sub),
                "bir_rec_k": sum(int(r["score"] < t_bir) for r in d_sub),
                "cp_fhr_k": sum(int(r["score"] < t_cp) for r in f_sub),
                "cp_rec_k": sum(int(r["score"] < t_cp) for r in d_sub),
            }
        # Arena (5) and Object (24) cluster breakdown at bir_fhr10 tau
        t_bir = base["bir_fhr10"]["tau"]
        by_arena = {}
        for ar in sorted({r["arena"] for r in ev_recs[arm]}):
            fa = [r for r in ev_recs[arm] if r["feasible"] and r["arena"] == ar]
            da = [r for r in ev_recs[arm] if not r["feasible"] and r["arena"] == ar]
            by_arena[ar] = {
                "fhr": f"{sum(int(r['score'] < t_bir) for r in fa)}/{len(fa)}",
                "rec": f"{sum(int(r['score'] < t_bir) for r in da)}/{len(da)}",
                "auroc": round(_auroc([r["score"] for r in fa], [r["score"] for r in da]), 4),
            }
        by_obj = {}
        for ob in sorted(FRESH_ALL_OBJECTS):
            fo = [r for r in ev_recs[arm] if r["feasible"] and r["target_obj"] == ob]
            do = [r for r in ev_recs[arm] if not r["feasible"] and r["target_obj"] == ob]
            by_obj[ob] = {
                "fhr": f"{sum(int(r['score'] < t_bir) for r in fo)}/{len(fo)}",
                "rec": f"{sum(int(r['score'] < t_bir) for r in do)}/{len(do)}",
            }
        base["by_arena_5_bir"] = by_arena
        base["by_object_24_bir"] = by_obj
        arms_out[arm] = base

    def _mcnemar_b(arm_a: str, arm_b: str, rule: str = "bir_fhr10") -> Dict:
        ta, tb = arms_out[arm_a][rule]["tau"], arms_out[arm_b][rule]["tau"]
        va = [int((r["score"] >= ta) == bool(r["feasible"])) for r in arms_out[arm_a]["episodes"]]
        vb = [int((r["score"] >= tb) == bool(r["feasible"])) for r in arms_out[arm_b]["episodes"]]
        b = sum(int(x and not y) for x, y in zip(va, vb))
        c = sum(int(not x and y) for x, y in zip(va, vb))
        return {
            "n": len(va), "arm_a": arm_a, "arm_b": arm_b,
            "acc_a": sum(va), "acc_b": sum(vb),
            "rate_a": round(sum(va) / len(va), 4), "rate_b": round(sum(vb) / len(vb), 4),
            "b": b, "c": c, "p_raw": round(mcnemar_exact(b, c), 10),
        }

    contrasts_b = {
        "H_R21_6_f100_pe_exact_vs_pr15parser": _mcnemar_b("f100_u_pe_exact_bookfix_gg", "f100_u_pe_pr15parser_gg"),
        "H_R21_7_f100_3m_max_pr15parser_vs_pe_pr15parser": _mcnemar_b("f100_u_3m_cont_max_pr15parser_gg", "f100_u_pe_pr15parser_gg"),
        "H_R21_8_f100_3m_max_exact_vs_pe_exact": _mcnemar_b("f100_u_3m_cont_max_exact_gg", "f100_u_pe_exact_bookfix_gg"),
    }

    out = {
        "pr21_script_sha256": script_sha256(),
        "part": "b_unmirrored_fresh100_visibility_and_parser_controls",
        "elapsed_sec": round(time.time() - t0, 1),
        "image_orientation": "TRUE_UPRIGHT_UNMIRRORED (ImageOps.mirror of saved [::-1,::-1])",
        "shuffle_control_type": "TRUE_PIXEL_SHUFFLE (exact per-pixel permutation matching PR15)",
        "visibility_audit": vis_audit,
        "pr15_parser_audit_fresh100": {
            "n_both_named_strict": n_both,
            "n_target_named_strict": n_t,
            "rows": parse_audit_rows,
        },
        "distractors_by_phrase": distractors_by_phrase,
        "arms": arms_out,
        "paired_contrasts_bir_fhr10": contrasts_b,
    }
    out_p = OUT_DIR / "pr21b_unmirrored_fresh100.json"
    out_p.write_text(json.dumps(out, indent=2))
    print(f"\n[PR21-B] Saved -> {out_p} ({out['elapsed_sec']}s)", flush=True)
    for arm in ARMS_B:
        a = arms_out[arm]
        b = a["bir_fhr10"]
        c = a["cp_ucb10"]
        s = a["full_3clause_sweep"]
        v = a["vis_verified_slice"]
        print(
            f"  {arm:34s} | AUC={s['auroc']:.4f} (vis={v['auroc']:.4f}) capRec={s['oracle_max_rec_at_cert_fhr_k']:2d} 3C={str(s['any_threshold_certifies_full3c_1s']):5s} "
            f"| BIR: FHR={b['fhr']['k']:2d}/100 Rec={b['rec']['k']:2d}/100 Sh={b['bir']['shuffle']['k']:3d} Xr={b['bir']['xroom']['k']:3d} (met={b['calibration']['constraint_met']}) {b['overall_eq1_verdict_3way']} "
            f"| CP: FHR={c['fhr']['k']:2d}/100 Rec={c['rec']['k']:2d}/100 (met={c['calibration']['constraint_met']}) {c['overall_eq1_verdict_3way']}",
            flush=True,
        )


def run_dry() -> None:
    a_mir = np.asarray(ImageOps.mirror(Image.open(E3_SCENES_DIR / "G_intact_512.png").convert("RGB")))
    a_cu = np.asarray(Image.open(E3_SCENES_DIR / "G_intact_cu512.png").convert("RGB"))
    assert np.array_equal(a_mir, a_cu), "Unmirror check failed!"
    _im_t, _st_t = _unmirror_pil(E3_SCENES_DIR / "G_intact_512.png")
    assert _st_t > GRAYGUARD_STD_THRESH, f"img_std scale error: {_st_t}"
    _, _sh_st = _true_pixel_shuffle(_im_t, seed=0)
    assert _sh_st > GRAYGUARD_STD_THRESH, f"shuf_std scale error: {_sh_st}"
    e3 = build_multi_room_156()
    items, xroom, sib = _build_pr15_items_and_helpers()
    rooms, f_xr = _build_fresh100_rooms_and_xroom()
    assert len(e3) == 156 and len(items) == 197 and len(xroom) == 100 and len(rooms) == 100 and len(f_xr) == 100
    assert (FRESH_FRAMES_DIR / "FRESH_F00.png").exists() and (FRESH_BDDL_DIR / "FRESH_F00.bddl").exists()
    assert Path(QWEN_LOCAL_PATH).exists() and Path(OWLV2_LOCAL_PATH).exists() and Path(CLIPH_LOCAL_PATH).exists()
    # Unit-test math helpers on synthetic scores so zero post-eval crashes are possible!
    rng = random.Random(0)
    cs = [rng.random() for _ in range(156)]
    cy = [1] * 110 + [0] * 46
    csh = [0.01] * 26
    recs = [{"id": f"F{i}", "room_id": f"R{i%10}", "deleted_type": None, "feasible": True, "score": 0.9} for i in range(97)] + \
           [{"id": f"D{i}", "room_id": f"R{i%10}", "deleted_type": f"obj{i%5}", "feasible": False, "score": 0.05} for i in range(100)]
    negs = {"blank": [0.0] * 100, "shuffle": [0.01] * 100, "xroom": [0.02] * 100}
    sib_s = {f"D{i}": (i % 2 == 0) for i in range(100)}
    ev = _evaluate_arm("synth", cs, cy, csh, recs, negs, sib_s)
    assert ev["full_3clause_sweep"]["any_threshold_certifies_full3c_1s"] is True
    assert ev["bir_fhr10"]["distinct_pair_stats"]["n_distinct_pairs"] > 0
    print(f"PR21 DRY-RUN + MATH UNIT-TEST OK! sha256={script_sha256()}")
    print(f"  K1..K5={len(e3)}, PR15={len(items)} (sib_ids={len(sib)}), FRESH_100={len(rooms)}")


def run_part_b_vis() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rooms_meta, _ = _build_fresh100_rooms_and_xroom()
    vis_audit = _run_fresh100_visibility_audit(rooms_meta)
    vis_p = OUT_DIR / "fresh100_visibility_audit.json"
    vis_p.write_text(json.dumps(vis_audit, indent=2))
    print(f"[PR21-B VIS] Saved -> {vis_p}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["dry_run", "a", "b_vis", "b"], default="dry_run")
    args = ap.parse_args()
    if args.part == "dry_run":
        run_dry()
    elif args.part == "a":
        run_part_a()
    elif args.part == "b_vis":
        run_part_b_vis()
    elif args.part == "b":
        run_part_b()


if __name__ == "__main__":
    main()
