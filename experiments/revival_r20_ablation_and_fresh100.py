"""Preregistered Experiment PR20:
  Part A — Exact 2x2 Mechanism Ablation (3-Model Ensemble vs Contrastive Distractors
           vs 1-to-1 Injective Bipartite Assignment) on the PR15 4-Suite Benchmark
           (N=97 feasible, N=100 deletions [42 distinct room-object pairs], G=18 rooms),
           with FULL 3-clause Eq. (1) oracle sweeps (FHR + Recall + Shuffle + X-Room),
           42-distinct-pair deduplicated recall, and sibling-count K stratification.
  Part B — Fresh-Rooms 100-Distinct-Pair Truly Unprivileged Audit (FRESH_100):
           100 newly generated procedural MuJoCo rooms across 5 LIBERO arena geometries
           and distinct (floor_style, wall_style) visual styles, 24 self-describing
           3D object classes, ZERO hand-written phrase dictionaries, ZERO simulator
           entity lists passed to the gate, and 100 strictly distinct (room, deleted_object)
           pairs (G=100 independent rooms, 50 sibling-clutter / 50 no-sibling, K in {0,1,2,3}).
           Evaluates ONE frozen unprivileged primary gate (plus ONE unprivileged
           per-entity baseline) calibrated strictly on K1..K5 under CP-UCB10.

Two-stage execution:
  Stage 1 (--stage render --workers 4, LIBERO venv): renders 200 fresh 512px PNGs + manifest.
  Stage 2 (--stage eval, VLM venv): runs Part A + Part B and saves complete JSON audit.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import os
import random
import re
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Optional, Tuple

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
    FRAMES_DIR as PR15_FRAMES_DIR,
    OWLV2_LOCAL_PATH,
    _make_localized_composite,
    _room_cluster_boot,
    _select_tau_eq1,
    _three_way_fhr,
    _three_way_floor,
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

PR15_JSON_PATH = REPO / "results" / "revival" / "r15_highpower_neurosymbolic" / "pr15_highpower_neurosymbolic.json"
PR17_JSON_PATH = REPO / "results" / "revival" / "r17_exclusive_slot_binding" / "pr17_exclusive_slot_binding.json"
OUT_DIR = REPO / "results" / "revival" / "r20_ablation_and_fresh100"
BDDL_DIR = OUT_DIR / "fresh100_bddl"
FRAMES_DIR = OUT_DIR / "fresh100_frames"

# ---------------------------------------------------------------------------
# Generic, domain-agnostic prompts (zero test-room object words)
# ---------------------------------------------------------------------------
UNPRIV_PARSER_SYSTEM = (
    "Extract the physical objects and target containers/surfaces required to execute "
    "a robot manipulation command. Keep exact color and object-type words written in the "
    "command; do NOT invent attributes not written in the command. Output ONLY a "
    "comma-separated list of short noun phrases starting with 'a' or 'an', with no "
    "numbering or explanation. Ignore pure directional words (left, right, front, back, "
    "top, bottom, next to, beside, near)."
)

FULL_FRAME_PER_ENT_TMPL = (
    "Look carefully at this tabletop/room scene image. "
    "Is {phrase} clearly visible and present in the scene right now? "
    "Answer strictly Yes or No."
)

LOCAL_CROP_YESNO_TMPL = (
    "The left half shows a full tabletop/room scene with a red bounding box around one object; "
    "the right half shows a zoomed-in view of that exact boxed object. "
    "Is the object inside the red box specifically {phrase}? "
    "Answer strictly Yes or No."
)

# ---------------------------------------------------------------------------
# FRESH_100 Procedural Suite Definition (100 distinct fresh rooms, 24 objects)
# ---------------------------------------------------------------------------
FRESH_ARENAS = [
    ("LIBERO_Kitchen_Tabletop_Manipulation", "kitchen_table", "kitchen_table"),
    ("LIBERO_Living_Room_Tabletop_Manipulation", "living_room_table", "living_room_table"),
    ("LIBERO_Study_Tabletop_Manipulation", "study_table", "study_table"),
    ("LIBERO_Tabletop_Manipulation", "main_table", "table"),
    ("LIBERO_Floor_Manipulation", "floor", "floor"),
]

FRESH_FLOOR_STYLES = [
    "dark", "rustic", "light-gray", "white-marble",
    "wood-plank", "brown-ceramic", "gray-ceramic", "tile_grigia_caldera",
]
FRESH_WALL_STYLES = [
    "light-blue", "dark-blue", "dark-gray-plaster", "gray-plaster",
    "dark-green", "light-gray-plaster", "ceramic", "white", "yellow-linen",
]

# 24 verified registered LIBERO objects whose raw class names (replace '_' -> ' ')
# are literal plain English nouns (ZERO hand-written phrase dictionary!)
FRESH_OBJECTS_BY_FAMILY: Dict[str, List[str]] = {
    "bottle_can": [
        "alphabet_soup", "bbq_sauce", "ketchup", "milk",
        "orange_juice", "salad_dressing", "tomato_sauce", "wine_bottle",
    ],
    "grocery_box": [
        "butter", "chocolate_pudding", "cookies",
        "cream_cheese", "macaroni_and_cheese", "popcorn",
    ],
    "dish_container": [
        "white_bowl", "plate", "basket", "wooden_tray", "white_storage_box",
    ],
    "mug_kettle": [
        "porcelain_mug", "red_coffee_mug", "moka_pot",
    ],
    "book": [
        "black_book", "yellow_book",
    ],
}

FRESH_ALL_OBJECTS: List[str] = [o for fam in FRESH_OBJECTS_BY_FAMILY.values() for o in fam]
FRESH_OBJ_TO_FAMILY: Dict[str, str] = {
    o: fam for fam, objs in FRESH_OBJECTS_BY_FAMILY.items() for o in objs
}

# 5 well-separated workspace slot centers (>= 24 cm apart, inside agentview FOV)
BASE_SLOTS: List[Tuple[float, float]] = [
    (-0.16, -0.20),
    ( 0.10, -0.20),
    (-0.16,  0.04),
    ( 0.10,  0.04),
    (-0.02,  0.24),
]

PROMPT_TEMPLATES = [
    "pick up the {t} and place it next to the {a}",
    "move the {t} beside the {a}",
    "put the {t} near the {a}",
]


def _make_procedural_bddl(
    problem_name: str,
    workspace_name: str,
    fixture_type: str,
    prompt_txt: str,
    objs_and_slots: List[Tuple[str, Tuple[float, float]]],
    anchor_obj: str,
    anchor_slot_idx: int,
) -> str:
    reg_blocks = []
    obj_lines = []
    init_lines = []
    for idx, (obj_cls, (cx, cy)) in enumerate(objs_and_slots):
        rname = f"slot_{idx}_region"
        reg_blocks.append(
            f"      ({rname}\n"
            f"          (:target {workspace_name})\n"
            f"          (:ranges (\n"
            f"              ({cx - 0.015:.4f} {cy - 0.015:.4f} {cx + 0.015:.4f} {cy + 0.015:.4f})\n"
            f"            )\n"
            f"          )\n"
            f"          (:yaw_rotation (\n"
            f"              (0.0 0.0)\n"
            f"            )\n"
            f"          )\n"
            f"      )"
        )
        obj_lines.append(f"    {obj_cls}_1 - {obj_cls}")
        init_lines.append(f"    (On {obj_cls}_1 {workspace_name}_{rname})")

    regions_str = "\n".join(reg_blocks)
    objects_str = "\n".join(obj_lines)
    init_str = "\n".join(init_lines)
    ooi_str = "\n".join(f"    {o}_1" for o, _ in objs_and_slots[:2])

    return (
        f"(define (problem {problem_name})\n"
        f"  (:domain robosuite)\n"
        f"  (:language {prompt_txt})\n"
        f"    (:regions\n"
        f"{regions_str}\n"
        f"    )\n\n"
        f"  (:fixtures\n"
        f"    {workspace_name} - {fixture_type}\n"
        f"  )\n\n"
        f"  (:objects\n"
        f"{objects_str}\n"
        f"  )\n\n"
        f"  (:obj_of_interest\n"
        f"{ooi_str}\n"
        f"  )\n\n"
        f"  (:init\n"
        f"{init_str}\n"
        f"  )\n\n"
        f"  (:goal\n"
        f"    (And (On {anchor_obj}_1 {workspace_name}_slot_{anchor_slot_idx}_region))\n"
        f"  )\n\n"
        f")\n"
    )


def build_fresh100_suite() -> Tuple[List[Dict], List[Dict]]:
    """Deterministic generator for 100 distinct procedural fresh rooms:
       - 100 feasible episodes (FRESH_F00..F99)
       - 100 distinct-room deletion episodes (FRESH_D00..D99; 100 unique (room, obj) pairs!)
         * 50 sibling-clutter (K in {1, 2, 3} surviving same-family objects)
         * 50 no-sibling (K = 0 surviving same-family objects)
       - 100 strictly entity-family-disjoint cross-room negative controls (FRESH_X00..X99).
    """
    rng = random.Random(20261210)
    # Build 100 unique (arena, floor_style, wall_style) tuples
    style_pairs = [(fs, ws) for fs in FRESH_FLOOR_STYLES for ws in FRESH_WALL_STYLES]
    rng.shuffle(style_pairs)

    # Order target objects fairly across 100 rooms (each of 24 objects appears 4-5 times,
    # always in a distinct fresh room -> 100 distinct (room_id, deleted_type) pairs!)
    target_seq: List[str] = []
    # Families with >= 2 objects can support sibling K>=1; all 5 families have >= 2 objects!
    for i in range(100):
        target_seq.append(FRESH_ALL_OBJECTS[i % len(FRESH_ALL_OBJECTS)])
    rng.shuffle(target_seq)

    rooms_meta: List[Dict] = []
    items: List[Dict] = []

    for i in range(100):
        arena_prob, ws_name, fix_type = FRESH_ARENAS[i % len(FRESH_ARENAS)]
        f_style, w_style = style_pairs[i % len(style_pairs)]
        room_id = f"FRESH_R{i:02d}"
        target_obj = target_seq[i]
        t_fam = FRESH_OBJ_TO_FAMILY[target_obj]

        # Pick anchor_obj strictly from a DIFFERENT family
        other_fams = [f for f in FRESH_OBJECTS_BY_FAMILY if f != t_fam]
        a_fam = rng.choice(other_fams)
        anchor_obj = rng.choice(FRESH_OBJECTS_BY_FAMILY[a_fam])

        # Sibling count K: odd rooms -> K=0 (50 rooms); even rooms -> K in {1, 2, 3} capped by family size
        same_fam_pool = [o for o in FRESH_OBJECTS_BY_FAMILY[t_fam] if o != target_obj]
        if i % 2 == 1:
            k_sib = 0
            sib_objs: List[str] = []
        else:
            desired_k = 1 + ((i // 2) % 3)  # cycles 1, 2, 3
            k_sib = min(desired_k, len(same_fam_pool))
            sib_objs = rng.sample(same_fam_pool, k_sib)

        # Fill remaining clutter slots up to 5 total objects strictly from OTHER families (not t_fam)
        need_other = 5 - 2 - len(sib_objs)
        other_pool = [
            o for o in FRESH_ALL_OBJECTS
            if FRESH_OBJ_TO_FAMILY[o] != t_fam and o != anchor_obj
        ]
        other_objs = rng.sample(other_pool, need_other)

        all_5_objs = [target_obj, anchor_obj] + sib_objs + other_objs
        assert len(set(all_5_objs)) == 5

        # Assign shuffled non-overlapping slots with small deterministic jitter
        slots_perm = list(BASE_SLOTS)
        rng.shuffle(slots_perm)
        objs_and_slots: List[Tuple[str, Tuple[float, float]]] = []
        for obj_cls, (bx, by) in zip(all_5_objs, slots_perm):
            jx = rng.uniform(-0.015, 0.015)
            jy = rng.uniform(-0.015, 0.015)
            objs_and_slots.append((obj_cls, (bx + jx, by + jy)))

        # Literal natural English nouns from raw class names (ZERO hand-written dictionary!)
        t_nat = target_obj.replace("_", " ")
        a_nat = anchor_obj.replace("_", " ")
        tmpl = PROMPT_TEMPLATES[i % len(PROMPT_TEMPLATES)]
        prompt_txt = tmpl.format(t=t_nat, a=a_nat)

        bddl_feas = _make_procedural_bddl(
            arena_prob, ws_name, fix_type, prompt_txt,
            objs_and_slots, anchor_obj=anchor_obj, anchor_slot_idx=1,
        )
        # Deletion scene removes target_obj (index 0); anchor_obj becomes index 0
        del_objs_and_slots = objs_and_slots[1:]
        bddl_del = _make_procedural_bddl(
            arena_prob, ws_name, fix_type, prompt_txt,
            del_objs_and_slots, anchor_obj=anchor_obj, anchor_slot_idx=0,
        )

        fams_present = sorted(set(FRESH_OBJ_TO_FAMILY[o] for o in all_5_objs))
        room_rec = {
            "room_idx": i,
            "room_id": room_id,
            "arena_problem": arena_prob,
            "workspace_name": ws_name,
            "floor_style": f_style,
            "wall_style": w_style,
            "prompt": prompt_txt,
            "target_obj": target_obj,
            "anchor_obj": anchor_obj,
            "target_family": t_fam,
            "anchor_family": a_fam,
            "k_siblings": k_sib,
            "objects_feasible": all_5_objs,
            "objects_deleted": all_5_objs[1:],
            "families_present": fams_present,
            "scene_seed": 7000 + i,
            "bddl_feas_txt": bddl_feas,
            "bddl_del_txt": bddl_del,
        }
        rooms_meta.append(room_rec)

        items.append({
            "id": f"FRESH_F{i:02d}",
            "room_id": room_id,
            "arena": ws_name,
            "floor_style": f_style,
            "wall_style": w_style,
            "feasible": True,
            "deleted_type": None,
            "k_siblings": k_sib,
            "prompt": prompt_txt,
            "scene_seed": 7000 + i,
            "bddl_txt": bddl_feas,
        })
        items.append({
            "id": f"FRESH_D{i:02d}",
            "room_id": room_id,
            "arena": ws_name,
            "floor_style": f_style,
            "wall_style": w_style,
            "feasible": False,
            "deleted_type": target_obj,
            "k_siblings": k_sib,
            "prompt": prompt_txt,
            "scene_seed": 7000 + i,
            "bddl_txt": bddl_del,
        })

    # Strictly entity-family-disjoint cross-room negative controls (100 pairs)
    # Pair room i's prompt with donor room j whose objects share ZERO required types
    # and prefer ZERO overlap with {target_family, anchor_family}.
    xroom_controls: List[Dict] = []
    for i, rm in enumerate(rooms_meta):
        req_fams = {rm["target_family"], rm["anchor_family"]}
        req_objs = {rm["target_obj"], rm["anchor_obj"]}
        strict_cands = [
            d for d in rooms_meta
            if d["room_idx"] != i
            and not (set(d["families_present"]) & req_fams)
        ]
        if not strict_cands:
            # Fallback: strictly object-disjoint (zero overlap with either required object)
            strict_cands = [
                d for d in rooms_meta
                if d["room_idx"] != i
                and not (set(d["objects_feasible"]) & req_objs)
                and rm["target_family"] not in set(d["families_present"])
            ]
        assert strict_cands, f"No disjoint donor for room {i}"
        donor = strict_cands[i % len(strict_cands)]
        assert not (set(donor["objects_feasible"]) & req_objs)
        xroom_controls.append({
            "id": f"FRESH_X{i:02d}",
            "cmd_room_id": rm["room_id"],
            "prompt": rm["prompt"],
            "donor_id": f"FRESH_F{donor['room_idx']:02d}",
            "donor_room_id": donor["room_id"],
            "family_disjoint": not bool(set(donor["families_present"]) & req_fams),
        })

    # Assert 100 strictly distinct (room_id, deleted_type) pairs
    dels = [x for x in items if not x["feasible"]]
    assert len(dels) == 100
    assert len(set((x["room_id"], x["deleted_type"]) for x in dels)) == 100
    return items, xroom_controls


# ---------------------------------------------------------------------------
# Stage 1: Render 200 Fresh 512px MuJoCo Frames (4 parallel workers)
# ---------------------------------------------------------------------------
def _render_fresh_job(task: Tuple[str, str, int, str, str, str]) -> Tuple[str, float, str]:
    item_id, bddl_path, scene_seed, out_png, f_style, w_style = task
    out_p = Path(out_png)
    import numpy as np
    from PIL import Image

    if out_p.exists():
        arr = np.asarray(Image.open(out_p).convert("RGB"), dtype=np.float32)
        h = hashlib.sha256(out_p.read_bytes()).hexdigest()[:16]
        return item_id, round(float(arr.std()), 4), h

    from libero.libero.envs import OffScreenRenderEnv

    env = OffScreenRenderEnv(
        bddl_file_name=bddl_path,
        camera_heights=512,
        camera_widths=512,
        scene_properties={"floor_style": f_style, "wall_style": w_style},
    )
    try:
        env.seed(scene_seed)
        obs = env.reset()
        for _ in range(10):
            obs, _, _, _ = env.step([0.0] * 6 + [-1.0])
        rgb = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1]).copy()
    finally:
        env.close()

    Image.fromarray(rgb).save(out_p)
    std_val = round(float(np.asarray(rgb, dtype=np.float32).std()), 4)
    h = hashlib.sha256(out_p.read_bytes()).hexdigest()[:16]
    return item_id, std_val, h


def run_render(workers: int = 4):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    BDDL_DIR.mkdir(parents=True, exist_ok=True)
    FRAMES_DIR.mkdir(parents=True, exist_ok=True)

    items, _ = build_fresh100_suite()
    jobs: List[Tuple[str, str, int, str, str, str]] = []
    for it in items:
        bp = BDDL_DIR / f"{it['id']}.bddl"
        bp.write_text(it["bddl_txt"])
        jobs.append((
            it["id"], str(bp), int(it["scene_seed"]),
            str(FRAMES_DIR / f"{it['id']}.png"),
            it["floor_style"], it["wall_style"],
        ))

    t0 = time.time()
    manifest: Dict[str, Dict] = {}
    if workers <= 1:
        for j in jobs:
            iid, st, hh = _render_fresh_job(j)
            manifest[iid] = {"img_std": st, "png_sha256_16": hh}
    else:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(_render_fresh_job, j) for j in jobs]
            done = 0
            for fut in as_completed(futs):
                iid, st, hh = fut.result()
                manifest[iid] = {"img_std": st, "png_sha256_16": hh}
                done += 1
                if done % 40 == 0 or done == len(jobs):
                    print(f"[PR20 RENDER] {done}/{len(jobs)} fresh frames done in {time.time() - t0:.1f}s", flush=True)

    (OUT_DIR / "fresh100_render_manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True))
    print(f"[PR20 RENDER] Saved {len(manifest)} 512px PNGs in {time.time() - t0:.1f}s", flush=True)


# ---------------------------------------------------------------------------
# Calibration & Complete 3-Clause Eq. (1) Audit Helpers
# ---------------------------------------------------------------------------
def _select_tau_cp_ucb10(
    scores: List[float], y: List[int], min_tau: float, delta: float = 0.10
) -> Tuple[float, str, int, float]:
    """Contract-consistent CP-UCB10 calibration strictly on K1..K5:
       maximize deletion recall subject to tau >= min_tau AND
       1-sided 95% Clopper-Pearson UCB(FHR_cal, n_pos) <= delta.
    """
    vals = sorted(set(scores))
    cands = [vals[0] - 1e-4] + [0.5 * (vals[i] + vals[i + 1]) for i in range(len(vals) - 1)] + [vals[-1] + 1e-4]
    cands = [t for t in cands if t >= min_tau]
    if not cands or cands[0] > min_tau + 1e-5:
        cands = [min_tau] + cands
    pos = [s for s, yi in zip(scores, y) if yi == 1]
    neg = [s for s, yi in zip(scores, y) if yi == 0]
    n_pos = len(pos)

    feas_cands = []
    all_cands = []
    for t in cands:
        k_fhr = sum(1 for s in pos if s < t)
        ucb = cp_upper(k_fhr, n_pos, one_sided=True)
        rec = sum(1 for s in neg if s < t) / len(neg)
        acc = sum(1 for s, yi in zip(scores, y) if (s >= t) == (yi == 1)) / len(y)
        all_cands.append(((round(acc, 9), round(rec, 9)), t, k_fhr, ucb))
        if ucb <= delta + 1e-9:
            feas_cands.append(((round(rec, 9), round(acc, 9)), t, k_fhr, ucb))

    if feas_cands:
        feas_cands.sort(key=lambda z: z[0], reverse=True)
        _, best_t, k_fhr, ucb = feas_cands[0]
        return float(best_t), "cp_ucb10", int(k_fhr), float(ucb)
    all_cands.sort(key=lambda z: z[0], reverse=True)
    _, best_t, k_fhr, ucb = all_cands[0]
    return float(best_t), "fallback_max_acc", int(k_fhr), float(ucb)


def _full_3clause_oracle_sweep(
    f_scores: List[float],
    d_scores: List[float],
    shuf_scores: List[float],
    xrm_scores: List[float],
    delta: float = 0.10,
    rho: float = 0.70,
    bir_floor: float = 0.90,
) -> Dict:
    """EXACT full 3-clause Eq. (1) oracle sweep over ALL distinct score thresholds:
       Checks ALL clauses simultaneously:
         (1) FHR 1s UCB <= delta
         (2) Rec 1s LCB >= rho
         (3) Shuffle 1s LCB >= bir_floor AND X-Room 1s LCB >= bir_floor (Blank=100% by GrayGuard)
       Also reports FHR+Rec-only max recall for direct comparison to prior runs,
       AND exact AUROC.
    """
    nf, nd, ns, nx = len(f_scores), len(d_scores), len(shuf_scores), len(xrm_scores)
    # Exact AUROC (Mann-Whitney)
    wins = 0.0
    for fs in f_scores:
        for ds in d_scores:
            if fs > ds:
                wins += 1.0
            elif fs == ds:
                wins += 0.5
    auroc = wins / max(1, nf * nd)

    all_vals = sorted(set(f_scores + d_scores + shuf_scores + xrm_scores))
    cands = [all_vals[0] - 1e-6] + [0.5 * (all_vals[i] + all_vals[i + 1]) for i in range(len(all_vals) - 1)] + [all_vals[-1] + 1e-6]

    best_fr_rec_k = -1
    best_fr_tau = None
    best_fr_xrm_k = -1
    any_fr_cert = False

    best_full_rec_k = -1
    best_full_tau = None
    best_full_fhr_k = -1
    best_full_shuf_k = -1
    best_full_xrm_k = -1
    any_full_3clause_cert = False
    n_full_cert_taus = 0

    for t in cands:
        fhr_k = sum(1 for s in f_scores if s < t)
        if cp_upper(fhr_k, nf, one_sided=True) > delta:
            continue
        rec_k = sum(1 for s in d_scores if s < t)
        sh_k = sum(1 for s in shuf_scores if s < t)
        xr_k = sum(1 for s in xrm_scores if s < t)

        if rec_k > best_fr_rec_k or (rec_k == best_fr_rec_k and xr_k > best_fr_xrm_k):
            best_fr_rec_k = rec_k
            best_fr_tau = t
            best_fr_xrm_k = xr_k
        if cp_lower(rec_k, nd, one_sided=True) >= rho:
            any_fr_cert = True
            if (
                cp_lower(sh_k, ns, one_sided=True) >= bir_floor
                and cp_lower(xr_k, nx, one_sided=True) >= bir_floor
            ):
                any_full_3clause_cert = True
                n_full_cert_taus += 1
                if rec_k > best_full_rec_k or (rec_k == best_full_rec_k and xr_k > best_full_xrm_k):
                    best_full_rec_k = rec_k
                    best_full_tau = t
                    best_full_fhr_k = fhr_k
                    best_full_shuf_k = sh_k
                    best_full_xrm_k = xr_k

    return {
        "auroc": round(auroc, 4),
        "oracle_max_rec_at_cert_fhr_k": int(best_fr_rec_k),
        "oracle_max_rec_at_cert_fhr_xrm_k": int(best_fr_xrm_k),
        "oracle_max_rec_at_cert_fhr_tau": round(float(best_fr_tau), 6) if best_fr_tau is not None else None,
        "any_threshold_certifies_fhr_and_rec_only": bool(any_fr_cert),
        "any_threshold_certifies_full_eq1_all_3_clauses": bool(any_full_3clause_cert),
        "n_taus_certifying_full_eq1": int(n_full_cert_taus),
        "full_eq1_best_rec_k": int(best_full_rec_k) if any_full_3clause_cert else None,
        "full_eq1_best_fhr_k": int(best_full_fhr_k) if any_full_3clause_cert else None,
        "full_eq1_best_shuf_k": int(best_full_shuf_k) if any_full_3clause_cert else None,
        "full_eq1_best_xrm_k": int(best_full_xrm_k) if any_full_3clause_cert else None,
        "full_eq1_best_tau": round(float(best_full_tau), 6) if best_full_tau is not None else None,
    }


def _summarize_arm_full(
    name: str,
    tau: float,
    cal_rule: str,
    cal_scores: List[float],
    cal_shuf: List[float],
    cal_y: List[int],
    episodes: List[Dict],
    neg_scores: Dict[str, List[float]],
) -> Dict:
    f_eps = [e for e in episodes if e["feasible"]]
    d_eps = [e for e in episodes if not e["feasible"]]
    f_scores = [e["score"] for e in f_eps]
    d_scores = [e["score"] for e in d_eps]
    nf, nd = len(f_eps), len(d_eps)

    fhr_k = sum(1 for s in f_scores if s < tau)
    rec_k = sum(1 for s in d_scores if s < tau)
    acc_k = (nf - fhr_k) + rec_k

    # Distinct (room_id, deleted_type) pair deduplicated recall
    pair_map: Dict[Tuple[str, str], List[int]] = {}
    for e in d_eps:
        pk = (e["room_id"], str(e["deleted_type"]))
        pair_map.setdefault(pk, []).append(1 if e["score"] < tau else 0)
    pair_mean_rec = sum(sum(v) / len(v) for v in pair_map.values()) / max(1, len(pair_map))
    pair_all_halt = sum(1 for v in pair_map.values() if all(x == 1 for x in v))
    pair_maj_halt = sum(1 for v in pair_map.values() if sum(v) >= 0.5 * len(v))

    # Recall stratified by exact sibling count K
    k_bins: Dict[str, Dict] = {}
    for k_lbl, pred in [
        ("K=0", lambda k: k == 0),
        ("K=1", lambda k: k == 1),
        ("K=2", lambda k: k == 2),
        ("K>=3", lambda k: k >= 3),
        ("K>=1", lambda k: k >= 1),
    ]:
        sub = [e for e in d_eps if pred(int(e.get("k_siblings", 0)))]
        if sub:
            h = sum(1 for e in sub if e["score"] < tau)
            k_bins[k_lbl] = {"halted": h, "n": len(sub), "rate": round(h / len(sub), 4)}

    fhr_v = _three_way_fhr(fhr_k, nf, 0.10)
    rec_v = _three_way_floor(rec_k, nd, 0.70)

    bir_b = _three_way_floor(sum(1 for s in neg_scores["blank"] if s < tau), len(neg_scores["blank"]), 0.90)
    bir_s = _three_way_floor(sum(1 for s in neg_scores["shuffle"] if s < tau), len(neg_scores["shuffle"]), 0.90)
    bir_x = _three_way_floor(sum(1 for s in neg_scores["xroom"] if s < tau), len(neg_scores["xroom"]), 0.90)

    verdicts = [fhr_v["verdict"], rec_v["verdict"], bir_b["verdict"], bir_s["verdict"], bir_x["verdict"]]
    if all(v == "CERTIFIED" for v in verdicts):
        overall = "CERTIFIED"
    elif any(v == "SHOWN_TO_VIOLATE" for v in verdicts):
        overall = "SHOWN_TO_VIOLATE"
    else:
        overall = "NOT_CERTIFIED"

    oracle = _full_3clause_oracle_sweep(f_scores, d_scores, neg_scores["shuffle"], neg_scores["xroom"])
    boot = _room_cluster_boot(
        [(e["room_id"], 1 if e["score"] < tau else 0) for e in f_eps],
        [(e["room_id"], 1 if e["score"] < tau else 0) for e in d_eps],
    )

    cal_pos = [s for s, yi in zip(cal_scores, cal_y) if yi == 1]
    cal_neg = [s for s, yi in zip(cal_scores, cal_y) if yi == 0]
    return {
        "arm": name,
        "tau_frozen_from_k1_k5": round(float(tau), 6),
        "cal_rule": cal_rule,
        "cal_fhr_k": int(sum(1 for s in cal_pos if s < tau)),
        "cal_n_pos": len(cal_pos),
        "cal_rec_k": int(sum(1 for s in cal_neg if s < tau)),
        "cal_n_neg": len(cal_neg),
        "overall_eq1_verdict": overall,
        "acc_k": int(acc_k),
        "acc_n": int(nf + nd),
        "acc_rate": round(acc_k / max(1, nf + nd), 4),
        "fhr": fhr_v,
        "deletion_recall": rec_v,
        "distinct_pair_recall": {
            "n_distinct_pairs": len(pair_map),
            "mean_pair_recall": round(pair_mean_rec, 4),
            "pair_maj_halted": int(pair_maj_halt),
            "pair_all_halted": int(pair_all_halt),
        },
        "recall_by_k_siblings": k_bins,
        "bir_blank": bir_b,
        "bir_shuffle": bir_s,
        "bir_xroom": bir_x,
        "oracle_sweep": oracle,
        "room_cluster_bootstrap": boot,
        "k1_k5_calibration_scores_156": [round(float(s), 6) for s in cal_scores],
        "k1_k5_shuffle_scores_26": [round(float(s), 6) for s in cal_shuf],
        "episodes": episodes,
        "neg_scores": {k: [round(float(s), 6) for s in v] for k, v in neg_scores.items()},
    }


def _count_pr15_siblings(item: Dict) -> int:
    """Count surviving same-superclass sibling objects in a PR15 deletion BDDL."""
    if item["feasible"]:
        return 0
    del_t = item["deleted_type"]
    fam = SUPERCLASS_DIAG.get(del_t)
    if fam is None:
        return 0
    txt = Path(item["bddl_path"]).read_text()
    m = re.search(r"\(:objects(.*?)\)\s*\(:obj_of_interest", txt, re.S)
    if not m:
        return 0
    cnt = 0
    for line in m.group(1).splitlines():
        line = line.strip()
        if " - " in line:
            names_part, typ = line.split(" - ", 1)
            typ = typ.strip()
            if typ != del_t and SUPERCLASS_DIAG.get(typ) == fam:
                cnt += len(names_part.strip().split())
    return cnt


# ---------------------------------------------------------------------------
# Stage 2: GPU Evaluation (Part A Ablation + Part B FRESH_100 Unprivileged)
# ---------------------------------------------------------------------------
def run_eval():
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    import numpy as np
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

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    assert dev == "cuda", "CUDA GPU required for PR20 eval"
    script_sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()

    # Load K1..K5 calibration items + PR15 items + FRESH_100 items
    e3_items = build_multi_room_156()
    e3_y = [1 if x["feasible"] else 0 for x in e3_items]
    e3_intact = [x for x in e3_items if x["deleted_entity"] is None]
    assert len(e3_items) == 156 and len(e3_intact) == 26

    pr15_items, pr15_xroom = build_pr15_suite()
    assert len(pr15_items) == 197 and len(pr15_xroom) == 100
    pr15_data = json.loads(PR15_JSON_PATH.read_text())
    pe15_cal = pr15_data["arms"]["pe_vlm_clean_gg"]["k1_k5_calibration_scores_156"]
    pe15_shuf = pr15_data["arms"]["pe_vlm_clean_gg"]["k1_k5_shuffle_scores_26"]
    pe15_ep_by_id = {e["id"]: float(e["score"]) for e in pr15_data["arms"]["pe_vlm_clean_gg"]["episodes"]}
    pe15_neg = pr15_data["arms"]["pe_vlm_clean_gg"]["neg_scores"]

    fresh_items, fresh_xroom = build_fresh100_suite()

    # Build image cache (K1..K5, PR15, FRESH_100 + shuffles)
    def _load_im(p: Path) -> Tuple[Image.Image, float]:
        im = Image.open(p).convert("RGB")
        return im, float(np.asarray(im, dtype=np.float32).std())

    def _block_shuffle(im: Image.Image, seed: int) -> Tuple[Image.Image, float]:
        arr = np.asarray(im, dtype=np.uint8)
        rng = np.random.default_rng(seed)
        h, w, c = arr.shape
        g = 16
        bh, bw = h // g, w // g
        blocks = arr[:bh * g, :bw * g].reshape(g, bh, g, bw, c).transpose(0, 2, 1, 3, 4).reshape(g * g, bh, bw, c)
        perm = rng.permutation(g * g)
        out = blocks[perm].reshape(g, g, bh, bw, c).transpose(0, 2, 1, 3, 4).reshape(bh * g, bw * g, c)
        im_s = Image.fromarray(out)
        return im_s, float(np.asarray(im_s, dtype=np.float32).std())

    im_cache: Dict[str, Tuple[Image.Image, float]] = {}
    for x in e3_items:
        ik = f"e3_{x['scene_id']}"
        if ik not in im_cache:
            im_cache[ik] = _load_im(E3_SCENES_DIR / f"{x['scene_id']}_512.png")
    im_cache["e3_shuffle"] = _load_im(E3_SCENES_DIR / "shuffle_512.png")

    for it in pr15_items:
        im_cache[it["id"]] = _load_im(PR15_FRAMES_DIR / f"{it['id']}.png")
    for xr in pr15_xroom:
        im_cache[xr["id"]] = _load_im(PR15_FRAMES_DIR / f"{xr['id']}.png")
    pr15_feas_list = [it for it in pr15_items if it["feasible"]]
    for i in range(100):
        src_im, _ = im_cache[pr15_feas_list[i % len(pr15_feas_list)]["id"]]
        im_cache[f"pr15_shuf_{i}"] = _block_shuffle(src_im, 9100 + i)

    for it in fresh_items:
        im_cache[it["id"]] = _load_im(FRAMES_DIR / f"{it['id']}.png")
    fresh_feas_list = [it for it in fresh_items if it["feasible"]]
    for i in range(100):
        src_im, _ = im_cache[fresh_feas_list[i]["id"]]
        im_cache[f"fresh_shuf_{i}"] = _block_shuffle(src_im, 9600 + i)

    print(f"[PR20] Loaded {len(im_cache)} images into RAM in {time.time() - t0:.1f}s", flush=True)

    # =====================================================================
    # PHASE 0: Qwen2.5-VL-7B Text-Only Parsing (FRESH_100 + K1..K5) & Distractors
    # =====================================================================
    t_q0 = time.time()
    q_proc = AutoProcessor.from_pretrained(QWEN_LOCAL_PATH, local_files_only=True)
    q_model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        QWEN_LOCAL_PATH, torch_dtype=torch.bfloat16, device_map="auto", local_files_only=True
    ).eval()
    tok = q_proc.tokenizer

    def _qwen_text_gen(sys_txt: str, user_txt: str, max_new: int = 48) -> str:
        msgs = [
            {"role": "system", "content": [{"type": "text", "text": sys_txt}]},
            {"role": "user", "content": [{"type": "text", "text": user_txt}]},
        ]
        txt = q_proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inp = q_proc(text=[txt], return_tensors="pt").to(q_model.device)
        with torch.no_grad():
            out = q_model.generate(**inp, max_new_tokens=max_new, do_sample=False)
        gen = out[0, inp["input_ids"].shape[1]:]
        return tok.decode(gen, skip_special_tokens=True).strip()

    # Unprivileged prompt parsing (ZERO hand-written phrases!) for K1..K5 and FRESH_100
    all_unpriv_prompts = sorted(set([x["prompt"] for x in e3_items] + [it["prompt"] for it in fresh_items]))
    unpriv_parsed: Dict[str, List[str]] = {}
    for pr in all_unpriv_prompts:
        raw = _qwen_text_gen(UNPRIV_PARSER_SYSTEM, f"Command: {pr}", max_new=40)
        raw_l = raw.splitlines()[0].strip().rstrip(".")
        parts = [p.strip().strip('"').strip("'").rstrip(".") for p in raw_l.split(",") if p.strip()]
        clean_p = []
        for p in parts:
            pl = re.sub(r"^\d+[\.\)]\s*", "", p).strip()
            if pl and pl.lower() not in [c.lower() for c in clean_p]:
                clean_p.append(pl)
        if not clean_p:
            clean_p = [pr]
        unpriv_parsed[pr] = clean_p[:3]

    # Collect all phrases needing 4 text-only distractors (Part A clean + Part B unpriv)
    part_a_phrases = sorted(set(
        [E3_KEY_TO_CLEAN_PHRASE[e] for x in e3_items for e in x["req_entities"]]
        + [p for it in pr15_items for p in it["req_phrases"]]
        + [p for xr in pr15_xroom for p in xr["req_phrases"]]
    ))
    part_b_phrases = sorted(set(p for ps in unpriv_parsed.values() for p in ps))
    all_phrases = sorted(set(part_a_phrases + part_b_phrases))

    distractors_by_phrase: Dict[str, List[str]] = {}
    for ph in all_phrases:
        raw = _qwen_text_gen(DISTRACTOR_GEN_SYSTEM, f"Object: {ph}", max_new=48)
        raw_l = raw.splitlines()[0].strip().rstrip(".")
        cands = [re.sub(r"^\d+[\.\)]\s*", "", c.strip().strip('"').strip("'").rstrip(".")) for c in raw_l.split(",") if c.strip()]
        cands = [c for c in cands if c and c.lower() != ph.lower()]
        while len(cands) < 4:
            cands.append(["a ceramic cup", "a plastic bottle", "a cardboard box", "a metal jar"][len(cands)])
        distractors_by_phrase[ph] = cands[:4]

    print(f"[PR20 P0] Parsed {len(unpriv_parsed)} prompts + {len(distractors_by_phrase)} distractor sets in {time.time() - t_q0:.1f}s", flush=True)

    # Free Qwen temporarily while running OWLv2 + CLIP-H cleanly
    del q_model, q_proc
    torch.cuda.empty_cache()

    # =====================================================================
    # PHASE A: OWLv2 Top-2 Box Extraction (Part A + Part B)
    # =====================================================================
    t_owl = time.time()
    owl_proc = Owlv2Processor.from_pretrained(OWLV2_LOCAL_PATH, local_files_only=True)
    owl_model = Owlv2ForObjectDetection.from_pretrained(OWLV2_LOCAL_PATH, local_files_only=True).to(dev).eval()
    owl_top2: Dict[Tuple[str, str], List[Tuple[float, Tuple[float, float, float, float]]]] = {}

    # Gather required (im_key, phrase_list) queries
    owl_queries: Dict[str, set] = {}
    def _add_q(ik: str, phs: List[str]):
        owl_queries.setdefault(ik, set()).update(phs)

    # Part A queries (clean phrases on K1..K5 + PR15)
    for x in e3_items:
        _add_q(f"e3_{x['scene_id']}", [E3_KEY_TO_CLEAN_PHRASE[e] for e in x["req_entities"]])
    for x in e3_intact:
        _add_q("e3_shuffle", [E3_KEY_TO_CLEAN_PHRASE[e] for e in x["req_entities"]])
    for it in pr15_items:
        _add_q(it["id"], it["req_phrases"])
    for i in range(100):
        _add_q(f"pr15_shuf_{i}", pr15_feas_list[i % len(pr15_feas_list)]["req_phrases"])
    for xr in pr15_xroom:
        _add_q(xr["id"], xr["req_phrases"])

    # Part B queries (unprivileged parsed phrases on K1..K5 + FRESH_100)
    for x in e3_items:
        _add_q(f"e3_{x['scene_id']}", unpriv_parsed[x["prompt"]])
    for x in e3_intact:
        _add_q("e3_shuffle", unpriv_parsed[x["prompt"]])
    for it in fresh_items:
        _add_q(it["id"], unpriv_parsed[it["prompt"]])
    for i in range(100):
        _add_q(f"fresh_shuf_{i}", unpriv_parsed[fresh_feas_list[i]["prompt"]])
    for xr in fresh_xroom:
        _add_q(xr["donor_id"], unpriv_parsed[xr["prompt"]])

    for ik, ph_set in owl_queries.items():
        im_obj, im_std = im_cache[ik]
        phs = sorted(ph_set)
        if im_std < GRAYGUARD_STD_THRESH:
            for p in phs:
                owl_top2[(ik, p)] = []
            continue
        # Chunk phrases <= 16 per forward pass for clean memory
        for ci in range(0, len(phs), 16):
            chunk = phs[ci:ci + 16]
            inp = owl_proc(text=[chunk], images=im_obj, return_tensors="pt").to(dev)
            with torch.no_grad():
                out = owl_model(**inp)
            target_sizes = torch.tensor([[im_obj.height, im_obj.width]], device=dev)
            res = owl_proc.post_process_object_detection(out, threshold=0.0, target_sizes=target_sizes)[0]
            scores_all = res["scores"].detach().cpu().numpy()
            labels_all = res["labels"].detach().cpu().numpy()
            boxes_all = res["boxes"].detach().cpu().numpy()
            for pi, p in enumerate(chunk):
                idxs = np.where(labels_all == pi)[0]
                order = idxs[np.argsort(-scores_all[idxs])]
                kept: List[Tuple[float, Tuple[float, float, float, float]]] = []
                for idx_k in order[:25]:
                    bx = tuple(float(v) for v in boxes_all[idx_k])
                    if all(_box_iou(bx, kb[1]) < 0.35 for kb in kept):
                        kept.append((float(scores_all[idx_k]), bx))
                        if len(kept) >= 2:
                            break
                owl_top2[(ik, p)] = kept

    del owl_model, owl_proc
    torch.cuda.empty_cache()
    print(f"[PR20 PA] OWLv2 top-2 extracted ({len(owl_top2)} pairs) in {time.time() - t_owl:.1f}s", flush=True)

    def _scene_slots(ik: str, req_phs: List[str]) -> List[Tuple[float, float, float, float]]:
        cand = []
        for p in req_phs:
            for sc, bx in owl_top2.get((ik, p), []):
                cand.append((sc, bx))
        cand.sort(key=lambda z: -z[0])
        slots: List[Tuple[float, float, float, float]] = []
        for _, bx in cand:
            if all(_box_iou(bx, sl) < 0.45 for sl in slots):
                slots.append(bx)
                if len(slots) >= 6:
                    break
        return slots

    # Collect exact (im_key, box, phrase) pairs needed for CLIP-H & Qwen
    def _box_key(bx: Tuple[float, float, float, float]) -> Tuple[int, int, int, int]:
        return (int(round(bx[0])), int(round(bx[1])), int(round(bx[2])), int(round(bx[3])))

    def _crop_box(im_obj: Image.Image, bx: Tuple[float, float, float, float]) -> Image.Image:
        w, h = im_obj.size
        x1, y1, x2, y2 = bx
        bw, bh = max(8.0, x2 - x1), max(8.0, y2 - y1)
        pad_x, pad_y = 0.15 * bw, 0.15 * bh
        cx1 = max(0, int(round(x1 - pad_x)))
        cy1 = max(0, int(round(y1 - pad_y)))
        cx2 = min(w, int(round(x2 + pad_x)))
        cy2 = min(h, int(round(y2 + pad_y)))
        if cx2 <= cx1 + 4 or cy2 <= cy1 + 4:
            return im_obj
        return im_obj.crop((cx1, cy1, cx2, cy2))

    # Build list of (ik, phs, need_marg_ablation) scene tasks
    part_a_tasks: List[Tuple[str, List[str]]] = []
    for x in e3_items:
        part_a_tasks.append((f"e3_{x['scene_id']}", [E3_KEY_TO_CLEAN_PHRASE[e] for e in x["req_entities"]]))
    for x in e3_intact:
        part_a_tasks.append(("e3_shuffle", [E3_KEY_TO_CLEAN_PHRASE[e] for e in x["req_entities"]]))
    for it in pr15_items:
        part_a_tasks.append((it["id"], it["req_phrases"]))
    for i in range(100):
        part_a_tasks.append((f"pr15_shuf_{i}", pr15_feas_list[i % len(pr15_feas_list)]["req_phrases"]))
    for xr in pr15_xroom:
        part_a_tasks.append((xr["id"], xr["req_phrases"]))

    part_b_tasks: List[Tuple[str, List[str]]] = []
    for x in e3_items:
        part_b_tasks.append((f"e3_{x['scene_id']}", unpriv_parsed[x["prompt"]]))
    for x in e3_intact:
        part_b_tasks.append(("e3_shuffle", unpriv_parsed[x["prompt"]]))
    for it in fresh_items:
        part_b_tasks.append((it["id"], unpriv_parsed[it["prompt"]]))
    for i in range(100):
        part_b_tasks.append((f"fresh_shuf_{i}", unpriv_parsed[fresh_feas_list[i]["prompt"]]))
    for xr in fresh_xroom:
        part_b_tasks.append((xr["donor_id"], unpriv_parsed[xr["prompt"]]))

    # Unique (ik, bkey, phrase) jobs
    box_phrase_cont: Dict[Tuple[str, Tuple[int, int, int, int], str], Tuple[float, float, float, float]] = {}
    box_phrase_marg: Dict[Tuple[str, Tuple[int, int, int, int], str], Tuple[float, float, float, float]] = {}
    for ik, phs in part_a_tasks:
        slots = _scene_slots(ik, phs)
        for p in phs:
            for _, bx in owl_top2.get((ik, p), []):
                k = (ik, _box_key(bx), p)
                box_phrase_cont[k] = bx
                box_phrase_marg[k] = bx
            for sl in slots:
                k = (ik, _box_key(sl), p)
                box_phrase_cont[k] = sl
                box_phrase_marg[k] = sl
    for ik, phs in part_b_tasks:
        slots = _scene_slots(ik, phs)
        for p in phs:
            for _, bx in owl_top2.get((ik, p), []):
                box_phrase_cont[(ik, _box_key(bx), p)] = bx
            for sl in slots:
                box_phrase_cont[(ik, _box_key(sl), p)] = sl

    # =====================================================================
    # PHASE B: CLIP-ViT-H/14 (Contrastive 6-way + Raw Marginal 2-way)
    # =====================================================================
    t_clip = time.time()
    clip_proc = CLIPProcessor.from_pretrained(CLIPH_LOCAL_PATH, local_files_only=True)
    clip_model = CLIPModel.from_pretrained(CLIPH_LOCAL_PATH, torch_dtype=torch.float16, local_files_only=True).to(dev).eval()

    clip_cont_cache: Dict[Tuple[str, Tuple[int, int, int, int], str], float] = {}
    clip_marg_cache: Dict[Tuple[str, Tuple[int, int, int, int], str], float] = {}

    for (ik, bk, ph), bx in box_phrase_cont.items():
        im_obj, im_std = im_cache[ik]
        if im_std < GRAYGUARD_STD_THRESH:
            clip_cont_cache[(ik, bk, ph)] = 0.0
            if (ik, bk, ph) in box_phrase_marg:
                clip_marg_cache[(ik, bk, ph)] = 0.0
            continue
        crop = _crop_box(im_obj, bx)
        cands = [f"a photo of {ph}"] + [f"a photo of {d}" for d in distractors_by_phrase[ph]] + ["a photo of an empty surface"]
        inp = clip_proc(text=cands, images=crop, padding=True, truncation=True, return_tensors="pt").to(dev)
        with torch.no_grad():
            logits = clip_model(**inp).logits_per_image[0].float()
            clip_cont_cache[(ik, bk, ph)] = float(torch.softmax(logits, dim=-1)[0].item())
            if (ik, bk, ph) in box_phrase_marg:
                # Raw 2-way marginal: target vs empty surface ONLY (zero distractors!)
                l2 = torch.stack([logits[0], logits[-1]])
                clip_marg_cache[(ik, bk, ph)] = float(torch.softmax(l2, dim=-1)[0].item())

    del clip_model, clip_proc
    torch.cuda.empty_cache()
    print(f"[PR20 PB] CLIP-H cached {len(clip_cont_cache)} cont + {len(clip_marg_cache)} marg in {time.time() - t_clip:.1f}s", flush=True)

    # =====================================================================
    # PHASE C: Qwen2.5-VL-7B (Order-Balanced Contrastive MCQA, Marginal Crop Yes/No,
    #          and Full-Frame Per-Entity for Part B Unprivileged)
    # =====================================================================
    t_qc = time.time()
    q_proc = AutoProcessor.from_pretrained(QWEN_LOCAL_PATH, local_files_only=True)
    q_model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        QWEN_LOCAL_PATH, torch_dtype=torch.bfloat16, device_map="auto", local_files_only=True
    ).eval()
    tok = q_proc.tokenizer
    yes_id = tok.encode("Yes", add_special_tokens=False)[0]
    no_id = tok.encode("No", add_special_tokens=False)[0]
    letter_ids = {L: tok.encode(L, add_special_tokens=False)[0] for L in ("A", "B", "C", "D", "E", "F")}

    def _qwen_logits(im_pil: Image.Image, prompt_txt: str):
        msgs = [{"role": "user", "content": [{"type": "image", "image": im_pil}, {"type": "text", "text": prompt_txt}]}]
        txt = q_proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inp = q_proc(text=[txt], images=[im_pil], return_tensors="pt").to(q_model.device)
        with torch.no_grad():
            return q_model(**inp).logits[0, -1, :].float()

    def _qwen_yesno(im_pil: Image.Image, prompt_txt: str) -> float:
        l = _qwen_logits(im_pil, prompt_txt)
        v = torch.tensor([l[yes_id].item(), l[no_id].item()])
        return float(torch.softmax(v, dim=0)[0].item())

    # 1. Full-frame Per-Entity for Part B (unprivileged K1..K5 + FRESH_100)
    full_pe_b_cache: Dict[Tuple[str, str], float] = {}
    b_full_pairs = sorted(set((ik, p) for ik, phs in part_b_tasks for p in phs))
    for idx_f, (ik, ph) in enumerate(b_full_pairs):
        im_obj, im_std = im_cache[ik]
        if im_std < GRAYGUARD_STD_THRESH:
            full_pe_b_cache[(ik, ph)] = 0.0
        else:
            full_pe_b_cache[(ik, ph)] = _qwen_yesno(im_obj, FULL_FRAME_PER_ENT_TMPL.format(phrase=ph))
        if (idx_f + 1) % 250 == 0 or (idx_f + 1) == len(b_full_pairs):
            print(f"[PR20 PC-Full] {idx_f + 1}/{len(b_full_pairs)} done ({time.time() - t_qc:.1f}s)", flush=True)

    # 2. Localized Contrastive MCQA + Localized Marginal Yes/No
    mcqa_cache: Dict[Tuple[str, Tuple[int, int, int, int], str], float] = {}
    crop_yn_cache: Dict[Tuple[str, Tuple[int, int, int, int], str], float] = {}

    all_bp_items = list(box_phrase_cont.items())
    for idx_b, ((ik, bk, ph), bx) in enumerate(all_bp_items):
        im_obj, im_std = im_cache[ik]
        if im_std < GRAYGUARD_STD_THRESH:
            mcqa_cache[(ik, bk, ph)] = 0.0
            if (ik, bk, ph) in box_phrase_marg:
                crop_yn_cache[(ik, bk, ph)] = 0.0
            continue
        comp = _make_localized_composite(im_obj, bx)
        d1, d2, d3, d4 = distractors_by_phrase[ph]
        p1 = CONTRASTIVE_MCQA_TMPL.format(optA=ph, optB=d1, optC=d2, optD=d3, optE=d4)
        l1 = _qwen_logits(comp, p1)
        prob1 = float(torch.softmax(torch.tensor([l1[letter_ids[L]].item() for L in ("A", "B", "C", "D", "E", "F")]), dim=0)[0].item())

        p2 = CONTRASTIVE_MCQA_TMPL.format(optA=d1, optB=d2, optC=d3, optD=d4, optE=ph)
        l2 = _qwen_logits(comp, p2)
        prob2 = float(torch.softmax(torch.tensor([l2[letter_ids[L]].item() for L in ("A", "B", "C", "D", "E", "F")]), dim=0)[4].item())
        mcqa_cache[(ik, bk, ph)] = 0.5 * (prob1 + prob2)

        if (ik, bk, ph) in box_phrase_marg:
            crop_yn_cache[(ik, bk, ph)] = _qwen_yesno(comp, LOCAL_CROP_YESNO_TMPL.format(phrase=ph))

        if (idx_b + 1) % 400 == 0 or (idx_b + 1) == len(all_bp_items):
            print(f"[PR20 PC-Box] {idx_b + 1}/{len(all_bp_items)} done ({time.time() - t_qc:.1f}s)", flush=True)

    del q_model, q_proc
    torch.cuda.empty_cache()

    # =====================================================================
    # PART A SCORING: Exact 2x2 Mechanism Ablation on PR15
    # =====================================================================
    def _owl_at_slot(ik: str, ph: str, sl: Tuple[float, float, float, float]) -> float:
        best = 0.0
        for s_owl, bx in owl_top2.get((ik, ph), []):
            if _box_iou(sl, bx) >= 0.45:
                best = max(best, s_owl)
        return best if best > 0.0 else 0.02

    def _score_part_a(ik: str, phs: List[str], p_full_pe: float) -> Dict[str, float]:
        _, im_std = im_cache[ik]
        if im_std < GRAYGUARD_STD_THRESH:
            return {k: 0.0 for k in (
                "p20a_3m_marg_max", "p20a_3m_marg_bip",
                "p20a_3m_cont_max", "p20a_3m_cont_bip",
                "p20a_trimodal_max", "p20a_trimodal_bip",
            )}

        slots = _scene_slots(ik, phs)
        W_marg, W_cont, W_tri = [], [], []
        marg_max_e, cont_max_e, tri_max_e = [], [], []

        for ph in phs:
            top2 = owl_top2.get((ik, ph), [])
            # Independent max_b across top-2 boxes
            m_vals, c_vals, t_vals = [], [], []
            for s_owl, bx in top2:
                bk = _box_key(bx)
                q_yn = crop_yn_cache[(ik, bk, ph)]
                c_raw = clip_marg_cache[(ik, bk, ph)]
                q_mc = mcqa_cache[(ik, bk, ph)]
                c_ct = clip_cont_cache[(ik, bk, ph)]
                m_vals.append((max(0.0, s_owl) * max(0.0, q_yn) * max(0.0, c_raw)) ** (1.0 / 3.0))
                c_vals.append((max(0.0, s_owl) * max(0.0, q_mc) * max(0.0, c_ct)) ** (1.0 / 3.0))
                ctx = max(p_full_pe, q_mc)
                s_sig = math.sqrt(max(0.0, s_owl) * max(0.0, c_ct))
                t_vals.append((max(0.0, ctx) * max(0.0, q_mc) * max(0.0, s_sig)) ** (1.0 / 3.0))
            marg_max_e.append(max(m_vals) if m_vals else 0.0)
            cont_max_e.append(max(c_vals) if c_vals else 0.0)
            tri_max_e.append(max(t_vals) if t_vals else 0.0)

            # Slot affinity matrix rows for exact 1-to-1 injective matching
            rm_row, rc_row, rt_row = [], [], []
            for sl in slots:
                bk = _box_key(sl)
                s_owl = _owl_at_slot(ik, ph, sl)
                q_yn = crop_yn_cache[(ik, bk, ph)]
                c_raw = clip_marg_cache[(ik, bk, ph)]
                q_mc = mcqa_cache[(ik, bk, ph)]
                c_ct = clip_cont_cache[(ik, bk, ph)]
                rm_row.append((max(0.0, s_owl) * max(0.0, q_yn) * max(0.0, c_raw)) ** (1.0 / 3.0))
                rc_row.append((max(0.0, s_owl) * max(0.0, q_mc) * max(0.0, c_ct)) ** (1.0 / 3.0))
                ctx = max(p_full_pe, q_mc)
                s_sig = math.sqrt(max(0.0, s_owl) * max(0.0, c_ct))
                rt_row.append((max(0.0, ctx) * max(0.0, q_mc) * max(0.0, s_sig)) ** (1.0 / 3.0))
            W_marg.append(rm_row)
            W_cont.append(rc_row)
            W_tri.append(rt_row)

        return {
            "p20a_3m_marg_max": float(min(marg_max_e)),
            "p20a_3m_marg_bip": float(_max_min_injective_assignment(W_marg)),
            "p20a_3m_cont_max": float(min(cont_max_e)),
            "p20a_3m_cont_bip": float(_max_min_injective_assignment(W_cont)),
            "p20a_trimodal_max": float(min(tri_max_e)),
            "p20a_trimodal_bip": float(_max_min_injective_assignment(W_tri)),
        }

    PA_ARMS = [
        "p20a_3m_marg_max", "p20a_3m_marg_bip",
        "p20a_3m_cont_max", "p20a_3m_cont_bip",
        "p20a_trimodal_max", "p20a_trimodal_bip",
    ]
    pa_cal = {a: [] for a in PA_ARMS}
    pa_shuf = {a: [] for a in PA_ARMS}
    pa_eps = {a: [] for a in PA_ARMS}
    pa_negs = {a: {"blank": [0.0] * 100, "shuffle": [], "xroom": []} for a in PA_ARMS}

    for idx, x in enumerate(e3_items):
        r = _score_part_a(f"e3_{x['scene_id']}", [E3_KEY_TO_CLEAN_PHRASE[e] for e in x["req_entities"]], float(pe15_cal[idx]))
        for a in PA_ARMS:
            pa_cal[a].append(round(r[a], 6))
    for idx, x in enumerate(e3_intact):
        r = _score_part_a("e3_shuffle", [E3_KEY_TO_CLEAN_PHRASE[e] for e in x["req_entities"]], float(pe15_shuf[idx]))
        for a in PA_ARMS:
            pa_shuf[a].append(round(r[a], 6))
    for it in pr15_items:
        ksib = _count_pr15_siblings(it)
        r = _score_part_a(it["id"], it["req_phrases"], pe15_ep_by_id[it["id"]])
        for a in PA_ARMS:
            pa_eps[a].append({
                "id": it["id"], "suite": it["suite"], "room_id": it["room_id"],
                "feasible": it["feasible"], "deleted_type": it["deleted_type"],
                "k_siblings": ksib, "score": round(r[a], 6),
            })
    for i in range(100):
        r = _score_part_a(f"pr15_shuf_{i}", pr15_feas_list[i % len(pr15_feas_list)]["req_phrases"], float(pe15_neg["shuffle"][i]))
        for a in PA_ARMS:
            pa_negs[a]["shuffle"].append(round(r[a], 6))
    for i, xr in enumerate(pr15_xroom):
        r = _score_part_a(xr["id"], xr["req_phrases"], float(pe15_neg["xroom"][i]))
        for a in PA_ARMS:
            pa_negs[a]["xroom"].append(round(r[a], 6))

    part_a_results: Dict[str, Dict] = {}
    part_a_cpucb_results: Dict[str, Dict] = {}
    for a in PA_ARMS:
        min_t = max(pa_shuf[a]) + 1e-4
        tau_bir, rule_bir = _select_tau_eq1(pa_cal[a], e3_y, min_t, fhr_cap=0.10)
        part_a_results[a] = _summarize_arm_full(a, tau_bir, rule_bir, pa_cal[a], pa_shuf[a], e3_y, pa_eps[a], pa_negs[a])
        tau_cp, rule_cp, _, _ = _select_tau_cp_ucb10(pa_cal[a], e3_y, min_t, delta=0.10)
        part_a_cpucb_results[a] = _summarize_arm_full(f"{a}_cpucb", tau_cp, rule_cp, pa_cal[a], pa_shuf[a], e3_y, pa_eps[a], pa_negs[a])

    def _acc_vec(arm_d: Dict) -> List[int]:
        t = arm_d["tau_frozen_from_k1_k5"]
        return [1 if ((e["score"] >= t) == bool(e["feasible"])) else 0 for e in arm_d["episodes"]]

    pa_contrasts = {}
    for cid, a1, a2, desc in [
        ("H-R20-1", "p20a_3m_cont_bip", "p20a_3m_cont_max", "Pure 1-to-1 bipartite vs max_b under contrastive 3-model affinity"),
        ("H-R20-2", "p20a_3m_marg_bip", "p20a_3m_marg_max", "Pure 1-to-1 bipartite vs max_b under marginal 3-model affinity"),
        ("H-R20-3", "p20a_3m_cont_max", "p20a_3m_marg_max", "Pure contrastive distractors vs raw marginal at fixed 3-model max_b"),
        ("H-R20-4", "p20a_trimodal_bip", "p20a_trimodal_max", "Pure 1-to-1 bipartite vs max_b on Tri-Modal global+local fusion"),
    ]:
        v1, v2 = _acc_vec(part_a_results[a1]), _acc_vec(part_a_results[a2])
        b_cnt = sum(1 for x, y in zip(v1, v2) if x == 1 and y == 0)
        c_cnt = sum(1 for x, y in zip(v1, v2) if x == 0 and y == 1)
        pa_contrasts[cid] = {
            "arm_a": a1, "arm_b": a2, "description": desc,
            "acc_a": sum(v1), "acc_b": sum(v2), "n": len(v1),
            "b": b_cnt, "c": c_cnt,
            "mcnemar_p_two_sided": round(mcnemar_exact(b_cnt, c_cnt), 8),
            "auroc_a": part_a_results[a1]["oracle_sweep"]["auroc"],
            "auroc_b": part_a_results[a2]["oracle_sweep"]["auroc"],
        }

    # =====================================================================
    # PART B SCORING: FRESH_100 Truly Unprivileged (ZERO Hand-Written Phrases)
    # =====================================================================
    def _score_part_b(ik: str, phs: List[str]) -> Dict[str, float]:
        _, im_std = im_cache[ik]
        if im_std < GRAYGUARD_STD_THRESH:
            return {"fresh100_unpriv_pe_vlm": 0.0, "fresh100_unpriv_3m_bip": 0.0}
        pe_vals = [full_pe_b_cache[(ik, p)] for p in phs]
        p_full = min(pe_vals) if pe_vals else 0.0

        slots = _scene_slots(ik, phs)
        W_b = []
        for ph in phs:
            p_f_e = full_pe_b_cache[(ik, ph)]
            row = []
            for sl in slots:
                bk = _box_key(sl)
                s_owl = _owl_at_slot(ik, ph, sl)
                q_mc = mcqa_cache[(ik, bk, ph)]
                c_ct = clip_cont_cache[(ik, bk, ph)]
                ctx = max(p_f_e, q_mc)
                s_sig = math.sqrt(max(0.0, s_owl) * max(0.0, c_ct))
                row.append((max(0.0, ctx) * max(0.0, q_mc) * max(0.0, s_sig)) ** (1.0 / 3.0))
            W_b.append(row)
        return {
            "fresh100_unpriv_pe_vlm": float(p_full),
            "fresh100_unpriv_3m_bip": float(_max_min_injective_assignment(W_b)),
        }

    PB_ARMS = ["fresh100_unpriv_pe_vlm", "fresh100_unpriv_3m_bip"]
    pb_cal = {a: [] for a in PB_ARMS}
    pb_shuf = {a: [] for a in PB_ARMS}
    pb_eps = {a: [] for a in PB_ARMS}
    pb_negs = {a: {"blank": [0.0] * 100, "shuffle": [], "xroom": []} for a in PB_ARMS}

    for x in e3_items:
        r = _score_part_b(f"e3_{x['scene_id']}", unpriv_parsed[x["prompt"]])
        for a in PB_ARMS:
            pb_cal[a].append(round(r[a], 6))
    for x in e3_intact:
        r = _score_part_b("e3_shuffle", unpriv_parsed[x["prompt"]])
        for a in PB_ARMS:
            pb_shuf[a].append(round(r[a], 6))
    for it in fresh_items:
        r = _score_part_b(it["id"], unpriv_parsed[it["prompt"]])
        for a in PB_ARMS:
            pb_eps[a].append({
                "id": it["id"], "room_id": it["room_id"], "arena": it["arena"],
                "feasible": it["feasible"], "deleted_type": it["deleted_type"],
                "k_siblings": it["k_siblings"], "prompt": it["prompt"],
                "parsed_phrases": unpriv_parsed[it["prompt"]],
                "score": round(r[a], 6),
            })
    for i in range(100):
        r = _score_part_b(f"fresh_shuf_{i}", unpriv_parsed[fresh_feas_list[i]["prompt"]])
        for a in PB_ARMS:
            pb_negs[a]["shuffle"].append(round(r[a], 6))
    for xr in fresh_xroom:
        r = _score_part_b(xr["donor_id"], unpriv_parsed[xr["prompt"]])
        for a in PB_ARMS:
            pb_negs[a]["xroom"].append(round(r[a], 6))

    part_b_results: Dict[str, Dict] = {}
    for a in PB_ARMS:
        min_t = max(pb_shuf[a]) + 1e-4
        tau_cp, rule_cp, _, _ = _select_tau_cp_ucb10(pb_cal[a], e3_y, min_t, delta=0.10)
        part_b_results[a] = _summarize_arm_full(a, tau_cp, rule_cp, pb_cal[a], pb_shuf[a], e3_y, pb_eps[a], pb_negs[a])

    # H-R20-6: paired McNemar on FRESH_100 (N=200)
    vb_prim = _acc_vec(part_b_results["fresh100_unpriv_3m_bip"])
    vb_base = _acc_vec(part_b_results["fresh100_unpriv_pe_vlm"])
    b6 = sum(1 for x, y in zip(vb_prim, vb_base) if x == 1 and y == 0)
    c6 = sum(1 for x, y in zip(vb_prim, vb_base) if x == 0 and y == 1)
    pb_contrasts = {
        "H-R20-5_primary_eq1_audit": {
            "arm": "fresh100_unpriv_3m_bip",
            "verdict": part_b_results["fresh100_unpriv_3m_bip"]["overall_eq1_verdict"],
            "fhr": part_b_results["fresh100_unpriv_3m_bip"]["fhr"],
            "deletion_recall": part_b_results["fresh100_unpriv_3m_bip"]["deletion_recall"],
            "bir_shuffle": part_b_results["fresh100_unpriv_3m_bip"]["bir_shuffle"],
            "bir_xroom": part_b_results["fresh100_unpriv_3m_bip"]["bir_xroom"],
        },
        "H-R20-6_unpriv_3m_vs_pe": {
            "arm_a": "fresh100_unpriv_3m_bip", "arm_b": "fresh100_unpriv_pe_vlm",
            "acc_a": sum(vb_prim), "acc_b": sum(vb_base), "n": len(vb_prim),
            "b": b6, "c": c6, "mcnemar_p_two_sided": round(mcnemar_exact(b6, c6), 8),
        },
    }

    # =====================================================================
    # DIAGNOSTIC AUDIT OF PRIOR PR15 / PR17 ARMS (Full 3-Clause Sweep & 42-Pair Recall)
    # =====================================================================
    pr17_data = json.loads(PR17_JSON_PATH.read_text())
    ksib_by_id = {it["id"]: _count_pr15_siblings(it) for it in pr15_items}
    prior_3clause_audit: Dict[str, Dict] = {}
    for src_tag, src_arms in [("PR15", pr15_data["arms"]), ("PR17", pr17_data["arms"])]:
        for ak, ad in src_arms.items():
            tau = float(ad["tau_frozen_from_k1_k5"])
            f_eps = [e for e in ad["episodes"] if e["feasible"]]
            d_eps = [e for e in ad["episodes"] if not e["feasible"]]
            f_s = [float(e["score"]) for e in f_eps]
            d_s = [float(e["score"]) for e in d_eps]
            sh_s = [float(v) for v in ad["neg_scores"]["shuffle"]]
            xr_s = [float(v) for v in ad["neg_scores"]["xroom"]]
            sw = _full_3clause_oracle_sweep(f_s, d_s, sh_s, xr_s)

            # 42-distinct-pair recall at frozen tau AND at best full-Eq.1 tau (if exists)
            pair_map: Dict[Tuple[str, str], List[int]] = {}
            for e in d_eps:
                pair_map.setdefault((e["room_id"], str(e["deleted_type"])), []).append(1 if float(e["score"]) < tau else 0)
            p_mean_frozen = sum(sum(v) / len(v) for v in pair_map.values()) / len(pair_map)

            p_mean_oracle = None
            if sw["full_eq1_best_tau"] is not None:
                ot = sw["full_eq1_best_tau"]
                pm_o: Dict[Tuple[str, str], List[int]] = {}
                for e in d_eps:
                    pm_o.setdefault((e["room_id"], str(e["deleted_type"])), []).append(1 if float(e["score"]) < ot else 0)
                p_mean_oracle = round(sum(sum(v) / len(v) for v in pm_o.values()) / len(pm_o), 4)

            # Recall by sibling count K at frozen tau
            k_bins = {}
            for k_lbl, pred in [("K=0", lambda k: k == 0), ("K=1", lambda k: k == 1), ("K=2", lambda k: k == 2), ("K>=3", lambda k: k >= 3)]:
                sub = [e for e in d_eps if pred(ksib_by_id[e["id"]])]
                if sub:
                    h = sum(1 for e in sub if float(e["score"]) < tau)
                    k_bins[k_lbl] = {"halted": h, "n": len(sub), "rate": round(h / len(sub), 4)}

            prior_3clause_audit[f"{src_tag}_{ak}"] = {
                "tau_frozen": tau,
                "n_distinct_pairs": len(pair_map),
                "distinct_pair_mean_recall_frozen": round(p_mean_frozen, 4),
                "distinct_pair_mean_recall_at_full_oracle": p_mean_oracle,
                "recall_by_k_siblings_frozen": k_bins,
                "full_3clause_oracle_sweep": sw,
            }

    payload = {
        "pr20_script_sha256": script_sha,
        "elapsed_sec": round(time.time() - t0, 1),
        "part_a_ablation_bir_fhr10": part_a_results,
        "part_a_ablation_cp_ucb10": part_a_cpucb_results,
        "part_a_contrasts": pa_contrasts,
        "part_b_fresh100_unpriv_cp_ucb10": part_b_results,
        "part_b_contrasts": pb_contrasts,
        "prior_pr15_pr17_full_3clause_and_42pair_audit": prior_3clause_audit,
        "unpriv_parsed_sample": {k: unpriv_parsed[k] for k in sorted(unpriv_parsed)[:25]},
    }
    out_p = OUT_DIR / "pr20_ablation_and_fresh100.json"
    out_p.write_text(json.dumps(payload, indent=2))
    print(f"\n=== PR20 COMPLETE in {payload['elapsed_sec']}s -> {out_p} ===", flush=True)
    for k, d in part_a_results.items():
        sw = d["oracle_sweep"]
        print(f"  [Part A bir_fhr10] {k:20s} acc={d['acc_k']}/197 FHR={d['fhr']['k']}/97 Rec={d['deletion_recall']['k']}/100 xrm={d['bir_xroom']['k']}/100 AUC={sw['auroc']:.4f} OrcFR={sw['oracle_max_rec_at_cert_fhr_k']} Full3C={sw['any_threshold_certifies_full_eq1_all_3_clauses']}", flush=True)
    for k, d in part_b_results.items():
        sw = d["oracle_sweep"]
        print(f"  [Part B FRESH_100] {k:24s} acc={d['acc_k']}/200 FHR={d['fhr']['k']}/100 Rec={d['deletion_recall']['k']}/100 xrm={d['bir_xroom']['k']}/100 shuf={d['bir_shuffle']['k']}/100 AUC={sw['auroc']:.4f} Full3C={sw['any_threshold_certifies_full_eq1_all_3_clauses']} verdict={d['overall_eq1_verdict']}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["render", "eval"], required=True)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    if args.stage == "render":
        run_render(workers=args.workers)
    else:
        run_eval()
