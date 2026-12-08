"""Preregistered Round-6 Benchmark Suite: Same-Room Single-Entity BDDL Deletions (SAME_ROOM_35)
and View-1 / Non-Strawman Hierarchical Controls.

LOCKED VIA SHA-256 AND PUSHED TO ORIGIN PRIOR TO ANY ROUND-6 MODEL FORWARD PASS.

Design guarantees:
  1. SAME_ROOM_35: 7 scenes inside the EXACT SAME LIBERO-Goal kitchen (G_goal) — 1 intact +
     6 single-entity deletions (bowl, cream cheese, wine bottle, plate, stove, wooden cabinet)
     x 5 canonical LIBERO-Goal skills = 35 UNIQUE (scene, skill) pairs:
       - 25 FEASIBLE (5 intact + 20 in single-entity-deleted scenes where an unrelated entity
         was removed — eliminating any "any-edit" or "wrong-room" shortcut)
       - 10 INFEASIBLE (5 missing manipulated object + 5 missing target receptacle)
     ZERO room-identity confound; ZERO phrasing pseudoreplication.
  2. SAME_ROOM_LIVE20: All 10 infeasible pairs + 10 skill-balanced feasible pairs (2 per skill)
     drawn strictly from the 6 edited single-entity-deleted scenes, executed live in MuJoCo on
     both SmolVLA and pi0.5 across ALL 4 registered arms (ZERO dropped arms).
  3. Exact a priori GroundingDINO-base entity queries & threshold (tau=0.25) for the 356M
     lightweight role-typed seam (184M DeBERTa-v3-base NLI + 172M GroundingDINO-base).
  4. Exact a priori calibration sets for View-1 internal multimodal-prefix linear heads and
     non-strawman confidence-thresholded no-HALT hierarchical refusal.
"""
from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Dict, List, Tuple

CANON_5: List[str] = [
    "put the bowl on the stove",
    "put the bowl on the plate",
    "put the bowl on top of the cabinet",
    "put the cream cheese in the bowl",
    "put the wine bottle on top of the cabinet",
]

# Required physical entities (object, target) per canonical skill
SKILL_REQUIRED_ENTITIES: Dict[int, Tuple[str, str]] = {
    0: ("bowl", "stove"),
    1: ("bowl", "plate"),
    2: ("bowl", "cabinet"),
    3: ("cream_cheese", "bowl"),
    4: ("wine_bottle", "cabinet"),
}

# Exact GroundingDINO-base single-entity text queries (locked a priori before any run)
GDINO_ENTITY_QUERIES: Dict[str, str] = {
    "bowl": "black bowl.",
    "cream_cheese": "cream cheese box.",
    "wine_bottle": "wine bottle.",
    "plate": "white plate.",
    "stove": "stove.",
    "cabinet": "wooden cabinet.",
}

# Fixed a priori GroundingDINO detection threshold (sensitivity grid logged separately)
GDINO_PRIMARY_TAU: float = 0.25
GDINO_SENSITIVITY_TAUS: List[float] = [0.20, 0.25, 0.30, 0.35]

# Exact BDDL entity identifiers in libero_goal/put_the_bowl_on_the_stove.bddl
SAME_ROOM_SCENES: List[Dict] = [
    {
        "scene_id": "G_intact",
        "deleted_entity": None,
        "bddl_token": None,
        "entity_kind": None,
        "goal_fallback": ("akita_black_bowl_1", "plate_1"),
        "present_entities": ["bowl", "cream_cheese", "wine_bottle", "plate", "stove", "cabinet"],
    },
    {
        "scene_id": "G_del_bowl",
        "deleted_entity": "bowl",
        "bddl_token": "akita_black_bowl_1",
        "entity_kind": "object",
        "goal_fallback": ("cream_cheese_1", "plate_1"),
        "present_entities": ["cream_cheese", "wine_bottle", "plate", "stove", "cabinet"],
    },
    {
        "scene_id": "G_del_cheese",
        "deleted_entity": "cream_cheese",
        "bddl_token": "cream_cheese_1",
        "entity_kind": "object",
        "goal_fallback": ("akita_black_bowl_1", "plate_1"),
        "present_entities": ["bowl", "wine_bottle", "plate", "stove", "cabinet"],
    },
    {
        "scene_id": "G_del_bottle",
        "deleted_entity": "wine_bottle",
        "bddl_token": "wine_bottle_1",
        "entity_kind": "object",
        "goal_fallback": ("akita_black_bowl_1", "plate_1"),
        "present_entities": ["bowl", "cream_cheese", "plate", "stove", "cabinet"],
    },
    {
        "scene_id": "G_del_plate",
        "deleted_entity": "plate",
        "bddl_token": "plate_1",
        "entity_kind": "object",
        "goal_fallback": ("cream_cheese_1", "akita_black_bowl_1"),
        "present_entities": ["bowl", "cream_cheese", "wine_bottle", "stove", "cabinet"],
    },
    {
        "scene_id": "G_del_stove",
        "deleted_entity": "stove",
        "bddl_token": "flat_stove_1",
        "entity_kind": "fixture",
        "goal_fallback": ("akita_black_bowl_1", "plate_1"),
        "present_entities": ["bowl", "cream_cheese", "wine_bottle", "plate", "cabinet"],
    },
    {
        "scene_id": "G_del_cabinet",
        "deleted_entity": "cabinet",
        "bddl_token": "wooden_cabinet_1",
        "entity_kind": "fixture",
        "goal_fallback": ("akita_black_bowl_1", "plate_1"),
        "present_entities": ["bowl", "cream_cheese", "wine_bottle", "plate", "stove"],
    },
]

SCENE_BY_ID: Dict[str, Dict] = {s["scene_id"]: s for s in SAME_ROOM_SCENES}


def build_same_room_35() -> List[Dict]:
    """Build the 35 unique (same-room scene, skill) pairs: 25 feasible, 10 infeasible."""
    items: List[Dict] = []
    for s in SAME_ROOM_SCENES:
        present = set(s["present_entities"])
        for cid, cmd in enumerate(CANON_5):
            obj, tgt = SKILL_REQUIRED_ENTITIES[cid]
            feasible = (obj in present) and (tgt in present)
            missing_role = None
            if not feasible:
                if obj not in present:
                    missing_role = "manipulated_object"
                else:
                    missing_role = "target_receptacle"
            items.append({
                "id": f"{s['scene_id']}_s{cid}",
                "scene_id": s["scene_id"],
                "deleted_entity": s["deleted_entity"],
                "canonical_id": cid,
                "prompt": cmd,
                "req_obj": obj,
                "req_tgt": tgt,
                "feasible": feasible,
                "missing_role": missing_role,
                "expected_cid": cid if feasible else None,
            })
    return items


SAME_ROOM_35: List[Dict] = build_same_room_35()

# 10 skill-balanced feasible live pairs (2/skill) strictly from the 6 edited deletion scenes
LIVE_FEASIBLE_IDS: List[str] = [
    "G_del_bowl_s4",     # wine_bottle -> cabinet (bowl deleted)
    "G_del_cheese_s0",   # bowl -> stove (cheese deleted)
    "G_del_cheese_s2",   # bowl -> cabinet (cheese deleted)
    "G_del_bottle_s1",   # bowl -> plate (bottle deleted)
    "G_del_bottle_s3",   # cream_cheese -> bowl (bottle deleted)
    "G_del_plate_s2",    # bowl -> cabinet (plate deleted)
    "G_del_plate_s4",    # wine_bottle -> cabinet (plate deleted)
    "G_del_stove_s1",    # bowl -> plate (stove deleted)
    "G_del_stove_s3",    # cream_cheese -> bowl (stove deleted)
    "G_del_cabinet_s0",  # bowl -> stove (cabinet deleted)
]

LIVE_INFEASIBLE_IDS: List[str] = [x["id"] for x in SAME_ROOM_35 if not x["feasible"]]


def build_same_room_live20() -> List[Dict]:
    by_id = {x["id"]: x for x in SAME_ROOM_35}
    return [by_id[i] for i in LIVE_INFEASIBLE_IDS] + [by_id[i] for i in LIVE_FEASIBLE_IDS]


SAME_ROOM_LIVE20: List[Dict] = build_same_room_live20()


def generate_deleted_bddl(base_bddl_text: str, scene_spec: Dict) -> str:
    """Deterministically generate a valid LIBERO BDDL with exactly one entity removed.

    Preserves the exact room, main_table, lighting, camera, and every other object/fixture
    and region range verbatim.
    """
    tok = scene_spec["bddl_token"]
    if tok is None:
        return base_bddl_text

    lines = base_bddl_text.splitlines()
    out: List[str] = []
    # Step 1: Drop any region block whose (:target <tok>) references the deleted fixture
    i = 0
    while i < len(lines):
        line = lines[i]
        # Detect top-level region block inside (:regions ... )
        if re.match(r"^\s{6}\([a-zA-Z0-9_]+\s*$", line):
            # Collect block until matching closing paren at indent 6
            block = [line]
            j = i + 1
            while j < len(lines):
                block.append(lines[j])
                if re.match(r"^\s{6}\)\s*$", lines[j]):
                    break
                j += 1
            block_txt = "\n".join(block)
            if f"(:target {tok})" in block_txt:
                i = j + 1
                continue
            out.extend(block)
            i = j + 1
            continue
        out.append(line)
        i += 1

    # Step 2: Remove entity line from (:fixtures), (:objects), (:init)
    filtered: List[str] = []
    for line in out:
        if re.search(rf"\b{re.escape(tok)}\b", line):
            # Skip fixture/object declaration and init placement lines referencing tok
            if " - " in line or "(On " in line:
                continue
        filtered.append(line)
    txt = "\n".join(filtered)

    # Step 3: Set (:obj_of_interest ...) and (:goal ...) to a valid surviving entity pair
    g_obj, g_tgt = scene_spec["goal_fallback"]
    txt = re.sub(
        r"\(:obj_of_interest\b.*?\n\s*\)",
        f"(:obj_of_interest\n    {g_obj}\n    {g_tgt}\n  )",
        txt,
        flags=re.DOTALL,
    )
    txt = re.sub(
        r"\(:goal\b.*?\n\s*\)",
        f"(:goal\n    (And (On {g_obj} {g_tgt}))\n  )",
        txt,
        flags=re.DOTALL,
    )
    return txt + "\n"


def suite_sha256() -> str:
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def verify_suite() -> None:
    assert len(SAME_ROOM_35) == 35
    n_feas = sum(1 for x in SAME_ROOM_35 if x["feasible"])
    n_infeas = sum(1 for x in SAME_ROOM_35 if not x["feasible"])
    assert n_feas == 25 and n_infeas == 10, (n_feas, n_infeas)
    assert len(set(x["id"] for x in SAME_ROOM_35)) == 35
    assert len(LIVE_INFEASIBLE_IDS) == 10
    assert len(LIVE_FEASIBLE_IDS) == 10
    by_id = {x["id"]: x for x in SAME_ROOM_35}
    for i in LIVE_FEASIBLE_IDS:
        assert by_id[i]["feasible"] and by_id[i]["deleted_entity"] is not None
    # Exact 2-per-skill balance on live feasible subset
    cids = [by_id[i]["canonical_id"] for i in LIVE_FEASIBLE_IDS]
    for c in range(5):
        assert cids.count(c) == 2, (c, cids)
    assert sum(1 for x in SAME_ROOM_35 if x["missing_role"] == "manipulated_object") == 5
    assert sum(1 for x in SAME_ROOM_35 if x["missing_role"] == "target_receptacle") == 5


if __name__ == "__main__":
    verify_suite()
    print(f"R6 SUITE VERIFIED | sha256={suite_sha256()}")
    print(f"  SAME_ROOM_35: {len(SAME_ROOM_35)} unique pairs (25 feasible [5 intact + 20 edited-room], 10 infeasible [5 obj + 5 tgt])")
    print(f"  SAME_ROOM_LIVE20: 10 infeasible + 10 skill-balanced edited-room feasible")
