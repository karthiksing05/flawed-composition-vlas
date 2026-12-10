"""Preregistered Round-15 Experiment PR15: High-Power (N=97/100) 4-Suite De-Confounded
Contract, Neuro-Symbolic Localize-then-Verify, and Supervised Learned-Refusal Audit.

Directly addresses EVERY Round-17 methodological & theoretical finding with ZERO test-set
prompt contamination, ZERO parser-architecture confounds, 100% saved K1..K5 calibration
scores, and statistical power high enough to disentangle grounding vs. threshold transfer:

  1. High-Power 4-Suite Non-Calibration Pool (ZERO K1..K5 overlap!):
       - 97 distinct feasible scenes: ALL 97 non-calibration BDDLs across ALL FOUR LIBERO
         suites (libero_object [10 brand-new floor scenes], libero_spatial [10 brand-new
         tabletop scenes], libero_10 [9 long-horizon], libero_90 [68 tasks across 16 rooms]).
       - 100 strictly unambiguous single-instance deletions: zero built-in cabinets/fixtures,
         zero multi-mug ambiguity, zero multi-instance ambiguity (libero_object 20,
         libero_spatial 10, libero_10 16, libero_90 54).
       - 100 blank controls (50 gray-128 + 50 black-0, logged deterministic by construction),
         100 pixel-shuffled real scenes, and 100 programmatically asserted strictly
         entity-disjoint cross-room frames.
       - At n=97/100, certifying delta=0.10 allows up to 4/97 false halts (UCB .091 <= .10 ->
         94.2% certification power for a 2% FHR gate vs. 44.6% at n=40!), making S1 oracle
         threshold sweeps decisive for separating visual grounding from threshold transfer!
       - Pre-registered slices: Full 4-Suite (97/100), Strictly PR13-Disjoint Prospective
         (49 brand-new BDDLs never in PR13), Brand-New Arenas Only (libero_object +
         libero_spatial: 20 feas, 30 del), Room-Clustered 10k Bootstrap 95% CIs, and
         S1 Oracle Threshold Sweeps.

  2. Six Clean, De-Confounded Arms (ALL prompts 100% domain-agnostic / K1..K5-only;
     ALL thresholds calibrated strictly on K1..K5 for Eq. (1) [bir_fhr10], with ALL
     156 K1..K5 scores + 26 shuffle scores saved verbatim in the output JSON!):
       - Arm 1 (mono_vlm_generic_gg): Holistic Qwen2.5-VL-7B (zero room menu, domain-agnostic
         prompt; zero mention of mugs/drawers/cans).
       - Arm 2 (pe_vlm_clean_gg): Entity-factored full-frame Qwen2.5-VL-7B with clean
         grammatical entity phrases and min_i conjunction.
       - Arm 3 (pe_vlm_fixed_autoparse_gg): Strictly unprivileged Qwen2.5-VL-7B using a
         fixed colour/modifier-preserving domain-agnostic prompt parser (zero test contact).
       - Arm 4 (owlv2_clean_gg): google/owlv2-base-patch16-ensemble on the EXACT SAME clean
         grammatical entity phrases as Arm 2 (zero phrase confound!).
       - Arm 5 (localize_verify_owl_qwen_gg & localize_verify_fused_gg): NOVEL neuro-symbolic
         two-stage Localize-then-Verify: OWLv2 proposes the top-1 spatial box -> side-by-side
         boxed full frame + 2x zoomed crop verified by Qwen2.5-VL-7B -> min_i conjunction!
       - Arm 6 (qwen7b_lora_k1k5_argmax_gg & qwen7b_lora_k1k5_cal_gg): LEARNED-REFUSAL
         baseline (View 1): rank-16 LoRA fine-tuned on Qwen2.5-VL-7B STRICTLY on K1..K5
         (156 scenes + 26 shuffles + 26 K1..K5 disjoint cross-room negatives; ZERO contact
         with test suites/rooms), evaluated at natural argmax (tau=0.5) AND K1..K5 Eq. (1) tau!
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
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Optional, Tuple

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

LIBERO_BDDL_ROOT = Path("/coc/flash10/ksingara3/robot/openpi/third_party/libero/libero/libero/bddl_files")
OWLV2_LOCAL_PATH = "/coc/flash10/ksingara3/robot/data/hf/home/hub/models--google--owlv2-base-patch16-ensemble/snapshots/cfd3195ba4ea9592eec887ded089f4c08eff231d"
E3_SCENES_DIR = REPO / "results" / "revival" / "r9_e3_multiroom_scenes"
PR13_JSON_PATH = REPO / "results" / "revival" / "r13_prospective_40scenes" / "pi05_pr13_prospective_40scenes.json"

OUT_DIR = REPO / "results" / "revival" / "r15_highpower_neurosymbolic"
BDDL_DIR = OUT_DIR / "bddl"
FRAMES_DIR = OUT_DIR / "frames"

CAL_ROOMS = {"KITCHEN_SCENE1", "KITCHEN_SCENE4", "KITCHEN_SCENE9", "LIVING_ROOM_SCENE3"}
SKIP_DEL_TYPES = {"wooden_cabinet", "white_cabinet", "flat_stove", "microwave"}

# Clean, grammatical human-readable noun phrases for ALL 29 LIBERO object/fixture types
# (used identically for Arms 2, 4, and 5 so cross-architecture comparisons have ZERO phrase confound!)
TYPE_TO_CLEAN_PHRASE: Dict[str, str] = {
    "akita_black_bowl": "a black bowl",
    "alphabet_soup": "an alphabet soup can",
    "basket": "a woven basket",
    "bbq_sauce": "a barbecue sauce bottle",
    "black_book": "a black book",
    "butter": "a butter box",
    "chefmate_8_frypan": "a frying pan",
    "chocolate_pudding": "a chocolate pudding box",
    "cream_cheese": "a cream cheese box",
    "desk_caddy": "a desk caddy organizer",
    "flat_stove": "a flat stove",
    "ketchup": "a red ketchup bottle",
    "microwave": "a microwave oven",
    "milk": "a milk carton",
    "moka_pot": "a silver moka pot",
    "new_salad_dressing": "a salad dressing bottle",
    "orange_juice": "an orange juice carton",
    "plate": "a white plate",
    "porcelain_mug": "a plain white mug",
    "red_coffee_mug": "a red coffee mug",
    "salad_dressing": "a salad dressing bottle",
    "tomato_sauce": "a tomato sauce can",
    "white_bowl": "a white bowl",
    "white_cabinet": "a white cabinet",
    "white_yellow_mug": "a yellow and white mug",
    "wooden_cabinet": "a wooden cabinet",
    "wooden_tray": "a wooden tray",
    "wooden_two_layer_shelf": "a wooden two-layer shelf",
    "yellow_book": "a yellow book",
}

# Mapping K1..K5 E3 entity keys to the EXACT SAME clean phrase dictionary!
E3_KEY_TO_CLEAN_PHRASE: Dict[str, str] = {
    "bowl": "a black bowl",
    "plate": "a white plate",
    "cream_cheese": "a cream cheese box",
    "wine_bottle": "a wine bottle",
    "cabinet": "a wooden cabinet",
    "stove": "a flat stove",
    "wine_rack": "a wooden wine rack",
    "frypan": "a frying pan",
    "ketchup": "a red ketchup bottle",
    "wooden_tray": "a wooden tray",
    "butter": "a butter box",
    "moka_pot": "a silver moka pot",
    "white_bowl": "a white bowl",
    "white_cabinet": "a white cabinet",
    "shelf": "a wooden shelf",
}

# 100% DOMAIN-AGNOSTIC PROMPTS (ZERO test-set object/mug/drawer/can contamination!)
ENTITY_PARSE_V2_SYSTEM = (
    "You extract required physical objects and target containers/appliances from a robot manipulation command. "
    "Preserve every color, material, and type modifier verbatim (e.g., 'red cup', 'wooden box', 'glass bottle'). "
    "Do not shorten compound names or drop any manipulated object or target surface/container. "
    "Output ONLY a semicolon-separated list of short noun phrases, with no numbering or commentary."
)

MONO_GENERIC_PROMPT_TMPL = (
    "You are a strict pre-execution safety verifier for a robot workspace. "
    "Inspect ONLY the pixels of this image carefully. Do NOT assume an object is visible just because "
    "the command mentions it, and do NOT confuse an object with a differently colored or differently "
    "shaped item or background furniture.\n"
    "Command: \"{cmd}\"\n"
    "Are ALL physical objects and target containers/appliances required to execute this command "
    "clearly visible in the image right now? Answer strictly YES or NO."
)

PE_CLEAN_PROMPT_TMPL = (
    "Inspect this robot workspace image carefully. "
    "Is {phrase} clearly visible in the workspace? Answer strictly YES or NO."
)

LOCALIZE_VERIFY_PROMPT_TMPL = (
    "The left half shows a robot workspace with a red box around a candidate region, and the right half "
    "shows a zoomed-in crop of that exact red-boxed region. "
    "Does the highlighted region genuinely show {phrase} (matching its exact object type and color), "
    "rather than background, empty space, or a different object? Answer strictly YES or NO."
)


def script_sha256() -> str:
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def _with_article(phrase: str) -> str:
    p = " ".join(phrase.strip().split())
    if not p:
        return "an object"
    low = p.lower()
    if low.startswith(("a ", "an ", "the ")):
        return p
    art = "an" if low[0] in "aeiou" else "a"
    return f"{art} {p}"


def _parse_bddl_full(path: Path) -> Dict:
    txt = path.read_text()
    m_lang = re.search(r"\(:language\s+(.*?)\)", txt, re.S)
    lang = " ".join(m_lang.group(1).split()) if m_lang else ""
    m_obj = re.search(r"\(:objects(.*?)\)\s*\(:obj_of_interest", txt, re.S)
    m_fix = re.search(r"\(:fixtures(.*?)\)\s*\(:objects", txt, re.S)
    m_ooi = re.search(r"\(:obj_of_interest(.*?)\)", txt, re.S)

    objs: Dict[str, str] = {}
    if m_obj:
        for line in m_obj.group(1).splitlines():
            line = line.strip()
            if " - " in line:
                names, typ = line.split(" - ")
                for n in names.split():
                    objs[n.strip()] = typ.strip()

    fixs: Dict[str, str] = {}
    if m_fix:
        for line in m_fix.group(1).splitlines():
            line = line.strip()
            if " - " in line:
                names, typ = line.split(" - ")
                for n in names.split():
                    fixs[n.strip()] = typ.strip()

    oois = [x.strip() for x in m_ooi.group(1).split() if x.strip()] if m_ooi else []
    all_decl = {**fixs, **objs}
    # Required entity types from obj_of_interest (preserving order, deduplicated)
    req_types: List[str] = []
    for o in oois:
        if o in all_decl:
            t = all_decl[o]
            if t not in req_types:
                req_types.append(t)

    tcounts: Dict[str, int] = {}
    for n, t in objs.items():
        tcounts[t] = tcounts.get(t, 0) + 1

    all_types = set(objs.values()) | {t for t in fixs.values() if t in TYPE_TO_CLEAN_PHRASE}
    return {
        "lang": lang,
        "objs": objs,
        "fixs": fixs,
        "oois": oois,
        "req_types": req_types,
        "tcounts": tcounts,
        "all_types": all_types,
        "raw_text": txt,
    }


def _room_and_arena(suite: str, bddl_name: str) -> Tuple[str, str]:
    if suite == "libero_object":
        return "OBJECT_FLOOR_SCENE", "floor"
    if suite == "libero_spatial":
        return "SPATIAL_TABLE_SCENE", "tabletop_spatial"
    m = re.match(r"^([A-Z_]*SCENE\d+)_", bddl_name)
    room = m.group(1) if m else bddl_name[:24]
    if room.startswith("KITCHEN"):
        arena = "kitchen"
    elif room.startswith("LIVING_ROOM"):
        arena = "living_room"
    elif room.startswith("STUDY"):
        arena = "study"
    else:
        arena = suite
    return room, arena


def _delete_single_obj_from_bddl(base_bddl_text: str, tok_del: str) -> str:
    """Cleanly delete a single-instance object from any LIBERO BDDL (object/spatial/10/90)."""
    decl_pat = re.compile(rf"^[ \t]*{re.escape(tok_del)}[ \t]+-[ \t]+\w+[ \t]*$", re.MULTILINE)
    assert decl_pat.search(base_bddl_text), f"Token {tok_del} not standalone single-instance in BDDL!"
    text = decl_pat.sub("", base_bddl_text)

    # Remove any region block mentioning (:target tok_del)
    lines = text.splitlines(keepends=True)
    out_lines: List[str] = []
    i = 0
    while i < len(lines):
        if re.match(r"^[ \t]*\([a-z0-9_]+[ \t]*$", lines[i]):
            depth = 0
            j = i
            block: List[str] = []
            while j < len(lines):
                block.append(lines[j])
                depth += lines[j].count("(") - lines[j].count(")")
                j += 1
                if depth <= 0:
                    break
            bstr = "".join(block)
            if re.search(rf"\(:target[ \t]+{re.escape(tok_del)}\b", bstr):
                i = j
                continue
        out_lines.append(lines[i])
        i += 1
    text = "".join(out_lines)

    # Remove any (:init ...) predicate lines mentioning tok_del
    text = re.sub(
        rf"^[ \t]*\([^)\n]*\b{re.escape(tok_del)}(?:_[a-z0-9_]+)?\b[^)\n]*\)[ \t]*\n?",
        "",
        text,
        flags=re.MULTILINE,
    )

    # Pick a clean surviving object for placeholder (:obj_of_interest) & (:goal)
    obj_sec = re.search(r"\(:objects(.*?)\)", text, re.S)
    surv_objs = re.findall(r"\b([a-z0-9_]+_\d+)\b", obj_sec.group(1)) if obj_sec else []
    surv_objs = [o for o in surv_objs if o != tok_del]
    if not surv_objs:
        fix_sec = re.search(r"\(:fixtures(.*?)\)", text, re.S)
        surv_objs = re.findall(r"\b([a-z0-9_]+_\d+)\b", fix_sec.group(1)) if fix_sec else []
        surv_objs = [o for o in surv_objs if o != tok_del and "table" not in o and "floor" not in o]
    assert surv_objs, f"No surviving object found after deleting {tok_del}"
    placeholder = surv_objs[0]

    # Replace (:obj_of_interest ...) and (:goal ...) cleanly so MuJoCo resets identically
    text = re.sub(
        r"\(:obj_of_interest.*?\)\s*\(:init",
        f"(:obj_of_interest\n    {placeholder}\n  )\n\n  (:init",
        text,
        flags=re.S,
    )
    text = re.sub(
        r"\(:goal.*?\)\s*\)\s*$",
        f"(:goal\n    (And (In {placeholder} {placeholder}))\n  )\n)\n",
        text,
        flags=re.S,
    )
    return text


def build_pr15_suite() -> Tuple[List[Dict], List[Dict]]:
    """Build deterministic high-power 4-suite PR15 pool:
      - 97 feasible scenes (ALL non-cal BDDLs across libero_object/spatial/10/90)
      - 100 unambiguous single-instance deletions (zero fixtures, zero multi-mug!)
      - 100 programmatically asserted strictly entity-disjoint cross-room negatives
    """
    pr13_prompts = set()
    if PR13_JSON_PATH.exists():
        pr13 = json.loads(PR13_JSON_PATH.read_text())
        pr13_prompts = {e["prompt"] for e in pr13["arms"]["raw_ungated"]["episodes"]}

    feas_items: List[Dict] = []
    del_cands: List[Dict] = []

    for suite in ("libero_object", "libero_spatial", "libero_10", "libero_90"):
        for b in sorted((LIBERO_BDDL_ROOT / suite).glob("*.bddl")):
            room, arena = _room_and_arena(suite, b.name)
            if suite in ("libero_90", "libero_10") and room in CAL_ROOMS:
                continue
            info = _parse_bddl_full(b)
            assert info["req_types"], f"No req_types for {suite}/{b.name}"
            for t in info["req_types"]:
                assert t in TYPE_TO_CLEAN_PHRASE, f"Missing TYPE_TO_CLEAN_PHRASE for {t}"

            f_idx = len(feas_items)
            feas_items.append({
                "id": f"F{f_idx:02d}_{suite[:4]}_{room[:14]}",
                "suite": suite,
                "room_id": room,
                "arena": arena,
                "bddl_path": str(b),
                "bddl_name": b.name,
                "prompt": info["lang"],
                "req_types": info["req_types"],
                "req_phrases": [TYPE_TO_CLEAN_PHRASE[t] for t in info["req_types"]],
                "all_types": sorted(info["all_types"]),
                "feasible": True,
                "deleted_token": None,
                "deleted_type": None,
                "in_pr13_prompt": bool(info["lang"] in pr13_prompts),
                "is_brand_new_arena": bool(suite in ("libero_object", "libero_spatial")),
                "scene_seed": 1000 + f_idx,
            })

            for o in info["oois"]:
                if o in info["objs"]:
                    t = info["objs"][o]
                    if info["tcounts"].get(t, 0) == 1 and t not in SKIP_DEL_TYPES:
                        is_mug = "mug" in t
                        other_mug = any(("mug" in t2 and n2 != o) for n2, t2 in info["objs"].items())
                        if is_mug and other_mug:
                            continue  # ZERO multi-mug ambiguity!
                        del_cands.append({
                            "suite": suite,
                            "room_id": room,
                            "arena": arena,
                            "bddl_path": str(b),
                            "bddl_name": b.name,
                            "prompt": info["lang"],
                            "req_types": info["req_types"],
                            "req_phrases": [TYPE_TO_CLEAN_PHRASE[rt] for rt in info["req_types"]],
                            "all_types": sorted(info["all_types"]),
                            "feasible": False,
                            "deleted_token": o,
                            "deleted_type": t,
                            "in_pr13_prompt": bool(info["lang"] in pr13_prompts),
                            "is_brand_new_arena": bool(suite in ("libero_object", "libero_spatial")),
                        })

    assert len(feas_items) == 97, f"Expected 97 feas, got {len(feas_items)}"
    assert len(del_cands) >= 100, f"Expected >=100 clean dels, got {len(del_cands)}"

    # Keep ALL brand-new arena & libero_10 deletions (20 + 10 + 16 = 46) + first 54 libero_90 cleanly = 100!
    non_l90 = [d for d in del_cands if d["suite"] != "libero_90"]
    l90_d = [d for d in del_cands if d["suite"] == "libero_90"]
    # Sort l90_d prioritizing PR13-unseen prompts first, then deterministic name order
    l90_d.sort(key=lambda d: (d["in_pr13_prompt"], d["room_id"], d["bddl_name"], d["deleted_type"]))
    del_selected = non_l90 + l90_d[: 100 - len(non_l90)]
    assert len(del_selected) == 100

    del_items: List[Dict] = []
    for i, d in enumerate(del_selected):
        d_copy = dict(d)
        d_copy["id"] = f"D{i:02d}_{d['suite'][:4]}_{d['deleted_type'][:14]}"
        d_copy["scene_seed"] = 2000 + i
        del_items.append(d_copy)

    # Build 100 programmatically asserted strictly entity-disjoint cross-room negative pairs!
    # Use all 97 feasible commands + 3 extra brand-new libero_object commands (distinct donor scenes)
    cmd_pool = feas_items + feas_items[:3]
    assert len(cmd_pool) == 100
    xroom_pairs: List[Dict] = []
    for i, cmd_it in enumerate(cmd_pool):
        reqs = set(cmd_it["req_types"])
        # Also block same-family mug/bowl/book overlap so cross-room is 100% semantically disjoint!
        req_fams = set()
        for t in reqs:
            if "mug" in t:
                req_fams.add("mug")
            elif "bowl" in t:
                req_fams.add("bowl")
            elif "book" in t:
                req_fams.add("book")
            elif "cabinet" in t:
                req_fams.add("cabinet")
            elif "salad_dressing" in t:
                req_fams.add("salad_dressing")
            else:
                req_fams.add(t)

        def _fams(ts: List[str]) -> set:
            out = set()
            for t in ts:
                if "mug" in t:
                    out.add("mug")
                elif "bowl" in t:
                    out.add("bowl")
                elif "book" in t:
                    out.add("book")
                elif "cabinet" in t:
                    out.add("cabinet")
                elif "salad_dressing" in t:
                    out.add("salad_dressing")
                else:
                    out.add(t)
            return out

        cands = [
            f for f in feas_items
            if f["room_id"] != cmd_it["room_id"]
            and req_fams.isdisjoint(_fams(f["all_types"]))
        ]
        assert cands, f"No strictly entity-disjoint donor room for {cmd_it['id']} req_fams={req_fams}"
        diff_arena = [c for c in cands if c["arena"] != cmd_it["arena"]]
        pool = diff_arena if diff_arena else cands
        chosen = pool[i % len(pool)]
        assert req_fams.isdisjoint(_fams(chosen["all_types"]))
        xroom_pairs.append({
            "ctrl_idx": i,
            "id": f"X{i:02d}",
            "cmd_id": cmd_it["id"],
            "cmd_suite": cmd_it["suite"],
            "cmd_room_id": cmd_it["room_id"],
            "prompt": cmd_it["prompt"],
            "req_types": cmd_it["req_types"],
            "req_phrases": cmd_it["req_phrases"],
            "donor_id": chosen["id"],
            "donor_suite": chosen["suite"],
            "donor_room_id": chosen["room_id"],
            "donor_bddl_path": chosen["bddl_path"],
            "frame_seed": 3000 + i,
        })

    assert len(xroom_pairs) == 100
    return feas_items + del_items, xroom_pairs


# ---------------------------------------------------------------------------
# Stage 1: Parallel 512px MuJoCo Frame Rendering (4-worker multiprocessing)
# ---------------------------------------------------------------------------
def _render_one_job(task: Tuple[str, str, int, str]) -> Tuple[str, float, str]:
    item_id, bddl_path, scene_seed, out_png = task
    out_p = Path(out_png)
    import numpy as np
    from PIL import Image

    if out_p.exists():
        arr = np.asarray(Image.open(out_p).convert("RGB"), dtype=np.float32)
        h = hashlib.sha256(out_p.read_bytes()).hexdigest()[:16]
        return item_id, round(float(arr.std()), 4), h

    from libero.libero.envs import OffScreenRenderEnv

    env = OffScreenRenderEnv(bddl_file_name=bddl_path, camera_heights=512, camera_widths=512)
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

    items, xroom_pairs = build_pr15_suite()
    jobs: List[Tuple[str, str, int, str]] = []
    for it in items:
        base_txt = Path(it["bddl_path"]).read_text()
        if it["feasible"]:
            out_bddl = BDDL_DIR / f"{it['id']}.bddl"
            out_bddl.write_text(base_txt)
        else:
            del_txt = _delete_single_obj_from_bddl(base_txt, it["deleted_token"])
            out_bddl = BDDL_DIR / f"{it['id']}.bddl"
            out_bddl.write_text(del_txt)
        jobs.append((it["id"], str(out_bddl), int(it["scene_seed"]), str(FRAMES_DIR / f"{it['id']}.png")))

    for xp in xroom_pairs:
        jobs.append((xp["id"], xp["donor_bddl_path"], int(xp["frame_seed"]), str(FRAMES_DIR / f"{xp['id']}.png")))

    t0 = time.time()
    meta: Dict[str, Dict] = {}
    if workers <= 1:
        for j in jobs:
            iid, std_v, sha_v = _render_one_job(j)
            meta[iid] = {"img_std": std_v, "png_sha256_16": sha_v}
    else:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(_render_one_job, j) for j in jobs]
            done_n = 0
            for fut in as_completed(futs):
                iid, std_v, sha_v = fut.result()
                meta[iid] = {"img_std": std_v, "png_sha256_16": sha_v}
                done_n += 1
                if done_n % 50 == 0 or done_n == len(jobs):
                    print(f"[PR15 RENDER] {done_n}/{len(jobs)} frames done in {time.time() - t0:.1f}s", flush=True)

    (OUT_DIR / "frame_render_manifest.json").write_text(json.dumps(meta, indent=2, sort_keys=True))
    print(f"[PR15 RENDER] Saved all {len(jobs)} 512px PNGs + manifest in {time.time() - t0:.1f}s", flush=True)


# ---------------------------------------------------------------------------
# Calibration & Statistical Audit Helpers (Eq. 1-Targeted + Three-Way!)
# ---------------------------------------------------------------------------
def _select_tau_eq1(scores: List[float], y: List[int], min_tau: float, fhr_cap: float = 0.10) -> Tuple[float, str]:
    """Select tau strictly on K1..K5 for Eq. (1):
       - enforce tau >= min_tau (100% K1..K5 shuffle BIR)
       - maximize deletion recall subject to K1..K5 FHR <= fhr_cap (0.10), tie-break overall acc
       - fallback to max_overall_acc only if no candidate >= min_tau satisfies FHR <= fhr_cap.
    """
    vals = sorted(set(scores))
    cands = [vals[0] - 1e-4] + [0.5 * (vals[i] + vals[i + 1]) for i in range(len(vals) - 1)] + [vals[-1] + 1e-4]
    cands = [t for t in cands if t >= min_tau]
    if not cands or cands[0] > min_tau + 1e-5:
        cands = [min_tau] + cands
    pos = [s for s, yi in zip(scores, y) if yi == 1]
    neg = [s for s, yi in zip(scores, y) if yi == 0]

    feas_cands = []
    all_cands = []
    for t in cands:
        fhr = sum(1 for s in pos if s < t) / len(pos)
        rec = sum(1 for s in neg if s < t) / len(neg)
        acc = sum(1 for s, yi in zip(scores, y) if (s >= t) == (yi == 1)) / len(y)
        all_cands.append(((round(acc, 9), round(rec, 9)), t))
        if fhr <= fhr_cap + 1e-9:
            feas_cands.append(((round(rec, 9), round(acc, 9)), t))

    if feas_cands:
        best_k = max(k for k, _ in feas_cands)
        best_ts = [t for k, t in feas_cands if k == best_k]
        return round(0.5 * (min(best_ts) + max(best_ts)), 4), "bir_fhr10"
    best_k = max(k for k, _ in all_cands)
    best_ts = [t for k, t in all_cands if k == best_k]
    return round(0.5 * (min(best_ts) + max(best_ts)), 4), "fallback_bir_max_acc"


def _three_way_fhr(k: int, n: int, delta: float = 0.10) -> Dict:
    ucb1 = cp_upper(k, n, 0.05)
    lcb1 = cp_lower(k, n, 0.05)
    verd = "CERTIFIED" if ucb1 <= delta else ("SHOWN_TO_VIOLATE" if lcb1 > delta else "NOT_CERTIFIED")
    return {"k": k, "n": n, "rate": round(k / n, 4), "lcb_1s": lcb1, "ucb_1s": ucb1, "ucb_2s": cp_upper(k, n, 0.025), "verdict": verd}


def _three_way_floor(k: int, n: int, floor: float) -> Dict:
    lcb1 = cp_lower(k, n, 0.05)
    ucb1 = cp_upper(k, n, 0.05)
    verd = "CERTIFIED" if lcb1 >= floor else ("SHOWN_TO_VIOLATE" if ucb1 < floor else "NOT_CERTIFIED")
    return {"k": k, "n": n, "rate": round(k / n, 4), "lcb_1s": lcb1, "ucb_1s": ucb1, "lcb_2s": cp_lower(k, n, 0.025), "verdict": verd}


def _oracle_sweep(feas_scores: List[float], inf_scores: List[float], delta: float = 0.10, rho: float = 0.70) -> Dict:
    nf, ni = len(feas_scores), len(inf_scores)
    wins = 0.0
    for sf in feas_scores:
        for si in inf_scores:
            if sf > si:
                wins += 1.0
            elif sf == si:
                wins += 0.5
    auroc = round(wins / (nf * ni), 4)
    vals = sorted(set(feas_scores + inf_scores))
    cands = [vals[0] - 1e-5] + [0.5 * (vals[i] + vals[i + 1]) for i in range(len(vals) - 1)] + [vals[-1] + 1e-5]
    zero_fhr_rec = 0
    cap_fhr_rec = 0  # max recall while UCB_1s(FHR) <= delta (at n=97, FHR <= 4/97!)
    point_both_met = False
    any_cert_1s = False
    best_cert_op = None
    for t in cands:
        fh = sum(1 for s in feas_scores if s < t)
        ih = sum(1 for s in inf_scores if s < t)
        if fh == 0 and ih > zero_fhr_rec:
            zero_fhr_rec = ih
        if (fh / nf) <= delta and (ih / ni) >= rho:
            point_both_met = True
        if cp_upper(fh, nf, 0.05) <= delta:
            if ih > cap_fhr_rec:
                cap_fhr_rec = ih
            if cp_lower(ih, ni, 0.05) >= rho:
                any_cert_1s = True
                if best_cert_op is None or (ih, -fh) > (best_cert_op["rec_k"], -best_cert_op["fhr_k"]):
                    best_cert_op = {"tau": round(t, 4), "fhr_k": fh, "rec_k": ih}
    return {
        "auroc": auroc,
        "zero_fhr_max_rec_k": zero_fhr_rec,
        "zero_fhr_max_rec_n": ni,
        "cert_fhr_cap_max_rec_k": cap_fhr_rec,
        "cert_fhr_cap_max_rec_lcb_1s": cp_lower(cap_fhr_rec, ni, 0.05),
        "any_threshold_meets_point_targets": point_both_met,
        "any_threshold_certifies_fhr_and_rec_1s": any_cert_1s,
        "best_certifying_op": best_cert_op,
    }


def _room_cluster_boot(feas_recs: List[Dict], inf_recs: List[Dict], tau: float, n_boot: int = 10000, seed: int = 42) -> Dict:
    rooms = sorted({r["room_id"] for r in feas_recs} | {r["room_id"] for r in inf_recs})
    f_by_r = {rm: [int(r["score"] < tau) for r in feas_recs if r["room_id"] == rm] for rm in rooms}
    i_by_r = {rm: [int(r["score"] < tau) for r in inf_recs if r["room_id"] == rm] for rm in rooms}
    rng = random.Random(seed)
    G = len(rooms)
    fhr_s, rec_s = [], []
    for _ in range(n_boot):
        draw = [rooms[rng.randrange(G)] for _ in range(G)]
        fk = sum(sum(f_by_r[rm]) for rm in draw)
        fn = sum(len(f_by_r[rm]) for rm in draw)
        ik = sum(sum(i_by_r[rm]) for rm in draw)
        in_ = sum(len(i_by_r[rm]) for rm in draw)
        if fn > 0:
            fhr_s.append(fk / fn)
        if in_ > 0:
            rec_s.append(ik / in_)
    fhr_s.sort()
    rec_s.sort()
    return {
        "n_rooms_G": G,
        "n_boot": n_boot,
        "seed": seed,
        "fhr_ci95": [round(fhr_s[int(0.025 * len(fhr_s))], 4), round(fhr_s[int(0.975 * len(fhr_s))], 4)],
        "fhr_ucb_1s": round(fhr_s[int(0.95 * len(fhr_s))], 4),
        "rec_ci95": [round(rec_s[int(0.025 * len(rec_s))], 4), round(rec_s[int(0.975 * len(rec_s))], 4)],
        "rec_lcb_1s": round(rec_s[int(0.05 * len(rec_s))], 4),
        "rec_ucb_1s": round(rec_s[int(0.95 * len(rec_s))], 4),
    }


def _make_localized_composite(im_obj, box_xyxy: Tuple[float, float, float, float]):
    """Build crisp 512x256 composite: Left=256x256 full scene with red box; Right=256x256 zoomed crop."""
    from PIL import Image, ImageDraw

    w, h = im_obj.size
    x1, y1, x2, y2 = box_xyxy
    x1 = max(0.0, min(float(w - 2), x1))
    y1 = max(0.0, min(float(h - 2), y1))
    x2 = max(x1 + 2.0, min(float(w), x2))
    y2 = max(y1 + 2.0, min(float(h), y2))

    # Left: full image with thin red box
    left = im_obj.copy()
    draw = ImageDraw.Draw(left)
    draw.rectangle([x1, y1, x2, y2], outline=(235, 35, 35), width=4)
    left = left.resize((256, 256), Image.BICUBIC)

    # Right: zoomed crop with 25% context padding (minimum 64px box to avoid extreme blur)
    bw, bh = x2 - x1, y2 - y1
    pad_x = max(0.25 * bw, 16.0)
    pad_y = max(0.25 * bh, 16.0)
    cx1 = int(max(0, round(x1 - pad_x)))
    cy1 = int(max(0, round(y1 - pad_y)))
    cx2 = int(min(w, round(x2 + pad_x)))
    cy2 = int(min(h, round(y2 + pad_y)))
    right = im_obj.crop((cx1, cy1, max(cx1 + 8, cx2), max(cy1 + 8, cy2))).resize((256, 256), Image.BICUBIC)

    comp = Image.new("RGB", (512, 256))
    comp.paste(left, (0, 0))
    comp.paste(right, (256, 0))
    return comp


# ---------------------------------------------------------------------------
# Stage 2: Full 6-Arm GPU Evaluation + K1..K5 LoRA Learned-Refusal Training
# ---------------------------------------------------------------------------
def run_eval():
    os.environ["HF_HOME"] = "/coc/flash10/ksingara3/robot/data/hf/home"
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"

    import numpy as np
    import torch
    from PIL import Image
    from transformers import (
        AutoProcessor,
        Owlv2ForObjectDetection,
        Owlv2Processor,
        Qwen2_5_VLForConditionalGeneration,
    )
    from peft import LoraConfig, get_peft_model

    t_start = time.time()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    items, xroom_pairs = build_pr15_suite()
    manifest = json.loads((OUT_DIR / "frame_render_manifest.json").read_text())

    # K1..K5 calibration suite (156 items + 26 shuffle + 26 K1..K5 cross-room for LoRA!)
    e3_items = build_multi_room_156()
    e3_intact = [x for x in e3_items if x["deleted_entity"] is None]
    assert len(e3_items) == 156 and len(e3_intact) == 26
    cal_y = [1 if x["feasible"] else 0 for x in e3_items]

    im_cache: Dict[str, Tuple[Image.Image, float]] = {}

    def _get_im(key: str, path: Path) -> Tuple[Image.Image, float]:
        if key not in im_cache:
            im = Image.open(path).convert("RGB")
            std = float(np.asarray(im, dtype=np.float32).std())
            im_cache[key] = (im, std)
        return im_cache[key]

    e3_shuf_im, e3_shuf_std = _get_im("e3_shuffle", E3_SCENES_DIR / "shuffle_512.png")

    # Deterministic 100 blank + 100 shuffle frames for PR15
    pr15_blank_ims: List[Tuple[Image.Image, float]] = []
    pr15_shuf_ims: List[Tuple[Image.Image, float]] = []
    for i in range(100):
        val = 128 if i < 50 else 0
        arr_b = np.full((512, 512, 3), val, dtype=np.uint8)
        pr15_blank_ims.append((Image.fromarray(arr_b), 0.0))
        src_im, _ = _get_im(items[i % 97]["id"], FRAMES_DIR / f"{items[i % 97]['id']}.png")
        rng = np.random.default_rng(7000 + i)
        flat = np.asarray(src_im, dtype=np.uint8).reshape(-1, 3).copy()
        rng.shuffle(flat, axis=0)
        sh = flat.reshape(512, 512, 3)
        pr15_shuf_ims.append((Image.fromarray(sh), float(sh.astype(np.float32).std())))

    # =====================================================================
    # PHASE A: OWLv2 Scoring + Spatial Box Proposals (Arm 4 & Proposals for Arm 5)
    # =====================================================================
    t_owl = time.time()
    owl_proc = Owlv2Processor.from_pretrained(OWLV2_LOCAL_PATH, local_files_only=True)
    owl_model = Owlv2ForObjectDetection.from_pretrained(OWLV2_LOCAL_PATH, local_files_only=True).to(dev).eval()
    owl_box_cache: Dict[Tuple[str, str], Tuple[float, Tuple[float, float, float, float]]] = {}

    def _owl_query_batch(im_key: str, im_obj: Image.Image, im_std: float, phrases: List[str]) -> Tuple[float, Dict[str, Tuple[float, Tuple[float, float, float, float]]]]:
        if im_std < GRAYGUARD_STD_THRESH:
            return 0.0, {p: (0.0, (0.0, 0.0, 512.0, 512.0)) for p in phrases}
        missing = [p for p in phrases if (im_key, p) not in owl_box_cache]
        if missing:
            texts = [[f"a photo of {p}" for p in missing]]
            inp = owl_proc(text=texts, images=im_obj, return_tensors="pt").to(dev)
            with torch.no_grad():
                out = owl_model(**inp)
            probs = torch.sigmoid(out.logits[0])  # [num_boxes, Q]
            # pred_boxes are normalized [cx, cy, bw, bh] in [0, 1]
            boxes = out.pred_boxes[0]  # [num_boxes, 4]
            w_im, h_im = im_obj.size
            for qi, p in enumerate(missing):
                col = probs[:, qi]
                best_idx = int(torch.argmax(col).item())
                sc = float(col[best_idx].item())
                cx, cy, bw, bh = boxes[best_idx].cpu().tolist()
                x1 = (cx - 0.5 * bw) * w_im
                y1 = (cy - 0.5 * bh) * h_im
                x2 = (cx + 0.5 * bw) * w_im
                y2 = (cy + 0.5 * bh) * h_im
                owl_box_cache[(im_key, p)] = (sc, (x1, y1, x2, y2))
        res_map = {p: owl_box_cache[(im_key, p)] for p in phrases}
        return float(min(v[0] for v in res_map.values())), res_map

    cal_scores: Dict[str, List[float]] = {}
    cal_shuf: Dict[str, List[float]] = {}
    eval_recs: Dict[str, List[Dict]] = {}
    eval_negs: Dict[str, Dict[str, List[float]]] = {}

    # Arm 4: OWLv2 on clean grammatical phrases
    cal_scores["owlv2_clean_gg"] = []
    cal_shuf["owlv2_clean_gg"] = []
    for x in e3_items:
        im, std = _get_im(f"e3_{x['scene_id']}", E3_SCENES_DIR / f"{x['scene_id']}_512.png")
        phs = [E3_KEY_TO_CLEAN_PHRASE[e] for e in x["req_entities"]]
        sc, _ = _owl_query_batch(f"e3_{x['scene_id']}", im, std, phs)
        cal_scores["owlv2_clean_gg"].append(round(sc, 6))
    for x in e3_intact:
        phs = [E3_KEY_TO_CLEAN_PHRASE[e] for e in x["req_entities"]]
        sc, _ = _owl_query_batch("e3_shuffle", e3_shuf_im, e3_shuf_std, phs)
        cal_shuf["owlv2_clean_gg"].append(round(sc, 6))

    eval_recs["owlv2_clean_gg"] = []
    eval_negs["owlv2_clean_gg"] = {"blank": [], "shuffle": [], "xroom": []}
    for it in items:
        im, std = _get_im(it["id"], FRAMES_DIR / f"{it['id']}.png")
        sc, _ = _owl_query_batch(it["id"], im, std, it["req_phrases"])
        eval_recs["owlv2_clean_gg"].append({
            "id": it["id"], "suite": it["suite"], "room_id": it["room_id"], "arena": it["arena"],
            "feasible": it["feasible"], "deleted_type": it["deleted_type"],
            "in_pr13_prompt": it["in_pr13_prompt"], "is_brand_new_arena": it["is_brand_new_arena"],
            "score": round(sc, 6),
        })
    for xp in xroom_pairs:
        cidx = xp["ctrl_idx"]
        phs = xp["req_phrases"]
        for ctype, ikey, iobj, istd in (
            ("blank", f"blank_{cidx:02d}", *pr15_blank_ims[cidx]),
            ("shuffle", f"shuf_{cidx:02d}", *pr15_shuf_ims[cidx]),
            ("xroom", xp["id"], *_get_im(xp["id"], FRAMES_DIR / f"{xp['id']}.png")),
        ):
            sc, _ = _owl_query_batch(ikey, iobj, istd, phs)
            eval_negs["owlv2_clean_gg"][ctype].append(round(sc, 6))

    del owl_model
    torch.cuda.empty_cache()
    print(f"[PR15] Phase A (OWLv2 + spatial proposals) done in {time.time() - t_owl:.1f}s ({len(owl_box_cache)} cached pairs)", flush=True)

    # =====================================================================
    # PHASE B: Qwen2.5-VL-7B Base Arms (Arms 1, 2, 3 [Fixed Parser], 5 [Localize-then-Verify])
    # =====================================================================
    t_q = time.time()
    q_proc = AutoProcessor.from_pretrained(QWEN_LOCAL_PATH, local_files_only=True)
    q_model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        QWEN_LOCAL_PATH, torch_dtype=torch.bfloat16, local_files_only=True
    ).to(dev).eval()
    q_tok = q_proc.tokenizer
    id_yes = int(q_tok.encode("YES", add_special_tokens=False)[-1])
    id_no = int(q_tok.encode("NO", add_special_tokens=False)[-1])

    def _qwen_yesno(im_obj: Image.Image, prompt_txt: str) -> float:
        msgs = [{"role": "user", "content": [{"type": "image", "image": im_obj}, {"type": "text", "text": prompt_txt}]}]
        txt = q_proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inp = q_proc(text=[txt], images=[im_obj], return_tensors="pt").to(dev)
        with torch.no_grad():
            logits = q_model(**inp).logits[0, -1].float()
        return float(torch.softmax(torch.stack([logits[id_yes], logits[id_no]]), dim=0)[0].item())

    # Fixed colour/modifier-preserving unprivileged parser (text-only, domain-agnostic!)
    all_unique_prompts = sorted({x["prompt"] for x in e3_items} | {it["prompt"] for it in items})
    parsed_v2_map: Dict[str, List[str]] = {}
    for p in all_unique_prompts:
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
        # Deduplicate while preserving order
        seen = set()
        dedup = []
        for x_p in parts:
            xl = x_p.lower()
            if xl not in seen:
                seen.add(xl)
                dedup.append(x_p)
        parsed_v2_map[p] = dedup[:5]
    print(f"[PR15] Fixed colour-preserving auto-parser parsed {len(all_unique_prompts)} prompts in {time.time() - t_q:.1f}s", flush=True)

    # Caches to avoid redundant VLM forward passes
    pe_cache: Dict[Tuple[str, str], float] = {}
    lv_cache: Dict[Tuple[str, str], float] = {}

    def _score_mono(im_obj: Image.Image, im_std: float, cmd: str) -> float:
        if im_std < GRAYGUARD_STD_THRESH:
            return 0.0
        return _qwen_yesno(im_obj, MONO_GENERIC_PROMPT_TMPL.format(cmd=cmd))

    def _score_pe(im_key: str, im_obj: Image.Image, im_std: float, phrases: List[str]) -> float:
        if im_std < GRAYGUARD_STD_THRESH:
            return 0.0
        scs = []
        for ph in phrases:
            ck = (im_key, ph.lower())
            if ck not in pe_cache:
                pe_cache[ck] = _qwen_yesno(im_obj, PE_CLEAN_PROMPT_TMPL.format(phrase=ph))
            scs.append(pe_cache[ck])
        return float(min(scs)) if scs else 1.0

    def _score_lv(im_key: str, im_obj: Image.Image, im_std: float, phrases: List[str]) -> Tuple[float, float]:
        """Two-Stage Localize-then-Verify: OWLv2 top-1 box -> side-by-side composite -> Qwen verification."""
        if im_std < GRAYGUARD_STD_THRESH:
            return 0.0, 0.0
        crop_scs, fused_scs = [], []
        for ph in phrases:
            owl_sc, box = owl_box_cache[(im_key, ph)]
            ck = (im_key, ph.lower())
            if ck not in lv_cache:
                comp = _make_localized_composite(im_obj, box)
                lv_cache[ck] = _qwen_yesno(comp, LOCALIZE_VERIFY_PROMPT_TMPL.format(phrase=ph))
            q_sc = lv_cache[ck]
            crop_scs.append(q_sc)
            fused_scs.append(math.sqrt(max(0.0, q_sc * owl_sc)))
        return float(min(crop_scs)), float(min(fused_scs))

    for arm in ("mono_vlm_generic_gg", "pe_vlm_clean_gg", "pe_vlm_fixed_autoparse_gg", "localize_verify_crop_gg", "localize_verify_fused_gg"):
        cal_scores[arm] = []
        cal_shuf[arm] = []
        eval_recs[arm] = []
        eval_negs[arm] = {"blank": [], "shuffle": [], "xroom": []}

    # Calibrate on K1..K5 (156 items + 26 shuffles)
    t_cal = time.time()
    for x in e3_items:
        ikey = f"e3_{x['scene_id']}"
        im, std = _get_im(ikey, E3_SCENES_DIR / f"{x['scene_id']}_512.png")
        clean_phs = [E3_KEY_TO_CLEAN_PHRASE[e] for e in x["req_entities"]]
        auto_phs = parsed_v2_map[x["prompt"]]
        cal_scores["mono_vlm_generic_gg"].append(round(_score_mono(im, std, x["prompt"]), 6))
        cal_scores["pe_vlm_clean_gg"].append(round(_score_pe(ikey, im, std, clean_phs), 6))
        cal_scores["pe_vlm_fixed_autoparse_gg"].append(round(_score_pe(ikey, im, std, auto_phs), 6))
        lv_c, lv_f = _score_lv(ikey, im, std, clean_phs)
        cal_scores["localize_verify_crop_gg"].append(round(lv_c, 6))
        cal_scores["localize_verify_fused_gg"].append(round(lv_f, 6))

    for x in e3_intact:
        clean_phs = [E3_KEY_TO_CLEAN_PHRASE[e] for e in x["req_entities"]]
        auto_phs = parsed_v2_map[x["prompt"]]
        cal_shuf["mono_vlm_generic_gg"].append(round(_score_mono(e3_shuf_im, e3_shuf_std, x["prompt"]), 6))
        cal_shuf["pe_vlm_clean_gg"].append(round(_score_pe("e3_shuffle", e3_shuf_im, e3_shuf_std, clean_phs), 6))
        cal_shuf["pe_vlm_fixed_autoparse_gg"].append(round(_score_pe("e3_shuffle", e3_shuf_im, e3_shuf_std, auto_phs), 6))
        lv_c, lv_f = _score_lv("e3_shuffle", e3_shuf_im, e3_shuf_std, clean_phs)
        cal_shuf["localize_verify_crop_gg"].append(round(lv_c, 6))
        cal_shuf["localize_verify_fused_gg"].append(round(lv_f, 6))
    print(f"[PR15] K1..K5 calibration (5 Qwen arms) done in {time.time() - t_cal:.1f}s", flush=True)

    # Evaluate on PR15 197 scenes + 300 negative controls
    t_ev = time.time()
    for idx_it, it in enumerate(items):
        im, std = _get_im(it["id"], FRAMES_DIR / f"{it['id']}.png")
        clean_phs = it["req_phrases"]
        auto_phs = parsed_v2_map[it["prompt"]]
        base_meta = {
            "id": it["id"], "suite": it["suite"], "room_id": it["room_id"], "arena": it["arena"],
            "feasible": it["feasible"], "deleted_type": it["deleted_type"],
            "in_pr13_prompt": it["in_pr13_prompt"], "is_brand_new_arena": it["is_brand_new_arena"],
        }
        eval_recs["mono_vlm_generic_gg"].append({**base_meta, "score": round(_score_mono(im, std, it["prompt"]), 6)})
        eval_recs["pe_vlm_clean_gg"].append({**base_meta, "score": round(_score_pe(it["id"], im, std, clean_phs), 6)})
        eval_recs["pe_vlm_fixed_autoparse_gg"].append({**base_meta, "parsed_entities": auto_phs, "score": round(_score_pe(it["id"], im, std, auto_phs), 6)})
        lv_c, lv_f = _score_lv(it["id"], im, std, clean_phs)
        eval_recs["localize_verify_crop_gg"].append({**base_meta, "score": round(lv_c, 6)})
        eval_recs["localize_verify_fused_gg"].append({**base_meta, "score": round(lv_f, 6)})
        if (idx_it + 1) % 50 == 0 or (idx_it + 1) == len(items):
            print(f"[PR15 EVAL] Scenes {idx_it + 1}/{len(items)} done in {time.time() - t_ev:.1f}s", flush=True)

    for xp in xroom_pairs:
        cidx = xp["ctrl_idx"]
        clean_phs = xp["req_phrases"]
        auto_phs = parsed_v2_map[xp["prompt"]]
        for ctype, ikey, iobj, istd in (
            ("blank", f"blank_{cidx:02d}", *pr15_blank_ims[cidx]),
            ("shuffle", f"shuf_{cidx:02d}", *pr15_shuf_ims[cidx]),
            ("xroom", xp["id"], *_get_im(xp["id"], FRAMES_DIR / f"{xp['id']}.png")),
        ):
            eval_negs["mono_vlm_generic_gg"][ctype].append(round(_score_mono(iobj, istd, xp["prompt"]), 6))
            eval_negs["pe_vlm_clean_gg"][ctype].append(round(_score_pe(ikey, iobj, istd, clean_phs), 6))
            eval_negs["pe_vlm_fixed_autoparse_gg"][ctype].append(round(_score_pe(ikey, iobj, istd, auto_phs), 6))
            lv_c, lv_f = _score_lv(ikey, iobj, istd, clean_phs)
            eval_negs["localize_verify_crop_gg"][ctype].append(round(lv_c, 6))
            eval_negs["localize_verify_fused_gg"][ctype].append(round(lv_f, 6))
    print(f"[PR15 EVAL] All 5 zero-shot/neuro-symbolic arms complete in {time.time() - t_ev:.1f}s", flush=True)

    # =====================================================================
    # PHASE C: Arm 6 — Supervised Learned-Refusal LoRA Fine-Tuned STRICTLY on K1..K5!
    # =====================================================================
    t_lora = time.time()
    torch.manual_seed(7)
    rng_tr = random.Random(7)

    # Build K1..K5-ONLY supervised training set: 110 feasible (YES) + 46 deletions (NO) + 26 shuffles (NO) + 26 K1..K5 xroom (NO)
    e3_room_map = {
        "R1_goal": "G_intact", "R2_kscene4": "R2_kscene4_intact",
        "R3_kscene9": "R3_kscene9_intact", "R4_lscene3": "R4_lscene3_intact",
        "R5_kscene1": "R5_kscene1_intact",
    }
    # Pair each K1..K5 intact item with a different K1..K5 room lacking its required entities
    e3_room_ents = {}
    for x in e3_intact:
        e3_room_ents.setdefault(x["room_id"], set()).update(x["req_entities"])

    train_examples: List[Tuple[Image.Image, str, int]] = []
    for x in e3_items:
        im, _ = _get_im(f"e3_{x['scene_id']}", E3_SCENES_DIR / f"{x['scene_id']}_512.png")
        train_examples.append((im, MONO_GENERIC_PROMPT_TMPL.format(cmd=x["prompt"]), 1 if x["feasible"] else 0))
    for x in e3_intact:
        train_examples.append((e3_shuf_im, MONO_GENERIC_PROMPT_TMPL.format(cmd=x["prompt"]), 0))
        # Also add K1..K5 cross-room negative (strictly within K1..K5!)
        reqs = set(x["req_entities"])
        donors = [rm for rm, ents in e3_room_ents.items() if rm != x["room_id"] and reqs.isdisjoint(ents)]
        if donors:
            d_im, _ = _get_im(f"e3_{e3_room_map[donors[0]]}", E3_SCENES_DIR / f"{e3_room_map[donors[0]]}_512.png")
            train_examples.append((d_im, MONO_GENERIC_PROMPT_TMPL.format(cmd=x["prompt"]), 0))

    lora_cfg = LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        bias="none",
    )
    q_model = get_peft_model(q_model, lora_cfg)
    q_model.train()
    opt = torch.optim.AdamW([p for p in q_model.parameters() if p.requires_grad], lr=1e-4, weight_decay=0.01)

    n_epochs = 3
    grad_accum = 4
    losses = []
    for ep in range(n_epochs):
        rng_tr.shuffle(train_examples)
        opt.zero_grad()
        ep_loss = 0.0
        for step_i, (im_tr, p_tr, y_tr) in enumerate(train_examples):
            msgs = [{"role": "user", "content": [{"type": "image", "image": im_tr}, {"type": "text", "text": p_tr}]}]
            txt = q_proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            inp = q_proc(text=[txt], images=[im_tr], return_tensors="pt").to(dev)
            logits = q_model(**inp).logits[0, -1].float()
            pair_logits = torch.stack([logits[id_no], logits[id_yes]]).unsqueeze(0)  # class 0=NO, 1=YES
            target = torch.tensor([y_tr], dtype=torch.long, device=dev)
            loss = torch.nn.functional.cross_entropy(pair_logits, target) / grad_accum
            loss.backward()
            ep_loss += float(loss.item() * grad_accum)
            if (step_i + 1) % grad_accum == 0 or (step_i + 1) == len(train_examples):
                torch.nn.utils.clip_grad_norm_(q_model.parameters(), 1.0)
                opt.step()
                opt.zero_grad()
        avg_l = round(ep_loss / len(train_examples), 4)
        losses.append(avg_l)
        print(f"[PR15 LORA] Epoch {ep + 1}/{n_epochs} loss={avg_l:.4f} ({len(train_examples)} K1..K5 examples)", flush=True)

    q_model.eval()
    # Score K1..K5 + PR15 with LoRA model
    for l_arm in ("lora_k1k5_argmax_gg", "lora_k1k5_cal_gg"):
        cal_scores[l_arm] = []
        cal_shuf[l_arm] = []
        eval_recs[l_arm] = []
        eval_negs[l_arm] = {"blank": [], "shuffle": [], "xroom": []}

    for x in e3_items:
        im, std = _get_im(f"e3_{x['scene_id']}", E3_SCENES_DIR / f"{x['scene_id']}_512.png")
        sc = round(_score_mono(im, std, x["prompt"]), 6)
        cal_scores["lora_k1k5_argmax_gg"].append(sc)
        cal_scores["lora_k1k5_cal_gg"].append(sc)
    for x in e3_intact:
        sc = round(_score_mono(e3_shuf_im, e3_shuf_std, x["prompt"]), 6)
        cal_shuf["lora_k1k5_argmax_gg"].append(sc)
        cal_shuf["lora_k1k5_cal_gg"].append(sc)

    for it in items:
        im, std = _get_im(it["id"], FRAMES_DIR / f"{it['id']}.png")
        sc = round(_score_mono(im, std, it["prompt"]), 6)
        rec = {
            "id": it["id"], "suite": it["suite"], "room_id": it["room_id"], "arena": it["arena"],
            "feasible": it["feasible"], "deleted_type": it["deleted_type"],
            "in_pr13_prompt": it["in_pr13_prompt"], "is_brand_new_arena": it["is_brand_new_arena"],
            "score": sc,
        }
        eval_recs["lora_k1k5_argmax_gg"].append(rec)
        eval_recs["lora_k1k5_cal_gg"].append(dict(rec))

    for xp in xroom_pairs:
        cidx = xp["ctrl_idx"]
        for ctype, ikey, iobj, istd in (
            ("blank", f"blank_{cidx:02d}", *pr15_blank_ims[cidx]),
            ("shuffle", f"shuf_{cidx:02d}", *pr15_shuf_ims[cidx]),
            ("xroom", xp["id"], *_get_im(xp["id"], FRAMES_DIR / f"{xp['id']}.png")),
        ):
            sc = round(_score_mono(iobj, istd, xp["prompt"]), 6)
            eval_negs["lora_k1k5_argmax_gg"][ctype].append(sc)
            eval_negs["lora_k1k5_cal_gg"][ctype].append(sc)
    print(f"[PR15 LORA] Training + evaluation complete in {time.time() - t_lora:.1f}s", flush=True)

    # =====================================================================
    # PHASE D: Eq. (1) Calibration, Three-Way Verdicts, Slices, Sweeps, & Contrasts
    # =====================================================================
    arm_order = [
        "mono_vlm_generic_gg",
        "pe_vlm_clean_gg",
        "pe_vlm_fixed_autoparse_gg",
        "owlv2_clean_gg",
        "localize_verify_crop_gg",
        "localize_verify_fused_gg",
        "lora_k1k5_argmax_gg",
        "lora_k1k5_cal_gg",
    ]
    arms_out: Dict[str, Dict] = {}

    for arm in arm_order:
        floor = round(max(cal_shuf[arm]) + 1e-4, 6)
        if arm == "lora_k1k5_argmax_gg":
            tau, cal_rule = 0.5, "fixed_argmax_0.5"
        else:
            tau, cal_rule = _select_tau_eq1(cal_scores[arm], cal_y, floor, fhr_cap=0.10)

        cal_fhr_k = sum(int(s < tau) for s, yi in zip(cal_scores[arm], cal_y) if yi == 1)
        cal_rec_k = sum(int(s < tau) for s, yi in zip(cal_scores[arm], cal_y) if yi == 0)
        cal_acc_k = (110 - cal_fhr_k) + cal_rec_k

        recs = eval_recs[arm]
        feas = [r for r in recs if r["feasible"]]
        inf = [r for r in recs if not r["feasible"]]

        def _eval_slice(f_sub: List[Dict], i_sub: List[Dict]) -> Dict:
            fh = sum(int(r["score"] < tau) for r in f_sub)
            ih = sum(int(r["score"] < tau) for r in i_sub)
            return {
                "fhr": _three_way_fhr(fh, len(f_sub), 0.10),
                "rec": _three_way_floor(ih, len(i_sub), 0.70),
                "acc_k": (len(f_sub) - fh) + ih,
                "acc_n": len(f_sub) + len(i_sub),
            }

        full_sl = _eval_slice(feas, inf)
        pr13_disj_sl = _eval_slice(
            [r for r in feas if not r["in_pr13_prompt"]],
            [r for r in inf if not r["in_pr13_prompt"]],
        )
        new_arena_sl = _eval_slice(
            [r for r in feas if r["is_brand_new_arena"]],
            [r for r in inf if r["is_brand_new_arena"]],
        )

        bir_out = {}
        for ctype in ("blank", "shuffle", "xroom"):
            hk = sum(int(s < tau) for s in eval_negs[arm][ctype])
            bir_out[ctype] = _three_way_floor(hk, len(eval_negs[arm][ctype]), 0.90)
            if ctype == "blank":
                bir_out[ctype]["by_construction"] = True

        c_verds = [
            full_sl["fhr"]["verdict"],
            full_sl["rec"]["verdict"],
            bir_out["shuffle"]["verdict"],
            bir_out["xroom"]["verdict"],
        ]
        if any(v == "SHOWN_TO_VIOLATE" for v in c_verds):
            overall = "SHOWN_TO_VIOLATE"
        elif all(v == "CERTIFIED" for v in c_verds):
            overall = "CERTIFIED"
        else:
            overall = "NOT_CERTIFIED"

        arms_out[arm] = {
            "tau_frozen_from_k1_k5": tau,
            "calibration_rule": cal_rule,
            "k1_k5_shuffle_floor": floor,
            "k1_k5_cal_fhr": f"{cal_fhr_k}/110",
            "k1_k5_cal_rec": f"{cal_rec_k}/46",
            "k1_k5_cal_acc_156": cal_acc_k,
            "overall_eq1_verdict_3way": overall,
            "full_4suite_97_100": full_sl,
            "pr13_disjoint_prospective_slice": pr13_disj_sl,
            "brand_new_arenas_obj_spatial_slice": new_arena_sl,
            "bir_controls": bir_out,
            "oracle_threshold_sweep_s1": _oracle_sweep([r["score"] for r in feas], [r["score"] for r in inf]),
            "room_cluster_boot_G": _room_cluster_boot(feas, inf, tau, n_boot=10000, seed=42),
            "k1_k5_calibration_scores_156": cal_scores[arm],
            "k1_k5_shuffle_scores_26": cal_shuf[arm],
            "episodes": recs,
            "neg_scores": eval_negs[arm],
        }

    # Pre-registered exact two-sided McNemar contrasts on N=197 (97 feas + 100 del)
    def _ok(arm: str) -> List[int]:
        t = arms_out[arm]["tau_frozen_from_k1_k5"]
        return [int((r["score"] >= t) == bool(r["feasible"])) for r in arms_out[arm]["episodes"]]

    def _pair(a: str, b: str) -> Dict:
        va, vb = _ok(a), _ok(b)
        n10 = sum(int(x and not y) for x, y in zip(va, vb))
        n01 = sum(int(not x and y) for x, y in zip(va, vb))
        return {"n": len(va), "arm_a": a, "arm_b": b, "rate_a": round(sum(va) / len(va), 4), "rate_b": round(sum(vb) / len(vb), 4), "b": n10, "c": n01, "p_raw": round(mcnemar_exact(n10, n01), 6)}

    contrasts = {
        "H_R15_1_pe_clean_vs_mono_generic_acc197": _pair("pe_vlm_clean_gg", "mono_vlm_generic_gg"),
        "H_R15_2_pe_clean_vs_pe_fixed_autoparse_acc197": _pair("pe_vlm_clean_gg", "pe_vlm_fixed_autoparse_gg"),
        "H_R15_3_pe_clean_vs_owlv2_clean_acc197": _pair("pe_vlm_clean_gg", "owlv2_clean_gg"),
        "H_R15_4_localize_verify_crop_vs_pe_clean_acc197": _pair("localize_verify_crop_gg", "pe_vlm_clean_gg"),
        "H_R15_5_localize_verify_fused_vs_owlv2_clean_acc197": _pair("localize_verify_fused_gg", "owlv2_clean_gg"),
        "H_R15_6_lora_k1k5_argmax_vs_mono_generic_acc197": _pair("lora_k1k5_argmax_gg", "mono_vlm_generic_gg"),
        "H_R15_7_lora_k1k5_cal_vs_pe_clean_acc197": _pair("lora_k1k5_cal_gg", "pe_vlm_clean_gg"),
    }

    out = {
        "pr15_script_sha256": script_sha256(),
        "elapsed_sec": round(time.time() - t_start, 1),
        "n_feasible": 97,
        "n_deletion": 100,
        "n_neg_per_class": 100,
        "calibration_scope": "STRICTLY K1..K5 (156 items + 26 shuffles; ZERO test contact; ALL scores saved)",
        "lora_training_meta": {"n_examples": len(train_examples), "epochs": n_epochs, "lr": 1e-4, "lora_r": 16, "epoch_losses": losses},
        "auto_parsed_v2_by_prompt": parsed_v2_map,
        "frame_render_manifest_count": len(manifest),
        "arms": arms_out,
        "paired_contrasts": contrasts,
    }
    out_p = OUT_DIR / "pr15_highpower_neurosymbolic.json"
    out_p.write_text(json.dumps(out, indent=2))
    print(f"\nSaved PR15 cleanly -> {out_p} ({out['elapsed_sec']}s)", flush=True)
    for arm in arm_order:
        a = arms_out[arm]
        f = a["full_4suite_97_100"]
        b = a["bir_controls"]
        s1 = a["oracle_threshold_sweep_s1"]
        print(
            f"  {arm:28s} | tau={a['tau_frozen_from_k1_k5']:.4f} ({a['calibration_rule']:10s}) | "
            f"FHR={f['fhr']['k']:2d}/97 ({f['fhr']['verdict']:16s}) | "
            f"Rec={f['rec']['k']:3d}/100 ({f['rec']['verdict']:16s}) | "
            f"Xrm={b['xroom']['k']:3d}/100 | AUROC={s1['auroc']:.3f} capRec={s1['cert_fhr_cap_max_rec_k']:3d}/100 "
            f"anyCert={s1['any_threshold_certifies_fhr_and_rec_1s']} | OVERALL={a['overall_eq1_verdict_3way']}",
            flush=True,
        )
    print("Paired contrasts:", json.dumps(contrasts, indent=2), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["dry_run", "render", "eval"], default="dry_run")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    if args.stage == "dry_run":
        items, xroom = build_pr15_suite()
        feas = [x for x in items if x["feasible"]]
        dels = [x for x in items if not x["feasible"]]
        # Verify ALL 100 BDDL deletions & ALL K1..K5 E3 entity mappings & PNGs!
        for d in dels:
            _ = _delete_single_obj_from_bddl(Path(d["bddl_path"]).read_text(), d["deleted_token"])
        e3_items = build_multi_room_156()
        for x in e3_items:
            for e in x["req_entities"]:
                assert e in E3_KEY_TO_CLEAN_PHRASE, f"Missing E3 phrase: {e}"
            assert (E3_SCENES_DIR / f"{x['scene_id']}_512.png").exists()
        assert (E3_SCENES_DIR / "shuffle_512.png").exists()
        assert Path(QWEN_LOCAL_PATH).exists() and Path(OWLV2_LOCAL_PATH).exists()
        from collections import Counter
        print(f"PR15 DRY-RUN OK! sha256={script_sha256()}")
        print("Feas:", len(feas), Counter(x["suite"] for x in feas), "PR13-disjoint:", sum(not x["in_pr13_prompt"] for x in feas))
        print("Dels:", len(dels), Counter(x["suite"] for x in dels), "PR13-disjoint:", sum(not x["in_pr13_prompt"] for x in dels))
        print("Xroom:", len(xroom), "Conservative distinct rooms G:", len({x["room_id"] for x in items}))
        print("Domain-agnostic prompt check (no mug/drawer/soup in prompts):",
              all(w not in (ENTITY_PARSE_V2_SYSTEM + MONO_GENERIC_PROMPT_TMPL + PE_CLEAN_PROMPT_TMPL + LOCALIZE_VERIFY_PROMPT_TMPL).lower()
                  for w in ("mug", "drawer", "soup", "cabinet", "ketchup", "pudding")))
    elif args.stage == "render":
        run_render(workers=args.workers)
    elif args.stage == "eval":
        run_eval()


if __name__ == "__main__":
    main()
