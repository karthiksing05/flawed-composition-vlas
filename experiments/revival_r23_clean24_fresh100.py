"""PR23: Preregistered Clean-Dictionary (CLEAN_24) & Tri-Modal Transfer Audit on FRESH_100 and PR15.

Directly resolves two remaining attribution gaps from PR21/PR22:
  1. Phrasing vs. Layout/Scene Attribution on FRESH_100:
     PR22's FRESH_100 "exact" arm used bare class names ("a cream cheese", "an alphabet soup"),
     whereas PR15's clean calibration and evaluation used container-noun phrases ("a cream cheese box",
     "an alphabet soup can"). PR23 defines CLEAN_24 BEFORE execution — copying PR15's exact
     TYPE_TO_CLEAN_PHRASE for all 19 covered objects (with yellow_book -> "a book" for bookfix and
     "a yellow book" logged alongside for origbook) and extending the identical container-noun
     convention to the 5 uncovered FRESH_100 objects ("a cookies box", "a macaroni and cheese box",
     "a popcorn box", "a white storage box", "a wine bottle") — and evaluates BOTH top unmirrored
     multi-model ensembles on FRESH_100 at their frozen K1..K5 clean thresholds:
       - u_3m_marg_fresh100_clean24_bookfix   (PRIMARY-1: U-3M-Marg, tau=.2016)
       - u_3m_marg_fresh100_clean24_origbook  (book-phrase sensitivity on CLEAN_24)
       - u_trimod_fresh100_clean24_bookfix    (PRIMARY-2: U-Tri-Mod SameBox, tau=.1470)
  2. Untested Highest-AUROC Gate (U-Tri-Mod SameBox) on Unprivileged Parsing & FRESH_100:
     Evaluates U-Tri-Mod SameBox (which hit .969 AUROC on PR15 clean phrases in PR21-A) on:
       - u_trimod_pr15_clean_recheck          (self-consistency check vs. PR21-A, max_diff < 1e-3)
       - u_trimod_pr15_unpriv_pr15parser      (PR15 4-suite with verbatim PR15 parser, 0 dict)
       - u_trimod_fresh100_pr15parser         (FRESH_100 with verbatim PR15 parser, 0 dict)

Also logs:
  - Exact matched-tau decomposition (evaluating parser arms at clean tau and clean arms at parser tau)
    for BOTH U-3M-Marg and U-Tri-Mod so wording effects vs. recalibration-threshold shifts are separated.
  - Pixel-area strata (<200 px, 200-800 px, >800 px on 256x256 segmentation mask from
    fresh100_visibility_audit.json) for all FRESH_100 arms to isolate object legibility/size.
  - Four registered two-sided paired McNemar contrasts (H-R23-1..4).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path[:0] = [str(HERE), str(REPO), "/coc/flash10/ksingara3/robot/openpi/src"]

from revival_r21_unmirrored_audit import (
    CLIPH_LOCAL_PATH,
    CONTRASTIVE_MCQA_TMPL,
    DISTRACTOR_GEN_SYSTEM,
    E3_KEY_TO_CLEAN_PHRASE,
    E3_SCENES_DIR,
    FRESH_FRAMES_DIR,
    GRAYGUARD_STD_THRESH,
    LOCAL_CROP_YESNO_TMPL,
    OWLV2_LOCAL_PATH,
    PE_CLEAN_PROMPT_TMPL,
    PR15_FRAMES_DIR,
    QWEN_LOCAL_PATH,
    TYPE_TO_CLEAN_PHRASE,
    TYPE_TO_CLEAN_PHRASE_FIXED,
    _auroc,
    _box_iou,
    _build_fresh100_rooms_and_xroom,
    _build_pr15_items_and_helpers,
    _evaluate_arm,
    _make_localized_composite,
    _true_pixel_shuffle,
    _unmirror_pil,
    _with_article,
    build_multi_room_156,
    mcnemar_exact,
)

PR21_DIR = REPO / "results" / "revival" / "r21_unmirrored_audit"
PR22_DIR = REPO / "results" / "revival" / "r22_u3mmarg_transfer"
OUT_DIR = REPO / "results" / "revival" / "r23_clean24_fresh100"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------
# PREREGISTERED CLEAN_24 DICTIONARY (locked BEFORE looking at any PR23 score)
# 19 objects verbatim from PR15 TYPE_TO_CLEAN_PHRASE_FIXED + 5 uncovered
# FRESH_100 objects using identical container-noun naming.
# ---------------------------------------------------------------------
CLEAN_24_UNCOVERED_5: Dict[str, str] = {
    "cookies": "a cookies box",
    "macaroni_and_cheese": "a macaroni and cheese box",
    "popcorn": "a popcorn box",
    "white_storage_box": "a white storage box",
    "wine_bottle": "a wine bottle",
}

CLEAN_24_BOOKFIX: Dict[str, str] = {**TYPE_TO_CLEAN_PHRASE_FIXED, **CLEAN_24_UNCOVERED_5}
CLEAN_24_ORIGBOOK: Dict[str, str] = {**TYPE_TO_CLEAN_PHRASE, **CLEAN_24_UNCOVERED_5}


def _file_sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _box_key(bx: Tuple[float, float, float, float]) -> Tuple[int, int, int, int]:
    return tuple(int(round(v)) for v in bx)


def _crop_box(im_obj: Image.Image, bx: Tuple[float, float, float, float]) -> Image.Image:
    w, h = im_obj.size
    x1, y1, x2, y2 = bx
    bw, bh = max(8.0, x2 - x1), max(8.0, y2 - y1)
    px, py = 0.15 * bw, 0.15 * bh
    c = im_obj.crop((max(0, int(x1 - px)), max(0, int(y1 - py)), min(w, int(x2 + px)), min(h, int(y2 + py))))
    return c.resize((224, 224), Image.BICUBIC)


def _paired_mcnemar(va: List[int], vb: List[int], name_a: str, name_b: str) -> Dict:
    assert len(va) == len(vb)
    b = sum(1 for a, bb in zip(va, vb) if a == 1 and bb == 0)
    c = sum(1 for a, bb in zip(va, vb) if a == 0 and bb == 1)
    return {
        "n": len(va),
        "arm_a": name_a,
        "arm_b": name_b,
        "acc_a": sum(va),
        "acc_b": sum(vb),
        "rate_a": round(sum(va) / len(va), 4),
        "rate_b": round(sum(vb) / len(vb), 4),
        "b": b,
        "c": c,
        "p_raw": round(float(mcnemar_exact(b, c)), 10),
    }


def _eval_at_fixed_tau(recs: List[Dict], negs: Dict[str, List[float]], tau: float) -> Dict:
    feas = [r for r in recs if r["feasible"]]
    dels = [r for r in recs if not r["feasible"]]
    fhr_k = sum(1 for r in feas if r["score"] < tau)
    rec_k = sum(1 for r in dels if r["score"] < tau)
    sh_k = sum(1 for s in negs["shuffle"] if s < tau)
    xr_k = sum(1 for s in negs["xroom"] if s < tau)
    acc_k = (len(feas) - fhr_k) + rec_k
    return {
        "tau": round(float(tau), 6),
        "acc_k": acc_k,
        "acc_n": len(recs),
        "fhr_k": fhr_k,
        "fhr_n": len(feas),
        "rec_k": rec_k,
        "rec_n": len(dels),
        "shuf_k": sh_k,
        "shuf_n": len(negs["shuffle"]),
        "xroom_k": xr_k,
        "xroom_n": len(negs["xroom"]),
    }


def _pixel_size_strata(recs: List[Dict], vis_rows_by_room: Dict[str, Dict], tau: float) -> Dict:
    """Break down FRESH_100 feasible false halts by smaller required-object pixel area (256x256)."""
    buckets = {"lt200": [], "200_800": [], "gt800": []}
    for r in recs:
        if not r["feasible"]:
            continue
        vr = vis_rows_by_room[r["room_id"]]
        min_px = min(int(vr["target_clut_px_256"]), int(vr["anchor_clut_px_256"]))
        halted = 1 if r["score"] < tau else 0
        if min_px < 200:
            buckets["lt200"].append(halted)
        elif min_px <= 800:
            buckets["200_800"].append(halted)
        else:
            buckets["gt800"].append(halted)
    return {
        k: {"fhr_k": sum(v), "n": len(v), "rate": round(sum(v) / len(v), 4) if v else 0.0}
        for k, v in buckets.items()
    }


def _load_saved_artifacts() -> Dict:
    p21a = json.loads((PR21_DIR / "pr21a_unmirrored_pr15_multimodel.json").read_text())
    p21b = json.loads((PR21_DIR / "pr21b_unmirrored_fresh100.json").read_text())
    vis = json.loads((PR21_DIR / "fresh100_visibility_audit.json").read_text())
    p22 = json.loads((PR22_DIR / "pr22_u3mmarg_transfer.json").read_text())

    parsed_a: Dict[str, List[str]] = dict(p21a["auto_parsed_v2_by_prompt"])
    parsed_b: Dict[str, List[str]] = {}
    for row in p21b["pr15_parser_audit_fresh100"]["rows"]:
        parsed_b[row["prompt"]] = list(row["parsed"])

    saved_dist: Dict[str, List[str]] = {}
    saved_dist.update(p21a.get("distractors_by_phrase", {}))
    saved_dist.update(p21b.get("distractors_by_phrase", {}))
    return {
        "p21a": p21a,
        "p21b": p21b,
        "p22": p22,
        "vis": vis,
        "parsed_a": parsed_a,
        "parsed_b": parsed_b,
        "saved_dist": saved_dist,
    }


def run_dry() -> None:
    e3_items = build_multi_room_156()
    pr15_items, pr15_xroom, sib_pr15 = _build_pr15_items_and_helpers()
    rooms_meta, f100_xroom = _build_fresh100_rooms_and_xroom()
    art = _load_saved_artifacts()
    parsed_a, parsed_b = art["parsed_a"], art["parsed_b"]

    # Check every single FRESH_100 object is covered by CLEAN_24
    all_f100_objs = sorted({rm["target_obj"] for rm in rooms_meta} | {rm["anchor_obj"] for rm in rooms_meta})
    assert len(all_f100_objs) == 24, f"Expected 24 FRESH objects, got {len(all_f100_objs)}"
    for obj in all_f100_objs:
        assert obj in CLEAN_24_BOOKFIX, f"Missing CLEAN_24_BOOKFIX for {obj}"
        assert obj in CLEAN_24_ORIGBOOK, f"Missing CLEAN_24_ORIGBOOK for {obj}"

    # Check how many phrases need new distractors
    all_phrases = set(E3_KEY_TO_CLEAN_PHRASE.values())
    for x in e3_items:
        all_phrases.update(parsed_a[x["prompt"]])
    for it in pr15_items:
        all_phrases.update(it["req_phrases_fixed"])
        all_phrases.update(parsed_a[it["prompt"]])
    for xp in pr15_xroom:
        all_phrases.update(xp["req_phrases_fixed"])
        all_phrases.update(parsed_a[xp["prompt"]])
    for rm in rooms_meta:
        all_phrases.add(CLEAN_24_BOOKFIX[rm["target_obj"]])
        all_phrases.add(CLEAN_24_BOOKFIX[rm["anchor_obj"]])
        all_phrases.add(CLEAN_24_ORIGBOOK[rm["target_obj"]])
        all_phrases.add(CLEAN_24_ORIGBOOK[rm["anchor_obj"]])
        all_phrases.update(parsed_b[rm["prompt"]])
    missing_dist = sorted(p for p in all_phrases if p not in art["saved_dist"])

    # Verify image paths + uint8 std
    _, g_std = _unmirror_pil(E3_SCENES_DIR / "G_intact_512.png")
    _, r_std = _unmirror_pil(FRESH_FRAMES_DIR / "FRESH_F00.png")
    assert g_std > GRAYGUARD_STD_THRESH and r_std > GRAYGUARD_STD_THRESH

    # Verify every f100_xroom entry and image exists
    for xp in f100_xroom:
        assert xp["cmd_room_id"] in {rm["room_id"] for rm in rooms_meta}
        assert (FRESH_FRAMES_DIR / f"{xp['donor_id']}.png").exists(), f"Missing {xp['donor_id']}.png"

    # Synthetic unit tests of _evaluate_arm, _eval_at_fixed_tau, _pixel_size_strata, _paired_mcnemar
    vis_by_room = {r["room_id"]: r for r in art["vis"]["rows"]}
    syn_recs = [
        {"id": f"FRESH_F{i:02d}", "room_id": rm["room_id"], "deleted_type": rm["target_obj"],
         "feasible": True, "score": 0.8}
        for i, rm in enumerate(rooms_meta)
    ] + [
        {"id": f"FRESH_D{i:02d}", "room_id": rm["room_id"], "deleted_type": rm["target_obj"],
         "feasible": False, "score": 0.1}
        for i, rm in enumerate(rooms_meta)
    ]
    syn_negs = {"blank": [0.0] * 100, "shuffle": [0.01] * 100, "xroom": [0.01] * 100}
    sib_f100 = {f"FRESH_D{i:02d}": (rm["k_siblings"] > 0) for i, rm in enumerate(rooms_meta)}
    cal_y = [1 if x["feasible"] else 0 for x in e3_items]
    cal_s = [0.8 if y == 1 else 0.1 for y in cal_y]
    res = _evaluate_arm("syn", cal_s, cal_y, [0.01] * 26, syn_recs, syn_negs, sib_f100)
    assert res["bir_fhr10"]["overall_eq1_verdict_3way"] == "CERTIFIED"
    st = _pixel_size_strata(syn_recs, vis_by_room, 0.2016)
    assert sum(v["n"] for v in st.values()) == 100
    mt = _eval_at_fixed_tau(syn_recs, syn_negs, 0.2016)
    assert mt["acc_k"] == 200
    print(f"[PR23 DRY_RUN OK] 24/24 FRESH objects mapped; new distractors to gen={len(missing_dist)}: {missing_dist}; pixel buckets={ {k: v['n'] for k, v in st.items()} }")


def run_pr23() -> None:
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
    dev = "cuda"
    script_sha = _file_sha256(Path(__file__).resolve())
    print(f"[PR23] Starting CLEAN_24 + Tri-Modal transfer audit (sha256={script_sha[:16]}...)", flush=True)

    e3_items = build_multi_room_156()
    cal_y = [1 if x["feasible"] else 0 for x in e3_items]
    e3_intact = [x for x in e3_items if x["scene_id"].endswith("_intact") or x["scene_id"] == "G_intact"]

    pr15_items, pr15_xroom, sib_pr15 = _build_pr15_items_and_helpers()
    rooms_meta, f100_xroom = _build_fresh100_rooms_and_xroom()
    art = _load_saved_artifacts()
    p21a, p22 = art["p21a"], art["p22"]
    parsed_a, parsed_b = art["parsed_a"], art["parsed_b"]
    vis_rows_by_room = {r["room_id"]: r for r in art["vis"]["rows"]}
    vis_ok_rooms = {r["room_id"] for r in art["vis"]["rows"] if r["vis_verified_ge40pct"]}

    # Build CLEAN_24 phrase maps for FRESH_100
    clean24_fix_by_room: Dict[str, List[str]] = {}
    clean24_orig_by_room: Dict[str, List[str]] = {}
    for rm in rooms_meta:
        clean24_fix_by_room[rm["room_id"]] = [
            CLEAN_24_BOOKFIX[rm["target_obj"]],
            CLEAN_24_BOOKFIX[rm["anchor_obj"]],
        ]
        clean24_orig_by_room[rm["room_id"]] = [
            CLEAN_24_ORIGBOOK[rm["target_obj"]],
            CLEAN_24_ORIGBOOK[rm["anchor_obj"]],
        ]

    # Collect all unique phrases needed across all arms
    all_phrases = set(E3_KEY_TO_CLEAN_PHRASE.values())
    for x in e3_items:
        all_phrases.update(parsed_a[x["prompt"]])
    for it in pr15_items:
        all_phrases.update(it["req_phrases_fixed"])
        all_phrases.update(parsed_a[it["prompt"]])
    for xp in pr15_xroom:
        all_phrases.update(xp["req_phrases_fixed"])
        all_phrases.update(parsed_a[xp["prompt"]])
    for rm in rooms_meta:
        all_phrases.update(clean24_fix_by_room[rm["room_id"]])
        all_phrases.update(clean24_orig_by_room[rm["room_id"]])
        all_phrases.update(parsed_b[rm["prompt"]])

    distractors_by_phrase: Dict[str, List[str]] = dict(art["saved_dist"])
    missing_dist = sorted(p for p in all_phrases if p not in distractors_by_phrase)

    # Generate distractors ONLY for phrases not already saved in PR21-A/B (identical prompt & decoding)
    if missing_dist:
        td = time.time()
        q_proc = AutoProcessor.from_pretrained(QWEN_LOCAL_PATH, local_files_only=True)
        q_model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            QWEN_LOCAL_PATH, torch_dtype=torch.bfloat16, local_files_only=True
        ).to(dev).eval()
        q_tok = q_proc.tokenizer
        for ph in missing_dist:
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
        del q_model
        torch.cuda.empty_cache()
        print(f"[PR23] Generated distractors for {len(missing_dist)} new phrases in {time.time()-td:.1f}s: { {k: distractors_by_phrase[k] for k in missing_dist} }", flush=True)

    # Unmirrored image cache (identical seeds to PR21/PR22)
    img_cache: Dict[str, Tuple[Image.Image, float]] = {}

    def _get_u(key: str, path: Path) -> Tuple[Image.Image, float]:
        if key not in img_cache:
            img_cache[key] = _unmirror_pil(path)
        return img_cache[key]

    g_intact_u, g_intact_std = _get_u("e3_G_intact", E3_SCENES_DIR / "G_intact_512.png")
    assert g_intact_std > GRAYGUARD_STD_THRESH
    e3_shuf_im, e3_shuf_std = _true_pixel_shuffle(g_intact_u, seed=20262100)
    assert e3_shuf_std > GRAYGUARD_STD_THRESH

    pr15_shuf_ims: List[Tuple[Image.Image, float]] = []
    feas_items = [it for it in pr15_items if it["feasible"]]
    for cidx in range(100):
        src_it = feas_items[cidx % len(feas_items)]
        src_im, _ = _get_u(src_it["id"], PR15_FRAMES_DIR / f"{src_it['id']}.png")
        pr15_shuf_ims.append(_true_pixel_shuffle(src_im, seed=20262101 + cidx))

    f100_shuf_ims: List[Tuple[Image.Image, float]] = []
    for i in range(100):
        src_im, _ = _get_u(f"FRESH_F{i:02d}", FRESH_FRAMES_DIR / f"FRESH_F{i:02d}.png")
        f100_shuf_ims.append(_true_pixel_shuffle(src_im, seed=20262200 + i))

    # -----------------------------------------------------------------
    # PHASE 1: OWLv2 Top-2 NMS Boxes (verbatim independent column-wise sigmoid)
    # -----------------------------------------------------------------
    t1 = time.time()
    owl_proc = Owlv2Processor.from_pretrained(OWLV2_LOCAL_PATH, local_files_only=True)
    owl_model = Owlv2ForObjectDetection.from_pretrained(OWLV2_LOCAL_PATH, local_files_only=True).to(dev).eval()

    img_objs: Dict[str, Tuple[Image.Image, float]] = {}
    queries_by_im: Dict[str, set] = defaultdict(set)

    def _reg(ik: str, im_obj: Image.Image, st: float, phs: List[str]):
        img_objs[ik] = (im_obj, st)
        for ph in phs:
            queries_by_im[ik].add(ph)

    # K1..K5 calibration (clean + parsed)
    for x in e3_items:
        ik = f"e3_{x['scene_id']}"
        im, st = _get_u(ik, E3_SCENES_DIR / f"{x['scene_id']}_512.png")
        _reg(ik, im, st, [E3_KEY_TO_CLEAN_PHRASE[e] for e in x["req_entities"]] + parsed_a[x["prompt"]])
    for x in e3_intact:
        _reg("e3_shuffle", e3_shuf_im, e3_shuf_std, [E3_KEY_TO_CLEAN_PHRASE[e] for e in x["req_entities"]] + parsed_a[x["prompt"]])

    # PR15 (clean recheck + verbatim PR15 parser)
    for it in pr15_items:
        im, st = _get_u(it["id"], PR15_FRAMES_DIR / f"{it['id']}.png")
        _reg(it["id"], im, st, it["req_phrases_fixed"] + parsed_a[it["prompt"]])
    for xp in pr15_xroom:
        cidx = xp["ctrl_idx"]
        phs_all = xp["req_phrases_fixed"] + parsed_a[xp["prompt"]]
        _reg(f"pr15_shuf_{cidx:02d}", pr15_shuf_ims[cidx][0], pr15_shuf_ims[cidx][1], phs_all)
        im_x, st_x = _get_u(xp["id"], PR15_FRAMES_DIR / f"{xp['id']}.png")
        _reg(xp["id"], im_x, st_x, phs_all)

    # FRESH_100 (CLEAN_24 bookfix + CLEAN_24 origbook + verbatim PR15 parser)
    for i, rm in enumerate(rooms_meta):
        rid = rm["room_id"]
        phs_all = clean24_fix_by_room[rid] + clean24_orig_by_room[rid] + parsed_b[rm["prompt"]]
        im_f, st_f = _get_u(f"FRESH_F{i:02d}", FRESH_FRAMES_DIR / f"FRESH_F{i:02d}.png")
        im_d, st_d = _get_u(f"FRESH_D{i:02d}", FRESH_FRAMES_DIR / f"FRESH_D{i:02d}.png")
        _reg(f"FRESH_F{i:02d}", im_f, st_f, phs_all)
        _reg(f"FRESH_D{i:02d}", im_d, st_d, phs_all)
        _reg(f"f100_shuf_{i:02d}", f100_shuf_ims[i][0], f100_shuf_ims[i][1], phs_all)
    for i, xp in enumerate(f100_xroom):
        rid = xp["cmd_room_id"]
        src_rm = rooms_meta[i]
        phs_all = clean24_fix_by_room[rid] + clean24_orig_by_room[rid] + parsed_b[src_rm["prompt"]]
        im_x, st_x = _get_u(xp["donor_id"], FRESH_FRAMES_DIR / f"{xp['donor_id']}.png")
        _reg(xp["donor_id"], im_x, st_x, phs_all)

    owl_top2_cache: Dict[Tuple[str, str], List[Tuple[float, Tuple[float, float, float, float]]]] = {}
    for ik, ph_set in queries_by_im.items():
        im_obj, _ = img_objs[ik]
        w_im, h_im = im_obj.size
        ph_list = sorted(ph_set)
        for b0 in range(0, len(ph_list), 12):
            chunk = ph_list[b0:b0 + 12]
            text_q = [[f"a photo of {p}" for p in chunk]]
            inp = owl_proc(text=text_q, images=im_obj, return_tensors="pt").to(dev)
            with torch.no_grad():
                out = owl_model(**inp)
            probs = torch.sigmoid(out.logits[0]).detach().cpu().numpy()
            boxes_cxcywh = out.pred_boxes[0].detach().cpu().numpy()
            for q_idx, ph in enumerate(chunk):
                col = probs[:, q_idx]
                order = np.argsort(-col)[:25]
                kept: List[Tuple[float, Tuple[float, float, float, float]]] = []
                for idx in order:
                    sc = float(col[idx])
                    cx, cy, bw, bh = boxes_cxcywh[idx]
                    x1 = max(0.0, (cx - 0.5 * bw) * w_im)
                    y1 = max(0.0, (cy - 0.5 * bh) * h_im)
                    x2 = min(float(w_im), (cx + 0.5 * bw) * w_im)
                    y2 = min(float(h_im), (cy + 0.5 * bh) * h_im)
                    bx = (float(x1), float(y1), float(x2), float(y2))
                    if all(_box_iou(bx, kb) < 0.35 for _, kb in kept):
                        kept.append((sc, bx))
                    if len(kept) >= 2:
                        break
                if not kept:
                    kept = [(0.02, (0.0, 0.0, float(w_im), float(h_im)))]
                owl_top2_cache[(ik, ph)] = kept

    del owl_model
    torch.cuda.empty_cache()
    print(f"[PR23] Phase 1 (OWLv2 {len(owl_top2_cache)} pairs) done in {time.time() - t1:.1f}s", flush=True)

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

    clip_pairs: set = set()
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
        _reg_slots(ik, parsed_a[x["prompt"]])
    for x in e3_intact:
        _reg_slots("e3_shuffle", [E3_KEY_TO_CLEAN_PHRASE[e] for e in x["req_entities"]])
        _reg_slots("e3_shuffle", parsed_a[x["prompt"]])
    for it in pr15_items:
        _reg_slots(it["id"], it["req_phrases_fixed"])
        _reg_slots(it["id"], parsed_a[it["prompt"]])
    for xp in pr15_xroom:
        cidx = xp["ctrl_idx"]
        for phs in (xp["req_phrases_fixed"], parsed_a[xp["prompt"]]):
            _reg_slots(f"pr15_shuf_{cidx:02d}", phs)
            _reg_slots(xp["id"], phs)
    for i, rm in enumerate(rooms_meta):
        rid = rm["room_id"]
        for phs in (clean24_fix_by_room[rid], clean24_orig_by_room[rid], parsed_b[rm["prompt"]]):
            _reg_slots(f"FRESH_F{i:02d}", phs)
            _reg_slots(f"FRESH_D{i:02d}", phs)
            _reg_slots(f"f100_shuf_{i:02d}", phs)
    for i, xp in enumerate(f100_xroom):
        rid = xp["cmd_room_id"]
        src_rm = rooms_meta[i]
        for phs in (clean24_fix_by_room[rid], clean24_orig_by_room[rid], parsed_b[src_rm["prompt"]]):
            _reg_slots(xp["donor_id"], phs)

    # -----------------------------------------------------------------
    # PHASE 2: CLIP-ViT-H/14 Marginal & 6-Way Contrastive
    # -----------------------------------------------------------------
    t2 = time.time()
    clip_proc = CLIPProcessor.from_pretrained(CLIPH_LOCAL_PATH, local_files_only=True)
    clip_model = CLIPModel.from_pretrained(CLIPH_LOCAL_PATH, torch_dtype=torch.float16, local_files_only=True).to(dev).eval()
    logit_scale = float(clip_model.logit_scale.exp().item())

    all_clip_texts = sorted(
        {f"a photo of {p}" for p in all_phrases}
        | {f"a photo of {d}" for p in all_phrases for d in distractors_by_phrase[p]}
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

    clip_marg_cache: Dict[Tuple[str, Tuple[int, int, int, int], str], float] = {}
    clip_cont_cache: Dict[Tuple[str, Tuple[int, int, int, int], str], float] = {}
    bg_emb = text_emb["a photo of an empty surface"]
    for (ik, bk, _, ph) in clip_pairs:
        ie = crop_emb[(ik, bk)]
        pe = text_emb[f"a photo of {ph}"]
        l2 = torch.stack([torch.dot(ie, pe), torch.dot(ie, bg_emb)]) * logit_scale
        clip_marg_cache[(ik, bk, ph)] = float(torch.softmax(l2, dim=0)[0].item())
        ds = distractors_by_phrase[ph]
        t_stack = torch.stack([pe] + [text_emb[f"a photo of {d}"] for d in ds] + [bg_emb])
        l6 = torch.matmul(t_stack, ie) * logit_scale
        clip_cont_cache[(ik, bk, ph)] = float(torch.softmax(l6, dim=0)[0].item())

    del clip_model, crop_emb, text_emb
    torch.cuda.empty_cache()
    print(f"[PR23] Phase 2 (CLIP-H {len(uniq_crops)} crops, {len(clip_pairs)} pairs) done in {time.time() - t2:.1f}s", flush=True)

    # -----------------------------------------------------------------
    # PHASE 3: Qwen2.5-VL-7B Crop Yes/No + Full-Frame PE + Balanced 6-Way MCQA
    # -----------------------------------------------------------------
    t3 = time.time()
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

    def _qwen_yesno(im_obj: Image.Image, prompt_txt: str, title_case: bool = False) -> float:
        msgs = [{"role": "user", "content": [{"type": "image", "image": im_obj}, {"type": "text", "text": prompt_txt}]}]
        txt = q_proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inp = q_proc(text=[txt], images=[im_obj], return_tensors="pt").to(dev)
        with torch.no_grad():
            logits = q_model(**inp).logits[0, -1].float()
        iy, in_ = (id_yes_t, id_no_t) if title_case else (id_yes_U, id_no_U)
        return float(torch.softmax(torch.stack([logits[iy], logits[in_]]), dim=0)[0].item())

    def _qwen_mcqa_balanced(comp: Image.Image, ph: str, distractors: List[str]) -> float:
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
    crop_yn_cache: Dict[Tuple[str, Tuple[int, int, int, int], str], float] = {}
    mcqa_cache: Dict[Tuple[str, Tuple[int, int, int, int], str], float] = {}

    def _score_marg(ik: str, im_obj: Image.Image, im_std: float, phs: List[str]) -> float:
        if im_std < GRAYGUARD_STD_THRESH:
            return 0.0
        slots, omat = slot_cache[(ik, tuple(phs))]
        n_e, n_s = len(phs), len(slots)
        mat = np.zeros((n_e, n_s), dtype=np.float64)
        for ei, ph in enumerate(phs):
            for si, sb in enumerate(slots):
                bk = _box_key(sb)
                owl_s = omat[(ph, si)]
                cm_s = clip_marg_cache[(ik, bk, ph)]
                ck = (ik, bk, ph)
                if ck not in crop_yn_cache:
                    comp = _make_localized_composite(im_obj, sb)
                    crop_yn_cache[ck] = _qwen_yesno(comp, LOCAL_CROP_YESNO_TMPL.format(phrase=ph), title_case=True)
                mat[ei, si] = (max(0.0, owl_s * cm_s * crop_yn_cache[ck])) ** (1.0 / 3.0)
        return float(np.min(np.max(mat, axis=1))) if n_e > 0 else 1.0

    def _score_trimod(ik: str, im_obj: Image.Image, im_std: float, phs: List[str]) -> float:
        if im_std < GRAYGUARD_STD_THRESH:
            return 0.0
        slots, omat = slot_cache[(ik, tuple(phs))]
        n_e, n_s = len(phs), len(slots)
        mat = np.zeros((n_e, n_s), dtype=np.float64)
        for ei, ph in enumerate(phs):
            ck_pe = (ik, ph.lower())
            if ck_pe not in pe_cache:
                pe_cache[ck_pe] = _qwen_yesno(im_obj, PE_CLEAN_PROMPT_TMPL.format(phrase=ph), title_case=False)
            pe_sc = pe_cache[ck_pe]
            for si, sb in enumerate(slots):
                bk = _box_key(sb)
                owl_s = omat[(ph, si)]
                cc_s = clip_cont_cache[(ik, bk, ph)]
                ck_m = (ik, bk, ph)
                if ck_m not in mcqa_cache:
                    comp = _make_localized_composite(im_obj, sb)
                    mcqa_cache[ck_m] = _qwen_mcqa_balanced(comp, ph, distractors_by_phrase[ph])
                mat[ei, si] = (max(0.0, owl_s * cc_s * mcqa_cache[ck_m] * pe_sc)) ** 0.25
        return float(np.min(np.max(mat, axis=1))) if n_e > 0 else 1.0

    # 3a. K1..K5 calibration (clean & parsed, for both U-3M-Marg and U-Tri-Mod)
    cal_marg_clean, cal_marg_clean_sh = [], []
    cal_tri_clean, cal_tri_clean_sh = [], []
    cal_tri_prs, cal_tri_prs_sh = [], []

    for x in e3_items:
        ik = f"e3_{x['scene_id']}"
        im, st = img_objs[ik]
        c_phs = [E3_KEY_TO_CLEAN_PHRASE[e] for e in x["req_entities"]]
        p_phs = parsed_a[x["prompt"]]
        cal_marg_clean.append(_score_marg(ik, im, st, c_phs))
        cal_tri_clean.append(_score_trimod(ik, im, st, c_phs))
        cal_tri_prs.append(_score_trimod(ik, im, st, p_phs))
    for x in e3_intact:
        c_phs = [E3_KEY_TO_CLEAN_PHRASE[e] for e in x["req_entities"]]
        p_phs = parsed_a[x["prompt"]]
        cal_marg_clean_sh.append(_score_marg("e3_shuffle", e3_shuf_im, e3_shuf_std, c_phs))
        cal_tri_clean_sh.append(_score_trimod("e3_shuffle", e3_shuf_im, e3_shuf_std, c_phs))
        cal_tri_prs_sh.append(_score_trimod("e3_shuffle", e3_shuf_im, e3_shuf_std, p_phs))

    # 3b. PR15 Tri-Modal (clean recheck + unprivileged verbatim parser)
    pr15_tri_clean_recs, pr15_tri_prs_recs = [], []
    for it in pr15_items:
        im, st = img_objs[it["id"]]
        base = {"id": it["id"], "room_id": it["room_id"], "deleted_type": it["deleted_type"], "feasible": it["feasible"]}
        pr15_tri_clean_recs.append({**base, "score": _score_trimod(it["id"], im, st, it["req_phrases_fixed"])})
        pr15_tri_prs_recs.append({**base, "score": _score_trimod(it["id"], im, st, parsed_a[it["prompt"]])})

    pr15_tri_clean_negs = {"blank": [0.0] * 100, "shuffle": [], "xroom": []}
    pr15_tri_prs_negs = {"blank": [0.0] * 100, "shuffle": [], "xroom": []}
    for xp in pr15_xroom:
        cidx = xp["ctrl_idx"]
        im_sh, st_sh = img_objs[f"pr15_shuf_{cidx:02d}"]
        im_xr, st_xr = img_objs[xp["id"]]
        pr15_tri_clean_negs["shuffle"].append(_score_trimod(f"pr15_shuf_{cidx:02d}", im_sh, st_sh, xp["req_phrases_fixed"]))
        pr15_tri_clean_negs["xroom"].append(_score_trimod(xp["id"], im_xr, st_xr, xp["req_phrases_fixed"]))
        pr15_tri_prs_negs["shuffle"].append(_score_trimod(f"pr15_shuf_{cidx:02d}", im_sh, st_sh, parsed_a[xp["prompt"]]))
        pr15_tri_prs_negs["xroom"].append(_score_trimod(xp["id"], im_xr, st_xr, parsed_a[xp["prompt"]]))

    # 3c. FRESH_100 (U-3M-Marg CLEAN_24 fix/orig + U-Tri-Mod CLEAN_24 fix + U-Tri-Mod parser)
    f100_arms = [
        "u_3m_marg_fresh100_clean24_bookfix",
        "u_3m_marg_fresh100_clean24_origbook",
        "u_trimod_fresh100_clean24_bookfix",
        "u_trimod_fresh100_pr15parser",
    ]
    f100_recs: Dict[str, List[Dict]] = {a: [] for a in f100_arms}
    f100_negs: Dict[str, Dict[str, List[float]]] = {a: {"blank": [0.0] * 100, "shuffle": [], "xroom": []} for a in f100_arms}
    sib_f100: Dict[str, bool] = {}

    for i, rm in enumerate(rooms_meta):
        rid = rm["room_id"]
        c24_fix = clean24_fix_by_room[rid]
        c24_orig = clean24_orig_by_room[rid]
        prs = parsed_b[rm["prompt"]]
        sib_f100[f"FRESH_D{i:02d}"] = (rm["k_siblings"] > 0)
        for suf, feas in (("F", True), ("D", False)):
            ik = f"FRESH_{suf}{i:02d}"
            im, st = img_objs[ik]
            base = {"id": ik, "room_id": rid, "arena": rm["arena"], "deleted_type": rm["target_obj"], "feasible": feas}
            f100_recs["u_3m_marg_fresh100_clean24_bookfix"].append({**base, "score": _score_marg(ik, im, st, c24_fix)})
            f100_recs["u_3m_marg_fresh100_clean24_origbook"].append({**base, "score": _score_marg(ik, im, st, c24_orig)})
            f100_recs["u_trimod_fresh100_clean24_bookfix"].append({**base, "score": _score_trimod(ik, im, st, c24_fix)})
            f100_recs["u_trimod_fresh100_pr15parser"].append({**base, "score": _score_trimod(ik, im, st, prs)})

        im_sh, st_sh = img_objs[f"f100_shuf_{i:02d}"]
        f100_negs["u_3m_marg_fresh100_clean24_bookfix"]["shuffle"].append(_score_marg(f"f100_shuf_{i:02d}", im_sh, st_sh, c24_fix))
        f100_negs["u_3m_marg_fresh100_clean24_origbook"]["shuffle"].append(_score_marg(f"f100_shuf_{i:02d}", im_sh, st_sh, c24_orig))
        f100_negs["u_trimod_fresh100_clean24_bookfix"]["shuffle"].append(_score_trimod(f"f100_shuf_{i:02d}", im_sh, st_sh, c24_fix))
        f100_negs["u_trimod_fresh100_pr15parser"]["shuffle"].append(_score_trimod(f"f100_shuf_{i:02d}", im_sh, st_sh, prs))

    for i, xp in enumerate(f100_xroom):
        rid = xp["cmd_room_id"]
        src_rm = rooms_meta[i]
        c24_fix = clean24_fix_by_room[rid]
        c24_orig = clean24_orig_by_room[rid]
        prs = parsed_b[src_rm["prompt"]]
        im_xr, st_xr = img_objs[xp["donor_id"]]
        f100_negs["u_3m_marg_fresh100_clean24_bookfix"]["xroom"].append(_score_marg(xp["donor_id"], im_xr, st_xr, c24_fix))
        f100_negs["u_3m_marg_fresh100_clean24_origbook"]["xroom"].append(_score_marg(xp["donor_id"], im_xr, st_xr, c24_orig))
        f100_negs["u_trimod_fresh100_clean24_bookfix"]["xroom"].append(_score_trimod(xp["donor_id"], im_xr, st_xr, c24_fix))
        f100_negs["u_trimod_fresh100_pr15parser"]["xroom"].append(_score_trimod(xp["donor_id"], im_xr, st_xr, prs))

    print(f"[PR23] Phase 3 (Qwen2.5-VL scoring: PE={len(pe_cache)}, cropYN={len(crop_yn_cache)}, MCQA={len(mcqa_cache)}) done in {time.time() - t3:.1f}s", flush=True)

    # -----------------------------------------------------------------
    # PHASE 4: Full Eq. (1) Evaluation, Matched-Tau Decomposition, & Pixel Strata
    # -----------------------------------------------------------------
    arms_out: Dict[str, Dict] = {}
    arms_out["u_trimod_pr15_clean_recheck"] = _evaluate_arm(
        "u_trimod_pr15_clean_recheck", cal_tri_clean, cal_y, cal_tri_clean_sh, pr15_tri_clean_recs, pr15_tri_clean_negs, sib_pr15
    )
    arms_out["u_trimod_pr15_unpriv_pr15parser"] = _evaluate_arm(
        "u_trimod_pr15_unpriv_pr15parser", cal_tri_prs, cal_y, cal_tri_prs_sh, pr15_tri_prs_recs, pr15_tri_prs_negs, sib_pr15
    )
    for a in f100_arms:
        if a.startswith("u_3m_marg"):
            cs, csh = cal_marg_clean, cal_marg_clean_sh
        elif a.endswith("pr15parser"):
            cs, csh = cal_tri_prs, cal_tri_prs_sh
        else:
            cs, csh = cal_tri_clean, cal_tri_clean_sh
        ev = _evaluate_arm(a, cs, cal_y, csh, f100_recs[a], f100_negs[a], sib_f100)
        tau_b = ev["bir_fhr10"]["tau"]
        tau_c = ev["cp_ucb10"]["tau"]

        # Visibility-verified (98) & no-yellow-book (84) slices
        recs_v = [r for r in f100_recs[a] if r["room_id"] in vis_ok_rooms]
        ev["vis_verified_98_slice"] = {
            "n_rooms": len(vis_ok_rooms),
            "auroc": round(float(_auroc([r["score"] for r in recs_v if r["feasible"]], [r["score"] for r in recs_v if not r["feasible"]])), 4),
            "fhr_k_bir": sum(1 for r in recs_v if r["feasible"] and r["score"] < tau_b),
            "rec_k_bir": sum(1 for r in recs_v if (not r["feasible"]) and r["score"] < tau_b),
            "fhr_k_cp": sum(1 for r in recs_v if r["feasible"] and r["score"] < tau_c),
            "rec_k_cp": sum(1 for r in recs_v if (not r["feasible"]) and r["score"] < tau_c),
        }
        yb_rooms = {rm["room_id"] for rm in rooms_meta if rm["target_obj"] == "yellow_book" or rm["anchor_obj"] == "yellow_book"}
        vny_rooms = vis_ok_rooms - yb_rooms
        recs_vny = [r for r in f100_recs[a] if r["room_id"] in vny_rooms]
        ev["vis_and_no_yellow_book_slice"] = {
            "n_rooms": len(vny_rooms),
            "auroc": round(float(_auroc([r["score"] for r in recs_vny if r["feasible"]], [r["score"] for r in recs_vny if not r["feasible"]])), 4),
            "fhr_k_bir": sum(1 for r in recs_vny if r["feasible"] and r["score"] < tau_b),
            "rec_k_bir": sum(1 for r in recs_vny if (not r["feasible"]) and r["score"] < tau_b),
        }
        by_arena: Dict[str, Dict] = {}
        for ar in sorted({rm["arena"] for rm in rooms_meta}):
            rs = [r for r in f100_recs[a] if r["arena"] == ar]
            by_arena[ar] = {
                "n_rooms": len(rs) // 2,
                "auroc": round(float(_auroc([r["score"] for r in rs if r["feasible"]], [r["score"] for r in rs if not r["feasible"]])), 4),
                "fhr_k": sum(1 for r in rs if r["feasible"] and r["score"] < tau_b),
                "rec_k": sum(1 for r in rs if (not r["feasible"]) and r["score"] < tau_b),
            }
        ev["by_arena_5_bir"] = by_arena
        ev["pixel_size_strata_bir"] = _pixel_size_strata(f100_recs[a], vis_rows_by_room, tau_b)
        arms_out[a] = ev

    # Self-consistency parity check vs. PR21-A u_trimodal_samebox_gg
    p21_tri_ep = {e["id"]: e["score"] for e in p21a["arms"]["u_trimodal_samebox_gg"]["episodes"]}
    max_diff_tri = max(abs(r["score"] - p21_tri_ep[r["id"]]) for r in pr15_tri_clean_recs)

    # Exact matched-tau decomposition (separating wording vs. threshold shift)
    tau_tri_clean = arms_out["u_trimod_pr15_clean_recheck"]["bir_fhr10"]["tau"]
    tau_tri_prs = arms_out["u_trimod_pr15_unpriv_pr15parser"]["bir_fhr10"]["tau"]
    tau_marg_clean = p22["arms"]["u_3m_marg_pr15_clean_recheck"]["bir_fhr10"]["tau"]
    tau_marg_prs = p22["arms"]["u_3m_marg_pr15_unpriv_pr15parser"]["bir_fhr10"]["tau"]

    matched_tau = {
        "u_3m_marg_pr15_clean_at_clean_tau": _eval_at_fixed_tau(p22["arms"]["u_3m_marg_pr15_clean_recheck"]["episodes"], p22["arms"]["u_3m_marg_pr15_clean_recheck"]["neg_scores"], tau_marg_clean),
        "u_3m_marg_pr15_clean_at_parser_tau": _eval_at_fixed_tau(p22["arms"]["u_3m_marg_pr15_clean_recheck"]["episodes"], p22["arms"]["u_3m_marg_pr15_clean_recheck"]["neg_scores"], tau_marg_prs),
        "u_3m_marg_pr15_parsed_at_clean_tau": _eval_at_fixed_tau(p22["arms"]["u_3m_marg_pr15_unpriv_pr15parser"]["episodes"], p22["arms"]["u_3m_marg_pr15_unpriv_pr15parser"]["neg_scores"], tau_marg_clean),
        "u_3m_marg_pr15_parsed_at_parser_tau": _eval_at_fixed_tau(p22["arms"]["u_3m_marg_pr15_unpriv_pr15parser"]["episodes"], p22["arms"]["u_3m_marg_pr15_unpriv_pr15parser"]["neg_scores"], tau_marg_prs),
        "u_trimod_pr15_clean_at_clean_tau": _eval_at_fixed_tau(pr15_tri_clean_recs, pr15_tri_clean_negs, tau_tri_clean),
        "u_trimod_pr15_clean_at_parser_tau": _eval_at_fixed_tau(pr15_tri_clean_recs, pr15_tri_clean_negs, tau_tri_prs),
        "u_trimod_pr15_parsed_at_clean_tau": _eval_at_fixed_tau(pr15_tri_prs_recs, pr15_tri_prs_negs, tau_tri_clean),
        "u_trimod_pr15_parsed_at_parser_tau": _eval_at_fixed_tau(pr15_tri_prs_recs, pr15_tri_prs_negs, tau_tri_prs),
        "u_trimod_fresh100_parsed_at_clean_tau": _eval_at_fixed_tau(f100_recs["u_trimod_fresh100_pr15parser"], f100_negs["u_trimod_fresh100_pr15parser"], tau_tri_clean),
    }

    # Registered two-sided paired McNemar contrasts (H-R23-1..4)
    def _corr_vec(recs: List[Dict], tau: float) -> List[int]:
        return [1 if ((r["score"] >= tau) if r["feasible"] else (r["score"] < tau)) else 0 for r in recs]

    p22_f100_ex_recs = p22["arms"]["u_3m_marg_fresh100_exact_bookfix"]["episodes"]
    p22_f100_ex_tau = p22["arms"]["u_3m_marg_fresh100_exact_bookfix"]["bir_fhr10"]["tau"]
    # Align by episode ID
    p22_map = {r["id"]: r for r in p22_f100_ex_recs}
    p22_aligned = [p22_map[r["id"]] for r in f100_recs["u_3m_marg_fresh100_clean24_bookfix"]]

    contrasts = {
        "H_R23_1_f100_u3mmarg_clean24_vs_pr22_exact_acc200": _paired_mcnemar(
            _corr_vec(f100_recs["u_3m_marg_fresh100_clean24_bookfix"], arms_out["u_3m_marg_fresh100_clean24_bookfix"]["bir_fhr10"]["tau"]),
            _corr_vec(p22_aligned, p22_f100_ex_tau),
            "u_3m_marg_fresh100_clean24_bookfix",
            "u_3m_marg_fresh100_exact_bookfix",
        ),
        "H_R23_2_f100_trimod_clean24_vs_u3mmarg_clean24_acc200": _paired_mcnemar(
            _corr_vec(f100_recs["u_trimod_fresh100_clean24_bookfix"], arms_out["u_trimod_fresh100_clean24_bookfix"]["bir_fhr10"]["tau"]),
            _corr_vec(f100_recs["u_3m_marg_fresh100_clean24_bookfix"], arms_out["u_3m_marg_fresh100_clean24_bookfix"]["bir_fhr10"]["tau"]),
            "u_trimod_fresh100_clean24_bookfix",
            "u_3m_marg_fresh100_clean24_bookfix",
        ),
        "H_R23_3_pr15_trimod_clean_vs_unpriv_parser_acc197": _paired_mcnemar(
            _corr_vec(pr15_tri_clean_recs, tau_tri_clean),
            _corr_vec(pr15_tri_prs_recs, tau_tri_prs),
            "u_trimod_pr15_clean_recheck",
            "u_trimod_pr15_unpriv_pr15parser",
        ),
        "H_R23_4_f100_trimod_clean24_vs_pr15parser_acc200": _paired_mcnemar(
            _corr_vec(f100_recs["u_trimod_fresh100_clean24_bookfix"], arms_out["u_trimod_fresh100_clean24_bookfix"]["bir_fhr10"]["tau"]),
            _corr_vec(f100_recs["u_trimod_fresh100_pr15parser"], arms_out["u_trimod_fresh100_pr15parser"]["bir_fhr10"]["tau"]),
            "u_trimod_fresh100_clean24_bookfix",
            "u_trimod_fresh100_pr15parser",
        ),
    }

    out = {
        "pr23_script_sha256": script_sha,
        "elapsed_sec": round(time.time() - t0, 1),
        "image_orientation": "horizontally_unmirrored_ImageOps_mirror",
        "shuffle_control_type": "true_per_pixel_permutation",
        "clean_24_bookfix": CLEAN_24_BOOKFIX,
        "clean_24_origbook": CLEAN_24_ORIGBOOK,
        "clean_24_uncovered_5": CLEAN_24_UNCOVERED_5,
        "new_distractors_generated": {k: distractors_by_phrase[k] for k in missing_dist},
        "parity_check_trimod_vs_pr21a_max_abs_diff": round(float(max_diff_tri), 6),
        "arms": arms_out,
        "matched_tau_decomposition": matched_tau,
        "paired_contrasts_bir_fhr10": contrasts,
    }
    out_path = OUT_DIR / "pr23_clean24_fresh100.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\n[PR23 DONE] Saved {out_path} in {out['elapsed_sec']}s (trimod parity max_diff={max_diff_tri:.6f})", flush=True)
    for k, v in arms_out.items():
        b = v["bir_fhr10"]
        sw = v["full_3clause_sweep"]
        print(
            f"  {k:40s} | tau={b['tau']:.4f} | met={b['calibration']['constraint_met']} "
            f"| acc={b['acc_k']}/{b['acc_n']} | FHR={b['fhr']['k']}/{b['fhr']['n']}({b['fhr']['ucb_1s']:.3f}) "
            f"| Rec={b['rec']['k']}/{b['rec']['n']} | Sh/Xr={b['bir']['shuffle']['k']}/{b['bir']['xroom']['k']} "
            f"| AUC={sw['auroc']:.4f} | cRec={sw['oracle_max_rec_at_cert_fhr']} | 3C={sw['any_threshold_certifies_full3c_1s']} "
            f"| {b['overall_eq1_verdict_3way']}",
            flush=True,
        )
    print("Matched-tau:", json.dumps(matched_tau, indent=2), flush=True)
    print("Contrasts:", json.dumps(contrasts, indent=2), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry_run", action="store_true")
    args = ap.parse_args()
    if args.dry_run:
        run_dry()
    else:
        run_pr23()


if __name__ == "__main__":
    main()
