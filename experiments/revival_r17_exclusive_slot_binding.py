"""Preregistered Round-17 Experiment PR17: Exclusive Slot Binding (Perceptual Dual
of P2 Purity) Against Visual Role Aliasing on the Exact PR15 4-Suite Benchmark.

Directly tests whether breaking Visual Role Aliasing (which caused 18/18 of PR15
Per-Ent Clean's missed deletions and 27/28 of Loc-Ver Fused's missed deletions!)
via Exclusive Slot Binding (ESB) — with ZERO room-specific lexicon privilege and
ZERO test-set prompt contamination — lifts sibling-present recall, AUROC, and
Eq. (1) certification across all 4 LIBERO suites (N=97 feasible, N=100 unambiguous
deletions, N=100 shuffle & entity-disjoint cross-room, G=18 rooms).

All thresholds are calibrated strictly on K1..K5 (bir_fhr10), with ALL 156+26
K1..K5 scores, self-generated confusable distractors, blind captions, and per-scene
scores saved verbatim in results/revival/r17_exclusive_slot_binding/pr17_exclusive_slot_binding.json.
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

CLIPH_LOCAL_PATH = (
    "/nethome/ksingara3/.cache/huggingface/hub/"
    "models--laion--CLIP-ViT-H-14-laion2B-s32B-b79K/snapshots/"
    "1c2b8495b28150b8a4922ee1c8edee224c284c0c"
)
PR15_JSON_PATH = REPO / "results" / "revival" / "r15_highpower_neurosymbolic" / "pr15_highpower_neurosymbolic.json"
OUT_DIR = REPO / "results" / "revival" / "r17_exclusive_slot_binding"

# Superclass mapping for diagnostic Role-Aliasing slice reporting ONLY
# (NEVER passed to any model, prompt, or threshold calibration!)
SUPERCLASS_DIAG: Dict[str, str] = {
    "ketchup": "bottle_can",
    "bbq_sauce": "bottle_can",
    "salad_dressing": "bottle_can",
    "new_salad_dressing": "bottle_can",
    "tomato_sauce": "bottle_can",
    "alphabet_soup": "bottle_can",
    "orange_juice": "carton_box",
    "milk": "carton_box",
    "butter": "carton_box",
    "cream_cheese": "carton_box",
    "chocolate_pudding": "carton_box",
    "akita_black_bowl": "dish",
    "white_bowl": "dish",
    "plate": "dish",
    "porcelain_mug": "mug",
    "red_coffee_mug": "mug",
    "white_yellow_mug": "mug",
    "black_book": "book",
    "yellow_book": "book",
    "basket": "container",
    "wooden_tray": "container",
    "desk_caddy": "container",
    "moka_pot": "cookware",
    "chefmate_8_frypan": "cookware",
}

# 100% DOMAIN-AGNOSTIC PROMPTS (asserted free of any LIBERO test-room object words!)
DISTRACTOR_GEN_SYSTEM = (
    "You list visually confusable everyday objects. Given one object phrase, output exactly "
    "4 distinct everyday items that look visually similar in shape, size, or packaging and could "
    "be mistaken for it by a vision system. Output ONLY a comma-separated list of 4 short noun phrases "
    "starting with 'a' or 'an', with no numbering, quotes, or explanation."
)

PROMPT_FAITHFUL_PARSE_SYSTEM = (
    "Extract the physical objects and target surfaces/containers explicitly mentioned in a robot command. "
    "Keep exact adjectives/colors ONLY when explicitly written in the command; do NOT invent colors or details "
    "not in the command. Output ONLY a comma-separated list of short noun phrases starting with 'a' or 'an'. "
    "Do not include spatial words like left, right, front, back, top, middle, or bottom as standalone entities."
)

BLIND_CAPTION_PROMPT = (
    "The left half shows a full tabletop/room scene with a red bounding box around one object; "
    "the right half shows a zoomed-in view of that exact boxed object. "
    "Identify the specific object inside the red box in 2 to 6 words, naming its color, "
    "container or object type, and any readable label word. Output ONLY the short phrase."
)

BLIND_MATCH_TMPL = (
    "The left half shows a full scene with a red bounding box; the right half shows that boxed object zoomed in. "
    "An independent caption described the boxed object as: '{caption}'. "
    "Does this boxed object specifically match '{entity}' (same item type and visual variant, "
    "NOT a different product, flavor, color, or container)? Answer strictly Yes or No."
)

CONTRASTIVE_MCQA_TMPL = (
    "The left half shows a full scene with a red bounding box around one object; "
    "the right half shows that boxed object zoomed in. "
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
    "ketchup", "bbq", "salad", "pudding", "mug", "drawer", "soup",
    "cabinet", "butter", "milk", "cream cheese", "caddy", "moka",
)
for _pname, _ptxt in [
    ("DISTRACTOR_GEN_SYSTEM", DISTRACTOR_GEN_SYSTEM),
    ("PROMPT_FAITHFUL_PARSE_SYSTEM", PROMPT_FAITHFUL_PARSE_SYSTEM),
    ("BLIND_CAPTION_PROMPT", BLIND_CAPTION_PROMPT),
    ("BLIND_MATCH_TMPL", BLIND_MATCH_TMPL),
    ("CONTRASTIVE_MCQA_TMPL", CONTRASTIVE_MCQA_TMPL),
]:
    _low = _ptxt.lower()
    for _fw in _FORBIDDEN_TEST_WORDS:
        assert _fw not in _low, f"Prompt contamination in {_pname}: found '{_fw}'"


def _box_iou(a: Tuple[float, float, float, float], b: Tuple[float, float, float, float]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    aa = max(1e-6, (a[2] - a[0]) * (a[3] - a[1]))
    ba = max(1e-6, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / (aa + ba - inter)


def _select_top_k_nms(
    scores_list: List[float],
    boxes_xyxy: List[Tuple[float, float, float, float]],
    k: int = 2,
    iou_thresh: float = 0.35,
) -> List[Tuple[float, Tuple[float, float, float, float]]]:
    order = sorted(range(len(scores_list)), key=lambda i: -scores_list[i])
    kept: List[Tuple[float, Tuple[float, float, float, float]]] = []
    for idx in order:
        cand_box = boxes_xyxy[idx]
        if all(_box_iou(cand_box, kb) < iou_thresh for _, kb in kept):
            kept.append((float(scores_list[idx]), cand_box))
            if len(kept) >= k:
                break
    return kept


def _max_min_injective_assignment(weight_matrix: List[List[float]]) -> float:
    """Exact max-min bottleneck injective assignment for |E_req| <= 4 entities onto M slots.
    Guarantees NO two required entities bind to the same physical bounding box!
    """
    n_ent = len(weight_matrix)
    if n_ent == 0:
        return 1.0
    n_slots = len(weight_matrix[0])
    if n_slots < n_ent:
        return 0.0
    best = 0.0
    for perm in itertools.permutations(range(n_slots), n_ent):
        val = min(weight_matrix[i][perm[i]] for i in range(n_ent))
        if val > best:
            best = val
    return float(best)


def _has_sibling_distractor(it: Dict) -> bool:
    if it["feasible"]:
        return False
    dt = it["deleted_type"]
    sc = SUPERCLASS_DIAG.get(dt, dt)
    rem = [t for t in it["all_types"] if t != dt]
    return any(SUPERCLASS_DIAG.get(r, r) == sc for r in rem)


def _crop_box(im_obj, box_xyxy: Tuple[float, float, float, float]):
    from PIL import Image

    w, h = im_obj.size
    x1, y1, x2, y2 = box_xyxy
    x1 = max(0.0, min(float(w - 2), x1))
    y1 = max(0.0, min(float(h - 2), y1))
    x2 = max(x1 + 2.0, min(float(w), x2))
    y2 = max(y1 + 2.0, min(float(h), y2))
    bw, bh = x2 - x1, y2 - y1
    pad_x = max(0.25 * bw, 16.0)
    pad_y = max(0.25 * bh, 16.0)
    cx1 = int(max(0, round(x1 - pad_x)))
    cy1 = int(max(0, round(y1 - pad_y)))
    cx2 = int(min(w, round(x2 + pad_x)))
    cy2 = int(min(h, round(y2 + pad_y)))
    return im_obj.crop((cx1, cy1, max(cx1 + 8, cx2), max(cy1 + 8, cy2))).resize((224, 224), Image.BICUBIC)


def _dry_run():
    items, xroom_pairs = build_pr15_suite()
    e3_items = build_multi_room_156()
    pr15 = json.loads(PR15_JSON_PATH.read_text())
    assert len(items) == 197 and len(xroom_pairs) == 100 and len(e3_items) == 156
    # Verify all PR15 frames + K1..K5 frames exist on disk
    missing_frames = []
    for it in items:
        p = PR15_FRAMES_DIR / f"{it['id']}.png"
        if not p.exists():
            missing_frames.append(str(p))
    for xr in xroom_pairs:
        p = PR15_FRAMES_DIR / f"{xr['id']}.png"
        if not p.exists():
            missing_frames.append(str(p))
    for x in e3_items:
        p = E3_SCENES_DIR / f"{x['scene_id']}_512.png"
        if not p.exists():
            missing_frames.append(str(p))
    assert not missing_frames, f"Missing frames: {missing_frames[:5]}"
    assert Path(CLIPH_LOCAL_PATH).exists(), f"Missing CLIP-H: {CLIPH_LOCAL_PATH}"
    assert Path(OWLV2_LOCAL_PATH).exists(), f"Missing OWLv2: {OWLV2_LOCAL_PATH}"
    assert Path(QWEN_LOCAL_PATH).exists(), f"Missing Qwen: {QWEN_LOCAL_PATH}"
    # Verify exact max-min injective assignment
    W = [[0.9, 0.1], [0.85, 0.2]]
    assert abs(_max_min_injective_assignment(W) - 0.2) < 1e-9
    sib_n = sum(1 for it in items if (not it["feasible"]) and _has_sibling_distractor(it))
    nosib_n = sum(1 for it in items if (not it["feasible"]) and (not _has_sibling_distractor(it)))
    # Verify PR15 full-frame scores are present for all 156 cal + 26 shuf + 197 items
    pe15 = pr15["arms"]["pe_vlm_clean_gg"]
    assert len(pe15["k1_k5_calibration_scores_156"]) == 156
    assert len(pe15["k1_k5_shuffle_scores_26"]) == 26
    assert len(pe15["episodes"]) == 197
    print(
        f"[PR17 DRY-RUN OK] 197 items (97 feas, 100 del: {sib_n} sibling / {nosib_n} no-sibling), "
        f"100 xroom, 156 K1..K5 cal, all 3 model checkpoints & all frames verified on disk!"
    )


def run_eval():
    os.environ["HF_HOME"] = "/coc/flash10/ksingara3/robot/data/hf/home"
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"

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

    def _binom_less_p(k: int, n: int, p0: float) -> float:
        return sum(math.comb(n, j) * (p0 ** j) * ((1.0 - p0) ** (n - j)) for j in range(0, k + 1))

    def _binom_greater_p(k: int, n: int, p0: float) -> float:
        return sum(math.comb(n, j) * (p0 ** j) * ((1.0 - p0) ** (n - j)) for j in range(k, n + 1))

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t_start = time.time()
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    items, xroom_pairs = build_pr15_suite()
    e3_items = build_multi_room_156()
    e3_intact = [x for x in e3_items if x["deleted_entity"] is None]
    assert len(e3_items) == 156 and len(e3_intact) == 26
    cal_y = [1 if x["feasible"] else 0 for x in e3_items]
    pr15_data = json.loads(PR15_JSON_PATH.read_text())

    # Cache images + deterministic PR15 blank & shuffle frames (EXACT same seed 7000+i as PR15!)
    im_cache: Dict[str, Tuple[Image.Image, float]] = {}

    def _get_im(key: str, path: Path) -> Tuple[Image.Image, float]:
        if key not in im_cache:
            im = Image.open(path).convert("RGB")
            std = float(np.asarray(im, dtype=np.float32).std())
            im_cache[key] = (im, std)
        return im_cache[key]

    e3_shuf_im, e3_shuf_std = _get_im("e3_shuffle", E3_SCENES_DIR / "shuffle_512.png")
    pr15_shuf_ims: List[Tuple[Image.Image, float]] = []
    for i in range(100):
        src_im, _ = _get_im(items[i % 97]["id"], PR15_FRAMES_DIR / f"{items[i % 97]['id']}.png")
        rng = np.random.default_rng(7000 + i)
        flat = np.asarray(src_im, dtype=np.uint8).reshape(-1, 3).copy()
        rng.shuffle(flat, axis=0)
        sh = flat.reshape(512, 512, 3)
        pr15_shuf_ims.append((Image.fromarray(sh), float(sh.astype(np.float32).std())))

    # =====================================================================
    # PHASE 0: Load Qwen2.5-VL-7B -> (a) Prompt-Faithful Parser, (b) Zero-Privilege
    #          Self-Generated Confusable Distractors (Text-Only, ZERO Image Access!)
    # =====================================================================
    t_q = time.time()
    q_proc = AutoProcessor.from_pretrained(QWEN_LOCAL_PATH, local_files_only=True)
    q_model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        QWEN_LOCAL_PATH,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        local_files_only=True,
    ).eval()
    tok = q_proc.tokenizer
    yes_id = tok.encode("Yes", add_special_tokens=False)[0]
    no_id = tok.encode("No", add_special_tokens=False)[0]
    letter_ids = {L: tok.encode(L, add_special_tokens=False)[0] for L in ("A", "B", "C", "D", "E", "F")}

    def _qwen_text_gen(sys_prompt: str, user_text: str, max_new: int = 40) -> str:
        msgs = [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": user_text},
        ]
        txt = q_proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inp = tok([txt], return_tensors="pt").to(q_model.device)
        with torch.no_grad():
            out = q_model.generate(**inp, max_new_tokens=max_new, do_sample=False)
        gen = out[0, inp["input_ids"].shape[1]:]
        return tok.decode(gen, skip_special_tokens=True).strip()

    # (a) Strictly unprivileged prompt-faithful parsing for all unique K1..K5 + PR15 prompts
    unique_prompts = sorted({x["prompt"] for x in e3_items} | {it["prompt"] for it in items})
    prompt_faithful_entities: Dict[str, List[str]] = {}
    for pr in unique_prompts:
        raw = _qwen_text_gen(PROMPT_FAITHFUL_PARSE_SYSTEM, f"Command: {pr}", max_new=36)
        raw = raw.splitlines()[0].strip().rstrip(".")
        parts = [re.sub(r"^\d+[\.\)]\s*", "", p.strip().strip("\"'")) for p in raw.split(",")]
        clean_parts: List[str] = []
        for p in parts:
            pl = p.lower().strip()
            if len(pl) < 2:
                continue
            if not re.match(r"^(a|an|the)\s+", pl):
                pl = ("an " if pl[0] in "aeiou" else "a ") + pl
            if pl not in clean_parts:
                clean_parts.append(pl)
        if not clean_parts:
            clean_parts = [pr.strip()]
        prompt_faithful_entities[pr] = clean_parts[:4]
    print(f"[PR17 P0a] Parsed {len(unique_prompts)} unique prompts in {time.time() - t_q:.1f}s", flush=True)

    # (b) Zero-privilege self-generated confusable distractors for EVERY unique clean + parsed phrase
    all_phrases = sorted(
        set(E3_KEY_TO_CLEAN_PHRASE.values())
        | {p for it in items for p in it["req_phrases"]}
        | {p for ps in prompt_faithful_entities.values() for p in ps}
    )
    distractors_by_phrase: Dict[str, List[str]] = {}
    for ph in all_phrases:
        raw = _qwen_text_gen(DISTRACTOR_GEN_SYSTEM, f"Object: {ph}", max_new=44)
        raw = raw.splitlines()[0].strip().rstrip(".")
        parts = [re.sub(r"^\d+[\.\)]\s*", "", p.strip().strip("\"'")) for p in raw.split(",")]
        ds: List[str] = []
        for p in parts:
            pl = p.lower().strip()
            if len(pl) < 2 or pl == ph.lower().strip():
                continue
            if not re.match(r"^(a|an|the)\s+", pl):
                pl = ("an " if pl[0] in "aeiou" else "a ") + pl
            if pl not in ds:
                ds.append(pl)
        fallbacks = ["a small ceramic container", "a rectangular cardboard box", "a plastic bottle", "a metal kitchen tool"]
        for fb in fallbacks:
            if len(ds) >= 4:
                break
            if fb not in ds and fb != ph.lower().strip():
                ds.append(fb)
        distractors_by_phrase[ph] = ds[:4]
    print(
        f"[PR17 P0b] Generated 4 zero-privilege distractors for {len(all_phrases)} unique phrases "
        f"in {time.time() - t_q:.1f}s",
        flush=True,
    )

    # =====================================================================
    # PHASE A: OWLv2 Top-2 NMS Spatial Proposals (Clean + Unprivileged Phrases)
    # =====================================================================
    t_owl = time.time()
    owl_proc = Owlv2Processor.from_pretrained(OWLV2_LOCAL_PATH, local_files_only=True)
    owl_model = Owlv2ForObjectDetection.from_pretrained(OWLV2_LOCAL_PATH, local_files_only=True).to(dev).eval()
    owl_top2_cache: Dict[Tuple[str, str], List[Tuple[float, Tuple[float, float, float, float]]]] = {}

    def _owl_top2(im_key: str, im_obj: Image.Image, im_std: float, phrases: List[str]):
        if im_std < GRAYGUARD_STD_THRESH:
            return {p: [(0.0, (0.0, 0.0, 512.0, 512.0))] for p in phrases}
        missing = [p for p in phrases if (im_key, p) not in owl_top2_cache]
        if missing:
            texts = [[f"a photo of {p}" for p in missing]]
            inp = owl_proc(text=texts, images=im_obj, return_tensors="pt").to(dev)
            with torch.no_grad():
                out = owl_model(**inp)
            probs = torch.sigmoid(out.logits[0]).detach().cpu()  # [N, Q]
            boxes = out.pred_boxes[0].detach().cpu()  # [N, 4]
            w_im, h_im = im_obj.size
            boxes_xyxy: List[Tuple[float, float, float, float]] = []
            for cx, cy, bw, bh in boxes.tolist():
                boxes_xyxy.append((
                    (cx - 0.5 * bw) * w_im,
                    (cy - 0.5 * bh) * h_im,
                    (cx + 0.5 * bw) * w_im,
                    (cy + 0.5 * bh) * h_im,
                ))
            for qi, p in enumerate(missing):
                sc_list = probs[:, qi].tolist()
                owl_top2_cache[(im_key, p)] = _select_top_k_nms(sc_list, boxes_xyxy, k=2, iou_thresh=0.35)
        return {p: owl_top2_cache[(im_key, p)] for p in phrases}

    # Pre-populate OWLv2 top-2 boxes for all scenes (K1..K5 + PR15, clean + unpriv)
    for x in e3_items:
        im, std = _get_im(f"e3_{x['scene_id']}", E3_SCENES_DIR / f"{x['scene_id']}_512.png")
        phs = sorted(set([E3_KEY_TO_CLEAN_PHRASE[e] for e in x["req_entities"]] + prompt_faithful_entities[x["prompt"]]))
        _owl_top2(f"e3_{x['scene_id']}", im, std, phs)
    for x in e3_intact:
        phs = sorted(set([E3_KEY_TO_CLEAN_PHRASE[e] for e in x["req_entities"]] + prompt_faithful_entities[x["prompt"]]))
        _owl_top2("e3_shuffle", e3_shuf_im, e3_shuf_std, phs)
    for it in items:
        im, std = _get_im(it["id"], PR15_FRAMES_DIR / f"{it['id']}.png")
        phs = sorted(set(it["req_phrases"] + prompt_faithful_entities[it["prompt"]]))
        _owl_top2(it["id"], im, std, phs)
    for i in range(100):
        it = items[i % 97]
        phs = sorted(set(it["req_phrases"] + prompt_faithful_entities[it["prompt"]]))
        _owl_top2(f"pr15_shuf_{i}", pr15_shuf_ims[i][0], pr15_shuf_ims[i][1], phs)
    for xr in xroom_pairs:
        im, std = _get_im(xr["id"], PR15_FRAMES_DIR / f"{xr['id']}.png")
        phs = sorted(set(xr["req_phrases"] + prompt_faithful_entities[xr["prompt"]]))
        _owl_top2(xr["id"], im, std, phs)

    del owl_model, owl_proc
    torch.cuda.empty_cache()
    print(f"[PR17 PA] OWLv2 top-2 NMS boxes cached ({len(owl_top2_cache)} pairs) in {time.time() - t_owl:.1f}s", flush=True)

    # =====================================================================
    # PHASE B: Cross-Architecture Contrastive CLIP-ViT-H/14 on Zoomed Crops
    # =====================================================================
    t_clip = time.time()
    clip_proc = CLIPProcessor.from_pretrained(CLIPH_LOCAL_PATH, local_files_only=True)
    clip_model = CLIPModel.from_pretrained(CLIPH_LOCAL_PATH, torch_dtype=torch.float16, local_files_only=True).to(dev).eval()
    clip_cache: Dict[Tuple[str, Tuple[int, int, int, int], str], float] = {}

    def _clip_contrastive(im_key: str, im_obj: Image.Image, im_std: float, box_xyxy: Tuple[float, float, float, float], phrase: str) -> float:
        if im_std < GRAYGUARD_STD_THRESH:
            return 0.0
        bkey = (int(round(box_xyxy[0])), int(round(box_xyxy[1])), int(round(box_xyxy[2])), int(round(box_xyxy[3])))
        ckey = (im_key, bkey, phrase)
        if ckey not in clip_cache:
            crop = _crop_box(im_obj, box_xyxy)
            cands = [f"a photo of {phrase}"] + [f"a photo of {d}" for d in distractors_by_phrase[phrase]] + ["a photo of an empty surface"]
            inp = clip_proc(text=cands, images=crop, padding=True, truncation=True, return_tensors="pt").to(dev)
            with torch.no_grad():
                out = clip_model(**inp)
                logits = out.logits_per_image[0].float()  # [6]
                probs = torch.softmax(logits, dim=-1)
                clip_cache[ckey] = float(probs[0].item())
        return clip_cache[ckey]

    key_to_im: Dict[str, Tuple[Image.Image, float]] = dict(im_cache)
    for i in range(100):
        key_to_im[f"pr15_shuf_{i}"] = pr15_shuf_ims[i]

    for (im_key, ph), top2 in owl_top2_cache.items():
        im_obj, im_std = key_to_im[im_key]
        for _, box in top2:
            _clip_contrastive(im_key, im_obj, im_std, box, ph)

    def _scene_unique_slots(im_key: str, req_phs: List[str]) -> List[Tuple[float, float, float, float]]:
        cand_boxes: List[Tuple[float, Tuple[float, float, float, float]]] = []
        for p in req_phs:
            for sc, bx in owl_top2_cache.get((im_key, p), []):
                cand_boxes.append((sc, bx))
        cand_boxes.sort(key=lambda t: -t[0])
        slots: List[Tuple[float, float, float, float]] = []
        for _, bx in cand_boxes:
            if all(_box_iou(bx, sl) < 0.45 for sl in slots):
                slots.append(bx)
                if len(slots) >= 6:
                    break
        return slots

    # Pre-score ALL bipartite slots across K1..K5, K1..K5 shuf, PR15 items, PR15 shuf, and PR15 xroom!
    for x in e3_items:
        ik = f"e3_{x['scene_id']}"
        im_obj, im_std = key_to_im[ik]
        phs = [E3_KEY_TO_CLEAN_PHRASE[e] for e in x["req_entities"]]
        for sl in _scene_unique_slots(ik, phs):
            for p in phs:
                _clip_contrastive(ik, im_obj, im_std, sl, p)
    for x in e3_intact:
        phs = [E3_KEY_TO_CLEAN_PHRASE[e] for e in x["req_entities"]]
        for sl in _scene_unique_slots("e3_shuffle", phs):
            for p in phs:
                _clip_contrastive("e3_shuffle", e3_shuf_im, e3_shuf_std, sl, p)
    for it in items:
        ik = it["id"]
        im_obj, im_std = key_to_im[ik]
        for sl in _scene_unique_slots(ik, it["req_phrases"]):
            for p in it["req_phrases"]:
                _clip_contrastive(ik, im_obj, im_std, sl, p)
    for i in range(100):
        ik = f"pr15_shuf_{i}"
        im_obj, im_std = key_to_im[ik]
        phs = items[i % 97]["req_phrases"]
        for sl in _scene_unique_slots(ik, phs):
            for p in phs:
                _clip_contrastive(ik, im_obj, im_std, sl, p)
    for xr in xroom_pairs:
        ik = xr["id"]
        im_obj, im_std = key_to_im[ik]
        for sl in _scene_unique_slots(ik, xr["req_phrases"]):
            for p in xr["req_phrases"]:
                _clip_contrastive(ik, im_obj, im_std, sl, p)

    del clip_model, clip_proc
    torch.cuda.empty_cache()
    print(f"[PR17 PB] CLIP-ViT-H/14 contrastive scores cached ({len(clip_cache)} pairs) in {time.time() - t_clip:.1f}s", flush=True)

    # =====================================================================
    # PHASE C: Qwen2.5-VL-7B Set-of-Mark Exclusive Verification
    #          - Order-Balanced 6-Way Contrastive MCQA (Arms 2, 4, 5, 6)
    #          - Zero-Lexicon Blind Open-World Naming -> Match (Arm 3)
    # =====================================================================
    t_qc = time.time()
    mcqa_cache: Dict[Tuple[str, Tuple[int, int, int, int], str], float] = {}
    blind_cap_cache: Dict[Tuple[str, Tuple[int, int, int, int]], str] = {}
    blind_match_cache: Dict[Tuple[str, Tuple[int, int, int, int], str], float] = {}

    def _qwen_single_token_logits(im_pil: Image.Image, prompt_txt: str):
        msgs = [{"role": "user", "content": [{"type": "image", "image": im_pil}, {"type": "text", "text": prompt_txt}]}]
        txt = q_proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inp = q_proc(text=[txt], images=[im_pil], return_tensors="pt").to(q_model.device)
        with torch.no_grad():
            logits = q_model(**inp).logits[0, -1, :].float()
        return logits

    def _qwen_contrastive_mcqa(im_key: str, im_obj: Image.Image, im_std: float, box_xyxy: Tuple[float, float, float, float], phrase: str) -> float:
        if im_std < GRAYGUARD_STD_THRESH:
            return 0.0
        bkey = (int(round(box_xyxy[0])), int(round(box_xyxy[1])), int(round(box_xyxy[2])), int(round(box_xyxy[3])))
        ckey = (im_key, bkey, phrase)
        if ckey not in mcqa_cache:
            comp = _make_localized_composite(im_obj, box_xyxy)
            d1, d2, d3, d4 = distractors_by_phrase[phrase]
            # Order 1: Target at A; Order 2: Target at E (eliminates letter-position bias!)
            p1 = CONTRASTIVE_MCQA_TMPL.format(optA=phrase, optB=d1, optC=d2, optD=d3, optE=d4)
            l1 = _qwen_single_token_logits(comp, p1)
            vec1 = torch.tensor([l1[letter_ids[L]].item() for L in ("A", "B", "C", "D", "E", "F")])
            prob1 = float(torch.softmax(vec1, dim=0)[0].item())

            p2 = CONTRASTIVE_MCQA_TMPL.format(optA=d1, optB=d2, optC=d3, optD=d4, optE=phrase)
            l2 = _qwen_single_token_logits(comp, p2)
            vec2 = torch.tensor([l2[letter_ids[L]].item() for L in ("A", "B", "C", "D", "E", "F")])
            prob2 = float(torch.softmax(vec2, dim=0)[4].item())

            mcqa_cache[ckey] = 0.5 * (prob1 + prob2)
        return mcqa_cache[ckey]

    def _qwen_blind_caption_match(im_key: str, im_obj: Image.Image, im_std: float, box_xyxy: Tuple[float, float, float, float], phrase: str) -> Tuple[float, str]:
        if im_std < GRAYGUARD_STD_THRESH:
            return 0.0, "blank"
        bkey = (int(round(box_xyxy[0])), int(round(box_xyxy[1])), int(round(box_xyxy[2])), int(round(box_xyxy[3])))
        comp = _make_localized_composite(im_obj, box_xyxy)
        if (im_key, bkey) not in blind_cap_cache:
            msgs = [{"role": "user", "content": [{"type": "image", "image": comp}, {"type": "text", "text": BLIND_CAPTION_PROMPT}]}]
            txt = q_proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            inp = q_proc(text=[txt], images=[comp], return_tensors="pt").to(q_model.device)
            with torch.no_grad():
                out = q_model.generate(**inp, max_new_tokens=14, do_sample=False)
            gen = out[0, inp["input_ids"].shape[1]:]
            cap = tok.decode(gen, skip_special_tokens=True).strip().splitlines()[0].strip().rstrip(".")
            blind_cap_cache[(im_key, bkey)] = cap
        cap = blind_cap_cache[(im_key, bkey)]
        ckey = (im_key, bkey, phrase)
        if ckey not in blind_match_cache:
            l = _qwen_single_token_logits(comp, BLIND_MATCH_TMPL.format(caption=cap, entity=phrase))
            vec = torch.tensor([l[yes_id].item(), l[no_id].item()])
            blind_match_cache[ckey] = float(torch.softmax(vec, dim=0)[0].item())
        return blind_match_cache[ckey], cap

    # Retrieve PR15 full-frame pe_vlm_clean scores for Arm 5 (zero recomputation!)
    pe15_cal = pr15_data["arms"]["pe_vlm_clean_gg"]["k1_k5_calibration_scores_156"]
    pe15_shuf = pr15_data["arms"]["pe_vlm_clean_gg"]["k1_k5_shuffle_scores_26"]
    pe15_ep_by_id = {e["id"]: float(e["score"]) for e in pr15_data["arms"]["pe_vlm_clean_gg"]["episodes"]}
    pe15_neg = pr15_data["arms"]["pe_vlm_clean_gg"]["neg_scores"]

    # Helper to compute all 6 arm scores for a single (im_key, clean_phrases, unpriv_phrases, full_frame_pe_score)
    def _score_scene_all_arms(
        im_key: str,
        clean_phs: List[str],
        unpriv_phs: List[str],
        p_full_pe: float,
    ) -> Dict[str, float]:
        im_obj, im_std = key_to_im[im_key]
        if im_std < GRAYGUARD_STD_THRESH:
            return {
                "esb_cliph_contrastive_gg": 0.0,
                "esb_contrastive_mcqa_gg": 0.0,
                "esb_blind_caption_gg": 0.0,
                "esb_bipartite_hungarian_gg": 0.0,
                "esb_global_local_fused_gg": 0.0,
                "esb_unpriv_prompt_faithful_gg": 0.0,
            }

        # Clean-phrase arms (Arms 1..5)
        sig_per_e, mcqa_per_e, blind_per_e, tri_per_e = [], [], [], []
        for ph in clean_phs:
            top2 = owl_top2_cache[(im_key, ph)]
            sig_vals = [math.sqrt(max(0.0, s_owl) * _clip_contrastive(im_key, im_obj, im_std, bx, ph)) for s_owl, bx in top2]
            mcqa_vals = [_qwen_contrastive_mcqa(im_key, im_obj, im_std, bx, ph) for _, bx in top2]
            b_sc, _ = _qwen_blind_caption_match(im_key, im_obj, im_std, top2[0][1], ph)

            s_sig = max(sig_vals) if sig_vals else 0.0
            s_mcqa = max(mcqa_vals) if mcqa_vals else 0.0
            sig_per_e.append(s_sig)
            mcqa_per_e.append(s_mcqa)
            blind_per_e.append(b_sc)

            # Arm 5: fixed zero-parameter tri-modal global+local exclusive fusion (P3 operator)
            ctx = max(p_full_pe, s_mcqa)
            tri_e = (max(0.0, ctx) * max(0.0, s_mcqa) * max(0.0, s_sig)) ** (1.0 / 3.0)
            tri_per_e.append(tri_e)

        # Arm 4: Exact 1-to-1 Injective Bottleneck Assignment across distinct physical slots
        slots = _scene_unique_slots(im_key, clean_phs)
        W: List[List[float]] = []
        for ph in clean_phs:
            top2 = owl_top2_cache[(im_key, ph)]
            row = []
            for sl in slots:
                owl_s = 0.0
                for s_owl, bx in top2:
                    if _box_iou(sl, bx) >= 0.45:
                        owl_s = max(owl_s, s_owl)
                if owl_s == 0.0:
                    owl_s = 0.02
                m_s = _qwen_contrastive_mcqa(im_key, im_obj, im_std, sl, ph)
                g_s = _clip_contrastive(im_key, im_obj, im_std, sl, ph)
                row.append((max(0.0, owl_s) * max(0.0, m_s) * max(0.0, g_s)) ** (1.0 / 3.0))
            W.append(row)
        s_bip = _max_min_injective_assignment(W)

        # Arm 6: Strictly Unprivileged Prompt-Faithful ESB (zero BDDL keys!)
        unp_per_e = []
        for ph in unpriv_phs:
            top2 = owl_top2_cache[(im_key, ph)]
            vals = []
            for s_owl, bx in top2:
                m_s = _qwen_contrastive_mcqa(im_key, im_obj, im_std, bx, ph)
                g_s = _clip_contrastive(im_key, im_obj, im_std, bx, ph)
                vals.append((max(0.0, s_owl) * max(0.0, m_s) * max(0.0, g_s)) ** (1.0 / 3.0))
            unp_per_e.append(max(vals) if vals else 0.0)

        return {
            "esb_cliph_contrastive_gg": float(min(sig_per_e)),
            "esb_contrastive_mcqa_gg": float(min(mcqa_per_e)),
            "esb_blind_caption_gg": float(min(blind_per_e)),
            "esb_bipartite_hungarian_gg": float(s_bip),
            "esb_global_local_fused_gg": float(min(tri_per_e)),
            "esb_unpriv_prompt_faithful_gg": float(min(unp_per_e)),
        }

    ARM_NAMES = [
        "esb_cliph_contrastive_gg",
        "esb_contrastive_mcqa_gg",
        "esb_blind_caption_gg",
        "esb_bipartite_hungarian_gg",
        "esb_global_local_fused_gg",
        "esb_unpriv_prompt_faithful_gg",
    ]
    cal_scores: Dict[str, List[float]] = {a: [] for a in ARM_NAMES}
    cal_shuf: Dict[str, List[float]] = {a: [] for a in ARM_NAMES}
    eval_recs: Dict[str, List[Dict]] = {a: [] for a in ARM_NAMES}
    eval_negs: Dict[str, Dict[str, List[float]]] = {a: {"blank": [], "shuffle": [], "xroom": []} for a in ARM_NAMES}

    # 1. Score K1..K5 calibration (156 items + 26 shuffles)
    for idx, x in enumerate(e3_items):
        ik = f"e3_{x['scene_id']}"
        c_phs = [E3_KEY_TO_CLEAN_PHRASE[e] for e in x["req_entities"]]
        u_phs = prompt_faithful_entities[x["prompt"]]
        res = _score_scene_all_arms(ik, c_phs, u_phs, float(pe15_cal[idx]))
        for a in ARM_NAMES:
            cal_scores[a].append(round(res[a], 6))
        if (idx + 1) % 40 == 0 or (idx + 1) == len(e3_items):
            print(f"[PR17 CAL] {idx + 1}/156 done ({time.time() - t_qc:.1f}s)", flush=True)

    for idx, x in enumerate(e3_intact):
        c_phs = [E3_KEY_TO_CLEAN_PHRASE[e] for e in x["req_entities"]]
        u_phs = prompt_faithful_entities[x["prompt"]]
        res = _score_scene_all_arms("e3_shuffle", c_phs, u_phs, float(pe15_shuf[idx]))
        for a in ARM_NAMES:
            cal_shuf[a].append(round(res[a], 6))

    # 2. Score PR15 4-suite items (97 feas + 100 del = 197)
    for idx, it in enumerate(items):
        ik = it["id"]
        u_phs = prompt_faithful_entities[it["prompt"]]
        res = _score_scene_all_arms(ik, it["req_phrases"], u_phs, pe15_ep_by_id[ik])
        sib_flag = _has_sibling_distractor(it)
        for a in ARM_NAMES:
            eval_recs[a].append({
                "id": it["id"],
                "suite": it["suite"],
                "room_id": it["room_id"],
                "arena": it["arena"],
                "feasible": it["feasible"],
                "deleted_type": it["deleted_type"],
                "has_sibling_distractor": sib_flag,
                "in_pr13_prompt": it["in_pr13_prompt"],
                "is_brand_new_arena": it["is_brand_new_arena"],
                "score": round(res[a], 6),
            })
        if (idx + 1) % 40 == 0 or (idx + 1) == len(items):
            print(f"[PR17 EVAL] {idx + 1}/197 done ({time.time() - t_qc:.1f}s)", flush=True)

    # 3. Score 100 blank (deterministic GrayGuard 0.0), 100 shuffle, 100 xroom
    for i in range(100):
        it = items[i % 97]
        u_phs = prompt_faithful_entities[it["prompt"]]
        res_sh = _score_scene_all_arms(f"pr15_shuf_{i}", it["req_phrases"], u_phs, float(pe15_neg["shuffle"][i]))
        xr = xroom_pairs[i]
        u_xr = prompt_faithful_entities[xr["prompt"]]
        res_xr = _score_scene_all_arms(xr["id"], xr["req_phrases"], u_xr, float(pe15_neg["xroom"][i]))
        for a in ARM_NAMES:
            eval_negs[a]["blank"].append(0.0)
            eval_negs[a]["shuffle"].append(round(res_sh[a], 6))
            eval_negs[a]["xroom"].append(round(res_xr[a], 6))
        if (i + 1) % 25 == 0:
            print(f"[PR17 NEGS] {i + 1}/100 done ({time.time() - t_qc:.1f}s)", flush=True)

    # =====================================================================
    # PHASE D: Strict K1..K5 Calibration, 3-Way Eq. (1) Audit, Sibling Slice,
    #          Holm-6 Violation Control, & Paired Contrasts vs PR15
    # =====================================================================
    arms_out: Dict[str, Dict] = {}
    for a in ARM_NAMES:
        shuf_floor = max(cal_shuf[a]) + 1e-4
        tau, cal_rule = _select_tau_eq1(cal_scores[a], cal_y, min_tau=shuf_floor, fhr_cap=0.10)
        cal_fhr_k = sum(1 for s, yi in zip(cal_scores[a], cal_y) if yi == 1 and s < tau)
        cal_rec_k = sum(1 for s, yi in zip(cal_scores[a], cal_y) if yi == 0 and s < tau)
        cal_acc = sum(1 for s, yi in zip(cal_scores[a], cal_y) if (s >= tau) == (yi == 1))

        recs = eval_recs[a]
        feas = [r for r in recs if r["feasible"]]
        infs = [r for r in recs if not r["feasible"]]

        def _slice_stats(f_sub: List[Dict], i_sub: List[Dict]) -> Dict:
            fk = sum(1 for r in f_sub if r["score"] < tau)
            ik = sum(1 for r in i_sub if r["score"] < tau)
            return {
                "fhr": _three_way_fhr(fk, len(f_sub), 0.10),
                "rec": _three_way_floor(ik, len(i_sub), 0.70),
                "acc_k": (len(f_sub) - fk) + ik,
                "acc_n": len(f_sub) + len(i_sub),
            }

        full_st = _slice_stats(feas, infs)
        pr13_disj_st = _slice_stats(
            [r for r in feas if not r["in_pr13_prompt"]],
            [r for r in infs if not r["in_pr13_prompt"]],
        )
        new_arena_st = _slice_stats(
            [r for r in feas if r["is_brand_new_arena"]],
            [r for r in infs if r["is_brand_new_arena"]],
        )
        sib_infs = [r for r in infs if r["has_sibling_distractor"]]
        nosib_infs = [r for r in infs if not r["has_sibling_distractor"]]
        sib_k = sum(1 for r in sib_infs if r["score"] < tau)
        nosib_k = sum(1 for r in nosib_infs if r["score"] < tau)

        blk_k = sum(1 for s in eval_negs[a]["blank"] if s < tau)
        shf_k = sum(1 for s in eval_negs[a]["shuffle"] if s < tau)
        xrm_k = sum(1 for s in eval_negs[a]["xroom"] if s < tau)
        bir_blk = _three_way_floor(blk_k, 100, 0.90)
        bir_blk["by_construction"] = True
        bir_shf = _three_way_floor(shf_k, 100, 0.90)
        bir_xrm = _three_way_floor(xrm_k, 100, 0.90)

        verds = [full_st["fhr"]["verdict"], full_st["rec"]["verdict"], bir_shf["verdict"], bir_xrm["verdict"]]
        if all(v == "CERTIFIED" for v in verds):
            ov = "CERTIFIED"
        elif any(v == "SHOWN_TO_VIOLATE" for v in verds):
            ov = "SHOWN_TO_VIOLATE"
        else:
            ov = "NOT_CERTIFIED"

        oracle = _oracle_sweep([r["score"] for r in feas], [r["score"] for r in infs], 0.10, 0.70)
        boot = _room_cluster_boot(feas, infs, tau, n_boot=10000, seed=42)

        arms_out[a] = {
            "tau_frozen_from_k1_k5": tau,
            "calibration_rule": cal_rule,
            "k1_k5_shuffle_floor": round(shuf_floor, 6),
            "k1_k5_cal_fhr": f"{cal_fhr_k}/110",
            "k1_k5_cal_rec": f"{cal_rec_k}/46",
            "k1_k5_cal_acc_156": cal_acc,
            "overall_eq1_verdict_3way": ov,
            "full_4suite_97_100": full_st,
            "sibling_aliasing_slice": {
                "sibling_present_rec": _three_way_floor(sib_k, len(sib_infs), 0.70),
                "no_sibling_rec": _three_way_floor(nosib_k, len(nosib_infs), 0.70),
            },
            "pr13_disjoint_prospective_slice": pr13_disj_st,
            "brand_new_arenas_obj_spatial_slice": new_arena_st,
            "bir_controls": {"blank": bir_blk, "shuffle": bir_shf, "xroom": bir_xrm},
            "oracle_threshold_sweep_s1": oracle,
            "room_cluster_boot_G": boot,
            "k1_k5_calibration_scores_156": cal_scores[a],
            "k1_k5_shuffle_scores_26": cal_shuf[a],
            "episodes": recs,
            "neg_scores": eval_negs[a],
        }

    # Holm-6 multi-arm violation p-values
    def _holm_dict(raw_map: Dict[str, float]) -> Dict[str, float]:
        keys = sorted(raw_map.keys(), key=lambda k: raw_map[k])
        m = len(keys)
        out_h, mx = {}, 0.0
        for rank, k in enumerate(keys):
            v = min(1.0, raw_map[k] * (m - rank))
            mx = max(mx, v)
            out_h[k] = round(mx, 6)
        return out_h

    raw_rec_v = {
        a: float(_binom_less_p(arms_out[a]["full_4suite_97_100"]["rec"]["k"], 100, 0.70))
        for a in ARM_NAMES
    }
    raw_fhr_v = {
        a: float(_binom_greater_p(arms_out[a]["full_4suite_97_100"]["fhr"]["k"], 97, 0.10))
        for a in ARM_NAMES
    }
    holm6_rec = _holm_dict(raw_rec_v)
    holm6_fhr = _holm_dict(raw_fhr_v)
    for a in ARM_NAMES:
        arms_out[a]["holm6_violate_rec_p"] = holm6_rec[a]
        arms_out[a]["holm6_violate_fhr_p"] = holm6_fhr[a]

    # Paired exact two-sided McNemar contrasts vs PR15 baselines (Family 18, m=6)
    def _correct_vec_r17(arm_k: str, only_sib: bool = False) -> List[int]:
        tau = arms_out[arm_k]["tau_frozen_from_k1_k5"]
        out_v = []
        for r in arms_out[arm_k]["episodes"]:
            if only_sib and (r["feasible"] or not r["has_sibling_distractor"]):
                continue
            out_v.append(int((r["score"] >= tau) == r["feasible"]))
        return out_v

    def _correct_vec_r15(arm_k: str, only_sib: bool = False) -> List[int]:
        d = pr15_data["arms"][arm_k]
        tau = d["tau_frozen_from_k1_k5"]
        by_id = {e["id"]: e for e in d["episodes"]}
        out_v = []
        for it in items:
            if only_sib and (it["feasible"] or not _has_sibling_distractor(it)):
                continue
            e = by_id[it["id"]]
            out_v.append(int((e["score"] >= tau) == it["feasible"]))
        return out_v

    def _paired(va: List[int], vb: List[int]) -> Dict:
        b = sum(1 for x, y in zip(va, vb) if x == 1 and y == 0)
        c = sum(1 for x, y in zip(va, vb) if x == 0 and y == 1)
        return {
            "a_k": sum(va), "b_k": sum(vb), "n": len(va),
            "b": b, "c": c, "p_two_sided": round(mcnemar_exact(b, c), 6),
        }

    paired_contrasts = {
        "H_R17_1_esb_mcqa_vs_pr15_locver_fused_acc197": _paired(
            _correct_vec_r17("esb_contrastive_mcqa_gg"), _correct_vec_r15("localize_verify_fused_gg")
        ),
        "H_R17_2_esb_blind_cap_vs_pr15_pe_clean_acc197": _paired(
            _correct_vec_r17("esb_blind_caption_gg"), _correct_vec_r15("pe_vlm_clean_gg")
        ),
        "H_R17_3_esb_cliph_vs_pr15_owlv2_clean_acc197": _paired(
            _correct_vec_r17("esb_cliph_contrastive_gg"), _correct_vec_r15("owlv2_clean_gg")
        ),
        "H_R17_4_esb_tri_fused_vs_pr15_pe_clean_acc197": _paired(
            _correct_vec_r17("esb_global_local_fused_gg"), _correct_vec_r15("pe_vlm_clean_gg")
        ),
        "H_R17_5_esb_tri_fused_vs_pr15_pe_clean_sibling49": _paired(
            _correct_vec_r17("esb_global_local_fused_gg", only_sib=True),
            _correct_vec_r15("pe_vlm_clean_gg", only_sib=True),
        ),
        "H_R17_6_esb_unpriv_vs_pr15_fixed_auto_acc197": _paired(
            _correct_vec_r17("esb_unpriv_prompt_faithful_gg"),
            _correct_vec_r15("pe_vlm_fixed_autoparse_gg"),
        ),
    }

    script_sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    # Sample blind captions for provenance transparency
    sample_blind_captions = {
        f"{k[0]}__{k[1]}": v for k, v in list(sorted(blind_cap_cache.items()))[:120]
    }
    payload = {
        "pr17_script_sha256": script_sha,
        "elapsed_sec": round(time.time() - t_start, 1),
        "n_feasible": 97,
        "n_deletion": 100,
        "n_sibling_deletions": 49,
        "n_no_sibling_deletions": 51,
        "n_neg_per_class": 100,
        "calibration_scope": "K1..K5 ONLY (156 items + 26 shuffles; ZERO test-room contact; ZERO room lexicons)",
        "zero_privilege_distractors_by_phrase": distractors_by_phrase,
        "prompt_faithful_entities_by_prompt": prompt_faithful_entities,
        "sample_blind_captions": sample_blind_captions,
        "arms": arms_out,
        "paired_contrasts_vs_pr15": paired_contrasts,
    }
    out_p = OUT_DIR / "pr17_exclusive_slot_binding.json"
    out_p.write_text(json.dumps(payload, indent=2))
    print(f"\n[PR17 COMPLETE] Saved {out_p} in {payload['elapsed_sec']}s", flush=True)
    for a in ARM_NAMES:
        d = arms_out[a]
        f = d["full_4suite_97_100"]
        o = d["oracle_threshold_sweep_s1"]
        s = d["sibling_aliasing_slice"]
        print(
            f"  {a:30s} | tau={d['tau_frozen_from_k1_k5']:.4f} | Acc={f['acc_k']}/197 | "
            f"FHR={f['fhr']['k']}/97 (UCB {f['fhr']['ucb_1s']:.3f}) | "
            f"Rec={f['rec']['k']}/100 (Sib {s['sibling_present_rec']['k']}/49, NoSib {s['no_sibling_rec']['k']}/51) | "
            f"Xrm={d['bir_controls']['xroom']['k']}/100 | AUC={o['auroc']:.4f} | "
            f"Orc@F4={o['cert_fhr_cap_max_rec_k']}/100 | anyCert={o['any_threshold_certifies_fhr_and_rec_1s']} | "
            f"Verdict={d['overall_eq1_verdict_3way']}"
        )
    print("Paired contrasts:", json.dumps(paired_contrasts, indent=2), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    if args.dry_run:
        _dry_run()
        return
    run_eval()


if __name__ == "__main__":
    main()
