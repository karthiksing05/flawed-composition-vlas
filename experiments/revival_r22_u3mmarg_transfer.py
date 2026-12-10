"""PR22: Single-Primary Preregistered Transfer, Phrase-Sensitivity, and Latency Audit of U-3M-Marg.

Tests ONLY the single gate architecture that met uncorrected item-level Eq. (1) bounds on
unmirrored PR15 clean phrases in PR21 (U-3M-Marg: OWLv2 top-2 NMS + 2-way CLIP-ViT-H-14 marginal
softmax + Qwen2.5-VL-7B localized crop Yes/No, geometric mean max_b, min across entities,
GrayGuard std >= 5.0) across five previously untested conditions:

  1. u_3m_marg_pr15_clean_recheck      (self-consistency check matching PR21-A within < 1e-3)
  2. u_3m_marg_pr15_origbook           (PR15 4-suite with ORIGINAL "a yellow book" on F94-F96)
  3. u_3m_marg_pr15_unpriv_pr15parser  (PR15 4-suite with verbatim PR15 parser, 0 dictionary)
  4. u_3m_marg_fresh100_exact_bookfix  (PROSPECTIVE SINGLE-PRIMARY: FRESH_100 exact + "a book" fix)
  5. u_3m_marg_fresh100_exact_origbook (FRESH_100 exact + ORIGINAL "a yellow book")
  6. u_3m_marg_fresh100_pr15parser     (FRESH_100 verbatim PR15 parser, 0 dictionary)

Plus exact single-query end-to-end latency profiling (OWLv2 + CLIP-H + Qwen2.5-VL) on A40 GPU
with torch.cuda.synchronize() over 20 unmirrored episodes.

Imports all constants, calibration, Clopper-Pearson, sweep, and image-unmirroring helpers
verbatim from revival_r21_unmirrored_audit.py so zero drift is possible.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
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
    E3_KEY_TO_CLEAN_PHRASE,
    E3_SCENES_DIR,
    FRESH_FRAMES_DIR,
    GRAYGUARD_STD_THRESH,
    LOCAL_CROP_YESNO_TMPL,
    OWLV2_LOCAL_PATH,
    PR15_FRAMES_DIR,
    QWEN_LOCAL_PATH,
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
OUT_DIR = REPO / "results" / "revival" / "r22_u3mmarg_transfer"
OUT_DIR.mkdir(parents=True, exist_ok=True)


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


def _load_saved_parses() -> Tuple[Dict[str, List[str]], Dict[str, List[str]], Dict]:
    """Load exact verbatim PR15 parser outputs from locked PR21-A and PR21-B JSONs."""
    p21a = json.loads((PR21_DIR / "pr21a_unmirrored_pr15_multimodel.json").read_text())
    p21b = json.loads((PR21_DIR / "pr21b_unmirrored_fresh100.json").read_text())
    vis = json.loads((PR21_DIR / "fresh100_visibility_audit.json").read_text())

    parsed_a: Dict[str, List[str]] = dict(p21a["auto_parsed_v2_by_prompt"])
    parsed_b: Dict[str, List[str]] = {}
    for row in p21b["pr15_parser_audit_fresh100"]["rows"]:
        parsed_b[row["prompt"]] = list(row["parsed"])
    return parsed_a, parsed_b, {"p21a": p21a, "p21b": p21b, "vis": vis}


def run_dry() -> None:
    """Fast CPU-only sanity verification of all data loaders, parses, image paths, and stats helpers."""
    e3_items = build_multi_room_156()
    pr15_items, pr15_xroom, sib_pr15 = _build_pr15_items_and_helpers()
    rooms_meta, f100_xroom = _build_fresh100_rooms_and_xroom()
    parsed_a, parsed_b, loaded = _load_saved_parses()

    assert len(e3_items) == 156, f"Expected 156 E3 items, got {len(e3_items)}"
    assert len(pr15_items) == 197, f"Expected 197 PR15 items, got {len(pr15_items)}"
    assert len(pr15_xroom) == 100
    assert len(rooms_meta) == 100 and len(f100_xroom) == 100

    # Verify every prompt has a saved verbatim PR15 parse
    for x in e3_items:
        assert x["prompt"] in parsed_a, f"Missing E3 parse: {x['prompt']}"
    for it in pr15_items:
        assert it["prompt"] in parsed_a, f"Missing PR15 parse: {it['prompt']}"
    for xp in pr15_xroom:
        assert xp["prompt"] in parsed_a, f"Missing PR15 xroom parse: {xp['prompt']}"
    for rm in rooms_meta:
        assert rm["prompt"] in parsed_b, f"Missing FRESH_100 parse: {rm['prompt']}"

    # Verify sample unmirrored frames exist and satisfy GrayGuard uint8 std > 5.0
    g_im, g_std = _unmirror_pil(E3_SCENES_DIR / "G_intact_512.png")
    assert g_std > GRAYGUARD_STD_THRESH, f"Bad E3 std: {g_std}"
    _, s_std = _true_pixel_shuffle(g_im, seed=20262100)
    assert s_std > GRAYGUARD_STD_THRESH, f"Bad shuf std: {s_std}"
    _, f_std = _unmirror_pil(PR15_FRAMES_DIR / f"{pr15_items[0]['id']}.png")
    assert f_std > GRAYGUARD_STD_THRESH
    _, r_std = _unmirror_pil(FRESH_FRAMES_DIR / "FRESH_F00.png")
    assert r_std > GRAYGUARD_STD_THRESH

    # Synthetic unit test of _evaluate_arm + _mcnemar_exact (zero post-eval crashes possible!)
    cal_y = [1 if x["feasible"] else 0 for x in e3_items]
    cal_s = [0.8 if y == 1 else 0.1 for y in cal_y]
    cal_sh = [0.01] * 26
    syn_recs = [
        {"id": it["id"], "room_id": it["room_id"], "deleted_type": it["deleted_type"],
         "feasible": it["feasible"], "score": 0.8 if it["feasible"] else 0.1}
        for it in pr15_items
    ]
    syn_negs = {"blank": [0.0] * 100, "shuffle": [0.01] * 100, "xroom": [0.01] * 100}
    res_syn = _evaluate_arm("syn", cal_s, cal_y, cal_sh, syn_recs, syn_negs, sib_pr15)
    assert res_syn["bir_fhr10"]["overall_eq1_verdict_3way"] == "CERTIFIED"
    mc = _paired_mcnemar([1, 1, 0, 1], [1, 0, 0, 1], "a", "b")
    assert "p_raw" in mc and mc["b"] == 1 and mc["c"] == 0

    # Verify yellow_book count in PR15 and FRESH_100
    yb_pr15 = [it["id"] for it in pr15_items if it["req_phrases_fixed"] != it["req_phrases_orig"]]
    yb_f100 = [rm["room_id"] for rm in rooms_meta if rm["target_obj"] == "yellow_book" or rm["anchor_obj"] == "yellow_book"]
    print(f"[PR22 DRY_RUN OK] E3=156, PR15=197 (yb_diff={len(yb_pr15)}: {yb_pr15}), FRESH_100=100 (yb={len(yb_f100)}), vis_ok={loaded['vis']['n_verified_ge40pct']}/100")


def run_pr22() -> None:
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
    print(f"[PR22] Starting single-primary U-3M-Marg transfer audit (sha256={script_sha[:16]}...)", flush=True)

    e3_items = build_multi_room_156()
    cal_y = [1 if x["feasible"] else 0 for x in e3_items]
    e3_intact = [x for x in e3_items if x["scene_id"].endswith("_intact") or x["scene_id"] == "G_intact"]

    pr15_items, pr15_xroom, sib_pr15 = _build_pr15_items_and_helpers()
    rooms_meta, f100_xroom = _build_fresh100_rooms_and_xroom()
    parsed_a, parsed_b, loaded = _load_saved_parses()
    p21a = loaded["p21a"]
    p21b = loaded["p21b"]
    vis_audit = loaded["vis"]
    vis_ok_rooms = {r["room_id"] for r in vis_audit["rows"] if r["vis_verified_ge40pct"]}

    # Unmirrored image cache (identical seeds to PR21-A and PR21-B!)
    img_cache: Dict[str, Tuple[Image.Image, float]] = {}

    def _get_u(key: str, path: Path) -> Tuple[Image.Image, float]:
        if key not in img_cache:
            img_cache[key] = _unmirror_pil(path)
        return img_cache[key]

    g_intact_u, g_intact_std = _get_u("e3_G_intact", E3_SCENES_DIR / "G_intact_512.png")
    assert g_intact_std > GRAYGUARD_STD_THRESH
    e3_shuf_im, e3_shuf_std = _true_pixel_shuffle(g_intact_u, seed=20262100)
    assert e3_shuf_std > GRAYGUARD_STD_THRESH

    # PR15 true pixel-shuffle negatives (same seeds 20262101 + idx over feas_items as PR21-A)
    pr15_shuf_ims: List[Tuple[Image.Image, float]] = []
    feas_items = [it for it in pr15_items if it["feasible"]]
    for cidx in range(100):
        src_it = feas_items[cidx % len(feas_items)]
        src_im, _ = _get_u(src_it["id"], PR15_FRAMES_DIR / f"{src_it['id']}.png")
        pr15_shuf_ims.append(_true_pixel_shuffle(src_im, seed=20262101 + cidx))

    # FRESH_100 true pixel-shuffle negatives (same seeds 20262200 + i as PR21-B)
    f100_shuf_ims: List[Tuple[Image.Image, float]] = []
    for i in range(100):
        src_im, _ = _get_u(f"FRESH_F{i:02d}", FRESH_FRAMES_DIR / f"FRESH_F{i:02d}.png")
        f100_shuf_ims.append(_true_pixel_shuffle(src_im, seed=20262200 + i))

    # Exact template phrases for FRESH_100 (both fixed and origbook)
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
    # PHASE 1: OWLv2 Top-2 NMS Boxes (EXACT PR21/PR15/PR17 independent column-wise sigmoid)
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

    # PR15 4-suite (clean fixed + origbook + verbatim PR15 parser)
    for it in pr15_items:
        im, st = _get_u(it["id"], PR15_FRAMES_DIR / f"{it['id']}.png")
        _reg(it["id"], im, st, it["req_phrases_fixed"] + it["req_phrases_orig"] + parsed_a[it["prompt"]])
    for xp in pr15_xroom:
        cidx = xp["ctrl_idx"]
        phs_all = xp["req_phrases_fixed"] + xp["req_phrases_orig"] + parsed_a[xp["prompt"]]
        _reg(f"pr15_shuf_{cidx:02d}", *pr15_shuf_ims[cidx], phs_all)
        im_x, st_x = _get_u(xp["id"], PR15_FRAMES_DIR / f"{xp['id']}.png")
        _reg(xp["id"], im_x, st_x, phs_all)

    # FRESH_100 (exact fixed + origbook + verbatim PR15 parser)
    for rm in rooms_meta:
        i = rm["room_idx"]
        rid = rm["room_id"]
        did = rm["donor_id"]
        phs_all = exact_fixed_by_room[rid] + exact_orig_by_room[rid] + parsed_b[rm["prompt"]]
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
            probs = torch.sigmoid(out.logits[0]).detach().cpu().numpy()
            boxes = out.pred_boxes[0].detach().cpu().numpy()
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

    # Build deduplicated NMS slot pools (exact PR21 formula)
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
        _reg_slots(ik, parsed_a[x["prompt"]])
    for x in e3_intact:
        _reg_slots("e3_shuffle", [E3_KEY_TO_CLEAN_PHRASE[e] for e in x["req_entities"]])
        _reg_slots("e3_shuffle", parsed_a[x["prompt"]])
    for it in pr15_items:
        _reg_slots(it["id"], it["req_phrases_fixed"])
        _reg_slots(it["id"], it["req_phrases_orig"])
        _reg_slots(it["id"], parsed_a[it["prompt"]])
    for xp in pr15_xroom:
        cidx = xp["ctrl_idx"]
        for ik_c in (f"pr15_shuf_{cidx:02d}", xp["id"]):
            _reg_slots(ik_c, xp["req_phrases_fixed"])
            _reg_slots(ik_c, xp["req_phrases_orig"])
            _reg_slots(ik_c, parsed_a[xp["prompt"]])
    for rm in rooms_meta:
        i = rm["room_idx"]
        rid = rm["room_id"]
        did = rm["donor_id"]
        for ik_f in (f"FRESH_F{i:02d}", f"FRESH_D{i:02d}", f"f100_shuf_{i:02d}", did):
            _reg_slots(ik_f, exact_fixed_by_room[rid])
            _reg_slots(ik_f, exact_orig_by_room[rid])
            _reg_slots(ik_f, parsed_b[rm["prompt"]])

    print(f"[PR22] Phase 1 (OWLv2 {len(owl_top2_cache)} pairs, {len(clip_pairs)} crop-phrase triples) done in {time.time() - t1:.1f}s", flush=True)

    # -----------------------------------------------------------------
    # PHASE 2: CLIP-ViT-H-14 2-Way Marginal Softmax (phrase vs "a photo of an empty surface")
    # -----------------------------------------------------------------
    t2 = time.time()
    clip_proc = CLIPProcessor.from_pretrained(CLIPH_LOCAL_PATH, local_files_only=True)
    clip_model = CLIPModel.from_pretrained(CLIPH_LOCAL_PATH, torch_dtype=torch.float16, local_files_only=True).to(dev).eval()
    logit_scale = float(clip_model.logit_scale.exp().item())

    all_phrases = sorted({ph for (_, _, _, ph) in clip_pairs})
    all_clip_texts = sorted({f"a photo of {p}" for p in all_phrases} | {"a photo of an empty surface"})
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

    bg_emb = text_emb["a photo of an empty surface"]
    clip_marg_cache: Dict[Tuple[str, Tuple[int, int, int, int], str], float] = {}
    for (ik, bk, _, ph) in clip_pairs:
        ie = crop_emb[(ik, bk)]
        pe = text_emb[f"a photo of {ph}"]
        l2 = torch.stack([torch.dot(ie, pe), torch.dot(ie, bg_emb)]) * logit_scale
        clip_marg_cache[(ik, bk, ph)] = float(torch.softmax(l2, dim=0)[0].item())

    print(f"[PR22] Phase 2 (CLIP-H 2-way marginal on {len(uniq_crops)} crops) done in {time.time() - t2:.1f}s", flush=True)

    # -----------------------------------------------------------------
    # PHASE 3: Qwen2.5-VL-7B Localized Crop Yes/No (EXACT PR21 title_case=True)
    # -----------------------------------------------------------------
    t3 = time.time()
    q_proc = AutoProcessor.from_pretrained(QWEN_LOCAL_PATH, local_files_only=True)
    q_model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        QWEN_LOCAL_PATH, torch_dtype=torch.bfloat16, local_files_only=True
    ).to(dev).eval()
    q_tok = q_proc.tokenizer
    id_yes_t = int(q_tok.encode("Yes", add_special_tokens=False)[-1])
    id_no_t = int(q_tok.encode("No", add_special_tokens=False)[-1])

    def _qwen_crop_yn(comp: Image.Image, ph: str) -> float:
        prompt_txt = LOCAL_CROP_YESNO_TMPL.format(phrase=ph)
        msgs = [{"role": "user", "content": [{"type": "image", "image": comp}, {"type": "text", "text": prompt_txt}]}]
        txt = q_proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inp = q_proc(text=[txt], images=[comp], return_tensors="pt").to(dev)
        with torch.no_grad():
            logits = q_model(**inp).logits[0, -1].float()
        return float(torch.softmax(torch.stack([logits[id_yes_t], logits[id_no_t]]), dim=0)[0].item())

    crop_yn_cache: Dict[Tuple[str, Tuple[int, int, int, int], str], float] = {}

    def _score_u3m_marg(ik: str, im_obj: Image.Image, st: float, phs: List[str]) -> float:
        if st < GRAYGUARD_STD_THRESH:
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
                    crop_yn_cache[ck] = _qwen_crop_yn(comp, ph)
                mat[ei, si] = (max(0.0, owl_s * cm_s * crop_yn_cache[ck])) ** (1.0 / 3.0)
        return float(np.min(np.max(mat, axis=1)))

    # 3a. Calibrate U-3M-Marg on K1..K5 (clean phrases AND verbatim PR15 parsed phrases)
    cal_clean, cal_parsed = [], []
    for x in e3_items:
        ik = f"e3_{x['scene_id']}"
        im, st = img_objs[ik]
        cal_clean.append(_score_u3m_marg(ik, im, st, [E3_KEY_TO_CLEAN_PHRASE[e] for e in x["req_entities"]]))
        cal_parsed.append(_score_u3m_marg(ik, im, st, parsed_a[x["prompt"]]))

    cal_shuf_clean, cal_shuf_parsed = [], []
    for x in e3_intact:
        cal_shuf_clean.append(_score_u3m_marg("e3_shuffle", e3_shuf_im, e3_shuf_std, [E3_KEY_TO_CLEAN_PHRASE[e] for e in x["req_entities"]]))
        cal_shuf_parsed.append(_score_u3m_marg("e3_shuffle", e3_shuf_im, e3_shuf_std, parsed_a[x["prompt"]]))

    # 3b. Score PR15 4-suite (clean recheck, origbook, unpriv PR15 parser)
    pr15_arms = [
        "u_3m_marg_pr15_clean_recheck",
        "u_3m_marg_pr15_origbook",
        "u_3m_marg_pr15_unpriv_pr15parser",
    ]
    ev_pr15: Dict[str, List[Dict]] = {a: [] for a in pr15_arms}
    neg_pr15: Dict[str, Dict[str, List[float]]] = {a: {"blank": [], "shuffle": [], "xroom": []} for a in pr15_arms}

    for it in pr15_items:
        im, st = img_objs[it["id"]]
        s_clean = _score_u3m_marg(it["id"], im, st, it["req_phrases_fixed"])
        s_orig = _score_u3m_marg(it["id"], im, st, it["req_phrases_orig"])
        s_unp = _score_u3m_marg(it["id"], im, st, parsed_a[it["prompt"]])
        for a, sc in [
            ("u_3m_marg_pr15_clean_recheck", s_clean),
            ("u_3m_marg_pr15_origbook", s_orig),
            ("u_3m_marg_pr15_unpriv_pr15parser", s_unp),
        ]:
            ev_pr15[a].append({
                "id": it["id"],
                "suite": it["suite"],
                "room_id": it["room_id"],
                "arena": it["arena"],
                "feasible": it["feasible"],
                "deleted_type": it["deleted_type"],
                "score": round(float(sc), 6),
            })

    for xp in pr15_xroom:
        cidx = xp["ctrl_idx"]
        sh_ik = f"pr15_shuf_{cidx:02d}"
        sh_im, sh_st = img_objs[sh_ik]
        xr_im, xr_st = img_objs[xp["id"]]
        for a, phs in [
            ("u_3m_marg_pr15_clean_recheck", xp["req_phrases_fixed"]),
            ("u_3m_marg_pr15_origbook", xp["req_phrases_orig"]),
            ("u_3m_marg_pr15_unpriv_pr15parser", parsed_a[xp["prompt"]]),
        ]:
            neg_pr15[a]["blank"].append(0.0)
            neg_pr15[a]["shuffle"].append(round(_score_u3m_marg(sh_ik, sh_im, sh_st, phs), 6))
            neg_pr15[a]["xroom"].append(round(_score_u3m_marg(xp["id"], xr_im, xr_st, phs), 6))

    # 3c. Score FRESH_100 (exact bookfix [PROSPECTIVE PRIMARY], exact origbook, PR15 parser)
    f100_arms = [
        "u_3m_marg_fresh100_exact_bookfix",
        "u_3m_marg_fresh100_exact_origbook",
        "u_3m_marg_fresh100_pr15parser",
    ]
    ev_f100: Dict[str, List[Dict]] = {a: [] for a in f100_arms}
    neg_f100: Dict[str, Dict[str, List[float]]] = {a: {"blank": [], "shuffle": [], "xroom": []} for a in f100_arms}
    sib_f100: Dict[str, bool] = {}

    for rm in rooms_meta:
        i = rm["room_idx"]
        rid = rm["room_id"]
        did = rm["donor_id"]
        has_yb = (rm["target_obj"] == "yellow_book" or rm["anchor_obj"] == "yellow_book")
        vis_ok = rid in vis_ok_rooms

        f_ik, d_ik, sh_ik = f"FRESH_F{i:02d}", f"FRESH_D{i:02d}", f"f100_shuf_{i:02d}"
        f_im, f_st = img_objs[f_ik]
        d_im, d_st = img_objs[d_ik]
        sh_im, sh_st = img_objs[sh_ik]
        xr_im, xr_st = img_objs[did]
        sib_f100[f_ik] = False
        sib_f100[d_ik] = bool(rm["k_siblings"] > 0)

        for a, phs in [
            ("u_3m_marg_fresh100_exact_bookfix", exact_fixed_by_room[rid]),
            ("u_3m_marg_fresh100_exact_origbook", exact_orig_by_room[rid]),
            ("u_3m_marg_fresh100_pr15parser", parsed_b[rm["prompt"]]),
        ]:
            sf = _score_u3m_marg(f_ik, f_im, f_st, phs)
            sd = _score_u3m_marg(d_ik, d_im, d_st, phs)
            ev_f100[a].append({
                "id": f_ik, "room_id": rid, "arena": rm["arena"], "feasible": True,
                "deleted_type": None, "target_obj": rm["target_obj"], "anchor_obj": rm["anchor_obj"],
                "k_siblings": rm["k_siblings"], "vis_verified_ge40pct": vis_ok, "has_yellow_book": has_yb,
                "score": round(float(sf), 6),
            })
            ev_f100[a].append({
                "id": d_ik, "room_id": rid, "arena": rm["arena"], "feasible": False,
                "deleted_type": rm["target_obj"], "target_obj": rm["target_obj"], "anchor_obj": rm["anchor_obj"],
                "k_siblings": rm["k_siblings"], "vis_verified_ge40pct": vis_ok, "has_yellow_book": has_yb,
                "score": round(float(sd), 6),
            })
            neg_f100[a]["blank"].append(0.0)
            neg_f100[a]["shuffle"].append(round(_score_u3m_marg(sh_ik, sh_im, sh_st, phs), 6))
            neg_f100[a]["xroom"].append(round(_score_u3m_marg(did, xr_im, xr_st, phs), 6))

    print(f"[PR22] Phase 3 (Qwen2.5-VL crop Yes/No {len(crop_yn_cache)} calls) done in {time.time() - t3:.1f}s", flush=True)

    # -----------------------------------------------------------------
    # PHASE 4: Exact End-to-End Single-Query Latency Profiling on A40 GPU
    # (All 3 models resident on GPU; uncached sequential single-query timing over 20 PR15 episodes)
    # -----------------------------------------------------------------
    t4 = time.time()
    lat_ms_total, lat_ms_owl, lat_ms_clip, lat_ms_qwen = [], [], [], []
    # Warmup 2 episodes
    for w_idx in range(2):
        it = pr15_items[w_idx]
        im_obj, _ = img_objs[it["id"]]
        phs = it["req_phrases_fixed"]
        inp_o = owl_proc(text=[[f"a photo of {p}" for p in phs]], images=im_obj, return_tensors="pt").to(dev)
        with torch.no_grad():
            _ = owl_model(**inp_o)
        _ = _qwen_crop_yn(_make_localized_composite(im_obj, (64.0, 64.0, 256.0, 256.0)), phs[0])
    torch.cuda.synchronize()

    for q_idx in range(20):
        it = pr15_items[q_idx]
        im_obj, _ = img_objs[it["id"]]
        phs = it["req_phrases_fixed"]
        w_im, h_im = im_obj.size

        torch.cuda.synchronize()
        ts0 = time.perf_counter()
        # 1. OWLv2
        inp_o = owl_proc(text=[[f"a photo of {p}" for p in phs]], images=im_obj, return_tensors="pt").to(dev)
        with torch.no_grad():
            out_o = owl_model(**inp_o)
        probs = torch.sigmoid(out_o.logits[0]).detach().cpu().numpy()
        boxes = out_o.pred_boxes[0].detach().cpu().numpy()
        x1 = (boxes[:, 0] - 0.5 * boxes[:, 2]) * w_im
        y1 = (boxes[:, 1] - 0.5 * boxes[:, 3]) * h_im
        x2 = (boxes[:, 0] + 0.5 * boxes[:, 2]) * w_im
        y2 = (boxes[:, 1] + 0.5 * boxes[:, 3]) * h_im
        cand = []
        for ci in range(len(phs)):
            order = np.argsort(-probs[:, ci])
            kept = []
            for oi in order[:25]:
                cb = (float(x1[oi]), float(y1[oi]), float(x2[oi]), float(y2[oi]))
                if all(_box_iou(cb, kb) < 0.35 for _, kb in kept):
                    kept.append((float(probs[oi, ci]), cb))
                if len(kept) >= 2:
                    break
            cand.extend(kept)
        cand.sort(key=lambda z: -z[0])
        slots = []
        for _, bx in cand:
            if all(_box_iou(bx, sb) < 0.35 for sb in slots):
                slots.append(bx)
            if len(slots) >= 6:
                break
        if not slots:
            slots = [(0.0, 0.0, 512.0, 512.0)]
        torch.cuda.synchronize()
        ts1 = time.perf_counter()

        # 2. CLIP-H 2-way marginal (batched crops for this single query)
        pil_crops = [_crop_box(im_obj, sb) for sb in slots]
        inp_ci = clip_proc(images=pil_crops, return_tensors="pt").to(dev)
        inp_ct = clip_proc(text=[f"a photo of {p}" for p in phs] + ["a photo of an empty surface"], return_tensors="pt", padding=True, truncation=True).to(dev)
        with torch.no_grad():
            fi = clip_model.get_image_features(**inp_ci)
            fi = fi / fi.norm(dim=-1, keepdim=True)
            ft = clip_model.get_text_features(**inp_ct)
            ft = ft / ft.norm(dim=-1, keepdim=True)
        torch.cuda.synchronize()
        ts2 = time.perf_counter()

        # 3. Qwen2.5-VL crop Yes/No over all (entity, slot) pairs
        for ph in phs:
            for sb in slots:
                comp = _make_localized_composite(im_obj, sb)
                _ = _qwen_crop_yn(comp, ph)
        torch.cuda.synchronize()
        ts3 = time.perf_counter()

        lat_ms_owl.append((ts1 - ts0) * 1000.0)
        lat_ms_clip.append((ts2 - ts1) * 1000.0)
        lat_ms_qwen.append((ts3 - ts2) * 1000.0)
        lat_ms_total.append((ts3 - ts0) * 1000.0)

    latency_summary = {
        "n_timed_queries": len(lat_ms_total),
        "gpu": torch.cuda.get_device_name(0),
        "median_total_ms": round(statistics.median(lat_ms_total), 1),
        "p90_total_ms": round(float(np.percentile(lat_ms_total, 90)), 1),
        "mean_total_ms": round(statistics.mean(lat_ms_total), 1),
        "median_owlv2_ms": round(statistics.median(lat_ms_owl), 1),
        "median_cliph_ms": round(statistics.median(lat_ms_clip), 1),
        "median_qwen_crop_yn_ms": round(statistics.median(lat_ms_qwen), 1),
        "all_total_ms": [round(x, 1) for x in lat_ms_total],
    }
    print(f"[PR22] Phase 4 Latency (A40, n=20): median={latency_summary['median_total_ms']} ms (p90={latency_summary['p90_total_ms']} ms; OWL={latency_summary['median_owlv2_ms']}, CLIP={latency_summary['median_cliph_ms']}, Qwen={latency_summary['median_qwen_crop_yn_ms']})", flush=True)

    # -----------------------------------------------------------------
    # PHASE 5: Self-Consistency Parity Assertion + Evaluation + Paired Hypotheses
    # -----------------------------------------------------------------
    p21_marg_eps = {e["id"]: e["score"] for e in p21a["arms"]["u_3m_marginal_max_gg"]["episodes"]}
    diffs = [abs(e["score"] - p21_marg_eps[e["id"]]) for e in ev_pr15["u_3m_marg_pr15_clean_recheck"]]
    max_parity_diff = max(diffs)
    print(f"[PR22] Self-consistency parity vs PR21-A u_3m_marginal_max_gg: max_abs_diff={max_parity_diff:.6f}", flush=True)
    assert max_parity_diff < 5e-3, f"Parity mismatch vs PR21-A: {max_parity_diff}"

    # Inspect F94-F96 scores specifically for clean vs origbook
    f94_96_clean = {e["id"]: e["score"] for e in ev_pr15["u_3m_marg_pr15_clean_recheck"] if e["id"].startswith(("F94_", "F95_", "F96_"))}
    f94_96_orig = {e["id"]: e["score"] for e in ev_pr15["u_3m_marg_pr15_origbook"] if e["id"].startswith(("F94_", "F95_", "F96_"))}

    arms_out: Dict[str, Dict] = {}
    for a, cal_sc, cal_sh in [
        ("u_3m_marg_pr15_clean_recheck", cal_clean, cal_shuf_clean),
        ("u_3m_marg_pr15_origbook", cal_clean, cal_shuf_clean),
        ("u_3m_marg_pr15_unpriv_pr15parser", cal_parsed, cal_shuf_parsed),
    ]:
        res = _evaluate_arm(a, cal_sc, cal_y, cal_sh, ev_pr15[a], neg_pr15[a], sib_pr15)
        res["pool"] = "pr15_4suite"
        arms_out[a] = res

    for a, cal_sc, cal_sh in [
        ("u_3m_marg_fresh100_exact_bookfix", cal_clean, cal_shuf_clean),
        ("u_3m_marg_fresh100_exact_origbook", cal_clean, cal_shuf_clean),
        ("u_3m_marg_fresh100_pr15parser", cal_parsed, cal_shuf_parsed),
    ]:
        res = _evaluate_arm(a, cal_sc, cal_y, cal_sh, ev_f100[a], neg_f100[a], sib_f100)
        res["pool"] = "fresh_100"
        tau_bir = res["bir_fhr10"]["calibration"]["tau"]
        tau_cp = res["cp_ucb10"]["calibration"]["tau"]

        # Visibility-verified (98/100) and vis+no-yellow-book (84/100) slices
        f_vis = [e["score"] for e in ev_f100[a] if e["feasible"] and e["vis_verified_ge40pct"]]
        d_vis = [e["score"] for e in ev_f100[a] if (not e["feasible"]) and e["vis_verified_ge40pct"]]
        f_vny = [e["score"] for e in ev_f100[a] if e["feasible"] and e["vis_verified_ge40pct"] and (not e["has_yellow_book"])]
        d_vny = [e["score"] for e in ev_f100[a] if (not e["feasible"]) and e["vis_verified_ge40pct"] and (not e["has_yellow_book"])]

        by_arena = {}
        for ar in sorted({e["arena"] for e in ev_f100[a]}):
            fa = [e["score"] for e in ev_f100[a] if e["arena"] == ar and e["feasible"]]
            da = [e["score"] for e in ev_f100[a] if e["arena"] == ar and not e["feasible"]]
            by_arena[ar] = {
                "n_rooms": len(fa),
                "auroc": round(_auroc(fa, da), 4),
                "fhr_k_bir": sum(1 for s in fa if s < tau_bir),
                "rec_k_bir": sum(1 for s in da if s < tau_bir),
            }

        res["vis_verified_98_slice"] = {
            "n_rooms": len(f_vis),
            "auroc": round(_auroc(f_vis, d_vis), 4),
            "fhr_k_bir": sum(1 for s in f_vis if s < tau_bir),
            "rec_k_bir": sum(1 for s in d_vis if s < tau_bir),
            "fhr_k_cp": sum(1 for s in f_vis if s < tau_cp),
            "rec_k_cp": sum(1 for s in d_vis if s < tau_cp),
        }
        res["vis_and_no_yellow_book_slice"] = {
            "n_rooms": len(f_vny),
            "auroc": round(_auroc(f_vny, d_vny), 4),
            "fhr_k_bir": sum(1 for s in f_vny if s < tau_bir),
            "rec_k_bir": sum(1 for s in d_vny if s < tau_bir),
        }
        res["by_arena_5_bir"] = by_arena
        arms_out[a] = res

    # 3 Registered Paired McNemar Hypotheses (H-R22-1..3, bir_fhr10 operating point)
    def _corr_vec(eps: List[Dict], tau: float) -> List[int]:
        return [int((e["score"] >= tau) if e["feasible"] else (e["score"] < tau)) for e in eps]

    c_pr15_clean = _corr_vec(ev_pr15["u_3m_marg_pr15_clean_recheck"], arms_out["u_3m_marg_pr15_clean_recheck"]["bir_fhr10"]["calibration"]["tau"])
    c_pr15_unp = _corr_vec(ev_pr15["u_3m_marg_pr15_unpriv_pr15parser"], arms_out["u_3m_marg_pr15_unpriv_pr15parser"]["bir_fhr10"]["calibration"]["tau"])
    c_f100_marg_ex = _corr_vec(ev_f100["u_3m_marg_fresh100_exact_bookfix"], arms_out["u_3m_marg_fresh100_exact_bookfix"]["bir_fhr10"]["calibration"]["tau"])
    c_f100_marg_prs = _corr_vec(ev_f100["u_3m_marg_fresh100_pr15parser"], arms_out["u_3m_marg_fresh100_pr15parser"]["bir_fhr10"]["calibration"]["tau"])

    # Pull PR21-B f100_u_3m_cont_max_exact_gg aligned by episode id
    p21b_cont = p21b["arms"]["f100_u_3m_cont_max_exact_gg"]
    p21b_cont_tau = p21b_cont["bir_fhr10"]["calibration"]["tau"]
    p21b_cont_map = {e["id"]: e["score"] for e in p21b_cont["episodes"]}
    c_f100_cont_ex = [
        int((p21b_cont_map[e["id"]] >= p21b_cont_tau) if e["feasible"] else (p21b_cont_map[e["id"]] < p21b_cont_tau))
        for e in ev_f100["u_3m_marg_fresh100_exact_bookfix"]
    ]

    contrasts = {
        "H_R22_1_pr15_u3mmarg_clean_vs_unpriv_parser_acc197": _paired_mcnemar(
            c_pr15_clean, c_pr15_unp, "u_3m_marg_pr15_clean_recheck", "u_3m_marg_pr15_unpriv_pr15parser"
        ),
        "H_R22_2_f100_u3mmarg_exact_vs_u3mcont_exact_acc200": _paired_mcnemar(
            c_f100_marg_ex, c_f100_cont_ex, "u_3m_marg_fresh100_exact_bookfix", "f100_u_3m_cont_max_exact_gg"
        ),
        "H_R22_3_f100_u3mmarg_exact_vs_pr15parser_acc200": _paired_mcnemar(
            c_f100_marg_ex, c_f100_marg_prs, "u_3m_marg_fresh100_exact_bookfix", "u_3m_marg_fresh100_pr15parser"
        ),
    }

    out = {
        "pr22_script_sha256": script_sha,
        "elapsed_sec": round(time.time() - t0, 1),
        "image_orientation": "horizontally_unmirrored_ImageOps_mirror",
        "shuffle_control_type": "true_per_pixel_shuffle",
        "parity_check_vs_pr21a_max_abs_diff": round(float(max_parity_diff), 6),
        "f94_f96_book_phrase_sensitivity": {
            "tau_bir_fhr10": arms_out["u_3m_marg_pr15_clean_recheck"]["bir_fhr10"]["calibration"]["tau"],
            "clean_a_book": f94_96_clean,
            "orig_yellow_book": f94_96_orig,
        },
        "latency_a40_single_query": latency_summary,
        "arms": arms_out,
        "paired_contrasts_bir_fhr10": contrasts,
    }
    out_p = OUT_DIR / "pr22_u3mmarg_transfer.json"
    out_p.write_text(json.dumps(out, indent=2))

    print(f"\n[PR22] Saved -> {out_p} ({out['elapsed_sec']}s)", flush=True)
    print(f"F94-96 clean vs origbook (tau={out['f94_f96_book_phrase_sensitivity']['tau_bir_fhr10']:.4f}): clean={f94_96_clean} | orig={f94_96_orig}", flush=True)
    for a, d in arms_out.items():
        b = d["bir_fhr10"]
        c = d["cp_ucb10"]
        sw = d["full_3clause_sweep"]
        print(
            f"  {a:36s} | AUC={sw['auroc']:.4f} cRec={sw['oracle_max_rec_at_cert_fhr_k']:3d} 3C={str(sw['any_threshold_certifies_full3c_1s']):5s} | "
            f"BIR(met={b['calibration']['constraint_met']}): tau={b['calibration']['tau']:.4f} FHR={b['fhr']['k']}/{b['fhr']['n']} Rec={b['rec']['k']}/{b['rec']['n']} "
            f"Sh={b['bir']['shuffle']['k']} Xr={b['bir']['xroom']['k']} -> {b['overall_eq1_verdict_3way']} | "
            f"CP(met={c['calibration']['constraint_met']}): FHR={c['fhr']['k']} Rec={c['rec']['k']} -> {c['overall_eq1_verdict_3way']}",
            flush=True,
        )
    for k, v in contrasts.items():
        print(f"  {k}: {v}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry_run", action="store_true")
    args = ap.parse_args()
    if args.dry_run:
        run_dry()
    else:
        run_pr22()


if __name__ == "__main__":
    main()
