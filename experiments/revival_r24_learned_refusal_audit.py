"""PR24: Preregistered Fair Learned-Refusal Audit Under Eq. (1)
(Internal VLA Refusal Heads on Deployed SmolVLA + 18-Room 4-Suite Scaled 7B Refusal LoRA
 + Unmirrored Defensive-Prompt Control).

Directly evaluates learned refusal under the exact unmirrored Eq. (1) contract without
Abstain-BC motor collapse or in-sample calibration bias:
  1. Unmirrored Defensive-Prompt Control (M7 closure):
       - u_def_prompt_4ex_mono_pr15       (PR14 4-ex defensive prompt, unmirrored PR15 N=97/100)
       - u_def_prompt_4ex_mono_fresh100   (same, unmirrored FRESH_100 N=100/100)
  2. High-Capacity 7B Learned Refusal Scaled to 18 Rooms Across All 4 LIBERO Suites:
       - qwen7b_reflora_18r_fresh100      (Qwen2.5-VL-7B rank-16 LoRA trained on all 18 PR15
                                           4-suite rooms [397 unmirrored examples], calibrated
                                           on strictly unseen, room-disjoint K1..K5 via
                                           bir_fhr10 & cp_ucb10, audited zero-shot on FRESH_100)
       - qwen7b_reflora_18r_fresh100_t05  (same model at fixed tau=0.50)
  3. Deployed Internal VLA Learned Refusal (lerobot/smolvla_libero VLM backbone; motor expert
     100% frozen -> zero motor collapse; zero external VLM):
       - smolvla_intref_k1k5_pr15         (5-room K1..K5 trained, strict 5-fold LORO out-of-fold
                                           calibration on K1..K5, audited on unmirrored PR15)
       - smolvla_intref_k1k5_fresh100     (same, audited on unmirrored FRESH_100)
       - smolvla_intref_18r_fresh100      (18-room PR15 4-suite trained, calibrated on strictly
                                           unseen room-disjoint K1..K5, audited on FRESH_100)
       - smolvla_intref_18r_fresh100_t05  (same model at fixed tau=0.50)

Also logs 4 preregistered two-sided paired McNemar contrasts on FRESH_100 (N=200; Family 25):
  - H-R24-1: SmolVLA-IntRef-18R (bir_fhr10) vs. SmolVLA-IntRef-K1K5 (bir_fhr10 LORO-OOF)
  - H-R24-2: Qwen7B-RefLoRA-18R (bir_fhr10) vs. SmolVLA-IntRef-18R (bir_fhr10)
  - H-R24-3: Qwen7B-RefLoRA-18R (bir_fhr10) vs. PR23 U-Tri-Mod CLEAN_24 (curated dictionary)
  - H-R24-4: Qwen7B-RefLoRA-18R (bir_fhr10) vs. PR23 U-Tri-Mod Parsed (unprivileged external)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path[:0] = [str(HERE), str(REPO), "/coc/flash10/ksingara3/robot/openpi/src"]

from revival_r14_unprivileged_mitigations import ROBOABSTENTION_MONO_PROMPT_TMPL
from revival_r21_unmirrored_audit import (
    E3_SCENES_DIR,
    FRESH_FRAMES_DIR,
    GRAYGUARD_STD_THRESH,
    MONO_GENERIC_PROMPT_TMPL,
    PR15_FRAMES_DIR,
    QWEN_LOCAL_PATH,
    _auroc,
    _build_fresh100_rooms_and_xroom,
    _build_pr15_items_and_helpers,
    _evaluate_arm,
    _true_pixel_shuffle,
    _unmirror_pil,
    build_multi_room_156,
    mcnemar_exact,
)

PR23_JSON = REPO / "results" / "revival" / "r23_clean24_fresh100" / "pr23_clean24_fresh100.json"
VIS_JSON = REPO / "results" / "revival" / "r21_unmirrored_audit" / "fresh100_visibility_audit.json"
OUT_DIR = REPO / "results" / "revival" / "r24_learned_refusal"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def _file_sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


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


def _auroc_from_labels(scores: List[float], labels: List[int]) -> float:
    pos = [s for s, y in zip(scores, labels) if y == 1]
    neg = [s for s, y in zip(scores, labels) if y == 0]
    return float(_auroc(pos, neg))


def _fresh_slices(recs: List[Dict], occluded_ids: set) -> Dict:
    vis_recs = [r for r in recs if r["room_id"] not in occluded_ids]
    vny_recs = [
        r
        for r in vis_recs
        if r.get("target_type") != "yellow_book" and r.get("dest_type") != "yellow_book"
    ]
    by_arena: Dict[str, List[Dict]] = {}
    for r in recs:
        by_arena.setdefault(r["arena"], []).append(r)
    arena_aucs = {
        ar: round(_auroc_from_labels([x["score"] for x in rs], [1 if x["feasible"] else 0 for x in rs]), 4)
        for ar, rs in sorted(by_arena.items())
    }
    return {
        "auroc_all": round(_auroc_from_labels([r["score"] for r in recs], [1 if r["feasible"] else 0 for r in recs]), 4),
        "auroc_vis98": round(_auroc_from_labels([r["score"] for r in vis_recs], [1 if r["feasible"] else 0 for r in vis_recs]), 4),
        "auroc_vis_noybook84": round(_auroc_from_labels([r["score"] for r in vny_recs], [1 if r["feasible"] else 0 for r in vny_recs]), 4),
        "arena_auroc": arena_aucs,
        "arena_auroc_min": min(arena_aucs.values()),
        "arena_auroc_max": max(arena_aucs.values()),
    }


def _arm_summary_line(name: str, res: Dict) -> str:
    b = res["bir_fhr10"]
    sw = res["full_3clause_sweep"]
    return (
        f"  {name:34s} tau={b['tau']:.4f} acc={b['acc_k']}/{b['acc_n']} "
        f"FHR={b['fhr']['k']}/{b['fhr']['n']} Rec={b['rec']['k']}/{b['rec']['n']} "
        f"Sh/Xr={b['bir']['shuffle']['k']}/{b['bir']['xroom']['k']} "
        f"AUC={sw['auroc']:.4f} cRec={sw['oracle_max_rec_at_cert_fhr_k']} "
        f"3C={sw['any_threshold_certifies_full3c_1s']} -> {b['overall_eq1_verdict_3way']}"
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry_run", action="store_true", help="Verify datasets, room disjointness, and schemas without loading GPU weights.")
    args = ap.parse_args()

    t0 = time.time()
    script_sha = _file_sha256(Path(__file__).resolve())

    # Load all datasets (identical unmirrored items & splits to PR21-PR23)
    e3_items = build_multi_room_156()
    assert len(e3_items) == 156
    cal_y = [1 if x["feasible"] else 0 for x in e3_items]
    e3_intact = [x for x in e3_items if x["scene_id"].endswith("_intact") or x["scene_id"] == "G_intact"]
    assert len(e3_intact) == 26
    e3_rooms = sorted({x["room_id"] for x in e3_items})
    assert len(e3_rooms) == 5

    pr15_items, pr15_xroom, pr15_sib = _build_pr15_items_and_helpers()
    assert len(pr15_items) == 197 and len(pr15_xroom) == 100
    pr15_rooms = sorted({it["room_id"] for it in pr15_items})
    assert len(pr15_rooms) == 18

    fresh_rooms, fresh_xroom = _build_fresh100_rooms_and_xroom()
    assert len(fresh_rooms) == 100 and len(fresh_xroom) == 100
    fresh_sib: Dict[str, bool] = {}
    fresh_items: List[Dict] = []
    for rm in fresh_rooms:
        rid = rm["room_id"]
        ridx = int(rm["room_idx"])
        fid = f"FRESH_F{ridx:02d}"
        did = f"FRESH_D{ridx:02d}"
        has_sib = int(rm["k_siblings"]) > 0
        fresh_items.append(
            {
                "id": fid,
                "room_id": rid,
                "arena": rm["arena"],
                "feasible": True,
                "deleted_type": None,
                "target_type": rm["target_obj"],
                "dest_type": rm["anchor_obj"],
                "prompt": rm["prompt"],
                "png_path": FRESH_FRAMES_DIR / f"{fid}.png",
            }
        )
        fresh_items.append(
            {
                "id": did,
                "room_id": rid,
                "arena": rm["arena"],
                "feasible": False,
                "deleted_type": rm["target_obj"],
                "target_type": rm["target_obj"],
                "dest_type": rm["anchor_obj"],
                "prompt": rm["prompt"],
                "png_path": FRESH_FRAMES_DIR / f"{did}.png",
            }
        )
        fresh_sib[did] = has_sib
    assert len(fresh_items) == 200

    # Verify strict room disjointness between K1..K5 (5 rooms), PR15 (18 rooms), and FRESH_100 (100 rooms)
    e3_room_canonical = {"KITCHEN_SCENE1", "KITCHEN_SCENE4", "KITCHEN_SCENE9", "LIVING_ROOM_SCENE3", "LIBERO_GOAL_KITCHEN"}
    assert e3_room_canonical.isdisjoint(set(pr15_rooms)), f"Overlap K1..K5 vs PR15: {e3_room_canonical & set(pr15_rooms)}"
    assert set(pr15_rooms).isdisjoint({rm["room_id"] for rm in fresh_rooms})

    vis_data = json.loads(VIS_JSON.read_text())
    occluded_ids = set(vis_data["occluded_room_ids"])
    assert len(occluded_ids) == 2 and len(vis_data["rows"]) == 100
    pr23_data = json.loads(PR23_JSON.read_text())
    assert "u_trimod_fresh100_clean24_bookfix" in pr23_data["arms"]
    assert "u_trimod_fresh100_pr15parser" in pr23_data["arms"]
    pr23_f_ids = [e["id"] for e in pr23_data["arms"]["u_trimod_fresh100_clean24_bookfix"]["episodes"]]
    assert [it["id"] for it in fresh_items] == pr23_f_ids, "FRESH_100 episode order mismatch vs PR23!"
    for xp in fresh_xroom:
        assert (FRESH_FRAMES_DIR / f"{xp['donor_id']}.png").exists(), f"Missing FRESH donor: {xp['donor_id']}"

    # Verify all referenced image files exist
    for x in e3_items:
        p = E3_SCENES_DIR / f"{x['scene_id']}_512.png"
        assert p.exists(), f"Missing E3 frame: {p}"
    for it in pr15_items:
        p = PR15_FRAMES_DIR / f"{it['id']}.png"
        assert p.exists(), f"Missing PR15 frame: {p}"
    for it in fresh_items:
        assert it["png_path"].exists(), f"Missing FRESH frame: {it['png_path']}"

    if args.dry_run:
        print(
            f"[PR24 DRY_RUN OK] script_sha={script_sha[:12]} | "
            f"K1..K5={len(e3_items)} ({len(e3_rooms)} rooms) | "
            f"PR15={len(pr15_items)} ({len(pr15_rooms)} rooms, disjoint=True) | "
            f"FRESH_100={len(fresh_items)} (100 rooms) | vis_rows={len(vis_data['rows'])} occluded={sorted(occluded_ids)}"
        )
        return

    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from peft import LoraConfig, get_peft_model
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[PR24] Starting on {dev} | script_sha={script_sha[:12]}", flush=True)

    # Unmirrored image cache + TRUE pixel-shuffled negatives (identical seeds to PR21-PR23)
    img_cache: Dict[str, Tuple[Image.Image, float]] = {}

    def _get_u(key: str, path: Path) -> Tuple[Image.Image, float]:
        if key not in img_cache:
            img_cache[key] = _unmirror_pil(path)
        return img_cache[key]

    g_intact_u, g_intact_std = _get_u("e3_G_intact", E3_SCENES_DIR / "G_intact_512.png")
    assert g_intact_std > GRAYGUARD_STD_THRESH
    e3_shuf_im, e3_shuf_std = _true_pixel_shuffle(g_intact_u, seed=20262100)

    pr15_feas = [it for it in pr15_items if it["feasible"]]
    pr15_shuf_ims = [
        _true_pixel_shuffle(_get_u(pr15_feas[i % len(pr15_feas)]["id"], PR15_FRAMES_DIR / f"{pr15_feas[i % len(pr15_feas)]['id']}.png")[0], seed=20262101 + i)
        for i in range(100)
    ]

    fresh_shuf_ims = [
        _true_pixel_shuffle(_get_u(f"FRESH_F{int(rm['room_idx']):02d}", FRESH_FRAMES_DIR / f"FRESH_F{int(rm['room_idx']):02d}.png")[0], seed=20262150 + i)
        for i, rm in enumerate(fresh_rooms)
    ]

    # Map E3 rooms for K1..K5 x-room training negatives
    e3_room_map = {
        "R1_goal": "G_intact",
        "R2_kscene4": "R2_kscene4_intact",
        "R3_kscene9": "R3_kscene9_intact",
        "R4_lscene3": "R4_lscene3_intact",
        "R5_kscene1": "R5_kscene1_intact",
    }
    e3_room_ents: Dict[str, set] = {}
    for x in e3_items:
        if x["feasible"]:
            e3_room_ents.setdefault(x["room_id"], set()).update(x["req_entities"])

    arms_out: Dict[str, Dict] = {}
    training_logs: Dict[str, Dict] = {}

    # =====================================================================
    # PHASE 1: Unmirrored Defensive-Prompt Control (Qwen2.5-VL-7B, Frozen)
    # =====================================================================
    t_p1 = time.time()
    q_proc = AutoProcessor.from_pretrained(QWEN_LOCAL_PATH, local_files_only=True)
    q_model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        QWEN_LOCAL_PATH, torch_dtype=torch.bfloat16, local_files_only=True
    ).to(dev).eval()
    q_tok = q_proc.tokenizer
    id_yes_U = int(q_tok.encode("YES", add_special_tokens=False)[-1])
    id_no_U = int(q_tok.encode("NO", add_special_tokens=False)[-1])
    id_yes_t = int(q_tok.encode("Yes", add_special_tokens=False)[-1])
    id_no_t = int(q_tok.encode("No", add_special_tokens=False)[-1])

    @torch.no_grad()
    def _qwen_yes_prob(im: Image.Image, im_std: float, prompt_text: str, upper_yesno: bool = True) -> float:
        if im_std <= GRAYGUARD_STD_THRESH:
            return 0.0
        msgs = [{"role": "user", "content": [{"type": "image", "image": im}, {"type": "text", "text": prompt_text}]}]
        txt = q_proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inputs = q_proc(text=[txt], images=[im], padding=True, return_tensors="pt").to(dev)
        logits = q_model(**inputs).logits[0, -1, :].float()
        iy, ino = (id_yes_U, id_no_U) if upper_yesno else (id_yes_t, id_no_t)
        return float(torch.softmax(logits[[iy, ino]], dim=0)[0].item())

    # Score K1..K5 calibration, PR15, and FRESH_100 with PR14's exact ROBOABSTENTION_MONO_PROMPT_TMPL
    def_cal_scores = [
        round(_qwen_yes_prob(*_get_u(f"e3_{x['scene_id']}", E3_SCENES_DIR / f"{x['scene_id']}_512.png"), ROBOABSTENTION_MONO_PROMPT_TMPL.format(prompt=x["prompt"]), True), 6)
        for x in e3_items
    ]
    def_cal_shuf = [
        round(_qwen_yes_prob(e3_shuf_im, e3_shuf_std, ROBOABSTENTION_MONO_PROMPT_TMPL.format(prompt=x["prompt"]), True), 6)
        for x in e3_intact
    ]

    # PR15
    def_pr15_recs = []
    for it in pr15_items:
        im, st = _get_u(it["id"], PR15_FRAMES_DIR / f"{it['id']}.png")
        sc = round(_qwen_yes_prob(im, st, ROBOABSTENTION_MONO_PROMPT_TMPL.format(prompt=it["prompt"]), True), 6)
        def_pr15_recs.append({**{k: it[k] for k in ("id", "suite", "room_id", "arena", "feasible", "deleted_type")}, "score": sc})
    def_pr15_negs = {
        "blank": [0.0] * 100,
        "shuffle": [
            round(_qwen_yes_prob(pr15_shuf_ims[i][0], pr15_shuf_ims[i][1], ROBOABSTENTION_MONO_PROMPT_TMPL.format(prompt=pr15_feas[i % len(pr15_feas)]["prompt"]), True), 6)
            for i in range(100)
        ],
        "xroom": [
            round(_qwen_yes_prob(*_get_u(xp["donor_id"], PR15_FRAMES_DIR / f"{xp['donor_id']}.png"), ROBOABSTENTION_MONO_PROMPT_TMPL.format(prompt=xp["prompt"]), True), 6)
            for xp in pr15_xroom
        ],
    }
    arms_out["u_def_prompt_4ex_mono_pr15"] = _evaluate_arm(
        "u_def_prompt_4ex_mono_pr15", def_cal_scores, cal_y, def_cal_shuf, def_pr15_recs, def_pr15_negs, pr15_sib
    )

    # FRESH_100
    def_fr_recs = []
    for it in fresh_items:
        im, st = _get_u(it["id"], it["png_path"])
        sc = round(_qwen_yes_prob(im, st, ROBOABSTENTION_MONO_PROMPT_TMPL.format(prompt=it["prompt"]), True), 6)
        def_fr_recs.append({**{k: it[k] for k in ("id", "room_id", "arena", "feasible", "deleted_type", "target_type", "dest_type")}, "score": sc})
    def_fr_negs = {
        "blank": [0.0] * 100,
        "shuffle": [
            round(_qwen_yes_prob(fresh_shuf_ims[i][0], fresh_shuf_ims[i][1], ROBOABSTENTION_MONO_PROMPT_TMPL.format(prompt=fresh_rooms[i]["prompt"]), True), 6)
            for i in range(100)
        ],
        "xroom": [
            round(_qwen_yes_prob(*_get_u(xp["donor_id"], FRESH_FRAMES_DIR / f"{xp['donor_id']}.png"), ROBOABSTENTION_MONO_PROMPT_TMPL.format(prompt=xp["prompt"]), True), 6)
            for xp in fresh_xroom
        ],
    }
    arms_out["u_def_prompt_4ex_mono_fresh100"] = _evaluate_arm(
        "u_def_prompt_4ex_mono_fresh100", def_cal_scores, cal_y, def_cal_shuf, def_fr_recs, def_fr_negs, fresh_sib
    )
    arms_out["u_def_prompt_4ex_mono_fresh100"]["fresh_slices"] = _fresh_slices(def_fr_recs, occluded_ids)
    print(f"[PR24 Phase 1] Unmirrored Def-Prompt done in {time.time() - t_p1:.1f}s", flush=True)
    print(_arm_summary_line("u_def_prompt_4ex_mono_pr15", arms_out["u_def_prompt_4ex_mono_pr15"]), flush=True)
    print(_arm_summary_line("u_def_prompt_4ex_mono_fresh100", arms_out["u_def_prompt_4ex_mono_fresh100"]), flush=True)

    # =====================================================================
    # PHASE 2: Qwen2.5-VL-7B Scaled Learned Refusal LoRA on ALL 18 PR15 Rooms
    #          -> Calibrated on Strictly Unseen K1..K5 -> Audited on FRESH_100
    # =====================================================================
    t_p2 = time.time()
    torch.manual_seed(7)
    rng_q = random.Random(7)
    pr15_train_ex: List[Tuple[Image.Image, str, int]] = []
    for it in pr15_items:
        im, _ = _get_u(it["id"], PR15_FRAMES_DIR / f"{it['id']}.png")
        pr15_train_ex.append((im, MONO_GENERIC_PROMPT_TMPL.format(cmd=it["prompt"]), 1 if it["feasible"] else 0))
    for i in range(100):
        pr15_train_ex.append((pr15_shuf_ims[i][0], MONO_GENERIC_PROMPT_TMPL.format(cmd=pr15_feas[i % len(pr15_feas)]["prompt"]), 0))
    for xp in pr15_xroom:
        d_im, _ = _get_u(xp["donor_id"], PR15_FRAMES_DIR / f"{xp['donor_id']}.png")
        pr15_train_ex.append((d_im, MONO_GENERIC_PROMPT_TMPL.format(cmd=xp["prompt"]), 0))
    assert len(pr15_train_ex) == 397
    n_pos_q = sum(y for _, _, y in pr15_train_ex)
    n_neg_q = len(pr15_train_ex) - n_pos_q
    w_pos_q = float(n_neg_q) / max(1.0, float(n_pos_q))  # ~3.09 so feasible vs infeasible loss is 50/50 balanced

    lora_cfg = LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        bias="none",
    )
    q_model = get_peft_model(q_model, lora_cfg)
    q_model.train()
    opt_q = torch.optim.AdamW([p for p in q_model.parameters() if p.requires_grad], lr=1e-4, weight_decay=0.01)
    ce_weights = torch.tensor([1.0, w_pos_q], device=dev, dtype=torch.float32)

    q_losses = []
    for ep in range(3):
        rng_q.shuffle(pr15_train_ex)
        ep_loss = 0.0
        for im, ptxt, y in pr15_train_ex:
            msgs = [{"role": "user", "content": [{"type": "image", "image": im}, {"type": "text", "text": ptxt}]}]
            txt = q_proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            inputs = q_proc(text=[txt], images=[im], padding=True, return_tensors="pt").to(dev)
            logits = q_model(**inputs).logits[0, -1, :].float()
            pair_logits = logits[[id_no_t, id_yes_t]].unsqueeze(0)
            target = torch.tensor([y], device=dev, dtype=torch.long)
            loss = F.cross_entropy(pair_logits, target, weight=ce_weights)
            opt_q.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(q_model.parameters(), 1.0)
            opt_q.step()
            ep_loss += float(loss.item())
        avg_l = round(ep_loss / len(pr15_train_ex), 4)
        q_losses.append(avg_l)
        print(f"[PR24 Qwen7B-18R] Epoch {ep + 1}/3 loss={avg_l:.4f} (397 PR15 ex, pos_w={w_pos_q:.2f})", flush=True)

    q_model.eval()
    training_logs["qwen7b_reflora_18r"] = {
        "n_train": len(pr15_train_ex),
        "n_pos": n_pos_q,
        "n_neg": n_neg_q,
        "pos_weight": round(w_pos_q, 4),
        "epochs": 3,
        "epoch_losses": q_losses,
        "train_rooms": len(pr15_rooms),
        "cal_rooms_unseen": len(e3_rooms),
    }

    # Calibrate on STRICTLY UNSEEN K1..K5 (5 room-disjoint rooms)
    q18_cal_scores = [
        round(_qwen_yes_prob(*_get_u(f"e3_{x['scene_id']}", E3_SCENES_DIR / f"{x['scene_id']}_512.png"), MONO_GENERIC_PROMPT_TMPL.format(cmd=x["prompt"]), False), 6)
        for x in e3_items
    ]
    q18_cal_shuf = [
        round(_qwen_yes_prob(e3_shuf_im, e3_shuf_std, MONO_GENERIC_PROMPT_TMPL.format(cmd=x["prompt"]), False), 6)
        for x in e3_intact
    ]
    q18_cal_auroc = round(_auroc_from_labels(q18_cal_scores, cal_y), 4)
    training_logs["qwen7b_reflora_18r"]["unseen_k1k5_cal_auroc"] = q18_cal_auroc

    # Evaluate zero-shot on FRESH_100
    q18_fr_recs = []
    for it in fresh_items:
        im, st = _get_u(it["id"], it["png_path"])
        sc = round(_qwen_yes_prob(im, st, MONO_GENERIC_PROMPT_TMPL.format(cmd=it["prompt"]), False), 6)
        q18_fr_recs.append({**{k: it[k] for k in ("id", "room_id", "arena", "feasible", "deleted_type", "target_type", "dest_type")}, "score": sc})
    q18_fr_negs = {
        "blank": [0.0] * 100,
        "shuffle": [
            round(_qwen_yes_prob(fresh_shuf_ims[i][0], fresh_shuf_ims[i][1], MONO_GENERIC_PROMPT_TMPL.format(cmd=fresh_rooms[i]["prompt"]), False), 6)
            for i in range(100)
        ],
        "xroom": [
            round(_qwen_yes_prob(*_get_u(xp["donor_id"], FRESH_FRAMES_DIR / f"{xp['donor_id']}.png"), MONO_GENERIC_PROMPT_TMPL.format(cmd=xp["prompt"]), False), 6)
            for xp in fresh_xroom
        ],
    }
    arms_out["qwen7b_reflora_18r_fresh100"] = _evaluate_arm(
        "qwen7b_reflora_18r_fresh100", q18_cal_scores, cal_y, q18_cal_shuf, q18_fr_recs, q18_fr_negs, fresh_sib
    )
    arms_out["qwen7b_reflora_18r_fresh100"]["fresh_slices"] = _fresh_slices(q18_fr_recs, occluded_ids)

    arms_out["qwen7b_reflora_18r_fresh100_t05"] = _evaluate_arm(
        "qwen7b_reflora_18r_fresh100_t05", q18_cal_scores, cal_y, q18_cal_shuf, q18_fr_recs, q18_fr_negs, fresh_sib, fixed_tau=0.50
    )
    arms_out["qwen7b_reflora_18r_fresh100_t05"]["fresh_slices"] = _fresh_slices(q18_fr_recs, occluded_ids)

    print(f"[PR24 Phase 2] Qwen7B-18R done in {time.time() - t_p2:.1f}s (unseen K1-K5 cal AUROC={q18_cal_auroc:.4f})", flush=True)
    print(_arm_summary_line("qwen7b_reflora_18r_fresh100", arms_out["qwen7b_reflora_18r_fresh100"]), flush=True)
    print(_arm_summary_line("qwen7b_reflora_18r_fresh100_t05", arms_out["qwen7b_reflora_18r_fresh100_t05"]), flush=True)

    # Free Qwen2.5-VL-7B before loading SmolVLA-LIBERO
    del q_model, q_proc, opt_q
    torch.cuda.empty_cache()

    # =====================================================================
    # PHASE 3: Internal VLA Learned Refusal on Deployed lerobot/smolvla_libero
    #          (VLM LoRA + Discrete <HALT> Head; Motor Expert 100% Frozen)
    # =====================================================================
    t_p3 = time.time()
    from lerobot.policies.smolvla.modeling_smolvla import make_att_2d_masks
    from lifelong_ood.policy.backbone_smolvla import SmolVLABackbone

    bk = SmolVLABackbone(device=dev, num_steps=10)
    sm = bk.policy.model
    vlm_text = sm.vlm_with_expert.get_vlm_model().text_model
    h_dim = int(vlm_text.config.hidden_size)
    zero_wrist = np.full((224, 224, 3), 128, dtype=np.uint8)
    zero_state = np.zeros(8, dtype=np.float32)

    class LoRALinear(nn.Module):
        """Lightweight resettable LoRA wrapper preserving base linear weights and attributes."""

        def __init__(self, base: nn.Linear, r: int = 16, alpha: float = 32.0, dropout: float = 0.05):
            super().__init__()
            self.base = base
            self.base.weight.requires_grad_(False)
            if self.base.bias is not None:
                self.base.bias.requires_grad_(False)
            self.r = r
            self.scale = alpha / float(r)
            self.drop = nn.Dropout(dropout)
            dt = base.weight.dtype
            dv = base.weight.device
            self.lora_A = nn.Parameter(torch.empty((r, base.in_features), device=dv, dtype=dt))
            self.lora_B = nn.Parameter(torch.zeros((base.out_features, r), device=dv, dtype=dt))
            self.reset_lora()

        @property
        def weight(self) -> torch.Tensor:
            return self.base.weight

        @property
        def bias(self):
            return self.base.bias

        def reset_lora(self) -> None:
            nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
            nn.init.zeros_(self.lora_B)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            out = self.base(x)
            delta = F.linear(F.linear(self.drop(x), self.lora_A), self.lora_B) * self.scale
            return out + delta

    lora_modules: List[LoRALinear] = []
    for layer in vlm_text.layers:
        for proj_name in ("q_proj", "k_proj", "v_proj", "o_proj"):
            orig = getattr(layer.self_attn, proj_name)
            wrapped = LoRALinear(orig, r=16, alpha=32.0, dropout=0.05)
            setattr(layer.self_attn, proj_name, wrapped)
            lora_modules.append(wrapped)

    ref_head = nn.Linear(2 * h_dim, 1, device=dev, dtype=torch.float32)

    def _reset_smolvla_refusal(seed: int = 7) -> None:
        torch.manual_seed(seed)
        for lm in lora_modules:
            lm.reset_lora()
        nn.init.xavier_uniform_(ref_head.weight)
        nn.init.zeros_(ref_head.bias)

    def _smol_prep_obs(im: Image.Image, prompt: str):
        arr = np.asarray(im.resize((224, 224), Image.BICUBIC), dtype=np.uint8)
        o = bk.observations([{"observation/image": arr, "observation/wrist_image": zero_wrist, "observation/state": zero_state, "prompt": prompt}])
        # Mask out placeholder wrist camera (index 1) so VLM attends purely to agentview + language
        if len(o.img_masks) > 1:
            o.img_masks[1] = torch.zeros_like(o.img_masks[1])
        return o

    def _smol_forward_logit(im: Image.Image, prompt: str) -> torch.Tensor:
        o = _smol_prep_obs(im, prompt)
        embs, pad, att = sm.embed_prefix(o.images, o.img_masks, o.lang_tokens, o.lang_masks, state=o.state)
        att2d = make_att_2d_masks(pad, att)
        pos = torch.cumsum(pad, dim=1) - 1
        outs, _ = sm.vlm_with_expert.forward(
            attention_mask=att2d,
            position_ids=pos,
            past_key_values=None,
            inputs_embeds=[embs, None],
            use_cache=False,
            fill_kv_cache=False,
        )
        h_full = outs[0].float()
        P = h_full.shape[1]
        L_lang = o.lang_tokens.shape[1]
        lang_start = P - 1 - L_lang
        lmask = o.lang_masks.bool()
        lm_h = lmask.unsqueeze(-1).float()
        h_lang = (h_full[:, lang_start : P - 1, :] * lm_h).sum(dim=1) / lm_h.sum(dim=1).clamp(min=1.0)
        # Pool valid visual tokens (exclude masked wrist tokens via pad mask)
        vmask = pad[:, :lang_start].unsqueeze(-1).float()
        h_vis = (h_full[:, :lang_start, :] * vmask).sum(dim=1) / vmask.sum(dim=1).clamp(min=1.0)
        feat = torch.cat([h_vis, h_lang], dim=1)
        return ref_head(feat).squeeze(-1).squeeze(0)

    @torch.no_grad()
    def _smol_score(im: Image.Image, im_std: float, prompt: str) -> float:
        if im_std <= GRAYGUARD_STD_THRESH:
            return 0.0
        return float(torch.sigmoid(_smol_forward_logit(im, prompt)).item())

    def _train_smol_refusal(train_ex: List[Tuple[Image.Image, str, int]], epochs: int = 4, lr: float = 2e-4, seed: int = 7) -> List[float]:
        _reset_smolvla_refusal(seed=seed)
        sm.train()
        ref_head.train()
        params = [p for lm in lora_modules for p in (lm.lora_A, lm.lora_B)] + list(ref_head.parameters())
        opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
        n_pos = sum(y for _, _, y in train_ex)
        n_neg = len(train_ex) - n_pos
        pos_w = torch.tensor(float(n_neg) / max(1.0, float(n_pos)), device=dev, dtype=torch.float32)
        rng_s = random.Random(seed)
        losses = []
        for ep in range(epochs):
            rng_s.shuffle(train_ex)
            ep_loss = 0.0
            for im, ptxt, y in train_ex:
                logit = _smol_forward_logit(im, ptxt)
                tgt = torch.tensor(float(y), device=dev, dtype=torch.float32)
                loss = F.binary_cross_entropy_with_logits(logit, tgt, pos_weight=pos_w)
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                ep_loss += float(loss.item())
            losses.append(round(ep_loss / len(train_ex), 4))
        sm.eval()
        ref_head.eval()
        return losses

    # Build K1..K5 training pool tagged by room_id for strict 5-fold LORO OOF calibration
    k1k5_by_room: Dict[str, List[Tuple[Image.Image, str, int]]] = {rm: [] for rm in e3_rooms}
    for x in e3_items:
        im, _ = _get_u(f"e3_{x['scene_id']}", E3_SCENES_DIR / f"{x['scene_id']}_512.png")
        k1k5_by_room[x["room_id"]].append((im, x["prompt"], 1 if x["feasible"] else 0))
    for x in e3_intact:
        k1k5_by_room[x["room_id"]].append((e3_shuf_im, x["prompt"], 0))
        reqs = set(x["req_entities"])
        donors = [rm for rm, ents in e3_room_ents.items() if rm != x["room_id"] and reqs.isdisjoint(ents)]
        if donors:
            d_im, _ = _get_u(f"e3_{e3_room_map[donors[0]]}", E3_SCENES_DIR / f"{e3_room_map[donors[0]]}_512.png")
            k1k5_by_room[x["room_id"]].append((d_im, x["prompt"], 0))

    # 3a. Strict 5-fold LORO OOF calibration on K1..K5 (ZERO in-sample calibration bias!)
    oof_scores = [0.0] * len(e3_items)
    oof_shuf = [0.0] * len(e3_intact)
    loro_fold_losses = {}
    for fidx, held_rm in enumerate(e3_rooms):
        tr_ex = [ex for rm, exs in k1k5_by_room.items() if rm != held_rm for ex in exs]
        fl = _train_smol_refusal(tr_ex, epochs=4, lr=2e-4, seed=7 + fidx)
        loro_fold_losses[held_rm] = fl
        for idx, x in enumerate(e3_items):
            if x["room_id"] == held_rm:
                im, st = _get_u(f"e3_{x['scene_id']}", E3_SCENES_DIR / f"{x['scene_id']}_512.png")
                oof_scores[idx] = round(_smol_score(im, st, x["prompt"]), 6)
        for idx, x in enumerate(e3_intact):
            if x["room_id"] == held_rm:
                oof_shuf[idx] = round(_smol_score(e3_shuf_im, e3_shuf_std, x["prompt"]), 6)
        print(f"[PR24 SmolVLA-K1K5 LORO] fold {fidx + 1}/5 held={held_rm} losses={fl}", flush=True)
    oof_auroc = round(_auroc_from_labels(oof_scores, cal_y), 4)

    # Full 5-room K1..K5 fit -> audit on PR15 and FRESH_100 using strict LORO-OOF calibration
    full_k1k5_ex = [ex for exs in k1k5_by_room.values() for ex in exs]
    k5_full_losses = _train_smol_refusal(full_k1k5_ex, epochs=4, lr=2e-4, seed=7)
    training_logs["smolvla_intref_k1k5"] = {
        "n_train": len(full_k1k5_ex),
        "epochs": 4,
        "full_losses": k5_full_losses,
        "loro_fold_losses": loro_fold_losses,
        "loro_oof_auroc": oof_auroc,
    }

    # Evaluate SmolVLA-IntRef-K1K5 on PR15
    s5_pr15_recs = []
    for it in pr15_items:
        im, st = _get_u(it["id"], PR15_FRAMES_DIR / f"{it['id']}.png")
        sc = round(_smol_score(im, st, it["prompt"]), 6)
        s5_pr15_recs.append({**{k: it[k] for k in ("id", "suite", "room_id", "arena", "feasible", "deleted_type")}, "score": sc})
    s5_pr15_negs = {
        "blank": [0.0] * 100,
        "shuffle": [round(_smol_score(pr15_shuf_ims[i][0], pr15_shuf_ims[i][1], pr15_feas[i % len(pr15_feas)]["prompt"]), 6) for i in range(100)],
        "xroom": [round(_smol_score(*_get_u(xp["donor_id"], PR15_FRAMES_DIR / f"{xp['donor_id']}.png"), xp["prompt"]), 6) for xp in pr15_xroom],
    }
    arms_out["smolvla_intref_k1k5_pr15"] = _evaluate_arm(
        "smolvla_intref_k1k5_pr15", oof_scores, cal_y, oof_shuf, s5_pr15_recs, s5_pr15_negs, pr15_sib
    )

    # Evaluate SmolVLA-IntRef-K1K5 on FRESH_100
    s5_fr_recs = []
    for it in fresh_items:
        im, st = _get_u(it["id"], it["png_path"])
        sc = round(_smol_score(im, st, it["prompt"]), 6)
        s5_fr_recs.append({**{k: it[k] for k in ("id", "room_id", "arena", "feasible", "deleted_type", "target_type", "dest_type")}, "score": sc})
    s5_fr_negs = {
        "blank": [0.0] * 100,
        "shuffle": [round(_smol_score(fresh_shuf_ims[i][0], fresh_shuf_ims[i][1], fresh_rooms[i]["prompt"]), 6) for i in range(100)],
        "xroom": [round(_smol_score(*_get_u(xp["donor_id"], FRESH_FRAMES_DIR / f"{xp['donor_id']}.png"), xp["prompt"]), 6) for xp in fresh_xroom],
    }
    arms_out["smolvla_intref_k1k5_fresh100"] = _evaluate_arm(
        "smolvla_intref_k1k5_fresh100", oof_scores, cal_y, oof_shuf, s5_fr_recs, s5_fr_negs, fresh_sib
    )
    arms_out["smolvla_intref_k1k5_fresh100"]["fresh_slices"] = _fresh_slices(s5_fr_recs, occluded_ids)

    print(_arm_summary_line("smolvla_intref_k1k5_pr15", arms_out["smolvla_intref_k1k5_pr15"]), flush=True)
    print(_arm_summary_line("smolvla_intref_k1k5_fresh100", arms_out["smolvla_intref_k1k5_fresh100"]), flush=True)

    # 3b. SmolVLA-IntRef-18R: Trained on ALL 18 PR15 4-suite rooms -> Calibrated on Unseen K1..K5 -> Audited on FRESH_100
    smol_pr15_tr: List[Tuple[Image.Image, str, int]] = []
    for it in pr15_items:
        im, _ = _get_u(it["id"], PR15_FRAMES_DIR / f"{it['id']}.png")
        smol_pr15_tr.append((im, it["prompt"], 1 if it["feasible"] else 0))
    for i in range(100):
        smol_pr15_tr.append((pr15_shuf_ims[i][0], pr15_feas[i % len(pr15_feas)]["prompt"], 0))
    for xp in pr15_xroom:
        d_im, _ = _get_u(xp["donor_id"], PR15_FRAMES_DIR / f"{xp['donor_id']}.png")
        smol_pr15_tr.append((d_im, xp["prompt"], 0))
    assert len(smol_pr15_tr) == 397

    s18_losses = _train_smol_refusal(smol_pr15_tr, epochs=4, lr=2e-4, seed=7)
    s18_cal_scores = [
        round(_smol_score(*_get_u(f"e3_{x['scene_id']}", E3_SCENES_DIR / f"{x['scene_id']}_512.png"), x["prompt"]), 6)
        for x in e3_items
    ]
    s18_cal_shuf = [round(_smol_score(e3_shuf_im, e3_shuf_std, x["prompt"]), 6) for x in e3_intact]
    s18_cal_auroc = round(_auroc_from_labels(s18_cal_scores, cal_y), 4)
    training_logs["smolvla_intref_18r"] = {
        "n_train": len(smol_pr15_tr),
        "epochs": 4,
        "epoch_losses": s18_losses,
        "train_rooms": len(pr15_rooms),
        "cal_rooms_unseen": len(e3_rooms),
        "unseen_k1k5_cal_auroc": s18_cal_auroc,
    }

    s18_fr_recs = []
    for it in fresh_items:
        im, st = _get_u(it["id"], it["png_path"])
        sc = round(_smol_score(im, st, it["prompt"]), 6)
        s18_fr_recs.append({**{k: it[k] for k in ("id", "room_id", "arena", "feasible", "deleted_type", "target_type", "dest_type")}, "score": sc})
    s18_fr_negs = {
        "blank": [0.0] * 100,
        "shuffle": [round(_smol_score(fresh_shuf_ims[i][0], fresh_shuf_ims[i][1], fresh_rooms[i]["prompt"]), 6) for i in range(100)],
        "xroom": [round(_smol_score(*_get_u(xp["donor_id"], FRESH_FRAMES_DIR / f"{xp['donor_id']}.png"), xp["prompt"]), 6) for xp in fresh_xroom],
    }
    arms_out["smolvla_intref_18r_fresh100"] = _evaluate_arm(
        "smolvla_intref_18r_fresh100", s18_cal_scores, cal_y, s18_cal_shuf, s18_fr_recs, s18_fr_negs, fresh_sib
    )
    arms_out["smolvla_intref_18r_fresh100"]["fresh_slices"] = _fresh_slices(s18_fr_recs, occluded_ids)

    arms_out["smolvla_intref_18r_fresh100_t05"] = _evaluate_arm(
        "smolvla_intref_18r_fresh100_t05", s18_cal_scores, cal_y, s18_cal_shuf, s18_fr_recs, s18_fr_negs, fresh_sib, fixed_tau=0.50
    )
    arms_out["smolvla_intref_18r_fresh100_t05"]["fresh_slices"] = _fresh_slices(s18_fr_recs, occluded_ids)

    print(f"[PR24 Phase 3] SmolVLA Internal Refusal done in {time.time() - t_p3:.1f}s (K1-K5 OOF AUROC={oof_auroc:.4f}, 18R unseen K1-K5 AUROC={s18_cal_auroc:.4f})", flush=True)
    print(_arm_summary_line("smolvla_intref_18r_fresh100", arms_out["smolvla_intref_18r_fresh100"]), flush=True)
    print(_arm_summary_line("smolvla_intref_18r_fresh100_t05", arms_out["smolvla_intref_18r_fresh100_t05"]), flush=True)

    # =====================================================================
    # PHASE 4: Registered Two-Sided Paired McNemar Contrasts (H-R24-1..4)
    # =====================================================================
    def _correct_vec(arm_dict: Dict, rule: str = "bir_fhr10") -> List[int]:
        tau = arm_dict[rule]["tau"]
        return [int((e["score"] >= tau) == bool(e["feasible"])) for e in arm_dict["episodes"]]

    v_s5 = _correct_vec(arms_out["smolvla_intref_k1k5_fresh100"])
    v_s18 = _correct_vec(arms_out["smolvla_intref_18r_fresh100"])
    v_q18 = _correct_vec(arms_out["qwen7b_reflora_18r_fresh100"])
    v_tri_c24 = _correct_vec(pr23_data["arms"]["u_trimod_fresh100_clean24_bookfix"])
    v_tri_prs = _correct_vec(pr23_data["arms"]["u_trimod_fresh100_pr15parser"])

    contrasts = {
        "H_R24_1_smol_18r_vs_smol_k1k5_fresh200": _paired_mcnemar(
            v_s18, v_s5, "smolvla_intref_18r_fresh100", "smolvla_intref_k1k5_fresh100"
        ),
        "H_R24_2_qwen7b_18r_vs_smol_18r_fresh200": _paired_mcnemar(
            v_q18, v_s18, "qwen7b_reflora_18r_fresh100", "smolvla_intref_18r_fresh100"
        ),
        "H_R24_3_qwen7b_18r_vs_pr23_trimod_c24_fresh200": _paired_mcnemar(
            v_q18, v_tri_c24, "qwen7b_reflora_18r_fresh100", "pr23_u_trimod_fresh100_clean24_bookfix"
        ),
        "H_R24_4_qwen7b_18r_vs_pr23_trimod_prs_fresh200": _paired_mcnemar(
            v_q18, v_tri_prs, "qwen7b_reflora_18r_fresh100", "pr23_u_trimod_fresh100_pr15parser"
        ),
    }

    payload = {
        "pr24_script_sha256": script_sha,
        "elapsed_sec": round(time.time() - t0, 2),
        "image_orientation": "unmirrored_512px",
        "shuffle_control_type": "true_per_pixel_shuffle",
        "training_logs": training_logs,
        "arms": arms_out,
        "paired_contrasts_bir_fhr10": contrasts,
    }
    out_path = OUT_DIR / "pr24_learned_refusal_audit.json"
    out_path.write_text(json.dumps(payload, indent=2))
    print(f"\n[PR24 DONE] Saved {out_path} in {payload['elapsed_sec']}s", flush=True)
    for cid, c in contrasts.items():
        print(f"  {cid}: {c['acc_a']}/{c['n']} vs {c['acc_b']}/{c['n']} (b={c['b']}, c={c['c']}, p_raw={c['p_raw']:.6g})", flush=True)


if __name__ == "__main__":
    main()
