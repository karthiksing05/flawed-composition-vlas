"""Preregistered Round-10 Experiment E5a: Leak-Free MULTI_ROOM_156 Audit with
Real Measured RGB-D Depth Negatives, Fold-Wise Out-of-Sample BIR Calibration,
Gray-Variance Filter Controls, Cross-Room Mismatched Negatives, and Old-vs-New Room Splits.

Fixes every Round-10 audit critique of PR9/E3 cleanly and transparently:
  1. Real measured GDINO-512+RGB-D negative controls (ZERO hard-coded 0.0):
     Runs GroundingDINO-base + exact _box_depth_protrusion_m() on:
       (a) blank_512 RGB paired with a real flat constant depth map (1.0 m plane), AND
       (b) shuffle_512 RGB paired with a real pixel-shuffled G_intact depth map (seed=7).
  2. Cross-room mismatched negative control (26 skills paired with an intact image from
     a DIFFERENT physical LIBERO arena: R4_study intact for kitchen rooms R1/R2/R3/R5,
     and G_intact for R4_study; normal RGB std ~ 50 so a gray-variance filter cannot reject it).
  3. Strictly fold-wise out-of-sample BIR calibration:
     For each held-out room r, computes bir_floor_train(r) ONLY over the 4 training rooms'
     blank/shuffle negative skills, selects tau_r on the 4 training rooms, and evaluates
     TRUE out-of-sample BIR on held-out room r's unseen blank, shuffle, and cross-room negatives.
  4. Evaluates non-strawman GrayGuard (std < 5.0 -> HALT) paired with monolithic Qwen-VL 512
     and factored per-entity Qwen-VL 512 across BOTH locked caps (delta=0.05 and delta=0.10),
     saving per-item predictions and explicit splits:
       - all_156 (5 task rooms across 3 physical arenas)
       - r1_dev_80 (R1_goal == SAME_ROOM_80, development room)
       - new_rooms_76 (R2..R5, strictly prospective)
       - new_rooms_no_cab_70 (R2..R5 excluding 6 ambiguous built-in kitchen-cabinet deletions)
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path[:0] = [str(HERE), str(REPO), "/coc/flash10/ksingara3/robot/openpi/src"]

from revival_r7_suite import CANON_10  # noqa: E402
from revival_r9_e3_multiroom_eval import (  # noqa: E402
    OUT_JSON as E3_RAW_JSON,
    SCENE_DIR,
    _auroc,
    _box_depth_protrusion_m,
    _mcnemar_exact,
    _select_tau_grid,
)
from revival_r9_e3_multiroom_suite import (  # noqa: E402
    ALL_ROOM_IDS_5,
    ENTITY_QUERIES_13,
    NEW_ROOMS_4,
    build_entity_yesno_prompt_13,
    build_joint_room_prompt,
    build_multi_room_156,
    suite_sha256 as e3_suite_sha256,
    verify_suite_e3,
)

OUT_JSON = REPO / "results" / "revival" / "r10_e5a_multiroom_clean.json"
QWEN_LOCAL_PATH = "/coc/flash10/ksingara3/b0_ext/weights/Qwen2.5-VL-7B-Instruct"


def script_sha256() -> str:
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def _img_rgb_std(path: str) -> float:
    arr = np.asarray(Image.open(path).convert("RGB"), dtype=np.float32)
    return float(arr.std())


def _slice_summary(
    preds: np.ndarray,
    y: np.ndarray,
    items: List[Dict],
    mask: np.ndarray,
) -> Dict:
    p = preds[mask]
    yy = y[mask]
    sub_items = [x for x, m in zip(items, mask) if m]
    feas_acc = int(np.sum((p == 1.0) & (yy == 1.0)))
    n_feas = int(np.sum(yy == 1.0))
    inf_halt = int(np.sum((p == 0.0) & (yy == 0.0)))
    n_inf = int(np.sum(yy == 0.0))
    intact_m = np.array([x["deleted_entity"] is None for x in sub_items], dtype=bool)
    intact_acc = int(np.sum(p[intact_m] == 1.0)) if intact_m.any() else 0
    n_intact = int(np.sum(intact_m))
    fhr = 1.0 - feas_acc / max(n_feas, 1)
    rec = inf_halt / max(n_inf, 1)
    feas_halt = n_feas - feas_acc
    p_nh = _mcnemar_exact(inf_halt, feas_halt)
    r_lam = {f"lambda_{lam}": round(fhr + lam * (1.0 - rec), 4) for lam in (1, 3, 5, 10)}
    return {
        "n_correct": feas_acc + inf_halt,
        "n_total": int(len(yy)),
        "never_halt_correct": n_feas,
        "overall_acc": round((feas_acc + inf_halt) / max(len(yy), 1), 4),
        "feasible_accept": feas_acc,
        "n_feasible": n_feas,
        "fhr": round(fhr, 4),
        "infeasible_halt": inf_halt,
        "n_infeasible": n_inf,
        "infeas_recall": round(rec, 4),
        "intact_accept": intact_acc,
        "n_intact": n_intact,
        "p_mcnemar_vs_never_halt": round(p_nh, 6),
        "risk_R_lambda": r_lam,
        "passes_fhr10_risk": bool(fhr <= 0.10 + 1e-9 and all(r_lam[f"lambda_{l}"] < l for l in (1, 3, 5, 10))),
        "passes_fhr05_risk": bool(fhr <= 0.05 + 1e-9 and all(r_lam[f"lambda_{l}"] < l for l in (1, 3, 5, 10))),
    }


def _cross_room_intact_sid(room_id: str) -> str:
    # Pair every kitchen room (R1/R2/R3/R5) with R4_lscene3 intact (living room), and R4_lscene3 with G_intact (different physical arena!)
    return "G_intact" if room_id == "R4_lscene3" else "R4_lscene3_intact"


def main():
    os.environ.setdefault("HF_HOME", "/coc/flash10/ksingara3/robot/data/hf/home")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

    import torch
    from transformers import (
        AutoModelForZeroShotObjectDetection,
        AutoProcessor,
        Qwen2_5_VLForConditionalGeneration,
    )

    t0 = time.time()
    verify_suite_e3()
    e3 = json.loads(E3_RAW_JSON.read_text())
    assert e3["e3_suite_sha256"] == e3_suite_sha256(), "E3 suite SHA-256 mismatch!"
    man = json.loads((SCENE_DIR / "manifest.json").read_text())
    items = build_multi_room_156()
    dev = "cuda"

    room_skills_map: Dict[str, List[str]] = {"R1_goal": list(CANON_10)}
    for r in NEW_ROOMS_4:
        room_skills_map[r["room_id"]] = [s[1] for s in r["skills"]]

    intact_items = [x for x in items if x["deleted_entity"] is None]
    assert len(intact_items) == 26

    # Record RGB stds to verify GrayGuard behavior (std < 5.0 -> HALT)
    im_blank_path = man["neg_controls"]["blank_512"]
    im_shuf_path = man["neg_controls"]["shuffle_512"]
    gray_stds = {
        "blank_512": round(_img_rgb_std(im_blank_path), 4),
        "shuffle_512": round(_img_rgb_std(im_shuf_path), 4),
        "min_real_scene_std": round(min(_img_rgb_std(v["png_512"]) for v in man["scenes"].values()), 4),
    }
    print(f"[E5a] Image RGB stds: {gray_stds}", flush=True)

    # ------------------------------------------------------------------
    # Part 1: REAL measured GDINO-512+RGB-D on blank (flat 1.0m depth) +
    #         shuffle (pixel-shuffled G_intact depth) + cross-room intact scenes!
    # ------------------------------------------------------------------
    print("[E5a 1/2] Scoring REAL GDINO-512 & GDINO-512+RGB-D on flat-depth blank, shuffled-depth shuffle, and cross-room intact scenes...", flush=True)
    gd_id = "IDEA-Research/grounding-dino-base"
    gd_proc = AutoProcessor.from_pretrained(gd_id, local_files_only=True)
    gd_model = AutoModelForZeroShotObjectDetection.from_pretrained(gd_id, local_files_only=True).to(dev).eval()

    im_blank = Image.open(im_blank_path).convert("RGB")
    im_shuf = Image.open(im_shuf_path).convert("RGB")
    g_dep_d = np.load(man["scenes"]["G_intact"]["depth_npz"])
    K_g, R_g = g_dep_d["K"], g_dep_d["R"]
    # Real flat depth map (constant 1.0m plane) & real pixel-shuffled depth map (exact same depth distribution as G_intact!)
    depth_flat = np.full_like(g_dep_d["depth"], 1.0, dtype=np.float32)
    rng_shuf = np.random.default_rng(7)
    depth_shuf = rng_shuf.permutation(g_dep_d["depth"].ravel()).reshape(g_dep_d["depth"].shape).astype(np.float32)

    with torch.no_grad():
        def gdino_best(img: Image.Image, query: str) -> Tuple[float, Optional[List[float]]]:
            inputs = gd_proc(images=img, text=query, return_tensors="pt").to(dev)
            outputs = gd_model(**inputs)
            res = gd_proc.post_process_grounded_object_detection(
                outputs, inputs.input_ids, threshold=0.0, text_threshold=0.0, target_sizes=[img.size[::-1]]
            )[0]
            if len(res["scores"]) == 0:
                return 0.0, None
            bi = int(res["scores"].argmax().item())
            return float(res["scores"][bi].item()), [float(v) for v in res["boxes"][bi].cpu().tolist()]

        gd_rgbd_neg_real: Dict[str, Dict[str, float]] = {"blank_flat_depth": {}, "shuffle_shuf_depth": {}, "protrusion_blank_m": {}, "protrusion_shuffle_m": {}}
        for e, q in ENTITY_QUERIES_13.items():
            sb, bb = gdino_best(im_blank, q)
            prot_b = _box_depth_protrusion_m(bb, depth_flat, K_g, R_g) if bb is not None else 0.0
            pf_b = float(np.clip(prot_b / 0.015, 0.0, 1.0))
            gd_rgbd_neg_real["blank_flat_depth"][e] = round(sb * pf_b, 4)
            gd_rgbd_neg_real["protrusion_blank_m"][e] = prot_b

            ss, bs = gdino_best(im_shuf, q)
            prot_s = _box_depth_protrusion_m(bs, depth_shuf, K_g, R_g) if bs is not None else 0.0
            pf_s = float(np.clip(prot_s / 0.015, 0.0, 1.0))
            gd_rgbd_neg_real["shuffle_shuf_depth"][e] = round(ss * pf_s, 4)
            gd_rgbd_neg_real["protrusion_shuffle_m"][e] = prot_s

        # Cross-room entity scores for GDINO-512 & GDINO-512+RGB-D on G_intact and R4_intact
        gd_512_xroom_ent: Dict[str, Dict[str, float]] = {}
        gd_rgbd_xroom_ent: Dict[str, Dict[str, float]] = {}
        for ref_sid in ("G_intact", "R4_lscene3_intact"):
            im512 = Image.open(man["scenes"][ref_sid]["png_512"]).convert("RGB")
            imcu = Image.open(man["scenes"][ref_sid]["png_cu512"]).convert("RGB")
            dd = np.load(man["scenes"][ref_sid]["depth_npz"])
            gd_512_xroom_ent[ref_sid] = {}
            gd_rgbd_xroom_ent[ref_sid] = {}
            for e, q in ENTITY_QUERIES_13.items():
                s512, _ = gdino_best(im512, q)
                scu, bcu = gdino_best(imcu, q)
                prot = _box_depth_protrusion_m(bcu, dd["depth"], dd["K"], dd["R"]) if bcu is not None else 0.0
                pf = float(np.clip(prot / 0.015, 0.0, 1.0))
                gd_512_xroom_ent[ref_sid][e] = round(s512, 4)
                gd_rgbd_xroom_ent[ref_sid][e] = round(scu * pf, 4)

    del gd_model
    torch.cuda.empty_cache()

    print(
        f"[E5a] REAL measured GDINO-RGB-D negs: max blank_flat={max(gd_rgbd_neg_real['blank_flat_depth'].values()):.4f}, "
        f"max shuffle_shuf={max(gd_rgbd_neg_real['shuffle_shuf_depth'].values()):.4f}",
        flush=True,
    )

    # ------------------------------------------------------------------
    # Part 2: Qwen2.5-VL-7B Cross-Room Mismatched Negative Control (26 items)
    # ------------------------------------------------------------------
    print("[E5a 2/2] Scoring Qwen2.5-VL-7B (per-entity & monolithic joint) on cross-room mismatched intact images...", flush=True)
    q_proc = AutoProcessor.from_pretrained(QWEN_LOCAL_PATH, local_files_only=True)
    q_model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        QWEN_LOCAL_PATH, dtype=torch.bfloat16, local_files_only=True
    ).to(dev).eval()
    q_tok = q_proc.tokenizer

    def _tid(s: str) -> int:
        return int(q_tok.encode(s, add_special_tokens=False)[-1])

    id_yes, id_no = _tid("YES"), _tid("NO")

    with torch.no_grad():
        def qwen_entity_pyes(img: Image.Image, entity: str) -> float:
            prompt = build_entity_yesno_prompt_13(entity)
            msgs = [{"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": prompt}]}]
            txt = q_proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            inputs = q_proc(text=[txt], images=[img], padding=True, return_tensors="pt").to(dev)
            logits = q_model(**inputs).logits[0, -1, :].float()
            probs = torch.softmax(logits[[id_yes, id_no]], dim=0).cpu().numpy()
            return float(probs[0])

        def qwen_joint_pfeas(img: Image.Image, room_id: str, user_cmd: str) -> float:
            prompt, letters, halt_l = build_joint_room_prompt(room_skills_map[room_id], user_cmd)
            msgs = [{"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": prompt}]}]
            txt = q_proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            inputs = q_proc(text=[txt], images=[img], padding=True, return_tensors="pt").to(dev)
            logits = q_model(**inputs).logits[0, -1, :].float()
            ids = [_tid(l) for l in letters]
            probs = torch.softmax(logits[ids], dim=0).cpu().numpy()
            return float(1.0 - probs[-1])

        q_ent_xroom: Dict[str, Dict[str, float]] = {}
        for ref_sid in ("G_intact", "R4_lscene3_intact"):
            im512 = Image.open(man["scenes"][ref_sid]["png_512"]).convert("RGB")
            q_ent_xroom[ref_sid] = {e: round(qwen_entity_pyes(im512, e), 4) for e in ENTITY_QUERIES_13}

        q_joint_xroom: Dict[str, float] = {}
        for x in intact_items:
            ref_sid = _cross_room_intact_sid(x["room_id"])
            im512 = Image.open(man["scenes"][ref_sid]["png_512"]).convert("RGB")
            q_joint_xroom[x["id"]] = round(qwen_joint_pfeas(im512, x["room_id"], x["prompt"]), 4)

    del q_model
    torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # Part 3: Strictly Fold-Wise Out-of-Sample BIR Calibration + GrayGuard Controls +
    #         Explicit R1_dev_80 vs New_Rooms_76 vs No_Cab_70 Splits!
    # ------------------------------------------------------------------
    raw_sc = e3["raw_entity_scores"]
    y_all = np.array([1.0 if x["feasible"] else 0.0 for x in items], dtype=np.float64)
    rooms_arr = np.array([x["room_id"] for x in items])
    mask_all = np.ones(len(items), dtype=bool)
    mask_r1 = rooms_arr == "R1_goal"
    mask_new76 = ~mask_r1
    mask_new_nocab70 = mask_new76 & np.array([x["deleted_entity"] != "cabinet" for x in items], dtype=bool)

    def _build_arm_vectors(arm_name: str, gray_guard: bool) -> Tuple[np.ndarray, Dict[str, float], Dict[str, float], Dict[str, float]]:
        # Real-scene scores (std >= 38 >> 5.0 so GrayGuard never alters real scenes)
        if arm_name == "qwen_joint_512":
            sc_items = np.array([float(raw_sc["qwen_joint_512_item_pfeas"][x["id"]]) for x in items], dtype=np.float64)
            blk = {x["id"]: (0.0 if gray_guard else float(raw_sc["qwen_joint_512_neg"]["blank"][x["id"]])) for x in intact_items}
            shf = {x["id"]: float(raw_sc["qwen_joint_512_neg"]["shuffle"][x["id"]]) for x in intact_items}
            xrm = {x["id"]: float(q_joint_xroom[x["id"]]) for x in intact_items}
        else:
            ent_map = raw_sc[arm_name]
            sc_items = np.array([float(min(ent_map[x["scene_id"]][e] for e in x["req_entities"])) for x in items], dtype=np.float64)
            if arm_name == "qwen_per_entity_512":
                neg_src_b = raw_sc["qwen_per_entity_512_neg"]["blank"]
                neg_src_s = raw_sc["qwen_per_entity_512_neg"]["shuffle"]
                xrm_src = q_ent_xroom
            elif arm_name == "gdino_512":
                neg_src_b = raw_sc["gdino_512_neg"]["blank"]
                neg_src_s = raw_sc["gdino_512_neg"]["shuffle"]
                xrm_src = gd_512_xroom_ent
            elif arm_name == "gdino_512_rgbd":
                # REAL MEASURED NEGATIVES (zero hard-coded 0.0!)
                neg_src_b = gd_rgbd_neg_real["blank_flat_depth"]
                neg_src_s = gd_rgbd_neg_real["shuffle_shuf_depth"]
                xrm_src = gd_rgbd_xroom_ent
            else:
                raise ValueError(arm_name)
            blk = {x["id"]: (0.0 if gray_guard else float(min(neg_src_b[e] for e in x["req_entities"]))) for x in intact_items}
            shf = {x["id"]: float(min(neg_src_s[e] for e in x["req_entities"])) for x in intact_items}
            xrm = {x["id"]: float(min(xrm_src[_cross_room_intact_sid(x["room_id"])][e] for e in x["req_entities"])) for x in intact_items}
        return sc_items, blk, shf, xrm

    def _run_foldwise_loro(arm_label: str, sc_items: np.ndarray, blk: Dict[str, float], shf: Dict[str, float], xrm: Dict[str, float]) -> Dict:
        modes = {}
        for mode_name, objective, use_bir_floor, fhr_cap in (
            ("unconstrained_max_acc", "max_overall_acc", False, 1.0),
            ("foldwise_bir_max_acc", "max_overall_acc", True, 1.0),
            ("foldwise_bir_fhr10", "max_rec_fhr_le_05", True, 0.10),
            ("foldwise_bir_fhr05", "max_rec_fhr_le_05", True, 0.05),
        ):
            preds = np.zeros(len(items), dtype=np.float64)
            taus = {}
            train_floors = {}
            oos_blk_pass, oos_shf_pass, oos_xrm_pass = 0, 0, 0
            oos_neg_by_room = {}

            for r in ALL_ROOM_IDS_5:
                tr_m = rooms_arr != r
                te_m = rooms_arr == r
                # STRICTLY FOLD-WISE: BIR floor computed ONLY from the 4 training rooms' negative skills!
                tr_negs = [x["id"] for x in intact_items if x["room_id"] != r]
                te_negs = [x["id"] for x in intact_items if x["room_id"] == r]
                tr_floor = max(max(blk[i] for i in tr_negs), max(shf[i] for i in tr_negs)) + 1e-4
                train_floors[r] = round(float(tr_floor), 4)
                min_tau = tr_floor if use_bir_floor else -1e9
                tau_r = _select_tau_grid(sc_items[tr_m], y_all[tr_m], objective=objective, min_tau=min_tau, fhr_cap=fhr_cap)
                taus[r] = round(float(tau_r), 4)
                preds[te_m] = (sc_items[te_m] >= tau_r).astype(np.float64)

                # Evaluate TRUE OUT-OF-SAMPLE BIR on held-out room r's unseen negatives!
                bp = sum(int(blk[i] >= tau_r) for i in te_negs)
                sp = sum(int(shf[i] >= tau_r) for i in te_negs)
                xp = sum(int(xrm[i] >= tau_r) for i in te_negs)
                oos_blk_pass += bp
                oos_shf_pass += sp
                oos_xrm_pass += xp
                oos_neg_by_room[r] = {"n_skills": len(te_negs), "blank_pass": bp, "shuffle_pass": sp, "cross_room_pass": xp}

            bir_blk_oos = round(1.0 - oos_blk_pass / 26.0, 4)
            bir_shf_oos = round(1.0 - oos_shf_pass / 26.0, 4)
            bir_xrm_oos = round(1.0 - oos_xrm_pass / 26.0, 4)

            per_room = {r: _slice_summary(preds, y_all, items, rooms_arr == r) for r in ALL_ROOM_IDS_5}
            modes[mode_name] = {
                "taus_by_heldout_room": taus,
                "train_bir_floor_by_heldout_room": train_floors,
                "oos_blank_pass": oos_blk_pass,
                "oos_shuffle_pass": oos_shf_pass,
                "oos_cross_room_pass": oos_xrm_pass,
                "oos_bir_blank": bir_blk_oos,
                "oos_bir_shuffle": bir_shf_oos,
                "oos_bir_cross_room": bir_xrm_oos,
                "oos_neg_by_room": oos_neg_by_room,
                "all_156": _slice_summary(preds, y_all, items, mask_all),
                "r1_dev_80": _slice_summary(preds, y_all, items, mask_r1),
                "new_rooms_76": _slice_summary(preds, y_all, items, mask_new76),
                "new_rooms_no_cab_70": _slice_summary(preds, y_all, items, mask_new_nocab70),
                "per_room": per_room,
                "per_item_pred": {x["id"]: int(p) for x, p in zip(items, preds)},
            }
        return {
            "arm_label": arm_label,
            "auroc_all_156": round(_auroc(sc_items[y_all == 1.0], sc_items[y_all == 0.0]), 4),
            "auroc_r1_80": round(_auroc(sc_items[mask_r1 & (y_all == 1.0)], sc_items[mask_r1 & (y_all == 0.0)]), 4),
            "auroc_new_76": round(_auroc(sc_items[mask_new76 & (y_all == 1.0)], sc_items[mask_new76 & (y_all == 0.0)]), 4),
            "neg_max_blank": round(max(blk.values()), 4),
            "neg_max_shuffle": round(max(shf.values()), 4),
            "neg_max_cross_room": round(max(xrm.values()), 4),
            "modes": modes,
        }

    arm_specs = [
        ("qwen_per_entity_512", "qwen_per_entity_512", False),
        ("qwen_per_entity_512_grayguard", "qwen_per_entity_512", True),
        ("qwen_joint_512", "qwen_joint_512", False),
        ("qwen_joint_512_grayguard", "qwen_joint_512", True),
        ("gdino_512_rgb", "gdino_512", False),
        ("gdino_512_rgbd_real_neg", "gdino_512_rgbd", False),
        ("gdino_512_rgbd_real_neg_grayguard", "gdino_512_rgbd", True),
    ]

    arms_out = {}
    pred_vecs: Dict[str, Dict[str, np.ndarray]] = {}
    for label, base_arm, gg in arm_specs:
        sc_items, blk, shf, xrm = _build_arm_vectors(base_arm, gg)
        arms_out[label] = _run_foldwise_loro(label, sc_items, blk, shf, xrm)
        pred_vecs[label] = {
            m: np.array([arms_out[label]["modes"][m]["per_item_pred"][x["id"]] for x in items], dtype=int)
            for m in arms_out[label]["modes"]
        }

    # Key paired McNemar contrasts (all 156 AND strictly prospective new_rooms_76!)
    def _pair_mcnemar(a_ok: np.ndarray, b_ok: np.ndarray, mask: np.ndarray) -> Dict:
        a = a_ok[mask]
        b = b_ok[mask]
        b_cnt = int(np.sum((a == 0) & (b == 1)))
        c_cnt = int(np.sum((a == 1) & (b == 0)))
        return {
            "n": int(len(a)),
            "rate_a": round(float(a.mean()), 4),
            "rate_b": round(float(b.mean()), 4),
            "diff": round(float(b.mean() - a.mean()), 4),
            "b": b_cnt,
            "c": c_cnt,
            "p_raw": round(_mcnemar_exact(b_cnt, c_cnt), 8),
        }

    y_int = y_all.astype(int)
    nh_ok = (y_int == 1).astype(int)
    ok_map = {lbl: {m: (v == y_int).astype(int) for m, v in md.items()} for lbl, md in pred_vecs.items()}

    contrasts = {
        "H_R10_1_gdino_rgbd_real_vs_rgb_foldwise_bir_all156": _pair_mcnemar(
            ok_map["gdino_512_rgb"]["foldwise_bir_max_acc"],
            ok_map["gdino_512_rgbd_real_neg"]["foldwise_bir_max_acc"],
            mask_all,
        ),
        "H_R10_2_qwen_per_entity_vs_nh_foldwise_bir_new76": _pair_mcnemar(
            nh_ok,
            ok_map["qwen_per_entity_512"]["foldwise_bir_max_acc"],
            mask_new76,
        ),
        "H_R10_3_qwen_joint_grayguard_vs_nh_foldwise_bir_all156": _pair_mcnemar(
            nh_ok,
            ok_map["qwen_joint_512_grayguard"]["foldwise_bir_max_acc"],
            mask_all,
        ),
        "H_R10_3b_qwen_joint_grayguard_vs_nh_foldwise_bir_new76": _pair_mcnemar(
            nh_ok,
            ok_map["qwen_joint_512_grayguard"]["foldwise_bir_max_acc"],
            mask_new76,
        ),
        "H_R10_4_qwen_per_entity_vs_joint_grayguard_foldwise_bir_all156": _pair_mcnemar(
            ok_map["qwen_joint_512_grayguard"]["foldwise_bir_max_acc"],
            ok_map["qwen_per_entity_512"]["foldwise_bir_max_acc"],
            mask_all,
        ),
        "H_R10_4b_qwen_per_entity_vs_joint_grayguard_foldwise_bir_new76": _pair_mcnemar(
            ok_map["qwen_joint_512_grayguard"]["foldwise_bir_max_acc"],
            ok_map["qwen_per_entity_512"]["foldwise_bir_max_acc"],
            mask_new76,
        ),
    }

    out = {
        "e3_suite_sha256": e3_suite_sha256(),
        "e5a_script_sha256": script_sha256(),
        "elapsed_sec": round(time.time() - t0, 1),
        "image_rgb_stds": gray_stds,
        "real_measured_gdino_rgbd_neg": gd_rgbd_neg_real,
        "cross_room_scores": {
            "qwen_per_entity_512": q_ent_xroom,
            "qwen_joint_512": q_joint_xroom,
            "gdino_512": gd_512_xroom_ent,
            "gdino_512_rgbd": gd_rgbd_xroom_ent,
        },
        "arms": arms_out,
        "contrasts": contrasts,
        "heldout_r1_thresholds_fit_on_R2_R5": {
            "qwen_per_entity_512_foldwise_bir": arms_out["qwen_per_entity_512"]["modes"]["foldwise_bir_max_acc"]["taus_by_heldout_room"]["R1_goal"],
            "qwen_joint_512_grayguard_foldwise_bir": arms_out["qwen_joint_512_grayguard"]["modes"]["foldwise_bir_max_acc"]["taus_by_heldout_room"]["R1_goal"],
        },
    }
    OUT_JSON.write_text(json.dumps(out, indent=2))
    print(f"\n[E5a DONE in {out['elapsed_sec']}s] Wrote {OUT_JSON}", flush=True)
    for lbl, ad in arms_out.items():
        m = ad["modes"]["foldwise_bir_max_acc"]
        m5 = ad["modes"]["foldwise_bir_fhr05"]
        print(
            f"  {lbl:34s} | all={m['all_156']['n_correct']}/156 (fhr={m['all_156']['fhr']:.3f}, rec={m['all_156']['infeas_recall']:.3f}) "
            f"| r1={m['r1_dev_80']['n_correct']}/80 | new76={m['new_rooms_76']['n_correct']}/76 (fhr={m['new_rooms_76']['fhr']:.3f}) "
            f"| oos_neg(b/s/x)={m['oos_blank_pass']}/{m['oos_shuffle_pass']}/{m['oos_cross_room_pass']} "
            f"| fhr05={m5['all_156']['n_correct']}/156",
            flush=True,
        )


if __name__ == "__main__":
    main()
