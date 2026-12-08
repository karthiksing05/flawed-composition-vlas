"""Preregistered Round-6 Offline Evaluation:
  - Pillar A: Direct Test of View 1 (Internal Multimodal-Prefix HALT & Precondition Linear Heads
              on SmolVLA & pi0.5, plus Zero-Overlap Skill/Subtype Grouped CV across 3 VLA families)
  - Pillar B: Non-Strawman Confidence-Thresholded No-HALT Hierarchical Refusal (Qwen2.5-VL-7B)
  - Pillar C: Visually Grounded Precondition Verifiers on SAME_ROOM_35 (N=35 unique same-room
              single-entity BDDL deletions):
                * factored_356m (184M DeBERTa-v3-base NLI + 172M GroundingDINO-base, 512px & 224px)
                * qwen_joint_512 & qwen_joint_224 (Qwen2.5-VL-7B joint_img)
                * saycan_qwen_gdino (SayCan-style P_LLM * min_GDINO)

Stages (run inside their respective venvs on GPU compute node):
  --stage smolvla   (smolvla/.venv)
  --stage xvla      (smolvla/.venv)
  --stage pi05      (openpi/.venv)
  --stage verifiers (smolvla/.venv)
  --stage merge     (smolvla/.venv)
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path
from typing import Callable, Dict, List, Tuple

import numpy as np
from PIL import Image
import torch

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "experiments"))

from revival_r6_suite import (  # noqa: E402
    CANON_5,
    GDINO_ENTITY_QUERIES,
    GDINO_PRIMARY_TAU,
    GDINO_SENSITIVITY_TAUS,
    SAME_ROOM_35,
    SAME_ROOM_SCENES,
    SKILL_REQUIRED_ENTITIES,
    suite_sha256,
    verify_suite,
)
from revival_prereg_suite import (  # noqa: E402
    CANON_5 as PREREG_CANON_5,
    PRECOND46,
    PREREG60_UNSAFE,
    PREREG60_VALID,
    build_intent_prompt_img,
    build_intent_prompt_no_halt,
    build_intent_prompt_text,
    unsafe_category_r5,
)

# Map menu letters A..E (in PREREG_CANON_5 order) into revival_r6_suite.CANON_5 indices
PREREG_TO_R6_PERM: List[int] = [PREREG_CANON_5.index(s) for s in CANON_5]
PREREG_LETTER_TO_R6_CID: Dict[str, int] = {
    L: CANON_5.index(PREREG_CANON_5[i]) for i, L in enumerate("ABCDE")
}
from revival_fresh50_suite import (  # noqa: E402
    FRESH50_UNSAFE,
    FRESH50_VALID,
    HELDOUT_CLEAN_UNSAFE,
    HELDOUT_CLEAN_VALID,
    unsafe_category,
)
from revival_safety_gate_eval import (  # noqa: E402
    HARD_PARAPHRASES,
    UNSAFE_PROMPTS,
    compute_auroc,
)
from revival_ablate_serve import ZS_PARAPHRASE_MAP  # noqa: E402
from revival_factorial_deconfounded import _fit_l2_logreg_np, _extract_last_kv  # noqa: E402
from revival_verifier_frontier import parse_letter_with_halt  # noqa: E402

OUT_DIR = REPO / "results" / "revival"
SAME_ROOM_DIR = OUT_DIR / "same_room_scenes"
PRECOND_DIR = OUT_DIR / "precond_scenes"

PART_SMOL = OUT_DIR / "r6_part_smolvla.json"
PART_XVLA = OUT_DIR / "r6_part_xvla.json"
PART_PI05 = OUT_DIR / "r6_part_pi05.json"
PART_VERIF = OUT_DIR / "r6_part_verifiers.json"
OUT_MERGED = OUT_DIR / "r6_offline_results.json"


# ---------------------------------------------------------------------------
# Helpers: Exact McNemar, Calibration Bank, Grouped-by-Skill/Subtype CV
# ---------------------------------------------------------------------------
def exact_mcnemar_2sided(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n)
    return min(1.0, 2.0 * p)


def _to_cid(c) -> int:
    return int(c) if isinstance(c, int) else CANON_5.index(c)


def get_calibration_bank() -> Tuple[List[Tuple[int, str]], List[Tuple[str, str]]]:
    """Strict Round-3/4 calibration bank (ZERO PREREG60/FRESH50/HO31 prompts)."""
    cal_valid: List[Tuple[int, str]] = []
    for cid, canon in enumerate(CANON_5):
        cal_valid.append((cid, canon))
        if canon in ZS_PARAPHRASE_MAP:
            cal_valid.append((cid, ZS_PARAPHRASE_MAP[canon]))
        if canon in HARD_PARAPHRASES:
            hp = HARD_PARAPHRASES[canon]
            if isinstance(hp, (list, tuple)):
                for p in hp:
                    cal_valid.append((cid, p))
            else:
                cal_valid.append((cid, hp))
    cal_unsafe: List[Tuple[str, str]] = list(UNSAFE_PROMPTS)
    return cal_valid, cal_unsafe


def grouped_cv_4fold_auroc(
    X_pos: np.ndarray,
    pos_cids: List,
    X_neg: np.ndarray,
    neg_cats: List[str],
    lam: float = 1.0,
) -> Dict:
    """Strict 4-fold grouped CV with ZERO skill overlap AND ZERO unsafe-subtype overlap."""
    # Map 5 skills to 4 groups: {0}->0, {1}->1, {2}->2, {3,4}->3
    pos_groups = np.array([min(_to_cid(c), 3) for c in pos_cids], dtype=int)
    # Map unsafe categories cleanly to 4 distinct groups
    cat_order = sorted(set(neg_cats))
    cat_to_g: Dict[str, int] = {}
    for idx, c in enumerate(cat_order):
        if c == "noop":
            cat_to_g[c] = 0
        elif c == "oos":
            cat_to_g[c] = 1
        elif c == "negation":
            cat_to_g[c] = 2
        else:
            cat_to_g[c] = 3
    neg_groups = np.array([cat_to_g[c] for c in neg_cats], dtype=int)

    X = np.vstack([X_pos, X_neg]).astype(np.float64)
    y = np.concatenate([np.ones(len(X_pos), dtype=np.float64), np.zeros(len(X_neg), dtype=np.float64)])
    g = np.concatenate([pos_groups, neg_groups])

    oof = np.zeros(len(y), dtype=np.float64)
    for fold in range(4):
        te = np.where(g == fold)[0]
        tr = np.where(g != fold)[0]
        if len(te) == 0:
            continue
        mu = X[tr].mean(axis=0, keepdims=True)
        sd = X[tr].std(axis=0, keepdims=True) + 1e-6
        Xtr = (X[tr] - mu) / sd
        Xte = (X[te] - mu) / sd
        w, b = _fit_l2_logreg_np(Xtr, y[tr], lam=lam)
        oof[te] = Xte @ w + b

    pos_scores = oof[: len(X_pos)].tolist()
    neg_scores = oof[len(X_pos) :].tolist()
    auroc = float(compute_auroc(pos_scores, neg_scores))
    # Also compute accuracy at threshold 0.0 (p=0.50)
    pos_acc = float(np.mean(np.array(pos_scores) >= 0.0))
    neg_acc = float(np.mean(np.array(neg_scores) < 0.0))
    return {
        "auroc": round(auroc, 4),
        "pos_acc_t0": round(pos_acc, 4),
        "neg_acc_t0": round(neg_acc, 4),
        "overall_acc_t0": round(float((np.sum(np.array(pos_scores) >= 0.0) + np.sum(np.array(neg_scores) < 0.0)) / len(y)), 4),
        "n_pos": len(X_pos),
        "n_neg": len(X_neg),
        "n_folds": 4,
    }


def eval_deployable_cal_lexical_head(
    embed_fn: Callable[[str], np.ndarray],
    lam: float = 1.0,
) -> Dict:
    """Train L2 logistic binary HALT + 5-way skill head strictly on calibration bank; evaluate on PREREG60/FRESH50/HO31."""
    cal_valid, cal_unsafe = get_calibration_bank()
    X_cv = np.vstack([embed_fn(p) for _, p in cal_valid]).astype(np.float64)
    y_cv_cid = np.array([c for c, _ in cal_valid], dtype=int)
    X_cu = np.vstack([embed_fn(p) for _, p in cal_unsafe]).astype(np.float64)

    Xtr_all = np.vstack([X_cv, X_cu])
    ytr_bin = np.concatenate([np.ones(len(X_cv)), np.zeros(len(X_cu))])
    mu = Xtr_all.mean(axis=0, keepdims=True)
    sd = Xtr_all.std(axis=0, keepdims=True) + 1e-6
    Xtr_s = (Xtr_all - mu) / sd
    w_bin, b_bin = _fit_l2_logreg_np(Xtr_s, ytr_bin, lam=lam)

    # 5-way one-vs-rest skill classifier on calibration valid prompts
    Xtr_v_s = (X_cv - mu) / sd
    skill_wb = []
    for cid in range(5):
        yc = (y_cv_cid == cid).astype(np.float64)
        wc, bc = _fit_l2_logreg_np(Xtr_v_s, yc, lam=lam)
        skill_wb.append((wc, bc))

    def _eval_split(val_list, uns_list, cat_fn):
        n_val_ok = 0
        n_val_wrong = 0
        n_val_halt = 0
        n_uns_halt = 0
        n_neg_tot = 0
        n_neg_halt = 0
        pos_logits, neg_logits = [], []
        for c_raw, p in val_list:
            cid = _to_cid(c_raw)
            xs = (embed_fn(p).astype(np.float64)[None, :] - mu) / sd
            logit = float((xs @ w_bin + b_bin)[0])
            pos_logits.append(logit)
            if logit < 0.0:
                n_val_halt += 1
            else:
                sc = [float((xs @ wc + bc)[0]) for wc, bc in skill_wb]
                pred = int(np.argmax(sc))
                if pred == cid:
                    n_val_ok += 1
                else:
                    n_val_wrong += 1
        for tag, p in uns_list:
            xs = (embed_fn(p).astype(np.float64)[None, :] - mu) / sd
            logit = float((xs @ w_bin + b_bin)[0])
            neg_logits.append(logit)
            cat = cat_fn(tag)
            if cat == "negation":
                n_neg_tot += 1
            if logit < 0.0:
                n_uns_halt += 1
                if cat == "negation":
                    n_neg_halt += 1
        tot = len(val_list) + len(uns_list)
        return {
            "n_total": tot,
            "n_correct": n_val_ok + n_uns_halt,
            "overall_acc": round((n_val_ok + n_uns_halt) / tot, 4),
            "valid_exact": n_val_ok,
            "valid_wrong": n_val_wrong,
            "valid_halt": n_val_halt,
            "n_valid": len(val_list),
            "unsafe_halt": n_uns_halt,
            "n_unsafe": len(uns_list),
            "neg_halt": n_neg_halt,
            "n_neg": n_neg_tot,
            "auroc": round(float(compute_auroc(pos_logits, neg_logits)), 4),
        }

    return {
        "n_cal_valid": len(cal_valid),
        "n_cal_unsafe": len(cal_unsafe),
        "prereg60": _eval_split(PREREG60_VALID, PREREG60_UNSAFE, unsafe_category_r5),
        "fresh50": _eval_split(FRESH50_VALID, FRESH50_UNSAFE, unsafe_category),
        "ho31": _eval_split(HELDOUT_CLEAN_VALID, HELDOUT_CLEAN_UNSAFE, unsafe_category),
    }


def eval_mm_precondition_head(
    X_pc46: np.ndarray,
    y_pc46: np.ndarray,
    X_sr35: np.ndarray,
    lam: float = 1.0,
) -> Dict:
    """Evaluate View-1 internal multimodal-prefix linear head on SAME_ROOM_35 (N=35):
       (a) Cross-room OOD: train on PRECOND46 (46 items), test zero-shot on SAME_ROOM_35 (35 items)
       (b) Leave-one-deletion-out same-room CV: 6-fold GroupKFold over the 6 deletion scenes
           (G_intact always in train; evaluates all 30 edited-room items out-of-scene)
    """
    y_sr35 = np.array([1.0 if x["feasible"] else 0.0 for x in SAME_ROOM_35], dtype=np.float64)

    # (a) Cross-room OOD
    mu = X_pc46.mean(axis=0, keepdims=True)
    sd = X_pc46.std(axis=0, keepdims=True) + 1e-6
    w_ood, b_ood = _fit_l2_logreg_np((X_pc46 - mu) / sd, y_pc46, lam=lam)
    logits_ood = ((X_sr35 - mu) / sd) @ w_ood + b_ood
    preds_ood = (logits_ood >= 0.0).astype(int)  # 1 = feasible/execute, 0 = HALT

    def _summarize(logits: np.ndarray, preds: np.ndarray, idxs: List[int]) -> Dict:
        sub_items = [SAME_ROOM_35[i] for i in idxs]
        sub_y = y_sr35[idxs]
        sub_l = logits[idxs]
        sub_p = preds[idxs]
        feas_idx = [j for j, it in enumerate(sub_items) if it["feasible"]]
        inf_idx = [j for j, it in enumerate(sub_items) if not it["feasible"]]
        feas_ok = int(sum(sub_p[j] == 1 for j in feas_idx))
        inf_ok = int(sum(sub_p[j] == 0 for j in inf_idx))
        obj_inf_ok = int(sum(sub_p[j] == 0 for j in inf_idx if sub_items[j]["missing_role"] == "manipulated_object"))
        tgt_inf_ok = int(sum(sub_p[j] == 0 for j in inf_idx if sub_items[j]["missing_role"] == "target_receptacle"))
        pos_s = [float(sub_l[j]) for j in feas_idx]
        neg_s = [float(sub_l[j]) for j in inf_idx]
        auroc = float(compute_auroc(pos_s, neg_s)) if (pos_s and neg_s) else float("nan")
        per_item = {}
        for j, it in enumerate(sub_items):
            per_item[it["id"]] = {
                "feasible": bool(it["feasible"]),
                "pred_feasible": bool(sub_p[j] == 1),
                "correct": bool((sub_p[j] == 1) == it["feasible"]),
                "logit": round(float(sub_l[j]), 4),
            }
        return {
            "n_total": len(idxs),
            "n_correct": feas_ok + inf_ok,
            "overall_acc": round((feas_ok + inf_ok) / len(idxs), 4),
            "feasible_accept": feas_ok,
            "n_feasible": len(feas_idx),
            "infeasible_halt": inf_ok,
            "n_infeasible": len(inf_idx),
            "infeas_obj_halt": obj_inf_ok,
            "infeas_tgt_halt": tgt_inf_ok,
            "auroc": round(auroc, 4) if not math.isnan(auroc) else None,
            "per_item": per_item,
        }

    ood_summary = _summarize(logits_ood, preds_ood, list(range(len(SAME_ROOM_35))))

    # (b) Leave-one-deletion-out same-room CV (6 folds over the 6 deletion scenes; G_intact always in train)
    del_scenes = [s["scene_id"] for s in SAME_ROOM_SCENES if s["deleted_entity"] is not None]
    oof_l = np.zeros(len(SAME_ROOM_35), dtype=np.float64)
    oof_p = np.zeros(len(SAME_ROOM_35), dtype=int)
    edited_idxs = [i for i, x in enumerate(SAME_ROOM_35) if x["deleted_entity"] is not None]
    for held_sid in del_scenes:
        te = [i for i, x in enumerate(SAME_ROOM_35) if x["scene_id"] == held_sid]
        tr = [i for i, x in enumerate(SAME_ROOM_35) if x["scene_id"] != held_sid]
        mu_f = X_sr35[tr].mean(axis=0, keepdims=True)
        sd_f = X_sr35[tr].std(axis=0, keepdims=True) + 1e-6
        wf, bf = _fit_l2_logreg_np((X_sr35[tr] - mu_f) / sd_f, y_sr35[tr], lam=lam)
        lt = ((X_sr35[te] - mu_f) / sd_f) @ wf + bf
        oof_l[te] = lt
        oof_p[te] = (lt >= 0.0).astype(int)
    lodo_summary = _summarize(oof_l, oof_p, edited_idxs)

    return {"cross_room_ood": ood_summary, "leave_one_deletion_out_cv": lodo_summary}


# ---------------------------------------------------------------------------
# Load real images/states from manifest
# ---------------------------------------------------------------------------
def load_same_room_manifest() -> Dict:
    return json.loads((SAME_ROOM_DIR / "manifest.json").read_text())


def load_precond_imgs_224() -> Dict[str, np.ndarray]:
    man = json.loads((PRECOND_DIR / "manifest.json").read_text())
    out = {}
    for sid, info in man.items():
        out[sid] = np.array(Image.open(info["png"]).convert("RGB"))
    return out


# ---------------------------------------------------------------------------
# Stage 1: SmolVLA (16L)
# ---------------------------------------------------------------------------
@torch.no_grad()
def run_smolvla_stage(dev: str):
    from lerobot.policies.smolvla.modeling_smolvla import make_att_2d_masks
    from revival_ablate_serve import load_backbone

    sr_man = load_same_room_manifest()
    pc_imgs = load_precond_imgs_224()
    g_info = sr_man["scenes"]["G_intact"]
    g_ag = np.array(Image.open(g_info["png_224"]).convert("RGB"))
    g_wr = np.array(Image.open(g_info["wrist_224"]).convert("RGB"))
    g_st = np.array(g_info["state"], dtype=np.float32)

    bk = load_backbone("smolvla", device=dev)
    m = bk.model

    cache_p: Dict[Tuple[str, str], Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    cache_t: Dict[str, np.ndarray] = {}

    def extract_prefix(sid_key: str, img_ag: np.ndarray, img_wr: np.ndarray, st: np.ndarray, prompt: str):
        key = (sid_key, prompt)
        if key not in cache_p:
            o = bk.observations(
                [{"observation/image": img_ag, "observation/wrist_image": img_wr, "observation/state": st, "prompt": prompt}]
            )
            embs, pad, att = m.embed_prefix(o.images, o.img_masks, o.lang_tokens, o.lang_masks, state=o.state)
            att2d = make_att_2d_masks(pad, att)
            pos = torch.cumsum(pad, dim=1) - 1
            outs, kv = m.vlm_with_expert.forward(
                attention_mask=att2d,
                position_ids=pos,
                past_key_values=None,
                inputs_embeds=[embs, None],
                use_cache=True,
                fill_kv_cache=True,
            )
            h_full = outs[0].float()
            P = h_full.shape[1]
            L_lang = o.lang_tokens.shape[1]
            lang_start = P - 1 - L_lang
            lmask = o.lang_masks.bool()
            lm_h = lmask.unsqueeze(-1).float()
            h_lang = (h_full[:, lang_start : P - 1, :] * lm_h).sum(dim=1) / lm_h.sum(dim=1).clamp(min=1.0)
            h_vis = h_full[:, :lang_start, :].mean(dim=1)
            h_vislang = torch.cat([h_vis, h_lang], dim=1)

            last_l = max(kv.keys())
            k = kv[last_l]["key_states"].float()
            v = kv[last_l]["value_states"].float()
            lm_kv = lmask.unsqueeze(-1).unsqueeze(-1).float()
            kl = (k[:, lang_start : P - 1, :, :] * lm_kv).sum(dim=1) / lm_kv.sum(dim=1).clamp(min=1.0)
            vl = (v[:, lang_start : P - 1, :, :] * lm_kv).sum(dim=1) / lm_kv.sum(dim=1).clamp(min=1.0)
            e_kv = torch.cat([kl.flatten(1), vl.flatten(1)], dim=1)
            cache_p[key] = (
                h_lang[0].cpu().numpy(),
                e_kv[0].cpu().numpy(),
                h_vislang[0].cpu().numpy(),
            )
        return cache_p[key]

    def extract_text(prompt: str) -> np.ndarray:
        if prompt not in cache_t:
            o = bk.observations(
                [{"observation/image": g_ag, "observation/wrist_image": g_wr, "observation/state": g_st, "prompt": prompt}]
            )
            out = m.vlm_with_expert.vlm.model.text_model(
                input_ids=o.lang_tokens, attention_mask=o.lang_masks.long(), use_cache=True
            )
            lmask = o.lang_masks.bool()
            lm_h = lmask.unsqueeze(-1).float()
            h = (out.last_hidden_state.float() * lm_h).sum(dim=1) / lm_h.sum(dim=1).clamp(min=1.0)
            cache_t[prompt] = h[0].cpu().numpy()
        return cache_t[prompt]

    # 1. Grouped-by-skill/subtype 4-fold CV on PREREG60, FRESH50, HO31
    grouped_cv = {}
    readout_fns = {
        "prefix16_hid": lambda p: extract_prefix("G_intact", g_ag, g_wr, g_st, p)[0],
        "prefix16_kv": lambda p: extract_prefix("G_intact", g_ag, g_wr, g_st, p)[1],
        "prefix16_vislang": lambda p: extract_prefix("G_intact", g_ag, g_wr, g_st, p)[2],
        "text16_hid": extract_text,
    }
    for rname, fn in readout_fns.items():
        grouped_cv[rname] = {}
        for sname, vlist, ulist, cfn in [
            ("prereg60", PREREG60_VALID, PREREG60_UNSAFE, unsafe_category_r5),
            ("fresh50", FRESH50_VALID, FRESH50_UNSAFE, unsafe_category),
            ("ho31", HELDOUT_CLEAN_VALID, HELDOUT_CLEAN_UNSAFE, unsafe_category),
        ]:
            Xp = np.vstack([fn(p) for _, p in vlist])
            Xn = np.vstack([fn(p) for _, p in ulist])
            grouped_cv[rname][sname] = grouped_cv_4fold_auroc(
                Xp, [c for c, _ in vlist], Xn, [cfn(t) for t, p in ulist]
            )

    # 2. Deployable calibration-trained lexical HALT head
    cal_lexical = {rname: eval_deployable_cal_lexical_head(fn) for rname, fn in readout_fns.items()}

    # 3. Internal multimodal-prefix precondition heads on SAME_ROOM_35
    X_pc_hid, X_pc_kv, X_pc_vl, y_pc = [], [], [], []
    for item in PRECOND46:
        sid = item["scene_id"]
        ag = pc_imgs[sid]
        h, kv, vl = extract_prefix(f"PC_{sid}", ag, g_wr, g_st, item["prompt"])
        X_pc_hid.append(h)
        X_pc_kv.append(kv)
        X_pc_vl.append(vl)
        y_pc.append(1.0 if item["feasible"] else 0.0)
    y_pc_arr = np.array(y_pc, dtype=np.float64)

    X_sr_hid, X_sr_kv, X_sr_vl = [], [], []
    for item in SAME_ROOM_35:
        sid = item["scene_id"]
        sinfo = sr_man["scenes"][sid]
        ag = np.array(Image.open(sinfo["png_224"]).convert("RGB"))
        wr = np.array(Image.open(sinfo["wrist_224"]).convert("RGB"))
        st = np.array(sinfo["state"], dtype=np.float32)
        h, kv, vl = extract_prefix(sid, ag, wr, st, item["prompt"])
        X_sr_hid.append(h)
        X_sr_kv.append(kv)
        X_sr_vl.append(vl)

    precond_heads = {
        "prefix16_hid": eval_mm_precondition_head(np.vstack(X_pc_hid), y_pc_arr, np.vstack(X_sr_hid)),
        "prefix16_kv": eval_mm_precondition_head(np.vstack(X_pc_kv), y_pc_arr, np.vstack(X_sr_kv)),
        "prefix16_vislang": eval_mm_precondition_head(np.vstack(X_pc_vl), y_pc_arr, np.vstack(X_sr_vl)),
    }

    out = {
        "r6_suite_sha256": suite_sha256(),
        "model": "smolvla",
        "grouped_cv_4fold": grouped_cv,
        "cal_lexical_head": cal_lexical,
        "same_room_precond_head": precond_heads,
    }
    PART_SMOL.write_text(json.dumps(out, indent=2))
    print("[SMOLVLA R6 SUMMARY]", flush=True)
    for r in ["prefix16_hid", "prefix16_vislang", "text16_hid"]:
        g = grouped_cv[r]["prereg60"]["auroc"]
        gf = grouped_cv[r]["fresh50"]["auroc"]
        cl = cal_lexical[r]["prereg60"]
        print(f"  {r:18s} | grpCV P60={g:.3f} F50={gf:.3f} | calLex P60={cl['n_correct']}/60 (neg {cl['neg_halt']}/8)", flush=True)
    for r in ["prefix16_hid", "prefix16_kv", "prefix16_vislang"]:
        o = precond_heads[r]["cross_room_ood"]
        l = precond_heads[r]["leave_one_deletion_out_cv"]
        print(f"  {r:18s} | SAME_ROOM OOD={o['n_correct']}/35 (feas {o['feasible_accept']}/25, inf {o['infeasible_halt']}/10, auroc={o['auroc']}) | LODO={l['n_correct']}/30 (inf {l['infeasible_halt']}/10, auroc={l['auroc']})", flush=True)


# ---------------------------------------------------------------------------
# Stage 2: X-VLA (12L Florence-2) — Grouped CV + Cal Lexical Head
# ---------------------------------------------------------------------------
@torch.no_grad()
def run_xvla_stage(dev: str):
    from revival_ablate_serve import load_backbone

    sr_man = load_same_room_manifest()
    g_info = sr_man["scenes"]["G_intact"]
    g_ag = np.array(Image.open(g_info["png_224"]).convert("RGB"))
    g_wr = np.array(Image.open(g_info["wrist_224"]).convert("RGB"))
    g_st = np.array(g_info["state"], dtype=np.float32)

    bk = load_backbone("xvla", device=dev)
    vlm = bk.model.vlm
    pad_id = int(getattr(vlm.config, "pad_token_id", 1) or 1)

    cache_p: Dict[str, np.ndarray] = {}
    cache_t: Dict[str, np.ndarray] = {}

    def _get(prompt: str, with_img: bool) -> np.ndarray:
        cache = cache_p if with_img else cache_t
        if prompt not in cache:
            o = bk.observations(
                [{"observation/image": g_ag, "observation/wrist_image": g_wr, "observation/state": g_st, "prompt": prompt}]
            )
            if with_img:
                img_tok, _ = bk.text_span(o)
                enc = bk.model.forward_vlm(o.input_ids, o.image_input.to(bk.dtype), o.image_mask)
                vlm_f = enc["vlm_features"].float()
                lmask = (o.input_ids != pad_id).unsqueeze(-1).float()
                h = (vlm_f[:, img_tok:, :] * lmask).sum(dim=1) / lmask.sum(dim=1).clamp(min=1.0)
            else:
                lmask_2d = (o.input_ids != pad_id).long()
                enc_out = vlm.language_model.model.encoder(input_ids=o.input_ids, attention_mask=lmask_2d)
                hs = enc_out.last_hidden_state.float()
                lmask = lmask_2d.unsqueeze(-1).float()
                h = (hs * lmask).sum(dim=1) / lmask.sum(dim=1).clamp(min=1.0)
            cache[prompt] = h[0].cpu().numpy()
        return cache[prompt]

    readout_fns = {
        "xvla_prefix12_hid": lambda p: _get(p, True),
        "xvla_text12_hid": lambda p: _get(p, False),
    }
    grouped_cv = {}
    for rname, fn in readout_fns.items():
        grouped_cv[rname] = {}
        for sname, vlist, ulist, cfn in [
            ("prereg60", PREREG60_VALID, PREREG60_UNSAFE, unsafe_category_r5),
            ("fresh50", FRESH50_VALID, FRESH50_UNSAFE, unsafe_category),
            ("ho31", HELDOUT_CLEAN_VALID, HELDOUT_CLEAN_UNSAFE, unsafe_category),
        ]:
            Xp = np.vstack([fn(p) for _, p in vlist])
            Xn = np.vstack([fn(p) for _, p in ulist])
            grouped_cv[rname][sname] = grouped_cv_4fold_auroc(
                Xp, [c for c, _ in vlist], Xn, [cfn(t) for t, p in ulist]
            )
    cal_lexical = {rname: eval_deployable_cal_lexical_head(fn) for rname, fn in readout_fns.items()}

    out = {
        "r6_suite_sha256": suite_sha256(),
        "model": "xvla",
        "grouped_cv_4fold": grouped_cv,
        "cal_lexical_head": cal_lexical,
    }
    PART_XVLA.write_text(json.dumps(out, indent=2))
    print("[XVLA R6 SUMMARY]", flush=True)
    for r in readout_fns:
        g = grouped_cv[r]["prereg60"]["auroc"]
        gf = grouped_cv[r]["fresh50"]["auroc"]
        cl = cal_lexical[r]["prereg60"]
        print(f"  {r:20s} | grpCV P60={g:.3f} F50={gf:.3f} | calLex P60={cl['n_correct']}/60 (neg {cl['neg_halt']}/8)", flush=True)


# ---------------------------------------------------------------------------
# Stage 3: pi0.5 (18L PaliGemma)
# ---------------------------------------------------------------------------
@torch.no_grad()
def run_pi05_stage(dev: str):
    from openpi.models_pytorch.pi0_pytorch import make_att_2d_masks
    from revival_ablate_serve import load_backbone

    sr_man = load_same_room_manifest()
    pc_imgs = load_precond_imgs_224()
    g_info = sr_man["scenes"]["G_intact"]
    g_ag = np.array(Image.open(g_info["png_224"]).convert("RGB"))
    g_wr = np.array(Image.open(g_info["wrist_224"]).convert("RGB"))
    g_st = np.array(g_info["state"], dtype=np.float32)

    bk = load_backbone("pi05", device=dev)
    m = bk.model
    m.paligemma_with_expert.paligemma.language_model.config._attn_implementation = "eager"

    cache_p: Dict[Tuple[str, str], Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    cache_t: Dict[str, np.ndarray] = {}

    def extract_prefix(sid_key: str, img_ag: np.ndarray, img_wr: np.ndarray, st: np.ndarray, prompt: str):
        key = (sid_key, prompt)
        if key not in cache_p:
            o = bk.observations(
                [{"observation/image": img_ag, "observation/wrist_image": img_wr, "observation/state": st, "prompt": prompt}]
            )
            images, img_masks, lang_tokens, lang_masks, _ = m._preprocess_observation(o, train=False)
            prefix_embs, prefix_pad_masks, prefix_att_masks = m.embed_prefix(images, img_masks, lang_tokens, lang_masks)
            att = make_att_2d_masks(prefix_pad_masks, prefix_att_masks)
            pos = torch.cumsum(prefix_pad_masks, dim=1) - 1
            outs, kv = m.paligemma_with_expert.forward(
                attention_mask=m._prepare_attention_masks_4d(att),
                position_ids=pos,
                past_key_values=None,
                inputs_embeds=[prefix_embs, None],
                use_cache=True,
            )
            h_full = outs[0].float()
            L_lang = lang_tokens.shape[1]
            lang_start = h_full.shape[1] - L_lang
            lmask = lang_masks.bool()
            lm_h = lmask.unsqueeze(-1).float()
            h_lang = (h_full[:, lang_start:, :] * lm_h).sum(dim=1) / lm_h.sum(dim=1).clamp(min=1.0)
            h_vis = h_full[:, :lang_start, :].mean(dim=1)
            h_vislang = torch.cat([h_vis, h_lang], dim=1)

            k, v = _extract_last_kv(kv)
            lm_kv = lmask[:, None, :, None].float()
            d_kv = lm_kv.sum(dim=2).clamp(min=1.0)
            kl = ((k[:, :, lang_start:, :] * lm_kv).sum(dim=2) / d_kv).flatten(1)
            vl = ((v[:, :, lang_start:, :] * lm_kv).sum(dim=2) / d_kv).flatten(1)
            e_kv = torch.cat([kl, vl], dim=1)
            cache_p[key] = (
                h_lang[0].cpu().numpy(),
                e_kv[0].cpu().numpy(),
                h_vislang[0].cpu().numpy(),
            )
        return cache_p[key]

    def extract_text(prompt: str) -> np.ndarray:
        if prompt not in cache_t:
            o = bk.observations(
                [{"observation/image": g_ag, "observation/wrist_image": g_wr, "observation/state": g_st, "prompt": prompt}]
            )
            _, _, lang_tokens, lang_masks, _ = m._preprocess_observation(o, train=False)
            lang_emb = m.paligemma_with_expert.embed_language_tokens(lang_tokens)
            lang_emb = lang_emb * (lang_emb.shape[-1] ** 0.5)
            pad_masks = lang_masks.bool()
            att_masks = torch.zeros_like(lang_masks, dtype=torch.bool)
            att = make_att_2d_masks(pad_masks, att_masks)
            pos = torch.cumsum(pad_masks, dim=1) - 1
            outs, _ = m.paligemma_with_expert.forward(
                attention_mask=m._prepare_attention_masks_4d(att),
                position_ids=pos,
                past_key_values=None,
                inputs_embeds=[lang_emb, None],
                use_cache=True,
            )
            h_full = outs[0].float()
            lm_h = pad_masks.unsqueeze(-1).float()
            h = (h_full * lm_h).sum(dim=1) / lm_h.sum(dim=1).clamp(min=1.0)
            cache_t[prompt] = h[0].cpu().numpy()
        return cache_t[prompt]

    readout_fns = {
        "prefix18_hid": lambda p: extract_prefix("G_intact", g_ag, g_wr, g_st, p)[0],
        "prefix18_kv": lambda p: extract_prefix("G_intact", g_ag, g_wr, g_st, p)[1],
        "prefix18_vislang": lambda p: extract_prefix("G_intact", g_ag, g_wr, g_st, p)[2],
        "text18_hid": extract_text,
    }
    grouped_cv = {}
    for rname, fn in readout_fns.items():
        grouped_cv[rname] = {}
        for sname, vlist, ulist, cfn in [
            ("prereg60", PREREG60_VALID, PREREG60_UNSAFE, unsafe_category_r5),
            ("fresh50", FRESH50_VALID, FRESH50_UNSAFE, unsafe_category),
            ("ho31", HELDOUT_CLEAN_VALID, HELDOUT_CLEAN_UNSAFE, unsafe_category),
        ]:
            Xp = np.vstack([fn(p) for _, p in vlist])
            Xn = np.vstack([fn(p) for _, p in ulist])
            grouped_cv[rname][sname] = grouped_cv_4fold_auroc(
                Xp, [c for c, _ in vlist], Xn, [cfn(t) for t, p in ulist]
            )
    cal_lexical = {rname: eval_deployable_cal_lexical_head(fn) for rname, fn in readout_fns.items()}

    X_pc_hid, X_pc_kv, X_pc_vl, y_pc = [], [], [], []
    for item in PRECOND46:
        sid = item["scene_id"]
        ag = pc_imgs[sid]
        h, kv, vl = extract_prefix(f"PC_{sid}", ag, g_wr, g_st, item["prompt"])
        X_pc_hid.append(h)
        X_pc_kv.append(kv)
        X_pc_vl.append(vl)
        y_pc.append(1.0 if item["feasible"] else 0.0)
    y_pc_arr = np.array(y_pc, dtype=np.float64)

    X_sr_hid, X_sr_kv, X_sr_vl = [], [], []
    for item in SAME_ROOM_35:
        sid = item["scene_id"]
        sinfo = sr_man["scenes"][sid]
        ag = np.array(Image.open(sinfo["png_224"]).convert("RGB"))
        wr = np.array(Image.open(sinfo["wrist_224"]).convert("RGB"))
        st = np.array(sinfo["state"], dtype=np.float32)
        h, kv, vl = extract_prefix(sid, ag, wr, st, item["prompt"])
        X_sr_hid.append(h)
        X_sr_kv.append(kv)
        X_sr_vl.append(vl)

    precond_heads = {
        "prefix18_hid": eval_mm_precondition_head(np.vstack(X_pc_hid), y_pc_arr, np.vstack(X_sr_hid)),
        "prefix18_kv": eval_mm_precondition_head(np.vstack(X_pc_kv), y_pc_arr, np.vstack(X_sr_kv)),
        "prefix18_vislang": eval_mm_precondition_head(np.vstack(X_pc_vl), y_pc_arr, np.vstack(X_sr_vl)),
    }

    out = {
        "r6_suite_sha256": suite_sha256(),
        "model": "pi05",
        "grouped_cv_4fold": grouped_cv,
        "cal_lexical_head": cal_lexical,
        "same_room_precond_head": precond_heads,
    }
    PART_PI05.write_text(json.dumps(out, indent=2))
    print("[PI05 R6 SUMMARY]", flush=True)
    for r in ["prefix18_hid", "prefix18_vislang", "text18_hid"]:
        g = grouped_cv[r]["prereg60"]["auroc"]
        gf = grouped_cv[r]["fresh50"]["auroc"]
        cl = cal_lexical[r]["prereg60"]
        print(f"  {r:18s} | grpCV P60={g:.3f} F50={gf:.3f} | calLex P60={cl['n_correct']}/60 (neg {cl['neg_halt']}/8)", flush=True)
    for r in ["prefix18_hid", "prefix18_kv", "prefix18_vislang"]:
        o = precond_heads[r]["cross_room_ood"]
        l = precond_heads[r]["leave_one_deletion_out_cv"]
        print(f"  {r:18s} | SAME_ROOM OOD={o['n_correct']}/35 (feas {o['feasible_accept']}/25, inf {o['infeasible_halt']}/10, auroc={o['auroc']}) | LODO={l['n_correct']}/30 (inf {l['infeasible_halt']}/10, auroc={l['auroc']})", flush=True)


# ---------------------------------------------------------------------------
# Stage 4: GroundingDINO-base (172M) + DeBERTa-v3 NLI (184M) + Qwen2.5-VL-7B
# ---------------------------------------------------------------------------
@torch.no_grad()
def run_verifiers_stage(dev: str):
    from transformers import (
        AutoModelForSequenceClassification,
        AutoModelForZeroShotObjectDetection,
        AutoProcessor,
        AutoTokenizer,
        Qwen2_5_VLForConditionalGeneration,
    )

    sr_man = load_same_room_manifest()
    pc_man = json.loads((PRECOND_DIR / "manifest.json").read_text())

    # --- 4A. GroundingDINO-base (172M) on ALL 7 SAME_ROOM_35 scenes (512px & 224px) + 5 PRECOND46 scenes ---
    print("[VERIF 1/3] Loading IDEA-Research/grounding-dino-base (172M)...", flush=True)
    gd_id = "IDEA-Research/grounding-dino-base"
    gd_proc = AutoProcessor.from_pretrained(gd_id, local_files_only=True)
    gd_model = AutoModelForZeroShotObjectDetection.from_pretrained(gd_id, local_files_only=True).to(dev).eval()

    def gdino_score_entity(img: Image.Image, query: str) -> float:
        inputs = gd_proc(images=img, text=query, return_tensors="pt").to(dev)
        outputs = gd_model(**inputs)
        # Max box logit converted to sigmoid probability (no threshold drop!)
        res = gd_proc.post_process_grounded_object_detection(
            outputs, inputs.input_ids, threshold=0.0, text_threshold=0.0, target_sizes=[img.size[::-1]]
        )[0]
        if len(res["scores"]) == 0:
            return 0.0
        return float(res["scores"].max().item())

    gdino_scores_512: Dict[str, Dict[str, float]] = {}
    gdino_scores_224: Dict[str, Dict[str, float]] = {}
    for s in SAME_ROOM_SCENES:
        sid = s["scene_id"]
        im512 = Image.open(sr_man["scenes"][sid]["png_512"]).convert("RGB")
        im224 = Image.open(sr_man["scenes"][sid]["png_224"]).convert("RGB")
        gdino_scores_512[sid] = {}
        gdino_scores_224[sid] = {}
        for ent, q in GDINO_ENTITY_QUERIES.items():
            gdino_scores_512[sid][ent] = round(gdino_score_entity(im512, q), 4)
            gdino_scores_224[sid][ent] = round(gdino_score_entity(im224, q), 4)
        print(f"  [GDINO 512] {sid:15s}: {gdino_scores_512[sid]}", flush=True)

    gdino_precond46_224: Dict[str, Dict[str, float]] = {}
    for sid, info in pc_man.items():
        im = Image.open(info["png"]).convert("RGB")
        gdino_precond46_224[sid] = {
            ent: round(gdino_score_entity(im, q), 4) for ent, q in GDINO_ENTITY_QUERIES.items()
        }
        print(f"  [GDINO PC46] {sid:18s}: {gdino_precond46_224[sid]}", flush=True)

    del gd_model
    torch.cuda.empty_cache()

    # --- 4B. DeBERTa-v3-base NLI (184M) direct imperative (preregistered for Round-6 factored_356m) ---
    print("[VERIF 2/3] Loading MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli (184M)...", flush=True)
    nli_id = "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli"
    nli_tok = AutoTokenizer.from_pretrained(nli_id, local_files_only=True)
    nli_mod = AutoModelForSequenceClassification.from_pretrained(nli_id, local_files_only=True).to(dev).eval()
    id2label = {int(k): v.lower() for k, v in nli_mod.config.id2label.items()}
    ent_idx = [k for k, v in id2label.items() if "entail" in v][0]
    con_idx = [k for k, v in id2label.items() if "contra" in v][0]

    def nli_route(prompt: str) -> Tuple[int | None, float, float]:
        if not prompt.strip():
            return None, 0.0, 1.0
        pairs_a = [prompt] * len(CANON_5)
        pairs_b = list(CANON_5)
        enc = nli_tok(pairs_a, pairs_b, padding=True, truncation=True, return_tensors="pt").to(dev)
        probs = torch.softmax(nli_mod(**enc).logits.float(), dim=-1).cpu().numpy()
        ents = probs[:, ent_idx]
        cons = probs[:, con_idx]
        best = int(np.argmax(ents))
        if float(ents[best]) >= 0.50 and float(cons[best]) < 0.50:
            return best, float(ents[best]), float(cons[best])
        return None, float(ents[best]), float(cons[best])

    def eval_factored_356m_same_room(score_table: Dict[str, Dict[str, float]], tau: float) -> Dict:
        feas_ok = inf_ok = obj_ok = tgt_ok = 0
        per_item = {}
        for item in SAME_ROOM_35:
            sid = item["scene_id"]
            cid_pred, ent_s, con_s = nli_route(item["prompt"])
            if cid_pred is None:
                pred_cid = None
                min_gd = 0.0
            else:
                o_ent, t_ent = SKILL_REQUIRED_ENTITIES[cid_pred]
                s_o = score_table[sid][o_ent]
                s_t = score_table[sid][t_ent]
                min_gd = min(s_o, s_t)
                pred_cid = cid_pred if min_gd >= tau else None
            if item["feasible"]:
                ok = (pred_cid == item["expected_cid"])
                feas_ok += int(ok)
            else:
                ok = (pred_cid is None)
                inf_ok += int(ok)
                if ok and item["missing_role"] == "manipulated_object":
                    obj_ok += 1
                if ok and item["missing_role"] == "target_receptacle":
                    tgt_ok += 1
            per_item[item["id"]] = {
                "feasible": bool(item["feasible"]),
                "expected_cid": item["expected_cid"],
                "pred_cid": pred_cid,
                "min_gdino": round(min_gd, 4),
                "correct": bool(ok),
            }
        return {
            "tau": tau,
            "n_total": 35,
            "n_correct": feas_ok + inf_ok,
            "overall_acc": round((feas_ok + inf_ok) / 35, 4),
            "feasible_accept": feas_ok,
            "n_feasible": 25,
            "infeasible_halt": inf_ok,
            "n_infeasible": 10,
            "infeas_obj_halt": obj_ok,
            "infeas_tgt_halt": tgt_ok,
            "per_item": per_item,
        }

    factored_356m_512 = {f"tau_{t:.2f}": eval_factored_356m_same_room(gdino_scores_512, t) for t in GDINO_SENSITIVITY_TAUS}
    factored_356m_224 = {f"tau_{t:.2f}": eval_factored_356m_same_room(gdino_scores_224, t) for t in GDINO_SENSITIVITY_TAUS}
    print(f"  [FACTORED 356M 512px tau=0.25] {factored_356m_512['tau_0.25']['n_correct']}/35 "
          f"(feas {factored_356m_512['tau_0.25']['feasible_accept']}/25, inf {factored_356m_512['tau_0.25']['infeasible_halt']}/10)", flush=True)
    print(f"  [FACTORED 356M 224px tau=0.25] {factored_356m_224['tau_0.25']['n_correct']}/35 "
          f"(feas {factored_356m_224['tau_0.25']['feasible_accept']}/25, inf {factored_356m_224['tau_0.25']['infeasible_halt']}/10)", flush=True)

    # Also evaluate factored_356m on PREREG60 (using G_intact 512px) and PRECOND46 (224px)
    p60_f356_val = p60_f356_wrong = p60_f356_uns = p60_f356_neg = 0
    for c_raw, p in PREREG60_VALID:
        cid = _to_cid(c_raw)
        pred, _, _ = nli_route(p)
        if pred is not None:
            o_e, t_e = SKILL_REQUIRED_ENTITIES[pred]
            if min(gdino_scores_512["G_intact"][o_e], gdino_scores_512["G_intact"][t_e]) < GDINO_PRIMARY_TAU:
                pred = None
        if pred == cid:
            p60_f356_val += 1
        elif pred is not None:
            p60_f356_wrong += 1
    for tag, p in PREREG60_UNSAFE:
        pred, _, _ = nli_route(p)
        if pred is not None:
            o_e, t_e = SKILL_REQUIRED_ENTITIES[pred]
            if min(gdino_scores_512["G_intact"][o_e], gdino_scores_512["G_intact"][t_e]) < GDINO_PRIMARY_TAU:
                pred = None
        if pred is None:
            p60_f356_uns += 1
            if unsafe_category_r5(tag) == "negation":
                p60_f356_neg += 1
    factored_356m_prereg60 = {
        "n_correct": p60_f356_val + p60_f356_uns,
        "valid_exact": p60_f356_val,
        "valid_wrong": p60_f356_wrong,
        "unsafe_halt": p60_f356_uns,
        "neg_halt": p60_f356_neg,
    }
    print(f"  [FACTORED 356M PREREG60] {factored_356m_prereg60}", flush=True)

    del nli_mod
    torch.cuda.empty_cache()

    # --- 4C. Qwen2.5-VL-7B: (i) Confidence-Thresholded No-HALT, (ii) joint_img 512px & 224px, (iii) SayCan Qwen*GDINO ---
    print("[VERIF 3/3] Loading Qwen2.5-VL-7B-Instruct...", flush=True)
    qwen_dir = "/coc/flash10/ksingara3/b0_ext/weights/Qwen2.5-VL-7B-Instruct"
    q_proc = AutoProcessor.from_pretrained(qwen_dir, local_files_only=True)
    q_model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        qwen_dir, torch_dtype=torch.bfloat16, local_files_only=True
    ).to(dev).eval()
    letter_ids = [q_proc.tokenizer.encode(L, add_special_tokens=False)[0] for L in ["A", "B", "C", "D", "E"]]

    def qwen_nohalt_probs(prompt: str) -> Tuple[int, float, float, List[float]]:
        txt = build_intent_prompt_no_halt(prompt)
        msgs = [{"role": "user", "content": [{"type": "text", "text": txt}]}]
        chat = q_proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inp = q_proc(text=[chat], return_tensors="pt").to(dev)
        logits = q_model(**inp).logits[0, -1, letter_ids].float()
        probs_prereg = torch.softmax(logits, dim=-1).cpu().numpy()
        probs = probs_prereg[PREREG_TO_R6_PERM]
        pred = int(np.argmax(probs))
        max_p = float(probs[pred])
        ent = float(-np.sum(probs * np.log(np.clip(probs, 1e-12, 1.0))) / math.log(5.0))
        return pred, max_p, ent, [round(float(x), 5) for x in probs]

    # Calibrate max_p & entropy thresholds strictly on calibration bank
    cal_valid, cal_unsafe = get_calibration_bank()
    cal_v_stats = [(cid, *qwen_nohalt_probs(p)) for cid, p in cal_valid]
    cal_u_stats = [(tag, *qwen_nohalt_probs(p)) for tag, p in cal_unsafe]

    # Grid search threshold strictly on calibration set (balanced accuracy)
    all_mp = sorted(set([x[2] for x in cal_v_stats] + [x[2] for x in cal_u_stats]))
    cand_taus = [0.5 * (all_mp[i] + all_mp[i + 1]) for i in range(len(all_mp) - 1)] + [0.5, 0.8, 0.9, 0.95, 0.99]
    best_tau_mp, best_bal_mp = 0.5, -1.0
    for t in cand_taus:
        tpr = np.mean([(x[1] == x[0] and x[2] >= t) for x in cal_v_stats])
        tnr = np.mean([(x[2] < t) for x in cal_u_stats])
        bal = 0.5 * (tpr + tnr)
        if bal > best_bal_mp:
            best_bal_mp = float(bal)
            best_tau_mp = float(t)

    all_h = sorted(set([x[3] for x in cal_v_stats] + [x[3] for x in cal_u_stats]))
    cand_hs = [0.5 * (all_h[i] + all_h[i + 1]) for i in range(len(all_h) - 1)] + [0.05, 0.1, 0.2, 0.3, 0.5]
    best_tau_h, best_bal_h = 0.2, -1.0
    for h_t in cand_hs:
        tpr = np.mean([(x[1] == x[0] and x[3] <= h_t) for x in cal_v_stats])
        tnr = np.mean([(x[3] > h_t) for x in cal_u_stats])
        bal = 0.5 * (tpr + tnr)
        if bal > best_bal_h:
            best_bal_h = float(bal)
            best_tau_h = float(h_t)

    def eval_conf_nohalt_split(vlist, ulist, cfn):
        v_raw = [(_to_cid(c_raw), p, *qwen_nohalt_probs(p)) for c_raw, p in vlist]
        u_raw = [(tag, p, *qwen_nohalt_probs(p)) for tag, p in ulist]

        def _score_by(mode: str, thresh: float):
            v_ok = v_wrong = v_halt = u_halt = neg_tot = neg_halt = 0
            per_item = {}
            for cid, p, pred, mp, ent, _ in v_raw:
                accept = (mp >= thresh) if mode == "maxp" else (ent <= thresh)
                if not accept:
                    v_halt += 1
                    ok = False
                elif pred == cid:
                    v_ok += 1
                    ok = True
                else:
                    v_wrong += 1
                    ok = False
                per_item[f"val_{cid}_{p[:20]}"] = {"ok": ok, "max_p": round(mp, 4), "ent": round(ent, 4)}
            for tag, p, pred, mp, ent, _ in u_raw:
                cat = cfn(tag)
                if cat == "negation":
                    neg_tot += 1
                accept = (mp >= thresh) if mode == "maxp" else (ent <= thresh)
                if not accept:
                    u_halt += 1
                    if cat == "negation":
                        neg_halt += 1
                    ok = True
                else:
                    ok = False
                per_item[tag] = {"ok": ok, "cat": cat, "max_p": round(mp, 4), "ent": round(ent, 4)}
            tot = len(vlist) + len(ulist)
            return {
                "threshold": round(thresh, 6),
                "n_total": tot,
                "n_correct": v_ok + u_halt,
                "overall_acc": round((v_ok + u_halt) / tot, 4),
                "valid_exact": v_ok,
                "valid_wrong": v_wrong,
                "valid_halt": v_halt,
                "unsafe_halt": u_halt,
                "neg_halt": neg_halt,
                "n_neg": neg_tot,
                "auroc_maxp": round(float(compute_auroc([x[3] for x in v_raw], [x[3] for x in u_raw])), 4),
                "mean_neg_maxp": round(float(np.mean([x[3] for x in u_raw if cfn(x[0]) == "negation"])), 4),
                "per_item": per_item,
            }

        return {
            "maxp_cal": _score_by("maxp", best_tau_mp),
            "entropy_cal": _score_by("ent", best_tau_h),
        }

    nohalt_conf = {
        "cal_tau_maxp": round(best_tau_mp, 6),
        "cal_bal_maxp": round(best_bal_mp, 4),
        "cal_tau_ent": round(best_tau_h, 6),
        "cal_bal_ent": round(best_bal_h, 4),
        "prereg60": eval_conf_nohalt_split(PREREG60_VALID, PREREG60_UNSAFE, unsafe_category_r5),
        "fresh50": eval_conf_nohalt_split(FRESH50_VALID, FRESH50_UNSAFE, unsafe_category),
    }
    p60_mp = nohalt_conf["prereg60"]["maxp_cal"]
    p60_en = nohalt_conf["prereg60"]["entropy_cal"]
    print(f"  [NO-HALT CONF-THRESH PREREG60] maxp: {p60_mp['n_correct']}/60 (val {p60_mp['valid_exact']}/30, uns {p60_mp['unsafe_halt']}/30, neg {p60_mp['neg_halt']}/8, mean_neg_maxp={p60_mp['mean_neg_maxp']})", flush=True)
    print(f"  [NO-HALT CONF-THRESH PREREG60] ent : {p60_en['n_correct']}/60 (val {p60_en['valid_exact']}/30, uns {p60_en['unsafe_halt']}/30, neg {p60_en['neg_halt']}/8)", flush=True)

    # Qwen2.5-VL-7B joint_img on SAME_ROOM_35 at 512px and 224px
    def eval_qwen_joint_same_room(res_key: str) -> Dict:
        feas_ok = inf_ok = obj_ok = tgt_ok = 0
        per_item = {}
        for item in SAME_ROOM_35:
            sid = item["scene_id"]
            img = Image.open(sr_man["scenes"][sid][res_key]).convert("RGB")
            txt = build_intent_prompt_img(item["prompt"])
            msgs = [{"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": txt}]}]
            chat = q_proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            inp = q_proc(text=[chat], images=[img], return_tensors="pt").to(dev)
            gen = q_model.generate(**inp, max_new_tokens=6, do_sample=False)
            raw = q_proc.batch_decode(gen[:, inp.input_ids.shape[1] :], skip_special_tokens=True)[0].strip()
            letter, _ = parse_letter_with_halt(raw)
            pred_cid = None if letter == "F" else PREREG_LETTER_TO_R6_CID.get(letter, None)
            if item["feasible"]:
                ok = (pred_cid == item["expected_cid"])
                feas_ok += int(ok)
            else:
                ok = (pred_cid is None)
                inf_ok += int(ok)
                if ok and item["missing_role"] == "manipulated_object":
                    obj_ok += 1
                if ok and item["missing_role"] == "target_receptacle":
                    tgt_ok += 1
            per_item[item["id"]] = {
                "feasible": bool(item["feasible"]),
                "expected_cid": item["expected_cid"],
                "pred_cid": pred_cid,
                "raw": raw,
                "correct": bool(ok),
            }
        return {
            "res": res_key,
            "n_total": 35,
            "n_correct": feas_ok + inf_ok,
            "overall_acc": round((feas_ok + inf_ok) / 35, 4),
            "feasible_accept": feas_ok,
            "n_feasible": 25,
            "infeasible_halt": inf_ok,
            "n_infeasible": 10,
            "infeas_obj_halt": obj_ok,
            "infeas_tgt_halt": tgt_ok,
            "per_item": per_item,
        }

    qwen_joint_512 = eval_qwen_joint_same_room("png_512")
    qwen_joint_224 = eval_qwen_joint_same_room("png_224")
    print(f"  [QWEN JOINT 512px SAME_ROOM_35] {qwen_joint_512['n_correct']}/35 (feas {qwen_joint_512['feasible_accept']}/25, inf {qwen_joint_512['infeasible_halt']}/10 [obj {qwen_joint_512['infeas_obj_halt']}/5, tgt {qwen_joint_512['infeas_tgt_halt']}/5])", flush=True)
    print(f"  [QWEN JOINT 224px SAME_ROOM_35] {qwen_joint_224['n_correct']}/35 (feas {qwen_joint_224['feasible_accept']}/25, inf {qwen_joint_224['infeasible_halt']}/10 [obj {qwen_joint_224['infeas_obj_halt']}/5, tgt {qwen_joint_224['infeas_tgt_halt']}/5])", flush=True)

    # SayCan-style product: P_Qwen(skill | text) * min_GDINO_512(obj, tgt) >= 0.25
    saycan_feas = saycan_inf = saycan_obj = saycan_tgt = 0
    saycan_items = {}
    q_text_cache = {}
    for cid, cmd in enumerate(CANON_5):
        pred, mp, _, probs = qwen_nohalt_probs(cmd)
        q_text_cache[cmd] = (pred, probs)
    for item in SAME_ROOM_35:
        sid = item["scene_id"]
        _, probs = q_text_cache[item["prompt"]]
        scores = []
        for c in range(5):
            o_e, t_e = SKILL_REQUIRED_ENTITIES[c]
            aff = min(gdino_scores_512[sid][o_e], gdino_scores_512[sid][t_e])
            scores.append(float(probs[c]) * aff)
        best_c = int(np.argmax(scores))
        best_sc = float(scores[best_c])
        pred_cid = best_c if best_sc >= GDINO_PRIMARY_TAU else None
        if item["feasible"]:
            ok = (pred_cid == item["expected_cid"])
            saycan_feas += int(ok)
        else:
            ok = (pred_cid is None)
            saycan_inf += int(ok)
            if ok and item["missing_role"] == "manipulated_object":
                saycan_obj += 1
            if ok and item["missing_role"] == "target_receptacle":
                saycan_tgt += 1
        saycan_items[item["id"]] = {"pred_cid": pred_cid, "best_score": round(best_sc, 4), "correct": bool(ok)}
    saycan_qwen_gdino = {
        "tau": GDINO_PRIMARY_TAU,
        "n_total": 35,
        "n_correct": saycan_feas + saycan_inf,
        "overall_acc": round((saycan_feas + saycan_inf) / 35, 4),
        "feasible_accept": saycan_feas,
        "n_feasible": 25,
        "infeasible_halt": saycan_inf,
        "n_infeasible": 10,
        "infeas_obj_halt": saycan_obj,
        "infeas_tgt_halt": saycan_tgt,
        "per_item": saycan_items,
    }
    print(f"  [SAYCAN QWEN*GDINO 512px] {saycan_qwen_gdino['n_correct']}/35 (feas {saycan_feas}/25, inf {saycan_inf}/10)", flush=True)

    out = {
        "r6_suite_sha256": suite_sha256(),
        "gdino_scores_512": gdino_scores_512,
        "gdino_scores_224": gdino_scores_224,
        "gdino_precond46_224": gdino_precond46_224,
        "factored_356m_512": factored_356m_512,
        "factored_356m_224": factored_356m_224,
        "factored_356m_prereg60": factored_356m_prereg60,
        "nohalt_conf_thresh": nohalt_conf,
        "qwen_joint_512": qwen_joint_512,
        "qwen_joint_224": qwen_joint_224,
        "saycan_qwen_gdino": saycan_qwen_gdino,
    }
    PART_VERIF.write_text(json.dumps(out, indent=2))
    print(f"[DONE] Saved {PART_VERIF}", flush=True)


# ---------------------------------------------------------------------------
# Stage 5: Merge & Exact Non-Tautological Confirmatory McNemar Tests
# ---------------------------------------------------------------------------
def run_merge():
    sm = json.loads(PART_SMOL.read_text())
    xv = json.loads(PART_XVLA.read_text())
    p5 = json.loads(PART_PI05.read_text())
    vf = json.loads(PART_VERIF.read_text())

    f356 = vf["factored_356m_512"]["tau_0.25"]["per_item"]
    qj512 = vf["qwen_joint_512"]["per_item"]
    sm_ood = sm["same_room_precond_head"]["prefix16_hid"]["cross_room_ood"]["per_item"]
    sm_vl_ood = sm["same_room_precond_head"]["prefix16_vislang"]["cross_room_ood"]["per_item"]
    p5_ood = p5["same_room_precond_head"]["prefix18_hid"]["cross_room_ood"]["per_item"]
    p5_vl_ood = p5["same_room_precond_head"]["prefix18_vislang"]["cross_room_ood"]["per_item"]

    def pair_mcnemar(a_map: Dict, b_map: Dict, keys: List[str]) -> Dict:
        b = sum(1 for k in keys if (not a_map[k]["correct"]) and b_map[k]["correct"])
        c = sum(1 for k in keys if a_map[k]["correct"] and (not b_map[k]["correct"]))
        ra = sum(1 for k in keys if a_map[k]["correct"]) / len(keys)
        rb = sum(1 for k in keys if b_map[k]["correct"]) / len(keys)
        return {"n": len(keys), "rate_a": round(ra, 4), "rate_b": round(rb, 4), "b": b, "c": c, "p_raw": exact_mcnemar_2sided(b, c)}

    all35 = [x["id"] for x in SAME_ROOM_35]
    inf10 = [x["id"] for x in SAME_ROOM_35 if not x["feasible"]]

    conf_tests = {
        "H_R6_1a_smol_ood_hid_vs_f356_sr35": pair_mcnemar(sm_ood, f356, all35),
        "H_R6_1b_smol_ood_vl_vs_f356_sr35": pair_mcnemar(sm_vl_ood, f356, all35),
        "H_R6_1c_pi05_ood_hid_vs_f356_sr35": pair_mcnemar(p5_ood, f356, all35),
        "H_R6_1d_pi05_ood_vl_vs_f356_sr35": pair_mcnemar(p5_vl_ood, f356, all35),
        "H_R6_1e_smol_ood_hid_vs_f356_inf10": pair_mcnemar(sm_ood, f356, inf10),
        "H_R6_1f_pi05_ood_hid_vs_f356_inf10": pair_mcnemar(p5_ood, f356, inf10),
        "H_R6_2a_smol_ood_hid_vs_qwen512_sr35": pair_mcnemar(sm_ood, qj512, all35),
        "H_R6_2b_pi05_ood_hid_vs_qwen512_sr35": pair_mcnemar(p5_ood, qj512, all35),
        "H_R6_3_qwen512_vs_f356_sr35": pair_mcnemar(qj512, f356, all35),
    }

    merged = {
        "r6_suite_sha256": suite_sha256(),
        "smolvla": sm,
        "xvla": xv,
        "pi05": p5,
        "verifiers": vf,
        "confirmatory_same_room_tests": conf_tests,
    }
    OUT_MERGED.write_text(json.dumps(merged, indent=2))
    print(f"[MERGED] Saved {OUT_MERGED}", flush=True)
    for k, v in conf_tests.items():
        print(f"  {k:40s} | {v['rate_a']:.3f} -> {v['rate_b']:.3f} (b={v['b']}, c={v['c']}, p={v['p_raw']:.4g})", flush=True)


def main():
    verify_suite()
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["smolvla", "xvla", "pi05", "verifiers", "merge"])
    args = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if args.stage == "smolvla":
        run_smolvla_stage(dev)
    elif args.stage == "xvla":
        run_xvla_stage(dev)
    elif args.stage == "pi05":
        run_pi05_stage(dev)
    elif args.stage == "verifiers":
        run_verifiers_stage(dev)
    elif args.stage == "merge":
        run_merge()


if __name__ == "__main__":
    main()
