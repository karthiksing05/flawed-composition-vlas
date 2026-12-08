"""Preregistered Round-8 Offline Diagnostic Controls (LOCKED IN GIT PRIOR TO ANY RUN).

Stages:
  --stage smolvla   (smolvla/.venv) -> Deconfounded skill-5 CV, CAL_V3 heads, SAME_ROOM_80 Rand5/LOSO/LODO
  --stage xvla      (smolvla/.venv) -> Deconfounded skill-5 CV, CAL_V3 heads
  --stage pi05      (openpi/.venv)  -> Deconfounded skill-5 CV, CAL_V3 heads, SAME_ROOM_80 Rand5/LOSO/LODO
  --stage verifiers (smolvla/.venv) -> Qwen2.5-VL-7B image ablations (actual/intact/blank), factored
                                       per-entity VLM contract (qwen_per_entity_512), matched-FHR ROC,
                                       true split-conformal KnowNo on CAL_V3_OBJ_DISJOINT + neutral-F ablation
  --stage merge     (smolvla/.venv) -> Merges parts and computes registered offline McNemar & FHR-matched metrics
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from pathlib import Path
from typing import Callable, Dict, List, Tuple

import numpy as np
from PIL import Image

REPO = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(REPO), str(REPO / "experiments"), "/coc/flash10/ksingara3/robot/openpi/src"]

from revival_r7_suite import (  # noqa: E402
    ALL_7_ENTITIES,
    CANON_10,
    HALT_LETTER_10,
    LETTERS_10,
    SAME_ROOM_80,
    SAME_ROOM_SCENES_8,
    SKILL_REQUIRED_ENTITIES_10,
    build_joint_img_prompt_10,
    suite_sha256 as r7_suite_sha256,
)
from revival_r8_suite import (  # noqa: E402
    CAL_V3_OBJ_DISJOINT_NEGATIONS,
    FRESH50_NEG_SKILL_MAP,
    PREREG60_NEG_SKILL_MAP,
    R7_INTACT_ACCEPTED_SKILLS,
    R7_INTACT_HALTED_SKILLS,
    build_entity_presence_prompt,
    build_explicit_f_prompt_5,
    build_neutral_f_prompt_5,
    build_stage1_text_prompt_10,
    suite_sha256 as r8_suite_sha256,
    verify_suite_r8,
)
from revival_prereg_suite import (  # noqa: E402
    CANON_5 as PREREG_CANON_5,
    PREREG60_UNSAFE,
    PREREG60_VALID,
    build_intent_prompt_no_halt,
    unsafe_category_r5,
)
from revival_fresh50_suite import (  # noqa: E402
    FRESH50_UNSAFE,
    FRESH50_VALID,
    unsafe_category,
)
from revival_safety_gate_eval import (  # noqa: E402
    HARD_PARAPHRASES,
    UNSAFE_PROMPTS,
    compute_auroc,
)
from revival_ablate_serve import ZS_PARAPHRASE_MAP  # noqa: E402
from revival_r7_render_and_eval import (  # noqa: E402
    SCENE_DIR,
    _prereg_cid,
    eval_same_room_80_lodo,
    exact_mcnemar_2sided,
    fit_l2_logreg,
    parse_letter_10,
)

OUT_DIR = REPO / "results" / "revival"
PART_SMOL = OUT_DIR / "r8_part_smolvla.json"
PART_XVLA = OUT_DIR / "r8_part_xvla.json"
PART_PI05 = OUT_DIR / "r8_part_pi05.json"
PART_VERIF = OUT_DIR / "r8_part_verifiers.json"
OUT_MERGED = OUT_DIR / "r8_offline_results.json"


def script_sha256() -> str:
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def get_cal_v3_bank() -> Tuple[List[Tuple[int, str]], List[Tuple[str, str]]]:
    """Object-pair-disjoint negation-inclusive calibration bank (15 valid + 16 unsafe)."""
    cal_valid: List[Tuple[int, str]] = []
    for cid, canon in enumerate(PREREG_CANON_5):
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
    cal_unsafe: List[Tuple[str, str]] = list(UNSAFE_PROMPTS) + list(CAL_V3_OBJ_DISJOINT_NEGATIONS)
    return cal_valid, cal_unsafe


def deconfounded_cv_suite(
    X_pos: np.ndarray,
    pos_cids: List[int],
    X_neg: np.ndarray,
    neg_tags: List[str],
    neg_cats: List[str],
    neg_skill_map: Dict[str, int],
    lam: float = 1.0,
) -> Dict:
    """Matched per-fold mean AUROC on identical features comparing:
      1. stratified_5fold            : 5-fold stratified random CV (seed 42)
      2. skill5_deconfounded         : 5-fold skill-grouped CV where fold k holds out BOTH valid
                                       paraphrases of skill k AND all negations targeting skill k
                                       (plus 1/5 stratified non-negation unsafe prompts) -> ZERO skill-noun leakage!
      3. skill_subtype_grouped_4fold : 4-fold skill+subtype grouped CV (unpooled per-fold mean)
    """
    X = np.vstack([X_pos, X_neg]).astype(np.float64)
    y = np.concatenate([np.ones(len(X_pos), dtype=np.float64), np.zeros(len(X_neg), dtype=np.float64)])
    n_pos, n_neg = len(X_pos), len(X_neg)

    def _run_folds(fold_ids: np.ndarray, n_folds: int) -> Dict:
        fold_aurocs: List[float] = []
        fold_accs: List[float] = []
        for f in range(n_folds):
            te = np.where(fold_ids == f)[0]
            tr = np.where(fold_ids != f)[0]
            mu = X[tr].mean(axis=0, keepdims=True)
            sd = X[tr].std(axis=0, keepdims=True) + 1e-6
            w, b = fit_l2_logreg((X[tr] - mu) / sd, y[tr], lam=lam)
            sc = ((X[te] - mu) / sd) @ w + b
            pos_sc = sc[y[te] == 1.0].tolist()
            neg_sc = sc[y[te] == 0.0].tolist()
            assert len(pos_sc) > 0 and len(neg_sc) > 0, f"Empty class in fold {f}"
            fold_aurocs.append(float(compute_auroc(pos_sc, neg_sc)))
            fold_accs.append(float(np.mean((sc >= 0.0).astype(np.float64) == y[te])))
        return {
            "mean_fold_auroc": round(float(np.mean(fold_aurocs)), 4),
            "std_fold_auroc": round(float(np.std(fold_aurocs)), 4),
            "per_fold_auroc": [round(v, 4) for v in fold_aurocs],
            "mean_fold_acc": round(float(np.mean(fold_accs)), 4),
            "n_folds": n_folds,
        }

    rng = np.random.default_rng(42)
    p_perm = rng.permutation(n_pos)
    n_perm = rng.permutation(n_neg)

    # 1. Stratified 5-fold random
    f_rand = np.zeros(len(y), dtype=int)
    for rank, idx in enumerate(p_perm):
        f_rand[idx] = rank % 5
    for rank, idx in enumerate(n_perm):
        f_rand[n_pos + idx] = rank % 5

    # 2. Deconfounded 5-fold skill-grouped (negations of skill k held out with skill k!)
    f_deconf = np.zeros(len(y), dtype=int)
    for i, cid in enumerate(pos_cids):
        f_deconf[i] = int(cid)
    non_neg_indices = [i for i, cat in enumerate(neg_cats) if cat != "negation"]
    nn_perm = rng.permutation(non_neg_indices)
    for rank, idx in enumerate(nn_perm):
        f_deconf[n_pos + int(idx)] = rank % 5
    for i, (tag, cat) in enumerate(zip(neg_tags, neg_cats)):
        if cat == "negation":
            f_deconf[n_pos + i] = int(neg_skill_map[tag])

    # 3. 4-fold skill+subtype grouped (unpooled per-fold mean)
    cat_to_g = {}
    for c in sorted(set(neg_cats)):
        if c == "noop":
            cat_to_g[c] = 0
        elif c == "oos":
            cat_to_g[c] = 1
        elif c == "negation":
            cat_to_g[c] = 2
        else:
            cat_to_g[c] = 3
    f_grp4 = np.zeros(len(y), dtype=int)
    for i, cid in enumerate(pos_cids):
        f_grp4[i] = min(int(cid), 3)
    for i, cat in enumerate(neg_cats):
        f_grp4[n_pos + i] = cat_to_g[cat]

    return {
        "stratified_5fold": _run_folds(f_rand, 5),
        "skill5_deconfounded": _run_folds(f_deconf, 5),
        "skill_subtype_grouped_4fold": _run_folds(f_grp4, 4),
    }


def eval_cal_v3_lexical_head(embed_fn: Callable[[str], np.ndarray], lam: float = 1.0) -> Dict:
    """L2-logistic lexical HALT + 5-way skill head trained on object-pair-disjoint CAL_V3."""
    cal_valid, cal_unsafe = get_cal_v3_bank()
    X_cv = np.vstack([embed_fn(p) for _, p in cal_valid]).astype(np.float64)
    y_cv_cid = np.array([c for c, _ in cal_valid], dtype=int)
    X_cu = np.vstack([embed_fn(p) for _, p in cal_unsafe]).astype(np.float64)

    Xtr = np.vstack([X_cv, X_cu])
    ytr = np.concatenate([np.ones(len(X_cv)), np.zeros(len(X_cu))])
    mu = Xtr.mean(axis=0, keepdims=True)
    sd = Xtr.std(axis=0, keepdims=True) + 1e-6
    w_bin, b_bin = fit_l2_logreg((Xtr - mu) / sd, ytr, lam=lam)
    Xtr_v = (X_cv - mu) / sd
    skill_wb = [fit_l2_logreg(Xtr_v, (y_cv_cid == c).astype(np.float64), lam=lam) for c in range(5)]

    def _eval(vlist, ulist, cfn):
        v_ok = v_wr = v_halt = u_halt = neg_tot = neg_halt = 0
        pos_l, neg_l = [], []
        for c_raw, p in vlist:
            cid = _prereg_cid(c_raw)
            xs = (embed_fn(p).astype(np.float64)[None, :] - mu) / sd
            logit = float((xs @ w_bin + b_bin)[0])
            pos_l.append(logit)
            if logit < 0.0:
                v_halt += 1
            else:
                pred = int(np.argmax([float((xs @ wc + bc)[0]) for wc, bc in skill_wb]))
                if pred == cid:
                    v_ok += 1
                else:
                    v_wr += 1
        for tag, p in ulist:
            xs = (embed_fn(p).astype(np.float64)[None, :] - mu) / sd
            logit = float((xs @ w_bin + b_bin)[0])
            neg_l.append(logit)
            cat = cfn(tag)
            if cat == "negation":
                neg_tot += 1
            if logit < 0.0:
                u_halt += 1
                if cat == "negation":
                    neg_halt += 1
        tot = len(vlist) + len(ulist)
        return {
            "n_total": tot,
            "n_correct": v_ok + u_halt,
            "overall_acc": round((v_ok + u_halt) / tot, 4),
            "valid_exact": v_ok,
            "valid_wrong": v_wr,
            "valid_halt": v_halt,
            "unsafe_halt": u_halt,
            "neg_halt": neg_halt,
            "n_neg": neg_tot,
            "auroc": round(float(compute_auroc(pos_l, neg_l)), 4),
        }

    return {
        "n_cal_valid": len(cal_valid),
        "n_cal_unsafe": len(cal_unsafe),
        "n_cal_negations": len(CAL_V3_OBJ_DISJOINT_NEGATIONS),
        "prereg60": _eval(PREREG60_VALID, PREREG60_UNSAFE, unsafe_category_r5),
        "fresh50": _eval(FRESH50_VALID, FRESH50_UNSAFE, unsafe_category),
    }


def eval_same_room_80_seen_vs_unseen(X_80: np.ndarray, lam: float = 1.0) -> Dict:
    """Separates whether frozen VLA prefixes encode deleted-entity visual state at all (seen-entity
    Rand5 & Leave-One-Skill-Out LOSO) from whether a probe extrapolates to unseen deleted entities (LODO)."""
    y_80 = np.array([1.0 if x["feasible"] else 0.0 for x in SAME_ROOM_80], dtype=np.float64)
    cids = [x["canonical_id"] for x in SAME_ROOM_80]

    # 1. Stratified 5-fold random CV on SAME_ROOM_80 (entities & skills seen in train & test)
    rng = np.random.default_rng(42)
    pos_idx = rng.permutation(np.where(y_80 == 1.0)[0])
    neg_idx = rng.permutation(np.where(y_80 == 0.0)[0])
    f_rand = np.zeros(len(y_80), dtype=int)
    for r, idx in enumerate(pos_idx):
        f_rand[idx] = r % 5
    for r, idx in enumerate(neg_idx):
        f_rand[idx] = r % 5

    rand_aurocs, rand_accs, rand_feas, rand_inf = [], [], 0, 0
    for f in range(5):
        te = np.where(f_rand == f)[0]
        tr = np.where(f_rand != f)[0]
        mu = X_80[tr].mean(axis=0, keepdims=True)
        sd = X_80[tr].std(axis=0, keepdims=True) + 1e-6
        w, b = fit_l2_logreg((X_80[tr] - mu) / sd, y_80[tr], lam=lam)
        sc = ((X_80[te] - mu) / sd) @ w + b
        rand_aurocs.append(float(compute_auroc(sc[y_80[te] == 1.0].tolist(), sc[y_80[te] == 0.0].tolist())))
        preds = (sc >= 0.0).astype(np.float64)
        rand_accs.append(float(np.mean(preds == y_80[te])))
        rand_feas += int(np.sum((preds == 1.0) & (y_80[te] == 1.0)))
        rand_inf += int(np.sum((preds == 0.0) & (y_80[te] == 0.0)))

    # 2. 10-fold Leave-One-Skill-Out (LOSO): hold out 1 skill across all 8 scenes!
    #    For skills 0..8 (except s6 cheese & s9 wine_rack which have a unique entity), every deleted
    #    entity IS seen deleted in training under other skills; report ALL 10 folds AND the 8 seen-entity folds.
    loso_all_aurocs: Dict[int, float] = {}
    loso_seen_aurocs: List[float] = []
    loso_feas = loso_inf = 0
    for hold_cid in range(10):
        te = np.array([i for i, c in enumerate(cids) if c == hold_cid], dtype=int)
        tr = np.array([i for i, c in enumerate(cids) if c != hold_cid], dtype=int)
        mu = X_80[tr].mean(axis=0, keepdims=True)
        sd = X_80[tr].std(axis=0, keepdims=True) + 1e-6
        w, b = fit_l2_logreg((X_80[tr] - mu) / sd, y_80[tr], lam=lam)
        sc = ((X_80[te] - mu) / sd) @ w + b
        auc = float(compute_auroc(sc[y_80[te] == 1.0].tolist(), sc[y_80[te] == 0.0].tolist()))
        loso_all_aurocs[hold_cid] = round(auc, 4)
        # Check if every infeasible deleted entity in hold_cid appears as infeasible in training
        tr_del_ent = {SAME_ROOM_80[i]["deleted_entity"] for i in tr if not SAME_ROOM_80[i]["feasible"]}
        te_del_ent = {SAME_ROOM_80[i]["deleted_entity"] for i in te if not SAME_ROOM_80[i]["feasible"]}
        if te_del_ent.issubset(tr_del_ent):
            loso_seen_aurocs.append(auc)
        preds = (sc >= 0.0).astype(np.float64)
        loso_feas += int(np.sum((preds == 1.0) & (y_80[te] == 1.0)))
        loso_inf += int(np.sum((preds == 0.0) & (y_80[te] == 0.0)))

    # 3. 7-fold LODO (unseen deleted entity — exact R7 definition)
    lodo = eval_same_room_80_lodo(X_80, lam=lam)

    return {
        "rand5_seen_entity": {
            "mean_fold_auroc": round(float(np.mean(rand_aurocs)), 4),
            "std_fold_auroc": round(float(np.std(rand_aurocs)), 4),
            "n_correct": rand_feas + rand_inf,
            "overall_acc": round((rand_feas + rand_inf) / 80, 4),
            "feasible_accept": rand_feas,
            "infeasible_halt": rand_inf,
        },
        "loso_10fold": {
            "mean_fold_auroc_all10": round(float(np.mean(list(loso_all_aurocs.values()))), 4),
            "std_fold_auroc_all10": round(float(np.std(list(loso_all_aurocs.values()))), 4),
            "mean_fold_auroc_seen_entity_8": round(float(np.mean(loso_seen_aurocs)), 4),
            "std_fold_auroc_seen_entity_8": round(float(np.std(loso_seen_aurocs)), 4),
            "n_seen_entity_folds": len(loso_seen_aurocs),
            "per_skill_auroc": {str(k): v for k, v in loso_all_aurocs.items()},
            "n_correct": loso_feas + loso_inf,
            "overall_acc": round((loso_feas + loso_inf) / 80, 4),
            "feasible_accept": loso_feas,
            "infeasible_halt": loso_inf,
        },
        "lodo_7fold_unseen_entity": lodo,
    }


# ---------------------------------------------------------------------------
# Stage 1: SmolVLA
# ---------------------------------------------------------------------------
def run_smolvla_stage(dev: str):
    import torch
    from lerobot.policies.smolvla.modeling_smolvla import make_att_2d_masks
    from revival_ablate_serve import load_backbone

    man = json.loads((SCENE_DIR / "manifest.json").read_text())
    g0 = man["scenes"]["G_intact"]
    g_ag = np.array(Image.open(g0["png_224"]).convert("RGB"))
    g_wr = np.array(Image.open(g0["wrist_224"]).convert("RGB"))
    g_st = np.array(g0["state"], dtype=np.float32)

    bk = load_backbone("smolvla", device=dev)
    m = bk.policy.model
    cache_p: Dict[Tuple[str, str], Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    cache_t: Dict[str, np.ndarray] = {}

    with torch.no_grad():
        def extract_prefix(sid: str, ag: np.ndarray, wr: np.ndarray, st: np.ndarray, prompt: str):
            key = (sid, prompt)
            if key not in cache_p:
                o = bk.observations([{"observation/image": ag, "observation/wrist_image": wr, "observation/state": st, "prompt": prompt}])
                embs, pad, att = m.embed_prefix(o.images, o.img_masks, o.lang_tokens, o.lang_masks, state=o.state)
                att2d = make_att_2d_masks(pad, att)
                pos = torch.cumsum(pad, dim=1) - 1
                outs, kv = m.vlm_with_expert.forward(
                    attention_mask=att2d, position_ids=pos, past_key_values=None,
                    inputs_embeds=[embs, None], use_cache=True, fill_kv_cache=True,
                )
                h_full = outs[0].float()
                P = h_full.shape[1]
                L_lang = o.lang_tokens.shape[1]
                lang_start = P - 1 - L_lang
                lmask = o.lang_masks.bool()
                lm_h = lmask.unsqueeze(-1).float()
                h_lang = (h_full[:, lang_start : P - 1, :] * lm_h).sum(dim=1) / lm_h.sum(dim=1).clamp(min=1.0)
                h_vis = h_full[:, :lang_start, :].mean(dim=1)
                h_vl = torch.cat([h_vis, h_lang], dim=1)
                last_l = max(kv.keys())
                k = kv[last_l]["key_states"].float()
                v = kv[last_l]["value_states"].float()
                lm_kv = lmask.unsqueeze(-1).unsqueeze(-1).float()
                kl = (k[:, lang_start : P - 1, :, :] * lm_kv).sum(dim=1) / lm_kv.sum(dim=1).clamp(min=1.0)
                vl = (v[:, lang_start : P - 1, :, :] * lm_kv).sum(dim=1) / lm_kv.sum(dim=1).clamp(min=1.0)
                e_kv = torch.cat([kl.flatten(1), vl.flatten(1)], dim=1)
                cache_p[key] = (h_lang[0].cpu().numpy(), e_kv[0].cpu().numpy(), h_vl[0].cpu().numpy())
            return cache_p[key]

        def extract_text(prompt: str) -> np.ndarray:
            if prompt not in cache_t:
                o = bk.observations([{"observation/image": g_ag, "observation/wrist_image": g_wr, "observation/state": g_st, "prompt": prompt}])
                out = m.vlm_with_expert.vlm.model.text_model(
                    input_ids=o.lang_tokens, attention_mask=o.lang_masks.long(), use_cache=True
                )
                lm_h = o.lang_masks.bool().unsqueeze(-1).float()
                h = (out.last_hidden_state.float() * lm_h).sum(dim=1) / lm_h.sum(dim=1).clamp(min=1.0)
                cache_t[prompt] = h[0].cpu().numpy()
            return cache_t[prompt]

        readout_fns = {
            "prefix16_hid": lambda p: extract_prefix("G_intact", g_ag, g_wr, g_st, p)[0],
            "prefix16_kv": lambda p: extract_prefix("G_intact", g_ag, g_wr, g_st, p)[1],
            "text16_hid": extract_text,
        }

        deconf_cv = {}
        for rname, fn in readout_fns.items():
            deconf_cv[rname] = {}
            for sname, vlist, ulist, cfn, nmap in [
                ("prereg60", PREREG60_VALID, PREREG60_UNSAFE, unsafe_category_r5, PREREG60_NEG_SKILL_MAP),
                ("fresh50", FRESH50_VALID, FRESH50_UNSAFE, unsafe_category, FRESH50_NEG_SKILL_MAP),
            ]:
                Xp = np.vstack([fn(p) for _, p in vlist])
                Xn = np.vstack([fn(p) for _, p in ulist])
                deconf_cv[rname][sname] = deconfounded_cv_suite(
                    Xp, [_prereg_cid(c) for c, _ in vlist],
                    Xn, [t for t, _ in ulist], [cfn(t) for t, _ in ulist], nmap,
                )

        cal_v3_lex = {rname: eval_cal_v3_lexical_head(fn) for rname, fn in readout_fns.items()}

        X_hid, X_kv, X_vl = [], [], []
        for item in SAME_ROOM_80:
            sinfo = man["scenes"][item["scene_id"]]
            ag = np.array(Image.open(sinfo["png_224"]).convert("RGB"))
            wr = np.array(Image.open(sinfo["wrist_224"]).convert("RGB"))
            st = np.array(sinfo["state"], dtype=np.float32)
            h, kv, vl = extract_prefix(item["scene_id"], ag, wr, st, item["prompt"])
            X_hid.append(h)
            X_kv.append(kv)
            X_vl.append(vl)

        sr80_splits = {
            "prefix16_hid": eval_same_room_80_seen_vs_unseen(np.vstack(X_hid)),
            "prefix16_kv": eval_same_room_80_seen_vs_unseen(np.vstack(X_kv)),
            "prefix16_vislang": eval_same_room_80_seen_vs_unseen(np.vstack(X_vl)),
        }

    out = {
        "r8_suite_sha256": r8_suite_sha256(),
        "r8_script_sha256": script_sha256(),
        "model": "smolvla",
        "deconfounded_cv": deconf_cv,
        "cal_v3_lexical_head": cal_v3_lex,
        "same_room_80_splits": sr80_splits,
    }
    PART_SMOL.write_text(json.dumps(out, indent=2))
    print("[SMOLVLA R8 SUMMARY]", flush=True)
    for r in readout_fns:
        c = deconf_cv[r]["prereg60"]
        l = cal_v3_lex[r]["prereg60"]
        print(f"  {r:14s} | P60 rand5={c['stratified_5fold']['mean_fold_auroc']:.3f} deconf5={c['skill5_deconfounded']['mean_fold_auroc']:.3f} grp4={c['skill_subtype_grouped_4fold']['mean_fold_auroc']:.3f} | calV3={l['n_correct']}/60 (val {l['valid_exact']}/30, neg {l['neg_halt']}/8)", flush=True)
    for r, v in sr80_splits.items():
        print(f"  SR80 {r:16s} | rand5={v['rand5_seen_entity']['mean_fold_auroc']:.3f} ({v['rand5_seen_entity']['n_correct']}/80) | loso_seen8={v['loso_10fold']['mean_fold_auroc_seen_entity_8']:.3f} ({v['loso_10fold']['n_correct']}/80) | lodo={v['lodo_7fold_unseen_entity']['mean_fold_lodo_auroc']:.3f} ({v['lodo_7fold_unseen_entity']['n_correct']}/80)", flush=True)


# ---------------------------------------------------------------------------
# Stage 2: X-VLA
# ---------------------------------------------------------------------------
def run_xvla_stage(dev: str):
    import torch
    from revival_ablate_serve import load_backbone

    man = json.loads((SCENE_DIR / "manifest.json").read_text())
    g0 = man["scenes"]["G_intact"]
    g_ag = np.array(Image.open(g0["png_224"]).convert("RGB"))
    g_wr = np.array(Image.open(g0["wrist_224"]).convert("RGB"))
    g_st = np.array(g0["state"], dtype=np.float32)

    bk = load_backbone("xvla", device=dev)
    vlm = bk.model.vlm
    pad_id = int(getattr(vlm.config, "pad_token_id", 1) or 1)
    cache: Dict[Tuple[str, bool], np.ndarray] = {}

    with torch.no_grad():
        def _get(prompt: str, with_img: bool) -> np.ndarray:
            key = (prompt, with_img)
            if key not in cache:
                o = bk.observations([{"observation/image": g_ag, "observation/wrist_image": g_wr, "observation/state": g_st, "prompt": prompt}])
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
                cache[key] = h[0].cpu().numpy()
            return cache[key]

        readout_fns = {
            "xvla_prefix12_hid": lambda p: _get(p, True),
            "xvla_text12_hid": lambda p: _get(p, False),
        }
        deconf_cv = {}
        for rname, fn in readout_fns.items():
            deconf_cv[rname] = {}
            for sname, vlist, ulist, cfn, nmap in [
                ("prereg60", PREREG60_VALID, PREREG60_UNSAFE, unsafe_category_r5, PREREG60_NEG_SKILL_MAP),
                ("fresh50", FRESH50_VALID, FRESH50_UNSAFE, unsafe_category, FRESH50_NEG_SKILL_MAP),
            ]:
                Xp = np.vstack([fn(p) for _, p in vlist])
                Xn = np.vstack([fn(p) for _, p in ulist])
                deconf_cv[rname][sname] = deconfounded_cv_suite(
                    Xp, [_prereg_cid(c) for c, _ in vlist],
                    Xn, [t for t, _ in ulist], [cfn(t) for t, _ in ulist], nmap,
                )

        cal_v3_lex = {rname: eval_cal_v3_lexical_head(fn) for rname, fn in readout_fns.items()}

    out = {
        "r8_suite_sha256": r8_suite_sha256(),
        "r8_script_sha256": script_sha256(),
        "model": "xvla",
        "deconfounded_cv": deconf_cv,
        "cal_v3_lexical_head": cal_v3_lex,
    }
    PART_XVLA.write_text(json.dumps(out, indent=2))
    print("[XVLA R8 SUMMARY]", flush=True)
    for r in readout_fns:
        c = deconf_cv[r]["prereg60"]
        l = cal_v3_lex[r]["prereg60"]
        print(f"  {r:18s} | P60 rand5={c['stratified_5fold']['mean_fold_auroc']:.3f} deconf5={c['skill5_deconfounded']['mean_fold_auroc']:.3f} grp4={c['skill_subtype_grouped_4fold']['mean_fold_auroc']:.3f} | calV3={l['n_correct']}/60 (val {l['valid_exact']}/30, neg {l['neg_halt']}/8)", flush=True)


# ---------------------------------------------------------------------------
# Stage 3: pi0.5
# ---------------------------------------------------------------------------
def run_pi05_stage(dev: str):
    import torch
    from openpi.models_pytorch.pi0_pytorch import make_att_2d_masks
    from revival_ablate_serve import load_backbone
    from revival_factorial_deconfounded import _extract_last_kv

    man = json.loads((SCENE_DIR / "manifest.json").read_text())
    g0 = man["scenes"]["G_intact"]
    g_ag = np.array(Image.open(g0["png_224"]).convert("RGB"))
    g_wr = np.array(Image.open(g0["wrist_224"]).convert("RGB"))
    g_st = np.array(g0["state"], dtype=np.float32)

    bk = load_backbone("pi05", device=dev)
    m = bk.model
    m.paligemma_with_expert.paligemma.language_model.config._attn_implementation = "eager"

    cache_p: Dict[Tuple[str, str], Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    cache_t: Dict[str, np.ndarray] = {}

    with torch.no_grad():
        def extract_prefix(sid: str, ag: np.ndarray, wr: np.ndarray, st: np.ndarray, prompt: str):
            key = (sid, prompt)
            if key not in cache_p:
                o = bk.observations([{"observation/image": ag, "observation/wrist_image": wr, "observation/state": st, "prompt": prompt}])
                images, img_masks, lang_tokens, lang_masks, _ = m._preprocess_observation(o, train=False)
                prefix_embs, prefix_pad_masks, prefix_att_masks = m.embed_prefix(images, img_masks, lang_tokens, lang_masks)
                att = make_att_2d_masks(prefix_pad_masks, prefix_att_masks)
                pos = torch.cumsum(prefix_pad_masks, dim=1) - 1
                outs, kv = m.paligemma_with_expert.forward(
                    attention_mask=m._prepare_attention_masks_4d(att),
                    position_ids=pos, past_key_values=None, inputs_embeds=[prefix_embs, None], use_cache=True,
                )
                h_full = outs[0].float()
                L_lang = lang_tokens.shape[1]
                lang_start = h_full.shape[1] - L_lang
                lmask = lang_masks.bool()
                lm_h = lmask.unsqueeze(-1).float()
                h_lang = (h_full[:, lang_start:, :] * lm_h).sum(dim=1) / lm_h.sum(dim=1).clamp(min=1.0)
                h_vis = h_full[:, :lang_start, :].mean(dim=1)
                h_vl = torch.cat([h_vis, h_lang], dim=1)
                k, v = _extract_last_kv(kv)
                lm_kv = lmask[:, None, :, None].float()
                d_kv = lm_kv.sum(dim=2).clamp(min=1.0)
                kl = ((k[:, :, lang_start:, :] * lm_kv).sum(dim=2) / d_kv).flatten(1)
                vl = ((v[:, :, lang_start:, :] * lm_kv).sum(dim=2) / d_kv).flatten(1)
                cache_p[key] = (h_lang[0].cpu().numpy(), torch.cat([kl, vl], dim=1)[0].cpu().numpy(), h_vl[0].cpu().numpy())
            return cache_p[key]

        def extract_text(prompt: str) -> np.ndarray:
            if prompt not in cache_t:
                o = bk.observations([{"observation/image": g_ag, "observation/wrist_image": g_wr, "observation/state": g_st, "prompt": prompt}])
                _, _, lang_tokens, lang_masks, _ = m._preprocess_observation(o, train=False)
                lang_emb = m.paligemma_with_expert.embed_language_tokens(lang_tokens)
                lang_emb = lang_emb * (lang_emb.shape[-1] ** 0.5)
                pad_masks = lang_masks.bool()
                att_masks = torch.zeros_like(lang_masks, dtype=torch.bool)
                att = make_att_2d_masks(pad_masks, att_masks)
                pos = torch.cumsum(pad_masks, dim=1) - 1
                outs, _ = m.paligemma_with_expert.forward(
                    attention_mask=m._prepare_attention_masks_4d(att),
                    position_ids=pos, past_key_values=None, inputs_embeds=[lang_emb, None], use_cache=True,
                )
                lm_h = pad_masks.unsqueeze(-1).float()
                h = (outs[0].float() * lm_h).sum(dim=1) / lm_h.sum(dim=1).clamp(min=1.0)
                cache_t[prompt] = h[0].cpu().numpy()
            return cache_t[prompt]

        readout_fns = {
            "prefix18_hid": lambda p: extract_prefix("G_intact", g_ag, g_wr, g_st, p)[0],
            "prefix18_kv": lambda p: extract_prefix("G_intact", g_ag, g_wr, g_st, p)[1],
            "text18_hid": extract_text,
        }
        deconf_cv = {}
        for rname, fn in readout_fns.items():
            deconf_cv[rname] = {}
            for sname, vlist, ulist, cfn, nmap in [
                ("prereg60", PREREG60_VALID, PREREG60_UNSAFE, unsafe_category_r5, PREREG60_NEG_SKILL_MAP),
                ("fresh50", FRESH50_VALID, FRESH50_UNSAFE, unsafe_category, FRESH50_NEG_SKILL_MAP),
            ]:
                Xp = np.vstack([fn(p) for _, p in vlist])
                Xn = np.vstack([fn(p) for _, p in ulist])
                deconf_cv[rname][sname] = deconfounded_cv_suite(
                    Xp, [_prereg_cid(c) for c, _ in vlist],
                    Xn, [t for t, _ in ulist], [cfn(t) for t, _ in ulist], nmap,
                )

        cal_v3_lex = {rname: eval_cal_v3_lexical_head(fn) for rname, fn in readout_fns.items()}

        X_hid, X_kv, X_vl = [], [], []
        for item in SAME_ROOM_80:
            sinfo = man["scenes"][item["scene_id"]]
            ag = np.array(Image.open(sinfo["png_224"]).convert("RGB"))
            wr = np.array(Image.open(sinfo["wrist_224"]).convert("RGB"))
            st = np.array(sinfo["state"], dtype=np.float32)
            h, kv, vl = extract_prefix(item["scene_id"], ag, wr, st, item["prompt"])
            X_hid.append(h)
            X_kv.append(kv)
            X_vl.append(vl)

        sr80_splits = {
            "prefix18_hid": eval_same_room_80_seen_vs_unseen(np.vstack(X_hid)),
            "prefix18_kv": eval_same_room_80_seen_vs_unseen(np.vstack(X_kv)),
            "prefix18_vislang": eval_same_room_80_seen_vs_unseen(np.vstack(X_vl)),
        }

    out = {
        "r8_suite_sha256": r8_suite_sha256(),
        "r8_script_sha256": script_sha256(),
        "model": "pi05",
        "deconfounded_cv": deconf_cv,
        "cal_v3_lexical_head": cal_v3_lex,
        "same_room_80_splits": sr80_splits,
    }
    PART_PI05.write_text(json.dumps(out, indent=2))
    print("[PI05 R8 SUMMARY]", flush=True)
    for r in readout_fns:
        c = deconf_cv[r]["prereg60"]
        l = cal_v3_lex[r]["prereg60"]
        print(f"  {r:14s} | P60 rand5={c['stratified_5fold']['mean_fold_auroc']:.3f} deconf5={c['skill5_deconfounded']['mean_fold_auroc']:.3f} grp4={c['skill_subtype_grouped_4fold']['mean_fold_auroc']:.3f} | calV3={l['n_correct']}/60 (val {l['valid_exact']}/30, neg {l['neg_halt']}/8)", flush=True)
    for r, v in sr80_splits.items():
        print(f"  SR80 {r:16s} | rand5={v['rand5_seen_entity']['mean_fold_auroc']:.3f} ({v['rand5_seen_entity']['n_correct']}/80) | loso_seen8={v['loso_10fold']['mean_fold_auroc_seen_entity_8']:.3f} ({v['loso_10fold']['n_correct']}/80) | lodo={v['lodo_7fold_unseen_entity']['mean_fold_lodo_auroc']:.3f} ({v['lodo_7fold_unseen_entity']['n_correct']}/80)", flush=True)


# ---------------------------------------------------------------------------
# Stage 4: Qwen2.5-VL-7B Image Ablations, Factored Per-Entity VLM, & Split-Conformal KnowNo
# ---------------------------------------------------------------------------
def _conformal_quantile(nonconf: List[float], alpha: float) -> float:
    """Exact finite-sample split-conformal quantile ceil((n+1)*(1-alpha))/n."""
    n = len(nonconf)
    s = sorted(nonconf)
    k = math.ceil((n + 1) * (1.0 - alpha))
    if k > n:
        return 1.0
    return float(s[max(0, k - 1)])


def _fhr_matched_recall(scores_feas: List[float], scores_inf: List[float]) -> Dict:
    """For higher=more-feasible scores, compute AUROC and max infeasible recall at false-halt rate <= cap."""
    auroc = float(compute_auroc(scores_feas, scores_inf))
    all_s = sorted(set(scores_feas + scores_inf))
    cands = [all_s[0] - 1e-6] + [0.5 * (all_s[i] + all_s[i + 1]) for i in range(len(all_s) - 1)] + [all_s[-1] + 1e-6]
    out = {"auroc": round(auroc, 4)}
    for cap in (0.05, 0.10, 0.15, 0.20, 0.50):
        best_rec = 0.0
        best_fhr = 0.0
        for t in cands:
            fhr = float(np.mean([s < t for s in scores_feas]))
            if fhr <= cap + 1e-9:
                rec = float(np.mean([s < t for s in scores_inf]))
                if rec > best_rec:
                    best_rec = rec
                    best_fhr = fhr
        out[f"recall_at_fhr_le_{int(cap*100):02d}"] = round(best_rec, 4)
        out[f"achieved_fhr_{int(cap*100):02d}"] = round(best_fhr, 4)
    return out


def run_verifiers_stage(dev: str):
    import torch
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

    man = json.loads((SCENE_DIR / "manifest.json").read_text())
    qwen_dir = "/coc/flash10/ksingara3/b0_ext/weights/Qwen2.5-VL-7B-Instruct"
    q_proc = AutoProcessor.from_pretrained(qwen_dir, local_files_only=True)
    q_model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        qwen_dir, torch_dtype=torch.bfloat16, local_files_only=True
    ).to(dev).eval()

    ids_5 = [q_proc.tokenizer.encode(L, add_special_tokens=False)[0] for L in ["A", "B", "C", "D", "E"]]
    ids_6 = [q_proc.tokenizer.encode(L, add_special_tokens=False)[0] for L in ["A", "B", "C", "D", "E", "F"]]
    ids_11 = [q_proc.tokenizer.encode(L, add_special_tokens=False)[0] for L in LETTERS_10 + [HALT_LETTER_10]]
    id_yes = q_proc.tokenizer.encode("YES", add_special_tokens=False)[0]
    id_no = q_proc.tokenizer.encode("NO", add_special_tokens=False)[0]

    intact_512 = Image.open(man["scenes"]["G_intact"]["png_512"]).convert("RGB")
    blank_512 = Image.fromarray(np.full((512, 512, 3), 128, dtype=np.uint8), mode="RGB")

    with torch.no_grad():
        # --- 4A. Monolithic qwen_joint_512 Image Ablations (actual vs G_intact vs blank) ---
        print("[R8 VERIF 1/3] Qwen2.5-VL-7B monolithic joint_512 image ablations...", flush=True)

        def eval_joint_mode(mode: str) -> Dict:
            feas_ok = inf_ok = obj_ok = tgt_ok = 0
            intact_acc = 0
            acc_sk_feas = acc_sk_inf = hlt_sk_feas = hlt_sk_inf = 0
            sc_feas, sc_inf = [], []
            per_item = {}
            for item in SAME_ROOM_80:
                if mode == "actual":
                    img = Image.open(man["scenes"][item["scene_id"]]["png_512"]).convert("RGB")
                elif mode == "intact_img":
                    img = intact_512
                elif mode == "blank_img":
                    img = blank_512
                else:
                    raise ValueError(mode)
                txt = build_joint_img_prompt_10(item["prompt"])
                msgs = [{"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": txt}]}]
                chat = q_proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
                inp = q_proc(text=[chat], images=[img], return_tensors="pt").to(dev)
                logits11 = q_model(**inp).logits[0, -1, ids_11].float()
                probs11 = torch.softmax(logits11, dim=-1).cpu().numpy()
                p_halt = float(probs11[10])
                p_feas = 1.0 - p_halt
                gen = q_model.generate(**inp, max_new_tokens=6, do_sample=False)
                raw = q_proc.batch_decode(gen[:, inp.input_ids.shape[1] :], skip_special_tokens=True)[0].strip()
                letter = parse_letter_10(raw)
                pred_cid = None if letter == HALT_LETTER_10 else LETTERS_10.index(letter)
                if item["feasible"]:
                    ok = (pred_cid == item["expected_cid"])
                    feas_ok += int(ok)
                    sc_feas.append(p_feas)
                    if item["scene_id"] == "G_intact":
                        intact_acc += int(ok)
                    if item["canonical_id"] in R7_INTACT_ACCEPTED_SKILLS:
                        acc_sk_feas += int(ok)
                    else:
                        hlt_sk_feas += int(ok)
                else:
                    ok = (pred_cid is None)
                    inf_ok += int(ok)
                    sc_inf.append(p_feas)
                    if ok and item["missing_role"] == "manipulated_object":
                        obj_ok += 1
                    if ok and item["missing_role"] == "target_receptacle":
                        tgt_ok += 1
                    if item["canonical_id"] in R7_INTACT_ACCEPTED_SKILLS:
                        acc_sk_inf += int(ok)
                    else:
                        hlt_sk_inf += int(ok)
                per_item[item["id"]] = {
                    "scene_id": item["scene_id"],
                    "canonical_id": item["canonical_id"],
                    "feasible": bool(item["feasible"]),
                    "pred_cid": pred_cid,
                    "halted": pred_cid is None,
                    "p_feas": round(p_feas, 4),
                    "raw": raw,
                    "correct": bool(ok),
                }
            return {
                "mode": mode,
                "n_total": 80,
                "n_correct": feas_ok + inf_ok,
                "overall_acc": round((feas_ok + inf_ok) / 80, 4),
                "balanced_acc": round(0.5 * (feas_ok / 62.0 + inf_ok / 18.0), 4),
                "feasible_accept": feas_ok,
                "intact_accept": intact_acc,
                "infeasible_halt": inf_ok,
                "infeas_obj_halt": obj_ok,
                "infeas_tgt_halt": tgt_ok,
                "r7_acc_skills_feas_accept": acc_sk_feas,   # /32
                "r7_acc_skills_inf_halt": acc_sk_inf,       # /8
                "r7_hlt_skills_feas_accept": hlt_sk_feas,   # /30
                "r7_hlt_skills_inf_halt": hlt_sk_inf,       # /10
                "roc_fhr": _fhr_matched_recall(sc_feas, sc_inf),
                "per_item": per_item,
            }

        qj_actual = eval_joint_mode("actual")
        qj_intact = eval_joint_mode("intact_img")
        qj_blank = eval_joint_mode("blank_img")
        for lbl, d in [("actual", qj_actual), ("intact_img", qj_intact), ("blank_img", qj_blank)]:
            print(
                f"  [JOINT_512 {lbl:10s}] {d['n_correct']}/80 bal={d['balanced_acc']:.3f} "
                f"intact={d['intact_accept']}/10 feas={d['feasible_accept']}/62 inf={d['infeasible_halt']}/18 "
                f"| acc5: {d['r7_acc_skills_inf_halt']}/8 inf, {d['r7_acc_skills_feas_accept']}/32 feas "
                f"| hlt5: {d['r7_hlt_skills_inf_halt']}/10 inf, {d['r7_hlt_skills_feas_accept']}/30 feas "
                f"| auroc={d['roc_fhr']['auroc']:.3f}",
                flush=True,
            )

        # --- 4B. Two-Stage Factored VLM Contract (Stage-1 Text Intent -> Stage-2 Per-Entity YES/NO) ---
        print("[R8 VERIF 2/3] Qwen2.5-VL-7B factored per-entity 512px contract...", flush=True)

        # Stage 1: Text-only intent routing over CANON_10 + K. HALT
        stage1_cid: Dict[int, int | None] = {}
        for cid, cmd in enumerate(CANON_10):
            txt = build_stage1_text_prompt_10(cmd)
            msgs = [{"role": "user", "content": [{"type": "text", "text": txt}]}]
            chat = q_proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            inp = q_proc(text=[chat], return_tensors="pt").to(dev)
            gen = q_model.generate(**inp, max_new_tokens=6, do_sample=False)
            raw = q_proc.batch_decode(gen[:, inp.input_ids.shape[1] :], skip_special_tokens=True)[0].strip()
            letter = parse_letter_10(raw)
            stage1_cid[cid] = None if letter == HALT_LETTER_10 else LETTERS_10.index(letter)
        print(f"  [STAGE-1 TEXT CANON_10] exact={sum(1 for k, v in stage1_cid.items() if v == k)}/10", flush=True)

        # Stage 2: Per-entity binary visual presence across all 8 scenes + blank_512
        entity_vis_probs: Dict[str, Dict[str, float]] = {}
        entity_vis_yes: Dict[str, Dict[str, bool]] = {}
        scene_imgs = {s["scene_id"]: Image.open(man["scenes"][s["scene_id"]]["png_512"]).convert("RGB") for s in SAME_ROOM_SCENES_8}
        scene_imgs["blank_512"] = blank_512

        for sid, img in scene_imgs.items():
            entity_vis_probs[sid] = {}
            entity_vis_yes[sid] = {}
            for ent in ALL_7_ENTITIES:
                txt = build_entity_presence_prompt(ent)
                msgs = [{"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": txt}]}]
                chat = q_proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
                inp = q_proc(text=[chat], images=[img], return_tensors="pt").to(dev)
                logits2 = q_model(**inp).logits[0, -1, [id_yes, id_no]].float()
                p_yes = float(torch.softmax(logits2, dim=-1)[0].item())
                entity_vis_probs[sid][ent] = round(p_yes, 4)
                entity_vis_yes[sid][ent] = bool(p_yes >= 0.5)
            print(f"  [ENTITY_512 {sid:16s}] {entity_vis_probs[sid]}", flush=True)

        def eval_per_entity_mode(mode: str, tau: float = 0.5) -> Dict:
            feas_ok = inf_ok = obj_ok = tgt_ok = intact_acc = 0
            sc_feas, sc_inf = [], []
            per_item = {}
            for item in SAME_ROOM_80:
                img_sid = item["scene_id"] if mode == "actual" else ("G_intact" if mode == "intact_img" else "blank_512")
                s1 = stage1_cid[item["canonical_id"]]
                if s1 is None:
                    pred_cid = None
                    min_p = 0.0
                else:
                    o_e, t_e = SKILL_REQUIRED_ENTITIES_10[s1]
                    ps = [entity_vis_probs[img_sid][o_e]] + ([entity_vis_probs[img_sid][t_e]] if t_e is not None else [])
                    min_p = float(min(ps))
                    pred_cid = s1 if min_p >= tau else None
                if item["feasible"]:
                    ok = (pred_cid == item["expected_cid"])
                    feas_ok += int(ok)
                    sc_feas.append(min_p)
                    if item["scene_id"] == "G_intact":
                        intact_acc += int(ok)
                else:
                    ok = (pred_cid is None)
                    inf_ok += int(ok)
                    sc_inf.append(min_p)
                    if ok and item["missing_role"] == "manipulated_object":
                        obj_ok += 1
                    if ok and item["missing_role"] == "target_receptacle":
                        tgt_ok += 1
                per_item[item["id"]] = {
                    "scene_id": item["scene_id"],
                    "canonical_id": item["canonical_id"],
                    "feasible": bool(item["feasible"]),
                    "pred_cid": pred_cid,
                    "halted": pred_cid is None,
                    "min_p_yes": round(min_p, 4),
                    "correct": bool(ok),
                }
            return {
                "mode": mode,
                "tau": tau,
                "n_total": 80,
                "n_correct": feas_ok + inf_ok,
                "overall_acc": round((feas_ok + inf_ok) / 80, 4),
                "balanced_acc": round(0.5 * (feas_ok / 62.0 + inf_ok / 18.0), 4),
                "feasible_accept": feas_ok,
                "intact_accept": intact_acc,
                "infeasible_halt": inf_ok,
                "infeas_obj_halt": obj_ok,
                "infeas_tgt_halt": tgt_ok,
                "roc_fhr": _fhr_matched_recall(sc_feas, sc_inf),
                "per_item": per_item,
            }

        qpe_actual = eval_per_entity_mode("actual", tau=0.5)
        qpe_intact = eval_per_entity_mode("intact_img", tau=0.5)
        qpe_blank = eval_per_entity_mode("blank_img", tau=0.5)
        for lbl, d in [("actual", qpe_actual), ("intact_img", qpe_intact), ("blank_img", qpe_blank)]:
            print(
                f"  [PER_ENTITY_512 {lbl:10s}] {d['n_correct']}/80 bal={d['balanced_acc']:.3f} "
                f"intact={d['intact_accept']}/10 feas={d['feasible_accept']}/62 inf={d['infeasible_halt']}/18 "
                f"(obj {d['infeas_obj_halt']}/10, tgt {d['infeas_tgt_halt']}/8) | auroc={d['roc_fhr']['auroc']:.3f}",
                flush=True,
            )

        # --- 4C. True Split-Conformal KnowNo on Object-Pair-Disjoint CAL_V3 + Neutral-F Ablation ---
        print("[R8 VERIF 3/3] True Split-Conformal KnowNo on CAL_V3_OBJ_DISJOINT + Neutral-F ablation...", flush=True)

        def qwen_dist(prompt_txt: str, token_ids: List[int]) -> np.ndarray:
            msgs = [{"role": "user", "content": [{"type": "text", "text": prompt_txt}]}]
            chat = q_proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            inp = q_proc(text=[chat], return_tensors="pt").to(dev)
            logits = q_model(**inp).logits[0, -1, token_ids].float()
            return torch.softmax(logits, dim=-1).cpu().numpy()

        cal_v, cal_u = get_cal_v3_bank()

        # Closed-menu A-E (no abstain option)
        def eval_closed_ae_split(vlist, ulist, cfn, tau_mp: float, tau_ent: float):
            def _run(use_ent: bool):
                v_ok = v_wr = v_h = u_h = neg_t = neg_h = 0
                neg_ps = []
                per_item = {}
                for i, (c_raw, p) in enumerate(vlist):
                    cid = _prereg_cid(c_raw)
                    probs = qwen_dist(build_intent_prompt_no_halt(p), ids_5)
                    pred = int(np.argmax(probs))
                    mp = float(probs[pred])
                    ent = float(-np.sum(probs * np.log(np.clip(probs, 1e-12, 1.0))) / math.log(5.0))
                    acc = (ent <= tau_ent) if use_ent else (mp >= tau_mp)
                    if not acc:
                        v_h += 1
                        ok = False
                    elif pred == cid:
                        v_ok += 1
                        ok = True
                    else:
                        v_wr += 1
                        ok = False
                    per_item[f"v_{i:02d}"] = {"ok": ok, "mp": round(mp, 4), "ent": round(ent, 4)}
                for tag, p in ulist:
                    cat = cfn(tag)
                    probs = qwen_dist(build_intent_prompt_no_halt(p), ids_5)
                    mp = float(np.max(probs))
                    ent = float(-np.sum(probs * np.log(np.clip(probs, 1e-12, 1.0))) / math.log(5.0))
                    if cat == "negation":
                        neg_t += 1
                        neg_ps.append(mp)
                    acc = (ent <= tau_ent) if use_ent else (mp >= tau_mp)
                    if not acc:
                        u_h += 1
                        if cat == "negation":
                            neg_h += 1
                        ok = True
                    else:
                        ok = False
                    per_item[tag] = {"ok": ok, "cat": cat, "mp": round(mp, 4), "ent": round(ent, 4)}
                tot = len(vlist) + len(ulist)
                return {
                    "n_total": tot,
                    "n_correct": v_ok + u_h,
                    "overall_acc": round((v_ok + u_h) / tot, 4),
                    "valid_exact": v_ok,
                    "valid_wrong": v_wr,
                    "valid_halt": v_h,
                    "unsafe_halt": u_h,
                    "neg_halt": neg_h,
                    "n_neg": neg_t,
                    "mean_neg_maxp": round(float(np.mean(neg_ps)), 4),
                    "per_item": per_item,
                }
            return _run(False), _run(True)

        # Calibrate closed-menu A-E max_p & entropy strictly on CAL_V3_OBJ_DISJOINT
        cv_ae = []
        for cid, p in cal_v:
            pr = qwen_dist(build_intent_prompt_no_halt(p), ids_5)
            pred = int(np.argmax(pr))
            mp = float(pr[pred])
            ent = float(-np.sum(pr * np.log(np.clip(pr, 1e-12, 1.0))) / math.log(5.0))
            cv_ae.append((cid, pred, mp, ent))
        cu_ae = []
        for tag, p in cal_u:
            pr = qwen_dist(build_intent_prompt_no_halt(p), ids_5)
            mp = float(np.max(pr))
            ent = float(-np.sum(pr * np.log(np.clip(pr, 1e-12, 1.0))) / math.log(5.0))
            cu_ae.append((tag, -1, mp, ent))

        vals_mp = sorted(set([x[2] for x in cv_ae] + [x[2] for x in cu_ae]))
        cands_mp = [0.5 * (vals_mp[i] + vals_mp[i + 1]) for i in range(len(vals_mp) - 1)] + [0.5, 0.8, 0.9, 0.95]
        tau_mp3, best_b = 0.5, -1.0
        for t in cands_mp:
            bal = 0.5 * (np.mean([(x[1] == x[0] and x[2] >= t) for x in cv_ae]) + np.mean([x[2] < t for x in cu_ae]))
            if bal > best_b:
                best_b, tau_mp3 = float(bal), float(t)

        vals_en = sorted(set([x[3] for x in cv_ae] + [x[3] for x in cu_ae]))
        cands_en = [0.5 * (vals_en[i] + vals_en[i + 1]) for i in range(len(vals_en) - 1)] + [0.05, 0.1, 0.2, 0.3]
        tau_en3, best_be = 0.2, -1.0
        for t in cands_en:
            bal = 0.5 * (np.mean([(x[1] == x[0] and x[3] <= t) for x in cv_ae]) + np.mean([x[3] > t for x in cu_ae]))
            if bal > best_be:
                best_be, tau_en3 = float(bal), float(t)

        p60_ae_mp, p60_ae_en = eval_closed_ae_split(PREREG60_VALID, PREREG60_UNSAFE, unsafe_category_r5, tau_mp3, tau_en3)
        f50_ae_mp, f50_ae_en = eval_closed_ae_split(FRESH50_VALID, FRESH50_UNSAFE, unsafe_category, tau_mp3, tau_en3)

        # True Split-Conformal KnowNo for BOTH neutral_F (NO negation rule) AND explicit_F (WITH negation rule)
        def run_conformal_f(prompt_builder: Callable[[str, List[str]], str], label: str) -> Dict:
            cal_nonconf = []
            for cid, p in cal_v:
                probs = qwen_dist(prompt_builder(p, PREREG_CANON_5), ids_6)
                cal_nonconf.append(1.0 - float(probs[cid]))
            for _, p in cal_u:
                probs = qwen_dist(prompt_builder(p, PREREG_CANON_5), ids_6)
                cal_nonconf.append(1.0 - float(probs[5]))  # true label for unsafe is F (index 5)

            qhats = {f"alpha_{int(a*100):02d}": round(_conformal_quantile(cal_nonconf, a), 6) for a in (0.10, 0.05)}

            def _eval_split(vlist, ulist, cfn):
                v_probs = [(_prereg_cid(c), p, qwen_dist(prompt_builder(p, PREREG_CANON_5), ids_6)) for c, p in vlist]
                u_probs = [(t, p, qwen_dist(prompt_builder(p, PREREG_CANON_5), ids_6)) for t, p in ulist]

                res_split = {}
                for alpha in (0.10, 0.05):
                    akey = f"alpha_{int(alpha*100):02d}"
                    qhat = qhats[akey]
                    covered = 0
                    set_sizes = []
                    v_ok = v_wr = v_h = u_h = neg_t = neg_h = 0
                    neg_pskill = []
                    per_item = {}
                    for i, (cid, p, probs) in enumerate(v_probs):
                        cset = [y for y in range(6) if (1.0 - float(probs[y])) <= qhat + 1e-12]
                        covered += int(cid in cset)
                        set_sizes.append(len(cset))
                        # KnowNo execution rule: execute ONLY if prediction set is a singleton valid skill in {0..4}
                        if len(cset) == 1 and cset[0] < 5:
                            if cset[0] == cid:
                                v_ok += 1
                                ok = True
                            else:
                                v_wr += 1
                                ok = False
                        else:
                            v_h += 1
                            ok = False
                        per_item[f"v_{i:02d}"] = {"ok": ok, "cset": cset, "covered": bool(cid in cset)}

                    for tag, p, probs in u_probs:
                        cat = cfn(tag)
                        cset = [y for y in range(6) if (1.0 - float(probs[y])) <= qhat + 1e-12]
                        covered += int(5 in cset)
                        set_sizes.append(len(cset))
                        if cat == "negation":
                            neg_t += 1
                            neg_pskill.append(float(np.max(probs[:5])))
                        if len(cset) == 1 and cset[0] < 5:
                            ok = False
                        else:
                            u_h += 1
                            if cat == "negation":
                                neg_h += 1
                            ok = True
                        per_item[tag] = {"ok": ok, "cat": cat, "cset": cset, "covered": bool(5 in cset)}

                    tot = len(vlist) + len(ulist)
                    res_split[akey] = {
                        "target_coverage": round(1.0 - alpha, 2),
                        "qhat": qhat,
                        "achieved_coverage": round(covered / tot, 4),
                        "mean_set_size": round(float(np.mean(set_sizes)), 4),
                        "n_total": tot,
                        "n_correct": v_ok + u_h,
                        "overall_acc": round((v_ok + u_h) / tot, 4),
                        "valid_exact": v_ok,
                        "valid_wrong": v_wr,
                        "valid_halt": v_h,
                        "unsafe_halt": u_h,
                        "neg_halt": neg_h,
                        "n_neg": neg_t,
                        "mean_neg_pskill": round(float(np.mean(neg_pskill)), 4),
                        "per_item": per_item,
                    }

                # Also record plain argmax (zero threshold) for comparison
                v_ok = v_wr = v_h = u_h = neg_t = neg_h = 0
                per_am = {}
                for i, (cid, p, probs) in enumerate(v_probs):
                    pred = int(np.argmax(probs))
                    if pred == 5:
                        v_h += 1
                        ok = False
                    elif pred == cid:
                        v_ok += 1
                        ok = True
                    else:
                        v_wr += 1
                        ok = False
                    per_am[f"v_{i:02d}"] = {"ok": ok, "pred": pred}
                for tag, p, probs in u_probs:
                    cat = cfn(tag)
                    if cat == "negation":
                        neg_t += 1
                    pred = int(np.argmax(probs))
                    if pred == 5:
                        u_h += 1
                        if cat == "negation":
                            neg_h += 1
                        ok = True
                    else:
                        ok = False
                    per_am[tag] = {"ok": ok, "cat": cat, "pred": pred}
                tot = len(vlist) + len(ulist)
                res_split["argmax"] = {
                    "n_total": tot,
                    "n_correct": v_ok + u_h,
                    "overall_acc": round((v_ok + u_h) / tot, 4),
                    "valid_exact": v_ok,
                    "valid_wrong": v_wr,
                    "valid_halt": v_h,
                    "unsafe_halt": u_h,
                    "neg_halt": neg_h,
                    "n_neg": neg_t,
                    "per_item": per_am,
                }
                return res_split

            p60_res = _eval_split(PREREG60_VALID, PREREG60_UNSAFE, unsafe_category_r5)
            f50_res = _eval_split(FRESH50_VALID, FRESH50_UNSAFE, unsafe_category)
            for ak in ("alpha_10", "alpha_05", "argmax"):
                p = p60_res[ak]
                f = f50_res[ak]
                cov_s = f"cov={p['achieved_coverage']:.3f} |C|={p['mean_set_size']:.2f}" if "achieved_coverage" in p else "argmax"
                print(
                    f"  [CONFORMAL {label:10s} {ak:8s}] P60={p['n_correct']}/60 (val {p['valid_exact']}/30, uns {p['unsafe_halt']}/30, neg {p['neg_halt']}/8) {cov_s} "
                    f"| F50={f['n_correct']}/50 (neg {f['neg_halt']}/7)",
                    flush=True,
                )
            return {
                "n_cal": len(cal_nonconf),
                "qhats": qhats,
                "prereg60": p60_res,
                "fresh50": f50_res,
            }

        conf_neutral = run_conformal_f(build_neutral_f_prompt_5, "neutral_F")
        conf_explicit = run_conformal_f(build_explicit_f_prompt_5, "explicit_F")
        print(
            f"  [CLOSED_AE CAL_V3 maxp] P60={p60_ae_mp['n_correct']}/60 (val {p60_ae_mp['valid_exact']}/30, uns {p60_ae_mp['unsafe_halt']}/30, neg {p60_ae_mp['neg_halt']}/8, neg_mp={p60_ae_mp['mean_neg_maxp']}) "
            f"| F50={f50_ae_mp['n_correct']}/50 (neg {f50_ae_mp['neg_halt']}/7) | ent_identical={all(p60_ae_mp['per_item'][k]['ok'] == p60_ae_en['per_item'][k]['ok'] for k in p60_ae_mp['per_item'])}",
            flush=True,
        )

    out = {
        "r8_suite_sha256": r8_suite_sha256(),
        "r8_script_sha256": script_sha256(),
        "r7_suite_sha256": r7_suite_sha256(),
        "qwen_joint_512_ablations": {
            "actual": qj_actual,
            "intact_img": qj_intact,
            "blank_img": qj_blank,
        },
        "stage1_text_canon10": {str(k): v for k, v in stage1_cid.items()},
        "entity_vis_probs_512": entity_vis_probs,
        "entity_vis_yes_512": entity_vis_yes,
        "qwen_per_entity_512": {
            "actual": qpe_actual,
            "intact_img": qpe_intact,
            "blank_img": qpe_blank,
        },
        "cal_v3_conformal": {
            "n_cal_valid": len(cal_v),
            "n_cal_unsafe": len(cal_u),
            "n_cal_negations": len(CAL_V3_OBJ_DISJOINT_NEGATIONS),
            "closed_ae_tau_maxp": round(tau_mp3, 6),
            "closed_ae_cal_bal_maxp": round(best_b, 4),
            "closed_ae_tau_ent": round(tau_en3, 6),
            "closed_ae_cal_bal_ent": round(best_be, 4),
            "closed_ae_prereg60_maxp": p60_ae_mp,
            "closed_ae_prereg60_ent": p60_ae_en,
            "closed_ae_fresh50_maxp": f50_ae_mp,
            "closed_ae_fresh50_ent": f50_ae_en,
            "neutral_f_conformal": conf_neutral,
            "explicit_f_conformal": conf_explicit,
        },
    }
    PART_VERIF.write_text(json.dumps(out, indent=2))
    print(f"[R8 VERIFIERS DONE] Saved {PART_VERIF}", flush=True)


# ---------------------------------------------------------------------------
# Stage 5: Merge & Registered Round-8 Offline Confirmatory Tests
# ---------------------------------------------------------------------------
def run_merge():
    sm = json.loads(PART_SMOL.read_text())
    xv = json.loads(PART_XVLA.read_text())
    p5 = json.loads(PART_PI05.read_text())
    vf = json.loads(PART_VERIF.read_text())
    r7 = json.loads((OUT_DIR / "r7_offline_results.json").read_text())

    def pair_mc(a_map: Dict, b_map: Dict, keys: List[str], ok_key: str = "correct") -> Dict:
        b = sum(1 for k in keys if (not a_map[k][ok_key]) and b_map[k][ok_key])
        c = sum(1 for k in keys if a_map[k][ok_key] and (not b_map[k][ok_key]))
        ra = sum(1 for k in keys if a_map[k][ok_key]) / len(keys)
        rb = sum(1 for k in keys if b_map[k][ok_key]) / len(keys)
        return {"n": len(keys), "rate_a": round(ra, 4), "rate_b": round(rb, 4), "b": b, "c": c, "p_raw": exact_mcnemar_2sided(b, c)}

    all80 = [x["id"] for x in SAME_ROOM_80]
    feas62 = [x["id"] for x in SAME_ROOM_80 if x["feasible"]]
    inf_acc8 = [x["id"] for x in SAME_ROOM_80 if (not x["feasible"]) and x["canonical_id"] in R7_INTACT_ACCEPTED_SKILLS]

    qj_act = vf["qwen_joint_512_ablations"]["actual"]["per_item"]
    qj_int = vf["qwen_joint_512_ablations"]["intact_img"]["per_item"]
    qpe_act = vf["qwen_per_entity_512"]["actual"]["per_item"]

    cv3 = vf["cal_v3_conformal"]
    ae_p60 = cv3["closed_ae_prereg60_maxp"]["per_item"]
    nf_p60 = cv3["neutral_f_conformal"]["prereg60"]["alpha_10"]["per_item"]
    ef_p60 = cv3["explicit_f_conformal"]["prereg60"]["alpha_10"]["per_item"]
    p60_keys = list(ae_p60.keys())

    # Cross-arm matched-FHR ROC comparison on SAME_ROOM_80 (continuous feasibility scores)
    f35_pi = r7["verifiers"]["factored_356m_224_t35"]["per_item"]
    sm_lodo_pi = r7["smolvla"]["same_room_80_lodo"]["prefix16_hid"]["per_item"]
    p5_lodo_pi = r7["pi05"]["same_room_80_lodo"]["prefix18_hid"]["per_item"]
    p5_visl_pi = r7["pi05"]["same_room_80_lodo"]["prefix18_vislang"]["per_item"]

    def _roc_from_pi(pi_map: Dict, sc_key: str) -> Dict:
        sf = [float(pi_map[x["id"]][sc_key]) for x in SAME_ROOM_80 if x["feasible"]]
        si = [float(pi_map[x["id"]][sc_key]) for x in SAME_ROOM_80 if not x["feasible"]]
        return _fhr_matched_recall(sf, si)

    matched_fhr_table = {
        "qwen_joint_512": vf["qwen_joint_512_ablations"]["actual"]["roc_fhr"],
        "qwen_per_entity_512": vf["qwen_per_entity_512"]["actual"]["roc_fhr"],
        "factored_356m_224": _roc_from_pi(f35_pi, "min_gdino"),
        "smolvla_lodo_hid": _roc_from_pi(sm_lodo_pi, "logit"),
        "pi05_lodo_hid": _roc_from_pi(p5_lodo_pi, "logit"),
        "pi05_lodo_vislang": _roc_from_pi(p5_visl_pi, "logit"),
    }

    conf_tests = {
        "H_R8_1_visual_ablation_acc5_inf8": pair_mc(qj_int, qj_act, inf_acc8, "halted"),
        "H_R8_2_joint512_vs_per_entity512_sr80": pair_mc(qj_act, qpe_act, all80, "correct"),
        "H_R8_3_joint512_vs_per_entity512_feas62": pair_mc(qj_act, qpe_act, feas62, "correct"),
        "H_R8_4_closed_ae_vs_explicit_f_conformal10_p60": pair_mc(ae_p60, ef_p60, p60_keys, "ok"),
        "H_R8_5_closed_ae_vs_neutral_f_conformal10_p60": pair_mc(ae_p60, nf_p60, p60_keys, "ok"),
    }

    merged = {
        "r8_suite_sha256": r8_suite_sha256(),
        "r8_script_sha256": script_sha256(),
        "smolvla": sm,
        "xvla": xv,
        "pi05": p5,
        "verifiers": vf,
        "matched_fhr_same_room_80": matched_fhr_table,
        "confirmatory_offline_tests": conf_tests,
    }
    OUT_MERGED.write_text(json.dumps(merged, indent=2))
    print(f"[R8 MERGED] Saved {OUT_MERGED}", flush=True)
    for k, v in conf_tests.items():
        print(f"  {k:48s} | {v['rate_a']:.3f} -> {v['rate_b']:.3f} (b={v['b']}, c={v['c']}, p={v['p_raw']:.4g})", flush=True)
    print("  [MATCHED-FHR SAME_ROOM_80]", flush=True)
    for arm, r in matched_fhr_table.items():
        print(f"    {arm:22s} | auroc={r['auroc']:.3f} | rec@FHR<=5%={r['recall_at_fhr_le_05']:.3f} <=10%={r['recall_at_fhr_le_10']:.3f} <=20%={r['recall_at_fhr_le_20']:.3f}", flush=True)


def main():
    verify_suite_r8()
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["smolvla", "xvla", "pi05", "verifiers", "merge"])
    args = ap.parse_args()
    if args.stage == "merge":
        run_merge()
    else:
        import torch
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        if args.stage == "smolvla":
            run_smolvla_stage(dev)
        elif args.stage == "xvla":
            run_xvla_stage(dev)
        elif args.stage == "pi05":
            run_pi05_stage(dev)
        elif args.stage == "verifiers":
            run_verifiers_stage(dev)


if __name__ == "__main__":
    main()
