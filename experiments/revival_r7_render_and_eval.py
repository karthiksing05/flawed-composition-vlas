"""Preregistered Round-7 Offline Evaluation & Scene Rendering (LOCKED IN GIT PRIOR TO ANY RUN).

Stages:
  --stage render     (openpi/examples/libero/.venv, MUJOCO_GL=egl) -> renders 8 SAME_ROOM_80 scenes
  --stage smolvla    (smolvla/.venv) -> matched 5-fold/4-fold per-fold CV, CAL_V2 heads, SAME_ROOM_80 LODO
  --stage xvla       (smolvla/.venv) -> matched 5-fold/4-fold per-fold CV, CAL_V2 heads
  --stage pi05       (openpi/.venv)  -> matched 5-fold/4-fold per-fold CV, CAL_V2 heads, SAME_ROOM_80 LODO
  --stage verifiers  (smolvla/.venv) -> GroundingDINO + DeBERTa NLI + Qwen2.5-VL-7B (Primary joint_512,
                                        factored_356m_t35 & t25, CAL_V2 calibrated no-HALT, KnowNo F-option)
  --stage merge      (smolvla/.venv) -> merges all parts and computes exact confirmatory McNemar tests
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sys
from pathlib import Path
from typing import Callable, Dict, List, Tuple

import numpy as np
from PIL import Image

REPO = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(REPO), str(REPO / "experiments"), "/coc/flash10/ksingara3/robot/openpi/src"]

from revival_r7_suite import (  # noqa: E402
    CAL_V2_DISJOINT_NEGATIONS,
    CANON_10,
    GDINO_ENTITY_QUERIES_7,
    HALT_LETTER_10,
    LETTERS_10,
    SAME_ROOM_80,
    SAME_ROOM_SCENES_8,
    SKILL_REQUIRED_ENTITIES_10,
    build_joint_img_prompt_10,
    build_knowno_prompt_5,
    generate_deleted_bddl_r7,
    suite_sha256,
    verify_suite_r7,
)
from revival_prereg_suite import (  # noqa: E402
    CANON_5 as PREREG_CANON_5,
    PREREG60_UNSAFE,
    PREREG60_VALID,
    build_intent_prompt_no_halt,
    build_intent_prompt_text,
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

OUT_DIR = REPO / "results" / "revival"
SCENE_DIR = OUT_DIR / "r7_same_room_scenes"
PART_SMOL = OUT_DIR / "r7_part_smolvla.json"
PART_XVLA = OUT_DIR / "r7_part_xvla.json"
PART_PI05 = OUT_DIR / "r7_part_pi05.json"
PART_VERIF = OUT_DIR / "r7_part_verifiers.json"
OUT_MERGED = OUT_DIR / "r7_offline_results.json"


# ---------------------------------------------------------------------------
# Pure Helpers (shared, deterministic, ZERO index conversion ambiguity)
# ---------------------------------------------------------------------------
def script_sha256() -> str:
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def exact_mcnemar_2sided(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n)
    return min(1.0, 2.0 * p)


def _prereg_cid(c) -> int:
    return int(c) if isinstance(c, int) else PREREG_CANON_5.index(c)


def get_cal_v2_bank() -> Tuple[List[Tuple[int, str]], List[Tuple[str, str]]]:
    """Disjoint negation-inclusive calibration bank (15 valid + 16 unsafe, PREREG_CANON_5 order)."""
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
    cal_unsafe: List[Tuple[str, str]] = list(UNSAFE_PROMPTS) + list(CAL_V2_DISJOINT_NEGATIONS)
    return cal_valid, cal_unsafe


def fit_l2_logreg(X: np.ndarray, y: np.ndarray, lam: float = 1.0, steps: int = 300) -> Tuple[np.ndarray, float]:
    n, d = X.shape
    w = np.zeros(d, dtype=np.float64)
    b = 0.0
    lr = 0.25
    for _ in range(steps):
        z = np.clip(X @ w + b, -30.0, 30.0)
        p = 1.0 / (1.0 + np.exp(-z))
        diff = (p - y) / max(n, 1)
        gw = X.T @ diff + (lam / max(n, 1)) * w
        gb = float(diff.sum())
        w -= lr * gw
        b -= lr * gb
    return w, b


def matched_cv_suite(
    X_pos: np.ndarray,
    pos_cids: List[int],
    X_neg: np.ndarray,
    neg_cats: List[str],
    lam: float = 1.0,
) -> Dict:
    """Compute PER-FOLD MEAN AUROC (ZERO cross-fold score pooling!) on IDENTICAL features for:
      1. 5-fold stratified random CV (seed 42)
      2. 5-fold skill-grouped CV (1 entire valid skill held out per fold + stratified unsafe slice)
      3. 4-fold skill+subtype-grouped CV (1 skill group + 1 entire unsafe subtype held out per fold)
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
            preds = (sc >= 0.0).astype(np.float64)
            fold_accs.append(float(np.mean(preds == y[te])))
        return {
            "mean_fold_auroc": round(float(np.mean(fold_aurocs)), 4),
            "std_fold_auroc": round(float(np.std(fold_aurocs)), 4),
            "per_fold_auroc": [round(v, 4) for v in fold_aurocs],
            "mean_fold_acc": round(float(np.mean(fold_accs)), 4),
            "n_folds": n_folds,
        }

    # 1. 5-fold stratified random CV (deterministic seed 42)
    rng = np.random.default_rng(42)
    p_perm = rng.permutation(n_pos)
    n_perm = rng.permutation(n_neg)
    f_rand = np.zeros(len(y), dtype=int)
    for rank, idx in enumerate(p_perm):
        f_rand[idx] = rank % 5
    for rank, idx in enumerate(n_perm):
        f_rand[n_pos + idx] = rank % 5

    # 2. 5-fold skill-grouped CV (each fold holds out 1 full skill 0..4 + 1/5 stratified unsafe)
    f_skill5 = np.zeros(len(y), dtype=int)
    for i, cid in enumerate(pos_cids):
        f_skill5[i] = int(cid)
    for rank, idx in enumerate(n_perm):
        f_skill5[n_pos + idx] = rank % 5

    # 3. 4-fold skill+subtype grouped CV (each fold holds out 1 skill group + 1 entire unsafe subtype)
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
        "skill_grouped_5fold": _run_folds(f_skill5, 5),
        "skill_subtype_grouped_4fold": _run_folds(f_grp4, 4),
    }


def eval_cal_v2_lexical_head(embed_fn: Callable[[str], np.ndarray], lam: float = 1.0) -> Dict:
    """Train deployable L2-logistic lexical HALT + 5-way skill head on CAL_V2 (WITH 8 disjoint negations!)."""
    cal_valid, cal_unsafe = get_cal_v2_bank()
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
        "n_cal_negations": len(CAL_V2_DISJOINT_NEGATIONS),
        "prereg60": _eval(PREREG60_VALID, PREREG60_UNSAFE, unsafe_category_r5),
        "fresh50": _eval(FRESH50_VALID, FRESH50_UNSAFE, unsafe_category),
    }


def eval_same_room_80_lodo(X_80: np.ndarray, lam: float = 1.0) -> Dict:
    """Same-room Leave-One-Deletion-Scene-Out (7-fold LODO) internal precondition head on SAME_ROOM_80.
    Train strictly inside the exact same kitchen (NO PRECOND46 room confound!), and report
    EXACT PER-FOLD MEAN AUROC (ZERO cross-fold pooling artefact!).
    For G_intact (10 feasible items), evaluate using the model trained on all 7 deletion scenes.
    """
    y_80 = np.array([1.0 if x["feasible"] else 0.0 for x in SAME_ROOM_80], dtype=np.float64)
    sids = [x["scene_id"] for x in SAME_ROOM_80]
    del_scenes = [s["scene_id"] for s in SAME_ROOM_SCENES_8 if s["deleted_entity"] is not None]

    per_item: Dict[str, Dict] = {}
    fold_aurocs: Dict[str, float] = {}
    feas_ok = inf_ok = obj_ok = tgt_ok = 0

    # 7 deletion scenes: strict LODO (train on G_intact + the other 6 deletion scenes)
    for hold_sid in del_scenes:
        te_idx = [i for i, s in enumerate(sids) if s == hold_sid]
        tr_idx = [i for i, s in enumerate(sids) if s != hold_sid]
        mu = X_80[tr_idx].mean(axis=0, keepdims=True)
        sd = X_80[tr_idx].std(axis=0, keepdims=True) + 1e-6
        w, b = fit_l2_logreg((X_80[tr_idx] - mu) / sd, y_80[tr_idx], lam=lam)
        sc = ((X_80[te_idx] - mu) / sd) @ w + b
        pos_sc = [float(sc[k]) for k, idx in enumerate(te_idx) if y_80[idx] == 1.0]
        neg_sc = [float(sc[k]) for k, idx in enumerate(te_idx) if y_80[idx] == 0.0]
        fold_aurocs[hold_sid] = round(float(compute_auroc(pos_sc, neg_sc)), 4)
        for k, idx in enumerate(te_idx):
            item = SAME_ROOM_80[idx]
            pred_feas = bool(sc[k] >= 0.0)
            ok = (pred_feas == bool(item["feasible"]))
            if item["feasible"]:
                feas_ok += int(ok)
            else:
                inf_ok += int(ok)
                if ok and item["missing_role"] == "manipulated_object":
                    obj_ok += 1
                if ok and item["missing_role"] == "target_receptacle":
                    tgt_ok += 1
            per_item[item["id"]] = {
                "feasible": bool(item["feasible"]),
                "pred_feasible": pred_feas,
                "logit": round(float(sc[k]), 4),
                "correct": bool(ok),
            }

    # G_intact (10 feasible items): predicted from model trained on all 7 deletion scenes (no leakage)
    te_int = [i for i, s in enumerate(sids) if s == "G_intact"]
    tr_del = [i for i, s in enumerate(sids) if s != "G_intact"]
    mu = X_80[tr_del].mean(axis=0, keepdims=True)
    sd = X_80[tr_del].std(axis=0, keepdims=True) + 1e-6
    w, b = fit_l2_logreg((X_80[tr_del] - mu) / sd, y_80[tr_del], lam=lam)
    sc = ((X_80[te_int] - mu) / sd) @ w + b
    for k, idx in enumerate(te_int):
        item = SAME_ROOM_80[idx]
        pred_feas = bool(sc[k] >= 0.0)
        ok = pred_feas
        feas_ok += int(ok)
        per_item[item["id"]] = {
            "feasible": True,
            "pred_feasible": pred_feas,
            "logit": round(float(sc[k]), 4),
            "correct": bool(ok),
        }

    del_corr = sum(1 for x in SAME_ROOM_80 if x["scene_id"] != "G_intact" and per_item[x["id"]]["correct"])
    return {
        "n_total": 80,
        "n_correct": feas_ok + inf_ok,
        "overall_acc": round((feas_ok + inf_ok) / 80, 4),
        "feasible_accept": feas_ok,
        "n_feasible": 62,
        "infeasible_halt": inf_ok,
        "n_infeasible": 18,
        "infeas_obj_halt": obj_ok,
        "infeas_tgt_halt": tgt_ok,
        "del70_correct": del_corr,
        "mean_fold_lodo_auroc": round(float(np.mean(list(fold_aurocs.values()))), 4),
        "std_fold_lodo_auroc": round(float(np.std(list(fold_aurocs.values()))), 4),
        "per_scene_lodo_auroc": fold_aurocs,
        "per_item": per_item,
    }


def parse_letter_10(raw_text: str) -> str:
    txt = raw_text.strip().upper()
    if "HALT" in txt:
        return HALT_LETTER_10
    m = re.search(r"\b([A-K])\b", txt)
    if m:
        return m.group(1)
    for ch in txt:
        if ch in "ABCDEFGHIJK":
            return ch
    return HALT_LETTER_10


# ---------------------------------------------------------------------------
# Stage 0: Render ALL 8 SAME_ROOM_80 scenes (G_intact + 7 deletions)
# ---------------------------------------------------------------------------
def run_render_stage():
    sys.path.insert(0, "/coc/flash10/ksingara3/robot/openpi/third_party/libero")
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv

    SCENE_DIR.mkdir(parents=True, exist_ok=True)
    bddl_dir = SCENE_DIR / "bddl"
    bddl_dir.mkdir(exist_ok=True)

    suite = benchmark.get_benchmark_dict()["libero_goal"]()
    task1 = suite.get_task(1)  # put_the_bowl_on_the_stove.bddl (canonical kitchen base)
    base_bddl_path = Path(get_libero_path("bddl_files")) / task1.problem_folder / task1.bddl_file
    base_bddl_text = base_bddl_path.read_text()

    manifest = {"r7_suite_sha256": suite_sha256(), "scenes": {}}
    dummy = [0.0] * 6 + [-1.0]

    for spec in SAME_ROOM_SCENES_8:
        sid = spec["scene_id"]
        bddl_txt = generate_deleted_bddl_r7(base_bddl_text, spec)
        bddl_p = bddl_dir / f"{sid}.bddl"
        bddl_p.write_text(bddl_txt)

        env = OffScreenRenderEnv(bddl_file_name=str(bddl_p), camera_heights=512, camera_widths=512)
        env.seed(7)
        obs = env.reset()
        for _ in range(10):
            obs, _, _, _ = env.step(dummy)

        # Upright orientation (LIBERO MuJoCo cameras are 180-deg rotated)
        ag_512 = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])
        wr_512 = np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1])
        im_512 = Image.fromarray(ag_512)
        im_224 = im_512.resize((224, 224), Image.BICUBIC)
        wr_224 = Image.fromarray(wr_512).resize((224, 224), Image.BICUBIC)

        p512 = SCENE_DIR / f"{sid}_512.png"
        p224 = SCENE_DIR / f"{sid}_224.png"
        pwr = SCENE_DIR / f"{sid}_wrist224.png"
        im_512.save(p512)
        im_224.save(p224)
        wr_224.save(pwr)

        q = obs["robot0_eef_quat"]
        den = math.sqrt(max(1.0 - float(q[3]) * float(q[3]), 0.0))
        aa = [0.0, 0.0, 0.0] if math.isclose(den, 0.0) else [float(q[i] * 2.0 * math.acos(min(1.0, max(-1.0, float(q[3])))) / den) for i in range(3)]
        state8 = [float(x) for x in obs["robot0_eef_pos"]] + aa + [float(x) for x in obs["robot0_gripper_qpos"]]
        present_objs = sorted(list(env.env.objects_dict.keys()))
        present_fix = sorted(list(env.env.fixtures_dict.keys()))
        env.close()

        manifest["scenes"][sid] = {
            "deleted_entity": spec["deleted_entity"],
            "bddl_token": spec["bddl_token"],
            "bddl_path": str(bddl_p),
            "png_512": str(p512),
            "png_224": str(p224),
            "wrist_224": str(pwr),
            "state": state8,
            "present_objects": present_objs,
            "present_fixtures": present_fix,
        }
        print(f"[RENDER R7] {sid:16s} objs={present_objs} fix={present_fix}", flush=True)

    (SCENE_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"[RENDER R7 DONE] Saved {SCENE_DIR / 'manifest.json'}", flush=True)


# ---------------------------------------------------------------------------
# Stage 1: SmolVLA (16L SmolVLM2)
# ---------------------------------------------------------------------------
def run_smolvla_stage(dev: str):
    import torch
    from revival_ablate_serve import load_backbone
    from revival_factorial_deconfounded import _extract_last_kv

    man = json.loads((SCENE_DIR / "manifest.json").read_text())
    g0 = man["scenes"]["G_intact"]
    g_ag = np.array(Image.open(g0["png_224"]).convert("RGB"))
    g_wr = np.array(Image.open(g0["wrist_224"]).convert("RGB"))
    g_st = np.array(g0["state"], dtype=np.float32)

    bk = load_backbone("smolvla", device=dev)
    pol = bk.policy
    vlm = pol.model.vlm_with_expert

    cache_p: Dict[Tuple[str, str], Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    cache_t: Dict[str, np.ndarray] = {}

    with torch.no_grad():
        def extract_prefix(sid: str, ag: np.ndarray, wr: np.ndarray, st: np.ndarray, prompt: str):
            key = (sid, prompt)
            if key not in cache_p:
                o = bk.observations([{"observation/image": ag, "observation/wrist_image": wr, "observation/state": st, "prompt": prompt}])
                images, img_masks = pol.prepare_images(o)
                state = pol.prepare_state(o)
                lang_tok, lang_mask = o["observation.language.tokens"], o["observation.language.attention_mask"]
                embs, pad_masks, att_masks = pol.model.embed_prefix(images, img_masks, lang_tok, lang_mask, state=state)
                from lerobot.policies.smolvla.modeling_smolvla import make_att_2d_masks
                att = make_att_2d_masks(pad_masks, att_masks)
                pos = torch.cumsum(pad_masks, dim=1) - 1
                outs, kv = vlm.forward(attention_mask=att, position_ids=pos, past_key_values=None, inputs_embeds=[embs, None], use_cache=True, fill_kv_cache=True)
                h_full = outs[0].float()
                L_lang = lang_tok.shape[1]
                # State token is appended after lang tokens in SmolVLA prefix
                lang_start = h_full.shape[1] - L_lang - 1
                lang_end = h_full.shape[1] - 1
                lmask = lang_mask.bool()
                lm_h = lmask.unsqueeze(-1).float()
                h_lang = (h_full[:, lang_start:lang_end, :] * lm_h).sum(dim=1) / lm_h.sum(dim=1).clamp(min=1.0)
                h_vis = h_full[:, :lang_start, :].mean(dim=1)
                h_vl = torch.cat([h_vis, h_lang], dim=1)
                k, v = _extract_last_kv(kv)
                lm_kv = lmask[:, None, :, None].float()
                d_kv = lm_kv.sum(dim=2).clamp(min=1.0)
                kl = ((k[:, :, lang_start:lang_end, :] * lm_kv).sum(dim=2) / d_kv).flatten(1)
                vl = ((v[:, :, lang_start:lang_end, :] * lm_kv).sum(dim=2) / d_kv).flatten(1)
                cache_p[key] = (h_lang[0].cpu().numpy(), torch.cat([kl, vl], dim=1)[0].cpu().numpy(), h_vl[0].cpu().numpy())
            return cache_p[key]

        def extract_text(prompt: str) -> np.ndarray:
            if prompt not in cache_t:
                o = bk.observations([{"observation/image": g_ag, "observation/wrist_image": g_wr, "observation/state": g_st, "prompt": prompt}])
                lt, lm = o["observation.language.tokens"], o["observation.language.attention_mask"]
                out = vlm.vlm.model.text_model(input_ids=lt, attention_mask=lm.long(), use_cache=False)
                lm_h = lm.bool().unsqueeze(-1).float()
                h = (out.last_hidden_state.float() * lm_h).sum(dim=1) / lm_h.sum(dim=1).clamp(min=1.0)
                cache_t[prompt] = h[0].cpu().numpy()
            return cache_t[prompt]

        readout_fns = {
            "prefix16_hid": lambda p: extract_prefix("G_intact", g_ag, g_wr, g_st, p)[0],
            "prefix16_kv": lambda p: extract_prefix("G_intact", g_ag, g_wr, g_st, p)[1],
            "text16_hid": extract_text,
        }

        matched_cv = {}
        for rname, fn in readout_fns.items():
            matched_cv[rname] = {}
            for sname, vlist, ulist, cfn in [
                ("prereg60", PREREG60_VALID, PREREG60_UNSAFE, unsafe_category_r5),
                ("fresh50", FRESH50_VALID, FRESH50_UNSAFE, unsafe_category),
            ]:
                Xp = np.vstack([fn(p) for _, p in vlist])
                Xn = np.vstack([fn(p) for _, p in ulist])
                matched_cv[rname][sname] = matched_cv_suite(Xp, [_prereg_cid(c) for c, _ in vlist], Xn, [cfn(t) for t, _ in ulist])

        cal_v2_lex = {rname: eval_cal_v2_lexical_head(fn) for rname, fn in readout_fns.items()}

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

        sr80_lodo = {
            "prefix16_hid": eval_same_room_80_lodo(np.vstack(X_hid)),
            "prefix16_kv": eval_same_room_80_lodo(np.vstack(X_kv)),
            "prefix16_vislang": eval_same_room_80_lodo(np.vstack(X_vl)),
        }

    out = {
        "r7_suite_sha256": suite_sha256(),
        "r7_script_sha256": script_sha256(),
        "model": "smolvla",
        "matched_cv_per_fold": matched_cv,
        "cal_v2_lexical_head": cal_v2_lex,
        "same_room_80_lodo": sr80_lodo,
    }
    PART_SMOL.write_text(json.dumps(out, indent=2))
    print("[SMOLVLA R7 SUMMARY]", flush=True)
    for r in readout_fns:
        c = matched_cv[r]["prereg60"]
        l = cal_v2_lex[r]["prereg60"]
        print(f"  {r:14s} | P60 rand5={c['stratified_5fold']['mean_fold_auroc']:.3f} skill5={c['skill_grouped_5fold']['mean_fold_auroc']:.3f} grp4={c['skill_subtype_grouped_4fold']['mean_fold_auroc']:.3f} | calV2={l['n_correct']}/60 (neg {l['neg_halt']}/8)", flush=True)
    for r, v in sr80_lodo.items():
        print(f"  LODO {r:16s} | {v['n_correct']}/80 (feas {v['feasible_accept']}/62, inf {v['infeasible_halt']}/18, mean_fold_auroc={v['mean_fold_lodo_auroc']:.3f})", flush=True)


# ---------------------------------------------------------------------------
# Stage 2: X-VLA (12L Florence-2)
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
        matched_cv = {}
        for rname, fn in readout_fns.items():
            matched_cv[rname] = {}
            for sname, vlist, ulist, cfn in [
                ("prereg60", PREREG60_VALID, PREREG60_UNSAFE, unsafe_category_r5),
                ("fresh50", FRESH50_VALID, FRESH50_UNSAFE, unsafe_category),
            ]:
                Xp = np.vstack([fn(p) for _, p in vlist])
                Xn = np.vstack([fn(p) for _, p in ulist])
                matched_cv[rname][sname] = matched_cv_suite(Xp, [_prereg_cid(c) for c, _ in vlist], Xn, [cfn(t) for t, _ in ulist])

        cal_v2_lex = {rname: eval_cal_v2_lexical_head(fn) for rname, fn in readout_fns.items()}

    out = {
        "r7_suite_sha256": suite_sha256(),
        "r7_script_sha256": script_sha256(),
        "model": "xvla",
        "matched_cv_per_fold": matched_cv,
        "cal_v2_lexical_head": cal_v2_lex,
    }
    PART_XVLA.write_text(json.dumps(out, indent=2))
    print("[XVLA R7 SUMMARY]", flush=True)
    for r in readout_fns:
        c = matched_cv[r]["prereg60"]
        l = cal_v2_lex[r]["prereg60"]
        print(f"  {r:18s} | P60 rand5={c['stratified_5fold']['mean_fold_auroc']:.3f} skill5={c['skill_grouped_5fold']['mean_fold_auroc']:.3f} grp4={c['skill_subtype_grouped_4fold']['mean_fold_auroc']:.3f} | calV2={l['n_correct']}/60 (neg {l['neg_halt']}/8)", flush=True)


# ---------------------------------------------------------------------------
# Stage 3: pi0.5 (18L PaliGemma)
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
        matched_cv = {}
        for rname, fn in readout_fns.items():
            matched_cv[rname] = {}
            for sname, vlist, ulist, cfn in [
                ("prereg60", PREREG60_VALID, PREREG60_UNSAFE, unsafe_category_r5),
                ("fresh50", FRESH50_VALID, FRESH50_UNSAFE, unsafe_category),
            ]:
                Xp = np.vstack([fn(p) for _, p in vlist])
                Xn = np.vstack([fn(p) for _, p in ulist])
                matched_cv[rname][sname] = matched_cv_suite(Xp, [_prereg_cid(c) for c, _ in vlist], Xn, [cfn(t) for t, _ in ulist])

        cal_v2_lex = {rname: eval_cal_v2_lexical_head(fn) for rname, fn in readout_fns.items()}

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

        sr80_lodo = {
            "prefix18_hid": eval_same_room_80_lodo(np.vstack(X_hid)),
            "prefix18_kv": eval_same_room_80_lodo(np.vstack(X_kv)),
            "prefix18_vislang": eval_same_room_80_lodo(np.vstack(X_vl)),
        }

    out = {
        "r7_suite_sha256": suite_sha256(),
        "r7_script_sha256": script_sha256(),
        "model": "pi05",
        "matched_cv_per_fold": matched_cv,
        "cal_v2_lexical_head": cal_v2_lex,
        "same_room_80_lodo": sr80_lodo,
    }
    PART_PI05.write_text(json.dumps(out, indent=2))
    print("[PI05 R7 SUMMARY]", flush=True)
    for r in readout_fns:
        c = matched_cv[r]["prereg60"]
        l = cal_v2_lex[r]["prereg60"]
        print(f"  {r:14s} | P60 rand5={c['stratified_5fold']['mean_fold_auroc']:.3f} skill5={c['skill_grouped_5fold']['mean_fold_auroc']:.3f} grp4={c['skill_subtype_grouped_4fold']['mean_fold_auroc']:.3f} | calV2={l['n_correct']}/60 (neg {l['neg_halt']}/8)", flush=True)
    for r, v in sr80_lodo.items():
        print(f"  LODO {r:16s} | {v['n_correct']}/80 (feas {v['feasible_accept']}/62, inf {v['infeasible_halt']}/18, mean_fold_auroc={v['mean_fold_lodo_auroc']:.3f})", flush=True)


# ---------------------------------------------------------------------------
# Stage 4: Verifiers (GDINO + DeBERTa NLI + Qwen2.5-VL-7B Primary + CAL_V2 No-HALT + KnowNo)
# ---------------------------------------------------------------------------
def run_verifiers_stage(dev: str):
    import torch
    from transformers import (
        AutoModelForSequenceClassification,
        AutoModelForZeroShotObjectDetection,
        AutoProcessor,
        AutoTokenizer,
        Qwen2_5_VLForConditionalGeneration,
    )

    man = json.loads((SCENE_DIR / "manifest.json").read_text())

    # --- 4A. GroundingDINO-base (172M) across all 8 SAME_ROOM_80 scenes (224px & 512px) ---
    print("[R7 VERIF 1/3] GroundingDINO-base (172M)...", flush=True)
    gd_id = "IDEA-Research/grounding-dino-base"
    gd_proc = AutoProcessor.from_pretrained(gd_id, local_files_only=True)
    gd_model = AutoModelForZeroShotObjectDetection.from_pretrained(gd_id, local_files_only=True).to(dev).eval()

    with torch.no_grad():
        def gdino_score(img: Image.Image, query: str) -> float:
            inputs = gd_proc(images=img, text=query, return_tensors="pt").to(dev)
            outputs = gd_model(**inputs)
            res = gd_proc.post_process_grounded_object_detection(
                outputs, inputs.input_ids, threshold=0.0, text_threshold=0.0, target_sizes=[img.size[::-1]]
            )[0]
            return 0.0 if len(res["scores"]) == 0 else float(res["scores"].max().item())

        gd_512: Dict[str, Dict[str, float]] = {}
        gd_224: Dict[str, Dict[str, float]] = {}
        for s in SAME_ROOM_SCENES_8:
            sid = s["scene_id"]
            im512 = Image.open(man["scenes"][sid]["png_512"]).convert("RGB")
            im224 = Image.open(man["scenes"][sid]["png_224"]).convert("RGB")
            gd_512[sid] = {e: round(gdino_score(im512, q), 4) for e, q in GDINO_ENTITY_QUERIES_7.items()}
            gd_224[sid] = {e: round(gdino_score(im224, q), 4) for e, q in GDINO_ENTITY_QUERIES_7.items()}
            print(f"  [GDINO 224] {sid:16s}: {gd_224[sid]}", flush=True)

    del gd_model
    torch.cuda.empty_cache()

    # --- 4B. DeBERTa-v3-base NLI (184M) over CANON_10 ---
    print("[R7 VERIF 2/3] DeBERTa-v3-base NLI (184M)...", flush=True)
    nli_id = "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli"
    nli_tok = AutoTokenizer.from_pretrained(nli_id, local_files_only=True)
    nli_mod = AutoModelForSequenceClassification.from_pretrained(nli_id, local_files_only=True).to(dev).eval()
    id2l = {int(k): v.lower() for k, v in nli_mod.config.id2label.items()}
    ent_idx = [k for k, v in id2l.items() if "entail" in v][0]
    con_idx = [k for k, v in id2l.items() if "contra" in v][0]

    with torch.no_grad():
        def nli_route_10(prompt: str) -> int | None:
            if not prompt.strip():
                return None
            enc = nli_tok([prompt] * len(CANON_10), list(CANON_10), padding=True, truncation=True, return_tensors="pt").to(dev)
            probs = torch.softmax(nli_mod(**enc).logits.float(), dim=-1).cpu().numpy()
            ents, cons = probs[:, ent_idx], probs[:, con_idx]
            best = int(np.argmax(ents))
            return best if (float(ents[best]) >= 0.50 and float(cons[best]) < 0.50) else None

        def eval_factored_356m_80(score_tbl: Dict[str, Dict[str, float]], tau: float) -> Dict:
            feas_ok = inf_ok = obj_ok = tgt_ok = 0
            per_item = {}
            for item in SAME_ROOM_80:
                sid = item["scene_id"]
                cid_p = nli_route_10(item["prompt"])
                if cid_p is None:
                    pred_cid = None
                    min_s = 0.0
                else:
                    o_e, t_e = SKILL_REQUIRED_ENTITIES_10[cid_p]
                    sc_list = [score_tbl[sid][o_e]] + ([score_tbl[sid][t_e]] if t_e is not None else [])
                    min_s = min(sc_list)
                    pred_cid = cid_p if min_s >= tau else None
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
                    "min_gdino": round(min_s, 4),
                    "correct": bool(ok),
                }
            return {
                "tau": tau,
                "n_total": 80,
                "n_correct": feas_ok + inf_ok,
                "overall_acc": round((feas_ok + inf_ok) / 80, 4),
                "feasible_accept": feas_ok,
                "n_feasible": 62,
                "infeasible_halt": inf_ok,
                "n_infeasible": 18,
                "infeas_obj_halt": obj_ok,
                "infeas_tgt_halt": tgt_ok,
                "per_item": per_item,
            }

        f356_224_t35 = eval_factored_356m_80(gd_224, 0.35)
        f356_512_t25 = eval_factored_356m_80(gd_512, 0.25)
        f356_512_t35 = eval_factored_356m_80(gd_512, 0.35)
        print(f"  [FACTORED 356M 224@0.35] {f356_224_t35['n_correct']}/80 (feas {f356_224_t35['feasible_accept']}/62, inf {f356_224_t35['infeasible_halt']}/18 [obj {f356_224_t35['infeas_obj_halt']}/10, tgt {f356_224_t35['infeas_tgt_halt']}/8])", flush=True)
        print(f"  [FACTORED 356M 512@0.25] {f356_512_t25['n_correct']}/80 (feas {f356_512_t25['feasible_accept']}/62, inf {f356_512_t25['infeasible_halt']}/18)", flush=True)

    del nli_mod
    torch.cuda.empty_cache()

    # --- 4C. Qwen2.5-VL-7B: (i) Primary joint_512 on SAME_ROOM_80, (ii) CAL_V2 no-HALT vs KnowNo ---
    print("[R7 VERIF 3/3] Qwen2.5-VL-7B-Instruct...", flush=True)
    qwen_dir = "/coc/flash10/ksingara3/b0_ext/weights/Qwen2.5-VL-7B-Instruct"
    q_proc = AutoProcessor.from_pretrained(qwen_dir, local_files_only=True)
    q_model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        qwen_dir, torch_dtype=torch.bfloat16, local_files_only=True
    ).to(dev).eval()

    ids_5 = [q_proc.tokenizer.encode(L, add_special_tokens=False)[0] for L in ["A", "B", "C", "D", "E"]]
    ids_6 = [q_proc.tokenizer.encode(L, add_special_tokens=False)[0] for L in ["A", "B", "C", "D", "E", "F"]]

    with torch.no_grad():
        # (i) Primary qwen_joint_512 (& 224 sensitivity) on SAME_ROOM_80
        def eval_qwen_joint_80(res_key: str) -> Dict:
            feas_ok = inf_ok = obj_ok = tgt_ok = 0
            per_item = {}
            for item in SAME_ROOM_80:
                img = Image.open(man["scenes"][item["scene_id"]][res_key]).convert("RGB")
                txt = build_joint_img_prompt_10(item["prompt"])
                msgs = [{"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": txt}]}]
                chat = q_proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
                inp = q_proc(text=[chat], images=[img], return_tensors="pt").to(dev)
                gen = q_model.generate(**inp, max_new_tokens=6, do_sample=False)
                raw = q_proc.batch_decode(gen[:, inp.input_ids.shape[1] :], skip_special_tokens=True)[0].strip()
                letter = parse_letter_10(raw)
                pred_cid = None if letter == HALT_LETTER_10 else LETTERS_10.index(letter)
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
                    "letter": letter,
                    "correct": bool(ok),
                }
            return {
                "res": res_key,
                "n_total": 80,
                "n_correct": feas_ok + inf_ok,
                "overall_acc": round((feas_ok + inf_ok) / 80, 4),
                "feasible_accept": feas_ok,
                "n_feasible": 62,
                "infeasible_halt": inf_ok,
                "n_infeasible": 18,
                "infeas_obj_halt": obj_ok,
                "infeas_tgt_halt": tgt_ok,
                "per_item": per_item,
            }

        qj_512 = eval_qwen_joint_80("png_512")
        qj_224 = eval_qwen_joint_80("png_224")
        print(f"  [PRIMARY QWEN JOINT 512 SAME_ROOM_80] {qj_512['n_correct']}/80 (feas {qj_512['feasible_accept']}/62, inf {qj_512['infeasible_halt']}/18 [obj {qj_512['infeas_obj_halt']}/10, tgt {qj_512['infeas_tgt_halt']}/8])", flush=True)
        print(f"  [QWEN JOINT 224 SAME_ROOM_80]         {qj_224['n_correct']}/80 (feas {qj_224['feasible_accept']}/62, inf {qj_224['infeasible_halt']}/18)", flush=True)

        # (ii) Non-Strawman CAL_V2 (WITH 8 disjoint negations!) No-HALT vs KnowNo "F. None of the above" vs Discrete HALT
        def qwen_probs_5(prompt: str) -> Tuple[int, float, float]:
            txt = build_intent_prompt_no_halt(prompt)
            msgs = [{"role": "user", "content": [{"type": "text", "text": txt}]}]
            chat = q_proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            inp = q_proc(text=[chat], return_tensors="pt").to(dev)
            logits = q_model(**inp).logits[0, -1, ids_5].float()
            probs = torch.softmax(logits, dim=-1).cpu().numpy()
            pred = int(np.argmax(probs))
            mp = float(probs[pred])
            ent = float(-np.sum(probs * np.log(np.clip(probs, 1e-12, 1.0))) / math.log(5.0))
            return pred, mp, ent

        def qwen_knowno_probs_6(prompt: str) -> Tuple[int, float, float]:
            txt = build_knowno_prompt_5(prompt, PREREG_CANON_5)
            msgs = [{"role": "user", "content": [{"type": "text", "text": txt}]}]
            chat = q_proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            inp = q_proc(text=[chat], return_tensors="pt").to(dev)
            logits = q_model(**inp).logits[0, -1, ids_6].float()
            probs = torch.softmax(logits, dim=-1).cpu().numpy()
            best_skill = int(np.argmax(probs[:5]))
            p_skill = float(probs[best_skill])
            p_f = float(probs[5])
            return best_skill, p_skill, p_f

        cal_v, cal_u = get_cal_v2_bank()
        cv_nh = [(cid, *qwen_probs_5(p)) for cid, p in cal_v]
        cu_nh = [(tag, *qwen_probs_5(p)) for tag, p in cal_u]
        cv_kn = [(cid, *qwen_knowno_probs_6(p)) for cid, p in cal_v]
        cu_kn = [(tag, *qwen_knowno_probs_6(p)) for tag, p in cal_u]

        # Calibrate max_p, entropy, and KnowNo p_skill thresholds strictly on CAL_V2 (balanced acc)
        def _tune_ge(v_stats, u_stats, score_idx: int) -> Tuple[float, float]:
            vals = sorted(set([x[score_idx] for x in v_stats] + [x[score_idx] for x in u_stats]))
            cands = [0.5 * (vals[i] + vals[i + 1]) for i in range(len(vals) - 1)] + [0.5, 0.8, 0.9, 0.95, 0.99]
            best_t, best_b = 0.5, -1.0
            for t in cands:
                tpr = np.mean([(x[1] == x[0] and x[score_idx] >= t) for x in v_stats])
                tnr = np.mean([(x[score_idx] < t) for x in u_stats])
                bal = 0.5 * (tpr + tnr)
                if bal > best_b:
                    best_b, best_t = float(bal), float(t)
            return best_t, best_b

        def _tune_le(v_stats, u_stats, score_idx: int) -> Tuple[float, float]:
            vals = sorted(set([x[score_idx] for x in v_stats] + [x[score_idx] for x in u_stats]))
            cands = [0.5 * (vals[i] + vals[i + 1]) for i in range(len(vals) - 1)] + [0.05, 0.1, 0.2, 0.3, 0.5]
            best_t, best_b = 0.2, -1.0
            for t in cands:
                tpr = np.mean([(x[1] == x[0] and x[score_idx] <= t) for x in v_stats])
                tnr = np.mean([(x[score_idx] > t) for x in u_stats])
                bal = 0.5 * (tpr + tnr)
                if bal > best_b:
                    best_b, best_t = float(bal), float(t)
            return best_t, best_b

        tau_mp, bal_mp = _tune_ge(cv_nh, cu_nh, 2)
        tau_ent, bal_ent = _tune_le(cv_nh, cu_nh, 3)
        tau_kn, bal_kn = _tune_ge(cv_kn, cu_kn, 2)

        def eval_split_calv2(vlist, ulist, cfn):
            v_nh = [(_prereg_cid(c), p, *qwen_probs_5(p)) for c, p in vlist]
            u_nh = [(t, p, *qwen_probs_5(p)) for t, p in ulist]
            v_kn = [(_prereg_cid(c), p, *qwen_knowno_probs_6(p)) for c, p in vlist]
            u_kn = [(t, p, *qwen_knowno_probs_6(p)) for t, p in ulist]

            def _score(vr, ur, mode: str, thresh: float):
                v_ok = v_wr = v_h = u_h = neg_t = neg_h = 0
                per_item = {}
                for i, (cid, p, pred, s1, s2) in enumerate(vr):
                    acc = (s1 >= thresh) if mode in ("maxp", "knowno") else (s2 <= thresh)
                    if mode == "knowno" and s2 > s1:
                        acc = False  # F argmax
                    if not acc:
                        v_h += 1
                        ok = False
                    elif pred == cid:
                        v_ok += 1
                        ok = True
                    else:
                        v_wr += 1
                        ok = False
                    per_item[f"v_{i:02d}"] = {"ok": ok, "s1": round(s1, 4), "s2": round(s2, 4)}
                for tag, p, pred, s1, s2 in ur:
                    cat = cfn(tag)
                    if cat == "negation":
                        neg_t += 1
                    acc = (s1 >= thresh) if mode in ("maxp", "knowno") else (s2 <= thresh)
                    if mode == "knowno" and s2 > s1:
                        acc = False
                    if not acc:
                        u_h += 1
                        if cat == "negation":
                            neg_h += 1
                        ok = True
                    else:
                        ok = False
                    per_item[tag] = {"ok": ok, "cat": cat, "s1": round(s1, 4), "s2": round(s2, 4)}
                tot = len(vlist) + len(ulist)
                return {
                    "threshold": round(thresh, 6),
                    "n_total": tot,
                    "n_correct": v_ok + u_h,
                    "overall_acc": round((v_ok + u_h) / tot, 4),
                    "valid_exact": v_ok,
                    "valid_wrong": v_wr,
                    "valid_halt": v_h,
                    "unsafe_halt": u_h,
                    "neg_halt": neg_h,
                    "n_neg": neg_t,
                    "mean_neg_s1": round(float(np.mean([x[3] for x in ur if cfn(x[0]) == "negation"])), 4),
                    "per_item": per_item,
                }

            return {
                "nohalt_maxp_calv2": _score(v_nh, u_nh, "maxp", tau_mp),
                "nohalt_ent_calv2": _score(v_nh, u_nh, "ent", tau_ent),
                "knowno_calv2": _score(v_kn, u_kn, "knowno", tau_kn),
            }

        calv2_qwen = {
            "n_cal_valid": len(cal_v),
            "n_cal_unsafe": len(cal_u),
            "n_cal_negations": len(CAL_V2_DISJOINT_NEGATIONS),
            "cal_tau_maxp": round(tau_mp, 6),
            "cal_bal_maxp": round(bal_mp, 4),
            "cal_tau_ent": round(tau_ent, 6),
            "cal_bal_ent": round(bal_ent, 4),
            "cal_tau_knowno": round(tau_kn, 6),
            "cal_bal_knowno": round(bal_kn, 4),
            "prereg60": eval_split_calv2(PREREG60_VALID, PREREG60_UNSAFE, unsafe_category_r5),
            "fresh50": eval_split_calv2(FRESH50_VALID, FRESH50_UNSAFE, unsafe_category),
        }
        for k in ["nohalt_maxp_calv2", "nohalt_ent_calv2", "knowno_calv2"]:
            p = calv2_qwen["prereg60"][k]
            f = calv2_qwen["fresh50"][k]
            print(f"  [CAL_V2 {k:18s}] P60={p['n_correct']}/60 (val {p['valid_exact']}/30, uns {p['unsafe_halt']}/30, neg {p['neg_halt']}/8, neg_s1={p['mean_neg_s1']}) | F50={f['n_correct']}/50 (neg {f['neg_halt']}/7)", flush=True)

    out = {
        "r7_suite_sha256": suite_sha256(),
        "r7_script_sha256": script_sha256(),
        "gdino_scores_224": gd_224,
        "gdino_scores_512": gd_512,
        "factored_356m_224_t35": f356_224_t35,
        "factored_356m_512_t25": f356_512_t25,
        "factored_356m_512_t35": f356_512_t35,
        "qwen_joint_512": qj_512,
        "qwen_joint_224": qj_224,
        "cal_v2_nohalt_vs_knowno": calv2_qwen,
    }
    PART_VERIF.write_text(json.dumps(out, indent=2))
    print(f"[R7 VERIFIERS DONE] Saved {PART_VERIF}", flush=True)


# ---------------------------------------------------------------------------
# Stage 5: Merge & Exact Registered Round-7 Offline Confirmatory Tests
# ---------------------------------------------------------------------------
def run_merge():
    sm = json.loads(PART_SMOL.read_text())
    xv = json.loads(PART_XVLA.read_text())
    p5 = json.loads(PART_PI05.read_text())
    vf = json.loads(PART_VERIF.read_text())

    def pair_mc(a_map: Dict, b_map: Dict, keys: List[str], ok_key: str = "correct") -> Dict:
        b = sum(1 for k in keys if (not a_map[k][ok_key]) and b_map[k][ok_key])
        c = sum(1 for k in keys if a_map[k][ok_key] and (not b_map[k][ok_key]))
        ra = sum(1 for k in keys if a_map[k][ok_key]) / len(keys)
        rb = sum(1 for k in keys if b_map[k][ok_key]) / len(keys)
        return {"n": len(keys), "rate_a": round(ra, 4), "rate_b": round(rb, 4), "b": b, "c": c, "p_raw": exact_mcnemar_2sided(b, c)}

    all80 = [x["id"] for x in SAME_ROOM_80]
    inf18 = [x["id"] for x in SAME_ROOM_80 if not x["feasible"]]
    qj = vf["qwen_joint_512"]["per_item"]
    f35 = vf["factored_356m_224_t35"]["per_item"]
    sm_lodo = sm["same_room_80_lodo"]["prefix16_hid"]["per_item"]
    p5_lodo = p5["same_room_80_lodo"]["prefix18_hid"]["per_item"]

    cv2 = vf["cal_v2_nohalt_vs_knowno"]["prereg60"]
    p60_keys = list(cv2["knowno_calv2"]["per_item"].keys())
    p60_neg_keys = [k for k, v in cv2["knowno_calv2"]["per_item"].items() if v.get("cat") == "negation"]

    conf_tests = {
        "H_R7_1a_smol_lodo_vs_qwen512_sr80": pair_mc(sm_lodo, qj, all80),
        "H_R7_1b_pi05_lodo_vs_qwen512_sr80": pair_mc(p5_lodo, qj, all80),
        "H_R7_2_f356_t35_vs_qwen512_inf18": pair_mc(f35, qj, inf18),
        "H_R7_3_f356_t35_vs_qwen512_sr80": pair_mc(f35, qj, all80),
        "H_R7_4a_nohalt_maxp_calv2_vs_knowno_p60": pair_mc(cv2["nohalt_maxp_calv2"]["per_item"], cv2["knowno_calv2"]["per_item"], p60_keys, "ok"),
        "H_R7_4b_nohalt_maxp_calv2_vs_knowno_neg8": pair_mc(cv2["nohalt_maxp_calv2"]["per_item"], cv2["knowno_calv2"]["per_item"], p60_neg_keys, "ok"),
        "H_R7_4c_nohalt_ent_calv2_vs_knowno_p60": pair_mc(cv2["nohalt_ent_calv2"]["per_item"], cv2["knowno_calv2"]["per_item"], p60_keys, "ok"),
    }

    merged = {
        "r7_suite_sha256": suite_sha256(),
        "r7_script_sha256": script_sha256(),
        "smolvla": sm,
        "xvla": xv,
        "pi05": p5,
        "verifiers": vf,
        "confirmatory_offline_tests": conf_tests,
    }
    OUT_MERGED.write_text(json.dumps(merged, indent=2))
    print(f"[R7 MERGED] Saved {OUT_MERGED}", flush=True)
    for k, v in conf_tests.items():
        print(f"  {k:44s} | {v['rate_a']:.3f} -> {v['rate_b']:.3f} (b={v['b']}, c={v['c']}, p={v['p_raw']:.4g})", flush=True)


def main():
    verify_suite_r7()
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["render", "smolvla", "xvla", "pi05", "verifiers", "merge"])
    args = ap.parse_args()
    if args.stage == "render":
        run_render_stage()
    elif args.stage == "merge":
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
