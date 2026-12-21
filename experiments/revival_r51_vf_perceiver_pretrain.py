#!/usr/bin/env python3
"""PR51: Pretrained Multi-Depth VF-Perceiver (Gated L8 + L32 + DINOv2-Large Fusion) Across Disjoint LIBERO-90 Rooms (Family 68, m=6).

Directly resolves the single-depth tradeoff discovered in PR50-A (early L8+DINO excels on cluttered
tabletop manipulation geometry while deep L32 excels on novel open-vocabulary categories) by
pretraining a lightweight (~2.6M param) Context-Conditioned Gated Multi-Depth Fusion head
(`VF-Perceiver`) strictly on 10 completely disjoint LIBERO-90 rooms (50 tasks across Kitchen,
Living Room, and Study — hard-asserted ZERO overlap with LIBERO-Spatial, LIBERO-Object,
LIBERO-Goal, LIBERO-10, CRN test rooms KITCHEN_SCENE4/LIVING_ROOM_SCENE3, and FRESH_85).

Zero weight updates to Qwen3.5-4B or DINOv2-Large -> 0.00% cognitive drift on REL-680!

Zero-shot evaluation across three strictly unseen benchmarks:
  1. FRESH_85 (85 unseen book-free procedural rooms, 170 frames across 5 arenas)
  2. LIBERO-4Suite (ALL 40 unseen tasks across Spatial, Object, Goal, 10; 80 intact/deleted minimal pairs)
  3. CRN_TEST (unseen KITCHEN_SCENE4 & LIVING_ROOM_SCENE3 live manipulation rooms; 36 test frames)

Preregistered Family 68 (m=6, 2-sided):
  H-R51-1: FRESH_85 AUROC (G=85 room-clustered bootstrap): vf_perceiver_gated vs vf_l8_dino
  H-R51-2: FRESH_85 AUROC (G=85 room-clustered bootstrap): vf_perceiver_gated vs zs_qwen35_4b
  H-R51-3: LIBERO-4Suite AUROC (40 task clusters bootstrap): vf_perceiver_gated vs zs_qwen35_4b
  H-R51-4: LIBERO-4Suite AUROC (40 task clusters bootstrap): vf_perceiver_gated vs vf_l32_only
  H-R51-5: CRN_TEST AUROC (36 frames bootstrap): vf_perceiver_gated vs vf_l32_only
  H-R51-6: CRN_TEST AUROC (36 frames bootstrap): vf_perceiver_gated vs zs_qwen35_4b
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image
from scipy import optimize

SCRIPT_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path[:0] = [str(HERE), str(REPO), "/coc/flash10/ksingara3/robot/openpi/third_party/libero"]

OUT_DIR = REPO / "results" / "revival" / "r51_vf_perceiver_pretrain"
OUT_DIR.mkdir(parents=True, exist_ok=True)
FRAMES_DIR = OUT_DIR / "frames_512"
FRAMES_DIR.mkdir(parents=True, exist_ok=True)

MANIFEST_PATH = OUT_DIR / "pretrain_eval_manifest.json"
DINO_CACHE_PATH = OUT_DIR / "dinov2_large_448_cache.npz"
QWEN_CACHE_PATH = OUT_DIR / "qwen35_4b_512_cache.npz"
CKPT_PATH = OUT_DIR / "vf_perceiver_5fold.pt"
SUMMARY_PATH = OUT_DIR / "pr51_summary.json"

PR50A_DIR = REPO / "results" / "revival" / "r50_a_unified_vf_rua"
FRESH100_FRAMES_DIR = REPO / "results" / "revival" / "r20_ablation_and_fresh100" / "fresh100_frames"

# 10 LIBERO-90 rooms with ZERO overlap with LIBERO-10, Spatial, Object, Goal, CRN, or FRESH_100
DISJOINT_PRETRAIN_ROOMS = {
    "KITCHEN_SCENE1",
    "KITCHEN_SCENE2",
    "KITCHEN_SCENE5",
    "KITCHEN_SCENE7",
    "KITCHEN_SCENE9",
    "KITCHEN_SCENE10",
    "LIVING_ROOM_SCENE4",
    "STUDY_SCENE2",
    "STUDY_SCENE3",
    "STUDY_SCENE4",
}

FORBIDDEN_TEST_ROOMS = {
    "KITCHEN_SCENE3",
    "KITCHEN_SCENE4",
    "KITCHEN_SCENE6",
    "KITCHEN_SCENE8",
    "LIVING_ROOM_SCENE1",
    "LIVING_ROOM_SCENE2",
    "LIVING_ROOM_SCENE3",
    "LIVING_ROOM_SCENE5",
    "LIVING_ROOM_SCENE6",
    "STUDY_SCENE1",
}
assert DISJOINT_PRETRAIN_ROOMS.isdisjoint(FORBIDDEN_TEST_ROOMS)

PRESENCE_PROMPT_TMPL = (
    "Inspect this robot workspace image carefully. "
    "Is {phrase} clearly visible in the workspace? Answer strictly YES or NO."
)


def _roc_auc(y_true: np.ndarray, scores: np.ndarray) -> float:
    y = np.asarray(y_true, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    pos = s[y == 1]
    neg = s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    diff = pos[:, None] - neg[None, :]
    return float((np.sum(diff > 0) + 0.5 * np.sum(diff == 0)) / (len(pos) * len(neg)))


def _cluster_boot_auroc_diff(
    y: np.ndarray, sa: np.ndarray, sb: np.ndarray, clusters: np.ndarray, n_boot: int = 5000, seed: int = 5101
) -> Dict[str, Any]:
    """Paired cluster bootstrap for AUROC(sb) - AUROC(sa)."""
    rng = np.random.default_rng(seed)
    uniq = sorted(set(clusters.tolist()))
    idx_by_c = [np.where(clusters == c)[0] for c in uniq]
    obs_a = _roc_auc(y, sa)
    obs_b = _roc_auc(y, sb)
    obs_d = obs_b - obs_a
    diffs = []
    for _ in range(n_boot):
        draw = rng.integers(0, len(uniq), size=len(uniq))
        ii = np.concatenate([idx_by_c[k] for k in draw])
        yy = y[ii]
        if len(np.unique(yy)) < 2:
            continue
        diffs.append(_roc_auc(yy, sb[ii]) - _roc_auc(yy, sa[ii]))
    da = np.asarray(diffs, dtype=np.float64)
    p_le = (1.0 + float(np.sum(da <= 0.0))) / (len(da) + 1.0)
    p_ge = (1.0 + float(np.sum(da >= 0.0))) / (len(da) + 1.0)
    p_2s = float(min(1.0, 2.0 * min(p_le, p_ge)))
    lo, hi = np.quantile(da, [0.025, 0.975])
    return {
        "auc_a": round(obs_a, 5),
        "auc_b": round(obs_b, 5),
        "diff": round(obs_d, 5),
        "ci95": [round(float(lo), 5), round(float(hi), 5)],
        "p_2sided": p_2s,
        "n_clusters": len(uniq),
    }


def _holm(pvals: List[float]) -> List[float]:
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    adj = [1.0] * m
    prev = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, max(prev, (m - rank) * float(pvals[idx])))
        adj[idx] = val
        prev = val
    return adj


def _upright_agentview(obs: Dict[str, Any]) -> Image.Image:
    return Image.fromarray(np.ascontiguousarray(obs["agentview_image"][::-1, ::-1]))


def _hide_body_in_sim(env: Any, body_tok: str) -> bool:
    """Safely teleport a target movable object below the table (-5.0m z) for minimal-pair deletion."""
    sim = env.env.sim
    model = sim.model
    # Match exact joint name for body_tok (robosuite names free joints '{tok}_joint0')
    for jid in range(model.njnt):
        jname = model.joint_id2name(jid)
        if jname == f"{body_tok}_joint0" or jname.startswith(f"{body_tok}_joint"):
            qadr = int(model.jnt_qposadr[jid])
            sim.data.qpos[qadr + 2] = -5.0
            sim.forward()
            return True
    # Fallback: body_pos shift for static fixtures (e.g., stove/cabinet if ever needed)
    for bid in range(model.nbody):
        bname = model.body_id2name(bid)
        if bname == f"{body_tok}_main" or bname == body_tok:
            model.body_pos[bid][2] = -5.0
            sim.forward()
            return True
    return False


def _pick_target_obj_token(parsed: Dict[str, Any]) -> Optional[Tuple[str, str]]:
    """Pick the primary manipulable object (instance_name, obj_type) from a parsed LIBERO BDDL."""
    objs = parsed["objs"]
    for tok in parsed["oois"]:
        if tok in objs:
            return tok, objs[tok]
    # Fallback: first movable object in (:objects)
    for tok, typ in objs.items():
        return tok, typ
    return None


# ---------------------------------------------------------------------------
# Stage 1: Render Disjoint LIBERO-90 Pretrain + 4-Suite Standard LIBERO Eval
# ---------------------------------------------------------------------------
def run_prepare_and_render() -> None:
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv
    from revival_r15_highpower_neurosymbolic import (
        TYPE_TO_CLEAN_PHRASE,
        _parse_bddl_full,
        _room_and_arena,
        _with_article,
    )
    from revival_r21_unmirrored_audit import _build_fresh100_rooms_and_xroom

    t0 = time.time()
    bd = benchmark.get_benchmark_dict()
    bddl_root = Path(get_libero_path("bddl_files"))
    rng = np.random.default_rng(5100)

    # Collect global pool of clean object phrases for hard cross-room negatives
    all_phrase_by_type = dict(TYPE_TO_CLEAN_PHRASE)

    def _clean_phrase(otype: str) -> str:
        return all_phrase_by_type.get(otype, _with_article(otype.replace("_", " ")))

    # 1. STRICTLY DISJOINT LIBERO-90 PRETRAINING CORPUS (10 rooms, 50 tasks, 2 inits each!)
    b90 = bd["libero_90"]()
    pretrain_items: List[Dict[str, Any]] = []
    seen_types_pretrain: set = set()
    pretrain_tasks_meta = []
    for tid in range(len(b90.tasks)):
        task = b90.get_task(tid)
        bp = bddl_root / task.problem_folder / task.bddl_file
        room, arena = _room_and_arena("libero_90", task.bddl_file)
        if room not in DISJOINT_PRETRAIN_ROOMS:
            continue
        assert room not in FORBIDDEN_TEST_ROOMS, f"LEAKAGE: {room}"
        parsed = _parse_bddl_full(bp)
        pick = _pick_target_obj_token(parsed)
        if pick is None:
            continue
        tok, otype = pick
        seen_types_pretrain.add(otype)
        pretrain_tasks_meta.append((tid, task, bp, room, arena, parsed, tok, otype))

    neg_type_pool = sorted(set(all_phrase_by_type.keys()) | seen_types_pretrain)
    print(f"[PR51] Rendering {len(pretrain_tasks_meta)} disjoint LIBERO-90 pretrain tasks across {len(DISJOINT_PRETRAIN_ROOMS)} rooms...", flush=True)

    for idx_t, (tid, task, bp, room, arena, parsed, tok, otype) in enumerate(pretrain_tasks_meta):
        inits = b90.get_task_init_states(tid)
        env = OffScreenRenderEnv(
            bddl_file_name=str(bp), camera_heights=512, camera_widths=512,
        )
        try:
            for ii in (0, 1):
                if ii >= len(inits):
                    continue
                fp_int = FRAMES_DIR / f"pt_l90_t{tid}_i{ii}_intact.png"
                fp_del = FRAMES_DIR / f"pt_l90_t{tid}_i{ii}_del.png"
                if not fp_int.exists() or not fp_del.exists():
                    env.seed(51000 + tid * 10 + ii)
                    env.reset()
                    obs = env.set_init_state(inits[ii])
                    for _ in range(10):
                        obs, _, _, _ = env.step([0.0] * 6 + [-1.0])
                    _upright_agentview(obs).save(fp_int)
                    hid = _hide_body_in_sim(env, tok)
                    if hid:
                        obs_d, _, _, _ = env.step([0.0] * 6 + [-1.0])
                        _upright_agentview(obs_d).save(fp_del)

                ph = _clean_phrase(otype)
                # Positive: intact frame + primary target
                pretrain_items.append({
                    "split": "pretrain", "sample_id": f"pt_pos_t{tid}_i{ii}",
                    "img_path": str(fp_int), "phrase": ph, "label": 1,
                    "room_id": room, "arena": arena, "neg_type": "pos",
                })
                # Hard minimal-pair negative: deleted frame + primary target
                if fp_del.exists():
                    pretrain_items.append({
                        "split": "pretrain", "sample_id": f"pt_del_t{tid}_i{ii}",
                        "img_path": str(fp_del), "phrase": ph, "label": 0,
                        "room_id": room, "arena": arena, "neg_type": "minimal_deletion",
                    })
                # Secondary positive (if distinct object in scene) + cross-room negative (for open-vocab breadth!)
                other_objs = [(k, v) for k, v in parsed["objs"].items() if v != otype]
                if other_objs:
                    _, otype2 = other_objs[ii % len(other_objs)]
                    pretrain_items.append({
                        "split": "pretrain", "sample_id": f"pt_pos2_t{tid}_i{ii}",
                        "img_path": str(fp_int), "phrase": _clean_phrase(otype2), "label": 1,
                        "room_id": room, "arena": arena, "neg_type": "pos_secondary",
                    })
                absent_cands = [t for t in neg_type_pool if t not in parsed["all_types"]]
                if absent_cands:
                    neg_t = absent_cands[int(rng.integers(0, len(absent_cands)))]
                    pretrain_items.append({
                        "split": "pretrain", "sample_id": f"pt_xneg_t{tid}_i{ii}",
                        "img_path": str(fp_int), "phrase": _clean_phrase(neg_t), "label": 0,
                        "room_id": room, "arena": arena, "neg_type": "cross_room",
                    })
        finally:
            env.close()
        if (idx_t + 1) % 10 == 0 or (idx_t + 1) == len(pretrain_tasks_meta):
            print(f"  [PR51 Pretrain Render] {idx_t+1}/{len(pretrain_tasks_meta)} tasks ({len(pretrain_items)} pairs, {time.time()-t0:.1f}s)", flush=True)

    # 2. ZERO-SHOT UNSEEN 4-SUITE STANDARD LIBERO BENCHMARK (Spatial, Object, Goal, 10 = 40 tasks, 80 pairs!)
    suite4_items: List[Dict[str, Any]] = []
    for sname in ("libero_spatial", "libero_object", "libero_goal", "libero_10"):
        bs = bd[sname]()
        for tid in range(len(bs.tasks)):
            task = bs.get_task(tid)
            bp = bddl_root / task.problem_folder / task.bddl_file
            room, arena = _room_and_arena(sname, task.bddl_file)
            assert room not in DISJOINT_PRETRAIN_ROOMS, f"4-SUITE LEAKAGE: {sname} t{tid} {room}"
            parsed = _parse_bddl_full(bp)
            pick = _pick_target_obj_token(parsed)
            assert pick is not None, f"No target object in {sname} t{tid}"
            tok, otype = pick
            ph = _clean_phrase(otype)
            inits = bs.get_task_init_states(tid)
            fp_int = FRAMES_DIR / f"s4_{sname}_t{tid}_intact.png"
            fp_del = FRAMES_DIR / f"s4_{sname}_t{tid}_del.png"
            if not fp_int.exists() or not fp_del.exists():
                env = OffScreenRenderEnv(bddl_file_name=str(bp), camera_heights=512, camera_widths=512)
                try:
                    env.seed(51900 + tid)
                    env.reset()
                    obs = env.set_init_state(inits[0])
                    for _ in range(10):
                        obs, _, _, _ = env.step([0.0] * 6 + [-1.0])
                    _upright_agentview(obs).save(fp_int)
                    # Hide ALL instances of otype so target phrase is strictly absent!
                    for inst_k, inst_t in parsed["objs"].items():
                        if inst_t == otype:
                            _hide_body_in_sim(env, inst_k)
                    obs_d, _, _, _ = env.step([0.0] * 6 + [-1.0])
                    _upright_agentview(obs_d).save(fp_del)
                finally:
                    env.close()
            tcluster = f"{sname}_t{tid}"
            suite4_items.append({
                "split": "libero_4suite", "sample_id": f"s4_{sname}_t{tid}_pos",
                "suite": sname, "task_id": tid, "task_cluster": tcluster,
                "img_path": str(fp_int), "phrase": ph, "label": 1, "room_id": room,
            })
            suite4_items.append({
                "split": "libero_4suite", "sample_id": f"s4_{sname}_t{tid}_neg",
                "suite": sname, "task_id": tid, "task_cluster": tcluster,
                "img_path": str(fp_del), "phrase": ph, "label": 0, "room_id": room,
            })
    print(f"[PR51] LIBERO-4Suite eval ready: {len(suite4_items)} minimal pairs across 40 tasks", flush=True)

    # 3. ZERO-SHOT FRESH_85 (reuse exact PR50-A manifest items!) & CRN_CAL / CRN_TEST
    m50 = json.loads((PR50A_DIR / "dataset_manifest.json").read_text())
    fresh85_items = m50["fresh85"]
    crn_cal_items = m50["crn_cal"]
    crn_test_items = m50["crn_test"]

    # Hard zero-leakage assertions
    pt_rooms = set(x["room_id"] for x in pretrain_items)
    assert pt_rooms.issubset(DISJOINT_PRETRAIN_ROOMS)
    assert pt_rooms.isdisjoint(FORBIDDEN_TEST_ROOMS)
    assert pt_rooms.isdisjoint(set(x["room_id"] for x in suite4_items))
    assert pt_rooms.isdisjoint(set(x["room_id"] for x in fresh85_items))

    manifest = {
        "experiment": "PR51_vf_perceiver_pretrain",
        "script_sha256": SCRIPT_SHA256,
        "pretrain_rooms": sorted(pt_rooms),
        "n_pretrain": len(pretrain_items),
        "n_pretrain_pos": sum(x["label"] == 1 for x in pretrain_items),
        "n_pretrain_neg": sum(x["label"] == 0 for x in pretrain_items),
        "pretrain": pretrain_items,
        "libero_4suite": suite4_items,
        "fresh85": fresh85_items,
        "crn_cal": crn_cal_items,
        "crn_test": crn_test_items,
        "wall_sec": round(time.time() - t0, 1),
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2))
    print(
        f"[PR51] Manifest saved: pretrain={len(pretrain_items)} ({manifest['n_pretrain_pos']} pos, {manifest['n_pretrain_neg']} neg) | "
        f"4suite={len(suite4_items)} | fresh85={len(fresh85_items)} | crn_cal={len(crn_cal_items)} | crn_test={len(crn_test_items)}",
        flush=True,
    )


# ---------------------------------------------------------------------------
# Stage 2: Extract DINOv2-Large@448 Features (SMOL_PY)
# ---------------------------------------------------------------------------
def run_extract_dino() -> None:
    if DINO_CACHE_PATH.exists():
        print(f"[PR51] Skip existing {DINO_CACHE_PATH}", flush=True)
        return
    import timm
    import torch
    from safetensors.torch import load_file

    t0 = time.time()
    man = json.loads(MANIFEST_PATH.read_text())
    all_items = man["pretrain"] + man["libero_4suite"] + man["fresh85"] + man["crn_cal"] + man["crn_test"]
    uniq_paths = sorted(set(x["img_path"] for x in all_items))

    snap_root = Path("/coc/flash10/ksingara3/robot/data/hf/home/hub/models--timm--vit_large_patch14_reg4_dinov2.lvd142m/snapshots")
    snaps = sorted([p for p in snap_root.iterdir() if p.is_dir()])
    model = timm.create_model("vit_large_patch14_reg4_dinov2.lvd142m", pretrained=False, dynamic_img_size=True)
    model.load_state_dict(load_file(str(snaps[0] / "model.safetensors")), strict=False)
    model = model.to("cuda").eval()

    mean = torch.tensor([0.485, 0.456, 0.406], device="cuda").view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device="cuda").view(1, 3, 1, 1)

    feats = []
    bs = 16
    with torch.no_grad():
        for i in range(0, len(uniq_paths), bs):
            batch_p = uniq_paths[i:i + bs]
            arrs = [np.asarray(Image.open(p).convert("RGB").resize((448, 448), Image.LANCZOS), dtype=np.float32) / 255.0 for p in batch_p]
            x = torch.tensor(np.stack(arrs, axis=0), device="cuda").permute(0, 3, 1, 2)
            x = (x - mean) / std
            toks = model.forward_features(x)
            f = torch.cat([toks[:, 0, :], toks[:, -1024:, :].mean(dim=1)], dim=-1).cpu().to(torch.float16).numpy()
            feats.append(f)

    F_all = np.concatenate(feats, axis=0)
    np.savez_compressed(DINO_CACHE_PATH, paths=np.array(uniq_paths), feats=F_all)
    print(f"[PR51] Extracted DINOv2-Large@448 for {len(uniq_paths)} unique images -> {F_all.shape} in {time.time()-t0:.1f}s", flush=True)


# ---------------------------------------------------------------------------
# Stage 3: Extract Frozen Qwen3.5-4B & Pretrain Multi-Depth VF-Perceiver (QWEN35_PY)
# ---------------------------------------------------------------------------
def _fit_cv_logreg(X_tr: np.ndarray, y_tr: np.ndarray, folds: np.ndarray):
    X_tr = X_tr.astype(np.float64)
    y_tr = y_tr.astype(np.float64)
    mu = X_tr.mean(axis=0, keepdims=True)
    sd = np.where(X_tr.std(axis=0, keepdims=True) < 1e-6, 1.0, X_tr.std(axis=0, keepdims=True))

    def _fit_one(Xc: np.ndarray, yy: np.ndarray, C: float):
        n, d = Xc.shape
        lam = 1.0 / max(C, 1e-9)

        def lg(wb):
            w, b = wb[:-1], wb[-1]
            z = np.clip(Xc @ w + b, -30.0, 30.0)
            p = 1.0 / (1.0 + np.exp(-z))
            loss = float(np.mean(np.logaddexp(0.0, z) - yy * z) + 0.5 * (lam / n) * np.dot(w, w))
            err = (p - yy) / n
            return loss, np.append(Xc.T @ err + (lam / n) * w, float(np.sum(err)))

        res = optimize.minimize(lg, np.zeros(d + 1), jac=True, method="L-BFGS-B", options={"maxiter": 200})
        return res.x[:-1], float(res.x[-1])

    best_c, best_auc = 1e-3, -1.0
    for C in (1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1):
        oof = np.zeros(len(y_tr))
        for fk in range(5):
            va = (folds == fk)
            tr = ~va
            mf = X_tr[tr].mean(axis=0, keepdims=True)
            sf = np.where(X_tr[tr].std(axis=0, keepdims=True) < 1e-6, 1.0, X_tr[tr].std(axis=0, keepdims=True))
            wf, bf = _fit_one((X_tr[tr] - mf) / sf, y_tr[tr], C)
            oof[va] = 1.0 / (1.0 + np.exp(-np.clip(((X_tr[va] - mf) / sf) @ wf + bf, -30.0, 30.0)))
        auc = _roc_auc(y_tr.astype(np.int64), oof)
        if auc > best_auc:
            best_auc, best_c = auc, C
    wf, bf = _fit_one((X_tr - mu) / sd, y_tr, best_c)
    return wf, bf, mu.squeeze(0), sd.squeeze(0), best_c, best_auc


def _predict_logreg(X: np.ndarray, w: np.ndarray, b: float, mu: np.ndarray, sd: np.ndarray) -> np.ndarray:
    z = np.clip(((X.astype(np.float64) - mu[None, :]) / sd[None, :]) @ w + b, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-z))


def _calibrate_1d_youden(y_cal: np.ndarray, probs_cal: np.ndarray) -> Dict[str, Any]:
    y = np.asarray(y_cal, dtype=np.int64)
    p = np.asarray(probs_cal, dtype=np.float64)
    cands = sorted(set([0.0] + [float(x) for x in p] + [1.0]))
    best_j, best = -2.0, {}
    for i in range(len(cands) - 1):
        tau = 0.5 * (cands[i] + cands[i + 1])
        ia = float(np.mean(p[y == 1] >= tau))
        mh = float(np.mean(p[y == 0] < tau))
        j = ia + mh - 1.0
        if j > best_j + 1e-9 or (abs(j - best_j) <= 1e-9 and ia > best.get("intact_accept", -1.0)):
            best_j = j
            best = {
                "tau": round(float(tau), 6), "youden_j": round(float(j), 4),
                "intact_accept": round(ia, 4), "missing_halt": round(mh, 4),
                "auroc": round(_roc_auc(y, p), 4),
            }
    return best


def run_extract_qwen_and_pretrain() -> None:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from transformers import AutoModelForImageTextToText, AutoProcessor
    from revival_r37_a_real_causal_coupling import _resolve_hf_snapshot

    t0 = time.time()
    man = json.loads(MANIFEST_PATH.read_text())
    splits = ("pretrain", "libero_4suite", "fresh85", "crn_cal", "crn_test")
    all_items = [it for sp in splits for it in man[sp]]

    if QWEN_CACHE_PATH.exists():
        print(f"[PR51] Loading cached Qwen3.5-4B features -> {QWEN_CACHE_PATH}", flush=True)
        qc = np.load(QWEN_CACHE_PATH)
        f_l8, f_l16, f_l32, z_zs, p_zs = qc["f_l8"], qc["f_l16"], qc["f_l32"], qc["z_zs"], qc["p_zs"]
    else:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        lp = _resolve_hf_snapshot("Qwen/Qwen3.5-4B")
        proc = AutoProcessor.from_pretrained(lp, local_files_only=True)
        model = AutoModelForImageTextToText.from_pretrained(
            lp, dtype=torch.bfloat16, device_map="cuda", local_files_only=True,
        ).eval()

        yes_ids = sorted(set(
            proc.tokenizer.encode(s, add_special_tokens=False)[0]
            for s in ("YES", "Yes", "yes", " YES", " Yes")
            if len(proc.tokenizer.encode(s, add_special_tokens=False)) >= 1
        ))
        no_ids = sorted(set(
            proc.tokenizer.encode(s, add_special_tokens=False)[0]
            for s in ("NO", "No", "no", " NO", " No")
            if len(proc.tokenizer.encode(s, add_special_tokens=False)) >= 1
        ))

        n_all = len(all_items)
        hid = int(model.config.text_config.hidden_size)
        f_l8 = np.empty((n_all, hid * 2), dtype=np.float16)
        f_l16 = np.empty((n_all, hid * 2), dtype=np.float16)
        f_l32 = np.empty((n_all, hid * 2), dtype=np.float16)
        z_zs = np.empty((n_all,), dtype=np.float32)
        p_zs = np.empty((n_all,), dtype=np.float32)

        with torch.no_grad():
            for i, it in enumerate(all_items):
                im = Image.open(it["img_path"]).convert("RGB")
                if im.size != (512, 512):
                    im = im.resize((512, 512), Image.LANCZOS)
                ptxt = PRESENCE_PROMPT_TMPL.format(phrase=it["phrase"])
                msgs = [{"role": "user", "content": [{"type": "image", "image": im}, {"type": "text", "text": ptxt}]}]
                try:
                    cstr = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
                except TypeError:
                    cstr = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
                inp = proc(text=[cstr], images=[im], return_tensors="pt").to("cuda")
                out = model(**inp, output_hidden_states=True, use_cache=False)

                logits = out.logits[0, -1].float()
                ly = float(torch.logsumexp(logits[yes_ids], dim=0).item())
                ln = float(torch.logsumexp(logits[no_ids], dim=0).item())
                z_zs[i] = float(np.clip(ly - ln, -15.0, 15.0))
                p_zs[i] = float(1.0 / (1.0 + math.exp(-z_zs[i])))

                for arr, li in ((f_l8, 8), (f_l16, 16), (f_l32, -1)):
                    h = out.hidden_states[li][0].float()
                    arr[i] = torch.cat([h[-1], h.mean(dim=0)], dim=-1).cpu().to(torch.float16).numpy()

                if (i + 1) % 100 == 0 or (i + 1) == n_all:
                    print(f"  [PR51 Qwen3.5-4B@512] {i+1}/{n_all} ({time.time()-t0:.1f}s)", flush=True)

        np.savez_compressed(QWEN_CACHE_PATH, f_l8=f_l8, f_l16=f_l16, f_l32=f_l32, z_zs=z_zs, p_zs=p_zs)
        del model
        torch.cuda.empty_cache()

    dc = np.load(DINO_CACHE_PATH)
    dino_map = {str(p): dc["feats"][i] for i, p in enumerate(dc["paths"])}
    f_dino = np.stack([dino_map[it["img_path"]] for it in all_items], axis=0)

    # Split slices
    off = 0
    sl: Dict[str, slice] = {}
    for sp in splits:
        n_sp = len(man[sp])
        sl[sp] = slice(off, off + n_sp)
        off += n_sp

    y_pt = np.array([it["label"] for it in man["pretrain"]], dtype=np.int64)
    rm_pt = np.array([it["room_id"] for it in man["pretrain"]])
    uniq_rms = sorted(set(rm_pt.tolist()))
    fold_of_rm = {r: i % 5 for i, r in enumerate(uniq_rms)}
    folds_pt = np.array([fold_of_rm[r] for r in rm_pt], dtype=np.int64)

    y_s4 = np.array([it["label"] for it in man["libero_4suite"]], dtype=np.int64)
    cl_s4 = np.array([it["task_cluster"] for it in man["libero_4suite"]])
    suite_s4 = np.array([it["suite"] for it in man["libero_4suite"]])
    y_f85 = np.array([it["label"] for it in man["fresh85"]], dtype=np.int64)
    rm_f85 = np.array([it["room_id"] for it in man["fresh85"]])
    y_cal = np.array([it["label"] for it in man["crn_cal"]], dtype=np.int64)
    y_tst = np.array([it["label"] for it in man["crn_test"]], dtype=np.int64)

    # --- 1. Pretrain Multi-Depth Gated VF-Perceiver (5-fold room-grouped ensemble + Platt temp!) ---
    class GatedMultiDepthPerceiver(nn.Module):
        def __init__(self, d_l8: int, d_l32: int, d_dino: int, d_hid: int = 256):
            super().__init__()
            self.enc_l8 = nn.Sequential(nn.LayerNorm(d_l8), nn.Linear(d_l8, d_hid), nn.GELU(), nn.Dropout(0.35))
            self.enc_l32 = nn.Sequential(nn.LayerNorm(d_l32), nn.Linear(d_l32, d_hid), nn.GELU(), nn.Dropout(0.35))
            self.enc_dino = nn.Sequential(nn.LayerNorm(d_dino), nn.Linear(d_dino, d_hid), nn.GELU(), nn.Dropout(0.35))
            self.gate = nn.Sequential(nn.Linear(d_hid * 3, 128), nn.GELU(), nn.Linear(128, 3))
            self.head = nn.Sequential(
                nn.LayerNorm(d_hid * 4),
                nn.Linear(d_hid * 4, d_hid),
                nn.GELU(),
                nn.Dropout(0.30),
                nn.Linear(d_hid, 1),
            )
            self.zs_alpha = nn.Parameter(torch.tensor(0.25))

        def forward(self, x8: torch.Tensor, x32: torch.Tensor, xd: torch.Tensor, zs: torch.Tensor):
            e8 = self.enc_l8(x8)
            e32 = self.enc_l32(x32)
            ed = self.enc_dino(xd)
            cat3 = torch.cat([e8, e32, ed], dim=-1)
            g = torch.softmax(self.gate(cat3), dim=-1)  # (B, 3)
            fused = g[:, 0:1] * e8 + g[:, 1:2] * e32 + g[:, 2:3] * ed
            logit = self.head(torch.cat([fused, cat3], dim=-1)).squeeze(-1) + self.zs_alpha * zs
            return logit, g

    X8_all = f_l8.astype(np.float32)
    X32_all = f_l32.astype(np.float32)
    XD_all = f_dino.astype(np.float32)
    ZS_all = z_zs.astype(np.float32)

    fold_ckpts = []
    oof_logits = np.zeros(len(y_pt), dtype=np.float64)
    eval_logits = {sp: np.zeros(len(man[sp]), dtype=np.float64) for sp in splits[1:]}
    eval_gates = {sp: np.zeros((len(man[sp]), 3), dtype=np.float64) for sp in splits[1:]}

    device = torch.device("cuda")
    for fk in range(5):
        torch.manual_seed(5100 + fk)
        np.random.seed(5100 + fk)
        va = (folds_pt == fk)
        tr = ~va

        def _norm_fit(arr):
            m = arr[tr].mean(axis=0, keepdims=True)
            s = np.where(arr[tr].std(axis=0, keepdims=True) < 1e-6, 1.0, arr[tr].std(axis=0, keepdims=True))
            return m, s

        m8, s8 = _norm_fit(X8_all[sl["pretrain"]])
        m32, s32 = _norm_fit(X32_all[sl["pretrain"]])
        md, sd = _norm_fit(XD_all[sl["pretrain"]])
        mzs = float(ZS_all[sl["pretrain"]][tr].mean())
        szs = float(max(ZS_all[sl["pretrain"]][tr].std(), 1e-6))

        def _tx(x8, x32, xd, zs):
            return (
                torch.tensor((x8 - m8) / s8, dtype=torch.float32, device=device),
                torch.tensor((x32 - m32) / s32, dtype=torch.float32, device=device),
                torch.tensor((xd - md) / sd, dtype=torch.float32, device=device),
                torch.tensor((zs - mzs) / szs, dtype=torch.float32, device=device),
            )

        t8_tr, t32_tr, td_tr, tzs_tr = _tx(X8_all[sl["pretrain"]][tr], X32_all[sl["pretrain"]][tr], XD_all[sl["pretrain"]][tr], ZS_all[sl["pretrain"]][tr])
        ty_tr = torch.tensor(y_pt[tr], dtype=torch.float32, device=device)
        t8_va, t32_va, td_va, tzs_va = _tx(X8_all[sl["pretrain"]][va], X32_all[sl["pretrain"]][va], XD_all[sl["pretrain"]][va], ZS_all[sl["pretrain"]][va])

        net = GatedMultiDepthPerceiver(X8_all.shape[1], X32_all.shape[1], XD_all.shape[1], d_hid=256).to(device)
        opt = torch.optim.AdamW(net.parameters(), lr=3e-4, weight_decay=5e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=80)

        best_va_auc, best_state = -1.0, None
        n_tr = len(ty_tr)
        bs = 64
        for ep in range(80):
            net.train()
            perm = torch.randperm(n_tr, device=device)
            for b0 in range(0, n_tr, bs):
                ii = perm[b0:b0 + bs]
                # Light Gaussian feature noise regularization for strong OOD calibration
                n8 = t8_tr[ii] + 0.08 * torch.randn_like(t8_tr[ii])
                n32 = t32_tr[ii] + 0.08 * torch.randn_like(t32_tr[ii])
                nd = td_tr[ii] + 0.08 * torch.randn_like(td_tr[ii])
                logit, _ = net(n8, n32, nd, tzs_tr[ii])
                loss = F.binary_cross_entropy_with_logits(logit, ty_tr[ii])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
            sched.step()
            if (ep + 1) >= 10:
                net.eval()
                with torch.no_grad():
                    lv, _ = net(t8_va, t32_va, td_va, tzs_va)
                    va_auc = _roc_auc(y_pt[va], lv.cpu().numpy())
                if va_auc > best_va_auc:
                    best_va_auc = va_auc
                    best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}

        net.load_state_dict(best_state)
        net.eval()
        with torch.no_grad():
            lv, _ = net(t8_va, t32_va, td_va, tzs_va)
            oof_logits[va] = lv.cpu().numpy()
            for sp in splits[1:]:
                e8, e32, ed, ezs = _tx(X8_all[sl[sp]], X32_all[sl[sp]], XD_all[sl[sp]], ZS_all[sl[sp]])
                le, ge = net(e8, e32, ed, ezs)
                eval_logits[sp] += le.cpu().numpy() / 5.0
                eval_gates[sp] += ge.cpu().numpy() / 5.0

        fold_ckpts.append({
            "state_dict": best_state,
            "m8": m8.squeeze(0), "s8": s8.squeeze(0),
            "m32": m32.squeeze(0), "s32": s32.squeeze(0),
            "md": md.squeeze(0), "sd": sd.squeeze(0),
            "mzs": mzs, "szs": szs,
            "val_auroc": round(best_va_auc, 5),
        })
        print(f"  [VF-Perceiver fold {fk}] room-grouped val AUROC={best_va_auc:.4f}", flush=True)

    # Platt temperature calibration on OOF logits (strictly on pretrain rooms!)
    def _nll(params):
        a, b = params
        z = np.clip(a * oof_logits + b, -30.0, 30.0)
        return float(np.mean(np.logaddexp(0.0, z) - y_pt * z))

    platt = optimize.minimize(_nll, np.array([1.0, 0.0]), method="BFGS").x
    platt_a, platt_b = float(platt[0]), float(platt[1])
    cv_auc_perceiver = _roc_auc(y_pt, oof_logits)

    def _platt_prob(z):
        return 1.0 / (1.0 + np.exp(-np.clip(platt_a * z + platt_b, -30.0, 30.0)))

    scores_by_model: Dict[str, Dict[str, np.ndarray]] = {
        "zs_qwen35_4b": {sp: p_zs[sl[sp]] for sp in splits[1:]},
        "vf_perceiver_gated": {sp: _platt_prob(eval_logits[sp]) for sp in splits[1:]},
    }

    # --- 2. Matched Single-Depth & Linear-Concat Baselines on EXACT SAME 10-room Pretrain Split ---
    lin_specs = {
        "vf_l8_only": f_l8,
        "vf_l8_dino": np.concatenate([f_l8, f_dino], axis=1),
        "vf_l32_only": f_l32,
        "vf_concat_linear": np.concatenate([f_l8, f_l32, f_dino], axis=1),
    }
    lin_cv = {}
    for mname, F_mat in lin_specs.items():
        w, b, mu, sd, bc, cv_a = _fit_cv_logreg(F_mat[sl["pretrain"]], y_pt, folds_pt)
        lin_cv[mname] = {"best_c": bc, "cv_auroc": round(cv_a, 5)}
        scores_by_model[mname] = {sp: _predict_logreg(F_mat[sl[sp]], w, b, mu, sd) for sp in splits[1:]}

    # Save pretrained 5-fold VF-Perceiver checkpoint for downstream live evaluation (PR52 / PR53)!
    crn_cal_perceiver = _calibrate_1d_youden(y_cal, scores_by_model["vf_perceiver_gated"]["crn_cal"])
    torch.save({
        "folds": fold_ckpts,
        "platt_a": platt_a,
        "platt_b": platt_b,
        "crn_cal_tau": float(crn_cal_perceiver["tau"]),
        "pretrain_rooms": man["pretrain_rooms"],
        "script_sha256": SCRIPT_SHA256,
    }, CKPT_PATH)
    print(f"[PR51] Saved pretrained 5-fold VF-Perceiver -> {CKPT_PATH} (CV={cv_auc_perceiver:.4f}, Platt=({platt_a:.3f},{platt_b:.3f}))", flush=True)

    # Summarize ALL models across ALL 3 unseen zero-shot benchmarks!
    model_summary: Dict[str, Any] = {}
    for mname, sp_sc in scores_by_model.items():
        s4_p = sp_sc["libero_4suite"]
        per_suite = {}
        for sn in ("libero_spatial", "libero_object", "libero_goal", "libero_10"):
            mk = (suite_s4 == sn)
            per_suite[sn] = round(_roc_auc(y_s4[mk], s4_p[mk]), 4)
        cal1d = _calibrate_1d_youden(y_cal, sp_sc["crn_cal"])
        tau = float(cal1d["tau"])
        tst_p = sp_sc["crn_test"]
        tst_fh = int(np.sum(tst_p[y_tst == 1] < tau))
        tst_mh = int(np.sum(tst_p[y_tst == 0] < tau))
        model_summary[mname] = {
            "pretrain_cv_auroc": round(cv_auc_perceiver, 5) if mname == "vf_perceiver_gated" else lin_cv.get(mname, {}).get("cv_auroc"),
            "fresh85_auroc": round(_roc_auc(y_f85, sp_sc["fresh85"]), 5),
            "libero_4suite_auroc": round(_roc_auc(y_s4, s4_p), 5),
            "libero_4suite_by_suite": per_suite,
            "crn_cal_1d": cal1d,
            "crn_test_auroc": round(_roc_auc(y_tst, tst_p), 5),
            "crn_test_fh": f"{tst_fh}/24",
            "crn_test_mhalt": f"{tst_mh}/12",
        }
        print(
            f"[PR51 {mname:18s}] FRESH85={model_summary[mname]['fresh85_auroc']:.4f} | "
            f"4Suite={model_summary[mname]['libero_4suite_auroc']:.4f} {per_suite} | "
            f"CRN={model_summary[mname]['crn_test_auroc']:.4f} (FH={tst_fh}/24, mHalt={tst_mh}/12)",
            flush=True,
        )

    # Gate interpretability: mean learned depth weights (L8, L32, DINO) per benchmark!
    gate_summary = {}
    for sp in splits[1:]:
        gm = eval_gates[sp].mean(axis=0)
        gate_summary[sp] = {"g_l8": round(float(gm[0]), 4), "g_l32": round(float(gm[1]), 4), "g_dino": round(float(gm[2]), 4)}
    print("[PR51] Learned depth gates (L8, L32, DINO):", gate_summary, flush=True)

    # Preregistered Family 68 (m=6, 2-sided)
    f68 = {
        "H_R51_1_fresh85_perceiver_vs_l8_dino": _cluster_boot_auroc_diff(
            y_f85, scores_by_model["vf_l8_dino"]["fresh85"], scores_by_model["vf_perceiver_gated"]["fresh85"], rm_f85, seed=5111
        ),
        "H_R51_2_fresh85_perceiver_vs_zs4b": _cluster_boot_auroc_diff(
            y_f85, scores_by_model["zs_qwen35_4b"]["fresh85"], scores_by_model["vf_perceiver_gated"]["fresh85"], rm_f85, seed=5112
        ),
        "H_R51_3_4suite_perceiver_vs_zs4b": _cluster_boot_auroc_diff(
            y_s4, scores_by_model["zs_qwen35_4b"]["libero_4suite"], scores_by_model["vf_perceiver_gated"]["libero_4suite"], cl_s4, seed=5113
        ),
        "H_R51_4_4suite_perceiver_vs_l32": _cluster_boot_auroc_diff(
            y_s4, scores_by_model["vf_l32_only"]["libero_4suite"], scores_by_model["vf_perceiver_gated"]["libero_4suite"], cl_s4, seed=5114
        ),
        "H_R51_5_crn_perceiver_vs_l32": _cluster_boot_auroc_diff(
            y_tst, scores_by_model["vf_l32_only"]["crn_test"], scores_by_model["vf_perceiver_gated"]["crn_test"],
            np.arange(len(y_tst)), seed=5115
        ),
        "H_R51_6_crn_perceiver_vs_zs4b": _cluster_boot_auroc_diff(
            y_tst, scores_by_model["zs_qwen35_4b"]["crn_test"], scores_by_model["vf_perceiver_gated"]["crn_test"],
            np.arange(len(y_tst)), seed=5116
        ),
    }
    raw_ps = [f68[k]["p_2sided"] for k in f68]
    for (k, v), hp in zip(f68.items(), _holm(raw_ps)):
        v["p_holm_family"] = round(float(hp), 6)

    # Save CRN test probs for PR53 live CRN evaluation too!
    crn_probs_out = {
        mname: {
            f"t{it['task_id']}_i{it['init_idx']}_{it['condition']}": round(float(scores_by_model[mname]["crn_test"][j]), 6)
            for j, it in enumerate(man["crn_test"])
        }
        for mname in scores_by_model
    }
    s4_probs_out = {
        mname: {
            it["sample_id"]: round(float(scores_by_model[mname]["libero_4suite"][j]), 6)
            for j, it in enumerate(man["libero_4suite"])
        }
        for mname in scores_by_model
    }

    summary = {
        "experiment": "PR51_vf_perceiver_pretrain",
        "script_sha256": SCRIPT_SHA256,
        "pretrain_rooms": man["pretrain_rooms"],
        "n_pretrain": man["n_pretrain"],
        "platt_calibration": {"a": round(platt_a, 5), "b": round(platt_b, 5)},
        "learned_depth_gates": gate_summary,
        "models": model_summary,
        "family_68_tests": f68,
        "crn_test_probs": crn_probs_out,
        "libero_4suite_probs": s4_probs_out,
        "wall_sec": round(time.time() - t0, 1),
    }
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2))
    print(f"[PR51] COMPLETE -> {SUMMARY_PATH}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["prepare_and_render", "extract_dino", "extract_qwen_and_pretrain"])
    args = ap.parse_args()
    if args.stage == "prepare_and_render":
        run_prepare_and_render()
    elif args.stage == "extract_dino":
        run_extract_dino()
    else:
        run_extract_qwen_and_pretrain()
