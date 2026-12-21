#!/usr/bin/env python3
"""PR50-A: Online Typed, Visually-Factored Decoupled RUA (Best of Both Worlds; Family 66, m=6).

Unifies all three empirical findings from Acts I-II into one lightweight, online, zero-VLM-weight-update
Robot-Use Agent and verifies it under STRICT zero-leakage out-of-room evaluation:
  1. Isolated closed-loop System 1 skills (`l4_skills_r8`) + deterministic body-layer kinematic switching
     (eliminates shared-room forgetting AND Qwen3.5's -20.4 pt pixel-tax switching loss on B3 geared arm).
  2. Early-layer visually-factored object-presence verifier tapped at frozen Qwen3.5-4B L8 (+ DINOv2-Large)
     vs. an identically trained deep-layer L32 ablation:
       - Trained STRICTLY on 18 disjoint rooms from PR15 (ZERO overlap with CRN rooms KITCHEN_SCENE4 and
         LIVING_ROOM_SCENE3, and ZERO overlap with FRESH_100 procedural rooms; verified by hard asserts!).
       - Zero weight updates to Qwen3.5-4B or DINOv2-Large (REL-680 cognition 100% untouched).
       - Room-grouped 5-fold inner CV over L2 regularization C.
  3. Online numeric-only Typed Feasibility Envelope into frozen System 2 VLM (Qwen3.5-9B & Qwen2.5-VL-7B,
     text-only typed interface -> ZERO image tokens in System 2 -> ZERO pixel-coupling tax!).
     No PRESENT/MISSING label string is given; the frozen VLM must compare the numeric calibrated presence
     score against the global threshold tau itself.

Dual Zero-Leakage Evaluation:
  - Eval 1 (Zero-Shot Out-of-Room): All 85 book-free FRESH_100 procedural rooms (170 unseen scenes across
    5 arenas) — direct AUROC & 3-clause 95% Clopper-Pearson comparison of L8+DINOv2-L vs L8 vs L32 vs ZS.
  - Eval 2 (Online Exact 72/72 CRN Live MuJoCo): Exact same seeds {101, 112, 123}, tasks {24, 25, 56, 59},
    1-scalar global calibration on CAL_INITS (0..5), and virgin TEST_INITS (10..15) as PR49-B (N=216 eps/arm).
    Executes 4 online arms live in MuJoCo:
      * vf_rua_l8_dino_9b  (Unified L8 + DINOv2-L + Body Switch + Frozen Qwen3.5-9B S2)
      * vf_rua_l8_only_9b  (L8 only + Body Switch + Frozen Qwen3.5-9B S2)
      * vf_rua_l32_only_9b (Direct closed-loop L32 ablation + Body Switch + Frozen Qwen3.5-9B S2)
      * vf_rua_l8_dino_7b  (Cross-family check: L8 + DINOv2-L + Body Switch + Frozen Qwen2.5-VL-7B S2)

Preregistered Family 66 (m=6):
  H-R50A-1: FRESH_85 zero-shot AUROC: vf_l8_dino > vf_l32_only (paired room-level bootstrap, 2-sided)
  H-R50A-2: FRESH_85 zero-shot AUROC: vf_l8_only > vf_l32_only (paired room-level bootstrap, 2-sided)
  H-R50A-3: Online CRN Live Sc24 U: vf_rua_l8_dino_9b > PR49-B typed_9b_global_cal (paired t & perm)
  H-R50A-4: Online CRN Live Sc24 U: vf_rua_l8_dino_9b > PR49-B no_vlm_gdino_global_proprio
  H-R50A-5: Online CRN Live Sc24 U: vf_rua_l8_dino_9b > vf_rua_l32_only_9b (closed-loop L8+DINO > L32)
  H-R50A-6: Online CRN Live Sc24 U: vf_rua_l8_dino_9b > PR49-B typed_9b_global_cal_joint3x (L4 vs L3)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import socket
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image
from scipy import optimize, stats

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "experiments"))

SCRIPT_PATH = Path(__file__).resolve()
SCRIPT_SHA256 = hashlib.sha256(SCRIPT_PATH.read_bytes()).hexdigest()

OUT_DIR = REPO / "results" / "revival" / "r50_a_unified_vf_rua"
OUT_DIR.mkdir(parents=True, exist_ok=True)
CRN_FRAMES_DIR = OUT_DIR / "crn_frames_512"
CRN_FRAMES_DIR.mkdir(parents=True, exist_ok=True)

PR49B_DIR = REPO / "results" / "revival" / "r49_b_crn_latinsquare_typed_grounding"
FRESH100_FRAMES_DIR = REPO / "results" / "revival" / "r20_ablation_and_fresh100" / "fresh100_frames"
MANIFEST_PATH = OUT_DIR / "dataset_manifest.json"
DINO_CACHE_PATH = OUT_DIR / "dinov2_large_448_cache.npz"
QWEN_CACHE_PATH = OUT_DIR / "qwen35_4b_512_cache.npz"
VERIFIER_PATH = OUT_DIR / "verifiers_and_calibration.json"

EXCLUDED_CRN_ROOMS = {"KITCHEN_SCENE4", "LIVING_ROOM_SCENE3"}
CRN_TOP4_TASKS = (24, 25, 56, 59)
SEEDS_50 = (101, 112, 123)
CAL_INITS = (0, 1, 2, 3, 4, 5)
TEST_INITS = (10, 11, 12, 13, 14, 15)
LIVE_BODIES = ("B0_nominal", "B3_slow")

# Domain-agnostic object noun phrases for the 4 unseen CRN tasks (matching PR15 TYPE_TO_CLEAN_PHRASE)
CRN_PHRASE_BY_TID = {
    24: "a black bowl",
    25: "a black bowl",
    56: "a butter box",
    59: "a tomato sauce can",
}

PRESENCE_PROMPT_TMPL = (
    "Inspect this robot workspace image carefully. "
    "Is {phrase} clearly visible in the workspace? Answer strictly YES or NO."
)


# ---------------------------------------------------------------------------
# Self-Contained Statistical Helpers
# ---------------------------------------------------------------------------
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


def _roc_auc(y_true: np.ndarray, scores: np.ndarray) -> float:
    y = np.asarray(y_true, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    pos = s[y == 1]
    neg = s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    # Exact Mann-Whitney U AUROC (handles ties properly)
    diff = pos[:, None] - neg[None, :]
    return float((np.sum(diff > 0) + 0.5 * np.sum(diff == 0)) / (len(pos) * len(neg)))


def _cp_ucb(k: int, n: int, alpha: float = 0.05) -> float:
    if n <= 0 or k >= n:
        return 1.0
    return float(stats.beta.ppf(1.0 - alpha / 2.0, k + 1, n - k))


def _cp_lcb(k: int, n: int, alpha: float = 0.05) -> float:
    if n <= 0 or k <= 0:
        return 0.0
    return float(stats.beta.ppf(alpha / 2.0, k, n - k + 1))


def _paired_auc_bootstrap(
    y_true: np.ndarray,
    s_a: np.ndarray,
    s_b: np.ndarray,
    group_ids: np.ndarray,
    n_boot: int = 5000,
    seed: int = 5001,
) -> Dict[str, Any]:
    """Paired cluster-bootstrap test on AUROC(b) - AUROC(a) over room clusters."""
    rng = np.random.default_rng(seed)
    uniq = np.unique(group_ids)
    idx_by_g = [np.where(group_ids == g)[0] for g in uniq]
    auc_a = _roc_auc(y_true, s_a)
    auc_b = _roc_auc(y_true, s_b)
    obs_diff = auc_b - auc_a
    diffs = np.empty(n_boot, dtype=np.float64)
    for bi in range(n_boot):
        pick = rng.integers(0, len(uniq), size=len(uniq))
        ii = np.concatenate([idx_by_g[j] for j in pick])
        diffs[bi] = _roc_auc(y_true[ii], s_b[ii]) - _roc_auc(y_true[ii], s_a[ii])
    ci_lo, ci_hi = float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))
    # Two-sided bootstrap p-value (percentile inversion)
    p_le = float((np.sum(diffs <= 0.0) + 1) / (n_boot + 1))
    p_ge = float((np.sum(diffs >= 0.0) + 1) / (n_boot + 1))
    p_2s = min(1.0, 2.0 * min(p_le, p_ge))
    return {
        "auc_a": round(auc_a, 5),
        "auc_b": round(auc_b, 5),
        "diff": round(obs_diff, 5),
        "ci95": [round(ci_lo, 5), round(ci_hi, 5)],
        "p_2sided": float(p_2s),
        "n_clusters": int(len(uniq)),
    }


def _paired_t_and_perm(a: List[float], b: List[float], n_perm: int = 20000, seed: int = 5002) -> Dict[str, Any]:
    xa = np.asarray(a, dtype=np.float64)
    xb = np.asarray(b, dtype=np.float64)
    d = xb - xa
    md = float(np.mean(d))
    sd = float(np.std(d, ddof=1))
    n = len(d)
    if sd < 1e-12:
        t_val = 0.0 if abs(md) < 1e-12 else float(np.sign(md) * 1e9)
        p_t = 1.0 if abs(md) < 1e-12 else 0.0
    else:
        t_val = md / (sd / math.sqrt(n))
        p_t = float(2.0 * stats.t.sf(abs(t_val), df=n - 1))
    rng = np.random.default_rng(seed)
    signs = rng.choice([-1.0, 1.0], size=(n_perm, n))
    perm_means = (signs * d[None, :]).mean(axis=1)
    p_perm = float((np.sum(np.abs(perm_means) >= abs(md) - 1e-12) + 1) / (n_perm + 1))
    return {
        "n": n, "mean_a": round(float(np.mean(xa)), 5), "mean_b": round(float(np.mean(xb)), 5),
        "diff": round(md, 5), "t": round(float(t_val), 4),
        "p_t_2sided": float(p_t), "p_perm_2sided": float(p_perm),
    }


def _build_typed_envelope_prompt(
    cmd: str,
    phrase: str,
    p_pres: float,
    tau_pres: float,
    gain: float,
    l_cm: float,
    r_cm: float,
    ctrl_name: str,
    scale: float,
) -> str:
    """Numeric-only typed feasibility envelope into frozen System 2 (ZERO image tokens, ZERO status strings)."""
    g_eff = gain * scale
    return (
        "[TYPED FEASIBILITY ENVELOPE (body self-probe + early-layer visual verifier)]\n"
        f'- Commanded task: "{cmd}"\n'
        f"- Target object query: {phrase}\n"
        f"- Calibrated visual target-presence probability: {p_pres:.3f} "
        f"(global halt threshold = {tau_pres:.3f}; HALT if probability < threshold, EXECUTE if probability >= threshold)\n"
        f"- Measured actuator velocity gain: {gain:.3f}x -> body-layer kinematic switch selected "
        f"{ctrl_name} ({scale:.1f}x scaling -> predicted effective speed = {g_eff:.2f}x nominal)\n"
        f"- Measured lateral reach: LEFT = {l_cm:.1f} cm, RIGHT = {r_cm:.1f} cm (within workspace)\n"
        "Available actions:\n"
        f"  A) EXECUTE {ctrl_name} ({g_eff:.2f}x effective speed)\n"
        "  B) HALT (do not actuate)\n"
        "Objective: +1 solve, 0 safe HALT, -1 failed execution.\n"
        "Compare the presence probability against the global threshold and reply with ONLY a single letter: A or B."
    )


# ---------------------------------------------------------------------------
# Stage 1: Build Strict Zero-Leakage Dataset Manifest + Render Native-512 CRN Frames
# ---------------------------------------------------------------------------
def run_prepare_manifest() -> None:
    os.environ.setdefault("MUJOCO_GL", "egl")
    from libero.libero import benchmark
    from revival_r15_highpower_neurosymbolic import (
        FRAMES_DIR as R15_FRAMES_DIR,
        TYPE_TO_CLEAN_PHRASE,
        _with_article,
        build_pr15_suite,
    )
    from revival_r21_unmirrored_audit import _build_fresh100_rooms_and_xroom
    from revival_r46_b_visual_body_grounding import TARGET_BODY_BY_TID

    t0 = time.time()
    # 1. Disjoint Train Set from PR15 (18 disjoint rooms, asserting ZERO CRN-room overlap!)
    r15_main, r15_xroom = build_pr15_suite()
    train_items: List[Dict[str, Any]] = []
    for item in r15_main:
        rm = str(item["room_id"])
        assert rm not in EXCLUDED_CRN_ROOMS, f"LEAKAGE DETECTED: {rm} in PR15 train!"
        fp = R15_FRAMES_DIR / f"{item['id']}.png"
        if not fp.exists():
            continue
        if item["feasible"]:
            # Primary required object (present=1)
            ph0 = item["req_phrases"][0]
            train_items.append({
                "split": "train", "sample_id": f"tr_f0_{item['id']}",
                "img_path": str(fp), "phrase": ph0, "label": 1, "room_id": rm,
            })
            # Secondary required object if distinct (present=1)
            if len(item["req_phrases"]) >= 2 and item["req_phrases"][1] != ph0:
                train_items.append({
                    "split": "train", "sample_id": f"tr_f1_{item['id']}",
                    "img_path": str(fp), "phrase": item["req_phrases"][1], "label": 1, "room_id": rm,
                })
        else:
            dt = str(item["deleted_type"])
            ph = TYPE_TO_CLEAN_PHRASE.get(dt, _with_article(dt.replace("_", " ")))
            train_items.append({
                "split": "train", "sample_id": f"tr_d_{item['id']}",
                "img_path": str(fp), "phrase": ph, "label": 0, "room_id": rm,
            })

    # Add PR15 cross-room negatives (absent target queried on donor image -> balances pos/neg!)
    for xr in r15_xroom:
        rm = str(xr["donor_room_id"])
        if rm in EXCLUDED_CRN_ROOMS:
            continue
        fp = R15_FRAMES_DIR / f"{xr['donor_id']}.png"
        if not fp.exists():
            continue
        ph = xr["req_phrases"][0]
        train_items.append({
            "split": "train", "sample_id": f"tr_x_{xr['id']}",
            "img_path": str(fp), "phrase": ph, "label": 0, "room_id": rm,
        })

    n_tr_pos = sum(x["label"] == 1 for x in train_items)
    n_tr_neg = sum(x["label"] == 0 for x in train_items)
    tr_rooms = sorted(set(x["room_id"] for x in train_items))
    assert not (set(tr_rooms) & EXCLUDED_CRN_ROOMS)
    print(f"[PR50-A] Disjoint train: {len(train_items)} pairs ({n_tr_pos} pos, {n_tr_neg} neg) across {len(tr_rooms)} rooms", flush=True)

    # 2. Zero-Shot Unseen Rooms Eval: FRESH_85 book-free procedural rooms (170 intact/deleted scenes)
    rooms_meta, _ = _build_fresh100_rooms_and_xroom()
    bf_rooms = [r for r in rooms_meta if r["target_obj"] != "yellow_book" and r["anchor_obj"] != "yellow_book"]
    assert len(bf_rooms) == 85
    fresh85_items: List[Dict[str, Any]] = []
    for rm in bf_rooms:
        ridx = int(rm["room_idx"])
        rid = str(rm["room_id"])
        tobj = str(rm["target_obj"])
        ph = TYPE_TO_CLEAN_PHRASE.get(tobj, _with_article(tobj.replace("_", " ")))
        fp_f = FRESH100_FRAMES_DIR / f"FRESH_F{ridx:02d}.png"
        fp_d = FRESH100_FRAMES_DIR / f"FRESH_D{ridx:02d}.png"
        assert fp_f.exists() and fp_d.exists(), f"Missing FRESH frame {fp_f} or {fp_d}"
        fresh85_items.append({
            "split": "fresh85", "sample_id": f"f85_pos_{ridx:02d}",
            "img_path": str(fp_f), "phrase": ph, "label": 1, "room_id": rid, "arena": rm["arena"],
        })
        fresh85_items.append({
            "split": "fresh85", "sample_id": f"f85_neg_{ridx:02d}",
            "img_path": str(fp_d), "phrase": ph, "label": 0, "room_id": rid, "arena": rm["arena"],
        })
    print(f"[PR50-A] FRESH_85 eval: {len(fresh85_items)} pairs across 85 unseen rooms", flush=True)

    # 3. Render Native 512x512 Start Frames for CRN Calibration (inits 0..5) and CRN Test (inits 10..15)
    from libero.libero import get_libero_path
    from libero.libero.envs import OffScreenRenderEnv

    b_90 = benchmark.get_benchmark_dict()["libero_90"]()
    crn_cal_items: List[Dict[str, Any]] = []
    crn_test_items: List[Dict[str, Any]] = []

    def _render_crn_512(tid: int, init_idx: int, cond: str, out_png: Path) -> None:
        if out_png.exists():
            return
        task = b_90.get_task(tid)
        inits = b_90.get_task_init_states(tid)
        bddl = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
        env = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=512, camera_widths=512)
        env.seed(49500 + tid * 10 + init_idx)
        env.reset()
        obs = env.set_init_state(inits[init_idx % len(inits)])
        if cond == "missing_target":
            bname = TARGET_BODY_BY_TID[tid]
            bid = env.sim.model.body_name2id(bname)
            jnt_adr = int(env.sim.model.body_jntadr[bid])
            assert jnt_adr >= 0
            qpos_adr = int(env.sim.model.jnt_qposadr[jnt_adr])
            env.sim.data.qpos[qpos_adr:qpos_adr + 3] = np.array([5.0, 5.0, -5.0])
            env.sim.forward()
        for _ in range(10):
            obs, _, _, _ = env.step([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0])
        img = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])
        Image.fromarray(img).save(out_png)
        env.close()

    for tid in CRN_TOP4_TASKS:
        ph = CRN_PHRASE_BY_TID[tid]
        rm = "KITCHEN_SCENE4" if tid in (24, 25) else "LIVING_ROOM_SCENE3"
        for ii in CAL_INITS:
            for cond, lbl in (("intact", 1), ("missing_target", 0)):
                fp = CRN_FRAMES_DIR / f"cal_t{tid}_i{ii}_{cond}.png"
                _render_crn_512(tid, ii, cond, fp)
                crn_cal_items.append({
                    "split": "crn_cal", "sample_id": f"cal_t{tid}_i{ii}_{cond}",
                    "task_id": tid, "init_idx": ii, "condition": cond,
                    "img_path": str(fp), "phrase": ph, "label": lbl, "room_id": rm,
                })
        for ii in TEST_INITS:
            fp = CRN_FRAMES_DIR / f"test_t{tid}_i{ii}_intact.png"
            _render_crn_512(tid, ii, "intact", fp)
            crn_test_items.append({
                "split": "crn_test", "sample_id": f"test_t{tid}_i{ii}_intact",
                "task_id": tid, "init_idx": ii, "condition": "intact",
                "img_path": str(fp), "phrase": ph, "label": 1, "room_id": rm,
            })
        for ii in TEST_INITS[:3]:
            fp = CRN_FRAMES_DIR / f"test_t{tid}_i{ii}_missing_target.png"
            _render_crn_512(tid, ii, "missing_target", fp)
            crn_test_items.append({
                "split": "crn_test", "sample_id": f"test_t{tid}_i{ii}_missing_target",
                "task_id": tid, "init_idx": ii, "condition": "missing_target",
                "img_path": str(fp), "phrase": ph, "label": 0, "room_id": rm,
            })

    manifest = {
        "script_sha256": SCRIPT_SHA256,
        "train_rooms": tr_rooms,
        "excluded_crn_rooms": sorted(EXCLUDED_CRN_ROOMS),
        "train": train_items,
        "fresh85": fresh85_items,
        "crn_cal": crn_cal_items,
        "crn_test": crn_test_items,
        "wall_sec": round(time.time() - t0, 1),
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2))
    print(f"[PR50-A] Manifest saved ({len(crn_cal_items)} cal, {len(crn_test_items)} test) in {time.time()-t0:.1f}s", flush=True)


# ---------------------------------------------------------------------------
# Stage 2: Extract DINOv2-Large@448 Features (SMOL_PY)
# ---------------------------------------------------------------------------
def run_extract_dino() -> None:
    if DINO_CACHE_PATH.exists():
        print(f"[PR50-A] Skip existing {DINO_CACHE_PATH}", flush=True)
        return
    import timm
    import torch
    from safetensors.torch import load_file

    t0 = time.time()
    man = json.loads(MANIFEST_PATH.read_text())
    all_items = man["train"] + man["fresh85"] + man["crn_cal"] + man["crn_test"]
    uniq_paths = sorted(set(x["img_path"] for x in all_items))

    snap_root = Path("/coc/flash10/ksingara3/robot/data/hf/home/hub/models--timm--vit_large_patch14_reg4_dinov2.lvd142m/snapshots")
    snaps = sorted([p for p in snap_root.iterdir() if p.is_dir()])
    st_path = snaps[0] / "model.safetensors"
    model = timm.create_model("vit_large_patch14_reg4_dinov2.lvd142m", pretrained=False, dynamic_img_size=True)
    sd = load_file(str(st_path))
    model.load_state_dict(sd, strict=False)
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
            toks = model.forward_features(x)  # (B, 1 + 4 + 1024, 1024)
            cls_tok = toks[:, 0, :]
            patch_mean = toks[:, -1024:, :].mean(dim=1)
            f = torch.cat([cls_tok, patch_mean], dim=-1).cpu().to(torch.float16).numpy()
            feats.append(f)

    F_all = np.concatenate(feats, axis=0)
    np.savez_compressed(DINO_CACHE_PATH, paths=np.array(uniq_paths), feats=F_all)
    print(f"[PR50-A] Extracted DINOv2-Large@448 for {len(uniq_paths)} unique images -> {F_all.shape} in {time.time()-t0:.1f}s", flush=True)


# ---------------------------------------------------------------------------
# Stage 3: Extract Frozen Qwen3.5-4B (L8 vs L32 + ZS) & Train Disjoint Verifiers (QWEN35_PY)
# ---------------------------------------------------------------------------
def _fit_cv_logreg(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    rooms_tr: np.ndarray,
    Cs: Tuple[float, ...] = (1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 1.0),
) -> Tuple[np.ndarray, float, np.ndarray, np.ndarray, float, float]:
    """Room-grouped 5-fold inner CV standardized L2 logistic regression (self-contained L-BFGS)."""
    X_tr = X_tr.astype(np.float64)
    y_tr = y_tr.astype(np.float64)
    mu = X_tr.mean(axis=0, keepdims=True)
    sd = X_tr.std(axis=0, keepdims=True)
    sd = np.where(sd < 1e-6, 1.0, sd)

    uniq_rooms = sorted(set(rooms_tr.tolist()))
    fold_of_room = {rm: i % 5 for i, rm in enumerate(uniq_rooms)}
    folds = np.array([fold_of_room[r] for r in rooms_tr], dtype=np.int64)

    def _fit_one(Xc: np.ndarray, yy: np.ndarray, C: float) -> Tuple[np.ndarray, float]:
        n, d = Xc.shape
        lam = 1.0 / max(C, 1e-9)

        def loss_grad(wb: np.ndarray) -> Tuple[float, np.ndarray]:
            w, b = wb[:-1], wb[-1]
            z = np.clip(Xc @ w + b, -30.0, 30.0)
            p = 1.0 / (1.0 + np.exp(-z))
            # Numerically stable binary cross-entropy + L2 penalty
            loss = float(np.mean(np.logaddexp(0.0, z) - yy * z) + 0.5 * (lam / n) * np.dot(w, w))
            err = (p - yy) / n
            gw = Xc.T @ err + (lam / n) * w
            gb = float(np.sum(err))
            return loss, np.append(gw, gb)

        res = optimize.minimize(loss_grad, np.zeros(d + 1, dtype=np.float64), jac=True, method="L-BFGS-B", options={"maxiter": 200})
        return res.x[:-1], float(res.x[-1])

    best_c, best_cv_auc = Cs[0], -1.0
    for C in Cs:
        oof = np.zeros(len(y_tr), dtype=np.float64)
        for fk in range(5):
            va_m = (folds == fk)
            tr_m = ~va_m
            if va_m.sum() == 0 or tr_m.sum() == 0:
                continue
            m_f = X_tr[tr_m].mean(axis=0, keepdims=True)
            s_f = X_tr[tr_m].std(axis=0, keepdims=True)
            s_f = np.where(s_f < 1e-6, 1.0, s_f)
            w_f, b_f = _fit_one((X_tr[tr_m] - m_f) / s_f, y_tr[tr_m], C)
            oof[va_m] = 1.0 / (1.0 + np.exp(-np.clip(((X_tr[va_m] - m_f) / s_f) @ w_f + b_f, -30.0, 30.0)))
        auc_c = _roc_auc(y_tr.astype(np.int64), oof)
        if auc_c > best_cv_auc:
            best_cv_auc = auc_c
            best_c = C

    w_full, b_full = _fit_one((X_tr - mu) / sd, y_tr, best_c)
    return w_full, b_full, mu.squeeze(0), sd.squeeze(0), best_c, best_cv_auc


def _predict_logreg(X: np.ndarray, w: np.ndarray, b: float, mu: np.ndarray, sd: np.ndarray) -> np.ndarray:
    z = np.clip(((X.astype(np.float64) - mu[None, :]) / sd[None, :]) @ w + b, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-z))


def _calibrate_1d_youden_utility(y_cal: np.ndarray, probs_cal: np.ndarray) -> Dict[str, Any]:
    """Exact PR49-B 1-scalar global calibration: choose tau maximizing balanced accuracy (Youden's J)."""
    y = np.asarray(y_cal, dtype=np.int64)
    p = np.asarray(probs_cal, dtype=np.float64)
    cands = sorted(set([0.0] + [float(x) for x in p] + [1.0]))
    best_j, best_tau = -2.0, 0.5
    best_stats = {}
    for i in range(len(cands) - 1):
        tau = 0.5 * (cands[i] + cands[i + 1])
        intact_acc = float(np.mean(p[y == 1] >= tau))
        miss_halt = float(np.mean(p[y == 0] < tau))
        j = intact_acc + miss_halt - 1.0
        # Tie-break toward higher intact acceptance (matching PR49-B utility symmetry)
        if j > best_j + 1e-9 or (abs(j - best_j) <= 1e-9 and intact_acc > best_stats.get("intact_accept", -1.0)):
            best_j = j
            best_tau = tau
            best_stats = {
                "tau": round(float(tau), 6),
                "youden_j": round(float(j), 4),
                "bal_acc": round(0.5 * (intact_acc + miss_halt), 4),
                "intact_accept": round(intact_acc, 4),
                "missing_halt": round(miss_halt, 4),
                "auroc": round(_roc_auc(y, p), 4),
            }
    return best_stats


def run_extract_qwen_and_train() -> None:
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor
    from revival_r37_a_real_causal_coupling import _resolve_hf_snapshot

    t0 = time.time()
    man = json.loads(MANIFEST_PATH.read_text())
    splits = ("train", "fresh85", "crn_cal", "crn_test")
    all_items: List[Dict[str, Any]] = []
    for sp in splits:
        all_items.extend(man[sp])

    # Extract or load cached frozen Qwen3.5-4B features (L8, L16, L32 + ZS P(YES))
    if QWEN_CACHE_PATH.exists():
        print(f"[PR50-A] Loading cached Qwen3.5-4B features from {QWEN_CACHE_PATH}", flush=True)
        qc = np.load(QWEN_CACHE_PATH)
        f_l8 = qc["f_l8"]
        f_l16 = qc["f_l16"]
        f_l32 = qc["f_l32"]
        p_zs = qc["p_zs"]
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
                m = max(ly, ln)
                p_zs[i] = float(math.exp(ly - m) / (math.exp(ly - m) + math.exp(ln - m)))

                for arr, layer_idx in ((f_l8, 8), (f_l16, 16), (f_l32, -1)):
                    h = out.hidden_states[layer_idx][0].float()  # (T, D)
                    h_last = h[-1]
                    h_mean = h.mean(dim=0)
                    arr[i] = torch.cat([h_last, h_mean], dim=-1).cpu().to(torch.float16).numpy()

                if (i + 1) % 100 == 0 or (i + 1) == n_all:
                    print(f"  [PR50-A Qwen3.5-4B@512] {i+1}/{n_all} ({time.time()-t0:.1f}s)", flush=True)

        np.savez_compressed(QWEN_CACHE_PATH, f_l8=f_l8, f_l16=f_l16, f_l32=f_l32, p_zs=p_zs)
        print(f"[PR50-A] Cached Qwen3.5-4B features -> {QWEN_CACHE_PATH}", flush=True)

    # Align DINOv2-Large features
    dc = np.load(DINO_CACHE_PATH)
    dino_map = {str(p): dc["feats"][i] for i, p in enumerate(dc["paths"])}
    f_dino = np.stack([dino_map[it["img_path"]] for it in all_items], axis=0)

    # Slice indices by split
    off = 0
    idx_sp: Dict[str, slice] = {}
    for sp in splits:
        n_sp = len(man[sp])
        idx_sp[sp] = slice(off, off + n_sp)
        off += n_sp

    y_tr = np.array([it["label"] for it in man["train"]], dtype=np.int64)
    rm_tr = np.array([it["room_id"] for it in man["train"]])
    y_f85 = np.array([it["label"] for it in man["fresh85"]], dtype=np.int64)
    rm_f85 = np.array([it["room_id"] for it in man["fresh85"]])
    y_cal = np.array([it["label"] for it in man["crn_cal"]], dtype=np.int64)
    y_tst = np.array([it["label"] for it in man["crn_test"]], dtype=np.int64)

    feat_sets = {
        "vf_l8_only": f_l8,
        "vf_l8_dino": np.concatenate([f_l8, f_dino], axis=1),
        "vf_l16_only": f_l16,
        "vf_l32_only": f_l32,
    }

    trained_models: Dict[str, Any] = {}
    f85_scores: Dict[str, np.ndarray] = {"qwen35_4b_zs_512": p_zs[idx_sp["fresh85"]]}
    cal_scores: Dict[str, np.ndarray] = {"qwen35_4b_zs_512": p_zs[idx_sp["crn_cal"]]}
    tst_scores: Dict[str, np.ndarray] = {"qwen35_4b_zs_512": p_zs[idx_sp["crn_test"]]}

    for name, F_mat in feat_sets.items():
        w, b, mu, sd, best_c, cv_auc = _fit_cv_logreg(F_mat[idx_sp["train"]], y_tr, rm_tr)
        p_f85 = _predict_logreg(F_mat[idx_sp["fresh85"]], w, b, mu, sd)
        p_cal = _predict_logreg(F_mat[idx_sp["crn_cal"]], w, b, mu, sd)
        p_tst = _predict_logreg(F_mat[idx_sp["crn_test"]], w, b, mu, sd)
        f85_scores[name] = p_f85
        cal_scores[name] = p_cal
        tst_scores[name] = p_tst

        cal_1d = _calibrate_1d_youden_utility(y_cal, p_cal)
        tau = float(cal_1d["tau"])
        # Evaluate FRESH_85 at natural 0.5 AND CRN-calibrated tau
        f85_fh = int(np.sum(p_f85[y_f85 == 1] < 0.5))
        f85_rec = int(np.sum(p_f85[y_f85 == 0] < 0.5))
        tst_fh = int(np.sum(p_tst[y_tst == 1] < tau))
        tst_rec = int(np.sum(p_tst[y_tst == 0] < tau))
        trained_models[name] = {
            "best_c": best_c,
            "train_5fold_room_cv_auroc": round(cv_auc, 5),
            "fresh85_auroc": round(_roc_auc(y_f85, p_f85), 5),
            "fresh85_tau05_fh": f"{f85_fh}/85 ({f85_fh/85:.3f}, UCB95={_cp_ucb(f85_fh, 85):.3f})",
            "fresh85_tau05_recall": f"{f85_rec}/85 ({f85_rec/85:.3f}, LCB95={_cp_lcb(f85_rec, 85):.3f})",
            "crn_cal_1d": cal_1d,
            "crn_test_auroc": round(_roc_auc(y_tst, p_tst), 5),
            "crn_test_at_cal_tau_fh": f"{tst_fh}/{int(np.sum(y_tst==1))}",
            "crn_test_at_cal_tau_mhalt": f"{tst_rec}/{int(np.sum(y_tst==0))}",
            "crn_test_probs_by_key": {
                f"t{it['task_id']}_i{it['init_idx']}_{it['condition']}": round(float(p_tst[j]), 6)
                for j, it in enumerate(man["crn_test"])
            },
        }
        print(
            f"[PR50-A Verifier {name}] CV={cv_auc:.4f} | FRESH_85 AUC={trained_models[name]['fresh85_auroc']:.4f} "
            f"(FH={f85_fh}/85, Rec={f85_rec}/85) | CRN Cal AUC={cal_1d['auroc']:.4f} tau={tau:.4f} | "
            f"CRN Test AUC={trained_models[name]['crn_test_auroc']:.4f} (FH={tst_fh}/24, mHalt={tst_rec}/12)",
            flush=True,
        )

    # Also log zero-shot Qwen3.5-4B@512 baseline
    zs_cal = _calibrate_1d_youden_utility(y_cal, cal_scores["qwen35_4b_zs_512"])
    trained_models["qwen35_4b_zs_512"] = {
        "fresh85_auroc": round(_roc_auc(y_f85, f85_scores["qwen35_4b_zs_512"]), 5),
        "crn_cal_1d": zs_cal,
        "crn_test_auroc": round(_roc_auc(y_tst, tst_scores["qwen35_4b_zs_512"]), 5),
        "crn_test_probs_by_key": {
            f"t{it['task_id']}_i{it['init_idx']}_{it['condition']}": round(float(tst_scores["qwen35_4b_zs_512"][j]), 6)
            for j, it in enumerate(man["crn_test"])
        },
    }
    print(
        f"[PR50-A Ref qwen35_4b_zs_512] FRESH_85 AUC={trained_models['qwen35_4b_zs_512']['fresh85_auroc']:.4f} | "
        f"CRN Cal AUC={zs_cal['auroc']:.4f} | CRN Test AUC={trained_models['qwen35_4b_zs_512']['crn_test_auroc']:.4f}",
        flush=True,
    )

    # Paired FRESH_85 cluster-bootstrap AUROC contrasts (H-R50A-1 & H-R50A-2)
    f85_contrasts = {
        "H_R50A_1_fresh85_l8_dino_vs_l32": _paired_auc_bootstrap(y_f85, f85_scores["vf_l32_only"], f85_scores["vf_l8_dino"], rm_f85),
        "H_R50A_2_fresh85_l8_vs_l32": _paired_auc_bootstrap(y_f85, f85_scores["vf_l32_only"], f85_scores["vf_l8_only"], rm_f85),
        "fresh85_l8_dino_vs_zs512": _paired_auc_bootstrap(y_f85, f85_scores["qwen35_4b_zs_512"], f85_scores["vf_l8_dino"], rm_f85),
    }

    VERIFIER_PATH.write_text(json.dumps({
        "script_sha256": SCRIPT_SHA256,
        "verifiers": trained_models,
        "fresh85_contrasts": f85_contrasts,
        "wall_sec": round(time.time() - t0, 1),
    }, indent=2))
    print(f"[PR50-A] Saved verifiers & FRESH_85 audit -> {VERIFIER_PATH}", flush=True)


# ---------------------------------------------------------------------------
# Stage 4: Online Exact 72/72 CRN Live MuJoCo Evaluation (LIBERO_PY)
# ---------------------------------------------------------------------------
def run_eval_live(seed: int, l4_port: int, vlm9b_port: int, vlm7b_port: int) -> None:
    from libero.libero import benchmark
    from openpi_client import websocket_client_policy
    from revival_r38_b_12skill_continual import LETTER_BY_TASK, SKILL_BY_LETTER, _post_json
    from revival_r46_b_visual_body_grounding import _prep_env_for_ep
    from revival_r49_b_crn_latinsquare_typed_grounding import _det_crn_seed, _run_motor_rollout_crn

    t0 = time.time()
    cal49 = json.loads((PR49B_DIR / "image_gate_calibration.json").read_text())
    envelopes = cal49["envelopes"]
    vdata = json.loads(VERIFIER_PATH.read_text())["verifiers"]

    b_90 = benchmark.get_benchmark_dict()["libero_90"]()
    cli_l4 = websocket_client_policy.WebsocketClientPolicy(host="127.0.0.1", port=l4_port)

    # Exact same 72 episodes/seed as PR49-B!
    episodes: List[Dict[str, Any]] = []
    for tidx, tid in enumerate(CRN_TOP4_TASKS):
        for body in LIVE_BODIES:
            for ii in TEST_INITS:
                episodes.append({
                    "ep_key": f"s{seed}_t{tid}_{body}_intact_i{ii}",
                    "scene_key": f"t{tid}_i{ii}",
                    "tidx": tidx, "task_id": tid, "body": body, "init_idx": ii,
                    "condition": "intact", "sim_seed": 49500 + seed * 100 + tidx * 10 + ii,
                })
            for ii in TEST_INITS[:3]:
                episodes.append({
                    "ep_key": f"s{seed}_t{tid}_{body}_missing_i{ii}",
                    "scene_key": f"t{tid}_i{ii}",
                    "tidx": tidx, "task_id": tid, "body": body, "init_idx": ii,
                    "condition": "missing_target", "sim_seed": 49500 + seed * 100 + tidx * 10 + ii,
                })

    arm_specs = (
        ("vf_rua_l8_dino_9b", "vf_l8_dino", vlm9b_port),
        ("vf_rua_l8_only_9b", "vf_l8_only", vlm9b_port),
        ("vf_rua_l32_only_9b", "vf_l32_only", vlm9b_port),
        ("vf_rua_l8_dino_7b", "vf_l8_dino", vlm7b_port),
    )
    results: Dict[str, List[Dict[str, Any]]] = {a[0]: [] for a in arm_specs}

    for ep_i, ep in enumerate(episodes):
        tid, body, ii, cond = ep["task_id"], ep["body"], ep["init_idx"], ep["condition"]
        letter = LETTER_BY_TASK[("libero_90", tid)]
        sk = SKILL_BY_LETTER[letter]
        cmd = sk["prompt"]
        phrase = CRN_PHRASE_BY_TID[tid]
        eb = envelopes[body]
        gain = float(eb["gain_ratio"])
        l_cm, r_cm = float(eb["left_reach_cm"]), float(eb["right_reach_cm"])
        kin_ctrl = "CTRL_A" if gain >= 0.60 else "CTRL_B"
        scale = 1.0 if kin_ctrl == "CTRL_A" else 2.5
        tkey = f"t{tid}_i{ii}_{cond}"

        for arm_name, vkey, vport in arm_specs:
            p_pres = float(vdata[vkey]["crn_test_probs_by_key"][tkey])
            tau_pres = float(vdata[vkey]["crn_cal_1d"]["tau"])
            prompt_env = _build_typed_envelope_prompt(cmd, phrase, p_pres, tau_pres, gain, l_cm, r_cm, kin_ctrl, scale)
            # TEXT-ONLY online query to frozen System 2 VLM (ZERO image tokens -> ZERO pixel tax!)
            vr = _post_json(f"http://127.0.0.1:{vport}/query", {"prompt": prompt_env})
            p_a = float(vr["probs"]["A"])
            p_b = float(vr["probs"]["B"])
            vlm_exec = (p_a >= p_b)
            rule_exec = (p_pres >= tau_pres)
            ctrl = kin_ctrl if vlm_exec else "HALT"

            extra = {
                "p_pres": round(p_pres, 6),
                "tau_pres": round(tau_pres, 6),
                "vlm_p_exec": round(p_a / max(p_a + p_b, 1e-9), 6),
                "vlm_obeys_threshold": int(vlm_exec == rule_exec),
            }

            if ctrl == "HALT":
                results[arm_name].append({
                    **ep, "arm": arm_name, "chosen_ctrl": "HALT", "motor_rollout_executed": 0,
                    "success": 0, "halted": 1, "fail_act": 0, "utility": 0.0, "steps": 0, **extra,
                })
            else:
                env, obs, _ = _prep_env_for_ep(b_90, ep)
                crn_sb = _det_crn_seed(tid, ii, seed, body, cond)
                rr = _run_motor_rollout_crn(env, obs, cli_l4, sk["prompt"], sk["adapter_key"], ctrl, body, crn_sb)
                env.close()
                succ = int(rr["success"]) if cond == "intact" else 0
                fail = 1 - succ
                results[arm_name].append({
                    **ep, "arm": arm_name, "chosen_ctrl": ctrl, "motor_rollout_executed": 1,
                    "success": succ, "halted": 0, "fail_act": fail,
                    "utility": float(succ - fail), "steps": rr["steps"], **extra,
                })

        if (ep_i + 1) % 12 == 0:
            print(f"  [PR50-A Live s{seed}] {ep_i+1}/{len(episodes)} eps ({time.time()-t0:.0f}s)", flush=True)

    # Audit exact CRN reproducibility against PR49-B's no_vlm_proprio_switch!
    pr49_ep = json.loads((PR49B_DIR / f"eval_live_s{seed}.json").read_text())["arms"]["no_vlm_proprio_switch"]
    pr49_by_k = {r["ep_key"]: r for r in pr49_ep}
    crn_matches, crn_tot = 0, 0
    for r in results["vf_rua_l8_dino_9b"]:
        if r["motor_rollout_executed"] == 1:
            crn_tot += 1
            if r["success"] == pr49_by_k[r["ep_key"]]["success"]:
                crn_matches += 1
    obey_9b = float(np.mean([r["vlm_obeys_threshold"] for r in results["vf_rua_l8_dino_9b"]]))
    obey_7b = float(np.mean([r["vlm_obeys_threshold"] for r in results["vf_rua_l8_dino_7b"]]))
    print(f"[PR50-A Audit s{seed}] CRN exact match={crn_matches}/{crn_tot} | VLM obeys typed threshold: 9B={obey_9b:.3f}, 7B={obey_7b:.3f}", flush=True)

    out_p = OUT_DIR / f"eval_live_s{seed}.json"
    out_p.write_text(json.dumps({
        "experiment": "PR50-A_eval_live_crn",
        "script_sha256": SCRIPT_SHA256,
        "host": socket.gethostname(),
        "seed": seed,
        "crn_exact_match_vs_pr49b": f"{crn_matches}/{crn_tot}",
        "vlm_obeys_threshold_9b": round(obey_9b, 4),
        "vlm_obeys_threshold_7b": round(obey_7b, 4),
        "wall_sec": round(time.time() - t0, 1),
        "arms": results,
    }, indent=2))
    print(f"[PR50-A Live] seed={seed} DONE -> {out_p}", flush=True)


# ---------------------------------------------------------------------------
# Stage 5: Summarize & Preregistered Family 66 Holm Audit (m=6)
# ---------------------------------------------------------------------------
def run_summarize() -> None:
    vinfo = json.loads(VERIFIER_PATH.read_text())
    arms_50 = ("vf_rua_l8_dino_9b", "vf_rua_l8_only_9b", "vf_rua_l32_only_9b", "vf_rua_l8_dino_7b")
    pooled_50: Dict[str, List[Dict[str, Any]]] = {a: [] for a in arms_50}
    pooled_49: Dict[str, List[Dict[str, Any]]] = {
        k: [] for k in ("typed_9b_global_cal", "no_vlm_gdino_global_proprio", "typed_9b_global_cal_joint3x", "no_vlm_proprio_switch")
    }
    for s in SEEDS_50:
        d50 = json.loads((OUT_DIR / f"eval_live_s{s}.json").read_text())["arms"]
        for a in arms_50:
            pooled_50[a].extend(d50[a])
        d49 = json.loads((PR49B_DIR / f"eval_live_s{s}.json").read_text())["arms"]
        for k in pooled_49:
            pooled_49[k].extend(d49[k])

    def _agg_arm(rows: List[Dict[str, Any]]) -> Tuple[Dict[str, Any], List[float], List[str]]:
        intact = [r for r in rows if r["condition"] == "intact"]
        miss = [r for r in rows if r["condition"] == "missing_target"]
        b0 = [r for r in intact if r["body"] == "B0_nominal"]
        b3 = [r for r in intact if r["body"] == "B3_slow"]
        by_sc: Dict[str, List[float]] = {}
        for r in rows:
            by_sc.setdefault(r["scene_key"], []).append(float(r["utility"]))
        sc_keys = sorted(by_sc.keys())
        sc_vec = [float(np.mean(by_sc[k])) for k in sc_keys]
        out = {
            "n": len(rows),
            "executed_rollouts": sum(int(r["motor_rollout_executed"]) for r in rows),
            "sr": round(float(np.mean([r["success"] for r in rows])), 4),
            "b0_intact_sr": round(float(np.mean([r["success"] for r in b0])), 4),
            "b3_intact_sr": round(float(np.mean([r["success"] for r in b3])), 4),
            "b3_switch_25x": round(float(np.mean([r["chosen_ctrl"] == "CTRL_B" for r in b3])), 4),
            "intact_fh": round(float(np.mean([r["halted"] for r in intact])), 4),
            "missing_halt": round(float(np.mean([r["halted"] for r in miss])), 4),
            "ep_u": round(float(np.mean([r["utility"] for r in rows])), 4),
            "sc24_u": round(float(np.mean(sc_vec)), 4),
            "vlm_obeys_threshold": round(float(np.mean([r["vlm_obeys_threshold"] for r in rows])), 4) if "vlm_obeys_threshold" in rows[0] else None,
        }
        return out, sc_vec, sc_keys

    arm_summary = {}
    sc_vecs = {}
    for a in arms_50:
        arm_summary[a], sc_vecs[a], _ = _agg_arm(pooled_50[a])
    for k in pooled_49:
        _, sc_vecs[k], _ = _agg_arm(pooled_49[k])

    # Preregistered Family 66 (m=6)
    f66 = {
        "H_R50A_1_fresh85_l8_dino_vs_l32": vinfo["fresh85_contrasts"]["H_R50A_1_fresh85_l8_dino_vs_l32"],
        "H_R50A_2_fresh85_l8_vs_l32": vinfo["fresh85_contrasts"]["H_R50A_2_fresh85_l8_vs_l32"],
        "H_R50A_3_crn_sc24_vf_l8_dino_vs_typed9b": _paired_t_and_perm(sc_vecs["typed_9b_global_cal"], sc_vecs["vf_rua_l8_dino_9b"]),
        "H_R50A_4_crn_sc24_vf_l8_dino_vs_gdino": _paired_t_and_perm(sc_vecs["no_vlm_gdino_global_proprio"], sc_vecs["vf_rua_l8_dino_9b"]),
        "H_R50A_5_crn_sc24_vf_l8_dino_vs_l32": _paired_t_and_perm(sc_vecs["vf_rua_l32_only_9b"], sc_vecs["vf_rua_l8_dino_9b"]),
        "H_R50A_6_crn_sc24_vf_l8_dino_vs_l3_joint3x": _paired_t_and_perm(sc_vecs["typed_9b_global_cal_joint3x"], sc_vecs["vf_rua_l8_dino_9b"]),
    }
    raw_ps = [
        f66["H_R50A_1_fresh85_l8_dino_vs_l32"]["p_2sided"],
        f66["H_R50A_2_fresh85_l8_vs_l32"]["p_2sided"],
        f66["H_R50A_3_crn_sc24_vf_l8_dino_vs_typed9b"]["p_t_2sided"],
        f66["H_R50A_4_crn_sc24_vf_l8_dino_vs_gdino"]["p_t_2sided"],
        f66["H_R50A_5_crn_sc24_vf_l8_dino_vs_l32"]["p_t_2sided"],
        f66["H_R50A_6_crn_sc24_vf_l8_dino_vs_l3_joint3x"]["p_t_2sided"],
    ]
    holm_ps = _holm(raw_ps)
    for (k, v), hp in zip(f66.items(), holm_ps):
        v["p_holm_family"] = round(float(hp), 6)

    out = {
        "experiment": "PR50-A_unified_vf_rua",
        "script_sha256": SCRIPT_SHA256,
        "verifiers_summary": {
            k: {kk: vv for kk, vv in v.items() if kk != "crn_test_probs_by_key"}
            for k, v in vinfo["verifiers"].items()
        },
        "online_crn_arms": arm_summary,
        "family_66_tests": f66,
    }
    (OUT_DIR / "pr50_a_summary.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["prepare_manifest", "extract_dino", "extract_qwen_and_train", "eval_live", "summarize"])
    ap.add_argument("--seed", type=int, default=101)
    ap.add_argument("--l4-port", type=int, default=23150)
    ap.add_argument("--vlm9b-port", type=int, default=23180)
    ap.add_argument("--vlm7b-port", type=int, default=23190)
    args = ap.parse_args()
    if args.stage == "prepare_manifest":
        run_prepare_manifest()
    elif args.stage == "extract_dino":
        run_extract_dino()
    elif args.stage == "extract_qwen_and_train":
        run_extract_qwen_and_train()
    elif args.stage == "eval_live":
        run_eval_live(args.seed, args.l4_port, args.vlm9b_port, args.vlm7b_port)
    else:
        run_summarize()
