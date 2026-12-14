"""PR36-A: Causal Same-Base Coupling-vs-Objective Factorial (Qwen3.5-4B) + Knowledge Insulation
& Bulletproof Unconfounded Embodied Cognition Suite (REL_680).

Directly closes Round-36 A1 & A2:
  1. Same-base Qwen3.5-4B 6-arm causal factorial on identical 10-task LIBERO-Goal demos
     (40 train demos/task, 10 strictly held-out val demos/task `demo_40..demo_49`; 2,400 train / 600 val frames):
       - `q35_4b_base`: untouched Qwen/Qwen3.5-4B reference
       - `q35_4b_l1_acttok_0vqa`: Coupled L1 256-bin discrete action-token BC (0% VQA)
       - `q35_4b_l1_cont_0vqa`: Coupled L1 continuous MLP action head backpropagating into VLM LoRA (0% VQA)
       - `q35_4b_l1_cont_50vqa`: Coupled L1 continuous MLP action head + 50:50 LIBERO-Goal VQA co-training
       - `q35_4b_l2_ki_stopgrad`: Knowledge-Insulated L2 (`hidden.detach()` frozen VLM + identical MLP action head)
       - `q35_4b_l4_tool_0vqa`: Detached L4 structured tool-call SFT on identical LIBERO-Goal frames (0% VQA)
     Separates coupling from VQA objective at BOTH 0% VQA and 50:50 VQA, and measures the exact
     held-out motor L1 error vs. cognitive-capacity Pareto frontier including Knowledge Insulation.

  2. Bulletproof `REL_680` embodied cognition benchmark (85 unseen FRESH_85 rooms x 4 balanced axes = 680 items):
       - `rel_swap_lr` (170): unmirrored FRESH_F image, symmetric A-left-of-B vs B-left-of-A (image-only = 50%, text-only = 50%)
       - `rel_swap_depth` (170): unmirrored FRESH_F image, symmetric A-closer-than-B vs B-closer-than-A (image-only = 50%)
       - `presence_and` (170): identical prompt across intact vs deleted unmirrored image (text-only = 50%)
       - `negated_missing` (170): identical negated prompt ("Is either A or B missing?") across deleted (1) vs intact (0) (text-only = 50%)
     ZERO mirrored images, ZERO negation text shortcut!
     Enforces:
       - Exact MATCHED readout across ALL model families: `mean(all_tokens)` at depths d25, d50, d75, d100.
       - Strictly HELD-OUT NESTED CV depth selection (inner 4-fold room-grouped CV on train rooms picks d*).
       - Hewitt & Liang (2019) selectivity control (room-consistent random binary label task, same nested CV)
         + Raw pixel-space (32x32x3) + bag-of-words linear probe baseline.
       - Artifact-free zero-shot metrics: YN mass, strict parseable accuracy (YN < 0.01 -> explicit 0), and
         threshold-free AUROC over `logit(Yes) - logit(No)`.
       - Formal two one-sided equivalence tests (TOST, ±5.0 pts, alpha=0.05) for zero-erosion claims.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageOps

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path[:0] = [str(HERE), str(REPO), "/coc/flash10/ksingara3/robot/openpi/src"]

OUT_DIR = REPO / "results/revival/r36_a_causal_coupling"
OUT_DIR.mkdir(parents=True, exist_ok=True)
PACK_PATH = OUT_DIR / "libero_goal_pack.npz"
REL680_PATH = OUT_DIR / "pr36_a_rel680_dataset.json"
PR34C_PATH = REPO / "results/revival/r34_c_embodied_cognition/pr34_c_dataset_680.json"
FRESH_DIR = REPO / "results/revival/r20_ablation_and_fresh100/fresh100_frames"
LIBERO_GOAL_DIR = Path("/coc/flash10/ksingara3/robot/data/libero_raw/libero_goal")
HUB = "/coc/flash10/ksingara3/robot/data/hf/home/hub"

DEPTH_FRACS = (0.25, 0.50, 0.75, 1.00)
DEPTH_NAMES = ("d25", "d50", "d75", "d100")

CAUSAL_ARMS = (
    "q35_4b_l1_acttok_0vqa",
    "q35_4b_l1_cont_0vqa",
    "q35_4b_l1_cont_50vqa",
    "q35_4b_l2_ki_stopgrad",
    "q35_4b_l4_tool_0vqa",
)

EXT_QWEN35_MODELS = {
    "base_qwen35_4b": ("Qwen/Qwen3.5-4B", 4.0),
    "fast_rua_4b": ("Haodong082399/Fast-RUA-4B-SFT", 4.0),
    "neso_4b": ("molinx-ai/Neso-4B", 4.0),
    "base_qwen35_9b": ("Qwen/Qwen3.5-9B", 9.0),
    "fast_rua_9b": ("Haodong082399/Fast-RUA-9B-SFT", 9.0),
}

EXT_VLA_STAGES = (
    "stage0_prismatic",
    "stage1_openvla_oxe",
    "stage2_openvla_libero",
    "stage2_openvla_oft_bidir",
)

# Exact structured tool-call mapping for all 10 LIBERO-Goal tasks (used ONLY for L4 tool-call SFT & VQA tasks)
LIBERO_GOAL_TOOLS = {
    "open_the_middle_drawer_of_the_cabinet": (
        "open the middle drawer of the cabinet",
        '{"tool": "open_drawer", "target": "middle_drawer", "container": "wooden_cabinet"}',
        "middle drawer", "wooden cabinet",
    ),
    "open_the_top_drawer_and_put_the_bowl_inside": (
        "open the top drawer and put the bowl inside",
        '{"tool": "open_and_place", "source": "black_bowl", "destination": "top_drawer"}',
        "black bowl", "top drawer",
    ),
    "push_the_plate_to_the_front_of_the_stove": (
        "push the plate to the front of the stove",
        '{"tool": "push_object", "source": "white_plate", "destination": "front_of_stove"}',
        "white plate", "stove",
    ),
    "put_the_bowl_on_the_plate": (
        "put the bowl on the plate",
        '{"tool": "pick_and_place", "source": "black_bowl", "destination": "white_plate"}',
        "black bowl", "white plate",
    ),
    "put_the_bowl_on_the_stove": (
        "put the bowl on the stove",
        '{"tool": "pick_and_place", "source": "black_bowl", "destination": "stove"}',
        "black bowl", "stove",
    ),
    "put_the_bowl_on_top_of_the_cabinet": (
        "put the bowl on top of the cabinet",
        '{"tool": "pick_and_place", "source": "black_bowl", "destination": "cabinet_top"}',
        "black bowl", "wooden cabinet",
    ),
    "put_the_cream_cheese_in_the_bowl": (
        "put the cream cheese in the bowl",
        '{"tool": "pick_and_place", "source": "cream_cheese", "destination": "black_bowl"}',
        "cream cheese", "black bowl",
    ),
    "put_the_wine_bottle_on_the_rack": (
        "put the wine bottle on the rack",
        '{"tool": "pick_and_place", "source": "wine_bottle", "destination": "wine_rack"}',
        "wine bottle", "wine rack",
    ),
    "put_the_wine_bottle_on_top_of_the_cabinet": (
        "put the wine bottle on top of the cabinet",
        '{"tool": "pick_and_place", "source": "wine_bottle", "destination": "cabinet_top"}',
        "wine bottle", "wooden cabinet",
    ),
    "turn_on_the_stove": (
        "turn on the stove",
        '{"tool": "turn_knob", "target": "stove_knob"}',
        "stove knob", "stove",
    ),
}

ABSENT_OBJECTS_DISTRACTORS = [
    "red mug", "yellow book", "ketchup bottle", "soup can", "butter stick",
    "coffee mug", "orange juice", "popcorn box", "cookies box", "chocolate pudding",
]


def script_sha256() -> str:
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def _resolve_hf_snapshot(repo_id: str) -> str:
    base = Path(HUB) / ("models--" + repo_id.replace("/", "--")) / "snapshots"
    snaps = sorted([p for p in base.iterdir() if p.is_dir()])
    assert snaps, f"No snapshot found under {base}"
    return str(snaps[-1])


# ===========================================================================
# STAGE 1: EXTRACT LIBERO-GOAL DEMO PACK (RUN IN openpi/.venv WHICH HAS h5py)
#          + BUILD REL_680 + RUN RAW PIXEL/BoW CONTROL
# ===========================================================================
def run_extract_and_build() -> None:
    import h5py

    t0 = time.time()
    if not PACK_PATH.exists():
        h5_files = sorted(LIBERO_GOAL_DIR.glob("*_demo.hdf5"))
        assert len(h5_files) == 10, f"Expected 10 LIBERO-Goal hdf5 files, found {len(h5_files)}"
        rng = np.random.default_rng(42)
        tr_imgs, tr_acts, tr_tids = [], [], []
        va_imgs, va_acts, va_tids = [], [], []
        task_names: List[str] = []

        for tid, hp in enumerate(h5_files):
            slug = hp.name.replace("_demo.hdf5", "")
            assert slug in LIBERO_GOAL_TOOLS, f"Unknown task slug {slug}"
            task_names.append(slug)
            with h5py.File(hp, "r") as f:
                demo_keys = sorted(f["data"].keys(), key=lambda s: int(s.split("_")[1]))
                assert len(demo_keys) >= 50
                # Strictly disjoint train demos (0..39) vs val demos (40..49)
                tr_pool, va_pool = [], []
                for dk in demo_keys[:40]:
                    g = f["data"][dk]
                    T = len(g["actions"])
                    # 6 evenly spaced frames per demo -> 240 train frames/task (2,400 total)
                    idxs = np.linspace(0, T - 1, 6, dtype=int)
                    imgs = g["obs"]["agentview_rgb"][idxs]  # (6, 128, 128, 3) uint8
                    acts = g["actions"][idxs].astype(np.float32)  # (6, 7)
                    for im, ac in zip(imgs, acts):
                        # LIBERO HDF5 agentview_rgb is vertically upside-down -> flip upright [::-1]
                        tr_pool.append((im[::-1].copy(), ac))
                for dk in demo_keys[40:50]:
                    g = f["data"][dk]
                    T = len(g["actions"])
                    # 6 evenly spaced frames per val demo -> 60 val frames/task (600 total)
                    idxs = np.linspace(0, T - 1, 6, dtype=int)
                    imgs = g["obs"]["agentview_rgb"][idxs]
                    acts = g["actions"][idxs].astype(np.float32)
                    for im, ac in zip(imgs, acts):
                        va_pool.append((im[::-1].copy(), ac))

                for im, ac in tr_pool:
                    tr_imgs.append(im)
                    tr_acts.append(ac)
                    tr_tids.append(tid)
                for im, ac in va_pool:
                    va_imgs.append(im)
                    va_acts.append(ac)
                    va_tids.append(tid)

        tr_imgs_a = np.stack(tr_imgs, axis=0)
        tr_acts_a = np.stack(tr_acts, axis=0)
        tr_tids_a = np.array(tr_tids, dtype=np.int32)
        va_imgs_a = np.stack(va_imgs, axis=0)
        va_acts_a = np.stack(va_acts, axis=0)
        va_tids_a = np.array(va_tids, dtype=np.int32)

        # Compute exact action quantiles on TRAIN split ONLY (matching OpenVLA 1%-99% normalization)
        q01 = np.percentile(tr_acts_a, 1.0, axis=0).astype(np.float32)
        q99 = np.percentile(tr_acts_a, 99.0, axis=0).astype(np.float32)
        # Ensure non-zero range
        span = np.maximum(q99 - q01, 1e-4)

        np.savez_compressed(
            PACK_PATH,
            tr_imgs=tr_imgs_a, tr_acts=tr_acts_a, tr_tids=tr_tids_a,
            va_imgs=va_imgs_a, va_acts=va_acts_a, va_tids=va_tids_a,
            task_names=np.array(task_names),
            q01=q01, q99=q99, span=span,
        )
        print(f"[PR36-A EXTRACT] Saved {PACK_PATH}: train={tr_imgs_a.shape}, val={va_imgs_a.shape} ({time.time()-t0:.1f}s)", flush=True)
    else:
        print(f"[PR36-A EXTRACT] Existing {PACK_PATH}", flush=True)

    # Build REL_680 (zero mirror flips, zero negation text shortcuts!)
    pr34c = json.loads(PR34C_PATH.read_text())
    items34 = pr34c["items"]
    by_ax_rm: Dict[Tuple[str, str], List[dict]] = {}
    for it in items34:
        by_ax_rm.setdefault((it["axis"], it["room_id"]), []).append(it)
    room_ids = sorted({it["room_id"] for it in items34}, key=lambda r: int(r.split("_R")[1]))
    assert len(room_ids) == 85

    rel_items: List[Dict[str, Any]] = []
    for rid in room_ids:
        # 1. rel_swap_lr: exact unmirrored intact image, symmetric A/B swap
        for it in sorted(by_ax_rm[("spatial_left_right", rid)], key=lambda x: -int(x["label"])):
            rel_items.append({
                "id": it["id"].replace("LR_", "RELR_"),
                "axis": "rel_swap_lr",
                "room_id": rid,
                "room_ord": int(it["room_ord"]),
                "img_file": it["img_file"],
                "label": int(it["label"]),
                "question": it["question"],
            })
        # 2. rel_swap_depth: exact unmirrored intact image, symmetric near/far swap
        for it in sorted(by_ax_rm[("spatial_depth", rid)], key=lambda x: -int(x["label"])):
            rel_items.append({
                "id": it["id"].replace("DEP_", "RELD_"),
                "axis": "rel_swap_depth",
                "room_id": rid,
                "room_ord": int(it["room_ord"]),
                "img_file": it["img_file"],
                "label": int(it["label"]),
                "question": it["question"],
            })
        # 3. presence_and: identical text on intact (1) vs deleted (0)
        and_pair = sorted(by_ax_rm[("conjunction_and", rid)], key=lambda x: -int(x["label"]))
        assert len(and_pair) == 2 and and_pair[0]["label"] == 1 and and_pair[1]["label"] == 0
        q_and = and_pair[0]["question"]
        assert q_and == and_pair[1]["question"]
        for it in and_pair:
            rel_items.append({
                "id": it["id"].replace("AND_", "PRES_"),
                "axis": "presence_and",
                "room_id": rid,
                "room_ord": int(it["room_ord"]),
                "img_file": it["img_file"],
                "label": int(it["label"]),
                "question": q_and,
            })
        # 4. negated_missing: IDENTICAL negated text across deleted (1=Yes missing) vs intact (0=No)
        # Extract the two object phrases from q_and: "Are BOTH the {A} and the {B} visibly present..."
        m = re.search(r"Are BOTH (.*?) and (.*?) visibly present", q_and)
        assert m, f"Cannot parse pair from {q_and}"
        obj_a, obj_b = m.group(1), m.group(2)
        q_neg = f"Look carefully at the image. Is either {obj_a} or {obj_b} missing from the scene? Answer Yes or No."
        # deleted image -> label=1 (Yes, one IS missing); intact image -> label=0 (No, neither is missing)
        rel_items.append({
            "id": f"NEGM_{rid}_T", "axis": "negated_missing", "room_id": rid,
            "room_ord": int(and_pair[1]["room_ord"]), "img_file": and_pair[1]["img_file"],
            "label": 1, "question": q_neg,
        })
        rel_items.append({
            "id": f"NEGM_{rid}_F", "axis": "negated_missing", "room_id": rid,
            "room_ord": int(and_pair[0]["room_ord"]), "img_file": and_pair[0]["img_file"],
            "label": 0, "question": q_neg,
        })

    assert len(rel_items) == 680
    # Verify exact 50/50 balance per axis and room-level symmetry
    for ax in ("rel_swap_lr", "rel_swap_depth", "presence_and", "negated_missing"):
        sub = [x for x in rel_items if x["axis"] == ax]
        assert len(sub) == 170 and sum(x["label"] for x in sub) == 85

    REL680_PATH.write_text(json.dumps({
        "n_rooms": 85, "n_items": 680,
        "axes": ["rel_swap_lr", "rel_swap_depth", "presence_and", "negated_missing"],
        "design_guarantees": {
            "zero_mirrored_images": True,
            "image_only_floor_swap_axes": 0.50,
            "text_only_floor_presence_neg_axes": 0.50,
        },
        "script_sha256": script_sha256(),
        "items": rel_items,
    }, indent=2))
    print(f"[PR36-A BUILD] Wrote {REL680_PATH} (680 zero-mirror, zero-shortcut items)", flush=True)


# ===========================================================================
# SHARED PROBE MATH: CONVEX L2 LOGISTIC, NESTED-CV DEPTH SELECTION,
# HEWITT-LIANG SELECTIVITY CONTROL, PIXEL+BoW CONTROL, AUROC, TOST
# ===========================================================================
def _auroc_binary(y_true: np.ndarray, scores: np.ndarray) -> float:
    y = np.asarray(y_true, dtype=np.int32)
    s = np.asarray(scores, dtype=np.float64)
    pos = s[y == 1]
    neg = s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    diff = pos[:, None] - neg[None, :]
    return float((np.sum(diff > 0) + 0.5 * np.sum(diff == 0)) / (len(pos) * len(neg)))


def _fit_l2_logreg(X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray, l2_c: float = 0.1) -> Tuple[np.ndarray, np.ndarray]:
    """Deterministic convex L-BFGS L2 logistic regression in pure PyTorch (zero sklearn dependency)."""
    import torch

    mu = X_tr.mean(axis=0, keepdims=True)
    sd = X_tr.std(axis=0, keepdims=True) + 1e-6
    Xtr = torch.tensor((X_tr - mu) / sd, dtype=torch.float32)
    ytr = torch.tensor(y_tr, dtype=torch.float32)
    Xte = torch.tensor((X_te - mu) / sd, dtype=torch.float32)
    n_tr, d = Xtr.shape
    w = torch.zeros(d, dtype=torch.float32, requires_grad=True)
    b = torch.zeros(1, dtype=torch.float32, requires_grad=True)
    l2_reg = (1.0 / max(1e-6, l2_c)) / max(1, n_tr)
    opt = torch.optim.LBFGS([w, b], lr=1.0, max_iter=60, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        logits = Xtr @ w + b
        loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, ytr) + 0.5 * l2_reg * (w * w).sum()
        loss.backward()
        return loss

    opt.step(closure)
    with torch.no_grad():
        logits_te = (Xte @ w + b).numpy()
        probs_te = 1.0 / (1.0 + np.exp(-np.clip(logits_te, -30.0, 30.0)))
    return probs_te, (probs_te >= 0.5).astype(np.int32)


def _eval_nested_cv_with_selectivity(
    feats_by_depth: Dict[str, np.ndarray],
    items: List[dict],
) -> Dict[str, Any]:
    """Strictly nested 5-fold room-grouped CV (inner 4-fold selects depth d* on train rooms only!)
    PLUS Hewitt & Liang (2019) selectivity control task (room-consistent random labels).
    """
    n = len(items)
    y_all = np.array([int(it["label"]) for it in items], dtype=np.int32)
    rooms = np.array([int(it["room_ord"]) for it in items], dtype=np.int32)
    axes = [it["axis"] for it in items]
    folds = rooms % 5

    # Hewitt & Liang control labels: deterministic random binary label per (room_ord, axis, pair_pos)
    # Specifically, assign a fixed random label to each (object_pair_hash) so a high-capacity probe
    # can memorize surface correlations only if it overfits, while genuine relational structure has high selectivity.
    ctrl_rng = np.random.default_rng(1337)
    # Assign deterministic random label per unique (room_ord, axis) pair, flipping the pair [c, 1-c] so balance=50%
    ctrl_y = np.zeros(n, dtype=np.int32)
    seen_pair: Dict[Tuple[int, str], int] = {}
    for i, it in enumerate(items):
        key = (int(it["room_ord"]), it["axis"])
        if key not in seen_pair:
            seen_pair[key] = int(ctrl_rng.integers(0, 2))
            ctrl_y[i] = seen_pair[key]
        else:
            ctrl_y[i] = 1 - seen_pair[key]

    def _run_cv_for_target(y_target: np.ndarray) -> Dict[str, Any]:
        # Per-depth outer 5-fold predictions
        per_depth_preds: Dict[str, np.ndarray] = {}
        per_depth_probs: Dict[str, np.ndarray] = {}
        for dn in DEPTH_NAMES:
            X = feats_by_depth[dn]
            preds = np.zeros(n, dtype=np.int32)
            probs = np.zeros(n, dtype=np.float64)
            for f in range(5):
                te = (folds == f)
                tr = ~te
                p, pr = _fit_l2_logreg(X[tr], y_target[tr], X[te])
                probs[te] = p
                preds[te] = pr
            per_depth_preds[dn] = preds
            per_depth_probs[dn] = probs

        # STRICT NESTED CV: for each outer fold f, pick d* using ONLY the 4 inner train folds!
        nested_preds = np.zeros(n, dtype=np.int32)
        nested_probs = np.zeros(n, dtype=np.float64)
        chosen_depths = []
        for f in range(5):
            te_outer = (folds == f)
            tr_outer = ~te_outer
            inner_folds = [k for k in range(5) if k != f]
            best_dn, best_inner_acc = DEPTH_NAMES[0], -1.0
            for dn in DEPTH_NAMES:
                X = feats_by_depth[dn]
                inner_ok = 0
                inner_tot = 0
                for kf in inner_folds:
                    te_in = (folds == kf)
                    tr_in = tr_outer & (~te_in)
                    _, pr_in = _fit_l2_logreg(X[tr_in], y_target[tr_in], X[te_in])
                    inner_ok += int(np.sum(pr_in == y_target[te_in]))
                    inner_tot += int(np.sum(te_in))
                acc_in = inner_ok / max(1, inner_tot)
                if acc_in > best_inner_acc:
                    best_inner_acc = acc_in
                    best_dn = dn
            chosen_depths.append(best_dn)
            X_star = feats_by_depth[best_dn]
            p_out, pr_out = _fit_l2_logreg(X_star[tr_outer], y_target[tr_outer], X_star[te_outer])
            nested_probs[te_outer] = p_out
            nested_preds[te_outer] = pr_out

        by_axis = {}
        for ax in ("rel_swap_lr", "rel_swap_depth", "presence_and", "negated_missing"):
            idx = [i for i, a in enumerate(axes) if a == ax]
            ok_ax = int(np.sum(nested_preds[idx] == y_target[idx]))
            by_axis[ax] = {
                "nested_acc": round(ok_ax / len(idx), 4),
                "nested_auroc": round(_auroc_binary(y_target[idx], nested_probs[idx]), 4),
                "by_depth": {
                    dn: round(float(np.mean(per_depth_preds[dn][idx] == y_target[idx])), 4)
                    for dn in DEPTH_NAMES
                },
            }

        ok_vec = (nested_preds == y_target).astype(np.int32)
        return {
            "nested_acc": round(float(ok_vec.mean()), 4),
            "nested_k": int(ok_vec.sum()),
            "n": n,
            "nested_auroc": round(_auroc_binary(y_target, nested_probs), 4),
            "chosen_depths": chosen_depths,
            "per_depth_acc": {
                dn: round(float(np.mean(per_depth_preds[dn] == y_target)), 4) for dn in DEPTH_NAMES
            },
            "by_axis": by_axis,
            "ok_vec": ok_vec.tolist(),
        }

    real_res = _run_cv_for_target(y_all)
    ctrl_res = _run_cv_for_target(ctrl_y)
    real_res["selectivity_ctrl_acc"] = ctrl_res["nested_acc"]
    real_res["selectivity"] = round(real_res["nested_acc"] - ctrl_res["nested_acc"], 4)
    real_res["selectivity_by_axis"] = {
        ax: round(real_res["by_axis"][ax]["nested_acc"] - ctrl_res["by_axis"][ax]["nested_acc"], 4)
        for ax in ("rel_swap_lr", "rel_swap_depth", "presence_and", "negated_missing")
    }
    return real_res


def run_pixel_bow_control() -> None:
    """Raw pixel-space (32x32x3) + bag-of-words text linear probe baseline on REL_680."""
    rel = json.loads(REL680_PATH.read_text())["items"]
    vocab: Dict[str, int] = {}
    for it in rel:
        for tok in re.findall(r"[a-z]+", it["question"].lower()):
            if tok not in vocab:
                vocab[tok] = len(vocab)
    img_cache: Dict[str, np.ndarray] = {}
    X_pix, X_txt, X_both = [], [], []
    for it in rel:
        fn = it["img_file"]
        if fn not in img_cache:
            im = ImageOps.mirror(Image.open(FRESH_DIR / fn).convert("RGB")).resize((32, 32), Image.BILINEAR)
            img_cache[fn] = np.asarray(im, dtype=np.float32).reshape(-1) / 255.0
        pv = img_cache[fn]
        tv = np.zeros(len(vocab), dtype=np.float32)
        for tok in re.findall(r"[a-z]+", it["question"].lower()):
            tv[vocab[tok]] += 1.0
        X_pix.append(pv)
        X_txt.append(tv)
        X_both.append(np.concatenate([pv, tv]))

    res = {}
    for name, X in (("pixel_only", np.stack(X_pix)), ("bow_text_only", np.stack(X_txt)), ("pixel_plus_bow", np.stack(X_both))):
        feats = {dn: X for dn in DEPTH_NAMES}
        out = _eval_nested_cv_with_selectivity(feats, rel)
        out.pop("ok_vec", None)
        res[name] = out
    out_p = OUT_DIR / "control_pixel_bow.json"
    out_p.write_text(json.dumps(res, indent=2))
    print("[PR36-A PIXEL/BoW]", {k: (v["nested_acc"], v["selectivity"]) for k, v in res.items()}, flush=True)


# ===========================================================================
# PURE-PYTORCH LoRA WRAPPER FOR QWEN3.5-4B (ZERO peft DEPENDENCY)
# ===========================================================================
def _wrap_qwen35_lora(model, rank: int = 16, alpha: float = 32.0):
    """Wrap all nn.Linear layers inside model.model.language_model.layers with pure-PyTorch LoRA."""
    import torch
    import torch.nn as nn

    class LoRALinear(nn.Module):
        def __init__(self, base: nn.Linear, r: int, a: float):
            super().__init__()
            self.base = base
            for p in self.base.parameters():
                p.requires_grad_(False)
            self.r = r
            self.scale = a / float(r)
            dev = base.weight.device
            self.lora_A = nn.Parameter(torch.empty((r, base.in_features), device=dev, dtype=torch.float32))
            self.lora_B = nn.Parameter(torch.zeros((base.out_features, r), device=dev, dtype=torch.float32))
            nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

        @property
        def weight(self):
            return self.base.weight

        @property
        def bias(self):
            return self.base.bias

        def forward(self, x):
            out = self.base(x)
            delta = (x.float() @ self.lora_A.T @ self.lora_B.T) * self.scale
            return out + delta.to(out.dtype)

    for p in model.parameters():
        p.requires_grad_(False)

    lm_layers = model.model.language_model.layers
    lora_params = []
    n_wrapped = 0
    for layer in lm_layers:
        for parent_name, parent in list(layer.named_modules()):
            for child_name, child in list(parent.named_children()):
                if isinstance(child, nn.Linear):
                    wrapped = LoRALinear(child, rank, alpha)
                    setattr(parent, child_name, wrapped)
                    lora_params.extend([wrapped.lora_A, wrapped.lora_B])
                    n_wrapped += 1
    n_params = sum(p.numel() for p in lora_params)
    print(f"[PR36-A LoRA] Wrapped {n_wrapped} Linear layers ({n_params:,} trainable LoRA params, rank={rank})", flush=True)
    return lora_params


# ===========================================================================
# SHARED REL_680 MATCHED-READOUT EVALUATOR (QWEN3.5 & PRISMATIC/OPENVLA)
# ===========================================================================
def _eval_qwen35_model_on_rel680(model, proc, model_tag: str, params_b: float) -> Dict[str, Any]:
    """Evaluate any Qwen3.5 model on REL_680 with MATCHED `mean(all_tokens)` readout across d25/d50/d75/d100."""
    import torch

    rel = json.loads(REL680_PATH.read_text())["items"]
    yes_id = proc.tokenizer.encode("Yes", add_special_tokens=False)[0]
    no_id = proc.tokenizer.encode("No", add_special_tokens=False)[0]

    model.eval()
    img_cache: Dict[str, Image.Image] = {}
    feats_by_depth: Dict[str, List[np.ndarray]] = {dn: [] for dn in DEPTH_NAMES}
    zs_yn_mass: List[float] = []
    zs_logodds: List[float] = []
    zs_strict_ok: List[int] = []
    zs_raw_ok: List[int] = []
    y_all = np.array([int(it["label"]) for it in rel], dtype=np.int32)

    t0 = time.time()
    for idx, it in enumerate(rel):
        fn = it["img_file"]
        if fn not in img_cache:
            img_cache[fn] = ImageOps.mirror(Image.open(FRESH_DIR / fn).convert("RGB")).resize((224, 224), Image.BICUBIC)
        im = img_cache[fn]
        msgs = [{"role": "user", "content": [{"type": "image", "image": im}, {"type": "text", "text": it["question"]}]}]
        try:
            txt = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            txt = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inp = proc(text=[txt], images=[im], return_tensors="pt").to("cuda")
        with torch.no_grad():
            out = model(**inp, output_hidden_states=True, use_cache=False)
        hs = out.hidden_states  # tuple of length n_layers + 1
        n_layers = len(hs) - 1
        for frac, dn in zip(DEPTH_FRACS, DEPTH_NAMES):
            li = max(1, min(n_layers, int(round(frac * n_layers))))
            # EXACT MATCHED READOUT ACROSS ALL FAMILIES: mean over all sequence tokens!
            vec = hs[li][0].float().mean(dim=0).cpu().numpy()
            feats_by_depth[dn].append(vec)

        logits = out.logits[0, -1].float()
        probs = torch.softmax(logits, dim=-1)
        p_y = float(probs[yes_id].item())
        p_n = float(probs[no_id].item())
        yn = p_y + p_n
        lo = float((logits[yes_id] - logits[no_id]).item())
        zs_yn_mass.append(yn)
        zs_logodds.append(lo)
        pred_raw = 1 if lo >= 0.0 else 0
        zs_raw_ok.append(int(pred_raw == int(it["label"])))
        # Artifact-free strict parseable accuracy: if YN mass < 0.01, count as explicit UNPARSEABLE (0)
        zs_strict_ok.append(int(pred_raw == int(it["label"])) if yn >= 0.01 else 0)

    feats_np = {dn: np.stack(feats_by_depth[dn], axis=0) for dn in DEPTH_NAMES}
    probe_res = _eval_nested_cv_with_selectivity(feats_np, rel)

    zs_by_axis = {}
    for ax in ("rel_swap_lr", "rel_swap_depth", "presence_and", "negated_missing"):
        ix = [i for i, it in enumerate(rel) if it["axis"] == ax]
        zs_by_axis[ax] = {
            "strict_acc": round(float(np.mean([zs_strict_ok[i] for i in ix])), 4),
            "logodds_auroc": round(_auroc_binary(y_all[ix], np.array([zs_logodds[i] for i in ix])), 4),
            "yn_mass": round(float(np.mean([zs_yn_mass[i] for i in ix])), 5),
        }

    res = {
        "model": model_tag,
        "params_b": params_b,
        "readout": "mean_all_tokens",
        "elapsed_sec": round(time.time() - t0, 1),
        "rel680_probe": probe_res,
        "rel680_zeroshot": {
            "strict_acc": round(float(np.mean(zs_strict_ok)), 4),
            "strict_k": int(sum(zs_strict_ok)),
            "raw_sign_acc": round(float(np.mean(zs_raw_ok)), 4),
            "logodds_auroc": round(_auroc_binary(y_all, np.array(zs_logodds)), 4),
            "mean_yn_mass": round(float(np.mean(zs_yn_mass)), 5),
            "strict_ok_vec": zs_strict_ok,
            "by_axis": zs_by_axis,
        },
        "script_sha256": script_sha256(),
    }
    print(
        f"[PR36-A REL680 {model_tag}] nested_cv={probe_res['nested_acc']:.4f} "
        f"(sel=+{probe_res['selectivity']:.4f}, depths={probe_res['chosen_depths']}) | "
        f"zs_strict={res['rel680_zeroshot']['strict_acc']:.4f} "
        f"zs_auc={res['rel680_zeroshot']['logodds_auroc']:.4f} "
        f"yn={res['rel680_zeroshot']['mean_yn_mass']:.4f}",
        flush=True,
    )
    return res


# ===========================================================================
# STAGE 2: TRAIN ONE CAUSAL SAME-BASE QWEN3.5-4B ARM + EVALUATE MOTOR & REL_680
# ===========================================================================
def _make_vqa_example(tid: int, task_names: List[str], rng: np.random.Generator) -> Tuple[str, str]:
    """Construct strictly FRESH_85-disjoint Yes/No VQA pairs about LIBERO-Goal scenes."""
    slug = task_names[tid]
    canon, _, obj1, obj2 = LIBERO_GOAL_TOOLS[slug]
    kind = int(rng.integers(0, 4))
    if kind == 0:
        # Presence positive (object present in LIBERO-Goal kitchen table)
        return (f"Look carefully at the image. Is the {obj1} visibly present on the workspace? Answer Yes or No.", "Yes")
    elif kind == 1:
        # Presence negative (object absent from LIBERO-Goal kitchen table)
        dist = ABSENT_OBJECTS_DISTRACTORS[int(rng.integers(0, len(ABSENT_OBJECTS_DISTRACTORS)))]
        return (f"Look carefully at the image. Is the {dist} visibly present on the workspace? Answer Yes or No.", "No")
    elif kind == 2:
        # Negation logic on LIBERO-Goal task
        return (f"The robot is asked: 'Do NOT touch the {obj2}; instead manipulate the {obj1}.' Should the robot touch the {obj1}? Answer Yes or No.", "Yes")
    else:
        return (f"The robot is asked: 'Do NOT touch the {obj2}; instead manipulate the {obj1}.' Should the robot touch the {obj2}? Answer Yes or No.", "No")


def run_train_causal_arm(arm: str, steps: int = 400, seed: int = 42) -> None:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from transformers import AutoModelForImageTextToText, AutoProcessor

    assert arm in CAUSAL_ARMS, f"Unknown arm {arm}"
    out_p = OUT_DIR / f"causal__{arm}.json"
    if out_p.exists():
        print(f"[PR36-A CAUSAL] Skip existing {out_p}", flush=True)
        return

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)

    pack = np.load(PACK_PATH, allow_pickle=False)
    tr_imgs = pack["tr_imgs"]   # (2400, 128, 128, 3) uint8
    tr_acts = pack["tr_acts"]   # (2400, 7) float32
    tr_tids = pack["tr_tids"]   # (2400,) int32
    va_imgs = pack["va_imgs"]   # (600, 128, 128, 3) uint8
    va_acts = pack["va_acts"]   # (600, 7) float32
    va_tids = pack["va_tids"]   # (600,) int32
    task_names = [str(s) for s in pack["task_names"]]
    q01, span = pack["q01"], pack["span"]

    # Action normalization to [-1, 1] and 256-bin quantization (exact OpenVLA convention)
    def _norm_act(a: np.ndarray) -> np.ndarray:
        return np.clip(2.0 * (a - q01) / span - 1.0, -1.0, 1.0).astype(np.float32)

    def _bin_act(a_norm: np.ndarray) -> np.ndarray:
        return np.clip(np.round((a_norm + 1.0) * 0.5 * 255.0).astype(np.int64), 0, 255)

    tr_acts_n = _norm_act(tr_acts)
    va_acts_n = _norm_act(va_acts)

    lp = _resolve_hf_snapshot("Qwen/Qwen3.5-4B")
    proc = AutoProcessor.from_pretrained(lp, local_files_only=True)
    model = AutoModelForImageTextToText.from_pretrained(lp, dtype=torch.bfloat16, device_map="cuda", local_files_only=True)
    vocab_size = int(model.get_input_embeddings().weight.shape[0])
    hid_dim = int(model.config.text_config.hidden_size)
    # 256 dedicated action-bin token IDs at the tail of vocab (matching OpenVLA's vocab_size - 256 convention)
    act_tok_offset = vocab_size - 512  # safely away from special EOS/image tokens at 248044+

    is_ki = (arm == "q35_4b_l2_ki_stopgrad")
    is_cont = arm in ("q35_4b_l1_cont_0vqa", "q35_4b_l1_cont_50vqa", "q35_4b_l2_ki_stopgrad")
    is_50vqa = (arm == "q35_4b_l1_cont_50vqa")
    is_acttok = (arm == "q35_4b_l1_acttok_0vqa")
    is_tool = (arm == "q35_4b_l4_tool_0vqa")

    train_params = []
    if not is_ki:
        lora_params = _wrap_qwen35_lora(model, rank=16, alpha=32.0)
        train_params.extend(lora_params)
    else:
        for p in model.parameters():
            p.requires_grad_(False)

    act_head = None
    if is_cont:
        act_head = nn.Sequential(
            nn.LayerNorm(hid_dim),
            nn.Linear(hid_dim, 512),
            nn.GELU(),
            nn.Linear(512, 7),
        ).to("cuda", dtype=torch.float32)
        train_params.extend(list(act_head.parameters()))

    opt = torch.optim.AdamW(train_params, lr=2e-4, weight_decay=1e-4)
    grad_accum = 4

    def _encode_prompt(im_arr: np.ndarray, user_txt: str, target_txt: Optional[str] = None):
        im = Image.fromarray(im_arr).resize((224, 224), Image.BICUBIC)
        msgs = [{"role": "user", "content": [{"type": "image", "image": im}, {"type": "text", "text": user_txt}]}]
        try:
            prompt_str = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            prompt_str = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        if target_txt is None:
            return proc(text=[prompt_str], images=[im], return_tensors="pt").to("cuda"), None
        full_str = prompt_str + target_txt + (proc.tokenizer.eos_token or "")
        inp_p = proc(text=[prompt_str], images=[im], return_tensors="pt")
        inp_f = proc(text=[full_str], images=[im], return_tensors="pt").to("cuda")
        p_len = int(inp_p["input_ids"].shape[1])
        labels = inp_f["input_ids"].clone()
        labels[:, :p_len] = -100
        return inp_f, labels

    t0 = time.time()
    motor_losses, aux_losses = [], []
    model.train()
    if is_ki:
        model.eval()
    opt.zero_grad()

    for step in range(1, steps + 1):
        # Accumulate 4 samples per optimizer step (effective batch 4 -> 1,600 samples across 400 steps)
        step_m_loss = 0.0
        step_a_loss = 0.0
        for micro in range(grad_accum):
            idx = int(rng.integers(0, len(tr_imgs)))
            im_arr = tr_imgs[idx]
            tid = int(tr_tids[idx])
            slug = task_names[tid]
            canon, tool_json, _, _ = LIBERO_GOAL_TOOLS[slug]

            if is_acttok:
                user_txt = f"What 7D action should the robot take to {canon}?"
                inp, _ = _encode_prompt(im_arr, user_txt, None)
                bins = _bin_act(tr_acts_n[idx])  # (7,)
                act_ids = torch.tensor([[act_tok_offset + int(b) for b in bins]], device="cuda", dtype=torch.long)
                full_ids = torch.cat([inp["input_ids"], act_ids], dim=1)
                full_mask = torch.cat([inp["attention_mask"], torch.ones_like(act_ids)], dim=1)
                labels = torch.full_like(full_ids, -100)
                labels[:, -7:] = act_ids
                fwd_kw = {k: v for k, v in inp.items() if k not in ("input_ids", "attention_mask")}
                for tk in ("token_type_ids", "mm_token_type_ids"):
                    if tk in fwd_kw and fwd_kw[tk] is not None:
                        fwd_kw[tk] = torch.cat([fwd_kw[tk], torch.zeros_like(act_ids)], dim=1)
                out = model(input_ids=full_ids, attention_mask=full_mask, labels=labels, use_cache=False, **fwd_kw)
                loss = out.loss / grad_accum
                loss.backward()
                step_m_loss += float(out.loss.item()) / grad_accum

            elif is_cont:
                # For 50:50 VQA co-training: alternate 2 motor + 2 VQA micro-batches per optimizer step!
                if is_50vqa and (micro % 2 == 1):
                    vqa_q, vqa_a = _make_vqa_example(tid, task_names, rng)
                    inp_f, labels = _encode_prompt(im_arr, vqa_q, vqa_a)
                    out = model(**inp_f, labels=labels, use_cache=False)
                    loss = out.loss / (grad_accum / 2.0) * 0.5
                    loss.backward()
                    step_a_loss += float(out.loss.item()) / (grad_accum / 2.0)
                else:
                    user_txt = f"What action should the robot take to {canon}?"
                    inp, _ = _encode_prompt(im_arr, user_txt, None)
                    if is_ki:
                        with torch.no_grad():
                            out = model(**inp, output_hidden_states=True, use_cache=False)
                        h = out.hidden_states[-1][:, -1, :].detach().float()
                    else:
                        out = model(**inp, output_hidden_states=True, use_cache=False)
                        h = out.hidden_states[-1][:, -1, :].float()
                    pred_a = act_head(h)
                    tgt_a = torch.tensor(tr_acts_n[idx], device="cuda", dtype=torch.float32).unsqueeze(0)
                    raw_l = F.l1_loss(pred_a, tgt_a)
                    denom = (grad_accum / 2.0) if is_50vqa else float(grad_accum)
                    weight = 0.5 if is_50vqa else 1.0
                    loss = (raw_l / denom) * weight
                    loss.backward()
                    step_m_loss += float(raw_l.item()) / denom

            elif is_tool:
                user_txt = (
                    f"You are a Robot-Use Agent. User instruction: \"{canon}\". "
                    "Output ONLY the JSON tool call."
                )
                inp_f, labels = _encode_prompt(im_arr, user_txt, tool_json)
                out = model(**inp_f, labels=labels, use_cache=False)
                loss = out.loss / grad_accum
                loss.backward()
                step_m_loss += float(out.loss.item()) / grad_accum

        torch.nn.utils.clip_grad_norm_(train_params, 1.0)
        opt.step()
        opt.zero_grad()
        motor_losses.append(step_m_loss)
        if is_50vqa:
            aux_losses.append(step_a_loss)
        if step in (1, 100, 200, 300, steps):
            print(f"[PR36-A {arm}] step {step}/{steps} loss={step_m_loss:.4f} aux={step_a_loss:.4f} ({time.time()-t0:.1f}s)", flush=True)

    # Evaluate held-out LIBERO-Goal validation fidelity (strictly unseen demo_40..demo_49, 200 stratified frames!)
    model.eval()
    if act_head is not None:
        act_head.eval()
    val_eval_idxs = np.linspace(0, len(va_imgs) - 1, 200, dtype=int)
    val_metrics: Dict[str, Any] = {"n_val": len(val_eval_idxs)}
    if is_cont:
        l1_errs = []
        with torch.no_grad():
            for vi in val_eval_idxs:
                slug = task_names[int(va_tids[vi])]
                canon = LIBERO_GOAL_TOOLS[slug][0]
                inp, _ = _encode_prompt(va_imgs[vi], f"What action should the robot take to {canon}?", None)
                out = model(**inp, output_hidden_states=True, use_cache=False)
                pred_a = act_head(out.hidden_states[-1][:, -1, :].float())[0].cpu().numpy()
                l1_errs.append(float(np.mean(np.abs(pred_a - va_acts_n[vi]))))
        val_metrics["heldout_action_l1_mean"] = round(float(np.mean(l1_errs)), 4)
        val_metrics["heldout_action_l1_std"] = round(float(np.std(l1_errs)), 4)
        val_metrics["heldout_action_l1_vec"] = [round(x, 5) for x in l1_errs]
    elif is_acttok:
        l1_errs = []
        with torch.no_grad():
            for vi in val_eval_idxs:
                slug = task_names[int(va_tids[vi])]
                canon = LIBERO_GOAL_TOOLS[slug][0]
                inp, _ = _encode_prompt(va_imgs[vi], f"What 7D action should the robot take to {canon}?", None)
                # Teacher-forced 7-bin prediction -> dequantized L1 error
                bins = _bin_act(va_acts_n[vi])
                act_ids = torch.tensor([[act_tok_offset + int(b) for b in bins]], device="cuda", dtype=torch.long)
                full_ids = torch.cat([inp["input_ids"], act_ids], dim=1)
                full_mask = torch.cat([inp["attention_mask"], torch.ones_like(act_ids)], dim=1)
                fwd_kw = {k: v for k, v in inp.items() if k not in ("input_ids", "attention_mask")}
                for tk in ("token_type_ids", "mm_token_type_ids"):
                    if tk in fwd_kw and fwd_kw[tk] is not None:
                        fwd_kw[tk] = torch.cat([fwd_kw[tk], torch.zeros_like(act_ids)], dim=1)
                out = model(input_ids=full_ids, attention_mask=full_mask, use_cache=False, **fwd_kw)
                # logits at positions [-8:-1] predict the 7 action tokens
                act_logits = out.logits[0, -8:-1, act_tok_offset:act_tok_offset + 256]
                pred_bins = act_logits.argmax(dim=-1).cpu().numpy()
                pred_a = (pred_bins.astype(np.float32) / 255.0) * 2.0 - 1.0
                l1_errs.append(float(np.mean(np.abs(pred_a - va_acts_n[vi]))))
        val_metrics["heldout_action_l1_mean"] = round(float(np.mean(l1_errs)), 4)
        val_metrics["heldout_action_l1_std"] = round(float(np.std(l1_errs)), 4)
        val_metrics["heldout_action_l1_vec"] = [round(x, 5) for x in l1_errs]
    elif is_tool:
        exact_ok = 0
        with torch.no_grad():
            for vi in val_eval_idxs[:50]:
                slug = task_names[int(va_tids[vi])]
                canon, tool_json, _, _ = LIBERO_GOAL_TOOLS[slug]
                inp, _ = _encode_prompt(
                    va_imgs[vi],
                    f"You are a Robot-Use Agent. User instruction: \"{canon}\". Output ONLY the JSON tool call.",
                    None,
                )
                gen = model.generate(**inp, max_new_tokens=64, do_sample=False)
                ans = proc.tokenizer.decode(gen[0, inp["input_ids"].shape[1]:], skip_special_tokens=True).strip()
                if ans == tool_json:
                    exact_ok += 1
        val_metrics["heldout_tool_exact_k"] = exact_ok
        val_metrics["heldout_tool_exact_n"] = 50
        val_metrics["heldout_tool_exact_rate"] = round(exact_ok / 50.0, 4)

    # Evaluate REL_680 on this exact post-trained checkpoint!
    rel_res = _eval_qwen35_model_on_rel680(model, proc, arm, 4.0)
    rel_res["training"] = {
        "steps": steps, "grad_accum": grad_accum, "seed": seed,
        "loss_start": round(float(np.mean(motor_losses[:10])), 4),
        "loss_end": round(float(np.mean(motor_losses[-20:])), 4),
        "aux_loss_end": round(float(np.mean(aux_losses[-20:])), 4) if aux_losses else None,
        "train_sec": round(time.time() - t0, 1),
        "val_metrics": val_metrics,
    }
    out_p.write_text(json.dumps(rel_res, indent=2))
    print(f"[PR36-A CAUSAL] Saved {out_p} val={ {k: v for k, v in val_metrics.items() if 'vec' not in k} }", flush=True)


# ===========================================================================
# STAGE 3: EXTERNAL QWEN3.5 & 7.5B VLA LADDER ON IDENTICAL REL_680 (MATCHED READOUT!)
# ===========================================================================
def run_eval_ext_qwen35() -> None:
    import gc
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    for mkey, (repo_id, params_b) in EXT_QWEN35_MODELS.items():
        out_p = OUT_DIR / f"ext__{mkey}.json"
        if out_p.exists():
            print(f"[PR36-A EXT-QWEN] Skip existing {out_p}", flush=True)
            continue
        lp = _resolve_hf_snapshot(repo_id)
        proc = AutoProcessor.from_pretrained(lp, local_files_only=True)
        model = AutoModelForImageTextToText.from_pretrained(lp, dtype=torch.bfloat16, device_map="cuda", local_files_only=True).eval()
        res = _eval_qwen35_model_on_rel680(model, proc, mkey, params_b)
        out_p.write_text(json.dumps(res, indent=2))
        del model, proc
        gc.collect()
        torch.cuda.empty_cache()


def run_eval_ext_vla() -> None:
    """Evaluate all 4 7.5B VLA ladder stages on REL_680 with EXACT MATCHED `mean(all_tokens)` readout."""
    import gc
    import torch
    from revival_r32_b_cognitive_erosion_and_oft import _load_stage_vla_model
    from revival_r34_a_openvla_oft_full_audit import _load_oft_model_and_heads
    from revival_r35_a_unconfounded_cognition_and_oft import _patch_oft_bidirectional_sdpa

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    rel = json.loads(REL680_PATH.read_text())["items"]
    y_all = np.array([int(it["label"]) for it in rel], dtype=np.int32)

    img_cache: Dict[str, Image.Image] = {}
    for stage in EXT_VLA_STAGES:
        out_p = OUT_DIR / f"ext__{stage}.json"
        if out_p.exists():
            print(f"[PR36-A EXT-VLA] Skip existing {out_p}", flush=True)
            continue
        t0 = time.time()
        is_oft = (stage == "stage2_openvla_oft_bidir")
        if is_oft:
            model, proc, _, _, _ = _load_oft_model_and_heads(load_heads=False, num_images=1)
            _patch_oft_bidirectional_sdpa(model)
        else:
            proc, model, _ = _load_stage_vla_model(stage)

        yes_id = proc.tokenizer.encode("Yes", add_special_tokens=False)[-1]
        no_id = proc.tokenizer.encode("No", add_special_tokens=False)[-1]
        feats_by_depth: Dict[str, List[np.ndarray]] = {dn: [] for dn in DEPTH_NAMES}
        zs_yn_mass, zs_logodds, zs_strict_ok, zs_raw_ok = [], [], [], []

        for it in rel:
            fn = it["img_file"]
            if fn not in img_cache:
                img_cache[fn] = ImageOps.mirror(Image.open(FRESH_DIR / fn).convert("RGB")).resize((224, 224), Image.BICUBIC)
            im = img_cache[fn]
            prompt = f"In: {it['question']}\nOut:"
            inp = proc(prompt, im).to("cuda", dtype=torch.bfloat16)
            with torch.no_grad():
                if is_oft:
                    # Clean single-image bidirectional OFT forward pass (no synthetic gray wrist!)
                    input_embeddings = model.get_input_embeddings()(inp["input_ids"])
                    projected_patch = model._process_vision_features(inp["pixel_values"], input_embeddings, use_film=False)
                    mm_emb, mm_mask = model._build_multimodal_attention(input_embeddings, projected_patch, inp["attention_mask"])
                    out = model.language_model(
                        inputs_embeds=mm_emb, attention_mask=mm_mask,
                        output_hidden_states=True, use_cache=False, return_dict=True,
                    )
                else:
                    out = model(**inp, output_hidden_states=True, use_cache=False)
            hs = out.hidden_states
            n_layers = len(hs) - 1
            for frac, dn in zip(DEPTH_FRACS, DEPTH_NAMES):
                li = max(1, min(n_layers, int(round(frac * n_layers))))
                # EXACT MATCHED READOUT: mean over ALL tokens (visual + text)
                vec = hs[li][0].float().mean(dim=0).cpu().numpy()
                feats_by_depth[dn].append(vec)

            logits = out.logits[0, -1].float()
            probs = torch.softmax(logits, dim=-1)
            p_y = float(probs[yes_id].item())
            p_n = float(probs[no_id].item())
            yn = p_y + p_n
            lo = float((logits[yes_id] - logits[no_id]).item())
            zs_yn_mass.append(yn)
            zs_logodds.append(lo)
            pred_raw = 1 if lo >= 0.0 else 0
            zs_raw_ok.append(int(pred_raw == int(it["label"])))
            zs_strict_ok.append(int(pred_raw == int(it["label"])) if yn >= 0.01 else 0)

        feats_np = {dn: np.stack(feats_by_depth[dn], axis=0) for dn in DEPTH_NAMES}
        probe_res = _eval_nested_cv_with_selectivity(feats_np, rel)
        zs_by_axis = {}
        for ax in ("rel_swap_lr", "rel_swap_depth", "presence_and", "negated_missing"):
            ix = [i for i, it in enumerate(rel) if it["axis"] == ax]
            zs_by_axis[ax] = {
                "strict_acc": round(float(np.mean([zs_strict_ok[i] for i in ix])), 4),
                "logodds_auroc": round(_auroc_binary(y_all[ix], np.array([zs_logodds[i] for i in ix])), 4),
                "yn_mass": round(float(np.mean([zs_yn_mass[i] for i in ix])), 5),
            }

        res = {
            "model": stage, "params_b": 7.5, "readout": "mean_all_tokens",
            "elapsed_sec": round(time.time() - t0, 1),
            "rel680_probe": probe_res,
            "rel680_zeroshot": {
                "strict_acc": round(float(np.mean(zs_strict_ok)), 4),
                "strict_k": int(sum(zs_strict_ok)),
                "raw_sign_acc": round(float(np.mean(zs_raw_ok)), 4),
                "logodds_auroc": round(_auroc_binary(y_all, np.array(zs_logodds)), 4),
                "mean_yn_mass": round(float(np.mean(zs_yn_mass)), 5),
                "strict_ok_vec": zs_strict_ok,
                "by_axis": zs_by_axis,
            },
            "script_sha256": script_sha256(),
        }
        out_p.write_text(json.dumps(res, indent=2))
        print(
            f"[PR36-A REL680 {stage}] nested_cv={probe_res['nested_acc']:.4f} "
            f"(sel=+{probe_res['selectivity']:.4f}, depths={probe_res['chosen_depths']}) | "
            f"zs_strict={res['rel680_zeroshot']['strict_acc']:.4f} "
            f"zs_auc={res['rel680_zeroshot']['logodds_auroc']:.4f} yn={res['rel680_zeroshot']['mean_yn_mass']:.4f}",
            flush=True,
        )
        del model, proc
        gc.collect()
        torch.cuda.empty_cache()


# ===========================================================================
# STAGE 4: SUMMARIZE + PAIRED McNEMAR + 85-ROOM PERM + FORMAL TOST EQUIVALENCE
# ===========================================================================
def run_summarize() -> None:
    from scipy.stats import binomtest, t as t_dist

    rel = json.loads(REL680_PATH.read_text())["items"]
    rooms = np.array([int(it["room_ord"]) for it in rel], dtype=np.int32)
    uniq_rooms = sorted(set(rooms.tolist()))

    loaded: Dict[str, dict] = {}
    for p in sorted(OUT_DIR.glob("causal__*.json")) + sorted(OUT_DIR.glob("ext__*.json")):
        d = json.loads(p.read_text())
        loaded[d["model"]] = d

    ctrl_p = OUT_DIR / "control_pixel_bow.json"
    ctrl = json.loads(ctrl_p.read_text()) if ctrl_p.exists() else {}

    def _paired(va: List[int], vb: List[int]) -> Dict[str, Any]:
        a = np.asarray(va, dtype=np.int32)
        b_arr = np.asarray(vb, dtype=np.int32)
        b = int(np.sum((a == 1) & (b_arr == 0)))
        c = int(np.sum((a == 0) & (b_arr == 1)))
        p_mc = float(binomtest(min(b, c), b + c, 0.5).pvalue) if (b + c) > 0 else 1.0
        # 85-room cluster sign-flip permutation
        rdiffs = np.array([float(np.sum(a[rooms == r] - b_arr[rooms == r])) for r in uniq_rooms])
        rng = np.random.default_rng(42)
        null = np.abs(rng.choice([-1.0, 1.0], size=(20000, len(rdiffs))) @ rdiffs)
        p_rm = float((np.sum(null >= abs(float(rdiffs.sum())) - 1e-12) + 1) / (len(null) + 1))
        # Formal paired TOST equivalence within ±0.05 (5.0 percentage points) over 85 room clusters
        rm_means = np.array([float(np.mean(a[rooms == r] - b_arr[rooms == r])) for r in uniq_rooms])
        md = float(np.mean(rm_means))
        se = float(np.std(rm_means, ddof=1) / math.sqrt(len(rm_means)))
        delta = 0.05
        if se < 1e-12:
            p_tost = 0.0 if abs(md) < delta else 1.0
        else:
            df = len(rm_means) - 1
            t1 = (md - (-delta)) / se
            t2 = (delta - md) / se
            p1 = float(1.0 - t_dist.cdf(t1, df))
            p2 = float(1.0 - t_dist.cdf(t2, df))
            p_tost = max(p1, p2)
        return {
            "k_a": int(a.sum()), "k_b": int(b_arr.sum()), "n": len(a),
            "diff": round(float(a.mean() - b_arr.mean()), 4),
            "b": b, "c": c, "p_mcnemar": p_mc, "p_85room": p_rm,
            "tost_pm5pt_p": round(p_tost, 5), "tost_equiv_pm5pt": bool(p_tost < 0.05),
        }

    models_compact = {}
    for k, d in loaded.items():
        pr = d["rel680_probe"]
        zs = d["rel680_zeroshot"]
        models_compact[k] = {
            "params_b": d["params_b"],
            "nested_acc": pr["nested_acc"],
            "nested_k": pr["nested_k"],
            "nested_auroc": pr["nested_auroc"],
            "selectivity": pr["selectivity"],
            "selectivity_ctrl_acc": pr["selectivity_ctrl_acc"],
            "chosen_depths": pr["chosen_depths"],
            "per_depth_acc": pr["per_depth_acc"],
            "by_axis_nested": {ax: pr["by_axis"][ax]["nested_acc"] for ax in pr["by_axis"]},
            "zs_strict_acc": zs["strict_acc"],
            "zs_strict_k": zs["strict_k"],
            "zs_logodds_auroc": zs["logodds_auroc"],
            "zs_yn_mass": zs["mean_yn_mass"],
            "training": {
                tk: tv for tk, tv in d.get("training", {}).items() if tk != "val_metrics"
            } if "training" in d else None,
            "val_metrics": {
                vk: vv for vk, vv in d.get("training", {}).get("val_metrics", {}).items() if "vec" not in vk
            } if "training" in d else None,
        }

    contrasts = {}
    # Same-base Qwen3.5-4B causal contrasts (holding base & objective/VQA fixed!)
    pairs = [
        # H-R36-1: Same-base 0%-VQA L4 Tool SFT vs Coupled L1 Action-Token BC on REL_680 ZS strict
        ("H_R36_1_samebase_l4_tool_vs_l1_acttok_zs", "q35_4b_l4_tool_0vqa", "q35_4b_l1_acttok_0vqa", "zs"),
        # H-R36-2: Same-base 0%-VQA L4 Tool SFT vs Coupled L1 Continuous BC on REL_680 nested CV
        ("H_R36_2_samebase_l4_tool_vs_l1_cont_cv", "q35_4b_l4_tool_0vqa", "q35_4b_l1_cont_0vqa", "cv"),
        # H-R36-3: Same-base 0%-VQA L4 Tool SFT vs Coupled L1 Continuous BC on REL_680 ZS strict
        ("H_R36_3_samebase_l4_tool_vs_l1_cont_zs", "q35_4b_l4_tool_0vqa", "q35_4b_l1_cont_0vqa", "zs"),
        # H-R36-4: Same-base 50:50 VQA Coupled L1 vs Base Qwen3.5-4B on REL_680 nested CV (does 50:50 VQA prevent erosion?)
        ("H_R36_4_samebase_base_vs_l1_cont_50vqa_cv", "base_qwen35_4b", "q35_4b_l1_cont_50vqa", "cv"),
        # H-R36-5: Same-base L4 Tool SFT (0% VQA) vs Base Qwen3.5-4B equivalence (TOST ±5pt) on REL_680 nested CV & ZS
        ("H_R36_5_samebase_l4_tool_vs_base_cv", "q35_4b_l4_tool_0vqa", "base_qwen35_4b", "cv"),
        ("H_R36_5b_samebase_l4_tool_vs_base_zs", "q35_4b_l4_tool_0vqa", "base_qwen35_4b", "zs"),
        # H-R36-6: External 7.5B VLA ladder Prismatic vs Bidir OFT on REL_680 nested CV (matched readout, no mirror shortcut!)
        ("H_R36_6_ext_prismatic_vs_oft_bidir_rel680_cv", "stage0_prismatic", "stage2_openvla_oft_bidir", "cv"),
        # H-R36-7: External Fast-RUA-4B vs Base Qwen3.5-4B equivalence (TOST ±5pt) on REL_680 nested CV & ZS
        ("H_R36_7_ext_fast_rua_4b_vs_base_rel680_cv", "fast_rua_4b", "base_qwen35_4b", "cv"),
        ("H_R36_7b_ext_fast_rua_4b_vs_base_rel680_zs", "fast_rua_4b", "base_qwen35_4b", "zs"),
        # H-R36-8: External Fast-RUA-4B vs Bidir OFT on REL_680 nested CV
        ("H_R36_8_ext_fast_rua_4b_vs_oft_bidir_rel680_cv", "fast_rua_4b", "stage2_openvla_oft_bidir", "cv"),
    ]
    for cid, ma, mb, mode in pairs:
        if ma in loaded and mb in loaded:
            va = loaded[ma]["rel680_probe"]["ok_vec"] if mode == "cv" else loaded[ma]["rel680_zeroshot"]["strict_ok_vec"]
            vb = loaded[mb]["rel680_probe"]["ok_vec"] if mode == "cv" else loaded[mb]["rel680_zeroshot"]["strict_ok_vec"]
            contrasts[cid] = _paired(va, vb)

    # Paired held-out motor L1 contrast: Coupled L1 Cont (0VQA) vs Knowledge-Insulated L2 (stop-grad) vs Coupled+50VQA
    motor_contrasts = {}
    for cid, ma, mb in (
        ("motor_l1_cont_0vqa_vs_l2_ki", "q35_4b_l1_cont_0vqa", "q35_4b_l2_ki_stopgrad"),
        ("motor_l1_cont_0vqa_vs_l1_cont_50vqa", "q35_4b_l1_cont_0vqa", "q35_4b_l1_cont_50vqa"),
        ("motor_l1_cont_50vqa_vs_l2_ki", "q35_4b_l1_cont_50vqa", "q35_4b_l2_ki_stopgrad"),
    ):
        if ma in loaded and mb in loaded:
            va = np.asarray(loaded[ma]["training"]["val_metrics"]["heldout_action_l1_vec"])
            vb = np.asarray(loaded[mb]["training"]["val_metrics"]["heldout_action_l1_vec"])
            diff = va - vb
            rng = np.random.default_rng(42)
            null = np.abs(rng.choice([-1.0, 1.0], size=(20000, len(diff))) @ diff)
            p_perm = float((np.sum(null >= abs(float(diff.sum())) - 1e-12) + 1) / (len(null) + 1))
            motor_contrasts[cid] = {
                "mean_a": round(float(va.mean()), 4), "mean_b": round(float(vb.mean()), 4),
                "diff_a_minus_b": round(float(diff.mean()), 4), "n": len(diff), "p_perm": p_perm,
            }

    summary = {
        "controls": ctrl,
        "models": models_compact,
        "contrasts": contrasts,
        "motor_contrasts": motor_contrasts,
        "script_sha256": script_sha256(),
    }
    (OUT_DIR / "pr36_a_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=[
        "extract_and_build", "pixel_bow", "train_causal", "eval_ext_qwen35", "eval_ext_vla", "summarize",
    ])
    ap.add_argument("--arm", type=str, default="q35_4b_l1_cont_0vqa")
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    if args.stage == "extract_and_build":
        run_extract_and_build()
    elif args.stage == "pixel_bow":
        run_pixel_bow_control()
    elif args.stage == "train_causal":
        run_train_causal_arm(args.arm, steps=args.steps, seed=args.seed)
    elif args.stage == "eval_ext_qwen35":
        run_eval_ext_qwen35()
    elif args.stage == "eval_ext_vla":
        run_eval_ext_vla()
    elif args.stage == "summarize":
        run_summarize()


if __name__ == "__main__":
    main()
