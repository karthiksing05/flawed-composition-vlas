"""PR37-A: 3-Seed Same-Base Qwen3.5-4B Validated Causal Coupling-vs-Objective +
Real Driess et al. Knowledge Insulation Factorial & Non-Tautological REL_680 Controls.

Key scientific design features:
  1. Rich 10-task LIBERO-Goal pack (demo_0..39 train = 10,000 frames; demo_40..49 val = 2,500 frames)
     including upright agentview_rgb, physical proprioception (ee_pos, ee_ori, gripper_states),
     normalized 7D actions, and per-frame ground-truth visual state labels (grip, quad, height, stage).
  2. Hard visuomotor fit gate: pre-computes constant median, per-task median, and frame-position-aware
     per-task median held-out action L1 baselines; every motor arm trains batched (bs=8, 1000 steps,
     cosine LR) with physical proprioception in the prompt (zero time-index shortcut) and must beat
     ALL THREE baselines on 300 strictly held-out val frames.
  3. Pure 1-line causal coupling ablation across 3 seeds (11, 22, 33):
       - `l1_cont_50vqa`: VLM LoRA + continuous head trained jointly on motor BC + 50% REAL
         image-dependent VQA (50/50 balanced per task -> impossible from text alone).
       - `l2_ki_real`: IDENTICAL VLM LoRA + real image-dependent VQA + action head EXCEPT
         `h_last.detach()` stops motor gradients from entering the VLM (true Driess et al. KI,
         with ||Delta_theta_LoRA||_2 > 0 logged explicitly).
       - `l4_tool_grounded`: Detached VLM LoRA trained ONLY on RGB + instruction (no proprio!) to
         output a non-trivial image-dependent grounded tool JSON (tool, grip, 4-way quad, height, stage).
       - `l1_cont_0vqa` & `l1_acttok_0vqa`: 0%-VQA coupled continuous & discrete 256-bin motor BC.
  4. Non-tautological REL_680 controls:
       - Blank-image LM evaluation (base_qwen35_4b, stage0_prismatic, stage2_openvla_oft_bidir, fast_rua_4b)
       - Per-axis raw-pixel 5F-CV probes (separately across all 4 axes).
  5. Load-time immutable SCRIPT_SHA256 recorded on module import.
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

# Immutable load-time script hash (computed immediately on import, never at save time!)
SCRIPT_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path[:0] = [str(HERE), str(REPO)]

OUT_DIR = REPO / "results/revival/r37_a_real_causal_coupling"
OUT_DIR.mkdir(parents=True, exist_ok=True)
PACK_PATH = OUT_DIR / "libero_goal_pr37_pack.npz"
BASELINES_PATH = OUT_DIR / "pr37_a_baselines.json"
REL680_PATH = REPO / "results/revival/r36_a_causal_coupling/pr36_a_rel680_dataset.json"
FRESH_DIR = REPO / "results/revival/r20_ablation_and_fresh100/fresh100_frames"
LIBERO_GOAL_DIR = Path("/coc/flash10/ksingara3/robot/data/libero_raw/libero_goal")

DEPTH_NAMES = ("d25", "d50", "d75", "d100")
SEEDS = (11, 22, 33)
CAUSAL_ARMS = (
    "l1_cont_0vqa",
    "l1_acttok_0vqa",
    "l1_cont_50vqa",
    "l2_ki_real",
    "l4_tool_grounded",
)

LIBERO_GOAL_SLUGS: Dict[str, Tuple[str, str]] = {
    "open_the_middle_drawer_of_the_cabinet": ("open the middle drawer of the cabinet", "open_drawer"),
    "open_the_top_drawer_and_put_the_bowl_inside": ("open the top drawer and put the bowl inside", "open_and_place_bowl"),
    "push_the_plate_to_the_front_of_the_stove": ("push the plate to the front of the stove", "push_plate_stove"),
    "put_the_bowl_on_the_plate": ("put the bowl on the plate", "place_bowl_plate"),
    "put_the_bowl_on_the_stove": ("put the bowl on the stove", "place_bowl_stove"),
    "put_the_bowl_on_top_of_the_cabinet": ("put the bowl on top of the cabinet", "place_bowl_cabinet"),
    "put_the_cream_cheese_in_the_bowl": ("put the cream cheese in the bowl", "place_cheese_bowl"),
    "put_the_wine_bottle_on_the_rack": ("put the wine bottle on the rack", "place_bottle_rack"),
    "put_the_wine_bottle_on_top_of_the_cabinet": ("put the wine bottle on top of the cabinet", "place_bottle_cabinet"),
    "turn_on_the_stove": ("turn on the stove", "turn_on_stove"),
}


# ===========================================================================
# SHARED PROBE & STATISTICAL HELPERS
# ===========================================================================
def _auroc_binary(y_true: np.ndarray, scores: np.ndarray) -> float:
    y = np.asarray(y_true, dtype=np.int32)
    s = np.asarray(scores, dtype=np.float64)
    pos, neg = s[y == 1], s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    diff = pos[:, None] - neg[None, :]
    return float((np.sum(diff > 0) + 0.5 * np.sum(diff == 0)) / (len(pos) * len(neg)))


def _fit_l2_logreg(X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray, l2_c: float = 0.1) -> Tuple[np.ndarray, np.ndarray]:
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
        loss = torch.nn.functional.binary_cross_entropy_with_logits(Xtr @ w + b, ytr) + 0.5 * l2_reg * (w * w).sum()
        loss.backward()
        return loss

    opt.step(closure)
    with torch.no_grad():
        probs_te = 1.0 / (1.0 + np.exp(-np.clip((Xte @ w + b).numpy(), -30.0, 30.0)))
    return probs_te, (probs_te >= 0.5).astype(np.int32)


def _eval_nested_cv_with_selectivity(feats_by_depth: Dict[str, np.ndarray], items: List[dict]) -> Dict[str, Any]:
    n = len(items)
    y_all = np.array([int(it["label"]) for it in items], dtype=np.int32)
    rooms = np.array([int(it["room_ord"]) for it in items], dtype=np.int32)
    axes = [it["axis"] for it in items]
    folds = rooms % 5

    ctrl_rng = np.random.default_rng(1337)
    ctrl_y = np.zeros(n, dtype=np.int32)
    seen_pair: Dict[Tuple[int, str], int] = {}
    for i, it in enumerate(items):
        key = (int(it["room_ord"]), it["axis"])
        if key not in seen_pair:
            seen_pair[key] = int(ctrl_rng.integers(0, 2))
            ctrl_y[i] = seen_pair[key]
        else:
            ctrl_y[i] = 1 - seen_pair[key]

    def _run_cv(y_target: np.ndarray) -> Dict[str, Any]:
        per_depth_preds: Dict[str, np.ndarray] = {}
        for dn in DEPTH_NAMES:
            X = feats_by_depth[dn]
            preds = np.zeros(n, dtype=np.int32)
            for f in range(5):
                te = (folds == f)
                _, pr = _fit_l2_logreg(X[~te], y_target[~te], X[te])
                preds[te] = pr
            per_depth_preds[dn] = preds

        nested_preds = np.zeros(n, dtype=np.int32)
        nested_probs = np.zeros(n, dtype=np.float64)
        chosen_depths = []
        for f in range(5):
            te_o = (folds == f)
            tr_o = ~te_o
            in_folds = [k for k in range(5) if k != f]
            best_dn, best_acc = DEPTH_NAMES[0], -1.0
            for dn in DEPTH_NAMES:
                X = feats_by_depth[dn]
                ok = tot = 0
                for kf in in_folds:
                    te_i = (folds == kf)
                    tr_i = tr_o & (~te_i)
                    _, pr_i = _fit_l2_logreg(X[tr_i], y_target[tr_i], X[te_i])
                    ok += int(np.sum(pr_i == y_target[te_i]))
                    tot += int(np.sum(te_i))
                if ok / max(1, tot) > best_acc:
                    best_acc = ok / max(1, tot)
                    best_dn = dn
            chosen_depths.append(best_dn)
            X_s = feats_by_depth[best_dn]
            po, pro = _fit_l2_logreg(X_s[tr_o], y_target[tr_o], X_s[te_o])
            nested_probs[te_o] = po
            nested_preds[te_o] = pro

        by_axis = {}
        for ax in ("rel_swap_lr", "rel_swap_depth", "presence_and", "negated_missing"):
            idx = np.array([i for i, a in enumerate(axes) if a == ax], dtype=int)
            by_axis[ax] = {
                "nested_acc": round(float(np.mean(nested_preds[idx] == y_target[idx])), 4),
                "nested_auroc": round(_auroc_binary(y_target[idx], nested_probs[idx]), 4),
            }
        return {
            "nested_acc": round(float(np.mean(nested_preds == y_target)), 4),
            "nested_k": int(np.sum(nested_preds == y_target)),
            "n": n,
            "nested_auroc": round(_auroc_binary(y_target, nested_probs), 4),
            "chosen_depths": chosen_depths,
            "per_depth_acc": {dn: round(float(np.mean(per_depth_preds[dn] == y_target)), 4) for dn in DEPTH_NAMES},
            "by_axis": by_axis,
            "nested_ok_vec": [int(a == b) for a, b in zip(nested_preds.tolist(), y_target.tolist())],
        }

    real_res = _run_cv(y_all)
    ctrl_res = _run_cv(ctrl_y)
    real_res["selectivity_ctrl_acc"] = ctrl_res["nested_acc"]
    real_res["selectivity"] = round(real_res["nested_acc"] - ctrl_res["nested_acc"], 4)
    real_res["selectivity_by_axis"] = {
        ax: round(real_res["by_axis"][ax]["nested_acc"] - ctrl_res["by_axis"][ax]["nested_acc"], 4)
        for ax in ("rel_swap_lr", "rel_swap_depth", "presence_and", "negated_missing")
    }
    return real_res


def _resolve_hf_snapshot(repo_id: str) -> str:
    hub = Path("/coc/flash10/ksingara3/robot/data/hf/home/hub")
    snap_dir = hub / ("models--" + repo_id.replace("/", "--")) / "snapshots"
    snaps = sorted([p for p in snap_dir.iterdir() if p.is_dir()])
    assert snaps, f"No local HF snapshot for {repo_id}"
    return str(snaps[-1])


# ===========================================================================
# STAGE 1: EXTRACT 10,000-FRAME PACK (WITH PROPRIO + VISUAL STATE LABELS)
#          + EXACT ACTION BASELINES + PER-AXIS PIXEL CONTROL
# ===========================================================================
def run_prep() -> None:
    import h5py
    from PIL import Image, ImageOps

    t0 = time.time()
    h5_files = sorted(LIBERO_GOAL_DIR.glob("*_demo.hdf5"))
    assert len(h5_files) == 10, f"Expected 10 LIBERO-Goal hdf5 files, found {len(h5_files)}"

    tr_imgs, tr_acts, tr_tids, tr_ee, tr_ori, tr_grip, tr_slot = [], [], [], [], [], [], []
    va_imgs, va_acts, va_tids, va_ee, va_ori, va_grip, va_slot = [], [], [], [], [], [], []
    task_names: List[str] = []

    n_per_demo = 25  # 40*25 = 1000 train/task (10,000 total); 10*25 = 250 val/task (2,500 total)
    for tid, hp in enumerate(h5_files):
        slug = hp.name.replace("_demo.hdf5", "")
        assert slug in LIBERO_GOAL_SLUGS
        task_names.append(slug)
        with h5py.File(hp, "r") as f:
            demo_keys = sorted(f["data"].keys(), key=lambda s: int(s.split("_")[1]))
            assert len(demo_keys) >= 50
            for split_keys, dst in ((demo_keys[:40], "tr"), (demo_keys[40:50], "va")):
                for dk in split_keys:
                    g = f["data"][dk]
                    T = len(g["actions"])
                    idxs = np.linspace(0, T - 1, n_per_demo, dtype=int)
                    imgs = g["obs"]["agentview_rgb"][idxs]
                    acts = g["actions"][idxs].astype(np.float32)
                    eep = g["obs"]["ee_pos"][idxs].astype(np.float32)
                    eeo = g["obs"]["ee_ori"][idxs].astype(np.float32)
                    grp = g["obs"]["gripper_states"][idxs].astype(np.float32)
                    for sl, (im, ac, ep, eo, gr) in enumerate(zip(imgs, acts, eep, eeo, grp)):
                        im_up = im[::-1].copy()
                        if dst == "tr":
                            tr_imgs.append(im_up); tr_acts.append(ac); tr_tids.append(tid)
                            tr_ee.append(ep); tr_ori.append(eo); tr_grip.append(gr); tr_slot.append(sl)
                        else:
                            va_imgs.append(im_up); va_acts.append(ac); va_tids.append(tid)
                            va_ee.append(ep); va_ori.append(eo); va_grip.append(gr); va_slot.append(sl)

    tr_imgs_a = np.stack(tr_imgs, axis=0)
    tr_acts_a = np.stack(tr_acts, axis=0)
    tr_tids_a = np.array(tr_tids, dtype=np.int32)
    tr_ee_a = np.stack(tr_ee, axis=0)
    tr_ori_a = np.stack(tr_ori, axis=0)
    tr_grip_a = np.stack(tr_grip, axis=0)
    tr_slot_a = np.array(tr_slot, dtype=np.int32)

    va_imgs_a = np.stack(va_imgs, axis=0)
    va_acts_a = np.stack(va_acts, axis=0)
    va_tids_a = np.array(va_tids, dtype=np.int32)
    va_ee_a = np.stack(va_ee, axis=0)
    va_ori_a = np.stack(va_ori, axis=0)
    va_grip_a = np.stack(va_grip, axis=0)
    va_slot_a = np.array(va_slot, dtype=np.int32)

    # Train-only 1%-99% action quantiles & per-task train medians for image-dependent VQA / Tool targets
    q01 = np.percentile(tr_acts_a, 1.0, axis=0).astype(np.float32)
    q99 = np.percentile(tr_acts_a, 99.0, axis=0).astype(np.float32)
    span = np.maximum(q99 - q01, 1e-4)

    # Per-task train medians of (ee_x, ee_y, ee_z, grip_width) -> EXACT 50/50 image-dependent balance per task!
    tr_gw = tr_grip_a[:, 0] - tr_grip_a[:, 1]
    task_med_ee = np.zeros((10, 3), dtype=np.float32)
    task_med_gw = np.zeros((10,), dtype=np.float32)
    for tid in range(10):
        m = (tr_tids_a == tid)
        task_med_ee[tid] = np.median(tr_ee_a[m], axis=0)
        task_med_gw[tid] = float(np.median(tr_gw[m]))

    np.savez_compressed(
        PACK_PATH,
        tr_imgs=tr_imgs_a, tr_acts=tr_acts_a, tr_tids=tr_tids_a,
        tr_ee=tr_ee_a, tr_ori=tr_ori_a, tr_grip=tr_grip_a, tr_slot=tr_slot_a,
        va_imgs=va_imgs_a, va_acts=va_acts_a, va_tids=va_tids_a,
        va_ee=va_ee_a, va_ori=va_ori_a, va_grip=va_grip_a, va_slot=va_slot_a,
        task_names=np.array(task_names),
        q01=q01, q99=q99, span=span,
        task_med_ee=task_med_ee, task_med_gw=task_med_gw,
    )
    print(f"[PR37-A PREP] Saved {PACK_PATH}: tr={tr_imgs_a.shape} va={va_imgs_a.shape} ({time.time()-t0:.1f}s)", flush=True)

    # Pre-compute EXACT action L1 baselines on stratified 300-frame val eval set (30/task)
    def _norm(a: np.ndarray) -> np.ndarray:
        return np.clip(2.0 * (a - q01) / span - 1.0, -1.0, 1.0).astype(np.float32)

    tr_n = _norm(tr_acts_a)
    va_n = _norm(va_acts_a)
    val_idxs = np.concatenate([np.where(va_tids_a == tid)[0][::8][:30] for tid in range(10)])
    assert len(val_idxs) == 300

    glob_med = np.median(tr_n, axis=0)
    pt_med = {tid: np.median(tr_n[tr_tids_a == tid], axis=0) for tid in range(10)}
    fs_med = {
        (tid, sl): np.median(tr_n[(tr_tids_a == tid) & (tr_slot_a == sl)], axis=0)
        for tid in range(10) for sl in range(n_per_demo)
    }

    e_const = [float(np.mean(np.abs(glob_med - va_n[i]))) for i in val_idxs]
    e_pt = [float(np.mean(np.abs(pt_med[int(va_tids_a[i])] - va_n[i]))) for i in val_idxs]
    e_fs = [float(np.mean(np.abs(fs_med[(int(va_tids_a[i]), int(va_slot_a[i]))] - va_n[i]))) for i in val_idxs]

    # Also verify exact image-dependent VQA & Tool text-only ceiling on val_idxs
    va_gw = va_grip_a[:, 0] - va_grip_a[:, 1]
    vqa_bal = {
        "ee_x_right_rate": round(float(np.mean(va_ee_a[val_idxs, 0] >= task_med_ee[va_tids_a[val_idxs], 0])), 4),
        "ee_y_front_rate": round(float(np.mean(va_ee_a[val_idxs, 1] >= task_med_ee[va_tids_a[val_idxs], 1])), 4),
        "ee_z_high_rate": round(float(np.mean(va_ee_a[val_idxs, 2] >= task_med_ee[va_tids_a[val_idxs], 2])), 4),
        "grip_open_rate": round(float(np.mean(va_gw[val_idxs] >= task_med_gw[va_tids_a[val_idxs]])), 4),
    }

    baselines = {
        "n_train": int(len(tr_imgs_a)),
        "n_val_total": int(len(va_imgs_a)),
        "n_val_eval": int(len(val_idxs)),
        "val_eval_idxs": val_idxs.tolist(),
        "constant_median_l1": round(float(np.mean(e_const)), 4),
        "pertask_median_l1": round(float(np.mean(e_pt)), 4),
        "frame_aware_median_l1": round(float(np.mean(e_fs)), 4),
        "val_vqa_label_balance": vqa_bal,
        "script_sha256": SCRIPT_SHA256,
    }
    BASELINES_PATH.write_text(json.dumps(baselines, indent=2))
    print(f"[PR37-A BASELINES] {json.dumps({k:v for k,v in baselines.items() if k!='val_eval_idxs'}, indent=2)}", flush=True)

    # Non-tautological Control 2: Per-Axis Raw-Pixel 5F-CV probes on REL_680
    items = json.loads(REL680_PATH.read_text())["items"]
    img_cache: Dict[str, np.ndarray] = {}
    X_pix = []
    for it in items:
        fn = it["img_file"]
        if fn not in img_cache:
            im = ImageOps.mirror(Image.open(FRESH_DIR / fn).convert("RGB")).resize((32, 32), Image.BICUBIC)
            img_cache[fn] = (np.asarray(im, dtype=np.float32).reshape(-1) / 255.0)
        X_pix.append(img_cache[fn])
    X_pix_a = np.stack(X_pix, axis=0)  # (680, 3072)

    per_axis_pix = {}
    for ax in ("rel_swap_lr", "rel_swap_depth", "presence_and", "negated_missing"):
        idx = np.array([i for i, it in enumerate(items) if it["axis"] == ax], dtype=int)
        y = np.array([int(items[i]["label"]) for i in idx], dtype=np.int32)
        rms = np.array([int(items[i]["room_ord"]) for i in idx], dtype=np.int32)
        flds = rms % 5
        preds = np.zeros(len(idx), dtype=np.int32)
        probs = np.zeros(len(idx), dtype=np.float64)
        for f in range(5):
            te = (flds == f)
            p, pr = _fit_l2_logreg(X_pix_a[idx[~te]], y[~te], X_pix_a[idx[te]])
            probs[te] = p
            preds[te] = pr
        per_axis_pix[ax] = {
            "n": int(len(idx)),
            "k": int(np.sum(preds == y)),
            "acc": round(float(np.mean(preds == y)), 4),
            "auroc": round(_auroc_binary(y, probs), 4),
            "note": "identical images per pair (50% by design)" if ax.startswith("rel_swap") else "intact vs deleted frames differ visually",
        }
    out_pix = {
        "per_axis_pixel_5fcv": per_axis_pix,
        "pooled_acc": round(float(np.mean([v["acc"] for v in per_axis_pix.values()])), 4),
        "script_sha256": SCRIPT_SHA256,
    }
    (OUT_DIR / "control_per_axis_pixel.json").write_text(json.dumps(out_pix, indent=2))
    print(f"[PR37-A PER-AXIS PIXEL] {json.dumps(out_pix, indent=2)}", flush=True)


# ===========================================================================
# SHARED REL_680 EXTRACTOR (REAL OR GRAY-128 BLANK IMAGE)
# ===========================================================================
def _eval_qwen35_rel680(model, proc, items: List[dict], blank_image: bool = False) -> Dict[str, Any]:
    import torch
    from PIL import Image, ImageOps

    model.eval()
    n_layers = int(model.config.text_config.num_hidden_layers)
    d_idx = {
        "d25": max(1, n_layers // 4),
        "d50": max(1, n_layers // 2),
        "d75": max(1, (3 * n_layers) // 4),
        "d100": n_layers,
    }
    tok = proc.tokenizer
    yes_ids = sorted({tok.encode(s, add_special_tokens=False)[0] for s in ("Yes", " Yes", "yes", " yes") if tok.encode(s, add_special_tokens=False)})
    no_ids = sorted({tok.encode(s, add_special_tokens=False)[0] for s in ("No", " No", "no", " no") if tok.encode(s, add_special_tokens=False)})

    img_cache: Dict[str, Image.Image] = {}
    gray_im = Image.new("RGB", (224, 224), (128, 128, 128))
    feats = {dn: [] for dn in DEPTH_NAMES}
    zs_ok, zs_scores, zs_yn = [], [], []
    y_all = np.array([int(it["label"]) for it in items], dtype=np.int32)
    axes = [it["axis"] for it in items]

    with torch.no_grad():
        for it in items:
            if blank_image:
                im = gray_im
            else:
                fn = it["img_file"]
                if fn not in img_cache:
                    img_cache[fn] = ImageOps.mirror(Image.open(FRESH_DIR / fn).convert("RGB")).resize((224, 224), Image.BICUBIC)
                im = img_cache[fn]

            msgs = [{"role": "user", "content": [{"type": "image", "image": im}, {"type": "text", "text": it["question"]}]}]
            try:
                prompt_str = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
            except TypeError:
                prompt_str = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            inp = proc(text=[prompt_str], images=[im], return_tensors="pt").to("cuda")
            out = model(**inp, output_hidden_states=True, use_cache=False)
            hs = out.hidden_states
            for dn, li in d_idx.items():
                feats[dn].append(hs[li][0].float().mean(dim=0).cpu().numpy())

            logits = out.logits[0, -1].float()
            probs = torch.softmax(logits, dim=-1)
            p_yes = float(probs[yes_ids].sum().item())
            p_no = float(probs[no_ids].sum().item())
            yn_mass = p_yes + p_no
            zs_yn.append(yn_mass)
            zs_scores.append(math.log(p_yes + 1e-12) - math.log(p_no + 1e-12))
            if yn_mass < 0.01:
                zs_ok.append(0)
            else:
                pred = 1 if p_yes >= p_no else 0
                zs_ok.append(int(pred == int(it["label"])))

    feats_np = {dn: np.stack(feats[dn], axis=0) for dn in DEPTH_NAMES}
    probe_res = _eval_nested_cv_with_selectivity(feats_np, items)
    zs_by_axis = {}
    for ax in ("rel_swap_lr", "rel_swap_depth", "presence_and", "negated_missing"):
        idx = np.array([i for i, a in enumerate(axes) if a == ax], dtype=int)
        zs_by_axis[ax] = {
            "strict_acc": round(float(np.mean([zs_ok[i] for i in idx])), 4),
            "logodds_auroc": round(_auroc_binary(y_all[idx], np.array([zs_scores[i] for i in idx])), 4),
        }
    return {
        "rel680_probe": probe_res,
        "rel680_zeroshot": {
            "strict_acc": round(float(np.mean(zs_ok)), 4),
            "strict_k": int(sum(zs_ok)),
            "n": len(items),
            "logodds_auroc": round(_auroc_binary(y_all, np.array(zs_scores)), 4),
            "mean_yn_mass": round(float(np.mean(zs_yn)), 4),
            "strict_ok_vec": zs_ok,
            "by_axis": zs_by_axis,
        },
    }


def _eval_vla_rel680_blank(model_name: str, items: List[dict]) -> Dict[str, Any]:
    """Non-tautological blank-image LM evaluation for 7.5B Prismatic / OpenVLA-OFT (exact PR36-A loader)."""
    import torch
    from PIL import Image
    from revival_r32_b_cognitive_erosion_and_oft import _load_stage_vla_model
    from revival_r34_a_openvla_oft_full_audit import _load_oft_model_and_heads
    from revival_r35_a_unconfounded_cognition_and_oft import _patch_oft_bidirectional_sdpa

    is_oft = (model_name == "stage2_openvla_oft_bidir")
    if is_oft:
        model, proc, _, _, _ = _load_oft_model_and_heads(load_heads=False, num_images=1)
        _patch_oft_bidirectional_sdpa(model)
    else:
        proc, model, _ = _load_stage_vla_model(model_name)

    yes_id = proc.tokenizer.encode("Yes", add_special_tokens=False)[-1]
    no_id = proc.tokenizer.encode("No", add_special_tokens=False)[-1]
    gray_im = Image.new("RGB", (224, 224), (128, 128, 128))
    feats = {dn: [] for dn in DEPTH_NAMES}
    zs_ok, zs_scores, zs_yn = [], [], []
    y_all = np.array([int(it["label"]) for it in items], dtype=np.int32)
    axes = [it["axis"] for it in items]

    with torch.no_grad():
        for it in items:
            prompt = f"In: {it['question']}\nOut:"
            inp = proc(prompt, gray_im).to("cuda", dtype=torch.bfloat16)
            if is_oft:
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
            for frac, dn in zip((0.25, 0.50, 0.75, 1.00), DEPTH_NAMES):
                li = max(1, min(n_layers, int(round(frac * n_layers))))
                feats[dn].append(hs[li][0].float().mean(dim=0).cpu().numpy())
            logits = out.logits[0, -1].float()
            probs = torch.softmax(logits, dim=-1)
            py = float(probs[yes_id].item())
            pn = float(probs[no_id].item())
            ym = py + pn
            lo = float((logits[yes_id] - logits[no_id]).item())
            zs_yn.append(ym)
            zs_scores.append(lo)
            zs_ok.append(0 if ym < 0.01 else int((1 if lo >= 0.0 else 0) == int(it["label"])))

    del model
    torch.cuda.empty_cache()
    feats_np = {dn: np.stack(feats[dn], axis=0) for dn in DEPTH_NAMES}
    probe_res = _eval_nested_cv_with_selectivity(feats_np, items)
    return {
        "rel680_probe": probe_res,
        "rel680_zeroshot": {
            "strict_acc": round(float(np.mean(zs_ok)), 4),
            "strict_k": int(sum(zs_ok)),
            "n": len(items),
            "logodds_auroc": round(_auroc_binary(y_all, np.array(zs_scores)), 4),
            "mean_yn_mass": round(float(np.mean(zs_yn)), 4),
            "by_axis": {
                ax: {
                    "strict_acc": round(float(np.mean([zs_ok[i] for i, a in enumerate(axes) if a == ax])), 4),
                    "logodds_auroc": round(_auroc_binary(
                        y_all[[i for i, a in enumerate(axes) if a == ax]],
                        np.array([zs_scores[i] for i, a in enumerate(axes) if a == ax]),
                    ), 4),
                }
                for ax in ("rel_swap_lr", "rel_swap_depth", "presence_and", "negated_missing")
            },
        },
    }


def run_blank_lm(which: str) -> None:
    import torch

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    items = json.loads(REL680_PATH.read_text())["items"]

    if which == "qwen35":
        from transformers import AutoModelForImageTextToText, AutoProcessor
        out_all = {}
        for mkey, repo_id in (("base_qwen35_4b", "Qwen/Qwen3.5-4B"), ("fast_rua_4b", "Haodong082399/Fast-RUA-4B-SFT")):
            t0 = time.time()
            lp = _resolve_hf_snapshot(repo_id)
            proc = AutoProcessor.from_pretrained(lp, local_files_only=True)
            model = AutoModelForImageTextToText.from_pretrained(lp, dtype=torch.bfloat16, device_map="cuda", local_files_only=True)
            res = _eval_qwen35_rel680(model, proc, items, blank_image=True)
            res["elapsed_sec"] = round(time.time() - t0, 1)
            out_all[mkey] = res
            print(f"[PR37-A BLANK {mkey}] CV={res['rel680_probe']['nested_acc']:.4f} ZS={res['rel680_zeroshot']['strict_acc']:.4f} AUC={res['rel680_zeroshot']['logodds_auroc']:.4f}", flush=True)
            del model
            torch.cuda.empty_cache()
        out_all["script_sha256"] = SCRIPT_SHA256
        (OUT_DIR / "control_blank_lm_qwen35.json").write_text(json.dumps(out_all, indent=2))
    else:
        out_all = {}
        for mkey in ("stage0_prismatic", "stage2_openvla_oft_bidir"):
            t0 = time.time()
            res = _eval_vla_rel680_blank(mkey, items)
            res["elapsed_sec"] = round(time.time() - t0, 1)
            out_all[mkey] = res
            print(f"[PR37-A BLANK {mkey}] CV={res['rel680_probe']['nested_acc']:.4f} ZS={res['rel680_zeroshot']['strict_acc']:.4f} AUC={res['rel680_zeroshot']['logodds_auroc']:.4f}", flush=True)
        out_all["script_sha256"] = SCRIPT_SHA256
        (OUT_DIR / "control_blank_lm_vla.json").write_text(json.dumps(out_all, indent=2))


# ===========================================================================
# STAGE 2: 3-SEED SAME-BASE QWEN3.5-4B CAUSAL COUPLING + REAL L2-KI FACTORIAL
# ===========================================================================
class SimpleLoRALinear(object):
    pass


def _wrap_qwen35_lora(model, rank: int = 16, alpha: float = 32.0):
    import torch
    import torch.nn as nn

    class LoRALinear(nn.Module):
        def __init__(self, base: nn.Linear, r: int, al: float):
            super().__init__()
            self.base = base
            for p in self.base.parameters():
                p.requires_grad_(False)
            self.scale = al / r
            dev, dt = base.weight.device, base.weight.dtype
            self.A = nn.Linear(base.in_features, r, bias=False, device=dev, dtype=dt)
            self.B = nn.Linear(r, base.out_features, bias=False, device=dev, dtype=dt)
            nn.init.kaiming_uniform_(self.A.weight, a=math.sqrt(5))
            nn.init.zeros_(self.B.weight)

        def forward(self, x):
            return self.base(x) + self.B(self.A(x)) * self.scale

    for p in model.parameters():
        p.requires_grad_(False)
    lm_layers = model.model.language_model.layers
    targets = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
    lora_params = []
    wrapped = 0
    for layer in lm_layers:
        for sub_name in ("self_attn", "linear_attn", "mlp"):
            sub = getattr(layer, sub_name, None)
            if sub is None:
                continue
            for tname in targets:
                mod = getattr(sub, tname, None)
                if isinstance(mod, nn.Linear):
                    lo = LoRALinear(mod, rank, alpha)
                    setattr(sub, tname, lo)
                    lora_params.extend(list(lo.A.parameters()) + list(lo.B.parameters()))
                    wrapped += 1
    assert wrapped >= 64, f"Expected >=64 LoRA modules, wrapped {wrapped}"
    return lora_params


def _make_image_dependent_vqa(
    ee: np.ndarray, gw: float, med_ee: np.ndarray, med_gw: float, rng: np.random.Generator,
) -> Tuple[str, str]:
    """100% image-dependent visual-state VQA balanced 50/50 per task (impossible from text alone!)."""
    q_idx = int(rng.integers(0, 4))
    if q_idx == 0:
        q = "Look carefully at the robot arm in the image. Is the gripper currently in the right half of its workspace for this task? Answer Yes or No."
        a = "Yes" if float(ee[0]) >= float(med_ee[0]) else "No"
    elif q_idx == 1:
        q = "Look carefully at the robot arm in the image. Is the gripper currently closer to the front of the workspace than average for this task? Answer Yes or No."
        a = "Yes" if float(ee[1]) >= float(med_ee[1]) else "No"
    elif q_idx == 2:
        q = "Look carefully at the robot arm in the image. Is the robot end-effector currently raised high above the table? Answer Yes or No."
        a = "Yes" if float(ee[2]) >= float(med_ee[2]) else "No"
    else:
        q = "Look carefully at the robot gripper fingers in the image. Are the gripper fingers currently open? Answer Yes or No."
        a = "Yes" if float(gw) >= float(med_gw) else "No"
    return q, a


def _make_grounded_tool_json(
    slug: str, ee: np.ndarray, gw: float, slot: int, med_ee: np.ndarray, med_gw: float,
) -> str:
    """Non-trivial image-dependent grounded tool call JSON (requires perceiving arm position, gripper, and stage)."""
    _, tool_name = LIBERO_GOAL_SLUGS[slug]
    grip_s = "open" if float(gw) >= float(med_gw) else "closed"
    qx = "R" if float(ee[0]) >= float(med_ee[0]) else "L"
    qy = "F" if float(ee[1]) >= float(med_ee[1]) else "B"
    quad_s = f"{qy}{qx}"
    h_s = "high" if float(ee[2]) >= float(med_ee[2]) else "low"
    st_s = "early" if slot < 8 else ("mid" if slot < 17 else "late")
    return json.dumps({"tool": tool_name, "grip": grip_s, "quad": quad_s, "height": h_s, "stage": st_s})


def run_causal_arm(arm: str, seed: int, steps: int = 1000, batch_size: int = 8) -> None:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from PIL import Image
    from transformers import AutoModelForImageTextToText, AutoProcessor

    assert arm in CAUSAL_ARMS
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"

    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)

    pack = np.load(PACK_PATH, allow_pickle=True)
    baselines = json.loads(BASELINES_PATH.read_text())
    tr_imgs, tr_acts, tr_tids = pack["tr_imgs"], pack["tr_acts"], pack["tr_tids"]
    tr_ee, tr_ori, tr_grip, tr_slot = pack["tr_ee"], pack["tr_ori"], pack["tr_grip"], pack["tr_slot"]
    va_imgs, va_acts, va_tids = pack["va_imgs"], pack["va_acts"], pack["va_tids"]
    va_ee, va_ori, va_grip, va_slot = pack["va_ee"], pack["va_ori"], pack["va_grip"], pack["va_slot"]
    task_names = [str(s) for s in pack["task_names"]]
    q01, span = pack["q01"], pack["span"]
    task_med_ee, task_med_gw = pack["task_med_ee"], pack["task_med_gw"]
    tr_gw = tr_grip[:, 0] - tr_grip[:, 1]
    va_gw = va_grip[:, 0] - va_grip[:, 1]
    val_eval_idxs = np.array(baselines["val_eval_idxs"], dtype=int)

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
    act_tok_offset = vocab_size - 2048

    # ALL FIVE ARMS train active rank-16 LoRA on the VLM! (Zero frozen-backbone cheat!)
    lora_params = _wrap_qwen35_lora(model, rank=16, alpha=32.0)
    init_lora_B_norm = float(sum(p.detach().float().norm().item() ** 2 for p in lora_params) ** 0.5)

    is_cont = arm in ("l1_cont_0vqa", "l1_cont_50vqa", "l2_ki_real")
    is_ki = (arm == "l2_ki_real")
    has_vqa = arm in ("l1_cont_50vqa", "l2_ki_real")
    is_acttok = (arm == "l1_acttok_0vqa")
    is_tool = (arm == "l4_tool_grounded")

    train_params = list(lora_params)
    act_head = None
    if is_cont:
        act_head = nn.Sequential(
            nn.LayerNorm(hid_dim),
            nn.Linear(hid_dim, 512),
            nn.GELU(),
            nn.Linear(512, 512),
            nn.GELU(),
            nn.Linear(512, 7),
        ).to("cuda", dtype=torch.float32)
        train_params.extend(list(act_head.parameters()))

    lr_max = 3e-4
    opt = torch.optim.AdamW(train_params, lr=lr_max, weight_decay=1e-4)

    def _lr_lambda(st: int) -> float:
        if st < 50:
            return float(st + 1) / 50.0
        prog = float(st - 50) / max(1, steps - 50)
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, _lr_lambda)

    def _motor_prompt(tid: int, ee: np.ndarray, ori: np.ndarray, gr: np.ndarray) -> str:
        canon = LIBERO_GOAL_SLUGS[task_names[tid]][0]
        return (
            f"Robot state: ee=({ee[0]:+.2f},{ee[1]:+.2f},{ee[2]:+.2f}), "
            f"ori=({ori[0]:+.2f},{ori[1]:+.2f},{ori[2]:+.2f}), "
            f"grip=({gr[0]:+.3f},{gr[1]:+.3f}). "
            f"What 7D action should the robot take to {canon}?"
        )

    def _chat_str(im: Image.Image, user_txt: str) -> str:
        msgs = [{"role": "user", "content": [{"type": "image", "image": im}, {"type": "text", "text": user_txt}]}]
        try:
            return proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            return proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

    def _encode_batch_prompts(ims: List[Image.Image], txts: List[str]):
        """Left-padded prompt batch so position -1 is ALWAYS the exact final prompt token for every item!"""
        proc.tokenizer.padding_side = "left"
        pstrs = [_chat_str(im, t) for im, t in zip(ims, txts)]
        return proc(text=pstrs, images=ims, padding=True, return_tensors="pt").to("cuda")

    def _encode_batch_sft(ims: List[Image.Image], txts: List[str], targets: List[str]):
        """Right-padded SFT batch masking prompt tokens and pad tokens with -100."""
        proc.tokenizer.padding_side = "right"
        eos = proc.tokenizer.eos_token or ""
        pstrs = [_chat_str(im, t) for im, t in zip(ims, txts)]
        fstrs = [p + tg + eos for p, tg in zip(pstrs, targets)]
        # Exact per-sample prompt token lengths (with images!)
        p_lens = [int(proc(text=[p], images=[im], return_tensors="pt")["input_ids"].shape[1]) for p, im in zip(pstrs, ims)]
        inp_f = proc(text=fstrs, images=ims, padding=True, return_tensors="pt").to("cuda")
        labels = inp_f["input_ids"].clone()
        labels[inp_f["attention_mask"] == 0] = -100
        for bi, pl in enumerate(p_lens):
            labels[bi, :pl] = -100
        return inp_f, labels

    t0 = time.time()
    motor_losses, aux_losses = [], []
    model.train()
    if act_head is not None:
        act_head.train()
    opt.zero_grad()

    n_tr = len(tr_imgs)
    for step in range(1, steps + 1):
        idxs = rng.integers(0, n_tr, size=batch_size)
        ims = [Image.fromarray(tr_imgs[i]).resize((224, 224), Image.BICUBIC) for i in idxs]
        step_m, step_a = 0.0, 0.0

        if is_acttok:
            txts = [_motor_prompt(int(tr_tids[i]), tr_ee[i], tr_ori[i], tr_grip[i]) for i in idxs]
            inp = _encode_batch_prompts(ims, txts)
            bins = np.stack([_bin_act(tr_acts_n[i]) for i in idxs], axis=0)  # (B, 7)
            act_ids = torch.tensor(act_tok_offset + bins, device="cuda", dtype=torch.long)
            full_ids = torch.cat([inp["input_ids"], act_ids], dim=1)
            full_mask = torch.cat([inp["attention_mask"], torch.ones_like(act_ids)], dim=1)
            labels = torch.full_like(full_ids, -100)
            labels[:, -7:] = act_ids
            fwd_kw = {k: v for k, v in inp.items() if k not in ("input_ids", "attention_mask")}
            for tk in ("token_type_ids", "mm_token_type_ids"):
                if tk in fwd_kw and fwd_kw[tk] is not None:
                    fwd_kw[tk] = torch.cat([fwd_kw[tk], torch.zeros_like(act_ids)], dim=1)
            out = model(input_ids=full_ids, attention_mask=full_mask, labels=labels, use_cache=False, **fwd_kw)
            out.loss.backward()
            step_m = float(out.loss.item())

        elif is_cont:
            if has_vqa:
                # 4 motor samples + 4 real image-dependent VQA samples per batch!
                m_idxs = idxs[: batch_size // 2]
                v_idxs = idxs[batch_size // 2 :]
                m_ims = ims[: batch_size // 2]
                v_ims = ims[batch_size // 2 :]

                # 1) Motor branch (coupled for l1_cont_50vqa, STOP-GRAD for l2_ki_real!)
                m_txts = [_motor_prompt(int(tr_tids[i]), tr_ee[i], tr_ori[i], tr_grip[i]) for i in m_idxs]
                inp_m = _encode_batch_prompts(m_ims, m_txts)
                if is_ki:
                    with torch.no_grad():
                        out_m = model(**inp_m, output_hidden_states=True, use_cache=False)
                    h_m = out_m.hidden_states[-1][:, -1, :].detach().float()
                else:
                    out_m = model(**inp_m, output_hidden_states=True, use_cache=False)
                    h_m = out_m.hidden_states[-1][:, -1, :].float()
                pred_a = act_head(h_m)
                tgt_a = torch.tensor(tr_acts_n[m_idxs], device="cuda", dtype=torch.float32)
                l_m = F.l1_loss(pred_a, tgt_a)
                (0.5 * l_m).backward()
                step_m = float(l_m.item())

                # 2) REAL image-dependent VQA branch (ACTIVE on VLM LoRA for BOTH l1_cont_50vqa & l2_ki_real!)
                v_qs, v_as = [], []
                for i in v_idxs:
                    tid = int(tr_tids[i])
                    q, a = _make_image_dependent_vqa(tr_ee[i], float(tr_gw[i]), task_med_ee[tid], float(task_med_gw[tid]), rng)
                    v_qs.append(q); v_as.append(a)
                inp_v, lbl_v = _encode_batch_sft(v_ims, v_qs, v_as)
                out_v = model(**inp_v, labels=lbl_v, use_cache=False)
                (0.5 * out_v.loss).backward()
                step_a = float(out_v.loss.item())
            else:
                # 0%-VQA coupled continuous BC
                m_txts = [_motor_prompt(int(tr_tids[i]), tr_ee[i], tr_ori[i], tr_grip[i]) for i in idxs]
                inp_m = _encode_batch_prompts(ims, m_txts)
                out_m = model(**inp_m, output_hidden_states=True, use_cache=False)
                h_m = out_m.hidden_states[-1][:, -1, :].float()
                pred_a = act_head(h_m)
                tgt_a = torch.tensor(tr_acts_n[idxs], device="cuda", dtype=torch.float32)
                l_m = F.l1_loss(pred_a, tgt_a)
                l_m.backward()
                step_m = float(l_m.item())

        elif is_tool:
            # Non-trivial image-dependent grounded tool SFT (RGB + instruction ONLY, zero proprio!)
            t_txts, t_js = [], []
            for i in idxs:
                tid = int(tr_tids[i])
                slug = task_names[tid]
                canon = LIBERO_GOAL_SLUGS[slug][0]
                t_txts.append(
                    f"You are a Robot-Use Agent. User instruction: \"{canon}\". "
                    "Inspect the image and output ONLY the grounded JSON state and tool call."
                )
                t_js.append(_make_grounded_tool_json(slug, tr_ee[i], float(tr_gw[i]), int(tr_slot[i]), task_med_ee[tid], float(task_med_gw[tid])))
            inp_t, lbl_t = _encode_batch_sft(ims, t_txts, t_js)
            out_t = model(**inp_t, labels=lbl_t, use_cache=False)
            out_t.loss.backward()
            step_m = float(out_t.loss.item())

        torch.nn.utils.clip_grad_norm_(train_params, 1.0)
        opt.step()
        sched.step()
        opt.zero_grad()
        motor_losses.append(step_m)
        if has_vqa:
            aux_losses.append(step_a)
        if step in (1, 100, 250, 500, 750, steps):
            print(f"[PR37-A {arm} s{seed}] step {step}/{steps} m_loss={step_m:.4f} vqa={step_a:.4f} ({time.time()-t0:.1f}s)", flush=True)

    # Measure exact LoRA weight movement (proving real VLM adaptation on L2-KI & L4-Tool!)
    final_lora_norm = float(sum(p.detach().float().norm().item() ** 2 for p in lora_params) ** 0.5)
    # Also B-matrix norm (starts at exact 0.0!)
    b_norm = float(sum(p.detach().float().norm().item() ** 2 for i, p in enumerate(lora_params) if i % 2 == 1) ** 0.5)

    # Evaluate strictly held-out LIBERO-Goal validation fidelity (300 stratified frames from demo_40..49!)
    model.eval()
    if act_head is not None:
        act_head.eval()
    val_metrics: Dict[str, Any] = {"n_val": int(len(val_eval_idxs))}

    if is_cont:
        l1_errs = []
        with torch.no_grad():
            for st in range(0, len(val_eval_idxs), 8):
                b_idx = val_eval_idxs[st : st + 8]
                b_ims = [Image.fromarray(va_imgs[i]).resize((224, 224), Image.BICUBIC) for i in b_idx]
                b_txts = [_motor_prompt(int(va_tids[i]), va_ee[i], va_ori[i], va_grip[i]) for i in b_idx]
                inp = _encode_batch_prompts(b_ims, b_txts)
                out = model(**inp, output_hidden_states=True, use_cache=False)
                pred_a = act_head(out.hidden_states[-1][:, -1, :].float()).cpu().numpy()
                for pa, i in zip(pred_a, b_idx):
                    l1_errs.append(float(np.mean(np.abs(pa - va_acts_n[i]))))
        val_metrics["heldout_action_l1_mean"] = round(float(np.mean(l1_errs)), 4)
        val_metrics["heldout_action_l1_std"] = round(float(np.std(l1_errs)), 4)
        val_metrics["beats_constant_median"] = bool(val_metrics["heldout_action_l1_mean"] < baselines["constant_median_l1"])
        val_metrics["beats_pertask_median"] = bool(val_metrics["heldout_action_l1_mean"] < baselines["pertask_median_l1"])
        val_metrics["beats_frame_aware_median"] = bool(val_metrics["heldout_action_l1_mean"] < baselines["frame_aware_median_l1"])
        val_metrics["heldout_action_l1_vec"] = [round(x, 5) for x in l1_errs]

    elif is_acttok:
        l1_errs = []
        with torch.no_grad():
            for st in range(0, len(val_eval_idxs), 8):
                b_idx = val_eval_idxs[st : st + 8]
                b_ims = [Image.fromarray(va_imgs[i]).resize((224, 224), Image.BICUBIC) for i in b_idx]
                b_txts = [_motor_prompt(int(va_tids[i]), va_ee[i], va_ori[i], va_grip[i]) for i in b_idx]
                inp = _encode_batch_prompts(b_ims, b_txts)
                bins = np.stack([_bin_act(va_acts_n[i]) for i in b_idx], axis=0)
                act_ids = torch.tensor(act_tok_offset + bins, device="cuda", dtype=torch.long)
                full_ids = torch.cat([inp["input_ids"], act_ids], dim=1)
                full_mask = torch.cat([inp["attention_mask"], torch.ones_like(act_ids)], dim=1)
                fwd_kw = {k: v for k, v in inp.items() if k not in ("input_ids", "attention_mask")}
                for tk in ("token_type_ids", "mm_token_type_ids"):
                    if tk in fwd_kw and fwd_kw[tk] is not None:
                        fwd_kw[tk] = torch.cat([fwd_kw[tk], torch.zeros_like(act_ids)], dim=1)
                out = model(input_ids=full_ids, attention_mask=full_mask, use_cache=False, **fwd_kw)
                act_logits = out.logits[:, -8:-1, act_tok_offset : act_tok_offset + 256]
                pred_bins = act_logits.argmax(dim=-1).cpu().numpy()
                pred_a = (pred_bins.astype(np.float32) / 255.0) * 2.0 - 1.0
                for pa, i in zip(pred_a, b_idx):
                    l1_errs.append(float(np.mean(np.abs(pa - va_acts_n[i]))))
        val_metrics["heldout_action_l1_mean"] = round(float(np.mean(l1_errs)), 4)
        val_metrics["heldout_action_l1_std"] = round(float(np.std(l1_errs)), 4)
        val_metrics["beats_constant_median"] = bool(val_metrics["heldout_action_l1_mean"] < baselines["constant_median_l1"])
        val_metrics["beats_pertask_median"] = bool(val_metrics["heldout_action_l1_mean"] < baselines["pertask_median_l1"])
        val_metrics["beats_frame_aware_median"] = bool(val_metrics["heldout_action_l1_mean"] < baselines["frame_aware_median_l1"])
        val_metrics["heldout_action_l1_vec"] = [round(x, 5) for x in l1_errs]

    if has_vqa:
        # Audit held-out image-dependent VQA accuracy (100 val frames, balanced!)
        tok = proc.tokenizer
        yes_ids = sorted({tok.encode(s, add_special_tokens=False)[0] for s in ("Yes", " Yes", "yes", " yes") if tok.encode(s, add_special_tokens=False)})
        no_ids = sorted({tok.encode(s, add_special_tokens=False)[0] for s in ("No", " No", "no", " no") if tok.encode(s, add_special_tokens=False)})
        vqa_ok = 0
        vrng = np.random.default_rng(777)
        with torch.no_grad():
            for i in val_eval_idxs[::3]:
                tid = int(va_tids[i])
                q, a_gt = _make_image_dependent_vqa(va_ee[i], float(va_gw[i]), task_med_ee[tid], float(task_med_gw[tid]), vrng)
                im = Image.fromarray(va_imgs[i]).resize((224, 224), Image.BICUBIC)
                inp = _encode_batch_prompts([im], [q])
                probs = torch.softmax(model(**inp, use_cache=False).logits[0, -1].float(), dim=-1)
                pred = "Yes" if float(probs[yes_ids].sum()) >= float(probs[no_ids].sum()) else "No"
                vqa_ok += int(pred == a_gt)
        val_metrics["heldout_img_vqa_acc"] = round(vqa_ok / 100.0, 4)

    if is_tool:
        # Audit non-trivial image-dependent JSON fields on 100 strictly held-out val frames!
        f_ok = {"tool": 0, "grip": 0, "quad": 0, "height": 0, "stage": 0, "exact_all": 0}
        with torch.no_grad():
            for i in val_eval_idxs[::3]:
                tid = int(va_tids[i])
                slug = task_names[tid]
                canon = LIBERO_GOAL_SLUGS[slug][0]
                gt_d = json.loads(_make_grounded_tool_json(slug, va_ee[i], float(va_gw[i]), int(va_slot[i]), task_med_ee[tid], float(task_med_gw[tid])))
                im = Image.fromarray(va_imgs[i]).resize((224, 224), Image.BICUBIC)
                q = f"You are a Robot-Use Agent. User instruction: \"{canon}\". Inspect the image and output ONLY the grounded JSON state and tool call."
                inp = _encode_batch_prompts([im], [q])
                gen = model.generate(**inp, max_new_tokens=64, do_sample=False)
                out_str = proc.tokenizer.decode(gen[0, inp["input_ids"].shape[1] :], skip_special_tokens=True).strip()
                try:
                    m = re.search(r"\{.*\}", out_str, re.S)
                    pd = json.loads(m.group(0)) if m else {}
                except Exception:
                    pd = {}
                all_m = True
                for fk in ("tool", "grip", "quad", "height", "stage"):
                    ok = (pd.get(fk) == gt_d[fk])
                    f_ok[fk] += int(ok)
                    all_m = all_m and ok
                f_ok["exact_all"] += int(all_m)
        val_metrics["heldout_grounded_tool_n"] = 100
        val_metrics["heldout_grounded_tool_acc"] = {k: round(v / 100.0, 4) for k, v in f_ok.items()}

    # Evaluate on zero-mirror REL_680 (exact matched mean(all_tokens) readout, nested CV, selectivity, ZS!)
    items = json.loads(REL680_PATH.read_text())["items"]
    proc.tokenizer.padding_side = "left"
    rel_res = _eval_qwen35_rel680(model, proc, items, blank_image=False)

    out_obj = {
        "arm": arm,
        "seed": seed,
        "base_model": "Qwen/Qwen3.5-4B",
        "steps": steps,
        "batch_size": batch_size,
        "elapsed_sec": round(time.time() - t0, 1),
        "training": {
            "motor_or_tool_loss_start": round(float(np.mean(motor_losses[:20])), 4),
            "motor_or_tool_loss_mid": round(float(np.mean(motor_losses[steps // 2 - 10 : steps // 2 + 10])), 4),
            "motor_or_tool_loss_end": round(float(np.mean(motor_losses[-20:])), 4),
            "aux_vqa_loss_start": round(float(np.mean(aux_losses[:20])), 4) if aux_losses else None,
            "aux_vqa_loss_end": round(float(np.mean(aux_losses[-20:])), 4) if aux_losses else None,
            "lora_B_l2_norm_moved": round(b_norm, 4),
            "lora_total_l2_norm": round(final_lora_norm, 4),
            "lora_init_l2_norm": round(init_lora_B_norm, 4),
            "val_metrics": val_metrics,
        },
        **rel_res,
        "script_sha256": SCRIPT_SHA256,
    }
    out_p = OUT_DIR / f"causal__{arm}__s{seed}.json"
    out_p.write_text(json.dumps(out_obj, indent=2))
    print(
        f"[PR37-A DONE {arm} s{seed}] CV={rel_res['rel680_probe']['nested_acc']:.4f} "
        f"sel={rel_res['rel680_probe']['selectivity']:+.4f} "
        f"ZS={rel_res['rel680_zeroshot']['strict_acc']:.4f} "
        f"AUC={rel_res['rel680_zeroshot']['logodds_auroc']:.4f} "
        f"B_norm={b_norm:.3f} val={ {k:v for k,v in val_metrics.items() if k!='heldout_action_l1_vec'} }",
        flush=True,
    )


# ===========================================================================
# STAGE 3: 3-SEED SUMMARY (SEED-LEVEL + POOLED + 85-ROOM + TOST + MOTOR PARITY)
# ===========================================================================
def run_summarize() -> None:
    from scipy.stats import binomtest, t as t_dist

    items = json.loads(REL680_PATH.read_text())["items"]
    rooms = np.array([int(it["room_ord"]) for it in items], dtype=int)
    baselines = json.loads(BASELINES_PATH.read_text())
    base_d = json.loads((REPO / "results/revival/r36_a_causal_coupling/ext__base_qwen35_4b.json").read_text())

    def _mcnemar_and_room(va: List[int], vb: List[int], seed_diffs: List[float], n_perm: int = 20000) -> Dict[str, Any]:
        a = np.asarray(va, dtype=int)
        b = np.asarray(vb, dtype=int)
        n = len(a)
        b10 = int(np.sum((a == 1) & (b == 0)))
        c01 = int(np.sum((a == 0) & (b == 1)))
        p_mcn = float(binomtest(min(b10, c01), b10 + c01, 0.5).pvalue) if (b10 + c01) > 0 else 1.0

        # Room-clustered permutation across 85 rooms (averaging across seeds per room!)
        n_seeds = n // 680
        room_rep = np.tile(rooms, n_seeds)
        r_diffs = np.array([float(np.mean(a[room_rep == r] - b[room_rep == r])) for r in range(85)])
        obs = float(np.mean(r_diffs))
        prng = np.random.default_rng(2027)
        signs = prng.choice([-1.0, 1.0], size=(n_perm, 85))
        nulls = (signs * r_diffs[None, :]).mean(axis=1)
        p_rm = float((np.sum(np.abs(nulls) >= abs(obs) - 1e-12) + 1) / (n_perm + 1))

        # Paired 3-seed t-test (df=2) + TOST +-0.05 on 85-room bootstrap
        sd_arr = np.asarray(seed_diffs, dtype=float)
        sd_mean = float(np.mean(sd_arr))
        sd_std = float(np.std(sd_arr, ddof=1)) if len(sd_arr) > 1 else 0.0
        if len(sd_arr) > 1 and sd_std > 1e-12:
            t_stat = sd_mean / (sd_std / math.sqrt(len(sd_arr)))
            p_seed_t = float(2.0 * (1.0 - t_dist.cdf(abs(t_stat), df=len(sd_arr) - 1)))
        else:
            p_seed_t = 1.0 if abs(sd_mean) < 1e-12 else 0.0

        # Cluster bootstrap TOST +-5 pts over 85 rooms
        b_idx = prng.integers(0, 85, size=(10000, 85))
        boot_m = r_diffs[b_idx].mean(axis=1)
        p_lo = float(np.mean(boot_m <= -0.05))
        p_hi = float(np.mean(boot_m >= 0.05))
        tost_p = max(p_lo, p_hi)

        return {
            "k_a": int(np.sum(a)), "k_b": int(np.sum(b)), "n": n,
            "rate_a": round(float(np.mean(a)), 4), "rate_b": round(float(np.mean(b)), 4),
            "diff": round(float(np.mean(a) - np.mean(b)), 4),
            "b": b10, "c": c01,
            "p_mcnemar": p_mcn,
            "p_85room": p_rm,
            "seed_diffs": [round(float(x), 4) for x in sd_arr],
            "seed_diff_mean": round(sd_mean, 4),
            "seed_diff_sd": round(sd_std, 4),
            "p_seed_t": round(p_seed_t, 5),
            "tost_pm5pt_p": round(tost_p, 5),
            "tost_equiv_pm5pt": bool(tost_p < 0.05),
        }

    arms_data: Dict[str, List[dict]] = {}
    arms_summary: Dict[str, Any] = {}
    for arm in CAUSAL_ARMS:
        slist = []
        for s in SEEDS:
            p = OUT_DIR / f"causal__{arm}__s{s}.json"
            if p.exists():
                slist.append(json.loads(p.read_text()))
        if not slist:
            continue
        arms_data[arm] = slist
        cvs = [d["rel680_probe"]["nested_acc"] for d in slist]
        sels = [d["rel680_probe"]["selectivity"] for d in slist]
        zss = [d["rel680_zeroshot"]["strict_acc"] for d in slist]
        aucs = [d["rel680_zeroshot"]["logodds_auroc"] for d in slist]
        yns = [d["rel680_zeroshot"]["mean_yn_mass"] for d in slist]
        bnorms = [d["training"]["lora_B_l2_norm_moved"] for d in slist]
        l1s = [d["training"]["val_metrics"]["heldout_action_l1_mean"] for d in slist if "heldout_action_l1_mean" in d["training"]["val_metrics"]]
        vqas = [d["training"]["val_metrics"]["heldout_img_vqa_acc"] for d in slist if "heldout_img_vqa_acc" in d["training"]["val_metrics"]]
        tools = [d["training"]["val_metrics"]["heldout_grounded_tool_acc"] for d in slist if "heldout_grounded_tool_acc" in d["training"]["val_metrics"]]
        arms_summary[arm] = {
            "n_seeds": len(slist),
            "nested_acc_mean": round(float(np.mean(cvs)), 4), "nested_acc_sd": round(float(np.std(cvs, ddof=1)) if len(cvs) > 1 else 0.0, 4),
            "nested_acc_per_seed": cvs,
            "selectivity_mean": round(float(np.mean(sels)), 4), "selectivity_sd": round(float(np.std(sels, ddof=1)) if len(sels) > 1 else 0.0, 4),
            "zs_strict_mean": round(float(np.mean(zss)), 4), "zs_strict_sd": round(float(np.std(zss, ddof=1)) if len(zss) > 1 else 0.0, 4),
            "zs_strict_per_seed": zss,
            "zs_auroc_mean": round(float(np.mean(aucs)), 4), "zs_auroc_sd": round(float(np.std(aucs, ddof=1)) if len(aucs) > 1 else 0.0, 4),
            "zs_yn_mean": round(float(np.mean(yns)), 4),
            "lora_B_norm_mean": round(float(np.mean(bnorms)), 4),
            "action_l1_mean": round(float(np.mean(l1s)), 4) if l1s else None,
            "action_l1_sd": round(float(np.std(l1s, ddof=1)) if len(l1s) > 1 else 0.0, 4) if l1s else None,
            "action_l1_per_seed": l1s if l1s else None,
            "all_seeds_beat_frame_aware": bool(all(x < baselines["frame_aware_median_l1"] for x in l1s)) if l1s else None,
            "heldout_img_vqa_mean": round(float(np.mean(vqas)), 4) if vqas else None,
            "heldout_grounded_tool_mean": {
                k: round(float(np.mean([t[k] for t in tools])), 4) for k in tools[0]
            } if tools else None,
        }

    def _pool_cv(arm: str) -> List[int]:
        return [x for d in arms_data[arm] for x in d["rel680_probe"]["nested_ok_vec"]]

    def _pool_zs(arm: str) -> List[int]:
        return [x for d in arms_data[arm] for x in d["rel680_zeroshot"]["strict_ok_vec"]]

    base_cv_3 = base_d["rel680_probe"].get("nested_ok_vec", base_d["rel680_probe"]["ok_vec"]) * len(SEEDS)
    base_cv_r = base_d["rel680_probe"]["nested_acc"]

    contrasts: Dict[str, Any] = {}
    if all(a in arms_data and len(arms_data[a]) == 3 for a in CAUSAL_ARMS):
        contrasts["H_R37_1_ki_real_vs_l1_50vqa_cv"] = _mcnemar_and_room(
            _pool_cv("l2_ki_real"), _pool_cv("l1_cont_50vqa"),
            [a - b for a, b in zip(arms_summary["l2_ki_real"]["nested_acc_per_seed"], arms_summary["l1_cont_50vqa"]["nested_acc_per_seed"])],
        )
        contrasts["H_R37_2_ki_real_vs_l1_50vqa_zs"] = _mcnemar_and_room(
            _pool_zs("l2_ki_real"), _pool_zs("l1_cont_50vqa"),
            [a - b for a, b in zip(arms_summary["l2_ki_real"]["zs_strict_per_seed"], arms_summary["l1_cont_50vqa"]["zs_strict_per_seed"])],
        )
        contrasts["H_R37_3_l4_tool_vs_l1_cont_0vqa_cv"] = _mcnemar_and_room(
            _pool_cv("l4_tool_grounded"), _pool_cv("l1_cont_0vqa"),
            [a - b for a, b in zip(arms_summary["l4_tool_grounded"]["nested_acc_per_seed"], arms_summary["l1_cont_0vqa"]["nested_acc_per_seed"])],
        )
        contrasts["H_R37_4_l4_tool_vs_l1_cont_0vqa_zs"] = _mcnemar_and_room(
            _pool_zs("l4_tool_grounded"), _pool_zs("l1_cont_0vqa"),
            [a - b for a, b in zip(arms_summary["l4_tool_grounded"]["zs_strict_per_seed"], arms_summary["l1_cont_0vqa"]["zs_strict_per_seed"])],
        )
        contrasts["H_R37_5_l4_tool_vs_l1_acttok_zs"] = _mcnemar_and_room(
            _pool_zs("l4_tool_grounded"), _pool_zs("l1_acttok_0vqa"),
            [a - b for a, b in zip(arms_summary["l4_tool_grounded"]["zs_strict_per_seed"], arms_summary["l1_acttok_0vqa"]["zs_strict_per_seed"])],
        )
        contrasts["H_R37_6_l4_tool_vs_l1_acttok_cv"] = _mcnemar_and_room(
            _pool_cv("l4_tool_grounded"), _pool_cv("l1_acttok_0vqa"),
            [a - b for a, b in zip(arms_summary["l4_tool_grounded"]["nested_acc_per_seed"], arms_summary["l1_acttok_0vqa"]["nested_acc_per_seed"])],
        )
        contrasts["H_R37_7_l4_tool_vs_base_cv"] = _mcnemar_and_room(
            _pool_cv("l4_tool_grounded"), base_cv_3,
            [a - base_cv_r for a in arms_summary["l4_tool_grounded"]["nested_acc_per_seed"]],
        )
        contrasts["H_R37_8_ki_real_vs_base_cv"] = _mcnemar_and_room(
            _pool_cv("l2_ki_real"), base_cv_3,
            [a - base_cv_r for a in arms_summary["l2_ki_real"]["nested_acc_per_seed"]],
        )
        contrasts["H_R37_9_base_vs_l1_50vqa_cv"] = _mcnemar_and_room(
            base_cv_3, _pool_cv("l1_cont_50vqa"),
            [base_cv_r - b for b in arms_summary["l1_cont_50vqa"]["nested_acc_per_seed"]],
        )
        # H-R37-10: motor L1 parity between l2_ki_real and l1_cont_50vqa across 3 seeds x 300 frames = 900
        v_ki = np.concatenate([d["training"]["val_metrics"]["heldout_action_l1_vec"] for d in arms_data["l2_ki_real"]])
        v_l1 = np.concatenate([d["training"]["val_metrics"]["heldout_action_l1_vec"] for d in arms_data["l1_cont_50vqa"]])
        diff_m = v_ki - v_l1
        obs_m = float(np.mean(diff_m))
        prng = np.random.default_rng(2027)
        null_m = (prng.choice([-1.0, 1.0], size=(20000, len(diff_m))) * diff_m[None, :]).mean(axis=1)
        p_m = float((np.sum(np.abs(null_m) >= abs(obs_m) - 1e-12) + 1) / 20001)
        contrasts["H_R37_10_motor_ki_real_vs_l1_50vqa_l1"] = {
            "mean_ki": round(float(np.mean(v_ki)), 4),
            "mean_l1_50vqa": round(float(np.mean(v_l1)), 4),
            "diff_ki_minus_l1": round(obs_m, 4),
            "n": int(len(diff_m)),
            "p_perm": p_m,
        }

    blank_lm = {}
    for fn in ("control_blank_lm_qwen35.json", "control_blank_lm_vla.json"):
        p = OUT_DIR / fn
        if p.exists():
            d = json.loads(p.read_text())
            for k, v in d.items():
                if k != "script_sha256":
                    blank_lm[k] = {
                        "nested_acc": v["rel680_probe"]["nested_acc"],
                        "selectivity": v["rel680_probe"]["selectivity"],
                        "zs_strict_acc": v["rel680_zeroshot"]["strict_acc"],
                        "zs_auroc": v["rel680_zeroshot"]["logodds_auroc"],
                        "by_axis_nested": {ax: v["rel680_probe"]["by_axis"][ax]["nested_acc"] for ax in v["rel680_probe"]["by_axis"]},
                    }

    summary = {
        "baselines": {k: v for k, v in baselines.items() if k != "val_eval_idxs"},
        "base_qwen35_4b": {
            "nested_acc": base_d["rel680_probe"]["nested_acc"],
            "selectivity": base_d["rel680_probe"]["selectivity"],
            "zs_strict_acc": base_d["rel680_zeroshot"]["strict_acc"],
            "zs_auroc": base_d["rel680_zeroshot"]["logodds_auroc"],
        },
        "arms": arms_summary,
        "contrasts": contrasts,
        "controls": {
            "per_axis_pixel": json.loads((OUT_DIR / "control_per_axis_pixel.json").read_text()) if (OUT_DIR / "control_per_axis_pixel.json").exists() else None,
            "blank_image_lm": blank_lm,
        },
        "script_sha256": SCRIPT_SHA256,
    }
    (OUT_DIR / "pr37_a_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["prep", "blank_lm", "causal", "summarize"])
    ap.add_argument("--which", default="qwen35", choices=["qwen35", "vla"])
    ap.add_argument("--arm", default="")
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--batch-size", type=int, default=8)
    args = ap.parse_args()
    if args.stage == "prep":
        run_prep()
    elif args.stage == "blank_lm":
        run_blank_lm(args.which)
    elif args.stage == "causal":
        run_causal_arm(args.arm, args.seed, steps=args.steps, batch_size=args.batch_size)
    elif args.stage == "summarize":
        run_summarize()


if __name__ == "__main__":
    main()
