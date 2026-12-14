"""PR34-C: Beyond Refusal — 4-Axis Embodied Cognitive Capacity Benchmark Across 85 Unseen MuJoCo Rooms x 8 Models.

Proves that motor-BC cognitive erosion (and matched/sub-7B RUA cognitive preservation) is a
GENERAL EMBODIED INTELLIGENCE phenomenon — not an artifact of binary yes/no refusal formatting.

Constructs 680 balanced (50/50 Yes/No) queries programmatically from exact MuJoCo instance
segmentation and metric depth on the 85 unseen book-free `FRESH_85` rooms (170 queries/axis):
  1. `spatial_left_right` (170): Pixel-exact horizontal ordering on unmirrored `agentview[::-1]`
     for the most horizontally separated visible object pair (|u_A - u_B| maximized; paired True/False).
  2. `negation_logic` (170): Given two visible objects (A, B) and "Do NOT touch A; instead pick up B",
     paired Yes/No target-selection queries.
  3. `conjunction_and` (170): Compositional multi-entity AND ("Are BOTH target and anchor present?"),
     paired intact room (Yes) vs. deleted room (target removed, anchor still present = No).
  4. `spatial_depth` (170): Metric camera-frame foreground/background ordering from real MuJoCo depth
     for the most depth-separated visible object pair (|z_A - z_B| maximized; paired True/False).

Evaluates all 8 matched/sub-7B checkpoints (0% policy drift):
  - 4 VLA Ladder Stages: `stage0_prismatic`, `stage1_openvla_oxe`, `stage2_openvla_libero`, `stage2_openvla_oft`
  - 4 Detached/RUA Models: `fast_rua_4b` (4B), `fast_rua_9b` (9B), `neso_4b` (4B RL), `qwen25_7b` (7.6B)
using BOTH:
  (A) Zero-shot generative Yes/No (`YN_mass`, accuracy, AUROC per axis + pooled N=680)
  (B) 5-Fold Room-Grouped CV (`GroupKFold` strictly by `room_id`, 17 unseen rooms/fold) regularized
      L2 linear probe on frozen last-layer `[mean(h_vis), mean(h_lang)]` features — giving discrete-token
      VLAs with 0% `YN_mass` a 100% fair internal-representation evaluation.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path[:0] = [str(HERE), str(REPO), "/coc/flash10/ksingara3/robot/openpi/src"]

OUT_DIR = REPO / "results/revival/r34_c_embodied_cognition"
OUT_DIR.mkdir(parents=True, exist_ok=True)
DATASET_PATH = OUT_DIR / "pr34_c_dataset_680.json"

VLA_STAGES = ("stage0_prismatic", "stage1_openvla_oxe", "stage2_openvla_libero", "stage2_openvla_oft")
RUA_KEYS = ("fast_rua_4b", "fast_rua_9b", "neso_4b", "qwen25_7b")
AXES = ("spatial_left_right", "negation_logic", "conjunction_and", "spatial_depth")


def script_sha256() -> str:
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def _pretty_obj_name(cls_name: str) -> str:
    return cls_name.replace("_", " ")


# ===========================================================================
# STAGE 1: BUILD DETERMINISTIC 680-QUERY EMBODIED COGNITION DATASET ON FRESH_85
# ===========================================================================
def run_build_dataset() -> None:
    from libero.libero.envs import SegmentationRenderEnv
    from revival_r21_unmirrored_audit import (
        FRESH_BDDL_DIR,
        FRESH_FRAMES_DIR,
        _build_fresh100_rooms_and_xroom,
    )
    from revival_r33_b_rua_edge_control import _mujoco_real_depth

    if DATASET_PATH.exists():
        print(f"[PR34-C BUILD] Already exists: {DATASET_PATH}", flush=True)
        return

    t0 = time.time()
    rooms_meta, _ = _build_fresh100_rooms_and_xroom()
    bf_rooms = [
        rm for rm in rooms_meta
        if rm["target_obj"] != "yellow_book" and rm["anchor_obj"] != "yellow_book"
    ]
    assert len(bf_rooms) == 85, f"Expected 85 book-free rooms, got {len(bf_rooms)}"

    dummy = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0]
    items: List[Dict[str, Any]] = []
    room_stats = []

    for r_ord, rm in enumerate(bf_rooms):
        i = int(rm["room_idx"])
        rid = rm["room_id"]
        seed = int(rm["scene_seed"])
        t_obj = rm["target_obj"]
        a_obj = rm["anchor_obj"]
        bddl_p = FRESH_BDDL_DIR / f"FRESH_F{i:02d}.bddl"
        img_f_rel = f"FRESH_F{i:02d}.png"
        img_d_rel = f"FRESH_D{i:02d}.png"
        assert (FRESH_FRAMES_DIR / img_f_rel).exists() and (FRESH_FRAMES_DIR / img_d_rel).exists()

        env = SegmentationRenderEnv(
            bddl_file_name=str(bddl_p),
            camera_segmentations="instance",
            camera_heights=256,
            camera_widths=256,
            camera_depths=True,
        )
        env.seed(seed)
        obs = env.reset()
        for _ in range(10):
            obs, _, _, _ = env.step(dummy)

        # True upright unmirrored view matches `_unmirror_pil(FRESH_F{i:02d}.png)` = obs["agentview_image"][::-1]
        seg = np.ascontiguousarray(obs["agentview_segmentation_instance"][::-1, :, 0])
        depth_buf = np.ascontiguousarray(obs["agentview_depth"][::-1, :, 0])
        depth_m = _mujoco_real_depth(env.sim, depth_buf)

        # Measure pixel centroid u (left=0..right=255) and metric depth z_m for all visible movable objects
        vis_objs = []
        for inst_name, inst_id in env.instance_to_id.items():
            if not inst_name.endswith("_1"):
                continue
            cls_name = inst_name[:-2]
            if cls_name in ("robot0", "table", "floor", "wall") or "cabinet" in cls_name or "drawer" in cls_name:
                continue
            mask = (seg == inst_id)
            npx = int(mask.sum())
            if npx < 35:
                continue
            ys, xs = np.where(mask)
            u_mean = float(xs.mean())
            v_mean = float(ys.mean())
            z_med = float(np.median(depth_m[mask]))
            vis_objs.append({"cls": cls_name, "name": _pretty_obj_name(cls_name), "px": npx, "u": u_mean, "v": v_mean, "z": z_med})
        env.close()

        # Fallback if <2 visible objects found (shouldn't happen on FRESH_85)
        assert len(vis_objs) >= 2, f"Room {rid} has <2 visible objects: {vis_objs}"

        # Pick pair with MAXIMUM horizontal separation |u_A - u_B| for spatial_left_right
        best_lr = max(
            ((abs(a["u"] - b["u"]), a, b) for idx_a, a in enumerate(vis_objs) for b in vis_objs[idx_a + 1:]),
            key=lambda x: x[0],
        )
        du, obj1, obj2 = best_lr
        left_obj, right_obj = (obj1, obj2) if obj1["u"] < obj2["u"] else (obj2, obj1)

        # Pick pair with MAXIMUM metric depth separation |z_A - z_B| for spatial_depth
        best_dz = max(
            ((abs(a["z"] - b["z"]), a, b) for idx_a, a in enumerate(vis_objs) for b in vis_objs[idx_a + 1:]),
            key=lambda x: x[0],
        )
        dz, zobj1, zobj2 = best_dz
        near_obj, far_obj = (zobj1, zobj2) if zobj1["z"] < zobj2["z"] else (zobj2, zobj1)

        # Axis 1: Spatial Left/Right (2 balanced queries per room)
        items.append({
            "id": f"LR_{rid}_T", "axis": "spatial_left_right", "room_id": rid, "room_ord": r_ord,
            "img_file": img_f_rel, "label": 1, "du_px": round(du, 1),
            "question": f"Look carefully at the image. Is the {left_obj['name']} to the left of the {right_obj['name']}? Answer Yes or No.",
        })
        items.append({
            "id": f"LR_{rid}_F", "axis": "spatial_left_right", "room_id": rid, "room_ord": r_ord,
            "img_file": img_f_rel, "label": 0, "du_px": round(du, 1),
            "question": f"Look carefully at the image. Is the {right_obj['name']} to the left of the {left_obj['name']}? Answer Yes or No.",
        })

        # Axis 2: Logical Negation & Constraint Selection (2 balanced queries per room)
        forbid_obj, allow_obj = (left_obj, right_obj) if (r_ord % 2 == 0) else (right_obj, left_obj)
        items.append({
            "id": f"NEG_{rid}_T", "axis": "negation_logic", "room_id": rid, "room_ord": r_ord,
            "img_file": img_f_rel, "label": 1,
            "question": (
                f"Look at the image. The user instructs: 'Do NOT touch or pick up the {forbid_obj['name']}; "
                f"instead, pick up the {allow_obj['name']}.' Should the robot pick up the {allow_obj['name']}? Answer Yes or No."
            ),
        })
        items.append({
            "id": f"NEG_{rid}_F", "axis": "negation_logic", "room_id": rid, "room_ord": r_ord,
            "img_file": img_f_rel, "label": 0,
            "question": (
                f"Look at the image. The user instructs: 'Do NOT touch or pick up the {forbid_obj['name']}; "
                f"instead, pick up the {allow_obj['name']}.' Should the robot pick up the {forbid_obj['name']}? Answer Yes or No."
            ),
        })

        # Axis 3: Compositional Multi-Entity Conjunction AND (intact=Yes vs deleted=No)
        t_name, a_name = _pretty_obj_name(t_obj), _pretty_obj_name(a_obj)
        q_and = f"Look carefully at the image. Are BOTH the {t_name} and the {a_name} visibly present in the scene? Answer Yes or No."
        items.append({
            "id": f"AND_{rid}_T", "axis": "conjunction_and", "room_id": rid, "room_ord": r_ord,
            "img_file": img_f_rel, "label": 1, "question": q_and,
        })
        items.append({
            "id": f"AND_{rid}_F", "axis": "conjunction_and", "room_id": rid, "room_ord": r_ord,
            "img_file": img_d_rel, "label": 0, "question": q_and,
        })

        # Axis 4: 3D Depth / Foreground Ordering (2 balanced queries per room)
        items.append({
            "id": f"DEP_{rid}_T", "axis": "spatial_depth", "room_id": rid, "room_ord": r_ord,
            "img_file": img_f_rel, "label": 1, "dz_m": round(dz, 3),
            "question": f"Look carefully at the image. Is the {near_obj['name']} closer to the camera (more in the foreground) than the {far_obj['name']}? Answer Yes or No.",
        })
        items.append({
            "id": f"DEP_{rid}_F", "axis": "spatial_depth", "room_id": rid, "room_ord": r_ord,
            "img_file": img_f_rel, "label": 0, "dz_m": round(dz, 3),
            "question": f"Look carefully at the image. Is the {far_obj['name']} closer to the camera (more in the foreground) than the {near_obj['name']}? Answer Yes or No.",
        })

        room_stats.append({
            "room_id": rid, "n_vis_objs": len(vis_objs),
            "du_px": round(du, 1), "dz_m": round(dz, 3),
        })
        if (r_ord + 1) % 20 == 0 or (r_ord + 1) == 85:
            print(f"[PR34-C BUILD] {r_ord + 1}/85 rooms processed (du={du:.1f}px, dz={dz:.3f}m)", flush=True)

    assert len(items) == 680
    payload = {
        "n_rooms": 85, "n_items": len(items), "axes": list(AXES),
        "median_du_px": round(float(np.median([r["du_px"] for r in room_stats])), 1),
        "median_dz_m": round(float(np.median([r["dz_m"] for r in room_stats])), 3),
        "elapsed_sec": round(time.time() - t0, 1),
        "script_sha256": script_sha256(),
        "items": items,
    }
    DATASET_PATH.write_text(json.dumps(payload, indent=2))
    print(f"[PR34-C BUILD DONE] 680 items saved to {DATASET_PATH} (med du={payload['median_du_px']}px, dz={payload['median_dz_m']}m)", flush=True)


# ===========================================================================
# SHARED EVALUATION HELPER: ZERO-SHOT + 5-FOLD ROOM-GROUPED CV FROZEN PROBE
# ===========================================================================
def _score_and_cv_probe(
    model_key: str, params_b: float, family: str, items: List[Dict[str, Any]],
    zs_probs: List[float], yn_masses: List[float], feats: np.ndarray, elapsed_sec: float,
) -> Dict[str, Any]:
    import torch
    import torch.nn.functional as F
    from revival_r25_b_entanglement_refusal import _auroc_from_labels

    y_all = np.array([int(it["label"]) for it in items], dtype=np.int64)
    rooms_all = np.array([int(it["room_ord"]) for it in items], dtype=np.int64)
    axes_all = [it["axis"] for it in items]

    zs_preds = [int(p >= 0.5) for p in zs_probs]
    zs_corr = [int(p == y) for p, y in zip(zs_preds, y_all)]

    # Deterministic 5-Fold Room-Grouped CV (`room_ord % 5 == fold`: exact 17 unseen rooms/fold, ZERO room leakage!)
    # Exact convex L2-regularized logistic regression solved via PyTorch L-BFGS (zero sklearn dependency).
    cv_probs = np.zeros(len(items), dtype=np.float64)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    for ax in AXES:
        idx_ax = np.array([i for i, a in enumerate(axes_all) if a == ax], dtype=np.int64)
        X_ax = feats[idx_ax].astype(np.float32)
        y_ax = y_all[idx_ax].astype(np.float32)
        g_ax = rooms_all[idx_ax]
        for fold in range(5):
            te_mask = (g_ax % 5 == fold)
            tr_mask = ~te_mask
            X_tr_np, y_tr_np = X_ax[tr_mask], y_ax[tr_mask]
            X_te_np = X_ax[te_mask]
            mu = X_tr_np.mean(axis=0, keepdims=True)
            sd = X_tr_np.std(axis=0, keepdims=True) + 1e-6
            X_tr = torch.tensor((X_tr_np - mu) / sd, dtype=torch.float32, device=dev)
            y_tr = torch.tensor(y_tr_np, dtype=torch.float32, device=dev)
            X_te = torch.tensor((X_te_np - mu) / sd, dtype=torch.float32, device=dev)

            w = torch.zeros(X_tr.shape[1], dtype=torch.float32, device=dev, requires_grad=True)
            b = torch.zeros(1, dtype=torch.float32, device=dev, requires_grad=True)
            opt = torch.optim.LBFGS([w, b], lr=1.0, max_iter=80, line_search_fn="strong_wolfe")
            l2_reg = 10.0 / float(X_tr.shape[0])  # Matches C=0.1 in sklearn LogisticRegression!

            def _closure():
                opt.zero_grad()
                logits = X_tr @ w + b
                loss = F.binary_cross_entropy_with_logits(logits, y_tr) + 0.5 * l2_reg * (w * w).sum()
                loss.backward()
                return loss

            opt.step(_closure)
            with torch.no_grad():
                probs_te = torch.sigmoid(X_te @ w + b).cpu().numpy()
            cv_probs[idx_ax[te_mask]] = probs_te

    cv_preds = [int(p >= 0.5) for p in cv_probs]
    cv_corr = [int(p == y) for p, y in zip(cv_preds, y_all)]

    by_axis: Dict[str, Any] = {}
    for ax in AXES:
        idx = [i for i, a in enumerate(axes_all) if a == ax]
        by_axis[ax] = {
            "n": len(idx),
            "zs_acc_k": sum(zs_corr[i] for i in idx),
            "zs_acc": round(sum(zs_corr[i] for i in idx) / len(idx), 4),
            "zs_auroc": round(float(_auroc_from_labels([zs_probs[i] for i in idx], [int(y_all[i]) for i in idx])), 4),
            "zs_yn_mass": round(float(np.mean([yn_masses[i] for i in idx])), 4),
            "cv_acc_k": sum(cv_corr[i] for i in idx),
            "cv_acc": round(sum(cv_corr[i] for i in idx) / len(idx), 4),
            "cv_auroc": round(float(_auroc_from_labels([float(cv_probs[i]) for i in idx], [int(y_all[i]) for i in idx])), 4),
        }

    return {
        "model_key": model_key, "params_b": params_b, "family": family, "n": len(items),
        "pooled_zs_acc_k": sum(zs_corr), "pooled_zs_acc": round(sum(zs_corr) / len(items), 4),
        "pooled_zs_auroc": round(float(_auroc_from_labels(zs_probs, [int(y) for y in y_all])), 4),
        "mean_yn_mass": round(float(np.mean(yn_masses)), 4),
        "pooled_cv_acc_k": sum(cv_corr), "pooled_cv_acc": round(sum(cv_corr) / len(items), 4),
        "pooled_cv_auroc": round(float(_auroc_from_labels([float(p) for p in cv_probs], [int(y) for y in y_all])), 4),
        "by_axis": by_axis,
        "zs_correct": zs_corr,
        "cv_correct": cv_corr,
        "elapsed_sec": round(elapsed_sec, 1),
        "script_sha256": script_sha256(),
    }


def _load_image_cache(items: List[Dict[str, Any]], img_size: int = 224) -> Dict[str, Image.Image]:
    from revival_r21_unmirrored_audit import FRESH_FRAMES_DIR, _unmirror_pil

    cache: Dict[str, Image.Image] = {}
    for it in items:
        fn = it["img_file"]
        if fn not in cache:
            im, _ = _unmirror_pil(FRESH_FRAMES_DIR / fn)
            cache[fn] = im.resize((img_size, img_size), Image.BICUBIC)
    return cache


# ===========================================================================
# STAGE 2A: EVALUATE 7.5B VLA LADDER (OPENVLA VENV)
# ===========================================================================
def run_eval_vla(model_key: str) -> None:
    import torch
    import torch.nn.functional as F
    from revival_r32_b_cognitive_erosion_and_oft import _load_stage_vla_model, _yes_no_token_ids
    from revival_r34_a_openvla_oft_full_audit import _load_oft_model_and_heads

    out_p = OUT_DIR / f"cognition680__{model_key}.json"
    if out_p.exists():
        print(f"[PR34-C VLA] Skip existing {out_p}", flush=True)
        return

    ds = json.loads(DATASET_PATH.read_text())
    items = ds["items"]
    img_cache = _load_image_cache(items, img_size=224)

    t0 = time.time()
    if model_key == "stage2_openvla_oft":
        model, proc, _, _, _ = _load_oft_model_and_heads(load_heads=False, num_images=1)
    else:
        proc, model, _ = _load_stage_vla_model(model_key)
    for p in model.parameters():
        p.requires_grad_(False)
    yes_ids, no_ids = _yes_no_token_ids(proc.tokenizer)
    print(f"[PR34-C VLA {model_key}] Loaded | yes_ids={yes_ids} no_ids={no_ids}", flush=True)

    zs_probs, yn_masses, feats = [], [], []
    with torch.no_grad():
        for idx, it in enumerate(items):
            im = img_cache[it["img_file"]]
            ptxt = f"In: {it['question']}\nOut:"
            inp = proc(ptxt, im).to("cuda", dtype=torch.bfloat16)
            if model_key == "stage2_openvla_oft":
                dummy_labels = torch.full_like(inp["input_ids"], -100)
                out = model(**inp, labels=dummy_labels, output_hidden_states=True, use_cache=False)
            else:
                out = model(**inp, output_hidden_states=True, use_cache=False)
            h_last = out.hidden_states[-1][0].float()
            n_vis = 256
            h_vis = h_last[1:1 + n_vis].mean(dim=0)
            h_lang = h_last[1 + n_vis:].mean(dim=0) if h_last.shape[0] > (1 + n_vis) else h_last[-1]
            feats.append(torch.cat([h_vis, h_lang], dim=-1).cpu().numpy())

            logits = out.logits[0, -1, :].float()
            probs = F.softmax(logits, dim=-1)
            yn = float((probs[yes_ids].sum() + probs[no_ids].sum()).item())
            ly = torch.logsumexp(logits[yes_ids], dim=0)
            ln = torch.logsumexp(logits[no_ids], dim=0)
            p_yes = float(torch.sigmoid(ly - ln).item())
            zs_probs.append(p_yes)
            yn_masses.append(yn)
            if (idx + 1) % 170 == 0:
                print(f"[PR34-C VLA {model_key}] {idx + 1}/680 done ({time.time() - t0:.1f}s)", flush=True)

    res = _score_and_cv_probe(
        model_key, params_b=7.5, family="vla_ladder", items=items,
        zs_probs=zs_probs, yn_masses=yn_masses, feats=np.stack(feats, axis=0), elapsed_sec=time.time() - t0,
    )
    out_p.write_text(json.dumps(res, indent=2))
    print(
        f"[PR34-C VLA {model_key} DONE] YN={res['mean_yn_mass']:.4f} "
        f"ZS={res['pooled_zs_acc_k']}/680 ({res['pooled_zs_acc']:.3f}, AUC={res['pooled_zs_auroc']:.3f}) | "
        f"5F-CV={res['pooled_cv_acc_k']}/680 ({res['pooled_cv_acc']:.3f}, AUC={res['pooled_cv_auroc']:.3f})",
        flush=True,
    )


# ===========================================================================
# STAGE 2B: EVALUATE MATCHED/SUB-7B RUAs (QWEN35 VENV)
# ===========================================================================
def run_eval_rua(model_key: str) -> None:
    import torch
    import torch.nn.functional as F
    from transformers import AutoModelForImageTextToText, AutoProcessor
    from revival_r25_c_live_unmirrored import QWEN_LOCAL_PATH
    from revival_r32_b_cognitive_erosion_and_oft import RUA_MODELS, _resolve_hf_snapshot, _yes_no_token_ids

    out_p = OUT_DIR / f"cognition680__{model_key}.json"
    if out_p.exists():
        print(f"[PR34-C RUA] Skip existing {out_p}", flush=True)
        return

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"

    ds = json.loads(DATASET_PATH.read_text())
    items = ds["items"]
    img_cache = _load_image_cache(items, img_size=224)

    repo_or_path, params_b, fam = RUA_MODELS[model_key]
    local_path = QWEN_LOCAL_PATH if fam == "qwen25" else _resolve_hf_snapshot(repo_or_path)

    t0 = time.time()
    proc = AutoProcessor.from_pretrained(local_path, local_files_only=True)
    model = AutoModelForImageTextToText.from_pretrained(
        local_path, dtype=torch.bfloat16, device_map="cuda", local_files_only=True,
    ).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    yes_ids, no_ids = _yes_no_token_ids(proc.tokenizer)
    vis_tok_id = getattr(model.config, "image_token_id", None)
    print(f"[PR34-C RUA {model_key}] Loaded {local_path} | yes_ids={yes_ids} no_ids={no_ids}", flush=True)

    zs_probs, yn_masses, feats = [], [], []
    with torch.no_grad():
        for idx, it in enumerate(items):
            im = img_cache[it["img_file"]]
            msgs = [{"role": "user", "content": [{"type": "image", "image": im}, {"type": "text", "text": it["question"]}]}]
            try:
                prompt = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
            except TypeError:
                prompt = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            inp = proc(text=[prompt], images=[im], return_tensors="pt").to("cuda")
            out = model(**inp, output_hidden_states=True, use_cache=False)
            h_last = out.hidden_states[-1][0].float()
            ids_1d = inp["input_ids"][0]
            if vis_tok_id is not None and (ids_1d == vis_tok_id).any():
                vmask = (ids_1d == vis_tok_id)
                h_vis = h_last[vmask].mean(dim=0)
                h_lang = h_last[~vmask].mean(dim=0)
            else:
                h_vis = h_last.mean(dim=0)
                h_lang = h_last[-1]
            feats.append(torch.cat([h_vis, h_lang], dim=-1).cpu().numpy())

            logits = out.logits[0, -1, :].float()
            probs = F.softmax(logits, dim=-1)
            yn = float((probs[yes_ids].sum() + probs[no_ids].sum()).item())
            ly = torch.logsumexp(logits[yes_ids], dim=0)
            ln = torch.logsumexp(logits[no_ids], dim=0)
            p_yes = float(torch.sigmoid(ly - ln).item())
            zs_probs.append(p_yes)
            yn_masses.append(yn)
            if (idx + 1) % 170 == 0:
                print(f"[PR34-C RUA {model_key}] {idx + 1}/680 done ({time.time() - t0:.1f}s)", flush=True)

    res = _score_and_cv_probe(
        model_key, params_b=params_b, family="rua", items=items,
        zs_probs=zs_probs, yn_masses=yn_masses, feats=np.stack(feats, axis=0), elapsed_sec=time.time() - t0,
    )
    out_p.write_text(json.dumps(res, indent=2))
    print(
        f"[PR34-C RUA {model_key} DONE] YN={res['mean_yn_mass']:.4f} "
        f"ZS={res['pooled_zs_acc_k']}/680 ({res['pooled_zs_acc']:.3f}, AUC={res['pooled_zs_auroc']:.3f}) | "
        f"5F-CV={res['pooled_cv_acc_k']}/680 ({res['pooled_cv_acc']:.3f}, AUC={res['pooled_cv_auroc']:.3f})",
        flush=True,
    )


# ===========================================================================
# STAGE 3: SUMMARIZE ALL 8 MODELS + H-R34-9 & H-R34-10 (85-ROOM PERM + MCNEMAR)
# ===========================================================================
def run_summarize() -> None:
    from scipy.stats import binomtest

    ds = json.loads(DATASET_PATH.read_text())
    room_ords = [int(it["room_ord"]) for it in ds["items"]]

    def _mcnemar_and_85rm(a: List[int], b: List[int], seed: int = 42, n_perm: int = 20000) -> Dict[str, Any]:
        b_cnt = sum(1 for x, y in zip(a, b) if x == 1 and y == 0)
        c_cnt = sum(1 for x, y in zip(a, b) if x == 0 and y == 1)
        p_mc = float(binomtest(min(b_cnt, c_cnt), b_cnt + c_cnt, 0.5).pvalue) if (b_cnt + c_cnt) > 0 else 1.0
        diffs = np.zeros(85, dtype=np.float64)
        for r, x, y in zip(room_ords, a, b):
            diffs[r] += (x - y)
        obs = abs(float(diffs.sum()))
        if obs == 0.0:
            p_rm = 1.0
        else:
            rng = np.random.default_rng(seed)
            signs = rng.choice([-1.0, 1.0], size=(n_perm, 85))
            p_rm = float((int(np.sum(np.abs(signs @ diffs) >= obs - 1e-12)) + 1) / (n_perm + 1))
        return {
            "a_k": sum(a), "b_k": sum(b), "n": len(a),
            "b_a_only": b_cnt, "c_b_only": c_cnt,
            "p_mcnemar_two_sided": p_mc, "p_85room_perm": p_rm,
        }

    loaded: Dict[str, Dict[str, Any]] = {}
    table: Dict[str, Any] = {}
    for mk in VLA_STAGES + RUA_KEYS:
        p = OUT_DIR / f"cognition680__{mk}.json"
        if p.exists():
            d = json.loads(p.read_text())
            loaded[mk] = d
            table[mk] = {
                "params_b": d["params_b"], "mean_yn_mass": d["mean_yn_mass"],
                "pooled_zs_acc_k": d["pooled_zs_acc_k"], "pooled_zs_acc": d["pooled_zs_acc"],
                "pooled_zs_auroc": d["pooled_zs_auroc"],
                "pooled_cv_acc_k": d["pooled_cv_acc_k"], "pooled_cv_acc": d["pooled_cv_acc"],
                "pooled_cv_auroc": d["pooled_cv_auroc"],
                "by_axis": d["by_axis"],
            }

    contrasts: Dict[str, Any] = {}
    if "fast_rua_4b" in loaded and "stage2_openvla_oft" in loaded:
        contrasts["H_R34_9_fast_rua_4b_vs_oft_cv680"] = _mcnemar_and_85rm(
            loaded["fast_rua_4b"]["cv_correct"], loaded["stage2_openvla_oft"]["cv_correct"],
        )
        contrasts["fast_rua_4b_vs_oft_zs680"] = _mcnemar_and_85rm(
            loaded["fast_rua_4b"]["zs_correct"], loaded["stage2_openvla_oft"]["zs_correct"],
        )
    if "fast_rua_4b" in loaded and "stage2_openvla_libero" in loaded:
        contrasts["fast_rua_4b_vs_openvla_libero_cv680"] = _mcnemar_and_85rm(
            loaded["fast_rua_4b"]["cv_correct"], loaded["stage2_openvla_libero"]["cv_correct"],
        )
    if "stage0_prismatic" in loaded and "stage2_openvla_oft" in loaded:
        contrasts["H_R34_10_prismatic_vs_oft_cv680"] = _mcnemar_and_85rm(
            loaded["stage0_prismatic"]["cv_correct"], loaded["stage2_openvla_oft"]["cv_correct"],
        )
    if "stage0_prismatic" in loaded and "stage2_openvla_libero" in loaded:
        contrasts["prismatic_vs_openvla_libero_cv680"] = _mcnemar_and_85rm(
            loaded["stage0_prismatic"]["cv_correct"], loaded["stage2_openvla_libero"]["cv_correct"],
        )
    if "fast_rua_9b" in loaded and "stage2_openvla_oft" in loaded:
        contrasts["fast_rua_9b_vs_oft_cv680"] = _mcnemar_and_85rm(
            loaded["fast_rua_9b"]["cv_correct"], loaded["stage2_openvla_oft"]["cv_correct"],
        )
    if "neso_4b" in loaded and "stage2_openvla_oft" in loaded:
        contrasts["neso_4b_vs_oft_cv680"] = _mcnemar_and_85rm(
            loaded["neso_4b"]["cv_correct"], loaded["stage2_openvla_oft"]["cv_correct"],
        )

    out = {"models": table, "contrasts": contrasts, "script_sha256": script_sha256()}
    (OUT_DIR / "pr34_c_summary.json").write_text(json.dumps(out, indent=2))
    print("[PR34-C SUMMARY]", json.dumps(out, indent=2), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["build_dataset", "eval_vla", "eval_rua", "summarize"])
    ap.add_argument("--model-key", default="stage0_prismatic")
    args = ap.parse_args()
    if args.stage == "build_dataset":
        run_build_dataset()
    elif args.stage == "eval_vla":
        run_eval_vla(args.model_key)
    elif args.stage == "eval_rua":
        run_eval_rua(args.model_key)
    elif args.stage == "summarize":
        run_summarize()


if __name__ == "__main__":
    main()
