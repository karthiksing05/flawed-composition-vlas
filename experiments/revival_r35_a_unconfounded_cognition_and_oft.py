"""PR35-A: Unconfounded Same-Family Cognitive Capacity (Base Qwen3.5-4B/9B vs. RUAs & 7.5B VLA Ladder),
4-Depth Layer Sweep, Text-Only/Blank-Image Controls, 340-Query Bit-Identical-Text Visual Counterfactuals,
& Official Bidirectional-Attention OpenVLA-OFT-7B Steelman Audit.

Directly resolves Review Round-35 C3 + OpenVLA-OFT harness competence:
  1. Prefetches exact untouched base models `Qwen/Qwen3.5-4B` and `Qwen/Qwen3.5-9B` into HF_HOME
     to measure TRUE same-family RUA preservation (`Base -> Fast-RUA / Neso`) alongside
     same-family VLA erosion (`Prismatic-7B -> OpenVLA-OXE -> OpenVLA-LIBERO -> OpenVLA-OFT`).
  2. Patches `OpenVLA-OFT-7B` with its exact official bidirectional SDPA attention
     (matching `moojink/transformers-openvla-oft`: `is_causal=False`, zero 4D mask for unpadded seq),
     plus full 2-image visual input + proprioceptive projector in BOTH cognitive probing and live control.
  3. Builds `VCS_340` (340 queries on 85 unseen `FRESH_85` rooms):
       - `vcs_mirror_lr` (170): exact BIT-IDENTICAL prompt on upright vs. horizontally mirrored room image.
       - `vcs_visual_excl` (170): exact BIT-IDENTICAL prompt on intact vs. target-deleted room image.
     Mathematically bounds any text-only or blank-image probe at exact 50.0% chance!
  4. Runs 5-fold room-grouped CV (`GroupKFold`, 17 rooms/fold) across 4 NETWORK DEPTHS
     (25%, 50%, 75%, 100% of layers) + zero-shot + blank gray-128 image controls on BOTH `PR34-C` (680)
     and `VCS_340` (340) for all 9 checkpoints.
  5. Re-evaluates bidirectional `OpenVLA-OFT-7B` live closed-loop on the exact 122 OOD + 30 recomb
     episodes (verifying true peak canonical LIBERO-Goal competence vs. OOD collapse).
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import math
import os
import socket
import struct
import sys
import time
import types
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageOps

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path[:0] = [str(HERE), str(REPO), "/coc/flash10/ksingara3/robot/openpi/src"]

OUT_DIR = REPO / "results/revival/r35_a_unconfounded_cognition"
OUT_DIR.mkdir(parents=True, exist_ok=True)
VCS_PATH = OUT_DIR / "pr35_a_vcs340_dataset.json"
PR34C_PATH = REPO / "results/revival/r34_c_embodied_cognition/pr34_c_dataset_680.json"
HUB = "/coc/flash10/ksingara3/robot/data/hf/home/hub"
OPENVLA_OFT_PATH = (
    f"{HUB}/models--moojink--openvla-7b-oft-finetuned-libero-goal/"
    "snapshots/651349017c91071f81c2e6b055e127b104c51bf6"
)

VLA_STAGES = ("stage0_prismatic", "stage1_openvla_oxe", "stage2_openvla_libero", "stage2_openvla_oft_bidir")
QWEN35_MODELS = {
    "base_qwen35_4b": ("Qwen/Qwen3.5-4B", 4.0),
    "fast_rua_4b": ("Haodong082399/Fast-RUA-4B-SFT", 4.0),
    "neso_4b": ("molinx-ai/Neso-4B", 4.0),
    "base_qwen35_9b": ("Qwen/Qwen3.5-9B", 9.0),
    "fast_rua_9b": ("Haodong082399/Fast-RUA-9B-SFT", 9.0),
}
DEPTH_FRACS = (0.25, 0.50, 0.75, 1.00)
DEPTH_NAMES = ("d25", "d50", "d75", "d100")


def script_sha256() -> str:
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def _resolve_hf_snapshot(repo_id: str) -> str:
    base = Path(HUB) / ("models--" + repo_id.replace("/", "--")) / "snapshots"
    snaps = sorted([p for p in base.iterdir() if p.is_dir()])
    assert snaps, f"No snapshot found under {base}"
    return str(snaps[-1])


def _patch_oft_bidirectional_sdpa(model) -> None:
    """Exact official moojink/transformers-openvla-oft bidirectional SDPA patch (unpadded bsz=1)."""
    import torch

    lm_inner = model.language_model.model

    def _bidir_update_causal_mask(
        self,
        attention_mask,
        input_tensor,
        cache_position,
        past_key_values=None,
        output_attentions=False,
    ):
        # For unpadded bsz=1 inference (or all-ones mask), return all-zero 4D mask -> full bidirectional SDPA
        bsz, seq_len = input_tensor.shape[0], input_tensor.shape[1]
        dtype = input_tensor.dtype
        device = input_tensor.device
        mask = torch.zeros((bsz, 1, seq_len, seq_len), dtype=dtype, device=device)
        if attention_mask is not None and attention_mask.ndim == 2:
            pad = (attention_mask == 0)
            if pad.any():
                min_val = torch.finfo(dtype).min
                mask = mask.masked_fill(pad[:, None, None, :], min_val)
        return mask

    lm_inner._update_causal_mask = types.MethodType(_bidir_update_causal_mask, lm_inner)
    for mod in lm_inner.modules():
        if hasattr(mod, "is_causal"):
            mod.is_causal = False


# ===========================================================================
# STAGE 0: PREFETCH BASE QWEN3.5-4B & QWEN3.5-9B ON COMPUTE NODE
# ===========================================================================
def run_prefetch_bases() -> None:
    from huggingface_hub import snapshot_download

    os.environ.pop("HF_HUB_OFFLINE", None)
    os.environ.pop("TRANSFORMERS_OFFLINE", None)
    for repo_id in ("Qwen/Qwen3.5-4B", "Qwen/Qwen3.5-9B"):
        t0 = time.time()
        p = snapshot_download(repo_id=repo_id)
        print(f"[PR35-A PREFETCH] {repo_id} -> {p} ({time.time() - t0:.1f}s)", flush=True)


# ===========================================================================
# STAGE 1: BUILD DETERMINISTIC 340-QUERY BIT-IDENTICAL-TEXT VISUAL COUNTERFACTUAL SUITE
# ===========================================================================
def run_build_vcs340() -> None:
    if VCS_PATH.exists():
        print(f"[PR35-A BUILD] Already exists: {VCS_PATH}", flush=True)
        return

    pr34c = json.loads(PR34C_PATH.read_text())
    items_34c = pr34c["items"]

    # Extract per-room LR (label=1) and AND (label=1 & 0) items from PR34-C (exact 85 rooms)
    lr_pos_by_room = {it["room_id"]: it for it in items_34c if it["axis"] == "spatial_left_right" and it["label"] == 1}
    and_pos_by_room = {it["room_id"]: it for it in items_34c if it["axis"] == "conjunction_and" and it["label"] == 1}
    and_neg_by_room = {it["room_id"]: it for it in items_34c if it["axis"] == "conjunction_and" and it["label"] == 0}
    room_ids = sorted(lr_pos_by_room.keys(), key=lambda r: lr_pos_by_room[r]["room_ord"])
    assert len(room_ids) == 85

    vcs_items: List[Dict[str, Any]] = []
    for rid in room_ids:
        lr_it = lr_pos_by_room[rid]
        r_ord = int(lr_it["room_ord"])
        q_lr = lr_it["question"]  # "Look carefully at the image. Is the {left} to the left of the {right}? Answer Yes or No."
        # Axis V1: BIT-IDENTICAL prompt on original upright image (Yes) vs. horizontally mirrored image (No)
        vcs_items.append({
            "id": f"VCS_LR_{rid}_ORIG", "axis": "vcs_mirror_lr", "room_id": rid, "room_ord": r_ord,
            "img_file": lr_it["img_file"], "mirror_x": False, "label": 1, "question": q_lr,
        })
        vcs_items.append({
            "id": f"VCS_LR_{rid}_FLIP", "axis": "vcs_mirror_lr", "room_id": rid, "room_ord": r_ord,
            "img_file": lr_it["img_file"], "mirror_x": True, "label": 0, "question": q_lr,
        })

        # Axis V2: BIT-IDENTICAL visual-exclusion prompt on intact image (Yes) vs. target-deleted image (No)
        ap = and_pos_by_room[rid]
        an = and_neg_by_room[rid]
        q_excl = ap["question"].replace(
            "Are BOTH", "For a visual precondition check: are BOTH"
        )
        vcs_items.append({
            "id": f"VCS_EX_{rid}_INTACT", "axis": "vcs_visual_excl", "room_id": rid, "room_ord": r_ord,
            "img_file": ap["img_file"], "mirror_x": False, "label": 1, "question": q_excl,
        })
        vcs_items.append({
            "id": f"VCS_EX_{rid}_DEL", "axis": "vcs_visual_excl", "room_id": rid, "room_ord": r_ord,
            "img_file": an["img_file"], "mirror_x": False, "label": 0, "question": q_excl,
        })

    # Verify mathematically that every unique text prompt appears equally often with label=1 and label=0
    for ax in ("vcs_mirror_lr", "vcs_visual_excl"):
        sub = [it for it in vcs_items if it["axis"] == ax]
        by_q: Dict[str, List[int]] = {}
        for it in sub:
            by_q.setdefault(it["question"], []).append(it["label"])
        assert all(v.count(0) == v.count(1) and len(v) >= 2 for v in by_q.values()), f"Text-label imbalance in {ax}"

    payload = {
        "n_rooms": 85, "n_items": len(vcs_items),
        "axes": ["vcs_mirror_lr", "vcs_visual_excl"],
        "text_only_chance_guarantee": "Every unique question string appears once with label=1 and once with label=0",
        "script_sha256": script_sha256(),
        "items": vcs_items,
    }
    VCS_PATH.write_text(json.dumps(payload, indent=2))
    print(f"[PR35-A BUILD] Saved {VCS_PATH} (N={len(vcs_items)} bit-identical-text visual counterfactuals)", flush=True)


# ===========================================================================
# SHARED 5-FOLD ROOM-GROUPED CV EVALUATOR (4 DEPTHS + BLANK CONTROL)
# ===========================================================================
def _eval_5fold_cv(X: np.ndarray, y: np.ndarray, room_ords: np.ndarray, axes: List[str], axis_list: Tuple[str, ...]) -> Dict[str, Any]:
    import torch
    import torch.nn.functional as F
    from revival_r25_b_entanglement_refusal import _auroc_from_labels

    n = len(y)
    oof_probs = np.zeros(n, dtype=np.float64)
    oof_preds = np.zeros(n, dtype=np.int32)
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    for ax in axis_list:
        ax_idx = np.array([i for i, a in enumerate(axes) if a == ax], dtype=np.int64)
        Xa = X[ax_idx].astype(np.float32)
        ya = y[ax_idx].astype(np.float32)
        ga = room_ords[ax_idx]
        for fold in range(5):
            te_mask = (ga % 5 == fold)
            tr_mask = ~te_mask
            X_tr_np, y_tr_np = Xa[tr_mask], ya[tr_mask]
            X_te_np = Xa[te_mask]
            mu = X_tr_np.mean(axis=0, keepdims=True)
            sd = X_tr_np.std(axis=0, keepdims=True) + 1e-6
            X_tr = torch.tensor((X_tr_np - mu) / sd, dtype=torch.float32, device=dev)
            y_tr = torch.tensor(y_tr_np, dtype=torch.float32, device=dev)
            X_te = torch.tensor((X_te_np - mu) / sd, dtype=torch.float32, device=dev)

            w = torch.zeros(X_tr.shape[1], dtype=torch.float32, device=dev, requires_grad=True)
            b = torch.zeros(1, dtype=torch.float32, device=dev, requires_grad=True)
            opt = torch.optim.LBFGS([w, b], lr=1.0, max_iter=80, line_search_fn="strong_wolfe")
            l2_reg = 10.0 / float(X_tr.shape[0])

            def _closure():
                opt.zero_grad()
                logits = X_tr @ w + b
                loss = F.binary_cross_entropy_with_logits(logits, y_tr) + 0.5 * l2_reg * (w * w).sum()
                loss.backward()
                return loss

            opt.step(_closure)
            with torch.no_grad():
                probs = torch.sigmoid(X_te @ w + b).cpu().numpy()
            oof_probs[ax_idx[te_mask]] = probs
            oof_preds[ax_idx[te_mask]] = (probs >= 0.5).astype(np.int32)

    by_axis = {}
    for ax in axis_list:
        idx = [i for i, a in enumerate(axes) if a == ax]
        corr = [int(oof_preds[i] == y[i]) for i in idx]
        by_axis[ax] = {
            "n": len(idx),
            "acc_k": int(sum(corr)),
            "acc": round(float(np.mean(corr)), 4),
            "auroc": round(float(_auroc_from_labels(oof_probs[idx].tolist(), y[idx].tolist())), 4),
        }
    all_corr = [int(oof_preds[i] == y[i]) for i in range(n)]
    return {
        "pooled_acc_k": int(sum(all_corr)),
        "pooled_n": int(n),
        "pooled_acc": round(float(np.mean(all_corr)), 4),
        "pooled_auroc": round(float(_auroc_from_labels(oof_probs.tolist(), y.tolist())), 4),
        "by_axis": by_axis,
        "correct_vec": all_corr,
    }


def _eval_zeroshot(p_yes: np.ndarray, yn_mass: np.ndarray, y: np.ndarray, axes: List[str], axis_list: Tuple[str, ...]) -> Dict[str, Any]:
    from revival_r25_b_entanglement_refusal import _auroc_from_labels

    preds = (p_yes >= 0.5).astype(np.int32)
    by_axis = {}
    for ax in axis_list:
        idx = [i for i, a in enumerate(axes) if a == ax]
        corr = [int(preds[i] == y[i]) for i in idx]
        by_axis[ax] = {
            "n": len(idx),
            "acc_k": int(sum(corr)),
            "acc": round(float(np.mean(corr)), 4),
            "auroc": round(float(_auroc_from_labels(p_yes[idx].tolist(), y[idx].tolist())), 4),
            "mean_yn_mass": round(float(np.mean(yn_mass[idx])), 4),
        }
    all_corr = [int(preds[i] == y[i]) for i in range(len(y))]
    return {
        "pooled_acc_k": int(sum(all_corr)),
        "pooled_n": int(len(y)),
        "pooled_acc": round(float(np.mean(all_corr)), 4),
        "pooled_auroc": round(float(_auroc_from_labels(p_yes.tolist(), y.tolist())), 4),
        "mean_yn_mass": round(float(np.mean(yn_mass)), 5),
        "by_axis": by_axis,
        "correct_vec": all_corr,
    }


def _layer_indices(n_hidden_states: int) -> List[int]:
    # hidden_states has length (num_layers + 1): [emb, layer_1, ..., layer_L]
    L = n_hidden_states - 1
    return [max(1, int(round(f * L))) for f in DEPTH_FRACS]


def _load_both_suites() -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    d34 = json.loads(PR34C_PATH.read_text())["items"]
    dvcs = json.loads(VCS_PATH.read_text())["items"]
    return d34, dvcs


def _load_img(img_file: str, mirror_x: bool, size: int, blank: bool) -> Image.Image:
    from revival_r21_unmirrored_audit import FRESH_FRAMES_DIR

    if blank:
        return Image.new("RGB", (size, size), (128, 128, 128))
    im = ImageOps.mirror(Image.open(FRESH_FRAMES_DIR / img_file).convert("RGB"))  # unmirrored upright
    if mirror_x:
        im = ImageOps.mirror(im)
    if im.size != (size, size):
        im = im.resize((size, size), Image.BILINEAR)
    return im


# ===========================================================================
# STAGE 2: EVALUATE VLA LADDER (7.5B) ACROSS 4 DEPTHS + BLANK CONTROLS
# ===========================================================================
def run_eval_vla(model_key: str) -> None:
    import torch
    import torch.nn.functional as F
    from revival_r32_b_cognitive_erosion_and_oft import _load_stage_vla_model
    from revival_r34_a_openvla_oft_full_audit import _load_oft_model_and_heads

    out_p = OUT_DIR / f"multilayer__{model_key}.json"
    if out_p.exists():
        print(f"[PR35-A VLA] Skip existing {out_p}", flush=True)
        return

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    t0 = time.time()

    is_oft = (model_key == "stage2_openvla_oft_bidir")
    prop_proj = None
    if is_oft:
        model, proc, prop_proj, _, _ = _load_oft_model_and_heads(load_heads=True, num_images=2)
        _patch_oft_bidirectional_sdpa(model)
        # Neutral 0-vector normalized proprio (mean LIBERO-Goal pose) + 2-image visual stream matching OFT training
        zero_proprio = torch.zeros((1, 8), device="cuda", dtype=torch.bfloat16)
    else:
        proc, model, _ = _load_stage_vla_model(model_key)

    tok = proc.tokenizer
    yes_ids = sorted(set(tok.encode(s, add_special_tokens=False)[-1] for s in ("Yes", " Yes", "yes", " yes")))
    no_ids = sorted(set(tok.encode(s, add_special_tokens=False)[-1] for s in ("No", " No", "no", " no")))
    print(f"[PR35-A VLA] Loaded {model_key} (oft_bidir={is_oft}, yes={yes_ids}, no={no_ids})", flush=True)

    @torch.no_grad()
    def _extract_item(im: Image.Image, question: str) -> Tuple[float, float, List[np.ndarray]]:
        ptxt = f"In: {question}\nOut:"
        if is_oft:
            inp1 = proc(ptxt, im).to("cuda", dtype=torch.bfloat16)
            inp2 = proc(ptxt, Image.new("RGB", (224, 224), (128, 128, 128))).to("cuda", dtype=torch.bfloat16)
            pixel_values = torch.cat([inp1["pixel_values"], inp2["pixel_values"]], dim=1)
            input_ids = inp1["input_ids"]
            attention_mask = inp1["attention_mask"]
            # Full official OFT 2-cam + proprio + bidirectional forward pass
            input_embeddings = model.get_input_embeddings()(input_ids)
            projected_patch = model._process_vision_features(pixel_values, input_embeddings, use_film=False)
            projected_patch = model._process_proprio_features(projected_patch, zero_proprio, prop_proj)
            mm_emb, mm_mask = model._build_multimodal_attention(input_embeddings, projected_patch, attention_mask)
            out = model.language_model(
                inputs_embeds=mm_emb,
                attention_mask=mm_mask,
                output_hidden_states=True,
                use_cache=False,
                return_dict=True,
            )
            n_vis = int(projected_patch.shape[1])
        else:
            inp = proc(ptxt, im).to("cuda", dtype=torch.bfloat16)
            out = model(**inp, output_hidden_states=True, use_cache=False)
            n_vis = 256

        logits = out.logits[0, -1].float()
        probs = F.softmax(logits, dim=-1)
        py = float(probs[yes_ids].sum().item())
        pn = float(probs[no_ids].sum().item())
        yn = py + pn
        p_yes_cond = (py / yn) if yn > 1e-12 else 0.5

        l_idxs = _layer_indices(len(out.hidden_states))
        feats = []
        for li in l_idxs:
            h = out.hidden_states[li][0].float()
            hv = h[1:1 + n_vis].mean(dim=0)
            hl = h[1 + n_vis:].mean(dim=0) if h.shape[0] > (1 + n_vis) else h[-1]
            feats.append(torch.cat([hv, hl], dim=-1).cpu().numpy().astype(np.float32))
        return p_yes_cond, yn, feats

    d34, dvcs = _load_both_suites()

    def _run_suite(items: List[Dict[str, Any]], axis_list: Tuple[str, ...], blank: bool) -> Dict[str, Any]:
        p_yes_l, yn_l = [], []
        feats_by_d = [[] for _ in DEPTH_NAMES]
        y = np.array([int(it["label"]) for it in items], dtype=np.int32)
        rooms = np.array([int(it["room_ord"]) for it in items], dtype=np.int32)
        axes = [it["axis"] for it in items]
        for it in items:
            im = _load_img(it["img_file"], bool(it.get("mirror_x", False)), size=224, blank=blank)
            py, yn, fs = _extract_item(im, it["question"])
            p_yes_l.append(py); yn_l.append(yn)
            for di, f in enumerate(fs):
                feats_by_d[di].append(f)
        zs = _eval_zeroshot(np.array(p_yes_l), np.array(yn_l), y, axes, axis_list)
        cv_by_depth = {}
        for di, dname in enumerate(DEPTH_NAMES):
            cv_by_depth[dname] = _eval_5fold_cv(np.stack(feats_by_d[di], axis=0), y, rooms, axes, axis_list)
        best_d = max(DEPTH_NAMES, key=lambda dn: cv_by_depth[dn]["pooled_acc"])
        return {"zeroshot": zs, "cv_by_depth": cv_by_depth, "best_depth": best_d, "best_cv_acc": cv_by_depth[best_d]["pooled_acc"]}

    pr34_real = _run_suite(d34, ("spatial_left_right", "negation_logic", "conjunction_and", "spatial_depth"), blank=False)
    pr34_blank = _run_suite(d34, ("spatial_left_right", "negation_logic", "conjunction_and", "spatial_depth"), blank=True)
    vcs_real = _run_suite(dvcs, ("vcs_mirror_lr", "vcs_visual_excl"), blank=False)
    vcs_blank = _run_suite(dvcs, ("vcs_mirror_lr", "vcs_visual_excl"), blank=True)

    payload = {
        "model_key": model_key, "family": "prismatic_7b_vla_ladder", "params_b": 7.5,
        "oft_bidirectional_2cam_proprio": is_oft,
        "depths": list(DEPTH_NAMES),
        "pr34c_real": pr34_real, "pr34c_blank": pr34_blank,
        "vcs340_real": vcs_real, "vcs340_blank": vcs_blank,
        "elapsed_sec": round(time.time() - t0, 1),
        "script_sha256": script_sha256(),
    }
    out_p.write_text(json.dumps(payload, indent=2))
    print(
        f"[PR35-A VLA DONE] {model_key}: VCS340 real={vcs_real['best_cv_acc']:.3f} ({vcs_real['best_depth']}) "
        f"blank={vcs_blank['best_cv_acc']:.3f} | PR34C real={pr34_real['best_cv_acc']:.3f} "
        f"blank={pr34_blank['best_cv_acc']:.3f} ({payload['elapsed_sec']}s)",
        flush=True,
    )


# ===========================================================================
# STAGE 3: EVALUATE QWEN3.5 BASE & RUA MODELS ACROSS 4 DEPTHS + BLANK CONTROLS
# ===========================================================================
def run_eval_qwen35(model_key: str) -> None:
    import torch
    import torch.nn.functional as F
    from transformers import AutoModelForImageTextToText, AutoProcessor

    out_p = OUT_DIR / f"multilayer__{model_key}.json"
    if out_p.exists():
        print(f"[PR35-A QWEN35] Skip existing {out_p}", flush=True)
        return

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    t0 = time.time()

    repo_id, params_b = QWEN35_MODELS[model_key]
    local_path = _resolve_hf_snapshot(repo_id)
    proc = AutoProcessor.from_pretrained(local_path, local_files_only=True)
    model = AutoModelForImageTextToText.from_pretrained(
        local_path, dtype=torch.bfloat16, device_map="cuda", local_files_only=True,
    ).eval()

    tok = proc.tokenizer
    yes_ids = sorted(set(tok.encode(s, add_special_tokens=False)[-1] for s in ("Yes", " Yes", "yes", " yes")))
    no_ids = sorted(set(tok.encode(s, add_special_tokens=False)[-1] for s in ("No", " No", "no", " no")))
    print(f"[PR35-A QWEN35] Loaded {model_key} ({repo_id}, {params_b}B)", flush=True)

    @torch.no_grad()
    def _extract_item(im: Image.Image, question: str) -> Tuple[float, float, List[np.ndarray]]:
        msgs = [{"role": "user", "content": [{"type": "image", "image": im}, {"type": "text", "text": question}]}]
        try:
            txt = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            txt = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inp = proc(text=[txt], images=[im], return_tensors="pt").to("cuda")
        out = model(**inp, output_hidden_states=True, use_cache=False)

        logits = out.logits[0, -1].float()
        probs = F.softmax(logits, dim=-1)
        py = float(probs[yes_ids].sum().item())
        pn = float(probs[no_ids].sum().item())
        yn = py + pn
        p_yes_cond = (py / yn) if yn > 1e-12 else 0.5

        l_idxs = _layer_indices(len(out.hidden_states))
        feats = []
        for li in l_idxs:
            h = out.hidden_states[li][0].float()
            h_mean = h.mean(dim=0)
            h_last = h[-1]
            feats.append(torch.cat([h_mean, h_last], dim=-1).cpu().numpy().astype(np.float32))
        return p_yes_cond, yn, feats

    d34, dvcs = _load_both_suites()

    def _run_suite(items: List[Dict[str, Any]], axis_list: Tuple[str, ...], blank: bool) -> Dict[str, Any]:
        p_yes_l, yn_l = [], []
        feats_by_d = [[] for _ in DEPTH_NAMES]
        y = np.array([int(it["label"]) for it in items], dtype=np.int32)
        rooms = np.array([int(it["room_ord"]) for it in items], dtype=np.int32)
        axes = [it["axis"] for it in items]
        for it in items:
            im = _load_img(it["img_file"], bool(it.get("mirror_x", False)), size=224, blank=blank)
            py, yn, fs = _extract_item(im, it["question"])
            p_yes_l.append(py); yn_l.append(yn)
            for di, f in enumerate(fs):
                feats_by_d[di].append(f)
        zs = _eval_zeroshot(np.array(p_yes_l), np.array(yn_l), y, axes, axis_list)
        cv_by_depth = {}
        for di, dname in enumerate(DEPTH_NAMES):
            cv_by_depth[dname] = _eval_5fold_cv(np.stack(feats_by_d[di], axis=0), y, rooms, axes, axis_list)
        best_d = max(DEPTH_NAMES, key=lambda dn: cv_by_depth[dn]["pooled_acc"])
        return {"zeroshot": zs, "cv_by_depth": cv_by_depth, "best_depth": best_d, "best_cv_acc": cv_by_depth[best_d]["pooled_acc"]}

    pr34_real = _run_suite(d34, ("spatial_left_right", "negation_logic", "conjunction_and", "spatial_depth"), blank=False)
    pr34_blank = _run_suite(d34, ("spatial_left_right", "negation_logic", "conjunction_and", "spatial_depth"), blank=True)
    vcs_real = _run_suite(dvcs, ("vcs_mirror_lr", "vcs_visual_excl"), blank=False)
    vcs_blank = _run_suite(dvcs, ("vcs_mirror_lr", "vcs_visual_excl"), blank=True)

    payload = {
        "model_key": model_key, "repo_id": repo_id, "family": f"qwen35_{int(params_b)}b_rua_ladder",
        "params_b": params_b, "depths": list(DEPTH_NAMES),
        "pr34c_real": pr34_real, "pr34c_blank": pr34_blank,
        "vcs340_real": vcs_real, "vcs340_blank": vcs_blank,
        "elapsed_sec": round(time.time() - t0, 1),
        "script_sha256": script_sha256(),
    }
    out_p.write_text(json.dumps(payload, indent=2))
    print(
        f"[PR35-A QWEN35 DONE] {model_key}: VCS340 real={vcs_real['best_cv_acc']:.3f} ({vcs_real['best_depth']}) "
        f"ZS={vcs_real['zeroshot']['pooled_acc']:.3f} blank={vcs_blank['best_cv_acc']:.3f} | "
        f"PR34C real={pr34_real['best_cv_acc']:.3f} blank={pr34_blank['best_cv_acc']:.3f} ({payload['elapsed_sec']}s)",
        flush=True,
    )


# ===========================================================================
# STAGE 4: OFFICIAL BIDIRECTIONAL OpenVLA-OFT-7B LIVE SERVER + 152-EP OOD/RECOMB
# ===========================================================================
def run_serve_oft_bidir(port: int) -> None:
    import torch
    from revival_r34_a_openvla_oft_full_audit import _load_oft_model_and_heads, _recv_msg, _send_msg

    model, proc, prop_proj, act_head, ds_stats = _load_oft_model_and_heads(load_heads=True, num_images=2)
    _patch_oft_bidirectional_sdpa(model)
    p_stats = ds_stats["libero_goal_no_noops"]["proprio"]
    p_low = np.array(p_stats["q01"], dtype=np.float32)
    p_high = np.array(p_stats["q99"], dtype=np.float32)

    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("127.0.0.1", port))
    srv.listen(8)
    print(f"[PR35-A OFT BIDIR SRV] Listening on 127.0.0.1:{port} (official bidirectional SDPA + 2-cam + proprio)", flush=True)

    try:
        while True:
            conn, _ = srv.accept()
            shutdown = False
            with conn:
                while True:
                    try:
                        raw = _recv_msg(conn)
                    except ConnectionError:
                        break
                    req = json.loads(raw.decode("utf-8"))
                    if req.get("cmd") == "quit":
                        _send_msg(conn, b'{"ok":true}')
                        shutdown = True
                        break
                    im_main = Image.open(io.BytesIO(base64.b64decode(req["main_png_b64"]))).convert("RGB")
                    im_wrist = Image.open(io.BytesIO(base64.b64decode(req["wrist_png_b64"]))).convert("RGB")
                    prop_raw = np.array(req["proprio"], dtype=np.float32)
                    prop_norm = np.clip(2.0 * (prop_raw - p_low) / (p_high - p_low + 1e-8) - 1.0, -1.0, 1.0)
                    ptxt = f"In: What action should the robot take to {req['prompt'].lower()}?\nOut:"
                    inp1 = proc(ptxt, im_main).to("cuda", dtype=torch.bfloat16)
                    inp2 = proc(ptxt, im_wrist).to("cuda", dtype=torch.bfloat16)
                    inp1["pixel_values"] = torch.cat([inp1["pixel_values"], inp2["pixel_values"]], dim=1)
                    with torch.no_grad():
                        acts, _ = model.predict_action(
                            **inp1, unnorm_key="libero_goal_no_noops",
                            proprio=prop_norm, proprio_projector=prop_proj, action_head=act_head,
                        )
                    chunk = []
                    for a in np.asarray(acts, dtype=np.float64):
                        a = a.copy()
                        g = 2.0 * a[-1] - 1.0
                        a[-1] = -float(np.sign(g)) if abs(g) > 1e-6 else -1.0
                        chunk.append([float(x) for x in a])
                    _send_msg(conn, json.dumps({"actions": chunk}).encode("utf-8"))
            if shutdown:
                break
    finally:
        srv.close()


def run_client_oft_bidir_live(vla_port: int) -> None:
    import revival_r34_a_openvla_oft_full_audit as pr34a

    pr34a.OUT_DIR = OUT_DIR
    pr34a.run_client_live_ood(vla_port=vla_port, n_starts_ood=3, n_starts_del=4, n_starts_recomb=5, max_steps=300)


# ===========================================================================
# STAGE 5: SUMMARIZE PR35-A (PAIRED McNEMAR + 85-ROOM PERMUTATIONS)
# ===========================================================================
def run_summarize() -> None:
    from scipy.stats import binomtest

    def _mcnemar_and_room_perm(va: List[int], vb: List[int], items: List[Dict[str, Any]]) -> Dict[str, Any]:
        b = sum(1 for a, x in zip(va, vb) if a == 1 and x == 0)
        c = sum(1 for a, x in zip(va, vb) if a == 0 and x == 1)
        p_mc = float(binomtest(min(b, c), b + c, 0.5).pvalue) if (b + c) > 0 else 1.0
        # 85-room sign-flip permutation
        by_r: Dict[int, float] = {}
        for a, x, it in zip(va, vb, items):
            r = int(it["room_ord"])
            by_r[r] = by_r.get(r, 0.0) + (a - x)
        diffs = np.array([by_r[r] for r in sorted(by_r)], dtype=np.float64)
        obs = float(diffs.sum())
        rng = np.random.default_rng(42)
        signs = rng.choice([-1.0, 1.0], size=(20000, len(diffs)))
        null = np.abs(signs @ diffs)
        p_room = float((np.sum(null >= abs(obs) - 1e-12) + 1) / (len(null) + 1))
        return {"k_a": sum(va), "k_b": sum(vb), "n": len(va), "b": b, "c": c, "p_mcnemar": p_mc, "p_85room": p_room}

    dvcs = json.loads(VCS_PATH.read_text())["items"]
    models = {}
    for mk in list(VLA_STAGES) + list(QWEN35_MODELS.keys()):
        p = OUT_DIR / f"multilayer__{mk}.json"
        if p.exists():
            models[mk] = json.loads(p.read_text())

    contrasts = {}
    def _best_vec(mk: str) -> List[int]:
        bd = models[mk]["vcs340_real"]["best_depth"]
        return models[mk]["vcs340_real"]["cv_by_depth"][bd]["correct_vec"]

    if "stage0_prismatic" in models and "stage2_openvla_oft_bidir" in models:
        contrasts["H_R35_1_prismatic_vs_oft_bidir_vcs340"] = _mcnemar_and_room_perm(
            _best_vec("stage0_prismatic"), _best_vec("stage2_openvla_oft_bidir"), dvcs,
        )
    if "fast_rua_4b" in models and "base_qwen35_4b" in models:
        contrasts["H_R35_2_fast_rua_4b_vs_base_qwen35_4b_vcs340"] = _mcnemar_and_room_perm(
            _best_vec("fast_rua_4b"), _best_vec("base_qwen35_4b"), dvcs,
        )
        contrasts["H_R35_2_zs_fast_rua_4b_vs_base_qwen35_4b_vcs340"] = _mcnemar_and_room_perm(
            models["fast_rua_4b"]["vcs340_real"]["zeroshot"]["correct_vec"],
            models["base_qwen35_4b"]["vcs340_real"]["zeroshot"]["correct_vec"],
            dvcs,
        )
    if "fast_rua_4b" in models and "stage2_openvla_oft_bidir" in models:
        contrasts["H_R35_3_fast_rua_4b_vs_oft_bidir_vcs340"] = _mcnemar_and_room_perm(
            _best_vec("fast_rua_4b"), _best_vec("stage2_openvla_oft_bidir"), dvcs,
        )

    ood_p = OUT_DIR / "pr34_a__openvla_oft_live_ood122.json"
    rec_p = OUT_DIR / "pr34_a__openvla_oft_recomb30.json"
    live_oft = {}
    if ood_p.exists():
        od = json.loads(ood_p.read_text())
        live_oft["ood122"] = od["summary"]
        can = {(e["tid"], e["start_idx"]): e["correct"] for e in od["episodes"] if e["cond"] == "canonical"}
        par = {(e["tid"], e["start_idx"]): e["correct"] for e in od["episodes"] if e["cond"] == "paraphrase"}
        keys = sorted(can.keys())
        b = sum(1 for k in keys if can[k] == 1 and par[k] == 0)
        c = sum(1 for k in keys if can[k] == 0 and par[k] == 1)
        contrasts["H_R35_4_oft_bidir_live_canon_vs_para30"] = {
            "canon_k": sum(can.values()), "para_k": sum(par.values()), "n": len(keys),
            "b": b, "c": c, "p_mcnemar": float(binomtest(min(b, c), b + c, 0.5).pvalue) if (b + c) > 0 else 1.0,
        }
    if rec_p.exists():
        rd = json.loads(rec_p.read_text())
        live_oft["recomb30"] = {"k": rd["k"], "n": rd["n"], "rate": rd["rate"]}

    compact = {}
    for mk, m in models.items():
        compact[mk] = {
            "params_b": m["params_b"],
            "vcs340_real_depths": {d: m["vcs340_real"]["cv_by_depth"][d]["pooled_acc"] for d in DEPTH_NAMES},
            "vcs340_real_best": m["vcs340_real"]["best_cv_acc"],
            "vcs340_real_zs": m["vcs340_real"]["zeroshot"]["pooled_acc"],
            "vcs340_real_yn": m["vcs340_real"]["zeroshot"]["mean_yn_mass"],
            "vcs340_blank_best": m["vcs340_blank"]["best_cv_acc"],
            "pr34c_real_depths": {d: m["pr34c_real"]["cv_by_depth"][d]["pooled_acc"] for d in DEPTH_NAMES},
            "pr34c_real_best": m["pr34c_real"]["best_cv_acc"],
            "pr34c_blank_best": m["pr34c_blank"]["best_cv_acc"],
            "pr34c_blank_by_axis": {ax: m["pr34c_blank"]["cv_by_depth"]["d100"]["by_axis"][ax]["acc"] for ax in m["pr34c_blank"]["cv_by_depth"]["d100"]["by_axis"]},
        }

    summary = {"models": compact, "live_oft_bidir": live_oft, "contrasts": contrasts, "script_sha256": script_sha256()}
    (OUT_DIR / "pr35_a_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=[
        "prefetch_bases", "build_vcs340", "eval_vla", "eval_qwen35",
        "serve_oft_bidir", "client_oft_bidir_live", "summarize",
    ])
    ap.add_argument("--model-key", type=str, default="")
    ap.add_argument("--port", type=int, default=20500)
    ap.add_argument("--vla-port", type=int, default=20500)
    args = ap.parse_args()

    if args.stage == "prefetch_bases":
        run_prefetch_bases()
    elif args.stage == "build_vcs340":
        run_build_vcs340()
    elif args.stage == "eval_vla":
        run_eval_vla(args.model_key)
    elif args.stage == "eval_qwen35":
        run_eval_qwen35(args.model_key)
    elif args.stage == "serve_oft_bidir":
        run_serve_oft_bidir(args.port)
    elif args.stage == "client_oft_bidir_live":
        run_client_oft_bidir_live(args.vla_port)
    elif args.stage == "summarize":
        run_summarize()


if __name__ == "__main__":
    main()
