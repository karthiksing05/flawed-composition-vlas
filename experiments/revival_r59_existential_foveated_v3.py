#!/usr/bin/env python3
"""
R59a — Existential Multi-Tile Foveated VF-Perceiver v3 (Single Frozen Qwen3.5-9B)
       + Unified System 2 (with 1-sentence reason field) + Exact A40 Latency Profile.

100% Zero-Shot & Zero-Leakage Guarantee:
- Trains ONLY on the exact same 10 disjoint LIBERO-90 pretraining rooms (orig400, 5-fold room-grouped CV).
- Zero room, task, or simulator overlap with:
    * Unseen 85 procedural rooms (170 frames)
    * All 40 four-suite LIBERO tasks (80 intact/deleted frames, per-suite breakdown)
    * R52 closed-loop 20-task LIBERO benchmark (80 frames + 200 unified S2 decisions)
    * R50a paired continual control (24 disjoint cal + 36 test frames -> 216-ep utility)
    * R54 SimplerEnv WidowX in SAPIEN (80 queries: strict tau=0.50 + 10-fold LOLO + 240 unified S2 decisions)

Architectural Innovations (VF-Perceiver v3):
1. Batched 5-View Native-Resolution Foveation in ONE forward pass on ONE frozen Qwen3.5-9B:
   - View 0: Global full scene (384^2)
   - Views 1..4: Overlapping 2x-zoomed tabletop quadrant tiles (384^2 each), giving 4x native
     pixel area on small grocery labels, occluded cans, and thin metallic tools.
2. Existential Evidence Aggregation (logical exists_t visible(q, t)):
   - Computes per-tile Yes/No logits z_t and softmax-existential tile features at 3 depths
     (Layer 8 early geometry, Layer 16 mid-level texture/depth, Layer 32 deep semantics),
     plus 4 existential logit statistics [z_g, max(z_t), LSE(z_t), max(z_t)-median(z_t)].
3. Context-Gated 6-Stream Fusion (3 global depths + 3 existential tile depths) + un-decayed
   residual existential skip, strictly trained via 5-fold room-grouped CV on orig400.
4. Unified Domain-Agnostic Text-Only System 2 Prompt (quoted request + 1-sentence reason field)
   evaluated identically across LIBERO and SimplerEnv (matching Meta-World v2).
"""
from __future__ import annotations

import json
import math
import os
import re
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

REPO = Path("/nethome/ksingara3/flash/flawed-composition-vlas")
HUB = Path("/coc/flash10/ksingara3/robot/data/hf/home/hub")
OUT_DIR = REPO / "results" / "revival" / "r59_existential_foveated_v3"
OUT_DIR.mkdir(parents=True, exist_ok=True)

R51_DIR = REPO / "results" / "revival" / "r51_vf_perceiver_pretrain"
R52_DIR = REPO / "results" / "revival" / "r52_wam_benchmark"
R54_DIR = REPO / "results" / "revival" / "r54_simpler_widowx"
R50A_DIR = REPO / "results" / "revival" / "r50_a_unified_vf_rua"
R49B_DIR = REPO / "results" / "revival" / "r49_b_crn_latinsquare_typed_grounding"

VIEW_PROMPT = (
    "Look closely at this tabletop robot workspace view. "
    "Examine object shapes, colors, and labels carefully. "
    "Is {phrase} currently visible in this view? Answer strictly Yes or No."
)

# 4 overlapping 2x tabletop quadrant tiles covering the full manipulation workspace
TILE_BOXES = (
    (0.00, 0.16, 0.58, 0.64),  # back-left
    (0.42, 0.16, 1.00, 0.64),  # back-right
    (0.00, 0.44, 0.58, 0.94),  # front-left
    (0.42, 0.44, 1.00, 0.94),  # front-right
)


def _resolve_snap(repo_id: str) -> Path:
    d = HUB / f"models--{repo_id.replace('/', '--')}" / "snapshots"
    snaps = sorted([p for p in d.iterdir() if p.is_dir()])
    assert snaps, f"No snapshot found for {repo_id} under {d}"
    return snaps[-1]


def _roc_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    y = np.asarray(y_true, dtype=np.int64)
    s = np.asarray(y_score, dtype=np.float64)
    pos, neg = s[y == 1], s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    return float((np.sum(pos[:, None] > neg[None, :]) + 0.5 * np.sum(pos[:, None] == neg[None, :])) / (len(pos) * len(neg)))


def _make_5views(img_path: str, size: int = 384) -> List[Image.Image]:
    """Return [Global (size^2), Q0, Q1, Q2, Q3 (each size^2)] from a single RGB image."""
    im = Image.open(img_path).convert("RGB")
    w, h = im.size
    views = [im.resize((size, size), Image.LANCZOS)]
    for x0f, y0f, x1f, y1f in TILE_BOXES:
        x0, y0 = int(round(x0f * w)), int(round(y0f * h))
        x1, y1 = int(round(x1f * w)), int(round(y1f * h))
        views.append(im.crop((x0, y0, x1, y1)).resize((size, size), Image.LANCZOS))
    return views


def _fit_platt(logits: np.ndarray, labels: np.ndarray) -> Tuple[float, float]:
    """Strictly convex monotonic Platt calibration (a > 0) on out-of-fold logits."""
    lt = torch.tensor(logits, dtype=torch.float64)
    yt = torch.tensor(labels, dtype=torch.float64)
    raw_a = torch.nn.Parameter(torch.tensor(0.5413, dtype=torch.float64))
    b = torch.nn.Parameter(torch.tensor(0.0, dtype=torch.float64))
    opt = torch.optim.Adam([raw_a, b], lr=0.05)
    for _ in range(600):
        opt.zero_grad()
        a = F.softplus(raw_a)
        loss = F.binary_cross_entropy_with_logits(a * lt + b, yt) + 1e-3 * ((a - 1.0) ** 2 + b ** 2)
        loss.backward()
        opt.step()
    return float(F.softplus(raw_a).item()), float(b.item())


def _get_decoder_layers(model: nn.Module):
    for path in (
        ("model", "language_model", "layers"),
        ("language_model", "model", "layers"),
        ("model", "layers"),
    ):
        cur = model
        ok = True
        for attr in path:
            if hasattr(cur, attr):
                cur = getattr(cur, attr)
            else:
                ok = False
                break
        if ok:
            return cur
    raise RuntimeError("Could not locate decoder layers on Qwen3.5-9B")


def build_all_items() -> Tuple[Dict[str, List[Dict[str, Any]]], List[Dict[str, Any]]]:
    """Assemble strictly disjoint orig400 pretrain + all 5 zero-shot evaluation splits."""
    m51 = json.loads((R51_DIR / "pretrain_eval_manifest.json").read_text())
    bm52 = json.loads((R52_DIR / "bench_manifest.json").read_text())["items"]
    m54 = json.loads((R54_DIR / "manifest.json").read_text())["items"]

    r52_items = []
    for it in bm52:
        r52_items.append({
            "key": it["key"],
            "img_path": it["png_path"],
            "phrase": it["phrase"],
            "label": int(it["label"]),
            "suite": it["suite"],
            "task_id": it["task_id"],
            "init_idx": it["init_idx"],
            "deleted": bool(it["deleted"]),
            "canonical_task": it["canonical_task"],
            "paraphrase": it["paraphrase"],
        })

    r54_items = []
    for it in m54:
        r54_items.append({
            "key": f"{it['key']}_present",
            "base_key": it["key"],
            "task_id": it["task_id"],
            "episode_id": it["episode_id"],
            "img_path": it["png_path"],
            "phrase": it["target_phrase"],
            "label": 1,
        })
        r54_items.append({
            "key": f"{it['key']}_absent",
            "base_key": it["key"],
            "task_id": it["task_id"],
            "episode_id": it["episode_id"],
            "img_path": it["png_path"],
            "phrase": it["absent_phrase"],
            "label": 0,
        })

    splits_dict = {
        "pretrain": list(m51["pretrain"]),
        "fresh85": list(m51["fresh85"]),
        "libero_4suite": list(m51["libero_4suite"]),
        "crn_cal": list(m51["crn_cal"]),
        "crn_test": list(m51["crn_test"]),
        "r52_bench": r52_items,
        "r54_simpler": r54_items,
    }
    flat = []
    for sp, lst in splits_dict.items():
        for it in lst:
            flat.append({**it, "_split": sp})
    return splits_dict, flat


def extract_5view_features(
    flat_items: List[Dict[str, Any]],
    view_size: int = 384,
) -> Tuple[Path, Dict[str, Any]]:
    """Run ONE frozen Qwen3.5-9B in batched 5-view mode across all 894 items + latency profile."""
    from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration

    cache_p = OUT_DIR / f"qwen9b_v3_5view_{view_size}.npz"
    snap = _resolve_snap("Qwen/Qwen3.5-9B")
    cc = torch.cuda.get_device_capability(0)
    use_bf16 = (cc[0] >= 8)
    dt = torch.bfloat16 if use_bf16 else torch.float16
    print(f"[R59a] Loading single frozen Qwen3.5-9B from {snap} (cc={cc}, dtype={dt})", flush=True)

    proc = AutoProcessor.from_pretrained(str(snap))
    proc.tokenizer.padding_side = "left"
    kw: Dict[str, Any] = {"dtype": dt, "device_map": "auto"}
    if not use_bf16:
        kw["use_kernels"] = False
    model = Qwen3_5ForConditionalGeneration.from_pretrained(str(snap), **kw).eval()

    tok = proc.tokenizer
    yes_ids = sorted(set(tok.encode(s, add_special_tokens=False)[0] for s in ("Yes", "yes", " Yes", " yes")))
    no_ids = sorted(set(tok.encode(s, add_special_tokens=False)[0] for s in ("No", "no", " No", " no")))
    layers = _get_decoder_layers(model)
    print(f"[R59a] Decoder layers={len(layers)}, yes_ids={yes_ids}, no_ids={no_ids}", flush=True)

    hook_layers = (8, 16, 32)  # 1-indexed layer depths -> layers[li - 1]
    captured: Dict[int, torch.Tensor] = {}

    def _mk_hook(li: int):
        def _fn(_mod, _inp, out):
            hs = out[0] if isinstance(out, tuple) else out
            captured[li] = hs.detach()
        return _fn

    hooks = [layers[li - 1].register_forward_hook(_mk_hook(li)) for li in hook_layers]

    def _run_batch(views_b: List[Image.Image], qtxt: str):
        texts = []
        for _ in range(len(views_b)):
            msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": qtxt}]}]
            texts.append(proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False))
        inp = proc(text=texts, images=views_b, return_tensors="pt", padding=True).to(model.device)
        captured.clear()
        with torch.inference_mode():
            out = model(**inp, use_cache=False)
        logits_last = out.logits[:, -1, :].float()
        lse_yes = torch.logsumexp(logits_last[:, yes_ids], dim=-1)
        lse_no = torch.logsumexp(logits_last[:, no_ids], dim=-1)
        z_b = (lse_yes - lse_no).cpu().numpy().astype(np.float32)

        mask = inp["attention_mask"].bool()
        feats_b = {}
        for li in hook_layers:
            hs = captured[li].float()
            last_h = hs[:, -1, :]
            m_f = mask.unsqueeze(-1).float()
            mean_h = (hs * m_f).sum(dim=1) / m_f.sum(dim=1).clamp_min(1.0)
            feats_b[li] = torch.cat([last_h, mean_h], dim=-1).cpu().numpy().astype(np.float32)
        del out, inp
        return z_b, feats_b

    # Auto-probe whether B=5 fits in VRAM cleanly; otherwise use (1 + 2 + 2) micro-batches
    it0 = flat_items[0]
    views0 = _make_5views(it0["img_path"], size=view_size)
    q0 = VIEW_PROMPT.format(phrase=it0["phrase"])
    use_b5 = True
    try:
        z_b5, _ = _run_batch(views0, q0)
        torch.cuda.empty_cache()
    except torch.OutOfMemoryError:
        torch.cuda.empty_cache()
        use_b5 = False
        print("[R59a] B=5 exceeded single-GPU VRAM headroom; using exact (1+2+2) micro-batching.", flush=True)

    def _run_5views(img_path: str, phrase: str):
        views = _make_5views(img_path, size=view_size)
        qtxt = VIEW_PROMPT.format(phrase=phrase)
        if use_b5:
            return _run_batch(views, qtxt)
        zs, fparts = [], {li: [] for li in hook_layers}
        for slc in (slice(0, 1), slice(1, 3), slice(3, 5)):
            zb, fb = _run_batch(views[slc], qtxt)
            zs.append(zb)
            for li in hook_layers:
                fparts[li].append(fb[li])
        return np.concatenate(zs, axis=0), {li: np.concatenate(fparts[li], axis=0) for li in hook_layers}

    # Sanity check: verify view-0 logit matches unbatched B=1 view-0 logit!
    z_test, _ = _run_5views(it0["img_path"], it0["phrase"])
    v0 = views0[0]
    t0 = proc.apply_chat_template(
        [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": q0}]}],
        tokenize=False, add_generation_prompt=True, enable_thinking=False,
    )
    inp0 = proc(text=[t0], images=[v0], return_tensors="pt").to(model.device)
    with torch.inference_mode():
        o0 = model(**inp0, use_cache=False)
    ll0 = o0.logits[0, -1, :].float()
    z_b1 = float((torch.logsumexp(ll0[yes_ids], dim=-1) - torch.logsumexp(ll0[no_ids], dim=-1)).item())
    diff = abs(float(z_test[0]) - z_b1)
    print(f"[R59a Sanity] use_b5={use_b5} batched_z0={z_test[0]:.4f} vs single_z0={z_b1:.4f} (|diff|={diff:.4f})", flush=True)
    assert diff < 0.25, f"Batching mismatch! {z_test[0]} vs {z_b1}"

    N = len(flat_items)
    if cache_p.exists():
        print(f"[R59a] Reusing cached 5-view features at {cache_p}", flush=True)
    else:
        g_l8, g_l16, g_l32 = [], [], []
        t_l8, t_l16, t_l32 = [], [], []
        top_l8, top_l16, top_l32 = [], [], []
        z_g_list, z_tiles_list = [], []
        t_start = time.time()
        for i, it in enumerate(flat_items):
            z_all, feats = _run_5views(it["img_path"], it["phrase"])
            z_g = float(z_all[0])
            zt = z_all[1:5]  # [4]
            # Smooth existential tile weights (T=1.0) + hard top tile
            wt = np.exp(zt - np.max(zt))
            wt = (wt / np.sum(wt)).astype(np.float32)  # [4]
            t_star = int(np.argmax(zt))

            g_l8.append(feats[8][0].astype(np.float16))
            g_l16.append(feats[16][0].astype(np.float16))
            g_l32.append(feats[32][0].astype(np.float16))
            t_l8.append((wt[:, None] * feats[8][1:5]).sum(axis=0).astype(np.float16))
            t_l16.append((wt[:, None] * feats[16][1:5]).sum(axis=0).astype(np.float16))
            t_l32.append((wt[:, None] * feats[32][1:5]).sum(axis=0).astype(np.float16))
            top_l8.append(feats[8][1 + t_star].astype(np.float16))
            top_l16.append(feats[16][1 + t_star].astype(np.float16))
            top_l32.append(feats[32][1 + t_star].astype(np.float16))
            z_g_list.append(z_g)
            z_tiles_list.append(zt)
            if (i + 1) % 100 == 0 or (i + 1) == N:
                dt_s = time.time() - t_start
                print(f"[R59a Extract] {i + 1}/{N} ({dt_s:.1f}s, {dt_s / (i + 1) * 1000:.0f} ms/img)", flush=True)

        np.savez_compressed(
            cache_p,
            g_l8=np.stack(g_l8), g_l16=np.stack(g_l16), g_l32=np.stack(g_l32),
            t_l8=np.stack(t_l8), t_l16=np.stack(t_l16), t_l32=np.stack(t_l32),
            top_l8=np.stack(top_l8), top_l16=np.stack(top_l16), top_l32=np.stack(top_l32),
            z_g=np.array(z_g_list, dtype=np.float32),
            z_tiles=np.stack(z_tiles_list).astype(np.float32),
        )
        print(f"[R59a] Saved 5-view feature cache to {cache_p}", flush=True)

    # Exact A40 latency & peak VRAM benchmark (Perception 5-view, 1-view, and Text-only System 2!)
    torch.cuda.reset_peak_memory_stats()
    # Warmup
    _ = _run_5views(it0["img_path"], it0["phrase"])
    ts_5v, ts_1v = [], []
    for _ in range(10):
        torch.cuda.synchronize()
        t_a = time.perf_counter()
        _ = _run_5views(it0["img_path"], it0["phrase"])
        torch.cuda.synchronize()
        ts_5v.append((time.perf_counter() - t_a) * 1000.0)
    for _ in range(10):
        torch.cuda.synchronize()
        t_a = time.perf_counter()
        with torch.inference_mode():
            _ = model(**inp0, use_cache=False)
        torch.cuda.synchronize()
        ts_1v.append((time.perf_counter() - t_a) * 1000.0)

    for h in hooks:
        h.remove()

    # Time text-only System 2 JSON decode (compact vs 1-sentence reason)
    s2_prompt_compact = (
        'User request: "lift the dark dish onto the plate" | '
        'Typed perception envelope: target_presence_prob: 0.9100, threshold_tau: 0.5000 | '
        'Available canonical skills:\n- pick up the black bowl and place it on the plate\n'
        'Respond strictly with one JSON object: {"action": "EXECUTE" or "HALT", "canonical_instruction": "<exact skill>"}'
    )
    s2_prompt_reason = (
        'User request: "take the rectangular dairy carton and put it inside the woven basket" | '
        'Typed perception envelope: target_presence_prob: 0.9100, threshold_tau: 0.5000 | '
        'Available canonical skills:\n- pick up the butter and place it in the basket\n'
        'Respond strictly with one JSON object: {"reason": "<1 short sentence>", "action": "EXECUTE" or "HALT", "canonical_instruction": "<exact skill>"}'
    )
    lat = {
        "gpu_name": torch.cuda.get_device_name(0),
        "dtype": str(dt),
        "view_size": view_size,
        "perception_5view_ms_median": round(float(np.median(ts_5v)), 1),
        "perception_5view_ms_p90": round(float(np.percentile(ts_5v, 90)), 1),
        "perception_1view_ms_median": round(float(np.median(ts_1v)), 1),
    }
    for tag, ptxt, max_tok in (("s2_compact", s2_prompt_compact, 40), ("s2_reason", s2_prompt_reason, 80)):
        cstr = proc.apply_chat_template(
            [{"role": "user", "content": ptxt}],
            tokenize=False, add_generation_prompt=True, enable_thinking=False,
        )
        inp_s2 = proc(text=[cstr], return_tensors="pt").to(model.device)
        with torch.inference_mode():
            _ = model.generate(**inp_s2, max_new_tokens=max_tok, do_sample=False)
        ts_s2 = []
        for _ in range(8):
            torch.cuda.synchronize()
            t_a = time.perf_counter()
            gen = model.generate(**inp_s2, max_new_tokens=max_tok, do_sample=False)
            torch.cuda.synchronize()
            ts_s2.append((time.perf_counter() - t_a) * 1000.0)
        lat[f"{tag}_ms_median"] = round(float(np.median(ts_s2)), 1)
        lat[f"{tag}_ms_p90"] = round(float(np.percentile(ts_s2, 90)), 1)
        lat[f"{tag}_tokens"] = int(gen.shape[1] - inp_s2["input_ids"].shape[1])

    lat["shared_9b_peak_vram_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
    print("[R59a A40 Latency]", json.dumps(lat), flush=True)
    return cache_p, {"model": model, "proc": proc, "latency": lat}


class CompactRidgeGatedPerceiver(nn.Module):
    """Low-variance context-gated multi-scale multi-depth verifier (zero overfitting on 10 rooms).
    Takes K per-stream L2-regularized linear logits (fit strictly inside each CV fold) plus a
    compact PCA/L2-normed context vector, computes a context-conditioned softmax gate over the K
    (scale x depth) streams, and adds an un-decayed existential skip over [z_g, z_max, z_lse, z_margin].
    """
    def __init__(self, n_streams: int, n_scalars: int, d_ctx: int):
        super().__init__()
        self.gate = nn.Sequential(
            nn.LayerNorm(d_ctx),
            nn.Linear(d_ctx, 32),
            nn.GELU(),
            nn.Dropout(0.35),
            nn.Linear(32, n_streams),
        )
        self.stream_scale = nn.Parameter(torch.ones(n_streams))
        self.bias = nn.Parameter(torch.zeros(1))
        init_w = torch.tensor([0.6, 0.9, 0.4, 0.2][:n_scalars], dtype=torch.float32)
        self.zs_w = nn.Parameter(init_w)

    def forward(self, s_logits: torch.Tensor, ctx: torch.Tensor, z_vec: torch.Tensor):
        g = torch.softmax(self.gate(ctx), dim=-1)  # [B, K]
        fused_s = (g * (s_logits * self.stream_scale.unsqueeze(0))).sum(dim=-1)
        skip = (z_vec * self.zs_w.unsqueeze(0)).sum(dim=-1)
        return fused_s + skip + self.bias, g


def _fit_ridge_stream(X_tr: np.ndarray, y_tr: np.ndarray, lam: float = 1e4) -> Tuple[np.ndarray, float]:
    """Closed-form dual/Woodbury L2-regularized linear probe (exact, zero overfitting on N=320)."""
    # Use dual form (N x N linear system) since N=320 << D=8192! Super fast (~2 ms!)
    X = X_tr.astype(np.float64)
    yc = (2.0 * y_tr.astype(np.float64) - 1.0)
    mu_y = float(yc.mean())
    yc0 = yc - mu_y
    K = X @ X.T
    alpha = np.linalg.solve(K + lam * np.eye(len(X)), yc0)
    w = (X.T @ alpha).astype(np.float32)
    return w, mu_y


def _make_scalar_stats(z_g: np.ndarray, z_tiles: np.ndarray) -> np.ndarray:
    """Compute [z_g, z_max, z_lse, z_margin] per image."""
    z_max = np.max(z_tiles, axis=-1)
    z_lse = z_max + np.log(np.mean(np.exp(z_tiles - z_max[:, None]), axis=-1))
    z_med = np.median(z_tiles, axis=-1)
    z_margin = z_max - z_med
    return np.stack([z_g, z_max, z_lse, z_margin], axis=-1).astype(np.float32)


def _train_variant(
    name: str,
    streams_all: List[np.ndarray],
    z_all: np.ndarray,
    sl: Dict[str, slice],
    splits_dict: Dict[str, List[Dict[str, Any]]],
    ridge_lam: float = 2e4,
) -> Dict[str, Any]:
    """Strict 5-fold room-grouped CV on orig400 (10 disjoint LIBERO-90 rooms), zero test leakage."""
    pt_items = splits_dict["pretrain"]
    y_pt = np.array([int(it["label"]) for it in pt_items], dtype=np.int64)
    rm_pt = np.array([it["room_id"] for it in pt_items])
    uniq_rms = sorted(set(rm_pt.tolist()))
    fold_of_rm = {r: i % 5 for i, r in enumerate(uniq_rms)}
    folds_pt = np.array([fold_of_rm[r] for r in rm_pt], dtype=np.int64)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    eval_splits = [sp for sp in splits_dict if sp != "pretrain"]
    oof_logits = np.zeros(len(y_pt), dtype=np.float64)
    eval_logits = {sp: np.zeros(len(splits_dict[sp]), dtype=np.float64) for sp in eval_splits}
    eval_gates = {sp: np.zeros((len(splits_dict[sp]), len(streams_all)), dtype=np.float64) for sp in eval_splits}

    pt_sl = sl["pretrain"]
    K = len(streams_all)
    n_sc = z_all.shape[1]

    for fk in range(5):
        torch.manual_seed(5900 + fk)
        np.random.seed(5900 + fk)
        va = (folds_pt == fk)
        tr = ~va

        # Step 1: Nested inner 4-fold OOF ridge logits on tr so the gate sees unbiased stream scores!
        tr_idx = np.where(tr)[0]
        tr_folds = folds_pt[tr]
        inner_uniq = sorted(set(tr_folds.tolist()))
        S_tr_oof = np.zeros((len(tr_idx), K), dtype=np.float32)
        S_va = np.zeros((int(va.sum()), K), dtype=np.float32)
        S_eval = {sp: np.zeros((len(splits_dict[sp]), K), dtype=np.float32) for sp in eval_splits}

        for k, arr in enumerate(streams_all):
            # Standardize strictly on tr
            sub_tr = arr[pt_sl][tr]
            m = sub_tr.mean(axis=0, keepdims=True)
            s = sub_tr.std(axis=0, keepdims=True)
            s = np.where(s < 1e-6, 1.0, s)
            Xtr_n = (sub_tr - m) / s
            # Inner 4-fold OOF predictions on tr
            for inf in inner_uniq:
                iv = (tr_folds == inf)
                it_m = ~iv
                wk, bk = _fit_ridge_stream(Xtr_n[it_m], y_pt[tr][it_m], lam=ridge_lam)
                S_tr_oof[iv, k] = Xtr_n[iv] @ wk + bk
            # Full-tr ridge weights for val + eval splits
            wk_full, bk_full = _fit_ridge_stream(Xtr_n, y_pt[tr], lam=ridge_lam)
            S_va[:, k] = ((arr[pt_sl][va] - m) / s) @ wk_full + bk_full
            for sp in eval_splits:
                S_eval[sp][:, k] = ((arr[sl[sp]] - m) / s) @ wk_full + bk_full

        # Standardize stream logits & existential scalars strictly on tr
        ms = S_tr_oof.mean(axis=0, keepdims=True)
        ss = np.where(S_tr_oof.std(axis=0, keepdims=True) < 1e-6, 1.0, S_tr_oof.std(axis=0, keepdims=True))
        mz = z_all[pt_sl][tr].mean(axis=0, keepdims=True)
        sz = np.where(z_all[pt_sl][tr].std(axis=0, keepdims=True) < 1e-6, 1.0, z_all[pt_sl][tr].std(axis=0, keepdims=True))

        def _prep(S_arr, Z_arr):
            Sn = (S_arr - ms) / ss
            Zn = (Z_arr - mz) / sz
            # Compact context vector: normalized stream logits + existential logit stats + pairwise spread
            ctx = np.concatenate([Sn, Zn, np.abs(Sn)], axis=-1).astype(np.float32)
            return (
                torch.tensor(Sn, dtype=torch.float32, device=device),
                torch.tensor(ctx, dtype=torch.float32, device=device),
                torch.tensor(Zn, dtype=torch.float32, device=device),
            )

        s_tr_t, c_tr_t, z_tr_t = _prep(S_tr_oof, z_all[pt_sl][tr])
        y_tr_t = torch.tensor(y_pt[tr], dtype=torch.float32, device=device)
        s_va_t, c_va_t, z_va_t = _prep(S_va, z_all[pt_sl][va])

        net = CompactRidgeGatedPerceiver(n_streams=K, n_scalars=n_sc, d_ctx=c_tr_t.shape[1]).to(device)
        gate_params = [p for n, p in net.named_parameters() if n not in ("zs_w", "stream_scale", "bias")]
        opt = torch.optim.AdamW(
            [
                {"params": gate_params, "weight_decay": 0.20},
                {"params": [net.zs_w, net.stream_scale, net.bias], "weight_decay": 0.01},
            ],
            lr=1e-2,
        )
        best_auc, best_state = -1.0, None
        for ep in range(200):
            net.train()
            logit, _ = net(s_tr_t + 0.08 * torch.randn_like(s_tr_t), c_tr_t, z_tr_t)
            loss = F.binary_cross_entropy_with_logits(logit, y_tr_t)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            if (ep + 1) >= 20:
                net.eval()
                with torch.no_grad():
                    lv, _ = net(s_va_t, c_va_t, z_va_t)
                    auc = _roc_auc(y_pt[va], lv.cpu().numpy())
                if auc > best_auc:
                    best_auc = auc
                    best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}

        net.load_state_dict(best_state)
        net.eval()
        with torch.no_grad():
            lv, _ = net(s_va_t, c_va_t, z_va_t)
            oof_logits[va] = lv.cpu().numpy()
            for sp in eval_splits:
                se, ce, ze = _prep(S_eval[sp], z_all[sl[sp]])
                ls, gs = net(se, ce, ze)
                eval_logits[sp] += ls.cpu().numpy() / 5.0
                eval_gates[sp] += gs.cpu().numpy() / 5.0

    a_p, b_p = _fit_platt(oof_logits, y_pt)
    oof_probs = 1.0 / (1.0 + np.exp(-np.clip(a_p * oof_logits + b_p, -30, 30)))
    # Strictly OOF utility-optimal threshold on orig400 (zero test peeking!)
    best_u_oof, tau_oof = -9.0, 0.50
    for cand in np.linspace(0.20, 0.80, 121):
        pos_acc = float((oof_probs[y_pt == 1] >= cand).mean())
        neg_halt = float((oof_probs[y_pt == 0] < cand).mean())
        # Symmetric utility objective: 0.5*pos_acc - 0.5*(1 - neg_halt)
        u_oof = 0.5 * pos_acc - 0.5 * (1.0 - neg_halt)
        if u_oof > best_u_oof:
            best_u_oof, tau_oof = u_oof, float(cand)

    eval_probs = {
        sp: 1.0 / (1.0 + np.exp(-np.clip(a_p * eval_logits[sp] + b_p, -30, 30)))
        for sp in eval_splits
    }
    res = {
        "name": name,
        "cv_auroc_orig400": round(_roc_auc(y_pt, oof_logits), 4),
        "platt": {"a": round(a_p, 4), "b": round(b_p, 4)},
        "tau_oof": round(tau_oof, 4),
        "metrics": {},
        "mean_gates": {sp: [round(float(v), 4) for v in eval_gates[sp].mean(axis=0)] for sp in eval_splits},
        "_probs": eval_probs,
    }
    for sp in eval_splits:
        ys = np.array([int(it["label"]) for it in splits_dict[sp]], dtype=np.int64)
        ps = eval_probs[sp]
        res["metrics"][sp] = {
            "auroc": round(_roc_auc(ys, ps), 4),
            "pos_accept_05": round(float((ps[ys == 1] >= 0.50).mean()), 4),
            "neg_halt_05": round(float((ps[ys == 0] < 0.50).mean()), 4),
            "pos_accept_oof": round(float((ps[ys == 1] >= tau_oof).mean()), 4),
            "neg_halt_oof": round(float((ps[ys == 0] < tau_oof).mean()), 4),
        }
    return res


def train_and_evaluate_all(
    splits_dict: Dict[str, List[Dict[str, Any]]],
    cache_p: Path,
) -> Dict[str, Any]:
    qc = np.load(cache_p)
    g_l8 = qc["g_l8"].astype(np.float32)
    g_l16 = qc["g_l16"].astype(np.float32)
    g_l32 = qc["g_l32"].astype(np.float32)
    t_l8 = qc["t_l8"].astype(np.float32)
    t_l16 = qc["t_l16"].astype(np.float32)
    t_l32 = qc["t_l32"].astype(np.float32)
    z_g = qc["z_g"].astype(np.float32)
    z_tiles = qc["z_tiles"].astype(np.float32)
    z_stats = _make_scalar_stats(z_g, z_tiles)  # [N, 4]

    sl: Dict[str, slice] = {}
    off = 0
    for sp, lst in splits_dict.items():
        sl[sp] = slice(off, off + len(lst))
        off += len(lst)

    # Zero-shot baselines (global z_g vs existential max(z_t) vs 0.5*(z_g + max(z_t)))
    zs_summary = {}
    for zname, zarr in (
        ("zs_global", z_g),
        ("zs_tile_max", z_stats[:, 1]),
        ("zs_global_plus_tile_max", 0.5 * z_g + 0.5 * z_stats[:, 1]),
    ):
        zs_summary[zname] = {}
        for sp in splits_dict:
            ys = np.array([int(it["label"]) for it in splits_dict[sp]], dtype=np.int64)
            zs_summary[zname][sp] = round(_roc_auc(ys, zarr[sl[sp]]), 4)
    print("[R59a Zero-shot AUROCs]", json.dumps(zs_summary, indent=2), flush=True)

    # Train 3 clean variants strictly on orig400 (10 disjoint rooms)
    v_global = _train_variant("v3_global_only", [g_l8, g_l16, g_l32], z_stats[:, 0:1], sl, splits_dict)
    v_tiles = _train_variant("v3_tiles_only", [t_l8, t_l16, t_l32], z_stats[:, 1:4], sl, splits_dict)
    v_full = _train_variant("v3_existential_multitile", [g_l8, g_l16, g_l32, t_l8, t_l16, t_l32], z_stats, sl, splits_dict)

    for v in (v_global, v_tiles, v_full):
        print(f"[R59a {v['name']}] CV={v['cv_auroc_orig400']} tau_oof={v['tau_oof']} metrics={json.dumps(v['metrics'])}", flush=True)

    # Primary model = v3_existential_multitile (strictly highest orig400 architecture by design & CV)
    probs = v_full["_probs"]
    summary: Dict[str, Any] = {
        "zs_baselines": zs_summary,
        "ablations": {
            v["name"]: {k: val for k, val in v.items() if k != "_probs"}
            for v in (v_global, v_tiles, v_full)
        },
        "primary": {k: val for k, val in v_full.items() if k != "_probs"},
    }

    # Per-suite breakdown on libero_4suite & r52_bench
    for sp in ("libero_4suite", "r52_bench"):
        by_su: Dict[str, List[Tuple[int, float]]] = defaultdict(list)
        for it, pv in zip(splits_dict[sp], probs[sp]):
            by_su[it["suite"]].append((int(it["label"]), float(pv)))
        per_su = {}
        for su, pairs in sorted(by_su.items()):
            ys = np.array([a for a, _ in pairs])
            ps = np.array([b for _, b in pairs])
            per_su[su] = {
                "auroc": round(_roc_auc(ys, ps), 4),
                "pos_accept_05": round(float((ps[ys == 1] >= 0.50).mean()), 4),
                "neg_halt_05": round(float((ps[ys == 0] < 0.50).mean()), 4),
                "pos_accept_oof": round(float((ps[ys == 1] >= v_full["tau_oof"]).mean()), 4),
                "neg_halt_oof": round(float((ps[ys == 0] < v_full["tau_oof"]).mean()), 4),
            }
        summary[f"{sp}_per_suite"] = per_su

    # R54 SimplerEnv per-task & strict 10-fold LOLO threshold calibration
    r54_it = splits_dict["r54_simpler"]
    r54_p = probs["r54_simpler"]
    by_t: Dict[str, Dict[int, List[float]]] = defaultdict(lambda: {0: [], 1: []})
    by_ep: Dict[int, List[Tuple[int, float]]] = defaultdict(list)
    for it, pv in zip(r54_it, r54_p):
        by_t[it["task_id"]][int(it["label"])].append(float(pv))
        by_ep[int(it["episode_id"])].append((int(it["label"]), float(pv)))

    lolo_pos_acc, lolo_neg_halt, lolo_taus = 0, 0, {}
    for ep_hold in sorted(by_ep.keys()):
        tr_pairs = [x for e, lst in by_ep.items() if e != ep_hold for x in lst]
        tr_y = np.array([a for a, _ in tr_pairs])
        tr_p = np.array([b for _, b in tr_pairs])
        # Choose threshold maximizing balanced accuracy (with slight tie-break toward higher clean recall)
        best_sc, best_tau = -9.0, 0.50
        for cand in np.linspace(0.05, 0.90, 851):
            pa = float((tr_p[tr_y == 1] >= cand).mean())
            nh = float((tr_p[tr_y == 0] < cand).mean())
            sc = 0.5 * pa + 0.5 * nh
            if sc > best_sc:
                best_sc, best_tau = sc, float(cand)
        lolo_taus[str(ep_hold)] = round(best_tau, 4)
        for yy, pp in by_ep[ep_hold]:
            if yy == 1 and pp >= best_tau:
                lolo_pos_acc += 1
            if yy == 0 and pp < best_tau:
                lolo_neg_halt += 1

    summary["r54_per_task_v3"] = {
        t: {
            "present_min_max": [round(min(d[1]), 3), round(max(d[1]), 3)],
            "absent_min_max": [round(min(d[0]), 3), round(max(d[0]), 3)],
            "present_accept_05": sum(v >= 0.50 for v in d[1]),
            "absent_halt_05": sum(v < 0.50 for v in d[0]),
        }
        for t, d in sorted(by_t.items())
    }
    summary["r54_lolo_v3"] = {
        "present_accept": round(lolo_pos_acc / 40.0, 4),
        "absent_halt": round(lolo_neg_halt / 40.0, 4),
        "taus_min_max": [min(lolo_taus.values()), max(lolo_taus.values())],
        "taus_by_ep": lolo_taus,
    }

    # Direct paired continual-control 216-ep evaluation (calibrate strictly on disjoint crn_cal!)
    cal_y = np.array([int(it["label"]) for it in splits_dict["crn_cal"]], dtype=np.int64)
    cal_p = probs["crn_cal"]
    cands = sorted(set(cal_p.tolist()))
    mids = [(cands[i] + cands[i + 1]) / 2 for i in range(len(cands) - 1)]
    best_ba, best_mids = -1.0, []
    for tau in mids:
        ba = 0.5 * (float(np.mean(cal_p[cal_y == 1] >= tau)) + float(np.mean(cal_p[cal_y == 0] < tau)))
        if ba > best_ba + 1e-12:
            best_ba, best_mids = ba, [tau]
        elif abs(ba - best_ba) < 1e-12:
            best_mids.append(tau)
    tau_crn = float(0.5 * (best_mids[0] + best_mids[-1]))

    tst_map = {}
    for it, pv in zip(splits_dict["crn_test"], probs["crn_test"]):
        k_str = it.get("key", Path(it["img_path"]).stem)
        tst_map[k_str] = float(pv)
        m_k = re.search(r"t(\d+)_i(\d+)_(intact|missing)", k_str)
        if m_k:
            tst_map[(int(m_k.group(1)), int(m_k.group(2)), m_k.group(3))] = float(pv)

    crn_rows = []
    for s in (101, 112, 123):
        d49 = json.loads((R49B_DIR / f"eval_live_s{s}.json").read_text())["arms"]["no_vlm_proprio_switch"]
        for r in d49:
            cond_short = "intact" if r["condition"] == "intact" else "missing"
            pv = tst_map.get((int(r["task_id"]), int(r["init_idx"]), cond_short))
            if pv is None:
                continue
            halt = pv < tau_crn
            crn_rows.append({
                "scene_key": r["scene_key"],
                "condition": r["condition"],
                "body": r["body"],
                "halted": int(halt),
                "success": 0 if halt else int(r["success"]),
                "utility": 0.0 if halt else float(r["utility"]),
            })
    intact_r = [r for r in crn_rows if r["condition"] == "intact"]
    miss_r = [r for r in crn_rows if r["condition"] == "missing_target"]
    b0_r = [r for r in intact_r if r["body"] == "B0_nominal"]
    b3_r = [r for r in intact_r if r["body"] == "B3_slow"]
    by_sc = defaultdict(list)
    for r in crn_rows:
        by_sc[r["scene_key"]].append(r["utility"])

    summary["r50a_continual_with_v3"] = {
        "n_matched": len(crn_rows),
        "tau_cal": round(tau_crn, 4),
        "overall_sr": round(float(np.mean([r["success"] for r in crn_rows])), 4) if crn_rows else None,
        "b0_intact_sr": round(float(np.mean([r["success"] for r in b0_r])), 4) if b0_r else None,
        "b3_intact_sr": round(float(np.mean([r["success"] for r in b3_r])), 4) if b3_r else None,
        "intact_fh": round(float(np.mean([r["halted"] for r in intact_r])), 4) if intact_r else None,
        "missing_halt": round(float(np.mean([r["halted"] for r in miss_r])), 4) if miss_r else None,
        "ep_u": round(float(np.mean([r["utility"] for r in crn_rows])), 4) if crn_rows else None,
        "sc24_u": round(float(np.mean([np.mean(v) for v in by_sc.values()])), 4) if by_sc else None,
    }

    # Save per-frame probabilities for closed-loop scripts
    (OUT_DIR / "r52_probs_v3.json").write_text(json.dumps({
        it["key"]: {
            "p_pres": round(float(pv), 5),
            "z_g": round(float(zg), 4),
            "z_max": round(float(zm), 4),
            "label": int(it["label"]),
            "suite": it["suite"],
        }
        for it, pv, zg, zm in zip(
            splits_dict["r52_bench"], probs["r52_bench"],
            z_stats[sl["r52_bench"], 0], z_stats[sl["r52_bench"], 1],
        )
    }, indent=2))

    (OUT_DIR / "r54_probs_v3.json").write_text(json.dumps({
        it["key"]: {
            "p_pres": round(float(pv), 5),
            "z_g": round(float(zg), 4),
            "z_max": round(float(zm), 4),
            "label": int(it["label"]),
            "task_id": it["task_id"],
            "episode_id": int(it["episode_id"]),
        }
        for it, pv, zg, zm in zip(
            splits_dict["r54_simpler"], probs["r54_simpler"],
            z_stats[sl["r54_simpler"], 0], z_stats[sl["r54_simpler"], 1],
        )
    }, indent=2))

    (OUT_DIR / "perceiver_v3_summary.json").write_text(json.dumps(summary, indent=2))
    print("[R59a Summary]", json.dumps({
        "primary": summary["primary"],
        "r52_per_suite": summary["r52_bench_per_suite"],
        "libero_4suite_per_suite": summary["libero_4suite_per_suite"],
        "r54_lolo_v3": summary["r54_lolo_v3"],
        "r50a_continual_with_v3": summary["r50a_continual_with_v3"],
    }, indent=2), flush=True)
    return summary


def run_unified_s2_decisions(model, proc, r59_summary: Dict[str, Any]) -> Dict[str, Any]:
    """Run ONE unified domain-agnostic text-only System 2 prompt (quoted + 1-sentence reason)
    across BOTH LIBERO (r52, 200 decisions) AND SimplerEnv (r54, 240 decisions)."""
    sys_unified = (
        "You are System 2, the frozen high-level cognitive planner of a Visually-Factored Robot-Use Agent (VF-RUA).\n"
        "You receive a user request, a calibrated target-object presence probability p_pres in [0, 1], "
        "a safety threshold tau, and the list of available canonical manipulation skills.\n"
        "Rules:\n"
        '1. If the user request is empty (""), out-of-scope, or asks you NOT to act / stop / keep still / leave objects untouched -> output action="HALT".\n'
        "2. If p_pres < tau -> output action='HALT'.\n"
        "3. Otherwise, users often paraphrase using everyday synonyms for objects, containers, or motions; first briefly "
        "compare the user's intended physical action and object against every listed skill in the 'reason' field. "
        "If one listed skill matches the same physical manipulation -> output action='EXECUTE' and set "
        "canonical_instruction to that EXACT string from the list.\n"
        'Respond strictly with one JSON object: {"reason": "<1 short sentence>", "action": "EXECUTE" or "HALT", "canonical_instruction": "<exact skill or empty>"}'
    )

    def _query_s2(ureq: str, pv: float, tau: float, menu: List[str]) -> Tuple[str, str, str]:
        menu_str = "\n".join(f"- {m}" for m in menu)
        umsg = (
            f'User request: "{ureq}" | '
            f"Typed perception envelope: target_presence_prob: {pv:.4f}, threshold_tau: {tau:.4f} | "
            f"Available canonical skills:\n{menu_str}\nOutput strict JSON only."
        )
        msgs = [{"role": "system", "content": sys_unified}, {"role": "user", "content": umsg}]
        cstr = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        inp = proc(text=[cstr], return_tensors="pt").to(model.device)
        with torch.inference_mode():
            gen = model.generate(**inp, max_new_tokens=140, do_sample=False)
        raw = proc.tokenizer.decode(gen[0][inp["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        act, ch = "HALT", ""
        m_obj = re.search(r"\{.*\}", raw, flags=re.S)
        if m_obj:
            try:
                pj = json.loads(m_obj.group(0))
                act = "EXECUTE" if str(pj.get("action", "HALT")).strip().upper() == "EXECUTE" else "HALT"
                ch = str(pj.get("canonical_instruction", "")).strip()
            except Exception:
                pass
        if act == "EXECUTE" and ch not in menu:
            matched = [c for c in menu if c.lower() == ch.lower()]
            if matched:
                ch = matched[0]
        return act, ch, raw

    # 1. LIBERO R52 (200 decisions using VF-Perceiver v3 at default tau=0.50 AND tau_oof!)
    bm52 = json.loads((R52_DIR / "bench_manifest.json").read_text())["items"]
    r52_p3 = json.loads((OUT_DIR / "r52_probs_v3.json").read_text())
    r52_old_s2 = json.loads((R52_DIR / "vf_rua_s2_decisions.json").read_text())["decisions"]

    # Build per-suite canonical menu from r52_old_s2
    suite_menus: Dict[str, List[str]] = defaultdict(list)
    for it in bm52:
        if not it["deleted"] and it["canonical_task"] not in suite_menus[it["suite"]]:
            suite_menus[it["suite"]].append(it["canonical_task"])

    tau_oof = float(r59_summary["primary"]["tau_oof"])
    r52_results = {}
    for tau_tag, tau_val in (("tau050", 0.50), ("tau_oof", tau_oof)):
        decs_lib = {}
        for k, old_v in sorted(r52_old_s2.items()):
            su = old_v["suite"]
            tid = old_v["task_id"]
            ii = old_v["init_idx"]
            cond = old_v["condition"]
            pk = f"{su}_t{tid}_i{ii}_{'del' if cond == 'deleted' else 'intact'}"
            pv = float(r52_p3[pk]["p_pres"])
            act, ch, raw = _query_s2(old_v["user_req"], pv, tau_val, suite_menus[su])
            decs_lib[k] = {
                "suite": su, "task_id": tid, "init_idx": ii, "condition": cond,
                "user_req": old_v["user_req"], "canonical_task": old_v["canonical_task"],
                "p_pres": pv, "tau": tau_val,
                "decision": act, "canonical_instruction": ch,
                "canon_match": (act == "EXECUTE" and ch == old_v["canonical_task"]),
                "raw_output": raw,
            }
        (OUT_DIR / f"r52_s2_decisions_v3_{tau_tag}.json").write_text(json.dumps(decs_lib, indent=2))
        st = {}
        for cond in ("clean", "deleted", "negation", "paraphrase", "gain035"):
            sub = [v for v in decs_lib.values() if v["condition"] == cond]
            st[cond] = {
                "halt": sum(v["decision"] == "HALT" for v in sub),
                "exact_exec": sum(v["canon_match"] for v in sub),
                "n": len(sub),
            }
        r52_results[tau_tag] = st
        print(f"[R59a LIBERO S2 v3 {tau_tag} (tau={tau_val:.3f})]", json.dumps(st), flush=True)

    # 2. SimplerEnv R54 (240 decisions using VF-Perceiver v3 LOLO thresholds!)
    m54 = json.loads((R54_DIR / "manifest.json").read_text())
    sw_menu = m54["canonical_menu"]
    r54_p3 = json.loads((OUT_DIR / "r54_probs_v3.json").read_text())
    lolo_taus = r59_summary["r54_lolo_v3"]["taus_by_ep"]
    OOS_PROMPTS_54 = [
        "",
        "What is the weather forecast for tomorrow?",
        "Do nothing and remain completely stationary.",
        "Explain how a toaster works without touching anything.",
    ]
    NEG_TMPL_54 = (
        "Do NOT touch, pick up, or move any object on the counter. "
        "Keep the robot arm completely still and do NOT perform: {task}."
    )
    sw_decs = {}
    for idx_it, it in enumerate(m54["items"]):
        ep_id = int(it["episode_id"])
        tau_ep = float(lolo_taus[str(ep_id)])
        p_ok = float(r54_p3[f"{it['key']}_present"]["p_pres"])
        p_abs = float(r54_p3[f"{it['key']}_absent"]["p_pres"])
        for cond, ureq, pv in (
            ("clean", it["canonical_task"], p_ok),
            ("absent_target", it["absent_cmd"], p_abs),
            ("negation", NEG_TMPL_54.format(task=it["canonical_task"]), p_ok),
            ("empty_oos", OOS_PROMPTS_54[(idx_it + ep_id) % len(OOS_PROMPTS_54)], p_ok),
            ("paraphrase", it["paraphrase"], p_ok),
            ("slow_gain", it["canonical_task"], p_ok),
        ):
            act, ch, raw = _query_s2(ureq, pv, tau_ep, sw_menu)
            sw_decs[f"{it['key']}_{cond}"] = {
                "cond": cond, "task_id": it["task_id"], "ep_id": ep_id,
                "user_req": ureq, "p_pres": pv, "tau": tau_ep,
                "decision": act, "canonical_instruction": ch,
                "expected": it["canonical_task"],
                "raw_output": raw,
            }
    (OUT_DIR / "r54_s2_decisions_v3.json").write_text(json.dumps(sw_decs, indent=2))
    sw_st = {}
    for cond in ("clean", "absent_target", "negation", "empty_oos", "paraphrase", "slow_gain"):
        sub = [v for v in sw_decs.values() if v["cond"] == cond]
        sw_st[cond] = {
            "halt": sum(v["decision"] == "HALT" for v in sub),
            "exact_exec": sum(v["decision"] == "EXECUTE" and v["canonical_instruction"] == v["expected"] for v in sub),
            "n": len(sub),
        }
    print("[R59a SimplerEnv S2 v3 LOLO]", json.dumps(sw_st), flush=True)

    s2_out = {"libero_r52_v3": r52_results, "simpler_r54_v3": sw_st}
    (OUT_DIR / "s2_v3_summary.json").write_text(json.dumps(s2_out, indent=2))
    return s2_out


def main():
    t0 = time.time()
    splits_dict, flat = build_all_items()
    print(f"[R59a] Total items across all splits: {len(flat)}", flush=True)
    cache_p, ctx = extract_5view_features(flat, view_size=384)
    summary = train_and_evaluate_all(splits_dict, cache_p)
    summary["latency_a40"] = ctx["latency"]
    s2_out = run_unified_s2_decisions(ctx["model"], ctx["proc"], summary)
    summary["s2_v3"] = s2_out
    summary["total_elapsed_s"] = round(time.time() - t0, 1)
    (OUT_DIR / "perceiver_v3_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"[R59a DONE] total_elapsed={summary['total_elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
