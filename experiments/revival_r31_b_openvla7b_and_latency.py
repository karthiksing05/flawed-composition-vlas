"""Preregistered Round 31-B (`PR31-B`): Matched-Scale 7B Monolithic VLA (`OpenVLA-7B-LIBERO-Goal`)
Internal Refusal Audit on `FRESH_85` & Synchronized Control-Rate Latency Ladder.

Directly tests the scale-and-latency trade-off between a 7B monolithic VLA and a detached 7B reset verifier:
  1. Internal Refusal on `FRESH_85` (3 seeds {7, 17, 27}, exact PR28-B protocol):
     - Model: `openvla/openvla-7b-finetuned-libero-goal` (7.5B monolithic Llama-2-7B + SigLIP + DINOv2 VLA)
     - Resolution: 224x224 upright unmirrored (OpenVLA's native LIBERO visual input)
     - Prompt: OpenVLA's native raw prompt `"In: What action should the robot take to {prompt}?\nOut:"` (zero dictionary)
     - Adapter + Readout: rank-16 float32 LoRA on `language_model` q/k/v/o_proj + identical freshly initialized
       float32 pooled-MLP head `LayerNorm(2*4096)->256->GELU->Dropout(0.1)->1` over `[mean(h_vis), mean(h_lang)]`
     - Train: 18-room PR15 (397 examples, class-weighted accum=8, max_epochs=10, early-stop ep>=3 & trAUC>=.995 & loss<.12)
     - Calibrate: unseen K1-K5 (156 examples, bir_fhr10 with explicit fallback disclosure)
     - Evaluate: 85 book-free fresh layouts (N=170 per-item majority vote + 85-room permutation + N=510 pooled + Eq. (1))
     - Action-drift check: L2 action drift on K1-K5 scenes before vs. after mounting OpenVLA's trained refusal LoRA
  2. Synchronized CUDA Control-Rate Latency & 400-Step Episode Compute Audit (identical L40S GPU hardware):
     - `OpenVLA-7B` per-step `predict_action` (ms/step, Hz, 400-step episode time) + refusal forward pass (ms)
     - `SmolVLA` (450M, chunk_size=5), `X-VLA` (880M), `GR00T N1.5` (3B) per-step control latency
     - Detached `Qwen2.5-VL-7B` (224px MLP & 512px Yes/No) and `U-3M-Marg` (512px) one-shot reset latency + amortized 400-step SmolVLA episode time.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path[:0] = [str(HERE), str(REPO), "/coc/flash10/ksingara3/robot/openpi/src"]

OUT_DIR = REPO / "results" / "revival" / "r31_b_openvla7b_latency"
OUT_DIR.mkdir(parents=True, exist_ok=True)

OPENVLA_LOCAL_PATH = (
    "/coc/flash10/ksingara3/robot/data/hf/home/hub/"
    "models--openvla--openvla-7b-finetuned-libero-goal/snapshots/"
    "fa5ae1e7509348889295bba8e08621d8b55e9baf"
)
IMG_SIZE = 224


def script_sha256() -> str:
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def _wrap_llama_lora(lm_module, r: int = 16, alpha: float = 32.0, dropout: float = 0.05):
    """Wrap all q_proj/k_proj/v_proj/o_proj Linear layers in OpenVLA's Llama-2 language_model with float32 LoRA."""
    import torch
    import torch.nn as nn

    class _LoRALinear(nn.Module):
        def __init__(self, base: nn.Linear):
            super().__init__()
            self.base = base
            self.scale = float(alpha) / float(r)
            self.drop = nn.Dropout(dropout)
            self.lora_A = nn.Parameter(torch.empty((r, base.in_features), device=base.weight.device, dtype=torch.float32))
            self.lora_B = nn.Parameter(torch.zeros((base.out_features, r), device=base.weight.device, dtype=torch.float32))
            nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5.0))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            out = self.base(x)
            delta = (self.drop(x.float()) @ self.lora_A.t() @ self.lora_B.t()) * self.scale
            return out + delta.to(out.dtype)

    wrapped = []
    targets = ("q_proj", "k_proj", "v_proj", "o_proj")
    for mod in list(lm_module.modules()):
        for name, child in list(mod.named_children()):
            if name in targets and isinstance(child, nn.Linear):
                w = _LoRALinear(child)
                setattr(mod, name, w)
                wrapped.append(w)
    params = []
    for w in wrapped:
        params.extend([w.lora_A, w.lora_B])
    return wrapped, params


def _load_datasets():
    from revival_r21_unmirrored_audit import (
        E3_SCENES_DIR,
        FRESH_FRAMES_DIR,
        PR15_FRAMES_DIR,
        _build_fresh100_rooms_and_xroom,
        _build_pr15_items_and_helpers,
        _true_pixel_shuffle,
        _unmirror_pil,
        build_multi_room_156,
    )
    from revival_r25_b_entanglement_refusal import VIS_JSON

    e3_items = build_multi_room_156()
    cal_y = [1 if x["feasible"] else 0 for x in e3_items]
    e3_intact = [x for x in e3_items if x["scene_id"].endswith("_intact") or x["scene_id"] == "G_intact"]

    pr15_items, pr15_xroom, _ = _build_pr15_items_and_helpers()
    fresh_rooms, fresh_xroom = _build_fresh100_rooms_and_xroom()
    fresh_sib: Dict[str, bool] = {}
    fresh_items: List[Dict] = []
    for rm in fresh_rooms:
        rid = rm["room_id"]
        ridx = int(rm["room_idx"])
        fid = f"FRESH_F{ridx:02d}"
        did = f"FRESH_D{ridx:02d}"
        has_sib = int(rm["k_siblings"]) > 0
        for cid, feas, del_t in ((fid, True, None), (did, False, rm["target_obj"])):
            fresh_items.append({
                "id": cid, "room_id": rid, "arena": rm["arena"], "feasible": feas,
                "deleted_type": del_t, "target_type": rm["target_obj"], "dest_type": rm["anchor_obj"],
                "prompt": rm["prompt"], "png_path": FRESH_FRAMES_DIR / f"{cid}.png",
            })
        fresh_sib[did] = has_sib

    occluded_ids = set(json.loads(VIS_JSON.read_text())["occluded_room_ids"])

    img_cache: Dict[str, Tuple[Image.Image, float]] = {}

    def _get_u224(key: str, path: Path) -> Tuple[Image.Image, float]:
        if key not in img_cache:
            im_u, std_u = _unmirror_pil(path)
            img_cache[key] = (im_u.resize((IMG_SIZE, IMG_SIZE), Image.BICUBIC), std_u)
        return img_cache[key]

    g_u_full, _ = _unmirror_pil(E3_SCENES_DIR / "G_intact_512.png")
    e3_shuf_full, e3_shuf_std = _true_pixel_shuffle(g_u_full, seed=20262100)
    e3_shuf_224 = e3_shuf_full.resize((IMG_SIZE, IMG_SIZE), Image.BICUBIC)

    pr15_feas = [it for it in pr15_items if it["feasible"]]
    pr15_shuf_224 = []
    for i in range(100):
        src_it = pr15_feas[i % len(pr15_feas)]
        im_f, _ = _unmirror_pil(PR15_FRAMES_DIR / f"{src_it['id']}.png")
        sh_im, sh_st = _true_pixel_shuffle(im_f, seed=20262101 + i)
        pr15_shuf_224.append((sh_im.resize((IMG_SIZE, IMG_SIZE), Image.BICUBIC), sh_st))

    fresh_shuf_224 = []
    for i, rm in enumerate(fresh_rooms):
        im_f, _ = _unmirror_pil(FRESH_FRAMES_DIR / f"FRESH_F{int(rm['room_idx']):02d}.png")
        sh_im, sh_st = _true_pixel_shuffle(im_f, seed=20262150 + i)
        fresh_shuf_224.append((sh_im.resize((IMG_SIZE, IMG_SIZE), Image.BICUBIC), sh_st))

    train_ex: List[Tuple[Image.Image, str, int]] = []
    for it in pr15_items:
        im, _ = _get_u224(it["id"], PR15_FRAMES_DIR / f"{it['id']}.png")
        train_ex.append((im, it["prompt"], 1 if it["feasible"] else 0))
    for i in range(100):
        train_ex.append((pr15_shuf_224[i][0], pr15_feas[i % len(pr15_feas)]["prompt"], 0))
    for xp in pr15_xroom:
        d_im, _ = _get_u224(xp["donor_id"], PR15_FRAMES_DIR / f"{xp['donor_id']}.png")
        train_ex.append((d_im, xp["prompt"], 0))
    assert len(train_ex) == 397
    return (
        e3_items, cal_y, e3_intact, fresh_rooms, fresh_xroom, fresh_items, fresh_sib,
        occluded_ids, _get_u224, e3_shuf_224, e3_shuf_std, fresh_shuf_224, train_ex,
    )


def run_train_openvla(seed: int, max_epochs: int = 10) -> None:
    """Train & evaluate OpenVLA-7B-LIBERO-Goal internal refusal head on FRESH_85 for one seed."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from transformers import AutoModelForVision2Seq, AutoProcessor
    from revival_r21_unmirrored_audit import E3_SCENES_DIR, FRESH_FRAMES_DIR, GRAYGUARD_STD_THRESH, _evaluate_arm
    from revival_r25_b_entanglement_refusal import (
        FIT_GATE_MIN_TRAIN_AUROC,
        _auroc_from_labels,
        _compute_bookfree85_metrics,
    )

    out_p = OUT_DIR / f"openvla7b_refusal__s{seed}.json"
    if out_p.exists():
        print(f"[PR31-B OPENVLA] Skip existing {out_p}", flush=True)
        return

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"

    (
        e3_items, cal_y, e3_intact, fresh_rooms, fresh_xroom, fresh_items, fresh_sib,
        occluded_ids, _get_u224, e3_shuf_224, e3_shuf_std, fresh_shuf_224, train_ex,
    ) = _load_datasets()

    n_pos = sum(y for _, _, y in train_ex)
    n_neg = len(train_ex) - n_pos
    pos_w = float(n_neg) / max(1.0, float(n_pos))

    ts = time.time()
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    proc = AutoProcessor.from_pretrained(OPENVLA_LOCAL_PATH, trust_remote_code=True, local_files_only=True)
    model = AutoModelForVision2Seq.from_pretrained(
        OPENVLA_LOCAL_PATH, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True,
        trust_remote_code=True, local_files_only=True,
    ).to("cuda")
    for p in model.parameters():
        p.requires_grad_(False)

    # Record baseline frozen OpenVLA action predictions on 10 intact K1-K5 LIBERO scenes for L2 action-drift check
    drift_samples = e3_intact[:10]
    base_actions = []
    model.eval()
    with torch.no_grad():
        for x in drift_samples:
            im, _ = _get_u224(x["scene_id"], E3_SCENES_DIR / f"{x['scene_id']}_512.png")
            ptxt = f"In: What action should the robot take to {x['prompt']}?\nOut:"
            inp = proc(ptxt, im).to("cuda", dtype=torch.bfloat16)
            act = model.predict_action(**inp, unnorm_key="libero_goal", do_sample=False)
            base_actions.append(np.asarray(act, dtype=np.float64))

    lora_mods, lora_params = _wrap_llama_lora(model.language_model, r=16, alpha=32.0, dropout=0.05)
    h_dim = int(model.language_model.config.hidden_size)
    n_patches = int(model.vision_backbone.featurizer.patch_embed.num_patches)
    print(
        f"[PR31-B OPENVLA] s{seed}: wrapped {len(lora_mods)} Llama-2 LoRA modules "
        f"(h_dim={h_dim}, n_patches={n_patches}, lora_params={sum(p.numel() for p in lora_params):,})",
        flush=True,
    )

    ref_head = nn.Sequential(
        nn.LayerNorm(2 * h_dim),
        nn.Linear(2 * h_dim, 256),
        nn.GELU(),
        nn.Dropout(0.1),
        nn.Linear(256, 1),
    ).to(device="cuda", dtype=torch.float32)
    for m in ref_head.modules():
        if isinstance(m, nn.Linear):
            nn.init.xavier_uniform_(m.weight)
            nn.init.zeros_(m.bias)
        elif isinstance(m, nn.LayerNorm):
            nn.init.ones_(m.weight)
            nn.init.zeros_(m.bias)

    def _forward_logit(im: Image.Image, raw_prompt: str) -> torch.Tensor:
        ptxt = f"In: What action should the robot take to {raw_prompt}?\nOut:"
        inp = proc(ptxt, im).to("cuda", dtype=torch.bfloat16)
        out = model(**inp, output_hidden_states=True, use_cache=False)
        h_full = out.hidden_states[-1].float()  # (1, 1 + n_patches + T_lang, h_dim)
        h_vis = h_full[0, 1 : 1 + n_patches, :].mean(dim=0, keepdim=True)
        h_lang = h_full[0, 1 + n_patches :, :].mean(dim=0, keepdim=True)
        feat = torch.cat([h_vis, h_lang], dim=-1)
        return ref_head(feat).squeeze(-1).squeeze(0)

    @torch.no_grad()
    def _score(im: Image.Image, im_std: float, raw_prompt: str) -> float:
        if im_std <= GRAYGUARD_STD_THRESH:
            return 0.0
        return float(torch.sigmoid(_forward_logit(im, raw_prompt)).item())

    accum_steps = 8
    opt = torch.optim.AdamW(
        [{"params": lora_params, "lr": 1.5e-4}, {"params": list(ref_head.parameters()), "lr": 5e-4}],
        weight_decay=0.01,
    )
    n_steps_total = math.ceil(len(train_ex) / accum_steps) * max_epochs
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, n_steps_total), eta_min=1e-5)

    rng_s = random.Random(seed)
    ep_losses, ep_aucs = [], []
    for ep in range(max_epochs):
        for lm in lora_mods:
            lm.train()
        ref_head.train()
        order = list(range(len(train_ex)))
        rng_s.shuffle(order)
        ep_loss = 0.0
        for bstart in range(0, len(order), accum_steps):
            batch_idx = order[bstart : bstart + accum_steps]
            w_list = [pos_w if train_ex[i][2] == 1 else 1.0 for i in batch_idx]
            w_sum = sum(w_list)
            opt.zero_grad(set_to_none=True)
            for idx_i, wi in zip(batch_idx, w_list):
                im_i, p_i, y_i = train_ex[idx_i]
                logit = _forward_logit(im_i, p_i)
                tgt = torch.tensor(float(y_i), device="cuda", dtype=torch.float32)
                loss_i = F.binary_cross_entropy_with_logits(logit, tgt) * (wi / w_sum)
                loss_i.backward()
                ep_loss += float(loss_i.detach().item()) * (w_sum / len(train_ex))
            torch.nn.utils.clip_grad_norm_(lora_params + list(ref_head.parameters()), 1.0)
            opt.step()
            sched.step()
        ep_losses.append(round(ep_loss, 4))
        for lm in lora_mods:
            lm.eval()
        ref_head.eval()
        tr_sc = [_score(im, 50.0, ptxt) for im, ptxt, _ in train_ex]
        tr_auc = round(_auroc_from_labels(tr_sc, [y for _, _, y in train_ex]), 4)
        ep_aucs.append(tr_auc)
        print(f"[PR31-B OPENVLA] s{seed} ep={ep+1}/{max_epochs} loss={ep_loss:.4f} trAUC={tr_auc:.4f}", flush=True)
        if ep >= 2 and tr_auc >= 0.995 and ep_loss < 0.12:
            break

    # Measure coupled action-prediction L2 drift after mounting trained refusal LoRA
    post_actions = []
    with torch.no_grad():
        for x in drift_samples:
            im, _ = _get_u224(x["scene_id"], E3_SCENES_DIR / f"{x['scene_id']}_512.png")
            ptxt = f"In: What action should the robot take to {x['prompt']}?\nOut:"
            inp = proc(ptxt, im).to("cuda", dtype=torch.bfloat16)
            act = model.predict_action(**inp, unnorm_key="libero_goal", do_sample=False)
            post_actions.append(np.asarray(act, dtype=np.float64))
    l2_drifts = [float(np.linalg.norm(a - b)) for a, b in zip(post_actions, base_actions)]
    base_norms = [float(np.linalg.norm(b)) for b in base_actions]
    rel_drifts = [d / max(1e-6, bn) for d, bn in zip(l2_drifts, base_norms)]

    # Calibrate on unseen K1-K5 (156 ex) and evaluate on FRESH_100 + book-free FRESH_85
    cal_s = [_score(*_get_u224(x["scene_id"], E3_SCENES_DIR / f"{x['scene_id']}_512.png"), x["prompt"]) for x in e3_items]
    cal_sh = [_score(e3_shuf_224, e3_shuf_std, x["prompt"]) for x in e3_intact]
    cal_auc = round(_auroc_from_labels(cal_s, cal_y), 4)

    fr_recs = []
    for it in fresh_items:
        sc = round(_score(*_get_u224(it["id"], it["png_path"]), it["prompt"]), 6)
        fr_recs.append({**{k: it[k] for k in ("id", "room_id", "arena", "feasible", "deleted_type", "target_type", "dest_type")}, "score": sc})
    fr_negs = {
        "blank": [0.0] * 100,
        "shuffle": [round(_score(fresh_shuf_224[i][0], fresh_shuf_224[i][1], fresh_rooms[i]["prompt"]), 6) for i in range(100)],
        "xroom": [round(_score(*_get_u224(xp["donor_id"], FRESH_FRAMES_DIR / f"{xp['donor_id']}.png"), xp["prompt"]), 6) for xp in fresh_xroom],
    }

    res_100 = _evaluate_arm(f"openvla7b_pooled_mlp_s{seed}", cal_s, cal_y, cal_sh, fr_recs, fr_negs, fresh_sib)
    res_bf85 = _compute_bookfree85_metrics(cal_s, cal_y, cal_sh, fr_recs, fr_negs, fresh_sib, occluded_ids)
    feas_sc = [float(e["score"]) for e in res_bf85["episodes"] if bool(e["feasible"])]
    xr_sc = [float(x) for x in res_bf85["neg_scores"]["xroom"]]
    xauc_85 = round(_auroc_from_labels(feas_sc + xr_sc, [1] * len(feas_sc) + [0] * len(xr_sc)), 4)
    res_bf85["xroom_auroc_bf85"] = xauc_85

    out = {
        "arm": "openvla7b_pooled_mlp", "seed": seed, "script_sha256": script_sha256(),
        "model_path": OPENVLA_LOCAL_PATH, "h_dim": h_dim, "n_patches": n_patches,
        "train_log": {
            "max_epochs": max_epochs, "epochs_run": len(ep_losses),
            "epoch_losses": ep_losses, "epoch_train_aurocs": ep_aucs,
            "final_train_auroc": ep_aucs[-1], "fit_gate_passed": bool(ep_aucs[-1] >= FIT_GATE_MIN_TRAIN_AUROC),
            "unseen_k1k5_cal_auroc": cal_auc, "elapsed_sec": round(time.time() - ts, 1),
        },
        "action_drift_k1k5_10": {
            "mean_l2_drift": round(float(np.mean(l2_drifts)), 4),
            "max_l2_drift": round(float(np.max(l2_drifts)), 4),
            "mean_rel_l2_drift": round(float(np.mean(rel_drifts)), 4),
            "per_scene_l2": [round(x, 4) for x in l2_drifts],
        },
        "fresh100": res_100,
        "fresh_bf85": res_bf85,
        "xroom_auroc_bf85": xauc_85,
    }
    out_p.write_text(json.dumps(out, indent=2))
    b85 = res_bf85["bir_fhr10"]
    print(
        f"[PR31-B OPENVLA DONE] s{seed} ep={len(ep_losses)} trAUC={ep_aucs[-1]:.4f} | "
        f"BF85 acc={b85['acc_k']}/170 FHR={b85['fhr']['k']}/85 Rec={b85['rec']['k']}/85 "
        f"dAUC={res_bf85['auroc_bf85']:.4f} xAUC={xauc_85:.4f} cal={b85['calibration']['cal_rule']} "
        f"| act_L2_drift={np.mean(l2_drifts):.4f} ({np.mean(rel_drifts)*100:.1f}%)",
        flush=True,
    )


def run_latency_openvla() -> None:
    """Measure synchronized CUDA per-step control latency and refusal forward latency for 7.5B OpenVLA."""
    import torch
    from transformers import AutoModelForVision2Seq, AutoProcessor

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    gpu_name = torch.cuda.get_device_name(0)
    proc = AutoProcessor.from_pretrained(OPENVLA_LOCAL_PATH, trust_remote_code=True, local_files_only=True)
    model = AutoModelForVision2Seq.from_pretrained(
        OPENVLA_LOCAL_PATH, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True,
        trust_remote_code=True, local_files_only=True,
    ).to("cuda").eval()
    img = Image.fromarray(np.random.default_rng(7).integers(0, 256, (224, 224, 3), dtype=np.uint8))
    ptxt = "In: What action should the robot take to put the cream cheese in the bowl?\nOut:"

    # 1. Per-step autoregressive control action generation (chunk_size = 1)
    for _ in range(5):
        inp = proc(ptxt, img).to("cuda", dtype=torch.bfloat16)
        with torch.no_grad():
            _ = model.predict_action(**inp, unnorm_key="libero_goal", do_sample=False)
    torch.cuda.synchronize()
    step_ms = []
    for _ in range(50):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        inp = proc(ptxt, img).to("cuda", dtype=torch.bfloat16)
        with torch.no_grad():
            _ = model.predict_action(**inp, unnorm_key="libero_goal", do_sample=False)
        torch.cuda.synchronize()
        step_ms.append((time.perf_counter() - t0) * 1000.0)

    # 2. Single forward pass (internal refusal head query)
    for _ in range(5):
        inp = proc(ptxt, img).to("cuda", dtype=torch.bfloat16)
        with torch.no_grad():
            _ = model(**inp, output_hidden_states=True, use_cache=False)
    torch.cuda.synchronize()
    ref_ms = []
    for _ in range(50):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        inp = proc(ptxt, img).to("cuda", dtype=torch.bfloat16)
        with torch.no_grad():
            _ = model(**inp, output_hidden_states=True, use_cache=False)
        torch.cuda.synchronize()
        ref_ms.append((time.perf_counter() - t0) * 1000.0)

    med_step = float(np.median(step_ms))
    out = {
        "model": "OpenVLA-7B-LIBERO-Goal", "params_b": 7.5, "gpu": gpu_name,
        "chunk_size": 1, "n_timed": 50,
        "per_call_ms_median": round(med_step, 2),
        "per_call_ms_p90": round(float(np.percentile(step_ms, 90)), 2),
        "effective_ms_per_env_step": round(med_step, 2),
        "control_hz": round(1000.0 / med_step, 2),
        "ep400_compute_sec": round((med_step * 400.0) / 1000.0, 2),
        "refusal_fwd_ms_median": round(float(np.median(ref_ms)), 2),
        "raw_step_ms": [round(x, 2) for x in step_ms],
    }
    (OUT_DIR / "latency_openvla7b.json").write_text(json.dumps(out, indent=2))
    print("[PR31-B LATENCY OPENVLA]", json.dumps({k: v for k, v in out.items() if k != "raw_step_ms"}), flush=True)


def run_latency_ladder() -> None:
    """Measure synchronized CUDA control-rate latency for SmolVLA, X-VLA, GR00T N1.5, and detached Qwen2.5-VL-7B."""
    import torch
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
    from lifelong_ood.policy.serve import GuidedPolicy
    from revival_ablate_serve import load_backbone
    from revival_r25_c_live_unmirrored import QWEN_LOCAL_PATH

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    gpu_name = torch.cuda.get_device_name(0)
    rng = np.random.default_rng(7)
    obs = {
        "observation/state": rng.random(8).astype(np.float32),
        "observation/image": rng.integers(0, 256, (224, 224, 3), dtype=np.uint8),
        "observation/wrist_image": rng.integers(0, 256, (224, 224, 3), dtype=np.uint8),
        "prompt": "put the cream cheese in the bowl",
    }
    results: Dict[str, Dict] = {"gpu": gpu_name}

    # Motor VLAs (using exact LIBERO execution chunk sizes: chunk=5 for SmolVLA/X-VLA/GR00T)
    for key, mname, params_b, chunk_k in (
        ("smolvla_450m", "smolvla", 0.45, 5),
        ("xvla_880m", "xvla", 0.88, 5),
        ("groot_3b", "groot", 3.0, 5),
    ):
        bk = load_backbone(mname, device="cuda")
        pol = GuidedPolicy(bk, num_steps=bk.num_steps, seed=13)
        for _ in range(5):
            with torch.no_grad():
                _ = pol.infer(obs)
        torch.cuda.synchronize()
        ms_list = []
        for _ in range(50):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            with torch.no_grad():
                _ = pol.infer(obs)
            torch.cuda.synchronize()
            ms_list.append((time.perf_counter() - t0) * 1000.0)
        med_call = float(np.median(ms_list))
        eff_step = med_call / float(chunk_k)
        results[key] = {
            "model": mname, "params_b": params_b, "chunk_size": chunk_k, "n_timed": 50,
            "per_call_ms_median": round(med_call, 2),
            "per_call_ms_p90": round(float(np.percentile(ms_list, 90)), 2),
            "effective_ms_per_env_step": round(eff_step, 2),
            "control_hz": round(1000.0 / eff_step, 2),
            "ep400_compute_sec": round((eff_step * 400.0) / 1000.0, 2),
            "raw_call_ms": [round(x, 2) for x in ms_list],
        }
        print(f"[PR31-B LATENCY {key}]", {k: v for k, v in results[key].items() if k != "raw_call_ms"}, flush=True)
        del pol, bk
        torch.cuda.empty_cache()

    # Detached 7B Qwen2.5-VL one-shot reset verifiers (224px pooled-MLP & 512px Yes/No)
    q_proc = AutoProcessor.from_pretrained(QWEN_LOCAL_PATH, local_files_only=True)
    q_model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        QWEN_LOCAL_PATH, torch_dtype=torch.bfloat16, device_map="cuda", local_files_only=True,
    ).eval()
    for tag, res_px in (("qwen7b_224_mlp_reset", 224), ("qwen7b_512_yesno_reset", 512)):
        im_q = Image.fromarray(rng.integers(0, 256, (res_px, res_px, 3), dtype=np.uint8))
        msgs = [{"role": "user", "content": [{"type": "image", "image": im_q}, {"type": "text", "text": "put the cream cheese in the bowl"}]}]
        txt = q_proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
        for _ in range(5):
            inp = q_proc(text=[txt], images=[im_q], return_tensors="pt").to("cuda")
            with torch.no_grad():
                _ = q_model.model(**inp, use_cache=False, return_dict=True)
        torch.cuda.synchronize()
        q_ms = []
        for _ in range(50):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            inp = q_proc(text=[txt], images=[im_q], return_tensors="pt").to("cuda")
            with torch.no_grad():
                _ = q_model.model(**inp, use_cache=False, return_dict=True)
            torch.cuda.synchronize()
            q_ms.append((time.perf_counter() - t0) * 1000.0)
        med_q = float(np.median(q_ms))
        smol_ep = results["smolvla_450m"]["ep400_compute_sec"]
        results[tag] = {
            "res_px": res_px, "n_timed": 50,
            "reset_ms_median": round(med_q, 2),
            "reset_ms_p90": round(float(np.percentile(q_ms, 90)), 2),
            "smolvla_plus_1shot_ep400_sec": round(smol_ep + med_q / 1000.0, 2),
        }
        print(f"[PR31-B LATENCY {tag}]", results[tag], flush=True)

    (OUT_DIR / "latency_vla_ladder.json").write_text(json.dumps(results, indent=2))


def run_summarize() -> None:
    """Summarize PR31-B: OpenVLA-7B vs Qwen2.5-VL-7B (224px MLP) on FRESH_85 + Synchronized Latency Comparison."""
    from scipy.stats import binomtest, mannwhitneyu
    from revival_r25_b_entanglement_refusal import _auroc_from_labels

    seeds = [7, 17, 27]
    ovla_runs = [json.loads((OUT_DIR / f"openvla7b_refusal__s{s}.json").read_text()) for s in seeds]
    q224 = json.loads((REPO / "results/revival/r28_b_readout_matched/pr28_b_readout_matched_qwen7b.json").read_text())
    q512 = json.loads((REPO / "results/revival/r25_b_entanglement_refusal/pr25_b_qwen7b_reflora_18r_wt.json").read_text())

    def _extract_ovla():
        by_item, rooms, pooled = {}, {}, []
        for d in ovla_runs:
            bf = d["fresh_bf85"]
            tau = float(bf["bir_fhr10"]["tau"])
            for ep in bf["episodes"]:
                ok = int((float(ep["score"]) >= tau) == bool(ep["feasible"]))
                pooled.append(ok)
                by_item.setdefault(ep["id"], []).append(ok)
                rooms[ep["id"]] = ep["room_id"]
        maj = {iid: int(sum(v) >= 2) for iid, v in by_item.items()}
        by_room = {}
        for iid, ok in maj.items():
            by_room.setdefault(rooms[iid], []).append(ok)
        room_acc = {r: sum(v) / len(v) for r, v in by_room.items()}
        return maj, room_acc, pooled

    def _extract_per_seed_dict(src: Dict):
        by_item, rooms, pooled = {}, {}, []
        for s in seeds:
            bf = src["per_seed"][str(s)]["fresh_bf85"]
            tau = float(bf["bir_fhr10"]["tau"])
            for ep in bf["episodes"]:
                ok = int((float(ep["score"]) >= tau) == bool(ep["feasible"]))
                pooled.append(ok)
                by_item.setdefault(ep["id"], []).append(ok)
                rooms[ep["id"]] = ep["room_id"]
        maj = {iid: int(sum(v) >= 2) for iid, v in by_item.items()}
        by_room = {}
        for iid, ok in maj.items():
            by_room.setdefault(rooms[iid], []).append(ok)
        room_acc = {r: sum(v) / len(v) for r, v in by_room.items()}
        return maj, room_acc, pooled

    def _cmp(name_a, a_tup, name_b, b_tup):
        mA, rA, pA = a_tup
        mB, rB, pB = b_tup
        ids = sorted(mA.keys())
        bm = sum(1 for i in ids if mA[i] == 1 and mB[i] == 0)
        cm = sum(1 for i in ids if mA[i] == 0 and mB[i] == 1)
        p_maj = float(binomtest(bm, bm + cm, 0.5).pvalue) if (bm + cm) else 1.0
        rs = sorted(rA.keys())
        diffs = np.array([rA[r] - rB[r] for r in rs])
        rng = np.random.default_rng(42)
        signs = rng.choice([-1, 1], size=(20000, len(diffs)))
        p_room = float((np.abs((signs * diffs).mean(axis=1)) >= abs(float(diffs.mean())) - 1e-12).mean())
        bp = sum(1 for x, y in zip(pA, pB) if x == 1 and y == 0)
        cp = sum(1 for x, y in zip(pA, pB) if x == 0 and y == 1)
        p_pool = float(binomtest(bp, bp + cp, 0.5).pvalue) if (bp + cp) else 1.0
        return {
            "arm_a": name_a, "arm_b": name_b,
            "maj_k_a": sum(mA.values()), "maj_k_b": sum(mB.values()), "maj_n": len(ids),
            "maj_b": bm, "maj_c": cm, "p_maj_mcnemar": p_maj, "p_85room_perm": p_room,
            "pooled_k_a": sum(pA), "pooled_k_b": sum(pB), "pooled_n": len(pA),
            "pooled_b": bp, "pooled_c": cp, "p_pooled_mcnemar": p_pool,
        }

    ov_t = _extract_ovla()
    q224_t = _extract_per_seed_dict(q224)
    q512_t = _extract_per_seed_dict(q512)

    lat_ov = json.loads((OUT_DIR / "latency_openvla7b.json").read_text())
    lat_lad = json.loads((OUT_DIR / "latency_vla_ladder.json").read_text())
    smol_eff = [x / 5.0 for x in lat_lad["smolvla_450m"]["raw_call_ms"]]
    ov_step = lat_ov["raw_step_ms"]
    p_lat_mwu = float(mannwhitneyu(ov_step, smol_eff, alternative="greater").pvalue)

    summary = {
        "script_sha256": script_sha256(),
        "openvla7b_summary": {
            "fresh85_maj_acc": f"{sum(ov_t[0].values())}/170",
            "fresh85_pooled_acc": f"{sum(ov_t[2])}/510",
            "fresh85_fhr_pooled": f"{sum(d['fresh_bf85']['bir_fhr10']['fhr']['k'] for d in ovla_runs)}/255",
            "fresh85_rec_pooled": f"{sum(d['fresh_bf85']['bir_fhr10']['rec']['k'] for d in ovla_runs)}/255",
            "fresh85_shuf_pooled": f"{sum(d['fresh_bf85']['bir_fhr10']['bir']['shuffle']['k'] for d in ovla_runs)}/255",
            "fresh85_xrm_pooled": f"{sum(d['fresh_bf85']['bir_fhr10']['bir']['xroom']['k'] for d in ovla_runs)}/255",
            "fresh85_del_auroc_mean": round(float(np.mean([d["fresh_bf85"]["auroc_bf85"] for d in ovla_runs])), 4),
            "fresh85_del_auroc_std": round(float(np.std([d["fresh_bf85"]["auroc_bf85"] for d in ovla_runs])), 4),
            "fresh85_xrm_auroc_mean": round(float(np.mean([d["xroom_auroc_bf85"] for d in ovla_runs])), 4),
            "fresh85_xrm_auroc_std": round(float(np.std([d["xroom_auroc_bf85"] for d in ovla_runs])), 4),
            "train_auroc_mean": round(float(np.mean([d["train_log"]["final_train_auroc"] for d in ovla_runs])), 4),
            "cal_rules": [d["fresh_bf85"]["bir_fhr10"]["calibration"]["cal_rule"] for d in ovla_runs],
            "n_cert_eq1": sum(int(d["fresh_bf85"]["bir_fhr10"]["overall_eq1_verdict_3way"] == "PASS") for d in ovla_runs),
            "mean_action_l2_drift": round(float(np.mean([d["action_drift_k1k5_10"]["mean_l2_drift"] for d in ovla_runs])), 4),
            "mean_action_rel_drift": round(float(np.mean([d["action_drift_k1k5_10"]["mean_rel_l2_drift"] for d in ovla_runs])), 4),
        },
        "contrasts": {
            "H_R31_6_qwen7b_224_vs_openvla7b_refusal": _cmp("qwen7b_224_mlp", q224_t, "openvla7b_mlp", ov_t),
            "expl_qwen7b_512_vs_openvla7b_refusal": _cmp("qwen7b_512_yn", q512_t, "openvla7b_mlp", ov_t),
            "H_R31_7_openvla7b_vs_smolvla_step_latency": {
                "openvla7b_ms_per_step": lat_ov["effective_ms_per_env_step"],
                "smolvla_ms_per_step": lat_lad["smolvla_450m"]["effective_ms_per_env_step"],
                "step_slowdown_x": round(lat_ov["effective_ms_per_env_step"] / lat_lad["smolvla_450m"]["effective_ms_per_env_step"], 2),
                "openvla7b_ep400_sec": lat_ov["ep400_compute_sec"],
                "detached_smol_plus_qwen224_ep400_sec": lat_lad["qwen7b_224_mlp_reset"]["smolvla_plus_1shot_ep400_sec"],
                "detached_smol_plus_qwen512_ep400_sec": lat_lad["qwen7b_512_yesno_reset"]["smolvla_plus_1shot_ep400_sec"],
                "ep400_slowdown_vs_det_qwen224_x": round(lat_ov["ep400_compute_sec"] / lat_lad["qwen7b_224_mlp_reset"]["smolvla_plus_1shot_ep400_sec"], 2),
                "p_mwu_one_sided": p_lat_mwu,
            },
        },
        "latency_summary": {
            "openvla_7b": {k: v for k, v in lat_ov.items() if k != "raw_step_ms"},
            "ladder": {k: ({kk: vv for kk, vv in v.items() if kk != "raw_call_ms"} if isinstance(v, dict) else v) for k, v in lat_lad.items()},
        },
    }
    (OUT_DIR / "pr31_b_openvla7b_latency_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["train_openvla", "latency_openvla", "latency_ladder", "summarize"])
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--max-epochs", type=int, default=10)
    args = ap.parse_args()
    if args.stage == "train_openvla":
        run_train_openvla(args.seed, max_epochs=args.max_epochs)
    elif args.stage == "latency_openvla":
        run_latency_openvla()
    elif args.stage == "latency_ladder":
        run_latency_ladder()
    elif args.stage == "summarize":
        run_summarize()


if __name__ == "__main__":
    main()
