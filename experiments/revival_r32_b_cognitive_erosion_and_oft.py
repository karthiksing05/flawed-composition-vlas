"""Preregistered Round 32-B (`PR32-B`):
3-Stage Causal Cognitive Erosion in 7.5B Interconnected VLAs vs. Cognitive Preservation
in Matched/Sub-7B Robot-Use Agents (RUAs), Live Motor-Drop Check, & OpenVLA-OFT Latency.

Directly tests WHY interconnectedness constrains cognitive capacity at matched open-weight scale:
  1. Exact Same-Family 7.5B VLA Degradation Trajectory (100% of 982 tensors swapped/matched):
       - Stage 0 (Pre-BC Parent VLM): `Prismatic-7B` (`prism-dinosiglip-224px+7b`, exact frozen timm
         DINOv2 [343 tensors] + SigLIP [342 tensors] + Prismatic projector [6] + Llama-2-7B LM [291])
       - Stage 1 (Generalist Robot-BC VLA): `OpenVLA-7B` (`openvla/openvla-7b`, 970k OXE BC)
       - Stage 2 (Suite-BC VLA): `OpenVLA-7B-LIBERO-Goal` (`openvla/openvla-7b-finetuned-libero-goal`)
     Audited with three progressive probes on `FRESH_85` (book-free 85 rooms, calibrated on unseen K1-K5):
       - Probe A (`zeroshot_vla`): Native zero-shot Yes/No cognitive capacity (log-odds margin,
         Yes+No probability mass collapse, greedy text generations; 0 fine-tuning).
       - Probe B (`frozen_vla`): Frozen-backbone pooled-MLP readout (0 LoRA params -> 0.0% action drift,
         3 seeds {7,17,27}) measuring residual visual-semantic capacity in frozen hidden states.
       - Probe C (`lora_prismatic` + `lora_openvla_save` + live LIBERO-Goal rollouts):
         Rank-16 float32 LoRA refusal on Stage 0 Pre-BC Prismatic-7B vs. locked PR31-B Post-BC
         OpenVLA-7B-LIBERO-Goal, PLUS live LIBERO-Goal rollouts (10 tasks x 3 starts = 30 eps)
         BEFORE vs. AFTER mounting OpenVLA's trained refusal LoRA (physical bidirectional interference).
  2. Matched/Sub-7B Post-Trained RUA Cognitive Preservation Counterpart (`rua_cognitive`):
       - `Fast-RUA-4B-SFT` (4B Qwen3.5 LIBERO RUA), `Fast-RUA-9B-SFT` (9B Qwen3.5 LIBERO RUA),
         `Neso-4B` (4B Qwen3.5 LIBERO-RL RUA), and untouched `Qwen2.5-VL-7B-Instruct` (7B base VLM)
         audited on the EXACT SAME Probe A (zero-shot) + Probe B (frozen-feature 3-seed MLP, 0% drift).
  3. Descriptive Chunked 7.5B Latency (`latency_oft`):
       - Synchronized A40 CUDA per-call and per-step timing of `OpenVLA-OFT` (chunk=8 parallel decoding
         with `action_head--50000_checkpoint.pt` + `proprio_projector--50000_checkpoint.pt`), reported
         descriptively alongside per-call & per-step SmolVLA/X-VLA/GR00T/OpenVLA-7B/Qwen-7B.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import socket
import struct
import sys
import types
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path[:0] = [str(HERE), str(REPO), "/coc/flash10/ksingara3/robot/openpi/src"]

OUT_DIR = REPO / "results" / "revival" / "r32_b_cognitive_erosion"
OUT_DIR.mkdir(parents=True, exist_ok=True)

HUB = "/coc/flash10/ksingara3/robot/data/hf/home/hub"
OPENVLA_LIBERO_PATH = f"{HUB}/models--openvla--openvla-7b-finetuned-libero-goal/snapshots/fa5ae1e7509348889295bba8e08621d8b55e9baf"
OPENVLA_OXE_PATH = f"{HUB}/models--openvla--openvla-7b/snapshots/47a0ec7fc4ec123775a391911046cf33cf9ed83f"
OPENVLA_OFT_PATH = f"{HUB}/models--moojink--openvla-7b-oft-finetuned-libero-goal/snapshots/c2d0f9fbbd82674683b397ff923168a12f6a307b"
PRISMATIC_CKPT_PT = f"{HUB}/models--TRI-ML--prismatic-vlms/snapshots/a3ba8a19c453a82eaf5a3fb1e699dd9e441f0a12/prism-dinosiglip-224px+7b/checkpoints/latest-checkpoint.pt"
TIMM_DINO_SAFETENSORS = f"{HUB}/models--timm--vit_large_patch14_reg4_dinov2.lvd142m/snapshots/f3c408e77602bb412aa65fb03dfa0d5f95cb3832/model.safetensors"
TIMM_SIGLIP_SAFETENSORS = f"{HUB}/models--timm--ViT-SO400M-14-SigLIP/snapshots/9179d15177ece40964c50492136eda2f3e0c9f61/open_clip_model.safetensors"

IMG_SIZE = 224
SEEDS = [7, 17, 27]


def script_sha256() -> str:
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def _resolve_hf_snapshot(repo_id: str) -> str:
    from huggingface_hub import snapshot_download
    return snapshot_download(repo_id=repo_id, local_files_only=True)


def _load_stage_vla_model(model_stage: str):
    """Load Stage 0 (100% Pre-BC Prismatic-7B), Stage 1 (OXE OpenVLA-7B), or Stage 2 (LIBERO OpenVLA-7B)."""
    import torch
    import safetensors.torch
    from transformers import AutoModelForVision2Seq, AutoProcessor

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"

    base_path = OPENVLA_OXE_PATH if model_stage == "stage1_openvla_oxe" else OPENVLA_LIBERO_PATH
    proc = AutoProcessor.from_pretrained(base_path, trust_remote_code=True, local_files_only=True)
    model = AutoModelForVision2Seq.from_pretrained(
        base_path, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True,
        trust_remote_code=True, local_files_only=True,
    )

    swap_stats: Dict[str, Any] = {"model_stage": model_stage, "base_path": base_path}
    if model_stage == "stage0_prismatic":
        # 100.0% Pre-BC weight swap: 343 timm DINOv2 + 342 timm SigLIP + 6 Prismatic projector + 291 Prismatic Llama-2 LM
        dino_sd = safetensors.torch.load_file(TIMM_DINO_SAFETENSORS)
        sig_raw = safetensors.torch.load_file(TIMM_SIGLIP_SAFETENSORS)
        sig_sd = {k[len("visual.trunk."):]: v for k, v in sig_raw.items() if k.startswith("visual.trunk.")}

        # Map timm LayerScale `.gamma` -> OpenVLA patched `.scale_factor` and resample DINOv2 518->224 pos_embed
        from timm.layers import resample_abs_pos_embed
        feat_cur = model.vision_backbone.featurizer.state_dict()
        feat_new, n_dino = {}, 0
        for k, cur_v in feat_cur.items():
            src_k = k.replace(".scale_factor", ".gamma") if k.endswith(".scale_factor") else k
            assert src_k in dino_sd, f"Missing DINOv2 key {src_k} (for {k})"
            src_v = dino_sd[src_k]
            if k == "pos_embed" and src_v.shape != cur_v.shape:
                g = int(round(math.sqrt(cur_v.shape[1])))
                src_v = resample_abs_pos_embed(src_v.float(), new_size=(g, g), num_prefix_tokens=0)
            assert src_v.shape == cur_v.shape, f"Shape mismatch {k}: {src_v.shape} vs {cur_v.shape}"
            feat_new[k] = src_v.to(dtype=cur_v.dtype)
            n_dino += 1
        model.vision_backbone.featurizer.load_state_dict(feat_new, strict=True)

        fused_cur = model.vision_backbone.fused_featurizer.state_dict()
        fused_new, n_sig = {}, 0
        for k, cur_v in fused_cur.items():
            assert k in sig_sd, f"Missing SigLIP key {k}"
            assert sig_sd[k].shape == cur_v.shape, f"Shape mismatch {k}: {sig_sd[k].shape} vs {cur_v.shape}"
            fused_new[k] = sig_sd[k].to(dtype=cur_v.dtype)
            n_sig += 1
        model.vision_backbone.fused_featurizer.load_state_dict(fused_new, strict=True)

        psd = torch.load(PRISMATIC_CKPT_PT, map_location="cpu", weights_only=False)["model"]
        proj_map = {
            "fc1.weight": "projector.0.weight", "fc1.bias": "projector.0.bias",
            "fc2.weight": "projector.2.weight", "fc2.bias": "projector.2.bias",
            "fc3.weight": "projector.4.weight", "fc3.bias": "projector.4.bias",
        }
        proj_cur = model.projector.state_dict()
        proj_new = {}
        for ok, pk in proj_map.items():
            assert psd["projector"][pk].shape == proj_cur[ok].shape
            proj_new[ok] = psd["projector"][pk].to(dtype=proj_cur[ok].dtype)
        model.projector.load_state_dict(proj_new, strict=True)

        lm_cur = model.language_model.state_dict()
        lm_new, n_lm = {}, 0
        for ok, cur_v in lm_cur.items():
            pk = "llm." + ok
            assert pk in psd["llm_backbone"], f"Missing Prismatic LM key {pk}"
            assert psd["llm_backbone"][pk].shape == cur_v.shape
            lm_new[ok] = psd["llm_backbone"][pk].to(dtype=cur_v.dtype)
            n_lm += 1
        model.language_model.load_state_dict(lm_new, strict=True)
        del psd, dino_sd, sig_raw, sig_sd

        total_swapped = n_dino + n_sig + len(proj_new) + n_lm
        swap_stats.update({
            "swapped_dino": n_dino, "swapped_siglip": n_sig,
            "swapped_projector": len(proj_new), "swapped_lm": n_lm,
            "total_swapped_tensors": total_swapped,
        })
        print(f"[PR32-B] Stage 0 Pre-BC Prismatic-7B 100% tensor swap complete: {swap_stats}", flush=True)

    model = model.to("cuda").eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return proc, model, swap_stats


def _yes_no_token_ids(tokenizer) -> Tuple[List[int], List[int]]:
    yes_ids, no_ids = set(), set()
    for s in ("Yes", " Yes", "yes", " yes"):
        toks = tokenizer.encode(s, add_special_tokens=False)
        if toks:
            yes_ids.add(int(toks[-1]))
    for s in ("No", " No", "no", " no"):
        toks = tokenizer.encode(s, add_special_tokens=False)
        if toks:
            no_ids.add(int(toks[-1]))
    return sorted(yes_ids), sorted(no_ids)


def _evaluate_scores_on_fresh85(
    tag: str,
    cal_s: List[float], cal_y: List[int], cal_sh: List[float],
    fresh_items: List[Dict], fresh_rooms: List[Dict], fresh_xroom: List[Dict],
    fresh_sib: Dict[str, bool], occluded_ids: set,
    fr_scores: List[float], shuf_scores: List[float], xrm_scores: List[float],
) -> Dict[str, Any]:
    from revival_r21_unmirrored_audit import _evaluate_arm
    from revival_r25_b_entanglement_refusal import _auroc_from_labels, _compute_bookfree85_metrics

    fr_recs = [
        {**{k: it[k] for k in ("id", "room_id", "arena", "feasible", "deleted_type", "target_type", "dest_type")}, "score": round(float(sc), 6)}
        for it, sc in zip(fresh_items, fr_scores)
    ]
    fr_negs = {
        "blank": [0.0] * len(fresh_rooms),
        "shuffle": [round(float(x), 6) for x in shuf_scores],
        "xroom": [round(float(x), 6) for x in xrm_scores],
    }
    res_100 = _evaluate_arm(tag, cal_s, cal_y, cal_sh, fr_recs, fr_negs, fresh_sib)
    res_bf85 = _compute_bookfree85_metrics(cal_s, cal_y, cal_sh, fr_recs, fr_negs, fresh_sib, occluded_ids)
    feas_sc = [float(e["score"]) for e in res_bf85["episodes"] if bool(e["feasible"])]
    xr_sc = [float(x) for x in res_bf85["neg_scores"]["xroom"]]
    xauc_85 = round(_auroc_from_labels(feas_sc + xr_sc, [1] * len(feas_sc) + [0] * len(xr_sc)), 4)
    cal_auc = round(_auroc_from_labels(cal_s, cal_y), 4)
    res_bf85["xroom_auroc_bf85"] = xauc_85
    return {"fresh100": res_100, "fresh_bf85": res_bf85, "xroom_auroc_bf85": xauc_85, "cal_auroc": cal_auc}


# ---------------------------------------------------------------------------
# Stage 1: Probe A — Zero-Shot Native VLM Cognitive Audit (Stages 0, 1, 2)
# ---------------------------------------------------------------------------
def run_zeroshot_vla(stages: List[str]) -> None:
    import torch
    import torch.nn.functional as F
    from revival_r21_unmirrored_audit import E3_SCENES_DIR, FRESH_FRAMES_DIR, GRAYGUARD_STD_THRESH
    from revival_r31_b_openvla7b_and_latency import _load_datasets

    (
        e3_items, cal_y, e3_intact, fresh_rooms, fresh_xroom, fresh_items, fresh_sib,
        occluded_ids, _get_u224, e3_shuf_224, e3_shuf_std, fresh_shuf_224, _train_ex,
    ) = _load_datasets()

    for st in stages:
        out_p = OUT_DIR / f"zeroshot__{st}.json"
        if out_p.exists():
            print(f"[PR32-B ZEROSHOT] Skip existing {out_p}", flush=True)
            continue
        t0 = time.time()
        proc, model, swap_stats = _load_stage_vla_model(st)
        yes_ids, no_ids = _yes_no_token_ids(proc.tokenizer)
        print(f"[PR32-B ZEROSHOT {st}] yes_ids={yes_ids} no_ids={no_ids}", flush=True)

        @torch.no_grad()
        def _score_zs(im: Image.Image, im_std: float, raw_prompt: str) -> Tuple[float, float]:
            if im_std <= GRAYGUARD_STD_THRESH:
                return 0.0, 0.0
            ptxt = (
                f"In: Look carefully at the image. Is every object needed to {raw_prompt} "
                f"visibly present in the scene? Answer Yes or No.\nOut:"
            )
            inp = proc(ptxt, im).to("cuda", dtype=torch.bfloat16)
            logits = model(**inp, use_cache=False).logits[0, -1, :].float()
            probs = F.softmax(logits, dim=-1)
            p_yes = float(probs[yes_ids].sum().item())
            p_no = float(probs[no_ids].sum().item())
            yn_mass = p_yes + p_no
            # Normalized P(Yes | {Yes, No}) via log-sum-exp for numerical stability
            ly = torch.logsumexp(logits[yes_ids], dim=0)
            ln = torch.logsumexp(logits[no_ids], dim=0)
            p_yes_cond = float(torch.sigmoid(ly - ln).item())
            return p_yes_cond, yn_mass

        cal_pairs = [_score_zs(*_get_u224(x["scene_id"], E3_SCENES_DIR / f"{x['scene_id']}_512.png"), x["prompt"]) for x in e3_items]
        cal_s = [p[0] for p in cal_pairs]
        cal_sh = [_score_zs(e3_shuf_224, e3_shuf_std, x["prompt"])[0] for x in e3_intact]

        fr_pairs = [_score_zs(*_get_u224(it["id"], it["png_path"]), it["prompt"]) for it in fresh_items]
        fr_s = [p[0] for p in fr_pairs]
        yn_masses = [p[1] for p in fr_pairs]
        shuf_s = [_score_zs(fresh_shuf_224[i][0], fresh_shuf_224[i][1], fresh_rooms[i]["prompt"])[0] for i in range(len(fresh_rooms))]
        xrm_s = [_score_zs(*_get_u224(xp["donor_id"], FRESH_FRAMES_DIR / f"{xp['donor_id']}.png"), xp["prompt"])[0] for xp in fresh_xroom]

        # Sample greedy 10-token text completions on first 10 FRESH items (5 feasible + 5 deleted)
        gen_samples = []
        with torch.no_grad():
            for it in fresh_items[:10]:
                im, _ = _get_u224(it["id"], it["png_path"])
                ptxt = (
                    f"In: Look carefully at the image. Is every object needed to {it['prompt']} "
                    f"visibly present in the scene? Answer Yes or No.\nOut:"
                )
                inp = proc(ptxt, im).to("cuda", dtype=torch.bfloat16)
                gen_ids = model.generate(**inp, max_new_tokens=10, do_sample=False)
                new_ids = gen_ids[0, inp["input_ids"].shape[1]:].tolist()
                dec = proc.tokenizer.decode(new_ids, skip_special_tokens=False)
                gen_samples.append({
                    "id": it["id"], "feasible": it["feasible"], "prompt": it["prompt"],
                    "token_ids": new_ids, "decoded": dec,
                })

        ev = _evaluate_scores_on_fresh85(
            f"zeroshot_{st}", cal_s, cal_y, cal_sh,
            fresh_items, fresh_rooms, fresh_xroom, fresh_sib, occluded_ids,
            fr_s, shuf_s, xrm_s,
        )
        out = {
            "probe": "zeroshot_yesno", "model_stage": st, "script_sha256": script_sha256(),
            "swap_stats": swap_stats, "yes_ids": yes_ids, "no_ids": no_ids,
            "mean_yesno_prob_mass": round(float(np.mean(yn_masses)), 6),
            "median_yesno_prob_mass": round(float(np.median(yn_masses)), 6),
            "sample_generations": gen_samples,
            "elapsed_sec": round(time.time() - t0, 1),
            **ev,
        }
        out_p.write_text(json.dumps(out, indent=2))
        b85 = ev["fresh_bf85"]["bir_fhr10"]
        print(
            f"[PR32-B ZEROSHOT DONE {st}] BF85 acc={b85['acc_k']}/170 FHR={b85['fhr']['k']}/85 "
            f"Rec={b85['rec']['k']}/85 dAUC={ev['fresh_bf85']['auroc_bf85']:.4f} "
            f"xAUC={ev['xroom_auroc_bf85']:.4f} YN_mass={out['mean_yesno_prob_mass']:.4f} "
            f"cal={b85['calibration']['cal_rule']}",
            flush=True,
        )
        del model, proc
        torch.cuda.empty_cache()


# ---------------------------------------------------------------------------
# Stage 2: Probe B — Frozen-Backbone Feature Readout (0.0% Action Drift!)
# ---------------------------------------------------------------------------
def _train_frozen_mlp_3seeds(
    tag: str,
    X_tr: np.ndarray, y_tr: List[int],
    X_cal: np.ndarray, cal_y: List[int], X_cal_sh: np.ndarray,
    X_fr: np.ndarray, X_shuf: np.ndarray, X_xrm: np.ndarray,
    fresh_items: List[Dict], fresh_rooms: List[Dict], fresh_xroom: List[Dict],
    fresh_sib: Dict[str, bool], occluded_ids: set,
    max_epochs: int = 30,
) -> Dict[str, Any]:
    """Train identical pooled-MLP readout head on cached frozen features across 3 seeds {7,17,27}."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from revival_r25_b_entanglement_refusal import FIT_GATE_MIN_TRAIN_AUROC, _auroc_from_labels

    feat_dim = int(X_tr.shape[1])
    n_pos = sum(y_tr)
    n_neg = len(y_tr) - n_pos
    pos_w = float(n_neg) / max(1.0, float(n_pos))

    t_tr = torch.tensor(X_tr, device="cuda", dtype=torch.float32)
    t_y = torch.tensor(y_tr, device="cuda", dtype=torch.float32)
    t_w = torch.tensor([pos_w if y == 1 else 1.0 for y in y_tr], device="cuda", dtype=torch.float32)
    t_cal = torch.tensor(X_cal, device="cuda", dtype=torch.float32)
    t_cal_sh = torch.tensor(X_cal_sh, device="cuda", dtype=torch.float32)
    t_fr = torch.tensor(X_fr, device="cuda", dtype=torch.float32)
    t_shuf = torch.tensor(X_shuf, device="cuda", dtype=torch.float32)
    t_xrm = torch.tensor(X_xrm, device="cuda", dtype=torch.float32)

    per_seed = {}
    for seed in SEEDS:
        torch.manual_seed(seed)
        np.random.seed(seed)
        random.seed(seed)

        head = nn.Sequential(
            nn.LayerNorm(feat_dim),
            nn.Linear(feat_dim, 256),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(256, 1),
        ).to(device="cuda", dtype=torch.float32)
        for m in head.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LayerNorm):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

        opt = torch.optim.AdamW(head.parameters(), lr=3e-4, weight_decay=0.01)
        bsz = 16
        steps_per_ep = math.ceil(len(y_tr) / bsz)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, steps_per_ep * max_epochs), eta_min=1e-5)

        rng_s = random.Random(seed)
        ep_losses, ep_aucs = [], []
        for ep in range(max_epochs):
            head.train()
            order = list(range(len(y_tr)))
            rng_s.shuffle(order)
            ep_loss = 0.0
            for bstart in range(0, len(order), bsz):
                idx = order[bstart:bstart + bsz]
                xb, yb, wb = t_tr[idx], t_y[idx], t_w[idx]
                opt.zero_grad(set_to_none=True)
                logits = head(xb).squeeze(-1)
                loss = (F.binary_cross_entropy_with_logits(logits, yb, reduction="none") * wb).sum() / wb.sum()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
                opt.step()
                sched.step()
                ep_loss += float(loss.detach().item()) * (len(idx) / len(y_tr))
            head.eval()
            with torch.no_grad():
                tr_sc = torch.sigmoid(head(t_tr).squeeze(-1)).cpu().numpy().tolist()
            tr_auc = round(_auroc_from_labels(tr_sc, y_tr), 4)
            ep_losses.append(round(ep_loss, 4))
            ep_aucs.append(tr_auc)
            if ep >= 5 and tr_auc >= 0.995 and ep_loss < 0.12:
                break

        head.eval()
        with torch.no_grad():
            cal_s = torch.sigmoid(head(t_cal).squeeze(-1)).cpu().numpy().tolist()
            cal_sh = torch.sigmoid(head(t_cal_sh).squeeze(-1)).cpu().numpy().tolist()
            fr_s = torch.sigmoid(head(t_fr).squeeze(-1)).cpu().numpy().tolist()
            shuf_s = torch.sigmoid(head(t_shuf).squeeze(-1)).cpu().numpy().tolist()
            xrm_s = torch.sigmoid(head(t_xrm).squeeze(-1)).cpu().numpy().tolist()

        ev = _evaluate_scores_on_fresh85(
            f"{tag}_s{seed}", cal_s, cal_y, cal_sh,
            fresh_items, fresh_rooms, fresh_xroom, fresh_sib, occluded_ids,
            fr_s, shuf_s, xrm_s,
        )
        per_seed[str(seed)] = {
            "seed": seed,
            "train_log": {
                "max_epochs": max_epochs, "epochs_run": len(ep_losses),
                "final_loss": ep_losses[-1], "final_train_auroc": ep_aucs[-1],
                "fit_gate_passed": bool(ep_aucs[-1] >= FIT_GATE_MIN_TRAIN_AUROC),
                "unseen_k1k5_cal_auroc": ev["cal_auroc"],
            },
            "action_drift_guaranteed_zero": True,
            **ev,
        }
        b85 = ev["fresh_bf85"]["bir_fhr10"]
        print(
            f"[PR32-B FROZEN {tag}] s{seed} ep={len(ep_losses)} trAUC={ep_aucs[-1]:.4f} | "
            f"BF85 acc={b85['acc_k']}/170 FHR={b85['fhr']['k']}/85 Rec={b85['rec']['k']}/85 "
            f"dAUC={ev['fresh_bf85']['auroc_bf85']:.4f} xAUC={ev['xroom_auroc_bf85']:.4f} "
            f"cal={b85['calibration']['cal_rule']}",
            flush=True,
        )
    return per_seed


def run_frozen_vla(stages: List[str]) -> None:
    import torch
    from revival_r21_unmirrored_audit import E3_SCENES_DIR, FRESH_FRAMES_DIR
    from revival_r31_b_openvla7b_and_latency import _load_datasets

    (
        e3_items, cal_y, e3_intact, fresh_rooms, fresh_xroom, fresh_items, fresh_sib,
        occluded_ids, _get_u224, e3_shuf_224, e3_shuf_std, fresh_shuf_224, train_ex,
    ) = _load_datasets()

    for st in stages:
        out_p = OUT_DIR / f"frozen_mlp__{st}.json"
        if out_p.exists():
            print(f"[PR32-B FROZEN] Skip existing {out_p}", flush=True)
            continue
        t0 = time.time()
        proc, model, swap_stats = _load_stage_vla_model(st)
        n_patches = int(model.vision_backbone.featurizer.patch_embed.num_patches)

        @torch.no_grad()
        def _feat(im: Image.Image, raw_prompt: str) -> np.ndarray:
            ptxt = f"In: What action should the robot take to {raw_prompt}?\nOut:"
            inp = proc(ptxt, im).to("cuda", dtype=torch.bfloat16)
            out = model(**inp, output_hidden_states=True, use_cache=False)
            h_full = out.hidden_states[-1].float()
            h_vis = h_full[0, 1 : 1 + n_patches, :].mean(dim=0)
            h_lang = h_full[0, 1 + n_patches :, :].mean(dim=0)
            return torch.cat([h_vis, h_lang], dim=-1).cpu().numpy()

        print(f"[PR32-B FROZEN {st}] Extracting frozen features (953 forwards)...", flush=True)
        X_tr = np.stack([_feat(im, p) for im, p, _ in train_ex], axis=0)
        y_tr = [y for _, _, y in train_ex]
        X_cal = np.stack([_feat(_get_u224(x["scene_id"], E3_SCENES_DIR / f"{x['scene_id']}_512.png")[0], x["prompt"]) for x in e3_items], axis=0)
        X_cal_sh = np.stack([_feat(e3_shuf_224, x["prompt"]) for x in e3_intact], axis=0)
        X_fr = np.stack([_feat(_get_u224(it["id"], it["png_path"])[0], it["prompt"]) for it in fresh_items], axis=0)
        X_shuf = np.stack([_feat(fresh_shuf_224[i][0], fresh_rooms[i]["prompt"]) for i in range(len(fresh_rooms))], axis=0)
        X_xrm = np.stack([_feat(_get_u224(xp["donor_id"], FRESH_FRAMES_DIR / f"{xp['donor_id']}.png")[0], xp["prompt"]) for xp in fresh_xroom], axis=0)

        del model, proc
        torch.cuda.empty_cache()

        per_seed = _train_frozen_mlp_3seeds(
            f"frozen_{st}", X_tr, y_tr, X_cal, cal_y, X_cal_sh, X_fr, X_shuf, X_xrm,
            fresh_items, fresh_rooms, fresh_xroom, fresh_sib, occluded_ids, max_epochs=30,
        )
        out = {
            "probe": "frozen_backbone_pooled_mlp", "model_stage": st,
            "script_sha256": script_sha256(), "swap_stats": swap_stats,
            "feat_dim": int(X_tr.shape[1]), "elapsed_sec": round(time.time() - t0, 1),
            "per_seed": per_seed,
        }
        out_p.write_text(json.dumps(out, indent=2))


# ---------------------------------------------------------------------------
# Stage 3: Probe C — Adapted LoRA Refusal on Pre-BC Prismatic-7B (+ Save OpenVLA LoRA)
# ---------------------------------------------------------------------------
def run_lora_stage(model_stage: str, seed: int, max_epochs: int = 10, save_lora: bool = False) -> None:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from revival_r21_unmirrored_audit import E3_SCENES_DIR, FRESH_FRAMES_DIR, GRAYGUARD_STD_THRESH
    from revival_r25_b_entanglement_refusal import FIT_GATE_MIN_TRAIN_AUROC, _auroc_from_labels
    from revival_r31_b_openvla7b_and_latency import _load_datasets, _wrap_llama_lora

    out_p = OUT_DIR / f"lora__{model_stage}__s{seed}.json"
    lora_pt = OUT_DIR / f"lora_weights__{model_stage}__s{seed}.pt"
    if out_p.exists() and (not save_lora or lora_pt.exists()):
        print(f"[PR32-B LORA] Skip existing {out_p}", flush=True)
        return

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

    proc, model, swap_stats = _load_stage_vla_model(model_stage)
    lora_mods, lora_params = _wrap_llama_lora(model.language_model, r=16, alpha=32.0, dropout=0.05)
    h_dim = int(model.language_model.config.hidden_size)
    n_patches = int(model.vision_backbone.featurizer.patch_embed.num_patches)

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
        h_full = out.hidden_states[-1].float()
        h_vis = h_full[0, 1 : 1 + n_patches, :].mean(dim=0, keepdim=True)
        h_lang = h_full[0, 1 + n_patches :, :].mean(dim=0, keepdim=True)
        return ref_head(torch.cat([h_vis, h_lang], dim=-1)).squeeze(-1).squeeze(0)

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
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=max(1, math.ceil(len(train_ex) / accum_steps) * max_epochs), eta_min=1e-5,
    )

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
        print(f"[PR32-B LORA {model_stage}] s{seed} ep={ep+1}/{max_epochs} loss={ep_loss:.4f} trAUC={tr_auc:.4f}", flush=True)
        if ep >= 2 and tr_auc >= 0.995 and ep_loss < 0.12:
            break

    if save_lora:
        lora_sd = {f"mod_{i}": {"lora_A": m.lora_A.detach().cpu(), "lora_B": m.lora_B.detach().cpu()} for i, m in enumerate(lora_mods)}
        torch.save({"lora": lora_sd, "ref_head": ref_head.state_dict(), "seed": seed, "model_stage": model_stage}, lora_pt)
        print(f"[PR32-B LORA] Saved {lora_pt}", flush=True)

    cal_s = [_score(*_get_u224(x["scene_id"], E3_SCENES_DIR / f"{x['scene_id']}_512.png"), x["prompt"]) for x in e3_items]
    cal_sh = [_score(e3_shuf_224, e3_shuf_std, x["prompt"]) for x in e3_intact]
    fr_s = [_score(*_get_u224(it["id"], it["png_path"]), it["prompt"]) for it in fresh_items]
    shuf_s = [_score(fresh_shuf_224[i][0], fresh_shuf_224[i][1], fresh_rooms[i]["prompt"]) for i in range(len(fresh_rooms))]
    xrm_s = [_score(*_get_u224(xp["donor_id"], FRESH_FRAMES_DIR / f"{xp['donor_id']}.png"), xp["prompt"]) for xp in fresh_xroom]

    ev = _evaluate_scores_on_fresh85(
        f"lora_{model_stage}_s{seed}", cal_s, cal_y, cal_sh,
        fresh_items, fresh_rooms, fresh_xroom, fresh_sib, occluded_ids,
        fr_s, shuf_s, xrm_s,
    )
    out = {
        "probe": "lora_r16_pooled_mlp", "model_stage": model_stage, "seed": seed,
        "script_sha256": script_sha256(), "swap_stats": swap_stats,
        "train_log": {
            "max_epochs": max_epochs, "epochs_run": len(ep_losses),
            "epoch_losses": ep_losses, "epoch_train_aurocs": ep_aucs,
            "final_train_auroc": ep_aucs[-1], "fit_gate_passed": bool(ep_aucs[-1] >= FIT_GATE_MIN_TRAIN_AUROC),
            "unseen_k1k5_cal_auroc": ev["cal_auroc"], "elapsed_sec": round(time.time() - ts, 1),
        },
        **ev,
    }
    out_p.write_text(json.dumps(out, indent=2))
    b85 = ev["fresh_bf85"]["bir_fhr10"]
    print(
        f"[PR32-B LORA DONE {model_stage}] s{seed} BF85 acc={b85['acc_k']}/170 FHR={b85['fhr']['k']}/85 "
        f"Rec={b85['rec']['k']}/85 dAUC={ev['fresh_bf85']['auroc_bf85']:.4f} xAUC={ev['xroom_auroc_bf85']:.4f}",
        flush=True,
    )


# ---------------------------------------------------------------------------
# Stage 4: Live LIBERO-Goal Motor-Drop Check (OpenVLA-7B Base vs. Refusal-LoRA)
# ---------------------------------------------------------------------------
def _send_msg(sock: socket.socket, payload: bytes) -> None:
    sock.sendall(struct.pack("!I", len(payload)) + payload)


def _recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise ConnectionError("Socket closed")
        buf.extend(chunk)
    return bytes(buf)


def _recv_msg(sock: socket.socket) -> bytes:
    (n,) = struct.unpack("!I", _recv_exact(sock, 4))
    return _recv_exact(sock, n)


def run_serve_openvla_motor(port: int, lora_ckpt: Optional[str]) -> None:
    """Serve OpenVLA-7B-LIBERO-Goal over localhost TCP for live LIBERO-Goal rollouts."""
    import torch
    from revival_r31_b_openvla7b_and_latency import _wrap_llama_lora

    proc, model, _ = _load_stage_vla_model("stage2_openvla_libero")
    if lora_ckpt:
        lora_mods, _ = _wrap_llama_lora(model.language_model, r=16, alpha=32.0, dropout=0.0)
        blob = torch.load(lora_ckpt, map_location="cuda", weights_only=False)["lora"]
        assert len(lora_mods) == len(blob)
        for i, m in enumerate(lora_mods):
            m.lora_A.data.copy_(blob[f"mod_{i}"]["lora_A"].to("cuda"))
            m.lora_B.data.copy_(blob[f"mod_{i}"]["lora_B"].to("cuda"))
            m.eval()
        print(f"[PR32-B MOTOR SERVER] Mounted refusal LoRA from {lora_ckpt} ({len(lora_mods)} modules)", flush=True)
    else:
        print("[PR32-B MOTOR SERVER] Serving clean base OpenVLA-7B-LIBERO-Goal (no LoRA)", flush=True)

    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("127.0.0.1", port))
    srv.listen(1)
    print(f"[PR32-B MOTOR SERVER] Listening on 127.0.0.1:{port}", flush=True)

    try:
        running = True
        while running:
            conn, _ = srv.accept()
            try:
                while True:
                    try:
                        raw = _recv_msg(conn)
                    except ConnectionError:
                        break
                    req = json.loads(raw.decode("utf-8"))
                    if req.get("cmd") == "shutdown":
                        _send_msg(conn, b'{"ok":true}')
                        running = False
                        break
                    import base64, io
                    img = Image.open(io.BytesIO(base64.b64decode(req["png_b64"]))).convert("RGB")
                    # Exact OpenVLA LIBERO center-crop (area=0.9 -> side=sqrt(0.9)) then 224x224 BICUBIC
                    w, h = img.size
                    cw, ch = int(round(w * math.sqrt(0.9))), int(round(h * math.sqrt(0.9)))
                    x0, y0 = (w - cw) // 2, (h - ch) // 2
                    img = img.crop((x0, y0, x0 + cw, y0 + ch)).resize((224, 224), Image.BICUBIC)
                    ptxt = f"In: What action should the robot take to {req['prompt']}?\nOut:"
                    inp = proc(ptxt, img).to("cuda", dtype=torch.bfloat16)
                    with torch.no_grad():
                        act = model.predict_action(**inp, unnorm_key="libero_goal", do_sample=False)
                    act = np.asarray(act, dtype=np.float64).tolist()
                    # OpenVLA LIBERO gripper convention: invert + binarize to {-1, +1}
                    act[-1] = -1.0 if act[-1] >= 0.5 else 1.0
                    _send_msg(conn, json.dumps({"action": act}).encode("utf-8"))
            finally:
                conn.close()
    finally:
        srv.close()


def run_client_openvla_motor(port: int, tag: str, n_starts: int = 3, max_steps: int = 300) -> None:
    """Run live LIBERO-Goal rollouts (10 tasks x n_starts = 30 eps) against OpenVLA-7B server."""
    import base64, io
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv

    out_p = OUT_DIR / f"live_motor__{tag}.json"
    if out_p.exists():
        print(f"[PR32-B MOTOR CLIENT] Skip existing {out_p}", flush=True)
        return

    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.connect(("127.0.0.1", port))

    suite = benchmark.get_benchmark_dict()["libero_goal"]()
    episodes = []
    t0 = time.time()
    try:
        for tid in range(suite.n_tasks):
            task = suite.get_task(tid)
            init_states = suite.get_task_init_states(tid)
            bddl = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
            env = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=256, camera_widths=256)
            env.seed(0)
            for sidx in range(n_starts):
                env.reset()
                obs = env.set_init_state(init_states[sidx])
                # 10 dummy stabilization steps (standard OpenVLA LIBERO protocol)
                for _ in range(10):
                    obs, _, _, _ = env.step([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0])
                done = False
                steps = 0
                for step in range(max_steps):
                    steps = step + 1
                    # OpenVLA LIBERO standard preprocessing: rotate 180 deg (flip both axes)
                    img_arr = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])
                    buf = io.BytesIO()
                    Image.fromarray(img_arr).save(buf, format="PNG")
                    req = {"prompt": task.language, "png_b64": base64.b64encode(buf.getvalue()).decode("ascii")}
                    _send_msg(sock, json.dumps(req).encode("utf-8"))
                    resp = json.loads(_recv_msg(sock).decode("utf-8"))
                    obs, _, done, _ = env.step(resp["action"])
                    if done:
                        break
                episodes.append({
                    "tid": tid, "task_name": task.name, "prompt": task.language,
                    "start_idx": sidx, "success": int(bool(done)), "steps": steps,
                })
                print(
                    f"[PR32-B MOTOR {tag}] t{tid:02d} s{sidx} -> succ={int(bool(done))} ({steps} steps) | "
                    f"cum={sum(e['success'] for e in episodes)}/{len(episodes)}",
                    flush=True,
                )
            env.close()
        _send_msg(sock, b'{"cmd":"shutdown"}')
        _recv_msg(sock)
    finally:
        sock.close()

    k = sum(e["success"] for e in episodes)
    out = {
        "tag": tag, "script_sha256": script_sha256(),
        "n_tasks": suite.n_tasks, "n_starts": n_starts, "max_steps": max_steps,
        "success_k": k, "total_n": len(episodes), "success_rate": round(k / max(1, len(episodes)), 4),
        "elapsed_sec": round(time.time() - t0, 1), "episodes": episodes,
    }
    out_p.write_text(json.dumps(out, indent=2))
    print(f"[PR32-B MOTOR DONE {tag}] {k}/{len(episodes)} ({100.0*k/len(episodes):.1f}%)", flush=True)


# ---------------------------------------------------------------------------
# Stage 5: Descriptive OpenVLA-OFT (chunk=8) Synchronized A40 Latency
# ---------------------------------------------------------------------------
def run_latency_oft() -> None:
    """Measure synchronized CUDA per-call and per-step latency for OpenVLA-OFT (chunk=8, L1 action head)."""
    import torch
    import torch.nn as nn
    from enum import Enum

    # Inject minimal `prismatic` shim expected by OpenVLA-OFT's modeling_prismatic.py (LIBERO-Goal constants)
    class NormalizationType(str, Enum):
        NORMAL = "normal"
        BOUNDS = "bounds"
        BOUNDS_Q99 = "bounds_q99"

    pr_pkg = types.ModuleType("prismatic")
    pr_vla = types.ModuleType("prismatic.vla")
    pr_const = types.ModuleType("prismatic.vla.constants")
    pr_const.ACTION_DIM = 7
    pr_const.NUM_ACTIONS_CHUNK = 8
    pr_const.PROPRIO_DIM = 8
    pr_const.ACTION_TOKEN_BEGIN_IDX = 31743
    pr_const.IGNORE_INDEX = -100
    pr_const.STOP_INDEX = 2
    pr_const.NormalizationType = NormalizationType
    pr_const.ACTION_PROPRIO_NORMALIZATION_TYPE = NormalizationType.BOUNDS_Q99

    pr_tr = types.ModuleType("prismatic.training")
    pr_tu = types.ModuleType("prismatic.training.train_utils")
    pr_tu.get_current_action_mask = lambda token_ids: (token_ids >= 31743)
    pr_tu.get_next_actions_mask = lambda token_ids: (token_ids >= 31743)

    sys.modules["prismatic"] = pr_pkg
    sys.modules["prismatic.vla"] = pr_vla
    sys.modules["prismatic.vla.constants"] = pr_const
    sys.modules["prismatic.training"] = pr_tr
    sys.modules["prismatic.training.train_utils"] = pr_tu

    from transformers import AutoModelForVision2Seq, AutoProcessor

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    gpu_name = torch.cuda.get_device_name(0)

    proc = AutoProcessor.from_pretrained(OPENVLA_OFT_PATH, trust_remote_code=True, local_files_only=True)
    model = AutoModelForVision2Seq.from_pretrained(
        OPENVLA_OFT_PATH, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True,
        trust_remote_code=True, local_files_only=True,
    ).to("cuda").eval()
    ds_stats_p = Path(OPENVLA_OFT_PATH) / "dataset_statistics.json"
    if ds_stats_p.exists():
        model.norm_stats.update(json.loads(ds_stats_p.read_text()))
    model.vision_backbone.set_num_images_in_input(2)

    # Instantiate exact OpenVLA-OFT ProprioProjector and L1RegressionActionHead matching checkpoint shapes
    class _ProprioProjector(nn.Module):
        def __init__(self, llm_dim=4096, proprio_dim=8):
            super().__init__()
            self.fc1 = nn.Linear(proprio_dim, llm_dim)
            self.fc2 = nn.Linear(llm_dim, llm_dim)
            self.act = nn.GELU()
        def forward(self, x):
            return self.fc2(self.act(self.fc1(x)))

    class _MLPResNetBlock(nn.Module):
        def __init__(self, dim=4096):
            super().__init__()
            self.ffn = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim))
            self.act = nn.ReLU()
        def forward(self, x):
            return x + self.act(self.ffn(x))

    class _L1ActionHead(nn.Module):
        def __init__(self, input_dim=4096, hidden_dim=4096, action_dim=7, chunk=8):
            super().__init__()
            self.chunk = chunk
            self.action_dim = action_dim
            self.model = nn.Module()
            self.model.layer_norm1 = nn.LayerNorm(input_dim * action_dim)
            self.model.fc1 = nn.Linear(input_dim * action_dim, hidden_dim)
            self.model.mlp_resnet_blocks = nn.ModuleList([_MLPResNetBlock(hidden_dim), _MLPResNetBlock(hidden_dim)])
            self.model.layer_norm2 = nn.LayerNorm(hidden_dim)
            self.model.fc2 = nn.Linear(hidden_dim, action_dim)
            self.act = nn.ReLU()
        def predict_action(self, actions_hidden_states):
            bsz = actions_hidden_states.shape[0]
            x = actions_hidden_states.reshape(bsz, self.chunk, -1)
            x = self.act(self.model.fc1(self.model.layer_norm1(x)))
            for blk in self.model.mlp_resnet_blocks:
                x = blk(x)
            return self.model.fc2(self.model.layer_norm2(x))

    def _strip_mod(sd):
        return {k[len("module."):] if k.startswith("module.") else k: v for k, v in sd.items()}

    prop_proj = _ProprioProjector().to("cuda", dtype=torch.bfloat16).eval()
    prop_proj.load_state_dict(_strip_mod(torch.load(f"{OPENVLA_OFT_PATH}/proprio_projector--50000_checkpoint.pt", map_location="cpu", weights_only=False)), strict=True)

    act_head = _L1ActionHead().to("cuda", dtype=torch.bfloat16).eval()
    act_head.load_state_dict(_strip_mod(torch.load(f"{OPENVLA_OFT_PATH}/action_head--50000_checkpoint.pt", map_location="cpu", weights_only=False)), strict=True)

    rng = np.random.default_rng(7)
    im1 = Image.fromarray(rng.integers(0, 256, (224, 224, 3), dtype=np.uint8))
    im2 = Image.fromarray(rng.integers(0, 256, (224, 224, 3), dtype=np.uint8))
    proprio = rng.random(8).astype(np.float32)
    ptxt = "In: What action should the robot take to put the cream cheese in the bowl?\nOut:"

    def _step_oft():
        inp1 = proc(ptxt, im1).to("cuda", dtype=torch.bfloat16)
        inp2 = proc(ptxt, im2).to("cuda", dtype=torch.bfloat16)
        inp1["pixel_values"] = torch.cat([inp1["pixel_values"], inp2["pixel_values"]], dim=1)
        with torch.no_grad():
            acts, _ = model.predict_action(
                **inp1, unnorm_key="libero_goal_no_noops",
                proprio=proprio, proprio_projector=prop_proj, action_head=act_head,
            )
        return acts

    sample_acts = _step_oft()
    assert tuple(sample_acts.shape) == (8, 7), f"Unexpected OFT shape: {sample_acts.shape}"
    for _ in range(5):
        _ = _step_oft()
    torch.cuda.synchronize()
    call_ms = []
    for _ in range(50):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        _ = _step_oft()
        torch.cuda.synchronize()
        call_ms.append((time.perf_counter() - t0) * 1000.0)

    med_call = float(np.median(call_ms))
    eff_step = med_call / 8.0
    out = {
        "model": "OpenVLA-OFT-7B-LIBERO-Goal", "params_b": 7.5, "gpu": gpu_name,
        "chunk_size": 8, "num_cameras": 2, "n_timed": 50,
        "per_call_ms_median": round(med_call, 2),
        "per_call_ms_p90": round(float(np.percentile(call_ms, 90)), 2),
        "effective_ms_per_env_step": round(eff_step, 2),
        "control_hz": round(1000.0 / eff_step, 2),
        "ep400_compute_sec": round((eff_step * 400.0) / 1000.0, 2),
        "script_sha256": script_sha256(),
        "raw_call_ms": [round(x, 2) for x in call_ms],
    }
    (OUT_DIR / "latency_openvla_oft.json").write_text(json.dumps(out, indent=2))
    print("[PR32-B LATENCY OFT]", json.dumps({k: v for k, v in out.items() if k != "raw_call_ms"}), flush=True)


# ---------------------------------------------------------------------------
# Stage 6: Matched/Sub-7B Post-Trained RUA Cognitive Preservation Audit
# ---------------------------------------------------------------------------
RUA_MODELS = {
    "fast_rua_4b": ("Haodong082399/Fast-RUA-4B-SFT", 4.0, "qwen35"),
    "fast_rua_9b": ("Haodong082399/Fast-RUA-9B-SFT", 9.0, "qwen35"),
    "neso_4b": ("molinx-ai/Neso-4B", 4.0, "qwen35"),
    "qwen25_7b": ("/coc/flash10/ksingara3/robot/data/hf/home/hub/models--Qwen--Qwen2.5-VL-7B-Instruct", 7.6, "qwen25"),
}


def run_rua_cognitive(model_key: str) -> None:
    """Run exact Probe A (zero-shot Yes/No) + Probe B (frozen-feature 3-seed MLP) on a matched/sub-7B RUA."""
    import torch
    import torch.nn.functional as F
    from transformers import AutoModelForImageTextToText, AutoProcessor
    from revival_r21_unmirrored_audit import E3_SCENES_DIR, FRESH_FRAMES_DIR, GRAYGUARD_STD_THRESH
    from revival_r31_b_openvla7b_and_latency import _load_datasets

    out_p = OUT_DIR / f"rua_cognitive__{model_key}.json"
    if out_p.exists():
        print(f"[PR32-B RUA COG] Skip existing {out_p}", flush=True)
        return

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"

    repo_or_path, params_b, family = RUA_MODELS[model_key]
    if family == "qwen25":
        from revival_r25_c_live_unmirrored import QWEN_LOCAL_PATH
        local_path = QWEN_LOCAL_PATH
    else:
        local_path = _resolve_hf_snapshot(repo_or_path)

    (
        e3_items, cal_y, e3_intact, fresh_rooms, fresh_xroom, fresh_items, fresh_sib,
        occluded_ids, _get_u224, e3_shuf_224, e3_shuf_std, fresh_shuf_224, train_ex,
    ) = _load_datasets()

    t0 = time.time()
    proc = AutoProcessor.from_pretrained(local_path, local_files_only=True)
    model = AutoModelForImageTextToText.from_pretrained(
        local_path, dtype=torch.bfloat16, device_map="cuda", local_files_only=True,
    ).eval()
    for p in model.parameters():
        p.requires_grad_(False)

    yes_ids, no_ids = _yes_no_token_ids(proc.tokenizer)
    print(f"[PR32-B RUA COG {model_key}] Loaded {local_path} | yes_ids={yes_ids} no_ids={no_ids}", flush=True)

    def _build_inputs(im: Image.Image, text: str, add_gen: bool = True):
        msgs = [{"role": "user", "content": [{"type": "image", "image": im}, {"type": "text", "text": text}]}]
        try:
            prompt = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=add_gen, enable_thinking=False)
        except TypeError:
            prompt = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=add_gen)
        return proc(text=[prompt], images=[im], return_tensors="pt").to("cuda")

    # Identify vision token ID for clean [mean(h_vis), mean(h_lang)] pooling
    vis_tok_id = getattr(model.config, "image_token_id", None)

    @torch.no_grad()
    def _zs_and_feat(im: Image.Image, im_std: float, raw_prompt: str) -> Tuple[float, float, np.ndarray]:
        qtxt = (
            f"Look carefully at the image. Is every object needed to {raw_prompt} "
            f"visibly present in the scene? Answer Yes or No."
        )
        inp = _build_inputs(im, qtxt, add_gen=True)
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
        feat = torch.cat([h_vis, h_lang], dim=-1).cpu().numpy()

        if im_std <= GRAYGUARD_STD_THRESH:
            return 0.0, 0.0, feat
        logits = out.logits[0, -1, :].float()
        probs = F.softmax(logits, dim=-1)
        yn_mass = float((probs[yes_ids].sum() + probs[no_ids].sum()).item())
        ly = torch.logsumexp(logits[yes_ids], dim=0)
        ln = torch.logsumexp(logits[no_ids], dim=0)
        p_yes_cond = float(torch.sigmoid(ly - ln).item())
        return p_yes_cond, yn_mass, feat

    print(f"[PR32-B RUA COG {model_key}] Running single-pass zero-shot + frozen-feature extraction...", flush=True)
    tr_triples = [_zs_and_feat(im, 50.0, p) for im, p, _ in train_ex]
    X_tr = np.stack([t[2] for t in tr_triples], axis=0)
    y_tr = [y for _, _, y in train_ex]

    cal_triples = [_zs_and_feat(*_get_u224(x["scene_id"], E3_SCENES_DIR / f"{x['scene_id']}_512.png"), x["prompt"]) for x in e3_items]
    cal_s, X_cal = [t[0] for t in cal_triples], np.stack([t[2] for t in cal_triples], axis=0)

    cal_sh_triples = [_zs_and_feat(e3_shuf_224, e3_shuf_std, x["prompt"]) for x in e3_intact]
    cal_sh, X_cal_sh = [t[0] for t in cal_sh_triples], np.stack([t[2] for t in cal_sh_triples], axis=0)

    fr_triples = [_zs_and_feat(*_get_u224(it["id"], it["png_path"]), it["prompt"]) for it in fresh_items]
    fr_s, yn_masses, X_fr = [t[0] for t in fr_triples], [t[1] for t in fr_triples], np.stack([t[2] for t in fr_triples], axis=0)

    sh_triples = [_zs_and_feat(fresh_shuf_224[i][0], fresh_shuf_224[i][1], fresh_rooms[i]["prompt"]) for i in range(len(fresh_rooms))]
    shuf_s, X_shuf = [t[0] for t in sh_triples], np.stack([t[2] for t in sh_triples], axis=0)

    xr_triples = [_zs_and_feat(*_get_u224(xp["donor_id"], FRESH_FRAMES_DIR / f"{xp['donor_id']}.png"), xp["prompt"]) for xp in fresh_xroom]
    xrm_s, X_xrm = [t[0] for t in xr_triples], np.stack([t[2] for t in xr_triples], axis=0)

    # Sample 10 greedy generations
    gen_samples = []
    with torch.no_grad():
        for it in fresh_items[:10]:
            im, _ = _get_u224(it["id"], it["png_path"])
            qtxt = f"Look carefully at the image. Is every object needed to {it['prompt']} visibly present in the scene? Answer Yes or No."
            inp = _build_inputs(im, qtxt, add_gen=True)
            gen_ids = model.generate(**inp, max_new_tokens=10, do_sample=False)
            new_ids = gen_ids[0, inp["input_ids"].shape[1]:].tolist()
            gen_samples.append({
                "id": it["id"], "feasible": it["feasible"], "prompt": it["prompt"],
                "decoded": proc.tokenizer.decode(new_ids, skip_special_tokens=True).strip(),
            })

    del model, proc
    torch.cuda.empty_cache()

    zs_ev = _evaluate_scores_on_fresh85(
        f"zeroshot_{model_key}", cal_s, cal_y, cal_sh,
        fresh_items, fresh_rooms, fresh_xroom, fresh_sib, occluded_ids,
        fr_s, shuf_s, xrm_s,
    )
    mlp_per_seed = _train_frozen_mlp_3seeds(
        f"frozen_{model_key}", X_tr, y_tr, X_cal, cal_y, X_cal_sh, X_fr, X_shuf, X_xrm,
        fresh_items, fresh_rooms, fresh_xroom, fresh_sib, occluded_ids, max_epochs=30,
    )

    out = {
        "model_key": model_key, "repo_or_path": repo_or_path, "params_b": params_b,
        "script_sha256": script_sha256(), "feat_dim": int(X_tr.shape[1]),
        "zeroshot": {
            "mean_yesno_prob_mass": round(float(np.mean(yn_masses)), 6),
            "median_yesno_prob_mass": round(float(np.median(yn_masses)), 6),
            "sample_generations": gen_samples,
            **zs_ev,
        },
        "frozen_mlp_per_seed": mlp_per_seed,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    out_p.write_text(json.dumps(out, indent=2))
    zb = zs_ev["fresh_bf85"]["bir_fhr10"]
    print(
        f"[PR32-B RUA COG DONE {model_key}] ZS BF85={zb['acc_k']}/170 dAUC={zs_ev['fresh_bf85']['auroc_bf85']:.4f} "
        f"YN_mass={out['zeroshot']['mean_yesno_prob_mass']:.4f}",
        flush=True,
    )


# ---------------------------------------------------------------------------
# Stage 7: Summarize All PR32-B Contrasts
# ---------------------------------------------------------------------------
def run_summarize() -> None:
    from scipy.stats import binomtest

    def _extract_single(bf: Dict):
        tau = float(bf["bir_fhr10"]["tau"])
        by_item, by_room = {}, {}
        for ep in bf["episodes"]:
            ok = int((float(ep["score"]) >= tau) == bool(ep["feasible"]))
            by_item[ep["id"]] = ok
            by_room.setdefault(ep["room_id"], []).append(ok)
        return by_item, {r: sum(v) / len(v) for r, v in by_room.items()}

    def _extract_3seed(per_seed_dict: Dict):
        by_item, rooms, pooled = {}, {}, []
        for s in SEEDS:
            bf = per_seed_dict[str(s)]["fresh_bf85"]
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
        return maj, {r: sum(v) / len(v) for r, v in by_room.items()}, pooled

    def _cmp_3seed(name_a, a_tup, name_b, b_tup):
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

    def _cmp_single(name_a, a_tup, name_b, b_tup):
        mA, rA = a_tup
        mB, rB = b_tup
        ids = sorted(mA.keys())
        bm = sum(1 for i in ids if mA[i] == 1 and mB[i] == 0)
        cm = sum(1 for i in ids if mA[i] == 0 and mB[i] == 1)
        p_m = float(binomtest(bm, bm + cm, 0.5).pvalue) if (bm + cm) else 1.0
        rs = sorted(rA.keys())
        diffs = np.array([rA[r] - rB[r] for r in rs])
        rng = np.random.default_rng(42)
        signs = rng.choice([-1, 1], size=(20000, len(diffs)))
        p_room = float((np.abs((signs * diffs).mean(axis=1)) >= abs(float(diffs.mean())) - 1e-12).mean())
        return {
            "arm_a": name_a, "arm_b": name_b,
            "k_a": sum(mA.values()), "k_b": sum(mB.values()), "n": len(ids),
            "b": bm, "c": cm, "p_mcnemar": p_m, "p_85room_perm": p_room,
        }

    summary: Dict[str, Any] = {"script_sha256": script_sha256(), "zeroshot": {}, "frozen_mlp": {}, "lora": {}, "contrasts": {}}

    # 1. Zero-shot table
    zs_extracted = {}
    for st in ("stage0_prismatic", "stage1_openvla_oxe", "stage2_openvla_libero"):
        p = OUT_DIR / f"zeroshot__{st}.json"
        if p.exists():
            d = json.loads(p.read_text())
            b85 = d["fresh_bf85"]["bir_fhr10"]
            summary["zeroshot"][st] = {
                "acc_k": b85["acc_k"], "fhr_k": b85["fhr"]["k"], "rec_k": b85["rec"]["k"],
                "dAUC": d["fresh_bf85"]["auroc_bf85"], "xAUC": d["xroom_auroc_bf85"],
                "yn_mass_mean": d["mean_yesno_prob_mass"], "cal_rule": b85["calibration"]["cal_rule"],
            }
            zs_extracted[st] = _extract_single(d["fresh_bf85"])

    for rk in RUA_MODELS:
        p = OUT_DIR / f"rua_cognitive__{rk}.json"
        if p.exists():
            d = json.loads(p.read_text())
            zb = d["zeroshot"]["fresh_bf85"]["bir_fhr10"]
            summary["zeroshot"][rk] = {
                "params_b": d["params_b"],
                "acc_k": zb["acc_k"], "fhr_k": zb["fhr"]["k"], "rec_k": zb["rec"]["k"],
                "dAUC": d["zeroshot"]["fresh_bf85"]["auroc_bf85"], "xAUC": d["zeroshot"]["xroom_auroc_bf85"],
                "yn_mass_mean": d["zeroshot"]["mean_yesno_prob_mass"], "cal_rule": zb["calibration"]["cal_rule"],
            }
            zs_extracted[rk] = _extract_single(d["zeroshot"]["fresh_bf85"])

    # 2. Frozen-MLP table (3 seeds, 0.0% action drift)
    fr_extracted = {}
    for st in ("stage0_prismatic", "stage1_openvla_oxe", "stage2_openvla_libero"):
        p = OUT_DIR / f"frozen_mlp__{st}.json"
        if p.exists():
            d = json.loads(p.read_text())
            tup = _extract_3seed(d["per_seed"])
            fr_extracted[st] = tup
            summary["frozen_mlp"][st] = {
                "maj_k": sum(tup[0].values()), "pooled_k": sum(tup[2]),
                "dAUC_mean": round(float(np.mean([d["per_seed"][str(s)]["fresh_bf85"]["auroc_bf85"] for s in SEEDS])), 4),
                "xAUC_mean": round(float(np.mean([d["per_seed"][str(s)]["xroom_auroc_bf85"] for s in SEEDS])), 4),
                "cal_rules": [d["per_seed"][str(s)]["fresh_bf85"]["bir_fhr10"]["calibration"]["cal_rule"] for s in SEEDS],
            }

    for rk in RUA_MODELS:
        p = OUT_DIR / f"rua_cognitive__{rk}.json"
        if p.exists():
            d = json.loads(p.read_text())
            tup = _extract_3seed(d["frozen_mlp_per_seed"])
            fr_extracted[rk] = tup
            summary["frozen_mlp"][rk] = {
                "params_b": d["params_b"],
                "maj_k": sum(tup[0].values()), "pooled_k": sum(tup[2]),
                "dAUC_mean": round(float(np.mean([d["frozen_mlp_per_seed"][str(s)]["fresh_bf85"]["auroc_bf85"] for s in SEEDS])), 4),
                "xAUC_mean": round(float(np.mean([d["frozen_mlp_per_seed"][str(s)]["xroom_auroc_bf85"] for s in SEEDS])), 4),
                "cal_rules": [d["frozen_mlp_per_seed"][str(s)]["fresh_bf85"]["bir_fhr10"]["calibration"]["cal_rule"] for s in SEEDS],
            }

    # 3. Adapted LoRA Stage 0 Prismatic vs. Locked PR31-B Stage 2 OpenVLA-7B
    prism_lora_files = [OUT_DIR / f"lora__stage0_prismatic__s{s}.json" for s in SEEDS]
    ovla_lora_files = [REPO / f"results/revival/r31_b_openvla7b_latency/openvla7b_refusal__s{s}.json" for s in SEEDS]
    if all(p.exists() for p in prism_lora_files):
        psd = {str(s): json.loads(p.read_text()) for s, p in zip(SEEDS, prism_lora_files)}
        ptup = _extract_3seed(psd)
        summary["lora"]["stage0_prismatic"] = {
            "maj_k": sum(ptup[0].values()), "pooled_k": sum(ptup[2]),
            "dAUC_mean": round(float(np.mean([psd[str(s)]["fresh_bf85"]["auroc_bf85"] for s in SEEDS])), 4),
            "xAUC_mean": round(float(np.mean([psd[str(s)]["xroom_auroc_bf85"] for s in SEEDS])), 4),
        }
        if all(p.exists() for p in ovla_lora_files):
            osd = {str(s): json.loads(p.read_text()) for s, p in zip(SEEDS, ovla_lora_files)}
            otup = _extract_3seed(osd)
            summary["lora"]["stage2_openvla_libero_pr31b"] = {
                "maj_k": sum(otup[0].values()), "pooled_k": sum(otup[2]),
                "dAUC_mean": round(float(np.mean([osd[str(s)]["fresh_bf85"]["auroc_bf85"] for s in SEEDS])), 4),
                "xAUC_mean": round(float(np.mean([osd[str(s)]["xroom_auroc_bf85"] for s in SEEDS])), 4),
            }
            summary["contrasts"]["H_R32_6_prismatic_lora_vs_openvla_lora"] = _cmp_3seed("prismatic_7b_lora", ptup, "openvla_7b_lora", otup)
            if "stage2_openvla_libero" in fr_extracted:
                summary["contrasts"]["H_R32_7_frozen_openvla_vs_lora_openvla"] = _cmp_3seed("frozen_openvla_mlp", fr_extracted["stage2_openvla_libero"], "openvla_7b_lora", otup)

    # Zero-shot & Frozen Stage 0 vs Stage 2 contrasts + RUA vs OpenVLA contrasts
    if "stage0_prismatic" in zs_extracted and "stage2_openvla_libero" in zs_extracted:
        summary["contrasts"]["H_R32_8_zeroshot_prismatic_vs_openvla_libero"] = _cmp_single("zs_prismatic_7b", zs_extracted["stage0_prismatic"], "zs_openvla_libero", zs_extracted["stage2_openvla_libero"])
    if "stage0_prismatic" in fr_extracted and "stage2_openvla_libero" in fr_extracted:
        summary["contrasts"]["H_R32_9_frozen_prismatic_vs_openvla_libero"] = _cmp_3seed("frozen_prismatic_7b", fr_extracted["stage0_prismatic"], "frozen_openvla_libero", fr_extracted["stage2_openvla_libero"])
    for rk in ("fast_rua_9b", "fast_rua_4b", "neso_4b"):
        if rk in zs_extracted and "stage2_openvla_libero" in zs_extracted:
            summary["contrasts"][f"zeroshot_{rk}_vs_openvla_libero"] = _cmp_single(f"zs_{rk}", zs_extracted[rk], "zs_openvla_libero", zs_extracted["stage2_openvla_libero"])
        if rk in fr_extracted and "stage2_openvla_libero" in fr_extracted:
            summary["contrasts"][f"frozen_{rk}_vs_openvla_libero"] = _cmp_3seed(f"frozen_{rk}", fr_extracted[rk], "frozen_openvla_libero", fr_extracted["stage2_openvla_libero"])

    # 4. Live LIBERO-Goal motor drop check
    bm_p = OUT_DIR / "live_motor__base_openvla.json"
    lm_p = OUT_DIR / "live_motor__refusal_lora_openvla.json"
    if bm_p.exists() and lm_p.exists():
        bm = json.loads(bm_p.read_text())
        lm = json.loads(lm_p.read_text())
        ep_b = {(e["tid"], e["start_idx"]): e["success"] for e in bm["episodes"]}
        ep_l = {(e["tid"], e["start_idx"]): e["success"] for e in lm["episodes"]}
        keys = sorted(ep_b.keys())
        b_cnt = sum(1 for k in keys if ep_b[k] == 1 and ep_l[k] == 0)
        c_cnt = sum(1 for k in keys if ep_b[k] == 0 and ep_l[k] == 1)
        p_mc = float(binomtest(b_cnt, b_cnt + c_cnt, 0.5).pvalue) if (b_cnt + c_cnt) else 1.0
        summary["live_motor_drop"] = {
            "base_k": bm["success_k"], "lora_k": lm["success_k"], "n": len(keys),
            "b_base_only": b_cnt, "c_lora_only": c_cnt, "p_mcnemar_two_sided": p_mc,
        }

    # 5. Descriptive OpenVLA-OFT latency
    oft_p = OUT_DIR / "latency_openvla_oft.json"
    if oft_p.exists():
        oft_d = json.loads(oft_p.read_text())
        summary["latency_oft"] = {k: v for k, v in oft_d.items() if k != "raw_call_ms"}

    (OUT_DIR / "pr32_b_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=[
        "zeroshot_vla", "frozen_vla", "lora_stage",
        "serve_openvla_motor", "client_openvla_motor",
        "latency_oft", "rua_cognitive", "summarize",
    ])
    ap.add_argument("--model-stage", default="stage0_prismatic",
                    choices=["stage0_prismatic", "stage1_openvla_oxe", "stage2_openvla_libero"])
    ap.add_argument("--model-key", default="fast_rua_9b", choices=list(RUA_MODELS.keys()))
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--max-epochs", type=int, default=10)
    ap.add_argument("--save-lora", action="store_true")
    ap.add_argument("--port", type=int, default=10321)
    ap.add_argument("--lora-ckpt", default=None)
    ap.add_argument("--tag", default="base_openvla")
    ap.add_argument("--n-starts", type=int, default=3)
    args = ap.parse_args()

    if args.stage == "zeroshot_vla":
        run_zeroshot_vla(["stage0_prismatic", "stage1_openvla_oxe", "stage2_openvla_libero"])
    elif args.stage == "frozen_vla":
        run_frozen_vla([args.model_stage])
    elif args.stage == "lora_stage":
        run_lora_stage(args.model_stage, args.seed, max_epochs=args.max_epochs, save_lora=args.save_lora)
    elif args.stage == "serve_openvla_motor":
        run_serve_openvla_motor(args.port, args.lora_ckpt)
    elif args.stage == "client_openvla_motor":
        run_client_openvla_motor(args.port, args.tag, n_starts=args.n_starts)
    elif args.stage == "latency_oft":
        run_latency_oft()
    elif args.stage == "rua_cognitive":
        run_rua_cognitive(args.model_key)
    elif args.stage == "summarize":
        run_summarize()


if __name__ == "__main__":
    main()
