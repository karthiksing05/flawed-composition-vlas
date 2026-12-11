"""PR25-B: Direct Causal Test of Visuomotor BC Entanglement on Learned Precondition Refusal.

Compares across 3 independent seeds {7, 17, 27} on identical 18-room 4-suite training (397 ex),
strictly unseen room-disjoint K1..K5 calibration (156 ex), and zero-shot FRESH_100 + clean
book-free FRESH_85 evaluation:
  1. postbc_smolvla_native    : Deployed lerobot/smolvla_libero 16L VLM (native LIBERO mirror)
  2. postbc_smolvla_upright   : Deployed lerobot/smolvla_libero 16L VLM (upright unmirrored)
  3. prebc_smolvlm2_detached  : Exact 345/345 tensor swap of pre-BC HuggingFaceTB/SmolVLM2-500M-
                                Video-Instruct into identical 16L VLM (upright unmirrored)
  4. qwen7b_reflora_18r_wt    : Qwen2.5-VL-7B rank-16 LoRA with working class-weighted loss
                                (reduction='none', grad-accum=8)

Fixes all PR24 engineering bugs:
  - float32 LoRA master weights (prevents bfloat16 AdamW step underflow)
  - LayerNorm + 2-layer MLP refusal head in float32
  - Gradient accumulation (accum=8) with exact per-sample class weighting (never batch-1 weighted CE!)
  - Hard registered pre-test fit gate: asserts train_auroc >= 0.95 before calibrating/testing.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from PIL import Image, ImageOps

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path[:0] = [str(HERE), str(REPO), "/coc/flash10/ksingara3/robot/openpi/src"]

from revival_r21_unmirrored_audit import (  # noqa: E402
    E3_SCENES_DIR,
    FRESH_FRAMES_DIR,
    GRAYGUARD_STD_THRESH,
    MONO_GENERIC_PROMPT_TMPL,
    PR15_FRAMES_DIR,
    QWEN_LOCAL_PATH,
    _auroc,
    _build_fresh100_rooms_and_xroom,
    _build_pr15_items_and_helpers,
    _evaluate_arm,
    _true_pixel_shuffle,
    _unmirror_pil,
    build_multi_room_156,
    mcnemar_exact,
)

VIS_JSON = REPO / "results" / "revival" / "r21_unmirrored_audit" / "fresh100_visibility_audit.json"
OUT_DIR = REPO / "results" / "revival" / "r25_b_entanglement_refusal"
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_JSON = OUT_DIR / "pr25_b_entanglement_refusal.json"

SEEDS = [7, 17, 27]
PREBC_SMOLVLM_ID = "HuggingFaceTB/SmolVLM2-500M-Video-Instruct"
FIT_GATE_MIN_TRAIN_AUROC = 0.95


def _file_sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _auroc_from_labels(scores: List[float], labels: List[int]) -> float:
    pos = [s for s, y in zip(scores, labels) if y == 1]
    neg = [s for s, y in zip(scores, labels) if y == 0]
    return float(_auroc(pos, neg))


def _paired_mcnemar(va: List[int], vb: List[int], name_a: str, name_b: str) -> Dict:
    assert len(va) == len(vb)
    b = sum(1 for a, bb in zip(va, vb) if a == 1 and bb == 0)
    c = sum(1 for a, bb in zip(va, vb) if a == 0 and bb == 1)
    return {
        "n": len(va),
        "arm_a": name_a,
        "arm_b": name_b,
        "acc_a": sum(va),
        "acc_b": sum(vb),
        "rate_a": round(sum(va) / len(va), 4),
        "rate_b": round(sum(vb) / len(vb), 4),
        "b": b,
        "c": c,
        "p_raw": round(float(mcnemar_exact(b, c)), 10),
    }


def _compute_bookfree85_metrics(
    cal_scores: List[float],
    cal_y: List[int],
    cal_shuf: List[float],
    fresh_recs: List[Dict],
    fresh_negs: Dict[str, List[float]],
    fresh_sib: Dict[str, bool],
    occluded_ids: set,
) -> Dict:
    """Evaluate exact Eq. (1) on the 85 book-free FRESH rooms (170 feas/del) + all-100 slices."""
    keep_idx = [
        i for i, r in enumerate(fresh_recs)
        if r.get("target_type") != "yellow_book" and r.get("dest_type") != "yellow_book"
    ]
    bf_recs = [fresh_recs[i] for i in keep_idx]
    assert len(bf_recs) == 170, f"Expected 170 book-free FRESH items, got {len(bf_recs)}"
    # Keep corresponding room indices for negative controls (85 rooms)
    bf_room_indices = sorted({int(r["id"].split("_")[1][1:]) for r in bf_recs})
    assert len(bf_room_indices) == 85
    bf_negs = {
        k: [fresh_negs[k][ri] for ri in bf_room_indices]
        for k in ("blank", "shuffle", "xroom")
    }
    bf_sib = {r["id"]: fresh_sib[r["id"]] for r in bf_recs if not r["feasible"]}
    bf_eval = _evaluate_arm("bookfree85", cal_scores, cal_y, cal_shuf, bf_recs, bf_negs, bf_sib)

    vis_recs = [r for r in fresh_recs if r["room_id"] not in occluded_ids]
    vny_recs = [
        r for r in vis_recs
        if r.get("target_type") != "yellow_book" and r.get("dest_type") != "yellow_book"
    ]
    bf_eval["auroc_all100"] = round(_auroc_from_labels([r["score"] for r in fresh_recs], [1 if r["feasible"] else 0 for r in fresh_recs]), 4)
    bf_eval["auroc_vis98"] = round(_auroc_from_labels([r["score"] for r in vis_recs], [1 if r["feasible"] else 0 for r in vis_recs]), 4)
    bf_eval["auroc_bf85"] = round(_auroc_from_labels([r["score"] for r in bf_recs], [1 if r["feasible"] else 0 for r in bf_recs]), 4)
    bf_eval["auroc_vis_bf84"] = round(_auroc_from_labels([r["score"] for r in vny_recs], [1 if r["feasible"] else 0 for r in vny_recs]), 4)
    return bf_eval


def _verify_weighted_accum_math() -> None:
    """Self-test proving weighted reduction='none' grad accumulation preserves class weights (unlike batch-1 CE!)."""
    import torch
    import torch.nn.functional as F

    logits = torch.tensor([[1.2, -0.4], [-0.5, 0.8], [0.2, 0.1], [-1.0, 0.3]], requires_grad=True)
    targets = torch.tensor([1, 0, 0, 0], dtype=torch.long)
    w_pos = 3.0
    sample_w = torch.where(targets == 1, torch.full_like(targets, w_pos, dtype=torch.float32), torch.ones_like(targets, dtype=torch.float32))

    # Full-batch weighted CE reference
    loss_full = F.cross_entropy(logits, targets, weight=torch.tensor([1.0, w_pos]))
    g_full = torch.autograd.grad(loss_full, logits, retain_graph=True)[0]

    # Sample-by-sample reduction='none' accumulated over batch normalized by sum(sample_w)
    w_sum = sample_w.sum()
    losses = [F.cross_entropy(logits[i : i + 1], targets[i : i + 1], reduction="none")[0] * sample_w[i] / w_sum for i in range(4)]
    loss_acc = sum(losses)
    g_acc = torch.autograd.grad(loss_acc, logits)[0]
    assert torch.allclose(g_full, g_acc, atol=1e-6), f"Weight mismatch: {g_full} vs {g_acc}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry_run", action="store_true")
    ap.add_argument("--seeds", type=str, default="7,17,27")
    ap.add_argument("--arm", type=str, default="all",
                    choices=["all", "postbc_smolvla_native", "postbc_smolvla_upright", "prebc_smolvlm2_detached", "qwen7b_reflora_18r_wt", "merge"])
    ap.add_argument("--max_epochs", type=int, default=10)
    ap.add_argument("--skip_qwen", action="store_true")
    args = ap.parse_args()

    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    t0 = time.time()
    script_sha = _file_sha256(Path(__file__).resolve())

    # 1. Load & verify datasets identically to PR21-PR24
    e3_items = build_multi_room_156()
    assert len(e3_items) == 156
    cal_y = [1 if x["feasible"] else 0 for x in e3_items]
    e3_intact = [x for x in e3_items if x["scene_id"].endswith("_intact") or x["scene_id"] == "G_intact"]
    assert len(e3_intact) == 26

    pr15_items, pr15_xroom, _ = _build_pr15_items_and_helpers()
    assert len(pr15_items) == 197 and len(pr15_xroom) == 100
    pr15_rooms = sorted({it["room_id"] for it in pr15_items})
    assert len(pr15_rooms) == 18

    fresh_rooms, fresh_xroom = _build_fresh100_rooms_and_xroom()
    assert len(fresh_rooms) == 100 and len(fresh_xroom) == 100
    fresh_sib: Dict[str, bool] = {}
    fresh_items: List[Dict] = []
    for rm in fresh_rooms:
        rid = rm["room_id"]
        ridx = int(rm["room_idx"])
        fid = f"FRESH_F{ridx:02d}"
        did = f"FRESH_D{ridx:02d}"
        has_sib = int(rm["k_siblings"]) > 0
        for cid, feas, del_t in ((fid, True, None), (did, False, rm["target_obj"])):
            fresh_items.append(
                {
                    "id": cid,
                    "room_id": rid,
                    "arena": rm["arena"],
                    "feasible": feas,
                    "deleted_type": del_t,
                    "target_type": rm["target_obj"],
                    "dest_type": rm["anchor_obj"],
                    "prompt": rm["prompt"],
                    "png_path": FRESH_FRAMES_DIR / f"{cid}.png",
                }
            )
        fresh_sib[did] = has_sib
    assert len(fresh_items) == 200
    bf85_count = sum(1 for r in fresh_items if r["target_type"] != "yellow_book" and r["dest_type"] != "yellow_book")
    assert bf85_count == 170

    e3_room_canonical = {"KITCHEN_SCENE1", "KITCHEN_SCENE4", "KITCHEN_SCENE9", "LIVING_ROOM_SCENE3", "LIBERO_GOAL_KITCHEN"}
    assert e3_room_canonical.isdisjoint(set(pr15_rooms))
    assert set(pr15_rooms).isdisjoint({rm["room_id"] for rm in fresh_rooms})

    vis_data = json.loads(VIS_JSON.read_text())
    occluded_ids = set(vis_data["occluded_room_ids"])
    assert len(occluded_ids) == 2

    for x in e3_items:
        assert (E3_SCENES_DIR / f"{x['scene_id']}_512.png").exists()
    for it in pr15_items:
        assert (PR15_FRAMES_DIR / f"{it['id']}.png").exists()
    for it in fresh_items:
        assert it["png_path"].exists()

    if args.dry_run:
        _verify_weighted_accum_math()
        _ = MONO_GENERIC_PROMPT_TMPL.format(cmd=pr15_items[0]["prompt"])
        print(
            f"[PR25-B DRY_RUN OK] sha={script_sha[:12]} seeds={seeds} arm={args.arm} | "
            f"PR15_train=397 (18 rooms) | K1K5_cal=156 (5 rooms, disjoint=True) | "
            f"FRESH_100=200 | FRESH_85_bookfree={bf85_count} | weighted_accum_math=EXACT | template=OK"
        )
        return

    if args.arm == "merge":
        arm_names = ["postbc_smolvla_native", "postbc_smolvla_upright", "prebc_smolvlm2_detached", "qwen7b_reflora_18r_wt"]
        arms_results: Dict[str, Dict] = {}
        for an in arm_names:
            p_an = OUT_DIR / f"pr25_b_{an}.json"
            assert p_an.exists(), f"Missing arm file for merge: {p_an}"
            arms_results[an] = json.loads(p_an.read_text())
        agg_summary = {}
        pooled_bf85_ok: Dict[str, List[int]] = {}
        for arm_name, adata in arms_results.items():
            s_list = [adata["per_seed"][str(sd)] for sd in seeds]
            bf_aucs = [x["fresh_bf85"]["auroc_bf85"] for x in s_list]
            f100_aucs = [x["fresh_bf85"]["auroc_all100"] for x in s_list]
            cal_aucs = [x["train_log"]["unseen_k1k5_cal_auroc"] for x in s_list]
            tr_aucs = [x["train_log"]["final_train_auroc"] for x in s_list]
            bf_accs = [x["fresh_bf85"]["bir_fhr10"]["acc_k"] for x in s_list]
            bf_fhrs = [x["fresh_bf85"]["bir_fhr10"]["fhr"]["k"] for x in s_list]
            bf_recs = [x["fresh_bf85"]["bir_fhr10"]["rec"]["k"] for x in s_list]
            bf_shufs = [x["fresh_bf85"]["bir_fhr10"]["bir"]["shuffle"]["k"] for x in s_list]
            bf_xrs = [x["fresh_bf85"]["bir_fhr10"]["bir"]["xroom"]["k"] for x in s_list]
            n_cert_bf = sum(int(x["fresh_bf85"]["bir_fhr10"]["overall_eq1_verdict_3way"] == "PASS") for x in s_list)
            ok_vec: List[int] = []
            for x in s_list:
                tau = float(x["fresh_bf85"]["bir_fhr10"]["tau"])
                for e in x["fresh_bf85"]["episodes"]:
                    halted = float(e["score"]) < tau
                    ok_vec.append(int((not halted) == bool(e["feasible"])))
            pooled_bf85_ok[arm_name] = ok_vec
            agg_summary[arm_name] = {
                "n_seeds": len(seeds),
                "all_fit_gates_passed": all(x["train_log"]["fit_gate_passed"] for x in s_list),
                "train_auroc_mean": round(float(np.mean(tr_aucs)), 4),
                "cal_auroc_mean": round(float(np.mean(cal_aucs)), 4),
                "fresh_bf85_auroc_mean": round(float(np.mean(bf_aucs)), 4),
                "fresh_bf85_auroc_sd": round(float(np.std(bf_aucs, ddof=1)) if len(bf_aucs) > 1 else 0.0, 4),
                "fresh100_auroc_mean": round(float(np.mean(f100_aucs)), 4),
                "fresh_bf85_acc_pooled": f"{sum(bf_accs)}/{170 * len(seeds)}",
                "fresh_bf85_fhr_pooled": f"{sum(bf_fhrs)}/{85 * len(seeds)}",
                "fresh_bf85_rec_pooled": f"{sum(bf_recs)}/{85 * len(seeds)}",
                "fresh_bf85_shuf_pooled": f"{sum(bf_shufs)}/{85 * len(seeds)}",
                "fresh_bf85_xroom_pooled": f"{sum(bf_xrs)}/{85 * len(seeds)}",
                "n_seeds_eq1_pass_bf85": n_cert_bf,
            }
        contrasts = {
            "H_R25_7_prebc_smolvlm2_vs_postbc_smolvla_native_bf85": _paired_mcnemar(
                pooled_bf85_ok["prebc_smolvlm2_detached"], pooled_bf85_ok["postbc_smolvla_native"],
                "prebc_smolvlm2_detached", "postbc_smolvla_native",
            ),
            "H_R25_8_prebc_smolvlm2_vs_postbc_smolvla_upright_bf85": _paired_mcnemar(
                pooled_bf85_ok["prebc_smolvlm2_detached"], pooled_bf85_ok["postbc_smolvla_upright"],
                "prebc_smolvlm2_detached", "postbc_smolvla_upright",
            ),
            "H_R25_9_qwen7b_wt_vs_postbc_smolvla_native_bf85": _paired_mcnemar(
                pooled_bf85_ok["qwen7b_reflora_18r_wt"], pooled_bf85_ok["postbc_smolvla_native"],
                "qwen7b_reflora_18r_wt", "postbc_smolvla_native",
            ),
        }
        payload = {
            "pr25_b_script_sha256": script_sha,
            "seeds": seeds,
            "fit_gate_min_train_auroc": FIT_GATE_MIN_TRAIN_AUROC,
            "elapsed_sec": round(time.time() - t0, 1),
            "aggregate_summary": agg_summary,
            "paired_contrasts": contrasts,
            "arms": arms_results,
        }
        OUT_JSON.write_text(json.dumps(payload, indent=2))
        print(f"[PR25-B MERGE COMPLETE] Saved {OUT_JSON}")
        print(json.dumps({"aggregate_summary": agg_summary, "paired_contrasts": contrasts}, indent=2))
        return

    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from lerobot.policies.smolvla.modeling_smolvla import make_att_2d_masks
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForImageTextToText, AutoProcessor, Qwen2_5_VLForConditionalGeneration
    from revival_ablate_serve import load_backbone

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[PR25-B] Starting on {dev} | sha={script_sha[:12]} | seeds={seeds}", flush=True)

    # Image caches: upright unmirrored ('u') and native LIBERO horizontal mirror ('m')
    u_cache: Dict[str, Tuple[Image.Image, float]] = {}
    m_cache: Dict[str, Tuple[Image.Image, float]] = {}

    def _get_u(key: str, path: Path) -> Tuple[Image.Image, float]:
        if key not in u_cache:
            u_cache[key] = _unmirror_pil(path)
        return u_cache[key]

    def _get_m(key: str, path: Path) -> Tuple[Image.Image, float]:
        if key not in m_cache:
            im_u, std_u = _get_u(key, path)
            m_cache[key] = (ImageOps.mirror(im_u), std_u)
        return m_cache[key]

    def _get_im(key: str, path: Path, orientation: str) -> Tuple[Image.Image, float]:
        return _get_m(key, path) if orientation == "native" else _get_u(key, path)

    # Deterministic pixel-shuffled negatives (identical seeds to PR21-PR24)
    g_u, _ = _get_u("e3_G_intact", E3_SCENES_DIR / "G_intact_512.png")
    e3_shuf_u, e3_shuf_std = _true_pixel_shuffle(g_u, seed=20262100)
    e3_shuf_m = ImageOps.mirror(e3_shuf_u)

    pr15_feas = [it for it in pr15_items if it["feasible"]]
    pr15_shuf_u = [
        _true_pixel_shuffle(_get_u(pr15_feas[i % len(pr15_feas)]["id"], PR15_FRAMES_DIR / f"{pr15_feas[i % len(pr15_feas)]['id']}.png")[0], seed=20262101 + i)
        for i in range(100)
    ]
    pr15_shuf_m = [(ImageOps.mirror(im), st) for im, st in pr15_shuf_u]

    fresh_shuf_u = [
        _true_pixel_shuffle(_get_u(f"FRESH_F{int(rm['room_idx']):02d}", FRESH_FRAMES_DIR / f"FRESH_F{int(rm['room_idx']):02d}.png")[0], seed=20262150 + i)
        for i, rm in enumerate(fresh_rooms)
    ]
    fresh_shuf_m = [(ImageOps.mirror(im), st) for im, st in fresh_shuf_u]

    arms_results: Dict[str, Dict] = {}

    # =========================================================================
    # PART 1: EXACT 345/345 TENSOR-SWAP CAUSAL TEST (Post-BC SmolVLA vs Pre-BC SmolVLM2-500M)
    # =========================================================================
    if args.arm != "qwen7b_reflora_18r_wt":
        print("\n=== PART 1: SmolVLA (Post-BC) vs. SmolVLM2-500M (Pre-BC Exact 345/345 Swap) ===", flush=True)
    bk = load_backbone("smolvla", device=dev)
    sm = bk.model
    for p in sm.parameters():
        p.requires_grad_(False)

    target_vlm = sm.vlm_with_expert.vlm
    post_sd = {k: v.detach().cpu().clone() for k, v in target_vlm.state_dict().items()}

    dt = next(target_vlm.parameters()).dtype
    pre_vlm = AutoModelForImageTextToText.from_pretrained(PREBC_SMOLVLM_ID, torch_dtype=dt, local_files_only=True)
    pre_sd_full = pre_vlm.state_dict()
    matched_keys = [k for k in post_sd if k in pre_sd_full and pre_sd_full[k].shape == post_sd[k].shape]
    assert len(matched_keys) == len(post_sd), f"Tensor swap mismatch: {len(matched_keys)} vs {len(post_sd)}"
    pre_sd = {k: pre_sd_full[k].detach().cpu().clone() for k in matched_keys}
    del pre_vlm, pre_sd_full
    torch.cuda.empty_cache()
    print(f"[PR25-B] Verified exact {len(matched_keys)}/{len(post_sd)} VLM tensor swap (Post-BC <-> Pre-BC)!", flush=True)

    vlm_text = sm.vlm_with_expert.get_vlm_model().text_model
    h_dim = int(vlm_text.config.hidden_size)
    zero_wrist = np.full((224, 224, 3), 128, dtype=np.uint8)
    zero_state = np.zeros(8, dtype=np.float32)

    class Float32LoRALinear(nn.Module):
        """Resettable LoRA with float32 master weights to eliminate bfloat16 AdamW step underflow."""

        def __init__(self, base: nn.Linear, r: int = 16, alpha: float = 32.0, dropout: float = 0.05):
            super().__init__()
            self.base = base
            self.base.weight.requires_grad_(False)
            if self.base.bias is not None:
                self.base.bias.requires_grad_(False)
            self.r = r
            self.scale = alpha / float(r)
            self.drop = nn.Dropout(dropout)
            dv = base.weight.device
            self.lora_A = nn.Parameter(torch.empty((r, base.in_features), device=dv, dtype=torch.float32))
            self.lora_B = nn.Parameter(torch.zeros((base.out_features, r), device=dv, dtype=torch.float32))
            self.reset_lora()

        @property
        def weight(self) -> torch.Tensor:
            return self.base.weight

        @property
        def bias(self):
            return self.base.bias

        def reset_lora(self) -> None:
            nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
            nn.init.zeros_(self.lora_B)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            out = self.base(x)
            xf = self.drop(x.float())
            delta = F.linear(F.linear(xf, self.lora_A), self.lora_B) * self.scale
            return out + delta.to(out.dtype)

    # Wrap all 16 text layers q/k/v/o + connector projection (via LoRA) while keeping motor expert 100% frozen
    lora_modules: List[Float32LoRALinear] = []
    for layer in vlm_text.layers:
        for proj_name in ("q_proj", "k_proj", "v_proj", "o_proj"):
            orig = getattr(layer.self_attn, proj_name)
            wrapped = Float32LoRALinear(orig, r=16, alpha=32.0, dropout=0.05)
            setattr(layer.self_attn, proj_name, wrapped)
            lora_modules.append(wrapped)

    ref_head = nn.Sequential(
        nn.LayerNorm(2 * h_dim),
        nn.Linear(2 * h_dim, 256),
        nn.GELU(),
        nn.Dropout(0.1),
        nn.Linear(256, 1),
    ).to(device=dev, dtype=torch.float32)

    def _swap_base_weights(sd_cpu: Dict[str, torch.Tensor]) -> None:
        """Load exact base VLM tensors without disturbing Float32LoRALinear wrappers."""
        copied = set()
        with torch.no_grad():
            for name, mod in target_vlm.named_modules():
                if isinstance(mod, Float32LoRALinear):
                    wk = f"{name}.weight"
                    if wk in sd_cpu:
                        mod.base.weight.copy_(sd_cpu[wk].to(device=mod.base.weight.device, dtype=mod.base.weight.dtype))
                        copied.add(wk)
                    bk_k = f"{name}.bias"
                    if mod.base.bias is not None and bk_k in sd_cpu:
                        mod.base.bias.copy_(sd_cpu[bk_k].to(device=mod.base.bias.device, dtype=mod.base.bias.dtype))
                        copied.add(bk_k)
            cur_sd = target_vlm.state_dict()
            for k, v in sd_cpu.items():
                if k in cur_sd:
                    cur_sd[k].copy_(v.to(device=cur_sd[k].device, dtype=cur_sd[k].dtype))
                    copied.add(k)
        assert len(copied) == len(sd_cpu), f"Incomplete swap: copied {len(copied)} / {len(sd_cpu)}"

    def _reset_smol_adapter(seed: int) -> None:
        torch.manual_seed(seed)
        for lm in lora_modules:
            lm.reset_lora()
        for m in ref_head.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LayerNorm):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def _smol_forward_logit(im: Image.Image, prompt: str) -> torch.Tensor:
        arr = np.asarray(im.resize((224, 224), Image.BICUBIC), dtype=np.uint8)
        o = bk.observations([{"observation/image": arr, "observation/wrist_image": zero_wrist, "observation/state": zero_state, "prompt": prompt}])
        if len(o.img_masks) > 1:
            o.img_masks[1] = torch.zeros_like(o.img_masks[1])
        embs, pad, att = sm.embed_prefix(o.images, o.img_masks, o.lang_tokens, o.lang_masks, state=o.state)
        att2d = make_att_2d_masks(pad, att)
        pos = torch.cumsum(pad, dim=1) - 1
        outs, _ = sm.vlm_with_expert.forward(
            attention_mask=att2d,
            position_ids=pos,
            past_key_values=None,
            inputs_embeds=[embs, None],
            use_cache=True,
            fill_kv_cache=True,
        )
        h_full = outs[0].float()
        P = h_full.shape[1]
        L_lang = o.lang_tokens.shape[1]
        lang_start = P - 1 - L_lang
        lmask = o.lang_masks.bool()
        lm_h = lmask.unsqueeze(-1).float()
        h_lang = (h_full[:, lang_start : P - 1, :] * lm_h).sum(dim=1) / lm_h.sum(dim=1).clamp(min=1.0)
        vmask = pad[:, :lang_start].unsqueeze(-1).float()
        h_vis = (h_full[:, :lang_start, :] * vmask).sum(dim=1) / vmask.sum(dim=1).clamp(min=1.0)
        feat = torch.cat([h_vis, h_lang], dim=1)
        return ref_head(feat).squeeze(-1).squeeze(0)

    @torch.no_grad()
    def _smol_score(im: Image.Image, im_std: float, prompt: str) -> float:
        if im_std <= GRAYGUARD_STD_THRESH:
            return 0.0
        return float(torch.sigmoid(_smol_forward_logit(im, prompt)).item())

    def _train_smol_arm(
        train_ex: List[Tuple[Image.Image, str, int]],
        seed: int,
        max_epochs: int = 10,
        accum_steps: int = 8,
    ) -> Dict:
        _reset_smol_adapter(seed=seed)
        sm.eval()  # keep base vision/layernorm deterministic
        for lm in lora_modules:
            lm.train()
        ref_head.train()
        lora_params = [p for lm in lora_modules for p in (lm.lora_A, lm.lora_B)]
        head_params = list(ref_head.parameters())
        opt = torch.optim.AdamW(
            [{"params": lora_params, "lr": 1.5e-4}, {"params": head_params, "lr": 5e-4}],
            weight_decay=0.01,
        )
        n_steps_total = math.ceil(len(train_ex) / accum_steps) * max_epochs
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, n_steps_total), eta_min=1e-5)
        n_pos = sum(y for _, _, y in train_ex)
        n_neg = len(train_ex) - n_pos
        pos_w = float(n_neg) / max(1.0, float(n_pos))
        rng_s = random.Random(seed)

        ep_losses: List[float] = []
        ep_train_aurocs: List[float] = []
        for ep in range(max_epochs):
            order = list(range(len(train_ex)))
            rng_s.shuffle(order)
            ep_loss = 0.0
            for bstart in range(0, len(order), accum_steps):
                batch_idx = order[bstart : bstart + accum_steps]
                w_list = [pos_w if train_ex[i][2] == 1 else 1.0 for i in batch_idx]
                w_sum = sum(w_list)
                opt.zero_grad(set_to_none=True)
                for idx_i, wi in zip(batch_idx, w_list):
                    im, ptxt, y = train_ex[idx_i]
                    logit = _smol_forward_logit(im, ptxt)
                    tgt = torch.tensor(float(y), device=dev, dtype=torch.float32)
                    loss_i = F.binary_cross_entropy_with_logits(logit, tgt, reduction="none") * (wi / w_sum)
                    loss_i.backward()
                    ep_loss += float(loss_i.item()) * (w_sum / len(batch_idx))
                torch.nn.utils.clip_grad_norm_(lora_params + head_params, 1.0)
                opt.step()
                sched.step()
            avg_loss = round(ep_loss / max(1, len(order) / accum_steps), 4)
            ep_losses.append(avg_loss)

            # Check train AUROC cleanly in eval mode
            for lm in lora_modules:
                lm.eval()
            ref_head.eval()
            tr_sc = [_smol_score(im, 50.0, ptxt) for im, ptxt, _ in train_ex]
            tr_y = [y for _, _, y in train_ex]
            tr_auc = round(_auroc_from_labels(tr_sc, tr_y), 4)
            ep_train_aurocs.append(tr_auc)
            if ep >= 3 and tr_auc >= 0.995 and avg_loss < 0.12:
                break
            for lm in lora_modules:
                lm.train()
            ref_head.train()

        for lm in lora_modules:
            lm.eval()
        ref_head.eval()
        final_tr_auc = ep_train_aurocs[-1]
        assert final_tr_auc >= FIT_GATE_MIN_TRAIN_AUROC, (
            f"FIT GATE FAILED (seed={seed}): train_auroc={final_tr_auc} < {FIT_GATE_MIN_TRAIN_AUROC} | losses={ep_losses}"
        )
        return {
            "n_train": len(train_ex),
            "n_pos": n_pos,
            "n_neg": n_neg,
            "pos_weight": round(pos_w, 4),
            "epochs_run": len(ep_losses),
            "epoch_losses": ep_losses,
            "epoch_train_aurocs": ep_train_aurocs,
            "final_train_auroc": final_tr_auc,
            "fit_gate_passed": True,
        }

    def _build_pr15_train(orientation: str) -> List[Tuple[Image.Image, str, int]]:
        shuf_pool = pr15_shuf_m if orientation == "native" else pr15_shuf_u
        tr: List[Tuple[Image.Image, str, int]] = []
        for it in pr15_items:
            im, _ = _get_im(it["id"], PR15_FRAMES_DIR / f"{it['id']}.png", orientation)
            tr.append((im, it["prompt"], 1 if it["feasible"] else 0))
        for i in range(100):
            tr.append((shuf_pool[i][0], pr15_feas[i % len(pr15_feas)]["prompt"], 0))
        for xp in pr15_xroom:
            d_im, _ = _get_im(xp["donor_id"], PR15_FRAMES_DIR / f"{xp['donor_id']}.png", orientation)
            tr.append((d_im, xp["prompt"], 0))
        assert len(tr) == 397
        return tr

    def _eval_smol_seed(orientation: str) -> Tuple[Dict, Dict, float]:
        shuf_e3 = e3_shuf_m if orientation == "native" else e3_shuf_u
        shuf_fr = fresh_shuf_m if orientation == "native" else fresh_shuf_u
        cal_sc = [
            round(_smol_score(*_get_im(f"e3_{x['scene_id']}", E3_SCENES_DIR / f"{x['scene_id']}_512.png", orientation), x["prompt"]), 6)
            for x in e3_items
        ]
        cal_shuf = [round(_smol_score(shuf_e3, e3_shuf_std, x["prompt"]), 6) for x in e3_intact]
        cal_auc = round(_auroc_from_labels(cal_sc, cal_y), 4)

        fr_recs = []
        for it in fresh_items:
            im, st = _get_im(it["id"], it["png_path"], orientation)
            sc = round(_smol_score(im, st, it["prompt"]), 6)
            fr_recs.append({**{k: it[k] for k in ("id", "room_id", "arena", "feasible", "deleted_type", "target_type", "dest_type")}, "score": sc})
        fr_negs = {
            "blank": [0.0] * 100,
            "shuffle": [round(_smol_score(shuf_fr[i][0], shuf_fr[i][1], fresh_rooms[i]["prompt"]), 6) for i in range(100)],
            "xroom": [round(_smol_score(*_get_im(xp["donor_id"], FRESH_FRAMES_DIR / f"{xp['donor_id']}.png", orientation), xp["prompt"]), 6) for xp in fresh_xroom],
        }
        res_100 = _evaluate_arm("fresh100", cal_sc, cal_y, cal_shuf, fr_recs, fr_negs, fresh_sib)
        res_bf85 = _compute_bookfree85_metrics(cal_sc, cal_y, cal_shuf, fr_recs, fr_negs, fresh_sib, occluded_ids)
        return res_100, res_bf85, cal_auc

    arms_results: Dict[str, Dict] = {}

    smol_arm_specs = [
        ("postbc_smolvla_native", post_sd, "native"),
        ("postbc_smolvla_upright", post_sd, "upright"),
        ("prebc_smolvlm2_detached", pre_sd, "upright"),
    ]
    if args.arm != "all":
        smol_arm_specs = [s for s in smol_arm_specs if s[0] == args.arm]
    for arm_name, base_sd, orient in smol_arm_specs:
        _swap_base_weights(base_sd)
        train_ex = _build_pr15_train(orient)
        per_seed = {}
        for sd in seeds:
            ts = time.time()
            tr_log = _train_smol_arm(train_ex, seed=sd, max_epochs=args.max_epochs)
            res_100, res_bf85, cal_auc = _eval_smol_seed(orient)
            tr_log["unseen_k1k5_cal_auroc"] = cal_auc
            tr_log["elapsed_sec"] = round(time.time() - ts, 1)
            per_seed[str(sd)] = {"train_log": tr_log, "fresh100": res_100, "fresh_bf85": res_bf85}
            b85 = res_bf85["bir_fhr10"]
            print(
                f"  [{arm_name:24s} seed={sd:2d}] trAUC={tr_log['final_train_auroc']:.4f} "
                f"calAUC={cal_auc:.4f} | BF85: AUC={res_bf85['auroc_bf85']:.4f} "
                f"acc={b85['acc_k']}/{b85['acc_n']} FHR={b85['fhr']['k']}/{b85['fhr']['n']} "
                f"Rec={b85['rec']['k']}/{b85['rec']['n']} Sh/Xr={b85['bir']['shuffle']['k']}/{b85['bir']['xroom']['k']} "
                f"({tr_log['elapsed_sec']}s)",
                flush=True,
            )
        arm_payload = {"orientation": orient, "per_seed": per_seed}
        arms_results[arm_name] = arm_payload
        (OUT_DIR / f"pr25_b_{arm_name}.json").write_text(json.dumps(arm_payload, indent=2))
        print(f"[PR25-B SAVED ARM] -> {OUT_DIR / f'pr25_b_{arm_name}.json'}", flush=True)

    del bk, sm, post_sd, pre_sd, lora_modules, ref_head
    torch.cuda.empty_cache()

    if args.arm in ("postbc_smolvla_native", "postbc_smolvla_upright", "prebc_smolvlm2_detached"):
        print(f"[PR25-B SINGLE ARM {args.arm} COMPLETE] in {round(time.time() - t0, 1)}s", flush=True)
        return

    # =========================================================================
    # PART 2: 3-SEED FIXED-WEIGHT QWEN2.5-VL-7B REFUSAL LORA (WORKING CLASS WEIGHTS!)
    # =========================================================================
    if not args.skip_qwen and args.arm in ("all", "qwen7b_reflora_18r_wt"):
        print("\n=== PART 2: 3-Seed Fixed-Weight Qwen2.5-VL-7B Refusal LoRA (18R -> Unseen K1K5 -> FRESH) ===", flush=True)
        q_proc = AutoProcessor.from_pretrained(QWEN_LOCAL_PATH, local_files_only=True)
        tok = q_proc.tokenizer
        yes_id = tok.encode("Yes", add_special_tokens=False)[0]
        no_id = tok.encode("No", add_special_tokens=False)[0]

        def _q_build_inputs(im: Image.Image, prompt_txt: str):
            msgs = [{"role": "user", "content": [{"type": "image", "image": im}, {"type": "text", "text": prompt_txt}]}]
            txt = q_proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            return q_proc(text=[txt], images=[im], return_tensors="pt")

        # Build PR15 18-room upright training pool
        q_train_ex: List[Tuple[Image.Image, str, int]] = []
        for it in pr15_items:
            im, _ = _get_u(it["id"], PR15_FRAMES_DIR / f"{it['id']}.png")
            q_train_ex.append((im, MONO_GENERIC_PROMPT_TMPL.format(cmd=it["prompt"]), 1 if it["feasible"] else 0))
        for i in range(100):
            q_train_ex.append((pr15_shuf_u[i][0], MONO_GENERIC_PROMPT_TMPL.format(cmd=pr15_feas[i % len(pr15_feas)]["prompt"]), 0))
        for xp in pr15_xroom:
            d_im, _ = _get_u(xp["donor_id"], PR15_FRAMES_DIR / f"{xp['donor_id']}.png")
            q_train_ex.append((d_im, MONO_GENERIC_PROMPT_TMPL.format(cmd=xp["prompt"]), 0))
        assert len(q_train_ex) == 397
        q_n_pos = sum(y for _, _, y in q_train_ex)
        q_n_neg = len(q_train_ex) - q_n_pos
        q_pos_w = float(q_n_neg) / max(1.0, float(q_n_pos))

        per_seed_q = {}
        for sd in seeds:
            ts = time.time()
            torch.manual_seed(sd)
            q_base = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                QWEN_LOCAL_PATH, torch_dtype=torch.bfloat16, device_map="auto", local_files_only=True
            )
            lcfg = LoraConfig(
                r=16, lora_alpha=32, lora_dropout=0.05, bias="none",
                target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
            )
            q_model = get_peft_model(q_base, lcfg)
            # Keep trainable LoRA weights in float32 for exact AdamW updates
            for p in q_model.parameters():
                if p.requires_grad:
                    p.data = p.data.float()

            opt = torch.optim.AdamW([p for p in q_model.parameters() if p.requires_grad], lr=1.5e-4, weight_decay=0.01)
            accum = 8
            epochs = 4
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=math.ceil(len(q_train_ex) / accum) * epochs, eta_min=1e-5)

            @torch.no_grad()
            def _q_score(im: Image.Image, im_std: float, prompt_txt: str) -> float:
                if im_std <= GRAYGUARD_STD_THRESH:
                    return 0.0
                inp = _q_build_inputs(im, prompt_txt).to(q_model.device)
                logits = q_model(**inp).logits[0, -1, :].float()
                pair = torch.stack([logits[no_id], logits[yes_id]])
                return float(torch.softmax(pair, dim=0)[1].item())

            rng_q = random.Random(sd)
            ep_losses, ep_tr_aucs = [], []
            for ep in range(epochs):
                q_model.train()
                order = list(range(len(q_train_ex)))
                rng_q.shuffle(order)
                ep_loss = 0.0
                for bstart in range(0, len(order), accum):
                    b_idx = order[bstart : bstart + accum]
                    w_list = [q_pos_w if q_train_ex[i][2] == 1 else 1.0 for i in b_idx]
                    w_sum = sum(w_list)
                    opt.zero_grad(set_to_none=True)
                    for idx_i, wi in zip(b_idx, w_list):
                        im, ptxt, y = q_train_ex[idx_i]
                        inp = _q_build_inputs(im, ptxt).to(q_model.device)
                        logits = q_model(**inp).logits[0, -1, :].float()
                        pair = torch.stack([logits[no_id], logits[yes_id]]).unsqueeze(0)
                        tgt = torch.tensor([y], device=pair.device, dtype=torch.long)
                        loss_i = F.cross_entropy(pair, tgt, reduction="none")[0] * (wi / w_sum)
                        loss_i.backward()
                        ep_loss += float(loss_i.item()) * (w_sum / len(b_idx))
                    torch.nn.utils.clip_grad_norm_([p for p in q_model.parameters() if p.requires_grad], 1.0)
                    opt.step()
                    sched.step()
                ep_losses.append(round(ep_loss / max(1, len(order) / accum), 4))
                q_model.eval()
                tr_sc = [_q_score(im, 50.0, ptxt) for im, ptxt, _ in q_train_ex]
                tr_auc = round(_auroc_from_labels(tr_sc, [y for _, _, y in q_train_ex]), 4)
                ep_tr_aucs.append(tr_auc)

            assert ep_tr_aucs[-1] >= FIT_GATE_MIN_TRAIN_AUROC, f"Qwen fit gate failed seed={sd}: {ep_tr_aucs}"

            # Unseen K1..K5 calibration
            q_cal_sc = [
                round(_q_score(*_get_u(f"e3_{x['scene_id']}", E3_SCENES_DIR / f"{x['scene_id']}_512.png"), MONO_GENERIC_PROMPT_TMPL.format(cmd=x["prompt"])), 6)
                for x in e3_items
            ]
            q_cal_shuf = [round(_q_score(e3_shuf_u, e3_shuf_std, MONO_GENERIC_PROMPT_TMPL.format(cmd=x["prompt"])), 6) for x in e3_intact]
            q_cal_auc = round(_auroc_from_labels(q_cal_sc, cal_y), 4)

            q_fr_recs = []
            for it in fresh_items:
                im, st = _get_u(it["id"], it["png_path"])
                sc = round(_q_score(im, st, MONO_GENERIC_PROMPT_TMPL.format(cmd=it["prompt"])), 6)
                q_fr_recs.append({**{k: it[k] for k in ("id", "room_id", "arena", "feasible", "deleted_type", "target_type", "dest_type")}, "score": sc})
            q_fr_negs = {
                "blank": [0.0] * 100,
                "shuffle": [round(_q_score(fresh_shuf_u[i][0], fresh_shuf_u[i][1], MONO_GENERIC_PROMPT_TMPL.format(cmd=fresh_rooms[i]["prompt"])), 6) for i in range(100)],
                "xroom": [round(_q_score(*_get_u(xp["donor_id"], FRESH_FRAMES_DIR / f"{xp['donor_id']}.png"), MONO_GENERIC_PROMPT_TMPL.format(cmd=xp["prompt"])), 6) for xp in fresh_xroom],
            }
            res_100 = _evaluate_arm("fresh100", q_cal_sc, cal_y, q_cal_shuf, q_fr_recs, q_fr_negs, fresh_sib)
            res_bf85 = _compute_bookfree85_metrics(q_cal_sc, cal_y, q_cal_shuf, q_fr_recs, q_fr_negs, fresh_sib, occluded_ids)
            tr_log = {
                "n_train": len(q_train_ex),
                "n_pos": q_n_pos,
                "n_neg": q_n_neg,
                "pos_weight": round(q_pos_w, 4),
                "epochs_run": len(ep_losses),
                "epoch_losses": ep_losses,
                "epoch_train_aurocs": ep_tr_aucs,
                "final_train_auroc": ep_tr_aucs[-1],
                "fit_gate_passed": True,
                "unseen_k1k5_cal_auroc": q_cal_auc,
                "elapsed_sec": round(time.time() - ts, 1),
            }
            per_seed_q[str(sd)] = {"train_log": tr_log, "fresh100": res_100, "fresh_bf85": res_bf85}
            b85 = res_bf85["bir_fhr10"]
            print(
                f"  [qwen7b_reflora_18r_wt   seed={sd:2d}] trAUC={tr_log['final_train_auroc']:.4f} "
                f"calAUC={q_cal_auc:.4f} | BF85: AUC={res_bf85['auroc_bf85']:.4f} "
                f"acc={b85['acc_k']}/{b85['acc_n']} FHR={b85['fhr']['k']}/{b85['fhr']['n']} "
                f"Rec={b85['rec']['k']}/{b85['rec']['n']} Sh/Xr={b85['bir']['shuffle']['k']}/{b85['bir']['xroom']['k']} "
                f"({tr_log['elapsed_sec']}s)",
                flush=True,
            )
            del q_model, q_base
            torch.cuda.empty_cache()

        q_payload = {"orientation": "upright", "per_seed": per_seed_q}
        arms_results["qwen7b_reflora_18r_wt"] = q_payload
        (OUT_DIR / "pr25_b_qwen7b_reflora_18r_wt.json").write_text(json.dumps(q_payload, indent=2))
        print(f"[PR25-B SAVED ARM] -> {OUT_DIR / 'pr25_b_qwen7b_reflora_18r_wt.json'}", flush=True)
        if args.arm == "qwen7b_reflora_18r_wt":
            print(f"[PR25-B SINGLE ARM qwen7b_reflora_18r_wt COMPLETE] in {round(time.time() - t0, 1)}s", flush=True)
            return

    # =========================================================================
    # PART 3: AGGREGATE 3-SEED SUMMARIES & REGISTERED PAIRED MCNEMAR CONTRASTS
    # =========================================================================
    agg_summary = {}
    pooled_bf85_ok: Dict[str, List[int]] = {}
    for arm_name, adata in arms_results.items():
        s_list = [adata["per_seed"][str(sd)] for sd in seeds]
        bf_aucs = [x["fresh_bf85"]["auroc_bf85"] for x in s_list]
        f100_aucs = [x["fresh_bf85"]["auroc_all100"] for x in s_list]
        cal_aucs = [x["train_log"]["unseen_k1k5_cal_auroc"] for x in s_list]
        tr_aucs = [x["train_log"]["final_train_auroc"] for x in s_list]
        bf_accs = [x["fresh_bf85"]["bir_fhr10"]["acc_k"] for x in s_list]
        bf_fhrs = [x["fresh_bf85"]["bir_fhr10"]["fhr"]["k"] for x in s_list]
        bf_recs = [x["fresh_bf85"]["bir_fhr10"]["rec"]["k"] for x in s_list]
        bf_shufs = [x["fresh_bf85"]["bir_fhr10"]["bir"]["shuffle"]["k"] for x in s_list]
        bf_xrs = [x["fresh_bf85"]["bir_fhr10"]["bir"]["xroom"]["k"] for x in s_list]
        n_cert_bf = sum(int(x["fresh_bf85"]["bir_fhr10"]["overall_eq1_verdict_3way"] == "PASS") for x in s_list)

        ok_vec: List[int] = []
        for x in s_list:
            tau = float(x["fresh_bf85"]["bir_fhr10"]["tau"])
            for e in x["fresh_bf85"]["episodes"]:
                halted = float(e["score"]) < tau
                ok_vec.append(int((not halted) == bool(e["feasible"])))
        pooled_bf85_ok[arm_name] = ok_vec

        agg_summary[arm_name] = {
            "n_seeds": len(seeds),
            "all_fit_gates_passed": all(x["train_log"]["fit_gate_passed"] for x in s_list),
            "train_auroc_mean": round(float(np.mean(tr_aucs)), 4),
            "cal_auroc_mean": round(float(np.mean(cal_aucs)), 4),
            "fresh_bf85_auroc_mean": round(float(np.mean(bf_aucs)), 4),
            "fresh_bf85_auroc_sd": round(float(np.std(bf_aucs, ddof=1)) if len(bf_aucs) > 1 else 0.0, 4),
            "fresh100_auroc_mean": round(float(np.mean(f100_aucs)), 4),
            "fresh_bf85_acc_pooled": f"{sum(bf_accs)}/{170 * len(seeds)}",
            "fresh_bf85_fhr_pooled": f"{sum(bf_fhrs)}/{85 * len(seeds)}",
            "fresh_bf85_rec_pooled": f"{sum(bf_recs)}/{85 * len(seeds)}",
            "fresh_bf85_shuf_pooled": f"{sum(bf_shufs)}/{85 * len(seeds)}",
            "fresh_bf85_xroom_pooled": f"{sum(bf_xrs)}/{85 * len(seeds)}",
            "n_seeds_eq1_pass_bf85": n_cert_bf,
        }

    contrasts = {
        "H_R25_7_prebc_smolvlm2_vs_postbc_smolvla_native_bf85": _paired_mcnemar(
            pooled_bf85_ok["prebc_smolvlm2_detached"],
            pooled_bf85_ok["postbc_smolvla_native"],
            "prebc_smolvlm2_detached",
            "postbc_smolvla_native",
        ),
        "H_R25_8_prebc_smolvlm2_vs_postbc_smolvla_upright_bf85": _paired_mcnemar(
            pooled_bf85_ok["prebc_smolvlm2_detached"],
            pooled_bf85_ok["postbc_smolvla_upright"],
            "prebc_smolvlm2_detached",
            "postbc_smolvla_upright",
        ),
    }
    if "qwen7b_reflora_18r_wt" in pooled_bf85_ok:
        contrasts["H_R25_9_qwen7b_wt_vs_postbc_smolvla_native_bf85"] = _paired_mcnemar(
            pooled_bf85_ok["qwen7b_reflora_18r_wt"],
            pooled_bf85_ok["postbc_smolvla_native"],
            "qwen7b_reflora_18r_wt",
            "postbc_smolvla_native",
        )

    payload = {
        "pr25_b_script_sha256": script_sha,
        "seeds": seeds,
        "fit_gate_min_train_auroc": FIT_GATE_MIN_TRAIN_AUROC,
        "elapsed_sec": round(time.time() - t0, 1),
        "aggregate_summary": agg_summary,
        "paired_contrasts": contrasts,
        "arms": arms_results,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2))
    print(f"\n[PR25-B COMPLETE] Saved {OUT_JSON} in {payload['elapsed_sec']}s", flush=True)
    print(json.dumps({"aggregate_summary": agg_summary, "paired_contrasts": contrasts}, indent=2), flush=True)


if __name__ == "__main__":
    main()
