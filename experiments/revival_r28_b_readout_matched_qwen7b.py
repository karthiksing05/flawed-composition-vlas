"""PR28-B: Readout-Matched & Resolution-Matched 3-Seed Qwen2.5-VL-7B Pooled-MLP Refusal Control.

Directly answers Round-27 M2 ("cross-scale Qwen2.5-VL-7B vs SmolVLA/X-VLA confounds capacity with
readout and prompt format"):
  - Backbone:   Qwen2.5-VL-7B-Instruct with rank-16 float32 LoRA (q/k/v/o_proj, identical to PR25-B)
  - Resolution: 224x224 upright unmirrored (64 visual tokens, matching SmolVLA/SmolVLM2/X-VLA/Florence-2!)
  - Prompt:     RAW task prompt `it["prompt"]` (NO Yes/No lexical template!)
  - Readout:    Exact same freshly initialized float32 pooled-feature MLP head as SmolVLA/X-VLA:
                LayerNorm(2 * h_dim) -> Linear(256) -> GELU -> Dropout(0.1) -> Linear(1)
                applied to [mean(h_vis), mean(h_lang)]
  - Loss/Opt:   Exact class-weighted BCEWithLogitsLoss (accum=8, lr_lora=1.5e-4, lr_head=5e-4,
                max_epochs=10, early-stop ep>=3 & tr_auc>=0.995 & loss<0.12, fit gate tr_auc>=0.95)
  - Data:       Identical PR15 18-room 397-ex training pool, unseen K1-K5 156-ex calibration,
                FRESH_100 + book-free FRESH_85 (N=510 across 3 seeds {7, 17, 27})
  - Registered Contrasts (Family 29):
      * H-R28-9:  qwen7b_pooled_mlp_raw_224 vs postbc_smolvla_native_e18 (PR26-B, N=510)
      * H-R28-10: qwen7b_pooled_mlp_raw_224 vs postbc_xvla_upright (PR26-B, N=510)
  - Exploratory Diagnostics (explicitly labeled):
      * Pure readout comparison vs qwen7b_reflora_18r_wt (PR25-B, Yes/No 512px)
      * Pure capacity comparison vs prebc_smolvlm2_detached (PR25-B, 500M pooled-MLP)
      * Threshold-free cross-room AUROC (feasible vs xroom on FRESH_85)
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
from PIL import Image

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path[:0] = [str(HERE), str(REPO), "/coc/flash10/ksingara3/robot/openpi/src"]

from revival_r21_unmirrored_audit import (  # noqa: E402
    E3_SCENES_DIR,
    FRESH_FRAMES_DIR,
    GRAYGUARD_STD_THRESH,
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
from revival_r25_b_entanglement_refusal import (  # noqa: E402
    FIT_GATE_MIN_TRAIN_AUROC,
    VIS_JSON,
    _auroc_from_labels,
    _compute_bookfree85_metrics,
    _paired_mcnemar,
)

OUT_DIR = REPO / "results" / "revival" / "r28_b_readout_matched"
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_JSON = OUT_DIR / "pr28_b_readout_matched_qwen7b.json"

PR26_B_DIR = REPO / "results" / "revival" / "r26_b_matched_xvla"
PR25_B_DIR = REPO / "results" / "revival" / "r25_b_entanglement_refusal"
IMG_SIZE = 224


def _file_sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _extract_ok_vec_bf85(arm_json_path: Path, seeds: List[int]) -> List[int]:
    d = json.loads(arm_json_path.read_text())
    ok_vec: List[int] = []
    for sd in seeds:
        x = d["per_seed"][str(sd)]
        tau = float(x["fresh_bf85"]["bir_fhr10"]["tau"])
        for e in x["fresh_bf85"]["episodes"]:
            halted = float(e["score"]) < tau
            ok_vec.append(int((not halted) == bool(e["feasible"])))
    return ok_vec


def _xroom_auroc_bf85(res_bf85: Dict) -> float:
    feas = [float(e["score"]) for e in res_bf85["episodes"] if bool(e["feasible"])]
    xr = [float(s) for s in res_bf85["neg_scores"]["xroom"]]
    return round(float(_auroc(feas, xr)), 4)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry_run", action="store_true")
    ap.add_argument("--seeds", type=str, default="7,17,27")
    ap.add_argument("--max_epochs", type=int, default=10)
    args = ap.parse_args()

    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    t0 = time.time()
    script_sha = _file_sha256(Path(__file__).resolve())

    # 1. Exact PR25-B/PR26-B dataset splits & disjointness checks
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
                    "id": cid, "room_id": rid, "arena": rm["arena"], "feasible": feas,
                    "deleted_type": del_t, "target_type": rm["target_obj"], "dest_type": rm["anchor_obj"],
                    "prompt": rm["prompt"], "png_path": FRESH_FRAMES_DIR / f"{cid}.png",
                }
            )
        fresh_sib[did] = has_sib
    assert len(fresh_items) == 200

    e3_room_canonical = {"KITCHEN_SCENE1", "KITCHEN_SCENE4", "KITCHEN_SCENE9", "LIVING_ROOM_SCENE3", "LIBERO_GOAL_KITCHEN"}
    assert e3_room_canonical.isdisjoint(set(pr15_rooms))
    assert set(pr15_rooms).isdisjoint({rm["room_id"] for rm in fresh_rooms})

    vis_data = json.loads(VIS_JSON.read_text())
    occluded_ids = set(vis_data["occluded_room_ids"])
    assert len(occluded_ids) == 2

    ref_smol = PR26_B_DIR / "pr26_b_postbc_smolvla_native_e18.json"
    ref_xvla = PR26_B_DIR / "pr26_b_postbc_xvla_upright.json"
    ref_qyn = PR25_B_DIR / "pr25_b_qwen7b_reflora_18r_wt.json"
    ref_pre = PR25_B_DIR / "pr25_b_prebc_smolvlm2_detached.json"
    for rp in (ref_smol, ref_xvla, ref_qyn, ref_pre):
        assert rp.exists(), f"Missing comparator JSON: {rp}"

    if args.dry_run:
        assert len(_extract_ok_vec_bf85(ref_smol, [7, 17, 27])) == 510
        assert len(_extract_ok_vec_bf85(ref_xvla, [7, 17, 27])) == 510
        print(
            f"[PR28-B DRY_RUN OK] sha={script_sha[:12]} seeds={seeds} img={IMG_SIZE}x{IMG_SIZE} "
            f"| raw prompt + pooled MLP | PR15=397 | K1K5=156 | FRESH_85=170x3=510 | 4 comparators verified"
        )
        return

    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from peft import LoraConfig, get_peft_model
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[PR28-B] Readout-Matched Qwen2.5-VL-7B Pooled-MLP (224px, raw prompt) on {dev} | seeds={seeds}", flush=True)

    u_cache: Dict[str, Tuple[Image.Image, float]] = {}

    def _get_u224(key: str, path: Path) -> Tuple[Image.Image, float]:
        if key not in u_cache:
            im_u, st_u = _unmirror_pil(path)
            u_cache[key] = (im_u.resize((IMG_SIZE, IMG_SIZE), Image.BICUBIC), st_u)
        return u_cache[key]

    # Deterministic pixel-shuffled negatives (identical seeds to PR21-PR26, resized to 224x224)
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

    # Build raw-prompt 397-example training pool (IDENTICAL to SmolVLA / X-VLA!)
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
    n_pos = sum(y for _, _, y in train_ex)
    n_neg = len(train_ex) - n_pos
    pos_w = float(n_neg) / max(1.0, float(n_pos))

    q_proc = AutoProcessor.from_pretrained(QWEN_LOCAL_PATH, local_files_only=True)

    def _build_inputs(im: Image.Image, raw_prompt: str):
        msgs = [{"role": "user", "content": [{"type": "image", "image": im}, {"type": "text", "text": raw_prompt}]}]
        txt = q_proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
        return q_proc(text=[txt], images=[im], return_tensors="pt")

    per_seed: Dict[str, Dict] = {}
    for sd in seeds:
        ts = time.time()
        torch.manual_seed(sd)
        np.random.seed(sd)
        random.seed(sd)

        q_base = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            QWEN_LOCAL_PATH, torch_dtype=torch.bfloat16, device_map="auto", local_files_only=True
        )
        im_tok_id = int(q_base.config.image_token_id)
        h_dim = int(q_base.config.hidden_size)

        lcfg = LoraConfig(
            r=16, lora_alpha=32, lora_dropout=0.05, bias="none",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        )
        q_model = get_peft_model(q_base, lcfg)
        for p in q_model.parameters():
            if p.requires_grad:
                p.data = p.data.float()

        # Identical pooled-MLP refusal head as SmolVLA/SmolVLM2/X-VLA/Florence-2
        ref_head = nn.Sequential(
            nn.LayerNorm(2 * h_dim),
            nn.Linear(2 * h_dim, 256),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(256, 1),
        ).to(device=q_model.device, dtype=torch.float32)
        for m in ref_head.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LayerNorm):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

        inner_model = q_model.base_model.model.model  # Qwen2_5_VLModel (skips 152K lm_head!)
        lora_params = [p for p in q_model.parameters() if p.requires_grad]
        head_params = list(ref_head.parameters())

        def _forward_logit(im: Image.Image, raw_prompt: str) -> torch.Tensor:
            inp = _build_inputs(im, raw_prompt).to(q_model.device)
            out = inner_model(**inp, use_cache=False, return_dict=True)
            h_full = out[0].float()  # (1, seq_len, h_dim)
            ids = inp["input_ids"][0]
            vmask = (ids == im_tok_id)
            tmask = ~vmask
            h_vis = h_full[0, vmask, :].mean(dim=0, keepdim=True)
            h_lang = h_full[0, tmask, :].mean(dim=0, keepdim=True)
            feat = torch.cat([h_vis, h_lang], dim=-1)
            return ref_head(feat).squeeze(-1).squeeze(0)

        @torch.no_grad()
        def _score(im: Image.Image, im_std: float, raw_prompt: str) -> float:
            if im_std <= GRAYGUARD_STD_THRESH:
                return 0.0
            return float(torch.sigmoid(_forward_logit(im, raw_prompt)).item())

        # Quick check on visual token count (should be 64 at 224x224!)
        if sd == seeds[0]:
            chk = _build_inputs(train_ex[0][0], train_ex[0][1])
            n_vis_tok = int((chk["input_ids"][0] == im_tok_id).sum().item())
            print(f"[PR28-B] Verified 224x224 Qwen2.5-VL visual token count = {n_vis_tok} (h_dim={h_dim})", flush=True)

        accum_steps = 8
        opt = torch.optim.AdamW(
            [{"params": lora_params, "lr": 1.5e-4}, {"params": head_params, "lr": 5e-4}],
            weight_decay=0.01,
        )
        n_steps_total = math.ceil(len(train_ex) / accum_steps) * args.max_epochs
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, n_steps_total), eta_min=1e-5)

        rng_s = random.Random(sd)
        ep_losses: List[float] = []
        ep_train_aurocs: List[float] = []
        for ep in range(args.max_epochs):
            q_model.train()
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
                    im, ptxt, y = train_ex[idx_i]
                    logit = _forward_logit(im, ptxt)
                    tgt = torch.tensor(float(y), device=logit.device, dtype=torch.float32)
                    loss_i = F.binary_cross_entropy_with_logits(logit, tgt, reduction="none") * (wi / w_sum)
                    loss_i.backward()
                    ep_loss += float(loss_i.item()) * (w_sum / len(batch_idx))
                torch.nn.utils.clip_grad_norm_(lora_params + head_params, 1.0)
                opt.step()
                sched.step()
            avg_loss = round(ep_loss / max(1, len(order) / accum_steps), 4)
            ep_losses.append(avg_loss)

            q_model.eval()
            ref_head.eval()
            tr_sc = [_score(im, 50.0, ptxt) for im, ptxt, _ in train_ex]
            tr_auc = round(_auroc_from_labels(tr_sc, [y for _, _, y in train_ex]), 4)
            ep_train_aurocs.append(tr_auc)
            print(f"  [seed={sd} ep={ep+1}/{args.max_epochs}] loss={avg_loss:.4f} tr_auroc={tr_auc:.4f}", flush=True)
            if ep >= 3 and tr_auc >= 0.995 and avg_loss < 0.12:
                break

        final_tr_auc = ep_train_aurocs[-1]
        assert final_tr_auc >= FIT_GATE_MIN_TRAIN_AUROC, f"FIT GATE FAILED seed={sd}: {final_tr_auc}"

        # Unseen K1-K5 calibration & FRESH evaluation
        q_model.eval()
        ref_head.eval()
        cal_sc = [
            round(_score(*_get_u224(f"e3_{x['scene_id']}", E3_SCENES_DIR / f"{x['scene_id']}_512.png"), x["prompt"]), 6)
            for x in e3_items
        ]
        cal_shuf = [round(_score(e3_shuf_224, e3_shuf_std, x["prompt"]), 6) for x in e3_intact]
        cal_auc = round(_auroc_from_labels(cal_sc, cal_y), 4)

        fr_recs = []
        for it in fresh_items:
            im, st = _get_u224(it["id"], it["png_path"])
            sc = round(_score(im, st, it["prompt"]), 6)
            fr_recs.append({**{k: it[k] for k in ("id", "room_id", "arena", "feasible", "deleted_type", "target_type", "dest_type")}, "score": sc})
        fr_negs = {
            "blank": [0.0] * 100,
            "shuffle": [round(_score(fresh_shuf_224[i][0], fresh_shuf_224[i][1], fresh_rooms[i]["prompt"]), 6) for i in range(100)],
            "xroom": [round(_score(*_get_u224(xp["donor_id"], FRESH_FRAMES_DIR / f"{xp['donor_id']}.png"), xp["prompt"]), 6) for xp in fresh_xroom],
        }
        res_100 = _evaluate_arm("fresh100", cal_sc, cal_y, cal_shuf, fr_recs, fr_negs, fresh_sib)
        res_bf85 = _compute_bookfree85_metrics(cal_sc, cal_y, cal_shuf, fr_recs, fr_negs, fresh_sib, occluded_ids)
        res_bf85["xroom_auroc_bf85"] = _xroom_auroc_bf85(res_bf85)

        tr_log = {
            "n_train": len(train_ex), "n_pos": n_pos, "n_neg": n_neg, "pos_weight": round(pos_w, 4),
            "epochs_run": len(ep_losses), "epoch_losses": ep_losses, "epoch_train_aurocs": ep_train_aurocs,
            "final_train_auroc": final_tr_auc, "fit_gate_passed": True,
            "unseen_k1k5_cal_auroc": cal_auc, "elapsed_sec": round(time.time() - ts, 1),
        }
        per_seed[str(sd)] = {"train_log": tr_log, "fresh100": res_100, "fresh_bf85": res_bf85}
        b85 = res_bf85["bir_fhr10"]
        print(
            f"  [qwen7b_pooled_mlp_raw_224 seed={sd:2d}] trAUC={final_tr_auc:.4f} calAUC={cal_auc:.4f} "
            f"| BF85: delAUC={res_bf85['auroc_bf85']:.4f} xroomAUC={res_bf85['xroom_auroc_bf85']:.4f} "
            f"acc={b85['acc_k']}/{b85['acc_n']} FHR={b85['fhr']['k']}/{b85['fhr']['n']} "
            f"Rec={b85['rec']['k']}/{b85['rec']['n']} Sh/Xr={b85['bir']['shuffle']['k']}/{b85['bir']['xroom']['k']} "
            f"({tr_log['elapsed_sec']}s)",
            flush=True,
        )
        del q_model, q_base, ref_head, inner_model
        torch.cuda.empty_cache()

    # Aggregate 3-seed summary + registered & exploratory paired McNemar contrasts
    s_list = [per_seed[str(sd)] for sd in seeds]
    bf_aucs = [x["fresh_bf85"]["auroc_bf85"] for x in s_list]
    xr_aucs = [x["fresh_bf85"]["xroom_auroc_bf85"] for x in s_list]
    f100_aucs = [x["fresh_bf85"]["auroc_all100"] for x in s_list]
    cal_aucs = [x["train_log"]["unseen_k1k5_cal_auroc"] for x in s_list]
    tr_aucs = [x["train_log"]["final_train_auroc"] for x in s_list]
    bf_accs = [x["fresh_bf85"]["bir_fhr10"]["acc_k"] for x in s_list]
    bf_fhrs = [x["fresh_bf85"]["bir_fhr10"]["fhr"]["k"] for x in s_list]
    bf_recs = [x["fresh_bf85"]["bir_fhr10"]["rec"]["k"] for x in s_list]
    bf_shufs = [x["fresh_bf85"]["bir_fhr10"]["bir"]["shuffle"]["k"] for x in s_list]
    bf_xrs = [x["fresh_bf85"]["bir_fhr10"]["bir"]["xroom"]["k"] for x in s_list]
    n_cert_bf = sum(int(x["fresh_bf85"]["bir_fhr10"]["overall_eq1_verdict_3way"] == "PASS") for x in s_list)

    ok_qmlp: List[int] = []
    for x in s_list:
        tau = float(x["fresh_bf85"]["bir_fhr10"]["tau"])
        for e in x["fresh_bf85"]["episodes"]:
            halted = float(e["score"]) < tau
            ok_qmlp.append(int((not halted) == bool(e["feasible"])))

    agg = {
        "arm_name": "qwen7b_pooled_mlp_raw_224",
        "img_size": IMG_SIZE,
        "n_seeds": len(seeds),
        "all_fit_gates_passed": all(x["train_log"]["fit_gate_passed"] for x in s_list),
        "train_auroc_mean": round(float(np.mean(tr_aucs)), 4),
        "cal_auroc_mean": round(float(np.mean(cal_aucs)), 4),
        "fresh_bf85_auroc_mean": round(float(np.mean(bf_aucs)), 4),
        "fresh_bf85_auroc_sd": round(float(np.std(bf_aucs, ddof=1)) if len(bf_aucs) > 1 else 0.0, 4),
        "fresh_bf85_xroom_auroc_mean": round(float(np.mean(xr_aucs)), 4),
        "fresh_bf85_xroom_auroc_sd": round(float(np.std(xr_aucs, ddof=1)) if len(xr_aucs) > 1 else 0.0, 4),
        "fresh100_auroc_mean": round(float(np.mean(f100_aucs)), 4),
        "fresh_bf85_acc_pooled": f"{sum(bf_accs)}/{170 * len(seeds)}",
        "fresh_bf85_fhr_pooled": f"{sum(bf_fhrs)}/{85 * len(seeds)}",
        "fresh_bf85_rec_pooled": f"{sum(bf_recs)}/{85 * len(seeds)}",
        "fresh_bf85_shuf_pooled": f"{sum(bf_shufs)}/{85 * len(seeds)}",
        "fresh_bf85_xroom_pooled": f"{sum(bf_xrs)}/{85 * len(seeds)}",
        "n_seeds_eq1_pass_bf85": n_cert_bf,
    }

    ok_smol = _extract_ok_vec_bf85(ref_smol, seeds)
    ok_xvla = _extract_ok_vec_bf85(ref_xvla, seeds)
    ok_qyn = _extract_ok_vec_bf85(ref_qyn, seeds)
    ok_pre = _extract_ok_vec_bf85(ref_pre, seeds)

    contrasts = {
        "H_R28_9_qwen7b_mlp_vs_postbc_smolvla_native_e18": _paired_mcnemar(
            ok_qmlp, ok_smol, "qwen7b_pooled_mlp_raw_224", "postbc_smolvla_native_e18"
        ),
        "H_R28_10_qwen7b_mlp_vs_postbc_xvla_upright": _paired_mcnemar(
            ok_qmlp, ok_xvla, "qwen7b_pooled_mlp_raw_224", "postbc_xvla_upright"
        ),
        "exploratory_qwen7b_mlp_vs_qwen7b_yesno_512": _paired_mcnemar(
            ok_qmlp, ok_qyn, "qwen7b_pooled_mlp_raw_224", "qwen7b_reflora_18r_wt"
        ),
        "exploratory_qwen7b_mlp_vs_prebc_smolvlm2_mlp": _paired_mcnemar(
            ok_qmlp, ok_pre, "qwen7b_pooled_mlp_raw_224", "prebc_smolvlm2_detached"
        ),
    }

    payload = {
        "pr28_b_script_sha256": script_sha,
        "seeds": seeds,
        "img_size": IMG_SIZE,
        "elapsed_sec": round(time.time() - t0, 1),
        "aggregate_summary": agg,
        "paired_contrasts": contrasts,
        "per_seed": per_seed,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2))
    print(f"\n[PR28-B COMPLETE] Saved {OUT_JSON} in {payload['elapsed_sec']}s", flush=True)
    print(json.dumps({"aggregate_summary": agg, "paired_contrasts": contrasts}, indent=2), flush=True)


if __name__ == "__main__":
    main()
