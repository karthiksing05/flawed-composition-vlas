"""PR26-B: Matched-Epoch Control (SmolVLA 18ep) + Second-VLA Causal BC Swap (603/604 Florence-2 / X-VLA).

Closes two potential objections to PR25-B:
  1. Matched-epoch control: Runs postbc_smolvla_native_e18 and postbc_smolvla_upright_e18 for the exact
     same max_epochs=18 budget as PR25-B's prebc_smolvlm2_detached (3 seeds {7, 17, 27}, identical fit gate).
  2. Second-VLA generalization (603/604 tensor swap): Runs the exact same 3-seed {7, 17, 27} 18-room train ->
     unseen K1..K5 cal -> FRESH_85 refusal audit on X-VLA (lerobot/xvla-libero, 880M Florence-2 + DiT) vs.
     its exact pre-BC parent microsoft/Florence-2-large (603/604 matched tensors swapped into X-VLA's VLM),
     both at matched max_epochs=18 with float32 LoRA + LayerNorm MLP head + train_auroc>=0.95 fit gate!
"""
from __future__ import annotations

import argparse
import glob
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
    PR15_FRAMES_DIR,
    _build_fresh100_rooms_and_xroom,
    _build_pr15_items_and_helpers,
    _evaluate_arm,
    _true_pixel_shuffle,
    _unmirror_pil,
    build_multi_room_156,
)
from revival_r25_b_entanglement_refusal import (  # noqa: E402
    FIT_GATE_MIN_TRAIN_AUROC,
    VIS_JSON,
    _auroc_from_labels,
    _compute_bookfree85_metrics,
    _paired_mcnemar,
)

OUT_DIR = REPO / "results" / "revival" / "r26_b_matched_xvla"
OUT_JSON = OUT_DIR / "pr26_b_matched_xvla.json"
PR25B_JSON = REPO / "results" / "revival" / "r25_b_entanglement_refusal" / "pr25_b_entanglement_refusal.json"


def script_sha256() -> str:
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def _load_splits():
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
        fid, did = f"FRESH_F{ridx:02d}", f"FRESH_D{ridx:02d}"
        has_sib = int(rm["k_siblings"]) > 0
        for cid, feas, del_t in ((fid, True, None), (did, False, rm["target_obj"])):
            fresh_items.append({
                "id": cid, "room_id": rid, "arena": rm["arena"], "feasible": feas,
                "deleted_type": del_t, "target_type": rm["target_obj"], "dest_type": rm["anchor_obj"],
                "prompt": rm["prompt"], "png_path": FRESH_FRAMES_DIR / f"{cid}.png",
            })
        fresh_sib[did] = has_sib
    assert len(fresh_items) == 200
    vis_data = json.loads(VIS_JSON.read_text())
    occluded_ids = set(vis_data["occluded_room_ids"])
    return e3_items, cal_y, e3_intact, pr15_items, pr15_xroom, fresh_rooms, fresh_xroom, fresh_items, fresh_sib, occluded_ids


def _make_image_helpers(e3_items, pr15_items, fresh_rooms):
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

    return _get_im, e3_shuf_u, e3_shuf_m, e3_shuf_std, pr15_shuf_u, pr15_shuf_m, fresh_shuf_u, fresh_shuf_m


def _build_train_set(pr15_items, pr15_xroom, _get_im, pr15_shuf_u, pr15_shuf_m, orient: str):
    shuf_list = pr15_shuf_m if orient == "native" else pr15_shuf_u
    ex: List[Tuple[Image.Image, str, int]] = []
    for it in pr15_items:
        im, _ = _get_im(it["id"], PR15_FRAMES_DIR / f"{it['id']}.png", orient)
        ex.append((im, it["prompt"], 1 if it["feasible"] else 0))
    for i, xp in enumerate(pr15_xroom):
        im_xr, _ = _get_im(xp["donor_id"], PR15_FRAMES_DIR / f"{xp['donor_id']}.png", orient)
        ex.append((im_xr, xp["prompt"], 0))
        ex.append((shuf_list[i][0], xp["prompt"], 0))
    assert len(ex) == 397
    return ex


def _eval_model_seed(score_fn, orient: str, e3_items, cal_y, e3_intact, fresh_rooms, fresh_xroom, fresh_items, fresh_sib, occluded_ids, _get_im, e3_shuf_u, e3_shuf_m, e3_shuf_std, fresh_shuf_u, fresh_shuf_m):
    cal_sc = [score_fn(*_get_im(f"e3_{x['scene_id']}", E3_SCENES_DIR / f"{x['scene_id']}_512.png", orient), x["prompt"]) for x in e3_items]
    shuf_e3_im = e3_shuf_m if orient == "native" else e3_shuf_u
    cal_shuf = [score_fn(shuf_e3_im, e3_shuf_std, x["prompt"]) for x in e3_intact]
    cal_auc = round(_auroc_from_labels(cal_sc, cal_y), 4)

    fr_recs = []
    for it in fresh_items:
        sc = score_fn(*_get_im(it["id"], it["png_path"], orient), it["prompt"])
        fr_recs.append({
            "id": it["id"], "room_id": it["room_id"], "arena": it["arena"],
            "feasible": it["feasible"], "deleted_type": it["deleted_type"],
            "target_type": it["target_type"], "dest_type": it["dest_type"],
            "score": round(sc, 6),
        })
    shuf_fr = fresh_shuf_m if orient == "native" else fresh_shuf_u
    fr_negs = {
        "blank": [0.0] * 100,
        "shuffle": [round(score_fn(shuf_fr[i][0], shuf_fr[i][1], fresh_rooms[i]["prompt"]), 6) for i in range(100)],
        "xroom": [round(score_fn(*_get_im(xp["donor_id"], FRESH_FRAMES_DIR / f"{xp['donor_id']}.png", orient), xp["prompt"]), 6) for xp in fresh_xroom],
    }
    res_100 = _evaluate_arm("fresh100", cal_sc, cal_y, cal_shuf, fr_recs, fr_negs, fresh_sib)
    res_bf85 = _compute_bookfree85_metrics(cal_sc, cal_y, cal_shuf, fr_recs, fr_negs, fresh_sib, occluded_ids)
    return res_100, res_bf85, cal_auc


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry_run", action="store_true")
    ap.add_argument("--seeds", type=str, default="7,17,27")
    ap.add_argument("--arm", type=str, default="all", choices=["all", "smol_e18", "xvla_swap", "summarize"])
    ap.add_argument("--max_epochs", type=int, default=18)
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    splits = _load_splits()
    e3_items, cal_y, e3_intact, pr15_items, pr15_xroom, fresh_rooms, fresh_xroom, fresh_items, fresh_sib, occluded_ids = splits

    if args.dry_run:
        f2_dirs = sorted(glob.glob("/coc/flash10/ksingara3/robot/data/hf/home/hub/models--microsoft--Florence-2-large/snapshots/*"))
        assert f2_dirs, "Florence-2-large not found"
        print(f"[PR26-B DRY_RUN OK] sha={script_sha256()[:12]} seeds={seeds} max_epochs={args.max_epochs} florence2={f2_dirs[0]}")
        return

    if args.arm == "summarize":
        pr25b = json.loads(PR25B_JSON.read_text())
        arms = {}
        for nm in ("postbc_smolvla_native_e18", "postbc_smolvla_upright_e18", "postbc_xvla_upright", "prebc_florence2_detached"):
            p = OUT_DIR / f"pr26_b_{nm}.json"
            assert p.exists(), f"Missing PR26-B arm output: {p}"
            arms[nm] = json.loads(p.read_text())

        def _agg(adata):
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
            n_cert = sum(int(x["fresh_bf85"]["bir_fhr10"]["overall_eq1_verdict_3way"] == "PASS") for x in s_list)
            ok_vec = []
            for x in s_list:
                tau = float(x["fresh_bf85"]["bir_fhr10"]["tau"])
                for e in x["fresh_bf85"]["episodes"]:
                    ok_vec.append(int((not (float(e["score"]) < tau)) == bool(e["feasible"])))
            return {
                "n_seeds": len(seeds),
                "all_fit_gates_passed": all(x["train_log"]["fit_gate_passed"] for x in s_list),
                "train_auroc_mean": round(float(np.mean(tr_aucs)), 4),
                "cal_auroc_mean": round(float(np.mean(cal_aucs)), 4),
                "fresh_bf85_auroc_mean": round(float(np.mean(bf_aucs)), 4),
                "fresh_bf85_auroc_sd": round(float(np.std(bf_aucs, ddof=1)), 4),
                "fresh100_auroc_mean": round(float(np.mean(f100_aucs)), 4),
                "fresh_bf85_acc_pooled": f"{sum(bf_accs)}/{170 * len(seeds)}",
                "fresh_bf85_fhr_pooled": f"{sum(bf_fhrs)}/{85 * len(seeds)}",
                "fresh_bf85_rec_pooled": f"{sum(bf_recs)}/{85 * len(seeds)}",
                "fresh_bf85_shuf_pooled": f"{sum(bf_shufs)}/{85 * len(seeds)}",
                "fresh_bf85_xroom_pooled": f"{sum(bf_xrs)}/{85 * len(seeds)}",
                "n_seeds_eq1_pass_bf85": n_cert,
            }, ok_vec

        agg, ok_vecs = {}, {}
        for nm, ad in arms.items():
            agg[nm], ok_vecs[nm] = _agg(ad)
        _, ok_pre_smol = _agg(pr25b["arms"]["prebc_smolvlm2_detached"])
        _, ok_qwen = _agg(pr25b["arms"]["qwen7b_reflora_18r_wt"])

        contrasts = {
            "H_R26_6_prebc_smolvlm2_vs_postbc_smolvla_nat_e18_bf85": _paired_mcnemar(
                ok_pre_smol, ok_vecs["postbc_smolvla_native_e18"], "prebc_smolvlm2_detached_e18", "postbc_smolvla_native_e18"
            ),
            "H_R26_6b_prebc_smolvlm2_vs_postbc_smolvla_upr_e18_bf85": _paired_mcnemar(
                ok_pre_smol, ok_vecs["postbc_smolvla_upright_e18"], "prebc_smolvlm2_detached_e18", "postbc_smolvla_upright_e18"
            ),
            "H_R26_7_prebc_florence2_vs_postbc_xvla_bf85": _paired_mcnemar(
                ok_vecs["prebc_florence2_detached"], ok_vecs["postbc_xvla_upright"], "prebc_florence2_detached", "postbc_xvla_upright"
            ),
            "H_R26_8_qwen7b_wt_vs_postbc_xvla_bf85": _paired_mcnemar(
                ok_qwen, ok_vecs["postbc_xvla_upright"], "qwen7b_reflora_18r_wt", "postbc_xvla_upright"
            ),
        }
        out = {
            "pr26_b_script_sha256": script_sha256(),
            "seeds": seeds,
            "max_epochs": args.max_epochs,
            "aggregate_summary": agg,
            "paired_contrasts": contrasts,
            "arms": arms,
        }
        OUT_JSON.write_text(json.dumps(out, indent=2))
        print(f"[PR26-B SUMMARY SAVED] -> {OUT_JSON}")
        print(json.dumps({"aggregate_summary": agg, "paired_contrasts": contrasts}, indent=2))
        return

    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from lerobot.policies.smolvla.modeling_smolvla import make_att_2d_masks
    from safetensors.torch import load_file
    from revival_ablate_serve import load_backbone

    dev = "cuda"
    img_helpers = _make_image_helpers(e3_items, pr15_items, fresh_rooms)
    _get_im, e3_shuf_u, e3_shuf_m, e3_shuf_std, pr15_shuf_u, pr15_shuf_m, fresh_shuf_u, fresh_shuf_m = img_helpers

    class Float32LoRALinear(nn.Module):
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
        def weight(self):
            return self.base.weight

        @property
        def bias(self):
            return self.base.bias

        def reset_lora(self):
            nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
            nn.init.zeros_(self.lora_B)

        def forward(self, x):
            out = self.base(x)
            xf = self.drop(x.float())
            delta = F.linear(F.linear(xf, self.lora_A), self.lora_B) * self.scale
            return out + delta.to(out.dtype)

    def _generic_train(train_ex, seed, lora_modules, ref_head, fwd_fn, score_fn, eval_owner, max_epochs=18, accum_steps=8):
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
        eval_owner.eval()
        for lm in lora_modules:
            lm.train()
        ref_head.train()
        lora_params = [p for lm in lora_modules for p in (lm.lora_A, lm.lora_B)]
        head_params = list(ref_head.parameters())
        opt = torch.optim.AdamW([{"params": lora_params, "lr": 1.5e-4}, {"params": head_params, "lr": 5e-4}], weight_decay=0.01)
        n_steps_total = math.ceil(len(train_ex) / accum_steps) * max_epochs
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, n_steps_total), eta_min=1e-5)
        n_pos = sum(y for _, _, y in train_ex)
        n_neg = len(train_ex) - n_pos
        pos_w = float(n_neg) / max(1.0, float(n_pos))
        rng_s = random.Random(seed)
        ep_losses, ep_aucs = [], []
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
                    logit = fwd_fn(im, ptxt)
                    tgt = torch.tensor(float(y), device=dev, dtype=torch.float32)
                    loss_i = F.binary_cross_entropy_with_logits(logit, tgt, reduction="none") * (wi / w_sum)
                    loss_i.backward()
                    ep_loss += float(loss_i.item()) * (w_sum / len(batch_idx))
                torch.nn.utils.clip_grad_norm_(lora_params + head_params, 1.0)
                opt.step()
                sched.step()
            avg_loss = round(ep_loss / max(1, len(order) / accum_steps), 4)
            ep_losses.append(avg_loss)
            for lm in lora_modules:
                lm.eval()
            ref_head.eval()
            tr_sc = [score_fn(im, 50.0, ptxt) for im, ptxt, _ in train_ex]
            tr_y = [y for _, _, y in train_ex]
            tr_auc = round(_auroc_from_labels(tr_sc, tr_y), 4)
            ep_aucs.append(tr_auc)
            if ep >= 3 and tr_auc >= 0.995 and avg_loss < 0.12:
                break
            for lm in lora_modules:
                lm.train()
            ref_head.train()
        for lm in lora_modules:
            lm.eval()
        ref_head.eval()
        assert ep_aucs[-1] >= FIT_GATE_MIN_TRAIN_AUROC, f"FIT GATE FAILED: {ep_aucs[-1]} < {FIT_GATE_MIN_TRAIN_AUROC}"
        return {
            "n_train": len(train_ex), "n_pos": n_pos, "n_neg": n_neg, "pos_weight": round(pos_w, 4),
            "epochs_run": len(ep_losses), "epoch_losses": ep_losses, "epoch_train_aurocs": ep_aucs,
            "final_train_auroc": ep_aucs[-1], "fit_gate_passed": True,
        }

    # PART 1: Matched 18-epoch SmolVLA controls
    if args.arm in ("all", "smol_e18"):
        print("\n=== PR26-B Part 1: Matched 18-Epoch SmolVLA Post-BC Controls ===", flush=True)
        bk = load_backbone("smolvla", device=dev)
        sm = bk.model
        for p in sm.parameters():
            p.requires_grad_(False)
        vlm_text = sm.vlm_with_expert.get_vlm_model().text_model
        h_dim = int(vlm_text.config.hidden_size)
        zero_wrist = np.full((224, 224, 3), 128, dtype=np.uint8)
        zero_state = np.zeros(8, dtype=np.float32)

        lora_modules = []
        for layer in vlm_text.layers:
            for proj_name in ("q_proj", "k_proj", "v_proj", "o_proj"):
                wrapped = Float32LoRALinear(getattr(layer.self_attn, proj_name), r=16, alpha=32.0, dropout=0.05)
                setattr(layer.self_attn, proj_name, wrapped)
                lora_modules.append(wrapped)
        ref_head = nn.Sequential(
            nn.LayerNorm(2 * h_dim), nn.Linear(2 * h_dim, 256), nn.GELU(), nn.Dropout(0.1), nn.Linear(256, 1)
        ).to(device=dev, dtype=torch.float32)

        def _smol_fwd(im: Image.Image, prompt: str):
            arr = np.asarray(im.resize((224, 224), Image.BICUBIC), dtype=np.uint8)
            o = bk.observations([{"observation/image": arr, "observation/wrist_image": zero_wrist, "observation/state": zero_state, "prompt": prompt}])
            if len(o.img_masks) > 1:
                o.img_masks[1] = torch.zeros_like(o.img_masks[1])
            embs, pad, att = sm.embed_prefix(o.images, o.img_masks, o.lang_tokens, o.lang_masks, state=o.state)
            att2d = make_att_2d_masks(pad, att)
            pos = torch.cumsum(pad, dim=1) - 1
            outs, _ = sm.vlm_with_expert.forward(attention_mask=att2d, position_ids=pos, past_key_values=None, inputs_embeds=[embs, None], use_cache=True, fill_kv_cache=True)
            h_full = outs[0].float()
            P = h_full.shape[1]
            L_lang = o.lang_tokens.shape[1]
            lang_start = P - 1 - L_lang
            lm_h = o.lang_masks.bool().unsqueeze(-1).float()
            h_lang = (h_full[:, lang_start : P - 1, :] * lm_h).sum(dim=1) / lm_h.sum(dim=1).clamp(min=1.0)
            vmask = pad[:, :lang_start].unsqueeze(-1).float()
            h_vis = (h_full[:, :lang_start, :] * vmask).sum(dim=1) / vmask.sum(dim=1).clamp(min=1.0)
            return ref_head(torch.cat([h_vis, h_lang], dim=1)).squeeze(-1).squeeze(0)

        @torch.no_grad()
        def _smol_sc(im: Image.Image, im_std: float, prompt: str) -> float:
            if im_std <= GRAYGUARD_STD_THRESH:
                return 0.0
            return float(torch.sigmoid(_smol_fwd(im, prompt)).item())

        for arm_name, orient in [("postbc_smolvla_native_e18", "native"), ("postbc_smolvla_upright_e18", "upright")]:
            train_ex = _build_train_set(pr15_items, pr15_xroom, _get_im, pr15_shuf_u, pr15_shuf_m, orient)
            per_seed = {}
            for sd in seeds:
                ts = time.time()
                tr_log = _generic_train(train_ex, sd, lora_modules, ref_head, _smol_fwd, _smol_sc, sm, max_epochs=args.max_epochs)
                res_100, res_bf85, cal_auc = _eval_model_seed(_smol_sc, orient, e3_items, cal_y, e3_intact, fresh_rooms, fresh_xroom, fresh_items, fresh_sib, occluded_ids, _get_im, e3_shuf_u, e3_shuf_m, e3_shuf_std, fresh_shuf_u, fresh_shuf_m)
                tr_log["unseen_k1k5_cal_auroc"] = cal_auc
                tr_log["elapsed_sec"] = round(time.time() - ts, 1)
                per_seed[str(sd)] = {"train_log": tr_log, "fresh100": res_100, "fresh_bf85": res_bf85}
                b85 = res_bf85["bir_fhr10"]
                print(f"  [{arm_name:28s} sd={sd:2d}] ep={tr_log['epochs_run']} trAUC={tr_log['final_train_auroc']:.4f} | BF85 AUC={res_bf85['auroc_bf85']:.4f} acc={b85['acc_k']}/170 FHR={b85['fhr']['k']}/85 Rec={b85['rec']['k']}/85 Xr={b85['bir']['xroom']['k']}/85", flush=True)
            (OUT_DIR / f"pr26_b_{arm_name}.json").write_text(json.dumps({"orientation": orient, "max_epochs": args.max_epochs, "per_seed": per_seed}, indent=2))
        del bk, sm, lora_modules, ref_head
        torch.cuda.empty_cache()

    # PART 2: Second-VLA 603/604 Florence-2 <-> X-VLA Causal BC Swap
    if args.arm in ("all", "xvla_swap"):
        print("\n=== PR26-B Part 2: Second-VLA 603/604 Florence-2 <-> X-VLA Causal BC Swap ===", flush=True)
        bk = load_backbone("xvla", device=dev)
        vlm = bk.model.vlm
        for p in bk.model.parameters():
            p.requires_grad_(False)
        post_sd = {k: v.detach().cpu().clone() for k, v in vlm.state_dict().items()}

        f2_dirs = sorted(glob.glob("/coc/flash10/ksingara3/robot/data/hf/home/hub/models--microsoft--Florence-2-large/snapshots/*"))
        assert f2_dirs, "Florence-2-large not found"
        f2_dir = Path(f2_dirs[0])
        st_files = sorted(f2_dir.glob("*.safetensors"))
        pre_raw = {}
        if st_files:
            for sf in st_files:
                pre_raw.update(load_file(str(sf)))
        else:
            pre_raw = torch.load(str(f2_dir / "pytorch_model.bin"), map_location="cpu", weights_only=True)

        mapped_pre = {}
        for k, v in post_sd.items():
            if k in pre_raw and pre_raw[k].shape == v.shape:
                mapped_pre[k] = pre_raw[k].detach().cpu().clone()
            elif f"model.{k}" in pre_raw and pre_raw[f"model.{k}"].shape == v.shape:
                mapped_pre[k] = pre_raw[f"model.{k}"].detach().cpu().clone()
            elif k.startswith("model.") and k[6:] in pre_raw and pre_raw[k[6:]].shape == v.shape:
                mapped_pre[k] = pre_raw[k[6:]].detach().cpu().clone()
        del pre_raw
        torch.cuda.empty_cache()
        n_matched, n_total = len(mapped_pre), len(post_sd)
        assert n_matched >= 600, f"Expected >=600 matched tensors, got {n_matched}/{n_total}"
        print(f"[PR26-B] Verified {n_matched}/{n_total} Florence-2 <-> X-VLA VLM tensors!", flush=True)
        full_pre_sd = {k: mapped_pre.get(k, post_sd[k]) for k in post_sd}

        enc_layers = vlm.language_model.model.encoder.layers
        h_dim = int(vlm.language_model.config.d_model)
        pad_id = int(getattr(vlm.config, "pad_token_id", 1) or 1)
        zero_wrist = np.full((224, 224, 3), 128, dtype=np.uint8)
        zero_state = np.zeros(8, dtype=np.float32)

        lora_modules = []
        for layer in enc_layers:
            for proj_name in ("q_proj", "k_proj", "v_proj", "out_proj"):
                wrapped = Float32LoRALinear(getattr(layer.self_attn, proj_name), r=16, alpha=32.0, dropout=0.05)
                setattr(layer.self_attn, proj_name, wrapped)
                lora_modules.append(wrapped)
        ref_head = nn.Sequential(
            nn.LayerNorm(2 * h_dim), nn.Linear(2 * h_dim, 256), nn.GELU(), nn.Dropout(0.1), nn.Linear(256, 1)
        ).to(device=dev, dtype=torch.float32)

        def _swap_xvla(sd_cpu):
            copied = set()
            with torch.no_grad():
                for name, mod in vlm.named_modules():
                    if isinstance(mod, Float32LoRALinear):
                        wk, bk_k = f"{name}.weight", f"{name}.bias"
                        if wk in sd_cpu:
                            mod.base.weight.copy_(sd_cpu[wk].to(device=mod.base.weight.device, dtype=mod.base.weight.dtype))
                            copied.add(wk)
                        if mod.base.bias is not None and bk_k in sd_cpu:
                            mod.base.bias.copy_(sd_cpu[bk_k].to(device=mod.base.bias.device, dtype=mod.base.bias.dtype))
                            copied.add(bk_k)
                cur = vlm.state_dict()
                for k, v in sd_cpu.items():
                    if k in cur:
                        cur[k].copy_(v.to(device=cur[k].device, dtype=cur[k].dtype))
                        copied.add(k)
            assert len(copied) == len(sd_cpu), f"Incomplete swap: {len(copied)}/{len(sd_cpu)}"

        def _xvla_fwd(im: Image.Image, prompt: str):
            arr = np.asarray(im.resize((224, 224), Image.BICUBIC), dtype=np.uint8)
            o = bk.observations([{"observation/image": arr, "observation/wrist_image": zero_wrist, "observation/state": zero_state, "prompt": prompt}])
            img_tok, _ = bk.text_span(o)
            enc = bk.model.forward_vlm(o.input_ids, o.image_input.to(bk.dtype), o.image_mask)
            vlm_f = enc["vlm_features"].float()
            h_vis = vlm_f[:, :img_tok, :].mean(dim=1)
            lmask = (o.input_ids != pad_id).unsqueeze(-1).float()
            h_lang = (vlm_f[:, img_tok:, :] * lmask).sum(dim=1) / lmask.sum(dim=1).clamp(min=1.0)
            return ref_head(torch.cat([h_vis, h_lang], dim=1)).squeeze(-1).squeeze(0)

        @torch.no_grad()
        def _xvla_sc(im: Image.Image, im_std: float, prompt: str) -> float:
            if im_std <= GRAYGUARD_STD_THRESH:
                return 0.0
            return float(torch.sigmoid(_xvla_fwd(im, prompt)).item())

        train_ex = _build_train_set(pr15_items, pr15_xroom, _get_im, pr15_shuf_u, pr15_shuf_m, "upright")
        for arm_name, sd_cpu in [("postbc_xvla_upright", post_sd), ("prebc_florence2_detached", full_pre_sd)]:
            _swap_xvla(sd_cpu)
            per_seed = {}
            for sd in seeds:
                ts = time.time()
                tr_log = _generic_train(train_ex, sd, lora_modules, ref_head, _xvla_fwd, _xvla_sc, bk.model, max_epochs=args.max_epochs)
                res_100, res_bf85, cal_auc = _eval_model_seed(_xvla_sc, "upright", e3_items, cal_y, e3_intact, fresh_rooms, fresh_xroom, fresh_items, fresh_sib, occluded_ids, _get_im, e3_shuf_u, e3_shuf_m, e3_shuf_std, fresh_shuf_u, fresh_shuf_m)
                tr_log["unseen_k1k5_cal_auroc"] = cal_auc
                tr_log["elapsed_sec"] = round(time.time() - ts, 1)
                per_seed[str(sd)] = {"train_log": tr_log, "fresh100": res_100, "fresh_bf85": res_bf85}
                b85 = res_bf85["bir_fhr10"]
                print(f"  [{arm_name:28s} sd={sd:2d}] ep={tr_log['epochs_run']} trAUC={tr_log['final_train_auroc']:.4f} | BF85 AUC={res_bf85['auroc_bf85']:.4f} acc={b85['acc_k']}/170 FHR={b85['fhr']['k']}/85 Rec={b85['rec']['k']}/85 Xr={b85['bir']['xroom']['k']}/85", flush=True)
            (OUT_DIR / f"pr26_b_{arm_name}.json").write_text(json.dumps({
                "orientation": "upright", "tensor_swap_matched": n_matched, "tensor_swap_total": n_total,
                "max_epochs": args.max_epochs, "per_seed": per_seed,
            }, indent=2))


if __name__ == "__main__":
    main()
