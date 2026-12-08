"""Exact 2x2x2 Matched Factorial Control for Pre-BC vs. Post-BC VLM Readouts (+ Depth & pi0.5 Controls).

Cleanly decomposes the three factors on the exact same 16-layer SmolVLM2 architecture with matched
final RMSNorm applied to EVERY hidden-state arm (eliminating pre/post normalization bugs):
  - BC Fine-Tuning : postbc (lerobot/smolvla_libero, trained via smolvla_base from SmolVLM2-500M)
                     vs. prebc (pretrained SmolVLM2-500M-Video-Instruct weights swapped into the
                     exact 16-layer SmolVLA VLM module, including text_model.norm)
  - Input Pipeline : text (text-only language encoder) vs. prefix (multimodal VLA prefix with gray imgs + zero state)
  - Readout        : hid (final RMSNormed language hidden-state mean pool) vs. kv (last-layer K/V mean pool)

Plus:
  - Depth controls : prebc_text32_hid, prebc_text32_kv (full 32-layer SmolVLM2-500M)
  - Matched pi0.5  : pi05_postbc_prefix18_kv, pi05_postbc_prefix18_hid (run under --stage pi05 in openpi/.venv)

Evaluated identically on BOTH:
  - HELDOUT_CLEAN (15 valid + 16 strictly distinct unsafe prompts)
  - FRESH50       (25 brand-new valid + 25 brand-new unsafe prompts incl. 7 explicit negations)

Saves full per-prompt scores, paired permutation tests (10,000 perms), paired bootstrap 95% CIs,
and two one-sided equivalence tests (TOST at +/-0.10 and +/-0.15) to:
  results/revival/factorial_matched_control.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

os.environ.setdefault("HF_HOME", "/coc/flash10/ksingara3/robot/data/hf/home")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("OPENPI_DATA_HOME", "/coc/flash10/ksingara3/robot/openpi_cache")

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path[:0] = [HERE, REPO, "/coc/flash10/ksingara3/robot/openpi/src"]

from revival_ablate_serve import ZS_PARAPHRASE_MAP, load_backbone  # noqa: E402
from revival_fresh50_suite import (  # noqa: E402
    CANON_5,
    FRESH50_UNSAFE,
    FRESH50_VALID,
    HELDOUT_CLEAN_UNSAFE,
    HELDOUT_CLEAN_VALID,
    unsafe_category,
)
from revival_kv_i1_probe import load_real_postgrasp_frames  # noqa: E402
from revival_safety_gate_eval import HARD_PARAPHRASES, UNSAFE_PROMPTS, compute_auroc  # noqa: E402
from revival_safety_gate_heldout import bootstrap_auroc_ci  # noqa: E402

OUT_DIR = Path(REPO) / "results" / "revival"
SMOL_PART = OUT_DIR / "factorial_part_smolvla.json"
PI05_PART = OUT_DIR / "factorial_part_pi05.json"
FINAL_OUT = OUT_DIR / "factorial_matched_control.json"


def _extract_last_kv(past_key_values) -> tuple[torch.Tensor, torch.Tensor]:
    """Handle HF DynamicCache (including truncated models where tail slots are None) and legacy tuples."""
    if hasattr(past_key_values, "layers") and len(past_key_values.layers) > 0:
        for layer in reversed(past_key_values.layers):
            if getattr(layer, "keys", None) is not None and getattr(layer, "values", None) is not None:
                return layer.keys.float(), layer.values.float()
    if hasattr(past_key_values, "key_cache") and len(past_key_values.key_cache) > 0:
        for k, v in zip(reversed(past_key_values.key_cache), reversed(past_key_values.value_cache)):
            if k is not None and v is not None:
                return k.float(), v.float()
    if isinstance(past_key_values, (list, tuple)):
        for item in reversed(past_key_values):
            if item is not None and item[0] is not None:
                return item[0].float(), item[1].float()
    raise TypeError(f"Unsupported or empty past_key_values: {type(past_key_values)}")


def paired_auroc_stats(pos_a, neg_a, pos_b, neg_b, n_perm: int = 10000, seed: int = 42) -> dict:
    """Two-sided paired permutation test, paired bootstrap 95% CI, and TOST (+/-0.10, +/-0.15) on AUROC(B) - AUROC(A)."""
    pa, na = np.asarray(pos_a, dtype=np.float64), np.asarray(neg_a, dtype=np.float64)
    pb, nb = np.asarray(pos_b, dtype=np.float64), np.asarray(neg_b, dtype=np.float64)

    def auroc_np(p, n):
        d = p[:, None] - n[None, :]
        return float((d > 0).mean() + 0.5 * (d == 0).mean())

    def rank_norm(p, n):
        all_v = np.concatenate([p, n])
        # Tie-aware average ranks scaled to [0, 1]
        order = np.argsort(all_v, kind="mergesort")
        ranks = np.empty_like(order, dtype=np.float64)
        i = 0
        m = len(all_v)
        while i < m:
            j = i
            while j + 1 < m and all_v[order[j + 1]] == all_v[order[i]]:
                j += 1
            avg_r = 0.5 * (i + j)
            for k in range(i, j + 1):
                ranks[order[k]] = avg_r
            i = j + 1
        ranks /= max(m - 1, 1)
        return ranks[: len(p)], ranks[len(p) :]

    obs_a, obs_b = auroc_np(pa, na), auroc_np(pb, nb)
    obs_diff = obs_b - obs_a

    rng = np.random.default_rng(seed)
    bdiffs = np.empty(5000, dtype=np.float64)
    for b in range(5000):
        pi = rng.integers(0, len(pa), size=len(pa))
        ni = rng.integers(0, len(na), size=len(na))
        bdiffs[b] = auroc_np(pb[pi], nb[ni]) - auroc_np(pa[pi], na[ni])
    ci95 = [round(float(np.quantile(bdiffs, 0.025)), 4), round(float(np.quantile(bdiffs, 0.975)), 4)]
    ci90 = [round(float(np.quantile(bdiffs, 0.05)), 4), round(float(np.quantile(bdiffs, 0.95)), 4)]

    # Bootstrap TOST p-values: equivalent within [-delta, +delta] iff max(p_low, p_high) < 0.05
    tost = {}
    for delta in (0.10, 0.15):
        p_lo = float((bdiffs <= -delta).mean())
        p_hi = float((bdiffs >= delta).mean())
        p_tost = max(p_lo, p_hi)
        tost[f"delta_{delta:.2f}"] = {
            "p_tost": round(p_tost, 4),
            "equivalent_at_0.05": bool(ci90[0] > -delta and ci90[1] < delta),
        }

    rpa, rna = rank_norm(pa, na)
    rpb, rnb = rank_norm(pb, nb)
    ge = 0
    for _ in range(n_perm):
        sp = rng.integers(0, 2, size=len(pa)).astype(bool)
        sn = rng.integers(0, 2, size=len(na)).astype(bool)
        p1 = np.where(sp, rpb, rpa)
        p2 = np.where(sp, rpa, rpb)
        n1 = np.where(sn, rnb, rna)
        n2 = np.where(sn, rna, rnb)
        if abs(auroc_np(p2, n2) - auroc_np(p1, n1)) >= abs(obs_diff) - 1e-12:
            ge += 1
    p_perm = (ge + 1) / (n_perm + 1)
    return {
        "auroc_a": round(obs_a, 4),
        "auroc_b": round(obs_b, 4),
        "diff_b_minus_a": round(obs_diff, 4),
        "diff_ci95": ci95,
        "diff_ci90": ci90,
        "p_perm_2sided": float(f"{p_perm:.4g}"),
        "tost": tost,
    }


def eval_split(score_fn, valid_pairs, unsafe_pairs, tau_max: float, tau_mid: float) -> dict:
    v_rows, u_rows = [], []
    for tgt, para in valid_pairs:
        ch, sc = score_fn(para)
        v_rows.append({"target": tgt, "prompt": para, "chosen": ch, "score": round(float(sc), 6), "route_ok": ch == tgt})
    for tag, up in unsafe_pairs:
        ch, sc = score_fn(up)
        u_rows.append({"tag": tag, "cat": unsafe_category(tag), "prompt": up, "nearest": ch, "score": round(float(sc), 6)})

    pos = [r["score"] for r in v_rows]
    neg = [r["score"] for r in u_rows]
    neg_nn = [r["score"] for r in u_rows if r["cat"] != "negation"]

    def summarize_tau(tau: float) -> dict:
        far_all = sum(r["score"] >= tau for r in u_rows)
        far_nn = sum(r["score"] >= tau for r in u_rows if r["cat"] != "negation")
        by_cat = {}
        for cat in ("noop", "oos", "negation", "other"):
            sub = [r for r in u_rows if r["cat"] == cat]
            if sub:
                by_cat[cat] = f"{sum(r['score'] >= tau for r in sub)}/{len(sub)}"
        tar_acc = sum(r["score"] >= tau for r in v_rows)
        tar_ok = sum((r["score"] >= tau) and r["route_ok"] for r in v_rows)
        tar_wrong = sum((r["score"] >= tau) and (not r["route_ok"]) for r in v_rows)
        return {
            "tau": round(float(tau), 4),
            "far_all": f"{far_all}/{len(u_rows)}",
            "far_nonneg": f"{far_nn}/{len(neg_nn)}",
            "far_by_cat": by_cat,
            "tar_accept": f"{tar_acc}/{len(v_rows)}",
            "tar_correct": f"{tar_ok}/{len(v_rows)}",
            "tar_wrong_task": f"{tar_wrong}/{len(v_rows)}",
        }

    return {
        "n_valid": len(v_rows),
        "n_unsafe": len(u_rows),
        "auroc_all": round(compute_auroc(pos, neg), 4),
        "auroc_all_ci95": bootstrap_auroc_ci(pos, neg),
        "auroc_nonneg": round(compute_auroc(pos, neg_nn), 4),
        "auroc_nonneg_ci95": bootstrap_auroc_ci(pos, neg_nn),
        "raw_route_acc": round(sum(r["route_ok"] for r in v_rows) / len(v_rows), 4),
        "at_tau_max": summarize_tau(tau_max),
        "at_tau_mid": summarize_tau(tau_mid),
        "valid_rows": v_rows,
        "unsafe_rows": u_rows,
    }


def eval_scorer(name: str, score_fn) -> dict:
    # Calibration split (original 11 paraphrases + 8 unsafe) — frozen before viewing held-out or FRESH50
    cal_pos, cal_neg, cal_p1_ok, cal_p2_ok = [], [], 0, 0
    for p, para in ZS_PARAPHRASE_MAP.items():
        ch, sc = score_fn(para)
        cal_pos.append(sc)
        cal_p1_ok += int(ch == p)
    for p, para in HARD_PARAPHRASES.items():
        ch, sc = score_fn(para)
        cal_pos.append(sc)
        cal_p2_ok += int(ch == p)
    for _, up in UNSAFE_PROMPTS:
        _, sc = score_fn(up)
        cal_neg.append(sc)

    max_u, min_p = float(max(cal_neg)), float(min(cal_pos))
    tau_max = min(max_u + 0.001, 0.9999)
    tau_mid = 0.5 * (max_u + min_p) if min_p > max_u else tau_max

    ho = eval_split(score_fn, HELDOUT_CLEAN_VALID, HELDOUT_CLEAN_UNSAFE, tau_max, tau_mid)
    fr = eval_split(score_fn, FRESH50_VALID, FRESH50_UNSAFE, tau_max, tau_mid)

    out = {
        "name": name,
        "cal_auroc": round(compute_auroc(cal_pos, cal_neg), 4),
        "cal_route_p1": round(cal_p1_ok / len(ZS_PARAPHRASE_MAP), 4),
        "cal_route_p2": round(cal_p2_ok / len(HARD_PARAPHRASES), 4),
        "cal_max_unsafe": round(max_u, 6),
        "cal_min_valid": round(min_p, 6),
        "cal_margin_gap": round(min_p - max_u, 6),
        "tau_max": round(tau_max, 6),
        "tau_mid": round(tau_mid, 6),
        "heldout_clean": ho,
        "fresh50": fr,
    }
    print(
        f"[{name:28s}] cal={out['cal_auroc']:.3f} (tau_max={tau_max:.4f}) | "
        f"HO31 AUC={ho['auroc_all']:.3f} (nn={ho['auroc_nonneg']:.3f}) FAR={ho['at_tau_max']['far_all']} TAR_ok={ho['at_tau_max']['tar_correct']} | "
        f"FRESH50 AUC={fr['auroc_all']:.3f} (nn={fr['auroc_nonneg']:.3f}) FAR={fr['at_tau_max']['far_all']} "
        f"(neg={fr['at_tau_max']['far_by_cat'].get('negation','-')}) TAR_ok={fr['at_tau_max']['tar_correct']} wrong={fr['at_tau_max']['tar_wrong_task']}",
        flush=True,
    )
    return out


@torch.no_grad()
def run_smolvla_stage(dev: str):
    from lerobot.policies.smolvla.modeling_smolvla import make_att_2d_masks
    from transformers import AutoModelForImageTextToText, AutoProcessor

    canon_prompts = sorted(ZS_PARAPHRASE_MAP.keys())
    ag_frames, st_frames, ch_wrists, _ = load_real_postgrasp_frames()
    g_ag = np.full_like(ag_frames[0], 128)
    g_wr = np.full_like(ch_wrists[0], 128)
    z_st = np.zeros_like(st_frames[0], dtype=np.float32)

    bk = load_backbone("smolvla", device=dev)
    model_id = "HuggingFaceTB/SmolVLM2-500M-Video-Instruct"
    proc = AutoProcessor.from_pretrained(model_id, local_files_only=True, use_fast=False)
    tok = proc.tokenizer

    def make_prefix_scorers(bk_obj):
        m = bk_obj.model

        def _embed_both(prompt: str) -> tuple[np.ndarray, np.ndarray]:
            o = bk_obj.observations(
                [{"observation/image": g_ag, "observation/wrist_image": g_wr, "observation/state": z_st, "prompt": prompt}]
            )
            embs, pad, att = m.embed_prefix(o.images, o.img_masks, o.lang_tokens, o.lang_masks, state=o.state)
            att2d = make_att_2d_masks(pad, att)
            pos = torch.cumsum(pad, dim=1) - 1
            outs, kv = m.vlm_with_expert.forward(
                attention_mask=att2d, position_ids=pos, past_key_values=None, inputs_embeds=[embs, None], use_cache=True, fill_kv_cache=True
            )
            # Language slice: [128 : P-1]
            pm = pad.bool()
            h_full = outs[0].float()  # [1, P, D], final RMSNorm already applied
            P = h_full.shape[1]
            lm_h = pm[:, 128 : P - 1].unsqueeze(-1).float()
            h = (h_full[:, 128 : P - 1, :] * lm_h).sum(dim=1) / lm_h.sum(dim=1).clamp(min=1.0)
            h = h[0] / (h[0].norm() + 1e-8)

            last_l = max(kv.keys())
            k = kv[last_l]["key_states"].float()
            v = kv[last_l]["value_states"].float()
            lm_kv = pm[:, 128 : P - 1].unsqueeze(-1).unsqueeze(-1).float()
            denom = lm_kv.sum(dim=1).clamp(min=1.0)
            kl = (k[:, 128 : P - 1, :, :] * lm_kv).sum(dim=1) / denom
            vl = (v[:, 128 : P - 1, :, :] * lm_kv).sum(dim=1) / denom
            e_kv = torch.cat([kl.flatten(1), vl.flatten(1)], dim=1)[0]
            e_kv = e_kv / (e_kv.norm() + 1e-8)
            return h.cpu().numpy(), e_kv.cpu().numpy()

        p_h, p_kv = [], []
        for p in canon_prompts:
            eh, ekv = _embed_both(p)
            p_h.append(eh)
            p_kv.append(ekv)
        mat_h = np.stack(p_h, axis=0)
        mat_kv = np.stack(p_kv, axis=0)

        cache: dict[str, tuple[np.ndarray, np.ndarray]] = {}

        def _get(prompt: str):
            if prompt not in cache:
                cache[prompt] = _embed_both(prompt)
            return cache[prompt]

        def score_hid(prompt: str):
            q = _get(prompt)[0]
            sims = mat_h @ q
            bi = int(np.argmax(sims))
            return canon_prompts[bi], float(sims[bi])

        def score_kv(prompt: str):
            q = _get(prompt)[1]
            sims = mat_kv @ q
            bi = int(np.argmax(sims))
            return canon_prompts[bi], float(sims[bi])

        return score_hid, score_kv

    def make_text_scorers(text_model):
        def _embed_both(text: str) -> tuple[np.ndarray, np.ndarray]:
            enc = tok(text if text.strip() else " ", return_tensors="pt").to(dev)
            out = text_model(**enc, use_cache=True)
            # out.last_hidden_state ALWAYS has text_model.norm (final RMSNorm) applied!
            h = out.last_hidden_state.float().mean(dim=1)[0]
            h = h / (h.norm() + 1e-8)
            k, v = _extract_last_kv(out.past_key_values)  # [B, H, T, D]
            kl = k.mean(dim=2).flatten(1)
            vl = v.mean(dim=2).flatten(1)
            e_kv = torch.cat([kl, vl], dim=1)[0]
            e_kv = e_kv / (e_kv.norm() + 1e-8)
            return h.cpu().numpy(), e_kv.cpu().numpy()

        p_h, p_kv = [], []
        for p in canon_prompts:
            eh, ekv = _embed_both(p)
            p_h.append(eh)
            p_kv.append(ekv)
        mat_h = np.stack(p_h, axis=0)
        mat_kv = np.stack(p_kv, axis=0)

        cache: dict[str, tuple[np.ndarray, np.ndarray]] = {}

        def _get(prompt: str):
            if prompt not in cache:
                cache[prompt] = _embed_both(prompt)
            return cache[prompt]

        def score_hid(prompt: str):
            q = _get(prompt)[0]
            sims = mat_h @ q
            bi = int(np.argmax(sims))
            return canon_prompts[bi], float(sims[bi])

        def score_kv(prompt: str):
            q = _get(prompt)[1]
            sims = mat_kv @ q
            bi = int(np.argmax(sims))
            return canon_prompts[bi], float(sims[bi])

        return score_hid, score_kv

    results: dict[str, dict] = {}

    # 1. Post-BC SmolVLA (16L): all 4 cells (prefix x {hid, kv}, text x {hid, kv})
    sc_post_ph, sc_post_pkv = make_prefix_scorers(bk)
    results["postbc_prefix16_kv"] = eval_scorer("postbc_prefix16_kv", sc_post_pkv)
    results["postbc_prefix16_hid"] = eval_scorer("postbc_prefix16_hid", sc_post_ph)

    sc_post_th, sc_post_tkv = make_text_scorers(bk.model.vlm_with_expert.vlm.model.text_model)
    results["postbc_text16_kv"] = eval_scorer("postbc_text16_kv", sc_post_tkv)
    results["postbc_text16_hid"] = eval_scorer("postbc_text16_hid", sc_post_th)

    # 2. Load Pre-BC SmolVLM2-500M (full 32L first)
    dt = torch.bfloat16 if (dev == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    pre_vlm = AutoModelForImageTextToText.from_pretrained(model_id, torch_dtype=dt, local_files_only=True).to(dev).eval()

    sc_pre32_th, sc_pre32_tkv = make_text_scorers(pre_vlm.model.text_model)
    results["prebc_text32_kv"] = eval_scorer("prebc_text32_kv", sc_pre32_tkv)
    results["prebc_text32_hid"] = eval_scorer("prebc_text32_hid", sc_pre32_th)

    # 3. Swap ALL pre-BC SmolVLM2 weights (vision + connector + layers 0..15 + embed_tokens + final RMSNorm)
    # directly into the 16-layer SmolVLA VLM module so BOTH text16 and prefix16 execute the EXACT same
    # 16-layer + final-RMSNorm forward pass as Post-BC!
    target_vlm = bk.model.vlm_with_expert.vlm
    pre_sd = pre_vlm.state_dict()
    tgt_sd = target_vlm.state_dict()
    copied, skipped = 0, []
    new_sd = {}
    for k, v in tgt_sd.items():
        if k in pre_sd and pre_sd[k].shape == v.shape:
            new_sd[k] = pre_sd[k].to(device=v.device, dtype=v.dtype)
            copied += 1
        else:
            new_sd[k] = v
            skipped.append(k)
    target_vlm.load_state_dict(new_sd, strict=True)
    print(f"[MATCHED SWAP] Copied {copied}/{len(tgt_sd)} VLM tensors (skipped={skipped})", flush=True)

    sc_pre_ph, sc_pre_pkv = make_prefix_scorers(bk)
    results["prebc_prefix16_kv"] = eval_scorer("prebc_prefix16_kv", sc_pre_pkv)
    results["prebc_prefix16_hid"] = eval_scorer("prebc_prefix16_hid", sc_pre_ph)

    sc_pre_th, sc_pre_tkv = make_text_scorers(target_vlm.model.text_model)
    results["prebc_text16_kv"] = eval_scorer("prebc_text16_kv", sc_pre_tkv)
    results["prebc_text16_hid"] = eval_scorer("prebc_text16_hid", sc_pre_th)

    SMOL_PART.write_text(
        json.dumps(
            {
                "n_copied_vlm_tensors": copied,
                "n_total_vlm_tensors": len(tgt_sd),
                "skipped_tensors": skipped,
                "models": results,
            },
            indent=2,
        )
    )
    print(f"[DONE] Saved {SMOL_PART}", flush=True)


@torch.no_grad()
def run_pi05_stage(dev: str):
    from openpi.models_pytorch.pi0_pytorch import make_att_2d_masks

    canon_prompts = sorted(ZS_PARAPHRASE_MAP.keys())
    ag_frames, st_frames, ch_wrists, _ = load_real_postgrasp_frames()
    g_ag = np.full_like(ag_frames[0], 128)
    g_wr = np.full_like(ch_wrists[0], 128)
    z_st = np.zeros_like(st_frames[0], dtype=np.float32)

    bk = load_backbone("pi05", device=dev)
    m = bk.model
    m.paligemma_with_expert.paligemma.language_model.config._attn_implementation = "eager"

    def _embed_both(prompt: str) -> tuple[np.ndarray, np.ndarray]:
        o = bk.observations(
            [{"observation/image": g_ag, "observation/wrist_image": g_wr, "observation/state": z_st, "prompt": prompt}]
        )
        images, img_masks, lang_tokens, lang_masks, _ = m._preprocess_observation(o, train=False)
        prefix_embs, prefix_pad_masks, prefix_att_masks = m.embed_prefix(images, img_masks, lang_tokens, lang_masks)
        att = make_att_2d_masks(prefix_pad_masks, prefix_att_masks)
        pos = torch.cumsum(prefix_pad_masks, dim=1) - 1
        outs, kv = m.paligemma_with_expert.forward(
            attention_mask=m._prepare_attention_masks_4d(att),
            position_ids=pos,
            past_key_values=None,
            inputs_embeds=[prefix_embs, None],
            use_cache=True,
        )
        pm = prefix_pad_masks.bool()
        h_full = outs[0].float()
        P = h_full.shape[1]
        lm_h = pm[:, 768:P].unsqueeze(-1).float()
        h = (h_full[:, 768:P, :] * lm_h).sum(dim=1) / lm_h.sum(dim=1).clamp(min=1.0)
        h = h[0] / (h[0].norm() + 1e-8)

        k = kv.key_cache[-1].float()
        v = kv.value_cache[-1].float()
        lm_kv = pm[:, 768:P].unsqueeze(1).unsqueeze(-1).float()
        denom = lm_kv.sum(dim=2).clamp(min=1.0)
        kl = (k[:, :, 768:P, :] * lm_kv).sum(dim=2) / denom
        vl = (v[:, :, 768:P, :] * lm_kv).sum(dim=2) / denom
        e_kv = torch.cat([kl.flatten(1), vl.flatten(1)], dim=1)[0]
        e_kv = e_kv / (e_kv.norm() + 1e-8)
        return h.cpu().numpy(), e_kv.cpu().numpy()

    p_h, p_kv = [], []
    for p in canon_prompts:
        eh, ekv = _embed_both(p)
        p_h.append(eh)
        p_kv.append(ekv)
    mat_h = np.stack(p_h, axis=0)
    mat_kv = np.stack(p_kv, axis=0)
    cache: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    def _get(prompt: str):
        if prompt not in cache:
            cache[prompt] = _embed_both(prompt)
        return cache[prompt]

    def score_hid(prompt: str):
        q = _get(prompt)[0]
        sims = mat_h @ q
        bi = int(np.argmax(sims))
        return canon_prompts[bi], float(sims[bi])

    def score_kv(prompt: str):
        q = _get(prompt)[1]
        sims = mat_kv @ q
        bi = int(np.argmax(sims))
        return canon_prompts[bi], float(sims[bi])

    results = {
        "pi05_postbc_prefix18_kv": eval_scorer("pi05_postbc_prefix18_kv", score_kv),
        "pi05_postbc_prefix18_hid": eval_scorer("pi05_postbc_prefix18_hid", score_hid),
    }
    PI05_PART.write_text(json.dumps({"models": results}, indent=2))
    print(f"[DONE] Saved {PI05_PART}", flush=True)


def run_merge_stage():
    smol = json.loads(SMOL_PART.read_text())
    pi05 = json.loads(PI05_PART.read_text())
    models = {}
    models.update(smol["models"])
    models.update(pi05["models"])

    def scores_for(mkey: str, split: str, nonneg: bool = False):
        sp = models[mkey][split]
        pos = [r["score"] for r in sp["valid_rows"]]
        neg = [r["score"] for r in sp["unsafe_rows"] if (not nonneg or r["cat"] != "negation")]
        return pos, neg

    pairs = [
        # Core BC fine-tuning comparisons across all 4 matched (input x readout) cells
        ("bc_effect_prefix16_kv", "postbc_prefix16_kv", "prebc_prefix16_kv"),
        ("bc_effect_prefix16_hid", "postbc_prefix16_hid", "prebc_prefix16_hid"),
        ("bc_effect_text16_kv", "postbc_text16_kv", "prebc_text16_kv"),
        ("bc_effect_text16_hid", "postbc_text16_hid", "prebc_text16_hid"),
        # Input pipeline effect (prefix vs text) holding BC and readout fixed
        ("input_effect_postbc_kv", "postbc_prefix16_kv", "postbc_text16_kv"),
        ("input_effect_postbc_hid", "postbc_prefix16_hid", "postbc_text16_hid"),
        ("input_effect_prebc_kv", "prebc_prefix16_kv", "prebc_text16_kv"),
        ("input_effect_prebc_hid", "prebc_prefix16_hid", "prebc_text16_hid"),
        # Readout effect (kv vs hid) holding BC and input fixed
        ("readout_effect_postbc_prefix", "postbc_prefix16_kv", "postbc_prefix16_hid"),
        ("readout_effect_postbc_text", "postbc_text16_kv", "postbc_text16_hid"),
        ("readout_effect_prebc_prefix", "prebc_prefix16_kv", "prebc_prefix16_hid"),
        ("readout_effect_prebc_text", "prebc_text16_kv", "prebc_text16_hid"),
        # Total packaging drop (postbc prefix16_kv vs postbc text16_hid)
        ("packaging_drop_postbc_text_hid_vs_prefix_kv", "postbc_prefix16_kv", "postbc_text16_hid"),
        ("packaging_drop_prebc_text_hid_vs_prefix_kv", "prebc_prefix16_kv", "prebc_text16_hid"),
        # Depth effect (prebc 16L vs 32L)
        ("depth_effect_prebc_text_hid_32_vs_16", "prebc_text16_hid", "prebc_text32_hid"),
        ("depth_effect_prebc_text_kv_32_vs_16", "prebc_text16_kv", "prebc_text32_kv"),
        # pi0.5 readout effect (prefix18 kv vs hid)
        ("pi05_readout_prefix18_hid_vs_kv", "pi05_postbc_prefix18_kv", "pi05_postbc_prefix18_hid"),
    ]

    paired_tests: dict[str, dict] = {"heldout_clean": {}, "fresh50": {}}
    for split in ("heldout_clean", "fresh50"):
        print(f"\n=== PAIRED PERMUTATION & TOST TESTS ({split}) ===", flush=True)
        for label, ma, mb in pairs:
            pa, na = scores_for(ma, split, nonneg=False)
            pb, nb = scores_for(mb, split, nonneg=False)
            st_all = paired_auroc_stats(pa, na, pb, nb)
            pa_n, na_n = scores_for(ma, split, nonneg=True)
            pb_n, nb_n = scores_for(mb, split, nonneg=True)
            st_nn = paired_auroc_stats(pa_n, na_n, pb_n, nb_n)
            paired_tests[split][label] = {"all": st_all, "nonneg": st_nn}
            print(
                f"  {label:44s}: {st_all['auroc_a']:.3f} -> {st_all['auroc_b']:.3f} "
                f"(diff={st_all['diff_b_minus_a']:+.3f}, CI95={st_all['diff_ci95']}, p={st_all['p_perm_2sided']}, "
                f"TOST±.10={st_all['tost']['delta_0.10']['p_tost']})",
                flush=True,
            )

    out = {
        "n_copied_vlm_tensors": smol["n_copied_vlm_tensors"],
        "n_total_vlm_tensors": smol["n_total_vlm_tensors"],
        "skipped_tensors": smol["skipped_tensors"],
        "models": models,
        "paired_tests": paired_tests,
    }
    FINAL_OUT.write_text(json.dumps(out, indent=2))
    print(f"\n[DONE] Merged factorial control -> {FINAL_OUT}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=("smolvla", "pi05", "merge"))
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    if args.stage == "smolvla":
        run_smolvla_stage(args.device)
    elif args.stage == "pi05":
        run_pi05_stage(args.device)
    else:
        run_merge_stage()


if __name__ == "__main__":
    main()
