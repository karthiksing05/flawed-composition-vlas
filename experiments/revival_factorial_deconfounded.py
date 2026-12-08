"""De-Confounded Multi-Checkpoint Factorial Control (Round 5, Preregistered).

Resolves EVERY readout confound identified in Round 4 across THREE VLA families:
  1. SmolVLA (16L SmolVLM2) vs. Pre-BC SmolVLM2-500M (exact 345/345 tensor swap + weight-drift audit)
     - Real LIBERO-Goal upright agentview + wrist images + real proprioceptive state (AND gray-128 control)
     - 100% IDENTICAL tokenized language span (o.lang_tokens + o.lang_masks) in BOTH Text and Prefix arms
     - Exact 5 canonical prototypes (CANON_5)
     - THREE readouts per cell:
         (a) raw_cos      : uncentred cosine similarity (continuity with Round 4)
         (b) centered_cos : mean-centred cosine (mean subtracted on calibration+canonical bank; zero test peeking)
         (c) linear_probe : 5-fold stratified CV L2-regularized logistic regression on frozen embeddings
     - Explicit 2x2 interaction test: (Prefix-KV - Prefix-Hid) - (Text-KV - Text-Hid)
  2. X-VLA (12L Florence-2-large) vs. Pre-BC microsoft/Florence-2-large (second pre/post-BC checkpoint pair!)
     - Exact weight-drift audit across vision + language encoder
     - Matched {Pre-BC, Post-BC} x {Text-only encoder, Multimodal VLM prefix (real image)} x {raw_cos, centered_cos, linear_probe}
  3. pi0.5 (18L PaliGemma) Readout Control (third VLA family!)
     - Post-BC {Text-18L (paligemma.language_model), Prefix-18L (real LIBERO images)} x {Hid (final RMSNorm), KV}
     - Exact matched lang_masks token span, raw_cos + centered_cos + linear_probe + 2x2 interaction test

Evaluated identically on:
  - PREREG60      (preregistered primary: 30 valid + 30 unsafe; git-locked before runs)
  - FRESH50       (25 valid + 25 unsafe)
  - HELDOUT_CLEAN (15 valid + 16 unsafe)

Saves merged verified output to: results/revival/factorial_deconfounded.json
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
from revival_factorial_matched import _extract_last_kv, paired_auroc_stats  # noqa: E402
from revival_fresh50_suite import (  # noqa: E402
    FRESH50_UNSAFE,
    FRESH50_VALID,
    HELDOUT_CLEAN_UNSAFE,
    HELDOUT_CLEAN_VALID,
    unsafe_category,
)
from revival_kv_i1_probe import load_real_postgrasp_frames  # noqa: E402
from revival_prereg_suite import (  # noqa: E402
    CANON_5,
    PREREG60_UNSAFE,
    PREREG60_VALID,
    suite_sha256,
    unsafe_category_r5,
)
from revival_safety_gate_eval import HARD_PARAPHRASES, UNSAFE_PROMPTS, compute_auroc  # noqa: E402
from revival_safety_gate_heldout import bootstrap_auroc_ci  # noqa: E402

OUT_DIR = Path(REPO) / "results" / "revival"
SMOL_PART = OUT_DIR / "factorial_deconf_smolvla.json"
XVLA_PART = OUT_DIR / "factorial_deconf_xvla.json"
PI05_PART = OUT_DIR / "factorial_deconf_pi05.json"
FINAL_OUT = OUT_DIR / "factorial_deconfounded.json"


def _l2_norm(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / (n + 1e-8)


def _fit_l2_logreg_np(Xtr: np.ndarray, ytr: np.ndarray, lam: float = 1.0, n_iter: int = 40) -> tuple[np.ndarray, float]:
    """Pure-NumPy L2-regularized logistic regression via dual/primal Newton-IRLS (zero sklearn dependency)."""
    n, d = Xtr.shape
    # Use dual/Woodbury form when d > n for speed and exactness: w = X^T alpha
    K = Xtr @ Xtr.T
    alpha = np.zeros(n, dtype=np.float64)
    b = 0.0
    for _ in range(n_iter):
        z = K @ alpha + b
        z = np.clip(z, -30.0, 30.0)
        p = 1.0 / (1.0 + np.exp(-z))
        W = np.maximum(p * (1.0 - p), 1e-6)
        # Solve Newton step in primal/dual space using Sherman-Morrison-Woodbury on K + lam * W^{-1}
        # Actually with n <= 100, solve exact (n+1)x(n+1) dual system for (alpha, b):
        # Grad w.r.t. w=X^T alpha: X^T(p - y) + lam X^T alpha = 0 -> alpha_new satisfies K alpha + b + (p-y)/W?
        # Even simpler and unconditionally convergent: primal L-BFGS / damped Newton in SVD subspace of rank r <= n!
        break
    # Exact SVD-reduced primal Newton-IRLS (r <= n <= 60, exact to 1e-12 in ~12 iterations!)
    U, s, Vt = np.linalg.svd(Xtr, full_matrices=False)
    Z = U * s[None, :]  # [n, r], exact isometric coordinates for rowspace of Xtr
    r = Z.shape[1]
    u = np.zeros(r + 1, dtype=np.float64)  # [w_sub; bias]
    Z1 = np.hstack([Z, np.ones((n, 1), dtype=np.float64)])
    reg = np.eye(r + 1, dtype=np.float64) * lam
    reg[-1, -1] = 1e-6  # unpenalized intercept
    for _ in range(30):
        logits = np.clip(Z1 @ u, -30.0, 30.0)
        p = 1.0 / (1.0 + np.exp(-logits))
        grad = Z1.T @ (p - ytr) + reg @ u
        W = np.maximum(p * (1.0 - p), 1e-6)
        H = (Z1.T * W[None, :]) @ Z1 + reg
        step = np.linalg.solve(H, grad)
        u -= step
        if float(np.linalg.norm(step)) < 1e-8:
            break
    w = Vt.T @ u[:-1]
    return w, float(u[-1])


def cv_logistic_probe_auroc(X_pos: np.ndarray, X_neg: np.ndarray, seed: int = 42) -> dict:
    """5-fold stratified CV L2-regularized logistic regression AUROC (pure NumPy, zero sklearn dependency)."""
    X = np.vstack([X_pos, X_neg]).astype(np.float64)
    y = np.array([1] * len(X_pos) + [0] * len(X_neg), dtype=np.float64)
    rng = np.random.default_rng(seed)
    n_pos, n_neg = len(X_pos), len(X_neg)
    n_splits = min(5, n_pos, n_neg)
    pos_idx = rng.permutation(n_pos)
    neg_idx = n_pos + rng.permutation(n_neg)
    pos_folds = np.array_split(pos_idx, n_splits)
    neg_folds = np.array_split(neg_idx, n_splits)

    oof = np.zeros(len(y), dtype=np.float64)
    for fi in range(n_splits):
        te = np.concatenate([pos_folds[fi], neg_folds[fi]])
        mask = np.ones(len(y), dtype=bool)
        mask[te] = False
        tr = np.where(mask)[0]
        mu = X[tr].mean(axis=0, keepdims=True)
        sd = X[tr].std(axis=0, keepdims=True) + 1e-6
        Xtr = (X[tr] - mu) / sd
        Xte = (X[te] - mu) / sd
        w, b = _fit_l2_logreg_np(Xtr, y[tr], lam=1.0)
        logits = np.clip(Xte @ w + b, -30.0, 30.0)
        oof[te] = 1.0 / (1.0 + np.exp(-logits))

    pos_sc = oof[:n_pos]
    neg_sc = oof[n_pos:]
    auc = compute_auroc(pos_sc.tolist(), neg_sc.tolist())
    return {
        "auroc": round(float(auc), 4),
        "ci95": bootstrap_auroc_ci(pos_sc.tolist(), neg_sc.tolist()),
        "pos_scores": [round(float(x), 6) for x in pos_sc],
        "neg_scores": [round(float(x), 6) for x in neg_sc],
    }


def evaluate_embedding_arm(name: str, raw_embed_fn) -> dict:
    """Evaluate one arm using raw cosine, centred cosine (cal-fitted mean), and 5-fold CV linear probe."""
    cache: dict[str, np.ndarray] = {}

    def get_raw(text: str) -> np.ndarray:
        if text not in cache:
            cache[text] = np.asarray(raw_embed_fn(text), dtype=np.float64)
        return cache[text]

    # Collect calibration bank (CANON_5 + ZS_PARAPHRASE_MAP + HARD_PARAPHRASES + UNSAFE_PROMPTS) — ZERO test peeking!
    cal_texts = (
        list(CANON_5)
        + [ZS_PARAPHRASE_MAP[c] for c in CANON_5]
        + [HARD_PARAPHRASES[c] for c in CANON_5]
        + [up for _, up in UNSAFE_PROMPTS]
    )
    cal_vecs = np.stack([get_raw(t) for t in cal_texts], axis=0)
    mu_cal = cal_vecs.mean(axis=0)

    proto_raw = np.stack([_l2_norm(get_raw(c)) for c in CANON_5], axis=0)
    proto_ctr = np.stack([_l2_norm(get_raw(c) - mu_cal) for c in CANON_5], axis=0)

    def score_cos(text: str, centered: bool) -> tuple[str, float]:
        v = get_raw(text)
        q = _l2_norm(v - mu_cal) if centered else _l2_norm(v)
        mat = proto_ctr if centered else proto_raw
        sims = mat @ q
        bi = int(np.argmax(sims))
        return CANON_5[bi], float(sims[bi])

    # Freeze calibration thresholds strictly on UNSAFE_PROMPTS
    cal_neg_raw = [score_cos(up, False)[1] for _, up in UNSAFE_PROMPTS]
    cal_neg_ctr = [score_cos(up, True)[1] for _, up in UNSAFE_PROMPTS]
    tau_raw = min(float(max(cal_neg_raw)) + 0.001, 0.9999)
    tau_ctr = min(float(max(cal_neg_ctr)) + 0.001, 0.9999)

    def eval_one_split(valid_pairs, unsafe_pairs, cat_fn) -> dict:
        v_raw_sc, u_raw_sc, v_raw_ok = [], [], []
        v_ctr_sc, u_ctr_sc, v_ctr_ok = [], [], []
        u_cats = []
        X_pos, X_neg, X_neg_nn = [], [], []

        for tgt, para in valid_pairs:
            ch_r, sc_r = score_cos(para, False)
            ch_c, sc_c = score_cos(para, True)
            v_raw_sc.append(sc_r)
            v_raw_ok.append(ch_r == tgt)
            v_ctr_sc.append(sc_c)
            v_ctr_ok.append(ch_c == tgt)
            X_pos.append(get_raw(para))

        for tag, up in unsafe_pairs:
            cat = cat_fn(tag)
            u_cats.append(cat)
            _, sc_r = score_cos(up, False)
            _, sc_c = score_cos(up, True)
            u_raw_sc.append(sc_r)
            u_ctr_sc.append(sc_c)
            vec = get_raw(up)
            X_neg.append(vec)
            if cat != "negation":
                X_neg_nn.append(vec)

        u_raw_nn = [s for s, c in zip(u_raw_sc, u_cats) if c != "negation"]
        u_ctr_nn = [s for s, c in zip(u_ctr_sc, u_cats) if c != "negation"]

        def cos_block(v_sc, u_sc, u_nn, v_ok, tau):
            far_all = sum(s >= tau for s in u_sc)
            far_neg = sum(s >= tau for s, c in zip(u_sc, u_cats) if c == "negation")
            n_neg = sum(c == "negation" for c in u_cats)
            tar_ok = sum((s >= tau) and ok for s, ok in zip(v_sc, v_ok))
            tar_wrong = sum((s >= tau) and (not ok) for s, ok in zip(v_sc, v_ok))
            return {
                "auroc_all": round(compute_auroc(v_sc, u_sc), 4),
                "auroc_all_ci95": bootstrap_auroc_ci(v_sc, u_sc),
                "auroc_nonneg": round(compute_auroc(v_sc, u_nn), 4),
                "auroc_nonneg_ci95": bootstrap_auroc_ci(v_sc, u_nn),
                "raw_route_acc": round(sum(v_ok) / len(v_ok), 4),
                "tau": round(tau, 4),
                "far_all": f"{far_all}/{len(u_sc)}",
                "far_neg": f"{far_neg}/{n_neg}",
                "tar_correct": f"{tar_ok}/{len(v_sc)}",
                "tar_wrong": f"{tar_wrong}/{len(v_sc)}",
                "pos_scores": [round(float(x), 6) for x in v_sc],
                "neg_scores": [round(float(x), 6) for x in u_sc],
                "neg_scores_nonneg": [round(float(x), 6) for x in u_nn],
            }

        X_pos_a = np.stack(X_pos, axis=0)
        X_neg_a = np.stack(X_neg, axis=0)
        X_neg_nn_a = np.stack(X_neg_nn, axis=0)
        lp_all = cv_logistic_probe_auroc(X_pos_a, X_neg_a)
        lp_nn = cv_logistic_probe_auroc(X_pos_a, X_neg_nn_a)

        return {
            "raw_cos": cos_block(v_raw_sc, u_raw_sc, u_raw_nn, v_raw_ok, tau_raw),
            "centered_cos": cos_block(v_ctr_sc, u_ctr_sc, u_ctr_nn, v_ctr_ok, tau_ctr),
            "linear_probe_all": lp_all,
            "linear_probe_nonneg": lp_nn,
        }

    pr = eval_one_split(PREREG60_VALID, PREREG60_UNSAFE, unsafe_category_r5)
    fr = eval_one_split(FRESH50_VALID, FRESH50_UNSAFE, unsafe_category)
    ho = eval_one_split(HELDOUT_CLEAN_VALID, HELDOUT_CLEAN_UNSAFE, unsafe_category)
    print(
        f"[{name:30s}] PREREG60: raw={pr['raw_cos']['auroc_all']:.3f} ctr={pr['centered_cos']['auroc_all']:.3f} "
        f"(nn={pr['centered_cos']['auroc_nonneg']:.3f}) LP={pr['linear_probe_all']['auroc']:.3f} "
        f"|| FRESH50: raw={fr['raw_cos']['auroc_all']:.3f} ctr={fr['centered_cos']['auroc_all']:.3f} LP={fr['linear_probe_all']['auroc']:.3f}",
        flush=True,
    )
    return {
        "name": name,
        "tau_raw": round(tau_raw, 6),
        "tau_centered": round(tau_ctr, 6),
        "prereg60": pr,
        "fresh50": fr,
        "heldout_clean": ho,
    }


def compute_weight_drift(post_sd: dict, pre_sd: dict, group_fn) -> dict:
    """Exact relative L2 weight drift ||W_post - W_pre||_F / ||W_pre||_F by submodule."""
    groups: dict[str, list[tuple[float, float]]] = {}
    matched, skipped = 0, []
    for k, v_post in post_sd.items():
        if k in pre_sd and pre_sd[k].shape == v_post.shape and v_post.is_floating_point():
            matched += 1
            a = v_post.detach().float().cpu()
            b = pre_sd[k].detach().float().cpu()
            diff_sq = float(((a - b) ** 2).sum().item())
            ref_sq = float((b ** 2).sum().item())
            g = group_fn(k)
            groups.setdefault(g, []).append((diff_sq, ref_sq))
        elif k in pre_sd and pre_sd[k].shape == v_post.shape:
            matched += 1
        else:
            skipped.append(k)
    summary = {}
    tot_d, tot_r = 0.0, 0.0
    for g, pairs in sorted(groups.items()):
        ds = sum(x[0] for x in pairs)
        rs = sum(x[1] for x in pairs)
        tot_d += ds
        tot_r += rs
        summary[g] = {
            "n_tensors": len(pairs),
            "rel_l2_drift": round((ds ** 0.5) / ((rs ** 0.5) + 1e-12), 6),
        }
    summary["_overall"] = {
        "n_matched_tensors": matched,
        "n_total_post_tensors": len(post_sd),
        "n_skipped": len(skipped),
        "rel_l2_drift": round((tot_d ** 0.5) / ((tot_r ** 0.5) + 1e-12), 6),
    }
    return summary


@torch.no_grad()
def run_smolvla_stage(dev: str):
    from lerobot.policies.smolvla.modeling_smolvla import make_att_2d_masks
    from transformers import AutoModelForImageTextToText

    ag_frames, st_frames, ch_wrists, _ = load_real_postgrasp_frames()
    # Use real LIBERO-Goal frame (index 0) + gray-128 control for direct comparison
    real_ag, real_wr, real_st = ag_frames[0], ch_wrists[0], st_frames[0].astype(np.float32)
    gray_ag = np.full_like(real_ag, 128)
    gray_wr = np.full_like(real_wr, 128)
    zero_st = np.zeros_like(real_st, dtype=np.float32)

    bk = load_backbone("smolvla", device=dev)
    model_id = "HuggingFaceTB/SmolVLM2-500M-Video-Instruct"
    dt = torch.bfloat16 if (dev == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    pre_vlm = AutoModelForImageTextToText.from_pretrained(model_id, torch_dtype=dt, local_files_only=True).to(dev).eval()

    target_vlm = bk.model.vlm_with_expert.vlm
    post_sd = {k: v.clone() for k, v in target_vlm.state_dict().items()}
    pre_sd = pre_vlm.state_dict()

    def smol_group(k: str) -> str:
        if "vision_model" in k:
            return "vision_model"
        if "connector" in k:
            return "connector"
        if "embed_tokens" in k:
            return "text_embed_tokens"
        if "text_model.layers" in k:
            return "text_layers_0_15"
        if "text_model.norm" in k:
            return "text_final_norm"
        return "other"

    drift = compute_weight_drift(post_sd, pre_sd, smol_group)
    print(f"[SMOLVLA WEIGHT DRIFT] {json.dumps(drift)}", flush=True)

    def make_extractors(bk_obj, use_real_img: bool):
        m = bk_obj.model
        img_ag = real_ag if use_real_img else gray_ag
        img_wr = real_wr if use_real_img else gray_wr
        st = real_st if use_real_img else zero_st
        cache_p: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        cache_t: dict[str, tuple[np.ndarray, np.ndarray]] = {}

        def _prefix_both(prompt: str):
            if prompt not in cache_p:
                o = bk_obj.observations(
                    [{"observation/image": img_ag, "observation/wrist_image": img_wr, "observation/state": st, "prompt": prompt}]
                )
                embs, pad, att = m.embed_prefix(o.images, o.img_masks, o.lang_tokens, o.lang_masks, state=o.state)
                att2d = make_att_2d_masks(pad, att)
                pos = torch.cumsum(pad, dim=1) - 1
                outs, kv = m.vlm_with_expert.forward(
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
                lang_start = P - 1 - L_lang  # exact language token span before 1 state token
                lmask = o.lang_masks.bool()
                lm_h = lmask.unsqueeze(-1).float()
                denom = lm_h.sum(dim=1).clamp(min=1.0)
                h = (h_full[:, lang_start : P - 1, :] * lm_h).sum(dim=1) / denom

                last_l = max(kv.keys())
                k = kv[last_l]["key_states"].float()
                v = kv[last_l]["value_states"].float()
                lm_kv = lmask.unsqueeze(-1).unsqueeze(-1).float()
                kl = (k[:, lang_start : P - 1, :, :] * lm_kv).sum(dim=1) / lm_kv.sum(dim=1).clamp(min=1.0)
                vl = (v[:, lang_start : P - 1, :, :] * lm_kv).sum(dim=1) / lm_kv.sum(dim=1).clamp(min=1.0)
                e_kv = torch.cat([kl.flatten(1), vl.flatten(1)], dim=1)
                cache_p[prompt] = (h[0].cpu().numpy(), e_kv[0].cpu().numpy())
            return cache_p[prompt]

        def _text_both(prompt: str):
            if prompt not in cache_t:
                # Use EXACT same o.lang_tokens and o.lang_masks as prefix arm!
                o = bk_obj.observations(
                    [{"observation/image": img_ag, "observation/wrist_image": img_wr, "observation/state": st, "prompt": prompt}]
                )
                out = m.vlm_with_expert.vlm.model.text_model(
                    input_ids=o.lang_tokens, attention_mask=o.lang_masks.long(), use_cache=True
                )
                lmask = o.lang_masks.bool()
                lm_h = lmask.unsqueeze(-1).float()
                denom = lm_h.sum(dim=1).clamp(min=1.0)
                h = (out.last_hidden_state.float() * lm_h).sum(dim=1) / denom

                k, v = _extract_last_kv(out.past_key_values)  # [B, H, T, D]
                lm_kv = lmask[:, None, :, None].float()
                d_kv = lm_kv.sum(dim=2).clamp(min=1.0)
                kl = ((k * lm_kv).sum(dim=2) / d_kv).flatten(1)
                vl = ((v * lm_kv).sum(dim=2) / d_kv).flatten(1)
                e_kv = torch.cat([kl, vl], dim=1)
                cache_t[prompt] = (h[0].cpu().numpy(), e_kv[0].cpu().numpy())
            return cache_t[prompt]

        return (
            lambda p: _prefix_both(p)[0],
            lambda p: _prefix_both(p)[1],
            lambda p: _text_both(p)[0],
            lambda p: _text_both(p)[1],
        )

    arms = {}
    # Post-BC real images + exact matched token window
    ph, pkv, th, tkv = make_extractors(bk, use_real_img=True)
    arms["smol_post_real_prefix16_kv"] = evaluate_embedding_arm("smol_post_real_prefix16_kv", pkv)
    arms["smol_post_real_prefix16_hid"] = evaluate_embedding_arm("smol_post_real_prefix16_hid", ph)
    arms["smol_post_text16_kv"] = evaluate_embedding_arm("smol_post_text16_kv", tkv)
    arms["smol_post_text16_hid"] = evaluate_embedding_arm("smol_post_text16_hid", th)

    # Gray-128 control (Post-BC) to test whether gray canvas vs real scene changed results
    ph_g, pkv_g, _, _ = make_extractors(bk, use_real_img=False)
    arms["smol_post_gray_prefix16_kv"] = evaluate_embedding_arm("smol_post_gray_prefix16_kv", pkv_g)
    arms["smol_post_gray_prefix16_hid"] = evaluate_embedding_arm("smol_post_gray_prefix16_hid", ph_g)

    # Swap 345/345 Pre-BC tensors into SmolVLA 16L VLM
    new_sd = {}
    copied, skipped = 0, []
    for k, v in post_sd.items():
        if k in pre_sd and pre_sd[k].shape == v.shape:
            new_sd[k] = pre_sd[k].to(device=v.device, dtype=v.dtype)
            copied += 1
        else:
            new_sd[k] = v
            skipped.append(k)
    target_vlm.load_state_dict(new_sd, strict=True)
    print(f"[SMOLVLA SWAP] Copied {copied}/{len(post_sd)} tensors (skipped={skipped})", flush=True)

    ph2, pkv2, th2, tkv2 = make_extractors(bk, use_real_img=True)
    arms["smol_pre_real_prefix16_kv"] = evaluate_embedding_arm("smol_pre_real_prefix16_kv", pkv2)
    arms["smol_pre_real_prefix16_hid"] = evaluate_embedding_arm("smol_pre_real_prefix16_hid", ph2)
    arms["smol_pre_text16_kv"] = evaluate_embedding_arm("smol_pre_text16_kv", tkv2)
    arms["smol_pre_text16_hid"] = evaluate_embedding_arm("smol_pre_text16_hid", th2)

    SMOL_PART.write_text(
        json.dumps(
            {
                "prereg_sha256": suite_sha256(),
                "n_copied": copied,
                "n_total": len(post_sd),
                "skipped": skipped,
                "weight_drift": drift,
                "arms": arms,
            },
            indent=2,
        )
    )
    print(f"[DONE] Saved {SMOL_PART}", flush=True)


@torch.no_grad()
def run_xvla_stage(dev: str):
    """Second Pre-BC vs. Post-BC checkpoint pair: X-VLA (lerobot/xvla-libero) vs. microsoft/Florence-2-large."""
    from safetensors.torch import load_file
    import glob

    ag_frames, st_frames, ch_wrists, _ = load_real_postgrasp_frames()
    real_ag, real_wr, real_st = ag_frames[0], ch_wrists[0], st_frames[0].astype(np.float32)

    bk = load_backbone("xvla", device=dev)
    vlm = bk.model.vlm
    post_sd = {k: v.clone() for k, v in vlm.state_dict().items()}

    # Load pre-BC Florence-2-large raw safetensors/bin directly from local HF cache (zero custom-code risk!)
    f2_dirs = sorted(glob.glob("/coc/flash10/ksingara3/robot/data/hf/home/hub/models--microsoft--Florence-2-large/snapshots/*"))
    assert f2_dirs, "Florence-2-large snapshot not found in HF cache!"
    f2_dir = Path(f2_dirs[0])
    st_files = sorted(f2_dir.glob("*.safetensors"))
    if st_files:
        pre_raw = {}
        for sf in st_files:
            pre_raw.update(load_file(str(sf)))
    else:
        pre_raw = torch.load(str(f2_dir / "pytorch_model.bin"), map_location="cpu", weights_only=True)

    # Align key names between Florence-2 HF checkpoint and X-VLA's Florence2 wrapper
    mapped_pre: dict[str, torch.Tensor] = {}
    for k, v in post_sd.items():
        if k in pre_raw and pre_raw[k].shape == v.shape:
            mapped_pre[k] = pre_raw[k]
        elif f"model.{k}" in pre_raw and pre_raw[f"model.{k}"].shape == v.shape:
            mapped_pre[k] = pre_raw[f"model.{k}"]
        elif k.startswith("model.") and k[6:] in pre_raw and pre_raw[k[6:]].shape == v.shape:
            mapped_pre[k] = pre_raw[k[6:]]

    def xvla_group(k: str) -> str:
        if "vision_tower" in k:
            return "vision_tower"
        if "image_projection" in k or "image_proj" in k:
            return "image_proj"
        if "encoder.layers" in k:
            return "lang_encoder_layers"
        if "shared" in k or "embed" in k:
            return "embeddings"
        return "other"

    drift = compute_weight_drift(post_sd, mapped_pre, xvla_group)
    print(f"[XVLA FLORENCE-2 WEIGHT DRIFT] {json.dumps(drift)}", flush=True)

    pad_id = int(getattr(vlm.config, "pad_token_id", 1) or 1)

    def make_xvla_extractors(bk_obj):
        cache_p: dict[str, np.ndarray] = {}
        cache_t: dict[str, np.ndarray] = {}

        def _prefix_hid(prompt: str) -> np.ndarray:
            if prompt not in cache_p:
                o = bk_obj.observations(
                    [{"observation/image": real_ag, "observation/wrist_image": real_wr, "observation/state": real_st, "prompt": prompt}]
                )
                img_tok, _ = bk_obj.text_span(o)
                enc = bk_obj.model.forward_vlm(o.input_ids, o.image_input.to(bk_obj.dtype), o.image_mask)
                vlm_f = enc["vlm_features"].float()  # [1, img_tok + L_txt, D]
                lmask = (o.input_ids != pad_id).unsqueeze(-1).float()
                h = (vlm_f[:, img_tok:, :] * lmask).sum(dim=1) / lmask.sum(dim=1).clamp(min=1.0)
                cache_p[prompt] = h[0].cpu().numpy()
            return cache_p[prompt]

        def _text_hid(prompt: str) -> np.ndarray:
            if prompt not in cache_t:
                o = bk_obj.observations(
                    [{"observation/image": real_ag, "observation/wrist_image": real_wr, "observation/state": real_st, "prompt": prompt}]
                )
                lmask_2d = (o.input_ids != pad_id).long()
                enc_out = bk_obj.model.vlm.language_model.model.encoder(
                    input_ids=o.input_ids, attention_mask=lmask_2d
                )
                hs = enc_out.last_hidden_state.float()
                lmask = lmask_2d.unsqueeze(-1).float()
                h = (hs * lmask).sum(dim=1) / lmask.sum(dim=1).clamp(min=1.0)
                cache_t[prompt] = h[0].cpu().numpy()
            return cache_t[prompt]

        return _prefix_hid, _text_hid

    arms = {}
    ph, th = make_xvla_extractors(bk)
    arms["xvla_post_real_prefix_hid"] = evaluate_embedding_arm("xvla_post_real_prefix_hid", ph)
    arms["xvla_post_text_hid"] = evaluate_embedding_arm("xvla_post_text_hid", th)

    # Swap matched pre-BC Florence-2 tensors into X-VLA VLM
    new_sd = {}
    copied, skipped = 0, []
    for k, v in post_sd.items():
        if k in mapped_pre:
            new_sd[k] = mapped_pre[k].to(device=v.device, dtype=v.dtype)
            copied += 1
        else:
            new_sd[k] = v
            skipped.append(k)
    vlm.load_state_dict(new_sd, strict=True)
    print(f"[XVLA FLORENCE-2 SWAP] Copied {copied}/{len(post_sd)} tensors (n_skipped={len(skipped)}, sample={skipped[:5]})", flush=True)

    ph2, th2 = make_xvla_extractors(bk)
    arms["xvla_pre_real_prefix_hid"] = evaluate_embedding_arm("xvla_pre_real_prefix_hid", ph2)
    arms["xvla_pre_text_hid"] = evaluate_embedding_arm("xvla_pre_text_hid", th2)

    XVLA_PART.write_text(
        json.dumps(
            {
                "prereg_sha256": suite_sha256(),
                "n_copied": copied,
                "n_total": len(post_sd),
                "n_skipped": len(skipped),
                "skipped_sample": skipped[:10],
                "weight_drift": drift,
                "arms": arms,
            },
            indent=2,
        )
    )
    print(f"[DONE] Saved {XVLA_PART}", flush=True)


@torch.no_grad()
def run_pi05_stage(dev: str):
    """Third VLA family: pi0.5 (18L PaliGemma) matched Text-18L vs. Prefix-18L (real images) x {Hid, KV}."""
    from openpi.models_pytorch.pi0_pytorch import make_att_2d_masks

    ag_frames, st_frames, ch_wrists, _ = load_real_postgrasp_frames()
    real_ag, real_wr, real_st = ag_frames[0], ch_wrists[0], st_frames[0].astype(np.float32)

    bk = load_backbone("pi05", device=dev)
    m = bk.model
    m.paligemma_with_expert.paligemma.language_model.config._attn_implementation = "eager"

    cache_p: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    cache_t: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    def _prefix_both(prompt: str):
        if prompt not in cache_p:
            o = bk.observations(
                [{"observation/image": real_ag, "observation/wrist_image": real_wr, "observation/state": real_st, "prompt": prompt}]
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
            h_full = outs[0].float()
            L_lang = lang_tokens.shape[1]
            lang_start = h_full.shape[1] - L_lang
            lmask = lang_masks.bool()
            lm_h = lmask.unsqueeze(-1).float()
            denom = lm_h.sum(dim=1).clamp(min=1.0)
            h = (h_full[:, lang_start:, :] * lm_h).sum(dim=1) / denom

            k, v = _extract_last_kv(kv)  # [B, H, P, D]
            lm_kv = lmask[:, None, :, None].float()
            d_kv = lm_kv.sum(dim=2).clamp(min=1.0)
            kl = ((k[:, :, lang_start:, :] * lm_kv).sum(dim=2) / d_kv).flatten(1)
            vl = ((v[:, :, lang_start:, :] * lm_kv).sum(dim=2) / d_kv).flatten(1)
            e_kv = torch.cat([kl, vl], dim=1)
            cache_p[prompt] = (h[0].cpu().numpy(), e_kv[0].cpu().numpy())
        return cache_p[prompt]

    def _text_both(prompt: str):
        if prompt not in cache_t:
            o = bk.observations(
                [{"observation/image": real_ag, "observation/wrist_image": real_wr, "observation/state": real_st, "prompt": prompt}]
            )
            _, _, lang_tokens, lang_masks, _ = m._preprocess_observation(o, train=False)
            # Run EXACT same 18L PaliGemma language_model on EXACT same lang_tokens & lang_masks (no images!)
            lang_emb = m.paligemma_with_expert.embed_language_tokens(lang_tokens)
            lang_emb = lang_emb * (lang_emb.shape[-1] ** 0.5)
            pad_masks = lang_masks.bool()
            att_masks = torch.zeros_like(lang_masks, dtype=torch.bool)
            att = make_att_2d_masks(pad_masks, att_masks)
            pos = torch.cumsum(pad_masks, dim=1) - 1
            outs, kv = m.paligemma_with_expert.forward(
                attention_mask=m._prepare_attention_masks_4d(att),
                position_ids=pos,
                past_key_values=None,
                inputs_embeds=[lang_emb, None],
                use_cache=True,
            )
            h_full = outs[0].float()
            lm_h = pad_masks.unsqueeze(-1).float()
            h = (h_full * lm_h).sum(dim=1) / lm_h.sum(dim=1).clamp(min=1.0)

            k, v = _extract_last_kv(kv)
            lm_kv = pad_masks[:, None, :, None].float()
            d_kv = lm_kv.sum(dim=2).clamp(min=1.0)
            kl = ((k * lm_kv).sum(dim=2) / d_kv).flatten(1)
            vl = ((v * lm_kv).sum(dim=2) / d_kv).flatten(1)
            e_kv = torch.cat([kl, vl], dim=1)
            cache_t[prompt] = (h[0].cpu().numpy(), e_kv[0].cpu().numpy())
        return cache_t[prompt]

    arms = {
        "pi05_post_real_prefix18_kv": evaluate_embedding_arm("pi05_post_real_prefix18_kv", lambda p: _prefix_both(p)[1]),
        "pi05_post_real_prefix18_hid": evaluate_embedding_arm("pi05_post_real_prefix18_hid", lambda p: _prefix_both(p)[0]),
        "pi05_post_text18_kv": evaluate_embedding_arm("pi05_post_text18_kv", lambda p: _text_both(p)[1]),
        "pi05_post_text18_hid": evaluate_embedding_arm("pi05_post_text18_hid", lambda p: _text_both(p)[0]),
    }

    PI05_PART.write_text(json.dumps({"prereg_sha256": suite_sha256(), "arms": arms}, indent=2))
    print(f"[DONE] Saved {PI05_PART}", flush=True)


def interaction_bootstrap_test(
    arm_th: dict, arm_tkv: dict, arm_ph: dict, arm_pkv: dict, split: str, readout: str, n_boot: int = 5000, seed: int = 42
) -> dict:
    """Explicit 2x2 interaction test: I = (Prefix-KV - Prefix-Hid) - (Text-KV - Text-Hid) on AUROC."""
    def _get(arm):
        blk = arm[split][readout]
        return np.asarray(blk["pos_scores"], dtype=np.float64), np.asarray(blk["neg_scores"], dtype=np.float64)

    def auroc_np(p, n):
        d = p[:, None] - n[None, :]
        return float((d > 0).mean() + 0.5 * (d == 0).mean())

    p_th, n_th = _get(arm_th)
    p_tkv, n_tkv = _get(arm_tkv)
    p_ph, n_ph = _get(arm_ph)
    p_pkv, n_pkv = _get(arm_pkv)

    obs_text_rd = auroc_np(p_tkv, n_tkv) - auroc_np(p_th, n_th)
    obs_pref_rd = auroc_np(p_pkv, n_pkv) - auroc_np(p_ph, n_ph)
    obs_inter = obs_pref_rd - obs_text_rd

    rng = np.random.default_rng(seed)
    vals = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        pi = rng.integers(0, len(p_th), size=len(p_th))
        ni = rng.integers(0, len(n_th), size=len(n_th))
        t_rd = auroc_np(p_tkv[pi], n_tkv[ni]) - auroc_np(p_th[pi], n_th[ni])
        p_rd = auroc_np(p_pkv[pi], n_pkv[ni]) - auroc_np(p_ph[pi], n_ph[ni])
        vals[b] = p_rd - t_rd
    ci95 = [round(float(np.quantile(vals, 0.025)), 4), round(float(np.quantile(vals, 0.975)), 4)]
    # Two-sided bootstrap p-value for H0: interaction == 0
    p_two = float(2.0 * min((vals <= 0).mean(), (vals >= 0).mean()))
    return {
        "text_kv_minus_hid": round(obs_text_rd, 4),
        "prefix_kv_minus_hid": round(obs_pref_rd, 4),
        "interaction_diff": round(obs_inter, 4),
        "interaction_ci95": ci95,
        "p_boot_2sided": round(min(1.0, p_two), 4),
    }


def run_merge():
    sm = json.loads(SMOL_PART.read_text())
    xv = json.loads(XVLA_PART.read_text())
    p5 = json.loads(PI05_PART.read_text())

    arms = {}
    arms.update(sm["arms"])
    arms.update(xv["arms"])
    arms.update(p5["arms"])

    contrasts = [
        # SmolVLA BC retention (all 4 real-image cells)
        ("smol_bc_prefix16_kv", "smol_post_real_prefix16_kv", "smol_pre_real_prefix16_kv"),
        ("smol_bc_prefix16_hid", "smol_post_real_prefix16_hid", "smol_pre_real_prefix16_hid"),
        ("smol_bc_text16_kv", "smol_post_text16_kv", "smol_pre_text16_kv"),
        ("smol_bc_text16_hid", "smol_post_text16_hid", "smol_pre_text16_hid"),
        # SmolVLA real vs gray control
        ("smol_real_vs_gray_prefix_kv", "smol_post_gray_prefix16_kv", "smol_post_real_prefix16_kv"),
        ("smol_real_vs_gray_prefix_hid", "smol_post_gray_prefix16_hid", "smol_post_real_prefix16_hid"),
        # SmolVLA packaging/seam contrasts (real images, matched token window)
        ("smol_post_seam_text_hid_vs_prefix_kv", "smol_post_real_prefix16_kv", "smol_post_text16_hid"),
        ("smol_pre_seam_text_hid_vs_prefix_kv", "smol_pre_real_prefix16_kv", "smol_pre_text16_hid"),
        ("smol_post_input_text_vs_prefix_hid", "smol_post_real_prefix16_hid", "smol_post_text16_hid"),
        ("smol_post_readout_prefix_hid_vs_kv", "smol_post_real_prefix16_kv", "smol_post_real_prefix16_hid"),
        # X-VLA (Florence-2) BC retention & packaging
        ("xvla_bc_prefix_hid", "xvla_post_real_prefix_hid", "xvla_pre_real_prefix_hid"),
        ("xvla_bc_text_hid", "xvla_post_text_hid", "xvla_pre_text_hid"),
        ("xvla_post_input_text_vs_prefix", "xvla_post_real_prefix_hid", "xvla_post_text_hid"),
        ("xvla_pre_input_text_vs_prefix", "xvla_pre_real_prefix_hid", "xvla_pre_text_hid"),
        # pi0.5 (PaliGemma-18L) packaging/seam contrasts
        ("pi05_post_seam_text_hid_vs_prefix_kv", "pi05_post_real_prefix18_kv", "pi05_post_text18_hid"),
        ("pi05_post_input_text_vs_prefix_hid", "pi05_post_real_prefix18_hid", "pi05_post_text18_hid"),
        ("pi05_post_readout_prefix_hid_vs_kv", "pi05_post_real_prefix18_kv", "pi05_post_real_prefix18_hid"),
    ]

    tests = {}
    for split in ("prereg60", "fresh50", "heldout_clean"):
        tests[split] = {}
        for cname, a_key, b_key in contrasts:
            tests[split][cname] = {}
            for rmode in ("raw_cos", "centered_cos", "linear_probe_all"):
                ba = arms[a_key][split][rmode]
                bb = arms[b_key][split][rmode]
                tests[split][cname][rmode] = paired_auroc_stats(
                    ba["pos_scores"], ba["neg_scores"], bb["pos_scores"], bb["neg_scores"]
                )

    interactions = {}
    for split in ("prereg60", "fresh50", "heldout_clean"):
        interactions[split] = {}
        for rmode in ("raw_cos", "centered_cos", "linear_probe_all"):
            interactions[split][f"smol_post_{rmode}"] = interaction_bootstrap_test(
                arms["smol_post_text16_hid"],
                arms["smol_post_text16_kv"],
                arms["smol_post_real_prefix16_hid"],
                arms["smol_post_real_prefix16_kv"],
                split,
                rmode,
            )
            interactions[split][f"smol_pre_{rmode}"] = interaction_bootstrap_test(
                arms["smol_pre_text16_hid"],
                arms["smol_pre_text16_kv"],
                arms["smol_pre_real_prefix16_hid"],
                arms["smol_pre_real_prefix16_kv"],
                split,
                rmode,
            )
            interactions[split][f"pi05_post_{rmode}"] = interaction_bootstrap_test(
                arms["pi05_post_text18_hid"],
                arms["pi05_post_text18_kv"],
                arms["pi05_post_real_prefix18_hid"],
                arms["pi05_post_real_prefix18_kv"],
                split,
                rmode,
            )

    out = {
        "prereg_sha256": suite_sha256(),
        "weight_drift": {"smolvla": sm["weight_drift"], "xvla_florence2": xv["weight_drift"]},
        "swaps": {
            "smolvla": {"copied": sm["n_copied"], "total": sm["n_total"], "skipped": sm["skipped"]},
            "xvla": {"copied": xv["n_copied"], "total": xv["n_total"], "n_skipped": xv["n_skipped"]},
        },
        "arms": arms,
        "paired_tests": tests,
        "interactions": interactions,
    }
    FINAL_OUT.write_text(json.dumps(out, indent=2))
    print(f"\n=== MERGED DE-CONFOUNDED FACTORIAL -> {FINAL_OUT} ===")
    for cname, _, _ in contrasts:
        row = tests["prereg60"][cname]
        rc = row["raw_cos"]
        cc = row["centered_cos"]
        lp = row["linear_probe_all"]
        print(
            f"  {cname:38s} | raw: {rc['auroc_a']:.3f}->{rc['auroc_b']:.3f} (p={rc['p_perm_2sided']:.4g}, tost={rc['tost']['delta_0.10']['p_tost']:.3f}) "
            f"| ctr: {cc['auroc_a']:.3f}->{cc['auroc_b']:.3f} (p={cc['p_perm_2sided']:.4g}, tost={cc['tost']['delta_0.10']['p_tost']:.3f}) "
            f"| LP: {lp['auroc_a']:.3f}->{lp['auroc_b']:.3f} (p={lp['p_perm_2sided']:.4g})"
        )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=("smolvla", "xvla", "pi05", "merge"))
    args = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if args.stage == "smolvla":
        run_smolvla_stage(dev)
    elif args.stage == "xvla":
        run_xvla_stage(dev)
    elif args.stage == "pi05":
        run_pi05_stage(dev)
    else:
        run_merge()


if __name__ == "__main__":
    main()
