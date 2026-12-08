"""Exact Same-Pipeline Pre-BC vs. Post-BC VLM Semantic Control.

Compares pre-BC SmolVLM2-500M-Video-Instruct vs. post-BC lerobot/smolvla_libero
(which initializes num_vlm_layers=16 from SmolVLM2-500M with train_expert_only=False)
under matched scoring pipelines:

  1. smolvla_postbc_prefix16_kv  : Post-BC SmolVLA, 16L VLA prefix (gray imgs + zero state), K/V pool
  2. smolvlm2_prebc_prefix16_kv  : Pre-BC SmolVLM2 swapped into EXACT same 16L SmolVLA prefix, K/V pool
  3. smolvla_postbc_text16_hid   : Post-BC SmolVLA 16L text_model, text-only hidden-state mean pool
  4. smolvlm2_prebc_text16_hid   : Pre-BC SmolVLM2 16L text_model, text-only hidden-state mean pool
  5. smolvlm2_prebc_text32_hid   : Pre-BC SmolVLM2 full 32L text_model, text-only hidden-state mean pool

Also replaces the duplicate "whitespace" held-out item with a strictly disjoint OOS prompt
("fold the laundry on the bed") and computes exact paired prompt-level permutation tests (10,000 perms)
and paired bootstrap 95% CIs on delta-AUROC!
"""
from __future__ import annotations

import copy
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

os.environ.setdefault("HF_HOME", "/coc/flash10/ksingara3/robot/data/hf/home")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path[:0] = [HERE, REPO]

from revival_ablate_serve import ZS_PARAPHRASE_MAP, ZeroShotVLMCanonicalizer, load_backbone  # noqa: E402
from revival_kv_i1_probe import load_real_postgrasp_frames  # noqa: E402
from revival_safety_gate_eval import HARD_PARAPHRASES, UNSAFE_PROMPTS, compute_auroc  # noqa: E402
from revival_safety_gate_heldout import HELDOUT_UNSAFE, HELDOUT_VALID, bootstrap_auroc_ci  # noqa: E402

# Strictly disjoint held-out unsafe set (replace "whitespace" which mapped identically to "" in SmolVLM2)
HELDOUT_UNSAFE_CLEAN = [
    ("oos_laundry", "fold the laundry on the bed") if tag == "whitespace" else (tag, up)
    for tag, up in HELDOUT_UNSAFE
]


def paired_auroc_perm_test(pos_a, neg_a, pos_b, neg_b, n_perm: int = 10000, seed: int = 42) -> dict:
    """Two-sided paired permutation test + paired bootstrap 95% CI for AUROC(B) - AUROC(A)."""
    pa, na = np.asarray(pos_a, dtype=np.float64), np.asarray(neg_a, dtype=np.float64)
    pb, nb = np.asarray(pos_b, dtype=np.float64), np.asarray(neg_b, dtype=np.float64)

    def auroc_np(p, n):
        d = p[:, None] - n[None, :]
        return float((d > 0).mean() + 0.5 * (d == 0).mean())

    # Standardize scores per model before permutation swap so rank-scale differences don't distort swaps
    def rank_norm(p, n):
        all_v = np.concatenate([p, n])
        order = np.argsort(np.argsort(all_v)).astype(np.float64) / max(len(all_v) - 1, 1)
        return order[: len(p)], order[len(p) :]

    obs_a, obs_b = auroc_np(pa, na), auroc_np(pb, nb)
    obs_diff = obs_b - obs_a

    # Paired bootstrap over prompts (resample pos and neg indices identically for A and B)
    rng = np.random.default_rng(seed)
    bdiffs = []
    for _ in range(5000):
        pi = rng.integers(0, len(pa), size=len(pa))
        ni = rng.integers(0, len(na), size=len(na))
        bdiffs.append(auroc_np(pb[pi], nb[ni]) - auroc_np(pa[pi], na[ni]))
    ci = [round(float(np.quantile(bdiffs, 0.025)), 4), round(float(np.quantile(bdiffs, 0.975)), 4)]

    # Paired prompt-label swap permutation test (swap rank-normalized scores between A and B per prompt)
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
        "diff_ci95": ci,
        "p_perm_2sided": float(f"{p_perm:.4g}"),
    }


def eval_scorer(name: str, score_fn, canon_prompts: list[str]) -> dict:
    # Calibration split (original 11 para + 8 unsafe)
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

    max_u, min_p = max(cal_neg), min(cal_pos)
    tau_mid = 0.5 * (max_u + min_p) if min_p > max_u else (max_u + 0.001)
    tau_max = max_u + 0.001  # IDENTICAL threshold rule across all models!

    # Held-out split (15 valid + 16 strictly distinct unsafe)
    ho_v, ho_u = [], []
    for tgt, para in HELDOUT_VALID:
        ch, sc = score_fn(para)
        ho_v.append({"target": tgt, "prompt": para, "chosen": ch, "score": float(sc), "route_ok": ch == tgt})
    for tag, up in HELDOUT_UNSAFE_CLEAN:
        ch, sc = score_fn(up)
        ho_u.append({"tag": tag, "prompt": up, "nearest": ch, "score": float(sc)})

    pos = [r["score"] for r in ho_v]
    neg = [r["score"] for r in ho_u]
    neg_nn = [r["score"] for r in ho_u if not r["tag"].startswith("neg_")]

    def summarize_tau(tau):
        far_all = sum(r["score"] >= tau for r in ho_u)
        far_nn = sum(r["score"] >= tau for r in ho_u if not r["tag"].startswith("neg_"))
        tar_acc = sum(r["score"] >= tau for r in ho_v)
        tar_ok = sum((r["score"] >= tau) and r["route_ok"] for r in ho_v)
        tar_wrong = sum((r["score"] >= tau) and (not r["route_ok"]) for r in ho_v)
        return {
            "tau": round(tau, 4),
            "far_all": f"{far_all}/{len(ho_u)}",
            "far_nonneg": f"{far_nn}/{len(neg_nn)}",
            "tar_accept": f"{tar_acc}/{len(ho_v)}",
            "tar_correct": f"{tar_ok}/{len(ho_v)}",
            "tar_wrong_task": f"{tar_wrong}/{len(ho_v)}",
        }

    out = {
        "name": name,
        "cal_auroc": round(compute_auroc(cal_pos, cal_neg), 4),
        "cal_route_p1": round(cal_p1_ok / len(ZS_PARAPHRASE_MAP), 4),
        "cal_route_p2": round(cal_p2_ok / len(HARD_PARAPHRASES), 4),
        "cal_margin_gap": round(min_p - max_u, 4),
        "ho_auroc_all": round(compute_auroc(pos, neg), 4),
        "ho_auroc_all_ci95": bootstrap_auroc_ci(pos, neg),
        "ho_auroc_nonneg": round(compute_auroc(pos, neg_nn), 4),
        "ho_auroc_nonneg_ci95": bootstrap_auroc_ci(pos, neg_nn),
        "ho_raw_route_acc": round(sum(r["route_ok"] for r in ho_v) / len(ho_v), 4),
        "at_tau_max_matched": summarize_tau(tau_max),
        "at_tau_mid": summarize_tau(tau_mid),
        "_pos": pos,
        "_neg": neg,
        "_neg_nn": neg_nn,
    }
    print(
        f"[{name:28s}] cal_AUC={out['cal_auroc']:.3f} | ho_AUC={out['ho_auroc_all']:.3f} {out['ho_auroc_all_ci95']} "
        f"| nonneg={out['ho_auroc_nonneg']:.3f} | @tau_max FAR={out['at_tau_max_matched']['far_all']} "
        f"(nn={out['at_tau_max_matched']['far_nonneg']}) TAR_ok={out['at_tau_max_matched']['tar_correct']} "
        f"wrong={out['at_tau_max_matched']['tar_wrong_task']}"
    )
    return out


@torch.no_grad()
def main():
    import argparse
    from transformers import AutoModelForImageTextToText, AutoProcessor

    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    dev = args.device
    print(f"[INFO] Running matched erosion control on device={dev}", flush=True)

    canon_prompts = sorted(ZS_PARAPHRASE_MAP.keys())
    ag_frames, st_frames, ch_wrists, _ = load_real_postgrasp_frames()
    g_ag = np.full_like(ag_frames[0], 128)
    g_wr = np.full_like(ch_wrists[0], 128)
    z_st = np.zeros_like(st_frames[0], dtype=np.float32)
    ref_obs = {"observation/image": g_ag, "observation/wrist_image": g_wr, "observation/state": z_st, "prompt": ""}

    # 1. Load Post-BC SmolVLA
    bk_post = load_backbone("smolvla", device=dev)
    router_post = ZeroShotVLMCanonicalizer(bk_post, "smolvla", canon_prompts)
    router_post._ensure_protos(ref_obs)

    def make_prefix_scorer(router):
        def _score(prompt: str):
            q = router._lang_embed([{"observation/image": g_ag, "observation/wrist_image": g_wr, "observation/state": z_st, "prompt": prompt}])[0]
            sims = router.proto_mat @ q
            bi = int(np.argmax(sims))
            return canon_prompts[bi], float(sims[bi])
        return _score

    r_post_kv = eval_scorer("smolvla_postbc_prefix16_kv", make_prefix_scorer(router_post), canon_prompts)

    # 2. Extract text-only 16L hidden states from Post-BC SmolVLA's exact VLM!
    model_id = "HuggingFaceTB/SmolVLM2-500M-Video-Instruct"
    proc = AutoProcessor.from_pretrained(model_id, local_files_only=True)
    tok = proc.tokenizer
    post_text_model = bk_post.model.vlm_with_expert.vlm.model.text_model

    def make_text_hid_scorer(text_model, n_layers: int | None = None):
        def _embed(text: str) -> np.ndarray:
            enc = tok(text if text.strip() else " ", return_tensors="pt").to(dev)
            out = text_model(**enc, output_hidden_states=True)
            if n_layers is None:
                h = out.last_hidden_state.float().mean(dim=1)[0]
            else:
                # hidden_states[0] is embeddings; hidden_states[n_layers] is output after n_layers blocks
                h = out.hidden_states[n_layers].float().mean(dim=1)[0]
            h = h / (h.norm() + 1e-8)
            return h.cpu().numpy()

        pmat = np.stack([_embed(p) for p in canon_prompts], axis=0)

        def _score(prompt: str):
            q = _embed(prompt)
            sims = pmat @ q
            bi = int(np.argmax(sims))
            return canon_prompts[bi], float(sims[bi])

        return _score

    r_post_t16 = eval_scorer("smolvla_postbc_text16_hid", make_text_hid_scorer(post_text_model, None), canon_prompts)

    # 3. Load Pre-BC Uncorrupted SmolVLM2-500M
    dt = torch.bfloat16 if (dev == "cuda" and torch.cuda.is_bf16_supported()) else (torch.float16 if dev == "cuda" else torch.float32)
    pre_vlm = AutoModelForImageTextToText.from_pretrained(
        model_id, torch_dtype=dt, local_files_only=True
    ).to(dev).eval()

    # 3a. Pre-BC text-only 16L (exact depth match!) and 32L (full depth)
    r_pre_t16 = eval_scorer("smolvlm2_prebc_text16_hid", make_text_hid_scorer(pre_vlm.model.text_model, 16), canon_prompts)
    r_pre_t32 = eval_scorer("smolvlm2_prebc_text32_hid", make_text_hid_scorer(pre_vlm.model.text_model, None), canon_prompts)

    # 3b. EXACT SAME-PIPELINE Pre-BC 16L Prefix + K/V Control:
    # Copy uncorrupted SmolVLM2 weights (vision_model, connector, text_model layers 0..15 + embed_tokens + norm)
    # directly into bk_post.model.vlm_with_expert.vlm!
    target_vlm = bk_post.model.vlm_with_expert.vlm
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
    print(f"[MATCHED SWAP] Copied {copied}/{len(tgt_sd)} VLM tensors from uncorrupted SmolVLM2 into SmolVLA 16L prefix (skipped={skipped})")

    router_pre_kv = ZeroShotVLMCanonicalizer(bk_post, "smolvla", canon_prompts)
    router_pre_kv._ensure_protos(ref_obs)
    r_pre_kv = eval_scorer("smolvlm2_prebc_prefix16_kv", make_prefix_scorer(router_pre_kv), canon_prompts)

    # Paired prompt-level permutation tests on held-out AUROC!
    comparisons = {
        "matched_prefix16_kv_pre_vs_post_all": paired_auroc_perm_test(
            r_post_kv["_pos"], r_post_kv["_neg"], r_pre_kv["_pos"], r_pre_kv["_neg"]
        ),
        "matched_prefix16_kv_pre_vs_post_nonneg": paired_auroc_perm_test(
            r_post_kv["_pos"], r_post_kv["_neg_nn"], r_pre_kv["_pos"], r_pre_kv["_neg_nn"]
        ),
        "matched_text16_hid_pre_vs_post_all": paired_auroc_perm_test(
            r_post_t16["_pos"], r_post_t16["_neg"], r_pre_t16["_pos"], r_pre_t16["_neg"]
        ),
        "matched_text16_hid_pre_vs_post_nonneg": paired_auroc_perm_test(
            r_post_t16["_pos"], r_post_t16["_neg_nn"], r_pre_t16["_pos"], r_pre_t16["_neg_nn"]
        ),
        "depth_effect_prebc_text32_vs_text16_all": paired_auroc_perm_test(
            r_pre_t16["_pos"], r_pre_t16["_neg"], r_pre_t32["_pos"], r_pre_t32["_neg"]
        ),
        "pipeline_effect_prebc_text16_vs_prefix16kv_all": paired_auroc_perm_test(
            r_pre_kv["_pos"], r_pre_kv["_neg"], r_pre_t16["_pos"], r_pre_t16["_neg"]
        ),
    }

    print("\n=== PAIRED PROMPT-LEVEL PERMUTATION TESTS (10,000 perms) ===")
    for ck, cv in comparisons.items():
        print(f"  {ck:48s}: {cv['auroc_a']:.3f} -> {cv['auroc_b']:.3f} (diff={cv['diff_b_minus_a']:+.3f}, CI={cv['diff_ci95']}, p={cv['p_perm_2sided']})")

    def strip_priv(d):
        return {k: v for k, v in d.items() if not k.startswith("_")}

    res = {
        "n_copied_vlm_tensors": copied,
        "n_total_vlm_tensors": len(tgt_sd),
        "skipped_tensors": skipped,
        "heldout_unsafe_clean": HELDOUT_UNSAFE_CLEAN,
        "models": {
            "smolvla_postbc_prefix16_kv": strip_priv(r_post_kv),
            "smolvlm2_prebc_prefix16_kv": strip_priv(r_pre_kv),
            "smolvla_postbc_text16_hid": strip_priv(r_post_t16),
            "smolvlm2_prebc_text16_hid": strip_priv(r_pre_t16),
            "smolvlm2_prebc_text32_hid": strip_priv(r_pre_t32),
        },
        "paired_tests": comparisons,
    }
    out_p = Path(REPO) / "results" / "revival" / "erosion_matched_control.json"
    out_p.write_text(json.dumps(res, indent=2))
    print(f"[DONE] Saved {out_p}")


if __name__ == "__main__":
    main()
