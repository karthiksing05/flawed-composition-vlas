"""Experiment #2: Counterfactual Representational I1 Leakage & VLM Over-Fusion Probe.

Directly quantifies Invariant (I1) violation and cross-modal over-fusion inside the frozen VLM
prefix KV caches of pi0.5 (PaliGemma, 18 layers) and SmolVLA (SmolVLM-2, 16 layers), using
strictly bit-for-bit counterfactual inputs:

  Probe A (Causal Wrist -> AgentView I1 Bleed):
    Hold third-person agentview image I_agent and prompt L 100% IDENTICAL; vary ONLY the wrist
    image between real post-grasp held-cheese wrist frames (y=0) and real post-grasp held-bottle
    wrist frames (y=1). Measure strictly on AGENTVIEW KV tokens (excluding wrist & language):
      1. Relative KV drift: ||KV_agent(w_cheese) - KV_agent(w_bottle)||_F / ||KV_agent(w_cheese)||_F
      2. 5-fold CV linear probe accuracy decoding held object (chance = 50%, ideal I1 = 50%)
      3. Compare intact vs. pre-VLM wrist_postgrasp (neutral gray -> exact 0 drift, 50% acc).

  Probe B (Causal Language -> AgentView Over-Fusion):
    Hold BOTH I_agent and I_wrist 100% IDENTICAL; vary ONLY the language prompt across 4 target
    receptacles (plate, stove, cabinet, bowl). Measure strictly on AGENTVIEW KV tokens (excluding
    all language tokens):
      1. Relative KV drift across prompt pairs
      2. 5-fold CV linear probe accuracy decoding target receptacle (4 classes, chance = 25%).

Explains from first principles why attn_mask_lang preserves 100% known accuracy on pi0.5 while
collapsing SmolVLA to 0% (p = 2.0e-13), and why post-VLM attn_mask_wrist fails on cheese (p = 0.0034).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path[:0] = [HERE, REPO, "/coc/flash10/ksingara3/robot/openpi/src"]

from revival_ablate_serve import load_backbone  # noqa: E402


def extract_agent_kv_per_layer(pre, model_name: str) -> list[np.ndarray]:
    """Return list of per-layer mean-pooled [B, D] representations over AGENTVIEW KV tokens ONLY."""
    kv = pre.kv
    out = []
    if model_name == "pi05":
        # DynamicCache: key_cache[l] is [B, H, P, D], agentview is tokens [0:256]
        n_layers = len(kv.key_cache)
        for l in range(n_layers):
            k = kv.key_cache[l][:, :, :256, :].float()  # [B, H, 256, D]
            v = kv.value_cache[l][:, :, :256, :].float()
            # Mean over agentview spatial tokens -> flatten heads & dim -> [B, 2*H*D]
            feat = torch.cat([k.mean(dim=2).flatten(1), v.mean(dim=2).flatten(1)], dim=1)
            out.append(feat.detach().cpu().numpy())
    elif model_name == "smolvla":
        # dict[layer_idx -> {"key_states": [B, P, H, D], "value_states": [B, P, H, D]}], agentview is [0:64]
        keys = sorted(kv.keys())
        for l in keys:
            k = kv[l]["key_states"][:, :64, :, :].float()  # [B, 64, H, D]
            v = kv[l]["value_states"][:, :64, :, :].float()
            feat = torch.cat([k.mean(dim=1).flatten(1), v.mean(dim=1).flatten(1)], dim=1)
            out.append(feat.detach().cpu().numpy())
    else:
        raise ValueError(model_name)
    return out


def cv_linear_probe(X: np.ndarray, y: np.ndarray, n_classes: int, k_folds: int = 5) -> float:
    """Frame-grouped L2-regularized linear probe (GroupKFold over the N unique agentview frames)
    so counterfactual variants of the same frame NEVER split across train and test."""
    n_total = len(y)
    n_frames = n_total // n_classes
    rng = np.random.default_rng(42)
    frame_perm = rng.permutation(n_frames)
    frame_folds = np.array_split(frame_perm, k_folds)
    correct, total = 0, 0
    for f in range(k_folds):
        te_frames = frame_folds[f]
        tr_frames = np.concatenate([frame_folds[ff] for ff in range(k_folds) if ff != f])
        # Expand frame indices across all n_classes counterfactual copies (block-stacked [c0, c1, ...])
        te = np.concatenate([c * n_frames + te_frames for c in range(n_classes)])
        tr = np.concatenate([c * n_frames + tr_frames for c in range(n_classes)])
        Xtr, Xte = X[tr], X[te]
        ytr, yte = y[tr], y[te]
        # Check whether counterfactual classes actually differ on training frames
        diffs = [np.linalg.norm(Xtr[: len(tr_frames)] - Xtr[c * len(tr_frames) : (c + 1) * len(tr_frames)])
                 for c in range(1, n_classes)]
        if max(diffs) < 1e-7:
            return round(1.0 / n_classes, 4)
        mu = Xtr.mean(axis=0, keepdims=True)
        sd = Xtr.std(axis=0, keepdims=True)
        Xtr_n = (Xtr - mu) / (sd + 1e-6)
        Xte_n = (Xte - mu) / (sd + 1e-6)
        Ytr = np.eye(n_classes, dtype=np.float64)[ytr]
        lam = 10.0 * Xtr_n.shape[1] / max(1, len(tr))
        K = Xtr_n @ Xtr_n.T + lam * np.eye(len(tr))
        alpha = np.linalg.solve(K, Ytr)
        preds = (Xte_n @ Xtr_n.T @ alpha).argmax(axis=1)
        correct += int((preds == yte).sum())
        total += len(yte)
    return round(correct / max(1, total), 4)


def load_real_postgrasp_frames():
    """Extract real post-grasp agentview and wrist frames from our saved LIBERO rollouts."""
    vdir = Path("/coc/flash10/ksingara3/flawed-composition-vlas/results/revival/blog_videos")
    ch_npz = sorted((vdir / "v1_pi05_cheese_intact_rec").glob("*.npz"))[0]
    bt_npz = sorted((vdir / "v3_pi05_bottle_intact_br2_rec").glob("*.npz"))[0]
    d_ch = np.load(ch_npz, allow_pickle=True)
    d_bt = np.load(bt_npz, allow_pickle=True)

    # Sample 30 post-grasp frames from each (t=55..135 for cheese, t=45..98 for bottle)
    ch_idx = np.linspace(55, min(145, len(d_ch["wrist"]) - 1), 30, dtype=int)
    bt_idx = np.linspace(45, min(98, len(d_bt["wrist"]) - 1), 30, dtype=int)

    cheese_wrists = [d_ch["wrist"][i] for i in ch_idx]
    bottle_wrists = [d_bt["wrist"][i] for i in bt_idx]
    # 30 diverse third-person agentview frames (15 from each rollout) + matching proprio states
    ag_frames = [d_ch["image"][i] for i in ch_idx[:15]] + [d_bt["image"][i] for i in bt_idx[:15]]
    st_frames = [d_ch["state"][i] for i in ch_idx[:15]] + [d_bt["state"][i] for i in bt_idx[:15]]
    return ag_frames, st_frames, cheese_wrists, bottle_wrists


def run_probe_for_model(model_name: str):
    bk = load_backbone(model_name, device="cuda")
    ag_frames, st_frames, ch_wrists, bt_wrists = load_real_postgrasp_frames()
    n = len(ag_frames)  # 30 identical agentview frames

    def encode_batch(obs_list):
        # Batch in chunks of 10 to keep VRAM tiny
        layer_feats = None
        for s in range(0, len(obs_list), 10):
            chunk = obs_list[s : s + 10]
            o = bk.observations(chunk)
            pre = bk.prefix(o)
            lf = extract_agent_kv_per_layer(pre, model_name)
            if layer_feats is None:
                layer_feats = [[f] for f in lf]
            else:
                for l, f in enumerate(lf):
                    layer_feats[l].append(f)
        return [np.concatenate(fs, axis=0) for fs in layer_feats]

    # --- PROBE A: Causal Wrist -> AgentView I1 Bleed ---
    # Hold agentview & prompt ("put the cream cheese on the plate") 100% IDENTICAL; vary ONLY wrist!
    prompt_fixed = "put the cream cheese on the plate"
    obs_ch = [{"observation/image": ag_frames[i], "observation/wrist_image": ch_wrists[i],
               "observation/state": st_frames[i], "prompt": prompt_fixed} for i in range(n)]
    obs_bt = [{"observation/image": ag_frames[i], "observation/wrist_image": bt_wrists[i],
               "observation/state": st_frames[i], "prompt": prompt_fixed} for i in range(n)]
    obs_gray = [{"observation/image": ag_frames[i], "observation/wrist_image": np.full_like(ch_wrists[i], 128),
                 "observation/state": st_frames[i], "prompt": prompt_fixed} for i in range(n)]

    F_ch = encode_batch(obs_ch)
    F_bt = encode_batch(obs_bt)
    F_gr = encode_batch(obs_gray)

    n_layers = len(F_ch)
    probeA_layers = []
    y_bin = np.array([0] * n + [1] * n)
    for l in range(n_layers):
        rel_drift = float(np.linalg.norm(F_ch[l] - F_bt[l]) / (np.linalg.norm(F_ch[l]) + 1e-8))
        rel_drift_gray = float(np.linalg.norm(F_ch[l] - F_gr[l]) / (np.linalg.norm(F_ch[l]) + 1e-8))
        acc_intact = cv_linear_probe(np.concatenate([F_ch[l], F_bt[l]], axis=0), y_bin, n_classes=2)
        # Under pre-VLM wrist_postgrasp, both inputs receive neutral gray -> exact 0 drift, 0.500 chance
        acc_prevlm = cv_linear_probe(np.concatenate([F_gr[l], F_gr[l]], axis=0), y_bin, n_classes=2)
        probeA_layers.append({
            "layer": l,
            "rel_kv_drift_ch_vs_bt": round(rel_drift, 5),
            "rel_kv_drift_ch_vs_gray": round(rel_drift_gray, 5),
            "probe_acc_intact": acc_intact,
            "probe_acc_prevlm_cut": acc_prevlm,
        })

    # --- PROBE B: Causal Language -> AgentView Over-Fusion ---
    # Hold BOTH agentview AND wrist 100% IDENTICAL; vary ONLY language across 4 target receptacles!
    prompts_4 = [
        "put the cream cheese on the plate",
        "put the cream cheese on the stove",
        "put the cream cheese on top of the cabinet",
        "put the cream cheese in the bowl",
    ]
    F_lang = []
    for pr in prompts_4:
        obs_p = [{"observation/image": ag_frames[i], "observation/wrist_image": ch_wrists[i],
                  "observation/state": st_frames[i], "prompt": pr} for i in range(n)]
        F_lang.append(encode_batch(obs_p))

    probeB_layers = []
    y_4 = np.concatenate([np.full(n, c, dtype=int) for c in range(4)])
    for l in range(n_layers):
        # Mean pairwise relative KV drift across the 4 prompts
        drifts = []
        for a in range(4):
            for b in range(a + 1, 4):
                drifts.append(float(np.linalg.norm(F_lang[a][l] - F_lang[b][l]) / (np.linalg.norm(F_lang[a][l]) + 1e-8)))
        X_4 = np.concatenate([F_lang[c][l] for c in range(4)], axis=0)
        acc_4 = cv_linear_probe(X_4, y_4, n_classes=4)
        probeB_layers.append({
            "layer": l,
            "rel_kv_drift_lang": round(float(np.mean(drifts)), 5),
            "probe_acc_target4": acc_4,
        })

    res = {
        "model": model_name,
        "n_layers": n_layers,
        "n_frames_per_class": n,
        "probeA_wrist_to_agent": probeA_layers,
        "probeB_lang_to_agent": probeB_layers,
        "summary": {
            "final_layer_wrist_to_agent_drift": probeA_layers[-1]["rel_kv_drift_ch_vs_bt"],
            "final_layer_wrist_to_agent_acc": probeA_layers[-1]["probe_acc_intact"],
            "max_layer_wrist_to_agent_acc": max(x["probe_acc_intact"] for x in probeA_layers),
            "prevlm_cut_acc": probeA_layers[-1]["probe_acc_prevlm_cut"],
            "final_layer_lang_to_agent_drift": probeB_layers[-1]["rel_kv_drift_lang"],
            "final_layer_lang_to_agent_acc": probeB_layers[-1]["probe_acc_target4"],
            "max_layer_lang_to_agent_acc": max(x["probe_acc_target4"] for x in probeB_layers),
        },
    }
    print(f"\n=== [{model_name}] COUNTERFACTUAL VLM PREFIX-KV I1 PROBE SUMMARY ===")
    for k, v in res["summary"].items():
        print(f"  {k:36s}: {v}")
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=("pi05", "smolvla"))
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    res = run_probe_for_model(args.model)
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    existing = json.load(open(out_p)) if out_p.exists() else {}
    existing[args.model] = res
    with open(out_p, "w") as f:
        json.dump(existing, f, indent=2)
    print(f"Saved {args.model} probe results to {out_p}")


if __name__ == "__main__":
    main()
