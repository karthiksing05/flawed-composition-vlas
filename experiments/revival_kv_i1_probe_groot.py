"""Experiment D: Class 2 Dual-System Counterfactual Latent Probe on GR00T N1.5.

Measures exact counterfactual Wrist -> AgentView (I1 violation) and Language -> AgentView
(over-fusion) drift and frame-grouped 5-fold CV linear decodability on GR00T N1.5 at TWO
stages across its System-2 -> System-1 seam:
  1. Eagle-2.5 VLM output (before the action head's 4-layer bidirectional latent connector)
  2. Post-connector dense latent (after head.process_backbone_output, fed directly into DiT)

Uses the exact same 30 real post-grasp agentview frames and GroupKFold CV as revival_kv_i1_probe.py.
Saves results into results/revival/kv_i1_probe.json under key "groot" (and kv_i1_probe_groot.json).
"""
from __future__ import annotations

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
from revival_kv_i1_probe import cv_linear_probe, load_real_postgrasp_frames  # noqa: E402


def find_image_spans(eagle_input_ids: torch.Tensor, tok, eagle_model) -> tuple[tuple[int, int], tuple[int, int]]:
    """Find contiguous token spans for image 0 (agentview) and image 1 (wrist) in row 0."""
    ids = eagle_input_ids[0].detach().cpu().numpy()
    cand_ids = []
    for attr in ("img_context_token_id", "image_token_index", "image_token_id"):
        v = getattr(eagle_model, attr, None)
        if v is None and hasattr(eagle_model, "config"):
            v = getattr(eagle_model.config, attr, None)
        if v is not None:
            cand_ids.append(int(v))
    for tname in ("<IMG_CONTEXT>", "<image>", "<|image_pad|>"):
        tid = tok.convert_tokens_to_ids(tname)
        if isinstance(tid, int) and tid >= 0:
            cand_ids.append(tid)
    # Fallback: most frequent token ID appearing >= 64 times (ignoring pad token)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else -1
    uniq, cnts = np.unique(ids[ids != pad_id], return_counts=True)
    for u, c in sorted(zip(uniq.tolist(), cnts.tolist()), key=lambda x: -x[1]):
        if c >= 64 and u not in cand_ids:
            cand_ids.append(u)
    for cid in cand_ids:
        pos = np.where(ids == cid)[0]
        if len(pos) < 64:
            continue
        breaks = np.where(np.diff(pos) > 1)[0] + 1
        runs = [r for r in np.split(pos, breaks) if len(r) >= 32]
        if len(runs) >= 2:
            s0 = (int(runs[0][0]), int(runs[0][-1]) + 1)
            s1 = (int(runs[1][0]), int(runs[1][-1]) + 1)
            return s0, s1
    raise AssertionError(f"Could not find >=2 image spans in eagle_input_ids (cands={cand_ids[:5]})")


@torch.no_grad()
def run_groot_probe():
    bk = load_backbone("groot", device="cuda")
    ag_frames, st_frames, ch_wrists, bt_wrists = load_real_postgrasp_frames()
    n = len(ag_frames)

    def encode_stages(obs_list):
        """Return (pre_connector_agent, post_connector_agent, post_connector_all) arrays [N, D]."""
        pre_ag, post_ag, post_all = [], [], []
        dt = torch.bfloat16 if bk.bf16 else torch.float32
        spans_logged = False
        for s in range(0, len(obs_list), 6):
            batch_obs = obs_list[s : s + 6]
            o = bk.observations(batch_obs)
            ins = {
                k: (v.to(bk.device, dtype=dt) if torch.is_floating_point(v) else v.to(bk.device))
                if torch.is_tensor(v)
                else v
                for k, v in o.eagle.items()
            }
            s0, s1 = find_image_spans(o.eagle["eagle_input_ids"], bk._tok, bk.gm.backbone.eagle_model)
            if not spans_logged:
                print(f"[groot_probe] agent_span={s0} (len={s0[1]-s0[0]}) wrist_span={s1} (len={s1[1]-s1[0]}) seq_len={o.eagle['eagle_input_ids'].shape[1]}")
                spans_logged = True
            with bk._ac():
                bo_pre = bk.gm.backbone(bk.gm.backbone.prepare_input(dict(ins)))
                f_pre = bo_pre["backbone_features"].float()  # [B, L, D]
                bo_post = bk.head.process_backbone_output(dict(bo_pre))
                f_post = bo_post["backbone_features"].float()  # [B, L, D]
                mask = bo_post["backbone_attention_mask"].bool()  # [B, L]
            pre_ag.append(f_pre[:, s0[0] : s0[1], :].mean(dim=1).cpu().numpy())
            post_ag.append(f_post[:, s0[0] : s0[1], :].mean(dim=1).cpu().numpy())
            # Also masked mean over non-wrist tokens or all tokens for diagnostics
            m_f = mask.unsqueeze(-1).float()
            post_all.append(((f_post * m_f).sum(dim=1) / m_f.sum(dim=1).clamp(min=1.0)).cpu().numpy())
        return (
            np.concatenate(pre_ag, axis=0),
            np.concatenate(post_ag, axis=0),
            np.concatenate(post_all, axis=0),
        )

    def obs_row(ag, wr, st, prompt):
        return {
            "observation/image": ag,
            "observation/wrist_image": wr,
            "observation/state": st,
            "prompt": prompt,
        }

    # --- PROBE A: Causal Wrist -> AgentView (I1 violation) ---
    prompt_a = "put the cream cheese on the plate"
    gray_w = np.full_like(ch_wrists[0], 128)
    obs_ch = [obs_row(ag_frames[i], ch_wrists[i], st_frames[i], prompt_a) for i in range(n)]
    obs_bt = [obs_row(ag_frames[i], bt_wrists[i], st_frames[i], prompt_a) for i in range(n)]
    obs_gr = [obs_row(ag_frames[i], gray_w, st_frames[i], prompt_a) for i in range(n)]

    pre_ch, post_ch, all_ch = encode_stages(obs_ch)
    pre_bt, post_bt, all_bt = encode_stages(obs_bt)
    pre_gr, post_gr, _ = encode_stages(obs_gr)

    y_bin = np.array([0] * n + [1] * n)
    probeA = {}
    for stage_name, A_ch, A_bt, A_gr in [
        ("eagle_vlm_agent", pre_ch, pre_bt, pre_gr),
        ("post_connector_agent", post_ch, post_bt, post_gr),
        ("post_connector_all", all_ch, all_bt, post_gr),
    ]:
        drift = float(np.mean(np.linalg.norm(A_ch - A_bt, axis=1) / (np.linalg.norm(A_ch, axis=1) + 1e-8)))
        acc_intact = cv_linear_probe(np.vstack([A_ch, A_bt]), y_bin, n_classes=2)
        acc_cut = cv_linear_probe(np.vstack([A_gr, A_gr]), y_bin, n_classes=2)
        probeA[stage_name] = {
            "rel_drift_ch_vs_bt": round(drift, 5),
            "probe_acc_intact": acc_intact,
            "probe_acc_prevlm_cut": acc_cut,
        }
        print(f"  [Probe A | {stage_name:22s}] drift={drift*100:6.2f}% | acc_intact={acc_intact*100:5.1f}% | acc_cut={acc_cut*100:5.1f}%")

    # --- PROBE B: Causal Language -> AgentView (Over-Fusion) ---
    prompts_b = [
        "put the cream cheese on the plate",
        "put the cream cheese on the stove",
        "put the cream cheese on top of the cabinet",
        "put the cream cheese in the bowl",
    ]
    pre_b, post_b = [], []
    for p in prompts_b:
        obs_p = [obs_row(ag_frames[i], ch_wrists[i], st_frames[i], p) for i in range(n)]
        pr, po, _ = encode_stages(obs_p)
        pre_b.append(pr)
        post_b.append(po)
    y_4 = np.concatenate([np.full(n, c, dtype=int) for c in range(4)])

    probeB = {}
    for stage_name, arrs in [("eagle_vlm_agent", pre_b), ("post_connector_agent", post_b)]:
        drifts = []
        for i in range(4):
            for j in range(i + 1, 4):
                drifts.append(
                    float(np.mean(np.linalg.norm(arrs[i] - arrs[j], axis=1) / (np.linalg.norm(arrs[i], axis=1) + 1e-8)))
                )
        mean_drift = float(np.mean(drifts))
        acc_4 = cv_linear_probe(np.vstack(arrs), y_4, n_classes=4)
        probeB[stage_name] = {
            "rel_drift_lang": round(mean_drift, 5),
            "probe_acc_4way": acc_4,
        }
        print(f"  [Probe B | {stage_name:22s}] drift={mean_drift*100:6.2f}% | acc_4way={acc_4*100:5.1f}%")

    res = {"model": "groot", "n_frames": n, "probeA_wrist_to_agent": probeA, "probeB_lang_to_agent": probeB}
    out_dir = Path("/coc/flash10/ksingara3/flawed-composition-vlas/results/revival")
    with open(out_dir / "kv_i1_probe_groot.json", "w") as f:
        json.dump(res, f, indent=2)
    # Also merge cleanly into kv_i1_probe.json
    main_p = out_dir / "kv_i1_probe.json"
    if main_p.exists():
        all_d = json.load(open(main_p))
        all_d["groot"] = res
        with open(main_p, "w") as f:
            json.dump(all_d, f, indent=2)
    print(f"Saved {out_dir / 'kv_i1_probe_groot.json'} and merged into {main_p}")


if __name__ == "__main__":
    run_groot_probe()
