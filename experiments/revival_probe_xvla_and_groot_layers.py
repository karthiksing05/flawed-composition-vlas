"""Test 3: Complete 4/4 Internal Representational Probing Matrix.
  Part A: GR00T N1.5 layer-by-layer counterfactual probe across its 4-layer bidirectional dense latent connector
          (L0 = Eagle-2.5 VLM output -> L1 -> L2 -> L3 -> L4 = Connector output into DiT).
  Part B: X-VLA (880M Florence-2 + Soft-Prompted DiT) counterfactual Probe A (Wrist -> AgentView) &
          Probe B (Lang -> AgentView) across Florence-2 encoder layers (L0..L11) AND DiT output tokens.

Uses the exact same 30 real post-grasp frames and frame-grouped 5-fold CV (GroupKFold) as revival_kv_i1_probe.py.
Saves results into results/revival/kv_i1_probe_v2.json.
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
from revival_kv_i1_probe import cv_linear_probe, load_real_postgrasp_frames  # noqa: E402
from revival_kv_i1_probe_groot import find_image_spans  # noqa: E402


def obs_row(ag, wr, st, prompt):
    return {
        "observation/image": ag,
        "observation/wrist_image": wr,
        "observation/state": st,
        "prompt": prompt,
    }


@torch.no_grad()
def run_groot_connector_layers():
    print("=== [Test 3A] GR00T N1.5 4-Layer Bidirectional Connector Layer-by-Layer Probe ===")
    bk = load_backbone("groot", device="cuda")
    ag_frames, st_frames, ch_wrists, bt_wrists = load_real_postgrasp_frames()
    n = len(ag_frames)

    # Locate the transformer blocks inside head.vl_self_attention (or process_backbone_output)
    conn = getattr(bk.head, "vl_self_attention", None)
    blocks = None
    if conn is not None:
        for attr in ("transformer_blocks", "layers", "blocks"):
            cand = getattr(conn, attr, None)
            if cand is not None and len(cand) > 0:
                blocks = cand
                print(f"[groot_layers] Found {len(blocks)} connector blocks at head.vl_self_attention.{attr}")
                break
    if blocks is None:
        print("[groot_layers] Inspecting head children:", [n for n, _ in bk.head.named_children()])
        raise RuntimeError("Could not locate GR00T connector blocks")

    def encode_all_layers(obs_list):
        n_layers = len(blocks)
        # Stage 0 = Eagle VLM pre-connector; Stage 1..n_layers = after each connector block; Stage final = process_backbone_output
        buckets = {f"L{i}": [] for i in range(n_layers + 1)}
        buckets["post_final"] = []
        dt = torch.bfloat16 if bk.bf16 else torch.float32

        for s in range(0, len(obs_list), 6):
            batch_obs = obs_list[s : s + 6]
            o = bk.observations(batch_obs)
            ins = {
                k: (v.to(bk.device, dtype=dt) if torch.is_floating_point(v) else v.to(bk.device))
                if torch.is_tensor(v)
                else v
                for k, v in o.eagle.items()
            }
            s0, _ = find_image_spans(o.eagle["eagle_input_ids"], bk._tok, bk.gm.backbone.eagle_model)

            layer_caps = {}
            handles = []
            for li, blk in enumerate(blocks):
                def _make_hook(idx):
                    def _hk(_mod, _inp, out):
                        t = out[0] if isinstance(out, tuple) else out
                        layer_caps[idx] = t.detach().float()
                    return _hk
                handles.append(blk.register_forward_hook(_make_hook(li + 1)))

            try:
                with bk._ac():
                    bo_pre = bk.gm.backbone(bk.gm.backbone.prepare_input(dict(ins)))
                    f_pre = bo_pre["backbone_features"].float()
                    bo_post = bk.head.process_backbone_output(dict(bo_pre))
                    f_post = bo_post["backbone_features"].float()
            finally:
                for h in handles:
                    h.remove()

            buckets["L0"].append(f_pre[:, s0[0] : s0[1], :].mean(dim=1).cpu().numpy())
            for li in range(1, n_layers + 1):
                fl = layer_caps[li]
                buckets[f"L{li}"].append(fl[:, s0[0] : s0[1], :].mean(dim=1).cpu().numpy())
            buckets["post_final"].append(f_post[:, s0[0] : s0[1], :].mean(dim=1).cpu().numpy())

        return {k: np.concatenate(v, axis=0) for k, v in buckets.items()}

    prompt_a = "put the cream cheese on the plate"
    gray_w = np.full_like(ch_wrists[0], 128)
    b_ch = encode_all_layers([obs_row(ag_frames[i], ch_wrists[i], st_frames[i], prompt_a) for i in range(n)])
    b_bt = encode_all_layers([obs_row(ag_frames[i], bt_wrists[i], st_frames[i], prompt_a) for i in range(n)])
    b_gr = encode_all_layers([obs_row(ag_frames[i], gray_w, st_frames[i], prompt_a) for i in range(n)])

    y_bin = np.array([0] * n + [1] * n)
    probeA = {}
    for k in b_ch.keys():
        drift = float(np.mean(np.linalg.norm(b_ch[k] - b_bt[k], axis=1) / (np.linalg.norm(b_ch[k], axis=1) + 1e-8)))
        acc = cv_linear_probe(np.vstack([b_ch[k], b_bt[k]]), y_bin, n_classes=2)
        acc_cut = cv_linear_probe(np.vstack([b_gr[k], b_gr[k]]), y_bin, n_classes=2)
        probeA[k] = {"rel_drift": round(drift, 5), "acc_intact": acc, "acc_cut": acc_cut}
        print(f"  [GR00T Probe A | {k:10s}] drift={drift*100:6.2f}% | acc={acc*100:5.1f}% | cut={acc_cut*100:5.1f}%")

    prompts_b = [
        "put the cream cheese on the plate",
        "put the cream cheese on the stove",
        "put the cream cheese on top of the cabinet",
        "put the cream cheese in the bowl",
    ]
    b_langs = [encode_all_layers([obs_row(ag_frames[i], ch_wrists[i], st_frames[i], p) for i in range(n)]) for p in prompts_b]
    y_4 = np.concatenate([np.full(n, c, dtype=int) for c in range(4)])
    probeB = {}
    for k in b_ch.keys():
        arrs = [bl[k] for bl in b_langs]
        drifts = []
        for i in range(4):
            for j in range(i + 1, 4):
                drifts.append(np.mean(np.linalg.norm(arrs[i] - arrs[j], axis=1) / (np.linalg.norm(arrs[i], axis=1) + 1e-8)))
        drift = float(np.mean(drifts))
        acc = cv_linear_probe(np.vstack(arrs), y_4, n_classes=4)
        probeB[k] = {"rel_drift": round(drift, 5), "acc_4way": acc}
        print(f"  [GR00T Probe B | {k:10s}] drift={drift*100:6.2f}% | acc_4way={acc*100:5.1f}%")

    return {"n_frames": n, "n_connector_layers": len(blocks), "probeA_wrist_to_agent": probeA, "probeB_lang_to_agent": probeB}


@torch.no_grad()
def run_xvla_probe():
    print("=== [Test 3B] X-VLA (880M Florence-2 + Soft-Prompted DiT) Counterfactual Probe ===")
    bk = load_backbone("xvla", device="cuda")
    ag_frames, st_frames, ch_wrists, bt_wrists = load_real_postgrasp_frames()
    n = len(ag_frames)
    enc_layers = bk.model.vlm.language_model.model.encoder.layers
    print(f"[xvla_probe] Florence-2 encoder layers: {len(enc_layers)}")

    def encode_xvla(obs_list):
        # Capture:
        #   - vlm_L0..vlm_L{K-1}: Florence-2 encoder layers on agentview token span [0 : img_tok]
        #   - vlm_final: enc["vlm_features"][:, :img_tok, :]
        #   - dit_action_pred: single denoiser step x_hat(x_t=0, t=0.5) flattened [B, H*10] to test whether wrist
        #     (which bypasses Florence-2 via aux_visual_inputs) alters action generation inside DiT!
        n_l = len(enc_layers)
        buckets = {f"vlm_L{i}": [] for i in range(n_l)}
        buckets["vlm_final"] = []
        buckets["dit_out"] = []

        for s in range(0, len(obs_list), 6):
            batch_obs = obs_list[s : s + 6]
            o = bk.observations(batch_obs)
            caps = {}
            handles = []
            for li, lyr in enumerate(enc_layers):
                def _make_hk(idx):
                    def _hk(_mod, _inp, out):
                        t = out[0] if isinstance(out, tuple) else out
                        caps[idx] = t.detach().float()
                    return _hk
                handles.append(lyr.register_forward_hook(_make_hk(li)))
            try:
                pre = bk.prefix(o)
                img_tok = int(bk._img_tok)
                vlm_f = pre.kv["vlm"].float()  # [B, img_tok + L_txt, D]
                # Deterministic probe at x_t = 0, t = 0.5 through DiT transformer
                B = vlm_f.shape[0]
                x_zero = torch.zeros((B, 30, 20), device=bk.device, dtype=bk.dtype)
                t_mid = torch.full((B,), 0.5, device=bk.device, dtype=bk.dtype)
                proprio_m, x_m = bk.model.action_space.preprocess(pre.state.to(bk.dtype), x_zero)
                dit_pred = bk.model.transformer(
                    domain_id=pre.kv["domain"],
                    vlm_features=pre.kv["vlm"],
                    aux_visual_inputs=pre.kv["aux"],
                    action_with_noise=x_m,
                    proprio=proprio_m,
                    t=t_mid,
                ).float()
            finally:
                for h in handles:
                    h.remove()

            for li in range(n_l):
                buckets[f"vlm_L{li}"].append(caps[li][:, :img_tok, :].mean(dim=1).cpu().numpy())
            buckets["vlm_final"].append(vlm_f[:, :img_tok, :].mean(dim=1).cpu().numpy())
            buckets["dit_out"].append(dit_pred[:, :, :10].reshape(B, -1).cpu().numpy())

        return {k: np.concatenate(v, axis=0) for k, v in buckets.items()}

    prompt_a = "put the cream cheese on the plate"
    gray_w = np.full_like(ch_wrists[0], 128)
    b_ch = encode_xvla([obs_row(ag_frames[i], ch_wrists[i], st_frames[i], prompt_a) for i in range(n)])
    b_bt = encode_xvla([obs_row(ag_frames[i], bt_wrists[i], st_frames[i], prompt_a) for i in range(n)])
    b_gr = encode_xvla([obs_row(ag_frames[i], gray_w, st_frames[i], prompt_a) for i in range(n)])

    y_bin = np.array([0] * n + [1] * n)
    probeA = {}
    for k in b_ch.keys():
        drift = float(np.mean(np.linalg.norm(b_ch[k] - b_bt[k], axis=1) / (np.linalg.norm(b_ch[k], axis=1) + 1e-8)))
        acc = cv_linear_probe(np.vstack([b_ch[k], b_bt[k]]), y_bin, n_classes=2)
        acc_cut = cv_linear_probe(np.vstack([b_gr[k], b_gr[k]]), y_bin, n_classes=2)
        probeA[k] = {"rel_drift": round(drift, 5), "acc_intact": acc, "acc_cut": acc_cut}
        if k in ("vlm_L0", "vlm_L1", f"vlm_L{len(enc_layers)-1}", "vlm_final", "dit_out"):
            print(f"  [X-VLA Probe A | {k:10s}] drift={drift*100:6.2f}% | acc={acc*100:5.1f}% | cut={acc_cut*100:5.1f}%")

    prompts_b = [
        "put the cream cheese on the plate",
        "put the cream cheese on the stove",
        "put the cream cheese on top of the cabinet",
        "put the cream cheese in the bowl",
    ]
    b_langs = [encode_xvla([obs_row(ag_frames[i], ch_wrists[i], st_frames[i], p) for i in range(n)]) for p in prompts_b]
    y_4 = np.concatenate([np.full(n, c, dtype=int) for c in range(4)])
    probeB = {}
    for k in b_ch.keys():
        arrs = [bl[k] for bl in b_langs]
        drifts = []
        for i in range(4):
            for j in range(i + 1, 4):
                drifts.append(np.mean(np.linalg.norm(arrs[i] - arrs[j], axis=1) / (np.linalg.norm(arrs[i], axis=1) + 1e-8)))
        drift = float(np.mean(drifts))
        acc = cv_linear_probe(np.vstack(arrs), y_4, n_classes=4)
        probeB[k] = {"rel_drift": round(drift, 5), "acc_4way": acc}
        if k in ("vlm_L0", "vlm_L1", f"vlm_L{len(enc_layers)-1}", "vlm_final", "dit_out"):
            print(f"  [X-VLA Probe B | {k:10s}] drift={drift*100:6.2f}% | acc_4way={acc*100:5.1f}%")

    return {"n_frames": n, "n_vlm_layers": len(enc_layers), "probeA_wrist_to_agent": probeA, "probeB_lang_to_agent": probeB}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--which", choices=("groot", "xvla", "both"), default="both")
    ap.add_argument("--out", default=os.path.join(REPO, "results", "revival", "kv_i1_probe_v2.json"))
    args = ap.parse_args()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    res = json.loads(out_path.read_text()) if out_path.exists() else {}

    if args.which in ("groot", "both"):
        res["groot_connector_layers"] = run_groot_connector_layers()
        torch.cuda.empty_cache()
    if args.which in ("xvla", "both"):
        res["xvla"] = run_xvla_probe()
        torch.cuda.empty_cache()

    out_path.write_text(json.dumps(res, indent=2))
    print(f"[DONE] Saved {out_path}")


if __name__ == "__main__":
    main()
