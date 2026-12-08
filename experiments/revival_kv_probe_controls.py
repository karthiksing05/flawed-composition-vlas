"""KV Probe Calibration & Null Controls (Label-Shuffle + Same-Object Pose-Shift).

Evaluates three calibration controls on our 30-frame linear KV probes:
  1. Label-shuffle permutation null (20 random frame-level label shuffles inside the exact same
     5-fold GroupKFold ridge probe) -> verifies chance accuracy (~50% binary, ~25% 4-way) with no
     high-dimensional overfitting artifacts.
  2. Legitimate same-object wrist pose-shift baseline: hold third-person agentview & prompt
     100% identical, vary ONLY wrist image between early post-grasp cheese frames (t=55..95) and
     late post-grasp cheese frames (t=105..145) — same held object, different gripper pose!
     Compare its relative L2 drift & decodability against cross-object swap (cheese vs. bottle).
  3. Same-semantic paraphrase drift baseline on Probe B: compare relative L2 drift from
     paraphrasing the SAME target receptacle ("put the cream cheese on the plate" vs.
     "place the cream cheese box onto the flat plate") against CHANGING the target receptacle!

Runs on pi05, smolvla, and groot (connector) cleanly and writes results/revival/kv_probe_controls.json.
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
from revival_kv_i1_probe import cv_linear_probe, extract_agent_kv_per_layer, load_real_postgrasp_frames  # noqa: E402
from revival_kv_i1_probe_groot import find_image_spans  # noqa: E402


def shuffled_null_probe(X: np.ndarray, n_frames: int, n_classes: int, n_perm: int = 20) -> dict:
    """Permute class labels independently within each unique frame (so counterfactual pairs are
    randomly swapped per frame, preserving frame grouping and exact feature covariance)."""
    rng = np.random.default_rng(12345)
    accs = []
    for _ in range(n_perm):
        # Build permuted block-stacked X_perm of shape [n_classes * n_frames, D]
        X_perm = np.empty_like(X)
        for fi in range(n_frames):
            perm = rng.permutation(n_classes)
            for c_new, c_old in enumerate(perm):
                X_perm[c_new * n_frames + fi] = X[c_old * n_frames + fi]
        y = np.concatenate([np.full(n_frames, c, dtype=int) for c in range(n_classes)])
        accs.append(cv_linear_probe(X_perm, y, n_classes=n_classes))
    return {
        "mean": round(float(np.mean(accs)), 4),
        "std": round(float(np.std(accs)), 4),
        "max": round(float(np.max(accs)), 4),
        "n_perm": n_perm,
    }


def load_same_object_pose_frames(n: int = 30):
    vdir = Path("/coc/flash10/ksingara3/flawed-composition-vlas/results/revival/blog_videos")
    ch_npz = sorted((vdir / "v1_pi05_cheese_intact_rec").glob("*.npz"))[0]
    d_ch = np.load(ch_npz, allow_pickle=True)
    max_t = len(d_ch["wrist"]) - 1
    early_idx = np.linspace(55, min(95, max_t), n, dtype=int)
    late_idx = np.linspace(min(105, max_t), min(145, max_t), n, dtype=int)
    return [d_ch["wrist"][i] for i in early_idx], [d_ch["wrist"][i] for i in late_idx]


@torch.no_grad()
def run_vlm_controls(model_name: str) -> dict:
    bk = load_backbone(model_name, device="cuda")
    ag_frames, st_frames, ch_wrists, bt_wrists = load_real_postgrasp_frames()
    ch_early, ch_late = load_same_object_pose_frames(len(ag_frames))
    n = len(ag_frames)

    def encode_batch(obs_list):
        layer_feats = None
        for s in range(0, len(obs_list), 10):
            o = bk.observations(obs_list[s : s + 10])
            pre = bk.prefix(o)
            lf = extract_agent_kv_per_layer(pre, model_name)
            if layer_feats is None:
                layer_feats = [[f] for f in lf]
            else:
                for l, f in enumerate(lf):
                    layer_feats[l].append(f)
        return [np.concatenate(fs, axis=0) for fs in layer_feats]

    prompt_plate = "put the cream cheese on the plate"
    prompt_plate_para = "place the cream cheese box onto the flat plate"
    prompts_4 = [
        "put the cream cheese on the plate",
        "put the cream cheese on the stove",
        "put the cream cheese on top of the cabinet",
        "put the cream cheese in the bowl",
    ]

    def mk(wrists, prompt):
        return [
            {
                "observation/image": ag_frames[i],
                "observation/wrist_image": wrists[i],
                "observation/state": st_frames[i],
                "prompt": prompt,
            }
            for i in range(n)
        ]

    F_ch = encode_batch(mk(ch_wrists, prompt_plate))
    F_bt = encode_batch(mk(bt_wrists, prompt_plate))
    F_ce = encode_batch(mk(ch_early, prompt_plate))
    F_cl = encode_batch(mk(ch_late, prompt_plate))
    F_para = encode_batch(mk(ch_wrists, prompt_plate_para))
    F_4 = [encode_batch(mk(ch_wrists, pr)) for pr in prompts_4]

    n_layers = len(F_ch)
    # Inspect Layer 1 (idx 1), peak layer (14 for pi05 / 15 for smolvla), and final layer (-1)
    peak_idx = 14 if model_name == "pi05" else (n_layers - 1)
    check_layers = sorted(set([1, peak_idx, n_layers - 1]))

    y_bin = np.array([0] * n + [1] * n)
    y_4 = np.concatenate([np.full(n, c, dtype=int) for c in range(4)])

    out_layers = {}
    for l in check_layers:
        drift_obj = float(np.linalg.norm(F_ch[l] - F_bt[l]) / (np.linalg.norm(F_ch[l]) + 1e-8))
        drift_pose = float(np.linalg.norm(F_ce[l] - F_cl[l]) / (np.linalg.norm(F_ce[l]) + 1e-8))
        acc_obj = cv_linear_probe(np.concatenate([F_ch[l], F_bt[l]], axis=0), y_bin, 2)
        acc_pose = cv_linear_probe(np.concatenate([F_ce[l], F_cl[l]], axis=0), y_bin, 2)
        null_bin = shuffled_null_probe(np.concatenate([F_ch[l], F_bt[l]], axis=0), n, 2, n_perm=20)

        drift_para = float(np.linalg.norm(F_ch[l] - F_para[l]) / (np.linalg.norm(F_ch[l]) + 1e-8))
        drifts_target = [
            float(np.linalg.norm(F_4[a][l] - F_4[b][l]) / (np.linalg.norm(F_4[a][l]) + 1e-8))
            for a in range(4)
            for b in range(a + 1, 4)
        ]
        X_4 = np.concatenate([F_4[c][l] for c in range(4)], axis=0)
        acc_4 = cv_linear_probe(X_4, y_4, 4)
        null_4 = shuffled_null_probe(X_4, n, 4, n_perm=20)

        out_layers[f"L{l}"] = {
            "probeA_cross_obj_drift": round(drift_obj, 5),
            "probeA_same_obj_pose_drift": round(drift_pose, 5),
            "probeA_obj_over_pose_ratio": round(drift_obj / max(drift_pose, 1e-8), 3),
            "probeA_cross_obj_acc": acc_obj,
            "probeA_same_obj_pose_acc": acc_pose,
            "probeA_shuffle_null": null_bin,
            "probeB_target_swap_drift": round(float(np.mean(drifts_target)), 5),
            "probeB_same_target_paraphrase_drift": round(drift_para, 5),
            "probeB_target4_acc": acc_4,
            "probeB_shuffle_null": null_4,
        }

    res = {"model": model_name, "n_frames": n, "layers": out_layers}
    print(f"\n=== KV PROBE CONTROLS [{model_name}] ===")
    print(json.dumps(res, indent=2))
    return res


@torch.no_grad()
def run_groot_controls() -> dict:
    bk = load_backbone("groot", device="cuda")
    ag_frames, st_frames, ch_wrists, bt_wrists = load_real_postgrasp_frames()
    ch_early, ch_late = load_same_object_pose_frames(len(ag_frames))
    n = len(ag_frames)
    dt = torch.bfloat16 if bk.bf16 else torch.float32

    def encode_post(obs_list):
        feats = []
        for s in range(0, len(obs_list), 6):
            o = bk.observations(obs_list[s : s + 6])
            ins = {
                k: (v.to(bk.device, dtype=dt) if torch.is_floating_point(v) else v.to(bk.device))
                if torch.is_tensor(v)
                else v
                for k, v in o.eagle.items()
            }
            s0, _ = find_image_spans(o.eagle["eagle_input_ids"], bk._tok, bk.gm.backbone.eagle_model)
            with bk._ac():
                bo_pre = bk.gm.backbone(bk.gm.backbone.prepare_input(dict(ins)))
                bo_post = bk.head.process_backbone_output(dict(bo_pre))
                f_post = bo_post["backbone_features"].float()
            feats.append(f_post[:, s0[0] : s0[1], :].mean(dim=1).cpu().numpy())
        return np.concatenate(feats, axis=0)

    prompt_plate = "put the cream cheese on the plate"
    prompt_plate_para = "place the cream cheese box onto the flat plate"

    def mk(wrists, prompt):
        return [
            {
                "observation/image": ag_frames[i],
                "observation/wrist_image": wrists[i],
                "observation/state": st_frames[i],
                "prompt": prompt,
            }
            for i in range(n)
        ]

    f_ch = encode_post(mk(ch_wrists, prompt_plate))
    f_bt = encode_post(mk(bt_wrists, prompt_plate))
    f_ce = encode_post(mk(ch_early, prompt_plate))
    f_cl = encode_post(mk(ch_late, prompt_plate))
    f_pa = encode_post(mk(ch_wrists, prompt_plate_para))

    drift_obj = float(np.mean(np.linalg.norm(f_ch - f_bt, axis=1) / (np.linalg.norm(f_ch, axis=1) + 1e-8)))
    drift_pose = float(np.mean(np.linalg.norm(f_ce - f_cl, axis=1) / (np.linalg.norm(f_ce, axis=1) + 1e-8)))
    drift_para = float(np.mean(np.linalg.norm(f_ch - f_pa, axis=1) / (np.linalg.norm(f_ch, axis=1) + 1e-8)))
    y_bin = np.array([0] * n + [1] * n)
    acc_obj = cv_linear_probe(np.vstack([f_ch, f_bt]), y_bin, 2)
    acc_pose = cv_linear_probe(np.vstack([f_ce, f_cl]), y_bin, 2)
    null_bin = shuffled_null_probe(np.vstack([f_ch, f_bt]), n, 2, n_perm=20)

    res = {
        "model": "groot_post_connector",
        "n_frames": n,
        "probeA_cross_obj_drift": round(drift_obj, 5),
        "probeA_same_obj_pose_drift": round(drift_pose, 5),
        "probeA_obj_over_pose_ratio": round(drift_obj / max(drift_pose, 1e-8), 3),
        "probeA_cross_obj_acc": acc_obj,
        "probeA_same_obj_pose_acc": acc_pose,
        "probeA_shuffle_null": null_bin,
        "probeB_same_target_paraphrase_drift": round(drift_para, 5),
    }
    print("\n=== KV PROBE CONTROLS [groot] ===")
    print(json.dumps(res, indent=2))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=("pi05", "smolvla", "groot"))
    ap.add_argument("--out", default=os.path.join(REPO, "results", "revival", "kv_probe_controls.json"))
    args = ap.parse_args()
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    res = json.loads(out_p.read_text()) if out_p.exists() else {}
    res[args.model] = run_groot_controls() if args.model == "groot" else run_vlm_controls(args.model)
    out_p.write_text(json.dumps(res, indent=2))
    print(f"[DONE] Saved {args.model} to {out_p}")


if __name__ == "__main__":
    main()
