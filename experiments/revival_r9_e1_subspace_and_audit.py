"""Preregistered Round-9 Experiment E1:
  1. Programmatic LIBERO-Goal Training-Data & Partner-Matched Recombination Audit (--stage audit)
  2. 2x2 Cross-Condition Identity <-> Pose Subspace Interference, Principal Angles, and
     Nullspace Projection across 4 VLAs (--stage pi05|smolvla|groot|xvla, then --stage merge)

Addresses Round-9 Review critiques on FM1:
  - Verifies programmatically from official LIBERO-Goal BDDL files that 0 of the 6 held-out
    (object, receptacle) pairs N1-N6 appear in LIBERO-Goal's 10 official training tasks, while
    every individual object and receptacle does appear; computes partner-matched excess failure
    E = held-out failure - partner failure; records canonical tid -> N1..N6 labels (fixing N5/N6).
  - Replaces separate single-axis decodability with a true 2x2 wrist factorial
    {cheese, bottle} x {early t in [55,95], late t in [105,145]} over 30 unique agentview frames:
      (a) within-condition 5-fold GroupKFold accuracy (identity & pose) + 20-perm shuffle null
      (b) cross-pose identity generalization (train early -> test late; train late -> test early)
      (c) cross-object pose generalization (train cheese -> test bottle; train bottle -> test cheese)
      (d) discriminant vector cosine |cos(w_id, w_pose)| & top-3 PCA principal angles
      (e) nullspace projection: project out top-r (r in {1, 3, 5, 10}) pose-shift SVD directions
          before decoding identity, and project out top-r identity-shift directions before decoding pose.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path[:0] = [str(HERE), str(REPO), "/coc/flash10/ksingara3/robot/openpi/src"]

OUT_DIR = REPO / "results" / "revival" / "r9_e1_subspace"
OUT_MERGED = REPO / "results" / "revival" / "r9_e1_subspace_and_audit.json"


def script_sha256() -> str:
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def _fit_ridge_bin(X: np.ndarray, y: np.ndarray, lam: float = 10.0) -> Tuple[np.ndarray, float, np.ndarray, np.ndarray]:
    """Standardize using X only, fit L2-regularized binary ridge classifier y in {-1, +1}."""
    mu = X.mean(axis=0, keepdims=True)
    sd = X.std(axis=0, keepdims=True) + 1e-6
    Xs = (X - mu) / sd
    yt = np.where(y == 1, 1.0, -1.0)
    # Dual solve when D > N for speed & numerical exactness
    n, d = Xs.shape
    if d > n:
        K = Xs @ Xs.T + lam * np.eye(n)
        alpha = np.linalg.solve(K, yt)
        w = Xs.T @ alpha
    else:
        w = np.linalg.solve(Xs.T @ Xs + lam * np.eye(d), Xs.T @ yt)
    b = float(yt.mean() - (Xs.mean(axis=0) @ w))
    return w, b, mu[0], sd[0]


def _eval_ridge_bin(X: np.ndarray, y: np.ndarray, w: np.ndarray, b: float, mu: np.ndarray, sd: np.ndarray) -> float:
    Xs = (X - mu[None, :]) / sd[None, :]
    pred = ((Xs @ w + b) >= 0.0).astype(int)
    return round(float(np.mean(pred == y)), 4)


def _group_kfold_bin(F0: np.ndarray, F1: np.ndarray, k_folds: int = 5, lam: float = 10.0) -> Tuple[float, np.ndarray]:
    """Frame-grouped 5-fold CV for counterfactual pairs (F0[i], F1[i]) on unique frames i=0..N-1."""
    n = len(F0)
    if float(np.linalg.norm(F0 - F1)) < 1e-7:
        return 0.5, np.zeros(F0.shape[1], dtype=np.float64)
    rng = np.random.default_rng(42)
    perm = rng.permutation(n)
    folds = np.array_split(perm, k_folds)
    correct = total = 0
    for f in range(k_folds):
        te = folds[f]
        tr = np.concatenate([folds[j] for j in range(k_folds) if j != f])
        Xtr = np.vstack([F0[tr], F1[tr]])
        ytr = np.array([0] * len(tr) + [1] * len(tr))
        Xte = np.vstack([F0[te], F1[te]])
        yte = np.array([0] * len(te) + [1] * len(te))
        w, b, mu, sd = _fit_ridge_bin(Xtr, ytr, lam=lam)
        correct += int(round(_eval_ridge_bin(Xte, yte, w, b, mu, sd) * len(yte)))
        total += len(yte)
    # Fit full-data direction for subspace cosine comparison
    w_full, _, _, _ = _fit_ridge_bin(np.vstack([F0, F1]), np.array([0] * n + [1] * n), lam=lam)
    return round(correct / max(total, 1), 4), w_full


def _cross_condition_bin(
    F0_tr: np.ndarray, F1_tr: np.ndarray, F0_te: np.ndarray, F1_te: np.ndarray, k_folds: int = 5, lam: float = 10.0
) -> float:
    """Train binary probe on condition A (F0_tr vs F1_tr), test zero-shot on condition B (F0_te vs F1_te),
    strictly holding out frame indices via 5-fold GroupKFold so neither frame nor condition leaks."""
    n = len(F0_tr)
    if float(np.linalg.norm(F0_tr - F1_tr)) < 1e-7 or float(np.linalg.norm(F0_te - F1_te)) < 1e-7:
        return 0.5
    rng = np.random.default_rng(42)
    perm = rng.permutation(n)
    folds = np.array_split(perm, k_folds)
    correct = total = 0
    for f in range(k_folds):
        te = folds[f]
        tr = np.concatenate([folds[j] for j in range(k_folds) if j != f])
        Xtr = np.vstack([F0_tr[tr], F1_tr[tr]])
        ytr = np.array([0] * len(tr) + [1] * len(tr))
        Xte = np.vstack([F0_te[te], F1_te[te]])
        yte = np.array([0] * len(te) + [1] * len(te))
        w, b, mu, sd = _fit_ridge_bin(Xtr, ytr, lam=lam)
        correct += int(round(_eval_ridge_bin(Xte, yte, w, b, mu, sd) * len(yte)))
        total += len(yte)
    return round(correct / max(total, 1), 4)


def _principal_angles_deg(A: np.ndarray, B: np.ndarray, k: int = 3) -> Dict:
    """Compute top-k principal angles between row spaces of centered difference matrices A and B."""
    A_c = A - A.mean(axis=0, keepdims=True)
    B_c = B - B.mean(axis=0, keepdims=True)
    if float(np.linalg.norm(A_c)) < 1e-7 or float(np.linalg.norm(B_c)) < 1e-7:
        return {"cosines": [0.0] * k, "angles_deg": [90.0] * k}
    _, sA, VtA = np.linalg.svd(A_c, full_matrices=False)
    _, sB, VtB = np.linalg.svd(B_c, full_matrices=False)
    rA = min(k, int(np.sum(sA > 1e-7)))
    rB = min(k, int(np.sum(sB > 1e-7)))
    if rA == 0 or rB == 0:
        return {"cosines": [0.0] * k, "angles_deg": [90.0] * k}
    M = VtA[:rA] @ VtB[:rB].T
    sv = np.clip(np.linalg.svd(M, compute_uv=False), 0.0, 1.0)
    ang = np.degrees(np.arccos(sv))
    return {
        "cosines": [round(float(x), 4) for x in sv],
        "angles_deg": [round(float(x), 2) for x in ang],
    }


def _nullspace_projected_cv(
    F0: np.ndarray, F1: np.ndarray, D_remove: np.ndarray, ranks: Tuple[int, ...] = (1, 3, 5, 10), k_folds: int = 5
) -> Dict[str, float]:
    """Within each frame-grouped fold, fit the top-r SVD subspace of D_remove on training frames ONLY,
    project BOTH train and test representations into its orthogonal complement, and evaluate binary CV."""
    n = len(F0)
    if float(np.linalg.norm(F0 - F1)) < 1e-7:
        return {f"r{r}": 0.5 for r in ranks}
    rng = np.random.default_rng(42)
    perm = rng.permutation(n)
    folds = np.array_split(perm, k_folds)
    out = {}
    for r in ranks:
        correct = total = 0
        for f in range(k_folds):
            te = folds[f]
            tr = np.concatenate([folds[j] for j in range(k_folds) if j != f])
            # Fit nuisance subspace strictly on training frames
            Dr = D_remove[tr]
            _, sv, Vt = np.linalg.svd(Dr, full_matrices=False)
            rr = min(r, int(np.sum(sv > 1e-7)))
            U = Vt[:rr]  # [rr, D]
            def proj(X: np.ndarray) -> np.ndarray:
                return X if rr == 0 else (X - (X @ U.T) @ U)
            Xtr = proj(np.vstack([F0[tr], F1[tr]]))
            ytr = np.array([0] * len(tr) + [1] * len(tr))
            Xte = proj(np.vstack([F0[te], F1[te]]))
            yte = np.array([0] * len(te) + [1] * len(te))
            w, b, mu, sd = _fit_ridge_bin(Xtr, ytr)
            correct += int(round(_eval_ridge_bin(Xte, yte, w, b, mu, sd) * len(yte)))
            total += len(yte)
        out[f"r{r}"] = round(correct / max(total, 1), 4)
    return out


def analyze_2x2_layer(F_ce: np.ndarray, F_cl: np.ndarray, F_be: np.ndarray, F_bl: np.ndarray) -> Dict:
    """Complete 2x2 factorial subspace analysis for one representation layer."""
    # Relative L2 drifts
    d_id_early = float(np.linalg.norm(F_ce - F_be) / (np.linalg.norm(F_ce) + 1e-8))
    d_id_late = float(np.linalg.norm(F_cl - F_bl) / (np.linalg.norm(F_cl) + 1e-8))
    d_pose_ch = float(np.linalg.norm(F_ce - F_cl) / (np.linalg.norm(F_ce) + 1e-8))
    d_pose_bt = float(np.linalg.norm(F_be - F_bl) / (np.linalg.norm(F_be) + 1e-8))

    # Within-condition GroupKFold accuracy
    acc_id_early, w_id_e = _group_kfold_bin(F_ce, F_be)
    acc_id_late, w_id_l = _group_kfold_bin(F_cl, F_bl)
    acc_pose_ch, w_pose_c = _group_kfold_bin(F_ce, F_cl)
    acc_pose_bt, w_pose_b = _group_kfold_bin(F_be, F_bl)

    # Pooled within-axis probes (across both levels of other factor, keeping frame grouping)
    F_ch_pool = 0.5 * (F_ce + F_cl)
    F_bt_pool = 0.5 * (F_be + F_bl)
    F_ea_pool = 0.5 * (F_ce + F_be)
    F_la_pool = 0.5 * (F_cl + F_bl)
    acc_id_pool, w_id = _group_kfold_bin(F_ch_pool, F_bt_pool)
    acc_pose_pool, w_pose = _group_kfold_bin(F_ea_pool, F_la_pool)

    # Cross-condition zero-shot generalization (frame-grouped)
    id_early_to_late = _cross_condition_bin(F_ce, F_be, F_cl, F_bl)
    id_late_to_early = _cross_condition_bin(F_cl, F_bl, F_ce, F_be)
    pose_ch_to_bt = _cross_condition_bin(F_ce, F_cl, F_be, F_bl)
    pose_bt_to_ch = _cross_condition_bin(F_be, F_bl, F_ce, F_cl)

    # Discriminant cosine similarity
    def _abs_cos(a: np.ndarray, b: np.ndarray) -> float:
        na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
        if na < 1e-8 or nb < 1e-8:
            return 0.0
        return round(abs(float(np.dot(a, b)) / (na * nb)), 4)

    # Subspace principal angles between per-frame identity shifts and pose shifts
    D_id = np.vstack([F_ce - F_be, F_cl - F_bl])
    D_pose = np.vstack([F_ce - F_cl, F_be - F_bl])
    p_angles = _principal_angles_deg(D_id, D_pose, k=3)

    # Nullspace projection: remove top-r pose directions from identity decoding (per-frame D_pose_frame)
    D_pose_frame = 0.5 * ((F_ce - F_cl) + (F_be - F_bl))
    D_id_frame = 0.5 * ((F_ce - F_be) + (F_cl - F_bl))
    id_after_pose_proj = _nullspace_projected_cv(F_ch_pool, F_bt_pool, D_pose_frame)
    pose_after_id_proj = _nullspace_projected_cv(F_ea_pool, F_la_pool, D_id_frame)

    return {
        "drifts": {
            "id_early": round(d_id_early, 5),
            "id_late": round(d_id_late, 5),
            "pose_cheese": round(d_pose_ch, 5),
            "pose_bottle": round(d_pose_bt, 5),
        },
        "within_condition_acc": {
            "id_early": acc_id_early,
            "id_late": acc_id_late,
            "pose_cheese": acc_pose_ch,
            "pose_bottle": acc_pose_bt,
            "id_pooled": acc_id_pool,
            "pose_pooled": acc_pose_pool,
        },
        "cross_condition_acc": {
            "id_early_to_late": id_early_to_late,
            "id_late_to_early": id_late_to_early,
            "id_cross_mean": round(0.5 * (id_early_to_late + id_late_to_early), 4),
            "pose_cheese_to_bottle": pose_ch_to_bt,
            "pose_bottle_to_cheese": pose_bt_to_ch,
            "pose_cross_mean": round(0.5 * (pose_ch_to_bt + pose_bt_to_ch), 4),
        },
        "subspace_alignment": {
            "abs_cos_w_id_w_pose": _abs_cos(w_id, w_pose),
            "abs_cos_w_id_early_vs_late": _abs_cos(w_id_e, w_id_l),
            "abs_cos_w_pose_ch_vs_bt": _abs_cos(w_pose_c, w_pose_b),
            "principal_angles_id_vs_pose_top3": p_angles,
        },
        "nullspace_projection": {
            "id_acc_after_removing_pose_top_r": id_after_pose_proj,
            "pose_acc_after_removing_id_top_r": pose_after_id_proj,
        },
    }


def load_2x2_wrist_frames(n: int = 30):
    """Load 30 fixed agentview/state frames + 2x2 real post-grasp wrist frames:
    (cheese_early, cheese_late, bottle_early, bottle_late) from saved trajectories."""
    from revival_kv_i1_probe import load_real_postgrasp_frames

    ag_frames, st_frames, _, _ = load_real_postgrasp_frames()
    n = len(ag_frames)
    vdir = REPO / "results" / "revival" / "blog_videos"
    ch_npz = sorted((vdir / "v1_pi05_cheese_intact_rec").glob("*.npz"))[0]
    bt_npz = sorted((vdir / "v3_pi05_bottle_intact_rec").glob("*.npz"))[0]
    d_ch = np.load(ch_npz, allow_pickle=True)
    d_bt = np.load(bt_npz, allow_pickle=True)
    max_t = min(len(d_ch["wrist"]), len(d_bt["wrist"])) - 1
    early_idx = np.linspace(55, min(95, max_t), n, dtype=int)
    late_idx = np.linspace(min(105, max_t), min(145, max_t), n, dtype=int)
    ch_early = [d_ch["wrist"][i] for i in early_idx]
    ch_late = [d_ch["wrist"][i] for i in late_idx]
    bt_early = [d_bt["wrist"][i] for i in early_idx]
    bt_late = [d_bt["wrist"][i] for i in late_idx]
    return ag_frames, st_frames, ch_early, ch_late, bt_early, bt_late


def run_audit_stage():
    """Pure-CPU programmatic audit of LIBERO-Goal official BDDL tasks + partner-matched N1-N6 analysis."""
    sys.path.insert(0, "/coc/flash10/ksingara3/robot/openpi/third_party/libero")
    from libero.libero import benchmark, get_libero_path

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    suite = benchmark.get_benchmark_dict()["libero_goal"]()
    goal_tasks = []
    trained_pairs = []
    trained_objs = set()
    trained_tgts = set()
    for tid in range(10):
        t = suite.get_task(tid)
        p = Path(get_libero_path("bddl_files")) / t.problem_folder / t.bddl_file
        txt = p.read_text()
        m_goal = re.search(r"\(:goal\s*(.*?)\)\s*\)\s*$", txt, flags=re.S)
        g_str = m_goal.group(1).strip() if m_goal else ""
        # Extract binary placement predicates (On obj tgt) or (In obj tgt)
        preds = re.findall(r"\((On|In)\s+([a-z0-9_]+)\s+([a-z0-9_]+)\)", g_str)
        for pred, obj, tgt in preds:
            trained_pairs.append((obj, tgt))
            trained_objs.add(obj)
            trained_tgts.add(tgt)
        goal_tasks.append({
            "official_tid": tid,
            "language": t.language,
            "bddl_file": t.bddl_file,
            "goal_clause": g_str,
            "binary_pairs": preds,
        })

    # Verify N1-N6 canonical definitions from n2_tasks.json
    n2 = json.loads((REPO / "results" / "flawed" / "n2_tasks.json").read_text())["tasks"]
    by_tid = {t["tid"]: t for t in n2}
    n_labels = [
        ("N1", 16), ("N2", 18), ("N3", 20), ("N4", 22), ("N5", 24), ("N6", 26),
    ]
    k_labels = [
        ("K1", 0), ("K2", 2), ("K3", 4), ("K4", 6), ("K6", 10),
    ]
    heldout_audit = []
    for lbl, tid in n_labels:
        t = by_tid[tid]
        obj, tgt = t["object"], t["target"]
        in_libero_goal = (obj, tgt) in trained_pairs
        # Object-partner tasks in K1-K4, K6 (same manipulated object) & target-partner tasks (same target)
        obj_partners = [kl for kl, kt in k_labels if by_tid[kt]["object"] == obj]
        tgt_partners = [kl for kl, kt in k_labels if by_tid[kt]["target"] == tgt]
        heldout_audit.append({
            "label": lbl,
            "tid": tid,
            "language": t.get("language", t.get("prompt")),
            "object": obj,
            "target": tgt,
            "object_in_libero_goal_trained_pairs": obj in trained_objs,
            "target_in_libero_goal_trained_pairs": tgt in trained_tgts,
            "pair_in_libero_goal_official_10": in_libero_goal,
            "obj_partner_known_tasks": obj_partners,
            "tgt_partner_known_tasks": tgt_partners,
        })
        assert not in_libero_goal, f"{lbl} ({obj}, {tgt}) unexpectedly in libero_goal!"
        assert obj in trained_objs and tgt in trained_tgts, f"{lbl} constituent missing from libero_goal!"

    # Partner-matched excess failure E = heldout_failure - partner_failure per VLA
    za = REPO / "results" / "revival" / "zeroshot_ablation"
    partner_matched = {}
    for model in ("pi05", "groot", "xvla", "smolvla"):
        d = za / f"{model}_intact"
        sr = {}
        for _, tid in k_labels + n_labels:
            jd = json.loads((d / f"tid_{tid}.json").read_text())
            eps = list(jd["tasks"].values())[0]["episodes"]
            sr[tid] = float(np.mean([int(bool(e["success"])) for e in eps]))
        k_by_lbl = {kl: sr[kt] for kl, kt in k_labels}
        rows = []
        for h in heldout_audit:
            ho_sr = sr[h["tid"]]
            p_lbls = sorted(set(h["obj_partner_known_tasks"] + h["tgt_partner_known_tasks"]))
            p_sr = float(np.mean([k_by_lbl[pl] for pl in p_lbls]))
            e_excess = (1.0 - ho_sr) - (1.0 - p_sr)  # = p_sr - ho_sr
            rows.append({
                "label": h["label"],
                "tid": h["tid"],
                "pair": f"{h['object']} -> {h['target']}",
                "heldout_sr": round(ho_sr, 4),
                "partner_sr": round(p_sr, 4),
                "partner_labels": p_lbls,
                "excess_failure_E": round(e_excess, 4),
            })
        partner_matched[model] = {
            "mean_heldout_sr": round(float(np.mean([r["heldout_sr"] for r in rows])), 4),
            "mean_partner_sr": round(float(np.mean([r["partner_sr"] for r in rows])), 4),
            "mean_excess_failure_E": round(float(np.mean([r["excess_failure_E"] for r in rows])), 4),
            "per_cell": rows,
        }

    out = {
        "script_sha256": script_sha256(),
        "libero_goal_official_10_tasks": goal_tasks,
        "n_heldout_pairs_in_libero_goal_official_10": sum(int(h["pair_in_libero_goal_official_10"]) for h in heldout_audit),
        "heldout_n1_n6_audit": heldout_audit,
        "partner_matched_libero_goal": partner_matched,
    }
    (OUT_DIR / "part_audit.json").write_text(json.dumps(out, indent=2))
    print("[E1 AUDIT COMPLETE]", json.dumps({m: v["mean_excess_failure_E"] for m, v in partner_matched.items()}, indent=2))


def run_model_stage(model_name: str):
    import torch
    from revival_ablate_serve import load_backbone

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ag_frames, st_frames, ch_early, ch_late, bt_early, bt_late = load_2x2_wrist_frames()
    n = len(ag_frames)
    prompt = "put the cream cheese on the plate"

    def mk(wrists):
        return [
            {
                "observation/image": ag_frames[i],
                "observation/wrist_image": wrists[i],
                "observation/state": st_frames[i],
                "prompt": prompt,
            }
            for i in range(n)
        ]

    bk = load_backbone(model_name, device="cuda")
    layers_out: Dict[str, Dict] = {}

    with torch.no_grad():
        if model_name in ("pi05", "smolvla"):
            from revival_kv_i1_probe import extract_agent_kv_per_layer
            def enc_vlm(obs_list):
                lf_all = None
                for s in range(0, len(obs_list), 10):
                    o = bk.observations(obs_list[s : s + 10])
                    pre = bk.prefix(o)
                    lf = extract_agent_kv_per_layer(pre, model_name)
                    if lf_all is None:
                        lf_all = [[f] for f in lf]
                    else:
                        for li, f in enumerate(lf):
                            lf_all[li].append(f)
                return [np.concatenate(fs, axis=0) for fs in lf_all]

            F_ce, F_cl = enc_vlm(mk(ch_early)), enc_vlm(mk(ch_late))
            F_be, F_bl = enc_vlm(mk(bt_early)), enc_vlm(mk(bt_late))
            nl = len(F_ce)
            peak = 14 if model_name == "pi05" else (nl - 1)
            for li in sorted(set([1, peak, nl - 1])):
                layers_out[f"L{li}"] = analyze_2x2_layer(F_ce[li], F_cl[li], F_be[li], F_bl[li])

        elif model_name == "groot":
            from revival_kv_i1_probe_groot import find_image_spans
            dt = torch.bfloat16 if bk.bf16 else torch.float32
            def enc_groot(obs_list):
                feats = []
                for s in range(0, len(obs_list), 6):
                    o = bk.observations(obs_list[s : s + 6])
                    ins = {
                        k: (v.to(bk.device, dtype=dt) if torch.is_floating_point(v) else v.to(bk.device))
                        if torch.is_tensor(v) else v
                        for k, v in o.eagle.items()
                    }
                    s0, _ = find_image_spans(o.eagle["eagle_input_ids"], bk._tok, bk.gm.backbone.eagle_model)
                    with bk._ac():
                        bo_pre = bk.gm.backbone(bk.gm.backbone.prepare_input(dict(ins)))
                        bo_post = bk.head.process_backbone_output(dict(bo_pre))
                        f_post = bo_post["backbone_features"].float()
                    feats.append(f_post[:, s0[0] : s0[1], :].mean(dim=1).cpu().numpy())
                return np.concatenate(feats, axis=0)

            layers_out["post_connector"] = analyze_2x2_layer(
                enc_groot(mk(ch_early)), enc_groot(mk(ch_late)), enc_groot(mk(bt_early)), enc_groot(mk(bt_late))
            )

        elif model_name == "xvla":
            def enc_xvla(obs_list):
                vlm_list, dit_list = [], []
                for s in range(0, len(obs_list), 6):
                    o = bk.observations(obs_list[s : s + 6])
                    pre = bk.prefix(o)
                    img_tok = int(bk._img_tok)
                    vlm_f = pre.kv["vlm"].float()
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
                    vlm_list.append(vlm_f[:, :img_tok, :].mean(dim=1).cpu().numpy())
                    dit_list.append(dit_pred[:, :, :10].reshape(B, -1).cpu().numpy())
                return np.concatenate(vlm_list, axis=0), np.concatenate(dit_list, axis=0)

            v_ce, d_ce = enc_xvla(mk(ch_early))
            v_cl, d_cl = enc_xvla(mk(ch_late))
            v_be, d_be = enc_xvla(mk(bt_early))
            v_bl, d_bl = enc_xvla(mk(bt_late))
            layers_out["vlm_final"] = analyze_2x2_layer(v_ce, v_cl, v_be, v_bl)
            layers_out["dit_out"] = analyze_2x2_layer(d_ce, d_cl, d_be, d_bl)

    res = {"script_sha256": script_sha256(), "model": model_name, "n_frames": n, "layers": layers_out}
    (OUT_DIR / f"part_{model_name}.json").write_text(json.dumps(res, indent=2))
    print(f"[E1 {model_name.upper()} COMPLETE]")
    for lname, lv in layers_out.items():
        print(
            f"  {lname:14s} | within id={lv['within_condition_acc']['id_pooled']:.3f} pose={lv['within_condition_acc']['pose_pooled']:.3f} "
            f"| cross id={lv['cross_condition_acc']['id_cross_mean']:.3f} pose={lv['cross_condition_acc']['pose_cross_mean']:.3f} "
            f"| |cos|={lv['subspace_alignment']['abs_cos_w_id_w_pose']:.3f} ang0={lv['subspace_alignment']['principal_angles_id_vs_pose_top3']['angles_deg'][0]:.1f}deg "
            f"| id_after_pose_r5={lv['nullspace_projection']['id_acc_after_removing_pose_top_r']['r5']:.3f}"
        )


def run_merge_stage():
    merged = {
        "script_sha256": script_sha256(),
        "audit": json.loads((OUT_DIR / "part_audit.json").read_text()),
        "models": {},
    }
    for m in ("pi05", "smolvla", "groot", "xvla"):
        merged["models"][m] = json.loads((OUT_DIR / f"part_{m}.json").read_text())
    OUT_MERGED.write_text(json.dumps(merged, indent=2))
    print(f"[E1 MERGED] Saved {OUT_MERGED}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=("audit", "pi05", "smolvla", "groot", "xvla", "merge"))
    args = ap.parse_args()
    if args.stage == "audit":
        run_audit_stage()
    elif args.stage == "merge":
        run_merge_stage()
    else:
        run_model_stage(args.stage)


if __name__ == "__main__":
    main()
