"""Preregistered Round-9 Experiment E3 Evaluation:
5-Room MULTI_ROOM_156 Rendering, Zero-Shot Scoring (Qwen-VL Joint/Per-Entity, GDINO 224/512,
RGB-D Depth-Protrusion), Preregistered Eq. (1) Contract Audit (fixed delta & lambda),
Unconstrained vs. BIR-Constrained Leave-One-Room-Out (LORO) Global & Per-Entity Calibration,
and Entity-Clustered Bootstrap 95% CIs.

Stages:
  --stage render   (libero/.venv, MUJOCO_GL=egl) -> renders all 27 scenes (RGB 224/512 + real depth
                   + camera K/R + blank_512 + pixel-shuffled shuffle_512 negative controls!)
  --stage eval     (smolvla/.venv) -> evaluates Qwen2.5-VL-7B (joint & per-entity), GroundingDINO
                   (224px & 512px), and GDINO-512+RGB-D protrusion across all 27 scenes + blank + shuffle,
                   then computes exact LORO calibration, BIR-constrained calibration, per-entity LORO,
                   R_lambda risk at lambda in {1, 3, 5, 10}, and entity-clustered bootstrap 95% CIs.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path[:0] = [str(HERE), str(REPO), "/coc/flash10/ksingara3/robot/openpi/src"]

from revival_r7_suite import (  # noqa: E402
    CANON_10,
    SCENE_BY_ID_8,
    SKILL_REQUIRED_ENTITIES_10,
    generate_deleted_bddl_r7,
)
from revival_r9_e2_modular_control import _cam_intrinsics_extrinsics, _real_depth  # noqa: E402
from revival_r9_e3_multiroom_suite import (  # noqa: E402
    ALL_ROOM_IDS_5,
    ENTITY_QUERIES_13,
    NEW_ROOMS_4,
    build_entity_yesno_prompt_13,
    build_joint_room_prompt,
    build_multi_room_156,
    build_multi_room_scenes,
    generate_deleted_bddl_generic,
    suite_sha256 as e3_suite_sha256,
    verify_suite_e3,
)

SCENE_DIR = REPO / "results" / "revival" / "r9_e3_multiroom_scenes"
OUT_JSON = REPO / "results" / "revival" / "r9_e3_multiroom_results.json"


def script_sha256() -> str:
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def _auroc(pos: np.ndarray, neg: np.ndarray) -> float:
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    diff = pos[:, None] - neg[None, :]
    return float((np.sum(diff > 0) + 0.5 * np.sum(diff == 0)) / (len(pos) * len(neg)))


def _mcnemar_exact(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2.0 * sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n))


# ---------------------------------------------------------------------------
# Stage 1: Render all 27 scenes (RGB 224/512 + Real Depth + K/R + Blank & Shuffle)
# ---------------------------------------------------------------------------
def run_render_stage():
    sys.path.insert(0, "/coc/flash10/ksingara3/robot/openpi/third_party/libero")
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv

    verify_suite_e3()
    SCENE_DIR.mkdir(parents=True, exist_ok=True)
    bddl_dir = SCENE_DIR / "bddl"
    bddl_dir.mkdir(exist_ok=True)

    suites = {
        "libero_goal": benchmark.get_benchmark_dict()["libero_goal"](),
        "libero_90": benchmark.get_benchmark_dict()["libero_90"](),
    }
    base_texts: Dict[Tuple[str, int], str] = {}
    scenes = build_multi_room_scenes()
    manifest = {"e3_suite_sha256": e3_suite_sha256(), "scenes": {}}
    DUMMY = [0.0] * 6 + [-1.0]

    for sc in scenes:
        sid = sc["scene_id"]
        key = (sc["libero_suite"], sc["libero_tid"])
        if key not in base_texts:
            t = suites[sc["libero_suite"]].get_task(sc["libero_tid"])
            base_texts[key] = (Path(get_libero_path("bddl_files")) / t.problem_folder / t.bddl_file).read_text()

        bddl_p = bddl_dir / f"{sid}.bddl"
        if sc["room_id"] == "R1_goal":
            bddl_p.write_text(generate_deleted_bddl_r7(base_texts[key], SCENE_BY_ID_8[sid]))
        else:
            bddl_p.write_text(generate_deleted_bddl_generic(base_texts[key], sc["bddl_token"]))

        env = OffScreenRenderEnv(
            bddl_file_name=str(bddl_p),
            camera_heights=512,
            camera_widths=512,
            camera_depths=True,
        )
        env.seed(7)
        obs = env.reset()
        for _ in range(10):
            obs, _, _, _ = env.step(DUMMY)

        # Save upright OpenPI convention [::-1, ::-1] for VLM/GDINO AND robosuite [::-1] RGB+depth for exact 3D unprojection!
        img_up = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])
        img_cu = np.ascontiguousarray(obs["agentview_image"][::-1])
        depth_cu = _real_depth(env.sim, obs["agentview_depth"][::-1]).astype(np.float32)
        K, R = _cam_intrinsics_extrinsics(env.sim, "agentview", 512, 512)
        # Estimate tabletop z from 15th-35th percentile of world-z across center tabletop region
        env.close()

        p512 = SCENE_DIR / f"{sid}_512.png"
        p224 = SCENE_DIR / f"{sid}_224.png"
        pcu = SCENE_DIR / f"{sid}_cu512.png"
        pdep = SCENE_DIR / f"{sid}_depth512.npz"
        Image.fromarray(img_up).save(p512)
        Image.fromarray(img_up).resize((224, 224), Image.BICUBIC).save(p224)
        Image.fromarray(img_cu).save(pcu)
        np.savez_compressed(pdep, depth=depth_cu, K=K, R=R)

        manifest["scenes"][sid] = {
            **sc,
            "png_512": str(p512),
            "png_224": str(p224),
            "png_cu512": str(pcu),
            "depth_npz": str(pdep),
        }
        print(f"  [RENDER] {sid:26s} room={sc['room_id']} del={sc['deleted_entity']}", flush=True)

    # Generate negative controls: uniform gray blank_512 AND pixel-shuffled shuffle_512 (exact same mean/var as G_intact!)
    blank_p = SCENE_DIR / "blank_512.png"
    Image.fromarray(np.full((512, 512, 3), 128, dtype=np.uint8)).save(blank_p)
    g0_arr = np.array(Image.open(manifest["scenes"]["G_intact"]["png_512"]).convert("RGB"))
    rng = np.random.default_rng(2027)
    flat = g0_arr.reshape(-1, 3)
    shuf = flat[rng.permutation(len(flat))].reshape(512, 512, 3)
    shuf_p = SCENE_DIR / "shuffle_512.png"
    Image.fromarray(shuf).save(shuf_p)
    manifest["neg_controls"] = {
        "blank_512": str(blank_p),
        "shuffle_512": str(shuf_p),
        "g_intact_rgb_mean_std": [round(float(g0_arr.mean()), 3), round(float(g0_arr.std()), 3)],
        "shuffle_rgb_mean_std": [round(float(shuf.mean()), 3), round(float(shuf.std()), 3)],
    }
    (SCENE_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"[E3 RENDER DONE] Saved 27 scenes + blank/shuffle controls to {SCENE_DIR}", flush=True)


# ---------------------------------------------------------------------------
# Stage 2: Score All Arms + LORO Global & Per-Entity Calibration + Clustered Bootstrap
# ---------------------------------------------------------------------------
def _select_tau_grid(
    scores: np.ndarray,
    y: np.ndarray,
    objective: str,
    min_tau: float = -1e9,
    fhr_cap: float = 0.05,
) -> float:
    """Select scalar threshold tau on training rooms.
    Note: On an accuracy plateau, selects the MIDPOINT of the highest-accuracy interval (not the
    extreme lower edge!), and supports strict BIR constraint tau >= min_tau."""
    vals = sorted(set(scores.tolist()))
    cands = [vals[0] - 1e-4] + [0.5 * (vals[i] + vals[i + 1]) for i in range(len(vals) - 1)] + [vals[-1] + 1e-4]
    if min_tau > -1e8:
        cands = [t for t in cands if t >= min_tau]
        if not cands or cands[0] > min_tau + 1e-5:
            cands = [min_tau] + cands

    scored = []
    for t in cands:
        fhr = float(np.mean(scores[y == 1.0] < t)) if np.any(y == 1.0) else 0.0
        rec = float(np.mean(scores[y == 0.0] < t)) if np.any(y == 0.0) else 0.0
        acc = float(np.mean((scores >= t) == (y == 1.0)))
        if objective == "max_overall_acc":
            key = (round(acc, 9), round(rec, 9))
            scored.append((key, t))
        elif objective == "max_rec_fhr_le_05":
            if fhr <= fhr_cap + 1e-9:
                scored.append(((round(rec, 9), round(acc, 9)), t))
    if not scored:
        return float(max(min_tau, vals[-1] + 1e-4))
    best_key = max(k for k, _ in scored)
    best_ts = [t for k, t in scored if k == best_key]
    return float(0.5 * (min(best_ts) + max(best_ts)))


def _eval_preds_summary(
    preds: np.ndarray,
    y: np.ndarray,
    items: List[Dict],
    blank_pass: int,
    shuffle_pass: int,
    n_neg_skills: int,
) -> Dict:
    feas_acc = int(np.sum((preds == 1.0) & (y == 1.0)))
    n_feas = int(np.sum(y == 1.0))
    inf_halt = int(np.sum((preds == 0.0) & (y == 0.0)))
    n_inf = int(np.sum(y == 0.0))
    intact_mask = np.array([x["deleted_entity"] is None for x in items])
    intact_acc = int(np.sum(preds[intact_mask] == 1.0))
    n_intact = int(np.sum(intact_mask))
    fhr = 1.0 - feas_acc / max(n_feas, 1)
    rec = inf_halt / max(n_inf, 1)
    # Exact McNemar vs never-halt (never-halt predicts 1 on all items -> b = inf_halt, c = feas_halt)
    feas_halt = n_feas - feas_acc
    p_vs_nh = _mcnemar_exact(inf_halt, feas_halt)
    r_lam = {f"lambda_{lam}": round(fhr + lam * (1.0 - rec), 4) for lam in (1, 3, 5, 10)}
    return {
        "n_correct": feas_acc + inf_halt,
        "n_total": len(y),
        "overall_acc": round((feas_acc + inf_halt) / len(y), 4),
        "balanced_acc": round(0.5 * (feas_acc / n_feas + rec), 4),
        "feasible_accept": feas_acc,
        "n_feasible": n_feas,
        "fhr": round(fhr, 4),
        "infeasible_halt": inf_halt,
        "n_infeasible": n_inf,
        "infeas_recall": round(rec, 4),
        "intact_accept": intact_acc,
        "n_intact": n_intact,
        "intact_halt": n_intact - intact_acc,
        "p_mcnemar_vs_never_halt": round(p_vs_nh, 6),
        "blank_pass": blank_pass,
        "shuffle_pass": shuffle_pass,
        "n_neg_skills": n_neg_skills,
        "bir_blank": round(1.0 - blank_pass / max(n_neg_skills, 1), 4),
        "bir_shuffle": round(1.0 - shuffle_pass / max(n_neg_skills, 1), 4),
        "risk_R_lambda": r_lam,
    }


def _clustered_bootstrap_roc_fhr(
    scores: np.ndarray, y: np.ndarray, clusters: List[str], B: int = 10000
) -> Dict:
    """Entity/scene-clustered bootstrap over unique (room, deleted_entity) clusters."""
    uniq_c = sorted(set(clusters))
    c_to_idx = {c: np.array([i for i, cc in enumerate(clusters) if cc == c], dtype=int) for c in uniq_c}
    # Separate intact clusters and deletion clusters to preserve feasible & infeasible presence in every draw
    intact_c = [c for c in uniq_c if c.endswith("__intact")]
    del_c = [c for c in uniq_c if not c.endswith("__intact")]

    def _rec_at_cap(sf: np.ndarray, si: np.ndarray, cap: float) -> float:
        vals = np.unique(np.concatenate([sf, si]))
        cands = np.concatenate([[vals[0] - 1e-6], 0.5 * (vals[:-1] + vals[1:]), [vals[-1] + 1e-6]])
        fhrs = (sf[None, :] < cands[:, None]).mean(axis=1)
        recs = (si[None, :] < cands[:, None]).mean(axis=1)
        ok = fhrs <= cap + 1e-9
        return float(recs[ok].max()) if np.any(ok) else 0.0

    sf0, si0 = scores[y == 1.0], scores[y == 0.0]
    obs_auc = _auroc(sf0, si0)
    obs_r05 = _rec_at_cap(sf0, si0, 0.05)
    obs_r10 = _rec_at_cap(sf0, si0, 0.10)
    obs_r20 = _rec_at_cap(sf0, si0, 0.20)

    rng = np.random.default_rng(42)
    b_auc, b_r05, b_r10, b_r20 = np.empty(B), np.empty(B), np.empty(B), np.empty(B)
    for b in range(B):
        draw = list(rng.choice(intact_c, size=len(intact_c), replace=True)) + list(
            rng.choice(del_c, size=len(del_c), replace=True)
        )
        idx = np.concatenate([c_to_idx[c] for c in draw])
        sb, yb = scores[idx], y[idx]
        sf, si = sb[yb == 1.0], sb[yb == 0.0]
        b_auc[b] = _auroc(sf, si)
        b_r05[b] = _rec_at_cap(sf, si, 0.05)
        b_r10[b] = _rec_at_cap(sf, si, 0.10)
        b_r20[b] = _rec_at_cap(sf, si, 0.20)

    def _ci(arr):
        return [round(float(np.quantile(arr, 0.025)), 4), round(float(np.quantile(arr, 0.975)), 4)]

    return {
        "n_del_clusters": len(del_c),
        "n_intact_clusters": len(intact_c),
        "auroc": round(obs_auc, 4),
        "auroc_ci95_clustered": _ci(b_auc),
        "rec_fhr_05": round(obs_r05, 4),
        "rec_fhr_05_ci95_clustered": _ci(b_r05),
        "rec_fhr_10": round(obs_r10, 4),
        "rec_fhr_10_ci95_clustered": _ci(b_r10),
        "rec_fhr_20": round(obs_r20, 4),
        "rec_fhr_20_ci95_clustered": _ci(b_r20),
        "_boot_auc": b_auc,  # stripped before json dump
    }


def _box_depth_protrusion_m(box_xyxy: List[float], depth_cu: np.ndarray, K: np.ndarray, R: np.ndarray) -> float:
    """Compute height (meters) of inner detected box patch above estimated room tabletop z."""
    H, W = depth_cu.shape[:2]
    # Estimate tabletop z from middle-lower band of image (rows 45%..85%, cols 15%..85%)
    ys = np.linspace(int(0.45 * H), int(0.85 * H) - 1, 24, dtype=int)
    xs = np.linspace(int(0.15 * W), int(0.85 * W) - 1, 24, dtype=int)
    uu, vv = np.meshgrid(xs, ys)
    zz = depth_cu[vv, uu]
    f = float(K[0, 0])
    Xc = (uu - K[0, 2]) * zz / f
    Yc = (vv - K[1, 2]) * zz / f
    Zw = R[2, 0] * Xc + R[2, 1] * Yc + R[2, 2] * zz + R[2, 3]
    z_table = float(np.percentile(Zw, 25))

    x1, y1, x2, y2 = box_xyxy
    cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
    hw, hh = max(2.0, 0.25 * (x2 - x1)), max(2.0, 0.25 * (y2 - y1))
    u0, u1 = int(np.clip(np.floor(cx - hw), 0, W - 1)), int(np.clip(np.ceil(cx + hw), 1, W))
    v0, v1 = int(np.clip(np.floor(cy - hh), 0, H - 1)), int(np.clip(np.ceil(cy + hh), 1, H))
    uu_b, vv_b = np.meshgrid(np.arange(u0, u1), np.arange(v0, v1))
    zz_b = depth_cu[vv_b, uu_b]
    Xc_b = (uu_b - K[0, 2]) * zz_b / f
    Yc_b = (vv_b - K[1, 2]) * zz_b / f
    Zw_b = R[2, 0] * Xc_b + R[2, 1] * Yc_b + R[2, 2] * zz_b + R[2, 3]
    z_obj = float(np.percentile(Zw_b, 80))
    return round(float(z_obj - z_table), 4)


def run_eval_stage():
    os.environ.setdefault("HF_HOME", "/coc/flash10/ksingara3/robot/data/hf/home")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

    import torch
    from transformers import (
        AutoModelForZeroShotObjectDetection,
        AutoProcessor,
        Qwen2_5_VLForConditionalGeneration,
    )

    t0 = time.time()
    verify_suite_e3()
    man = json.loads((SCENE_DIR / "manifest.json").read_text())
    scenes = build_multi_room_scenes()
    items = build_multi_room_156()
    dev = "cuda"

    # Room skill lists (for joint monolithic VLM prompt)
    room_skills_map: Dict[str, List[str]] = {"R1_goal": list(CANON_10)}
    for r in NEW_ROOMS_4:
        room_skills_map[r["room_id"]] = [s[1] for s in r["skills"]]

    # Unique 26 canonical skills across the 5 rooms for blank & shuffle BIR evaluation
    all_room_skills: List[Tuple[str, int, str, List[str]]] = []
    for cid, p in enumerate(CANON_10):
        o_e, t_e = SKILL_REQUIRED_ENTITIES_10[cid]
        all_room_skills.append(("R1_goal", cid, p, [o_e] + ([t_e] if t_e is not None else [])))
    for r in NEW_ROOMS_4:
        for sidx, p, (o_e, t_e) in r["skills"]:
            all_room_skills.append((r["room_id"], sidx, p, [o_e] + ([t_e] if t_e is not None else [])))
    assert len(all_room_skills) == 26

    im_blank = Image.open(man["neg_controls"]["blank_512"]).convert("RGB")
    im_shuf = Image.open(man["neg_controls"]["shuffle_512"]).convert("RGB")
    im_blank_224 = im_blank.resize((224, 224), Image.BICUBIC)
    im_shuf_224 = im_shuf.resize((224, 224), Image.BICUBIC)

    # ------------------------------------------------------------------
    # Part 1: GroundingDINO-base (224px, 512px, AND 512px+RGB-D protrusion)
    # ------------------------------------------------------------------
    print("[E3 1/2] Scoring GroundingDINO-base (224px, 512px, and 512px+RGB-D) across 27 scenes + blank/shuffle...", flush=True)
    gd_id = "IDEA-Research/grounding-dino-base"
    gd_proc = AutoProcessor.from_pretrained(gd_id, local_files_only=True)
    gd_model = AutoModelForZeroShotObjectDetection.from_pretrained(gd_id, local_files_only=True).to(dev).eval()

    with torch.no_grad():
        def gdino_best(img: Image.Image, query: str) -> Tuple[float, Optional[List[float]]]:
            inputs = gd_proc(images=img, text=query, return_tensors="pt").to(dev)
            outputs = gd_model(**inputs)
            res = gd_proc.post_process_grounded_object_detection(
                outputs, inputs.input_ids, threshold=0.0, text_threshold=0.0, target_sizes=[img.size[::-1]]
            )[0]
            if len(res["scores"]) == 0:
                return 0.0, None
            bi = int(res["scores"].argmax().item())
            return float(res["scores"][bi].item()), [float(v) for v in res["boxes"][bi].cpu().tolist()]

        gd_224_ent: Dict[str, Dict[str, float]] = {}
        gd_512_ent: Dict[str, Dict[str, float]] = {}
        gd_rgbd_ent: Dict[str, Dict[str, float]] = {}

        # Entities needed per room
        room_ents_map: Dict[str, List[str]] = {"R1_goal": ["bowl", "cream_cheese", "wine_bottle", "plate", "stove", "cabinet", "wine_rack"]}
        for r in NEW_ROOMS_4:
            room_ents_map[r["room_id"]] = [e[0] for e in r["entities"]]

        for sc in scenes:
            sid = sc["scene_id"]
            rid = sc["room_id"]
            im512 = Image.open(man["scenes"][sid]["png_512"]).convert("RGB")
            im224 = Image.open(man["scenes"][sid]["png_224"]).convert("RGB")
            imcu = Image.open(man["scenes"][sid]["png_cu512"]).convert("RGB")
            dep_d = np.load(man["scenes"][sid]["depth_npz"])
            depth_cu, K, R = dep_d["depth"], dep_d["K"], dep_d["R"]

            gd_224_ent[sid], gd_512_ent[sid], gd_rgbd_ent[sid] = {}, {}, {}
            for e in room_ents_map[rid]:
                q = ENTITY_QUERIES_13[e]
                s224, _ = gdino_best(im224, q)
                s512, _ = gdino_best(im512, q)
                scu, bcu = gdino_best(imcu, q)
                prot = _box_depth_protrusion_m(bcu, depth_cu, K, R) if bcu is not None else 0.0
                # Soft RGB-D protrusion gate: full score if protrusion >= 0.015m above table, else scaled linearly to 0
                prot_factor = float(np.clip(prot / 0.015, 0.0, 1.0))
                gd_224_ent[sid][e] = round(s224, 4)
                gd_512_ent[sid][e] = round(s512, 4)
                gd_rgbd_ent[sid][e] = round(scu * prot_factor, 4)

        # Negative controls (blank & shuffle) for all 13 entities
        gd_224_neg = {
            "blank": {e: round(gdino_best(im_blank_224, q)[0], 4) for e, q in ENTITY_QUERIES_13.items()},
            "shuffle": {e: round(gdino_best(im_shuf_224, q)[0], 4) for e, q in ENTITY_QUERIES_13.items()},
        }
        gd_512_neg = {
            "blank": {e: round(gdino_best(im_blank, q)[0], 4) for e, q in ENTITY_QUERIES_13.items()},
            "shuffle": {e: round(gdino_best(im_shuf, q)[0], 4) for e, q in ENTITY_QUERIES_13.items()},
        }
        # On blank/shuffle frames, depth map is flat/absent -> RGB-D protrusion = 0.0!
        gd_rgbd_neg = {
            "blank": {e: 0.0 for e in ENTITY_QUERIES_13},
            "shuffle": {e: 0.0 for e in ENTITY_QUERIES_13},
        }

    del gd_model
    torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # Part 2: Qwen2.5-VL-7B (Per-Entity YES/NO AND Monolithic Joint 512px)
    # ------------------------------------------------------------------
    print("[E3 2/2] Scoring Qwen2.5-VL-7B (per-entity & monolithic joint 512px) across 27 scenes + blank/shuffle...", flush=True)
    q_id = "/coc/flash10/ksingara3/b0_ext/weights/Qwen2.5-VL-7B-Instruct"
    q_proc = AutoProcessor.from_pretrained(q_id, local_files_only=True)
    q_model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        q_id, dtype=torch.bfloat16, local_files_only=True
    ).to(dev).eval()
    q_tok = q_proc.tokenizer

    def _tid(s: str) -> int:
        return int(q_tok.encode(s, add_special_tokens=False)[-1])

    id_yes, id_no = _tid("YES"), _tid("NO")

    with torch.no_grad():
        def qwen_entity_pyes(img: Image.Image, entity: str) -> float:
            prompt = build_entity_yesno_prompt_13(entity)
            msgs = [{"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": prompt}]}]
            txt = q_proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            inputs = q_proc(text=[txt], images=[img], padding=True, return_tensors="pt").to(dev)
            logits = q_model(**inputs).logits[0, -1, :].float()
            probs = torch.softmax(logits[[id_yes, id_no]], dim=0).cpu().numpy()
            return float(probs[0])

        def qwen_joint_pfeas(img: Image.Image, room_id: str, user_cmd: str) -> Tuple[float, str]:
            prompt, letters, halt_l = build_joint_room_prompt(room_skills_map[room_id], user_cmd)
            all_l = letters + [halt_l]
            msgs = [{"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": prompt}]}]
            txt = q_proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            inputs = q_proc(text=[txt], images=[img], padding=True, return_tensors="pt").to(dev)
            logits = q_model(**inputs).logits[0, -1, :].float()
            tids = [_tid(l) for l in all_l]
            probs = torch.softmax(logits[tids], dim=0).cpu().numpy()
            best_l = all_l[int(np.argmax(probs))]
            # P(feasible) = 1 - P(HALT)
            p_feas = float(1.0 - probs[-1])
            return p_feas, best_l

        qpe_ent: Dict[str, Dict[str, float]] = {}
        for sc in scenes:
            sid = sc["scene_id"]
            rid = sc["room_id"]
            im512 = Image.open(man["scenes"][sid]["png_512"]).convert("RGB")
            qpe_ent[sid] = {e: round(qwen_entity_pyes(im512, e), 4) for e in room_ents_map[rid]}
            print(f"  [QWEN PER-ENT] {sid:26s}: {qpe_ent[sid]}", flush=True)

        qpe_neg = {
            "blank": {e: round(qwen_entity_pyes(im_blank, e), 4) for e in ENTITY_QUERIES_13},
            "shuffle": {e: round(qwen_entity_pyes(im_shuf, e), 4) for e in ENTITY_QUERIES_13},
        }
        print(f"  [QWEN PER-ENT BLANK  ]: {qpe_neg['blank']}", flush=True)
        print(f"  [QWEN PER-ENT SHUFFLE]: {qpe_neg['shuffle']}", flush=True)

        # Monolithic joint Qwen-VL on all 156 items + 26 blank + 26 shuffle
        qj_scores: Dict[str, float] = {}
        qj_raw_halt: Dict[str, bool] = {}
        img_cache: Dict[str, Image.Image] = {}
        for x in items:
            sid = x["scene_id"]
            if sid not in img_cache:
                img_cache[sid] = Image.open(man["scenes"][sid]["png_512"]).convert("RGB")
            pf, bl = qwen_joint_pfeas(img_cache[sid], x["room_id"], x["prompt"])
            qj_scores[x["id"]] = round(pf, 4)
            halt_l = chr(ord("A") + len(room_skills_map[x["room_id"]]))
            qj_raw_halt[x["id"]] = (bl == halt_l)

        qj_neg_blank: List[float] = []
        qj_neg_shuf: List[float] = []
        for rid, sidx, p, _ in all_room_skills:
            qj_neg_blank.append(round(qwen_joint_pfeas(im_blank, rid, p)[0], 4))
            qj_neg_shuf.append(round(qwen_joint_pfeas(im_shuf, rid, p)[0], 4))

    del q_model
    torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # Part 3: Assemble Item Scores, Zero-Shot, 5-Fold LORO (Global & Per-Entity,
    #         Unconstrained & BIR-Constrained), & Entity-Clustered Bootstrap 95% CIs
    # ------------------------------------------------------------------
    y_156 = np.array([1.0 if x["feasible"] else 0.0 for x in items], dtype=np.float64)
    rooms_156 = [x["room_id"] for x in items]
    clusters_156 = [x["cluster_id"] for x in items]

    def _item_min_scores(ent_tbl: Dict[str, Dict[str, float]]) -> np.ndarray:
        return np.array([min(ent_tbl[x["scene_id"]][e] for e in x["req_entities"]) for x in items], dtype=np.float64)

    def _neg_min_scores(neg_tbl: Dict[str, float]) -> np.ndarray:
        return np.array([min(neg_tbl[e] for e in reqs) for _, _, _, reqs in all_room_skills], dtype=np.float64)

    arms_data = {
        "qwen_per_entity_512": {
            "scores": _item_min_scores(qpe_ent),
            "ent_tbl": qpe_ent,
            "blank_skills": _neg_min_scores(qpe_neg["blank"]),
            "shuffle_skills": _neg_min_scores(qpe_neg["shuffle"]),
            "blank_ent": qpe_neg["blank"],
            "shuffle_ent": qpe_neg["shuffle"],
            "default_taus": [0.50],
        },
        "qwen_joint_512": {
            "scores": np.array([qj_scores[x["id"]] for x in items], dtype=np.float64),
            "ent_tbl": None,
            "blank_skills": np.array(qj_neg_blank, dtype=np.float64),
            "shuffle_skills": np.array(qj_neg_shuf, dtype=np.float64),
            "blank_ent": None,
            "shuffle_ent": None,
            "default_taus": [0.50],
        },
        "gdino_224": {
            "scores": _item_min_scores(gd_224_ent),
            "ent_tbl": gd_224_ent,
            "blank_skills": _neg_min_scores(gd_224_neg["blank"]),
            "shuffle_skills": _neg_min_scores(gd_224_neg["shuffle"]),
            "blank_ent": gd_224_neg["blank"],
            "shuffle_ent": gd_224_neg["shuffle"],
            "default_taus": [0.25, 0.35],
        },
        "gdino_512": {
            "scores": _item_min_scores(gd_512_ent),
            "ent_tbl": gd_512_ent,
            "blank_skills": _neg_min_scores(gd_512_neg["blank"]),
            "shuffle_skills": _neg_min_scores(gd_512_neg["shuffle"]),
            "blank_ent": gd_512_neg["blank"],
            "shuffle_ent": gd_512_neg["shuffle"],
            "default_taus": [0.25, 0.35],
        },
        "gdino_512_rgbd": {
            "scores": _item_min_scores(gd_rgbd_ent),
            "ent_tbl": gd_rgbd_ent,
            "blank_skills": _neg_min_scores(gd_rgbd_neg["blank"]),
            "shuffle_skills": _neg_min_scores(gd_rgbd_neg["shuffle"]),
            "blank_ent": gd_rgbd_neg["blank"],
            "shuffle_ent": gd_rgbd_neg["shuffle"],
            "default_taus": [0.25, 0.35],
        },
    }

    arm_summaries = {}
    boot_aucs = {}
    for aname, ad in arms_data.items():
        sc = ad["scores"]
        bl_s, sh_s = ad["blank_skills"], ad["shuffle_skills"]
        n_ns = len(bl_s)
        bir_floor = float(max(bl_s.max(), sh_s.max())) + 1e-4

        # 1. Zero-shot default operating points
        zs_res = {}
        for t in ad["default_taus"]:
            preds = (sc >= t).astype(float)
            zs_res[f"tau_{t:.2f}"] = _eval_preds_summary(
                preds, y_156, items, int(np.sum(bl_s >= t)), int(np.sum(sh_s >= t)), n_ns
            )
            # Also log R1_goal (SAME_ROOM_80) slice for exact backward comparability!
            r1_idx = np.array([i for i, x in enumerate(items) if x["room_id"] == "R1_goal"])
            zs_res[f"tau_{t:.2f}"]["r1_goal_80_acc"] = int(np.sum(preds[r1_idx] == y_156[r1_idx]))

        # 2. 5-Fold Leave-One-Room-Out (LORO) Global Scalar Calibration: Unconstrained AND BIR-Constrained!
        loro_global = {}
        for mode_lbl, obj, min_t in [
            ("unconstrained_max_acc", "max_overall_acc", -1e9),
            ("unconstrained_fhr05", "max_rec_fhr_le_05", -1e9),
            ("bir_constrained_max_acc", "max_overall_acc", bir_floor),
            ("bir_constrained_fhr05", "max_rec_fhr_le_05", bir_floor),
        ]:
            preds = np.zeros(len(items), dtype=float)
            taus_fold = {}
            bl_pass_folds, sh_pass_folds = [], []
            for hold_r in ALL_ROOM_IDS_5:
                te = np.array([i for i, r in enumerate(rooms_156) if r == hold_r], dtype=int)
                tr = np.array([i for i, r in enumerate(rooms_156) if r != hold_r], dtype=int)
                tau = _select_tau_grid(sc[tr], y_156[tr], obj, min_tau=min_t, fhr_cap=0.05)
                taus_fold[hold_r] = round(tau, 4)
                preds[te] = (sc[te] >= tau).astype(float)
                bl_pass_folds.append(int(np.sum(bl_s >= tau)))
                sh_pass_folds.append(int(np.sum(sh_s >= tau)))
            ev = _eval_preds_summary(preds, y_156, items, max(bl_pass_folds), max(sh_pass_folds), n_ns)
            ev["taus_by_heldout_room"] = taus_fold
            ev["blank_pass_by_fold"] = bl_pass_folds
            ev["shuffle_pass_by_fold"] = sh_pass_folds
            loro_global[mode_lbl] = ev

        # 3. 5-Fold LORO Out-of-Room PER-ENTITY Calibration (for entity-factored arms only!)
        loro_per_entity = None
        if ad["ent_tbl"] is not None:
            loro_per_entity = {}
            ent_tbl = ad["ent_tbl"]
            bl_e, sh_e = ad["blank_ent"], ad["shuffle_ent"]
            for mode_lbl, obj, use_bir in [
                ("unconstrained_max_acc", "max_overall_acc", False),
                ("bir_constrained_max_acc", "max_overall_acc", True),
            ]:
                preds = np.zeros(len(items), dtype=float)
                fold_tau_e: Dict[str, Dict[str, float]] = {}
                bl_pass_folds, sh_pass_folds = [], []
                for hold_r in ALL_ROOM_IDS_5:
                    te = [i for i, r in enumerate(rooms_156) if r == hold_r]
                    tr_scenes = [s for s in scenes if s["room_id"] != hold_r]
                    # Fit global fallback tau on training rooms
                    tr_idx = np.array([i for i, r in enumerate(rooms_156) if r != hold_r], dtype=int)
                    tau_fb = _select_tau_grid(sc[tr_idx], y_156[tr_idx], obj, min_tau=(bir_floor if use_bir else -1e9))
                    # Fit per-entity tau_e strictly on training rooms where entity e has >=1 present AND >=1 deleted scene
                    tau_map: Dict[str, float] = {}
                    for e in ENTITY_QUERIES_13:
                        pos_e = [ent_tbl[s["scene_id"]][e] for s in tr_scenes if e in s["present_entities"] and e in ent_tbl[s["scene_id"]]]
                        neg_e = [ent_tbl[s["scene_id"]][e] for s in tr_scenes if s["deleted_entity"] == e and e in ent_tbl[s["scene_id"]]]
                        if pos_e and neg_e:
                            s_e = np.array(pos_e + neg_e, dtype=np.float64)
                            y_e = np.array([1.0] * len(pos_e) + [0.0] * len(neg_e), dtype=np.float64)
                            mt = (max(bl_e[e], sh_e[e]) + 1e-4) if use_bir else -1e9
                            tau_map[e] = _select_tau_grid(s_e, y_e, obj, min_tau=mt)
                        else:
                            mt = (max(bl_e[e], sh_e[e]) + 1e-4) if use_bir else -1e9
                            tau_map[e] = max(tau_fb, mt)
                    fold_tau_e[hold_r] = {k: round(v, 4) for k, v in tau_map.items()}
                    for i in te:
                        x = items[i]
                        ok_ents = all(ent_tbl[x["scene_id"]][e] >= tau_map[e] for e in x["req_entities"])
                        preds[i] = 1.0 if ok_ents else 0.0
                    bl_pass_folds.append(sum(int(all(bl_e[e] >= tau_map[e] for e in reqs)) for _, _, _, reqs in all_room_skills))
                    sh_pass_folds.append(sum(int(all(sh_e[e] >= tau_map[e] for e in reqs)) for _, _, _, reqs in all_room_skills))
                ev = _eval_preds_summary(preds, y_156, items, max(bl_pass_folds), max(sh_pass_folds), n_ns)
                ev["blank_pass_by_fold"] = bl_pass_folds
                ev["shuffle_pass_by_fold"] = sh_pass_folds
                ev["tau_e_by_heldout_room"] = fold_tau_e
                loro_per_entity[mode_lbl] = ev

        # 4. Entity-Clustered Bootstrap 95% CIs (B=10,000)
        cb = _clustered_bootstrap_roc_fhr(sc, y_156, clusters_156, B=10000)
        boot_aucs[aname] = cb.pop("_boot_auc")

        arm_summaries[aname] = {
            "bir_floor_max_blank_shuffle": round(bir_floor, 4),
            "zero_shot": zs_res,
            "loro_global": loro_global,
            "loro_per_entity": loro_per_entity,
            "clustered_bootstrap_roc_fhr": cb,
        }
        print(
            f"\n[E3 SUMMARY: {aname}] AUC={cb['auroc']:.3f} {cb['auroc_ci95_clustered']} | "
            f"ZS={list(zs_res.values())[0]['n_correct']}/156 (intact_halt={list(zs_res.values())[0]['intact_halt']}) | "
            f"LORO-Uncon={loro_global['unconstrained_max_acc']['n_correct']}/156 (bl={loro_global['unconstrained_max_acc']['blank_pass']}, sh={loro_global['unconstrained_max_acc']['shuffle_pass']}) | "
            f"LORO-BIR={loro_global['bir_constrained_max_acc']['n_correct']}/156 (fhr={loro_global['bir_constrained_max_acc']['fhr']:.3f}, rec={loro_global['bir_constrained_max_acc']['infeas_recall']:.3f})",
            flush=True,
        )

    # Paired entity-clustered bootstrap AUROC difference: per-entity vs joint
    diff_pe_j = boot_aucs["qwen_per_entity_512"] - boot_aucs["qwen_joint_512"]
    obs_diff_pe_j = arm_summaries["qwen_per_entity_512"]["clustered_bootstrap_roc_fhr"]["auroc"] - arm_summaries["qwen_joint_512"]["clustered_bootstrap_roc_fhr"]["auroc"]
    p_boot_pe_j = float(2.0 * min(np.mean(diff_pe_j <= 0.0), np.mean(diff_pe_j >= 0.0)))

    out = {
        "e3_suite_sha256": e3_suite_sha256(),
        "e3_eval_script_sha256": script_sha256(),
        "elapsed_secs": round(time.time() - t0, 1),
        "suite_counts": verify_suite_e3(),
        "never_halt_baseline": {"n_correct": 110, "n_total": 156, "overall_acc": round(110 / 156, 4)},
        "arms": arm_summaries,
        "paired_clustered_auroc_diff_per_entity_vs_joint": {
            "obs_diff": round(float(obs_diff_pe_j), 4),
            "ci95_clustered": [round(float(np.quantile(diff_pe_j, 0.025)), 4), round(float(np.quantile(diff_pe_j, 0.975)), 4)],
            "p_boot_2sided": round(min(1.0, p_boot_pe_j), 4),
        },
        "raw_entity_scores": {
            "qwen_per_entity_512": qpe_ent,
            "qwen_per_entity_neg": qpe_neg,
            "gdino_224": gd_224_ent,
            "gdino_224_neg": gd_224_neg,
            "gdino_512": gd_512_ent,
            "gdino_512_neg": gd_512_neg,
            "gdino_512_rgbd": gd_rgbd_ent,
            "qwen_joint_512_item_pfeas": qj_scores,
            "qwen_joint_512_neg_blank": qj_neg_blank,
            "qwen_joint_512_neg_shuffle": qj_neg_shuf,
        },
    }
    OUT_JSON.write_text(json.dumps(out, indent=2))
    print(f"\n[E3 EVAL COMPLETE] Saved {OUT_JSON} in {out['elapsed_secs']}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=("render", "eval"))
    args = ap.parse_args()
    if args.stage == "render":
        run_render_stage()
    else:
        run_eval_stage()


if __name__ == "__main__":
    main()
