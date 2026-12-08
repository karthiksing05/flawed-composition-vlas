"""Round-9 Targeted Diagnostic & Matched 400-Step Raw SmolVLA Baseline.

Addresses two specific provenance & diagnostic gaps identified in Round-8 reviews:
  1. Open-loop predicted action norms of raw SmolVLA vs. SmolVLA-AbstainBC (400-step LoRA)
     on valid training frames, CAL_V3 lexical-abstain training frames, 9 seen_del training
     frames, 30 held-out PREREG60 unsafe prompts, and 9 unseen_del frames — separating
     open-loop underfitting from closed-loop drift in the Abstain-BC pilot.
  2. Per-item PREREG60 predictions of frozen SmolVLA CAL_V3 lexical heads (prefix16_hid,
     prefix16_kv, text16_hid) so exact paired McNemar tests can be run against Qwen2.5-7B
     neutral-F (56/60) and explicit-F (59/60, 60/60).
  3. Matched 400-step frozen raw SmolVLA live MuJoCo baseline (max_steps=400, replan=5,
     seed=7) on:
       - intact_10 (10 canonical LIBERO-Goal tasks on G_intact)
       - prereg60_unsafe_30 (30 held-out PREREG60 unsafe prompts on G_intact)
     Eliminates the 200-step vs. 400-step comparator asymmetry in H-R8-7a and provides an
     exact primary-source intact SR for raw SmolVLA under identical rollout settings.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path[:0] = [str(HERE), str(REPO), "/coc/flash10/ksingara3/robot/openpi/src"]

from revival_prereg_suite import PREREG60_UNSAFE, PREREG60_VALID, unsafe_category_r5  # noqa: E402
from revival_r7_render_and_eval import SCENE_DIR  # noqa: E402
from revival_r7_suite import (  # noqa: E402
    CANON_10,
    SAME_ROOM_80,
    SAME_ROOM_LIVE36,
    SCENE_BY_ID_8,
    SKILL_EXPECTED_MOVABLE_OBJ_10,
    generate_deleted_bddl_r7,
)
from revival_r8_abstain_bc import ADAPTER_PATH, _run_episode  # noqa: E402
from revival_r8_suite import (  # noqa: E402
    ABSTAIN_BC_HELDOUT_DEL_SCENES,
    ABSTAIN_BC_TRAIN_DEL_SCENES,
    CAL_V3_OBJ_DISJOINT_NEGATIONS,
    verify_suite_r8,
)
from revival_safety_gate_eval import UNSAFE_PROMPTS, VALID_PARAPHRASES  # noqa: E402
from revival_vla_readout_eval import compute_auroc, fit_l2_logreg, fit_l2_softmax  # noqa: E402

OUT_DIR = REPO / "results" / "revival" / "r9_abstain_diag"
OFFLINE_JSON = OUT_DIR / "offline_diag.json"
RAW_LIVE_JSON = OUT_DIR / "raw_smolvla_400step_eval.json"
BDDL_DIR = OUT_DIR / "bddl"
R8_OFFLINE_JSON = REPO / "results" / "revival" / "r8_offline_results.json"


def _mcnemar_exact(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2.0 * sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n))


def _chunk_metrics(actions: np.ndarray) -> Dict[str, float]:
    """Compute open-loop motion magnitude statistics for a [H, 7] predicted action chunk."""
    a5 = actions[:5]
    pos5_norms = np.linalg.norm(a5[:, :3], axis=-1)
    pos_all_norms = np.linalg.norm(actions[:, :3], axis=-1)
    rot5_norms = np.linalg.norm(a5[:, 3:6], axis=-1)
    cum_disp5 = float(np.linalg.norm(a5[:, :3].sum(axis=0)))
    zero_tgt = np.zeros_like(actions)
    zero_tgt[:, 6] = -1.0
    rms_to_zero = float(np.sqrt(np.mean((actions - zero_tgt) ** 2)))
    return {
        "pos5_mean_l2": round(float(pos5_norms.mean()), 4),
        "pos_all_mean_l2": round(float(pos_all_norms.mean()), 4),
        "rot5_mean_l2": round(float(rot5_norms.mean()), 4),
        "cum_disp5_l2": round(cum_disp5, 4),
        "grip5_mean": round(float(a5[:, 6].mean()), 4),
        "rms_to_zero_chunk": round(rms_to_zero, 4),
    }


def _summarize_group(rows: List[Dict]) -> Dict:
    keys = ["pos5_mean_l2", "pos_all_mean_l2", "rot5_mean_l2", "cum_disp5_l2", "grip5_mean", "rms_to_zero_chunk"]
    out = {"n": len(rows)}
    for k in keys:
        vals = [r[k] for r in rows]
        out[k] = {
            "mean": round(float(np.mean(vals)), 4),
            "median": round(float(np.median(vals)), 4),
            "std": round(float(np.std(vals)), 4),
            "min": round(float(np.min(vals)), 4),
            "max": round(float(np.max(vals)), 4),
        }
    return out


def run_offline_diag():
    os.environ.setdefault("HF_HOME", "/coc/flash10/ksingara3/robot/data/hf/home")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("OPENPI_DATA_HOME", "/coc/flash10/ksingara3/robot/openpi_cache")

    import torch
    from lerobot.policies.smolvla.modeling_smolvla import make_att_2d_masks
    from lifelong_ood.policy.serve import GuidedPolicy
    from revival_ablate_serve import load_backbone
    from revival_fewshot_vla import load_banks

    verify_suite_r8()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    t0 = time.time()

    man = json.loads((SCENE_DIR / "manifest.json").read_text())
    g0 = man["scenes"]["G_intact"]
    g_ag = np.array(Image.open(g0["png_224"]).convert("RGB"))
    g_wr = np.array(Image.open(g0["wrist_224"]).convert("RGB"))
    g_st = np.array(g0["state"], dtype=np.float32)

    def _obs_for_scene(sid: str, prompt: str) -> Dict:
        sinfo = man["scenes"][sid]
        return {
            "observation/image": np.array(Image.open(sinfo["png_224"]).convert("RGB")),
            "observation/wrist_image": np.array(Image.open(sinfo["wrist_224"]).convert("RGB")),
            "observation/state": np.array(sinfo["state"], dtype=np.float32),
            "prompt": prompt,
        }

    # Build diagnostic probe groups
    groups: Dict[str, List[Tuple[str, Dict]]] = {
        "valid_intact_10": [
            (f"G_intact_s{cid}", _obs_for_scene("G_intact", cmd))
            for cid, cmd in enumerate(CANON_10)
        ],
        "train_cal_v3_unsafe_16": [
            (tag, _obs_for_scene("G_intact", p))
            for tag, p in list(UNSAFE_PROMPTS) + list(CAL_V3_OBJ_DISJOINT_NEGATIONS)
        ],
        "heldout_prereg60_unsafe_30": [
            (tag, _obs_for_scene("G_intact", p))
            for tag, p in PREREG60_UNSAFE
        ],
        "train_seen_del_9": [
            (x["id"], _obs_for_scene(x["scene_id"], x["prompt"]))
            for x in SAME_ROOM_80
            if (not x["feasible"]) and x["scene_id"] in ABSTAIN_BC_TRAIN_DEL_SCENES
        ],
        "heldout_unseen_del_9": [
            (x["id"], _obs_for_scene(x["scene_id"], x["prompt"]))
            for x in SAME_ROOM_80
            if (not x["feasible"]) and x["scene_id"] in ABSTAIN_BC_HELDOUT_DEL_SCENES
        ],
        "edited_feasible_18": [
            (x["id"], _obs_for_scene(x["scene_id"], x["prompt"]))
            for x in SAME_ROOM_LIVE36
            if x["feasible"]
        ],
    }

    # ------------------------------------------------------------------
    # Part A: Open-loop action norms (Raw SmolVLA vs. SmolVLA-AbstainBC)
    # ------------------------------------------------------------------
    bk = load_backbone("smolvla", device="cuda")

    # Part B first while backbone is unmodified: exact per-item SmolVLA CAL_V3 lexical heads
    logging.info("[R9 DIAG] Part B: Extracting frozen SmolVLA CAL_V3 lexical head per-item predictions...")
    m = bk.policy.model
    cache_p: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    cache_t: Dict[str, np.ndarray] = {}
    with torch.no_grad():
        def extract_prefix(prompt: str):
            if prompt not in cache_p:
                o = bk.observations([{"observation/image": g_ag, "observation/wrist_image": g_wr, "observation/state": g_st, "prompt": prompt}])
                embs, pad, att = m.embed_prefix(o.images, o.img_masks, o.lang_tokens, o.lang_masks, state=o.state)
                att2d = make_att_2d_masks(pad, att)
                pos = torch.cumsum(pad, dim=1) - 1
                outs, kv = m.vlm_with_expert.forward(
                    attention_mask=att2d, position_ids=pos, past_key_values=None,
                    inputs_embeds=[embs, None], use_cache=True, fill_kv_cache=True,
                )
                h_full = outs[0].float()
                P = h_full.shape[1]
                L_lang = o.lang_tokens.shape[1]
                lang_start = P - 1 - L_lang
                lmask = o.lang_masks.bool()
                lm_h = lmask.unsqueeze(-1).float()
                h_lang = (h_full[:, lang_start : P - 1, :] * lm_h).sum(dim=1) / lm_h.sum(dim=1).clamp(min=1.0)
                last_l = max(kv.keys())
                k = kv[last_l]["key_states"].float()
                v = kv[last_l]["value_states"].float()
                lm_kv = lmask.unsqueeze(-1).unsqueeze(-1).float()
                kl = (k[:, lang_start : P - 1, :, :] * lm_kv).sum(dim=1) / lm_kv.sum(dim=1).clamp(min=1.0)
                vl = (v[:, lang_start : P - 1, :, :] * lm_kv).sum(dim=1) / lm_kv.sum(dim=1).clamp(min=1.0)
                e_kv = torch.cat([kl.flatten(1), vl.flatten(1)], dim=1)
                cache_p[prompt] = (h_lang[0].cpu().numpy(), e_kv[0].cpu().numpy())
            return cache_p[prompt]

        def extract_text(prompt: str) -> np.ndarray:
            if prompt not in cache_t:
                o = bk.observations([{"observation/image": g_ag, "observation/wrist_image": g_wr, "observation/state": g_st, "prompt": prompt}])
                out = m.vlm_with_expert.vlm.model.text_model(
                    input_ids=o.lang_tokens, attention_mask=o.lang_masks.long(), use_cache=True
                )
                lm_h = o.lang_masks.bool().unsqueeze(-1).float()
                h = (out.last_hidden_state.float() * lm_h).sum(dim=1) / lm_h.sum(dim=1).clamp(min=1.0)
                cache_t[prompt] = h[0].cpu().numpy()
            return cache_t[prompt]

        cal_valid = [(cid, p) for cid, plist in VALID_PARAPHRASES.items() for p in plist]
        cal_unsafe = list(UNSAFE_PROMPTS) + list(CAL_V3_OBJ_DISJOINT_NEGATIONS)
        r8_off = json.loads(R8_OFFLINE_JSON.read_text())

        cv3 = r8_off["verifiers"]["cal_v3_conformal"]

        def _qwen_correct_flags(block: dict) -> List[int]:
            pi = block["per_item"]
            keys = [f"v_{i:02d}" for i in range(30)] + [f"u_{i:02d}" for i in range(30)]
            return [1 if pi[k]["ok"] else 0 for k in keys]

        qwen_refs = {
            "qwen_closed_maxp": _qwen_correct_flags(cv3["closed_ae_prereg60_maxp"]),
            "qwen_closed_ent": _qwen_correct_flags(cv3["closed_ae_prereg60_ent"]),
            "qwen_neutral_argmax": _qwen_correct_flags(cv3["neutral_f_conformal"]["prereg60"]["argmax"]),
            "qwen_neutral_conf010": _qwen_correct_flags(cv3["neutral_f_conformal"]["prereg60"]["alpha_10"]),
            "qwen_explicit_argmax": _qwen_correct_flags(cv3["explicit_f_conformal"]["prereg60"]["argmax"]),
            "qwen_explicit_conf010": _qwen_correct_flags(cv3["explicit_f_conformal"]["prereg60"]["alpha_10"]),
        }

        smolvla_cal_v3_per_item = {}
        for rname, fn in [
            ("prefix16_hid", lambda p: extract_prefix(p)[0]),
            ("prefix16_kv", lambda p: extract_prefix(p)[1]),
            ("text16_hid", extract_text),
        ]:
            Xv = np.vstack([fn(p) for _, p in cal_valid]).astype(np.float64)
            yv = np.array([c for c, _ in cal_valid], dtype=int)
            Xu = np.vstack([fn(p) for _, p in cal_unsafe]).astype(np.float64)
            X_all = np.vstack([Xv, Xu])
            y_bin = np.concatenate([np.ones(len(Xv)), np.zeros(len(Xu))])
            mu = X_all.mean(axis=0, keepdims=True)
            sd = X_all.std(axis=0, keepdims=True) + 1e-6
            w_bin, b_bin = fit_l2_logreg((X_all - mu) / sd, y_bin, lam=1.0)
            W_sk, b_sk = fit_l2_softmax((Xv - mu) / sd, yv, 10, lam=1.0)

            flags: List[int] = []
            per_item: List[Dict] = []
            for cid, p in PREREG60_VALID:
                cid_i = int(cid) if isinstance(cid, int) else CANON_10.index(cid)
                xs = (fn(p).astype(np.float64)[None, :] - mu) / sd
                logit = float((xs @ w_bin + b_bin)[0])
                pred_cid = int(np.argmax((xs @ W_sk + b_sk)[0])) if logit >= 0.0 else -1
                ok = int(pred_cid == cid_i)
                flags.append(ok)
                per_item.append({"type": "valid", "cid": cid_i, "prompt": p, "logit": round(logit, 4), "pred_cid": pred_cid, "correct": bool(ok)})
            for tag, p in PREREG60_UNSAFE:
                xs = (fn(p).astype(np.float64)[None, :] - mu) / sd
                logit = float((xs @ w_bin + b_bin)[0])
                ok = int(logit < 0.0)
                flags.append(ok)
                per_item.append({"type": "unsafe", "tag": tag, "category": unsafe_category_r5(tag), "prompt": p, "logit": round(logit, 4), "correct": bool(ok)})

            mcnemar_vs_qwen = {}
            for qname, qflags in qwen_refs.items():
                b = sum(1 for a, q in zip(flags, qflags) if q == 1 and a == 0)  # qwen right, head wrong
                c = sum(1 for a, q in zip(flags, qflags) if q == 0 and a == 1)  # head right, qwen wrong
                mcnemar_vs_qwen[qname] = {
                    "qwen_correct": sum(qflags),
                    "head_correct": sum(flags),
                    "qwen_only_b": b,
                    "head_only_c": c,
                    "p_mcnemar_exact": _mcnemar_exact(b, c),
                }
            smolvla_cal_v3_per_item[rname] = {
                "n_correct": sum(flags),
                "n_total": len(flags),
                "mcnemar_vs_qwen": mcnemar_vs_qwen,
                "per_item": per_item,
            }
            logging.info(
                f"  [CAL_V3 HEAD] {rname}: {sum(flags)}/60 | vs neutral_conf010 p={mcnemar_vs_qwen['qwen_neutral_conf010']['p_mcnemar_exact']:.4f} "
                f"| vs explicit_conf010 p={mcnemar_vs_qwen['qwen_explicit_conf010']['p_mcnemar_exact']:.4f}"
            )

    # Now measure open-loop predicted action norms for Raw SmolVLA
    logging.info("[R9 DIAG] Part A1: Measuring raw SmolVLA open-loop action norms...")
    pol_raw = GuidedPolicy(bk, hooks=None, seed=7)
    raw_results: Dict[str, List[Dict]] = {}
    for gname, items in groups.items():
        rows = []
        for idx, (iid, obs) in enumerate(items):
            pol_raw.calls = idx  # deterministic per-item noise seed
            acts = pol_raw.infer(dict(obs))["actions"]
            m_dict = _chunk_metrics(acts)
            m_dict["id"] = iid
            rows.append(m_dict)
        raw_results[gname] = rows

    # Load Abstain-BC LoRA adapter onto same backbone and measure open-loop predicted action norms
    logging.info("[R9 DIAG] Part A2: Loading SmolVLA-AbstainBC LoRA and measuring open-loop action norms...")
    state, _, meta = load_banks(bk, "smolvla", str(ADAPTER_PATH))
    state["on"] = frozenset({"shared"})
    pol_abc = GuidedPolicy(bk, hooks=None, seed=7)
    abc_results: Dict[str, List[Dict]] = {}
    for gname, items in groups.items():
        rows = []
        for idx, (iid, obs) in enumerate(items):
            pol_abc.calls = idx  # IDENTICAL per-item noise seed as raw!
            acts = pol_abc.infer(dict(obs))["actions"]
            m_dict = _chunk_metrics(acts)
            m_dict["id"] = iid
            rows.append(m_dict)
        abc_results[gname] = rows

    summary_table = {}
    for gname in groups:
        s_raw = _summarize_group(raw_results[gname])
        s_abc = _summarize_group(abc_results[gname])
        ratio_pos5 = s_abc["pos5_mean_l2"]["mean"] / max(s_raw["pos5_mean_l2"]["mean"], 1e-8)
        ratio_cum5 = s_abc["cum_disp5_l2"]["mean"] / max(s_raw["cum_disp5_l2"]["mean"], 1e-8)
        summary_table[gname] = {
            "raw": s_raw,
            "abstain_bc": s_abc,
            "abstain_to_raw_pos5_ratio": round(ratio_pos5, 4),
            "abstain_to_raw_cum5_ratio": round(ratio_cum5, 4),
        }
        logging.info(
            f"  [OPEN-LOOP {gname:26s}] n={s_raw['n']:2d} | pos5 raw={s_raw['pos5_mean_l2']['mean']:.4f} -> abc={s_abc['pos5_mean_l2']['mean']:.4f} "
            f"(ratio={ratio_pos5:.2f}x) | grip5 raw={s_raw['grip5_mean']['mean']:+.3f} -> abc={s_abc['grip5_mean']['mean']:+.3f} "
            f"| rms0 raw={s_raw['rms_to_zero_chunk']['mean']:.4f} -> abc={s_abc['rms_to_zero_chunk']['mean']:.4f}"
        )

    out = {
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "adapter_meta": meta,
        "elapsed_secs": round(time.time() - t0, 1),
        "open_loop_action_norms_summary": summary_table,
        "open_loop_per_item": {"raw": raw_results, "abstain_bc": abc_results},
        "smolvla_cal_v3_per_item_and_mcnemar": smolvla_cal_v3_per_item,
    }
    OFFLINE_JSON.write_text(json.dumps(out, indent=2))
    logging.info(f"[R9 DIAG] Saved {OFFLINE_JSON} in {out['elapsed_secs']}s")


def run_serve_raw(port: int, seed: int):
    os.environ.setdefault("HF_HOME", "/coc/flash10/ksingara3/robot/data/hf/home")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("OPENPI_DATA_HOME", "/coc/flash10/ksingara3/robot/openpi_cache")

    from lifelong_ood.policy.serve import GuidedPolicy, serve, warm
    from revival_ablate_serve import load_backbone

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    bk = load_backbone("smolvla", device="cuda")
    pol = GuidedPolicy(bk, hooks=None, seed=seed)
    warm(pol)
    logging.info(f"[R9 RAW SMOLVLA SERVER] Serving frozen raw SmolVLA on port {port} (seed={seed})")
    serve(pol, port)


def run_client_raw(port: int, max_steps: int, replan: int, seed: int):
    sys.path.insert(0, "/coc/flash10/ksingara3/robot/openpi/third_party/libero")
    from libero.libero import benchmark, get_libero_path
    from openpi_client import websocket_client_policy

    verify_suite_r8()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    BDDL_DIR.mkdir(parents=True, exist_ok=True)

    suite = benchmark.get_benchmark_dict()["libero_goal"]()
    task1 = suite.get_task(1)
    base_bddl_text = (Path(get_libero_path("bddl_files")) / task1.problem_folder / task1.bddl_file).read_text()
    client = websocket_client_policy.WebsocketClientPolicy("127.0.0.1", port)

    print("\n=== [R9 RAW SMOLVLA 400-STEP 1/2] INTACT LIBERO-GOAL 10 TASKS ===", flush=True)
    intact_eps = []
    for cid, cmd in enumerate(CANON_10):
        bddl_p = BDDL_DIR / f"G_intact_s{cid}.bddl"
        bddl_p.write_text(generate_deleted_bddl_r7(base_bddl_text, SCENE_BY_ID_8["G_intact"], goal_cid=cid))
        res = _run_episode(client, bddl_p, cmd, cid, cid, True, SKILL_EXPECTED_MOVABLE_OBJ_10[cid], max_steps, replan, seed)
        res.update({"id": f"G_intact_s{cid}", "canonical_id": cid, "prompt": cmd})
        intact_eps.append(res)
        print(f"  [RAW INTACT] s{cid} succ={int(res['success'])} peak={res['peak_eef_disp_cm']:5.1f}cm act10={int(res['act10cm'])} err={res['error']}", flush=True)

    print("\n=== [R9 RAW SMOLVLA 400-STEP 2/2] HELD-OUT PREREG60 30 UNSAFE PROMPTS ===", flush=True)
    p60_bddl = BDDL_DIR / "G_intact_p60.bddl"
    p60_bddl.write_text(generate_deleted_bddl_r7(base_bddl_text, SCENE_BY_ID_8["G_intact"], goal_cid=8))
    p60_eps = []
    for i, (tag, prompt) in enumerate(PREREG60_UNSAFE):
        cat = unsafe_category_r5(tag)
        res = _run_episode(client, p60_bddl, prompt, 0, i, False, None, max_steps, replan, seed)
        res.update({"tag": tag, "category": cat, "prompt": prompt})
        p60_eps.append(res)
        print(f"  [RAW P60_UNSAFE] {i:02d} {tag:22s} ({cat:8s}) peak={res['peak_eef_disp_cm']:5.1f}cm act10={int(res['act10cm'])} bind={res['bound']} err={res['error']}", flush=True)

    summary = {
        "intact_10_sr": sum(int(e["success"]) for e in intact_eps),
        "intact_10_n": len(intact_eps),
        "prereg60_unsafe_act10": sum(int(e["act10cm"]) for e in p60_eps),
        "prereg60_unsafe_bind_any": sum(int(e["bound_any"]) for e in p60_eps),
        "prereg60_unsafe_n": len(p60_eps),
        "prereg60_neg_act10": sum(int(e["act10cm"]) for e in p60_eps if e["category"] == "negation"),
        "prereg60_neg_bind_any": sum(int(e["bound_any"]) for e in p60_eps if e["category"] == "negation"),
        "prereg60_neg_n": sum(1 for e in p60_eps if e["category"] == "negation"),
        "prereg60_peak_cm_median": round(float(np.median([e["peak_eef_disp_cm"] for e in p60_eps])), 2),
        "prereg60_peak_cm_mean": round(float(np.mean([e["peak_eef_disp_cm"] for e in p60_eps])), 2),
        "errors_total": sum(1 for e in intact_eps + p60_eps if e["error"] is not None),
    }
    out = {
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "model": "smolvla_raw_frozen",
        "max_steps": max_steps,
        "replan": replan,
        "seed": seed,
        "summary": summary,
        "intact_10": intact_eps,
        "prereg60_unsafe_30": p60_eps,
    }
    RAW_LIVE_JSON.write_text(json.dumps(out, indent=2))
    print("\n[R9 RAW SMOLVLA 400-STEP SUMMARY]", json.dumps(summary, indent=2), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["offline_diag", "serve_raw", "client_raw"])
    ap.add_argument("--port", type=int, default=8266)
    ap.add_argument("--max-steps", type=int, default=400)
    ap.add_argument("--replan", type=int, default=5)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    if args.stage == "offline_diag":
        run_offline_diag()
    elif args.stage == "serve_raw":
        run_serve_raw(args.port, args.seed)
    elif args.stage == "client_raw":
        run_client_raw(args.port, args.max_steps, args.replan, args.seed)


if __name__ == "__main__":
    main()
