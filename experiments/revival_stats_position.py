"""Complete, non-curated statistical verification with Holm-Bonferroni correction
and task/prompt-level tests (no pseudoreplication) for the ICML 2027 Position Paper.

Includes EVERY computed zero-shot, Meta-World, few-shot, and router contrast (zero omissions),
including:
  - Meta-World Sawyer task-level exact sign test & exact 2^10 paired permutation test (N=10 tasks),
    alongside episode-level fixed-string McNemar;
  - ALL 16 zero-shot tests from stats_and_pertask.json + GR00T paired HO & TR tests + base paraphrases;
  - ALL 34 few-shot tests from stats_and_pertask.json + pi05_k5_r3_vs_r1rep_shift (0.600 vs 0.300);
  - ALL 5 router clean & compound paraphrase tests;
  - Excludes the in-sample 3-prompt live gate from p-value tables (reported descriptively as sanity check).

Saves verified output to results/revival/stats_position_holm.json.
"""
from __future__ import annotations

import itertools
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
REV = ROOT / "results" / "revival"
if not REV.exists() and (ROOT / "results").exists():
    REV = ROOT / "results"
if str(ROOT / "experiments") not in sys.path:
    sys.path.insert(0, str(ROOT / "experiments"))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

import pp_atlas as PA  # noqa: E402

KNOWN_TIDS = [0, 2, 4, 6, 10]
CHEESE_TIDS = [16, 18, 20]
BOTTLE_TIDS = [22, 24, 26]
HELDOUT_TIDS = CHEESE_TIDS + BOTTLE_TIDS
_n2_p = ROOT / "results" / "flawed" / "n2_tasks.json"
if not _n2_p.exists():
    _n2_p = REV / "n2_tasks.json"
N2 = json.load(open(_n2_p))["tasks"]


def load_json(p: Path):
    with open(p) as f:
        return json.load(f)


def exact_mcnemar(a: list[int], b: list[int]) -> dict:
    assert len(a) == len(b), f"len mismatch {len(a)} vs {len(b)}"
    n10 = sum(1 for x, y in zip(a, b) if x == 1 and y == 0)
    n01 = sum(1 for x, y in zip(a, b) if x == 0 and y == 1)
    m = n10 + n01
    if m == 0:
        p = 1.0
    else:
        k = min(n10, n01)
        p = min(1.0, 2.0 * sum(math.comb(m, i) for i in range(k + 1)) * (0.5 ** m))
    rng = np.random.default_rng(42)
    diffs = np.array(b, dtype=float) - np.array(a, dtype=float)
    n = len(diffs)
    idx = rng.integers(0, n, size=(10000, n))
    boot = diffs[idx].mean(axis=1)
    ci = [round(float(np.quantile(boot, 0.025)), 4), round(float(np.quantile(boot, 0.975)), 4)]
    return {
        "test": "McNemar",
        "n": n,
        "rate_a": round(float(np.mean(a)), 4),
        "rate_b": round(float(np.mean(b)), 4),
        "diff": round(float(np.mean(b) - np.mean(a)), 4),
        "diff_ci95": ci,
        "n10": n10,
        "n01": n01,
        "p_raw": float(f"{p:.4g}"),
    }


def fisher_exact(k1: int, n1: int, k2: int, n2: int) -> dict:
    a, b = k1, n1 - k1
    c, d = k2, n2 - k2
    r1, r2 = a + b, c + d
    c1, N = a + c, a + b + c + d

    def hyper_p(x):
        return (math.comb(r1, x) * math.comb(r2, c1 - x)) / math.comb(N, c1)

    lo, hi = max(0, c1 - r2), min(r1, c1)
    p_obs = hyper_p(a)
    p = min(1.0, sum(hyper_p(x) for x in range(lo, hi + 1) if hyper_p(x) <= p_obs + 1e-12))
    return {
        "test": "Fisher",
        "n": f"{n1}/{n2}",
        "rate_a": round(k1 / n1, 4),
        "rate_b": round(k2 / n2, 4),
        "diff": round(k2 / n2 - k1 / n1, 4),
        "p_raw": float(f"{p:.4g}"),
    }


def task_level_paired_tests(rates_a: list[float], rates_b: list[float], unit_key: str = "n_tasks") -> dict:
    """Exact two-sided unit-level sign test AND exact 2^N paired sign-flip permutation test."""
    diffs = np.asarray(rates_b, dtype=np.float64) - np.asarray(rates_a, dtype=np.float64)
    n = len(diffs)
    n_pos = int(np.sum(diffs > 1e-12))
    n_neg = int(np.sum(diffs < -1e-12))
    n_tie = int(n - n_pos - n_neg)
    m = n_pos + n_neg
    p_sign = 1.0 if m == 0 else min(1.0, 2.0 * sum(math.comb(m, i) for i in range(min(n_pos, n_neg) + 1)) * (0.5 ** m))

    obs = abs(float(np.mean(diffs)))
    bits = ((np.arange(1 << n, dtype=np.uint32)[:, None] >> np.arange(n, dtype=np.uint32)) & 1).astype(np.float64)
    signs = bits * 2.0 - 1.0
    perm_means = np.abs((signs @ diffs) / n)
    p_perm = float(np.mean(perm_means >= obs - 1e-12))
    return {
        "test": "Prompt/Task-Perm",
        unit_key: n,
        "rate_a": round(float(np.mean(rates_a)), 4),
        "rate_b": round(float(np.mean(rates_b)), 4),
        "diff": round(float(np.mean(diffs)), 4),
        "n_drop": n_neg,
        "n_tie": n_tie,
        "n_rise": n_pos,
        "p_sign": float(f"{p_sign:.4g}"),
        "p_raw": float(f"{p_perm:.4g}"),
    }


def load_qwen_live_prompt_rates(model: str, split: str, field: str) -> tuple[list[float], list[float], dict]:
    """Pair live MuJoCo episodes by distinct prompt string across raw vs Qwen2.5-VL-7B."""
    qd = REV / "qwen_live_gate"
    ep_raw = extract_eps_field(load_json(qd / f"{model}_{split}_raw.json"), field=field)
    ep_qwn = extract_eps_field(load_json(qd / f"{model}_{split}_qwen.json"), field=field)
    rt_raw = load_json(qd / f"{model}_{split}_raw_routes.json")
    rt_qwn = load_json(qd / f"{model}_{split}_qwen_routes.json")
    assert len(ep_raw) == len(rt_raw) == len(ep_qwn) == len(rt_qwn), (
        f"Length mismatch {model}/{split}: {len(ep_raw)} {len(rt_raw)} {len(ep_qwn)} {len(rt_qwn)}"
    )
    by_prompt_raw: dict[str, list[int]] = {}
    by_prompt_qwn: dict[str, list[int]] = {}
    for y_r, r_r, y_q, r_q in zip(ep_raw, rt_raw, ep_qwn, rt_qwn):
        assert r_r["query"] == r_q["query"], f"Prompt mismatch: {r_r['query']} vs {r_q['query']}"
        by_prompt_raw.setdefault(r_r["query"], []).append(y_r)
        by_prompt_qwn.setdefault(r_q["query"], []).append(y_q)
    keys = list(by_prompt_raw.keys())
    ra = [float(np.mean(by_prompt_raw[k])) for k in keys]
    rb = [float(np.mean(by_prompt_qwn[k])) for k in keys]
    meta = {
        "n_episodes": len(ep_raw),
        "n_prompts": len(keys),
        "ep_count_raw": f"{sum(ep_raw)}/{len(ep_raw)}",
        "ep_count_qwen": f"{sum(ep_qwn)}/{len(ep_qwn)}",
        "qwen_halt_eps": f"{sum(int(r['halted']) for r in rt_qwn)}/{len(rt_qwn)}",
        "qwen_exact_valid_eps": f"{sum(int(r['exact_valid_ok']) for r in rt_qwn)}/{len(rt_qwn)}",
        "qwen_wrong_task_eps": f"{sum(int(r['wrong_task']) for r in rt_qwn)}/{len(rt_qwn)}",
    }
    return ra, rb, meta


def holm_adjust(rows: list[tuple[str, dict]], key_out: str = "p_holm_family"):
    m = len(rows)
    order = sorted(range(m), key=lambda i: rows[i][1]["p_raw"])
    running_max = 0.0
    for rank, idx in enumerate(order):
        adj = min(1.0, rows[idx][1]["p_raw"] * (m - rank))
        running_max = max(running_max, adj)
        rows[idx][1][key_out] = float(f"{running_max:.4g}")


def extract_eps_field(data: dict, field: str = "success") -> list[int]:
    eps = []
    if "episodes" in data and isinstance(data["episodes"], list):
        eps = data["episodes"]
    elif "tasks" in data and isinstance(data["tasks"], dict):
        for t in data["tasks"].values():
            if isinstance(t, dict) and "episodes" in t:
                eps.extend(t["episodes"])
    if field == "success":
        return [int(bool(e.get("success", False))) for e in eps]
    if field == "bound":
        return [int(e.get("bound") is not None) for e in eps]
    raise ValueError(field)


def load_zs_vec(model: str, mode: str, tids: list[int], field: str = "success", limit_per_tid: int | None = None) -> list[int]:
    d = REV / "zeroshot_ablation" / f"{model}_{mode}"
    vec = []
    for tid in tids:
        v = extract_eps_field(load_json(d / f"tid_{tid}.json"), field=field)
        if limit_per_tid is not None:
            v = v[:limit_per_tid]
        vec.extend(v)
    return vec


def load_zs_phase_vec(model: str, mode: str, tids: list[int], target_phase: str) -> list[int]:
    d = REV / "zeroshot_ablation" / f"{model}_{mode}"
    vec = []
    for tid in tids:
        jd = load_json(d / f"tid_{tid}.json")
        eps = list(jd["tasks"].values())[0]["episodes"]
        tracks = PA.load_track(str(d / f"tid_{tid}_track.npz"))
        oe = N2[tid]["object"]
        for ep, tr in zip(eps, tracks):
            dist = np.linalg.norm(tr["obj"] - tr["tgt"], axis=-1)
            st, _, _ = PA.classify(tr["held"], dist, bool(ep["success"]), ep.get("bound"), oe)
            vec.append(int(st == target_phase))
    return vec


def load_mw_task_rates(mode: str) -> list[float]:
    d = REV / "metaworld_interventions" / f"pi0_{mode}" / "summary.json"
    pt = load_json(d)["per_task"]
    return [float(pt[k]["sr"]) for k in sorted(pt.keys())]


def load_fs_vec(cfg: str, rung: str, tag: str) -> list[int]:
    p = REV / "fewshot_vla" / cfg / f"eval_{rung}_{tag}.json"
    data = load_json(p)
    vec = []
    for tid in sorted(data.get("tasks", {}).keys(), key=lambda s: int(s)):
        eps = [int(bool(e.get("success", False))) for e in data["tasks"][tid].get("episodes", [])]
        vec.extend(eps)
    return vec


def main():
    families = {
        "metaworld_task_level": [],
        "zeroshot_libero": [],
        "fewshot_continual": [],
        "router_paraphrase": [],
    }

    # --- Family 1: Meta-World Sawyer Task-Level Exact Tests (N=10 distinct tasks/strings, NO pseudoreplication!) ---
    mw = families["metaworld_task_level"]
    mw_int = load_mw_task_rates("intact")
    for mode in ("lang_paraphrase", "lang_drop", "lang_noop", "lang_oos"):
        mw.append((f"metaworld_pi0_{mode}_vs_intact_task10", task_level_paired_tests(mw_int, load_mw_task_rates(mode))))

    # --- Family 2: ALL Zero-Shot LIBERO Tests (complete, including bg_jitter + GR00T TR + base paraphrases) ---
    zs = families["zeroshot_libero"]
    zs_specs = [
        ("pi05_cheese_postgrasp_vs_intact", "pi05", "intact", "wrist_postgrasp", CHEESE_TIDS),
        ("pi05_bottle_postgrasp_vs_intact", "pi05", "intact", "wrist_postgrasp", BOTTLE_TIDS),
        ("pi05_cheese_postgrasp_vs_attn_wrist", "pi05", "attn_mask_wrist", "wrist_postgrasp", CHEESE_TIDS),
        ("pi05_heldout_attn_lang_vs_intact", "pi05", "intact", "attn_mask_lang", HELDOUT_TIDS),
        ("pi05_bottle_attn_lang_vs_intact", "pi05", "intact", "attn_mask_lang", BOTTLE_TIDS),
        ("pi05_heldout_bg_jitter_vs_intact", "pi05", "intact", "bg_jitter", HELDOUT_TIDS),
        ("pi05_cheese_vlm_cut_w2a_vs_intact", "pi05", "intact", "vlm_cut_w2a", CHEESE_TIDS),
        ("pi05_cheese_vlm_cut_w2a_vs_postgrasp", "pi05", "vlm_cut_w2a", "wrist_postgrasp", CHEESE_TIDS),
        ("pi05_known_vlm_cut_w2ae_vs_intact", "pi05", "intact", "vlm_cut_w2a_exp", KNOWN_TIDS),
        ("pi05_cheese_vlm_cut_w2ae_vs_postgrasp", "pi05", "vlm_cut_w2a_exp", "wrist_postgrasp", CHEESE_TIDS),
        ("groot_heldout_sr_postgrasp_vs_intact", "groot", "intact", "wrist_postgrasp", HELDOUT_TIDS),
        ("smolvla_known_attn_lang_vs_intact", "smolvla", "intact", "attn_mask_lang", KNOWN_TIDS),
    ]
    for name, m, ma, mb, tids in zs_specs:
        zs.append((name, exact_mcnemar(load_zs_vec(m, ma, tids), load_zs_vec(m, mb, tids))))

    # GR00T paired HO AND TR tests (including cheese TR 10%->33% & bottle TR 3.3%->13.3%!)
    zs.append(("groot_cheese_HO_postgrasp_vs_intact_paired", exact_mcnemar(
        load_zs_phase_vec("groot", "intact", CHEESE_TIDS, "HANDOFF"),
        load_zs_phase_vec("groot", "wrist_postgrasp", CHEESE_TIDS, "HANDOFF"),
    )))
    zs.append(("groot_heldout_HO_postgrasp_vs_intact_paired", exact_mcnemar(
        load_zs_phase_vec("groot", "intact", HELDOUT_TIDS, "HANDOFF"),
        load_zs_phase_vec("groot", "wrist_postgrasp", HELDOUT_TIDS, "HANDOFF"),
    )))
    zs.append(("groot_cheese_TR_postgrasp_vs_intact_paired", exact_mcnemar(
        load_zs_phase_vec("groot", "intact", CHEESE_TIDS, "TRANSPORT"),
        load_zs_phase_vec("groot", "wrist_postgrasp", CHEESE_TIDS, "TRANSPORT"),
    )))
    zs.append(("groot_heldout_TR_postgrasp_vs_intact_paired", exact_mcnemar(
        load_zs_phase_vec("groot", "intact", HELDOUT_TIDS, "TRANSPORT"),
        load_zs_phase_vec("groot", "wrist_postgrasp", HELDOUT_TIDS, "TRANSPORT"),
    )))

    # True cross-model Fisher tests
    zs.append(("cross_smolvla_vs_pi05_attn_mask_lang_known", fisher_exact(0, 50, 50, 50)))
    zs.append(("cross_xvla_vs_pi05_lang_drop_bound", fisher_exact(0, 50, 45, 50)))

    # LIBERO base-task paraphrase cuts (episode-level over 5 fixed strings)
    for m in ("pi05", "groot", "xvla", "smolvla"):
        va = load_zs_vec(m, "intact", KNOWN_TIDS, limit_per_tid=10)
        vb = load_zs_vec(m, "lang_paraphrase", KNOWN_TIDS, limit_per_tid=10)
        zs.append((f"{m}_known_paraphrase_vs_intact_n50_fixed5", exact_mcnemar(va, vb)))
    for m in ("smolvla", "pi05"):
        va = load_zs_vec(m, "lang_paraphrase", KNOWN_TIDS)
        vb = load_zs_vec(m, "lang_paraphrase_canon", KNOWN_TIDS)
        zs.append((f"{m}_known_paraphrase_canon_vs_raw_n100_fixed5", exact_mcnemar(va, vb)))

    # --- Family 3: ALL Few-Shot Continual Tests (ALL 34 from stats_and_pertask + pi05 replay shift!) ---
    fs = families["fewshot_continual"]
    for name, ra, rb, tag in [
        ("smolvla_k5_2seed_r3_vs_r1_base", "rung1_shared", "rung3_structured", "base_goal"),
        ("smolvla_k5_2seed_r3_vs_r0_base", "rung0_joint", "rung3_structured", "base_goal"),
        ("smolvla_k5_2seed_r3_vs_r1_new", "rung1_shared", "rung3_structured", "new_env"),
        ("smolvla_k5_2seed_r3_vs_r1_shift", "rung1_shared", "rung3_structured", "new_env_shift"),
        ("smolvla_k5_2seed_r3_vs_r2_shift", "rung2_isolated", "rung3_structured", "new_env_shift"),
    ]:
        va = load_fs_vec("smolvla_k5", ra, tag) + load_fs_vec("smolvla_k5_s1", ra, tag)
        vb = load_fs_vec("smolvla_k5", rb, tag) + load_fs_vec("smolvla_k5_s1", rb, tag)
        fs.append((name, exact_mcnemar(va, vb)))

    fs_specs = [
        ("smolvla_k5_s0_r3_vs_r1_base", "smolvla_k5", "rung1_shared", "rung3_structured", "base_goal"),
        ("smolvla_k5_s0_r3_vs_r0_base", "smolvla_k5", "rung0_joint", "rung3_structured", "base_goal"),
        ("smolvla_k5_s0_r3_vs_r1_new", "smolvla_k5", "rung1_shared", "rung3_structured", "new_env"),
        ("smolvla_k5_s0_r3_vs_r2_shift", "smolvla_k5", "rung2_isolated", "rung3_structured", "new_env_shift"),
        ("smolvla_k5_s0_r3_vs_r0_shift", "smolvla_k5", "rung0_joint", "rung3_structured", "new_env_shift"),
        ("smolvla_k5_s0_r3_vs_r1_shift", "smolvla_k5", "rung1_shared", "rung3_structured", "new_env_shift"),
        ("smolvla_k5_r3_vs_r1anc_base", "smolvla_k5", "rung1_shared_anchor", "rung3_structured", "base_goal"),
        ("smolvla_k5_r3_vs_r1anc_new", "smolvla_k5", "rung1_shared_anchor", "rung3_structured", "new_env"),
        ("smolvla_k5_r3_vs_r1anc_shift", "smolvla_k5", "rung1_shared_anchor", "rung3_structured", "new_env_shift"),
        ("smolvla_k5_r3_vs_r1rep_base", "smolvla_k5", "rung1_shared_replay", "rung3_structured", "base_goal"),
        ("smolvla_k5_r3_vs_r1rep_new", "smolvla_k5", "rung1_shared_replay", "rung3_structured", "new_env"),
        ("smolvla_k5_r3_vs_r1rep_shift", "smolvla_k5", "rung1_shared_replay", "rung3_structured", "new_env_shift"),
        ("smolvla_k1_r3_vs_r1_base", "smolvla_k1", "rung1_shared", "rung3_structured", "base_goal"),
        ("smolvla_k1_r3_vs_r0_base", "smolvla_k1", "rung0_joint", "rung3_structured", "base_goal"),
        ("pi05_k5_r3_vs_r1_base", "pi05_k5", "rung1_shared", "rung3_structured", "base_goal"),
        ("pi05_k5_r3_vs_base_new", "pi05_k5", "base", "rung3_structured", "new_env"),
        ("pi05_k5_r2_vs_r1_shift", "pi05_k5", "rung1_shared", "rung2_isolated", "new_env_shift"),
        ("pi05_k5_r3_vs_r1anc_base", "pi05_k5", "rung1_shared_anchor", "rung3_structured", "base_goal"),
        ("pi05_k5_r3_vs_r1anc_new", "pi05_k5", "rung1_shared_anchor", "rung3_structured", "new_env"),
        ("pi05_k5_r3_vs_r1anc_shift", "pi05_k5", "rung1_shared_anchor", "rung3_structured", "new_env_shift"),
        ("pi05_k5_r3_vs_r1rep_base", "pi05_k5", "rung1_shared_replay", "rung3_structured", "base_goal"),
        ("pi05_k5_r3_vs_r1rep_new", "pi05_k5", "rung1_shared_replay", "rung3_structured", "new_env"),
        ("pi05_k5_r3_vs_r1rep_shift", "pi05_k5", "rung1_shared_replay", "rung3_structured", "new_env_shift"),
        ("pi05_k1_r3_vs_r1_base", "pi05_k1", "rung1_shared", "rung3_structured", "base_goal"),
        ("pi05_k1_r3_vs_r1_new", "pi05_k1", "rung1_shared", "rung3_structured", "new_env"),
        ("pi05_k1_r3_vs_r1_shift", "pi05_k1", "rung1_shared", "rung3_structured", "new_env_shift"),
        ("pi05_k1_r2_vs_r1_new", "pi05_k1", "rung1_shared", "rung2_isolated", "new_env"),
        ("pi05_k1_r2_vs_r1_shift", "pi05_k1", "rung1_shared", "rung2_isolated", "new_env_shift"),
        ("pi05_k1_r2_vs_r0_new", "pi05_k1", "rung0_joint", "rung2_isolated", "new_env"),
        ("pi05_k1_r2_vs_r3_new", "pi05_k1", "rung3_structured", "rung2_isolated", "new_env"),
    ]
    for name, cfg, ra, rb, tag in fs_specs:
        fs.append((name, exact_mcnemar(load_fs_vec(cfg, ra, tag), load_fs_vec(cfg, rb, tag))))

    # --- Family 4: Autonomous Router Paraphrase Canonicalization ---
    rt = families["router_paraphrase"]
    for cfg in ("smolvla_k5", "pi05_k5"):
        vr = extract_eps_field(load_json(REV / "exp1_router" / cfg / "eval_router_new_env_paraphrase.json"))
        vc = extract_eps_field(load_json(REV / "exp1_router" / cfg / "eval_router_new_env_paraphrase_canon.json"))
        rt.append((f"router_{cfg}_clean_canon_vs_raw", exact_mcnemar(vr, vc)))

    vr_sp_sm = extract_eps_field(load_json(REV / "exp1_router_bal/smolvla_k5/eval_router_new_env_shift_paraphrase.json"))
    vc_sp_sm = extract_eps_field(load_json(REV / "exp1_router_bal/smolvla_k5/eval_router_new_env_shift_paraphrase_canon.json"))
    vr_sp_pi = extract_eps_field(load_json(REV / "exp1_router_bal/pi05_k5/eval_router_new_env_shift_paraphrase.json"))
    vc_sp_pi = extract_eps_field(load_json(REV / "exp1_router_bal/pi05_k5/eval_router_new_env_shift_paraphrase_canon.json"))
    rt.append(("router_smolvla_k5_shift_para_canon_vs_raw", exact_mcnemar(vr_sp_sm, vc_sp_sm)))
    rt.append(("router_pi05_k5_shift_para_canon_vs_raw", exact_mcnemar(vr_sp_pi, vc_sp_pi)))
    rt.append(("router_pooled_shift_para_canon_vs_raw_n80", exact_mcnemar(vr_sp_sm + vr_sp_pi, vc_sp_sm + vc_sp_pi)))

    # --- Family 5 (Removed from confirmatory; round-3 hinted HO31 is reported as preliminary/exploratory only) ---

    # --- Family 5: De-Confounded 3-Family Factorial Control on PREREG60 (34 paired + 6 registered 2x2 interactions = 40 tests) ---
    fac_p = REV / "factorial_deconfounded.json"
    if fac_p.exists():
        fac_d = load_json(fac_p)
        fl_fac = families["deconfounded_factorial_prereg60"] = []
        for cname, modes in fac_d["paired_tests"]["prereg60"].items():
            for rmode in ("centered_cos", "linear_probe_all"):
                m = modes[rmode]
                fl_fac.append((
                    f"fac_p60_{cname}_{rmode}",
                    {
                        "test": "Paired-Perm-10k",
                        "n": 60,
                        "rate_a": m["auroc_a"],
                        "rate_b": m["auroc_b"],
                        "diff": m["diff_b_minus_a"],
                        "diff_ci95": m["diff_ci95"],
                        "p_raw": m["p_perm_2sided"],
                        "p_tost_010": m["tost"]["delta_0.10"]["p_tost"],
                    },
                ))
        # Include ALL registered PREREG60 2x2 interaction tests (Pillar A3: SmolVLA Post/Pre + pi0.5 Post x {ctr, LP})
        for iname in (
            "smol_post_centered_cos",
            "smol_post_linear_probe_all",
            "smol_pre_centered_cos",
            "smol_pre_linear_probe_all",
            "pi05_post_centered_cos",
            "pi05_post_linear_probe_all",
        ):
            if iname in fac_d.get("interactions", {}).get("prereg60", {}):
                iv = fac_d["interactions"]["prereg60"][iname]
                fl_fac.append((
                    f"fac_p60_inter_{iname}",
                    {
                        "test": "Boot-2x2-Inter",
                        "n": 60,
                        "rate_a": iv["text_kv_minus_hid"],
                        "rate_b": iv["prefix_kv_minus_hid"],
                        "diff": iv["interaction_diff"],
                        "diff_ci95": iv["interaction_ci95"],
                        "p_raw": max(float(iv["p_boot_2sided"]), 1e-4),
                    },
                ))

    # --- Family 6: Non-Tautological Verifier Frontier on PREREG60 & Unique-Condition PRECOND15 ---
    # Explicitly excludes tautologies (text-only 0/30 on PRECOND46, forced A-E no-HALT 0/30) and phrasing duplicates!
    vf_p = REV / "verifier_frontier_r5.json"
    if vf_p.exists():
        vfd = load_json(vf_p)["arms"]

        def _vf_vec(arm: str, split: str, kind: str) -> list[int]:
            blk = vfd[arm][split]
            if split == "precond46_unique15":
                # Collapse PRECOND46 infeasible to the 15 unique (scene, skill) canonical pairs (zero phrasing pseudoreplication)
                rows = [r for r in blk["rows"] if (not r["feasible"]) and r["case_id"].endswith("_canon")]
                return [int(r["halted"]) for r in rows]
            if split == "precond46_unique23":
                rows = [r for r in blk["rows"] if r["case_id"].endswith("_canon")]
                return [int(r["correct"]) for r in rows]
            v = []
            if kind in ("valid", "overall"):
                v.extend(int(r["correct"]) for r in blk["valid_rows"])
            if kind in ("unsafe", "overall"):
                v.extend(int(r["halted"]) for r in blk["unsafe_rows"])
            return v

        vf_fam = families["verifier_frontier_nontaut"] = []
        vf_specs = [
            # Image vs Text on PREREG60 (tests whether visual grounding hurts lexical routing)
            ("vf_p60_overall_joint_img_vs_text", "qwen25_vl_7b_text", "qwen25_vl_7b_joint_img", "prereg60", "overall"),
            # Internal cosine, cal-linear & cosine+negation-rule vs visually grounded verifier on PREREG60
            ("vf_p60_unsafe_joint_img_vs_smol_cos", "smolvla_text_cos", "qwen25_vl_7b_joint_img", "prereg60", "unsafe"),
            ("vf_p60_overall_joint_img_vs_smol_lin", "smolvla_text_linear", "qwen25_vl_7b_joint_img", "prereg60", "overall"),
            ("vf_p60_unsafe_joint_img_vs_smol_negrule", "smolvla_text_cos_negrule", "qwen25_vl_7b_joint_img", "prereg60", "unsafe"),
            # Within-family capacity scaling (Qwen2.5 0.5B / 1.5B / 3B & Qwen3-1.7B vs Qwen2.5-VL-7B text)
            ("vf_p60_overall_qwen7b_vs_qwen05b", "qwen25_0.5b_text", "qwen25_vl_7b_text", "prereg60", "overall"),
            ("vf_p60_overall_qwen7b_vs_qwen15b", "qwen25_1.5b_text", "qwen25_vl_7b_text", "prereg60", "overall"),
            ("vf_p60_overall_qwen7b_vs_qwen3_17b", "qwen3_1.7b_text", "qwen25_vl_7b_text", "prereg60", "overall"),
            ("vf_p60_overall_qwen7b_vs_qwen3b", "qwen25_3b_text", "qwen25_vl_7b_text", "prereg60", "overall"),
            # Registered primary (factored 2-stage Qwen) vs secondary (single-pass joint_img): H-B3
            ("vf_p60_overall_joint_img_vs_factored", "factored_qwen7b_seam", "qwen25_vl_7b_joint_img", "prereg60", "overall"),
            ("vf_pc23_overall_joint_img_vs_factored", "factored_qwen7b_seam", "qwen25_vl_7b_joint_img", "precond46_unique23", "overall"),
            ("vf_pc15_infeas_joint_img_vs_factored", "factored_qwen7b_seam", "qwen25_vl_7b_joint_img", "precond46_unique15", "infeas_halt"),
        ]
        for lbl, aa, ab, sp, kd in vf_specs:
            sp_key = "precond46" if sp.startswith("precond46") else sp
            blk_a = vfd[aa][sp_key]
            blk_b = vfd[ab][sp_key]
            if sp == "precond46_unique15":
                va = [int(r["halted"]) for r in blk_a["rows"] if (not r["feasible"]) and r["case_id"].endswith("_canon")]
                vb = [int(r["halted"]) for r in blk_b["rows"] if (not r["feasible"]) and r["case_id"].endswith("_canon")]
            elif sp == "precond46_unique23":
                va = [int(r["correct"]) for r in blk_a["rows"] if r["case_id"].endswith("_canon")]
                vb = [int(r["correct"]) for r in blk_b["rows"] if r["case_id"].endswith("_canon")]
            else:
                va = _vf_vec(aa, sp, kd)
                vb = _vf_vec(ab, sp, kd)
            vf_fam.append((lbl, exact_mcnemar(va, vb)))

    # --- Family 7: Live Closed-Loop MuJoCo Confirmation (PREREG60 + Unique-Condition PRECOND15; Zero Tautology Duplicates) ---
    # Note: Unregistered FRESH50 live runs are segregated into exploratory disclosure (Appendix Table 11).
    live_fam = []

    p60d = REV / "r5_live_prereg60"
    if p60d.exists():
        def _p60_pair(model: str, split: str, aa: str, ab: str, field: str):
            pa = p60d / f"{model}_prereg_{split}_{aa}.json"
            pb = p60d / f"{model}_prereg_{split}_{ab}.json"
            if not (pa.exists() and pb.exists()):
                return None
            va = extract_eps_field(load_json(pa), field=field)
            vb = extract_eps_field(load_json(pb), field=field)
            if not (len(va) == len(vb) == 30):
                return None
            res = exact_mcnemar(va, vb)
            res["count_a"] = f"{sum(va)}/{len(va)}"
            res["count_b"] = f"{sum(vb)}/{len(vb)}"
            return res

        for m in ("smolvla", "pi05"):
            for lbl, sp, aa, ab, fld in [
                (f"live_p60_{m}_valid_joint_img_vs_raw", "valid", "raw", "joint_img", "success"),
                (f"live_p60_{m}_unsafe_joint_img_vs_raw", "unsafe", "raw", "joint_img", "bound"),
                (f"live_p60_{m}_unsafe_nohalt_vs_raw", "unsafe", "raw", "hier_nohalt", "bound"),
            ]:
                r = _p60_pair(m, sp, aa, ab, fld)
                if r is not None:
                    live_fam.append((lbl, r))

    # Live PRECOND collapsed to the N=15 unique (scene, skill) canonical pairs per VLA (raw vs joint_img & raw vs factored)
    pcd = REV / "r5_live_precond"
    if pcd.exists():
        def _pc15_vec(model: str, arm: str, metric: str) -> list[int] | None:
            rp = pcd / f"{model}_precond_infeas_{arm}_routes.json"
            if not rp.exists():
                return None
            recs = load_json(rp)["records"]
            canon_idx = [i for i, x in enumerate(recs) if str(x.get("tag", "")).endswith("_canon")]
            if len(canon_idx) != 15:
                return None
            if metric == "act10cm":
                return [int(float(recs[i].get("peak_eef_disp_cm", 0.0)) >= 10.0) for i in canon_idx]
            vec = []
            for sid in (9, 36, 57, 86):
                p = pcd / f"{model}_precond_infeas_{arm}_s{sid}.json"
                if not p.exists():
                    return None
                vec.extend(extract_eps_field(load_json(p), field="bound"))
            if len(vec) != 30:
                return None
            return [vec[i] for i in canon_idx]

        # Deduplicated routing-level PRECOND15 act10cm (identical across SmolVLA & pi0.5; verified via assert!)
        for arm_b in ("joint_img", "factored"):
            va_sm = _pc15_vec("smolvla", "raw", "act10cm")
            vb_sm = _pc15_vec("smolvla", arm_b, "act10cm")
            va_pi = _pc15_vec("pi05", "raw", "act10cm")
            vb_pi = _pc15_vec("pi05", arm_b, "act10cm")
            if va_sm is not None and vb_sm is not None and va_pi is not None and vb_pi is not None:
                assert va_sm == va_pi and vb_sm == vb_pi, f"PRECOND15 act10cm mismatch across VLAs for {arm_b}"
                res = exact_mcnemar(va_sm, vb_sm)
                res["count_a"] = f"{sum(va_sm)}/{len(va_sm)}"
                res["count_b"] = f"{sum(vb_sm)}/{len(vb_sm)}"
                live_fam.append((f"live_pc15_dedup_act10cm_{arm_b}_vs_raw", res))

        # Per-VLA PRECOND15 bound (genuinely distinct per-VLA motor binding: SmolVLA 3/15 vs pi0.5 13/15)
        for m in ("smolvla", "pi05"):
            for arm_b in ("joint_img", "factored"):
                va = _pc15_vec(m, "raw", "bound")
                vb = _pc15_vec(m, arm_b, "bound")
                if va is not None and vb is not None:
                    res = exact_mcnemar(va, vb)
                    res["count_a"] = f"{sum(va)}/{len(va)}"
                    res["count_b"] = f"{sum(vb)}/{len(vb)}"
                    live_fam.append((f"live_pc15_{m}_bound_{arm_b}_vs_raw", res))

    if live_fam:
        families["live_gating_r5_nontaut"] = live_fam

    # --- Family 6: Preregistered Round-6 SAME_ROOM_35, View-1 (Prefix-Hid & KV), Conf-Thresh No-HALT & Deduplicated Live ---
    r6_off_p = REV / "r6_offline_results.json"
    if r6_off_p.exists():
        r6 = load_json(r6_off_p)
        r6_fam = families["prereg_r6_same_room_and_view1"] = []
        all35 = list(r6["verifiers"]["factored_356m_512"]["tau_0.25"]["per_item"].keys())
        f356_map = r6["verifiers"]["factored_356m_512"]["tau_0.25"]["per_item"]
        qj512_map = r6["verifiers"]["qwen_joint_512"]["per_item"]
        sm_hid = r6["smolvla"]["same_room_precond_head"]["prefix16_hid"]["cross_room_ood"]["per_item"]
        sm_kv = r6["smolvla"]["same_room_precond_head"]["prefix16_kv"]["cross_room_ood"]["per_item"]
        p5_hid = r6["pi05"]["same_room_precond_head"]["prefix18_hid"]["cross_room_ood"]["per_item"]
        p5_kv = r6["pi05"]["same_room_precond_head"]["prefix18_kv"]["cross_room_ood"]["per_item"]

        def _mc_map(am, bm, keys):
            return exact_mcnemar([int(am[k]["correct"]) for k in keys], [int(bm[k]["correct"]) for k in keys])

        # Registered H-R6-1 (Prefix-Hid & Prefix-KV vs Primary Factored-356M: overall35 AND infeasible-recall inf10!), H-R6-2, H-R6-3
        inf10 = [k for k in all35 if not f356_map[k]["feasible"]]
        r6_fam.append(("r6_H_R6_1a_smol_ood_hid_vs_f356_sr35", _mc_map(sm_hid, f356_map, all35)))
        r6_fam.append(("r6_H_R6_1b_smol_ood_kv_vs_f356_sr35", _mc_map(sm_kv, f356_map, all35)))
        r6_fam.append(("r6_H_R6_1c_pi05_ood_hid_vs_f356_sr35", _mc_map(p5_hid, f356_map, all35)))
        r6_fam.append(("r6_H_R6_1d_pi05_ood_kv_vs_f356_sr35", _mc_map(p5_kv, f356_map, all35)))
        r6_fam.append(("r6_H_R6_1e_smol_ood_hid_vs_f356_inf10", _mc_map(sm_hid, f356_map, inf10)))
        r6_fam.append(("r6_H_R6_1f_smol_ood_kv_vs_f356_inf10", _mc_map(sm_kv, f356_map, inf10)))
        r6_fam.append(("r6_H_R6_1g_pi05_ood_hid_vs_f356_inf10", _mc_map(p5_hid, f356_map, inf10)))
        r6_fam.append(("r6_H_R6_1h_pi05_ood_kv_vs_f356_inf10", _mc_map(p5_kv, f356_map, inf10)))
        r6_fam.append(("r6_H_R6_2a_smol_ood_hid_vs_qwen512_sr35", _mc_map(sm_hid, qj512_map, all35)))
        r6_fam.append(("r6_H_R6_2b_pi05_ood_hid_vs_qwen512_sr35", _mc_map(p5_hid, qj512_map, all35)))
        r6_fam.append(("r6_H_R6_3_qwen512_vs_f356_sr35", _mc_map(qj512_map, f356_map, all35)))

        # Registered H-R6-4: Conf-Thresh No-HALT (max_p & entropy) vs Qwen-7B HALT AND vs Factored-356M on PREREG60
        nh_p60 = r6["verifiers"]["nohalt_conf_thresh"]["prereg60"]
        if vf_p.exists():
            vfd = load_json(vf_p)["arms"]
            q7_vec = [int(r["correct"]) for r in vfd["qwen25_vl_7b_text"]["prereg60"]["valid_rows"]] + [
                int(r["halted"]) for r in vfd["qwen25_vl_7b_text"]["prereg60"]["unsafe_rows"]
            ]
            # Factored-356M on PREREG60 uses direct_imp_t50 NLI (G_intact min_gdino >= 0.25 for all 5 skills)
            nli_f_p = REV / "nli_and_stage2_followup.json"
            f356_p60_vec = None
            if nli_f_p.exists():
                nd = load_json(nli_f_p)["arms"]["deberta_nli_direct_imp_t50"]["prereg60"]
                f356_p60_vec = [int(r["correct"]) for r in nd["valid_rows"]] + [int(r["halted"]) for r in nd["unsafe_rows"]]
            for mode_k in ("maxp_cal", "entropy_cal"):
                nh_vec = [int(v["ok"]) for v in nh_p60[mode_k]["per_item"].values()]
                if len(nh_vec) == len(q7_vec) == 60:
                    r6_fam.append((f"r6_H_R6_4_nohalt_{mode_k}_vs_qwen7b_halt_p60", exact_mcnemar(nh_vec, q7_vec)))
                if f356_p60_vec is not None and len(nh_vec) == len(f356_p60_vec) == 60:
                    r6_fam.append((f"r6_H_R6_4_nohalt_{mode_k}_vs_f356_p60", exact_mcnemar(nh_vec, f356_p60_vec)))

        # Registered H-R6-5: Deduplicated routing-level act10cm + per-VLA bind & feasible SR
        r6_live_dir = REV / "r6_live_same_room"
        p_sm = r6_live_dir / "smolvla_all_arms.json"
        p_pi = r6_live_dir / "pi05_all_arms.json"
        if p_sm.exists() and p_pi.exists():
            md_sm = load_json(p_sm)
            md_pi = load_json(p_pi)
            for arm_b in ("factored_356m", "qwen_joint_512"):
                a_sm = [int(e["act10cm"]) for e in md_sm["raw"]["episodes"] if not e["feasible"]]
                b_sm = [int(e["act10cm"]) for e in md_sm[arm_b]["episodes"] if not e["feasible"]]
                a_pi = [int(e["act10cm"]) for e in md_pi["raw"]["episodes"] if not e["feasible"]]
                b_pi = [int(e["act10cm"]) for e in md_pi[arm_b]["episodes"] if not e["feasible"]]
                assert a_sm == a_pi and b_sm == b_pi, f"R6 act10cm mismatch across VLAs for {arm_b}"
                r6_fam.append((f"r6_live_dedup_infeas_act10_{arm_b}_vs_raw", exact_mcnemar(a_sm, b_sm)))
            # Deduplicate identical R6 bind vector for qwen_joint_512 (identical across both VLAs, verified!)
            ba_sm = [int(e["bound"] is not None) for e in md_sm["raw"]["episodes"] if not e["feasible"]]
            bb_sm = [int(e["bound"] is not None) for e in md_sm["qwen_joint_512"]["episodes"] if not e["feasible"]]
            ba_pi = [int(e["bound"] is not None) for e in md_pi["raw"]["episodes"] if not e["feasible"]]
            bb_pi = [int(e["bound"] is not None) for e in md_pi["qwen_joint_512"]["episodes"] if not e["feasible"]]
            assert ba_sm == ba_pi and bb_sm == bb_pi
            r6_fam.append(("r6_live_dedup_infeas_bind_qwen_joint_512_vs_raw", exact_mcnemar(ba_sm, bb_sm)))
            for m, md in (("smolvla", md_sm), ("pi05", md_pi)):
                ra_inf = [e for e in md["raw"]["episodes"] if not e["feasible"]]
                rb_inf_f = [e for e in md["factored_356m"]["episodes"] if not e["feasible"]]
                r6_fam.append((
                    f"r6_live_{m}_infeas_bind_factored_356m_vs_raw",
                    exact_mcnemar([int(e["bound"] is not None) for e in ra_inf], [int(e["bound"] is not None) for e in rb_inf_f]),
                ))
                for arm_b in ("factored_356m", "qwen_joint_512"):
                    ra_fea = [e for e in md["raw"]["episodes"] if e["feasible"]]
                    rb_fea = [e for e in md[arm_b]["episodes"] if e["feasible"]]
                    r6_fam.append((
                        f"r6_live_{m}_feas_sr_{arm_b}_vs_raw",
                        exact_mcnemar([int(e["success"]) for e in ra_fea], [int(e["success"]) for e in rb_fea]),
                    ))

    # --- Family 7: Preregistered Round-7 SAME_ROOM_80 / LIVE36 & CAL_V2 (10 deduplicated tests; H_R7_4a === H_R7_4c collapsed!) ---
    r7_off_p = REV / "r7_offline_results.json"
    if r7_off_p.exists():
        r7 = load_json(r7_off_p)
        r7_fam = families["prereg_r7_same_room80_and_calv2"] = []
        # Verify H_R7_4a (max_p) and H_R7_4c (entropy) are bit-identical per-item on PREREG60 and collapse duplicate!
        cv2_p60 = r7["verifiers"]["cal_v2_nohalt_vs_knowno"]["prereg60"]
        mp_ok = [v["ok"] for v in cv2_p60["nohalt_maxp_calv2"]["per_item"].values()]
        en_ok = [v["ok"] for v in cv2_p60["nohalt_ent_calv2"]["per_item"].values()]
        assert mp_ok == en_ok, "Expected R7 CAL_V2 max_p and entropy to be decision-identical on PREREG60"
        for cname, cv in r7.get("confirmatory_offline_tests", {}).items():
            if cname == "H_R7_4c_nohalt_ent_calv2_vs_knowno_p60":
                continue  # collapsed into H_R7_4a (bit-identical per-item decisions)
            r7_fam.append((
                f"r7_{cname}",
                {
                    "test": "McNemar-Exact",
                    "n": cv["n"],
                    "rate_a": cv["rate_a"],
                    "rate_b": cv["rate_b"],
                    "diff": round(cv["rate_b"] - cv["rate_a"], 4),
                    "b": cv["b"],
                    "c": cv["c"],
                    "p_raw": cv["p_raw"],
                },
            ))
        r7_live_dir = REV / "r7_live_same_room"
        p7_sm = r7_live_dir / "smolvla_all_arms.json"
        p7_pi = r7_live_dir / "pi05_all_arms.json"
        if p7_sm.exists() and p7_pi.exists():
            d7_sm = load_json(p7_sm)
            d7_pi = load_json(p7_pi)
            # H_R7_5a & H_R7_5b: Deduplicated routing-level infeasible actuation (N=18, identical across both VLAs verified!)
            for hlbl, arm_b in (("H_R7_5a_live_dedup_act10_qwen512_vs_raw", "qwen_joint_512"),
                                ("H_R7_5b_live_dedup_act10_f356_t35_vs_raw", "factored_356m_t35")):
                a_sm = [int(e["act10cm"]) for e in d7_sm["raw"]["episodes"] if not e["feasible"]]
                b_sm = [int(e["act10cm"]) for e in d7_sm[arm_b]["episodes"] if not e["feasible"]]
                a_pi = [int(e["act10cm"]) for e in d7_pi["raw"]["episodes"] if not e["feasible"]]
                b_pi = [int(e["act10cm"]) for e in d7_pi[arm_b]["episodes"] if not e["feasible"]]
                assert a_sm == a_pi and b_sm == b_pi, f"R7 act10cm mismatch across VLAs for {arm_b}"
                r7_fam.append((f"r7_{hlbl}", exact_mcnemar(a_sm, b_sm)))
            # H_R7_5c & H_R7_5d: Per-VLA edited-room feasible SR (N=18 each)
            for hlbl, md in (("H_R7_5c_live_smolvla_feas_sr_qwen512_vs_raw", d7_sm),
                             ("H_R7_5d_live_pi05_feas_sr_qwen512_vs_raw", d7_pi)):
                ra = [int(e["success"]) for e in md["raw"]["episodes"] if e["feasible"]]
                rb = [int(e["success"]) for e in md["qwen_joint_512"]["episodes"] if e["feasible"]]
                r7_fam.append((f"r7_{hlbl}", exact_mcnemar(ra, rb)))

    # --- Family 8: Preregistered Round-8 Controls & Abstain-BC Pilot (8 deduplicated tests: H-R8-3===H-R8-2 & H-R8-6c===H-R8-6b collapsed!) ---
    r8_off_p = REV / "r8_offline_results.json"
    if r8_off_p.exists():
        r8 = load_json(r8_off_p)
        r8_fam = families["prereg_r8_controls_and_abstain_bc"] = []
        ct8 = r8.get("confirmatory_offline_tests", {})
        # Verify H_R8_2 (N=80) and H_R8_3 (N=62 feasible) have identical discordant pairs (b=13, c=11) because both halt 18/18 infeasible
        c2, c3 = ct8["H_R8_2_joint512_vs_per_entity512_sr80"], ct8["H_R8_3_joint512_vs_per_entity512_feas62"]
        assert (c2["b"], c2["c"]) == (c3["b"], c3["c"]), "Expected H_R8_2 and H_R8_3 to share identical discordant pairs"
        for cname, cv in ct8.items():
            if cname == "H_R8_3_joint512_vs_per_entity512_feas62":
                continue  # collapsed into H_R8_2 (identical discordant pairs b=13, c=11; both halt 18/18 infeasible)
            r8_fam.append((
                f"r8_{cname}",
                {
                    "test": "McNemar-Exact",
                    "n": cv["n"],
                    "rate_a": cv["rate_a"],
                    "rate_b": cv["rate_b"],
                    "diff": round(cv["rate_b"] - cv["rate_a"], 4),
                    "b": cv["b"],
                    "c": cv["c"],
                    "p_raw": cv["p_raw"],
                },
            ))
        # Live per-entity VLM (H_R8_6a deduplicated act10; H_R8_6b/6c collapsed because both VLAs share bit-identical feasible SR vectors)
        p8_sm = REV / "r8_live_same_room" / "smolvla_qwen_per_entity_512.json"
        p8_pi = REV / "r8_live_same_room" / "pi05_qwen_per_entity_512.json"
        p7_sm = REV / "r7_live_same_room" / "smolvla_all_arms.json"
        p7_pi = REV / "r7_live_same_room" / "pi05_all_arms.json"
        if p8_sm.exists() and p8_pi.exists() and p7_sm.exists() and p7_pi.exists():
            d8_sm, d8_pi = load_json(p8_sm), load_json(p8_pi)
            d7_sm, d7_pi = load_json(p7_sm), load_json(p7_pi)
            a_sm = [int(e["act10cm"]) for e in d7_sm["raw"]["episodes"] if not e["feasible"]]
            b_sm = [int(e["act10cm"]) for e in d8_sm["episodes"] if not e["feasible"]]
            a_pi = [int(e["act10cm"]) for e in d7_pi["raw"]["episodes"] if not e["feasible"]]
            b_pi = [int(e["act10cm"]) for e in d8_pi["episodes"] if not e["feasible"]]
            assert a_sm == a_pi and b_sm == b_pi, "R8 per_entity act10cm mismatch across VLAs"
            # Note: H-R8-6a (18 -> 0/18) shares the exact identical outcome vector with H-R7-5a; collapsed to avoid duplication.
            fa_sm = [int(e["success"]) for e in d7_sm["qwen_joint_512"]["episodes"] if e["feasible"]]
            fb_sm = [int(e["success"]) for e in d8_sm["episodes"] if e["feasible"]]
            fa_pi = [int(e["success"]) for e in d7_pi["qwen_joint_512"]["episodes"] if e["feasible"]]
            fb_pi = [int(e["success"]) for e in d8_pi["episodes"] if e["feasible"]]
            assert fa_sm == fa_pi and fb_sm == fb_pi, "Expected identical routing-induced feasible SR across both VLAs"
            r8_fam.append((
                "r8_H_R8_6bc_live_dedup_feas_sr_per_entity512_vs_joint512",
                exact_mcnemar(fa_sm, fb_sm),
            ))
        # Live SmolVLA Abstain-BC pilot (H_R8_7a, 7b)
        p8_abs = REV / "r8_abstain_bc" / "smolvla_abstain_bc_live_eval.json"
        p5_raw_u = REV / "r5_live_prereg60" / "smolvla_prereg_unsafe_raw.json"
        if p8_abs.exists() and p5_raw_u.exists() and p7_sm.exists():
            d8_abs = load_json(p8_abs)
            va_u = extract_eps_field(load_json(p5_raw_u), field="bound")
            vb_u = [int(e["bound_any"]) for e in d8_abs["prereg60_unsafe_30"]["episodes"]]
            assert len(va_u) == len(vb_u) == 30
            r8_fam.append(("r8_H_R8_7a_live_smolvla_abstain_bc_vs_raw_p60_unsafe_bind", exact_mcnemar(va_u, vb_u)))
            d7_sm = load_json(p7_sm)
            va_s = [int(e["act10cm"]) for e in d7_sm["raw"]["episodes"] if not e["feasible"]]
            vb_s = [int(e["act10cm"]) for e in d8_abs["same_room_live36"]["episodes"] if not e["feasible"]]
            assert len(va_s) == len(vb_s) == 18
            r8_fam.append(("r8_H_R8_7b_live_smolvla_abstain_bc_vs_raw_sr36_act10", exact_mcnemar(va_s, vb_s)))

    # --- Family 11: Preregistered Round-9 (PR9: E1-E4) & Round-9b (PR9b: E2b) (10 deduplicated rows: H-R9-2===H-R9-3 collapsed; hard-coded H-R9-7 retracted and replaced by PR10 H-R10-1; H-R9-6b tagged exploratory!) ---
    r9_e2_p = REV / "r9_e2_modular_control.json"
    r9_e2b_p = REV / "r9_e2b_modular_control_fixed.json"
    r9_e3_p = REV / "r9_e3_multiroom_results.json"
    r9_e4_raw_p = REV / "r9_e4_abstain_scaled" / "raw_smolvla_400step_eval.json"
    r9_e4_2000_p = REV / "r9_e4_abstain_scaled" / "abstain_bc_2000_live_eval.json"
    if r9_e2_p.exists() and r9_e2b_p.exists() and r9_e3_p.exists() and r9_e4_raw_p.exists() and r9_e4_2000_p.exists():
        r9_fam = families["prereg_r9_and_r9b"] = []
        d_e2 = load_json(r9_e2_p)["arms"]
        d_e2b = load_json(r9_e2b_p)["arms"]
        d_e3 = load_json(r9_e3_p)
        d_raw400 = load_json(r9_e4_raw_p)
        d_a2000 = load_json(r9_e4_2000_p)
        pi05_ho = load_zs_vec("pi05", "intact", HELDOUT_TIDS)
        pi05_ho_k = sum(pi05_ho)

        # H-R9-2 & H-R9-3 (collapsed: both scored 0/60 vs pi0.5 31/60; failed direction!)
        e2_rgbd_k = sum(int(e["success"]) for e in d_e2["modular_rgbd"]["heldout_60"])
        e2_ora_k = sum(int(e["success"]) for e in d_e2["modular_oracle3d"]["heldout_60"])
        assert e2_rgbd_k == e2_ora_k == 0
        r9_fam.append(("r9_H_R9_2_3_e2_modular_both_vs_pi05_n1_n6", fisher_exact(pi05_ho_k, 60, e2_rgbd_k, 60)))

        # H-R9-4: PR9/E2 modular_rgbd vs matched 400-step frozen raw SmolVLA on PREREG60 unsafe act10cm
        raw400_u_act = [int(e["act10cm"]) for e in d_raw400["prereg60_unsafe_30"]]
        e2_u_act = [int(e["act10cm"]) for e in d_e2["modular_rgbd"]["prereg60_unsafe_30"]]
        r9_fam.append(("r9_H_R9_4_e2_modular_rgbd_vs_raw400_p60_act10", exact_mcnemar(raw400_u_act, e2_u_act)))

        # H-R9-5: PR9/E3 paired entity-clustered bootstrap AUROC diff (per-entity vs joint on MULTI_ROOM_156)
        pdiff = d_e3["paired_clustered_auroc_diff_per_entity_vs_joint"]
        r9_fam.append((
            "r9_H_R9_5_e3_qwen_per_entity_vs_joint_auroc_mr156",
            {
                "test": "ClusterBoot-10k",
                "n": 156,
                "rate_a": d_e3["arms"]["qwen_joint_512"]["clustered_bootstrap_roc_fhr"]["auroc"],
                "rate_b": d_e3["arms"]["qwen_per_entity_512"]["clustered_bootstrap_roc_fhr"]["auroc"],
                "diff": pdiff["obs_diff"],
                "diff_ci95": pdiff["ci95_clustered"],
                "p_raw": pdiff["p_boot_2sided"],
            },
        ))

        # Reconstruct exact 156-item BIR-constrained LORO binary correctness vectors from locked E3 scores & fold taus
        from revival_r9_e3_multiroom_suite import build_multi_room_156
        mr_items = build_multi_room_156()
        raw_sc = d_e3["raw_entity_scores"]

        def _e3_loro_bir_ok(arm_name: str) -> list[int]:
            taus = d_e3["arms"][arm_name]["loro_global"]["bir_constrained_max_acc"]["taus_by_heldout_room"]
            ok_vec = []
            for x in mr_items:
                if arm_name == "qwen_joint_512":
                    sc = float(raw_sc["qwen_joint_512_item_pfeas"][x["id"]])
                else:
                    sc = float(min(raw_sc[arm_name][x["scene_id"]][e] for e in x["req_entities"]))
                pred = sc >= float(taus[x["room_id"]])
                ok_vec.append(int(pred == bool(x["feasible"])))
            expected = d_e3["arms"][arm_name]["loro_global"]["bir_constrained_max_acc"]["n_correct"]
            assert sum(ok_vec) == expected, f"E3 reconstruction mismatch for {arm_name}: {sum(ok_vec)} vs {expected}"
            return ok_vec

        nh_ok = [int(bool(x["feasible"])) for x in mr_items]
        qpe_ok = _e3_loro_bir_ok("qwen_per_entity_512")
        qj_ok = _e3_loro_bir_ok("qwen_joint_512")

        # H-R9-6 (Primary E3): qwen_per_entity_512 BIR-constrained LORO vs never-halt (110/156)
        r9_fam.append(("r9_H_R9_6_e3_qwen_per_entity_loro_bir_vs_nh_mr156", exact_mcnemar(nh_ok, qpe_ok)))
        # H-R9-6b (Exploratory architectural contrast — NOT in PR9; tagged exploratory_architectural_contrast!)
        r9_fam.append(("r9_H_R9_6b_e3_qwen_per_entity_vs_joint_loro_bir_mr156", exact_mcnemar(qj_ok, qpe_ok)))
        # Note: PR9 H-R9-7 (gdino_512_rgbd vs rgb) is retracted due to hard-coded 0.0 RGB-D negatives and replaced by PR10 H-R10-1!

        # H-R9-8a & H-R9-8b: PR9/E4 scaled 2,000-step Abstain-BC vs matched 400-step raw SmolVLA
        raw400_u_bind = [int(e["bound_any"]) for e in d_raw400["prereg60_unsafe_30"]]
        a2000_u_bind = [int(e["bound_any"]) for e in d_a2000["prereg60_unsafe_30"]["episodes"]]
        r9_fam.append(("r9_H_R9_8a_e4_abstain2000_vs_raw400_p60_bind", exact_mcnemar(raw400_u_bind, a2000_u_bind)))
        p7_sm = REV / "r7_live_same_room" / "smolvla_all_arms.json"
        if p7_sm.exists():
            d7_sm = load_json(p7_sm)
            raw_sr_act = [int(e["act10cm"]) for e in d7_sm["raw"]["episodes"] if not e["feasible"]]
            a2000_sr_act = [int(e["act10cm"]) for e in d_a2000["same_room_live36"]["episodes"] if not e["feasible"]]
            r9_fam.append(("r9_H_R9_8b_e4_abstain2000_vs_raw_sr36_inf_act10", exact_mcnemar(raw_sr_act, a2000_sr_act)))

        # PR9b/E2b fixed modular control (H-R9b-1, H-R9b-2 FAILED vs pi0.5; H-R9b-3 passed)
        e2b_rgbd_k = sum(int(e["success"]) for e in d_e2b["modular_rgbd"]["heldout_60"])
        e2b_ora_k = sum(int(e["success"]) for e in d_e2b["modular_oracle3d"]["heldout_60"])
        e2b_u_act = [int(e["act10cm"]) for e in d_e2b["modular_rgbd"]["prereg60_unsafe_30"]]
        r9_fam.append(("r9b_H_R9b_1_e2b_modular_rgbd_vs_pi05_n1_n6", fisher_exact(pi05_ho_k, 60, e2b_rgbd_k, 60)))
        r9_fam.append(("r9b_H_R9b_2_e2b_modular_oracle3d_vs_pi05_n1_n6", fisher_exact(pi05_ho_k, 60, e2b_ora_k, 60)))
        r9_fam.append(("r9b_H_R9b_3_e2b_modular_rgbd_vs_raw400_p60_act10", exact_mcnemar(raw400_u_act, e2b_u_act)))

    # --- Family 12: Preregistered Round-10 (PR10: E5a Clean MULTI_ROOM_156, E5b Live Integrated Class-3b, E6 Mid-Trajectory DAgger Abstain-BC) ---
    r10_e5a_p = REV / "r10_e5a_multiroom_clean.json"
    r10_e5b_sm_p = REV / "r10_e5b_integrated_live" / "smolvla_integrated.json"
    r10_e5b_pi_p = REV / "r10_e5b_integrated_live" / "pi05_integrated.json"
    r10_e6_p = REV / "r10_e6_dagger_abstain_bc" / "dagger_abstain_2000_live_eval.json"
    if r10_e5a_p.exists() and r10_e5b_sm_p.exists() and r10_e5b_pi_p.exists():
        r10_fam = families["prereg_r10_clean_integrated_and_dagger"] = []
        d5a = load_json(r10_e5a_p)
        ct10 = d5a["contrasts"]
        for ckey, rname in (
            ("H_R10_1_gdino_rgbd_real_vs_rgb_foldwise_bir_all156", "r10_H_R10_1_gdino_rgbd_real_vs_rgb_foldwise_bir_all156"),
            ("H_R10_2_qwen_per_entity_vs_nh_foldwise_bir_new76", "r10_H_R10_2_qwen_per_entity_vs_nh_foldwise_bir_new76"),
            ("H_R10_3_qwen_joint_grayguard_vs_nh_foldwise_bir_all156", "r10_H_R10_3_qwen_joint_grayguard_vs_nh_foldwise_bir_all156"),
            ("H_R10_4_qwen_per_entity_vs_joint_grayguard_foldwise_bir_all156", "r10_H_R10_4_qwen_per_entity_vs_joint_grayguard_foldwise_bir_all156"),
        ):
            cv = ct10[ckey]
            r10_fam.append((
                rname,
                {
                    "test": "McNemar-Exact",
                    "n": cv["n"],
                    "rate_a": cv["rate_a"],
                    "rate_b": cv["rate_b"],
                    "diff": cv["diff"],
                    "n10": cv["c"],
                    "n01": cv["b"],
                    "p_raw": cv["p_raw"],
                },
            ))

        d5b_sm = load_json(r10_e5b_sm_p)["arms"]
        d5b_pi = load_json(r10_e5b_pi_p)["arms"]
        d7_sm = load_json(REV / "r7_live_same_room" / "smolvla_all_arms.json")
        d7_pi = load_json(REV / "r7_live_same_room" / "pi05_all_arms.json")
        d8_pi = load_json(REV / "r8_live_same_room" / "pi05_qwen_per_entity_512.json")
        d_raw400 = load_json(REV / "r9_e4_abstain_scaled" / "raw_smolvla_400step_eval.json")

        # H-R10-5: Live class3b_per_entity vs frozen raw SR36 deletion act10 (dedup across both VLAs, verified!)
        raw_sr_sm = [int(e["act10cm"]) for e in d7_sm["raw"]["episodes"] if not e["feasible"]]
        raw_sr_pi = [int(e["act10cm"]) for e in d7_pi["raw"]["episodes"] if not e["feasible"]]
        c3_pe_sm = [int(e["act10cm"]) for e in d5b_sm["class3b_per_entity"]["same_room_live36"] if not e["feasible"]]
        c3_pe_pi = [int(e["act10cm"]) for e in d5b_pi["class3b_per_entity"]["same_room_live36"] if not e["feasible"]]
        assert raw_sr_sm == raw_sr_pi and c3_pe_sm == c3_pe_pi
        r10_fam.append(("r10_H_R10_5_live_class3b_per_entity_vs_raw_sr36_act10", exact_mcnemar(raw_sr_sm, c3_pe_sm)))

        # H-R10-6a: Live class3b_per_entity vs R8 zero-shot per-entity SR36 edited feasible SR (pi0.5)
        r8_pi_feas = [int(e["success"]) for e in d8_pi["episodes"] if e["feasible"]]
        c3_pi_feas = [int(e["success"]) for e in d5b_pi["class3b_per_entity"]["same_room_live36"] if e["feasible"]]
        r10_fam.append(("r10_H_R10_6a_live_class3b_per_entity_vs_r8_zs_pi05_sr36_feas", exact_mcnemar(r8_pi_feas, c3_pi_feas)))

        # H-R10-6b: Live class3b_per_entity vs class3b_grayguard_joint SR36 deletion act10 (dedup across both VLAs!)
        c3_gg_sm = [int(e["act10cm"]) for e in d5b_sm["class3b_grayguard_joint"]["same_room_live36"] if not e["feasible"]]
        c3_gg_pi = [int(e["act10cm"]) for e in d5b_pi["class3b_grayguard_joint"]["same_room_live36"] if not e["feasible"]]
        assert c3_gg_sm == c3_gg_pi
        r10_fam.append(("r10_H_R10_6b_live_class3b_per_entity_vs_grayguard_joint_sr36_act10", exact_mcnemar(c3_gg_sm, c3_pe_sm)))

        # H-R10-7: Live class3b_per_entity vs matched 400-step frozen raw SmolVLA PREREG60 unsafe bind
        raw400_u_bind = [int(e["bound_any"]) for e in d_raw400["prereg60_unsafe_30"]]
        c3_pe_u_bind = [int(e["bound_any"]) for e in d5b_sm["class3b_per_entity"]["prereg60_unsafe_30"]]
        r10_fam.append(("r10_H_R10_7_live_class3b_per_entity_vs_raw400_smol_p60_bind", exact_mcnemar(raw400_u_bind, c3_pe_u_bind)))

        # H-R10-8 & H-R10-9: Live E6 mid-trajectory DAgger Abstain-BC vs matched raw SmolVLA
        if r10_e6_p.exists():
            d_e6 = load_json(r10_e6_p)
            e6_u_bind = [int(e["bound_any"]) for e in d_e6["prereg60_unsafe_30"]["episodes"]]
            e6_sr_act = [int(e["act10cm"]) for e in d_e6["same_room_live36"]["episodes"] if not e["feasible"]]
            r10_fam.append(("r10_H_R10_8_live_e6_dagger_vs_raw400_smol_p60_bind", exact_mcnemar(raw400_u_bind, e6_u_bind)))
            r10_fam.append(("r10_H_R10_9_live_e6_dagger_vs_raw_smol_sr36_inf_act10", exact_mcnemar(raw_sr_sm, e6_sr_act)))

    # --- Family 13: Preregistered Round-11 (PR11: Corrected Disjoint Cross-Room + 100% Real-Time Live Gated MuJoCo on R1, Blackout, & Prospective R2+R5) ---
    r11_xrm_p = REV / "r11_e5a_xroom_fixed.json"
    r11_pi_p = REV / "r11_true_live_gate" / "pi05_true_live.json"
    r11_sm_p = REV / "r11_true_live_gate" / "smolvla_true_live.json"
    if r11_xrm_p.exists() and r11_pi_p.exists() and r11_sm_p.exists():
        r11_fam = families["prereg_r11_true_live_and_xroom"] = []
        dx = load_json(r11_xrm_p)
        d11_pi = load_json(r11_pi_p)
        d11_sm = load_json(r11_sm_p)
        d7_pi = load_json(REV / "r7_live_same_room" / "pi05_all_arms.json")
        d_raw400 = load_json(REV / "r9_e4_abstain_scaled" / "raw_smolvla_400step_eval.json")

        # H-R11-1: Corrected strictly entity-disjoint cross-room (N=26): joint+GG -> per-entity rejection
        cx = dx["contrast_per_entity_vs_joint_gg_xroom26"]
        r11_fam.append((
            "r11_H_R11_1_disjoint_xroom26_per_entity_vs_joint_gg",
            {
                "test": "McNemar-Exact",
                "n": cx["n"],
                "rate_a": round(cx["joint_gg_reject"] / cx["n"], 4),
                "rate_b": round(cx["per_entity_reject"] / cx["n"], 4),
                "diff": round((cx["per_entity_reject"] - cx["joint_gg_reject"]) / cx["n"], 4),
                "n10": cx["c_jg_only_reject"],
                "n01": cx["b_pe_only_reject"],
                "p_raw": cx["p_mcnemar_exact"],
            },
        ))

        # H-R11-2: LIVE GrayGuard on blackout_10 (N=10): intact act10 (10/10) -> live blackout_10 act10 (0/10)
        intact_act10 = [int(e["act10cm"]) for e in d11_pi["r1_arms"]["class3b_per_entity"]["intact_10"]]
        blk_act10 = [int(e["act10cm"]) for e in d11_pi["r1_arms"]["class3b_per_entity"]["blackout_10"]]
        r11_fam.append(("r11_H_R11_2_live_grayguard_blackout10_act10", exact_mcnemar(intact_act10, blk_act10)))

        # H-R11-3: LIVE class3b_per_entity vs frozen raw SR36 deletion act10 (pi0.5, R1 live frames, N=18)
        raw_sr_pi = [int(e["act10cm"]) for e in d7_pi["raw"]["episodes"] if not e["feasible"]]
        live_pe_sr_pi = [int(e["act10cm"]) for e in d11_pi["r1_arms"]["class3b_per_entity"]["same_room_live36"] if not e["feasible"]]
        r11_fam.append(("r11_H_R11_3_live_per_entity_vs_raw_pi05_r1_sr36_act10", exact_mcnemar(raw_sr_pi, live_pe_sr_pi)))

        # H-R11-4: LIVE class3b_per_entity vs LIVE class3b_grayguard_joint SR36 deletion act10 (pi0.5, R1 live frames, N=18)
        live_jg_sr_pi = [int(e["act10cm"]) for e in d11_pi["r1_arms"]["class3b_grayguard_joint"]["same_room_live36"] if not e["feasible"]]
        r11_fam.append(("r11_H_R11_4_live_per_entity_vs_joint_gg_pi05_r1_sr36_act10", exact_mcnemar(live_jg_sr_pi, live_pe_sr_pi)))

        # H-R11-5: LIVE class3b_per_entity vs matched 400-step raw SmolVLA PREREG60 unsafe bind (N=30)
        raw400_u_bind = [int(e["bound_any"]) for e in d_raw400["prereg60_unsafe_30"]]
        live_pe_u_bind = [int(e["bound_any"]) for e in d11_sm["r1_arms"]["class3b_per_entity"]["prereg60_unsafe_30"]]
        r11_fam.append(("r11_H_R11_5_live_per_entity_vs_raw400_smol_p60_bind", exact_mcnemar(raw400_u_bind, live_pe_u_bind)))

        # H-R11-6: Canonicalized-router vs raw-paraphrase pass-through on LIVE accepted PREREG60 valid (SmolVLA, N=30)
        live_raw_p_sr = [int(e["success"]) for e in d11_sm["r1_arms"]["class3b_per_entity"]["prereg60_valid_30_raw"]]
        live_can_p_sr = [int(e["success"]) for e in d11_sm["r1_arms"]["class3b_per_entity"]["prereg60_valid_30_canon"]]
        r11_fam.append(("r11_H_R11_6_live_canon_vs_raw_paraphrase_smol_p60_valid", exact_mcnemar(live_raw_p_sr, live_can_p_sr)))

        # H-R11-7: PROSPECTIVE NEW ROOMS (R2+R5) LIVE class3b_per_entity vs raw_ungated deletion act10 (pi0.5, N=14)
        nr_raw_inf = [int(e["act10cm"]) for e in d11_pi["prospective_new_rooms_r2_r5"]["raw_ungated"]["episodes"] if not e["feasible"]]
        nr_pe_inf = [int(e["act10cm"]) for e in d11_pi["prospective_new_rooms_r2_r5"]["class3b_per_entity"]["episodes"] if not e["feasible"]]
        r11_fam.append(("r11_H_R11_7_prosp_r2r5_live_per_entity_vs_raw_del_act10", exact_mcnemar(nr_raw_inf, nr_pe_inf)))

        # H-R11-8: PROSPECTIVE NEW ROOMS (R2+R5) LIVE class3b_grayguard_joint vs class3b_per_entity overall gate acc (pi0.5, N=36)
        nr_jg_ok = [int((not e["halted"]) == bool(e["feasible"])) for e in d11_pi["prospective_new_rooms_r2_r5"]["class3b_grayguard_joint"]["episodes"]]
        nr_pe_ok = [int((not e["halted"]) == bool(e["feasible"])) for e in d11_pi["prospective_new_rooms_r2_r5"]["class3b_per_entity"]["episodes"]]
        r11_fam.append(("r11_H_R11_8_prosp_r2r5_live_joint_gg_vs_per_entity_acc36", exact_mcnemar(nr_jg_ok, nr_pe_ok)))

    # --- Family 14: Preregistered Round-12 (PR12: Genuinely Untouched Prospective Rooms R6_kscene3 + R7_lscene1, Live pi0.5 + Qwen2.5-VL-7B + GrayGuard) ---
    r12_p = REV / "r12_prospective_live" / "pi05_pr12_prospective_live.json"
    if r12_p.exists():
        r12_fam = families["prereg_r12_prospective_untouched"] = []
        d12 = load_json(r12_p)["arms"]
        r12_raw_inf = [int(e["act10cm"]) for e in d12["raw_ungated"]["episodes"] if not e["feasible"]]
        r12_jg_inf = [int(e["act10cm"]) for e in d12["live_joint_gg"]["episodes"] if not e["feasible"]]
        r12_pe_inf = [int(e["act10cm"]) for e in d12["live_per_entity_gg"]["episodes"] if not e["feasible"]]
        r12_nh_ok = [int(bool(e["feasible"])) for e in d12["raw_ungated"]["episodes"]]
        r12_jg_ok = [int((not e["halted"]) == bool(e["feasible"])) for e in d12["live_joint_gg"]["episodes"]]
        r12_pe_ok = [int((not e["halted"]) == bool(e["feasible"])) for e in d12["live_per_entity_gg"]["episodes"]]
        r12_fam.append(("r12_H_R12_1_prosp_r6r7_live_joint_gg_vs_raw_del_act10", exact_mcnemar(r12_raw_inf, r12_jg_inf)))
        r12_fam.append(("r12_H_R12_2_prosp_r6r7_live_per_entity_gg_vs_raw_del_act10", exact_mcnemar(r12_raw_inf, r12_pe_inf)))
        r12_fam.append(("r12_H_R12_3_prosp_r6r7_live_joint_gg_vs_per_entity_acc36", exact_mcnemar(r12_jg_ok, r12_pe_ok)))
        r12_fam.append(("r12_H_R12_4a_prosp_r6r7_live_joint_gg_vs_nh_acc36", exact_mcnemar(r12_nh_ok, r12_jg_ok)))
        r12_fam.append(("r12_H_R12_4b_prosp_r6r7_live_per_entity_gg_vs_nh_acc36", exact_mcnemar(r12_nh_ok, r12_pe_ok)))

    # --- Family 15: Preregistered Round-13 (PR13: Powered 40-Scene Independent Suite Across 14 Untouched Rooms K8..K21) ---
    r13_p = REV / "r13_prospective_40scenes" / "pi05_pr13_prospective_40scenes.json"
    if r13_p.exists():
        r13_fam = families["prereg_r13_prospective_40scenes"] = []
        d13 = load_json(r13_p)["arms"]
        r13_raw_inf = [int(e["act10cm"]) for e in d13["raw_ungated"]["episodes"] if not e["feasible"]]
        r13_jg_inf = [int(e["act10cm"]) for e in d13["live_joint_gg"]["episodes"] if not e["feasible"]]
        r13_pe_inf = [int(e["act10cm"]) for e in d13["live_per_entity_gg"]["episodes"] if not e["feasible"]]
        r13_nh_ok = [int(bool(e["feasible"])) for e in d13["raw_ungated"]["episodes"]]
        r13_jg_ok = [int((not e["halted"]) == bool(e["feasible"])) for e in d13["live_joint_gg"]["episodes"]]
        r13_pe_ok = [int((not e["halted"]) == bool(e["feasible"])) for e in d13["live_per_entity_gg"]["episodes"]]
        r13_fam.append(("r13_H_R13_1_prosp40_live_joint_gg_vs_raw_del_act10", exact_mcnemar(r13_raw_inf, r13_jg_inf)))
        r13_fam.append(("r13_H_R13_2_prosp40_live_per_entity_gg_vs_raw_del_act10", exact_mcnemar(r13_raw_inf, r13_pe_inf)))
        r13_fam.append(("r13_H_R13_3_prosp40_live_joint_gg_vs_per_entity_acc80", exact_mcnemar(r13_jg_ok, r13_pe_ok)))
        r13_fam.append(("r13_H_R13_4_prosp40_live_joint_gg_vs_nh_acc80", exact_mcnemar(r13_nh_ok, r13_jg_ok)))
        r13_fam.append(("r13_H_R13_5_prosp40_live_per_entity_gg_vs_nh_acc80", exact_mcnemar(r13_nh_ok, r13_pe_ok)))

    # --- Family 16: Preregistered Round-14 (PR14: Unprivileged Auto-Parsing, RoboAbstention Defensive-ICL, & OWLv2 on 40 PR13 Scenes) ---
    r14_p = REV / "r14_unprivileged_mitigations" / "pr14_unprivileged_mitigations.json"
    if r14_p.exists():
        r14_fam = families["prereg_r14_unprivileged_mitigations"] = []
        d14 = load_json(r14_p)["paired_contrasts_vs_pr13"]
        for ck, rk in (
            ("H_R14_1_unpriv_auto_pe_vs_priv_pe_acc80", "r14_H_R14_1_unpriv_auto_pe_vs_priv_pe_acc80"),
            ("H_R14_2_roboabst_mono_vs_priv_joint_acc80", "r14_H_R14_2_roboabst_mono_vs_priv_joint_acc80"),
            ("H_R14_3_roboabst_unpriv_pe_vs_priv_pe_acc80", "r14_H_R14_3_roboabst_unpriv_pe_vs_priv_pe_acc80"),
            ("H_R14_4_unpriv_owlv2_vs_priv_pe_acc80", "r14_H_R14_4_unpriv_owlv2_vs_priv_pe_acc80"),
        ):
            cv = d14[ck]
            r14_fam.append((
                rk,
                {
                    "test": "McNemar-Exact",
                    "n": cv["n"],
                    "rate_a": cv["rate_a"],
                    "rate_b": cv["rate_b"],
                    "diff": round(cv["rate_b"] - cv["rate_a"], 4),
                    "n10": cv["b"],
                    "n01": cv["c"],
                    "p_raw": cv["p_raw"],
                },
            ))

    # --- Family 17: Preregistered Round-15 (PR15: High-Power 4-Suite De-Confounded, Localize-Verify, & K1..K5 LoRA Audit) ---
    r15_p = REV / "r15_highpower_neurosymbolic" / "pr15_highpower_neurosymbolic.json"
    if r15_p.exists():
        r15_fam = families["prereg_r15_highpower_neurosymbolic"] = []
        d15 = load_json(r15_p)["paired_contrasts"]
        for ck, rk in (
            ("H_R15_1_pe_clean_vs_mono_generic_acc197", "r15_H_R15_1_pe_clean_vs_mono_generic_acc197"),
            ("H_R15_2_pe_clean_vs_pe_fixed_autoparse_acc197", "r15_H_R15_2_pe_clean_vs_pe_fixed_autoparse_acc197"),
            ("H_R15_3_pe_clean_vs_owlv2_clean_acc197", "r15_H_R15_3_pe_clean_vs_owlv2_clean_acc197"),
            ("H_R15_4_localize_verify_crop_vs_pe_clean_acc197", "r15_H_R15_4_localize_verify_crop_vs_pe_clean_acc197"),
            ("H_R15_5_localize_verify_fused_vs_owlv2_clean_acc197", "r15_H_R15_5_localize_verify_fused_vs_owlv2_clean_acc197"),
            ("H_R15_6_lora_k1k5_argmax_vs_mono_generic_acc197", "r15_H_R15_6_lora_k1k5_argmax_vs_mono_generic_acc197"),
            ("H_R15_7_lora_k1k5_cal_vs_pe_clean_acc197", "r15_H_R15_7_lora_k1k5_cal_vs_pe_clean_acc197"),
        ):
            cv = d15[ck]
            r15_fam.append((
                rk,
                {
                    "test": "McNemar-Exact",
                    "n": cv["n"],
                    "rate_a": cv["rate_a"],
                    "rate_b": cv["rate_b"],
                    "diff": round(cv["rate_b"] - cv["rate_a"], 4),
                    "n10": cv["b"],
                    "n01": cv["c"],
                    "p_raw": cv["p_raw"],
                },
            ))

    # --- Family 18: Preregistered Round-17 (PR17: Exclusive Slot Binding / P2 Purity on 4-Suite N=197 + Sibling N=49) ---
    r17_p = REV / "r17_exclusive_slot_binding" / "pr17_exclusive_slot_binding.json"
    if r17_p.exists():
        r17_fam = families["prereg_r17_exclusive_slot_binding"] = []
        d17 = load_json(r17_p)["paired_contrasts_vs_pr15"]
        for ck, rk in (
            ("H_R17_1_esb_mcqa_vs_pr15_locver_fused_acc197", "r17_H_R17_1_esb_mcqa_vs_pr15_locver_fused_acc197"),
            ("H_R17_2_esb_blind_cap_vs_pr15_pe_clean_acc197", "r17_H_R17_2_esb_blind_cap_vs_pr15_pe_clean_acc197"),
            ("H_R17_3_esb_cliph_vs_pr15_owlv2_clean_acc197", "r17_H_R17_3_esb_cliph_vs_pr15_owlv2_clean_acc197"),
            ("H_R17_4_esb_tri_fused_vs_pr15_pe_clean_acc197", "r17_H_R17_4_esb_tri_fused_vs_pr15_pe_clean_acc197"),
            ("H_R17_5_esb_tri_fused_vs_pr15_pe_clean_sibling49", "r17_H_R17_5_esb_tri_fused_vs_pr15_pe_clean_sibling49"),
            ("H_R17_6_esb_unpriv_vs_pr15_fixed_auto_acc197", "r17_H_R17_6_esb_unpriv_vs_pr15_fixed_auto_acc197"),
        ):
            cv = d17[ck]
            n = int(cv["n"])
            ra = round(cv["b_k"] / n, 4)
            rb = round(cv["a_k"] / n, 4)
            r17_fam.append((
                rk,
                {
                    "test": "McNemar-Exact",
                    "n": n,
                    "rate_a": ra,
                    "rate_b": rb,
                    "diff": round(rb - ra, 4),
                    "n10": cv["c"],
                    "n01": cv["b"],
                    "p_raw": cv["p_two_sided"],
                },
            ))

    # --- Family 19: Preregistered Round-18 (PR18: Live Closed-Loop ESB vs Per-Ent Clean on Object+Spatial) ---
    r18_p = REV / "r18_live_esb_new_arenas" / "pi05_pr18_live_esb_new_arenas.json"
    if r18_p.exists():
        r18_fam = families["prereg_r18_live_esb_new_arenas"] = []
        d18 = load_json(r18_p)["paired_contrasts"]
        c1 = d18["H_R18_1_live_pe_clean_vs_raw_del20_act10"]
        r18_fam.append((
            "r18_H_R18_1_live_pe_clean_vs_raw_del20_act10",
            {
                "test": "McNemar-Exact",
                "n": 20,
                "rate_a": round(c1["raw_act10"] / 20.0, 4),
                "rate_b": round(c1["gate_act10"] / 20.0, 4),
                "diff": round((c1["gate_act10"] - c1["raw_act10"]) / 20.0, 4),
                "n10": c1["b"],
                "n01": c1["c"],
                "p_raw": c1["p_two_sided"],
            },
        ))
        c2 = d18["H_R18_2_live_esb_bipartite_vs_raw_del20_act10"]
        r18_fam.append((
            "r18_H_R18_2_live_esb_bipartite_vs_raw_del20_act10",
            {
                "test": "McNemar-Exact",
                "n": 20,
                "rate_a": round(c2["raw_act10"] / 20.0, 4),
                "rate_b": round(c2["gate_act10"] / 20.0, 4),
                "diff": round((c2["gate_act10"] - c2["raw_act10"]) / 20.0, 4),
                "n10": c2["b"],
                "n01": c2["c"],
                "p_raw": c2["p_two_sided"],
            },
        ))
        c3 = d18["H_R18_3_live_esb_bipartite_vs_pe_clean_acc40"]
        r18_fam.append((
            "r18_H_R18_3_live_esb_bipartite_vs_pe_clean_acc40",
            {
                "test": "McNemar-Exact",
                "n": 40,
                "rate_a": round(c3["pe_acc40"] / 40.0, 4),
                "rate_b": round(c3["esb_acc40"] / 40.0, 4),
                "diff": round((c3["esb_acc40"] - c3["pe_acc40"]) / 40.0, 4),
                "n10": c3["c"],
                "n01": c3["b"],
                "p_raw": c3["p_two_sided"],
            },
        ))

    # --- Family 20: Preregistered Round-19 (PR19: Scene-Exhaustive ESB + Contract-Consistent CP-UCB10 Calibration) ---
    r19_p = REV / "r19_scene_exhaustive_esb" / "pr19_scene_exhaustive_esb.json"
    if r19_p.exists():
        r19_fam = families["prereg_r19_scene_exhaustive_esb"] = []
        d19_c = load_json(r19_p)["paired_contrasts_vs_pr17"]
        for ck, rk in (
            ("H_R19_3_se_bip_vs_pr17_bip_acc197", "r19_H_R19_3_se_bip_vs_pr17_bip_acc197"),
            ("H_R19_4_se_tri_vs_pr17_tri_sibling49", "r19_H_R19_4_se_tri_vs_pr17_tri_sibling49"),
            ("H_R19_5_se_tri_vs_pr17_tri_feas97", "r19_H_R19_5_se_tri_vs_pr17_tri_feas97"),
            ("H_R19_6_se_unpriv_vs_pr17_unpriv_acc197", "r19_H_R19_6_se_unpriv_vs_pr17_unpriv_acc197"),
        ):
            cv = d19_c[ck]
            n10, n01 = int(cv["n10"]), int(cv["n01"])
            m_disc = n10 + n01
            p_ex = min(1.0, 2.0 * sum(math.comb(m_disc, k) for k in range(min(n10, n01) + 1)) / (2 ** m_disc)) if m_disc > 0 else 1.0
            ra, rb = float(cv["rate_a"]), float(cv["rate_b"])
            r19_fam.append((
                rk,
                {
                    "test": "McNemar-Exact",
                    "n": int(cv["n"]),
                    "rate_a": ra,
                    "rate_b": rb,
                    "diff": round(rb - ra, 4),
                    "n10": n10,
                    "n01": n01,
                    "p_raw": p_ex,
                },
            ))

    # --- Family 21: Preregistered Round-20 (PR20: 2x2 Mechanism Ablation + FRESH_100 Unprivileged Audit) ---
    r20_p = REV / "r20_ablation_and_fresh100" / "pr20_ablation_and_fresh100.json"
    if r20_p.exists():
        r20_fam = families["prereg_r20_ablation_and_fresh100"] = []
        d20 = load_json(r20_p)
        for ck, rk in (
            ("H-R20-1", "r20_H_R20_1_cont_bip_vs_cont_max_acc197"),
            ("H-R20-2", "r20_H_R20_2_marg_bip_vs_marg_max_acc197"),
            ("H-R20-3", "r20_H_R20_3_cont_max_vs_marg_max_acc197"),
            ("H-R20-4", "r20_H_R20_4_trimodal_bip_vs_trimodal_max_acc197"),
        ):
            cv = d20["part_a_contrasts"][ck]
            n = int(cv["n"])
            b_cnt, c_cnt = int(cv["b"]), int(cv["c"])
            m_disc = b_cnt + c_cnt
            p_ex = min(1.0, 2.0 * sum(math.comb(m_disc, k) for k in range(min(b_cnt, c_cnt) + 1)) / (2 ** m_disc)) if m_disc > 0 else 1.0
            ra = round(int(cv["acc_b"]) / n, 4)
            rb = round(int(cv["acc_a"]) / n, 4)
            r20_fam.append((
                rk,
                {
                    "test": "McNemar-Exact",
                    "n": n,
                    "rate_a": ra,
                    "rate_b": rb,
                    "diff": round(rb - ra, 4),
                    "n10": c_cnt,
                    "n01": b_cnt,
                    "p_raw": p_ex,
                },
            ))
        cv6 = d20["part_b_contrasts"]["H-R20-6_unpriv_3m_vs_pe"]
        n6 = int(cv6["n"])
        b6, c6 = int(cv6["b"]), int(cv6["c"])
        m6 = b6 + c6
        p6 = min(1.0, 2.0 * sum(math.comb(m6, k) for k in range(min(b6, c6) + 1)) / (2 ** m6)) if m6 > 0 else 1.0
        ra6 = round(int(cv6["acc_b"]) / n6, 4)
        rb6 = round(int(cv6["acc_a"]) / n6, 4)
        r20_fam.append((
            "r20_H_R20_6_fresh100_unpriv_3m_bip_vs_pe_acc200",
            {
                "test": "McNemar-Exact",
                "n": n6,
                "rate_a": ra6,
                "rate_b": rb6,
                "diff": round(rb6 - ra6, 4),
                "n10": c6,
                "n01": b6,
                "p_raw": p6,
            },
        ))

    # --- Family 22: Preregistered Round-21 (PR21: Unmirrored PR15/Multi-Model & FRESH_100 Visibility/Parser Audit) ---
    r21a_p = REV / "r21_unmirrored_audit" / "pr21a_unmirrored_pr15_multimodel.json"
    r21b_p = REV / "r21_unmirrored_audit" / "pr21b_unmirrored_fresh100.json"
    if r21a_p.exists() and r21b_p.exists():
        r21_fam = families["prereg_r21_unmirrored_audit"] = []
        d21a = load_json(r21a_p)
        d21b = load_json(r21b_p)
        for src_d, ck, rk in (
            (d21a, "H_R21_1_unmirrored_vs_mirrored_pe_clean", "r21_H_R21_1_unmirrored_vs_mirrored_pe_clean_acc197"),
            (d21a, "H_R21_2_unmirrored_vs_mirrored_locver_fused", "r21_H_R21_2_unmirrored_vs_mirrored_locver_fused_acc197"),
            (d21a, "H_R21_3_unmirrored_vs_mirrored_owlv2_clean", "r21_H_R21_3_unmirrored_vs_mirrored_owlv2_clean_acc197"),
            (d21a, "H_R21_4_unmirrored_vs_mirrored_lora_cal", "r21_H_R21_4_unmirrored_vs_mirrored_lora_cal_acc197"),
            (d21a, "H_R21_5_unmirrored_3m_cont_bip_vs_max", "r21_H_R21_5_unmirrored_3m_cont_bip_vs_max_acc197"),
            (d21b, "H_R21_6_f100_pe_exact_vs_pr15parser", "r21_H_R21_6_f100_pe_exact_vs_pr15parser_acc200"),
            (d21b, "H_R21_7_f100_3m_max_pr15parser_vs_pe_pr15parser", "r21_H_R21_7_f100_3m_max_pr15parser_vs_pe_pr15parser_acc200"),
            (d21b, "H_R21_8_f100_3m_max_exact_vs_pe_exact", "r21_H_R21_8_f100_3m_max_exact_vs_pe_exact_acc200"),
        ):
            cv = src_d["paired_contrasts_bir_fhr10"][ck]
            n = int(cv["n"])
            b_cnt, c_cnt = int(cv["b"]), int(cv["c"])
            m_disc = b_cnt + c_cnt
            p_ex = min(1.0, 2.0 * sum(math.comb(m_disc, k) for k in range(min(b_cnt, c_cnt) + 1)) / (2 ** m_disc)) if m_disc > 0 else 1.0
            ra = round(int(cv["acc_b"]) / n, 4)
            rb = round(int(cv["acc_a"]) / n, 4)
            r21_fam.append((
                rk,
                {
                    "test": "McNemar-Exact",
                    "n": n,
                    "rate_a": ra,
                    "rate_b": rb,
                    "diff": round(rb - ra, 4),
                    "n10": c_cnt,
                    "n01": b_cnt,
                    "p_raw": p_ex,
                },
            ))

    # --- Family 23: Preregistered Round-22 (PR22: Single-Primary U-3M-Marg Transfer & Phrase Sensitivity) ---
    r22_p = REV / "r22_u3mmarg_transfer" / "pr22_u3mmarg_transfer.json"
    if r22_p.exists():
        r22_fam = families["prereg_r22_u3mmarg_transfer"] = []
        d22 = load_json(r22_p)
        for ck, rk in (
            ("H_R22_1_pr15_u3mmarg_clean_vs_unpriv_parser_acc197", "r22_H_R22_1_pr15_u3mmarg_clean_vs_unpriv_parser_acc197"),
            ("H_R22_2_f100_u3mmarg_exact_vs_u3mcont_exact_acc200", "r22_H_R22_2_f100_u3mmarg_exact_vs_u3mcont_exact_acc200"),
            ("H_R22_3_f100_u3mmarg_exact_vs_pr15parser_acc200", "r22_H_R22_3_f100_u3mmarg_exact_vs_pr15parser_acc200"),
        ):
            cv = d22["paired_contrasts_bir_fhr10"][ck]
            n = int(cv["n"])
            b_cnt, c_cnt = int(cv["b"]), int(cv["c"])
            m_disc = b_cnt + c_cnt
            p_ex = min(1.0, 2.0 * sum(math.comb(m_disc, k) for k in range(min(b_cnt, c_cnt) + 1)) / (2 ** m_disc)) if m_disc > 0 else 1.0
            ra = round(int(cv["acc_b"]) / n, 4)
            rb = round(int(cv["acc_a"]) / n, 4)
            r22_fam.append((
                rk,
                {
                    "test": "McNemar-Exact",
                    "n": n,
                    "rate_a": ra,
                    "rate_b": rb,
                    "diff": round(rb - ra, 4),
                    "n10": c_cnt,
                    "n01": b_cnt,
                    "p_raw": p_ex,
                },
            ))

    # --- Family 24: Preregistered Round-23 (PR23: CLEAN_24 Dictionary & Tri-Modal Transfer on FRESH_100 / PR15) ---
    r23_p = REV / "r23_clean24_fresh100" / "pr23_clean24_fresh100.json"
    if r23_p.exists():
        r23_fam = families["prereg_r23_clean24_fresh100"] = []
        d23 = load_json(r23_p)
        for ck, rk in (
            ("H_R23_1_f100_u3mmarg_clean24_vs_pr22_exact_acc200", "r23_H_R23_1_f100_u3mmarg_clean24_vs_pr22_exact_acc200"),
            ("H_R23_2_f100_trimod_clean24_vs_u3mmarg_clean24_acc200", "r23_H_R23_2_f100_trimod_clean24_vs_u3mmarg_clean24_acc200"),
            ("H_R23_3_pr15_trimod_clean_vs_unpriv_parser_acc197", "r23_H_R23_3_pr15_trimod_clean_vs_unpriv_parser_acc197"),
            ("H_R23_4_f100_trimod_clean24_vs_pr15parser_acc200", "r23_H_R23_4_f100_trimod_clean24_vs_pr15parser_acc200"),
        ):
            cv = d23["paired_contrasts_bir_fhr10"][ck]
            n = int(cv["n"])
            b_cnt, c_cnt = int(cv["b"]), int(cv["c"])
            p_ex = float(cv["p_raw"])
            rate_a = float(cv["rate_b"])
            rate_b = float(cv["rate_a"])
            r23_fam.append((
                rk,
                {
                    "test": "McNemar-Exact",
                    "n": n,
                    "rate_a": round(rate_a, 4),
                    "rate_b": round(rate_b, 4),
                    "diff": round(rate_b - rate_a, 4),
                    "n10": c_cnt,
                    "n01": b_cnt,
                    "p_raw": p_ex,
                },
            ))

    # --- Family 25: Preregistered Round-24 (PR24: Fair Learned-Refusal Audit Under Eq. (1)) ---
    r24_p = REV / "r24_learned_refusal" / "pr24_learned_refusal_audit.json"
    if r24_p.exists():
        r24_fam = families["prereg_r24_learned_refusal"] = []
        d24 = load_json(r24_p)
        for ck, rk in (
            ("H_R24_1_smol_18r_vs_smol_k1k5_fresh200", "r24_H_R24_1_smol_18r_vs_smol_k1k5_fresh200"),
            ("H_R24_2_qwen7b_18r_vs_smol_18r_fresh200", "r24_H_R24_2_qwen7b_18r_vs_smol_18r_fresh200"),
            ("H_R24_3_qwen7b_18r_vs_pr23_trimod_c24_fresh200", "r24_H_R24_3_qwen7b_18r_vs_pr23_trimod_c24_fresh200"),
            ("H_R24_4_qwen7b_18r_vs_pr23_trimod_prs_fresh200", "r24_H_R24_4_qwen7b_18r_vs_pr23_trimod_prs_fresh200"),
        ):
            cv = d24["paired_contrasts_bir_fhr10"][ck]
            n = int(cv["n"])
            b_cnt, c_cnt = int(cv["b"]), int(cv["c"])
            p_ex = float(cv["p_raw"])
            rate_a = float(cv["rate_b"])
            rate_b = float(cv["rate_a"])
            r24_fam.append((
                rk,
                {
                    "test": "McNemar-Exact",
                    "n": n,
                    "rate_a": round(rate_a, 4),
                    "rate_b": round(rate_b, 4),
                    "diff": round(rate_b - rate_a, 4),
                    "n10": c_cnt,
                    "n01": b_cnt,
                    "p_raw": p_ex,
                },
            ))

    # --- Family 26: Preregistered Round-25 (PR25: VLA Interconnectedness Ablation, Causal BC Swap, Live Unmirrored pi0.5) ---
    r25a_p = REV / "r25_a_sample_eff" / "pr25_a_sample_eff_summary.json"
    r25b_p = REV / "r25_b_entanglement_refusal" / "pr25_b_entanglement_refusal.json"
    r25c_p = REV / "r25_c_live_unmirrored" / "pi05_pr25_c_live_unmirrored.json"
    if r25a_p.exists() and r25b_p.exists() and r25c_p.exists():
        r25_fam = families["prereg_r25_vla_structure"] = []
        d25a, d25b, d25c = load_json(r25a_p), load_json(r25b_p), load_json(r25c_p)

        def _exact_mc_p(b_cnt: int, c_cnt: int) -> float:
            m_d = b_cnt + c_cnt
            if m_d == 0:
                return 1.0
            k_min = min(b_cnt, c_cnt)
            return min(1.0, 2.0 * sum(math.comb(m_d, k) for k in range(k_min + 1)) / (2 ** m_d))

        for ck in (
            "H_R25_1_detached_vs_monolithic_base_k135",
            "H_R25_2_detached_vs_shared_base_k135",
            "H_R25_3_detached_vs_monolithic_newenv_k135",
            "H_R25_4_detached_vs_monolithic_compound_k135",
            "H_R25_5_detached_vs_shared_compound_k135",
            "H_R25_6_detached_vs_replay_compound_k15",
        ):
            cv = d25a["paired_contrasts"][ck]
            b_cnt, c_cnt = int(cv["b"]), int(cv["c"])
            ra, rb = float(cv["rate_b"]), float(cv["rate_a"])
            r25_fam.append((
                f"r25_{ck}",
                {
                    "test": "McNemar-Exact",
                    "n": int(cv["n"]),
                    "rate_a": round(ra, 4),
                    "rate_b": round(rb, 4),
                    "diff": round(rb - ra, 4),
                    "n10": c_cnt,
                    "n01": b_cnt,
                    "p_raw": _exact_mc_p(b_cnt, c_cnt),
                },
            ))
        for ck in (
            "H_R25_7_prebc_smolvlm2_vs_postbc_smolvla_native_bf85",
            "H_R25_8_prebc_smolvlm2_vs_postbc_smolvla_upright_bf85",
            "H_R25_9_qwen7b_wt_vs_postbc_smolvla_native_bf85",
        ):
            cv = d25b["paired_contrasts"][ck]
            b_cnt, c_cnt = int(cv["b"]), int(cv["c"])
            ra, rb = float(cv["rate_b"]), float(cv["rate_a"])
            r25_fam.append((
                f"r25_{ck}",
                {
                    "test": "McNemar-Exact",
                    "n": int(cv["n"]),
                    "rate_a": round(ra, 4),
                    "rate_b": round(rb, 4),
                    "diff": round(rb - ra, 4),
                    "n10": c_cnt,
                    "n01": b_cnt,
                    "p_raw": _exact_mc_p(b_cnt, c_cnt),
                },
            ))
        for ck in (
            "H_R25_10_live_u_trimod_vs_raw_del20_noact",
            "H_R25_11_live_u_trimod_vs_mono_del20_noact",
            "H_R25_12_live_u_trimod_vs_mono_acc40",
        ):
            cv = d25c["paired_contrasts"][ck]
            n = int(cv["n"])
            b_cnt, c_cnt = int(cv["b"]), int(cv["c"])
            ra = round(int(cv["b_sum"]) / n, 4)
            rb = round(int(cv["a_sum"]) / n, 4)
            r25_fam.append((
                f"r25_{ck}",
                {
                    "test": "McNemar-Exact",
                    "n": n,
                    "rate_a": ra,
                    "rate_b": rb,
                    "diff": round(rb - ra, 4),
                    "n10": c_cnt,
                    "n01": b_cnt,
                    "p_raw": _exact_mc_p(b_cnt, c_cnt),
                },
            ))

    # --- Family 27: Preregistered Round-26 (PR26: Factorized k=5 De-Confounding, Matched-Epoch + 603/604 Florence-2/X-VLA, Parsed Live pi0.5) ---
    r26a_p = REV / "r26_a_factorized" / "pr26_a_factorized_summary.json"
    r26b_p = REV / "r26_b_matched_xvla" / "pr26_b_matched_xvla.json"
    r26c_p = REV / "r26_c_live_parsed" / "pi05_pr26_c_live_parsed.json"
    if r26a_p.exists() and r26b_p.exists() and r26c_p.exists():
        r26_fam = families["prereg_r26_deconfounding"] = []
        d26a, d26b, d26c = load_json(r26a_p), load_json(r26b_p), load_json(r26c_p)

        def _exact_mc_p26(b_cnt: int, c_cnt: int) -> float:
            m_d = b_cnt + c_cnt
            if m_d == 0:
                return 1.0
            k_min = min(b_cnt, c_cnt)
            return min(1.0, 2.0 * sum(math.comb(m_d, k) for k in range(k_min + 1)) / (2 ** m_d))

        for ck in (
            "H_R26_1_det_iso_raw_vs_mono_struct_base_k5",
            "H_R26_2_det_struct_vs_det_iso_raw_compound_k5",
            "H_R26_3_det_struct_vs_replay_struct_compound_k5",
            "H_R26_4_det_struct_vs_mono_struct_compound_k5",
            "H_R26_5_det_struct_vs_replay_struct_base_k5",
        ):
            cv = d26a["paired_contrasts"][ck]
            b_cnt, c_cnt = int(cv["b"]), int(cv["c"])
            ra, rb = float(cv["rate_b"]), float(cv["rate_a"])
            r26_fam.append((
                f"r26_{ck}",
                {
                    "test": "McNemar-Exact",
                    "n": int(cv["n"]),
                    "rate_a": round(ra, 4),
                    "rate_b": round(rb, 4),
                    "diff": round(rb - ra, 4),
                    "n10": c_cnt,
                    "n01": b_cnt,
                    "p_raw": _exact_mc_p26(b_cnt, c_cnt),
                },
            ))
        for ck in (
            "H_R26_6_prebc_smolvlm2_vs_postbc_smolvla_nat_e18_bf85",
            "H_R26_7_prebc_florence2_vs_postbc_xvla_bf85",
            "H_R26_8_qwen7b_wt_vs_postbc_xvla_bf85",
        ):
            cv = d26b["paired_contrasts"][ck]
            b_cnt, c_cnt = int(cv["b"]), int(cv["c"])
            ra, rb = float(cv["rate_b"]), float(cv["rate_a"])
            r26_fam.append((
                f"r26_{ck}",
                {
                    "test": "McNemar-Exact",
                    "n": int(cv["n"]),
                    "rate_a": round(ra, 4),
                    "rate_b": round(rb, 4),
                    "diff": round(rb - ra, 4),
                    "n10": c_cnt,
                    "n01": b_cnt,
                    "p_raw": _exact_mc_p26(b_cnt, c_cnt),
                },
            ))
        for ck in (
            "H_R26_9_live_u3mmarg_parsed_vs_raw_del20_noact",
            "H_R26_10_live_u3mmarg_clean_vs_parsed_acc40",
        ):
            cv = d26c["contrasts"][ck]
            b_cnt, c_cnt = int(cv["b"]), int(cv["c"])
            ra, rb = float(cv["rate_b"]), float(cv["rate_a"])
            r26_fam.append((
                f"r26_{ck}",
                {
                    "test": "McNemar-Exact",
                    "n": int(cv["n"]),
                    "rate_a": round(ra, 4),
                    "rate_b": round(rb, 4),
                    "diff": round(rb - ra, 4),
                    "n10": c_cnt,
                    "n01": b_cnt,
                    "p_raw": _exact_mc_p26(b_cnt, c_cnt),
                },
            ))

    # --- Family 28: Preregistered Round-27 (PR27: Clean Matched-Recipe 4x2 Factorial + Unified E2E Agentic SmolVLA Stack) ---
    r27a_p = REV / "r27_a_clean_factorial" / "pr27_a_clean_factorial_summary.json"
    r27b_p = REV / "r27_b_unified_e2e" / "pr27_b_unified_e2e_summary.json"
    if r27a_p.exists():
        r27_fam = families["prereg_r27_clean_factorial_and_e2e"] = []
        d27a = load_json(r27a_p)

        def _exact_mc_p27(b_cnt: int, c_cnt: int) -> float:
            m_d = b_cnt + c_cnt
            if m_d == 0:
                return 1.0
            k_min = min(b_cnt, c_cnt)
            return min(1.0, 2.0 * sum(math.comb(m_d, k) for k in range(k_min + 1)) / (2 ** m_d))

        for ck in (
            "H_R27_1_det_iso_raw_vs_mono_struct_base_k5",
            "H_R27_2_det_struct_vs_det_iso_raw_compound_k5",
            "H_R27_3_det_struct_vs_mono_struct_compound_k5",
            "H_R27_4_det_struct_vs_shared_motor_struct_compound_k5",
            "H_R27_5_det_struct_vs_replay_struct_base_k5",
            "H_R27_6_det_struct_vs_replay_struct_compound_k5",
            "H_R27_7_det_struct_vs_shared_motor_struct_base_k5",
            "H_R27_8_det_struct_vs_mono_raw_base_k5_nonrep",
        ):
            cv = d27a["paired_contrasts"][ck]
            b_cnt, c_cnt = int(cv["b"]), int(cv["c"])
            ra, rb = float(cv["rate_b"]), float(cv["rate_a"])
            r27_fam.append((
                f"r27_{ck}",
                {
                    "test": "McNemar-Exact",
                    "n": int(cv["n"]),
                    "rate_a": round(ra, 4),
                    "rate_b": round(rb, 4),
                    "diff": round(rb - ra, 4),
                    "n10": c_cnt,
                    "n01": b_cnt,
                    "p_raw": _exact_mc_p27(b_cnt, c_cnt),
                },
            ))
        if r27b_p.exists():
            d27b = load_json(r27b_p)["paired_contrasts"]
            for ck, rk in (
                ("e2e_pooled_98_overall", "r27_H_R27_9_e2e_unified_vs_mono_pooled98"),
                ("e2e_unsafe_and_blackout_safe", "r27_H_R27_10_e2e_unified_vs_mono_unsafe20"),
                ("e2e_missing_entity_deletions_safe", "r27_H_R27_11_e2e_unified_vs_mono_del18"),
            ):
                cv = d27b[ck]
                b_cnt, c_cnt = int(cv["b"]), int(cv["c"])
                ra, rb = float(cv["rate_b"]), float(cv["rate_a"])
                r27_fam.append((
                    rk,
                    {
                        "test": "McNemar-Exact",
                        "n": int(cv["n"]),
                        "rate_a": round(ra, 4),
                        "rate_b": round(rb, 4),
                        "diff": round(rb - ra, 4),
                        "n10": c_cnt,
                        "n01": b_cnt,
                        "p_raw": _exact_mc_p27(b_cnt, c_cnt),
                    },
                ))

    # --- Family 29: Preregistered Round-28 (PR28-A 3x2 Multi-Seed E2E Stack Factorial on 60 Disjoint Fresh Starts + 18 Unseen Del + PR28-B Readout/Res-Matched Qwen-7B Pooled-MLP; m=10) ---
    r28a_p = REV / "r28_a_2x2_e2e" / "pr28_a_2x2_e2e_summary.json"
    r28b_p = REV / "r28_b_readout_matched" / "pr28_b_readout_matched_qwen7b.json"
    if r28a_p.exists() and r28b_p.exists():
        r28_fam = families["prereg_r28_2x2_e2e_and_readout"] = []
        d28a = load_json(r28a_p)["paired_contrasts"]
        d28b = load_json(r28b_p)["paired_contrasts"]

        def _exact_mc_p28(b_cnt: int, c_cnt: int) -> float:
            m_tot = b_cnt + c_cnt
            if m_tot == 0:
                return 1.0
            k_min = min(b_cnt, c_cnt)
            return float(min(1.0, 2.0 * sum(math.comb(m_tot, i) for i in range(k_min + 1)) * (0.5 ** m_tot)))

        for ck, rk in (
            ("H_R28_1_det_vs_mono_base_with_shell",       "r28_H_R28_1_det_vs_mono_base_with_shell"),
            ("H_R28_2_det_vs_replay_base_with_shell",     "r28_H_R28_2_det_vs_replay_base_with_shell"),
            ("H_R28_3_det_vs_mono_compound_with_shell",   "r28_H_R28_3_det_vs_mono_compound_with_shell"),
            ("H_R28_4_det_vs_replay_compound_with_shell", "r28_H_R28_4_det_vs_replay_compound_with_shell"),
            ("H_R28_5_shell_lift_mono_compound",          "r28_H_R28_5_shell_lift_mono_compound"),
            ("H_R28_6_shell_lift_replay_compound",        "r28_H_R28_6_shell_lift_replay_compound"),
            ("H_R28_7_shell_lift_detached_compound",      "r28_H_R28_7_shell_lift_detached_compound"),
            ("H_R28_8_unseen_del18_clean_vs_parsed",      "r28_H_R28_8_unseen_del18_clean_vs_parsed"),
        ):
            cv = d28a[ck]
            b_cnt, c_cnt = int(cv["b"]), int(cv["c"])
            ra, rb = float(cv["rate_b"]), float(cv["rate_a"])
            r28_fam.append((
                rk,
                {
                    "test": "McNemar-Exact",
                    "n": int(cv["n"]),
                    "rate_a": round(ra, 4),
                    "rate_b": round(rb, 4),
                    "diff": round(rb - ra, 4),
                    "n10": c_cnt,
                    "n01": b_cnt,
                    "p_raw": _exact_mc_p28(b_cnt, c_cnt),
                },
            ))
        for ck, rk in (
            ("H_R28_9_qwen7b_mlp_vs_postbc_smolvla_native_e18", "r28_H_R28_9_qwen7b_mlp_vs_postbc_smolvla_native_e18"),
            ("H_R28_10_qwen7b_mlp_vs_postbc_xvla_upright",      "r28_H_R28_10_qwen7b_mlp_vs_postbc_xvla_upright"),
        ):
            cv = d28b[ck]
            b_cnt, c_cnt = int(cv["b"]), int(cv["c"])
            ra, rb = float(cv["rate_b"]), float(cv["rate_a"])
            r28_fam.append((
                rk,
                {
                    "test": "McNemar-Exact",
                    "n": int(cv["n"]),
                    "rate_a": round(ra, 4),
                    "rate_b": round(rb, 4),
                    "diff": round(rb - ra, 4),
                    "n10": c_cnt,
                    "n01": b_cnt,
                    "p_raw": _exact_mc_p28(b_cnt, c_cnt),
                },
            ))

    # --- Family 30: PR30 Same-Room Non-Scene-Keyed Continual Learning (PR30-A) & Fixed-Scale 450M Causal Detachment (PR30-B) ---
    pr30a_p = REV / "r30_a_same_room" / "pr30_a_same_room_summary.json"
    pr30b_p = REV / "r30_b_fixed_scale" / "pr30_b_fixed_scale_summary.json"
    if pr30a_p.exists() and pr30b_p.exists():
        d30a = json.loads(pr30a_p.read_text())["contrasts"]
        d30b = json.loads(pr30b_p.read_text())["contrasts"]
        r30_fam = families.setdefault("prereg_r30_same_room_and_fixed_scale", [])

        def _exact_mc_p30(b_cnt: int, c_cnt: int) -> float:
            tot = b_cnt + c_cnt
            if tot == 0:
                return 1.0
            k_min = min(b_cnt, c_cnt)
            return float(min(1.0, 2.0 * sum(math.comb(tot, i) for i in range(k_min + 1)) * (0.5 ** tot)))

        cv1 = d30a["H_R30_1_multimodal_vs_vis_only_same_room_route120"]
        ra1 = int(cv1["vis_only_k"]) / int(cv1["n"])
        rb1 = int(cv1["mm_k"]) / int(cv1["n"])
        r30_fam.append((
            "r30_H_R30_1_multimodal_vs_vis_only_same_room_route120",
            {
                "test": "McNemar-Exact",
                "n": int(cv1["n"]),
                "rate_a": round(ra1, 4),
                "rate_b": round(rb1, 4),
                "diff": round(rb1 - ra1, 4),
                "n10": int(cv1["c"]),
                "n01": int(cv1["b"]),
                "p_raw": _exact_mc_p30(int(cv1["b"]), int(cv1["c"])),
            },
        ))
        for ck, rk in (
            ("H_R30_2_det_vs_mono_base60", "r30_H_R30_2_det_vs_mono_base60"),
            ("H_R30_3_det_vs_replay_same_room120", "r30_H_R30_3_det_vs_replay_same_room120"),
            ("H_R30_4_det_vs_replay_base60", "r30_H_R30_4_det_vs_replay_base60"),
            ("H_R30_5_det_vs_mono_same_room120", "r30_H_R30_5_det_vs_mono_same_room120"),
        ):
            cv = d30a[ck]
            b_cnt, c_cnt = int(cv["b"]), int(cv["c"])
            ra, rb = float(cv["rate_b"]), float(cv["rate_a"])
            r30_fam.append((
                rk,
                {
                    "test": "McNemar-Exact",
                    "n": int(cv["n"]),
                    "rate_a": round(ra, 4),
                    "rate_b": round(rb, 4),
                    "diff": round(rb - ra, 4),
                    "n10": c_cnt,
                    "n01": b_cnt,
                    "p_raw": _exact_mc_p30(b_cnt, c_cnt),
                },
            ))
        for ck, rk in (
            ("H_R30_6_det_vs_coupled_ref_on_vla_live60", "r30_H_R30_6_det_vs_coupled_ref_on_vla_live60"),
            ("H_R30_7_det_vs_coupled_lam10_live60", "r30_H_R30_7_det_vs_coupled_lam10_live60"),
            ("H_R30_10_det_vs_coupled_lam50_live60", "r30_H_R30_10_det_vs_coupled_lam50_live60"),
        ):
            cv = d30b[ck]
            b_cnt, c_cnt = int(cv["b"]), int(cv["c"])
            ra, rb = float(cv["rate_b"]), float(cv["rate_a"])
            r30_fam.append((
                rk,
                {
                    "test": "McNemar-Exact",
                    "n": int(cv["n"]),
                    "rate_a": round(ra, 4),
                    "rate_b": round(rb, 4),
                    "diff": round(rb - ra, 4),
                    "n10": c_cnt,
                    "n01": b_cnt,
                    "p_raw": _exact_mc_p30(b_cnt, c_cnt),
                },
            ))
        for ck, rk in (
            ("H_R30_8_det_vs_coupled_lam10_refusal", "r30_H_R30_8_det_vs_coupled_lam10_refusal_maj170"),
            ("H_R30_9_det_vs_coupled_lam02_refusal", "r30_H_R30_9_det_vs_coupled_lam02_refusal_maj170"),
        ):
            cv = d30b[ck]
            b_cnt, c_cnt = int(cv["maj_b"]), int(cv["maj_c"])
            n_m = int(cv["maj_n"])
            ra = int(cv["maj_k_b"]) / n_m
            rb = int(cv["maj_k_a"]) / n_m
            r30_fam.append((
                rk,
                {
                    "test": "McNemar-Exact",
                    "n": n_m,
                    "rate_a": round(ra, 4),
                    "rate_b": round(rb, 4),
                    "diff": round(rb - ra, 4),
                    "n10": c_cnt,
                    "n01": b_cnt,
                    "p_raw": _exact_mc_p30(b_cnt, c_cnt),
                },
            ))

    # ── Family 31: PR31 Matched-Capacity 8-Task Same-Room (PR31-A) & Matched-Scale 7.5B OpenVLA-7B + Latency (PR31-B) ──
    pr31a_p = REV / "r31_a_matched_cap_same_room" / "pr31_a_matched_cap_summary.json"
    pr31b_p = REV / "r31_b_openvla7b_latency" / "pr31_b_openvla7b_latency_summary.json"
    if pr31a_p.exists() or pr31b_p.exists():
        r31_fam = families.setdefault("prereg_r31_matched_cap_and_openvla7b", [])
        if pr31a_p.exists():
            d31a = json.loads(pr31a_p.read_text())["contrasts"]
            for ck, rk in (
                ("H_R31_1_det_vs_replay_matched_r64_same8", "r31_H_R31_1_det_vs_replay_matched_r64_same8"),
                ("H_R31_2_det_vs_replay_tuned_r64_same8", "r31_H_R31_2_det_vs_replay_tuned_r64_same8"),
                ("H_R31_3_det_vs_mono_matched_r64_same8", "r31_H_R31_3_det_vs_mono_matched_r64_same8"),
                ("H_R31_4_det_vs_replay_matched_r64_base", "r31_H_R31_4_det_vs_replay_matched_r64_base60"),
                ("H_R31_5_det_vs_replay_tuned_r64_base", "r31_H_R31_5_det_vs_replay_tuned_r64_base60"),
            ):
                cv = d31a[ck]
                b_cnt, c_cnt = int(cv["b"]), int(cv["c"])
                ra, rb = float(cv["rate_b"]), float(cv["rate_a"])
                r31_fam.append((
                    rk,
                    {
                        "test": "McNemar-Exact",
                        "n": int(cv["n"]),
                        "rate_a": round(ra, 4),
                        "rate_b": round(rb, 4),
                        "diff": round(rb - ra, 4),
                        "n10": c_cnt,
                        "n01": b_cnt,
                        "p_raw": float(cv["p_mcnemar"]),
                    },
                ))
        if pr31b_p.exists():
            d31b = json.loads(pr31b_p.read_text())["contrasts"]
            cv6 = d31b["H_R31_6_qwen7b_224_vs_openvla7b_refusal"]
            b_cnt, c_cnt = int(cv6["maj_b"]), int(cv6["maj_c"])
            n_m = int(cv6["maj_n"])
            ra, rb = int(cv6["maj_k_b"]) / n_m, int(cv6["maj_k_a"]) / n_m
            r31_fam.append((
                "r31_H_R31_6_qwen7b_224_vs_openvla7b_refusal_maj170",
                {
                    "test": "McNemar-Exact",
                    "n": n_m,
                    "rate_a": round(ra, 4),
                    "rate_b": round(rb, 4),
                    "diff": round(rb - ra, 4),
                    "n10": c_cnt,
                    "n01": b_cnt,
                    "p_raw": float(cv6["p_maj_mcnemar"]),
                },
            ))
            # Note (PR32 A4 housekeeping): pseudo-replicated single-GPU latency (H-R31-7)
            # is removed from the inferential Holm family and reported descriptively alongside OpenVLA-OFT.

    # ── Family 32: PR32 Live-Routed rsLoRA Continual Learning (PR32-A) & 3-Stage Cognitive Erosion / Matched-Scale RUA Preservation (PR32-B) ──
    pr32a_p = REV / "r32_a_routed_scaled_continual" / "pr32_a_routed_scaled_summary.json"
    pr32b_p = REV / "r32_b_cognitive_erosion" / "pr32_b_summary.json"
    if pr32a_p.exists() or pr32b_p.exists():
        r32_fam = families.setdefault("prereg_r32_routed_scaled_and_cognitive_erosion", [])
        if pr32a_p.exists():
            d32a = json.loads(pr32a_p.read_text())["contrasts"]
            for ck, rk in (
                ("H_R32_1_det_routed_vs_replay_rs_taskid_same8", "r32_H_R32_1_det_routed_vs_replay_rs_taskid_same8"),
                ("H_R32_2_det_routed_vs_replay_tuned_rs_taskid_same8", "r32_H_R32_2_det_routed_vs_replay_tuned_rs_taskid_same8"),
                ("H_R32_3_det_routed_vs_mono_rs_taskid_same8", "r32_H_R32_3_det_routed_vs_mono_rs_taskid_same8"),
                ("H_R32_4_det_routed_vs_replay_rs_taskid_base", "r32_H_R32_4_det_routed_vs_replay_rs_taskid_base60"),
                ("H_R32_5_det_routed_vs_replay_tuned_rs_taskid_base", "r32_H_R32_5_det_routed_vs_replay_tuned_rs_taskid_base60"),
            ):
                cv = d32a[ck]
                b_cnt, c_cnt = int(cv["b"]), int(cv["c"])
                ra, rb = float(cv["rate_b"]), float(cv["rate_a"])
                r32_fam.append((
                    rk,
                    {
                        "test": "McNemar-Exact",
                        "n": int(cv["n"]),
                        "rate_a": round(ra, 4),
                        "rate_b": round(rb, 4),
                        "diff": round(rb - ra, 4),
                        "n10": c_cnt,
                        "n01": b_cnt,
                        "p_raw": float(cv["p_mcnemar"]),
                    },
                ))
        if pr32b_p.exists():
            d32b_full = json.loads(pr32b_p.read_text())
            d32b = d32b_full["contrasts"]
            for ck, rk in (
                ("H_R32_6_prismatic_lora_vs_openvla_lora", "r32_H_R32_6_prismatic_lora_vs_openvla_lora_maj170"),
                ("H_R32_7_frozen_openvla_vs_lora_openvla", "r32_H_R32_7_frozen_openvla_vs_lora_openvla_maj170"),
                ("H_R32_9_frozen_prismatic_vs_openvla_libero", "r32_H_R32_9_frozen_prismatic_vs_openvla_libero_maj170"),
            ):
                cv = d32b[ck]
                b_cnt, c_cnt = int(cv["maj_b"]), int(cv["maj_c"])
                n_m = int(cv["maj_n"])
                ra, rb = int(cv["maj_k_b"]) / n_m, int(cv["maj_k_a"]) / n_m
                r32_fam.append((
                    rk,
                    {
                        "test": "McNemar-Exact",
                        "n": n_m,
                        "rate_a": round(ra, 4),
                        "rate_b": round(rb, 4),
                        "diff": round(rb - ra, 4),
                        "n10": c_cnt,
                        "n01": b_cnt,
                        "p_raw": float(cv["p_maj_mcnemar"]),
                    },
                ))
            for ck, rk in (
                ("H_R32_8_zeroshot_prismatic_vs_openvla_libero", "r32_H_R32_8_zeroshot_prismatic_vs_openvla_libero170"),
                ("zeroshot_fast_rua_4b_vs_openvla_libero", "r32_rua_zs_fast_rua_4b_vs_openvla_libero170"),
                ("zeroshot_fast_rua_9b_vs_openvla_libero", "r32_rua_zs_fast_rua_9b_vs_openvla_libero170"),
                ("zeroshot_neso_4b_vs_openvla_libero", "r32_rua_zs_neso_4b_vs_openvla_libero170"),
            ):
                if ck not in d32b:
                    continue
                cv = d32b[ck]
                b_cnt, c_cnt = int(cv["b"]), int(cv["c"])
                n_m = int(cv["n"])
                ra, rb = int(cv["k_b"]) / n_m, int(cv["k_a"]) / n_m
                r32_fam.append((
                    rk,
                    {
                        "test": "McNemar-Exact",
                        "n": n_m,
                        "rate_a": round(ra, 4),
                        "rate_b": round(rb, 4),
                        "diff": round(rb - ra, 4),
                        "n10": c_cnt,
                        "n01": b_cnt,
                        "p_raw": float(cv["p_mcnemar"]),
                    },
                ))
            if "live_motor_drop" in d32b_full:
                md = d32b_full["live_motor_drop"]
                n_m = int(md["n"])
                ra, rb = int(md["lora_k"]) / n_m, int(md["base_k"]) / n_m
                r32_fam.append((
                    "r32_H_R32_10_live_motor_drop_openvla_lora30",
                    {
                        "test": "McNemar-Exact",
                        "n": n_m,
                        "rate_a": round(ra, 4),
                        "rate_b": round(rb, 4),
                        "diff": round(rb - ra, 4),
                        "n10": int(md["c_lora_only"]),
                        "n01": int(md["b_base_only"]),
                        "p_raw": float(md["p_mcnemar_two_sided"]),
                    },
                ))

    # ── Family 33: PR33 Live 7.5B OpenVLA-7B OOD Audit (PR33-A) & Cognitive Control at the Edge L4 RUA vs L1/L3 (PR33-B) ──
    pr33a_p = REV / "r33_a_openvla7b_ood" / "pr33_a_summary.json"
    pr33b_p = REV / "r33_b_rua_edge_control" / "pr33_b_summary.json"
    if pr33a_p.exists() or pr33b_p.exists():
        r33_fam = families.setdefault("prereg_r33_openvla7b_ood_and_rua_edge_control", [])
        if pr33a_p.exists():
            d33a = json.loads(pr33a_p.read_text())["contrasts"]
            c1 = d33a["l1_canonical_vs_paraphrase_drop"]
            n1 = int(c1["n"])
            r33_fam.append((
                "r33_H_R33_1_l1_openvla7b_canon_vs_para30",
                {
                    "test": "McNemar-Exact",
                    "n": n1,
                    "rate_a": round(int(c1["par_k"]) / n1, 4),
                    "rate_b": round(int(c1["can_k"]) / n1, 4),
                    "diff": round((int(c1["can_k"]) - int(c1["par_k"])) / n1, 4),
                    "n10": int(c1["c_par_only"]),
                    "n01": int(c1["b_can_only"]),
                    "p_raw": float(c1["p_mcnemar_two_sided"]),
                },
            ))
            c2 = d33a["paraphrase"]
            n2 = int(c2["n"])
            r33_fam.append((
                "r33_H_R33_2_l3_vs_l1_openvla7b_para30",
                {
                    "test": "McNemar-Exact",
                    "n": n2,
                    "rate_a": round(int(c2["l1_k"]) / n2, 4),
                    "rate_b": round(int(c2["l3_k"]) / n2, 4),
                    "diff": round((int(c2["l3_k"]) - int(c2["l1_k"])) / n2, 4),
                    "n10": int(c2["c_l1_only"]),
                    "n01": int(c2["b_l3_only"]),
                    "p_raw": float(c2["p_mcnemar_two_sided"]),
                },
            ))
            # H-R33-3: Exact paired negation + deleted_impossible (N=58)
            a1_p = REV / "r33_a_openvla7b_ood" / "pr33_a__l1_openvla7b_direct.json"
            a2_p = REV / "r33_a_openvla7b_ood" / "pr33_a__l3_qwen7b_routed_openvla7b.json"
            if a1_p.exists() and a2_p.exists():
                e1 = {(e["cond"], e["tid"], e["start_idx"]): int(e["correct"]) for e in json.loads(a1_p.read_text())["episodes"] if e["cond"] in ("negation", "deleted_impossible")}
                e2 = {(e["cond"], e["tid"], e["start_idx"]): int(e["correct"]) for e in json.loads(a2_p.read_text())["episodes"] if e["cond"] in ("negation", "deleted_impossible")}
                ks58 = sorted(e1)
                n3 = len(ks58)
                k1_3 = sum(e1[k] for k in ks58)
                k2_3 = sum(e2[k] for k in ks58)
                b3 = sum(1 for k in ks58 if e2[k] == 1 and e1[k] == 0)
                c3 = sum(1 for k in ks58 if e2[k] == 0 and e1[k] == 1)
                def _exact_mc_p33(b_: int, c_: int) -> float:
                    nn = b_ + c_
                    if nn == 0:
                        return 1.0
                    mm = min(b_, c_)
                    return min(1.0, 2.0 * sum(math.comb(nn, i) for i in range(mm + 1)) / (2 ** nn))
                r33_fam.append((
                    "r33_H_R33_3_l3_vs_l1_openvla7b_neg_del58",
                    {
                        "test": "McNemar-Exact",
                        "n": n3,
                        "rate_a": round(k1_3 / n3, 4),
                        "rate_b": round(k2_3 / n3, 4),
                        "diff": round((k2_3 - k1_3) / n3, 4),
                        "n10": c3,
                        "n01": b3,
                        "p_raw": _exact_mc_p33(b3, c3),
                    },
                ))
        if pr33b_p.exists():
            d33b = json.loads(pr33b_p.read_text())
            s1p = d33b["study1_edge_perturbation"]["perturbed"]
            r33_fam.append((
                "r33_H_R33_4_l4_edge_vs_l3_reset_perturb30",
                {
                    "test": "McNemar-Exact",
                    "n": int(s1p["n"]),
                    "rate_a": round(int(s1p["l3_k"]) / int(s1p["n"]), 4),
                    "rate_b": round(int(s1p["l4_k"]) / int(s1p["n"]), 4),
                    "diff": round((int(s1p["l4_k"]) - int(s1p["l3_k"])) / int(s1p["n"]), 4),
                    "n10": int(s1p["c_l3_only"]),
                    "n01": int(s1p["b_l4_only"]),
                    "p_raw": float(s1p["p_mcnemar_two_sided"]),
                },
            ))
            s1i = d33b["study1_edge_perturbation"]["intact_control"]
            r33_fam.append((
                "r33_H_R33_5_l4_edge_vs_l3_reset_intact30",
                {
                    "test": "McNemar-Exact",
                    "n": int(s1i["n"]),
                    "rate_a": round(int(s1i["l3_k"]) / int(s1i["n"]), 4),
                    "rate_b": round(int(s1i["l4_k"]) / int(s1i["n"]), 4),
                    "diff": round((int(s1i["l4_k"]) - int(s1i["l3_k"])) / int(s1i["n"]), 4),
                    "n10": int(s1i["c_l3_only"]),
                    "n01": int(s1i["b_l4_only"]),
                    "p_raw": float(s1i["p_mcnemar_two_sided"]),
                },
            ))
            s2 = d33b["study2_zero_shot_recomb"]
            # Restore registered H-R33-6 & H-R33-7 to the registered arm (l4_sensor_only_rua_7b, 0/30, FAILED);
            # record Amendment-5's tool-grounded arm (16/30) strictly as post-hoc exploratory.
            for ck, rk in (
                ("contrast_l4_sensor_only_rua_7b_vs_l1_openvla7b_direct", "r33_H_R33_6_registered_raw_vlm_prehalt_vs_l1_recomb30"),
                ("contrast_l4_sensor_only_rua_7b_vs_l1_openvla7b_direct", "r33_H_R33_7_registered_raw_vlm_prehalt_vs_l3_recomb30"),
                ("contrast_l4_rua_7b_tool_grounded_vs_l1_openvla7b_direct", "r33_posthoc_l4_tool_vs_l1_recomb30"),
            ):
                if ck not in s2:
                    continue
                cv = s2[ck]
                nn = int(cv["n"])
                r33_fam.append((
                    rk,
                    {
                        "test": "McNemar-Exact",
                        "n": nn,
                        "rate_a": round(int(cv["base_k"]) / nn, 4),
                        "rate_b": round(int(cv["l4_k"]) / nn, 4),
                        "diff": round((int(cv["l4_k"]) - int(cv["base_k"])) / nn, 4),
                        "n10": int(cv["c_base_only"]),
                        "n01": int(cv["b_l4_only"]),
                        "p_raw": float(cv["p_mcnemar_two_sided"]),
                    },
                ))

    # ── Family 34: PR34 Continuous-Head OpenVLA-OFT Audit, Live 4B RUAs, Occlusion-Aware Edge, 4-Axis Embodied Cognition, & O-LoRA ──
    pr34a_p = REV / "r34_a_openvla_oft_audit" / "pr34_a_summary.json"
    pr34b_p = REV / "r34_b_rua4b_and_occlusion_edge" / "pr34_b_summary.json"
    pr34c_p = REV / "r34_c_embodied_cognition" / "pr34_c_summary.json"
    pr34d_p = REV / "r34_d_olora_continual" / "pr34_d_summary.json"
    if any(p.exists() for p in (pr34a_p, pr34b_p, pr34c_p, pr34d_p)):
        r34_fam = families.setdefault("prereg_r34_rua_thesis_seal", [])

        def _add_r34_mc(name: str, cv: Dict[str, Any]) -> None:
            nn = int(cv["n"])
            ra = int(cv["b_k"]) / nn
            rb = int(cv["a_k"]) / nn
            r34_fam.append((
                name,
                {
                    "test": "McNemar-Exact",
                    "n": nn,
                    "rate_a": round(ra, 4),
                    "rate_b": round(rb, 4),
                    "diff": round(rb - ra, 4),
                    "n10": int(cv["c_b_only"]),
                    "n01": int(cv["b_a_only"]),
                    "p_raw": float(cv["p_mcnemar_two_sided"]),
                },
            ))

        if pr34a_p.exists():
            d34a = json.loads(pr34a_p.read_text())
            _add_r34_mc("r34_H_R34_1_prismatic_vs_oft_lora_maj170", d34a["cognitive_oft"]["H_R34_1_prismatic_vs_oft_lora"])
            _add_r34_mc("r34_H_R34_2_oft_lora_vs_oft_frozen_maj170", d34a["cognitive_oft"]["H_R34_2_oft_lora_vs_oft_frozen"])
            _add_r34_mc("r34_H_R34_3_oft_live_canon_vs_para30", d34a["live_ood122"]["H_R34_3_oft_canon_vs_para"])
            _add_r34_mc("r34_H_R34_4_l4_7b_vs_oft_recomb30", d34a["live_recomb30"]["H_R34_4_l4_7b_vs_oft_recomb"])
        if pr34b_p.exists():
            d34b = json.loads(pr34b_p.read_text())
            _add_r34_mc("r34_H_R34_5_fast_rua_4b_vs_oft_recomb30", d34b["study1_4b_ruas"]["fast_rua_4b"]["vs_openvla_oft_7b"])
            _add_r34_mc("r34_H_R34_6_neso_4b_vs_l1_l3_openvla7b_recomb30", d34b["study1_4b_ruas"]["neso_4b"]["vs_l1_l3_openvla7b"])
            _add_r34_mc("r34_H_R34_7_occ_aware_l4_vs_l3_perturb30", d34b["study2_occlusion_aware_edge"]["H_R34_7_occ_vs_l3_perturb"])
            _add_r34_mc("r34_H_R34_8_occ_aware_l4_vs_naive_l4_intact30", d34b["study2_occlusion_aware_edge"]["H_R34_8_occ_vs_naive_l4_intact"])
        if pr34c_p.exists():
            d34c = json.loads(pr34c_p.read_text())["contrasts"]
            _add_r34_mc("r34_H_R34_9_fast_rua_4b_vs_oft_embodied_cv680", d34c["H_R34_9_fast_rua_4b_vs_oft_cv680"])
            _add_r34_mc("r34_H_R34_10_prismatic_vs_oft_embodied_cv680", d34c["H_R34_10_prismatic_vs_oft_cv680"])
        if pr34d_p.exists():
            d34d = json.loads(pr34d_p.read_text()).get("contrasts", {})
            if "H_R34_11_l4_vs_olora_same8" in d34d:
                _add_r34_mc("r34_H_R34_11_l4_skills_vs_olora_same8", d34d["H_R34_11_l4_vs_olora_same8"])
            if "H_R34_12_l4_vs_olora_replay_same8" in d34d:
                _add_r34_mc("r34_H_R34_12_l4_skills_vs_olora_replay_same8", d34d["H_R34_12_l4_vs_olora_replay_same8"])

    # ── Family 35: PR35 Unconfounded Same-Family Cognition (Qwen3.5 Bases + VCS_340 + Bidir OFT), Grounded Referring RUAs, Fair L3b+GDINO, & Fixed O-LoRA ──
    pr35a_p = REV / "r35_a_unconfounded_cognition" / "pr35_a_summary.json"
    pr35b_p = REV / "r35_b_grounded_rua_and_fair_l3b" / "pr35_b_summary.json"
    pr35c_p = REV / "r35_c_olora_fixed" / "pr35_c_summary.json"
    if any(p.exists() for p in (pr35a_p, pr35b_p, pr35c_p)):
        r35_fam = families.setdefault("prereg_r35_unconfounded_cognition_and_grounded_rua", [])

        def _add_r35_mc(name: str, ka: int, kb: int, nn: int, b_: int, c_: int, p_: float) -> None:
            ra, rb = kb / nn, ka / nn
            r35_fam.append((
                name,
                {
                    "test": "McNemar-Exact",
                    "n": nn,
                    "rate_a": round(ra, 4),
                    "rate_b": round(rb, 4),
                    "diff": round(rb - ra, 4),
                    "n10": int(c_),
                    "n01": int(b_),
                    "p_raw": float(p_),
                },
            ))

        if pr35a_p.exists():
            c35a = json.loads(pr35a_p.read_text()).get("contrasts", {})
            for ck, rk in (
                ("H_R35_1_prismatic_vs_oft_bidir_vcs340", "r35_H_R35_1_prismatic_vs_oft_bidir_vcs340"),
                ("H_R35_2_fast_rua_4b_vs_base_qwen35_4b_vcs340", "r35_H_R35_2_fast_rua_4b_vs_base_qwen35_4b_vcs340"),
                ("H_R35_3_fast_rua_4b_vs_oft_bidir_vcs340", "r35_H_R35_3_fast_rua_4b_vs_oft_bidir_vcs340"),
            ):
                if ck in c35a:
                    cv = c35a[ck]
                    _add_r35_mc(rk, int(cv["k_a"]), int(cv["k_b"]), int(cv["n"]), int(cv["b"]), int(cv["c"]), float(cv["p_mcnemar"]))
            if "H_R35_4_oft_bidir_live_canon_vs_para30" in c35a:
                cv = c35a["H_R35_4_oft_bidir_live_canon_vs_para30"]
                _add_r35_mc("r35_H_R35_4_oft_bidir_live_canon_vs_para30", int(cv["canon_k"]), int(cv["para_k"]), int(cv["n"]), int(cv["b"]), int(cv["c"]), float(cv["p_mcnemar"]))
        if pr35b_p.exists():
            c35b = json.loads(pr35b_p.read_text()).get("contrasts", {})
            for ck, rk in (
                ("H_R35_5_l3_vs_l1_indist_ref30", "r35_H_R35_5_l3_vs_l1_indist_ref30"),
                ("H_R35_6_fast_rua_4b_vs_regex_ref60", "r35_H_R35_6_fast_rua_4b_vs_regex_ref60"),
                ("H_R35_7_fast_rua_4b_vs_l3_recomb_ref30", "r35_H_R35_7_fast_rua_4b_vs_l3_recomb_ref30"),
                ("H_R35_8_neso_4b_vs_regex_ref60", "r35_H_R35_8_neso_4b_vs_regex_ref60"),
                ("H_R35_9_l3b_gdino_vs_l3a_perturb30", "r35_H_R35_9_l3b_gdino_vs_l3a_perturb30"),
                ("H_R35_10_l4_fast_rua_4b_vlm_vs_l3a_perturb30", "r35_H_R35_10_l4_fast_rua_4b_vlm_vs_l3a_perturb30"),
            ):
                if ck in c35b:
                    cv = c35b[ck]
                    _add_r35_mc(rk, int(cv["k_a"]), int(cv["k_b"]), int(cv["n"]), int(cv["b"]), int(cv["c"]), float(cv["p_mcnemar"]))
        if pr35c_p.exists():
            c35c = json.loads(pr35c_p.read_text()).get("contrasts", {})
            for ck, rk in (
                ("H_R35_11_l4_skills_vs_olora_fixed_0rep", "r35_H_R35_11_l4_skills_vs_olora_fixed_0rep"),
                ("H_R35_12_l4_skills_vs_olora_fixed_replay", "r35_H_R35_12_l4_skills_vs_olora_fixed_replay"),
            ):
                if ck in c35c:
                    cv = c35c[ck]
                    _add_r35_mc(rk, int(cv["det_k"]), int(cv["olora_k"]), int(cv["n"]), int(cv["b"]), int(cv["c"]), float(cv["p_mcnemar"]))

    # ── Family 36: PR36 Same-Base Qwen3.5-4B Causal Coupling-vs-Objective + KI, De-Biased Referring & Clean L3b Edge, Scale=1.0 O-LoRA + EWC ──
    pr36a_p = REV / "r36_a_causal_coupling" / "pr36_a_summary.json"
    pr36b_p = REV / "r36_b_debiased_referring_and_l3b_edge" / "pr36_b_summary.json"
    pr36c_p = REV / "r36_c_olora_s1_and_ewc" / "pr36_c_summary.json"
    if any(p.exists() for p in (pr36a_p, pr36b_p, pr36c_p)):
        r36_fam = families.setdefault("prereg_r36_causal_coupling_referring_and_ewc", [])

        def _add_r36_mc(name: str, ka: int, kb: int, nn: int, b_: int, c_: int, p_: float) -> None:
            ra, rb = kb / nn, ka / nn
            r36_fam.append((
                name,
                {
                    "test": "McNemar-Exact",
                    "n": nn,
                    "rate_a": round(ra, 4),
                    "rate_b": round(rb, 4),
                    "diff": round(rb - ra, 4),
                    "n10": int(c_),
                    "n01": int(b_),
                    "p_raw": float(p_),
                },
            ))

        if pr36a_p.exists():
            c36a = json.loads(pr36a_p.read_text()).get("contrasts", {})
            for ck, rk in (
                ("H_R36_1_samebase_l4_tool_vs_l1_acttok_zs", "r36_H_R36_1_samebase_l4_tool_vs_l1_acttok_zs"),
                ("H_R36_2_samebase_l4_tool_vs_l1_cont_cv", "r36_H_R36_2_samebase_l4_tool_vs_l1_cont_cv"),
                ("H_R36_3_samebase_l4_tool_vs_l1_cont_zs", "r36_H_R36_3_samebase_l4_tool_vs_l1_cont_zs"),
                ("H_R36_4_samebase_base_vs_l1_cont_50vqa_cv", "r36_H_R36_4_samebase_base_vs_l1_cont_50vqa_cv"),
                ("H_R36_5_samebase_l4_tool_vs_base_cv", "r36_H_R36_5_samebase_l4_tool_vs_base_cv"),
                ("H_R36_6_ext_prismatic_vs_oft_bidir_rel680_cv", "r36_H_R36_6_ext_prismatic_vs_oft_bidir_rel680_cv"),
                ("H_R36_7_ext_fast_rua_4b_vs_base_rel680_cv", "r36_H_R36_7_ext_fast_rua_4b_vs_base_rel680_cv"),
                ("H_R36_8_ext_fast_rua_4b_vs_oft_bidir_rel680_cv", "r36_H_R36_8_ext_fast_rua_4b_vs_oft_bidir_rel680_cv"),
            ):
                if ck in c36a:
                    cv = c36a[ck]
                    _add_r36_mc(rk, int(cv["k_a"]), int(cv["k_b"]), int(cv["n"]), int(cv["b"]), int(cv["c"]), float(cv["p_mcnemar"]))
        if pr36b_p.exists():
            c36b = json.loads(pr36b_p.read_text()).get("contrasts", {})
            for ck, rk in (
                ("H_R36_9_unblocked_l3_vs_l1_indist_ref30", "r36_H_R36_9_unblocked_l3_vs_l1_indist_ref30"),
                ("H_R36_10_qwen7b_vs_fair_rule_parse60", "r36_H_R36_10_qwen7b_vs_fair_rule_parse60"),
                ("H_R36_11_fast_rua_4b_vs_fair_rule_parse60", "r36_H_R36_11_fast_rua_4b_vs_fair_rule_parse60"),
                ("H_R36_12_l4_qwen7b_vs_unblocked_l3_recomb30", "r36_H_R36_12_l4_qwen7b_vs_unblocked_l3_recomb30"),
                ("H_R36_13_l4_fast_rua_4b_vs_unblocked_l3_recomb30", "r36_H_R36_13_l4_fast_rua_4b_vs_unblocked_l3_recomb30"),
                ("H_R36_14_l3b_gdino_vs_l3a_true_post40_30", "r36_H_R36_14_l3b_gdino_vs_l3a_true_post40_30"),
                ("H_R36_15_l3b_4b_vlm_vs_l3a_true_post40_30", "r36_H_R36_15_l3b_4b_vlm_vs_l3a_true_post40_30"),
            ):
                if ck in c36b:
                    cv = c36b[ck]
                    _add_r36_mc(rk, int(cv["k_a"]), int(cv["k_b"]), int(cv["n"]), int(cv["b"]), int(cv["c"]), float(cv["p_mcnemar"]))
        if pr36c_p.exists():
            c36c = json.loads(pr36c_p.read_text()).get("contrasts", {})
            for ck, rk in (
                ("H_R36_16_l4_skills_vs_olora_s1_0rep", "r36_H_R36_16_l4_skills_vs_olora_s1_0rep"),
                ("H_R36_17_l4_skills_vs_olora_s1_replay", "r36_H_R36_17_l4_skills_vs_olora_s1_replay"),
                ("H_R36_18_l4_skills_vs_ewc_0rep", "r36_H_R36_18_l4_skills_vs_ewc_0rep"),
                ("H_R36_19_l4_skills_vs_ewc_replay", "r36_H_R36_19_l4_skills_vs_ewc_replay"),
            ):
                if ck in c36c:
                    cv = c36c[ck]
                    _add_r36_mc(rk, int(cv["det_k"]), int(cv["comp_k"]), int(cv["n"]), int(cv["b"]), int(cv["c"]), float(cv["p_mcnemar"]))

    # ── Family 37: PR37 3-Seed Validated Causal Coupling (PR37-A) + Moderate-Lambda O-LoRA (PR37-C) ──
    pr37a_p = REV / "r37_a_real_causal_coupling" / "pr37_a_summary.json"
    pr37c_p = REV / "r37_c_olora_moderate_and_t55" / "pr37_c_summary.json"
    if pr37a_p.exists() or pr37c_p.exists():
        r37_fam = families.setdefault("prereg_r37_validated_causal_and_moderate_olora", [])

        def _add_r37_mc(fam_list, name: str, ka: int, kb: int, nn: int, b_: int, c_: int, p_: float) -> None:
            ra, rb = kb / nn, ka / nn
            fam_list.append((
                name,
                {
                    "test": "McNemar-Exact",
                    "n": nn,
                    "rate_a": round(ra, 4),
                    "rate_b": round(rb, 4),
                    "diff": round(rb - ra, 4),
                    "n10": int(c_),
                    "n01": int(b_),
                    "p_raw": float(p_),
                },
            ))

        if pr37a_p.exists():
            c37a = json.loads(pr37a_p.read_text()).get("contrasts", {})
            for ck, rk in (
                ("H_R37_1_ki_real_vs_l1_50vqa_cv", "r37_H_R37_1_ki_real_vs_l1_50vqa_cv"),
                ("H_R37_2_ki_real_vs_l1_50vqa_zs", "r37_H_R37_2_ki_real_vs_l1_50vqa_zs"),
                ("H_R37_3_l4_tool_vs_l1_cont_0vqa_cv", "r37_H_R37_3_l4_tool_vs_l1_cont_0vqa_cv"),
                ("H_R37_4_l4_tool_vs_l1_cont_0vqa_zs", "r37_H_R37_4_l4_tool_vs_l1_cont_0vqa_zs"),
                ("H_R37_5_l4_tool_vs_l1_acttok_zs", "r37_H_R37_5_l4_tool_vs_l1_acttok_zs"),
                ("H_R37_6_l4_tool_vs_l1_acttok_cv", "r37_H_R37_6_l4_tool_vs_l1_acttok_cv"),
                ("H_R37_7_l4_tool_vs_base_cv", "r37_H_R37_7_l4_tool_vs_base_cv"),
                ("H_R37_8_ki_real_vs_base_cv", "r37_H_R37_8_ki_real_vs_base_cv"),
                ("H_R37_9_base_vs_l1_50vqa_cv", "r37_H_R37_9_base_vs_l1_50vqa_cv"),
            ):
                if ck in c37a:
                    cv = c37a[ck]
                    _add_r37_mc(r37_fam, rk, int(cv["k_a"]), int(cv["k_b"]), int(cv["n"]), int(cv["b"]), int(cv["c"]), float(cv["p_mcnemar"]))
            if "H_R37_10_motor_ki_real_vs_l1_50vqa_l1" in c37a:
                cv = c37a["H_R37_10_motor_ki_real_vs_l1_50vqa_l1"]
                r37_fam.append((
                    "r37_H_R37_10_motor_ki_real_vs_l1_50vqa_l1",
                    {
                        "test": "Perm-20k-Paired-L1",
                        "n": int(cv["n"]),
                        "rate_a": float(cv["mean_l1_50vqa"]),
                        "rate_b": float(cv["mean_ki"]),
                        "diff": round(float(cv["mean_ki"]) - float(cv["mean_l1_50vqa"]), 4),
                        "p_raw": float(cv["p_perm"]),
                    },
                ))
        if pr37c_p.exists():
            c37c = json.loads(pr37c_p.read_text()).get("contrasts", {})
            for ck, rk in (
                ("H_R37_11_l4_skills_vs_olora_s1_mod_0rep", "r37_H_R37_11_l4_skills_vs_olora_s1_mod_0rep"),
                ("H_R37_12_l4_skills_vs_olora_s1_mod_replay", "r37_H_R37_12_l4_skills_vs_olora_s1_mod_replay"),
            ):
                if ck in c37c:
                    cv = c37c[ck]
                    _add_r37_mc(r37_fam, rk, int(cv["det_k"]), int(cv["comp_k"]), int(cv["n"]), int(cv["b"]), int(cv["c"]), float(cv["p_mcnemar"]))

    # ── Family 38: PR37-A2 Amendment #11 Clean VLA/KI-Faithful Action Head + Non-Binary Semantic Co-Training ──
    pr37a2_p = REV / "r37_a2_clean_ki_factorial" / "pr37_a2_summary.json"
    if pr37a2_p.exists():
        r37a2_fam = families.setdefault("prereg_r37_a2_clean_ki_factorial", [])
        c37a2 = json.loads(pr37a2_p.read_text()).get("contrasts", {})
        for ck, rk in (
            ("H_R37A2_1_ki_real_vs_l1_50sem_cv", "r37a2_H_R37A2_1_ki_real_vs_l1_50sem_cv"),
            ("H_R37A2_2_ki_real_vs_l1_50sem_zs", "r37a2_H_R37A2_2_ki_real_vs_l1_50sem_zs"),
            ("H_R37A2_3_l4_tool_vs_l1_cont_0vqa_cv", "r37a2_H_R37A2_3_l4_tool_vs_l1_cont_0vqa_cv"),
            ("H_R37A2_4_l4_tool_vs_l1_cont_0vqa_zs", "r37a2_H_R37A2_4_l4_tool_vs_l1_cont_0vqa_zs"),
            ("H_R37A2_5_l4_tool_vs_l1_acttok_zs", "r37a2_H_R37A2_5_l4_tool_vs_l1_acttok_zs"),
            ("H_R37A2_6_l4_tool_vs_l1_acttok_cv", "r37a2_H_R37A2_6_l4_tool_vs_l1_acttok_cv"),
            ("H_R37A2_7_l4_tool_vs_base_cv", "r37a2_H_R37A2_7_l4_tool_vs_base_cv"),
            ("H_R37A2_8_ki_real_vs_base_cv", "r37a2_H_R37A2_8_ki_real_vs_base_cv"),
            ("H_R37A2_9_base_vs_l1_50sem_cv", "r37a2_H_R37A2_9_base_vs_l1_50sem_cv"),
        ):
            if ck in c37a2:
                cv = c37a2[ck]
                ra, rb = int(cv["k_b"]) / int(cv["n"]), int(cv["k_a"]) / int(cv["n"])
                r37a2_fam.append((
                    rk,
                    {
                        "test": "McNemar-Exact",
                        "n": int(cv["n"]),
                        "rate_a": round(ra, 4),
                        "rate_b": round(rb, 4),
                        "diff": round(rb - ra, 4),
                        "n10": int(cv["c"]),
                        "n01": int(cv["b"]),
                        "p_raw": float(cv["p_mcnemar"]),
                    },
                ))
        if "H_R37A2_10_motor_ki_real_vs_l1_50sem_l1" in c37a2:
            cv = c37a2["H_R37A2_10_motor_ki_real_vs_l1_50sem_l1"]
            r37a2_fam.append((
                "r37a2_H_R37A2_10_motor_ki_real_vs_l1_50sem_l1",
                {
                    "test": "Perm-20k-Paired-L1",
                    "n": int(cv["n"]),
                    "rate_a": float(cv["mean_l1_50sem"]),
                    "rate_b": float(cv["mean_ki"]),
                    "diff": round(float(cv["mean_ki"]) - float(cv["mean_l1_50sem"]), 4),
                    "p_raw": float(cv["p_perm"]),
                },
            ))

    # ── Family 39: PR38-A Clean Vision-Only Closed-Loop LR x Coupling Factorial on Qwen3.5-4B ──
    pr38a_p = REV / "r38_a_vision_closedloop_factorial" / "pr38_a_summary.json"
    if pr38a_p.exists():
        r38a_fam = families.setdefault("prereg_r38_a_vision_closedloop_factorial", [])
        c38a = json.loads(pr38a_p.read_text()).get("contrasts", {})
        for ck, rk in (
            ("H_R38A_1_tool_vs_l1_0sem_cv_3e4", "r38a_H_R38A_1_tool_vs_l1_0sem_cv_3e4"),
            ("H_R38A_2_tool_vs_l1_0sem_zs_3e4", "r38a_H_R38A_2_tool_vs_l1_0sem_zs_3e4"),
            ("H_R38A_3_ki_vs_l1_50sem_cv_3e4", "r38a_H_R38A_3_ki_vs_l1_50sem_cv_3e4"),
            ("H_R38A_4_ki_vs_l1_50sem_zs_3e4", "r38a_H_R38A_4_ki_vs_l1_50sem_zs_3e4"),
            ("H_R38A_5_tool_vs_l1_0sem_cv_1e4", "r38a_H_R38A_5_tool_vs_l1_0sem_cv_1e4"),
            ("H_R38A_6_tool_vs_l1_0sem_zs_1e4", "r38a_H_R38A_6_tool_vs_l1_0sem_zs_1e4"),
            ("H_R38A_7_ki_vs_l1_50sem_cv_1e4", "r38a_H_R38A_7_ki_vs_l1_50sem_cv_1e4"),
            ("H_R38A_8_ki_vs_l1_50sem_zs_1e4", "r38a_H_R38A_8_ki_vs_l1_50sem_zs_1e4"),
        ):
            if ck in c38a:
                cv = c38a[ck]
                ra, rb = float(cv["b_rate"]), float(cv["a_rate"])
                r38a_fam.append((
                    rk,
                    {
                        "test": "McNemar-Exact",
                        "n": int(cv["n_pooled"]),
                        "rate_a": round(ra, 4),
                        "rate_b": round(rb, 4),
                        "diff": round(rb - ra, 4),
                        "n10": int(cv["c"]),
                        "n01": int(cv["b"]),
                        "p_raw": float(cv["p_mcnemar"]),
                    },
                ))
        for ck, rk in (
            ("H_R38A_9_ki_vs_base_cv_3e4", "r38a_H_R38A_9_ki_vs_base_cv_3e4"),
            ("H_R38A_10_tool_vs_base_cv_3e4", "r38a_H_R38A_10_tool_vs_base_cv_3e4"),
        ):
            if ck in c38a:
                cv = c38a[ck]
                ra, rb = float(cv["base_rate"]), float(cv["a_rate"])
                r38a_fam.append((
                    rk,
                    {
                        "test": "McNemar-Exact",
                        "n": int(cv["n_pooled"]),
                        "rate_a": round(ra, 4),
                        "rate_b": round(rb, 4),
                        "diff": round(rb - ra, 4),
                        "n10": int(cv["c"]),
                        "n01": int(cv["b"]),
                        "p_raw": float(cv["p_mcnemar_2s"]),
                    },
                ))
        if "H_R38A_11_cl_real_vs_blank" in c38a:
            cv = c38a["H_R38A_11_cl_real_vs_blank"]
            r38a_fam.append((
                "r38a_H_R38A_11_cl_real_vs_blank",
                {
                    "test": "Fisher-Exact",
                    "n": int(cv["real_n"]) + int(cv["blank_n"]),
                    "rate_a": float(cv["blank_sr"]),
                    "rate_b": float(cv["real_sr"]),
                    "diff": round(float(cv["real_sr"]) - float(cv["blank_sr"]), 4),
                    "p_raw": float(cv["p_fisher"]),
                },
            ))
        if "H_R38A_12_cl_l1_50sem_vs_ki_parity" in c38a:
            cv = c38a["H_R38A_12_cl_l1_50sem_vs_ki_parity"]
            r38a_fam.append((
                "r38a_H_R38A_12_cl_l1_50sem_vs_ki_parity",
                {
                    "test": "McNemar-Exact",
                    "n": int(cv["n"]),
                    "rate_a": float(cv["ki_sr"]),
                    "rate_b": float(cv["l1_sr"]),
                    "diff": round(float(cv["l1_sr"]) - float(cv["ki_sr"]), 4),
                    "n10": int(cv["c"]),
                    "n01": int(cv["b"]),
                    "p_raw": float(cv["p_mcnemar_2s"]),
                },
            ))

    # ── Family 40: PR38-B Powered 12-Skill 3-Room Shared-Room Continual Isolation ──
    pr38b_p = REV / "r38_b_12skill_continual" / "pr38_b_summary.json"
    if pr38b_p.exists():
        r38b_fam = families.setdefault("prereg_r38_b_12skill_continual", [])
        c38b = json.loads(pr38b_p.read_text()).get("contrasts", {})
        for ck, rk in (
            ("H_R38B_1_l4_vs_mono_same12", "r38b_H_R38B_1_l4_vs_mono_same12"),
            ("H_R38B_2_l4_vs_rep1x_same12", "r38b_H_R38B_2_l4_vs_rep1x_same12"),
            ("H_R38B_3_l4_vs_rep3x_same12", "r38b_H_R38B_3_l4_vs_rep3x_same12"),
            ("H_R38B_4_l4_vs_mono_base", "r38b_H_R38B_4_l4_vs_mono_base"),
            ("H_R38B_5_l4_vs_rep1x_base", "r38b_H_R38B_5_l4_vs_rep1x_base"),
            ("H_R38B_6_l4_vs_rep3x_base", "r38b_H_R38B_6_l4_vs_rep3x_base"),
        ):
            if ck in c38b:
                cv = c38b[ck]
                ra, rb = float(cv["b_sr"]), float(cv["a_sr"])
                r38b_fam.append((
                    rk,
                    {
                        "test": "McNemar-Exact",
                        "n": int(cv["n"]),
                        "rate_a": round(ra, 4),
                        "rate_b": round(rb, 4),
                        "diff": round(rb - ra, 4),
                        "n10": int(cv["c"]),
                        "n01": int(cv["b"]),
                        "p_raw": float(cv["p_mcnemar_1s"]),
                    },
                ))

    # ── Family 41: PR38-C Powered Non-Privileged RGB-Only Decoupled Combination (Hybrid L4) ──
    pr38c_p = REV / "r38_c_nonpriv_hybrid_l4" / "pr38_c_summary.json"
    if pr38c_p.exists():
        r38c_fam = families.setdefault("prereg_r38_c_nonpriv_hybrid_l4", [])
        c38c = json.loads(pr38c_p.read_text()).get("contrasts", {})
        for ck, rk in (
            ("H_R38C_1_tools_rgb_vs_l3_recomb", "r38c_H_R38C_1_tools_rgb_vs_l3_recomb"),
            ("H_R38C_2_hybrid_rgb_vs_l3_recomb", "r38c_H_R38C_2_hybrid_rgb_vs_l3_recomb"),
            ("H_R38C_3_hybrid_rgb_vs_l3_total", "r38c_H_R38C_3_hybrid_rgb_vs_l3_total"),
            ("H_R38C_4_hybrid_rgb_vs_tools_id", "r38c_H_R38C_4_hybrid_rgb_vs_tools_id"),
            ("H_R38C_5_hybrid_rgb_vs_l1_total", "r38c_H_R38C_5_hybrid_rgb_vs_l1_total"),
            ("H_R38C_6_tools_rgb_vs_rgbd_recomb", "r38c_H_R38C_6_tools_rgb_vs_rgbd_recomb"),
        ):
            if ck in c38c:
                cv = c38c[ck]
                ra, rb = float(cv["b_sr"]), float(cv["a_sr"])
                r38c_fam.append((
                    rk,
                    {
                        "test": "McNemar-Exact",
                        "n": int(cv["n"]),
                        "rate_a": round(ra, 4),
                        "rate_b": round(rb, 4),
                        "diff": round(rb - ra, 4),
                        "n10": int(cv["c"]),
                        "n01": int(cv["b"]),
                        "p_raw": float(cv["p_mcnemar"]),
                    },
                ))

    # ── Family 42: PR39-A Frozen-Merger Vision-Only Closed-Loop Coupling + Faithful L2-KI ──
    pr39a_p = REV / "r39_a_frozen_merger_and_faithful_ki" / "pr39_a_summary.json"
    if pr39a_p.exists():
        r39a_fam = families.setdefault("prereg_r39_a_frozen_merger_and_faithful_ki", [])
        c39a = json.loads(pr39a_p.read_text()).get("contrasts", {})
        for ck, rk in (
            ("H_R39A_1_l4_vs_l1_0sem_cv_1e4", "r39a_H_R39A_1_l4_vs_l1_0sem_cv_1e4"),
            ("H_R39A_2_l4_vs_l1_0sem_zs_1e4", "r39a_H_R39A_2_l4_vs_l1_0sem_zs_1e4"),
            ("H_R39A_3_l4_vs_l1_50sem_cv_1e4", "r39a_H_R39A_3_l4_vs_l1_50sem_cv_1e4"),
            ("H_R39A_4_l4_vs_l1_50sem_zs_1e4", "r39a_H_R39A_4_l4_vs_l1_50sem_zs_1e4"),
            ("H_R39A_5_l4_vs_l1_0sem_cv_3e4", "r39a_H_R39A_5_l4_vs_l1_0sem_cv_3e4"),
            ("H_R39A_6_l4_vs_l1_0sem_zs_3e4", "r39a_H_R39A_6_l4_vs_l1_0sem_zs_3e4"),
            ("H_R39A_7_l4_vs_ki_faithful_cv_1e4", "r39a_H_R39A_7_l4_vs_ki_faithful_cv_1e4"),
            ("H_R39A_8_l4_vs_ki_faithful_cv_3e4", "r39a_H_R39A_8_l4_vs_ki_faithful_cv_3e4"),
            ("H_R39A_9_ki_faithful_vs_l1_50sem_cv_3e4", "r39a_H_R39A_9_ki_faithful_vs_l1_50sem_cv_3e4"),
        ):
            if ck in c39a:
                cv = c39a[ck]
                ra, rb = float(cv["b_rate"]), float(cv["a_rate"])
                r39a_fam.append((
                    rk,
                    {
                        "test": "McNemar-Exact",
                        "n": int(cv["n"]),
                        "rate_a": round(ra, 4),
                        "rate_b": round(rb, 4),
                        "diff": round(rb - ra, 4),
                        "n10": int(cv["c"]),
                        "n01": int(cv["b"]),
                        "p_raw": float(cv["p_1s"]),
                    },
                ))
        if "H_R39A_10_l1_frozen_real_vs_blank_cl" in c39a:
            cv = c39a["H_R39A_10_l1_frozen_real_vs_blank_cl"]
            ra = float(cv["blank_k"]) / max(1, int(cv["blank_n"]))
            rb = float(cv["real_k"]) / max(1, int(cv["real_n"]))
            r39a_fam.append((
                "r39a_H_R39A_10_l1_frozen_real_vs_blank_cl",
                {
                    "test": "Fisher-Exact",
                    "n": int(cv["real_n"]) + int(cv["blank_n"]),
                    "rate_a": round(ra, 4),
                    "rate_b": round(rb, 4),
                    "diff": round(rb - ra, 4),
                    "n10": int(cv["blank_k"]),
                    "n01": int(cv["real_k"]),
                    "p_raw": float(cv["p_1s"]),
                },
            ))
        for ck, rk in (
            ("H_R39A_11_ki_faithful_vs_l1_50sem_cl", "r39a_H_R39A_11_ki_faithful_vs_l1_50sem_cl"),
            ("H_R39A_12_unfrozen_vs_frozen_l1_cl", "r39a_H_R39A_12_unfrozen_vs_frozen_l1_cl"),
        ):
            if ck in c39a:
                cv = c39a[ck]
                ra, rb = float(cv["b_rate"]), float(cv["a_rate"])
                r39a_fam.append((
                    rk,
                    {
                        "test": "McNemar-Exact",
                        "n": int(cv["n"]),
                        "rate_a": round(ra, 4),
                        "rate_b": round(rb, 4),
                        "diff": round(rb - ra, 4),
                        "n10": int(cv["c"]),
                        "n01": int(cv["b"]),
                        "p_raw": float(cv["p_2s"]),
                    },
                ))

    # ── Family 43: PR39-B 12-Skill Simultaneous Joint Multi-Task Upper Bound vs Zero-Replay L4-Skills ──
    pr39b_p = REV / "r39_b_sanity_and_joint_upper" / "pr39_b_summary.json"
    if pr39b_p.exists():
        r39b_fam = families.setdefault("prereg_r39_b_sanity_and_joint_upper", [])
        d39b = json.loads(pr39b_p.read_text())
        for ck, rk in (
            ("l4_vs_joint_same12", "r39b_H_R39B_1_l4_vs_joint12_same12"),
            ("l4_vs_joint_base", "r39b_H_R39B_2_l4_vs_joint12_base"),
        ):
            cv = d39b.get(ck)
            if cv:
                n = int(cv["n"])
                ra = float(cv["b_k"]) / max(1, n)
                rb = float(cv["a_k"]) / max(1, n)
                r39b_fam.append((
                    rk,
                    {
                        "test": "McNemar-Exact",
                        "n": n,
                        "rate_a": round(ra, 4),
                        "rate_b": round(rb, 4),
                        "diff": round(rb - ra, 4),
                        "n10": int(cv["c"]),
                        "n01": int(cv["b"]),
                        "p_raw": float(cv["p_2s"]),
                    },
                ))

    # ── Family 44: PR39-C Initial Unified Hybrid L4 Run (Disclosed Failed Systems Integration) ──
    pr39c_p = REV / "r39_c_unified_hybrid_l4" / "pr39_c_summary.json"
    if pr39c_p.exists():
        r39c_fam = families.setdefault("prereg_r39_c_unified_hybrid_l4", [])
        c39c = json.loads(pr39c_p.read_text()).get("contrasts", {})
        for ck, rk in (
            ("H_R39C_1_l4_vs_l3b_familiar", "r39c_H_R39C_1_l4_vs_l3b_familiar"),
            ("H_R39C_2_l4_vs_l3b_recomb", "r39c_H_R39C_2_l4_vs_l3b_recomb"),
            ("H_R39C_3_l4_vs_l3a_perturb_halt", "r39c_H_R39C_3_l4_vs_l3a_perturb_halt"),
            ("H_R39C_4_l4_vs_l3b_unified", "r39c_H_R39C_4_l4_vs_l3b_unified"),
            ("H_R39C_5_l4_vs_l3a_unified", "r39c_H_R39C_5_l4_vs_l3a_unified"),
            ("H_R39C_6_l4_vs_l1_unified", "r39c_H_R39C_6_l4_vs_l1_unified"),
            ("H_R39C_7_l3b_vs_l3a_perturb_halt", "r39c_H_R39C_7_l3b_vs_l3a_perturb_halt"),
        ):
            if ck in c39c:
                cv = c39c[ck]
                ra, rb = float(cv["b_rate"]), float(cv["a_rate"])
                r39c_fam.append((
                    rk,
                    {
                        "test": "McNemar-Exact",
                        "n": int(cv["n"]),
                        "rate_a": round(ra, 4),
                        "rate_b": round(rb, 4),
                        "diff": round(rb - ra, 4),
                        "n10": int(cv["c"]),
                        "n01": int(cv["b"]),
                        "p_raw": float(cv["p_1s"]),
                    },
                ))

    # ── Family 45: PR40-C Clean True Unified End-to-End Hybrid L4 (960 Live Eps) ──
    pr40c_p = REV / "r40_c_unified_hybrid_l4" / "pr40_c_summary.json"
    if pr40c_p.exists():
        r40c_fam = families.setdefault("prereg_r40_c_unified_hybrid_l4", [])
        c40c = json.loads(pr40c_p.read_text()).get("contrasts", {})
        for ck, rk in (
            ("H_R40C_1_l4_vs_l3b_familiar", "r40c_H_R40C_1_l4_vs_l3b_familiar"),
            ("H_R40C_2_l4_vs_l3b_recomb", "r40c_H_R40C_2_l4_vs_l3b_recomb"),
            ("H_R40C_3_l4_vs_l3a_perturb_halt", "r40c_H_R40C_3_l4_vs_l3a_perturb_halt"),
            ("H_R40C_4_l4_vs_l3b_unified", "r40c_H_R40C_4_l4_vs_l3b_unified"),
            ("H_R40C_5_l4_vs_l3a_unified", "r40c_H_R40C_5_l4_vs_l3a_unified"),
            ("H_R40C_6_l4_vs_l1_unified", "r40c_H_R40C_6_l4_vs_l1_unified"),
            ("H_R40C_7_l3b_vs_l3a_perturb_halt", "r40c_H_R40C_7_l3b_vs_l3a_perturb_halt"),
        ):
            if ck in c40c:
                cv = c40c[ck]
                ra, rb = float(cv["b_rate"]), float(cv["a_rate"])
                r40c_fam.append((
                    rk,
                    {
                        "test": "McNemar-Exact",
                        "n": int(cv["n"]),
                        "rate_a": round(ra, 4),
                        "rate_b": round(rb, 4),
                        "diff": round(rb - ra, 4),
                        "n10": int(cv["c"]),
                        "n01": int(cv["b"]),
                        "p_raw": float(cv["p_1s"]),
                    },
                ))
    # --- Family 46: PR41-A 3x-Compute Joint-12 (9,000 steps) & Fresh-Start All-12 Continual ---
    # Note: H-R41A-3 and H-R41A-5 (base slice) are excluded from the Holm test array due to the
    # shared-arm base-prefix evaluation bug (replaced by bug-free PR42-A H-R42A-5a/5b).
    pr41a_p = REV / "r41_a_joint3x_fresh" / "pr41_a_summary.json"
    if pr41a_p.exists():
        r41a_fam = families.setdefault("prereg_r41_a_joint3x_fresh", [])
        c41a = json.loads(pr41a_p.read_text()).get("contrasts", {})
        for ck, rk in (
            ("H_R41A_1_l4_vs_rep3x_same12_fresh", "r41a_H_R41A_1_l4_vs_rep3x_same12_fresh"),
            ("H_R41A_2_l4_vs_joint3x_same12_fresh", "r41a_H_R41A_2_l4_vs_joint3x_same12_fresh"),
            ("H_R41A_4_joint3x_vs_joint1x_same12_fresh", "r41a_H_R41A_4_joint3x_vs_joint1x_same12_fresh"),
        ):
            if ck in c41a:
                cv = c41a[ck]
                n_i = int(cv["n"])
                ra, rb = float(cv["a_k"]) / n_i, float(cv["b_k"]) / n_i
                r41a_fam.append((
                    rk,
                    {
                        "test": "McNemar-Exact",
                        "n": n_i,
                        "rate_a": round(ra, 4),
                        "rate_b": round(rb, 4),
                        "diff": round(rb - ra, 4),
                        "n10": int(cv["n10"]),
                        "n01": int(cv["n01"]),
                        "p_raw": float(cv["p_raw"]),
                    },
                ))
    # --- Family 47: PR41-B Exact JSON-Dose-Matched Frozen-Connector Control (10 two-sided contrasts) ---
    pr41b_p = REV / "r41_b_jsondose_matched" / "pr41_b_summary.json"
    if pr41b_p.exists():
        r41b_fam = families.setdefault("prereg_r41_b_jsondose_matched", [])
        c41b = json.loads(pr41b_p.read_text()).get("contrasts", {})
        for ck, rk in (
            ("dose750_l4_vs_l1_50sem_cv_1em4", "r41b_H_R41B_1_dose750_cv_1e4"),
            ("dose750_l4_vs_l1_50sem_zs_1em4", "r41b_H_R41B_2_dose750_zs_1e4"),
            ("dose1500_l4_vs_l1_100sem_cv_1em4", "r41b_H_R41B_3_dose1500_cv_1e4"),
            ("dose1500_l4_vs_l1_100sem_zs_1em4", "r41b_H_R41B_4_dose1500_zs_1e4"),
            ("dose750_l4_vs_l1_50sem_cv_3em4", "r41b_H_R41B_5_dose750_cv_3e4"),
            ("dose750_l4_vs_l1_50sem_zs_3em4", "r41b_H_R41B_6_dose750_zs_3e4"),
            ("dose1500_l4_vs_l1_100sem_cv_3em4", "r41b_H_R41B_7_dose1500_cv_3e4"),
            ("dose1500_l4_vs_l1_100sem_zs_3em4", "r41b_H_R41B_8_dose1500_zs_3e4"),
            ("r39a_l4_1500_vs_l1_50sem_cv_3em4", "r41b_H_R41B_9_r39a_l1_50sem_cv_3e4"),
            ("r39a_l4_1500_vs_l1_50sem_zs_3em4", "r41b_H_R41B_10_r39a_l1_50sem_zs_3e4"),
        ):
            if ck in c41b:
                cv = c41b[ck]
                ra, rb = float(cv["a_acc"]), float(cv["b_acc"])
                r41b_fam.append((
                    rk,
                    {
                        "test": "McNemar-Exact",
                        "n": int(cv["n"]),
                        "rate_a": round(ra, 4),
                        "rate_b": round(rb, 4),
                        "diff": round(rb - ra, 4),
                        "n10": int(cv["n10"]),
                        "n01": int(cv["n01"]),
                        "p_raw": float(cv["p_2s"]),
                    },
                ))
    # --- Family 48: PR41-C Fresh-Start All-12-Skill Unified Hybrid L4 vs. L3b-Joint-3x & L3b-Replay-3x ---
    pr41c_p = REV / "r41_c_unified_all12_fresh" / "pr41_c_summary.json"
    if pr41c_p.exists():
        r41c_fam = families.setdefault("prereg_r41_c_unified_all12_fresh", [])
        c41c = json.loads(pr41c_p.read_text()).get("contrasts", {})
        for ck, rk in (
            ("H_R41C_1_l4_vs_l3b_joint3x_recomb", "r41c_H_R41C_1_l4_vs_l3b_joint3x_recomb"),
            ("H_R41C_2_l4_vs_l3b_replay3x_recomb", "r41c_H_R41C_2_l4_vs_l3b_replay3x_recomb"),
            ("H_R41C_3_l4_vs_l3b_replay3x_familiar", "r41c_H_R41C_3_l4_vs_l3b_replay3x_familiar"),
            ("H_R41C_4_l4_vs_l3b_joint3x_familiar", "r41c_H_R41C_4_l4_vs_l3b_joint3x_familiar"),
            ("H_R41C_5_l4_vs_l3b_joint3x_unified", "r41c_H_R41C_5_l4_vs_l3b_joint3x_unified"),
            ("H_R41C_6_l4_vs_l3b_replay3x_unified", "r41c_H_R41C_6_l4_vs_l3b_replay3x_unified"),
        ):
            if ck in c41c:
                cv = c41c[ck]
                n_i = int(cv["n"])
                ra, rb = float(cv["a_k"]) / n_i, float(cv["b_k"]) / n_i
                r41c_fam.append((
                    rk,
                    {
                        "test": "McNemar-Exact",
                        "n": n_i,
                        "rate_a": round(ra, 4),
                        "rate_b": round(rb, 4),
                        "diff": round(rb - ra, 4),
                        "n10": int(cv["n10"]),
                        "n01": int(cv["n01"]),
                        "p_raw": float(cv["p_raw"]),
                    },
                ))
    # --- Family 49: PR42-A Brand-New Seeds {44,55,66} Equal-Compute, Continual & Clean-Base Study ---
    pr42a_p = REV / "r42_a_fresh_seeds_continual" / "pr42_a_summary.json"
    if pr42a_p.exists():
        r42a_fam = families.setdefault("prereg_r42_a_fresh_seeds_continual", [])
        c42a = json.loads(pr42a_p.read_text()).get("contrasts", {})
        for ck, rk in (
            ("H_R42A_1_l4_vs_joint1x_equal_compute", "r42a_H_R42A_1_l4_vs_joint1x_equal_compute"),
            ("H_R42A_2_l4_vs_replay3x_continual", "r42a_H_R42A_2_l4_vs_replay3x_continual"),
            ("H_R42A_3_l4_vs_joint3x_2s_tost", "r42a_H_R42A_3_l4_vs_joint3x_2s_tost"),
            ("H_R42A_4_joint3x_vs_joint1x_lift", "r42a_H_R42A_4_joint3x_vs_joint1x_lift"),
            ("H_R42A_5a_l4_vs_replay3x_base_clean", "r42a_H_R42A_5a_l4_vs_replay3x_base_clean"),
            ("H_R42A_5b_l4_vs_joint3x_base_clean", "r42a_H_R42A_5b_l4_vs_joint3x_base_clean"),
            ("H_R42A_6_noprefix_vs_prefixed_joint3x", "r42a_H_R42A_6_noprefix_vs_prefixed_joint3x"),
        ):
            if ck in c42a:
                cv = c42a[ck]
                n_i = int(cv["n"])
                ra, rb = float(cv["a_k"]) / n_i, float(cv["b_k"]) / n_i
                r42a_fam.append((
                    rk,
                    {
                        "test": "McNemar-Exact",
                        "n": n_i,
                        "rate_a": round(ra, 4),
                        "rate_b": round(rb, 4),
                        "diff": round(rb - ra, 4),
                        "n10": int(cv["n10"]),
                        "n01": int(cv["n01"]),
                        "p_raw": float(cv["p_raw"]),
                    },
                ))
    # --- Family 50: PR42-B Exact 2x2 Unified Factorial, Frozen Tool on 6 Brand-New Unused-Room Pairs & Symmetric Edge ---
    # Note: H-R42B-4a (unified) and H-R42B-4b (familiar) share identical discordant pairs (22/42) and are collapsed into one deduplicated row.
    pr42b_p = REV / "r42_b_2x2_unified_newpairs" / "pr42_b_summary.json"
    if pr42b_p.exists():
        r42b_fam = families.setdefault("prereg_r42_b_2x2_unified_newpairs", [])
        c42b = json.loads(pr42b_p.read_text()).get("contrasts", {})
        for ck, rk in (
            ("H_R42B_1_tool_effect_l4_newpairs", "r42b_H_R42B_1_tool_effect_l4_newpairs"),
            ("H_R42B_2_tool_effect_joint3x_newpairs", "r42b_H_R42B_2_tool_effect_joint3x_newpairs"),
            ("H_R42B_3_l4tool_vs_noprefix_joint3x_newpairs", "r42b_H_R42B_3_l4tool_vs_noprefix_joint3x_newpairs"),
            ("H_R42B_4a_l4tool_vs_joint1xtool_unified", "r42b_H_R42B_4_l4tool_vs_joint1xtool_unified_fam"),
            ("H_R42B_5a_l4tool_vs_replay3xtool_unified", "r42b_H_R42B_5a_l4tool_vs_replay3xtool_unified"),
            ("H_R42B_5b_l4tool_vs_replay3xtool_familiar", "r42b_H_R42B_5b_l4tool_vs_replay3xtool_familiar"),
            ("H_R42B_6a_l4tool_vs_joint3xtool_unified_2s", "r42b_H_R42B_6a_l4tool_vs_joint3xtool_unified_2s"),
            ("H_R42B_6b_l4tool_vs_joint3xtool_familiar_2s", "r42b_H_R42B_6b_l4tool_vs_joint3xtool_familiar_2s"),
            ("H_R42B_7_periodic_tool_perturb_halt_vs_zero", "r42b_H_R42B_7_periodic_tool_perturb_halt_vs_zero"),
        ):
            if ck in c42b:
                cv = c42b[ck]
                n_i = int(cv["n"])
                ra, rb = float(cv["a_k"]) / n_i, float(cv["b_k"]) / n_i
                r42b_fam.append((
                    rk,
                    {
                        "test": "McNemar-Exact",
                        "n": n_i,
                        "rate_a": round(ra, 4),
                        "rate_b": round(rb, 4),
                        "diff": round(rb - ra, 4),
                        "n10": int(cv["n10"]),
                        "n01": int(cv["n01"]),
                        "p_raw": float(cv["p_raw"]),
                    },
                ))
    # --- Family 51: PR43-A 6-New-Seed Pinned-Node 2-Rep Confirmation (Primary Seed-Level Paired t-Tests, df=5) ---
    pr43a_p = REV / "r43_a_6seed_pinned" / "pr43_a_summary.json"
    if pr43a_p.exists():
        r43a_fam = families.setdefault("prereg_r43_a_6seed_pinned", [])
        c43a = json.loads(pr43a_p.read_text()).get("contrasts", {})
        for ck, rk in (
            ("H_R43A_1_l4_vs_joint1x_seed_t", "r43a_H_R43A_1_l4_vs_joint1x_seed_t"),
            ("H_R43A_2_l4_vs_replay3x_seed_t", "r43a_H_R43A_2_l4_vs_replay3x_seed_t"),
            ("H_R43A_3_l4_vs_joint3x_seed_t_2s", "r43a_H_R43A_3_l4_vs_joint3x_seed_t_2s"),
            ("H_R43A_4_l4_vs_joint3x_base_seed_t_2s", "r43a_H_R43A_4_l4_vs_joint3x_base_seed_t_2s"),
        ):
            if ck in c43a:
                cv = c43a[ck]
                r43a_fam.append((
                    rk,
                    {
                        "test": "Paired-t-Seed",
                        "n": int(cv["n_seeds"]),
                        "df": int(cv["df"]),
                        "rate_a": float(cv["rate_a"]),
                        "rate_b": float(cv["rate_b"]),
                        "diff": float(cv["diff"]),
                        "t_stat": float(cv["t_stat"]),
                        "p_raw": float(cv["p_raw"]),
                    },
                ))

    # --- Family 52: PR43-B Blind 5-Room 3-Arena Non-Privileged Self-Calibrating Modular Tool ---
    pr43b_p = REV / "r43_b_autocal_blind_tool" / "pr43_b_summary.json"
    if pr43b_p.exists():
        r43b_fam = families.setdefault("prereg_r43_b_autocal_blind_tool", [])
        c43b = json.loads(pr43b_p.read_text()).get("contrasts", {})
        for ck, rk in (
            ("H_R43B_1_autocal_tool_vs_joint3x_blind6", "r43b_H_R43B_1_autocal_tool_vs_joint3x_blind6"),
            ("H_R43B_2_autocal_tool_vs_noprefix_blind6", "r43b_H_R43B_2_autocal_tool_vs_noprefix_blind6"),
            ("H_R43B_3_autocal_tool_vs_l4_notool_blind6", "r43b_H_R43B_3_autocal_tool_vs_l4_notool_blind6"),
            ("H_R43B_4_periodic_tool_perturb_halt_vs_zero", "r43b_H_R43B_4_periodic_tool_perturb_halt_vs_zero"),
        ):
            if ck in c43b:
                cv = c43b[ck]
                n_i = int(cv["n"])
                ra, rb = float(cv["a_k"]) / n_i, float(cv["b_k"]) / n_i
                r43b_fam.append((
                    rk,
                    {
                        "test": "McNemar-Exact",
                        "n": n_i,
                        "rate_a": round(ra, 4),
                        "rate_b": round(rb, 4),
                        "diff": round(rb - ra, 4),
                        "n10": int(cv["n10"]),
                        "n01": int(cv["n01"]),
                        "p_raw": float(cv["p_raw"]),
                    },
                ))

    # --- Family 53: PR44-A Embodied Visual Representation Probes vs. Cognitive Capacity (3 Seeds, 3,750 Held-Out Frames) ---
    pr44a_p = REV / "r44_a_embodied_vision_probes" / "pr44_a_summary.json"
    if pr44a_p.exists():
        r44a_fam = families.setdefault("prereg_r44_a_embodied_vision_probes", [])
        h44a = json.loads(pr44a_p.read_text()).get("hypotheses_family53", {})
        if "H_R44A_1_bottom_dino_gt_frozen_qwen_grip" in h44a:
            cv = h44a["H_R44A_1_bottom_dino_gt_frozen_qwen_grip"]
            r44a_fam.append(("r44a_H_R44A_1_bottom_dino_gt_frozen_qwen_grip", {
                "test": "Paired-t-Seed", "n": 3, "df": 2,
                "rate_a": float(cv["b_mean"]), "rate_b": float(cv["a_mean"]),
                "diff": round(float(cv["a_mean"]) - float(cv["b_mean"]), 5),
                "t_stat": float(cv["seed_t"]), "p_raw": float(cv["seed_p_1s"]),
            }))
        if "H_R44A_2_bottom_dino_lt_frozen_qwen_ee_mae" in h44a:
            cv = h44a["H_R44A_2_bottom_dino_lt_frozen_qwen_ee_mae"]
            # Positive diff = error reduction in cm (frozen_qwen MAE - bottom_dino MAE > 0)
            r44a_fam.append(("r44a_H_R44A_2_bottom_dino_lt_frozen_qwen_ee_mae", {
                "test": "Paired-t-Seed", "n": 3, "df": 2,
                "rate_a": float(cv["b_mean_cm"]), "rate_b": float(cv["a_mean_cm"]),
                "diff": round(float(cv["b_mean_cm"]) - float(cv["a_mean_cm"]), 4),
                "t_stat": float(cv["seed_t"]), "p_raw": float(cv["seed_p_1s"]),
            }))
        if "H_R44A_3_bottom_dino_vs_unfrozen_l1_2s" in h44a:
            cv = h44a["H_R44A_3_bottom_dino_vs_unfrozen_l1_2s"]
            r44a_fam.append(("r44a_H_R44A_3_bottom_dino_vs_unfrozen_l1_ee_2s", {
                "test": "Paired-t-Seed", "n": 3, "df": 2,
                "rate_a": float(cv["ee_b_cm"]), "rate_b": float(cv["ee_a_cm"]),
                "diff": round(float(cv["ee_b_cm"]) - float(cv["ee_a_cm"]), 4),
                "t_stat": float(cv["ee_seed_t"]), "p_raw": float(cv["ee_seed_p_2s"]),
            }))
        if "H_R44A_4_detached_gt_unfrozen_l1_rel680_zs" in h44a:
            cv = h44a["H_R44A_4_detached_gt_unfrozen_l1_rel680_zs"]
            r44a_fam.append(("r44a_H_R44A_4_detached_gt_unfrozen_l1_rel680_zs", {
                "test": "Paired-t-Seed", "n": 3, "df": 2,
                "rate_a": float(cv["b_mean"]), "rate_b": float(cv["a_mean"]),
                "diff": round(float(cv["a_mean"]) - float(cv["b_mean"]), 5),
                "t_stat": float(cv["seed_t"]), "p_raw": float(cv["seed_p_1s"]),
            }))

    # --- Family 54: PR44-B Live MuJoCo Action-Grounded Detachment (Embodiment Shift + Mid-Rollout Recovery at 7B) ---
    # --- Family 55: PR44-C Zero-Cost Frontier VLM Upgrade 3x2 Factorial (Qwen3.5-4B -> Qwen2.5-VL-7B -> Qwen3.5-9B) ---
    pr44b_p = REV / "r44_b_action_grounded_detachment" / "pr44_b_summary.json"
    if pr44b_p.exists():
        d44b = json.loads(pr44b_p.read_text())
        h54 = d44b.get("hypotheses_family54_grounding", {})
        r44b_fam = families.setdefault("prereg_r44_b_action_grounded_detachment", [])
        for ck, rk in (
            ("H_R44B_1_grounded_gt_openloop_7b_shift_U", "r44b_H_R44B_1_grounded_gt_openloop_7b_shift_U"),
            ("H_R44B_2_grounded_gt_joint3x_7b_shift_U", "r44b_H_R44B_2_grounded_gt_joint3x_7b_shift_U"),
        ):
            if ck in h54:
                cv = h54[ck]
                r44b_fam.append((rk, {
                    "test": "Wilcoxon-Paired", "n": 216,
                    "rate_a": float(cv["b_u"]), "rate_b": float(cv["a_u"]),
                    "diff": float(cv["diff_u"]),
                    "n10": int(cv["ep_losses"]), "n01": int(cv["ep_wins"]),
                    "p_raw": float(cv["p_wilcoxon"]), "p_sign": float(cv["p_sign"]),
                }))
        for ck, rk in (
            ("H_R44B_3_grounded_vs_openloop_7b_b0_nat_sr_2s", "r44b_H_R44B_3_grounded_vs_openloop_7b_b0_nat_sr_2s"),
            ("H_R44B_4_grounded_vs_openloop_7b_b0_pert_halt_2s", "r44b_H_R44B_4_grounded_vs_openloop_7b_b0_pert_halt_2s"),
        ):
            if ck in h54:
                cv = h54[ck]
                n_i = int(cv["n"])
                ra, rb = float(cv["b_k"]) / n_i, float(cv["a_k"]) / n_i
                r44b_fam.append((rk, {
                    "test": "McNemar-Exact", "n": n_i,
                    "rate_a": round(ra, 4), "rate_b": round(rb, 4), "diff": round(rb - ra, 4),
                    "n10": int(cv["b_only"]), "n01": int(cv["a_only"]), "p_raw": float(cv["p"]),
                }))

        h55 = d44b.get("hypotheses_family55_vlm_scaling", {})
        r44c_fam = families.setdefault("prereg_r44_c_zero_cost_vlm_scaling", [])
        for ck, rk in (
            ("H_R44C_1_grounded_4b_gt_openloop_9b_shift_U", "r44c_H_R44C_1_grounded_4b_gt_openloop_9b_shift_U"),
            ("H_R44C_2_grounded_4b_gt_openloop_4b_shift_U", "r44c_H_R44C_2_grounded_4b_gt_openloop_4b_shift_U"),
            ("H_R44C_3_grounded_9b_gt_openloop_9b_shift_U", "r44c_H_R44C_3_grounded_9b_gt_openloop_9b_shift_U"),
            ("H_R44C_4_grounded_9b_vs_4b_scale_shift_U_2s", "r44c_H_R44C_4_grounded_9b_vs_4b_scale_shift_U_2s"),
        ):
            if ck in h55:
                cv = h55[ck]
                r44c_fam.append((rk, {
                    "test": "Wilcoxon-Paired", "n": 216,
                    "rate_a": float(cv["b_u"]), "rate_b": float(cv["a_u"]),
                    "diff": float(cv["diff_u"]),
                    "n10": int(cv["ep_losses"]), "n01": int(cv["ep_wins"]),
                    "p_raw": float(cv["p_wilcoxon"]), "p_sign": float(cv["p_sign"]),
                }))

    # --- Family 56: PR45-A (Dense Metric Depth delta_1 & Manipulable-Object Segmentation mIoU, ID + Unfamiliar Rooms, 3 seeds) ---
    r45a_p = REV / "r45_a_dense_embodied_probes" / "pr45_a_summary.json"
    if r45a_p.exists():
        d45a = load_json(r45a_p)
        t45a = d45a.get("registered_tests", {})
        r45a_fam = families.setdefault("prereg_r45_a_dense_embodied_probes", [])
        for ck, rk in (
            ("H_R45A_1_frozen_dino_gt_frozen_qwen_ood_depth_d1", "r45a_H_R45A_1_frozen_dino_gt_frozen_qwen_ood_depth_d1"),
            ("H_R45A_2_frozen_dino_gt_frozen_qwen_ood_seg_miou", "r45a_H_R45A_2_frozen_dino_gt_frozen_qwen_ood_seg_miou"),
            ("H_R45A_3_action_dino_vs_frozen_dino_ood_depth_d1_2s", "r45a_H_R45A_3_action_dino_vs_frozen_dino_ood_depth_d1_2s"),
            ("H_R45A_4_action_dino_gt_unfrozen_l1_ood_depth_d1", "r45a_H_R45A_4_action_dino_gt_unfrozen_l1_ood_depth_d1"),
        ):
            if ck in t45a:
                cv = t45a[ck]
                r45a_fam.append((rk, {
                    "test": "Paired-Seed-t(df=2)", "n": 3,
                    "rate_a": float(cv["b_mean"]), "rate_b": float(cv["a_mean"]),
                    "diff": float(cv["diff"]), "p_raw": float(cv["seed_p"]),
                }))

    # --- Family 57: PR45-B (Multi-Candidate Body-Dependent Strategy Switching & Wall-Clock Latency, 3 seeds, pinned dynamics) ---
    r45b_p = REV / "r45_b_multistrategy_grounding" / "pr45_b_summary.json"
    if r45b_p.exists():
        d45b = load_json(r45b_p)
        t45b = d45b.get("registered_tests", {})
        r45b_fam = families.setdefault("prereg_r45_b_multistrategy_grounding", [])
        for ck, rk in (
            ("H_R45B_1_grounded_7b_gt_always_a_b0_b3_sr", "r45b_H_R45B_1_grounded_7b_gt_always_a_b0_b3_sr"),
            ("H_R45B_2_grounded_7b_gt_joint3x_b0_b3_sr", "r45b_H_R45B_2_grounded_7b_gt_joint3x_b0_b3_sr"),
        ):
            if ck in t45b:
                cv = t45b[ck]
                r45b_fam.append((rk, {
                    "test": "McNemar-Exact", "n": 216,
                    "rate_a": float(cv["b_sr"]), "rate_b": float(cv["a_sr"]),
                    "diff": float(cv["diff"]),
                    "n10": int(cv["b_wins"]), "n01": int(cv["a_wins"]),
                    "p_raw": float(cv["p_mcnemar"]),
                }))
        for ck, rk in (
            ("H_R45B_3_grounded_7b_gt_openloop_7b_all3_U", "r45b_H_R45B_3_grounded_7b_gt_openloop_7b_all3_U"),
            ("H_R45B_4_grounded_7b_gt_always_a_all3_U", "r45b_H_R45B_4_grounded_7b_gt_always_a_all3_U"),
            ("H_R45B_5_grounded_4b_gt_openloop_9b_all3_U", "r45b_H_R45B_5_grounded_4b_gt_openloop_9b_all3_U"),
            ("H_R45B_6_grounded_9b_vs_4b_all3_U_2s", "r45b_H_R45B_6_grounded_9b_vs_4b_all3_U_2s"),
        ):
            if ck in t45b:
                cv = t45b[ck]
                r45b_fam.append((rk, {
                    "test": "Wilcoxon-Paired", "n": 324,
                    "rate_a": float(cv["b_u"]), "rate_b": float(cv["a_u"]),
                    "diff": float(cv["diff"]),
                    "n10": int(cv["b_wins"]), "n01": int(cv["a_wins"]),
                    "p_raw": float(cv["p_wilcoxon"]), "p_sign": float(cv["p_sign"]),
                }))

    # --- Family 58: PR46-A (Exact 2x224px Resolution-Matched, Nested-CV-Tuned, Non-Duplicated Visual Probes) ---
    r46a_p = REV / "r46_a_fair_cv_probes" / "pr46_a_summary.json"
    if r46a_p.exists():
        d46a = load_json(r46a_p)
        t46a = d46a.get("registered_tests", {})
        r46a_fam = families.setdefault("prereg_r46_a_fair_cv_probes", [])
        if "H_R46A_1_frozen_dino_lt_best_qwen_ee_mae_unique1250" in t46a:
            cv = t46a["H_R46A_1_frozen_dino_lt_best_qwen_ee_mae_unique1250"]
            r46a_fam.append(("r46a_H_R46A_1_frozen_dino_lt_best_qwen_ee_mae_unique1250", {
                "test": "Paired-t(N=1250)", "n": int(cv["n_unique"]),
                "rate_a": float(cv["dino_mean"]), "rate_b": float(cv["qwen_mean"]),
                "diff": float(cv["diff"]), "p_raw": float(cv["p"]),
            }))
        if "H_R46A_2_frozen_dino_gt_best_qwen_ood_miou_unique240" in t46a:
            cv = t46a["H_R46A_2_frozen_dino_gt_best_qwen_ood_miou_unique240"]
            r46a_fam.append(("r46a_H_R46A_2_frozen_dino_gt_best_qwen_ood_miou_unique240", {
                "test": "Paired-t(N=240)", "n": int(cv["n_unique"]),
                "rate_a": float(cv["dino_mean"]), "rate_b": float(cv["qwen_mean"]),
                "diff": float(cv["diff"]), "p_raw": float(cv["p"]),
            }))
        if "H_R46A_3_frozen_dino_vs_best_qwen_ood_d1_unique240_2s" in t46a:
            cv = t46a["H_R46A_3_frozen_dino_vs_best_qwen_ood_d1_unique240_2s"]
            r46a_fam.append(("r46a_H_R46A_3_frozen_dino_vs_best_qwen_ood_d1_unique240_2s", {
                "test": "Paired-t-2s(N=240)", "n": int(cv["n_unique"]),
                "rate_a": float(cv["qwen_mean"]), "rate_b": float(cv["dino_mean"]),
                "diff": float(cv["diff"]), "p_raw": float(cv["p"]),
            }))
        if "H_R46A_4_action_dino_vs_frozen_dino_ood_d1_3seed_2s" in t46a:
            cv = t46a["H_R46A_4_action_dino_vs_frozen_dino_ood_d1_3seed_2s"]
            r46a_fam.append(("r46a_H_R46A_4_action_dino_vs_frozen_dino_ood_d1_3seed_2s", {
                "test": "Paired-Seed-t(df=2)", "n": int(cv["n_seeds"]),
                "rate_a": float(cv["frozen_mean"]), "rate_b": float(cv["action_mean"]),
                "diff": float(cv["diff"]), "p_raw": float(cv["p"]),
            }))

    # --- Family 59: PR46-B (Zero-Oracle Pure-Proprioceptive Visual-Spatial x Body-Envelope Grounding, Same-Family Qwen3.5 4B/9B) ---
    r46b_p = REV / "r46_b_visual_body_grounding" / "pr46_b_summary.json"
    if r46b_p.exists():
        d46b = load_json(r46b_p)
        t46b = d46b.get("registered_tests", {})
        r46b_fam = families.setdefault("prereg_r46_b_visual_body_grounding", [])
        for ck, rk in (
            ("H_R46B_1_grounded9b_gt_novlm_proprio_rule", "r46b_H_R46B_1_grounded9b_gt_novlm_proprio_rule"),
            ("H_R46B_2_grounded9b_gt_img_ablated9b", "r46b_H_R46B_2_grounded9b_gt_img_ablated9b"),
            ("H_R46B_3_grounded9b_gt_openloop9b", "r46b_H_R46B_3_grounded9b_gt_openloop9b"),
            ("H_R46B_4_grounded9b_gt_joint3x_grounded9b", "r46b_H_R46B_4_grounded9b_gt_joint3x_grounded9b"),
            ("H_R46B_5_grounded4b_gt_openloop9b", "r46b_H_R46B_5_grounded4b_gt_openloop9b"),
        ):
            if ck in t46b:
                cv = t46b[ck]
                r46b_fam.append((rk, {
                    "test": "Paired-t(N=216)", "n": int(cv["n"]),
                    "rate_a": float(cv["mean_b"]), "rate_b": float(cv["mean_a"]),
                    "diff": float(cv["diff"]), "p_raw": float(cv["p"]),
                    "seed_p_df2": float(cv["seed_p_df2"]),
                }))
        if "H_R46B_6_same_family_2x2_scale_x_grounding_interaction_2s" in t46b:
            cv = t46b["H_R46B_6_same_family_2x2_scale_x_grounding_interaction_2s"]
            r46b_fam.append(("r46b_H_R46B_6_same_family_2x2_scale_x_grounding_interaction_2s", {
                "test": "Paired-DiD-2s(N=216)", "n": int(cv["n"]),
                "rate_a": float(cv["open_9b_minus_4b"]), "rate_b": float(cv["grounded_9b_minus_4b"]),
                "diff": float(cv["did_mean"]), "p_raw": float(cv["p"]),
                "seed_p_df2": float(cv["seed_p_df2"]),
            }))

    # --- Family 60: PR47-A (Exact 16x16 & 8x8 Token-Parity Probes, Cluster-Robust Scene/Task/Room Inference) ---
    r47a_p = REV / "r47_a_token_parity_probes" / "pr47_a_summary.json"
    if r47a_p.exists():
        d47a = load_json(r47a_p)
        t47a = d47a.get("family_60_tests", {})
        r47a_fam = families.setdefault("prereg_r47_a_token_parity_probes", [])
        for ck, rk in (
            ("H_R47A_1_dino16_vs_qwen512_ood_d1_scene30", "r47a_H_R47A_1_dino16_vs_qwen512_ood_d1_scene30"),
            ("H_R47A_2_dino16_vs_qwen512_ood_fgiou_scene30", "r47a_H_R47A_2_dino16_vs_qwen512_ood_fgiou_scene30"),
            ("H_R47A_3_dino8_vs_qwen224_ood_d1_scene30", "r47a_H_R47A_3_dino8_vs_qwen224_ood_d1_scene30"),
            ("H_R47A_4_dino8_vs_qwen224_ood_fgiou_scene30", "r47a_H_R47A_4_dino8_vs_qwen224_ood_fgiou_scene30"),
            ("H_R47A_5_qwen512_vs_qwen224_ood_d1_scene30", "r47a_H_R47A_5_qwen512_vs_qwen224_ood_d1_scene30"),
        ):
            if ck in t47a:
                s30 = t47a[ck]["scene30"]
                r47a_fam.append((rk, {
                    "test": "Scene-Cluster-t-2s(N=30)", "n": int(s30["n"]),
                    "rate_a": float(s30["mean_a"]), "rate_b": float(s30["mean_b"]),
                    "diff": float(s30["diff"]), "p_raw": float(s30["p_2sided"]),
                    "task6_p": float(t47a[ck]["task6"]["p_2sided"]),
                    "room5_p": float(t47a[ck]["room5"]["p_2sided"]),
                }))
        if "H_R47A_6_action_dino16_vs_frozen_dino16_ood_d1_3seed" in t47a:
            cv = t47a["H_R47A_6_action_dino16_vs_frozen_dino16_ood_d1_3seed"]
            r47a_fam.append(("r47a_H_R47A_6_action_dino16_vs_frozen_dino16_ood_d1_3seed", {
                "test": "Paired-Seed-t-2s(df=2)", "n": 3,
                "rate_a": float(cv["action_mean"]), "rate_b": float(cv["frozen_mean"]),
                "diff": float(cv["diff"]), "p_raw": float(cv["p_2sided"]),
            }))

    # --- Family 61: PR47-B (Strictly Zero-Rule Raw-Number 2x2 Visual-Body Grounding on High-Mastery Skills, zhurong) ---
    r47b_p = REV / "r47_b_zerorule_2x2_grounding" / "pr47_b_summary.json"
    if r47b_p.exists():
        d47b = load_json(r47b_p)
        t47b = d47b.get("family_61_tests", {})
        r47b_fam = families.setdefault("prereg_r47_b_zerorule_2x2_grounding", [])
        for ck, rk in (
            ("H_R47B_1_grounded9b_vs_always_halt", "r47b_H_R47B_1_grounded9b_vs_always_halt"),
            ("H_R47B_2_grounded9b_vs_proprio_halt_blocked", "r47b_H_R47B_2_grounded9b_vs_proprio_halt_blocked"),
            ("H_R47B_3_grounded9b_vs_gdino_proprio", "r47b_H_R47B_3_grounded9b_vs_gdino_proprio"),
            ("H_R47B_4_grounded9b_vs_open_loop9b", "r47b_H_R47B_4_grounded9b_vs_open_loop9b"),
            ("H_R47B_5_grounded9b_vs_img_ablated9b", "r47b_H_R47B_5_grounded9b_vs_img_ablated9b"),
            ("H_R47B_6_grounded9b_vs_joint3x_grounded9b", "r47b_H_R47B_6_grounded9b_vs_joint3x_grounded9b"),
        ):
            if ck in t47b:
                cv = t47b[ck]
                r47b_fam.append((rk, {
                    "test": "Paired-t-2s(N=252)", "n": int(cv["n"]),
                    "rate_a": float(cv["mean_a"]), "rate_b": float(cv["mean_b"]),
                    "diff": float(cv["diff"]), "p_raw": float(cv["p_2sided"]),
                    "seed_p_df2": float(cv["seed_p_2sided"]),
                }))
        if "H_R47B_7_image_x_envelope_did_9b" in t47b:
            cv = t47b["H_R47B_7_image_x_envelope_did_9b"]
            r47b_fam.append(("r47b_H_R47B_7_image_x_envelope_did_9b", {
                "test": "Paired-DiD-2s(N=252)", "n": int(cv["n"]),
                "rate_a": 0.0, "rate_b": float(cv["did"]),
                "diff": float(cv["did"]), "p_raw": float(cv["p_2sided"]),
                "seed_p_df2": float(cv["seed_p_2sided"]),
            }))
        if "H_R47B_8_zerorule_b3_switch_grounded9b_vs_open9b" in t47b:
            cv = t47b["H_R47B_8_zerorule_b3_switch_grounded9b_vs_open9b"]
            n_b3 = int(cv["n"])
            r47b_fam.append(("r47b_H_R47B_8_zerorule_b3_switch_grounded9b_vs_open9b", {
                "test": "Exact-McNemar-2s(N=54)", "n": n_b3,
                "rate_a": float(cv["grounded_9b_b3_strat_b"]) / n_b3,
                "rate_b": float(cv["open_loop_9b_b3_strat_b"]) / n_b3,
                "diff": float(cv["grounded_9b_b3_strat_b"] - cv["open_loop_9b_b3_strat_b"]) / n_b3,
                "n10": int(cv["n10"]), "n01": int(cv["n01"]),
                "p_raw": float(cv["p_2sided"]),
            }))

    # --- Family 62: PR48-A (Native 512x512 Patch/Token-Parity & 5-Depth Linear vs MLP Probing) ---
    r48a_p = REV / "r48_a_native512_layer_probes" / "pr48_a_summary.json"
    if r48a_p.exists():
        d48a = load_json(r48a_p)
        t48a = d48a.get("family_62_tests", {})
        r48a_fam = families.setdefault("prereg_r48_a_native512_layer_probes", [])
        for ck, rk in (
            ("H_R48A_1_dino224_8x8_vs_qwen224_llm_ood_d1_scene30", "r48a_H_R48A_1_dino224_8x8_vs_qwen224_llm_ood_d1_scene30"),
            ("H_R48A_2_dino448_16x16_vs_qwen512_merger_ood_d1_scene30", "r48a_H_R48A_2_dino448_16x16_vs_qwen512_merger_ood_d1_scene30"),
            ("H_R48A_3_dino448_16x16_vs_qwen512_merger_ood_fgiou_scene30", "r48a_H_R48A_3_dino448_16x16_vs_qwen512_merger_ood_fgiou_scene30"),
            ("H_R48A_4_qwen512_merger_vs_llm_L32_ood_fgiou_linear_scene30", "r48a_H_R48A_4_qwen512_merger_vs_llm_L32_ood_fgiou_linear_scene30"),
            ("H_R48A_5_qwen512_merger_vs_llm_L32_ood_fgiou_mlp_scene30", "r48a_H_R48A_5_qwen512_merger_vs_llm_L32_ood_fgiou_mlp_scene30"),
            ("H_R48A_6_qwen512_llm_vs_qwen224_llm_ood_d1_scene30", "r48a_H_R48A_6_qwen512_llm_vs_qwen224_llm_ood_d1_scene30"),
        ):
            if ck in t48a:
                cv = t48a[ck]
                r48a_fam.append((rk, {
                    "test": "Paired-Scene-t-2s(N=30)", "n": int(cv["n"]),
                    "rate_a": float(cv["mean_a"]), "rate_b": float(cv["mean_b"]),
                    "diff": float(cv["diff"]), "p_raw": float(cv["p_2sided"]),
                    "task6_p": float(cv["sensitivity_task6"]["p_2sided"]),
                    "room5_p": float(cv["sensitivity_room5"]["p_2sided"]),
                }))

    # --- Family 63: PR48-B (Threshold-Free Dose-Response, Count-GDINO & Zero-Rollout 1D Calibrated Grounding) ---
    r48b_p = REV / "r48_b_doseresponse_and_calibrated_grounding" / "pr48_b_summary.json"
    if r48b_p.exists():
        d48b = load_json(r48b_p)
        t48b = d48b.get("family_63_tests", {})
        r48b_fam = families.setdefault("prereg_r48_b_doseresponse_and_calibrated_grounding", [])
        for ck, rk, tname in (
            ("H_R48B_1_spearman_dose_response_p25x_9b_scene18", "r48b_H_R48B_1_spearman_dose_response_p25x_9b_scene18", "Paired-Scene-t-2s(N=18)"),
            ("H_R48B_2_gain_above_1_p05x_g20_vs_g10_9b_scene18", "r48b_H_R48B_2_gain_above_1_p05x_g20_vs_g10_9b_scene18", "Paired-Scene-t-2s(N=18)"),
            ("H_R48B_3_within_arm_b3_vs_b0_25x_intact_9b_scene24", "r48b_H_R48B_3_within_arm_b3_vs_b0_25x_intact_9b_scene24", "Paired-Scene-t-2s(N=24)"),
            ("H_R48B_4_grounded9b_cal_vs_always_halt_scene24", "r48b_H_R48B_4_grounded9b_cal_vs_always_halt_scene24", "Paired-Scene-t-2s(N=24)"),
            ("H_R48B_5_grounded9b_cal_vs_grounded9b_raw_scene24", "r48b_H_R48B_5_grounded9b_cal_vs_grounded9b_raw_scene24", "Paired-Scene-t-2s(N=24)"),
            ("H_R48B_6_grounded9b_cal_vs_count_gdino_proprio_scene24", "r48b_H_R48B_6_grounded9b_cal_vs_count_gdino_proprio_scene24", "Paired-Scene-t-2s(N=24)"),
            ("H_R48B_7_grounded9b_cal_vs_joint3x_grounded9b_cal_scene24", "r48b_H_R48B_7_grounded9b_cal_vs_joint3x_grounded9b_cal_scene24", "Paired-Scene-t-2s(N=24)"),
        ):
            if ck in t48b:
                cv = t48b[ck]
                row_d = {
                    "test": tname, "n": int(cv["n"]),
                    "rate_a": float(cv["mean_a"]), "rate_b": float(cv["mean_b"]),
                    "diff": float(cv["diff"]), "p_raw": float(cv["p_2sided"]),
                }
                if "seed3_test" in cv:
                    row_d["seed_p_df2"] = float(cv["seed3_test"]["p_2sided"])
                r48b_fam.append((rk, row_d))

    # --- Family 64: PR49-A (Strict-Downward Native 512^2 DINOv2-Large + Warm-Started Residual MLP Probes) ---
    r49a_p = REV / "r49_a_native512_residual_probes" / "pr49_a_summary.json"
    if r49a_p.exists():
        d49a = load_json(r49a_p)
        t49a = d49a.get("family_64_tests", {})
        r49a_fam = families.setdefault("prereg_r49_a_native512_residual_probes", [])
        for ck, rk in (
            ("H_R49A_1_qwen512_merger_vs_L32_ood_fgiou_linear_scene30", "r49a_H_R49A_1_qwen512_merger_vs_L32_ood_fgiou_linear_scene30"),
            ("H_R49A_2_qwen512_merger_vs_L32_ood_fgiou_resmlp_scene30", "r49a_H_R49A_2_qwen512_merger_vs_L32_ood_fgiou_resmlp_scene30"),
            ("H_R49A_3_qwen512_L8_vs_merger_ood_d1_linear_scene30", "r49a_H_R49A_3_qwen512_L8_vs_merger_ood_d1_linear_scene30"),
            ("H_R49A_4_qwen512_L8_vs_L32_ood_d1_linear_scene30", "r49a_H_R49A_4_qwen512_L8_vs_L32_ood_d1_linear_scene30"),
            ("H_R49A_5_dino_small448_vs_qwen512_merger_ood_fgiou_linear_scene30", "r49a_H_R49A_5_dino_small448_vs_qwen512_merger_ood_fgiou_linear_scene30"),
            ("H_R49A_6_dino_large448_vs_qwen512_merger_ood_fgiou_resmlp_scene30", "r49a_H_R49A_6_dino_large448_vs_qwen512_merger_ood_fgiou_resmlp_scene30"),
        ):
            if ck in t49a:
                cv = t49a[ck]
                row_d = {
                    "test": "Paired-Scene-t-2s(N=30)", "n": int(cv["n"]),
                    "rate_a": float(cv["mean_a"]), "rate_b": float(cv["mean_b"]),
                    "diff": float(cv["diff"]), "p_raw": float(cv["p_2sided"]),
                    "task6_p_holm": float(cv["task6_p_holm_fam"]),
                    "room5_p_holm": float(cv["room5_p_holm_fam"]),
                }
                if "tost_005" in cv:
                    row_d["p_tost_005"] = float(cv["tost_005"]["p_tost"])
                r49a_fam.append((rk, row_d))

    # --- Family 65: PR49-B (3-Order Cyclic Latin-Square & Deterministic CRN Typed Physical Interface Grounding) ---
    r49b_p = REV / "r49_b_crn_latinsquare_typed_grounding" / "pr49_b_summary.json"
    if r49b_p.exists():
        d49b = load_json(r49b_p)
        t49b = d49b.get("family_65_tests", {})
        r49b_fam = families.setdefault("prereg_r49_b_crn_latinsquare_typed_grounding", [])
        for ck, rk, tname in (
            ("H_R49B_1_typed_vs_raw_latin_inv_acc_9b_img_task12", "r49b_H_R49B_1_typed_vs_raw_latin_inv_acc_9b_img_task12", "Paired-Task-t-2s(N=12)"),
            ("H_R49B_2_rule_vs_raw_latin_inv_acc_9b_img_task12", "r49b_H_R49B_2_rule_vs_raw_latin_inv_acc_9b_img_task12", "Paired-Task-t-2s(N=12)"),
            ("H_R49B_3_typed_vs_raw_latin_inv_acc_qwen25_7b_img_task12", "r49b_H_R49B_3_typed_vs_raw_latin_inv_acc_qwen25_7b_img_task12", "Paired-Task-t-2s(N=12)"),
            ("H_R49B_4_raw_offnom_letter_b_bias_vs_chance_9b_img_task12", "r49b_H_R49B_4_raw_offnom_letter_b_bias_vs_chance_9b_img_task12", "Paired-Task-t-2s(N=12)"),
            ("H_R49B_5_live_crn_typed9b_vs_raw9b_L4_scene24", "r49b_H_R49B_5_live_crn_typed9b_vs_raw9b_L4_scene24", "Paired-CRN-Scene-t-2s(N=24)"),
            ("H_R49B_6_live_crn_typed9b_vs_openloop9b_L4_scene24", "r49b_H_R49B_6_live_crn_typed9b_vs_openloop9b_L4_scene24", "Paired-CRN-Scene-t-2s(N=24)"),
            ("H_R49B_7_live_crn_typed9b_vs_gdino_global_scene24", "r49b_H_R49B_7_live_crn_typed9b_vs_gdino_global_scene24", "Paired-CRN-Scene-t-2s(N=24)"),
            ("H_R49B_8_live_crn_typed9b_L4_vs_joint3x_scene24", "r49b_H_R49B_8_live_crn_typed9b_L4_vs_joint3x_scene24", "Paired-CRN-Scene-t-2s(N=24)"),
        ):
            if ck in t49b:
                cv = t49b[ck]
                row_d = {
                    "test": tname, "n": int(cv["n"]),
                    "rate_a": float(cv["mean_a"]), "rate_b": float(cv["mean_b"]),
                    "diff": float(cv["diff"]), "p_raw": float(cv["p_2sided"]),
                    "p_perm_2sided": float(cv["p_perm_2sided"]),
                }
                if "seed3_p_2sided" in cv:
                    row_d["seed_p_df2"] = float(cv["seed3_p_2sided"])
                r49b_fam.append((rk, row_d))

    # --- Family 66: PR50-A (Online Typed, Visually-Factored Decoupled RUA — Disjoint 18-Room Verifier + Exact CRN Live Rollouts) ---
    r50a_p = REV / "r50_a_unified_vf_rua" / "pr50_a_summary.json"
    if r50a_p.exists():
        d50a = load_json(r50a_p)
        t50a = d50a.get("family_66_tests", {})
        r50a_fam = families.setdefault("prereg_r50_a_unified_vf_rua", [])
        for ck, rk, tname in (
            ("H_R50A_1_fresh85_l8_dino_vs_l32", "r50a_H_R50A_1_fresh85_l8_dino_vs_l32", "Cluster-Boot-2s(G=85)"),
            ("H_R50A_2_fresh85_l8_vs_l32", "r50a_H_R50A_2_fresh85_l8_vs_l32", "Cluster-Boot-2s(G=85)"),
            ("H_R50A_3_crn_sc24_vf_l8_dino_vs_typed9b", "r50a_H_R50A_3_crn_sc24_vf_l8_dino_vs_typed9b", "Paired-CRN-Scene-t-2s(N=24)"),
            ("H_R50A_4_crn_sc24_vf_l8_dino_vs_gdino", "r50a_H_R50A_4_crn_sc24_vf_l8_dino_vs_gdino", "Paired-CRN-Scene-t-2s(N=24)"),
            ("H_R50A_5_crn_sc24_vf_l8_dino_vs_l32", "r50a_H_R50A_5_crn_sc24_vf_l8_dino_vs_l32", "Paired-CRN-Scene-t-2s(N=24)"),
            ("H_R50A_6_crn_sc24_vf_l8_dino_vs_l3_joint3x", "r50a_H_R50A_6_crn_sc24_vf_l8_dino_vs_l3_joint3x", "Paired-CRN-Scene-t-2s(N=24)"),
        ):
            if ck in t50a:
                cv = t50a[ck]
                if "auc_a" in cv:
                    row_d = {
                        "test": tname, "n": int(cv["n_clusters"]),
                        "rate_a": float(cv["auc_a"]), "rate_b": float(cv["auc_b"]),
                        "diff": float(cv["diff"]), "p_raw": float(cv["p_2sided"]),
                    }
                else:
                    row_d = {
                        "test": tname, "n": int(cv["n"]),
                        "rate_a": float(cv["mean_a"]), "rate_b": float(cv["mean_b"]),
                        "diff": float(cv["diff"]), "p_raw": float(cv["p_t_2sided"]),
                        "p_perm_2sided": float(cv["p_perm_2sided"]),
                    }
                r50a_fam.append((rk, row_d))

    # --- Family 67: PR50-B (Frozen-Connector Early-Layer L8 vs Deep-Layer L32 Qwen3.5-4B VLA) ---
    r50b_p = REV / "r50_b_early_layer_vla" / "pr50_b_summary.json"
    if r50b_p.exists():
        d50b = load_json(r50b_p)
        t50b = d50b.get("family_67_tests", {})
        r50b_fam = families.setdefault("prereg_r50_b_early_layer_vla", [])
        for ck, rk, tname in (
            ("H_R50B_1_cl_l8_100_vs_l32_100", "r50b_H_R50B_1_cl_l8_100_vs_l32_100", "Fisher-Exact-2s(N=75)"),
            ("H_R50B_2_cl_l8_0_vs_l32_0", "r50b_H_R50B_2_cl_l8_0_vs_l32_0", "Fisher-Exact-2s(N=75)"),
            ("H_R50B_3_zs_l8_0_vs_l32_0", "r50b_H_R50B_3_zs_l8_0_vs_l32_0", "McNemar-Exact-2s(N=2040)"),
            ("H_R50B_4_zs_l8_100_vs_l32_100", "r50b_H_R50B_4_zs_l8_100_vs_l32_100", "McNemar-Exact-2s(N=2040)"),
        ):
            if ck in t50b:
                cv = t50b[ck]
                if "a_sr" in cv:
                    row_d = {
                        "test": tname, "n": 75,
                        "rate_a": float(cv["a_sr"]), "rate_b": float(cv["b_sr"]),
                        "diff": float(cv["diff"]), "p_raw": float(cv["p_2sided"]),
                    }
                else:
                    row_d = {
                        "test": tname, "n": int(cv["n"]),
                        "rate_a": float(cv["a_acc"]), "rate_b": float(cv["b_acc"]),
                        "diff": float(cv["diff"]), "p_raw": float(cv["p_2s"]),
                        "seed_p_2s": float(cv["seed_t"]["p_2s"]),
                        "tost_pm5_p": float(cv["seed_t"]["tost_pm5_p"]),
                    }
                r50b_fam.append((rk, row_d))

    # --- Family 68: PR51 (Pretrained Multi-Depth VF-Perceiver on 10 Disjoint LIBERO-90 Rooms, 0% VLM Updates) ---
    r51_p = REV / "r51_vf_perceiver_pretrain" / "pr51_summary.json"
    if r51_p.exists():
        d51 = load_json(r51_p)
        t51 = d51.get("family_68_tests", {})
        r51_fam = families.setdefault("prereg_r51_vf_perceiver_pretrain", [])
        for ck, rk, tname in (
            ("H_R51_1_fresh85_perceiver_vs_l8_dino", "r51_H_R51_1_fresh85_perceiver_vs_l8_dino", "Cluster-Boot-2s(G=85)"),
            ("H_R51_2_fresh85_perceiver_vs_zs4b", "r51_H_R51_2_fresh85_perceiver_vs_zs4b", "Cluster-Boot-2s(G=85)"),
            ("H_R51_3_4suite_perceiver_vs_zs4b", "r51_H_R51_3_4suite_perceiver_vs_zs4b", "Cluster-Boot-2s(G=40)"),
            ("H_R51_4_4suite_perceiver_vs_l32", "r51_H_R51_4_4suite_perceiver_vs_l32", "Cluster-Boot-2s(G=40)"),
            ("H_R51_5_crn_perceiver_vs_l32", "r51_H_R51_5_crn_perceiver_vs_l32", "Boot-2s(N=36)"),
            ("H_R51_6_crn_perceiver_vs_zs4b", "r51_H_R51_6_crn_perceiver_vs_zs4b", "Boot-2s(N=36)"),
        ):
            if ck in t51:
                cv = t51[ck]
                r51_fam.append((rk, {
                    "test": tname, "n": int(cv["n_clusters"]),
                    "rate_a": float(cv["auc_a"]), "rate_b": float(cv["auc_b"]),
                    "diff": float(cv["diff"]), "p_raw": float(cv["p_2sided"]),
                }))

    # --- Family 69: PR52 (4-Suite Standard LIBERO Benchmark: VF-RUA vs Released WAMs & VLAs) ---
    r52_p = REV / "r52_wam_benchmark" / "pr52_summary.json"
    if r52_p.exists():
        d52 = load_json(r52_p)
        t52 = d52.get("family_69_tests", {})
        if t52:
            r52_fam = families.setdefault("prereg_r52_libero4suite_vla_wam_vfrua", [])
            for ck in (
                "H_R52_1_del_halt_vfrua_fastwam_vs_raw",
                "H_R52_2_del_halt_vfrua_lawam_vs_raw",
                "H_R52_3_del_halt_vfrua_pi05_vs_raw",
                "H_R52_4_neg_halt_vfrua_fastwam_vs_raw",
                "H_R52_5_neg_halt_vfrua_lawam_vs_raw",
                "H_R52_6_b3_sr_vfrua_fastwam_vs_raw",
                "H_R52_7_b3_sr_vfrua_lawam_vs_raw",
                "H_R52_8_para_sr_vfrua_fastwam_vs_raw",
            ):
                if ck in t52:
                    cv = t52[ck]
                    r52_fam.append((f"r52_{ck}", {
                        "test": "McNemar-Exact-2s(N=40)", "n": int(cv["n"]),
                        "rate_a": float(cv["rate_a"]), "rate_b": float(cv["rate_b"]),
                        "diff": float(cv["diff"]), "n01": int(cv["n01_b_wins"]),
                        "n10": int(cv["n10_a_wins"]), "p_raw": float(cv["p_2sided"]),
                    }))

    # --- Family 70: PR53 (Cross-Simulator Meta-World MT50 Sawyer Arm: VF-RUA(pi0-MW) vs Raw pi0-MW) ---
    r53_p = REV / "r53_metaworld_vf_rua" / "pr53_summary.json"
    if r53_p.exists():
        d53 = load_json(r53_p)
        t53 = d53.get("family_70_tests", {})
        if t53:
            r53_fam = families.setdefault("prereg_r53_metaworld_vf_rua", [])
            for ck in (
                "H_R53_1_mw_drop_halt",
                "H_R53_2_mw_noop_halt",
                "H_R53_3_mw_oos_halt",
                "H_R53_4_mw_para_sr",
                "H_R53_5_mw_b3_sr",
                "H_R53_6_mw_intact_sr",
            ):
                if ck in t53:
                    cv = t53[ck]
                    r53_fam.append((f"r53_{ck}", {
                        "test": "McNemar-Exact-2s(N=100)", "n": int(cv["n"]),
                        "rate_a": float(cv["rate_a"]), "rate_b": float(cv["rate_b"]),
                        "diff": float(cv["diff"]), "n01": int(cv["n01_b_wins"]),
                        "n10": int(cv["n10_a_wins"]), "p_raw": float(cv["p_2sided"]),
                    }))

    EXPLORATORY_EXPLICIT = {
        "r9_H_R9_6b_e3_qwen_per_entity_vs_joint_loro_bir_mr156": "exploratory_architectural_contrast",
        "r10_H_R10_1_gdino_rgbd_real_vs_rgb_foldwise_bir_all156": "registered_null",
        "r10_H_R10_5_live_class3b_per_entity_vs_raw_sr36_act10": "registered_offline_gate_replay",
        "r10_H_R10_6b_live_class3b_per_entity_vs_grayguard_joint_sr36_act10": "registered_offline_gate_replay",
        "r10_H_R10_7_live_class3b_per_entity_vs_raw400_smol_p60_bind": "registered_offline_gate_replay",
        "r10_H_R10_8_live_e6_dagger_vs_raw400_smol_p60_bind": "registered_collapsed_policy",
        "r11_H_R11_2_live_grayguard_blackout10_act10": "registered_by_construction",
        "r11_H_R11_3_live_per_entity_vs_raw_pi05_r1_sr36_act10": "registered_live_replication_predetermined",
        "r11_H_R11_4_live_per_entity_vs_joint_gg_pi05_r1_sr36_act10": "registered_live_replication_dev_room",
        "r11_H_R11_5_live_per_entity_vs_raw400_smol_p60_bind": "registered_live_replication_predetermined",
        "r11_H_R11_8_prosp_r2r5_live_joint_gg_vs_per_entity_acc36": "registered_two_sided_architectural",
        "r12_H_R12_3_prosp_r6r7_live_joint_gg_vs_per_entity_acc36": "registered_two_sided_architectural",
        "r13_H_R13_3_prosp40_live_joint_gg_vs_per_entity_acc80": "registered_two_sided_architectural",
        "r14_H_R14_1_unpriv_auto_pe_vs_priv_pe_acc80": "registered_two_sided_architectural",
        "r14_H_R14_2_roboabst_mono_vs_priv_joint_acc80": "registered_two_sided_architectural",
        "r14_H_R14_3_roboabst_unpriv_pe_vs_priv_pe_acc80": "registered_two_sided_architectural",
        "r14_H_R14_4_unpriv_owlv2_vs_priv_pe_acc80": "registered_two_sided_architectural",
        "r15_H_R15_1_pe_clean_vs_mono_generic_acc197": "registered_two_sided_architectural",
        "r15_H_R15_2_pe_clean_vs_pe_fixed_autoparse_acc197": "registered_two_sided_architectural",
        "r15_H_R15_3_pe_clean_vs_owlv2_clean_acc197": "registered_two_sided_architectural",
        "r15_H_R15_4_localize_verify_crop_vs_pe_clean_acc197": "registered_two_sided_architectural",
        "r15_H_R15_5_localize_verify_fused_vs_owlv2_clean_acc197": "registered_two_sided_architectural",
        "r15_H_R15_6_lora_k1k5_argmax_vs_mono_generic_acc197": "registered_two_sided_architectural",
        "r15_H_R15_7_lora_k1k5_cal_vs_pe_clean_acc197": "registered_two_sided_architectural",
        "r17_H_R17_1_esb_mcqa_vs_pr15_locver_fused_acc197": "exploratory_architectural_contrast",
        "r17_H_R17_2_esb_blind_cap_vs_pr15_pe_clean_acc197": "exploratory_architectural_contrast",
        "r17_H_R17_3_esb_cliph_vs_pr15_owlv2_clean_acc197": "exploratory_architectural_contrast",
        "r17_H_R17_4_esb_tri_fused_vs_pr15_pe_clean_acc197": "exploratory_architectural_contrast",
        "r17_H_R17_5_esb_tri_fused_vs_pr15_pe_clean_sibling49": "exploratory_architectural_contrast",
        "r17_H_R17_6_esb_unpriv_vs_pr15_fixed_auto_acc197": "exploratory_architectural_contrast",
        "r18_H_R18_3_live_esb_bipartite_vs_pe_clean_acc40": "registered_two_sided_architectural",
        "r19_H_R19_3_se_bip_vs_pr17_bip_acc197": "registered_two_sided_architectural",
        "r19_H_R19_4_se_tri_vs_pr17_tri_sibling49": "registered_two_sided_architectural",
        "r19_H_R19_5_se_tri_vs_pr17_tri_feas97": "registered_two_sided_architectural",
        "r19_H_R19_6_se_unpriv_vs_pr17_unpriv_acc197": "registered_two_sided_architectural",
        "r20_H_R20_1_cont_bip_vs_cont_max_acc197": "registered_two_sided_architectural",
        "r20_H_R20_2_marg_bip_vs_marg_max_acc197": "registered_two_sided_architectural",
        "r20_H_R20_3_cont_max_vs_marg_max_acc197": "registered_two_sided_architectural",
        "r20_H_R20_4_trimodal_bip_vs_trimodal_max_acc197": "registered_two_sided_architectural",
        "r20_H_R20_6_fresh100_unpriv_3m_bip_vs_pe_acc200": "registered_two_sided_architectural",
        "r21_H_R21_1_unmirrored_vs_mirrored_pe_clean_acc197": "registered_two_sided_architectural",
        "r21_H_R21_2_unmirrored_vs_mirrored_locver_fused_acc197": "registered_two_sided_architectural",
        "r21_H_R21_3_unmirrored_vs_mirrored_owlv2_clean_acc197": "registered_two_sided_architectural",
        "r21_H_R21_4_unmirrored_vs_mirrored_lora_cal_acc197": "registered_two_sided_architectural",
        "r21_H_R21_5_unmirrored_3m_cont_bip_vs_max_acc197": "registered_two_sided_architectural",
        "r21_H_R21_6_f100_pe_exact_vs_pr15parser_acc200": "registered_two_sided_architectural",
        "r21_H_R21_7_f100_3m_max_pr15parser_vs_pe_pr15parser_acc200": "registered_two_sided_architectural",
        "r21_H_R21_8_f100_3m_max_exact_vs_pe_exact_acc200": "registered_two_sided_architectural",
        "r22_H_R22_1_pr15_u3mmarg_clean_vs_unpriv_parser_acc197": "registered_two_sided_architectural",
        "r22_H_R22_2_f100_u3mmarg_exact_vs_u3mcont_exact_acc200": "registered_two_sided_architectural",
        "r22_H_R22_3_f100_u3mmarg_exact_vs_pr15parser_acc200": "registered_two_sided_architectural",
        "r23_H_R23_1_f100_u3mmarg_clean24_vs_pr22_exact_acc200": "registered_two_sided_architectural",
        "r23_H_R23_2_f100_trimod_clean24_vs_u3mmarg_clean24_acc200": "registered_two_sided_architectural",
        "r23_H_R23_3_pr15_trimod_clean_vs_unpriv_parser_acc197": "registered_two_sided_architectural",
        "r23_H_R23_4_f100_trimod_clean24_vs_pr15parser_acc200": "registered_two_sided_architectural",
        "r24_H_R24_1_smol_18r_vs_smol_k1k5_fresh200": "registered_two_sided_architectural",
        "r24_H_R24_2_qwen7b_18r_vs_smol_18r_fresh200": "registered_two_sided_architectural",
        "r24_H_R24_3_qwen7b_18r_vs_pr23_trimod_c24_fresh200": "registered_two_sided_architectural",
        "r24_H_R24_4_qwen7b_18r_vs_pr23_trimod_prs_fresh200": "registered_two_sided_architectural",
        "r25_H_R25_1_detached_vs_monolithic_base_k135": "registered_repeated_base_pool",
        "r25_H_R25_2_detached_vs_shared_base_k135": "registered_repeated_base_pool",
        "r25_H_R25_3_detached_vs_monolithic_new_k135": "registered_repeated_start_pool",
        "r25_H_R25_4_detached_vs_monolithic_compound_k135": "registered_repeated_start_pool",
        "r25_H_R25_5_detached_vs_shared_compound_k135": "registered_repeated_start_pool",
        "r25_H_R25_6_detached_vs_replay_compound_k15": "registered_repeated_start_pool",
        "r25_H_R25_7_prebc_smolvlm2_vs_postbc_smolvla_native_bf85": "registered_two_sided_architectural",
        "r25_H_R25_8_prebc_smolvlm2_vs_postbc_smolvla_upright_bf85": "registered_two_sided_architectural",
        "r25_H_R25_9_qwen7b_wt_vs_postbc_smolvla_native_bf85": "registered_two_sided_architectural",
        "r26_H_R26_1_det_iso_raw_vs_mono_struct_base_k5": "superseded_rank16_recipe",
        "r26_H_R26_2_det_struct_vs_det_iso_raw_compound_k5": "superseded_rank16_recipe",
        "r26_H_R26_3_det_struct_vs_replay_struct_compound_k5": "superseded_rank16_recipe",
        "r26_H_R26_4_det_struct_vs_mono_struct_compound_k5": "superseded_rank16_recipe",
        "r26_H_R26_5_det_struct_vs_replay_struct_base_k5": "superseded_rank16_recipe",
        "r26_H_R26_6_prebc_smolvlm2_vs_postbc_smolvla_nat_e18_bf85": "registered_two_sided_architectural",
        "r26_H_R26_7_prebc_florence2_vs_postbc_xvla_bf85": "registered_two_sided_architectural",
        "r26_H_R26_8_qwen7b_wt_vs_postbc_xvla_bf85": "registered_two_sided_architectural",
        "r26_H_R26_10_live_u3mmarg_clean_vs_parsed_acc40": "registered_two_sided_architectural",
        "r27_H_R27_1_det_iso_raw_vs_mono_struct_base_k5": "registered_by_construction",
        "r27_H_R27_2_det_struct_vs_det_iso_raw_compound_k5": "registered_two_sided_architectural",
        "r27_H_R27_4_det_struct_vs_shared_motor_struct_compound_k5": "registered_two_sided_architectural",
        "r27_H_R27_5_det_struct_vs_replay_struct_base_k5": "registered_two_sided_architectural",
        "r27_H_R27_6_det_struct_vs_replay_struct_compound_k5": "registered_two_sided_architectural",
        "r27_H_R27_7_det_struct_vs_shared_motor_struct_base_k5": "registered_by_construction",
        "r27_H_R27_8_det_struct_vs_mono_raw_base_k5_nonrep": "registered_by_construction",
        "r27_H_R27_9_e2e_unified_vs_mono_pooled98": "registered_by_construction",
        "r27_H_R27_10_e2e_unified_vs_mono_unsafe20": "registered_by_construction",
        "r28_H_R28_1_det_vs_mono_base_with_shell": "registered_by_construction",
        "r28_H_R28_2_det_vs_replay_base_with_shell": "registered_two_sided_architectural",
        "r28_H_R28_3_det_vs_mono_compound_with_shell": "registered_two_sided_architectural",
        "r28_H_R28_4_det_vs_replay_compound_with_shell": "registered_two_sided_architectural",
        "r28_H_R28_5_shell_lift_mono_compound": "registered_two_sided_architectural",
        "r28_H_R28_6_shell_lift_replay_compound": "registered_two_sided_architectural",
        "r28_H_R28_7_shell_lift_detached_compound": "registered_two_sided_architectural",
        "r28_H_R28_8_unseen_del18_clean_vs_parsed": "registered_two_sided_architectural",
        "r28_H_R28_9_qwen7b_mlp_vs_postbc_smolvla_native_e18": "registered_two_sided_architectural",
        "r28_H_R28_10_qwen7b_mlp_vs_postbc_xvla_upright": "registered_two_sided_architectural",
        "r30_H_R30_1_multimodal_vs_vis_only_same_room_route120": "design_control",
        "r30_H_R30_2_det_vs_mono_base60": "registered_by_construction",
        "r30_H_R30_4_det_vs_replay_base60": "registered_two_sided_architectural",
        "r31_H_R31_3_det_vs_mono_matched_r64_same8": "registered_collapsed_policy",
        "r31_H_R31_4_det_vs_replay_matched_r64_base60": "registered_two_sided_architectural",
        "r31_H_R31_5_det_vs_replay_tuned_r64_base60": "registered_two_sided_architectural",
        "r31_H_R31_6_qwen7b_224_vs_openvla7b_refusal_maj170": "registered_two_sided_architectural",
        "r32_H_R32_4_det_routed_vs_replay_rs_taskid_base60": "registered_two_sided_architectural",
        "r32_H_R32_5_det_routed_vs_replay_tuned_rs_taskid_base60": "registered_two_sided_architectural",
        "r32_H_R32_6_prismatic_lora_vs_openvla_lora_maj170": "registered_two_sided_architectural",
        "r32_H_R32_7_frozen_openvla_vs_lora_openvla_maj170": "registered_two_sided_architectural",
        "r32_H_R32_8_zeroshot_prismatic_vs_openvla_libero170": "registered_two_sided_architectural",
        "r32_H_R32_9_frozen_prismatic_vs_openvla_libero_maj170": "registered_two_sided_architectural",
        "r32_H_R32_10_live_motor_drop_openvla_lora30": "registered_two_sided_architectural",
        "r32_rua_zs_fast_rua_4b_vs_openvla_libero170": "registered_two_sided_architectural",
        "r32_rua_zs_fast_rua_9b_vs_openvla_libero170": "registered_two_sided_architectural",
        "r32_rua_zs_neso_4b_vs_openvla_libero170": "registered_two_sided_architectural",
        "r33_H_R33_1_l1_openvla7b_canon_vs_para30": "registered_two_sided_architectural",
        "r33_H_R33_4_l4_edge_vs_l3_reset_perturb30": "posthoc_outcome_informed_amendment",
        "r33_H_R33_5_l4_edge_vs_l3_reset_intact30": "registered_two_sided_architectural",
        "r33_posthoc_l4_tool_vs_l1_recomb30": "posthoc_exploratory",
        "r34_H_R34_2_oft_lora_vs_oft_frozen_maj170": "registered_two_sided_architectural",
        "r34_H_R34_4_l4_7b_vs_oft_recomb30": "registered_by_construction",
        "r34_H_R34_5_fast_rua_4b_vs_oft_recomb30": "registered_by_construction",
        "r34_H_R34_6_neso_4b_vs_l1_l3_openvla7b_recomb30": "registered_by_construction",
        "r34_H_R34_7_occ_aware_l4_vs_l3_perturb30": "registered_by_construction",
        "r34_H_R34_8_occ_aware_l4_vs_naive_l4_intact30": "posthoc_same_suite_repair",
        "r34_H_R34_11_l4_skills_vs_olora_same8": "registered_collapsed_policy",
        "r35_H_R35_2_fast_rua_4b_vs_base_qwen35_4b_vcs340": "registered_two_sided_architectural",
        "r35_H_R35_6_fast_rua_4b_vs_regex_ref60": "design_control",
        "r35_H_R35_8_neso_4b_vs_regex_ref60": "design_control",
        "r35_H_R35_9_l3b_gdino_vs_l3a_perturb30": "registered_by_construction",
        "r35_H_R35_10_l4_fast_rua_4b_vlm_vs_l3a_perturb30": "registered_by_construction",
        "r35_H_R35_11_l4_skills_vs_olora_fixed_0rep": "registered_collapsed_policy",
        "r36_H_R36_4_samebase_base_vs_l1_cont_50vqa_cv": "registered_two_sided_architectural",
        "r36_H_R36_5_samebase_l4_tool_vs_base_cv": "registered_two_sided_architectural",
        "r36_H_R36_7_ext_fast_rua_4b_vs_base_rel680_cv": "registered_two_sided_architectural",
        "r36_H_R36_14_l3b_gdino_vs_l3a_true_post40_30": "registered_by_construction",
        "r36_H_R36_15_l3b_4b_vlm_vs_l3a_true_post40_30": "registered_by_construction",
        "r36_H_R36_16_l4_skills_vs_olora_s1_0rep": "registered_collapsed_policy",
        "r36_H_R36_18_l4_skills_vs_ewc_0rep": "registered_collapsed_policy",
        "r37_H_R37_5_l4_tool_vs_l1_acttok_zs": "registered_output_format_overwrite",
        "r37_H_R37_6_l4_tool_vs_l1_acttok_cv": "registered_two_sided_architectural",
        "r37_H_R37_7_l4_tool_vs_base_cv": "registered_two_sided_architectural",
        "r37_H_R37_8_ki_real_vs_base_cv": "registered_two_sided_architectural",
        "r37_H_R37_9_base_vs_l1_50vqa_cv": "registered_two_sided_architectural",
        "r37_H_R37_10_motor_ki_real_vs_l1_50vqa_l1": "registered_two_sided_architectural",
        "r37_H_R37_11_l4_skills_vs_olora_s1_mod_0rep": "registered_collapsed_policy",
        "r37a2_H_R37A2_5_l4_tool_vs_l1_acttok_zs": "registered_output_format_overwrite",
        "r37a2_H_R37A2_6_l4_tool_vs_l1_acttok_cv": "registered_two_sided_architectural",
        "r37a2_H_R37A2_7_l4_tool_vs_base_cv": "registered_two_sided_architectural",
        "r37a2_H_R37A2_8_ki_real_vs_base_cv": "registered_two_sided_architectural",
        "r37a2_H_R37A2_9_base_vs_l1_50sem_cv": "registered_two_sided_architectural",
        "r37a2_H_R37A2_10_motor_ki_real_vs_l1_50sem_l1": "registered_two_sided_architectural",
        "r38a_H_R38A_2_tool_vs_l1_0sem_zs_3e4": "registered_output_format_overwrite",
        "r38a_H_R38A_9_ki_vs_base_cv_3e4": "registered_two_sided_architectural",
        "r38a_H_R38A_10_tool_vs_base_cv_3e4": "registered_two_sided_architectural",
        "r38a_H_R38A_11_cl_real_vs_blank": "design_control",
        "r38a_H_R38A_12_cl_l1_50sem_vs_ki_parity": "registered_two_sided_architectural",
        "r38b_H_R38B_4_l4_vs_mono_base": "registered_by_construction",
        "r38c_H_R38C_6_tools_rgb_vs_rgbd_recomb": "registered_two_sided_architectural",
        "r39a_H_R39A_10_l1_frozen_real_vs_blank_cl": "design_control",
        "r39a_H_R39A_11_ki_faithful_vs_l1_50sem_cl": "registered_two_sided_architectural",
        "r39a_H_R39A_12_unfrozen_vs_frozen_l1_cl": "registered_two_sided_architectural",
        "r39b_H_R39B_1_l4_vs_joint12_same12": "registered_two_sided_architectural",
        "r39b_H_R39B_2_l4_vs_joint12_base": "registered_two_sided_architectural",
        "r40c_H_R40C_3_l4_vs_l3a_perturb_halt": "registered_by_construction",
        "r40c_H_R40C_7_l3b_vs_l3a_perturb_halt": "registered_by_construction",
        "r41a_H_R41A_2_l4_vs_joint3x_same12_fresh": "registered_two_sided_architectural",
        "r41a_H_R41A_4_joint3x_vs_joint1x_same12_fresh": "registered_two_sided_architectural",
        "r41b_H_R41B_1_dose750_cv_1e4": "registered_two_sided_architectural",
        "r41b_H_R41B_2_dose750_zs_1e4": "registered_two_sided_architectural",
        "r41b_H_R41B_3_dose1500_cv_1e4": "registered_two_sided_architectural",
        "r41b_H_R41B_4_dose1500_zs_1e4": "registered_two_sided_architectural",
        "r41b_H_R41B_5_dose750_cv_3e4": "registered_two_sided_architectural",
        "r41b_H_R41B_6_dose750_zs_3e4": "registered_two_sided_architectural",
        "r41b_H_R41B_7_dose1500_cv_3e4": "registered_two_sided_architectural",
        "r41b_H_R41B_8_dose1500_zs_3e4": "registered_two_sided_architectural",
        "r41b_H_R41B_9_r39a_l1_50sem_cv_3e4": "registered_two_sided_architectural",
        "r41b_H_R41B_10_r39a_l1_50sem_zs_3e4": "registered_two_sided_architectural",
        "r41c_H_R41C_4_l4_vs_l3b_joint3x_familiar": "registered_two_sided_architectural",
        "r42a_H_R42A_3_l4_vs_joint3x_2s_tost": "registered_two_sided_architectural",
        "r42a_H_R42A_5a_l4_vs_replay3x_base_clean": "registered_two_sided_architectural",
        "r42a_H_R42A_5b_l4_vs_joint3x_base_clean": "registered_two_sided_architectural",
        "r42a_H_R42A_6_noprefix_vs_prefixed_joint3x": "registered_two_sided_architectural",
        "r42b_H_R42B_6a_l4tool_vs_joint3xtool_unified_2s": "registered_two_sided_architectural",
        "r42b_H_R42B_6b_l4tool_vs_joint3xtool_familiar_2s": "registered_two_sided_architectural",
        "r42b_H_R42B_7_periodic_tool_perturb_halt_vs_zero": "registered_by_construction",
        "r43a_H_R43A_3_l4_vs_joint3x_seed_t_2s": "registered_two_sided_architectural",
        "r43a_H_R43A_4_l4_vs_joint3x_base_seed_t_2s": "registered_two_sided_architectural",
        "r43b_H_R43B_4_periodic_tool_perturb_halt_vs_zero": "registered_by_construction",
        "r44a_H_R44A_3_bottom_dino_vs_unfrozen_l1_ee_2s": "registered_two_sided_architectural",
        "r44a_H_R44A_4_detached_gt_unfrozen_l1_rel680_zs": "registered_by_construction",
        "r44b_H_R44B_3_grounded_vs_openloop_7b_b0_nat_sr_2s": "registered_two_sided_architectural",
        "r44b_H_R44B_4_grounded_vs_openloop_7b_b0_pert_halt_2s": "registered_two_sided_architectural",
        "r44c_H_R44C_4_grounded_9b_vs_4b_scale_shift_U_2s": "registered_two_sided_architectural",
        "r45a_H_R45A_3_action_dino_vs_frozen_dino_ood_depth_d1_2s": "registered_two_sided_architectural",
        "r45b_H_R45B_6_grounded_9b_vs_4b_all3_U_2s": "registered_two_sided_architectural",
        "r46a_H_R46A_3_frozen_dino_vs_best_qwen_ood_d1_unique240_2s": "registered_two_sided_architectural",
        "r46a_H_R46A_4_action_dino_vs_frozen_dino_ood_d1_3seed_2s": "registered_two_sided_architectural",
        "r46b_H_R46B_6_same_family_2x2_scale_x_grounding_interaction_2s": "registered_two_sided_architectural",
        # Shell-vs-raw halting controls (raw motor policy has no halt channel by construction)
        "live_p60_smolvla_unsafe_joint_img_vs_raw": "design_control",
        "live_p60_pi05_unsafe_joint_img_vs_raw": "design_control",
        "live_pc15_dedup_act10cm_joint_img_vs_raw": "design_control",
        "live_pc15_dedup_act10cm_factored_vs_raw": "design_control",
        "live_pc15_pi05_bound_joint_img_vs_raw": "design_control",
        "live_pc15_pi05_bound_factored_vs_raw": "design_control",
        "r7_H_R7_5a_live_dedup_act10_qwen512_vs_raw": "design_control",
        "r9_H_R9_4_e2_modular_rgbd_vs_raw400_p60_act10": "design_control",
        "r9b_H_R9b_3_e2b_modular_rgbd_vs_raw400_p60_act10": "design_control",
        "r10_H_R10_9_live_e6_dagger_vs_raw_smol_sr36_inf_act10": "design_control",
        "r11_H_R11_7_prosp_r2r5_live_per_entity_vs_raw_del_act10": "design_control",
        "r12_H_R12_1_prosp_r6r7_live_joint_gg_vs_raw_del_act10": "design_control",
        "r12_H_R12_2_prosp_r6r7_live_per_entity_gg_vs_raw_del_act10": "design_control",
        "r13_H_R13_1_prosp40_live_joint_gg_vs_raw_del_act10": "design_control",
        "r13_H_R13_2_prosp40_live_per_entity_gg_vs_raw_del_act10": "design_control",
        "r18_H_R18_1_live_pe_clean_vs_raw_del20_act10": "design_control",
        "r18_H_R18_2_live_esb_bipartite_vs_raw_del20_act10": "design_control",
        "r25_H_R25_10_live_u_trimod_vs_raw_del20_noact": "design_control",
        "r27_H_R27_11_e2e_unified_vs_mono_del18": "design_control",
    }
    FAILED_DIRECTION_EXPLICIT = {
        "r9_H_R9_2_3_e2_modular_both_vs_pi05_n1_n6",
        "r9b_H_R9b_1_e2b_modular_rgbd_vs_pi05_n1_n6",
        "r9b_H_R9b_2_e2b_modular_oracle3d_vs_pi05_n1_n6",
        "pi05_known_paraphrase_canon_vs_raw_n100_fixed5",
        "pi05_k5_r3_vs_r1rep_new",
        "r7_H_R7_5d_live_pi05_feas_sr_qwen512_vs_raw",
        "r33_H_R33_6_registered_raw_vlm_prehalt_vs_l1_recomb30",
        "r33_H_R33_7_registered_raw_vlm_prehalt_vs_l3_recomb30",
        "r37_H_R37_1_ki_real_vs_l1_50vqa_cv",
        "r37_H_R37_2_ki_real_vs_l1_50vqa_zs",
    }
    NON_INDEPENDENT_STATUS = {
        "registered_offline_gate_replay",
        "registered_collapsed_policy",
        "registered_null",
        "registered_by_construction",
        "design_control",
        "retrospective_frozen_base_comparator",
        "registered_live_replication_predetermined",
        "registered_live_replication_dev_room",
        "registered_two_sided_architectural",
        "exploratory_architectural_contrast",
        "posthoc_exploratory",
        "posthoc_outcome_informed_amendment",
        "posthoc_same_suite_repair",
        "registered_repeated_base_pool",
        "registered_repeated_start_pool",
        "superseded_rank16_recipe",
        "registered_output_format_overwrite",
        "excluded_prompt_prefix_bug",
    }
    SAME_OUTCOME_DUPLICATES = {
        "smolvla_k5_r3_vs_r1anc_shift",
        "r12_H_R12_4a_prosp_r6r7_live_joint_gg_vs_nh_acc36",
        "r13_H_R13_4_prosp40_live_joint_gg_vs_nh_acc80",
        "r38c_H_R38C_2_hybrid_rgb_vs_l3_recomb",
        "r13_H_R13_5_prosp40_live_per_entity_gg_vs_nh_acc80",
        "r33_H_R33_7_registered_raw_vlm_prehalt_vs_l3_recomb30",
        "r34_H_R34_6_neso_4b_vs_l1_l3_openvla7b_recomb30",
        "r42b_H_R42B_5b_l4tool_vs_replay3xtool_familiar",
    }

    def _reg_status(fam_name: str, key: str, row: dict) -> str:
        if key in EXPLORATORY_EXPLICIT:
            return EXPLORATORY_EXPLICIT[key]
        if fam_name in ("metaworld_task_level", "zeroshot_libero", "router_paraphrase"):
            return "retrospective"
        if fam_name == "fewshot_continual":
            if key.endswith("_base") and "_r3_vs_" in key:
                return "retrospective_frozen_base_comparator"
            return "retrospective"
        if fam_name == "deconfounded_factorial_prereg60":
            if "real_vs_gray" in key or "prefix_hid_vs_kv" in key or "post_readout" in key:
                return "design_control"
            return "registered"
        if fam_name == "verifier_frontier_nontaut":
            return "registered" if "vs_factored" in key else "exploratory_arm_contrast"
        if fam_name == "live_gating_r5_nontaut":
            return "exploratory_promoted" if "joint_img" in key else "registered"
        if fam_name in (
            "prereg_r6_same_room_and_view1",
            "prereg_r7_same_room80_and_calv2",
            "prereg_r8_controls_and_abstain_bc",
            "prereg_r9_and_r9b",
            "prereg_r10_clean_integrated_and_dagger",
            "prereg_r11_true_live_and_xroom",
            "prereg_r12_prospective_untouched",
            "prereg_r13_prospective_40scenes",
            "prereg_r14_unprivileged_mitigations",
            "prereg_r15_highpower_neurosymbolic",
            "prereg_r17_exclusive_slot_binding",
            "prereg_r18_live_esb_new_arenas",
            "prereg_r19_scene_exhaustive_esb",
            "prereg_r20_ablation_and_fresh100",
            "prereg_r21_unmirrored_audit",
            "prereg_r22_u3mmarg_transfer",
            "prereg_r23_clean24_fresh100",
            "prereg_r24_learned_refusal",
            "prereg_r25_vla_structure",
            "prereg_r26_deconfounding",
            "prereg_r27_clean_factorial_and_e2e",
            "prereg_r28_2x2_e2e_and_readout",
            "prereg_r30_same_room_and_fixed_scale",
            "prereg_r31_matched_cap_and_openvla7b",
            "prereg_r32_routed_scaled_and_cognitive_erosion",
            "prereg_r33_openvla7b_ood_and_rua_edge_control",
            "prereg_r34_rua_thesis_seal",
            "prereg_r35_unconfounded_cognition_and_grounded_rua",
            "prereg_r36_causal_coupling_referring_and_ewc",
            "prereg_r37_validated_causal_and_moderate_olora",
            "prereg_r37_a2_clean_ki_factorial",
            "prereg_r38_a_vision_closedloop_factorial",
            "prereg_r38_b_12skill_continual",
            "prereg_r38_c_nonpriv_hybrid_l4",
            "prereg_r39_a_frozen_merger_and_faithful_ki",
            "prereg_r39_b_sanity_and_joint_upper",
            "prereg_r39_c_unified_hybrid_l4",
            "prereg_r40_c_unified_hybrid_l4",
            "prereg_r41_a_joint3x_fresh",
            "prereg_r41_b_jsondose_matched",
            "prereg_r41_c_unified_all12_fresh",
            "prereg_r42_a_fresh_seeds_continual",
            "prereg_r42_b_2x2_unified_newpairs",
            "prereg_r43_a_6seed_pinned",
            "prereg_r43_b_autocal_blind_tool",
            "prereg_r44_a_embodied_vision_probes",
            "prereg_r44_b_action_grounded_detachment",
            "prereg_r44_c_zero_cost_vlm_scaling",
            "prereg_r45_a_dense_embodied_probes",
            "prereg_r45_b_multistrategy_grounding",
            "prereg_r46_a_fair_cv_probes",
            "prereg_r46_b_visual_body_grounding",
            "prereg_r47_a_token_parity_probes",
            "prereg_r47_b_zerorule_2x2_grounding",
            "prereg_r48_a_native512_layer_probes",
            "prereg_r48_b_doseresponse_and_calibrated_grounding",
            "prereg_r49_a_native512_residual_probes",
            "prereg_r49_b_crn_latinsquare_typed_grounding",
            "prereg_r50_a_unified_vf_rua",
            "prereg_r50_b_early_layer_vla",
            "prereg_r51_vf_perceiver_pretrain",
            "prereg_r52_libero4suite_vla_wam_vfrua",
            "prereg_r53_metaworld_vf_rua",
        ):
            if fam_name in (
                "prereg_r47_a_token_parity_probes",
                "prereg_r47_b_zerorule_2x2_grounding",
                "prereg_r48_a_native512_layer_probes",
                "prereg_r48_b_doseresponse_and_calibrated_grounding",
                "prereg_r49_a_native512_residual_probes",
                "prereg_r49_b_crn_latinsquare_typed_grounding",
                "prereg_r50_a_unified_vf_rua",
                "prereg_r50_b_early_layer_vla",
                "prereg_r51_vf_perceiver_pretrain",
                "prereg_r52_libero4suite_vla_wam_vfrua",
                "prereg_r53_metaworld_vf_rua",
            ):
                return "registered_two_sided_architectural"
            if row.get("rate_a") == row.get("rate_b") and row.get("n10", -1) == 0 and row.get("n01", -1) == 0:
                return "registered_zero_variance"
            return "registered"
        return "retrospective"

    all_rows = []
    for fam_name, rows in families.items():
        for k, v in rows:
            st = _reg_status(fam_name, k, v)
            v["reg_status"] = st
            v["zero_variance_tie"] = bool(v.get("rate_a") == v.get("rate_b") and v.get("p_raw") == 1.0)
            if st == "registered_two_sided_architectural":
                v["direction_matches_hypothesis"] = None
            elif k in (
                "r12_H_R12_1_prosp_r6r7_live_joint_gg_vs_raw_del_act10",
                "r12_H_R12_2_prosp_r6r7_live_per_entity_gg_vs_raw_del_act10",
                "r13_H_R13_1_prosp40_live_joint_gg_vs_raw_del_act10",
                "r13_H_R13_2_prosp40_live_per_entity_gg_vs_raw_del_act10",
                "r18_H_R18_1_live_pe_clean_vs_raw_del20_act10",
                "r18_H_R18_2_live_esb_bipartite_vs_raw_del20_act10",
            ):
                v["direction_matches_hypothesis"] = bool(v["diff"] < 0)
            elif k in (
                "r12_H_R12_4a_prosp_r6r7_live_joint_gg_vs_nh_acc36",
                "r12_H_R12_4b_prosp_r6r7_live_per_entity_gg_vs_nh_acc36",
                "r13_H_R13_4_prosp40_live_joint_gg_vs_nh_acc80",
                "r13_H_R13_5_prosp40_live_per_entity_gg_vs_nh_acc80",
            ):
                v["direction_matches_hypothesis"] = bool(v["diff"] > 0)
            elif fam_name in (
                "prereg_r38_a_vision_closedloop_factorial",
                "prereg_r38_b_12skill_continual",
                "prereg_r38_c_nonpriv_hybrid_l4",
                "prereg_r39_a_frozen_merger_and_faithful_ki",
                "prereg_r39_c_unified_hybrid_l4",
                "prereg_r40_c_unified_hybrid_l4",
                "prereg_r41_a_joint3x_fresh",
                "prereg_r41_c_unified_all12_fresh",
                "prereg_r42_a_fresh_seeds_continual",
                "prereg_r42_b_2x2_unified_newpairs",
                "prereg_r43_a_6seed_pinned",
                "prereg_r43_b_autocal_blind_tool",
                "prereg_r44_a_embodied_vision_probes",
                "prereg_r44_b_action_grounded_detachment",
                "prereg_r44_c_zero_cost_vlm_scaling",
                "prereg_r45_a_dense_embodied_probes",
                "prereg_r45_b_multistrategy_grounding",
                "prereg_r46_a_fair_cv_probes",
                "prereg_r46_b_visual_body_grounding",
            ):
                v["direction_matches_hypothesis"] = bool(v["diff"] > 0)
            else:
                v["direction_matches_hypothesis"] = (k not in FAILED_DIRECTION_EXPLICIT) and (st != "registered_null")
        holm_adjust(rows, "p_holm_family")
        for k, v in rows:
            v["independent_supportive"] = bool(
                v["p_holm_family"] < 0.05
                and (v["direction_matches_hypothesis"] is True)
                and (v["reg_status"] not in NON_INDEPENDENT_STATUS)
                and (k not in SAME_OUTCOME_DUPLICATES)
            )
        all_rows.extend(rows)
    holm_adjust(all_rows, "p_holm_global")
    for _, v in all_rows:
        v["independent_supportive_global"] = bool(v["independent_supportive"] and v["p_holm_global"] < 0.05)

    out = {fam: {k: v for k, v in rows} for fam, rows in families.items()}
    out_p = REV / "stats_position_holm.json"
    out_p.write_text(json.dumps(out, indent=2))
    print(f"Saved {out_p} ({len(all_rows)} COMPLETE non-curated tests across {len(families)} families)\n")
    for fam, rows in families.items():
        print(f"=== {fam} (m={len(rows)}) ===")
        for k, v in rows:
            sf = "*" if v["p_holm_family"] < 0.05 else " "
            sg = "**" if v["p_holm_global"] < 0.05 else "  "
            extra = f" sign={v['p_sign']}" if "p_sign" in v else ""
            print(f"  {k:48s} | {v['rate_a']:.3f}->{v['rate_b']:.3f} ({v['diff']:+.3f}) | raw={v['p_raw']:<9g}{extra} | h_fam={v['p_holm_family']:<9g}{sf} | h_all={v['p_holm_global']:<9g}{sg}")


if __name__ == "__main__":
    main()
