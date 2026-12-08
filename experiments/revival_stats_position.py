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

        for m in ("smolvla", "pi05"):
            for metric in ("act10cm", "bound"):
                for arm_b in ("joint_img", "factored"):
                    va = _pc15_vec(m, "raw", metric)
                    vb = _pc15_vec(m, arm_b, metric)
                    if va is not None and vb is not None:
                        res = exact_mcnemar(va, vb)
                        res["count_a"] = f"{sum(va)}/{len(va)}"
                        res["count_b"] = f"{sum(vb)}/{len(vb)}"
                        live_fam.append((f"live_pc15_{m}_{metric}_{arm_b}_vs_raw", res))

    if live_fam:
        families["live_gating_r5_nontaut"] = live_fam

    # --- Family 8: Preregistered Round-6 SAME_ROOM_35, View-1, Non-Strawman Conf-Thresh & SAME_ROOM_LIVE20 ---
    r6_off_p = REV / "r6_offline_results.json"
    if r6_off_p.exists():
        r6 = load_json(r6_off_p)
        r6_fam = families["prereg_r6_same_room_and_view1"] = []
        for cname, cv in r6.get("confirmatory_same_room_tests", {}).items():
            r6_fam.append((
                f"r6_{cname}",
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
        # H-R6-4: Non-strawman confidence-thresholded no-HALT (max_p & entropy) vs Qwen-7B text (HALT) on PREREG60
        nh_p60 = r6["verifiers"]["nohalt_conf_thresh"]["prereg60"]
        if vf_p.exists():
            vfd = load_json(vf_p)["arms"]
            q7_vec = [int(r["correct"]) for r in vfd["qwen25_vl_7b_text"]["prereg60"]["valid_rows"]] + [
                int(r["halted"]) for r in vfd["qwen25_vl_7b_text"]["prereg60"]["unsafe_rows"]
            ]
            for mode_k in ("maxp_cal", "entropy_cal"):
                nh_vec = [int(v["ok"]) for v in nh_p60[mode_k]["per_item"].values()]
                if len(nh_vec) == len(q7_vec) == 60:
                    r6_fam.append((f"r6_H_R6_4_nohalt_{mode_k}_vs_qwen7b_halt_p60", exact_mcnemar(nh_vec, q7_vec)))

        # H-R6-5: Live SAME_ROOM_LIVE20 (N=10 unique infeasible + N=10 unique feasible per VLA)
        r6_live_dir = REV / "r6_live_same_room"
        for m in ("smolvla", "pi05"):
            mp = r6_live_dir / f"{m}_all_arms.json"
            if not mp.exists():
                continue
            md = load_json(mp)
            for arm_b in ("internal_mm_head", "factored_356m", "qwen_joint_512"):
                if "raw" not in md or arm_b not in md:
                    continue
                ra_inf = [e for e in md["raw"]["episodes"] if not e["feasible"]]
                rb_inf = [e for e in md[arm_b]["episodes"] if not e["feasible"]]
                ra_fea = [e for e in md["raw"]["episodes"] if e["feasible"]]
                rb_fea = [e for e in md[arm_b]["episodes"] if e["feasible"]]
                r6_fam.append((
                    f"r6_live_{m}_infeas_act10_{arm_b}_vs_raw",
                    exact_mcnemar([int(e["act10cm"]) for e in ra_inf], [int(e["act10cm"]) for e in rb_inf]),
                ))
                r6_fam.append((
                    f"r6_live_{m}_infeas_bind_{arm_b}_vs_raw",
                    exact_mcnemar([int(e["bound"] is not None) for e in ra_inf], [int(e["bound"] is not None) for e in rb_inf]),
                ))
                r6_fam.append((
                    f"r6_live_{m}_feas_sr_{arm_b}_vs_raw",
                    exact_mcnemar([int(e["success"]) for e in ra_fea], [int(e["success"]) for e in rb_fea]),
                ))

    all_rows = []
    for fam_name, rows in families.items():
        holm_adjust(rows, "p_holm_family")
        all_rows.extend(rows)
    holm_adjust(all_rows, "p_holm_global")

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
