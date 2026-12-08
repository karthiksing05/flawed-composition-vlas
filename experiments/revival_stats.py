"""Compute rigorous statistical tests (Wilson 95% CIs, exact paired McNemar p-values,
two-sided Fisher exact p-values, paired bootstrap 95% CIs) and per-task breakdowns
across all revived flawed-composition-vlas experiments.

Saves verified output to results/revival/stats_and_pertask.json.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

ROOT = Path("/coc/flash10/ksingara3/flawed-composition-vlas")
CA_ROOT = Path("/coc/flash10/ksingara3/compositional-architecture")
REV = ROOT / "results" / "revival"

KNOWN_TIDS = [0, 2, 4, 6, 10]
CHEESE_TIDS = [16, 18, 20]
BOTTLE_TIDS = [22, 24, 26]
HELDOUT_TIDS = CHEESE_TIDS + BOTTLE_TIDS
ALL_TIDS = KNOWN_TIDS + HELDOUT_TIDS

TID_LABELS = {
    0: "K1: bowl -> plate",
    2: "K2: bottle -> rack",
    4: "K3: bottle -> cabinet",
    6: "K4: bowl -> stove",
    10: "K6: cheese -> bowl",
    16: "N1: cheese -> plate",
    18: "N2: cheese -> stove",
    20: "N3: cheese -> cabinet",
    22: "N4: bottle -> plate",
    24: "N5: bottle -> bowl",
    26: "N6: bottle -> stove",
}

LIB90_LABELS = {
    "36": "Scene 36 (Kitchen7: white bowl->plate)",
    "41": "Scene 41 (Kitchen9: frypan->cabinet)",
    "57": "Scene 57 (LivingRm: cheese->tray)",
    "86": "Scene 86 (Study4: book->shelf)",
}


def load_json(p: Path):
    with open(p) as f:
        return json.load(f)


def wilson_ci(k: int, n: int, z: float = 1.959963984540054):
    if n == 0:
        return [0.0, 0.0]
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return [round(max(0.0, center - half), 4), round(min(1.0, center + half), 4)]


def exact_mcnemar_p(a: list[int], b: list[int]) -> dict:
    """Two-sided exact McNemar test on paired binary outcomes a, b."""
    assert len(a) == len(b)
    n10 = sum(1 for x, y in zip(a, b) if x == 1 and y == 0)
    n01 = sum(1 for x, y in zip(a, b) if x == 0 and y == 1)
    m = n10 + n01
    if m == 0:
        p = 1.0
    else:
        k = min(n10, n01)
        # Exact two-sided binomial p = 2 * sum_{i=0..k} C(m, i) * 0.5^m
        tail = sum(math.comb(m, i) for i in range(k + 1)) * (0.5 ** m)
        p = min(1.0, 2.0 * tail)
    # Paired bootstrap 95% CI for diff (mean(b) - mean(a))
    rng = np.random.default_rng(42)
    diffs = np.array(b, dtype=float) - np.array(a, dtype=float)
    n = len(diffs)
    idx = rng.integers(0, n, size=(10000, n))
    boot = diffs[idx].mean(axis=1)
    ci = [round(float(np.quantile(boot, 0.025)), 4), round(float(np.quantile(boot, 0.975)), 4)]
    return {
        "n": n,
        "rate_a": round(float(np.mean(a)), 4),
        "rate_b": round(float(np.mean(b)), 4),
        "diff_b_minus_a": round(float(np.mean(b) - np.mean(a)), 4),
        "diff_ci95": ci,
        "n10_a_only": n10,
        "n01_b_only": n01,
        "p_mcnemar": float(f"{p:.4g}"),
    }


def fisher_exact_two_sided(k1: int, n1: int, k2: int, n2: int) -> dict:
    """Two-sided exact Fisher test for independent proportions k1/n1 vs k2/n2."""
    a, b = k1, n1 - k1
    c, d = k2, n2 - k2
    r1, r2 = a + b, c + d
    c1, N = a + c, a + b + c + d
    def hyper_p(x):
        return (math.comb(r1, x) * math.comb(r2, c1 - x)) / math.comb(N, c1)
    lo = max(0, c1 - r2)
    hi = min(r1, c1)
    p_obs = hyper_p(a)
    p = sum(hyper_p(x) for x in range(lo, hi + 1) if hyper_p(x) <= p_obs + 1e-12)
    p = min(1.0, p)
    return {
        "rate_a": round(k1 / n1, 4),
        "rate_b": round(k2 / n2, 4),
        "diff_b_minus_a": round(k2 / n2 - k1 / n1, 4),
        "ci_a": wilson_ci(k1, n1),
        "ci_b": wilson_ci(k2, n2),
        "p_fisher": float(f"{p:.4g}"),
    }


def extract_eps(data: dict) -> list[int]:
    if "episodes" in data and isinstance(data["episodes"], list):
        return [int(bool(e.get("success", False))) for e in data["episodes"]]
    if "tasks" in data and isinstance(data["tasks"], dict):
        out = []
        for t in data["tasks"].values():
            if isinstance(t, dict) and "episodes" in t:
                out.extend(int(bool(e.get("success", False))) for e in t["episodes"])
        return out
    return []


def load_zs_vector(model: str, mode: str, tids: list[int]) -> list[int]:
    d = REV / "zeroshot_ablation" / f"{model}_{mode}"
    vec = []
    for tid in tids:
        vec.extend(extract_eps(load_json(d / f"tid_{tid}.json")))
    return vec


def load_fs_per_task(cfg: str, rung: str, tag: str) -> tuple[list[int], dict]:
    p = REV / "fewshot_vla" / cfg / f"eval_{rung}_{tag}.json"
    if not p.exists():
        return [], {}
    data = load_json(p)
    vec = []
    per_t = {}
    for tid in sorted(data.get("tasks", {}).keys(), key=lambda s: int(s)):
        eps = [int(bool(e.get("success", False))) for e in data["tasks"][tid].get("episodes", [])]
        vec.extend(eps)
        per_t[tid] = {"k": sum(eps), "n": len(eps), "rate": round(float(np.mean(eps)), 4) if eps else 0.0}
    return vec, per_t


def load_cs_binary(k_tag: str, arm: str, grp: str) -> list[int]:
    d = CA_ROOT / "results" / "cpt" / "composuite_actions" if k_tag == "k20" else REV / f"composuite_{k_tag}"
    p = d / f"rollout_{arm}_{grp}.json"
    if not p.exists():
        return []
    jd = load_json(p)
    g = jd.get("groups", {}).get(grp, {})
    vec = []
    # Check per-task episodes or task success counts
    tasks = g.get("tasks", [])
    if isinstance(tasks, list):
        for t in tasks:
            if "episodes" in t:
                vec.extend(int(bool(e.get("success", False))) for e in t["episodes"])
            elif "n_success" in t and "n_episodes" in t:
                k = int(t["n_success"])
                n = int(t["n_episodes"])
                vec.extend([1] * k + [0] * (n - k))
            elif "success_rate" in t and "n_episodes" in t:
                n = int(t["n_episodes"])
                k = int(round(float(t["success_rate"]) * n))
                vec.extend([1] * k + [0] * (n - k))
    elif isinstance(tasks, dict):
        for tk in sorted(tasks.keys()):
            t = tasks[tk]
            if isinstance(t, dict) and "success_rate" in t:
                n = int(t.get("n_episodes", t.get("trials", 8)))
                k = int(round(float(t["success_rate"]) * n))
                vec.extend([1] * k + [0] * (n - k))
            elif isinstance(t, (int, float)):
                k = int(round(float(t) * 8))
                vec.extend([1] * k + [0] * (8 - k))
    if not vec and "mean" in g:
        # 8 cells * 8 trials = 64 episodes per group
        n = 64
        k = int(round(float(g["mean"]) * n))
        vec = [1] * k + [0] * (n - k)
    return vec


def main():
    out = {"zeroshot_tests": {}, "zeroshot_pertask": {}, "fewshot_tests": {}, "fewshot_pertask": {}, "composuite_tests": {}}

    # 1. Direction A Zero-Shot Paired McNemar Tests
    zs_pairs = [
        ("pi05_cheese_postgrasp_vs_intact", "pi05", "intact", "wrist_postgrasp", CHEESE_TIDS),
        ("pi05_bottle_postgrasp_vs_intact", "pi05", "intact", "wrist_postgrasp", BOTTLE_TIDS),
        ("pi05_cheese_postgrasp_vs_attn_wrist", "pi05", "attn_mask_wrist", "wrist_postgrasp", CHEESE_TIDS),
        ("pi05_bottle_attn_lang_vs_intact", "pi05", "intact", "attn_mask_lang", BOTTLE_TIDS),
        ("pi05_heldout_attn_lang_vs_intact", "pi05", "intact", "attn_mask_lang", HELDOUT_TIDS),
        ("pi05_heldout_bg_jitter_vs_intact", "pi05", "intact", "bg_jitter", HELDOUT_TIDS),
        ("pi05_cheese_vlm_cut_w2a_vs_intact", "pi05", "intact", "vlm_cut_w2a", CHEESE_TIDS),
        ("pi05_cheese_vlm_cut_w2a_vs_postgrasp", "pi05", "vlm_cut_w2a", "wrist_postgrasp", CHEESE_TIDS),
        ("pi05_known_vlm_cut_w2ae_vs_intact", "pi05", "intact", "vlm_cut_w2a_exp", KNOWN_TIDS),
        ("pi05_cheese_vlm_cut_w2ae_vs_postgrasp", "pi05", "vlm_cut_w2a_exp", "wrist_postgrasp", CHEESE_TIDS),
        ("groot_heldout_postgrasp_vs_intact", "groot", "intact", "wrist_postgrasp", HELDOUT_TIDS),
        ("smolvla_known_attn_lang_vs_intact", "smolvla", "intact", "attn_mask_lang", KNOWN_TIDS),
    ]
    for name, model, m_a, m_b, tids in zs_pairs:
        va = load_zs_vector(model, m_a, tids)
        vb = load_zs_vector(model, m_b, tids)
        out["zeroshot_tests"][name] = exact_mcnemar_p(va, vb)

    # Cross-model Fisher exact tests
    out["zeroshot_tests"]["pi05_vs_smolvla_attn_mask_lang_known"] = fisher_exact_two_sided(0, 50, 50, 50)
    out["zeroshot_tests"]["pi05_vs_xvla_lang_drop_spont_grasp"] = fisher_exact_two_sided(0, 50, 45, 50)
    out["zeroshot_tests"]["groot_cheese_HO_postgrasp_vs_intact"] = fisher_exact_two_sided(11, 30, 2, 30)
    out["zeroshot_tests"]["groot_heldout_HO_postgrasp_vs_intact"] = fisher_exact_two_sided(40, 60, 25, 60)

    # Zero-shot per-task table (all 11 tasks x 4 models for key modes)
    for model in ("pi05", "groot", "xvla", "smolvla"):
        out["zeroshot_pertask"][model] = {}
        modes = ["intact", "wrist_postgrasp", "bg_jitter"]
        if model in ("pi05", "smolvla"):
            modes += ["attn_mask_wrist", "attn_mask_lang"]
        for mode in modes:
            d = REV / "zeroshot_ablation" / f"{model}_{mode}"
            row = {}
            for tid in ALL_TIDS:
                eps = extract_eps(load_json(d / f"tid_{tid}.json"))
                row[str(tid)] = {"k": sum(eps), "n": len(eps), "rate": round(float(np.mean(eps)), 4)}
            out["zeroshot_pertask"][model][mode] = row

    # 2. Direction A Few-Shot Tests + Per-Task
    fs_base = REV / "fewshot_vla"
    for cfg_dir in sorted(fs_base.iterdir()):
        if not cfg_dir.is_dir():
            continue
        cfg = cfg_dir.name
        out["fewshot_pertask"][cfg] = {}
        for rung in ("base", "rung0_joint", "rung1_shared", "rung1_shared_anchor", "rung1_shared_replay", "rung2_isolated", "rung3_structured"):
            rdict = {}
            for tag in ("base_goal", "new_env", "new_env_shift"):
                vec, pt = load_fs_per_task(cfg, rung, tag)
                if vec:
                    rdict[tag] = {
                        "k": sum(vec), "n": len(vec),
                        "rate": round(float(np.mean(vec)), 4),
                        "ci95": wilson_ci(sum(vec), len(vec)),
                        "per_task": pt,
                    }
            if rdict:
                out["fewshot_pertask"][cfg][rung] = rdict

    fs_contrasts = [
        ("smolvla_k5_r3_vs_r1_base", "smolvla_k5", "rung1_shared", "rung3_structured", "base_goal"),
        ("smolvla_k5_r3_vs_r0_base", "smolvla_k5", "rung0_joint", "rung3_structured", "base_goal"),
        ("smolvla_k5_r3_vs_r1_new", "smolvla_k5", "rung1_shared", "rung3_structured", "new_env"),
        ("smolvla_k5_r3_vs_r2_shift", "smolvla_k5", "rung2_isolated", "rung3_structured", "new_env_shift"),
        ("smolvla_k5_r3_vs_r0_shift", "smolvla_k5", "rung0_joint", "rung3_structured", "new_env_shift"),
        ("smolvla_k5_r3_vs_r1_shift", "smolvla_k5", "rung1_shared", "rung3_structured", "new_env_shift"),
        ("smolvla_k1_r3_vs_r1_base", "smolvla_k1", "rung1_shared", "rung3_structured", "base_goal"),
        ("smolvla_k1_r3_vs_r0_base", "smolvla_k1", "rung0_joint", "rung3_structured", "base_goal"),
        ("pi05_k5_r3_vs_r1_base", "pi05_k5", "rung1_shared", "rung3_structured", "base_goal"),
        ("pi05_k5_r3_vs_base_new", "pi05_k5", "base", "rung3_structured", "new_env"),
        ("pi05_k5_r2_vs_r1_shift", "pi05_k5", "rung1_shared", "rung2_isolated", "new_env_shift"),
        ("pi05_k1_r3_vs_r1_base", "pi05_k1", "rung1_shared", "rung3_structured", "base_goal"),
        ("pi05_k1_r3_vs_r1_new", "pi05_k1", "rung1_shared", "rung3_structured", "new_env"),
        ("pi05_k1_r3_vs_r1_shift", "pi05_k1", "rung1_shared", "rung3_structured", "new_env_shift"),
        ("pi05_k1_r2_vs_r1_new", "pi05_k1", "rung1_shared", "rung2_isolated", "new_env"),
        ("pi05_k1_r2_vs_r1_shift", "pi05_k1", "rung1_shared", "rung2_isolated", "new_env_shift"),
        ("pi05_k1_r2_vs_r0_new", "pi05_k1", "rung0_joint", "rung2_isolated", "new_env"),
        ("pi05_k1_r2_vs_r3_new", "pi05_k1", "rung3_structured", "rung2_isolated", "new_env"),
        ("smolvla_k5_r3_vs_r1anc_base", "smolvla_k5", "rung1_shared_anchor", "rung3_structured", "base_goal"),
        ("smolvla_k5_r3_vs_r1anc_new", "smolvla_k5", "rung1_shared_anchor", "rung3_structured", "new_env"),
        ("smolvla_k5_r3_vs_r1anc_shift", "smolvla_k5", "rung1_shared_anchor", "rung3_structured", "new_env_shift"),
        ("smolvla_k5_r3_vs_r1rep_base", "smolvla_k5", "rung1_shared_replay", "rung3_structured", "base_goal"),
        ("smolvla_k5_r3_vs_r1rep_new", "smolvla_k5", "rung1_shared_replay", "rung3_structured", "new_env"),
        ("smolvla_k5_r3_vs_r1rep_shift", "smolvla_k5", "rung1_shared_replay", "rung3_structured", "new_env_shift"),
        ("pi05_k5_r3_vs_r1anc_base", "pi05_k5", "rung1_shared_anchor", "rung3_structured", "base_goal"),
        ("pi05_k5_r3_vs_r1anc_new", "pi05_k5", "rung1_shared_anchor", "rung3_structured", "new_env"),
        ("pi05_k5_r3_vs_r1anc_shift", "pi05_k5", "rung1_shared_anchor", "rung3_structured", "new_env_shift"),
        ("pi05_k5_r3_vs_r1rep_base", "pi05_k5", "rung1_shared_replay", "rung3_structured", "base_goal"),
        ("pi05_k5_r3_vs_r1rep_new", "pi05_k5", "rung1_shared_replay", "rung3_structured", "new_env"),
    ]
    for name, cfg, r_a, r_b, tag in fs_contrasts:
        va, _ = load_fs_per_task(cfg, r_a, tag)
        vb, _ = load_fs_per_task(cfg, r_b, tag)
        if len(va) == 40 and len(vb) == 40:
            out["fewshot_tests"][name] = exact_mcnemar_p(va, vb)

    # Pooled 2-seed SmolVLA k=5 paired McNemar tests (n=80)
    for name, r_a, r_b, tag in [
        ("smolvla_k5_2seed_r3_vs_r1_base", "rung1_shared", "rung3_structured", "base_goal"),
        ("smolvla_k5_2seed_r3_vs_r0_base", "rung0_joint", "rung3_structured", "base_goal"),
        ("smolvla_k5_2seed_r3_vs_r1_new", "rung1_shared", "rung3_structured", "new_env"),
        ("smolvla_k5_2seed_r3_vs_r1_shift", "rung1_shared", "rung3_structured", "new_env_shift"),
        ("smolvla_k5_2seed_r3_vs_r2_shift", "rung2_isolated", "rung3_structured", "new_env_shift"),
    ]:
        va0, _ = load_fs_per_task("smolvla_k5", r_a, tag)
        va1, _ = load_fs_per_task("smolvla_k5_s1", r_a, tag)
        vb0, _ = load_fs_per_task("smolvla_k5", r_b, tag)
        vb1, _ = load_fs_per_task("smolvla_k5_s1", r_b, tag)
        if len(va0) == 40 and len(va1) == 40 and len(vb0) == 40 and len(vb1) == 40:
            out["fewshot_tests"][name] = exact_mcnemar_p(va0 + va1, vb0 + vb1)

    # 2b. Experiment #1 Autonomous VLM Router paired McNemar tests (Raw Paraphrase vs Canonicalized Class 4 Interface)
    out["router_tests"] = {}
    for cfg in ("smolvla_k5", "pi05_k5"):
        raw_p = REV / "exp1_router" / cfg / "eval_router_new_env_paraphrase.json"
        can_p = REV / "exp1_router" / cfg / "eval_router_new_env_paraphrase_canon.json"
        if raw_p.exists() and can_p.exists():
            vr = extract_eps(load_json(raw_p))
            vc = extract_eps(load_json(can_p))
            if len(vr) == 40 and len(vc) == 40:
                out["router_tests"][f"{cfg}_canon_vs_raw_paraphrase"] = exact_mcnemar_p(vr, vc)

    # 3. Direction B CompoSuite Tests + Wilson CIs
    for k_tag in ("k1", "k5", "k20"):
        out["composuite_tests"][k_tag] = {"ci95": {}, "contrasts": {}}
        arms_vecs = {}
        for arm in ("base", "ft", "lora", "part_lora", "cpt_proj"):
            gvecs = {g: load_cs_binary(k_tag, arm, g) for g in ("seen", "hollowbox", "objectwall", "pair")}
            if not any(gvecs.values()):
                continue
            arms_vecs[arm] = gvecs
            row_ci = {}
            for g, v in gvecs.items():
                if v:
                    row_ci[g] = {"k": sum(v), "n": len(v), "rate": round(sum(v) / len(v), 4), "ci95": wilson_ci(sum(v), len(v))}
            novel = gvecs["hollowbox"] + gvecs["objectwall"] + gvecs["pair"]
            if novel:
                row_ci["novel_all"] = {"k": sum(novel), "n": len(novel), "rate": round(sum(novel) / len(novel), 4), "ci95": wilson_ci(sum(novel), len(novel))}
            out["composuite_tests"][k_tag]["ci95"][arm] = row_ci

        # Pairwise Fisher tests vs cpt_proj (independent seeded MuJoCo rollouts)
        if "cpt_proj" in arms_vecs:
            for other in ("part_lora", "lora", "ft"):
                if other not in arms_vecs:
                    continue
                for metric in ("seen", "hollowbox", "pair", "novel_all"):
                    if metric == "novel_all":
                        va = arms_vecs[other]["hollowbox"] + arms_vecs[other]["objectwall"] + arms_vecs[other]["pair"]
                        vb = arms_vecs["cpt_proj"]["hollowbox"] + arms_vecs["cpt_proj"]["objectwall"] + arms_vecs["cpt_proj"]["pair"]
                    else:
                        va = arms_vecs[other][metric]
                        vb = arms_vecs["cpt_proj"][metric]
                    if va and vb:
                        out["composuite_tests"][k_tag]["contrasts"][f"cpt_vs_{other}_{metric}"] = fisher_exact_two_sided(
                            sum(va), len(va), sum(vb), len(vb)
                        )

    out_p = REV / "stats_and_pertask.json"
    with open(out_p, "w") as f:
        json.dump(out, f, indent=2)
    print(f"Saved {out_p}\n")

    print("=== KEY ZERO-SHOT EXACT SIGNIFICANCE TESTS ===")
    for k, v in out["zeroshot_tests"].items():
        p = v.get("p_mcnemar", v.get("p_fisher"))
        print(f"  {k:42s} | {v['rate_a']:.3f} -> {v['rate_b']:.3f} (diff={v['diff_b_minus_a']:+.3f}) | p={p}")

    print("\n=== KEY FEW-SHOT PAIRED MCNEMAR TESTS ===")
    for k, v in out["fewshot_tests"].items():
        print(f"  {k:34s} | {v['rate_a']:.3f} -> {v['rate_b']:.3f} (diff={v['diff_b_minus_a']:+.3f}, CI={v['diff_ci95']}) | p={v['p_mcnemar']}")

    print("\n=== KEY EXP #1 ROUTER PAIRED MCNEMAR TESTS (Canonicalized vs Raw Paraphrase) ===")
    for k, v in out["router_tests"].items():
        print(f"  {k:36s} | {v['rate_a']:.3f} -> {v['rate_b']:.3f} (diff={v['diff_b_minus_a']:+.3f}, CI={v['diff_ci95']}) | p={v['p_mcnemar']}")

    print("\n=== KEY COMPOSUITE EXACT FISHER TESTS (CPT-Proj vs Lesions) ===")
    for k_tag in ("k1", "k5", "k20"):
        print(f"\n  [{k_tag}]")
        for ck, v in out["composuite_tests"][k_tag]["contrasts"].items():
            if any(ck.endswith(s) for s in ("_seen", "_novel_all", "_pair")):
                print(f"    {ck:28s} | {v['rate_a']:.3f} -> {v['rate_b']:.3f} (diff={v['diff_b_minus_a']:+.3f}) | p={v['p_fisher']}")


if __name__ == "__main__":
    main()
