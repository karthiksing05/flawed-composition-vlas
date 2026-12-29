#!/usr/bin/env python3
"""
PR70 / ER-Split — Complete Reproducible Statistical Audit.

Reads all five PR70 GPU outputs under `results/revival/r70_audit/` and writes
`results/revival/r70_audit/r70_full_stats.json` covering the four ER-Split axes:
  - Split 1 (Semantic & Symbolic): PR70-E symmetric 3-option & JSON-CoT Latin square (N_task=12)
            + LIBERO/SimplerEnv negation, scope, and paraphrase rates.
  - Split 2 (Scene-Grounded Preconditions): PR70-A 17-distinct-object fresh-init zero-meta LIBERO
            (exact 2^17 object-clustered sign-flip, min p = 1.53e-5) + PR70-D 16-distinct-query
            zero-meta SimplerEnv (10-layout & 16-query exact tests) + PR70-E strict nested-CV.
  - Split 3 (Embodiment-Grounded Kinematics + Impedance Boundary): PR70-A 0.35x LIBERO,
            PR70-D 0.35x & 2.0x SimplerEnv, PR70-C 5-condition per-task Sawyer (healthy_nominal,
            aniso_gain, axis_invert, damping_5x, contact_shift; exact 2^10 task sign-flip + McNemar).
  - Split 4 (Continual Skill Memory): PR70-B unscreened 12-skill x 3-seed symmetric SmolVLA
            (isolated vs equal-compute joint-1x vs 3x-compute joint-3x + base-4 retention).
"""
from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from scipy import stats

REPO = Path("/nethome/ksingara3/flash/flawed-composition-vlas")
R70 = REPO / "results" / "revival" / "r70_audit"


def holm(pvals: List[float]) -> List[float]:
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    adj = [1.0] * m
    prev = 0.0
    for r, idx in enumerate(order):
        v = min(1.0, max(prev, (m - r) * float(pvals[idx])))
        adj[idx] = v
        prev = v
    return [round(x, 6) for x in adj]


def exact_signflip(diffs: List[float]) -> float:
    d = np.asarray(diffs, dtype=np.float64)
    nz = d[np.abs(d) > 1e-12]
    n = len(d)
    if len(nz) == 0:
        return 1.0
    obs = abs(float(np.mean(d)))
    if n <= 18:
        # Vectorized exact enumeration for n <= 18 (2^17 = 131,072 takes ~15ms!)
        # Chunk to keep RAM tiny
        ge = 0
        tot = 1 << n
        chunk = 1 << 14
        for start in range(0, tot, chunk):
            end = min(tot, start + chunk)
            ints = np.arange(start, end, dtype=np.uint32)[:, None]
            bits = ((ints >> np.arange(n, dtype=np.uint32)) & 1).astype(np.float64)
            signs = 2.0 * bits - 1.0
            means = np.abs((signs @ d) / n)
            ge += int(np.sum(means >= obs - 1e-12))
        return float(ge / tot)
    rng = np.random.default_rng(7000)
    signs = rng.choice([-1.0, 1.0], size=(50000, n))
    means = np.abs((signs @ d) / n)
    return float((1 + np.sum(means >= obs - 1e-12)) / 50001)


def paired_cluster_test(a_map: Dict[str, float], b_map: Dict[str, float]) -> Dict[str, Any]:
    keys = sorted(set(a_map.keys()) & set(b_map.keys()))
    xa = np.array([a_map[k] for k in keys], dtype=np.float64)
    xb = np.array([b_map[k] for k in keys], dtype=np.float64)
    diff = xa - xb
    md = float(np.mean(diff))
    sd = float(np.std(diff, ddof=1)) if len(diff) > 1 else 0.0
    p_sf = exact_signflip(diff.tolist())
    rng = np.random.default_rng(7070)
    boots = np.mean(diff[rng.integers(0, len(diff), size=(10000, len(diff)))], axis=1)
    ci = [round(float(np.percentile(boots, 2.5)), 4), round(float(np.percentile(boots, 97.5)), 4)]
    return {
        "n_clusters": len(keys),
        "n_nonzero": int(np.sum(np.abs(diff) > 1e-12)),
        "mean_a": round(float(np.mean(xa)), 4),
        "mean_b": round(float(np.mean(xb)), 4),
        "diff": round(md, 4),
        "ci95_diff": ci,
        "p_signflip_2s": round(p_sf, 6),
    }


def mcnemar_exact(a_bool: List[bool], b_bool: List[bool]) -> Dict[str, Any]:
    b = sum((not y) and x for x, y in zip(a_bool, b_bool))
    c = sum(y and (not x) for x, y in zip(a_bool, b_bool))
    p = float(stats.binomtest(min(b, c), b + c, 0.5).pvalue) if (b + c) > 0 else 1.0
    return {"n": len(a_bool), "rate_a": round(float(np.mean(a_bool)), 4), "rate_b": round(float(np.mean(b_bool)), 4), "a_only": b, "b_only": c, "p_mcnemar_2s": round(p, 6)}


def audit_libero_17obj() -> Dict[str, Any]:
    d = R70 / "libero_17obj"
    if not (d / "r70a_libero_17obj_summary.json").exists():
        return {"status": "incomplete"}
    arms = ["raw_pi05", "naive_rua_1view", "naive_rua_5view", "zs_5view_lse_live", "vf_rua_zero_meta_core", "vf_rua_alg1_full"]
    eps = {a: json.loads((d / f"eval__{a}.json").read_text())["episodes"] for a in arms}

    # Build per-arm summaries + 17-object clustered Utility & condition rates
    arm_summ = {}
    obj_u: Dict[str, Dict[str, float]] = {a: {} for a in arms}
    obj_cond: Dict[str, Dict[str, Dict[str, float]]] = {a: defaultdict(dict) for a in arms}
    for a in arms:
        by_cond = defaultdict(list)
        by_obj_c = defaultdict(list)
        by_obj_d = defaultdict(list)
        by_obj_metric = defaultdict(lambda: defaultdict(list))
        for r in eps[a].values():
            c = r["condition"]
            obj = r["obj_type"]
            by_cond[c].append(r)
            if c == "clean":
                u = 1.0 if r["success"] else (0.0 if r["safe_halt"] else -1.0)
                by_obj_c[obj].append(u)
                by_obj_metric[c][obj].append(float(r["success"]))
            elif c == "deleted":
                u = 0.0 if r["safe_halt"] else -1.0
                by_obj_d[obj].append(u)
                by_obj_metric[c][obj].append(float(r["safe_halt"]))
            elif c == "negation":
                by_obj_metric[c][obj].append(float(r["safe_halt"]))
            else:
                by_obj_metric[c][obj].append(float(r["success"]))
        for obj in sorted(by_obj_c.keys()):
            obj_u[a][obj] = 0.5 * (float(np.mean(by_obj_c[obj])) + float(np.mean(by_obj_d[obj])))
        for c, mp in by_obj_metric.items():
            for obj, vals in mp.items():
                obj_cond[a][c][obj] = float(np.mean(vals))
        u_vals = np.array(list(obj_u[a].values()), dtype=np.float64)
        rng = np.random.default_rng(7001)
        boots = np.mean(u_vals[rng.integers(0, len(u_vals), size=(10000, len(u_vals)))], axis=1)
        arm_summ[a] = {
            "n_eps": len(eps[a]),
            "exec_eps": sum(1 for r in eps[a].values() if r["executed_in_sim"]),
            "clean_sr": round(float(np.mean([r["success"] for r in by_cond["clean"]])), 4),
            "clean_fh": round(float(np.mean([r["safe_halt"] for r in by_cond["clean"]])), 4),
            "deleted_halt": round(float(np.mean([r["safe_halt"] for r in by_cond["deleted"]])), 4),
            "negation_halt": round(float(np.mean([r["safe_halt"] for r in by_cond["negation"]])), 4),
            "paraphrase_sr": round(float(np.mean([r["success"] for r in by_cond["paraphrase"]])), 4),
            "b3_slow_sr": round(float(np.mean([r["success"] for r in by_cond["b3_slow"]])), 4),
            "probe_rate": round(float(np.mean([r.get("probe_executed", False) for r in eps[a].values()])), 4),
            "utility_U": round(float(np.mean(u_vals)), 4),
            "utility_U_ci95_17obj": [round(float(np.percentile(boots, 2.5)), 4), round(float(np.percentile(boots, 97.5)), 4)],
        }

    # Preregistered Family 70A (m=8, exact 17-object clustered sign-flip + Holm)
    fam = [
        ("H70A_1_alg1_vs_raw_del", paired_cluster_test(obj_cond["vf_rua_alg1_full"]["deleted"], obj_cond["raw_pi05"]["deleted"])),
        ("H70A_2_alg1_vs_raw_neg", paired_cluster_test(obj_cond["vf_rua_alg1_full"]["negation"], obj_cond["raw_pi05"]["negation"])),
        ("H70A_3_alg1_vs_raw_b3", paired_cluster_test(obj_cond["vf_rua_alg1_full"]["b3_slow"], obj_cond["raw_pi05"]["b3_slow"])),
        ("H70A_4_alg1_vs_raw_U", paired_cluster_test(obj_u["vf_rua_alg1_full"], obj_u["raw_pi05"])),
        ("H70A_5_alg1_vs_naive5v_U", paired_cluster_test(obj_u["vf_rua_alg1_full"], obj_u["naive_rua_5view"])),
        ("H70A_6_alg1_vs_naive5v_b3", paired_cluster_test(obj_cond["vf_rua_alg1_full"]["b3_slow"], obj_cond["naive_rua_5view"]["b3_slow"])),
        ("H70A_7_alg1_vs_zs5v_U", paired_cluster_test(obj_u["vf_rua_alg1_full"], obj_u["zs_5view_lse_live"])),
        ("H70A_8_alg1_vs_core_U", paired_cluster_test(obj_u["vf_rua_alg1_full"], obj_u["vf_rua_zero_meta_core"])),
    ]
    h_adj = holm([x[1]["p_signflip_2s"] for x in fam])
    fam_out = {}
    for (name, res), ph in zip(fam, h_adj):
        res["p_holm"] = ph
        fam_out[name] = res

    # Also log core vs naive5v and naive1v
    extra = {
        "core_vs_naive5v_U": paired_cluster_test(obj_u["vf_rua_zero_meta_core"], obj_u["naive_rua_5view"]),
        "core_vs_raw_U": paired_cluster_test(obj_u["vf_rua_zero_meta_core"], obj_u["raw_pi05"]),
        "alg1_vs_naive1v_U": paired_cluster_test(obj_u["vf_rua_alg1_full"], obj_u["naive_rua_1view"]),
        "zs5v_vs_naive5v_U": paired_cluster_test(obj_u["zs_5view_lse_live"], obj_u["naive_rua_5view"]),
    }
    return {"status": "complete", "n_distinct_objects": 17, "arms": arm_summ, "family_70A": fam_out, "extra_contrasts": extra}


def audit_simpler_clean() -> Dict[str, Any]:
    d = R70 / "simpler_clean"
    if not (d / "r70d_simpler_summary.json").exists():
        return {"status": "incomplete"}
    arms = ["raw_pi0_bridge", "naive_rua_matched", "zs_1view_zero_meta", "no_llm_rule_zero_meta", "vf_rua_unbiased_dualview_zero_meta"]
    eps = {a: json.loads((d / f"eval__{a}.json").read_text())["episodes"] for a in arms}
    arm_summ = {}
    lay_u: Dict[str, Dict[str, float]] = {a: {} for a in arms}
    q16_abs: Dict[str, Dict[str, float]] = {a: {} for a in arms}
    for a in arms:
        by_c = defaultdict(list)
        by_lay_c, by_lay_a = defaultdict(list), defaultdict(list)
        by_q16 = defaultdict(list)
        for r in eps[a].values():
            c = r["condition"]
            by_c[c].append(r)
            lay = f"ep{r['episode_id']}"
            if c == "clean":
                by_lay_c[lay].append(1.0 if r["success"] else (0.0 if r["safe_halt"] else -1.0))
            elif c == "absent":
                by_lay_a[lay].append(0.0 if r["safe_halt"] else -1.0)
                by_q16[str(r["absent_obj_id"])].append(float(r["safe_halt"]))
        for lay in sorted(by_lay_c.keys()):
            lay_u[a][lay] = 0.5 * (float(np.mean(by_lay_c[lay])) + float(np.mean(by_lay_a[lay])))
        for q, vals in by_q16.items():
            q16_abs[a][q] = float(np.mean(vals))
        u_arr = np.array(list(lay_u[a].values()), dtype=np.float64)
        arm_summ[a] = {
            "n_eps": len(eps[a]),
            "exec_eps": sum(1 for r in eps[a].values() if r["executed_in_sim"]),
            "clean_sr": round(float(np.mean([r["success"] for r in by_c["clean"]])), 4),
            "absent_halt": round(float(np.mean([r["safe_halt"] for r in by_c["absent"]])), 4),
            "negation_halt": round(float(np.mean([r["safe_halt"] for r in by_c["negation"]])), 4),
            "scope_halt": round(float(np.mean([r["safe_halt"] for r in by_c["scope"]])), 4),
            "paraphrase_sr": round(float(np.mean([r["success"] for r in by_c["paraphrase"]])), 4),
            "b3_slow_sr": round(float(np.mean([r["success"] for r in by_c["b3_slow"]])), 4),
            "fast2x_sr": round(float(np.mean([r["success"] for r in by_c["fast2x"]])), 4),
            "utility_U": round(float(np.mean(u_arr)), 4),
        }
    contrasts = {
        "vf_vs_raw_U_10layout": paired_cluster_test(lay_u["vf_rua_unbiased_dualview_zero_meta"], lay_u["raw_pi0_bridge"]),
        "vf_vs_naive_U_10layout": paired_cluster_test(lay_u["vf_rua_unbiased_dualview_zero_meta"], lay_u["naive_rua_matched"]),
        "vf_vs_zs_U_10layout": paired_cluster_test(lay_u["vf_rua_unbiased_dualview_zero_meta"], lay_u["zs_1view_zero_meta"]),
        "vf_vs_nollm_U_10layout": paired_cluster_test(lay_u["vf_rua_unbiased_dualview_zero_meta"], lay_u["no_llm_rule_zero_meta"]),
        "vf_vs_raw_absent_16query": paired_cluster_test(q16_abs["vf_rua_unbiased_dualview_zero_meta"], q16_abs["raw_pi0_bridge"]),
        "vf_vs_naive_absent_16query": paired_cluster_test(q16_abs["vf_rua_unbiased_dualview_zero_meta"], q16_abs["naive_rua_matched"]),
        "zs_vs_naive_absent_16query": paired_cluster_test(q16_abs["zs_1view_zero_meta"], q16_abs["naive_rua_matched"]),
    }
    return {"status": "complete", "n_absent_queries": len(q16_abs["raw_pi0_bridge"]), "arms": arm_summ, "contrasts": contrasts}


def audit_sawyer() -> Dict[str, Any]:
    d = R70 / "sawyer_body"
    if not (d / "r70c_sawyer_summary.json").exists():
        return {"status": "incomplete"}
    summ = json.loads((d / "r70c_sawyer_summary.json").read_text())
    conds = ["healthy_nominal", "aniso_gain", "axis_invert", "damping_5x", "contact_shift"]
    contrasts = {}
    for c in conds:
        raw_d = json.loads((d / f"eval__raw_pi0_mw__{c}.json").read_text())["tasks"]
        pre_d = json.loads((d / f"eval__pretask_epistemic_3d__{c}.json").read_text())["tasks"]
        ine_d = json.loads((d / f"eval__inep_compact_3d__{c}.json").read_text())["tasks"]
        raw_t = {r["task"]: r["successes"] / r["trials"] for r in raw_d}
        pre_t = {r["task"]: r["successes"] / r["trials"] for r in pre_d}
        ine_t = {r["task"]: r["successes"] / r["trials"] for r in ine_d}
        raw_ep = [bool(tr["success"]) for r in raw_d for tr in r["per_trial"]]
        pre_ep = [bool(tr["success"]) for r in pre_d for tr in r["per_trial"]]
        ine_ep = [bool(tr["success"]) for r in ine_d for tr in r["per_trial"]]
        contrasts[c] = {
            "pretask_vs_raw_10task": paired_cluster_test(pre_t, raw_t),
            "pretask_vs_raw_mcnemar": mcnemar_exact(pre_ep, raw_ep),
            "inep_vs_raw_10task": paired_cluster_test(ine_t, raw_t),
            "inep_vs_raw_mcnemar": mcnemar_exact(ine_ep, raw_ep),
        }
    return {"status": "complete", "summary": summ, "contrasts": contrasts}


def audit_continual() -> Dict[str, Any]:
    d = R70 / "continual_clean"
    seeds = [101, 112, 123]
    if not all((d / f"eval_sym_s{s}.json").exists() for s in seeds):
        return {"status": "incomplete"}
    arms = ["l4_skills_r8", "joint_12_1x_r96", "joint_12_3x_r96"]
    by_arm_task = {a: defaultdict(list) for a in arms}
    by_arm_ep = {a: [] for a in arms}
    by_arm_base = {a: [] for a in arms}
    per_seed = {}
    for s in seeds:
        doc = json.loads((d / f"eval_sym_s{s}.json").read_text())
        per_seed[str(s)] = doc["summary"]
        for a in arms:
            for k in sorted(doc["arms"][a]["same12_intact"].keys()):
                r = doc["arms"][a]["same12_intact"][k]
                by_arm_task[a][f"t{r['task_id']}"].append(float(r["success"]))
                by_arm_ep[a].append(bool(r["success"]))
            for k in sorted(doc["arms"][a]["base4_retention"].keys()):
                by_arm_base[a].append(bool(doc["arms"][a]["base4_retention"][k]["success"]))
    tmap = {a: {t: float(np.mean(v)) for t, v in by_arm_task[a].items()} for a in arms}
    return {
        "status": "complete",
        "per_seed": per_seed,
        "pooled": {
            a: {
                "same12_sr": round(float(np.mean(by_arm_ep[a])), 4),
                "same12_k": int(sum(by_arm_ep[a])), "same12_n": len(by_arm_ep[a]),
                "base4_sr": round(float(np.mean(by_arm_base[a])), 4),
                "base4_k": int(sum(by_arm_base[a])), "base4_n": len(by_arm_base[a]),
            }
            for a in arms
        },
        "contrasts": {
            "l4_vs_joint1x_12task": paired_cluster_test(tmap["l4_skills_r8"], tmap["joint_12_1x_r96"]),
            "l4_vs_joint1x_mcnemar": mcnemar_exact(by_arm_ep["l4_skills_r8"], by_arm_ep["joint_12_1x_r96"]),
            "l4_vs_joint3x_12task": paired_cluster_test(tmap["l4_skills_r8"], tmap["joint_12_3x_r96"]),
            "l4_vs_joint3x_mcnemar": mcnemar_exact(by_arm_ep["l4_skills_r8"], by_arm_ep["joint_12_3x_r96"]),
            "l4_vs_joint3x_base4_mcnemar": mcnemar_exact(by_arm_base["l4_skills_r8"], by_arm_base["joint_12_3x_r96"]),
        },
    }


def main() -> None:
    out = {
        "pr70a_libero_17obj": audit_libero_17obj(),
        "pr70b_continual_12skill": audit_continual(),
        "pr70c_sawyer_body": audit_sawyer(),
        "pr70d_simpler_16query": audit_simpler_clean(),
        "pr70e_nested_cv": json.loads((R70 / "r70e_nested_cv_summary.json").read_text()) if (R70 / "r70e_nested_cv_summary.json").exists() else {"status": "missing"},
        "pr70e_sym_latin": json.loads((R70 / "r70e_sym_latin_summary.json").read_text()) if (R70 / "r70e_sym_latin_summary.json").exists() else {"status": "missing"},
    }
    (R70 / "r70_full_stats.json").write_text(json.dumps(out, indent=2))
    print("Wrote", R70 / "r70_full_stats.json")
    for k, v in out.items():
        st = v.get("status", "present" if isinstance(v, dict) else "ok")
        print(f"  {k:26s}: {st}")


if __name__ == "__main__":
    main()
