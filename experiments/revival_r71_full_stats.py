#!/usr/bin/env python3
"""
PR71 — Complete Reproducible Statistical Audit for Round-56 Targeted Controls.

Combines PR70 (`results/revival/r70_audit/`) and PR71 (`results/revival/r71_audit/`) outputs
and writes `results/revival/r71_audit/r71_full_stats.json`:
  - PR71-A: LIBERO-17 example-free parser audit, view-matched `naive_rua_5view_with_sweep`,
            `no_llm_vf_rua_17obj`, and sweep-first `vf_rua_alg1_sweep_first` (nominal gain accuracy,
            exact peak/return wrist-probe displacements, exact 2^17 object-clustered contrasts).
  - PR71-C: Pre-fault actuator-clipped Sawyer 5-condition body audit (independent per-trial checks,
            true AXIS_JAMMED halt, 6+6 in-episode sweep; exact 2^10 task sign-flip + paired McNemar).
  - PR71-D: Full-budget (220-token) symmetric 3-option JSON-CoT raw-output & parse-failure audit
            across Qwen3.5-9B, Qwen3.5-4B, and Qwen2.5-VL-7B.
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
from scipy import stats

REPO = Path(__file__).resolve().parents[1]
R70 = REPO / "results" / "r70_audit" if (REPO / "results" / "r70_audit").exists() else REPO / "results" / "revival" / "r70_audit"
R71 = REPO / "results" / "r71_audit" if (REPO / "results" / "r71_audit").exists() else REPO / "results" / "revival" / "r71_audit"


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
    if np.sum(np.abs(d) > 1e-12) == 0:
        return 1.0
    n = len(d)
    obs = abs(float(np.mean(d)))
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


def paired_cluster(a_map: Dict[str, float], b_map: Dict[str, float]) -> Dict[str, Any]:
    keys = sorted(set(a_map) & set(b_map))
    xa = np.array([a_map[k] for k in keys], dtype=np.float64)
    xb = np.array([b_map[k] for k in keys], dtype=np.float64)
    diff = xa - xb
    rng = np.random.default_rng(7171)
    boots = np.mean(diff[rng.integers(0, len(diff), size=(10000, len(diff)))], axis=1)
    return {
        "n_clusters": len(keys),
        "n_nonzero": int(np.sum(np.abs(diff) > 1e-12)),
        "mean_a": round(float(np.mean(xa)), 4),
        "mean_b": round(float(np.mean(xb)), 4),
        "diff": round(float(np.mean(diff)), 4),
        "ci95_diff": [round(float(np.percentile(boots, 2.5)), 4), round(float(np.percentile(boots, 97.5)), 4)],
        "p_signflip_2s": round(exact_signflip(diff.tolist()), 6),
    }


def mcnemar_exact(a_bool: List[bool], b_bool: List[bool]) -> Dict[str, Any]:
    b = sum((not y) and x for x, y in zip(a_bool, b_bool))
    c = sum(y and (not x) for x, y in zip(a_bool, b_bool))
    p = float(stats.binomtest(min(b, c), b + c, 0.5).pvalue) if (b + c) > 0 else 1.0
    return {
        "n": len(a_bool),
        "rate_a": round(float(np.mean(a_bool)), 4),
        "rate_b": round(float(np.mean(b_bool)), 4),
        "a_only": b,
        "b_only": c,
        "p_mcnemar_2s": round(p, 6),
    }


def audit_pr71a() -> Dict[str, Any]:
    d71 = R71 / "libero_17obj_fixes"
    d70 = R70 / "libero_17obj"
    out: Dict[str, Any] = {}
    if (d71 / "r71a_example_free_parse_audit.json").exists():
        pa = json.loads((d71 / "r71a_example_free_parse_audit.json").read_text())
        out["example_free_parse_audit"] = {k: v for k, v in pa.items() if k != "rows"}
        out["example_free_phrase_exact_match"] = sum(
            1 for r in pa["rows"] if r["ctype"] != "negation" and r["clean_phrase"].lower() == r["r70_phrase"].lower()
        )
    if not (d71 / "r71a_summary.json").exists():
        out["status"] = "incomplete"
        return out

    arms_70 = ["raw_pi05", "naive_rua_1view", "naive_rua_5view", "zs_5view_lse_live", "vf_rua_zero_meta_core", "vf_rua_alg1_full"]
    arms_71 = ["naive_rua_5view_with_sweep", "no_llm_vf_rua_17obj", "vf_rua_alg1_sweep_first"]
    eps: Dict[str, Dict[str, Any]] = {}
    for a in arms_70:
        eps[a] = json.loads((d70 / f"eval__{a}.json").read_text())["episodes"]
    for a in arms_71:
        eps[a] = json.loads((d71 / f"eval__{a}.json").read_text())["episodes"]

    obj_u: Dict[str, Dict[str, float]] = {a: {} for a in eps}
    obj_cond: Dict[str, Dict[str, Dict[str, float]]] = {a: defaultdict(dict) for a in eps}
    arm_summ: Dict[str, Any] = {}
    for a, ep_map in eps.items():
        by_c = defaultdict(list)
        by_obj_c, by_obj_d = defaultdict(list), defaultdict(list)
        by_obj_m = defaultdict(lambda: defaultdict(list))
        for r in ep_map.values():
            c, obj = r["condition"], r["obj_type"]
            by_c[c].append(r)
            if c == "clean":
                by_obj_c[obj].append(1.0 if r["success"] else (0.0 if r["safe_halt"] else -1.0))
                by_obj_m[c][obj].append(float(r["success"]))
            elif c == "deleted":
                by_obj_d[obj].append(0.0 if r["safe_halt"] else -1.0)
                by_obj_m[c][obj].append(float(r["safe_halt"]))
            elif c == "negation":
                by_obj_m[c][obj].append(float(r["safe_halt"]))
            else:
                by_obj_m[c][obj].append(float(r["success"]))
        for obj in sorted(by_obj_c):
            obj_u[a][obj] = 0.5 * (float(np.mean(by_obj_c[obj])) + float(np.mean(by_obj_d[obj])))
        for c, mp in by_obj_m.items():
            for obj, vals in mp.items():
                obj_cond[a][c][obj] = float(np.mean(vals))
        u_vals = np.array(list(obj_u[a].values()), dtype=np.float64)
        rng = np.random.default_rng(7101)
        boots = np.mean(u_vals[rng.integers(0, len(u_vals), size=(10000, len(u_vals)))], axis=1)
        exec_key = "executed_motor" if "executed_motor" in next(iter(ep_map.values())) else "executed_in_sim"
        probed = [r for r in ep_map.values() if r.get("probe_executed")]
        nom_rows = [r for r in ep_map.values() if r["condition"] != "b3_slow" and r.get("body_diag") is not None]
        arm_summ[a] = {
            "n_eps": len(ep_map),
            "exec_eps": sum(1 for r in ep_map.values() if r.get(exec_key)),
            "clean_sr": round(float(np.mean([r["success"] for r in by_c["clean"]])), 4),
            "clean_fh": round(float(np.mean([r["safe_halt"] for r in by_c["clean"]])), 4),
            "deleted_halt": round(float(np.mean([r["safe_halt"] for r in by_c["deleted"]])), 4),
            "negation_halt": round(float(np.mean([r["safe_halt"] for r in by_c["negation"]])), 4),
            "paraphrase_sr": round(float(np.mean([r["success"] for r in by_c["paraphrase"]])), 4),
            "b3_slow_sr": round(float(np.mean([r["success"] for r in by_c["b3_slow"]])), 4),
            "utility_U": round(float(np.mean(u_vals)), 4),
            "utility_U_ci95": [round(float(np.percentile(boots, 2.5)), 4), round(float(np.percentile(boots, 97.5)), 4)],
            "nominal_regime_ok": f"{sum(1 for r in nom_rows if r['body_diag']['regime'] == 'NOMINAL')}/{len(nom_rows)}" if nom_rows else "N/A",
            "n_probed": len(probed),
            "probe_max_disp_cm_mean": round(float(np.mean([r.get("probe_max_disp_cm", 0.0) for r in probed])), 2) if probed else 0.0,
            "probe_max_disp_cm_max": round(float(np.max([r.get("probe_max_disp_cm", 0.0) for r in probed])), 2) if probed else 0.0,
            "probe_ret_err_cm_mean": round(float(np.mean([r.get("probe_ret_err_cm", 0.0) for r in probed])), 2) if probed else 0.0,
        }

    out["status"] = "complete"
    out["arms"] = arm_summ
    out["contrasts_17obj"] = {
        "alg1_sf_vs_raw_del": paired_cluster(obj_cond["vf_rua_alg1_sweep_first"]["deleted"], obj_cond["raw_pi05"]["deleted"]),
        "alg1_sf_vs_raw_neg": paired_cluster(obj_cond["vf_rua_alg1_sweep_first"]["negation"], obj_cond["raw_pi05"]["negation"]),
        "alg1_sf_vs_raw_b3": paired_cluster(obj_cond["vf_rua_alg1_sweep_first"]["b3_slow"], obj_cond["raw_pi05"]["b3_slow"]),
        "alg1_sf_vs_raw_U": paired_cluster(obj_u["vf_rua_alg1_sweep_first"], obj_u["raw_pi05"]),
        "alg1_sf_vs_naive5v_U": paired_cluster(obj_u["vf_rua_alg1_sweep_first"], obj_u["naive_rua_5view"]),
        "alg1_sf_vs_naive5v_sweep_U": paired_cluster(obj_u["vf_rua_alg1_sweep_first"], obj_u["naive_rua_5view_with_sweep"]),
        "alg1_sf_vs_naive5v_sweep_b3": paired_cluster(obj_cond["vf_rua_alg1_sweep_first"]["b3_slow"], obj_cond["naive_rua_5view_with_sweep"]["b3_slow"]),
        "alg1_sf_vs_nollm_U": paired_cluster(obj_u["vf_rua_alg1_sweep_first"], obj_u["no_llm_vf_rua_17obj"]),
        "alg1_sf_vs_zs5v_U": paired_cluster(obj_u["vf_rua_alg1_sweep_first"], obj_u["zs_5view_lse_live"]),
        "alg1_sf_vs_core_U": paired_cluster(obj_u["vf_rua_alg1_sweep_first"], obj_u["vf_rua_zero_meta_core"]),
        "core_vs_zs5v_U": paired_cluster(obj_u["vf_rua_zero_meta_core"], obj_u["zs_5view_lse_live"]),
        "core_vs_nollm_U": paired_cluster(obj_u["vf_rua_zero_meta_core"], obj_u["no_llm_vf_rua_17obj"]),
        "core_vs_naive5v_sweep_U": paired_cluster(obj_u["vf_rua_zero_meta_core"], obj_u["naive_rua_5view_with_sweep"]),
        "naive5v_sweep_vs_raw_b3": paired_cluster(obj_cond["naive_rua_5view_with_sweep"]["b3_slow"], obj_cond["raw_pi05"]["b3_slow"]),
    }
    return out


def audit_pr71c() -> Dict[str, Any]:
    d = R71 / "sawyer_prefault"
    if not (d / "r71c_sawyer_prefault_summary.json").exists():
        return {"status": "incomplete"}
    summ = json.loads((d / "r71c_sawyer_prefault_summary.json").read_text())
    contrasts: Dict[str, Any] = {}
    for cond in ("healthy_nominal", "aniso_gain", "axis_invert", "contact_shift", "damping_5x"):
        raw = json.loads((d / f"eval__raw_prefault__{cond}.json").read_text())
        for arm in ("pretask_pertrial_prefault", "inep_6step_prefault"):
            cal = json.loads((d / f"eval__{arm}__{cond}.json").read_text())
            rm = {r["task"]: r["successes"] / r["trials"] for r in raw["tasks"]}
            cm = {r["task"]: r["successes"] / r["trials"] for r in cal["tasks"]}
            rb = [bool(t["success"]) for r in raw["tasks"] for t in r["per_trial"]]
            cb = [bool(t["success"]) for r in cal["tasks"] for t in r["per_trial"]]
            contrasts[f"{arm}_vs_raw__{cond}"] = {
                "task_level": paired_cluster(cm, rm),
                "episode_mcnemar": mcnemar_exact(cb, rb),
            }
    return {"status": "complete", "summary": summ, "contrasts": contrasts}


def audit_pr71d() -> Dict[str, Any]:
    p = R71 / "r71d_sym_cot_audit.json"
    if not p.exists():
        return {"status": "incomplete"}
    raw = json.loads(p.read_text())
    compact = {}
    for tier, td in raw.items():
        compact[tier] = {"max_new_tokens": td["max_new_tokens"], "cells": {}}
        for mod, regs in td["cells"].items():
            compact[tier]["cells"][mod] = {
                reg: {k: v for k, v in cd.items() if k != "sample_raws"}
                for reg, cd in regs.items()
            }
    return {"status": "complete", "tiers": compact}


def main() -> None:
    R71.mkdir(parents=True, exist_ok=True)
    full = {
        "pr71a_libero17_fixes": audit_pr71a(),
        "pr71c_sawyer_prefault": audit_pr71c(),
        "pr71d_sym_cot_audit": audit_pr71d(),
    }
    (R71 / "r71_full_stats.json").write_text(json.dumps(full, indent=2))
    print(json.dumps(full, indent=2))


if __name__ == "__main__":
    main()
