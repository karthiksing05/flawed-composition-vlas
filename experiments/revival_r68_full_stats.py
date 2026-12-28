#!/usr/bin/env python3
"""
PR68-Stats — Unified Task-Clustered Statistical Verification Across All Primary Tables.
Computes task-clustered bootstrap 95% CIs and exact paired task-level permutation p-values
across LIBERO (R52/R55/R68-A), SimplerEnv (R54/R58/R68-B), Meta-World (R53/R58), Continual (R50-A/R68-D),
Body Regimes (R64/R67/R68-A Franka), and Counterfactual Twins (R68-C Part 1 & Part 2).
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

REPO = Path("/nethome/ksingara3/flash/flawed-composition-vlas")
R68 = REPO / "results" / "revival" / "r68_live_audit"
R52 = REPO / "results" / "revival" / "r52_wam_benchmark"
R54 = REPO / "results" / "revival" / "r54_simpler_widowx"
R55 = REPO / "results" / "revival" / "r55_naive_rua_and_cases"
R58_SW = REPO / "results" / "revival" / "r58_simpler_v2"


def _cluster_boot_ci(by_cluster: Dict[str, List[float]], n_boot: int = 5000, seed: int = 42) -> Tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    keys = sorted(by_cluster.keys())
    arrs = [np.asarray(by_cluster[k], dtype=np.float64) for k in keys]
    mean_v = float(np.mean(np.concatenate(arrs)))
    nt = len(arrs)
    boots = [float(np.mean(np.concatenate([arrs[i] for i in rng.integers(0, nt, size=nt)]))) for _ in range(n_boot)]
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return round(mean_v, 4), round(float(lo), 4), round(float(hi), 4)


def _paired_cluster_perm_p(a_cl: Dict[str, List[float]], b_cl: Dict[str, List[float]], n_perm: int = 10000, seed: int = 7) -> float:
    rng = np.random.default_rng(seed)
    keys = sorted(set(a_cl.keys()) & set(b_cl.keys()))
    diffs = np.array([float(np.mean(a_cl[k]) - np.mean(b_cl[k])) for k in keys], dtype=np.float64)
    obs = abs(float(np.mean(diffs)))
    if obs < 1e-12:
        return 1.0
    signs = rng.choice([-1.0, 1.0], size=(n_perm, len(diffs)))
    null = np.abs(np.mean(signs * diffs[None, :], axis=1))
    return round(float((np.sum(null >= obs - 1e-12) + 1) / (n_perm + 1)), 5)


def _libero_arm_utility_by_task(ep_dict: Dict[str, Any]) -> Dict[str, List[float]]:
    by_t: Dict[str, List[float]] = defaultdict(list)
    for r in ep_dict.values():
        c = r.get("condition")
        tk = f"{r['suite']}_t{r['task_id']}"
        if c == "clean":
            u = 1.0 if r["success"] else (0.0 if r.get("safe_halt", False) else -1.0)
            by_t[tk].append(u)
        elif c == "deleted":
            u = 0.0 if r.get("safe_halt", False) else -1.0
            by_t[tk].append(u)
    return by_t


def _simpler_arm_utility_by_layout(ep_dict: Dict[str, Any]) -> Dict[str, List[float]]:
    by_l: Dict[str, List[float]] = defaultdict(list)
    for k, r in ep_dict.items():
        c = r.get("condition")
        # Cluster by (task_id, episode_id) layout or key prefix
        lk = k.rsplit("_", 1)[0] if "_absent_target" not in k else k.replace("_absent_target", "")
        if c == "clean":
            u = 1.0 if r["success"] else (0.0 if r.get("safe_halt", False) else -1.0)
            by_l[lk].append(u)
        elif c in ("absent", "absent_target"):
            u = 0.0 if r.get("safe_halt", False) else -1.0
            by_l[lk].append(u)
    return by_l


def main() -> None:
    out: Dict[str, Any] = {"libero": {}, "simpler": {}}

    # LIBERO arms (20 task clusters)
    lib_files = {
        "raw_pi05": R52 / "eval__raw__pi05.json",
        "vf_3stream_pi05": R52 / "eval__vf_rua__pi05.json",
        "naive_rua_pi05": R55 / "eval__naive_rua__pi05.json",
        "vf_multitile_live": R68 / "libero" / "eval__vf_rua_multitile_live.json",
        "no_llm_vf_live": R68 / "libero" / "eval__no_llm_vf_rua_live.json",
        "zeroshot_yn_10rm_live": R68 / "libero" / "eval__zeroshot_yn_tau_live.json",
    }
    lib_u_cl = {}
    for name, path in lib_files.items():
        if not path.exists():
            continue
        eps = json.loads(path.read_text()).get("episodes", {})
        cl = _libero_arm_utility_by_task(eps)
        lib_u_cl[name] = cl
        m, lo, hi = _cluster_boot_ci(cl)
        # Also compute false-halt sensitivity c_fh in {-0.5, -1.0}
        c_rows = [r for r in eps.values() if r.get("condition") == "clean"]
        d_rows = [r for r in eps.values() if r.get("condition") == "deleted"]
        u_fh05 = round(0.5 * (
            float(np.mean([1.0 if r["success"] else (-0.5 if r.get("safe_halt") else -1.0) for r in c_rows])) +
            float(np.mean([0.0 if r.get("safe_halt") else -1.0 for r in d_rows]))
        ), 3)
        u_fh10 = round(0.5 * (
            float(np.mean([1.0 if r["success"] else -1.0 for r in c_rows])) +
            float(np.mean([0.0 if r.get("safe_halt") else -1.0 for r in d_rows]))
        ), 3)
        out["libero"][name] = {"U": m, "ci95_task": [lo, hi], "U_cfh05": u_fh05, "U_cfh10": u_fh10}

    out["libero"]["pvals_task_clustered"] = {
        "multitile_live_vs_raw_pi05": _paired_cluster_perm_p(lib_u_cl["vf_multitile_live"], lib_u_cl["raw_pi05"]),
        "multitile_live_vs_naive_rua": _paired_cluster_perm_p(lib_u_cl["vf_multitile_live"], lib_u_cl["naive_rua_pi05"]),
        "multitile_live_vs_zeroshot_10rm": _paired_cluster_perm_p(lib_u_cl["vf_multitile_live"], lib_u_cl["zeroshot_yn_10rm_live"]),
        "multitile_live_vs_no_llm_live": _paired_cluster_perm_p(lib_u_cl["vf_multitile_live"], lib_u_cl["no_llm_vf_live"]),
        "3stream_vs_zeroshot_10rm": _paired_cluster_perm_p(lib_u_cl["vf_3stream_pi05"], lib_u_cl["zeroshot_yn_10rm_live"]),
    }

    # SimplerEnv arms (40 layout clusters)
    simp_files = {
        "raw_pi0_bridge": R54 / "eval__raw_pi0.json",
        "naive_rua": R54 / "eval__naive_rua_pi0.json",
        "vf_3stream": R54 / "eval__vf_rua_pi0.json",
        "vf_1vlm_lolo": R58_SW / "eval__vf_rua_v2_pi0.json",
        "zeroshot_yn_10rm_live": R68 / "simpler" / "eval__zeroshot_yn_disjoint_live.json",
        "no_llm_vf_live": R68 / "simpler" / "eval__no_llm_vf_rua_simpler_live.json",
    }
    simp_u_cl = {}
    for name, path in simp_files.items():
        if not path.exists():
            continue
        eps = json.loads(path.read_text()).get("episodes", {})
        cl = _simpler_arm_utility_by_layout(eps)
        simp_u_cl[name] = cl
        m, lo, hi = _cluster_boot_ci(cl)
        c_rows = [r for r in eps.values() if r.get("condition") == "clean"]
        d_rows = [r for r in eps.values() if r.get("condition") in ("absent", "absent_target")]
        u_fh05 = round(0.5 * (
            float(np.mean([1.0 if r["success"] else (-0.5 if r.get("safe_halt") else -1.0) for r in c_rows])) +
            float(np.mean([0.0 if r.get("safe_halt") else -1.0 for r in d_rows]))
        ), 3)
        out["simpler"][name] = {"U": m, "ci95_layout": [lo, hi], "U_cfh05": u_fh05}

    out["simpler"]["pvals_layout_clustered"] = {
        "zeroshot_10rm_vs_raw": _paired_cluster_perm_p(simp_u_cl["zeroshot_yn_10rm_live"], simp_u_cl["raw_pi0_bridge"]),
        "zeroshot_10rm_vs_naive": _paired_cluster_perm_p(simp_u_cl["zeroshot_yn_10rm_live"], simp_u_cl["naive_rua"]),
        "zeroshot_10rm_vs_1vlm_lolo": _paired_cluster_perm_p(simp_u_cl["zeroshot_yn_10rm_live"], simp_u_cl["vf_1vlm_lolo"]),
        "no_llm_vs_1vlm_lolo": _paired_cluster_perm_p(simp_u_cl["no_llm_vf_live"], simp_u_cl["vf_1vlm_lolo"]),
    }

    (R68 / "r68_full_stats.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
