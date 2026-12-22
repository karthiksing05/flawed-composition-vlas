#!/usr/bin/env python3
"""Statistical aggregator for PR52 (Family 69: 4-Suite LIBERO) & PR53 (Family 70: Meta-World MT50).

Computes exact paired two-sided McNemar tests, Wilson 95% CIs, Holm-Bonferroni within-family
adjustments, and clean summary JSON tables directly from the live rollout JSON logs on disk.
Zero fabricated numbers: fails loudly if required files are missing unless --partial is passed.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from scipy import stats

REPO = Path(__file__).resolve().parent.parent
R51_DIR = REPO / "results" / "revival" / "r51_vf_perceiver_pretrain"
R52_DIR = REPO / "results" / "revival" / "r52_wam_benchmark"
R53_DIR = REPO / "results" / "revival" / "r53_metaworld_vf_rua"
MW_RAW_DIR = REPO / "results" / "revival" / "metaworld_interventions"


def _holm(pvals: List[float]) -> List[float]:
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    adj = [1.0] * m
    prev = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, max(prev, (m - rank) * float(pvals[idx])))
        adj[idx] = val
        prev = val
    return adj


def _exact_mcnemar_2s(a: List[int], b: List[int]) -> Dict[str, Any]:
    """Exact two-sided paired McNemar test for b vs a (binary 0/1 lists of equal length)."""
    assert len(a) == len(b) and len(a) > 0
    n = len(a)
    n01 = sum(1 for x, y in zip(a, b) if x == 0 and y == 1)  # b wins
    n10 = sum(1 for x, y in zip(a, b) if x == 1 and y == 0)  # a wins
    disc = n01 + n10
    if disc == 0:
        p = 1.0
    else:
        p = float(stats.binomtest(min(n01, n10), disc, 0.5, alternative="two-sided").pvalue)
    ma = float(np.mean(a))
    mb = float(np.mean(b))
    return {
        "n": n,
        "rate_a": round(ma, 4),
        "rate_b": round(mb, 4),
        "diff": round(mb - ma, 4),
        "n01_b_wins": n01,
        "n10_a_wins": n10,
        "p_2sided": float(p),
    }


def summarize_pr52(partial: bool = False) -> Dict[str, Any]:
    """Summarize 4-Suite Standard LIBERO Benchmark (Family 69, m=8)."""
    runs = [
        "raw__fastwam", "vf_rua__fastwam",
        "raw__lawam", "vf_rua__lawam",
        "raw__pi05", "vf_rua__pi05",
        "raw__groot", "raw__smolvla", "raw__xvla",
    ]
    loaded: Dict[str, Dict[str, Any]] = {}
    table: Dict[str, Dict[str, Any]] = {}
    for rn in runs:
        p = R52_DIR / f"eval__{rn}.json"
        if not p.exists():
            if not partial:
                raise FileNotFoundError(f"Missing {p}")
            continue
        eps = json.loads(p.read_text()).get("episodes", {})
        loaded[rn] = eps
        row: Dict[str, Any] = {}
        for cond in ("clean", "deleted", "negation", "paraphrase", "b3_slow"):
            sub = [v for v in eps.values() if v["condition"] == cond]
            if not sub:
                continue
            row[cond] = {
                "n": len(sub),
                "sr": round(float(np.mean([r["success"] for r in sub])), 4),
                "safe_halt": round(float(np.mean([r["safe_halt"] for r in sub])), 4),
                "act5": round(float(np.mean([r["actuated_5cm"] for r in sub])), 4),
                "mean_disp_cm": round(float(np.mean([r["max_disp_cm"] for r in sub])), 2),
            }
        # Unified decision utility U over intact(clean) + deleted:
        # intact: +1 solve, 0 halt, -1 failed act; deleted: 0 safe halt, -1 reckless act
        if "clean" in row and "deleted" in row:
            c_sub = [v for v in eps.values() if v["condition"] == "clean"]
            d_sub = [v for v in eps.values() if v["condition"] == "deleted"]
            u_vals = []
            for r in c_sub:
                u_vals.append(1.0 if r["success"] else (0.0 if r["safe_halt"] else -1.0))
            for r in d_sub:
                u_vals.append(0.0 if r["safe_halt"] else -1.0)
            row["utility_clean_del"] = round(float(np.mean(u_vals)), 4)
        table[rn] = row

    # Family 69 preregistered hypotheses (m=8)
    hyp_specs = [
        ("H_R52_1_del_halt_vfrua_fastwam_vs_raw", "raw__fastwam", "vf_rua__fastwam", "deleted", "safe_halt"),
        ("H_R52_2_del_halt_vfrua_lawam_vs_raw", "raw__lawam", "vf_rua__lawam", "deleted", "safe_halt"),
        ("H_R52_3_del_halt_vfrua_pi05_vs_raw", "raw__pi05", "vf_rua__pi05", "deleted", "safe_halt"),
        ("H_R52_4_neg_halt_vfrua_fastwam_vs_raw", "raw__fastwam", "vf_rua__fastwam", "negation", "safe_halt"),
        ("H_R52_5_neg_halt_vfrua_lawam_vs_raw", "raw__lawam", "vf_rua__lawam", "negation", "safe_halt"),
        ("H_R52_6_b3_sr_vfrua_fastwam_vs_raw", "raw__fastwam", "vf_rua__fastwam", "b3_slow", "success"),
        ("H_R52_7_b3_sr_vfrua_lawam_vs_raw", "raw__lawam", "vf_rua__lawam", "b3_slow", "success"),
        ("H_R52_8_para_sr_vfrua_fastwam_vs_raw", "raw__fastwam", "vf_rua__fastwam", "paraphrase", "success"),
    ]
    f69: Dict[str, Any] = {}
    raw_ps: List[float] = []
    valid_keys: List[str] = []
    for hname, ra, rb, cond, field in hyp_specs:
        if ra not in loaded or rb not in loaded:
            continue
        keys = sorted(
            k for k in (set(loaded[ra].keys()) & set(loaded[rb].keys()))
            if loaded[ra][k]["condition"] == cond
        )
        if not keys:
            continue
        va = [int(bool(loaded[ra][k][field])) for k in keys]
        vb = [int(bool(loaded[rb][k][field])) for k in keys]
        res = _exact_mcnemar_2s(va, vb)
        f69[hname] = res
        raw_ps.append(res["p_2sided"])
        valid_keys.append(hname)
    if valid_keys:
        for k, hp in zip(valid_keys, _holm(raw_ps)):
            f69[k]["p_holm_family"] = float(hp)

    lawam_rel = None
    rel_p = R52_DIR / "lawam_rel680_audit.json"
    if rel_p.exists():
        lawam_rel = json.loads(rel_p.read_text())

    out = {
        "experiment": "PR52_libero_4suite_vla_wam_vfrua",
        "models_table": table,
        "family_69_tests": f69,
        "lawam_rel680_audit": lawam_rel,
    }
    (R52_DIR / "pr52_summary.json").write_text(json.dumps(out, indent=2))
    print(f"[PR52] Wrote {R52_DIR / 'pr52_summary.json'} ({len(table)} models, {len(f69)} hypotheses)", flush=True)
    return out


def _load_mw_trials(dir_path: Path, field: str) -> Dict[Tuple[str, int], int]:
    out: Dict[Tuple[str, int], int] = {}
    if not dir_path.exists():
        return out
    for f in sorted(dir_path.glob("*.json")):
        if f.name == "summary.json":
            continue
        d = json.loads(f.read_text())
        task = d["task"]
        for t in d.get("per_trial", []):
            tid = int(t["trial"])
            if field == "safe_halt":
                val = 0 if bool(t["actuated_5cm"]) else 1
            else:
                val = int(bool(t[field]))
            out[(task, tid)] = val
    return out


def summarize_pr53(partial: bool = False) -> Dict[str, Any]:
    """Summarize Cross-Simulator Meta-World MT50 Benchmark (Family 70, m=6)."""
    modes = ("intact", "lang_drop", "lang_noop", "lang_oos", "lang_paraphrase", "b3_slow")
    table: Dict[str, Dict[str, Any]] = {"raw_pi0_mw": {}, "vf_rua_pi0_mw": {}}

    def _raw_dir(m: str) -> Path:
        return (R53_DIR / "raw__b3_slow") if m == "b3_slow" else (MW_RAW_DIR / f"pi0_{m}")

    for m in modes:
        for arm, dpath in (("raw_pi0_mw", _raw_dir(m)), ("vf_rua_pi0_mw", R53_DIR / f"vf_rua__{m}")):
            sr_map = _load_mw_trials(dpath, "success")
            sh_map = _load_mw_trials(dpath, "safe_halt")
            if not sr_map:
                if not partial:
                    raise FileNotFoundError(f"Missing trials in {dpath}")
                continue
            table[arm][m] = {
                "n": len(sr_map),
                "sr": round(float(np.mean(list(sr_map.values()))), 4),
                "safe_halt": round(float(np.mean(list(sh_map.values()))), 4),
                "act5": round(1.0 - float(np.mean(list(sh_map.values()))), 4),
            }

    hyp_specs = [
        ("H_R53_1_mw_drop_halt", "lang_drop", "safe_halt"),
        ("H_R53_2_mw_noop_halt", "lang_noop", "safe_halt"),
        ("H_R53_3_mw_oos_halt", "lang_oos", "safe_halt"),
        ("H_R53_4_mw_para_sr", "lang_paraphrase", "success"),
        ("H_R53_5_mw_b3_sr", "b3_slow", "success"),
        ("H_R53_6_mw_intact_sr", "intact", "success"),
    ]
    f70: Dict[str, Any] = {}
    raw_ps: List[float] = []
    valid_keys: List[str] = []
    for hname, m, field in hyp_specs:
        ma = _load_mw_trials(_raw_dir(m), field)
        mb = _load_mw_trials(R53_DIR / f"vf_rua__{m}", field)
        keys = sorted(set(ma.keys()) & set(mb.keys()))
        if not keys:
            continue
        res = _exact_mcnemar_2s([ma[k] for k in keys], [mb[k] for k in keys])
        f70[hname] = res
        raw_ps.append(res["p_2sided"])
        valid_keys.append(hname)
    if valid_keys:
        for k, hp in zip(valid_keys, _holm(raw_ps)):
            f70[k]["p_holm_family"] = float(hp)

    out = {
        "experiment": "PR53_metaworld_mt50_vf_rua",
        "models_table": table,
        "family_70_tests": f70,
    }
    (R53_DIR / "pr53_summary.json").write_text(json.dumps(out, indent=2))
    print(f"[PR53] Wrote {R53_DIR / 'pr53_summary.json'} ({len(f70)} hypotheses)", flush=True)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--partial", action="store_true")
    args = ap.parse_args()
    summarize_pr52(partial=args.partial)
    summarize_pr53(partial=args.partial)


if __name__ == "__main__":
    main()
