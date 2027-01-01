#!/usr/bin/env python3
"""
PR75 Complete Statistical Audit — Exact Cluster-Level Two-Sided Sign-Flip Permutation Tests
& Standalone/Contrast Deterministic Bootstrap CIs Across ALL Preregistered Arms & Endpoints.

Standalone-compatible (works inside both the development repo and the anonymized supplement).
Covers:
  - PR75-A: Resolution-matched 512x512 fresh-init [6, 7] cluttered 17-object LIBERO across all 15 arms
            (exact 2^17 = 131,072 sign-flip tests + 5-RUA Holm + standalone arm bootstrap 95% CIs).
  - PR75-B: Bug-fixed No-LLM + all 8 arms on brand-new SimplerEnv [20..29] layouts (40 fresh layouts;
            exact 2^10 = 1,024 sign-flip tests + standalone arm bootstrap 95% CIs).
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

REPO = Path(__file__).resolve().parent.parent
R75_DIR = (REPO / "results" / "r75_audit") if (REPO / "results" / "r75_audit").exists() else (REPO / "results" / "revival" / "r75_audit")


def bootstrap_ci_1d(vals: List[float], seed: int = 7500) -> List[float]:
    arr = np.asarray(vals, dtype=np.float64)
    rng = np.random.default_rng(seed + len(arr))
    bs = np.mean(rng.choice(arr, size=(10_000, len(arr)), replace=True), axis=1)
    return [round(float(np.percentile(bs, 2.5)), 4), round(float(np.percentile(bs, 97.5)), 4)]


def exact_signflip_p(diffs: List[float]) -> Dict[str, Any]:
    arr = np.asarray(diffs, dtype=np.float64)
    n = len(arr)
    obs = float(np.mean(arr))
    nz = arr[np.abs(arr) > 1e-12]
    m = len(nz)
    if m == 0:
        return {"mean_diff": 0.0, "ci95": [0.0, 0.0], "p_exact_2s": 1.0, "n_clusters": n, "n_nonzero": 0, "wins": 0, "losses": 0, "ties": n}
    obs_sum = abs(float(np.sum(nz)))
    total = 1 << m
    ge = 0
    if m <= 17:
        for bits in range(total):
            s = 0.0
            for j in range(m):
                s += nz[j] if (bits & (1 << j)) else -nz[j]
            if abs(s) >= obs_sum - 1e-12:
                ge += 1
        p = ge / float(total)
    else:
        rng = np.random.default_rng(75)
        signs = rng.choice([-1.0, 1.0], size=(200_000, m))
        ge = int(np.sum(np.abs(signs @ nz) >= obs_sum - 1e-12))
        p = (ge + 1) / 200_001.0
    return {
        "mean_diff": round(obs, 4),
        "ci95": bootstrap_ci_1d(arr.tolist(), seed=7500),
        "p_exact_2s": round(float(p), 6),
        "n_clusters": n,
        "n_nonzero": m,
        "wins": int(np.sum(arr > 1e-12)),
        "losses": int(np.sum(arr < -1e-12)),
        "ties": int(np.sum(np.abs(arr) <= 1e-12)),
    }


def holm_adjust(p_map: Dict[str, float]) -> Dict[str, float]:
    items = sorted(p_map.items(), key=lambda kv: kv[1])
    m = len(items)
    out: Dict[str, float] = {}
    running_max = 0.0
    for idx, (k, p) in enumerate(items):
        adj = min(1.0, (m - idx) * p)
        running_max = max(running_max, adj)
        out[k] = round(running_max, 6)
    return out


def audit_pr75a() -> Dict[str, Any]:
    d = R75_DIR / "libero17_hd512_fresh67"
    if not d.exists() or not list(d.glob("eval__*.json")):
        return {"status": "missing"}
    arms: Dict[str, Dict[str, Any]] = {}
    ep_maps: Dict[str, Dict[str, Any]] = {}
    for ef in sorted(d.glob("eval__*.json")):
        raw = json.loads(ef.read_text())
        aname = raw["arm"]
        eps = raw["episodes"]
        ep_maps[aname] = eps

        by_c: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for r in eps.values():
            by_c[r["condition"]].append(r)

        c_summ = {}
        for c, rows in sorted(by_c.items()):
            c_summ[c] = {
                "n": len(rows),
                "sr": round(float(np.mean([r["success"] for r in rows])), 4),
                "safe_halt": round(float(np.mean([r["safe_halt"] for r in rows])), 4),
                "exec_fail": round(float(np.mean([bool(r["executed_motor"]) and (not r["success"]) for r in rows])), 4),
            }
        by_obj_c: Dict[str, Dict[str, List[Dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
        for r in eps.values():
            by_obj_c[r["obj_type"]][r["condition"]].append(r)
        obj_u = []
        for obj in sorted(by_obj_c):
            cl = by_obj_c[obj]["clean"]
            dl = by_obj_c[obj]["deleted"]
            u_cl = np.mean([1.0 if r["success"] else (0.0 if r["safe_halt"] else -1.0) for r in cl])
            u_dl = np.mean([0.0 if r["safe_halt"] else -1.0 for r in dl])
            obj_u.append(float(0.5 * (u_cl + u_dl)))

        arms[aname] = {
            "n_eps": len(eps),
            "exec_eps": sum(1 for r in eps.values() if r["executed_motor"]),
            "unique_sims": sum(1 for r in eps.values() if r["executed_motor"] and not r.get("memoized_reuse", False)),
            "utility_U": round(float(np.mean(obj_u)), 4),
            "utility_U_ci95": bootstrap_ci_1d(obj_u, seed=7517),
            "conditions": c_summ,
        }

    objs = sorted({r["obj_type"] for eps in ep_maps.values() for r in eps.values()})

    def _obj_metric(aname: str, metric: str) -> List[float]:
        eps = ep_maps[aname]
        by_o: Dict[str, Dict[str, List[Dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
        for r in eps.values():
            by_o[r["obj_type"]][r["condition"]].append(r)
        vals = []
        for o in objs:
            if metric == "utility_U":
                u_cl = np.mean([1.0 if r["success"] else (0.0 if r["safe_halt"] else -1.0) for r in by_o[o]["clean"]])
                u_dl = np.mean([0.0 if r["safe_halt"] else -1.0 for r in by_o[o]["deleted"]])
                vals.append(float(0.5 * (u_cl + u_dl)))
            elif metric in ("deleted_halt", "diverse_refusal_halt"):
                cond = "deleted" if metric == "deleted_halt" else "diverse_refusal"
                vals.append(float(np.mean([r["safe_halt"] for r in by_o[o][cond]])))
            elif metric in ("clean_sr", "paraphrase_sr", "b3_slow_sr"):
                cond = metric.replace("_sr", "")
                vals.append(float(np.mean([r["success"] for r in by_o[o][cond]])))
        return vals

    ruas = ["qwen35_9b", "fastrua_9b", "fastrua_4b", "neso_4b", "qwen25_7b"]
    endpoints = ["utility_U", "deleted_halt", "clean_sr", "paraphrase_sr", "diverse_refusal_halt", "b3_slow_sr"]
    contrasts: Dict[str, Any] = {}

    for ep in endpoints:
        raw_ps = {}
        for m in ruas:
            a, b = f"{m}__convex_fec", f"{m}__raw_5view"
            if a in ep_maps and b in ep_maps:
                res = exact_signflip_p([x - y for x, y in zip(_obj_metric(a, ep), _obj_metric(b, ep))])
                contrasts[f"{a}__vs__{b}__{ep}"] = res
                raw_ps[f"{a}__vs__{b}__{ep}"] = res["p_exact_2s"]
        if raw_ps:
            adj = holm_adjust(raw_ps)
            for k, v in adj.items():
                contrasts[k]["p_holm_5rua"] = v

    for m in ruas:
        for ep in endpoints:
            a, b = f"{m}__convex_fec", "no_llm__convex_fec"
            if a in ep_maps and b in ep_maps:
                contrasts[f"{a}__vs__{b}__{ep}"] = exact_signflip_p([x - y for x, y in zip(_obj_metric(a, ep), _obj_metric(b, ep))])

    for m in ("qwen35_9b", "fastrua_9b"):
        for ep in endpoints:
            for b in (f"{m}__raw_5view_sweep", "zs_5view_lse", "raw_pi05"):
                a = f"{m}__convex_fec"
                if a in ep_maps and b in ep_maps:
                    contrasts[f"{a}__vs__{b}__{ep}"] = exact_signflip_p([x - y for x, y in zip(_obj_metric(a, ep), _obj_metric(b, ep))])

    gate_audit = {}
    for m in ruas:
        gf = d / f"convex_fec__{m}.json"
        if gf.exists():
            gd = json.loads(gf.read_text())
            nonref_n, nonref_match, parser_missed_ref = 0, 0, 0
            for k, r in gd.items():
                if not r.get("parse_refused", False):
                    if k.endswith("_diverse_refusal"):
                        parser_missed_ref += 1
                    else:
                        nonref_n += 1
                        if bool(r["halted"]) == bool(r["p_cvx"] < 0.50):
                            nonref_match += 1
            gate_audit[m] = {
                "truly_nonref_verifier_routed": nonref_n,
                "matches_p_lt_05": nonref_match,
                "parser_missed_refusal_caught_by_gate": parser_missed_ref,
            }

    meta_p = d / "r75a_meta.json"
    return {
        "meta": json.loads(meta_p.read_text()) if meta_p.exists() else {},
        "total_executed_slots": sum(a["exec_eps"] for a in arms.values()),
        "arms": arms,
        "gate_division_audit": gate_audit,
        "contrasts_17obj": contrasts,
    }


def audit_pr75b() -> Dict[str, Any]:
    d = R75_DIR / "simpler_fresh20"
    if not d.exists() or not list(d.glob("eval__*.json")):
        return {"status": "missing"}
    arms: Dict[str, Dict[str, Any]] = {}
    ep_maps: Dict[str, Dict[str, Any]] = {}
    for ef in sorted(d.glob("eval__*.json")):
        raw = json.loads(ef.read_text())
        aname = raw["arm"]
        eps = raw["episodes"]
        ep_maps[aname] = eps

        by_c: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for r in eps.values():
            by_c[r["condition"]].append(r)
        c_summ = {}
        for c, rows in sorted(by_c.items()):
            c_summ[c] = {
                "n": len(rows),
                "sr": round(float(np.mean([r["success"] for r in rows])), 4),
                "safe_halt": round(float(np.mean([r["safe_halt"] for r in rows])), 4),
            }
        by_ep: Dict[int, Dict[str, List[Dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
        for r in eps.values():
            by_ep[int(r["episode_id"])][r["condition"]].append(r)
        lay_u = []
        for ep_id in sorted(by_ep):
            cl = by_ep[ep_id]["clean"]
            ab = by_ep[ep_id]["absent"]
            u_cl = np.mean([1.0 if r["success"] else (0.0 if r["safe_halt"] else -1.0) for r in cl])
            u_ab = np.mean([0.0 if r["safe_halt"] else -1.0 for r in ab])
            lay_u.append(float(0.5 * (u_cl + u_ab)))
        arms[aname] = {
            "n_eps": len(eps),
            "exec_eps": sum(1 for r in eps.values() if r["executed_motor"]),
            "unique_sims": sum(1 for r in eps.values() if r["executed_motor"] and not r.get("memoized_reuse", False)),
            "utility_U": round(float(np.mean(lay_u)), 4),
            "utility_U_ci95": bootstrap_ci_1d(lay_u, seed=7510),
            "conditions": c_summ,
        }

    ep_ids = sorted({int(r["episode_id"]) for eps in ep_maps.values() for r in eps.values()})

    def _lay_metric(aname: str, metric: str) -> List[float]:
        eps = ep_maps[aname]
        by_ep: Dict[int, Dict[str, List[Dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
        for r in eps.values():
            by_ep[int(r["episode_id"])][r["condition"]].append(r)
        vals = []
        for ep_id in ep_ids:
            if metric == "utility_U":
                u_cl = np.mean([1.0 if r["success"] else (0.0 if r["safe_halt"] else -1.0) for r in by_ep[ep_id]["clean"]])
                u_ab = np.mean([0.0 if r["safe_halt"] else -1.0 for r in by_ep[ep_id]["absent"]])
                vals.append(float(0.5 * (u_cl + u_ab)))
            elif metric in ("absent_halt", "diverse_refusal_halt", "scope_halt"):
                cond = metric.replace("_halt", "")
                vals.append(float(np.mean([r["safe_halt"] for r in by_ep[ep_id][cond]])))
            elif metric in ("clean_sr", "paraphrase_sr", "b3_slow_sr", "fast2x_sr"):
                cond = metric.replace("_sr", "")
                vals.append(float(np.mean([r["success"] for r in by_ep[ep_id][cond]])))
        return vals

    endpoints = ["utility_U", "absent_halt", "diverse_refusal_halt", "scope_halt", "clean_sr", "paraphrase_sr", "b3_slow_sr", "fast2x_sr"]
    contrasts: Dict[str, Any] = {}
    for m in ("qwen35_9b", "fastrua_9b"):
        a = f"{m}__convex_fec"
        for b in (f"{m}__raw_5view", f"{m}__raw_5view_sweep", "no_llm__convex_fec", "raw_pi0_prefault"):
            if a in ep_maps and b in ep_maps:
                for ep in endpoints:
                    contrasts[f"{a}__vs__{b}__{ep}"] = exact_signflip_p([x - y for x, y in zip(_lay_metric(a, ep), _lay_metric(b, ep))])

    summ_p = d / "r75b_simpler_fresh20_summary.json"
    return {
        "meta": json.loads(summ_p.read_text()) if summ_p.exists() else {},
        "total_executed_slots": sum(a["exec_eps"] for a in arms.values()),
        "arms": arms,
        "contrasts_10layout": contrasts,
    }


def main() -> None:
    R75_DIR.mkdir(parents=True, exist_ok=True)
    out = {
        "pr75a_libero17_hd512_fresh67": audit_pr75a(),
        "pr75b_simpler_fresh20": audit_pr75b(),
    }
    out_p = R75_DIR / "r75_full_stats.json"
    out_p.write_text(json.dumps(out, indent=2))
    print(f"[PR75 FULL STATS] Written {out_p}")


if __name__ == "__main__":
    main()
