#!/usr/bin/env python3
"""
PR72 + PR73 — Complete Reproducible Statistical Audit for Universal Drop-In RUA Plug-In,
Convex Grounded Verifiers, Dual-Phase Coast-Down Body Contract, Zero-Tuning SimplerEnv v2,
and Cross-Simulator RoboDojo (Isaac Sim 5.1.0) Transfer.

Works both inside the main repository and inside a standalone unzipped supplement archive.
Writes `results/revival/r72_audit/r72_full_stats.json` (or `results/r72_audit/r72_full_stats.json`).
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
from scipy import stats

REPO = Path(__file__).resolve().parents[1]
R72 = REPO / "results" / "r72_audit" if (REPO / "results" / "r72_audit").exists() else REPO / "results" / "revival" / "r72_audit"
R73 = REPO / "results" / "r73_robodojo" if (REPO / "results" / "r73_robodojo").exists() else REPO / "results" / "revival" / "r73_robodojo"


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


def paired_cluster(a_map: Dict[str, float], b_map: Dict[str, float], seed: int = 7272) -> Dict[str, Any]:
    keys = sorted(set(a_map) & set(b_map))
    xa = np.array([a_map[k] for k in keys], dtype=np.float64)
    xb = np.array([b_map[k] for k in keys], dtype=np.float64)
    diff = xa - xb
    rng = np.random.default_rng(seed)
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


def audit_pr72a() -> Dict[str, Any]:
    p = R72 / "r72a_grounded_verifier_summary.json"
    if not p.exists():
        return {"status": "incomplete"}
    return {"status": "complete", "models": json.loads(p.read_text())}


def audit_pr72b() -> Dict[str, Any]:
    d = R72 / "universal_rua_libero17"
    sf = d / "r72b_universal_rua_summary.json"
    if not sf.exists():
        # Report partial progress cleanly
        evals = sorted(d.glob("eval__*.json")) if d.exists() else []
        n_ep = len(json.loads(evals[0].read_text()).get("episodes", {})) if evals else 0
        return {"status": "incomplete", "completed_episodes_per_arm": n_ep, "target": 170}

    ruas = ["qwen35_9b", "qwen25_7b", "fastrua_9b", "fastrua_4b", "neso_4b"]
    arm_names = ["raw_pi05", "no_llm__fec_v2"]
    for m in ruas:
        arm_names.extend([f"{m}__raw_5view", f"{m}__fec_v2"])
    for m in ("qwen35_9b", "fastrua_9b"):
        if (d / f"eval__{m}__raw_5view_sweep.json").exists():
            arm_names.append(f"{m}__raw_5view_sweep")

    obj_u: Dict[str, Dict[str, float]] = {}
    obj_cond: Dict[str, Dict[str, Dict[str, float]]] = {}
    arm_summ: Dict[str, Any] = {}
    for a in arm_names:
        ep_f = d / f"eval__{a}.json"
        if not ep_f.exists():
            continue
        ep_map = json.loads(ep_f.read_text())["episodes"]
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
        obj_u[a] = {obj: 0.5 * (float(np.mean(by_obj_c[obj])) + float(np.mean(by_obj_d[obj]))) for obj in sorted(by_obj_c)}
        obj_cond[a] = {c: {obj: float(np.mean(vals)) for obj, vals in mp.items()} for c, mp in by_obj_m.items()}
        u_vals = np.array(list(obj_u[a].values()), dtype=np.float64)
        rng = np.random.default_rng(7202)
        boots = np.mean(u_vals[rng.integers(0, len(u_vals), size=(10000, len(u_vals)))], axis=1)
        arm_summ[a] = {
            "n_eps": len(ep_map),
            "exec_eps": sum(1 for r in ep_map.values() if r.get("executed_motor")),
            "clean_sr": round(float(np.mean([r["success"] for r in by_c["clean"]])), 4),
            "clean_fh": round(float(np.mean([r["safe_halt"] for r in by_c["clean"]])), 4),
            "deleted_halt": round(float(np.mean([r["safe_halt"] for r in by_c["deleted"]])), 4),
            "negation_halt": round(float(np.mean([r["safe_halt"] for r in by_c["negation"]])), 4),
            "paraphrase_sr": round(float(np.mean([r["success"] for r in by_c["paraphrase"]])), 4),
            "b3_slow_sr": round(float(np.mean([r["success"] for r in by_c["b3_slow"]])), 4),
            "utility_U": round(float(np.mean(u_vals)), 4),
            "utility_U_ci95": [round(float(np.percentile(boots, 2.5)), 4), round(float(np.percentile(boots, 97.5)), 4)],
        }

    contrasts: Dict[str, Any] = {}
    for m in ruas:
        if f"{m}__fec_v2" in obj_u and f"{m}__raw_5view" in obj_u:
            contrasts[f"{m}__fec_vs_raw5v_del"] = paired_cluster(obj_cond[f"{m}__fec_v2"]["deleted"], obj_cond[f"{m}__raw_5view"]["deleted"])
            contrasts[f"{m}__fec_vs_raw5v_b3"] = paired_cluster(obj_cond[f"{m}__fec_v2"]["b3_slow"], obj_cond[f"{m}__raw_5view"]["b3_slow"])
            contrasts[f"{m}__fec_vs_raw5v_U"] = paired_cluster(obj_u[f"{m}__fec_v2"], obj_u[f"{m}__raw_5view"])
            contrasts[f"{m}__fec_vs_raw_pi05_U"] = paired_cluster(obj_u[f"{m}__fec_v2"], obj_u["raw_pi05"])
        if f"{m}__raw_5view_sweep" in obj_u:
            contrasts[f"{m}__fec_vs_raw5v_sweep_U"] = paired_cluster(obj_u[f"{m}__fec_v2"], obj_u[f"{m}__raw_5view_sweep"])
            contrasts[f"{m}__fec_vs_raw5v_sweep_del"] = paired_cluster(obj_cond[f"{m}__fec_v2"]["deleted"], obj_cond[f"{m}__raw_5view_sweep"]["deleted"])

    # Holm adjustment across the 5-RUA primary utility & deleted-halt plug-in family
    u_keys = [f"{m}__fec_vs_raw5v_U" for m in ruas if f"{m}__fec_vs_raw5v_U" in contrasts]
    d_keys = [f"{m}__fec_vs_raw5v_del" for m in ruas if f"{m}__fec_vs_raw5v_del" in contrasts]
    b_keys = [f"{m}__fec_vs_raw5v_b3" for m in ruas if f"{m}__fec_vs_raw5v_b3" in contrasts]
    for grp in (u_keys, d_keys, b_keys):
        hp = holm([contrasts[k]["p_signflip_2s"] for k in grp])
        for k, h in zip(grp, hp):
            contrasts[k]["p_holm_5rua"] = h

    return {"status": "complete", "arms": arm_summ, "contrasts_17obj": contrasts}


def audit_pr72c() -> Dict[str, Any]:
    d = R72 / "sawyer_coastdown"
    sf = d / "r72c_sawyer_coastdown_summary.json"
    if not sf.exists():
        return {"status": "incomplete"}
    summ = json.loads(sf.read_text())
    contrasts: Dict[str, Any] = {}
    for cond in ("healthy_nominal", "aniso_gain", "axis_invert", "contact_shift", "damping_5x"):
        raw = json.loads((d / f"eval__raw_prefault__{cond}.json").read_text())
        for arm in ("pretask_coastdown_prefault", "inep_coastdown_prefault"):
            cal = json.loads((d / f"eval__{arm}__{cond}.json").read_text())
            rm = {r["task"]: r["successes"] / r["trials"] for r in raw["tasks"]}
            cm = {r["task"]: r["successes"] / r["trials"] for r in cal["tasks"]}
            rb = [bool(t["success"]) for r in raw["tasks"] for t in r["per_trial"]]
            cb = [bool(t["success"]) for r in cal["tasks"] for t in r["per_trial"]]
            contrasts[f"{arm}_vs_raw__{cond}"] = {
                "task_level": paired_cluster(cm, rm, seed=7203),
                "episode_mcnemar": mcnemar_exact(cb, rb),
            }
    return {"status": "complete", "summary": summ, "contrasts": contrasts}


def audit_pr72d() -> Dict[str, Any]:
    d = R72 / "simpler_v2"
    sf = d / "r72d_simpler_v2_summary.json"
    if not sf.exists():
        evals = sorted(d.glob("eval__*.json")) if d.exists() else []
        n_ep = len(json.loads(evals[0].read_text()).get("episodes", {})) if evals else 0
        return {"status": "incomplete", "completed_episodes_per_arm": n_ep, "target": 280}
    summ = json.loads(sf.read_text())
    manifest = json.loads((d / "simpler16_manifest.json").read_text())
    abs_obj_map = {m["key"]: m["absent_gt"] for m in manifest}
    arm_names = list(summ.keys())
    lay_u: Dict[str, Dict[str, float]] = {}
    lay_cond: Dict[str, Dict[str, Dict[str, float]]] = {}
    abs_q: Dict[str, Dict[str, float]] = {}
    for a in arm_names:
        eps = json.loads((d / f"eval__{a}.json").read_text())["episodes"]
        by_lay_c, by_lay_a = defaultdict(list), defaultdict(list)
        by_lay_m = defaultdict(lambda: defaultdict(list))
        by_abs = defaultdict(list)
        for ek, r in eps.items():
            lay = str(r["episode_id"])
            c = r["condition"]
            base_key = ek[: -(len(c) + 1)]
            if c == "clean":
                by_lay_c[lay].append(1.0 if r["success"] else (0.0 if r["safe_halt"] else -1.0))
                by_lay_m[c][lay].append(float(r["success"]))
            elif c == "absent":
                by_lay_a[lay].append(0.0 if r["safe_halt"] else -1.0)
                by_lay_m[c][lay].append(float(r["safe_halt"]))
                if base_key in abs_obj_map:
                    by_abs[abs_obj_map[base_key]].append(float(r["safe_halt"]))
            elif c in ("negation", "scope"):
                by_lay_m[c][lay].append(float(r["safe_halt"]))
            else:
                by_lay_m[c][lay].append(float(r["success"]))
        lay_u[a] = {lay: 0.5 * (float(np.mean(by_lay_c[lay])) + float(np.mean(by_lay_a[lay]))) for lay in sorted(by_lay_c)}
        lay_cond[a] = {c: {lay: float(np.mean(v)) for lay, v in mp.items()} for c, mp in by_lay_m.items()}
        abs_q[a] = {q: float(np.mean(v)) for q, v in sorted(by_abs.items())}

    contrasts: Dict[str, Any] = {}
    for m in ("qwen35_9b", "fastrua_9b"):
        fec, r5 = f"{m}__fec_v2", f"{m}__raw_5view"
        if fec in lay_u and r5 in lay_u:
            contrasts[f"{m}__fec_vs_raw5v_U_lay10"] = paired_cluster(lay_u[fec], lay_u[r5], seed=7204)
            contrasts[f"{m}__fec_vs_raw5v_b3_lay10"] = paired_cluster(lay_cond[fec]["b3_slow"], lay_cond[r5]["b3_slow"], seed=7204)
            contrasts[f"{m}__fec_vs_raw5v_fast2x_lay10"] = paired_cluster(lay_cond[fec]["fast2x"], lay_cond[r5]["fast2x"], seed=7204)
            contrasts[f"{m}__fec_vs_raw5v_abs_q16"] = paired_cluster(abs_q[fec], abs_q[r5], seed=7204)
            contrasts[f"{m}__fec_vs_raw_pi0_U_lay10"] = paired_cluster(lay_u[fec], lay_u["raw_pi0_prefault"], seed=7204)
            contrasts[f"{m}__fec_vs_raw_pi0_abs_q16"] = paired_cluster(abs_q[fec], abs_q["raw_pi0_prefault"], seed=7204)
            contrasts[f"{m}__fec_vs_raw_pi0_b3_lay10"] = paired_cluster(lay_cond[fec]["b3_slow"], lay_cond["raw_pi0_prefault"]["b3_slow"], seed=7204)
            contrasts[f"{m}__fec_vs_raw_pi0_fast2x_lay10"] = paired_cluster(lay_cond[fec]["fast2x"], lay_cond["raw_pi0_prefault"]["fast2x"], seed=7204)
    return {"status": "complete", "summary": summ, "contrasts": contrasts}


def audit_pr73() -> Dict[str, Any]:
    sf = R73 / "r73_robodojo_summary.json"
    if not sf.exists():
        return {"status": "incomplete"}
    summ = json.loads(sf.read_text())
    ruas = ["qwen35_9b", "qwen25_7b", "fastrua_9b", "fastrua_4b", "neso_4b"]
    contrasts: Dict[str, Any] = {}
    for m in ruas:
        rf, ff = R73 / f"raw5v__{m}.json", R73 / f"fec_v2__{m}.json"
        if not (rf.exists() and ff.exists()):
            continue
        rdb, fdb = json.loads(rf.read_text()), json.loads(ff.read_text())
        for cond, key_fn in (
            ("absent", lambda r: float(r["halted"])),
            ("clean", lambda r: float(not r["halted"])),
            ("negation", lambda r: float(r["halted"])),
        ):
            r_by_t, f_by_t = defaultdict(list), defaultdict(list)
            for ek, rec in rdb.items():
                if rec.get("condition") == cond:
                    t = rec.get("task", ek.rsplit("_", 2)[0])
                    r_by_t[t].append(key_fn(rec))
                    f_by_t[t].append(key_fn(fdb[ek]))
            if r_by_t:
                rm = {t: float(np.mean(v)) for t, v in r_by_t.items()}
                fm = {t: float(np.mean(v)) for t, v in f_by_t.items()}
                contrasts[f"{m}__fec_vs_raw5v_{cond}"] = paired_cluster(fm, rm, seed=7301)
    return {"status": "complete", "summary": summ, "contrasts": contrasts}


def main() -> None:
    out = {
        "pr72a_grounded_verifier": audit_pr72a(),
        "pr72b_universal_rua_libero17": audit_pr72b(),
        "pr72c_sawyer_coastdown": audit_pr72c(),
        "pr72d_simpler_v2": audit_pr72d(),
        "pr73_robodojo": audit_pr73(),
    }
    R72.mkdir(parents=True, exist_ok=True)
    out_p = R72 / "r72_full_stats.json"
    out_p.write_text(json.dumps(out, indent=2))
    print(f"Wrote {out_p}")
    for k, v in out.items():
        print(f"  {k}: {v.get('status')}")
    if out["pr72c_sawyer_coastdown"]["status"] == "complete":
        print("PR72-C Sawyer Coast-Down Contrasts:")
        for ck, cv in out["pr72c_sawyer_coastdown"]["contrasts"].items():
            tl = cv["task_level"]
            mc = cv["episode_mcnemar"]
            print(f"  {ck}: diff={tl['diff']:+.3f} task_p={tl['p_signflip_2s']:.4f} mcnemar_p={mc['p_mcnemar_2s']:.5f}")


if __name__ == "__main__":
    main()
