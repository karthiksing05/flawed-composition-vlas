"""Phase 1 CPU audit: aggregate preserved LIBERO (5 VLAs), 4-benchmark XB (25,860 episodes),
and CompoSuite 1D action-chunk lesion results into a single verified JSON for the revived survey paper.
Reads only pre-aggregated JSONs (fast, <1s, <50MB RAM).
"""
import json
import os
from pathlib import Path

ROOT = Path("/coc/flash10/ksingara3/flawed-composition-vlas")
CA_ROOT = Path("/coc/flash10/ksingara3/compositional-architecture")
OUT = ROOT / "results" / "revival" / "existing_audit.json"
OUT.parent.mkdir(parents=True, exist_ok=True)


def load_json(p):
    with open(p) as f:
        return json.load(f)


def audit_libero():
    fresh = load_json(ROOT / "results/flawed/pp_atlas_fresh_read.json")
    summary = {}
    for m, d in fresh.items():
        if not isinstance(d, dict) or "familiar" not in d:
            continue
        fam = d["familiar"]
        pt = fam.get("per_task", {})
        ks = [v["success"] for k, v in pt.items() if k.startswith("K")]
        ns = [v["success"] for k, v in pt.items() if k.startswith("N")]
        summary[m] = {
            "known_mean": round(sum(ks) / len(ks), 4) if ks else None,
            "heldout_mean": round(sum(ns) / len(ns), 4) if ns else None,
            "within_E": round(fam["groups"]["within"]["E"], 4),
            "within_ci": [round(x, 4) for x in fam["groups"]["within"]["ci"]],
            "cross_E": round(fam["groups"]["cross"]["E"], 4),
            "cross_ci": [round(x, 4) for x in fam["groups"]["cross"]["ci"]],
            "grasp_E": round(fam["stages"]["GRASP"]["E"], 4),
            "grasp_ci": [round(x, 4) for x in fam["stages"]["GRASP"]["ci"]],
            "handoff_E": round(fam["stages"]["HANDOFF"]["E"], 4),
        }
    return summary


def audit_xb():
    rm = load_json(ROOT / "results/bench/xb/read_main_fix2.json")
    cls = load_json(ROOT / "results/bench/xb/classes.json")
    gs = load_json(ROOT / "results/bench/xb/gsplit_exploratory.json")["gsplit"]
    dm = load_json(ROOT / "results/bench/xb/deep_mesa.json")
    dr = load_json(ROOT / "results/bench/xb/deep_rcrt.json")

    rows = []
    for bench, models in rm["bench"].items():
        for m, r in models.items():
            ck = f"{bench}/{m}"
            c_ho = cls.get(ck, {}).get("heldout", {}).get("shares", {})
            c_pa = cls.get(ck, {}).get("partner", {}).get("shares", {})
            g_diff = gs.get(ck, {}).get("diff", {})
            rows.append({
                "bench": bench,
                "model": m,
                "testable": r["testable"],
                "n_heldout_cells": r["n_heldout_cells"],
                "n_partner_cells": r["n_partner_cells"],
                "partner_success": round(r["partner_success"], 4),
                "heldout_success": round(r["heldout_success"], 4),
                "E": round(r["E"], 4),
                "E_ci": [round(x, 4) for x in r["E_ci"]],
                "W_ho": round(c_ho.get("W", 0.0), 4),
                "W_pa": round(c_pa.get("W", 0.0), 4),
                "G_ho": round(c_ho.get("G", 0.0), 4),
                "G_pa": round(c_pa.get("G", 0.0), 4),
                "O_ho": round(c_ho.get("O", 0.0), 4),
                "O_pa": round(c_pa.get("O", 0.0), 4),
                "G_other_rate_diff": (
                    round(g_diff["other/rate_per_episode"]["heldout_minus_partner"], 4)
                    if "other/rate_per_episode" in g_diff else None
                ),
                "G_other_rate_ci": (
                    [round(x, 4) for x in g_diff["other/rate_per_episode"]["ci95"]]
                    if "other/rate_per_episode" in g_diff else None
                ),
            })

    # Extract variance decomposition (SS_cell) from deep_mesa & deep_rcrt
    var_decomp = {}
    for b in ("mesa", "bimesa"):
        if b in dm and "B" in dm[b] and "anova" in dm[b]["B"]:
            var_decomp[b] = dm[b]["B"]["anova"]
    for b in ("robocasa", "robotwin"):
        if b in dr and "B" in dr[b] and "anova" in dr[b]["B"]:
            var_decomp[b] = dr[b]["B"]["anova"]

    return {
        "rows": rows,
        "x5_pooled": rm["contrasts"]["x5"],
        "var_decomp": var_decomp,
    }


def audit_composuite_actions():
    ca_dir = CA_ROOT / "results/cpt/composuite_actions"
    out = {}
    for arm in ("base", "ft", "lora", "part_lora", "cpt_proj", "cpt_poe"):
        out[arm] = {}
        for suite in ("seen", "hollowbox", "objectwall", "pair"):
            p = ca_dir / f"rollout_{arm}_{suite}.json"
            if p.exists():
                d = load_json(p)
                g = d.get("groups", {}).get(suite, {})
                out[arm][suite] = {
                    "mean_success": round(g.get("mean", 0.0), 4),
                    "n_cells": len(g.get("rows", [])),
                }
    return out


def main():
    res = {
        "libero_5vla_fresh": audit_libero(),
        "xb_4bench_25860ep": audit_xb(),
        "composuite_1d_lesion": audit_composuite_actions(),
    }
    with open(OUT, "w") as f:
        json.dump(res, f, indent=2)
    print(f"Wrote {OUT}")
    print("\n=== LIBERO 5-VLA FRESH STATES ===")
    for m, d in res["libero_5vla_fresh"].items():
        print(f"  {m:8s} | known={d['known_mean']:.3f} | ho={d['heldout_mean']:.3f} | cross_E={d['cross_E']:+.3f} | grasp_E={d['grasp_E']:+.3f}")
    print("\n=== XB 12 MODEL-BENCHMARK PAIRS ===")
    for r in res["xb_4bench_25860ep"]["rows"]:
        tag = "" if r["testable"] else " [untestable]"
        go = f" G_other_diff={r['G_other_rate_diff']:+.3f}" if r["G_other_rate_diff"] is not None else ""
        print(f"  {r['bench']:8s}/{r['model']:7s} | pa={r['partner_success']:.3f} ho={r['heldout_success']:.3f} E={r['E']:+.3f} | W={r['W_ho']:.3f} G={r['G_ho']:.3f}(+{r['G_ho']-r['G_pa']:+.3f}) O={r['O_ho']:.3f}{go}{tag}")
    print("\n=== COMPOSUITE 1D ACTION LESION ===")
    for arm, suites in res["composuite_1d_lesion"].items():
        if not suites:
            continue
        s_str = " ".join(f"{k}={v['mean_success']:.3f}" for k, v in suites.items())
        print(f"  {arm:10s} | {s_str}")


if __name__ == "__main__":
    main()
