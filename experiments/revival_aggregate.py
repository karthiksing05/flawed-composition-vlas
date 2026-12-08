"""Aggregate all revived flawed-composition-vlas experiments into a single verified JSON
and print clean markdown/LaTeX-ready summary tables.

Reads:
  1. results/revival/existing_audit.json             (LIBERO 5-VLA + XB 25,860-ep + CompoSuite k=20)
  2. results/revival/zeroshot_ablation/{model}_{mode}/tid_*.json  (Direction A Zero-Shot)
  3. results/revival/fewshot_vla/{model}_k{k}/eval_{rung}_{tag}.json (Direction A Few-Shot)
  4. results/revival/composuite_k{k}/rollout_{arm}_{grp}.json     (Direction B Lesion k=1,5,20)
"""
from __future__ import annotations

import glob
import json
import os
from pathlib import Path

import numpy as np

ROOT = Path("/coc/flash10/ksingara3/flawed-composition-vlas")
CA_ROOT = Path("/coc/flash10/ksingara3/compositional-architecture")
REV = ROOT / "results" / "revival"

KNOWN_TIDS = [0, 2, 4, 6, 10]
HELDOUT_TIDS = [16, 18, 20, 22, 24, 26]
ALL_TIDS = KNOWN_TIDS + HELDOUT_TIDS


def load_json(p):
    with open(p) as f:
        return json.load(f)


def extract_ep_successes(data):
    """Extract list of boolean episode successes from libero_client / pp_atlas_client JSON."""
    if isinstance(data, dict):
        if "episodes" in data and isinstance(data["episodes"], list):
            return [bool(e.get("success", False)) for e in data["episodes"]]
        if "tasks" in data and isinstance(data["tasks"], dict):
            out = []
            for t in data["tasks"].values():
                if isinstance(t, dict) and "episodes" in t:
                    out.extend(bool(e.get("success", False)) for e in t["episodes"])
            return out
        if "results" in data and isinstance(data["results"], list):
            return [bool(e.get("success", False)) for e in data["results"]]
    return []


def summarize_zeroshot():
    base = REV / "zeroshot_ablation"
    out = {}
    if not base.exists():
        return out
    for d in sorted(base.iterdir()):
        if not d.is_dir():
            continue
        name = d.name
        parts = name.split("_", 1)
        if len(parts) != 2:
            continue
        model, mode = parts
        known_s, ho_s = [], []
        per_tid = {}
        for tid in ALL_TIDS:
            p = d / f"tid_{tid}.json"
            if not p.exists():
                continue
            eps = extract_ep_successes(load_json(p))
            if not eps:
                continue
            rate = float(np.mean(eps))
            per_tid[str(tid)] = {"n": len(eps), "rate": round(rate, 4)}
            if tid in KNOWN_TIDS:
                known_s.extend(eps)
            else:
                ho_s.extend(eps)
        out.setdefault(model, {})[mode] = {
            "n_tasks_done": len(per_tid),
            "known_n": len(known_s),
            "known_rate": round(float(np.mean(known_s)), 4) if known_s else None,
            "heldout_n": len(ho_s),
            "heldout_rate": round(float(np.mean(ho_s)), 4) if ho_s else None,
            "per_tid": per_tid,
        }
    return out


def summarize_fewshot():
    base = REV / "fewshot_vla"
    out = {}
    if not base.exists():
        return out
    for d in sorted(base.iterdir()):
        if not d.is_dir():
            continue
        key = d.name
        out[key] = {}
        for rung in ("base", "rung0_joint", "rung1_shared", "rung1_shared_anchor", "rung1_shared_replay", "rung2_isolated", "rung3_structured"):
            row = {}
            for tag in ("base_goal", "new_env", "new_env_shift"):
                p = d / f"eval_{rung}_{tag}.json"
                if not p.exists():
                    continue
                eps = extract_ep_successes(load_json(p))
                if eps:
                    row[tag] = {"n": len(eps), "rate": round(float(np.mean(eps)), 4)}
            if row:
                out[key][rung] = row
    return out


def summarize_composuite():
    out = {}
    sources = {
        "k1": REV / "composuite_k1",
        "k5": REV / "composuite_k5",
        "k20": CA_ROOT / "results" / "cpt" / "composuite_actions",
    }
    for k_tag, d in sources.items():
        if not d.exists():
            continue
        out[k_tag] = {}
        for arm in ("base", "ft", "lora", "part_lora", "cpt_proj", "cpt_poe"):
            row = {}
            for grp in ("seen", "hollowbox", "objectwall", "pair"):
                p = d / f"rollout_{arm}_{grp}.json"
                if p.exists():
                    jd = load_json(p)
                    g = jd.get("groups", {}).get(grp, {})
                    if "mean" in g:
                        row[grp] = round(float(g["mean"]), 4)
            if row:
                if all(k in row for k in ("hollowbox", "objectwall", "pair")):
                    row["novel_mean"] = round(
                        (row["hollowbox"] + row["objectwall"] + row["pair"]) / 3.0, 4
                    )
                out[k_tag][arm] = row
    return out


def summarize_exp1_router():
    base = REV / "exp1_router"
    out = {}
    if not base.exists():
        return out
    for d in sorted(base.iterdir()):
        if not d.is_dir():
            continue
        cfg = d.name
        out[cfg] = {}
        for phase in ("base_goal", "new_env", "new_env_shift", "new_env_paraphrase", "new_env_paraphrase_canon"):
            ep_p = d / f"eval_router_{phase}.json"
            rt_p = d / f"routes_{phase}.json"
            row = {}
            if ep_p.exists():
                ed = load_json(ep_p)
                eps = extract_ep_successes(ed)
                if eps:
                    row["n_episodes"] = len(eps)
                    row["success_rate"] = round(float(np.mean(eps)), 4)
                    per_t = {}
                    for tid, tv in ed.get("tasks", {}).items():
                        teps = [bool(e.get("success", False)) for e in tv.get("episodes", [])]
                        if teps:
                            per_t[str(tid)] = {"k": sum(teps), "n": len(teps), "rate": round(float(np.mean(teps)), 4)}
                    row["per_task"] = per_t
            if rt_p.exists():
                rd = load_json(rt_p)
                if rd:
                    correct = 0
                    for r in rd:
                        tid = r.get("task_id_eval_only")
                        chosen = r.get("chosen")
                        if phase == "base_goal":
                            if chosen is None:
                                correct += 1
                        else:
                            if chosen == f"l90_{tid}":
                                correct += 1
                    row["route_n"] = len(rd)
                    row["route_acc"] = round(correct / len(rd), 4)
            if row:
                out[cfg][phase] = row
    return out


def main():
    res = {
        "zeroshot_ablation": summarize_zeroshot(),
        "fewshot_vla": summarize_fewshot(),
        "exp1_router": summarize_exp1_router(),
        "composuite_kshot": summarize_composuite(),
    }
    out_path = REV / "all_results_summary.json"
    with open(out_path, "w") as f:
        json.dump(res, f, indent=2)
    print(f"Saved {out_path}\n")

    print("=== DIRECTION A: ZERO-SHOT MODALITY & ATTENTION ABLATIONS ===")
    for model, modes in res["zeroshot_ablation"].items():
        print(f"\n[{model}]")
        for mode, d in modes.items():
            kr = f"{d['known_rate']:.3f}" if d["known_rate"] is not None else "  -  "
            hr = f"{d['heldout_rate']:.3f}" if d["heldout_rate"] is not None else "  -  "
            print(f"  {mode:16s} | tasks={d['n_tasks_done']:2d}/11 | known={kr} (n={d['known_n']:2d}) | heldout={hr} (n={d['heldout_n']:2d})")

    print("\n=== DIRECTION A: FEW-SHOT NEW-ENVIRONMENT STRUCTURAL LADDER ===")
    for cfg, rungs in res["fewshot_vla"].items():
        print(f"\n[{cfg}]")
        for rung, tags in rungs.items():
            parts = []
            for tag in ("base_goal", "new_env", "new_env_shift"):
                if tag in tags:
                    parts.append(f"{tag}={tags[tag]['rate']:.3f} (n={tags[tag]['n']})")
            print(f"  {rung:18s} | " + " | ".join(parts))

    print("\n=== DIRECTION A: EXP #1 AUTONOMOUS VLM SEMANTIC ROUTER ===")
    for cfg, phases in res["exp1_router"].items():
        print(f"\n[{cfg}]")
        for phase, v in phases.items():
            sr = f"{v['success_rate']:.3f}" if "success_rate" in v else "  -  "
            ra = f"{v['route_acc']:.3f}" if "route_acc" in v else "  -  "
            print(f"  {phase:20s} | SR={sr} (n={v.get('n_episodes',0):2d}) | route_acc={ra} (n={v.get('route_n',0):2d})")

    print("\n=== DIRECTION B: COMPOSUITE LIVE-MUJOCO k-SHOT LESION CURVE ===")
    for k_tag, arms in res["composuite_kshot"].items():
        print(f"\n[{k_tag}]")
        for arm, vals in arms.items():
            s = " ".join(f"{k}={v:.3f}" for k, v in vals.items())
            print(f"  {arm:10s} | {s}")


if __name__ == "__main__":
    main()
