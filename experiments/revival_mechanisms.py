"""Mechanistic trajectory analysis for Direction A Zero-Shot Modality & Cross-Attention Ablations.

Reads saved tid_*.json + tid_*_track.npz across all (model, mode) directories under
results/revival/zeroshot_ablation/ and computes:
  1. Phase-level failure breakdown (using pp_atlas.classify):
     - success
     - GRASP_wrong (bound != None and bound != instructed_obj)
     - GRASP_miss  (never grasped instructed object, bound in (None, instructed_obj))
     - HANDOFF     (grasped instructed object, carried away from instructed target -> cue-routed wrong target)
     - TRANSPORT   (moved partway toward target, failed to arrive)
     - RELEASE     (arrived within 10cm of target, failed to seat/release -> geometric precision error)
     - PHYSICS     (seated within 3cm, failed physics predicate)
  2. For lang_swap: exact Causal Language Compliance rate (did the robot displace/grasp the SWAPPED
     prompt's object vs. stick to the original/habitual object?).
  3. For lang_drop: exact Visual-Shortcut Action Rate (with empty language, how often does the robot
     still confidently grasp a scene object?).
  4. Cheese (1-partner N1-N3) vs Bottle (2-partner N4-N6) phase-level double dissociation under wrist_postgrasp.
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path("/coc/flash10/ksingara3/flawed-composition-vlas")
sys.path.insert(0, str(ROOT / "experiments"))
import pp_atlas as PA  # noqa: E402
from revival_ablate_serve import SWAP_MAP  # noqa: E402

N2 = json.load(open(ROOT / "results/flawed/n2_tasks.json"))["tasks"]
KNOWN_TIDS = [0, 2, 4, 6, 10]
CHEESE_TIDS = [16, 18, 20]
BOTTLE_TIDS = [22, 24, 26]
HELDOUT_TIDS = CHEESE_TIDS + BOTTLE_TIDS

# Map prompt text -> instructed object entity name
TEXT_TO_OBJ = {}
for t in N2:
    if t["tid"] % 2 == 0:
        TEXT_TO_OBJ[t["language"].strip().lower()] = t["object"]


def analyze_dir(d: Path):
    res = {}
    for group_name, tids in [("known", KNOWN_TIDS), ("heldout", HELDOUT_TIDS),
                             ("cheese", CHEESE_TIDS), ("bottle", BOTTLE_TIDS)]:
        counts = Counter()
        swap_follow = 0
        swap_orig = 0
        any_grasp = 0
        total = 0
        for tid in tids:
            jp = d / f"tid_{tid}.json"
            tp = d / f"tid_{tid}_track.npz"
            if not jp.exists() or not tp.exists():
                continue
            jd = json.load(open(jp))
            eps = list(jd["tasks"].values())[0]["episodes"]
            tracks = PA.load_track(str(tp))
            oe = N2[tid]["object"]
            lang = N2[tid]["language"].strip().lower()
            swapped_lang = SWAP_MAP.get(lang, "put the wine bottle on the rack")
            swapped_obj = TEXT_TO_OBJ.get(swapped_lang, "wine_bottle_1")

            for ep, tr in zip(eps, tracks):
                total += 1
                dist = np.linalg.norm(tr["obj"] - tr["tgt"], axis=-1)
                st, sub, _ = PA.classify(tr["held"], dist, bool(ep["success"]), ep.get("bound"), oe)
                if st == "GRASP":
                    key = "GRASP_wrong" if sub == "other_object" else "GRASP_miss"
                else:
                    key = st
                counts[key] += 1
                bnd = ep.get("bound")
                if bnd is not None:
                    any_grasp += 1
                    if bnd == swapped_obj:
                        swap_follow += 1
                    elif bnd == oe:
                        swap_orig += 1
        if total > 0:
            res[group_name] = {
                "n": total,
                "shares": {k: round(counts[k] / total, 4) for k in
                           ("success", "GRASP_wrong", "GRASP_miss", "HANDOFF", "TRANSPORT", "RELEASE", "PHYSICS")},
                "any_object_displaced": round(any_grasp / total, 4),
                "swap_obj_followed": round(swap_follow / total, 4),
                "orig_obj_displaced": round(swap_orig / total, 4),
            }
    return res


def main():
    base = ROOT / "results/revival/zeroshot_ablation"
    out = {}
    for d in sorted(base.iterdir()):
        if not d.is_dir():
            continue
        parts = d.name.split("_", 1)
        if len(parts) != 2:
            continue
        model, mode = parts
        out.setdefault(model, {})[mode] = analyze_dir(d)

    out_p = ROOT / "results/revival/mechanisms_summary.json"
    with open(out_p, "w") as f:
        json.dump(out, f, indent=2)
    print(f"Saved {out_p}\n")

    for model in ("pi05", "groot", "smolvla", "xvla"):
        if model not in out:
            continue
        print(f"================ {model.upper()} ================")
        for grp in ("known", "heldout", "cheese", "bottle"):
            print(f"  -- {grp} --")
            for mode, md in sorted(out[model].items()):
                if grp not in md:
                    continue
                g = md[grp]
                sh = g["shares"]
                extra = ""
                if mode == "lang_swap":
                    extra = f" | swap_obj={g['swap_obj_followed']:.2f} orig_obj={g['orig_obj_displaced']:.2f}"
                elif mode == "lang_drop":
                    extra = f" | any_obj_displ={g['any_object_displaced']:.2f}"
                print(
                    f"    {mode:16s} (n={g['n']:2d}) | S={sh['success']:.2f} "
                    f"Gw={sh['GRASP_wrong']:.2f} Gm={sh['GRASP_miss']:.2f} "
                    f"HO={sh['HANDOFF']:.2f} TR={sh['TRANSPORT']:.2f} RL={sh['RELEASE']:.2f}{extra}"
                )


if __name__ == "__main__":
    main()
