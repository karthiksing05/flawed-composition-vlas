"""Frozen cross-model cell prior c3 for the XB supplement (experiments/prereg/xb_supp_pi0fast.txt).
c3(cell) = 1 - mean over {pi0, pi05, groot} of per-cell success, MESA and BiMESA, partner and held-out cells.  Never opens pi0fast files.
Writes results/bench/xb/pred_cellprior.json (mode "x") and prints its sha256."""
import glob, hashlib, json, os
XB = "/coc/flash10/ksingara3/flawed-composition-vlas/results/bench/xb"
SRC = ("pi0", "pi05", "groot")
out = f"{XB}/pred_cellprior.json"
assert not os.path.exists(out), "never overwrite"
res = {"source_models": SRC, "benches": {}}
for b in ("mesa", "bimesa"):
    c = json.load(open(f"{XB}/cells_{b}.json")); cells = {}
    for ct, key in (("heldout", "heldout_tasks"), ("partner", "partner_tasks")):
        for t in c[key]:
            per = {}
            for m in SRC:
                assert m != "pi0fast"
                fs = glob.glob(f"{XB}/roll/{b}/{m}/{t}/ep*.json")
                s = [bool(json.load(open(f))["success"]) for f in fs]
                per[m] = dict(n=len(s), success=sum(s) / len(s) if s else None)
            ok = [v["success"] for v in per.values() if v["success"] is not None]
            cells[t] = dict(ctype=ct, c3=1 - sum(ok) / len(ok) if ok else None, per_model=per)
    res["benches"][b] = cells
    print(b, "cells", len(cells), "missing", [t for t, v in cells.items() if any(p["n"] != 50 for p in v["per_model"].values())][:5])
with open(out, "x") as fh:
    json.dump(res, fh, indent=1)
print("[sha256]", out, hashlib.sha256(open(out, "rb").read()).hexdigest())
