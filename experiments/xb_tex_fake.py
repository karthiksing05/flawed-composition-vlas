"""SYNTHETIC read_main.json / classes.json matching the xb_read.py / xb_classes.py schema, for testing xb_tex.py.  Never writes into results/.
Usage: python experiments/xb_tex_fake.py OUTDIR"""
import json, os, random, sys

out = sys.argv[1]
assert "/results/" not in os.path.abspath(out), "never into results/"
os.makedirs(out, exist_ok=True)
rnd = random.Random(0)
BM = {"mesa": ["pi0", "pi05", "pi0fast", "groot"], "bimesa": ["pi0", "pi05", "pi0fast", "groot"], "robocasa": ["pi0", "pi05", "groot15", "xvla"], "robotwin": ["xvla", "pi05", "smolvla"]}
R = {"bench": {}, "missing": []}
for b, ms in BM.items():
    R["bench"][b] = {}
    for m in ms:
        base = rnd.uniform(.1, .7); E = rnd.uniform(-.15, .3); lo = E - .08
        R["bench"][b][m] = dict(partner_success=base, heldout_success=1 - (1 - base) - E, E=E, E_ci=[lo, E + .08], testable=base >= .3,
                                p_E_gt0=.01, tost_p=.2, n_heldout_cells=17, n_partner_cells=30, published_id=.628 if (b, m) == ("mesa", "pi05") else None,
                                k1_flag=False if (b, m) == ("mesa", "pi05") else None)
C = {}
for k, n, kn in (("x1", 4, 3), ("x2", 3, 2), ("x3", 4, 2), ("x4", 4, 3)):
    C[k] = dict(testable_models=["a"] * n, n_testable=n, satisfied=["a"] * (kn - 1), k_needed=kn, supported=(k != "x3"), p=.004 * n)
C["x2"]["n_testable"] = 1   # exercise UNTESTABLE branch
C["x5"] = dict(rho=-.21, ci=[-.33, -.08], n_rows=120, supported=True, p=.003)
C["p1"] = dict(per_bench={"mesa": dict(auc_v1=.7, auc_b2=.6, diff=.1, ci=[.02, .18], p=.01, n=40), "robocasa": dict(auc_v1=.55, auc_b2=.6, diff=-.05, ci=[-.2, .1], p=.7, n=30)}, supported=False, p=.7)
C["p2"] = dict(auc=.62, ci=[.54, .7], supported=True, n=70, note="pooled")
names = {k: C[k]["p"] for k in ("x1", "x2", "x3", "x5", "p1")}
for i, (k, p) in enumerate(sorted(names.items(), key=lambda t: t[1])):
    C[k]["holm"] = dict(p=p, adj=min(1, p * (5 - i)), survives=p * (5 - i) < .025)
del C["x4"]["supported"]    # exercise missing-field branch
R["contrasts"] = C; R["prereg_sha256"] = "0" * 64
for nm in ("read_main.json", "read_main_fix1.json"):
    json.dump(R, open(out + "/" + nm, "w"), indent=1)
K = {}
for b, ms in BM.items():
    for m in ms:
        K[f"{b}/{m}"] = {}
        for ct in ("heldout", "partner"):
            cnt = {c: rnd.randint(0, 100) for c in "SGWOHX"}
            if (b, m, ct) == ("robotwin", "smolvla", "heldout"):
                cnt.pop("W")
            tot = sum(cnt.values())
            K[f"{b}/{m}"][ct] = dict(counts=cnt, shares={c: v / tot for c, v in cnt.items()})
json.dump(K, open(out + "/classes.json", "w"), indent=1)
print("fake written to", out)
