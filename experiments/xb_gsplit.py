"""EXPLORATORY, POST HOC, NOT REGISTERED.  Splits the G class (instructed object never lifted 2 cm) on MESA / BiMESA.
CPU, numpy.  Writes results/bench/xb/gsplit_exploratory.json (mode "x": refuses to overwrite).

Rule (policy-free, fixed before looking at any output).  For every episode that cls_mesa (xb_classes.py) labels G:
  candidates = every object in the npz except the instructed one that is not receptacle-class (category contains an RKEYS word),
               plus the instructed object itself (instructed object = first name whose category contains info["objects"][0], as in cls_mesa).
  d(t, j) = min over arms of ||eef_arm(t) - pos_j(t)||  (eef reshaped (-1,3) per step, so BiMESA's two arms are both used).
  dmin_j = min over t of d(t, j).  The closest approach (t*, j*) = argmin over (t, j) of d over all candidates.
  G-near  : dmin_instructed < 5 cm (the end effector reached the instructed object but never lifted it: fumbled grasp).
  G-other : not G-near, dmin_{j*} < 5 cm and j* is not the instructed object (the end effector went to a different object).
  G-none  : otherwise (never within 5 cm of any non-receptacle object).
For G-other on held-out cells only, we also record whether the object reached (category) is one of the instructed receptacle's trained
partner objects (cells_<bench>.json heldout_info[task]["partners_receptacle"], a list of [object name, count]; matched by substring on the
normalised category).  Partner cells carry no such list, so this is not computed for them.
Shares are among G episodes, pooled over cells within (bench, model, cell_type).  Held-out minus partner difference: cell bootstrap
(resample cells within cell type, B=2000, default_rng(0)) of the ratio-of-sums share; also reported as a per-episode rate (G-other / all episodes).
Task 2 (descriptive): partner-count distributions from pred_<bench>.json, plus mean E from read_main_fix1.json.
"""
import glob, json, os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from xb_classes import cls_mesa, RKEYS, kc, XB

THR = 0.05
B = 2000


def analyse(ep, npz, info, cell):
    names = list(npz["names"]); pos = np.asarray(npz["pos"]); cats = ep["objects_categories"]
    ob = [i for i, n in enumerate(names) if info["objects"][0].replace(" ", "_") in kc(cats.get(n, ""))]
    i = ob[0]
    e = np.asarray(npz["eef"]).reshape(pos.shape[0], -1, 3)  # (T, arms, 3)
    cand = [j for j, n in enumerate(names) if j == i or not any(k in kc(cats.get(n, "")) for k in RKEYS)]
    d = np.stack([np.linalg.norm(e - pos[:, j, None, :], axis=2).min(axis=1) for j in cand], axis=1)  # (T, ncand)
    dmin = d.min(axis=0)
    t, c = np.unravel_index(np.argmin(d), d.shape); jstar = cand[c]
    di = dmin[cand.index(i)]
    if di < THR:
        lab = "near"
    elif dmin[c] < THR and jstar != i:
        lab = "other"
    else:
        lab = "none"
    rec = dict(label=lab, d_instr=float(di), d_star=float(dmin[c]), t_star=int(t), star=names[jstar], star_cat=cats.get(names[jstar], ""), instr=names[i], T=int(pos.shape[0]))
    if lab == "other" and "partners_receptacle" in info:
        sc = kc(cats.get(names[jstar], ""))
        rec["star_trained_with_recep"] = bool(any(kc(p[0]) in sc for p in info["partners_receptacle"]))
    return rec




def main():
    out = f"{XB}/gsplit_exploratory.json"
    assert not os.path.exists(out), "never overwrite"
    exc = json.load(open(f"{XB}/excluded_models.json"))
    res = {"_label": "EXPLORATORY, post hoc, not registered", "_rule": __doc__.split("Rule")[1].split("Task 2")[0], "gsplit": {}, "partner_counts": {}}
    rng = np.random.default_rng(0)
    shown = set()
    for bench in ("mesa", "bimesa"):
        cj = json.load(open(f"{XB}/cells_{bench}.json")); infos = {**cj["heldout_info"], **cj["partner_info"]}
        for mdir in sorted(glob.glob(f"{XB}/roll/{bench}/*")):
            m = os.path.basename(mdir)
            if m in exc.get(bench, []):
                continue
            percell = {"heldout": {}, "partner": {}}  # cell -> counts
            nx = 0
            for jf in sorted(glob.glob(f"{mdir}/*/ep*.json")):
                nz = jf[:-5] + ".npz"
                if not os.path.exists(nz):
                    continue
                ep = json.load(open(jf)); npz = np.load(nz, allow_pickle=True)
                ct = ep["cell_type"]; task = ep["task"]; info = infos[task]
                c = percell[ct].setdefault(task, dict(n=0, G=0, near=0, other=0, none=0, other_trained=0, other_untrained=0))
                c["n"] += 1
                try:
                    cl = cls_mesa(ep, npz, info)
                except Exception:
                    continue
                if cl != "G":
                    continue
                c["G"] += 1
                r = analyse(ep, npz, info, task)
                c[r["label"]] += 1
                if "star_trained_with_recep" in r:
                    c["other_trained" if r["star_trained_with_recep"] else "other_untrained"] += 1
                if (bench, r["label"]) not in shown and ct == "heldout":  # spot-check print: first heldout episode of each label per bench
                    shown.add((bench, r["label"])); print("SPOT", bench, m, task, ep["episode"], r, "instruction:", ep["instruction"], flush=True)
            entry = {}
            for ct, cells in percell.items():
                tot = {k: sum(c[k] for c in cells.values()) for k in ("n", "G", "near", "other", "none", "other_trained", "other_untrained")}
                tot["share_among_G"] = {k: (tot[k] / tot["G"] if tot["G"] else None) for k in ("near", "other", "none")}
                tot["n_cells"] = len(cells)
                entry[ct] = tot
            diff = {}
            for k in ("near", "other", "none"):
                for kind, den in (("share_among_G", "G"), ("rate_per_episode", "n")):
                    def st(cs):
                        dd = sum(c[den] for c in cs)
                        return sum(c[k] for c in cs) / dd if dd else np.nan
                    H = list(percell["heldout"].values()); P = list(percell["partner"].values())
                    pt = st(H) - st(P)
                    bs = []
                    for _ in range(B):
                        hs = [H[i] for i in rng.integers(0, len(H), len(H))]; ps = [P[i] for i in rng.integers(0, len(P), len(P))]
                        bs.append(st(hs) - st(ps))
                    bs = np.asarray(bs)
                    diff[f"{k}/{kind}"] = dict(heldout_minus_partner=float(pt), ci95=[float(np.nanpercentile(bs, 2.5)), float(np.nanpercentile(bs, 97.5))])
            entry["diff"] = diff
            res["gsplit"][f"{bench}/{m}"] = entry
            print(bench, m, json.dumps({ct: {k: v for k, v in entry[ct].items()} for ct in ("heldout", "partner")}), flush=True)
            print("  diff", {k: (round(v["heldout_minus_partner"], 3), [round(x, 3) for x in v["ci95"]]) for k, v in diff.items()}, flush=True)

    # Task 2: partner counts (descriptive)
    E = json.load(open(f"{XB}/read_main_fix1.json"))["bench"]
    summ = lambda a: dict(n=len(a), median=float(np.median(a)), min=int(np.min(a)), max=int(np.max(a))) if len(a) else None
    for bench, files in (("mesa", ["pred_mesa"]), ("bimesa", ["pred_bimesa"]), ("robocasa", ["pred_robocasa"]), ("robotwin", ["pred_robotwin", "pred_robotwin_smolvla"])):
        cells = {}
        for f in files:
            for mm, md in json.load(open(f"{XB}/{f}.json"))["models"].items():
                for cn, cv in md["cells"].items():
                    cells[cn] = (cv["ctype"], cv.get("object_partner_count"), cv.get("receptacle_partner_count"))
        h = [v for v in cells.values() if v[0] == "heldout"]; p = [v for v in cells.values() if v[0] == "partner"]
        ok = lambda L, i: [v[i] for v in L if v[i] is not None]
        mn = [min(v[1], v[2]) for v in h if v[1] is not None and v[2] is not None]
        Es = {mm: ev["E"] for mm, ev in E.get(bench, {}).items()}
        res["partner_counts"][bench] = dict(
            heldout=dict(object_partner_count=summ(ok(h, 1)), receptacle_partner_count=summ(ok(h, 2)), min_obj_rec=summ(mn)),
            partner=dict(object_partner_count=summ(ok(p, 1)), receptacle_partner_count=summ(ok(p, 2))),
            E_per_model=Es, E_mean=float(np.mean(list(Es.values()))) if Es else None,
            median_heldout_min_partner_count=float(np.median(mn)) if mn else None)
        print("PC", bench, json.dumps(res["partner_counts"][bench]), flush=True)
    with open(out, "x") as fh:
        json.dump(res, fh, indent=1)


if __name__ == "__main__":
    main()
