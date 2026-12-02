"""EXPLORATORY, POST HOC, NOT REGISTERED.  Deep descriptive analysis of what goes wrong, and why, on MESA and BiMESA (all cells, not only held-out minus partner).
CPU, numpy only.  Models pi0, pi05, groot (pi0fast excluded, excluded_models.json).  Writes results/bench/xb/deep_mesa.json and docs/notes/xb_deep_mesa.md (both mode "x": refuse to overwrite).
Every number in the outputs is labelled exploratory; nothing here is registered and no threshold was tuned on outcomes.

ANALYSIS PLAN (written before the first run of this script)
Units.  Cell = task (heldout or partner cell, 50 init states 0-49, identical scenes across models).  Episode class = cls_mesa (xb_classes.py: S/G/W/O/H/X), reused unchanged.
Cell-level resampling = cell bootstrap B=1000, np.random.default_rng(0), one generator used in a fixed order.
A. Failure atlas.  Class shares per model over all episodes.  Per task, per instructed-object category (info["objects"][0]) and per receptacle category (info["receptacle"], fine, e.g. cabinet:middle),
   pooled over models and cell types and per model: n, success, dominant failure class (class with the most failures, and its share of failures).  10 worst tasks per benchmark by pooled success, with 2 example episode paths per class.
   Also success by task variant (plain / open_place / ... / handoff) as a descriptive aid.
B. Shared difficulty.  S[c,m] = success rate of cell c, model m (cells with all three models).  Spearman between model pairs (cell bootstrap CI), split-half reliability per model (even vs odd init state, Spearman-Brown),
   additive two-way decomposition SS_total = SS_cell + SS_model + SS_resid (shares, cell bootstrap CI; SS_resid = cell x model interaction + binomial noise, approximate binomial noise share reported),
   and episode-level co-failure within cells: for each model pair, mean_over_(cell,init)[fail_a * fail_b] minus the same quantity expected from the cell failure rates (excess co-failure beyond what cell difficulty implies; cell bootstrap CI).
C. Correlates of per-cell failure rate (1 - success), Spearman with cell-bootstrap CI, per model and pooled (mean over the three models; for MESA also pi0+pi05 only because GR00T is below the .30 testability floor).
   Predictors per cell: object training episodes (audit episodes_object, keyed by object name, from the audit rows of cells__*composite__vs__<train>.json), receptacle training episodes (audit episodes_receptacle keyed by fixture[:region]),
   object / receptacle partner counts (cells_<bench>.json), reset xy distance object-receptacle (mean over episodes; receptacle identified by the name rule below), number of other scene objects (names minus instructed object minus receptacle,
   fixtures included), held-out indicator.  Cells whose object/receptacle is not in the audit rows have NaN episode counts and drop out of those correlations (n reported).  Object category size proxy: not derivable from the
   category names (they carry asset ids, no sizes): skipped.  Held-out-only registered partner-count contrast (my operationalisation of the registered contrast: Spearman of held-out failure rate with min(object, receptacle) partner count;
   also each count alone), with and without object training-episode count as a covariate (partial Spearman: ranks regressed on the covariate's ranks).
D. Timing and progress.  (Revised after a first run showed the step horizon is not a per-task constant: episode lengths of failures are 500, 800, 1100, 1400, 1700, i.e. a progress-extended budget; the check
   "steps = 500 + 300 x len(completed_subtasks)" is now computed and reported rather than assumed.)  Share of failures ending on the 500+300k ladder / exactly at 500+300 x completed / below it, per model and class;
   progress funnel (share of episodes with each completed-subtask token, per variant and model); the benchmark's distractor_completed flag among failures, held-out vs partner (cell bootstrap);
   for successes: first_success_step held-out vs partner per model, all variants and plain only (cell bootstrap of the difference of ratio-of-sums means, resampling cells within cell type).
   Additional A groups added after the first run: task family (handoff / sided / unsided) and single vs multi-object instructions; C also reports a plain-variant-only block and, after the second run showed
   a strong reset-distance correlation on BiMESA that could be a family effect, within-family correlations (pooled3 failure).
E. G failures.  Reuse xb_gsplit.analyse (near / other / none, 5 cm).  For G-other: object reached (type from the category with the robocasa_/a_i_ prefixes and trailing ids stripped); trained-with-instructed-receptacle = its type is in the set of
   objects trained with the receptacle (audit partners_same_receptacle_other_object union objects of partner cells with that receptacle); nearer = closer to the end effector at t=0 than the instructed object (min over arms).
   Chance baseline per G-other episode = share of the other non-receptacle scene objects that are trained-with-receptacle / nearer than the instructed one; observed minus chance with cell bootstrap CI.
F. O and H.  Receptacle = the scene object whose category contains the receptacle word (rule in find_recep: dest_object in BiMESA; drainer, slide_cabinet, cabinet (not slide), box, cutting_board; fixture distractors skipped).
   Reported: xy distance of the instructed object's final position to the receptacle centre (<10 cm, 10-30, >=30 cm; median), within 8 cm xy of another non-receptacle scene object, final z more than 10 cm below reset (fell), moved less than 5 cm from reset.
   Table-edge: not derivable (no table extent in the logs), skipped.
Spot checks: raw positions are printed for up to 3 episodes chosen by fixed rules (first held-out G-other of mesa/pi0, first H of mesa/groot, first O of bimesa/groot).
"""
import glob, json, os, re, sys, collections
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from xb_classes import cls_mesa, RKEYS, kc, XB, ROOT
from xb_gsplit import analyse

B = 1000
MODELS = ["pi0", "pi05", "groot"]
CLASSES = ["S", "G", "W", "O", "H", "X"]
FAILC = ["G", "W", "O", "H", "X"]
AUD = ROOT + "/results/bench/mesa/audit"
AUDIT_FILE = {"mesa": "cells__mesa-composite__vs__mesa-70-lerobot.json", "bimesa": "cells__bimesa-composite__vs__bimesa-57-lerobot.json"}
rng = np.random.default_rng(0)


# ---------------------------------------------------------------- helpers
def jsonable(o):
    if isinstance(o, dict):
        return {str(k): jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


def rank(x):
    x = np.asarray(x, float)
    u, inv, cnt = np.unique(x, return_inverse=True, return_counts=True)
    return (np.cumsum(cnt) - (cnt - 1) / 2.0)[inv]


def spearman(x, y):
    x = np.asarray(x, float); y = np.asarray(y, float)
    m = np.isfinite(x) & np.isfinite(y)
    if m.sum() < 4:
        return np.nan
    rx, ry = rank(x[m]), rank(y[m])
    if rx.std() == 0 or ry.std() == 0:
        return np.nan
    return float(np.corrcoef(rx, ry)[0, 1])


def partial_spearman(x, y, z):
    x = np.asarray(x, float); y = np.asarray(y, float); z = np.asarray(z, float)
    m = np.isfinite(x) & np.isfinite(y) & np.isfinite(z)
    if m.sum() < 5:
        return np.nan
    rx, ry, rz = rank(x[m]), rank(y[m]), rank(z[m])
    if rz.std() == 0:
        return np.nan
    res = lambda a: a - np.polyval(np.polyfit(rz, a, 1), rz)
    ex, ey = res(rx), res(ry)
    if ex.std() < 1e-12 or ey.std() < 1e-12:
        return np.nan
    return float(np.corrcoef(ex, ey)[0, 1])


def boot_stat(n, fn):
    """cell bootstrap of fn(index array); returns (point, lo, hi, n_valid_boots)."""
    pt = fn(np.arange(n))
    bs = np.array([fn(rng.integers(0, n, n)) for _ in range(B)], float)
    bs = bs[np.isfinite(bs)]
    if len(bs) < B // 2:
        return pt, np.nan, np.nan, len(bs)
    return pt, float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)), len(bs)


def fmt(t, d=3):
    pt, lo, hi = t[0], t[1], t[2]
    if pt is None or not np.isfinite(pt):
        return "n/a"
    s = f"{pt:+.{d}f} [{lo:+.{d}f},{hi:+.{d}f}]" if np.isfinite(lo) else f"{pt:+.{d}f} [n/a]"
    return s + ("*" if np.isfinite(lo) and (lo > 0 or hi < 0) else "")


def md_table(headers, rows):
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def base_type(cat):
    c = kc(cat)
    c = re.sub(r"^robocasa_", "", c)
    c = re.sub(r"^a_i_", "", c)
    c = re.sub(r"(_\d+)+$", "", c)
    return c


def name_matches_type(obj, typ):
    o = kc(obj)
    return typ == o or re.search(rf"(^|_){re.escape(o)}(_|$)", typ) is not None


def find_recep(names, cats, i, info):
    if "dest_object" in names:
        return names.index("dest_object")
    base = info["receptacle"].split(":")[0]
    key = {"dish drainer": "drainer", "slide cabinet": "slide_cabinet", "cabinet": "cabinet", "box": "box", "cutting board": "cutting_board"}.get(base, base.replace(" ", "_"))
    c = []
    for j, n in enumerate(names):
        if j == i or "distractor" in n:
            continue
        k = kc(cats.get(n, ""))
        if key in k and not (key == "cabinet" and "slide_cabinet" in k):
            c.append(j)
    return c[0] if c else None


# ---------------------------------------------------------------- audit-derived tables
def audit_tables(bench, cj):
    rows = json.load(open(f"{AUD}/{AUDIT_FILE[bench]}"))
    obj_eps, rec_eps, trained = {}, {}, collections.defaultdict(set)
    incons = []
    for r in rows:
        o = r["object"]; rk = r["fixture"] + (":" + r["region"] if r["region"] else "")
        for d, k, v in ((obj_eps, o, r["episodes_object"]), (rec_eps, rk, r["episodes_receptacle"])):
            if k in d and d[k] != v:
                incons.append((k, d[k], v))
            d[k] = v
        for p in r["partners_same_receptacle_other_object"]:
            trained[rk].add(kc(p[0]))
    for t, pi in cj["partner_info"].items():
        for o in pi["objects"]:
            trained[pi["receptacle"]].add(kc(o))
    return obj_eps, rec_eps, trained, incons


# ---------------------------------------------------------------- per-episode processing
def process(bench, m, jf, ep, npz, info, trained):
    names = list(npz["names"]); pos = np.asarray(npz["pos"]); cats = ep["objects_categories"]; T = pos.shape[0]
    try:
        cl = cls_mesa(ep, npz, info)
    except Exception:
        cl = "X"
    rec = dict(path=os.path.relpath(jf, XB + "/roll"), model=m, task=ep["task"], ct=ep["cell_type"], succ=bool(ep["success"]), cls=cl, steps=int(ep["steps"]),
               fss=ep.get("first_success_step"), init=ep["init_state_idx"], n_scene=len(names),
               toks=sorted(set(re.findall(r"\('([a-zA-Z_]+)'", " ".join(ep.get("completed_subtasks", []))))), ncomp=len(ep.get("completed_subtasks", [])), dist=bool(ep.get("distractor_completed")))
    ob =[i for i, n in enumerate(names) if info["objects"][0].replace(" ", "_") in kc(cats.get(n, ""))]
    if not ob:
        return rec
    i = ob[0]
    r = find_recep(names, cats, i, info)
    rec["recep_found"] = r is not None
    rec["n_other"] = len(names) - 1 - (1 if r is not None else 0)
    rec["d_reset"] = float(np.linalg.norm(pos[0, i, :2] - pos[0, r, :2])) if r is not None else np.nan
    tset = trained.get(info["receptacle"])
    e = np.asarray(npz["eef"]).reshape(T, -1, 3)
    d0 = lambda j: float(np.linalg.norm(e[0] - pos[0, j][None, :], axis=1).min())
    if cl == "G":
        a = analyse(ep, npz, info, ep["task"])
        rec["g"] = a["label"]; rec["g_d_instr"] = a["d_instr"]
        if a["label"] == "other":
            star = names.index(a["star"]); st = base_type(cats.get(a["star"], ""))
            cand = [j for j, n in enumerate(names) if j != i and not any(k in kc(cats.get(n, "")) for k in RKEYS)]
            rec["g_star_type"] = st
            rec["g_star_nearer"] = bool(d0(star) < d0(i))
            rec["chance_nearer"] = float(np.mean([d0(j) < d0(i) for j in cand])) if cand else np.nan
            if tset is not None:
                rec["g_star_trained"] = bool(any(name_matches_type(o, st) for o in tset))
                rec["chance_trained"] = float(np.mean([any(name_matches_type(o, base_type(cats.get(names[j], ""))) for o in tset) for j in cand])) if cand else np.nan
            rec["_spot"] = dict(names=names, star=a["star"], star_cat=cats.get(a["star"], ""), instr=names[i], t_star=a["t_star"], d_star=a["d_star"], eef0=e[0].tolist(), eef_tstar=e[a["t_star"]].tolist(),
                                pos0_instr=pos[0, i].tolist(), pos0_star=pos[0, star].tolist(), pos_tstar_star=pos[a["t_star"], star].tolist(), d0_instr=d0(i), d0_star=d0(star),
                                star_nearer=rec["g_star_nearer"], star_trained=rec.get("g_star_trained"), trained_set=sorted(tset) if tset else None)
    if cl in ("O", "H") and r is not None:
        fin = pos[-1, i]; res = pos[0, i]
        rec["f_drec"] = float(np.linalg.norm(fin[:2] - pos[-1, r, :2]))
        oth = [j for j, n in enumerate(names) if j not in (i, r) and not any(k in kc(cats.get(n, "")) for k in RKEYS)]
        rec["f_on_other"] = bool(any(np.linalg.norm(fin[:2] - pos[-1, j, :2]) < 0.08 for j in oth))
        rec["f_fell"] = bool(fin[2] < res[2] - 0.10)
        rec["f_barely_moved"] = bool(np.linalg.norm(fin[:2] - res[:2]) < 0.05)
        rec["f_eef_d"] = float(np.linalg.norm(e[-1] - fin[None, :], axis=1).min())
        rec["_spotF"] = dict(names=names, instr=names[i], recep=names[r], recep_cat=cats.get(names[r], ""), pos0_instr=res.tolist(), pos_final_instr=fin.tolist(),
                             pos_final_recep=pos[-1, r].tolist(), eef_final=e[-1].tolist(), d_rec=rec["f_drec"], on_other=rec["f_on_other"], fell=rec["f_fell"],
                             other_final_xy={names[j]: pos[-1, j, :2].tolist() for j in oth})
    return rec


# ---------------------------------------------------------------- main
def main():
    out_json = f"{XB}/deep_mesa.json"; out_md = ROOT + "/docs/notes/xb_deep_mesa.md"
    assert not os.path.exists(out_json) and not os.path.exists(out_md), "never overwrite"
    exc = json.load(open(f"{XB}/excluded_models.json"))
    R = {"_label": "EXPLORATORY, post hoc, NOT registered", "_plan": __doc__}
    md = ["# XB deep dive on MESA / BiMESA (EXPLORATORY, post hoc, NOT registered)", "",
          "Generated by experiments/xb_deep_mesa.py (the docstring holds the analysis plan, written before the first run).  Models pi0, pi05, groot; pi0fast excluded for budget.  "
          "GR00T on MESA has partner success .29, below the .30 testability floor: reported, flagged GR00T(!).  Intervals are cell bootstraps (B=1000); `*` marks an interval excluding zero.", ""]
    spots = {}
    for bench in ("mesa", "bimesa"):
        cj = json.load(open(f"{XB}/cells_{bench}.json")); infos = {**cj["heldout_info"], **cj["partner_info"]}
        obj_eps, rec_eps, trained, incons = audit_tables(bench, cj)
        eps = []
        for m in MODELS:
            assert m not in exc.get(bench, [])
            for jf in sorted(glob.glob(f"{XB}/roll/{bench}/{m}/*/ep*.json")):
                nz = jf[:-5] + ".npz"
                if not os.path.exists(nz):
                    continue
                ep = json.load(open(jf)); npz = np.load(nz, allow_pickle=True)
                eps.append(process(bench, m, jf, ep, npz, infos[ep["task"]], trained))
        print(bench, "episodes", len(eps), flush=True)
        tasks = sorted({e["task"] for e in eps}); ctype = {t: next(e["ct"] for e in eps if e["task"] == t) for t in tasks}
        by = collections.defaultdict(list)
        for e in eps:
            by[(e["model"], e["task"])].append(e)
        Rb = {"n_episodes": len(eps), "n_cells": len(tasks), "audit_inconsistencies": incons}
        mname = lambda m: "GR00T(!)" if (m == "groot" and bench == "mesa") else m
        md += [f"## {bench.upper()}", "", f"{len(eps)} episodes, {len(tasks)} cells ({sum(1 for t in tasks if ctype[t]=='heldout')} held-out, {sum(1 for t in tasks if ctype[t]=='partner')} partner), 3 models.  "
               f"Instructed object not matched: {sum(1 for e in eps if 'recep_found' not in e)} episodes; receptacle not found by name rule: {sum(1 for e in eps if e.get('recep_found') is False)} episodes.", ""]
        Rb["n_unmatched_object"] = sum(1 for e in eps if "recep_found" not in e); Rb["n_recep_not_found"] = sum(1 for e in eps if e.get("recep_found") is False)

        # ---------------- A
        A = {}
        cc = {m: collections.Counter(e["cls"] for e in eps if e["model"] == m) for m in MODELS}
        A["class_counts"] = {m: dict(cc[m]) for m in MODELS}
        A["class_shares"] = {m: {c: cc[m][c] / sum(cc[m].values()) for c in CLASSES} for m in MODELS}
        md += ["### A. Failure-mode atlas (all cells)", "", md_table(["model", "n"] + CLASSES, [[mname(m), sum(cc[m].values())] + [f"{A['class_shares'][m][c]:.3f}" for c in CLASSES] for m in MODELS]), ""]

        def summ(L):
            n = len(L); s = sum(e["succ"] for e in L); fc = collections.Counter(e["cls"] for e in L if not e["succ"])
            dom = fc.most_common(1)[0] if fc else (None, 0)
            return dict(n=n, success=s / n if n else None, dominant_fail=dom[0], dominant_share_of_failures=dom[1] / max(1, sum(fc.values())), fail_counts=dict(fc),
                        per_model={m: (sum(e["succ"] for e in L if e["model"] == m) / max(1, sum(1 for e in L if e["model"] == m))) for m in MODELS})
        groups = {"task": lambda e: e["task"], "object_category": lambda e: infos[e["task"]]["objects"][0], "receptacle_category": lambda e: infos[e["task"]]["receptacle"],
                  "variant": lambda e: infos[e["task"]]["variant"], "cell_type": lambda e: e["ct"],
                  "task_family": lambda e: ("handoff" if e["task"].startswith("handoff_") else "sided(__left_left/__right_right)" if "__" in e["task"] else "unsided"),
                  "n_instructed_objects": lambda e: "multi (success needs all; class labels use the first)" if len(infos[e["task"]]["objects"]) > 1 else "single"}
        for gname, kf in groups.items():
            g = collections.defaultdict(list)
            for e in eps:
                g[kf(e)].append(e)
            A[gname] = {k: summ(v) for k, v in g.items()}
        worst = sorted(A["task"].items(), key=lambda kv: kv[1]["success"])[:10]
        A["worst10"] = []
        for t, s in worst:
            ex = {}
            for c in FAILC:
                pl = sorted(e["path"] for e in eps if e["task"] == t and e["cls"] == c)
                if pl:
                    ex[c] = [pl[0], pl[len(pl) // 2]] if len(pl) > 1 else pl
            A["worst10"].append(dict(task=t, cell_type=ctype[t], **s, examples=ex))
        Rb["A"] = A
        rowf = lambda k, v: [k, v["n"], f"{v['success']:.3f}", f"{v['dominant_fail']} ({v['dominant_share_of_failures']:.2f})"] + [f"{v['per_model'][m]:.3f}" for m in MODELS]
        hdr = ["group", "n", "success", "dom. fail (share of fails)"] + [mname(m) for m in MODELS]
        oc = sorted(A["object_category"].items(), key=lambda kv: kv[1]["success"])
        md += [f"Full per-task / per-object / per-receptacle / per-variant tables (n, per-model success, dominant failure class) are in deep_mesa.json under {bench}.A.", "",
               "Success by cell type:", "", md_table(hdr, [rowf(k, v) for k, v in sorted(A["cell_type"].items())]), "",
               "Success by variant (pooled over models and cell types):", "", md_table(hdr, [rowf(k, v) for k, v in sorted(A["variant"].items())]), "",
               "Success by task family and by number of instructed objects:", "", md_table(hdr, [rowf(k, v) for k, v in sorted(A["task_family"].items())] + [rowf(k, v) for k, v in sorted(A["n_instructed_objects"].items())]), "",
               "Success by receptacle category:", "", md_table(hdr, [rowf(k, v) for k, v in sorted(A["receptacle_category"].items(), key=lambda kv: kv[1]["success"])]), "",
               "Object categories, 8 worst and 5 best (pooled):", "", md_table(hdr, [rowf(k, v) for k, v in oc[:8] + oc[-5:]]), "",
               "10 worst tasks (pooled over the three models, n=150 each; example paths are relative to results/bench/xb/roll):", "",
               md_table(["task", "cell"] + hdr[2:], [[w["task"], w["cell_type"], f"{w['success']:.3f}", f"{w['dominant_fail']} ({w['dominant_share_of_failures']:.2f})"] + [f"{w['per_model'][m]:.2f}" for m in MODELS] for w in A["worst10"]]), "",
               "Example episodes (2 per class):", "", "```"]
        for w in A["worst10"]:
            md.append(w["task"] + ": " + "; ".join(f"{c}: {', '.join(p)}" for c, p in w["examples"].items()))
        md += ["```", ""]

        # ---------------- B
        tc = [t for t in tasks if all(by.get((m, t)) for m in MODELS)]
        S = np.array([[np.mean([e["succ"] for e in by[(m, t)]]) for m in MODELS] for t in tc]); N = np.array([[len(by[(m, t)]) for m in MODELS] for t in tc])
        Bd = {"n_cells": len(tc), "n_per_cell_model": [int(N.min()), int(N.max())]}
        pairs = [(0, 1), (0, 2), (1, 2)]
        Bd["spearman_pairs"] = {f"{MODELS[a]}~{MODELS[b]}": boot_stat(len(tc), lambda ix, a=a, b=b: spearman(S[ix, a], S[ix, b])) for a, b in pairs}
        Bd["spearman_mean_pair"] = boot_stat(len(tc), lambda ix: np.nanmean([spearman(S[ix, a], S[ix, b]) for a, b in pairs]))
        Gm = np.array([[np.mean([e["cls"] == "G" for e in by[(m, t)]]) for m in MODELS] for t in tc])
        Bd["spearman_G_rate_pairs"] = {f"{MODELS[a]}~{MODELS[b]}": boot_stat(len(tc), lambda ix, a=a, b=b: spearman(Gm[ix, a], Gm[ix, b])) for a, b in pairs}
        sh = {}
        for mi, m in enumerate(MODELS):
            ev = np.array([np.mean([e["succ"] for e in by[(m, t)] if e["init"] % 2 == 0]) for t in tc]); od = np.array([np.mean([e["succ"] for e in by[(m, t)] if e["init"] % 2 == 1]) for t in tc])
            sh[m] = boot_stat(len(tc), lambda ix: (lambda r: 2 * r / (1 + r))(spearman(ev[ix], od[ix])))
        Bd["split_half_spearman_brown"] = sh

        def decomp(ix):
            X = S[ix]; g = X.mean(); cm = X.mean(1); mm = X.mean(0); C, M = X.shape
            tot = ((X - g) ** 2).sum(); sc = M * ((cm - g) ** 2).sum(); sm = C * ((mm - g) ** 2).sum()
            return np.array([sc / tot, sm / tot, (tot - sc - sm) / tot])
        pt = decomp(np.arange(len(tc))); bs = np.array([decomp(rng.integers(0, len(tc), len(tc))) for _ in range(B)])
        Bd["variance_shares"] = {k: [float(pt[j]), float(np.percentile(bs[:, j], 2.5)), float(np.percentile(bs[:, j], 97.5))] for j, k in enumerate(["cell", "model", "residual(interaction+noise)"])}
        tot_var = ((S - S.mean()) ** 2).mean(); noise = float(np.mean(S * (1 - S) / (N - 1)))
        Bd["binomial_noise_var_per_element"] = noise; Bd["total_var_per_element"] = float(tot_var); Bd["noise_over_total"] = float(noise / tot_var)
        fail = {(m, t): {e["init"]: 0 if e["succ"] else 1 for e in by[(m, t)]} for m in MODELS for t in tc}

        def cofail(ix, a, b):
            obs, exp, cnt = 0.0, 0.0, 0
            for t in [tc[k] for k in ix]:
                fa, fb = fail[(MODELS[a], t)], fail[(MODELS[b], t)]; k = sorted(set(fa) & set(fb))
                if not k:
                    continue
                va = np.array([fa[q] for q in k]); vb = np.array([fb[q] for q in k])
                obs += (va * vb).sum(); exp += len(k) * va.mean() * vb.mean(); cnt += len(k)
            return (obs - exp) / cnt
        Bd["excess_cofailure"] = {f"{MODELS[a]}~{MODELS[b]}": boot_stat(len(tc), lambda ix, a=a, b=b: cofail(ix, a, b)) for a, b in pairs}
        Bd["cofail_observed_pooled"] = {}
        for a, b in pairs:
            Bd["cofail_observed_pooled"][f"{MODELS[a]}~{MODELS[b]}"] = float(np.mean([fail[(MODELS[a], t)][q] * fail[(MODELS[b], t)][q] for t in tc for q in set(fail[(MODELS[a], t)]) & set(fail[(MODELS[b], t)])]))
        Rb["B"] = Bd
        md += ["### B. Shared cell difficulty", "", f"{len(tc)} cells with all three models, {N.min()}-{N.max()} episodes per cell and model.", "",
               md_table(["quantity", "estimate [95% CI]"],
                        [[f"Spearman per-cell success {k}", fmt(v)] for k, v in Bd["spearman_pairs"].items()] + [["mean of the three pairs", fmt(Bd["spearman_mean_pair"])]] +
                        [[f"Spearman per-cell G rate {k}", fmt(v)] for k, v in Bd["spearman_G_rate_pairs"].items()] +
                        [[f"split-half reliability (Spearman-Brown) {mname(m)}", fmt(v)] for m, v in sh.items()] +
                        [[f"variance share: {k}", f"{v[0]:.3f} [{v[1]:.3f},{v[2]:.3f}]"] for k, v in Bd["variance_shares"].items()] +
                        [["binomial-noise variance / total variance (approx.)", f"{Bd['noise_over_total']:.3f}"]] +
                        [[f"excess co-failure within cell {k} (observed P(both fail)={Bd['cofail_observed_pooled'][k]:.3f})", fmt(v)] for k, v in Bd["excess_cofailure"].items()]), ""]

        # ---------------- C
        cell = []
        for t in tc:
            L = [e for e in eps if e["task"] == t]; info = infos[t]
            o = info["objects"][0]; rk = info["receptacle"]
            dr = [e["d_reset"] for e in L if np.isfinite(e.get("d_reset", np.nan))]; no = [e["n_other"] for e in L if "n_other" in e]
            cell.append(dict(task=t, ct=ctype[t], obj_eps=obj_eps.get(o, np.nan), rec_eps=rec_eps.get(rk, np.nan), obj_pc=info["object_partner_count"], rec_pc=info["receptacle_partner_count"],
                             d_reset=np.mean(dr) if dr else np.nan, n_other=np.mean(no) if no else np.nan, heldout=1.0 if ctype[t] == "heldout" else 0.0))
        P = {k: np.array([c[k] for c in cell], float) for k in ["obj_eps", "rec_eps", "obj_pc", "rec_pc", "d_reset", "n_other", "heldout"]}
        P["min_pc"] = np.minimum(P["obj_pc"], P["rec_pc"])
        Fm = {m: 1 - S[:, k] for k, m in enumerate(MODELS)}
        Fm["pooled3"] = 1 - S.mean(1)
        if bench == "mesa":
            Fm["pooled_pi0_pi05"] = 1 - S[:, :2].mean(1)
        Cd = {"coverage": {k: int(np.isfinite(v).sum()) for k, v in P.items()}, "n_cells": len(tc), "all_cells": {}, "heldout_only": {}, "heldout_partner_count_contrast": {}}
        nn = lambda x, y: int(np.sum(np.isfinite(x) & np.isfinite(y)))
        for pname in ["obj_eps", "rec_eps", "obj_pc", "rec_pc", "d_reset", "n_other", "heldout"]:
            Cd["all_cells"][pname] = {fk: boot_stat(len(tc), lambda ix, fk=fk, pname=pname: spearman(P[pname][ix], Fm[fk][ix])) + (nn(P[pname], Fm[fk]),) for fk in Fm}
        hidx = np.array([k for k, c in enumerate(cell) if c["ct"] == "heldout"])
        Cd["n_heldout_cells"] = int(len(hidx))
        pidx = np.array([k for k, t in enumerate(tc) if infos[t]["variant"] == "plain"])
        Cd["n_plain_cells"] = int(len(pidx)); Cd["plain_only"] = {}
        for pname in ["obj_eps", "rec_eps", "obj_pc", "rec_pc", "d_reset", "n_other"]:
            Cd["plain_only"][pname] = {fk: boot_stat(len(pidx), lambda ix, fk=fk, pname=pname: spearman(P[pname][pidx][ix], Fm[fk][pidx][ix])) + (nn(P[pname][pidx], Fm[fk][pidx]),) for fk in Fm}
        famf = lambda t: "handoff" if t.startswith("handoff_") else ("sided" if "__" in t else "unsided")
        Cd["within_family"] = {}
        for fam in sorted({famf(t) for t in tc}):
            fidx = np.array([k for k, t in enumerate(tc) if famf(t) == fam])
            if len(fidx) < 10 or len(fidx) == len(tc):
                continue
            Cd["within_family"][fam] = {"n_cells": int(len(fidx)), **{pname: boot_stat(len(fidx), lambda ix, pname=pname: spearman(P[pname][fidx][ix], Fm["pooled3"][fidx][ix])) + (nn(P[pname][fidx], Fm["pooled3"][fidx]),)
                                                                      for pname in ["obj_eps", "rec_eps", "obj_pc", "rec_pc", "d_reset", "n_other", "heldout"]}}
        for pname in ["obj_eps", "rec_eps", "obj_pc", "rec_pc", "d_reset", "n_other"]:
            Cd["heldout_only"][pname] = {fk: boot_stat(len(hidx), lambda ix, fk=fk, pname=pname: spearman(P[pname][hidx][ix], Fm[fk][hidx][ix])) + (nn(P[pname][hidx], Fm[fk][hidx]),) for fk in Fm}
        for pname in ["min_pc", "obj_pc", "rec_pc"]:
            d = {}
            for fk in Fm:
                d[fk] = dict(plain=boot_stat(len(hidx), lambda ix, fk=fk, pname=pname: spearman(P[pname][hidx][ix], Fm[fk][hidx][ix])),
                             partial_given_obj_eps=boot_stat(len(hidx), lambda ix, fk=fk, pname=pname: partial_spearman(P[pname][hidx][ix], Fm[fk][hidx][ix], P["obj_eps"][hidx][ix])), n=int(len(hidx)))
            Cd["heldout_partner_count_contrast"][pname] = d
        Rb["C"] = Cd
        Rb["C_cells"] = [dict(c) for c in cell]
        fks = list(Fm); hd = [mname(f) if f in MODELS else f for f in fks]
        md += ["### C. Correlates of per-cell failure rate (Spearman, all cells; cell-bootstrap CI)", "",
               "Failure rate = 1 - success per cell; `pooled3` = mean over the three models" + ("; GR00T(!) is below the .30 floor on MESA, so `pooled_pi0_pi05` is also given" if bench == "mesa" else "") + ".  "
               f"Cells with a value per predictor: {Cd['coverage']} (of {len(tc)}).", "",
               md_table(["predictor"] + hd + ["n (pooled3)"], [[p] + [fmt(Cd["all_cells"][p][f]) for f in fks] + [Cd["all_cells"][p]["pooled3"][4]] for p in Cd["all_cells"]]), "",
               f"Plain-variant cells only ({len(pidx)} cells; removes the open/close variant mix, which changes both difficulty and the predictors):", "",
               md_table(["predictor"] + hd + ["n (pooled3)"], [[p] + [fmt(Cd["plain_only"][p][f]) for f in fks] + [Cd["plain_only"][p]["pooled3"][4]] for p in Cd["plain_only"]]), "",
               "Within task family (handoff / sided / unsided; only where the family is a proper subset), Spearman with pooled3 failure; entry = rho [CI] (n):", "",
               md_table(["family (cells)"] + ["obj_eps", "rec_eps", "obj_pc", "rec_pc", "d_reset", "n_other", "heldout"],
                        [[f"{fam} ({v['n_cells']})"] + [fmt(v[p]) + f" (n={v[p][4]})" for p in ["obj_eps", "rec_eps", "obj_pc", "rec_pc", "d_reset", "n_other", "heldout"]] for fam, v in Cd["within_family"].items()] or [["(single family)"] + [""] * 7]), "",
               f"Held-out cells only ({len(hidx)} cells; small n, wide intervals):", "",
               md_table(["predictor"] + hd + ["n (pooled3)"], [[p] + [fmt(Cd["heldout_only"][p][f]) for f in fks] + [Cd["heldout_only"][p]["pooled3"][4]] for p in Cd["heldout_only"]]), "",
               "Partner-count contrast, held-out cells only: Spearman(failure, count) without and with object training-episode count partialled out (my operationalisation of the registered contrast):", "",
               md_table(["count", "adjust"] + hd, [[p, a] + [fmt(Cd["heldout_partner_count_contrast"][p][f][k]) for f in fks] for p in Cd["heldout_partner_count_contrast"] for a, k in (("none", "plain"), ("obj episodes", "partial_given_obj_eps"))]), ""]

        # ---------------- D
        Dd = {}
        ladder = lambda s: s >= 500 and (s - 500) % 300 == 0
        Dd["fail_timing"] = {}
        for m in MODELS:
            fl = [e for e in eps if e["model"] == m and not e["succ"]]
            d = dict(n_fail=len(fl), share_steps_on_ladder_500_plus_300k=float(np.mean([ladder(e["steps"]) for e in fl])),
                     share_steps_eq_500_plus_300_x_completed=float(np.mean([e["steps"] == 500 + 300 * e["ncomp"] for e in fl])),
                     share_steps_lt_that_budget=float(np.mean([e["steps"] < 500 + 300 * e["ncomp"] for e in fl])), share_dist_completed=float(np.mean([e["dist"] for e in fl])),
                     step_counts=dict(collections.Counter(e["steps"] for e in fl).most_common(8)))
            for c in FAILC:
                lc = [e for e in fl if e["cls"] == c]
                d[f"{c}_n"] = len(lc); d[f"{c}_budget_match"] = float(np.mean([e["steps"] == 500 + 300 * e["ncomp"] for e in lc])) if lc else None
                d[f"{c}_dist"] = float(np.mean([e["dist"] for e in lc])) if lc else None
            Dd["fail_timing"][m] = d
        Dd["subtask_vocab"] = dict(collections.Counter(t for e in eps for t in e["toks"]))
        # stage funnel: share of episodes (all outcomes) with each completed-subtask token, per variant and model
        fun = {}
        for v in sorted({infos[t]["variant"] for t in tasks}):
            for m in MODELS:
                L = [e for e in eps if e["model"] == m and infos[e["task"]]["variant"] == v]
                fun[f"{v}/{m}"] = dict(n=len(L), success=float(np.mean([e["succ"] for e in L])), **{f"has_{tk}": float(np.mean([tk in e["toks"] for e in L])) for tk in sorted(Dd["subtask_vocab"])})
        Dd["funnel"] = fun
        # distractor flag, held-out vs partner among failures (cell bootstrap)
        Dd["dist_flag_heldout_minus_partner_among_failures"] = {}
        for m in MODELS:
            cs = {"heldout": [], "partner": []}
            for t in tasks:
                L = [e for e in by.get((m, t), []) if not e["succ"]]
                cs[ctype[t]].append((sum(e["dist"] for e in L), len(L)))
            st = lambda c: sum(a for a, _ in c) / max(1, sum(b for _, b in c))
            Hc, Pc = cs["heldout"], cs["partner"]
            bs = np.array([st([Hc[k] for k in rng.integers(0, len(Hc), len(Hc))]) - st([Pc[k] for k in rng.integers(0, len(Pc), len(Pc))]) for _ in range(B)])
            Dd["dist_flag_heldout_minus_partner_among_failures"][m] = dict(heldout=st(Hc), partner=st(Pc), n_heldout=sum(b for _, b in Hc), n_partner=sum(b for _, b in Pc), diff=[float(st(Hc) - st(Pc)), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))])
        Dd["success_steps"] = {}
        for m in MODELS:
            ent = {}
            for scope in ("all_variants", "plain_only"):
                cs = {"heldout": [], "partner": []}
                for t in tasks:
                    if scope == "plain_only" and infos[t]["variant"] != "plain":
                        continue
                    v = [e["fss"] for e in by.get((m, t), []) if e["succ"] and e["fss"] is not None]
                    cs[ctype[t]].append((sum(v), len(v)))
                st = lambda c: sum(a for a, _ in c) / max(1, sum(b for _, b in c))
                Hc, Pc = cs["heldout"], cs["partner"]
                pt = st(Hc) - st(Pc)
                bs = np.array([st([Hc[k] for k in rng.integers(0, len(Hc), len(Hc))]) - st([Pc[k] for k in rng.integers(0, len(Pc), len(Pc))]) for _ in range(B)])
                ent[scope] = dict(heldout_mean=st(Hc), partner_mean=st(Pc), n_heldout=sum(b for _, b in Hc), n_partner=sum(b for _, b in Pc), n_cells_heldout=len(Hc), n_cells_partner=len(Pc), diff=[float(pt), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))])
            Dd["success_steps"][m] = ent
        Rb["D"] = Dd
        vocab = sorted(Dd["subtask_vocab"])
        md += ["### D. Timing and progress", "",
               "Every episode runs on a progress-extended step budget (failure end steps are 500, 800, 1100, ...: 500 + 300 per completed subtask), so almost all failures are timeouts at their own budget; the table checks that rule per model.  "
               f"Completed-subtask token vocabulary (episodes carrying the token): {Dd['subtask_vocab']}.", "",
               md_table(["model", "n failures", "steps on 500+300k ladder", "steps = 500+300*completed", "steps below that budget", "distractor flag set", "most common end steps"],
                        [[mname(m), d["n_fail"], f"{d['share_steps_on_ladder_500_plus_300k']:.3f}", f"{d['share_steps_eq_500_plus_300_x_completed']:.3f}", f"{d['share_steps_lt_that_budget']:.3f}", f"{d['share_dist_completed']:.3f}", d["step_counts"]] for m, d in Dd["fail_timing"].items()]), "",
               "Failure classes: share of failures with the distractor flag set (benchmark `distractor_completed`; also set in some successes, so it is descriptive only) and with steps = budget rule:", "",
               md_table(["model"] + [f"{c} (n; dist; budget)" for c in FAILC], [[mname(m)] + [f"{d[c+'_n']}; " + (f"{d[c+'_dist']:.2f}; {d[c+'_budget_match']:.2f}" if d[c + "_n"] else "-; -") for c in FAILC] for m, d in Dd["fail_timing"].items()]), "",
               "Distractor flag among failures, held-out vs partner (cell bootstrap):", "",
               md_table(["model", "n fail held-out / partner", "share held-out / partner", "diff [CI]"], [[mname(m), f"{e['n_heldout']} / {e['n_partner']}", f"{e['heldout']:.3f} / {e['partner']:.3f}", fmt(e["diff"])] for m, e in Dd["dist_flag_heldout_minus_partner_among_failures"].items()]), "",
               "Progress funnel: share of all episodes of the variant that completed each subtask (success rate in the second column):", "",
               md_table(["variant/model", "n", "success"] + vocab, [[k.replace("/" + k.split("/")[1], "/" + mname(k.split("/")[1])), v["n"], f"{v['success']:.3f}"] + [f"{v['has_'+tk]:.2f}" for tk in vocab] for k, v in fun.items()]), "",
               "First-success step, successes only, held-out minus partner (cell bootstrap; conditional on success; plain_only removes the variant mix):", "",
               md_table(["model", "scope", "n succ held-out / partner", "mean step held-out / partner", "diff [CI]"],
                        [[mname(m), s, f"{e[s]['n_heldout']} / {e[s]['n_partner']}", f"{e[s]['heldout_mean']:.0f} / {e[s]['partner_mean']:.0f}", fmt(e[s]["diff"], 1)] for m, e in Dd["success_steps"].items() for s in ("all_variants", "plain_only")]), ""]

        # ---------------- E
        Ed = {}
        for scope, mods in [(m, [m]) for m in MODELS] + [("all3", MODELS)]:
            ent = {}
            for ct in ("heldout", "partner"):
                Lg = [e for e in eps if e["model"] in mods and e["ct"] == ct and e["cls"] == "G"]
                lab = collections.Counter(e.get("g", "unmatched") for e in Lg)
                oth = [e for e in Lg if e.get("g") == "other"]
                cellsum = collections.defaultdict(lambda: np.zeros(6))  # n_oth, nearer_obs, nearer_ch, n_known, trained_obs, trained_ch
                for e in oth:
                    v = cellsum[e["task"]]; v[0] += 1; v[1] += e["g_star_nearer"]; v[2] += e["chance_nearer"]
                    if "g_star_trained" in e:
                        v[3] += 1; v[4] += e["g_star_trained"]; v[5] += e["chance_trained"]
                allcells = [t for t in tasks if ctype[t] == ct]
                M_ = np.array([cellsum[t] if t in cellsum else np.zeros(6) for t in allcells])

                def est(ix, kind, M_=M_):
                    s = M_[ix].sum(0)
                    if kind == "nearer":
                        return (s[1] - s[2]) / s[0] if s[0] else np.nan
                    return (s[4] - s[5]) / s[3] if s[3] else np.nan
                s0 = M_.sum(0)
                ent[ct] = dict(n_G=len(Lg), labels=dict(lab), n_other=len(oth), n_other_with_trained_info=int(s0[3]),
                               nearer=dict(observed=float(s0[1] / s0[0]) if s0[0] else None, chance=float(s0[2] / s0[0]) if s0[0] else None, obs_minus_chance=boot_stat(len(allcells), lambda ix: est(ix, "nearer"))),
                               trained_with_recep=dict(observed=float(s0[4] / s0[3]) if s0[3] else None, chance=float(s0[5] / s0[3]) if s0[3] else None, obs_minus_chance=boot_stat(len(allcells), lambda ix: est(ix, "trained"))),
                               star_types=dict(collections.Counter(e["g_star_type"] for e in oth).most_common(8)))
            Ed[scope] = ent
        Rb["E"] = Ed
        rowsE = []
        for sc in MODELS + ["all3"]:
            for ct in ("heldout", "partner"):
                x = Ed[sc][ct]; lb = x["labels"]
                rowsE.append([mname(sc) if sc in MODELS else sc, ct, x["n_G"], f"{lb.get('near',0)}/{lb.get('other',0)}/{lb.get('none',0)}", x["n_other"],
                              (f"{x['nearer']['observed']:.2f} vs {x['nearer']['chance']:.2f}; " + fmt(x["nearer"]["obs_minus_chance"], 2)) if x["n_other"] else "-",
                              x["n_other_with_trained_info"], (f"{x['trained_with_recep']['observed']:.2f} vs {x['trained_with_recep']['chance']:.2f}; " + fmt(x["trained_with_recep"]["obs_minus_chance"], 2)) if x["n_other_with_trained_info"] else "-"])
        md += ["### E. G failures (instructed object never lifted)", "",
               "G-near / G-other / G-none counts (5 cm rule of xb_gsplit).  For G-other: share of episodes where the object reached is nearer to the end effector at t=0 than the instructed object (observed vs chance = same share among the scene's other non-receptacle objects), "
               "and the share trained with the instructed receptacle (observed vs chance).  Difference intervals are cell bootstraps over all cells of that cell type.", "",
               md_table(["model", "cell", "n G", "near/other/none", "n other", "nearer: obs vs chance; diff [CI]", "n with trained info", "trained-with-recep: obs vs chance; diff [CI]"], rowsE), ""]

        # ---------------- F
        Fd = {}
        for sc, mods in [(m, [m]) for m in MODELS] + [("all3", MODELS)]:
            for c in ("O", "H"):
                L = [e for e in eps if e["model"] in mods and e["cls"] == c]
                Lf = [e for e in L if "f_drec" in e]
                dr = np.array([e["f_drec"] for e in Lf])
                mean_ = lambda k: float(np.mean([e[k] for e in Lf])) if Lf else None
                Fd[f"{sc}/{c}"] = dict(n=len(L), n_with_recep=len(Lf), median_d_rec=float(np.median(dr)) if len(dr) else None,
                                       share_lt10=float(np.mean(dr < 0.10)) if len(dr) else None, share_10_30=float(np.mean((dr >= 0.10) & (dr < 0.30))) if len(dr) else None, share_ge30=float(np.mean(dr >= 0.30)) if len(dr) else None,
                                       share_on_other_object=mean_("f_on_other"), share_fell=mean_("f_fell"), share_barely_moved=mean_("f_barely_moved"),
                                       median_eef_dist_final=float(np.median([e["f_eef_d"] for e in Lf])) if Lf else None)
        Rb["F"] = Fd
        f_ = lambda v, d=2: "-" if v is None else f"{v:.{d}f}"
        md += ["### F. Where the object ended (classes O and H; xy distance to the instructed receptacle centre)", "",
               md_table(["model/class", "n", "n with receptacle", "median d_rec (m)", "<10 cm", "10-30 cm", ">=30 cm", "on other object (<8 cm)", "fell (z<reset-10 cm)", "barely moved (<5 cm)", "median eef dist at end (m)"],
                        [[mname(k.split('/')[0]) + '/' + k.split('/')[1], v["n"], v["n_with_recep"], f_(v["median_d_rec"]), f_(v["share_lt10"]), f_(v["share_10_30"]), f_(v["share_ge30"]), f_(v["share_on_other_object"]), f_(v["share_fell"]), f_(v["share_barely_moved"]), f_(v["median_eef_dist_final"])] for k, v in Fd.items()]), "",
               "Table-edge placements cannot be separated: the logs contain no table extent.", ""]

        # spots
        sp = {"mesa": [("G-other heldout mesa/pi0", lambda e: e["model"] == "pi0" and e["ct"] == "heldout" and e.get("g") == "other", "_spot"),
                       ("H mesa/groot", lambda e: e["model"] == "groot" and e["cls"] == "H" and "_spotF" in e, "_spotF")],
              "bimesa": [("O bimesa/groot", lambda e: e["model"] == "groot" and e["cls"] == "O" and "_spotF" in e, "_spotF")]}[bench]
        for label, pr, key in sp:
            e = next((x for x in eps if pr(x)), None)
            if e:
                spots[f"{bench} {label}"] = dict(path=e["path"], cls=e["cls"], data=e[key])
        R[bench] = Rb
    R["spot_checks"] = spots
    for k, v in spots.items():
        print("SPOT", k, v["path"], v["cls"], json.dumps(jsonable(v["data"])), flush=True)
    md += ["## Spot checks of the rules introduced here (raw positions in deep_mesa.json under spot_checks)", "", "SPOTCHECK_PLACEHOLDER", "", "## Reading", "", "READING_PLACEHOLDER", ""]
    with open(out_json, "x") as fh:
        json.dump(jsonable(R), fh, indent=1)
    with open(out_md, "x", encoding="utf-8") as fh:
        fh.write("\n".join(md))
    print("done", flush=True)


if __name__ == "__main__":
    main()
