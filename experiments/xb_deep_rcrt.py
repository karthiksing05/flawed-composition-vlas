"""EXPLORATORY (post hoc, not registered): what goes wrong on RoboCasa365 and RoboTwin 2.0, and why.  CPU, numpy only.
Writes results/bench/xb/deep_rcrt.json (mode "x": refuses to overwrite) and prints tables.  Every output is labelled EXPLORATORY.

ANALYSIS PLAN (written before the first run of this script; the registered audit found the LIBERO atlas does not transfer:
RoboCasa held-out cells are EASIER than partner cells (E -.03 to -.09), RoboTwin held-out cost ~0).  Unit of analysis = cell
(RoboCasa: family x object, 46 cells x 20 eps x 3 models pi0/pi05/groot15; RoboTwin: task x A-instance x B-instance, 80 cells x 10 eps x
3 models xvla/pi05/smolvla).  Failure classes come from experiments/xb_classes.py (cls_rc, cls_rt), unchanged.
 A. Failure-mode atlas: class shares per model over all cells; per family/task, per object category (RoboCasa object; RoboTwin A category),
    per receptacle (RoboCasa destination) / B category (RoboTwin): n, success, dominant failure class (among non-S).  10 worst cells (mean
    success over models) with per-model success, dominant class, 2 example episode paths per class.
 B. Shared cell difficulty: Spearman of per-cell success between model pairs (cell bootstrap B=1000, default_rng(0)); additive two-way
    variance split (cell / model / residual) of the model x cell success matrix; binomial-noise ceiling; within-model odd/even-episode
    split-half Spearman as the reliability reference.
 C. Correlates of per-cell success: Spearman per model and pooled (mean over models), raw and within-group (family / task) with cell-bootstrap
    CIs.  Covariates: object training-episode count and receptacle training count from the audits (see COV notes below), object/receptacle
    partner counts (pred files), reset geometry (object->target xy distance; RoboCasa object->robot proxy = object->initial eef xy distance,
    nearest distractor distance; RoboTwin A-B reset xy distance), instruction word count (RoboTwin; descriptor count is not separable from the
    template, so words are the proxy).  Object size: no size field in object_registry (RoboCasa) and none in RoboTwin ids -> SKIPPED.
    Held-out vs partner cells compared on every covariate (mean diff, cell-bootstrap CI), plus OLS of model-mean cell success on
    [held-out, standardised covariates, group dummies] with and without covariates (does the held-out advantage survive adjustment?).
 D. Timing: failures at horizon vs early end, RoboTwin error episodes, steps-to-success (and /horizon) held-out vs partner (cell bootstrap).
 E. G failures.  RoboCasa: eef track vs instructed object / distractors (reset_pos distr_* tracked in npz): min eef distance < 5 cm to object =
    fumbled; else < 5 cm to a distractor = reached_distractor; else none (10 cm sensitivity also reported).  RoboTwin (no eef): A xy displacement
    > 2 cm = pushed/knocked vs untouched.  RoboTwin O/H: final A relative to B: side correct (sign of A.x-B.x; the correct sign per task is
    taken from the successful episodes, printed) and final A-B xy distance.
 F. RoboCasa W: the wrong fixture (as found by the cls_rc rule, nearest), its class, distance to the instructed destination fixture
    (nearest fixture of the destination class to the destination distractor position), adjacent = < 1.0 m, same class.
 Spot check: three episodes printed with raw positions to confirm the rules in E.
COV notes: RoboCasa object_train = audit pepijn223__robocasa_pretrain_human300_v4.json object_episodes[object] (largest pick-place audit);
 receptacle_train = same file families[family] (pick-place episodes of the family) and dst_episodes[dst].  RoboTwin: results/bench/robotwin/audit/
 <task>.json: instance.A_episodes[A], instance.B_episodes[B], category.A_episodes / B_episodes.
"""
import glob, json, os, sys
import numpy as np
from xb_classes import cls_rc, cls_rt

ROOT = "/coc/flash10/ksingara3/flawed-composition-vlas"
XB = ROOT + "/results/bench/xb"
AUD = ROOT + "/results/bench"
RNG = np.random.default_rng(0)
B_BOOT = 1000
CLASSES = ["S", "G", "H", "W", "O", "X"]
out = {"EXPLORATORY": "post hoc analysis, not registered; written by experiments/xb_deep_rcrt.py"}


# ---------------------------------------------------------------- helpers
def rank(x):
    x = np.asarray(x, float)
    u, inv, cnt = np.unique(x, return_inverse=True, return_counts=True)
    return (np.cumsum(cnt) - (cnt - 1) / 2.0)[inv]


def spear(x, y, g=None):
    x = np.asarray(x, float); y = np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    if g is not None:
        g = np.asarray(g)[ok]
    x, y = x[ok], y[ok]
    if len(x) < 4:
        return np.nan
    rx, ry = rank(x), rank(y)
    if g is not None:
        for v in np.unique(g):
            m = g == v
            rx[m] -= rx[m].mean(); ry[m] -= ry[m].mean()
    else:
        rx -= rx.mean(); ry -= ry.mean()
    d = np.sqrt((rx ** 2).sum() * (ry ** 2).sum())
    return float((rx * ry).sum() / d) if d > 0 else np.nan


def boot_stat(fn, n):
    """cell bootstrap: fn(idx) over resampled indices -> (point, lo, hi, nvalid)."""
    pt = fn(np.arange(n))
    bs = []
    for _ in range(B_BOOT):
        v = fn(RNG.integers(0, n, n))
        if np.isfinite(v):
            bs.append(v)
    if len(bs) < 50:
        return dict(est=pt, lo=None, hi=None, n=int(n))
    return dict(est=None if not np.isfinite(pt) else float(pt), lo=float(np.percentile(bs, 2.5)), hi=float(np.percentile(bs, 97.5)), n=int(n))


def fmt(d):
    if d is None or d.get("est") is None:
        return "  nan"
    s = f"{d['est']:+.2f}"
    if d.get("lo") is not None:
        s += f" [{d['lo']:+.2f},{d['hi']:+.2f}]"
        if d["lo"] > 0 or d["hi"] < 0:
            s += "*"
    return s


def dom(counter):
    f = {c: v for c, v in counter.items() if c != "S"}
    if not f:
        return None, 0
    c = max(f, key=f.get)
    return c, f[c]


def summarize(eps):
    cnt = {c: 0 for c in CLASSES}
    for e in eps:
        cnt[e["cls"]] += 1
    n = len(eps)
    dc, dn = dom(cnt)
    nf = n - cnt["S"]
    return dict(n=n, success=cnt["S"] / n if n else None, counts=cnt, dominant_fail=dc, dominant_fail_share_of_fails=dn / nf if nf else None)


# ---------------------------------------------------------------- load
EXC = json.load(open(f"{XB}/excluded_models.json")) if os.path.exists(f"{XB}/excluded_models.json") else {}
DST_KEY = {"microwave": "micro", "sink": "sink", "cabinet": "cab"}


def rc_feats(ep, npz, c):
    f = {}
    names = list(npz["names"]); pos = np.asarray(npz["pos"]); eef = np.asarray(npz["eef"])
    if "obj" not in names or len(pos) == 0:
        return f
    i = names.index("obj"); op = pos[:, i, :]
    rp = ep["reset_pos"]; o0 = np.asarray(rp["obj"])
    dst = ep["family"].split("->")[1]; dk = DST_KEY[dst]
    tk = ["container"] if "container" in rp else [k for k in rp if k.startswith("distr_") and dk in k]   # microwave: reset_pos has "container"; sink/cabinet: distractor placed in the receptacle
    if tk:
        f["d_target_xy"] = float(np.linalg.norm(o0[:2] - np.asarray(rp[tk[0]])[:2]))
    f["d_robot_xy"] = float(np.linalg.norm(o0[:2] - eef[0][:2]))
    ds = [np.linalg.norm(o0[:2] - np.asarray(v)[:2]) for k, v in rp.items() if k.startswith("distr_")]
    if ds:
        f["d_nearest_distr_xy"] = float(min(ds))
    f["obj_moved_xy"] = float(np.linalg.norm(op[-1, :2] - op[0, :2]))
    f["obj_lift_max"] = float(op[:, 2].max() - op[0, 2])
    # DATA PROBLEM found in the first run: the logged eef is (near) constant over the episode (frozen at its reset value) even in successes, so
    # eef-based rules (cls_rc H, and the eef<5cm fumble rule of the plan) test distance to the INITIAL gripper pose.  Diagnostics + gripper-width substitute:
    f["eef_range"] = float(np.linalg.norm(eef - eef[0], axis=1).max())
    gr = np.asarray(npz["grip"]); gw = gr[:, 0] - gr[:, 1]
    f["gw_min"] = float(gw.min()); f["gw_final"] = float(gw[-1]); f["gw_max"] = float(gw.max())
    f["grip_cat"] = "never_closed" if gw.min() >= 0.040 else ("closed_empty" if gw.min() < 0.010 else "closed_partial")
    f["obj_final_lift"] = float(op[-1, 2] - op[0, 2]); f["obj_final_to_eef0"] = float(np.linalg.norm(op[-1] - eef[0]))
    d_obj = np.linalg.norm(eef - op, axis=1); f["min_eef_obj"] = float(d_obj.min())
    dj = [j for j, n in enumerate(names) if n.startswith("distr")]
    f["min_eef_distr"] = float(min(np.linalg.norm(eef - pos[:, j, :], axis=1).min() for j in dj)) if dj else 9.0
    if c == "G":
        for th, lab in ((0.05, "g5"), (0.10, "g10")):
            f[lab] = "fumbled" if f["min_eef_obj"] < th else ("reached_distractor" if f["min_eef_distr"] < th else "none")
    if c == "W":
        fx = ep.get("fixtures", {}); fin = op[-1]
        dfx = [(n, v) for n, v in fx.items() if dk in n.lower() or dk in v.get("cls", "").lower()]
        ref = np.asarray(rp[tk[0]])[:2] if tk else o0[:2]
        inst = min(dfx, key=lambda nv: np.linalg.norm(np.asarray(nv[1]["pos"][:2]) - ref)) if dfx else None
        from xb_classes import RKEYS
        cand = []
        for n, v in fx.items():
            if dk in n.lower() or dk in v.get("cls", "").lower():
                continue
            if not any(k in (n + v.get("cls", "")).lower() for k in RKEYS):
                continue
            half = np.maximum(np.asarray(v["size"][:2]) / 2, 0.0) + 0.05
            if np.all(np.abs(fin[:2] - np.asarray(v["pos"][:2])) < half):
                cand.append((np.linalg.norm(fin[:2] - np.asarray(v["pos"][:2])), n, v))
        if cand and inst:
            _, n, v = min(cand, key=lambda t: t[0])
            dd = float(np.linalg.norm(np.asarray(v["pos"][:2]) - np.asarray(inst[1]["pos"][:2])))
            f["w"] = dict(wrong=n, wrong_cls=v.get("cls"), instructed=inst[0], instructed_cls=inst[1].get("cls"), dist_to_instructed=dd,
                          same_cls=v.get("cls") == inst[1].get("cls"), adjacent=dd < 1.0)
    return f


def rt_feats(ep, npz, c):
    t = np.asarray(npz["track"]); f = {}
    if t.size == 0:
        return f
    A = t[:, 1:4]; B = t[:, 4:7]; rp = ep["reset_pos"]; A0 = np.asarray(rp["A"]); B0 = np.asarray(rp["B"])
    f["d_AB_xy"] = float(np.linalg.norm(A0[:2] - B0[:2]))
    f["A_move_xy"] = float(np.linalg.norm(A[:, :2] - A0[:2], axis=1).max())
    f["A_final_move_xy"] = float(np.linalg.norm(A[-1, :2] - A0[:2]))
    f["B_move_xy"] = float(np.linalg.norm(B[:, :2] - B0[:2], axis=1).max())
    f["A_lift_max"] = float(A[:, 2].max() - A0[2])
    # track cols 7,8 = left/right gripper opening (1 open, 0 closed); inferred from spot checks (first-run output)
    f["closed_L"] = bool(t[:, 7].min() < 0.5); f["closed_R"] = bool(t[:, 8].min() < 0.5); f["A0_x"] = float(A0[0])   # the arm used is NOT set by the instruction (first run: 226/584 successes used the other arm); it follows A's side
    f["final_dx"] = float(A[-1, 0] - B[-1, 0]); f["final_dy"] = float(A[-1, 1] - B[-1, 1])
    f["final_dAB_xy"] = float(np.linalg.norm(A[-1, :2] - B[-1, :2]))
    return f


def load(bench):
    cl = json.load(open(f"{XB}/classes.json"))
    models = [k.split("/")[1] for k in cl if k.startswith(bench + "/")]
    eps = []
    for m in models:
        if m in EXC.get(bench, []):
            continue
        for jf in sorted(glob.glob(f"{XB}/roll/{bench}/{m}/*/ep*.json")) + sorted(glob.glob(f"{XB}/roll/{bench}/{m}/*/*/ep*.json")):
            ep = json.load(open(jf)); nz = jf[:-5] + ".npz"
            if not os.path.exists(nz):
                continue
            npz = np.load(nz, allow_pickle=True)
            try:
                c = cls_rc(ep, npz) if bench == "robocasa" else cls_rt(ep, npz)
            except Exception:
                c = "X"
            try:
                feats = rc_feats(ep, npz, c) if bench == "robocasa" else rt_feats(ep, npz, c)
            except Exception as ex:
                feats = {"feat_error": repr(ex)}
            r = dict(model=m, ctype=ep["cell_type"], success=bool(ep["success"]), cls=c, steps=ep["steps"], path=os.path.relpath(jf, XB), episode=ep["episode"], f=feats)
            if bench == "robocasa":
                r.update(group=ep["family"], obj=ep["object"], dst=ep["family"].split("->")[1], cell=f"{ep['family']}|{ep['object']}", horizon=ep["horizon"], instr_words=len(ep["instruction"].split()))
            else:
                a, b = ep["A"], ep["B"]
                r.update(group=ep["task"], A=a, B=b, Acat=a.split("/")[0], Bcat=b.split("/")[0], cell=f"{ep['task']}|{a}|{b}", horizon=ep["step_lim"],
                         error=ep.get("error"), instr_words=len(ep["instruction"].split()), instruction=ep["instruction"])
            eps.append(r)
    return models, eps


# ---------------------------------------------------------------- analysis
def analyse(bench):
    print(f"\n######## {bench}  (EXPLORATORY, post hoc) ########")
    models, eps = load(bench)
    R = {"EXPLORATORY": True, "models": models, "n_episodes": len(eps)}
    cells = sorted({e["cell"] for e in eps})
    cidx = {c: i for i, c in enumerate(cells)}
    by = {}
    for e in eps:
        by.setdefault((e["model"], e["cell"]), []).append(e)
    # cells present for all models
    full = [c for c in cells if all((m, c) in by for m in models)]
    R["n_cells"] = len(cells); R["n_cells_all_models"] = len(full); R["eps_per_cell_model"] = sorted({len(v) for v in by.values()})
    ctype = {c: by[(models[0], c)][0]["ctype"] for c in full}
    group = {c: by[(models[0], c)][0]["group"] for c in full}
    print("models", models, "episodes", len(eps), "cells", len(cells), "full", len(full), "eps/cell sizes", R["eps_per_cell_model"])

    # ---- A
    A = {}
    A["class_shares_per_model_all_cells"] = {m: summarize([e for e in eps if e["model"] == m]) for m in models}
    A["class_shares_per_model_by_ctype"] = {m: {ct: summarize([e for e in eps if e["model"] == m and e["ctype"] == ct]) for ct in ("heldout", "partner")} for m in models}
    A["per_group"] = {g: {m: summarize([e for e in eps if e["model"] == m and e["group"] == g]) for m in models} for g in sorted({e["group"] for e in eps})}
    if bench == "robocasa":
        keys = {"per_object": "obj", "per_receptacle": "dst"}
    else:
        keys = {"per_A_category": "Acat", "per_B_category": "Bcat"}
    for nm, k in keys.items():
        A[nm] = {v: {m: summarize([e for e in eps if e["model"] == m and e[k] == v]) for m in models} for v in sorted({e[k] for e in eps})}
    print("-- A class shares (n, succ, G/H/W/O/X shares)")
    for m, s in A["class_shares_per_model_all_cells"].items():
        print(f"  {m:8s} n={s['n']} S={s['success']:.3f} " + " ".join(f"{c}={s['counts'][c] / s['n']:.3f}" for c in CLASSES[1:]))
    for g, d in A["per_group"].items():
        print(f"  group {g}: " + "; ".join(f"{m} n={s['n']} S={s['success']:.2f} dom={s['dominant_fail']}" for m, s in d.items()))
    for nm in keys:
        print(f"  {nm}: (mean-over-models success; dominant fail class per model)")
        for v, d in A[nm].items():
            print(f"    {v:20s} " + " | ".join(f"{m}:n{s['n']} S{s['success']:.2f} {s['dominant_fail']}" for m, s in d.items()))
    # worst cells
    S = np.array([[np.mean([e["success"] for e in by[(m, c)]]) for c in full] for m in models])
    mean_c = S.mean(0)
    worst = []
    for j in np.argsort(mean_c)[:10]:
        c = full[j]; pooled = [e for m in models for e in by[(m, c)]]
        w = dict(cell=c, ctype=ctype[c], mean_success=float(mean_c[j]), n_eps=len(pooled), per_model={m: summarize(by[(m, c)]) for m in models}, examples={})
        for cl in CLASSES:
            ex = [e["path"] for e in pooled if e["cls"] == cl][:2]
            if ex:
                w["examples"][cl] = ex
        worst.append(w)
    A["worst10_cells"] = worst
    print("-- A worst 10 cells")
    for w in worst:
        print(f"  {w['cell']:60s} {w['ctype']:7s} mean S={w['mean_success']:.2f} " + " ".join(f"{m}:{s['success']:.2f}/{s['dominant_fail']}" for m, s in w["per_model"].items()))
    R["A_atlas"] = A

    # ---- B
    Bd = {}
    M, C = S.shape
    pairs = [(i, j) for i in range(M) for j in range(i + 1, M)]
    Bd["pairwise_spearman"] = {f"{models[i]}~{models[j]}": boot_stat(lambda idx, i=i, j=j: spear(S[i, idx], S[j, idx]), C) for i, j in pairs}
    # split half within model
    sh = {}
    for mi, m in enumerate(models):
        ev = np.array([np.mean([e["success"] for e in by[(m, c)] if e["episode"] % 2 == 0]) for c in full])
        od = np.array([np.mean([e["success"] for e in by[(m, c)] if e["episode"] % 2 == 1]) for c in full])
        sh[m] = boot_stat(lambda idx, ev=ev, od=od: spear(ev[idx], od[idx]), C)
    Bd["split_half_within_model_spearman"] = sh

    def shares(idx):
        X = S[:, idx]; gm = X.mean()
        tot = ((X - gm) ** 2).sum()
        if tot == 0:
            return np.nan, np.nan, np.nan
        sc = X.shape[0] * ((X.mean(0) - gm) ** 2).sum() / tot
        sm = X.shape[1] * ((X.mean(1) - gm) ** 2).sum() / tot
        return sc, sm, 1 - sc - sm
    pt = shares(np.arange(C)); bs = np.array([shares(RNG.integers(0, C, C)) for _ in range(B_BOOT)])
    Bd["variance_shares"] = {k: dict(est=float(pt[i]), lo=float(np.nanpercentile(bs[:, i], 2.5)), hi=float(np.nanpercentile(bs[:, i], 97.5)), n_cells=C, n_models=M) for i, k in enumerate(["cell", "model", "residual(cell x model + noise)"])}
    ne = np.array([[np.mean([e["success"] for e in by[(m, c)]]) * (1 - np.mean([e["success"] for e in by[(m, c)]])) / len(by[(m, c)]) for c in full] for m in models])
    gm = S.mean(); tot = ((S - gm) ** 2).sum()
    Bd["binomial_noise_share_of_total_ss_expected"] = float(ne.sum() / tot)
    Bd["model_mean_success"] = {m: float(S[i].mean()) for i, m in enumerate(models)}
    R["B_shared_difficulty"] = Bd
    print("-- B shared difficulty (n cells=%d)" % C)
    for k, d in Bd["pairwise_spearman"].items():
        print("  rho", k, fmt(d))
    for k, d in sh.items():
        print("  split-half", k, fmt(d))
    print("  variance shares", {k: f"{d['est']:.2f} [{d['lo']:.2f},{d['hi']:.2f}]" for k, d in Bd["variance_shares"].items()}, "expected binomial-noise share of SS_total %.2f" % Bd["binomial_noise_share_of_total_ss_expected"])

    # ---- C covariates
    pr = json.load(open(f"{XB}/pred_{bench}.json"))["models"]
    if bench == "robotwin":
        pr2 = json.load(open(f"{XB}/pred_robotwin_smolvla.json"))["models"]; pr = {**pr, **pr2}
    pcell = {}
    for m, d in pr.items():
        for k, v in d["cells"].items():
            pcell.setdefault(k, v)
    cov = {c: {} for c in full}
    if bench == "robocasa":
        au = json.load(open(f"{AUD}/robocasa/audit/pepijn223__robocasa_pretrain_human300_v4.json"))
        for c in full:
            fam, ob = c.split("|")
            pk = fam.replace("->", "_to_").replace(" ", "_") + "__" + ob.replace(" ", "_")
            p = pcell.get(pk, {}); dst = fam.split("->")[1]
            cov[c]["obj_train_eps"] = au["object_episodes"].get(ob, 0)
            cov[c]["rec_train_family_eps"] = au["families"].get(fam)
            cov[c]["rec_train_dst_eps"] = au["dst_episodes"].get("cabinet" if dst == "cabinet" else dst)
            cov[c]["obj_partner_count"] = p.get("object_partner_count"); cov[c]["rec_partner_count"] = p.get("receptacle_partner_count")
            es = [e for m in models for e in by[(m, c)]]
            for k in ("d_target_xy", "d_robot_xy", "d_nearest_distr_xy"):
                vv = [e["f"][k] for e in es if k in e["f"]]
                cov[c][k] = float(np.mean(vv)) if vv else np.nan
        miss = [c for c in full if cov[c]["obj_partner_count"] is None]
        R["cov_missing_pred_cells"] = miss
    else:
        auds = {t: json.load(open(f"{AUD}/robotwin/audit/{t}.json")) for t in sorted({group[c] for c in full})}
        for c in full:
            t, a, b = c.split("|"); au = auds[t]
            pk = f"{t}/" + a.replace("/", "-") + "__" + b.replace("/", "-")
            p = pcell.get(pk, {})
            cov[c]["A_inst_train_eps"] = au["instance"]["A_episodes"].get(a, 0); cov[c]["B_inst_train_eps"] = au["instance"]["B_episodes"].get(b, 0)
            cov[c]["A_cat_train_eps"] = au["category"]["A_episodes"].get(a.split("/")[0], 0); cov[c]["B_cat_train_eps"] = au["category"]["B_episodes"].get(b.split("/")[0], 0)
            cov[c]["obj_partner_count"] = p.get("object_partner_count"); cov[c]["rec_partner_count"] = p.get("receptacle_partner_count")
            es = [e for m in models for e in by[(m, c)]]
            cov[c]["d_AB_xy"] = float(np.mean([e["f"]["d_AB_xy"] for e in es if "d_AB_xy" in e["f"]]))
            cov[c]["instr_words"] = float(np.mean([e["instr_words"] for e in es]))
            cov[c]["task_right"] = 1.0 if t.endswith("right") else 0.0
        R["cov_missing_pred_cells"] = [c for c in full if cov[c]["obj_partner_count"] is None]
    covnames = sorted({k for c in full for k in cov[c]})
    X = {k: np.array([np.nan if cov[c].get(k) is None else cov[c][k] for c in full], float) for k in covnames}
    grp = np.array([group[c] for c in full]); isho = np.array([ctype[c] == "heldout" for c in full])
    Cd = {"n_cells": C, "covariates": covnames}
    corr = {}
    for k in covnames:
        row = {}
        for mi, m in enumerate(models):
            row[m] = dict(raw=boot_stat(lambda idx, mi=mi, k=k: spear(X[k][idx], S[mi, idx]), C),
                          within_group=boot_stat(lambda idx, mi=mi, k=k: spear(X[k][idx], S[mi, idx], grp[idx]), C))
        row["pooled_mean_over_models"] = dict(raw=boot_stat(lambda idx, k=k: spear(X[k][idx], mean_c[idx]), C),
                                              within_group=boot_stat(lambda idx, k=k: spear(X[k][idx], mean_c[idx], grp[idx]), C))
        corr[k] = row
    Cd["spearman_success_vs_covariate"] = corr
    print("-- C Spearman(cell success, covariate) raw / within-group ; * = CI excludes 0 ; n cells=%d" % C)
    for k in covnames:
        print(f"  {k}")
        for m in models + ["pooled_mean_over_models"]:
            print(f"     {m:24s} raw {fmt(corr[k][m]['raw']):24s} within-group {fmt(corr[k][m]['within_group'])}")
    # held-out vs partner covariate comparison
    hv = {}
    for k in covnames:
        x = X[k]; a = x[isho]; b = x[~isho]
        a = a[np.isfinite(a)]; b = b[np.isfinite(b)]

        def df(idx, a=a, b=b):
            return np.nan
        ba = [np.mean(RNG.choice(a, len(a))) - np.mean(RNG.choice(b, len(b))) for _ in range(B_BOOT)] if len(a) and len(b) else []
        hv[k] = dict(mean_heldout=float(a.mean()) if len(a) else None, mean_partner=float(b.mean()) if len(b) else None,
                     diff=float(a.mean() - b.mean()) if len(a) and len(b) else None,
                     lo=float(np.percentile(ba, 2.5)) if ba else None, hi=float(np.percentile(ba, 97.5)) if ba else None, n_heldout=int(len(a)), n_partner=int(len(b)))
    ba = [np.mean(RNG.choice(mean_c[isho], isho.sum())) - np.mean(RNG.choice(mean_c[~isho], (~isho).sum())) for _ in range(B_BOOT)]
    hv["success_mean_over_models"] = dict(mean_heldout=float(mean_c[isho].mean()), mean_partner=float(mean_c[~isho].mean()), diff=float(mean_c[isho].mean() - mean_c[~isho].mean()),
                                          lo=float(np.percentile(ba, 2.5)), hi=float(np.percentile(ba, 97.5)), n_heldout=int(isho.sum()), n_partner=int((~isho).sum()))
    for mi, m in enumerate(models):
        a = S[mi, isho]; b = S[mi, ~isho]
        ba = [np.mean(RNG.choice(a, len(a))) - np.mean(RNG.choice(b, len(b))) for _ in range(B_BOOT)]
        hv["success_" + m] = dict(mean_heldout=float(a.mean()), mean_partner=float(b.mean()), diff=float(a.mean() - b.mean()), lo=float(np.percentile(ba, 2.5)), hi=float(np.percentile(ba, 97.5)), n_heldout=int(len(a)), n_partner=int(len(b)))
    Cd["heldout_vs_partner_cells"] = hv
    print("-- C held-out vs partner cells (cell means; diff = heldout - partner [95% cell-bootstrap CI]; n_ho/n_pa)")
    for k, d in hv.items():
        if d["diff"] is None:
            continue
        sig = "*" if d["lo"] > 0 or d["hi"] < 0 else ""
        print(f"   {k:28s} ho={d['mean_heldout']:.3f} pa={d['mean_partner']:.3f} diff={d['diff']:+.3f} [{d['lo']:+.3f},{d['hi']:+.3f}]{sig} n={d['n_heldout']}/{d['n_partner']}")
    # OLS
    skip = {"rec_train_family_eps", "rec_train_dst_eps", "task_right"}  # collinear with group dummies
    use = [k for k in covnames if k not in skip and np.isfinite(X[k]).all() and X[k].std() > 0]
    Z = []
    for k in use:
        v = np.log1p(X[k]) if k.endswith("train_eps") else X[k]
        Z.append((v - v.mean()) / v.std())
    G = [(grp == g).astype(float) for g in sorted(set(grp))[1:]]

    def ols(idx, with_cov):
        cols = [np.ones(len(idx)), isho[idx].astype(float)] + [g[idx] for g in G] + ([z[idx] for z in Z] if with_cov else [])
        D = np.stack(cols, 1)
        return float(np.linalg.pinv(D) @ mean_c[idx] @ np.eye(1)[0]) if False else float((np.linalg.pinv(D) @ mean_c[idx])[1])
    Cd["ols_heldout_coef_on_mean_cell_success"] = dict(
        group_dummies_only=boot_stat(lambda idx: ols(idx, False), C), plus_covariates=boot_stat(lambda idx: ols(idx, True), C), covariates_used=use, n_cells=C)
    print("-- C OLS held-out coefficient (cell-mean success): group dummies only", fmt(Cd["ols_heldout_coef_on_mean_cell_success"]["group_dummies_only"]),
          "| + covariates", fmt(Cd["ols_heldout_coef_on_mean_cell_success"]["plus_covariates"]), "covs:", use)
    R["C_correlates"] = Cd

    # ---- D timing
    Dd = {}
    for m in models:
        es = [e for e in eps if e["model"] == m]
        fl = [e for e in es if not e["success"]]
        Dd[m] = dict(n_eps=len(es), n_fail=len(fl), fail_at_horizon=sum(e["steps"] >= e["horizon"] for e in fl), fail_early=sum(e["steps"] < e["horizon"] for e in fl),
                     error_eps=sum(1 for e in es if e.get("error")) if bench == "robotwin" else 0,
                     fail_early_by_class={c: sum(1 for e in fl if e["steps"] < e["horizon"] and e["cls"] == c) for c in CLASSES[1:]})
        sc = {}
        for ct in ("heldout", "partner"):
            v = [e["steps"] for e in es if e["success"] and e["ctype"] == ct]; vh = [e["steps"] / e["horizon"] for e in es if e["success"] and e["ctype"] == ct]
            sc[ct] = dict(n=len(v), mean_steps=float(np.mean(v)) if v else None, median_steps=float(np.median(v)) if v else None, mean_frac_horizon=float(np.mean(vh)) if vh else None)
        Dd[m]["steps_to_success"] = sc
        # cell-bootstrap diff of per-cell mean steps-to-success fraction
        cm = {}
        for c in full:
            vv = [e["steps"] / e["horizon"] for e in by[(m, c)] if e["success"]]
            if vv:
                cm[c] = (ctype[c], float(np.mean(vv)))
        a = np.array([v for t, v in cm.values() if t == "heldout"]); b = np.array([v for t, v in cm.values() if t == "partner"])
        if len(a) > 1 and len(b) > 1:
            ba = [np.mean(RNG.choice(a, len(a))) - np.mean(RNG.choice(b, len(b))) for _ in range(B_BOOT)]
            Dd[m]["steps_frac_diff_heldout_minus_partner"] = dict(est=float(a.mean() - b.mean()), lo=float(np.percentile(ba, 2.5)), hi=float(np.percentile(ba, 97.5)), n_cells_heldout=int(len(a)), n_cells_partner=int(len(b)))
    R["D_timing"] = Dd
    print("-- D timing")
    for m, d in Dd.items():
        print(f"  {m:8s} fails={d['n_fail']}/{d['n_eps']} at_horizon={d['fail_at_horizon']} early={d['fail_early']} error_eps={d['error_eps']} early_by_class={d['fail_early_by_class']}")
        print(f"           steps-to-success heldout {d['steps_to_success']['heldout']} partner {d['steps_to_success']['partner']} diff(frac) {d.get('steps_frac_diff_heldout_minus_partner')}")

    # ---- E / F
    E = {}
    if bench == "robocasa":
        for lab in ("g5", "g10"):
            E[lab] = {m: {} for m in models}
            for m in models:
                ge = [e for e in eps if e["model"] == m and e["cls"] == "G" and lab in e["f"]]
                n = len(ge); E[lab][m] = dict(n_G=n, **{k: sum(e["f"][lab] == k for e in ge) for k in ("fumbled", "reached_distractor", "none")})
                for ct in ("heldout", "partner"):
                    g2 = [e for e in ge if e["ctype"] == ct]
                    E[lab][m][ct] = dict(n_G=len(g2), **{k: sum(e["f"][lab] == k for e in g2) for k in ("fumbled", "reached_distractor", "none")})
        gd = {m: [e["f"] for e in eps if e["model"] == m and e["cls"] == "G" and "min_eef_obj" in e["f"]] for m in models}
        E["G_min_eef_obj_median_m"] = {m: dict(n=len(v), median=float(np.median([x["min_eef_obj"] for x in v])) if v else None, frac_obj_moved_gt2cm=float(np.mean([x["obj_moved_xy"] > 0.02 for x in v])) if v else None) for m, v in gd.items()}
        E["eef_frozen_diagnostic"] = {}
        E["G_gripper"] = {}
        E["H_check"] = {}
        for m in models:
            for lab, sel in (("success", lambda e: e["success"]), ("fail", lambda e: not e["success"])):
                v = [e["f"]["eef_range"] for e in eps if e["model"] == m and sel(e) and "eef_range" in e["f"]]
                E["eef_frozen_diagnostic"][f"{m}/{lab}"] = dict(n=len(v), frac_eef_range_lt_1cm=float(np.mean(np.array(v) < 0.01)), median_eef_range_m=float(np.median(v)), max_eef_range_m=float(np.max(v)))
            ge = [e for e in eps if e["model"] == m and e["cls"] == "G" and "grip_cat" in e["f"]]
            E["G_gripper"][m] = dict(n_G=len(ge), **{k: sum(e["f"]["grip_cat"] == k for e in ge) for k in ("never_closed", "closed_empty", "closed_partial")},
                                     obj_moved_gt2cm=sum(e["f"]["obj_moved_xy"] > 0.02 for e in ge),
                                     by_ctype={ct: dict(n=sum(e["ctype"] == ct for e in ge), **{k: sum(e["f"]["grip_cat"] == k and e["ctype"] == ct for e in ge) for k in ("never_closed", "closed_empty", "closed_partial")}) for ct in ("heldout", "partner")},
                                     by_family={g: dict(n=sum(e["group"] == g for e in ge), **{k: sum(e["f"]["grip_cat"] == k and e["group"] == g for e in ge) for k in ("never_closed", "closed_empty", "closed_partial")}) for g in sorted({e["group"] for e in ge})})
            he = [e for e in eps if e["model"] == m and e["cls"] == "H" and "grip_cat" in e["f"]]
            E["H_check"][m] = dict(n_H=len(he), median_obj_final_to_initial_eef=float(np.median([e["f"]["obj_final_to_eef0"] for e in he])) if he else None,
                                   plausibly_held=sum((0.01 <= e["f"]["gw_final"] < 0.040) and e["f"]["obj_final_lift"] > 0.02 for e in he),
                                   obj_never_lifted_final_lift_lt_2cm=sum(e["f"]["obj_final_lift"] < 0.02 for e in he), gripper_open_at_end=sum(e["f"]["gw_final"] >= 0.040 for e in he))
        print("-- E (RoboCasa) eef-frozen diagnostic:", E["eef_frozen_diagnostic"])
        print("-- E (RoboCasa) G by gripper (never_closed / closed_empty / closed_partial):")
        for m in models:
            print("  ", m, E["G_gripper"][m])
        print("-- E (RoboCasa) cls_rc H check (what H actually is):", E["H_check"])
        print("-- E RoboCasa G failures (eef track; INVALID, eef frozen, kept only to show the planned rule's output)")
        for lab in ("g5", "g10"):
            for m in models:
                print(f"  {lab} {m:8s}", E[lab][m])
        print("  min eef-obj (m) median, frac obj moved >2cm:", E["G_min_eef_obj_median_m"])
        W = {}
        for m in models:
            we = [e for e in eps if e["model"] == m and e["cls"] == "W"]
            wd = [e["f"]["w"] for e in we if "w" in e["f"]]
            W[m] = dict(n_W=len(we), n_with_detail=len(wd), wrong_cls_counts={}, adjacent=sum(d["adjacent"] for d in wd), same_cls=sum(d["same_cls"] for d in wd),
                        median_dist_to_instructed=float(np.median([d["dist_to_instructed"] for d in wd])) if wd else None)
            for d in wd:
                W[m]["wrong_cls_counts"][d["wrong_cls"]] = W[m]["wrong_cls_counts"].get(d["wrong_cls"], 0) + 1
            W[m]["by_family"] = {}
            for e in we:
                W[m]["by_family"].setdefault(e["group"], {}).setdefault(e["f"].get("w", {}).get("wrong_cls", "n/a"), 0)
                W[m]["by_family"][e["group"]][e["f"].get("w", {}).get("wrong_cls", "n/a")] += 1
        R["F_W_wrong_fixture"] = W
        print("-- F RoboCasa W failures")
        for m, d in W.items():
            print(" ", m, d)
    else:
        # side convention from successes
        side = {}
        for g in sorted({e["group"] for e in eps}):
            dxs = [e["f"]["final_dx"] for e in eps if e["group"] == g and e["success"] and "final_dx" in e["f"]]
            side[g] = dict(n_success=len(dxs), frac_dx_negative=float(np.mean(np.array(dxs) < 0)) if dxs else None, median_dx=float(np.median(dxs)) if dxs else None)
        E["side_convention_from_successes"] = side
        print("-- E side convention (final A.x - B.x of successful eps)", side)
        sgn = {g: (-1 if (d["frac_dx_negative"] or 0) > 0.5 else 1) for g, d in side.items()}
        for m in models:
            es = [e for e in eps if e["model"] == m]
            Ge = [e for e in es if e["cls"] == "G" and "A_move_xy" in e["f"]]
            ge = dict(n_G=len(Ge), A_pushed_gt2cm=sum(e["f"]["A_move_xy"] > 0.02 for e in Ge), A_untouched=sum(e["f"]["A_move_xy"] <= 0.02 for e in Ge),
                      B_moved_gt2cm=sum(e["f"]["B_move_xy"] > 0.02 for e in Ge), median_A_move_xy=float(np.median([e["f"]["A_move_xy"] for e in Ge])) if Ge else None)
            oh = {}
            for cl in ("O", "H"):
                Oe = [e for e in es if e["cls"] == cl and "final_dx" in e["f"]]
                oh[cl] = dict(n=len(Oe), side_correct=sum(sgn[e["group"]] * e["f"]["final_dx"] > 0 for e in Oe), B_moved_gt2cm=sum(e["f"]["B_move_xy"] > 0.02 for e in Oe),
                              median_final_dAB_xy=float(np.median([e["f"]["final_dAB_xy"] for e in Oe])) if Oe else None,
                              A_final_displaced_gt2cm=sum(e["f"]["A_final_move_xy"] > 0.02 for e in Oe))
            arm = {}
            for lab, sel in (("success", lambda e: e["success"]), ("G", lambda e: e["cls"] == "G"), ("H", lambda e: e["cls"] == "H"), ("O", lambda e: e["cls"] == "O")):
                ae = [e for e in es if sel(e) and "closed_L" in e["f"]]
                one = [e for e in ae if e["f"]["closed_L"] != e["f"]["closed_R"]]
                arm[lab] = dict(n=len(ae), only_left=sum(e["f"]["closed_L"] and not e["f"]["closed_R"] for e in ae), only_right=sum(e["f"]["closed_R"] and not e["f"]["closed_L"] for e in ae),
                                neither_closed=sum((not e["f"]["closed_L"]) and (not e["f"]["closed_R"]) for e in ae), both_closed=sum(e["f"]["closed_L"] and e["f"]["closed_R"] for e in ae),
                                n_single_arm=len(one), single_arm_is_side_of_A=sum(e["f"]["closed_L"] == (e["f"]["A0_x"] < 0) for e in one))
            E.setdefault("arm_use", {})[m] = arm
            print("           arm use (gripper<0.5 at some step):", arm)
            Se = [e for e in es if e["success"] and "final_dAB_xy" in e["f"]]
            E[m] = dict(G=ge, O_H=oh, success_median_final_dAB_xy=float(np.median([e["f"]["final_dAB_xy"] for e in Se])) if Se else None, n_success=len(Se))
            print(f"  {m:8s} G:{ge}\n           O/H:{oh} success final dAB median {E[m]['success_median_final_dAB_xy']}")
        e_err = {m: [e["error"] for e in eps if e["model"] == m and e.get("error")][:3] for m in models}
        E["error_examples"] = e_err
    R["E_G_and_geometry"] = E

    # ---- spot checks
    sc = []
    np.set_printoptions(precision=3, suppress=True)
    def raw(e, n=5):
        return None
    if bench == "robocasa":
        picks = []
        for lab in ("closed_empty", "never_closed", "success"):
            c = [e for e in eps if (e["success"] if lab == "success" else (e["cls"] == "G" and e["f"].get("grip_cat") == lab))]
            if c:
                picks.append((lab, c[len(c) // 2]))
        picks = picks[:3]
        for lab, e in picks:
            ep = json.load(open(f"{XB}/{e['path']}")); z = np.load(f"{XB}/{e['path'][:-5]}.npz", allow_pickle=True)
            names = list(z["names"]); pos = z["pos"]; eef = z["eef"]; T = len(eef); ix = [0, T // 4, T // 2, 3 * T // 4, T - 1]
            i = names.index("obj")
            print(f"-- spot-check {e['path']} rule label={lab} model={e['model']} cls={e['cls']} steps={e['steps']}")
            print("   names", names, " ||eef-obj|| min %.3f at row %d; per-distractor min:" % (np.linalg.norm(eef - pos[:, i], axis=1).min(), np.linalg.norm(eef - pos[:, i], axis=1).argmin()),
                  {n: round(float(np.linalg.norm(eef - pos[:, j], axis=1).min()), 3) for j, n in enumerate(names) if n != "obj"})
            for r_ in ix:
                print(f"   row {r_}: grip_w {z['grip'][r_, 0] - z['grip'][r_, 1]:.3f} eef {eef[r_]} obj {pos[r_, i]} " + " ".join(f"{n} {pos[r_, j]}" for j, n in enumerate(names) if n != "obj"))
            sc.append(dict(path=e["path"], label=lab, min_eef_obj=float(np.linalg.norm(eef - pos[:, i], axis=1).min()),
                           min_eef_distr={n: float(np.linalg.norm(eef - pos[:, j], axis=1).min()) for j, n in enumerate(names) if n != "obj"}, eef_rows=eef[ix].tolist(), obj_rows=pos[ix, i].tolist()))
    else:
        picks = []
        s = [e for e in eps if e["group"].endswith("right") and e["success"]]
        if s:
            picks.append(("success right", s[0]))
        o = [e for e in eps if e["cls"] in ("O", "H") and "final_dx" in e["f"] and e["group"].endswith("right")]
        if o:
            picks.append(("O/H right", o[0]))
        g_ = [e for e in eps if e["cls"] == "G" and e["f"].get("A_move_xy", 0) > 0.02]
        if g_:
            picks.append(("G pushed", g_[0]))
        for lab, e in picks:
            z = np.load(f"{XB}/{e['path'][:-5]}.npz", allow_pickle=True); t = z["track"]; T = len(t); ix = [0, T // 4, T // 2, 3 * T // 4, T - 1]
            print(f"-- spot-check {e['path']} [{lab}] model={e['model']} cls={e['cls']} success={e['success']} group={e['group']} reset A/B in json; instr: {e['instruction']}")
            for r_ in ix:
                print(f"   row {r_}: t={t[r_, 0]:.0f} A {t[r_, 1:4]} B {t[r_, 4:7]} cols7,8 {t[r_, 7:9]}")
            sc.append(dict(path=e["path"], label=lab, rows=t[ix].tolist(), feats=e["f"]))
    R["spot_checks"] = sc
    return R


def main():
    res = out
    for b in ("robocasa", "robotwin"):
        res[b] = analyse(b)
    path = f"{XB}/deep_rcrt.json"
    with open(path, "x") as fh:
        json.dump(res, fh, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    print("wrote", path)


if __name__ == "__main__":
    main()
