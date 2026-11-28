"""R1 stream proper (order 0: Hollowbox, ObjectWall, Trashcan), IIWA, free (no-code) conditioning.
  check | train | eval --model M --group G [--mode smax|sum] | report
Arms: routed LoRA parts (smax / sum), seq FT, replay (16 base demos per task), joint, base."""
import argparse, json, os, random, sys, time
sys.path.insert(0, "/coc/flash10/ksingara3/flawed-composition-vlas/experiments/r1")
import r1
from r1 import *  # noqa  (np, torch, b1, b1_data, b1_eval, FlowPolicy, H, load_cell, Data, train, save, load_model, DATA, RES)

S = RES + "/stream"
S0 = S
IIWA = "IIWA"
BO = ("Box", "Dumbbell", "Plate"); OBS3 = ("None", "GoalWall", "ObjectDoor"); OBJ3 = ("PickPlace", "Push", "Shelf")
GROUPS = {
    "single_HB": [(IIWA, "Hollowbox", b, j) for b in OBS3 for j in OBJ3],
    "single_OW": [(IIWA, o, "ObjectWall", j) for o in BO for j in OBJ3],
    "single_TC": [(IIWA, o, b, "Trashcan") for o in BO for b in OBS3],
    "pair_HBOW": [(IIWA, "Hollowbox", "ObjectWall", j) for j in OBJ3],
    "pair_HBTC": [(IIWA, "Hollowbox", b, "Trashcan") for b in OBS3],
    "pair_OWTC": [(IIWA, o, "ObjectWall", "Trashcan") for o in BO],
    "triple": [(IIWA, "Hollowbox", "ObjectWall", "Trashcan")],
}
EPS = {"panel": 5, "single_HB": 5, "single_OW": 5, "single_TC": 5, "pair_HBOW": 10, "pair_HBTC": 10, "pair_OWTC": 10, "triple": 10}
TASKS = ["HB", "OW", "TC"]


def newvals(c):
    return [t for t, on in zip(TASKS, (c[1] == "Hollowbox", c[2] == "ObjectWall", c[3] == "Trashcan")) if on]


def all_cells():
    sp = r1.make_split(0)
    cs = set(sp["train"]) | set(sp["panel"])
    for g in GROUPS.values():
        cs |= set(g)
    return sorted(cs)


def dropped():
    f = S0 + "/dropped.json"
    return {tuple(c) for c in json.load(open(f, encoding="utf-8"))["dropped"]} if os.path.exists(f) else set()


def cmd_check(a):
    rows, drop = [], []
    for c in all_cells():
        m = json.load(open(f"{DATA}/{b1.cell_name(c)}/meta.json", encoding="utf-8"))
        z = np.load(f"{DATA}/{b1.cell_name(c)}/episodes.npz")
        n = len(z["obs"]); suc = z["success"] if "success" in z.files else None
        nok = int((suc.any(1) if suc.ndim > 1 else suc).sum()) if suc is not None else n
        rows.append(dict(cell=b1.cell_name(c), kept=m["kept"], success_rate=m["success_rate"], n_obs=n, n_success_flag=nok))
        if m["kept"] < 50 or m["success_rate"] < 0.5 or nok < 20:
            drop.append(c)
    os.makedirs(S, exist_ok=True)
    json.dump(dict(rows=rows, dropped=[list(c) for c in drop]), open(S + "/dropped.json", "w", encoding="utf-8"), indent=1)
    for r in rows:
        print(r)
    print("DROPPED", drop)


def sources(seed=0):
    sp = r1.make_split(0); dr = dropped()   # base and panel are fixed (split seed 0)
    out = {"HB": [c for c in sp["hollow_seen"] if c not in dr] if seed == 0 else
           random.Random(seed + 7).sample(sorted(c for c in GROUPS["single_HB"] if c not in dr), 3)}
    for k, g in (("OW", "single_OW"), ("TC", "single_TC")):
        out[k] = random.Random(seed + 1).sample(sorted(c for c in GROUPS[g] if c not in dr), 3)
    return sp, out


def draw(srcs, rng, n=16):
    per = [n // 3 + (1 if i < n % 3 else 0) for i in range(3)]
    parts = []
    for c, k in zip(srcs, per):
        o, ac = load_cell(c)
        sel = rng.choice(len(o), k, replace=False)
        parts.append((c, o[sel], ac[sel], float(k)))
    return parts


def val_loss(model, D, reps=8):
    """flow loss on all (episode, t) chunks of D with fixed noise/time (seeded), for held-out demo validation"""
    g = torch.Generator(device=D.S.device).manual_seed(123)
    E, T = D.S.shape[0], D.T
    tot, n = 0.0, 0
    model.eval()
    with torch.no_grad():
        for _ in range(reps):
            for e in range(E):
                t = torch.arange(0, T, 5, device=D.S.device)
                idx = (t[:, None] + D.ar[None]).clamp(max=T - 1)
                a = D.A[e][idx]; s = D.S[e][t]
                x0 = torch.randn(a.shape, device=a.device, generator=g)
                tt = torch.rand(len(t), device=a.device, generator=g)
                task = torch.zeros(len(t), dtype=torch.long, device=a.device)
                tot += model.loss(s, a, task=task, reduce=False, x0=x0, t=tt).sum().item(); n += len(t)
    model.train()
    return tot / n


def cmd_train(a):
    global S
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    S = a.dir; os.makedirs(S + "/parts", exist_ok=True)
    out = S; logf = open(out + "/train.log", "a", encoding="utf-8")
    def log(m):
        print(m, flush=True); logf.write(m + "\n"); logf.flush()
    arms = a.arms.split("-")
    order = [TASKS[int(i)] for i in a.order]
    ck = torch.load(RES + "/free/base.pt", map_location=dev, weights_only=False)
    norm = b1_data.Norm.from_dict(ck["norm"])
    mk = lambda: FlowPolicy(**ck["cfg"]).to(dev)
    def fresh():
        m = mk(); m.load_state_dict(ck["sd"]); return m
    sp, src = sources(a.seed)
    log(f"seed {a.seed} order {order} arms {arms} sources {json.dumps({k: [b1.cell_name(c) for c in v] for k, v in src.items()})}")
    rng = np.random.RandomState(a.seed)
    demos = {k: draw(src[k], rng) for k in TASKS}   # same draw order across orders -> same demos
    Dd = {k: Data(demos[k], norm, "free", dev) for k in TASKS}
    base_parts = None
    def get_base():
        nonlocal base_parts
        if base_parts is None:
            base_parts = []
            for c in sp["train"]:
                o, ac = load_cell(c); base_parts.append((c, o, ac, float(len(o))))
        return base_parts
    if "parts" in arms:
        for k in TASKS:
            m = fresh(); params = m.add_lora(1)
            r1.train(m, Dd[k], params, a.adapt_steps, a.lora_lr, 256, log, f"part_{k}")
            r1.save(f"{out}/parts/{k}.pt", m, norm, 1)
    brng = np.random.RandomState(a.seed + 5)
    buf = {}
    for k in TASKS:   # replay buffer per task (16 base demos, 16 distinct cells); drawn in TASKS order for every order
        cs = [sp["train"][i] for i in brng.choice(len(sp["train"]), 16, replace=False)]
        bp = []
        for c in cs:
            o, ac = load_cell(c); i = brng.randint(len(o)); bp.append((c, o[i:i + 1], ac[i:i + 1], 1.0))
        buf[k] = bp
    if "seq" in arms:
        mf, mr = fresh(), fresh()
        for i, k in enumerate(order):
            r1.train(mf, Dd[k], list(mf.parameters()), a.adapt_steps, a.ft_lr, 256, log, f"ft_{k}")
            r1.save(f"{out}/ft_stage{i+1}.pt", mf, norm, 0)
            bufall = [p for kk in order[: i + 1] for p in buf[kk]]
            w = sum(p[3] for p in demos[k]); wb = w / sum(p[3] for p in bufall)
            D = Data(list(demos[k]) + [(c, o, ac, wt * wb) for c, o, ac, wt in bufall], norm, "free", dev)
            r1.train(mr, D, list(mr.parameters()), a.adapt_steps, a.ft_lr, 256, log, f"replay_{k}")
            r1.save(f"{out}/replay_stage{i+1}.pt", mr, norm, 0)
    dall = [p for k in TASKS for p in demos[k]]
    def joint_data(dparts):
        bp = get_base(); tot = sum(p[3] for p in bp); dw = sum(p[3] for p in dparts)
        return Data(bp + [(c, o, ac, tot * wt / dw) for c, o, ac, wt in dparts], norm, "free", dev)
    if "joint" in arms:
        mj = fresh()
        r1.train(mj, joint_data(dall), list(mj.parameters()), a.adapt_steps * 4, a.ft_lr, 256, log, "joint")
        r1.save(f"{out}/joint.pt", mj, norm, 0)
    if "jscratch" in arms:   # (i) from scratch: base recipe (60k steps lr 3e-4) + 12k steps, base data + 48 demos at 50% mass
        mj = mk()
        r1.train(mj, joint_data(dall), list(mj.parameters()), 72000, 3e-4, 256, log, "joint_scratch")
        r1.save(f"{out}/joint_scratch.pt", mj, norm, 0)
    if "jval" in arms:      # (ii) continued; step count picked on 4 held-out demos (flow loss), then train on all 48
        eps = [(p[0], j) for p in dall for j in range(len(p[1]))]
        vi = set(np.random.RandomState(a.seed + 11).choice(len(eps), 4, replace=False).tolist())
        tr, va, n = [], [], 0
        for p in dall:
            keep = [j for j in range(len(p[1])) if (n + j) not in vi]; hold = [j for j in range(len(p[1])) if (n + j) in vi]
            n += len(p[1])
            if keep: tr.append((p[0], p[1][keep], p[2][keep], float(len(keep))))
            if hold: va.append((p[0], p[1][hold], p[2][hold], float(len(hold))))
        Dv = Data(va, norm, "free", dev)
        log(f"jval: train demos {sum(len(p[1]) for p in tr)} val demos {sum(len(p[1]) for p in va)}")
        Dt = joint_data(tr); res = {}
        for st in (a.adapt_steps, 2 * a.adapt_steps, 4 * a.adapt_steps):
            torch.manual_seed(a.seed)
            mj = fresh(); r1.train(mj, Dt, list(mj.parameters()), st, a.ft_lr, 256, log, f"jval_{st}")
            res[st] = val_loss(mj, Dv); log(f"jval steps {st} val flow loss {res[st]:.5f}")
        best = min(res, key=res.get); log(f"jval chose {best}")
        json.dump(dict(val=res, best=best), open(out + "/jval.json", "w", encoding="utf-8"))
        mj = fresh(); r1.train(mj, joint_data(dall), list(mj.parameters()), best, a.ft_lr, 256, log, "jval_final")
        r1.save(f"{out}/joint_val.pt", mj, norm, 0)
    log("train done")


class Routed:
    """base + parts in output space at every flow step; mode smax | sum; parts chosen per cell from its request."""
    def __init__(self, mode):
        self.mode = mode
        self.base, self.norm, _ = load_model(RES + "/free/base.pt")
        self.parts = {k: load_model(f"{S}/parts/{k}.pt")[0] for k in TASKS}
        self.on = []
    def set_cell(self, cell):
        self.on = newvals(cell)
    def eval(self):
        pass
    @torch.no_grad()
    def sample(self, state, task=None, steps=10, gen=None, z=None):
        x = torch.randn(state.shape[0], H, 8, generator=gen)
        for i in range(steps):
            t = torch.full((state.shape[0],), i / steps)
            v = self.base.velocity(x, t, state, task)
            if self.on:
                d = torch.stack([self.parts[k].velocity(x, t, state, task) - v for k in self.on])
                if self.mode == "sum":
                    v = v + d.sum(0)
                else:
                    v = v + d.max(0).values.clamp(min=0) + d.min(0).values.clamp(max=0)
            x = x + v / steps
        return x


def cmd_eval(a):
    global S
    S = a.dir
    torch.set_num_threads(1)
    cells = r1.make_split(0)["panel"] if a.group == "panel" else GROUPS[a.group]
    dr = dropped(); cells = [c for c in cells if c not in dr]
    eps = a.eps or EPS[a.group]
    if a.model == "routed":
        model = Routed(a.mode); norm = model.norm
    else:
        p = RES + "/free/base.pt" if a.model == "base" else f"{S}/{a.model}.pt"
        model, norm, _ = load_model(p)
    res = dict(model=a.model, mode=a.mode, group=a.group, cells={})
    for c in cells:
        if a.model == "routed":
            model.set_cell(c)
        r = r1.rollout(model, norm, c, dict(task=torch.zeros(1, dtype=torch.long)), eps, seed=0)
        res["cells"][b1.cell_name(c)] = dict(success=r["success"], steps=r["steps"])
        print(b1.cell_name(c), r["success"], f"{r['seconds']:.0f}s", flush=True)
    OUTD = os.environ.get("R1S_OUT", S)   # pinned re-evaluations write elsewhere; default = the checkpoint dir, as before
    os.makedirs(OUTD + "/eval", exist_ok=True)
    tag = a.model + ("_" + a.mode if a.model == "routed" else "")
    json.dump(res, open(f"{OUTD}/eval/{tag}__{a.group}.json", "w", encoding="utf-8"))


def cmd_report(a):
    def get(tag, g):
        f = f"{S}/eval/{tag}__{g}.json"
        return json.load(open(f, encoding="utf-8"))["cells"] if os.path.exists(f) else None
    def mean(tag, groups):
        v = []
        for g in groups:
            d = get(tag, g)
            if d is None: return None
            v += [x for c in d.values() for x in c["success"]]
        return round(sum(v) / len(v), 3), len(v)
    S3 = ["single_HB", "single_OW", "single_TC"]; P3 = ["pair_HBOW", "pair_HBTC", "pair_OWTC"]
    arms = {"base": ("base", "base"), "routed_smax": ("routed_smax",) * 2, "routed_sum": ("routed_sum",) * 2,
            "seq_ft": ("ft_stage3",) * 2, "replay": ("replay_stage3",) * 2, "joint": ("joint",) * 2}
    tab = {}
    for arm, (t, _) in arms.items():
        # routed singles/panel are evaluated once under routed_smax
        ts = "routed_smax" if arm.startswith("routed") else t
        tab[arm] = dict(singles=mean(ts, S3), **{g: mean(t, [g]) for g in S3 + P3 + ["triple"]},
                        pairs=mean(t, P3), panel=mean(ts, ["panel"]))
    # BWT for sequential arms: final minus just-after-task score on the earlier tasks' singles; panel change vs base
    for arm, pre in (("seq_ft", "ft"), ("replay", "replay")):
        diffs = {}
        for i, g in ((1, "single_HB"), (2, "single_OW")):
            a0 = mean(f"{pre}_stage{i}", [g]); a1 = mean(f"{pre}_stage3", [g])
            if a0 and a1: diffs[g] = round(a1[0] - a0[0], 3)
        tab[arm]["bwt_by_task"] = diffs
        tab[arm]["bwt"] = round(sum(diffs.values()) / len(diffs), 3) if diffs else None
        tab[arm]["panel_by_stage"] = [mean(f"{pre}_stage{i}", ["panel"]) for i in (1, 2, 3)]
    for arm, v in tab.items():
        print(arm, json.dumps(v))
    json.dump(tab, open(S + "/report.json", "w", encoding="utf-8"), indent=1)


def run_metrics(d, order="012"):
    def mean(tag, groups):
        v = []
        for g in groups:
            f = f"{d}/eval/{tag}__{g}.json"
            if not os.path.exists(f): return None
            v += [x for c in json.load(open(f, encoding="utf-8"))["cells"].values() for x in c["success"]]
        return round(sum(v) / len(v), 3)
    S3 = ["single_HB", "single_OW", "single_TC"]; P3 = ["pair_HBOW", "pair_HBTC", "pair_OWTC"]
    out = {}
    for arm, tag, st in (("routed_smax", "routed_smax", "routed_smax"), ("routed_sum", "routed_sum", "routed_smax"),
                         ("seq_ft", "ft_stage3", "ft_stage3"), ("replay", "replay_stage3", "replay_stage3"),
                         ("joint", "joint", "joint"), ("joint_scratch", "joint_scratch", "joint_scratch"),
                         ("joint_val", "joint_val", "joint_val")):
        r = dict(singles=mean(st, S3), pairs=mean(tag, P3), HBOW=mean(tag, ["pair_HBOW"]), HBTC=mean(tag, ["pair_HBTC"]),
                 OWTC=mean(tag, ["pair_OWTC"]), triple=mean(tag, ["triple"]), panel=mean(st, ["panel"]))
        if r["pairs"] is None: continue
        if arm in ("seq_ft", "replay"):
            pre = "ft" if arm == "seq_ft" else "replay"; ds = []
            for i in (1, 2):
                g = "single_" + TASKS[int(order[i - 1])]
                a0, a1 = mean(f"{pre}_stage{i}", [g]), mean(f"{pre}_stage3", [g])
                if a0 is not None and a1 is not None: ds.append(a1 - a0)
            r["bwt"] = round(sum(ds) / len(ds), 3) if ds else None
            r["panel_by_stage"] = [mean(f"{pre}_stage{i}", ["panel"]) for i in (1, 2, 3)]
        out[arm] = r
    return out


def cmd_rep(a):
    runs = {"seed0": (S0, "012"), "seed1": (S0 + "/seed1", "012"), "seed2": (S0 + "/seed2", "012"),
            "order1": (S0 + "/order1", "120"), "order2": (S0 + "/order2", "201"), "joint0": (S0 + "/joint0", "012")}
    res = {k: run_metrics(d, o) for k, (d, o) in runs.items()}
    mm = {}
    for arm in ("routed_smax", "routed_sum", "seq_ft", "replay", "joint"):
        for key in ("pairs", "HBOW", "HBTC", "OWTC", "triple", "panel", "singles", "bwt"):
            v = [res[s][arm][key] for s in ("seed0", "seed1", "seed2") if arm in res[s] and res[s][arm].get(key) is not None]
            if v: mm.setdefault(arm, {})[key] = dict(mean=round(sum(v) / len(v), 3), per_seed=v)
    res["mean_over_seeds"] = mm
    for k, v in res.items():
        print(k, json.dumps(v))
    json.dump(res, open(S0 + "/report_rep.json", "w", encoding="utf-8"), indent=1)


def cmd_repin(a):
    """Pinned re-evaluation report (review_fix_arms D): reads results/r1/stream_pin/s{0,1,2}/eval written under R1S_OUT; writes report_repin.json
    and never touches report_rep.json. joint_val has its own per-seed row and its own mean over seeds."""
    PIN = RES + "/stream_pin"
    runs = {f"s{k}": (f"{PIN}/s{k}", "012") for k in range(3)}
    res = {k: run_metrics(d, o) for k, (d, o) in runs.items()}
    for k in range(3):   # rank-8 pair evaluations through the same evaluator (eval --model routed --dir results/r1/tokctl/sK, R1S_OUT = stream_pin/rank8/sK); per seed only
        res[f"rank8_s{k}"] = run_metrics(f"{PIN}/rank8/s{k}", "012")
    mm = {}
    for arm in ("routed_smax", "seq_ft", "replay", "joint", "joint_val"):
        for key in ("pairs", "HBOW", "HBTC", "OWTC", "triple", "panel", "singles", "bwt"):
            v = [res[s][arm][key] for s in ("s0", "s1", "s2") if arm in res[s] and res[s][arm].get(key) is not None]
            if v: mm.setdefault(arm, {})[key] = dict(mean=round(sum(v) / len(v), 3), per_seed=v)
    res["mean_over_seeds"] = mm
    for k, v in res.items():
        print(k, json.dumps(v))
    os.makedirs(PIN, exist_ok=True)
    json.dump(res, open(PIN + "/report_repin.json", "w", encoding="utf-8"), indent=1)


if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("cmd")
    p.add_argument("--seed", type=int, default=0); p.add_argument("--adapt_steps", type=int, default=3000)
    p.add_argument("--lora_lr", type=float, default=2e-3); p.add_argument("--ft_lr", type=float, default=1e-4)
    p.add_argument("--model"); p.add_argument("--group"); p.add_argument("--mode", default="smax"); p.add_argument("--eps", type=int, default=0)
    p.add_argument("--dir", default=S0); p.add_argument("--order", default="012"); p.add_argument("--arms", default="parts-seq-joint")
    a = p.parse_args()
    {"check": cmd_check, "train": cmd_train, "eval": cmd_eval, "report": cmd_report, "rep": cmd_rep, "repin": cmd_repin}[a.cmd](a)
