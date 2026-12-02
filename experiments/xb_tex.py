"""XB tables for the paper: read_main.json (+ classes.json if present) -> paper/icml2027/parts/xb_tables.tex.  CPU, stdlib only.
Usage: python experiments/xb_tex.py [--xb results/bench/xb] [--out paper/icml2027/parts/xb_tables.tex]
Schema read (written by experiments/xb_read.py / xb_classes.py); a missing field prints "--", nothing is invented.
Needs \\usepackage{booktabs} in the paper preamble.
"""
import argparse, json, os

ROOT = "/coc/flash10/ksingara3/flawed-composition-vlas"
BENCH = [("mesa", "MESA"), ("bimesa", "BiMESA"), ("robocasa", "RoboCasa365"), ("robotwin", "RoboTwin 2.0")]
MODEL = {"pi0": r"$\pi_0$", "pi05": r"$\pi_{0.5}$", "pi0fast": r"$\pi_0$-FAST", "groot": "GR00T N1.6", "groot15": "GR00T N1.5", "xvla": "X-VLA", "smolvla": "SmolVLA"}
CLASSES = ["S", "G", "W", "O", "H", "X"]
NA = "--"


def num(x, signed=False, nd=3):
    if not isinstance(x, (int, float)) or isinstance(x, bool) or x != x:
        return NA
    s = f"{abs(x):.{nd}f}"
    if s.startswith("0."):
        s = s[1:]
    if x < 0 and float(s) != 0:
        return "$-$" + s
    return ("+" + s) if signed else s


def ci(c, signed=False):
    if not (isinstance(c, (list, tuple)) and len(c) == 2):
        return NA
    return f"[{num(c[0], signed)}, {num(c[1], signed)}]"


def esc(s):
    return str(s).replace("_", r"\_").replace("&", r"\&").replace("%", r"\%")


def get(d, *ks):
    for k in ks:
        if not isinstance(d, dict) or k not in d:
            return None
        d = d[k]
    return d


def table_models(R):
    L = [r"\begin{table}[t]", r"\centering", r"\small",
         r"\caption{Cross-benchmark excess failure $E$ (held-out minus partner failure) with 95\% bootstrap intervals (cells, then episodes; $B=2000$). A model whose partner-cell success is below .30 is UNTESTABLE on that benchmark and $E$ is descriptive only.}",
         r"\label{tab:xb-models}", r"\begin{tabular}{llcccl}", r"\toprule",
         r"Benchmark & Model & Partner succ. & Held-out succ. & $E$ [95\% CI] & Status \\", r"\midrule"]
    first = True
    for bk, bn in BENCH:
        bd = get(R, "bench", bk)
        if not isinstance(bd, dict) or not bd:
            continue
        if not first:
            L.append(r"\midrule")
        first = False
        for i, (mk, r) in enumerate(bd.items()):
            t = r.get("testable")
            st = NA if t is None else ("testable" if t else "UNTESTABLE")
            if r.get("k1_flag"):
                st += r" (k1)"
            L.append(" & ".join([bn if i == 0 else "", MODEL.get(mk, esc(mk)), num(r.get("partner_success")), num(r.get("heldout_success")),
                                 (num(r.get("E"), True) + " " + ci(r.get("E_ci"), True)) if r.get("E") is not None else NA, st]) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return L


def outcome(k, c):
    if not isinstance(c, dict) or "supported" not in c:
        return NA
    sup = c["supported"]
    n, kn = c.get("n_testable"), c.get("k_needed")
    if isinstance(n, int) and isinstance(kn, int) and n < kn:
        return "UNTESTABLE"
    if k == "x2":
        return "EQUIVALENT" if sup else "NOT EQUIVALENT"
    return "SUPPORTED" if sup else "NOT SUPPORTED"


def detail(k, c):
    if k in ("x1", "x2", "x3", "x4"):
        s, n, kn = c.get("satisfied"), c.get("n_testable"), c.get("k_needed")
        return NA if s is None or n is None or kn is None else f"{len(s)} of {n} testable (need {kn})"
    if k == "x5":
        return NA if c.get("rho") is None else f"$\\rho$ = {num(c['rho'], True)} {ci(c.get('ci'), True)}"
    if k == "p1":
        pb = c.get("per_bench")
        if not isinstance(pb, dict) or not pb:
            return NA
        return "; ".join(f"{dict(BENCH).get(b, esc(b))} $\\Delta$AUC {num(v.get('diff'), True)} {ci(v.get('ci'), True)}" for b, v in pb.items())
    if k == "p2":
        return NA if c.get("auc") is None else f"AUC {num(c['auc'])} {ci(c.get('ci'))}"
    return NA


TESTS = [("x1", r"MESA: $E>0$ for $\ge$3 of 4 testable models", ".55 SUPPORTED"),
         ("x2", r"RoboTwin: $|E|<.10$ (TOST) for $\ge$2 of 3 testable models", ".45 EQUIVALENT"),
         ("x3", r"RoboCasa: $E>0$ for $\ge$2 testable models", ".35 SUPPORTED"),
         ("x4", r"BiMESA: $E>0$ for $\ge$3 of 4 testable models", ".50 SUPPORTED"),
         ("x5", r"Partner-count law: Spearman $\rho<0$, CI below 0", ".50 SUPPORTED"),
         ("p1", r"Predictor v1 AUC $>$ base rate on $\ge$2 of 3 benchmarks", ".30 SUPPORTED"),
         ("p2", r"Cue vote v0 AUC lower bound $>.5$, pooled", ".55 SUPPORTED")]


def table_tests(R):
    C = R.get("contrasts", {}) if isinstance(R.get("contrasts"), dict) else {}
    L = [r"\begin{table}[t]", r"\centering", r"\small",
         r"\caption{Registered tests (experiments/prereg/xb\_pred.txt). Holm correction over $\{x1,x2,x3,x5,p1\}$; a test survives when its adjusted one-sided $p<.025$. $x2$ uses the TOST $p$.}",
         r"\label{tab:xb-tests}", r"\begin{tabular}{llllccl}", r"\toprule",
         r"Test & Claim & Prior & Outcome & $p$ & Holm $p$ & Detail \\", r"\midrule"]
    for k, claim, prior in TESTS:
        c = C.get(k)
        if not isinstance(c, dict):
            L.append(f"{k} & {claim} & {prior} & {NA} & {NA} & {NA} & {NA} \\\\")
            continue
        h = c.get("holm")
        hp = num(h.get("adj")) + (r"$^{*}$" if h.get("survives") else "") if isinstance(h, dict) and h.get("adj") is not None else NA
        p = num(c.get("p")) if k != "p2" else NA
        L.append(f"{k} & {claim} & {prior} & {outcome(k, c)} & {p} & {hp} & {detail(k, c)} \\\\")
    L += [r"\bottomrule", r"\multicolumn{7}{l}{\footnotesize $^{*}$ survives Holm at adjusted $p<.025$. $p$ = one-sided bootstrap $p$ (intersection-union: $k$-th smallest model $p$).} \\",
          r"\end{tabular}", r"\end{table}"]
    return L


def table_classes(K):
    L = [r"\begin{table*}[t]", r"\centering", r"\scriptsize", r"\setlength{\tabcolsep}{3pt}",
         r"\caption{Failure-class shares, held-out vs partner cells (episodes pooled within cell type). S success; G object never lifted; W released on a non-instructed receptacle; O released on no receptacle; H still held at the end; X other.}",
         r"\label{tab:xb-classes}", r"\begin{tabular}{ll" + "c" * 6 + "c" * 6 + "}", r"\toprule",
         r" & & \multicolumn{6}{c}{Held-out} & \multicolumn{6}{c}{Partner} \\", r"\cmidrule(lr){3-8}\cmidrule(lr){9-14}",
         "Benchmark & Model & " + " & ".join(CLASSES) + " & " + " & ".join(CLASSES) + r" \\", r"\midrule"]
    seen = set(); first = True
    for bk, bn in BENCH:
        keys = [k for k in K if k.split("/", 1)[0] == bk]
        if not keys:
            continue
        if not first:
            L.append(r"\midrule")
        first = False
        for i, k in enumerate(keys):
            mk = k.split("/", 1)[1] if "/" in k else k
            row = []
            for ct in ("heldout", "partner"):
                sh = get(K[k], ct, "shares")
                n = sum(get(K[k], ct, "counts").values()) if isinstance(get(K[k], ct, "counts"), dict) else 0
                for c in CLASSES:
                    row.append(num(sh.get(c, 0.0)) if isinstance(sh, dict) and n > 0 else NA)
            L.append(" & ".join([bn if i == 0 else "", MODEL.get(mk, esc(mk))] + row) + r" \\")
            seen.add(k)
    for k in K:
        if k not in seen:
            L.append(f"% unplaced classes key: {esc(k)}")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    return L


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--xb", default=ROOT + "/results/bench/xb")
    ap.add_argument("--out", default=ROOT + "/paper/icml2027/parts/xb_tables.tex")
    a = ap.parse_args()
    R = json.load(open(os.path.join(a.xb, "read_main.json"), encoding="utf-8"))
    cp = os.path.join(a.xb, "classes.json")
    K = json.load(open(cp, encoding="utf-8")) if os.path.exists(cp) else None
    out = ["% Generated by experiments/xb_tex.py from read_main.json" + (" + classes.json" if K else " (no classes.json)") + "; do not edit.",
           "% Requires \\usepackage{booktabs}."]
    if R.get("prereg_sha256"):
        out.append("% prereg sha256 " + R["prereg_sha256"])
    out += [""] + table_models(R) + [""] + table_tests(R)
    if K:
        out += [""] + table_classes(K)
    else:
        out += ["", "% classes.json absent: failure-class table omitted."]
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as fh:
        fh.write("\n".join(out) + "\n")
    print("wrote", a.out)


if __name__ == "__main__":
    main()
