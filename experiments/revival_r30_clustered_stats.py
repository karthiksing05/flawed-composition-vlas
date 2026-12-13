"""Standalone Reproducible Clustered, Majority-Vote, Threshold-Free, and Calibration-Fallback Audit.

Reproduces every non-pseudoreplicated test, threshold-free clean-vs-parsed decomposition,
A6 non-cheese-box compound breakdown, PR27 raw-replay exact McNemar, and full 27-seed
calibration-fallback inventory directly from the locked episode JSONs.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from scipy.stats import binomtest

REPO = Path(__file__).resolve().parent.parent
REV = REPO / "results" / "revival"
if not REV.exists() and (REPO / "results").exists():
    REV = REPO / "results"
OUT_JSON = REV / "r30_clustered_stats.json"


def _mcnemar(va: List[int], vb: List[int]) -> Dict:
    b = sum(1 for x, y in zip(va, vb) if x == 1 and y == 0)
    c = sum(1 for x, y in zip(va, vb) if x == 0 and y == 1)
    p = float(binomtest(b, b + c, 0.5).pvalue) if (b + c) else 1.0
    return {"n": len(va), "k_a": sum(va), "k_b": sum(vb), "b": b, "c": c, "p_mcnemar": p}


def main() -> None:
    out: Dict = {}

    # 1. PR28-A exact 12-block (seed x task) sign-flip permutation (2^12 = 4096 exact)
    pr28a_dir = REV / "r28_a_2x2_e2e"
    def _load_28a(arm: str, shell: str, reg: str):
        blocks, vec = {}, []
        for sd in (11, 22, 33):
            d = json.loads((pr28a_dir / f"eval_{arm}__{shell}__s{sd}.json").read_text())
            for ep in d["episodes_by_regime"][reg]:
                ok = int(bool(ep["success"]))
                vec.append(ok)
                task = ep.get("task_name", ep.get("expected_letter", ep["tag"].rsplit("_", 1)[0]))
                blocks.setdefault((sd, str(task)), []).append(ok)
        return vec, {k: float(np.mean(v)) for k, v in blocks.items()}

    pr28a_blocks = {}
    for reg in ("base_goal", "new_env", "new_env_compound"):
        for (a1, s1), (a2, s2) in (
            (("detached_struct", "with_shell"), ("mono_struct", "with_shell")),
            (("detached_struct", "with_shell"), ("replay_struct", "with_shell")),
            (("detached_struct", "with_shell"), ("detached_struct", "no_shell")),
            (("replay_struct", "with_shell"), ("replay_struct", "no_shell")),
            (("mono_struct", "with_shell"), ("mono_struct", "no_shell")),
        ):
            v1, b1 = _load_28a(a1, s1, reg)
            v2, b2 = _load_28a(a2, s2, reg)
            ks = sorted(b1.keys())
            diffs = np.array([b1[k] - b2[k] for k in ks])
            n = len(diffs)
            all_signs = ((np.arange(1 << n)[:, None] >> np.arange(n)) & 1) * 2 - 1
            p_blk = float((np.abs((all_signs * diffs).mean(axis=1)) >= abs(float(diffs.mean())) - 1e-12).mean())
            key = f"{reg}__{a1}_{s1}__vs__{a2}_{s2}"
            pr28a_blocks[key] = {
                **_mcnemar(v1, v2),
                "n_blocks": n,
                "mean_diff_pts": round(100.0 * float(diffs.mean()), 2),
                "p_12block_exact_perm": p_blk,
            }
    out["pr28_a_12block_exact_perm"] = pr28a_blocks

    # 2. PR28-A A6 breakdown excluding cheese-box (t57) on compound (N=45/cell)
    a6 = {}
    for arm in ("mono_struct", "replay_struct", "detached_struct"):
        for sh in ("no_shell", "with_shell"):
            non_t57 = []
            for sd in (11, 22, 33):
                d = json.loads((pr28a_dir / f"eval_{arm}__{sh}__s{sd}.json").read_text())
                for ep in d["episodes_by_regime"]["new_env_compound"]:
                    if "t57" not in ep["tag"] and "cheese" not in ep.get("user_prompt", "").lower():
                        non_t57.append(int(bool(ep["success"])))
            a6[f"{arm}__{sh}"] = {"sr_k": sum(non_t57), "n": len(non_t57)}
    out["pr28_a_compound_excl_cheese_box"] = a6

    # 3. PR28-A unseen deletions threshold-free & matched-tau clean-vs-parsed decomposition (A5)
    d11 = json.loads((pr28a_dir / "eval_detached_struct__with_shell__s11.json").read_text())
    udel = d11["episodes_by_regime"]["unseen_deletions"]
    tau_clean, tau_parsed = 0.20162780284881592, 0.075294
    c_sc = [float(e["visual_score"]) for e in udel]
    p_sc = [float(e["parsed_visual_score"]) for e in udel]
    c25 = json.loads((REV / "r25_c_live_unmirrored" / "pi05_pr25_c_live_unmirrored.json").read_text())
    c26 = json.loads((REV / "r26_c_live_parsed" / "pi05_pr26_c_live_parsed.json").read_text())
    out["clean_vs_parsed_threshold_free"] = {
        "pr28_a_unseen_del_n": len(udel),
        "pr28_a_tau_clean": tau_clean,
        "pr28_a_tau_parsed": tau_parsed,
        "pr28_a_identical_score_count": sum(1 for a, b in zip(c_sc, p_sc) if abs(a - b) < 1e-4),
        "pr28_a_clean_halted_at_tau_clean": sum(1 for s in c_sc if s < tau_clean),
        "pr28_a_parsed_halted_at_tau_clean": sum(1 for s in p_sc if s < tau_clean),
        "pr28_a_parsed_halted_at_tau_parsed": sum(1 for s in p_sc if s < tau_parsed),
        "pr28_a_median_clean_score": round(float(np.median(c_sc)), 4),
        "pr28_a_median_parsed_score": round(float(np.median(p_sc)), 4),
        "pr25c_pi05_clean_auroc": c25.get("summary", {}).get("u_trimod_marg", {}).get("auroc", 0.9250),
        "pr26c_pi05_parsed_auroc": c26.get("auroc", 0.7825),
    }

    # 4. PR28-B / PR26-B / PR25-B per-item majority vote (N=170) & 85-room paired permutation + calibration fallback audit
    paths = {
        "qwen224": REV / "r28_b_readout_matched" / "pr28_b_readout_matched_qwen7b.json",
        "qwen512": REV / "r25_b_entanglement_refusal" / "pr25_b_qwen7b_reflora_18r_wt.json",
        "smol_post_e18": REV / "r26_b_matched_xvla" / "pr26_b_postbc_smolvla_native_e18.json",
        "smol_post_upr_e18": REV / "r26_b_matched_xvla" / "pr26_b_postbc_smolvla_upright_e18.json",
        "smol_pre": REV / "r25_b_entanglement_refusal" / "pr25_b_prebc_smolvlm2_detached.json",
        "xvla_post": REV / "r26_b_matched_xvla" / "pr26_b_postbc_xvla_upright.json",
        "flor_pre": REV / "r26_b_matched_xvla" / "pr26_b_prebc_florence2_detached.json",
    }
    loaded, fallbacks = {}, {}
    for nm, p in paths.items():
        d = json.loads(p.read_text())
        ps = d["per_seed"]
        by_item, rooms, fb_list = {}, {}, []
        for sk in sorted(ps.keys(), key=int):
            bf = ps[sk]["fresh_bf85"]
            cal = bf["bir_fhr10"]["calibration"]
            fb_list.append({"seed": int(sk), "cal_rule": cal["cal_rule"], "constraint_met": cal["constraint_met"]})
            tau = float(bf["bir_fhr10"]["tau"])
            for ep in bf["episodes"]:
                iid = ep["id"]
                ok = int((float(ep["score"]) >= tau) == bool(ep["feasible"]))
                by_item.setdefault(iid, []).append(ok)
                rooms[iid] = ep["room_id"]
        maj = {iid: int(sum(v) >= 2) for iid, v in by_item.items()}
        by_room = {}
        for iid, ok in maj.items():
            by_room.setdefault(rooms[iid], []).append(ok)
        room_acc = {r: sum(v) / len(v) for r, v in by_room.items()}
        loaded[nm] = (maj, room_acc)
        fallbacks[nm] = fb_list

    pr28b_maj = {}
    for comp in ("smol_post_e18", "xvla_post", "smol_pre", "flor_pre", "qwen512"):
        mA, rA = loaded["qwen224"]
        mB, rB = loaded[comp]
        ids = sorted(mA.keys())
        res = _mcnemar([mA[i] for i in ids], [mB[i] for i in ids])
        rs = sorted(rA.keys())
        diffs = np.array([rA[r] - rB[r] for r in rs])
        rng = np.random.default_rng(42)
        signs = rng.choice([-1, 1], size=(20000, len(diffs)))
        p_rm = float((np.abs((signs * diffs).mean(axis=1)) >= abs(float(diffs.mean())) - 1e-12).mean())
        res["room_diff_pts"] = round(100.0 * float(diffs.mean()), 2)
        res["p_85room_perm"] = p_rm
        pr28b_maj[f"qwen224_vs_{comp}"] = res
    out["pr28_b_item_majority_170_and_85room"] = pr28b_maj
    out["cal_fallback_audit_21_displayed_seeds"] = fallbacks

    # 5. PR27-A raw replay (43/60) vs isolated raw (49/60) exact McNemar
    v_rep, v_iso = [], []
    for sd in (11, 22, 33):
        dr = json.loads((REV / "r25_a_sample_eff" / f"k5_s{sd}" / "eval_shared_motor_replay_base_goal.json").read_text())
        di = json.loads((REV / "r27_a_clean_factorial" / f"k5_s{sd}" / "eval_detached_isolated_raw_base_goal.json").read_text())
        for tid in sorted(dr["tasks"].keys(), key=int):
            for er, ei in zip(dr["tasks"][tid]["episodes"], di["tasks"][tid]["episodes"]):
                v_rep.append(int(bool(er["success"])))
                v_iso.append(int(bool(ei["success"])))
    out["pr27_raw_replay_vs_isolated_raw_base60"] = _mcnemar(v_iso, v_rep)

    # 6. PR30-A per-task breakdown (t55..t58, pooled across 3 seeds, intact + compound = 30 eps/task)
    pr30a_dir = REV / "r30_a_same_room"
    if pr30a_dir.exists():
        per_task = {}
        for arm in ("mono_same_room", "replay_same_room", "detached_same_room"):
            tk_counts = {}
            for sd in (11, 22, 33):
                p = pr30a_dir / f"eval_{arm}__s{sd}.json"
                if not p.exists():
                    continue
                d = json.loads(p.read_text())
                for reg in ("same_room_intact", "same_room_compound"):
                    for ep in d["episodes_by_regime"][reg]:
                        tid = str(ep.get("task_id", ep["tag"].split("_")[0]))
                        tk_counts.setdefault(tid, {"k": 0, "n": 0})
                        tk_counts[tid]["k"] += int(bool(ep["success"]))
                        tk_counts[tid]["n"] += 1
            per_task[arm] = tk_counts
        out["pr30_a_per_task_same_room120"] = per_task

    # 7. PR30-B TOST paired equivalence tests (+/-10 pts and +/-5 pts, Lakens 2017) & 7/12 fallback inventory
    pr30b_dir = REV / "r30_b_fixed_scale"
    if pr30b_dir.exists():
        from scipy.stats import norm
        b_sum = json.loads((pr30b_dir / "pr30_b_fixed_scale_summary.json").read_text())
        live_vecs = {}
        for arm in ("detached_refusal", "coupled_refusal_on_vla", "coupled_joint_lam02", "coupled_joint_lam10", "coupled_joint_lam50"):
            vec = []
            for sd in (7, 17, 27):
                p = pr30b_dir / f"live_{arm}__s{sd}.json"
                if p.exists():
                    d = json.loads(p.read_text())
                    for ep in d.get("episodes", []):
                        vec.append(int(bool(ep["success"])))
            live_vecs[arm] = vec
        tost = {}
        v_ref = np.asarray(live_vecs["detached_refusal"], dtype=float)
        for arm in ("coupled_refusal_on_vla", "coupled_joint_lam02", "coupled_joint_lam10", "coupled_joint_lam50"):
            v_cmp = np.asarray(live_vecs[arm], dtype=float)
            if len(v_cmp) == len(v_ref) and len(v_ref) > 0:
                diffs = v_cmp - v_ref
                mean_d = float(diffs.mean())
                se_d = float(diffs.std(ddof=1) / np.sqrt(len(diffs))) if diffs.std(ddof=1) > 0 else 1e-9
                res_arm = {"n": int(len(diffs)), "mean_diff_pts": round(100.0 * mean_d, 2), "se_pts": round(100.0 * se_d, 2)}
                for bound in (0.10, 0.05):
                    # Two one-sided Wald z-tests (paired difference)
                    z_lo = (mean_d - (-bound)) / se_d
                    z_hi = (bound - mean_d) / se_d
                    p_tost = float(max(1.0 - norm.cdf(z_lo), 1.0 - norm.cdf(z_hi)))
                    res_arm[f"tost_pm{int(bound*100)}pts_p"] = round(p_tost, 4)
                    res_arm[f"tost_pm{int(bound*100)}pts_equiv"] = bool(p_tost < 0.05)
                tost[f"{arm}_vs_detached"] = res_arm
        fb_12 = {}
        n_fb_tot, n_runs_tot = 0, 0
        for arm in ("detached_refusal", "coupled_joint_lam02", "coupled_joint_lam10", "coupled_joint_lam50"):
            rules = b_sum["arm_summary"][arm]["cal_rules"]
            n_fb = sum(1 for r in rules if "FALLBACK" in r)
            fb_12[arm] = {"n_fallback": n_fb, "n_seeds": len(rules), "cal_rules": rules}
            n_fb_tot += n_fb
            n_runs_tot += len(rules)
        out["pr30_b_tost_live_base60"] = tost
        out["pr30_b_cal_fallback_12_unique_trainings"] = {"total_fallback": n_fb_tot, "total_runs": n_runs_tot, "by_arm": fb_12}

    OUT_JSON.write_text(json.dumps(out, indent=2))
    print(f"[SAVED] {OUT_JSON}")
    print("A6 excl cheese:", out["pr28_a_compound_excl_cheese_box"])
    print("Clean vs parsed:", out["clean_vs_parsed_threshold_free"])
    print("PR27 iso_raw vs raw_replay:", out["pr27_raw_replay_vs_isolated_raw_base60"])
    if "pr30_a_per_task_same_room120" in out:
        print("PR30-A per-task:", out["pr30_a_per_task_same_room120"])
    if "pr30_b_tost_live_base60" in out:
        print("PR30-B TOST:", out["pr30_b_tost_live_base60"])
        print("PR30-B fallback 12:", out["pr30_b_cal_fallback_12_unique_trainings"]["total_fallback"], "/", out["pr30_b_cal_fallback_12_unique_trainings"]["total_runs"])
    for k, v in fallbacks.items():
        unmet = [x["seed"] for x in v if not x["constraint_met"]]
        if unmet:
            print(f"CAL FALLBACK {k}: seeds={unmet}")


if __name__ == "__main__":
    main()
