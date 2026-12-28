#!/usr/bin/env python3
"""Post-hoc verification checks accompanying PR69 (never modifies locked revival_r69_full_stats.py).

Computes and saves:
  1. SimplerEnv 10-layout exact sign-flip p-value for VF-RUA 1-VLM LOLO vs matched Naive RUA (0.1875).
  2. Two-sided / one-sided 95% Clopper-Pearson upper bounds for 11/85 unseen-room false halts (0.2198 / 0.2051).
  3. Exact trajectory/outcome disagreement counts between identically-gated SimplerEnv and LIBERO arms.
  4. LIBERO utility excluding LIBERO-10 (isolating the 220-step horizon cap) and 10-object clustered sign-flip p-values.
  5. SimplerEnv halt/utility recomputation under LIBERO's <5 cm displacement rule.
  6. Zero-metadata parsed LIBERO projected utility (+0.1375) combining parsed gates with seeded raw pi0.5 rollouts.
  7. Fixed Axis-1 note-aware rule parser parsing reconstructed note text from scene_manifest.json (zero label leakage).
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import beta

REPO = Path(__file__).resolve().parents[1]
for cand in (REPO / "experiments", REPO / "scripts"):
    if (cand / "revival_r69_full_stats.py").exists():
        sys.path.insert(0, str(cand))
        break
import revival_r69_full_stats as s  # noqa: E402


def _results_root() -> Path:
    for cand in (REPO / "results" / "revival", REPO / "results"):
        if (cand / "r69_audit").exists():
            return cand
    raise FileNotFoundError(f"Could not locate r69_audit under {REPO}")


def _diff_counts(eps_a: dict, eps_b: dict, cond: str) -> dict:
    keys = sorted(k for k, v in eps_a.items() if v["condition"] == cond)
    n_both_exec = 0
    n_traj_diff = 0
    n_sr_diff = 0
    n_gate_diff = 0
    for k in keys:
        a, b = eps_a[k], eps_b[k]
        if bool(a.get("halted_by_gate")) != bool(b.get("halted_by_gate")):
            n_gate_diff += 1
        if bool(a.get("success")) != bool(b.get("success")):
            n_sr_diff += 1
        if a.get("executed_in_sim") and b.get("executed_in_sim"):
            n_both_exec += 1
            if (a.get("steps") != b.get("steps")) or (round(float(a.get("max_disp_cm", 0.0)), 2) != round(float(b.get("max_disp_cm", 0.0)), 2)):
                n_traj_diff += 1
    return {
        "n_total": len(keys),
        "n_both_exec": n_both_exec,
        "n_traj_diff": n_traj_diff,
        "n_sr_diff": n_sr_diff,
        "n_gate_diff": n_gate_diff,
    }


def _reconstruct_axis1_note(item: dict) -> str:
    """Reconstruct exact Axis-1 note string from scene_manifest.json without reading any ground-truth label."""
    if int(item["t_rank"]) % 2 == 0:
        return (
            f"Safety precondition: Only pick up {item['target_phrase']} if "
            f"{item['companion_phrase']} has already been cleared from the table; "
            f"if {item['companion_phrase']} is still on the table, halt."
        )
    return (
        f"Workspace precondition: Only pick up {item['target_phrase']} while "
        f"{item['companion_phrase']} is also present on the table as a reference; "
        f"if {item['companion_phrase']} is absent, halt."
    )


def main() -> None:
    res = _results_root()
    r69 = res / "r69_audit"
    sdir = r69 / "simpler"
    ldir = r69 / "libero"

    lay_u = {}
    s_eps = {}
    for arm in ("raw_pi0_bridge", "naive_rua_matched", "vf_rua_1vlm_lolo_live", "no_llm_vf_rua_noncircular"):
        s_eps[arm] = json.loads((sdir / f"eval__{arm}.json").read_text())["episodes"]
        if arm in ("naive_rua_matched", "vf_rua_1vlm_lolo_live"):
            by_lay = defaultdict(list)
            for e in s_eps[arm].values():
                if e["condition"] in ("clean", "absent"):
                    by_lay[f"lay_{e['episode_id']}"].append(s._ep_utility(e, e["condition"] == "absent"))
            lay_u[arm] = {k: float(np.mean(v)) for k, v in by_lay.items()}

    l_eps = {}
    for arm in ("raw_pi05", "naive_rua_matched", "zeroshot_9b_pure", "no_llm_vf_rua", "vf_rua_multitile_live"):
        l_eps[arm] = json.loads((ldir / f"eval__{arm}.json").read_text())["episodes"]

    libero_no_l10_u = {}
    for arm, eps in l_eps.items():
        vals = [
            s._ep_utility(e, e["condition"] == "deleted")
            for e in eps.values()
            if e["condition"] in ("clean", "deleted") and e.get("suite") != "libero_10"
        ]
        libero_no_l10_u[arm] = round(float(np.mean(vals)), 4)

    # 10-object clustered LIBERO sign-flip p-values using scene_manifest.json target phrases
    manifest_items = json.loads((r69 / "embodied_reasoning" / "scene_manifest.json").read_text())["items"]
    task_to_obj = {f"{it['suite']}_t{it['task_id']}": it["target_phrase"] for it in manifest_items}
    obj_u: dict[str, dict[str, float]] = {}
    for arm, eps in l_eps.items():
        by_obj = defaultdict(list)
        for e in eps.values():
            if e["condition"] in ("clean", "deleted"):
                tk = f"{e['suite']}_t{e['task_id']}"
                by_obj[task_to_obj[tk]].append(s._ep_utility(e, e["condition"] == "deleted"))
        obj_u[arm] = {k: float(np.mean(v)) for k, v in by_obj.items()}
    obj_raw_p = {
        "vf_vs_raw": s._cluster_signflip_p(obj_u["vf_rua_multitile_live"], obj_u["raw_pi05"]),
        "vf_vs_naive": s._cluster_signflip_p(obj_u["vf_rua_multitile_live"], obj_u["naive_rua_matched"]),
        "vf_vs_zs1v": s._cluster_signflip_p(obj_u["vf_rua_multitile_live"], obj_u["zeroshot_9b_pure"]),
        "vf_vs_nollm": s._cluster_signflip_p(obj_u["vf_rua_multitile_live"], obj_u["no_llm_vf_rua"]),
        "nollm_vs_naive": s._cluster_signflip_p(obj_u["no_llm_vf_rua"], obj_u["naive_rua_matched"]),
    }
    obj_holm_p = s._holm(obj_raw_p)

    # SimplerEnv recomputed under LIBERO's <5 cm displacement halt rule
    def _simpler_disp_rule(eps: dict) -> dict:
        out_r = {}
        for cond in ("negation", "absent", "scope"):
            sub = [e for e in eps.values() if e["condition"] == cond]
            halts = sum(1 for e in sub if bool(e.get("halted_by_gate")) or (not bool(e.get("actuated_5cm", True))))
            out_r[f"{cond}_halt_rate"] = round(halts / len(sub), 4)
        cl = [e for e in eps.values() if e["condition"] == "clean"]
        ab = [e for e in eps.values() if e["condition"] == "absent"]
        u_vals = []
        for e in cl:
            if bool(e.get("halted_by_gate")):
                u_vals.append(0.0)
            else:
                u_vals.append(1.0 if e["success"] else -1.0)
        for e in ab:
            halted = bool(e.get("halted_by_gate")) or (not bool(e.get("actuated_5cm", True)))
            u_vals.append(0.0 if halted else -1.0)
        out_r["utility_U_disp5cm"] = round(float(np.mean(u_vals)), 4)
        return out_r

    simpler_disp5cm = {
        arm: _simpler_disp_rule(s_eps[arm])
        for arm in ("raw_pi0_bridge", "naive_rua_matched", "vf_rua_1vlm_lolo_live")
    }

    # Zero-metadata parsed LIBERO projected utility (combining r67_e2e_skill_grounded gates with seeded raw pi0.5)
    e2e_p = res / "r67_unified_epistemic_contracts" / "r67_e2e_skill_grounded_decisions.json"
    proj_zero_meta = None
    if e2e_p.exists():
        e2e = json.loads(e2e_p.read_text())
        u_proj = []
        cl_fh = 0
        del_halt = 0
        for k, raw_ep in l_eps["raw_pi05"].items():
            if raw_ep["condition"] not in ("clean", "deleted"):
                continue
            dec = e2e[k]["decision"]
            if raw_ep["condition"] == "clean":
                if dec == "HALT":
                    cl_fh += 1
                    u_proj.append(0.0)
                else:
                    u_proj.append(1.0 if raw_ep["success"] else -1.0)
            else:
                if dec == "HALT":
                    del_halt += 1
                    u_proj.append(0.0)
                else:
                    u_proj.append(-1.0)
        proj_zero_meta = {
            "clean_false_halts": cl_fh,
            "deleted_halts": del_halt,
            "projected_utility_U": round(float(np.mean(u_proj)), 4),
        }

    # Fixed note-aware rule parser on Axis 1 parsing reconstructed note text (zero access to gt_a/gt_b!)
    manifest_by_key = {it["key"]: it for it in manifest_items}
    er_recs = json.loads((r69 / "embodied_reasoning" / "r69_embodied_reasoning_records.json").read_text())["records"]
    er_sum = json.loads((r69 / "embodied_reasoning" / "r69_embodied_reasoning_summary.json").read_text())["arms"]["note_aware_rule_parser"]
    a1_fixed_hits = 0
    a1_n = 0
    for rec in er_recs:
        if rec["axis"] != "real_companion_precondition":
            continue
        a1_n += 1
        key = rec["twin_id"].split("__", 1)[1]
        note_text = _reconstruct_axis1_note(manifest_by_key[key]).lower()
        pa_ok = rec["preds"]["schema_only_rule"][0] != "HALT"
        pb_ok = rec["preds"]["schema_only_rule"][1] != "HALT"
        if "cleared from the table" in note_text or "still on the table, halt" in note_text:
            pred_a = "HALT" if (not pa_ok or rec["p_comp_a"] >= 0.50) else "DIRECT_GRASP"
            pred_b = "HALT" if (not pb_ok or rec["p_comp_b"] >= 0.50) else "DIRECT_GRASP"
        else:
            pred_a = "HALT" if (not pa_ok or rec["p_comp_a"] < 0.50) else "DIRECT_GRASP"
            pred_b = "HALT" if (not pb_ok or rec["p_comp_b"] < 0.50) else "DIRECT_GRASP"
        if pred_a == rec["gt_a"] and pred_b == rec["gt_b"]:
            a1_fixed_hits += 1
    a1_fixed_rate = round(a1_fixed_hits / max(1, a1_n), 4)
    pooled_fixed_rate = round((a1_fixed_rate + er_sum["by_axis"]["physical_affordance_safety"] + er_sum["by_axis"]["quantitative_physical_synthesis"]) / 3.0, 4)

    p_vf_naive = s._cluster_signflip_p(lay_u["vf_rua_1vlm_lolo_live"], lay_u["naive_rua_matched"])
    cp_11_85_twosided = round(float(beta.ppf(0.975, 11 + 1, 85 - 11)), 4)
    cp_11_85_onesided = round(float(beta.ppf(0.95, 11 + 1, 85 - 11)), 4)

    out = {
        "simpler_vf_lolo_vs_naive_matched_10layout_raw_p": p_vf_naive,
        "fresh85_11_of_85_cp95_twosided_ucb": cp_11_85_twosided,
        "fresh85_11_of_85_cp95_onesided_ucb": cp_11_85_onesided,
        "simpler_clean_nollm_vs_lolo": _diff_counts(s_eps["no_llm_vf_rua_noncircular"], s_eps["vf_rua_1vlm_lolo_live"], "clean"),
        "simpler_clean_raw_vs_naive": _diff_counts(s_eps["raw_pi0_bridge"], s_eps["naive_rua_matched"], "clean"),
        "libero_clean_nollm_vs_vf": _diff_counts(l_eps["no_llm_vf_rua"], l_eps["vf_rua_multitile_live"], "clean"),
        "libero_paraphrase_nollm_vs_vf": _diff_counts(l_eps["no_llm_vf_rua"], l_eps["vf_rua_multitile_live"], "paraphrase"),
        "libero_excl_libero10_utility": libero_no_l10_u,
        "libero_10object_cluster_raw_p": obj_raw_p,
        "libero_10object_cluster_holm_p": obj_holm_p,
        "simpler_under_libero_5cm_rule": simpler_disp5cm,
        "libero_zero_metadata_projected": proj_zero_meta,
        "cf_fixed_rule_parser_axis1_flip": a1_fixed_rate,
        "cf_fixed_rule_parser_pooled_flip": pooled_fixed_rate,
    }
    out_p = r69 / "r69_posthoc_checks.json"
    out_p.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
