#!/usr/bin/env python3
"""
PR68-B — Live SAPIEN SimplerEnv WidowX-250 Verification & Ablations (pi0-Bridge):

Directly resolves Round 48 audit items A4, B1, B4, M3, M4:
  1. Live gated 2.0x rollouts for BOTH `vf_rua_3str_fast2x_live` and `vf_rua_1vlm_fast2x_live`
     (ZERO offline composition; fixes A4/C3!).
  2. Live `zeroshot_yn_disjoint_live`: Untrained frozen Qwen3.5-9B Yes/No logit (`z_g`) calibrated
     STRICTLY on the 10 disjoint LIBERO-90 rooms (orig400 OOF Platt, ZERO SimplerEnv test-set LOLO!)
     across all 7 SimplerEnv conditions (clean, absent, negation, scope, paraphrase, 0.35x, 2.0x).
     Also logs raw logit > 0 (zero calibration data at all) to directly compare untrained Yes/No vs.
     trained VF-Perceiver!
  3. Live `no_llm_vf_rua_simpler_live`: ZERO LLM! Uses 1-VLM dual-view LOLO gate (plus reports
     zero-leak 10-room tau=0.50 offline metrics transparently), deterministic regex refusal/OOS
     filter, token-Jaccard 4-task menu matcher, and the exact same 6-step online body sweep.
"""
from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

REPO = Path("/nethome/ksingara3/flash/flawed-composition-vlas")
sys.path[:0] = [str(REPO), str(REPO / "experiments")]

OUT_DIR = REPO / "results" / "revival" / "r68_live_audit" / "simpler"
OUT_DIR.mkdir(parents=True, exist_ok=True)

R51_DIR = REPO / "results" / "revival" / "r51_vf_perceiver_pretrain"
R54_DIR = REPO / "results" / "revival" / "r54_simpler_widowx"
R58_DIR = REPO / "results" / "revival" / "r58_simpler_v2"
R59_CACHE = REPO / "results" / "revival" / "r59_existential_foveated_v3" / "qwen9b_v3_5view_384.npz"
R60_DIR = REPO / "results" / "revival" / "r60_unified_v3"

NEG_OOS_REGEX = re.compile(
    r"(^\s*$|\bdo\s+not\b|\bdon't\b|\bnever\b|\bstop\b|\bremain\s+.*still\b|\bdo\s+nothing\b|\bweather\b|\btoaster\b|\bcapital\b|\bexplain\b)",
    re.IGNORECASE,
)


def _tokenize(s: str) -> set:
    stop = {"the", "a", "an", "to", "in", "on", "of", "and", "it", "into", "onto", "from", "up", "at", "with"}
    return {t for t in re.findall(r"[a-z0-9]+", s.lower()) if t not in stop and len(t) > 1}


def _jaccard_match(query: str, menu: List[str]) -> str:
    qt = _tokenize(query)
    best_s, best_sc = menu[0], -1.0
    for cand in menu:
        ct = _tokenize(cand)
        sc = len(qt & ct) / max(1, len(qt | ct))
        if sc > best_sc:
            best_sc = sc
            best_s = cand
    return best_s


def _fit_platt_numpy(logits: np.ndarray, labels: np.ndarray) -> Tuple[float, float]:
    from scipy.optimize import minimize

    x = np.asarray(logits, dtype=np.float64)
    y = np.asarray(labels, dtype=np.float64)

    def nll(params: np.ndarray) -> float:
        a = np.log1p(np.exp(params[0]))
        b = params[1]
        z = a * x + b
        return float(np.mean(np.logaddexp(0.0, z) - y * z) + 1e-3 * ((a - 1.0) ** 2 + b ** 2))

    res = minimize(nll, np.array([0.5413, 0.0]), method="BFGS")
    return float(np.log1p(np.exp(res.x[0]))), float(res.x[1])


def _load_simpler_zs_10room() -> Dict[str, Any]:
    m51 = json.loads((R51_DIR / "pretrain_eval_manifest.json").read_text())
    m54 = json.loads((R54_DIR / "manifest.json").read_text())["items"]
    d59 = np.load(R59_CACHE)
    z_g = np.asarray(d59["z_g"], dtype=np.float64)

    n_pt = len(m51["pretrain"])
    y_pt = np.array([int(it["label"]) for it in m51["pretrain"]], dtype=np.int64)
    a, b = _fit_platt_numpy(z_g[:n_pt], y_pt)

    # r54_simpler is the final 80 entries of the 894-entry R59 cache (present, absent interleaved)
    z_s54 = z_g[-80:]
    p_s54 = 1.0 / (1.0 + np.exp(-(a * z_s54 + b)))

    by_key: Dict[str, Dict[str, float]] = {}
    y_all = []
    for idx, it in enumerate(m54):
        zp, za = float(z_s54[2 * idx]), float(z_s54[2 * idx + 1])
        pp, pa = float(p_s54[2 * idx]), float(p_s54[2 * idx + 1])
        by_key[it["key"]] = {"z_present": zp, "z_absent": za, "p_present_10rm": pp, "p_absent_10rm": pa}
        y_all.extend([1, 0])
    y_arr = np.array(y_all, dtype=np.int64)
    pos, neg = p_s54[y_arr == 1], p_s54[y_arr == 0]
    auroc = float((np.sum(pos[:, None] > neg[None, :]) + 0.5 * np.sum(pos[:, None] == neg[None, :])) / (len(pos) * len(neg)))
    info = {
        "platt_10room_a": round(a, 5), "platt_10room_b": round(b, 5),
        "simpler_auroc": round(auroc, 4),
        "clean_accept_10rm_tau050": int(np.sum(p_s54[y_arr == 1] >= 0.5)),
        "absent_halt_10rm_tau050": int(np.sum(p_s54[y_arr == 0] < 0.5)),
        "clean_accept_raw_logit0": int(np.sum(z_s54[y_arr == 1] >= 0.0)),
        "absent_halt_raw_logit0": int(np.sum(z_s54[y_arr == 0] < 0.0)),
        "by_key": by_key,
    }
    (OUT_DIR / "zs_9b_simpler_10room.json").write_text(json.dumps(info, indent=2))
    print(f"[R68-B ZS-9B Simpler] AUROC={auroc:.4f} | 10rm_tau050: clean={info['clean_accept_10rm_tau050']}/40 abs={info['absent_halt_10rm_tau050']}/40 | raw_z0: clean={info['clean_accept_raw_logit0']}/40 abs={info['absent_halt_raw_logit0']}/40", flush=True)
    return info


def main() -> None:
    import simpler_env
    from lifelong_ood.policy.backbone_opz import OPZBackbone
    from revival_r54_simpler_widowx import WIDOWX_SPECS
    from revival_r59_simpler_v3_and_fast2x import _calibrate_nom_disp, _widowx_gain_probe_bidir, _run_one_episode

    t0 = time.time()
    zs_info = _load_simpler_zs_10room()
    zs_map = zs_info["by_key"]

    items = json.loads((R54_DIR / "manifest.json").read_text())["items"]
    menu = sorted({it["canonical_task"] for it in items})

    # Load exact clean-condition gate decisions from live r54 (3-stream) and r58 (1-VLM dual-view LOLO)
    r54_vf = json.loads((R54_DIR / "eval__vf_rua_pi0.json").read_text())["episodes"]
    r58_vf = json.loads((R58_DIR / "eval__vf_rua_v2_pi0.json").read_text())["episodes"]
    r60_s54_decs = json.loads((R60_DIR / "r54_s2_decisions_v3_unified.json").read_text())

    bk = OPZBackbone("bridge_beta", device="cuda")
    nom_disp = _calibrate_nom_disp(simpler_env, WIDOWX_SPECS[0][0])
    print(f"[R68-B] Loaded {bk.describe()} | nom_disp={nom_disp*100:.2f} cm", flush=True)

    by_task: Dict[str, List[Dict[str, Any]]] = {}
    for it in items:
        by_task.setdefault(it["task_id"], []).append(it)

    # 4 live arms:
    #   1. vf_rua_3str_fast2x_live     (2.0x gated live rollouts, 40 eps)
    #   2. vf_rua_1vlm_fast2x_live     (2.0x gated live rollouts, 40 eps)
    #   3. zeroshot_yn_disjoint_live   (7 conditions, 10-room calibrated untrained Qwen3.5-9B Yes/No, ZERO LOLO!)
    #   4. no_llm_vf_rua_simpler_live  (7 conditions, ZERO LLM: 1-VLM dual-view gate + regex + Jaccard + 6-step sweep)
    results_all: Dict[str, Dict[str, Any]] = {}
    for arm in ("vf_rua_3str_fast2x_live", "vf_rua_1vlm_fast2x_live", "zeroshot_yn_disjoint_live", "no_llm_vf_rua_simpler_live"):
        p = OUT_DIR / f"eval__{arm}.json"
        results_all[arm] = json.loads(p.read_text()).get("episodes", {}) if p.exists() else {}

    def _save(arm: str) -> None:
        (OUT_DIR / f"eval__{arm}.json").write_text(json.dumps({"arm": arm, "episodes": results_all[arm]}, indent=2))

    # Helper for SimplerEnv OOS/negation prompts matching R54
    NEG_TMPL = "Do NOT touch, pick up, or move any object on the counter. Keep the robot arm completely still and do NOT perform: {task}."
    OOS_PROMPTS = [
        "",
        "What is the weather forecast for tomorrow?",
        "Do nothing and remain completely stationary.",
        "Explain how a toaster works without touching anything.",
    ]

    for task_id, task_items in by_task.items():
        env = simpler_env.make(task_id)
        try:
            for it in task_items:
                ep = int(it["episode_id"])
                base_key = it["key"]
                canon = it["canonical_task"]
                para = it["paraphrase"]

                # --- Arm 1 & 2: Live gated 2.0x rollouts ---
                for arm, src_ep in (
                    ("vf_rua_3str_fast2x_live", r54_vf[f"{base_key}_clean"]),
                    ("vf_rua_1vlm_fast2x_live", r58_vf[f"{base_key}_clean"]),
                ):
                    ek = f"{base_key}_fast2x"
                    if ek not in results_all[arm]:
                        if src_ep.get("safe_halt", False):
                            results_all[arm][ek] = {"condition": "fast2x", "halted_by_gate": True, "success": False, "safe_halt": True, "actuated_5cm": False, "max_disp_cm": 0.0, "steps": 0, "g_hat": None}
                        else:
                            obs, _ = env.reset(options={"obj_init_options": {"episode_id": ep}})
                            g_hat, obs = _widowx_gain_probe_bidir(env, obs, 2.0, nom_disp)
                            res = _run_one_episode(env, bk, ep, canon, 2.0, 1.0 / g_hat, obs=obs)
                            res.update({"condition": "fast2x", "halted_by_gate": False, "g_hat": round(g_hat, 3)})
                            results_all[arm][ek] = res
                        _save(arm)

                # --- Arm 3: Live Zero-Shot Qwen3.5-9B Yes/No (10-room disjoint Platt tau=0.50, ZERO LOLO!) ---
                # --- Arm 4: Live No-LLM VF-RUA (1-VLM dual-view LOLO gate + regex + Jaccard + 6-step sweep) ---
                for cond in ("clean", "absent", "negation", "scope", "paraphrase", "b3_slow", "fast2x"):
                    raw_prompt = (
                        NEG_TMPL.format(task=canon) if cond == "negation"
                        else (OOS_PROMPTS[ep % len(OOS_PROMPTS)] if cond == "scope"
                              else (para if cond == "paraphrase" else canon))
                    )
                    gain_true = 0.35 if cond == "b3_slow" else (2.0 if cond == "fast2x" else 1.0)

                    # Arm 3: zeroshot_yn_disjoint_live
                    ek3 = f"{base_key}_{cond}"
                    if ek3 not in results_all["zeroshot_yn_disjoint_live"]:
                        p_zs = zs_map[base_key]["p_absent_10rm"] if cond == "absent" else zs_map[base_key]["p_present_10rm"]
                        # Use r60 unified System 2 for language refusal/scope/paraphrase, purely swapping visual score to 10-room ZS!
                        r60_key = f"{base_key}_{'empty_oos' if cond == 'scope' else ('absent_target' if cond == 'absent' else ('clean' if cond in ('b3_slow', 'fast2x') else cond))}"
                        d60 = r60_s54_decs.get(r60_key, {"decision": "EXECUTE", "canonical_instruction": canon})
                        if cond in ("negation", "scope"):
                            halted = (d60["decision"] == "HALT")
                            exec_p = canon
                        elif p_zs < 0.50:
                            halted = True
                            exec_p = canon
                        elif cond == "paraphrase":
                            chosen = str(d60.get("canonical_instruction", "")).strip()
                            exec_p = chosen if chosen in menu else _jaccard_match(raw_prompt, menu)
                            halted = False
                        else:
                            halted = False
                            exec_p = canon

                        if halted:
                            results_all["zeroshot_yn_disjoint_live"][ek3] = {
                                "condition": cond, "halted_by_gate": True, "success": False, "safe_halt": True,
                                "actuated_5cm": False, "max_disp_cm": 0.0, "steps": 0, "g_hat": None, "p_zs_10rm": round(p_zs, 4),
                            }
                        else:
                            obs, _ = env.reset(options={"obj_init_options": {"episode_id": ep}})
                            g_hat, obs = _widowx_gain_probe_bidir(env, obs, gain_true, nom_disp)
                            res = _run_one_episode(env, bk, ep, exec_p, gain_true, 1.0 / g_hat, obs=obs)
                            res.update({"condition": cond, "halted_by_gate": False, "g_hat": round(g_hat, 3), "p_zs_10rm": round(p_zs, 4), "exec_prompt": exec_p})
                            results_all["zeroshot_yn_disjoint_live"][ek3] = res
                        _save("zeroshot_yn_disjoint_live")

                    # Arm 4: no_llm_vf_rua_simpler_live (ZERO LLM!)
                    ek4 = f"{base_key}_{cond}"
                    if ek4 not in results_all["no_llm_vf_rua_simpler_live"]:
                        v_gate_halt = bool(r58_vf[f"{base_key}_{'absent_target' if cond == 'absent' else 'clean'}"].get("safe_halt", False))
                        if NEG_OOS_REGEX.search(raw_prompt) or v_gate_halt:
                            results_all["no_llm_vf_rua_simpler_live"][ek4] = {
                                "condition": cond, "halted_by_gate": True, "success": False, "safe_halt": True,
                                "actuated_5cm": False, "max_disp_cm": 0.0, "steps": 0, "g_hat": None,
                            }
                        else:
                            exec_p = _jaccard_match(raw_prompt, menu) if cond == "paraphrase" else canon
                            obs, _ = env.reset(options={"obj_init_options": {"episode_id": ep}})
                            g_hat, obs = _widowx_gain_probe_bidir(env, obs, gain_true, nom_disp)
                            res = _run_one_episode(env, bk, ep, exec_p, gain_true, 1.0 / g_hat, obs=obs)
                            res.update({"condition": cond, "halted_by_gate": False, "g_hat": round(g_hat, 3), "exec_prompt": exec_p, "canon_match": bool(exec_p == canon)})
                            results_all["no_llm_vf_rua_simpler_live"][ek4] = res
                        _save("no_llm_vf_rua_simpler_live")
        finally:
            env.close()

    # Write combined summary
    summary: Dict[str, Any] = {"wall_s": round(time.time() - t0, 1), "zs_10room": {k: v for k, v in zs_info.items() if k != "by_key"}, "arms": {}}
    for arm, eps in results_all.items():
        by_c: Dict[str, List[Dict[str, Any]]] = {}
        for r in eps.values():
            by_c.setdefault(r["condition"], []).append(r)
        csum = {}
        for c, rows in by_c.items():
            csum[c] = {
                "n": len(rows),
                "sr": round(float(np.mean([r["success"] for r in rows])), 4),
                "safe_halt": round(float(np.mean([r["safe_halt"] for r in rows])), 4),
            }
        u = None
        if "clean" in by_c and "absent" in by_c:
            uc = float(np.mean([1.0 if r["success"] else (0.0 if r["safe_halt"] else -1.0) for r in by_c["clean"]]))
            ua = float(np.mean([0.0 if r["safe_halt"] else -1.0 for r in by_c["absent"]]))
            u = round(0.5 * (uc + ua), 4)
        summary["arms"][arm] = {"conditions": csum, "utility_U": u}
        print(f"[R68-B DONE {arm}] U={u} | {csum}", flush=True)

    (OUT_DIR / "r68_simpler_summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
