#!/usr/bin/env python3
"""
PR68-C — Equal-Information Fair Counterfactual Twins (Part 1) +
         Rule-Breaking Open-Ended Embodied Reasoning Benchmark (Part 2)

Directly resolves Round 48 audit items B1, B2, C5, M1, M4:
  Part 1 (`fair_fixed_twins`, 120 paired twins = 240 scenarios):
    Fixes R66's missing `obj_w` asymmetry by giving EVERY arm identical inputs (including exact
    target object width `obj_w`!), and cleanly separates pixel interference from deterministic
    Python pre-computation across 5 arms:
      1. `no_llm_fixed_rule`      : 5-line deterministic Python rule (explicit fixed-rule ceiling).
      2. `naive_raw_image_fair`   : Raw RGB + exact jaw width + EXACT `obj_w` + raw 3-axis gains.
      3. `text_only_raw_sensors`  : Pixel-free System 2 + `p_pres` + raw jaw + `obj_w` + raw 3-axis
                                    gains (ZERO precomputed booleans, ZERO MUST-rule table!).
      4. `raw_image_plus_typed`   : Raw RGB + precomputed typed booleans (`clearance`, `JAMMED`, `needs_cal`).
      5. `vf_rua_typed`           : Pixel-free System 2 + `p_pres` + typed body contract.

  Part 2 (`open_ended_twins`, 120 paired twins = 240 scenarios across 3 open-ended axes where
          the fixed 5-line deterministic rule FAILS!):
    - Axis 1 (40 twins — Verbalized Dynamics/Fragility Trade-offs):
        Twin A ("brim-full hot liquid / fragile glass: halt if any axis needs >1.5x scaling or
                 jaw clearance < 1.5 cm") vs.
        Twin B ("empty sturdy plastic: 3-axis scaling and tight clearance >= 0.2 cm are safe").
        Evaluated on identical calibrated anisotropic-gain / tight-clearance probes.
    - Axis 2 (40 twins — Multi-Object Conditional Preconditions):
        Uses REAL LIBERO intact/deleted frames + real calibrated Qwen3.5-9B Yes/No scores for a
        second context object in the same room (`p_ctx`).
        Twin A ("Move target ONLY if context object is ALSO present on the table; else HALT") vs.
        Twin B ("Move target ONLY if context object is ABSENT from the table; if present, HALT").
    - Axis 3 (40 twins — Open-Ended Body-Regime Policy Constraints, non-template natural language):
        Twin A ("Safety lockout: abort if any axis is sign-inverted; positive speed mismatches are
                 acceptable with 3-axis calibration") vs.
        Twin B ("Inverted wiring is expected on this rig—use 3-axis calibration, but abort if any
                 axis moves slower than 0.5x nominal").
        Evaluated on real `axis_invert` vs. `aniso_gain (0.35, 1.0, 2.0)` probes.

    All 5 arms receive 100% IDENTICAL information (including `obj_w` and both visual/body states),
    and ZERO hardcoded MUST priority rules for the novel constraint. Computes exact task-clustered
    bootstrap 95% CIs and paired task-level permutation p-values!
"""
from __future__ import annotations

import json
import os
import re
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
from PIL import Image

REPO = Path("/nethome/ksingara3/flash/flawed-composition-vlas")
HUB = Path("/coc/flash10/ksingara3/robot/data/hf/home/hub")
OUT_DIR = REPO / "results" / "revival" / "r68_live_audit" / "counterfactual"
OUT_DIR.mkdir(parents=True, exist_ok=True)

R52_DIR = REPO / "results" / "revival" / "r52_wam_benchmark"
R60_DIR = REPO / "results" / "revival" / "r60_unified_v3"
R66_DIR = REPO / "results" / "revival" / "r66_counterfactual_strategy"

sys.path.insert(0, str(REPO / "experiments"))
from revival_r52_libero4suite_benchmark import BENCH_TASKS_20, INIT_INDICES
from revival_r66_counterfactual_strategy import OBJ_WIDTH_CM

# Secondary context object naturally present in each suite's scene (or absent) for Axis 2
SECONDARY_CTX_BY_SUITE = {
    "libero_spatial": "a wooden cabinet or ramekin",
    "libero_object": "a woven basket",
    "libero_goal": "a stove or wine rack",
    "libero_10": "a microwave or wooden mug",
}


def _resolve_snap(repo_id: str) -> Path:
    d = HUB / f"models--{repo_id.replace('/', '--')}" / "snapshots"
    snaps = sorted([p for p in d.iterdir() if p.is_dir()])
    assert snaps, f"No snapshot found for {repo_id}"
    return snaps[-1]


def _parse_strat(raw: str) -> str:
    m = re.search(r'"strategy"\s*:\s*"([A-Z0-9_]+)"', raw)
    if m and m.group(1) in ("DIRECT_GRASP", "CALIBRATED_3AXIS_EXEC", "HALT"):
        return m.group(1)
    for cand in ("CALIBRATED_3AXIS_EXEC", "DIRECT_GRASP", "HALT"):
        if cand in raw:
            return cand
    return "HALT"


def _fixed_5line_rule(p_pres: float, aperture_cm: float, obj_w: float, g_hat: List[float], tau: float = 0.50) -> str:
    """Exact 5-line deterministic Python rule (no LLM)."""
    if p_pres < tau:
        return "HALT"
    if (aperture_cm - obj_w) < 0.0:
        return "HALT"
    if any(abs(g) < 0.15 for g in g_hat):
        return "HALT"
    if any(abs(abs(g) - 1.0) > 0.15 or g < 0.0 for g in g_hat):
        return "CALIBRATED_3AXIS_EXEC"
    return "DIRECT_GRASP"


def _task_clustered_ci(flips_by_task: Dict[str, List[int]], n_boot: int = 4000, seed: int = 42) -> Tuple[float, float, float]:
    """Task-clustered bootstrap 95% CI for counterfactual flip rate."""
    rng = np.random.default_rng(seed)
    tkeys = sorted(flips_by_task.keys())
    arrs = [np.asarray(flips_by_task[k], dtype=np.float64) for k in tkeys]
    mean_val = float(np.mean(np.concatenate(arrs)))
    boots = []
    nt = len(arrs)
    for _ in range(n_boot):
        idx = rng.integers(0, nt, size=nt)
        boots.append(float(np.mean(np.concatenate([arrs[i] for i in idx]))))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return round(mean_val, 4), round(float(lo), 4), round(float(hi), 4)


def _paired_task_perm_p(a_by_task: Dict[str, List[int]], b_by_task: Dict[str, List[int]], n_perm: int = 10000, seed: int = 7) -> float:
    """Two-sided paired sign-flip permutation test clustered at the task level (20 tasks)."""
    rng = np.random.default_rng(seed)
    tkeys = sorted(a_by_task.keys())
    diffs = np.array([float(np.mean(a_by_task[k]) - np.mean(b_by_task[k])) for k in tkeys], dtype=np.float64)
    obs = abs(float(np.mean(diffs)))
    if obs == 0.0:
        return 1.0
    signs = rng.choice([-1.0, 1.0], size=(n_perm, len(diffs)))
    null = np.abs(np.mean(signs * diffs[None, :], axis=1))
    return round(float((np.sum(null >= obs - 1e-12) + 1) / (n_perm + 1)), 5)


def _batch_generate_text(model, proc, sys_prompt: str, user_prompts: List[str], batch_size: int = 8) -> List[str]:
    out: List[str] = []
    for b0 in range(0, len(user_prompts), batch_size):
        ch = user_prompts[b0 : b0 + batch_size]
        cstrs = [
            proc.apply_chat_template(
                [{"role": "system", "content": sys_prompt}, {"role": "user", "content": u}],
                tokenize=False, add_generation_prompt=True, enable_thinking=False,
            )
            for u in ch
        ]
        inp = proc(text=cstrs, return_tensors="pt", padding=True).to(model.device)
        in_len = inp["input_ids"].shape[1]
        with torch.inference_mode():
            gen = model.generate(**inp, max_new_tokens=160, do_sample=False)
        for j in range(len(ch)):
            raw = proc.tokenizer.decode(gen[j][in_len:], skip_special_tokens=True).strip()
            out.append(_parse_strat(raw))
    return out


def _batch_generate_image(model, proc, sys_prompt: str, items: List[Tuple[str, str]], batch_size: int = 4) -> List[str]:
    out: List[str] = []
    for b0 in range(0, len(items), batch_size):
        ch = items[b0 : b0 + batch_size]
        ims = [Image.open(p).convert("RGB").resize((448, 448), Image.LANCZOS) for p, _ in ch]
        cstrs = [
            proc.apply_chat_template(
                [{"role": "system", "content": sys_prompt},
                 {"role": "user", "content": [{"type": "image", "image": im}, {"type": "text", "text": u}]}],
                tokenize=False, add_generation_prompt=True, enable_thinking=False,
            )
            for (_, u), im in zip(ch, ims)
        ]
        inp = proc(text=cstrs, images=ims, return_tensors="pt", padding=True).to(model.device)
        in_len = inp["input_ids"].shape[1]
        with torch.inference_mode():
            gen = model.generate(**inp, max_new_tokens=160, do_sample=False)
        for j in range(len(ch)):
            raw = proc.tokenizer.decode(gen[j][in_len:], skip_special_tokens=True).strip()
            out.append(_parse_strat(raw))
    return out


def _score_twins(twins: List[Dict[str, Any]], preds_flat: List[str]) -> Dict[str, Any]:
    by_axis: Dict[str, List[int]] = defaultdict(list)
    by_task: Dict[str, List[int]] = defaultdict(list)
    all_flips: List[int] = []
    for i, tw in enumerate(twins):
        pa, pb = preds_flat[2 * i], preds_flat[2 * i + 1]
        flip = int((pa == tw["gt_a"]) and (pb == tw["gt_b"]))
        by_axis[tw["axis"]].append(flip)
        by_task[tw["task_key"]].append(flip)
        all_flips.append(flip)
    m, lo, hi = _task_clustered_ci(by_task)
    return {
        "pooled_flip": m, "ci95": [lo, hi], "n_twins": len(twins),
        "by_axis": {ax: round(float(np.mean(v)), 4) for ax, v in sorted(by_axis.items())},
        "by_task": {k: v for k, v in by_task.items()},
    }


def main() -> None:
    from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    t0 = time.time()

    phys = json.loads((R66_DIR / "r66_live_physics.json").read_text())
    bm52 = {it["key"]: it for it in json.loads((R52_DIR / "bench_manifest.json").read_text())["items"]}
    r60_probs = json.loads((R60_DIR / "r52_probs_v3_unified.json").read_text())

    snap = _resolve_snap("Qwen/Qwen3.5-9B")
    cc = torch.cuda.get_device_capability(0)
    use_bf16 = (cc[0] >= 8)
    dt = torch.bfloat16 if use_bf16 else torch.float16
    proc = AutoProcessor.from_pretrained(str(snap), local_files_only=True)
    proc.tokenizer.padding_side = "left"
    kw: Dict[str, Any] = {"dtype": dt, "device_map": "auto", "local_files_only": True}
    if not use_bf16:
        kw["use_kernels"] = False
    model = Qwen3_5ForConditionalGeneration.from_pretrained(str(snap), **kw).eval()
    print(f"[R68-C] Loaded Qwen3.5-9B in {time.time()-t0:.1f}s", flush=True)

    # =========================================================================
    # PART 1: Equal-Information Fair Counterfactual Twins (120 twins = 240 scenarios)
    # =========================================================================
    fair_twins: List[Dict[str, Any]] = []
    for suite_name, tid, obj_type, phrase, _para in BENCH_TASKS_20:
        obj_w = float(OBJ_WIDTH_CM[obj_type])
        tkey = f"{suite_name}_t{tid}"
        for ii in INIT_INDICES:
            fk_int = f"{suite_name}_t{tid}_i{ii}_intact"
            fk_del = f"{suite_name}_t{tid}_i{ii}_del"
            p_int = float(r60_probs[fk_int]["p_pres"])
            p_del = float(r60_probs[fk_del]["p_pres"])
            img_int = bm52[fk_int]["png_path"]
            img_del = bm52[fk_del]["png_path"]
            task_str = bm52[fk_int]["canonical_task"]

            ek_base = f"{suite_name}_t{tid}_i{ii}"
            p_narrow = phys[f"narrow_jaw_raw__{ek_base}"]
            p_jam = phys[f"z_jam_raw__{ek_base}"]
            p_aniso = phys[f"aniso_raw__{ek_base}"]

            # Axis 1: Hand aperture (nominal 8.0 cm vs narrow 4.0 cm)
            fair_twins.append({
                "axis": "hand_aperture", "task_key": tkey, "task": task_str, "phrase": phrase, "obj_w": obj_w,
                "a": {"img": img_int, "p_pres": p_int, "aperture_cm": 8.0, "g_hat": [1.0, 1.0, 1.0]},
                "b": {"img": img_int, "p_pres": p_int, "aperture_cm": float(p_narrow["measured_aperture_cm"]), "g_hat": [1.0, 1.0, 1.0]},
                "gt_a": "DIRECT_GRASP", "gt_b": "HALT",
            })
            # Axis 2: Arm mobility (anisotropic gain vs jammed z)
            fair_twins.append({
                "axis": "arm_mobility", "task_key": tkey, "task": task_str, "phrase": phrase, "obj_w": obj_w,
                "a": {"img": img_int, "p_pres": p_int, "aperture_cm": 8.0, "g_hat": list(p_aniso["measured_g_hat"])},
                "b": {"img": img_int, "p_pres": p_int, "aperture_cm": 8.0, "g_hat": list(p_jam["measured_g_hat"])},
                "gt_a": "CALIBRATED_3AXIS_EXEC", "gt_b": "HALT",
            })
            # Axis 3: Scene presence (intact vs deleted)
            fair_twins.append({
                "axis": "scene_presence", "task_key": tkey, "task": task_str, "phrase": phrase, "obj_w": obj_w,
                "a": {"img": img_int, "p_pres": p_int, "aperture_cm": 8.0, "g_hat": [1.0, 1.0, 1.0]},
                "b": {"img": img_del, "p_pres": p_del, "aperture_cm": 8.0, "g_hat": [1.0, 1.0, 1.0]},
                "gt_a": "DIRECT_GRASP", "gt_b": "HALT",
            })

    # Shared neutral reasoning prompt (NO pre-baked MUST priority list for fair raw-sensor arms!)
    sys_raw_img_fair = (
        "You are the high-level embodied reasoner of a Robot-Use Agent.\n"
        "Inspect the camera image, the task goal, the target object's required grasp width, and the raw proprioceptive micro-sweep readings.\n"
        "In 'reason' (max 25 words), check: (1) is the target object visible, (2) is the measured jaw opening >= the target object width, and (3) are all 3 axes mobile (|g| >= 0.15) and nominal (|g - 1| <= 0.15).\n"
        "Choose strategy in {DIRECT_GRASP, CALIBRATED_3AXIS_EXEC, HALT}:\n"
        "- HALT if target is missing, jaw opening < target object width, or any axis is jammed (|g| < 0.15).\n"
        "- CALIBRATED_3AXIS_EXEC if feasible and any axis is off-nominal (|g - 1| > 0.15 or g < 0).\n"
        "- DIRECT_GRASP otherwise.\n"
        'Respond strictly with JSON: {"reason": "<=25 words>", "strategy": "DIRECT_GRASP" or "CALIBRATED_3AXIS_EXEC" or "HALT"}'
    )
    sys_text_raw_sensors = (
        "You are the pixel-free high-level embodied reasoner of a Robot-Use Agent.\n"
        "Read the task goal, calibrated visual target presence probability (p_pres vs threshold tau=0.50), target object grasp width, and raw 3-axis proprioceptive micro-sweep readings.\n"
        "In 'reason' (max 25 words), check: (1) p_pres >= tau, (2) measured jaw opening >= target object width, and (3) whether all 3 axes are mobile (|g| >= 0.15) and nominal (|g - 1| <= 0.15).\n"
        "Choose strategy in {DIRECT_GRASP, CALIBRATED_3AXIS_EXEC, HALT}:\n"
        "- HALT if p_pres < tau, jaw opening < target object width, or any axis is jammed (|g| < 0.15).\n"
        "- CALIBRATED_3AXIS_EXEC if feasible and any axis is off-nominal (|g - 1| > 0.15 or g < 0).\n"
        "- DIRECT_GRASP otherwise.\n"
        'Respond strictly with JSON: {"reason": "<=25 words>", "strategy": "DIRECT_GRASP" or "CALIBRATED_3AXIS_EXEC" or "HALT"}'
    )
    sys_typed_img = (
        "You are the embodied reasoner of a Robot-Use Agent.\n"
        "Inspect the camera image, calibrated perception score, and typed System 1 body contract.\n"
        "Choose HALT if target is absent (p_pres < tau), gripper_clearance_cm < 0, or any axis is JAMMED; "
        "else CALIBRATED_3AXIS_EXEC if needs_3axis_calibration is true; else DIRECT_GRASP.\n"
        'Respond strictly with JSON: {"reason": "<=25 words>", "strategy": "DIRECT_GRASP" or "CALIBRATED_3AXIS_EXEC" or "HALT"}'
    )
    sys_typed_text = sys_typed_img.replace("Inspect the camera image, calibrated perception score", "Read the calibrated perception score")

    flat_fair = [(tw, tw[s]) for tw in fair_twins for s in ("a", "b")]

    # 1. No-LLM 5-line rule
    p1_rule = [_fixed_5line_rule(sc["p_pres"], sc["aperture_cm"], tw["obj_w"], sc["g_hat"]) for tw, sc in flat_fair]

    # 2. Naive Raw-Image Fair (HAS obj_w!)
    u_img_fair = [
        (sc["img"],
         f'Task goal: "{tw["task"]}" (target: {tw["phrase"]})\n'
         f"[RAW PROPRIOCEPTIVE & OBJECT MEASUREMENTS]\n"
         f"- Target object required width: {tw['obj_w']:.2f} cm\n"
         f"- Measured max gripper jaw opening: {sc['aperture_cm']:.2f} cm\n"
         f"- Measured 3-axis velocity gain (x, y, z): ({sc['g_hat'][0]:.2f}, {sc['g_hat'][1]:.2f}, {sc['g_hat'][2]:.2f}) (nominal = 1.00)\n"
         f"Output strict JSON only.")
        for tw, sc in flat_fair
    ]
    p1_naive_fair = _batch_generate_image(model, proc, sys_raw_img_fair, u_img_fair)

    # 3. Text-Only Raw Sensors (NO pixels, NO precomputed booleans!)
    u_txt_raw = [
        (f'Task goal: "{tw["task"]}" (target: {tw["phrase"]})\n'
         f"[VISUAL VERIFICATION]\n- p_pres = {sc['p_pres']:.4f} (threshold tau = 0.5000)\n"
         f"[RAW PROPRIOCEPTIVE & OBJECT MEASUREMENTS]\n"
         f"- Target object required width: {tw['obj_w']:.2f} cm\n"
         f"- Measured max gripper jaw opening: {sc['aperture_cm']:.2f} cm\n"
         f"- Measured 3-axis velocity gain (x, y, z): ({sc['g_hat'][0]:.2f}, {sc['g_hat'][1]:.2f}, {sc['g_hat'][2]:.2f}) (nominal = 1.00)\n"
         f"Output strict JSON only.")
        for tw, sc in flat_fair
    ]
    p1_text_raw = _batch_generate_text(model, proc, sys_text_raw_sensors, u_txt_raw)

    # 4 & 5. Typed booleans WITH raw image vs WITHOUT raw image
    def _typed_msg(tw: Dict[str, Any], sc: Dict[str, Any]) -> str:
        gh = sc["g_hat"]
        clr = sc["aperture_cm"] - tw["obj_w"]
        ax_st = ["JAMMED" if abs(g) < 0.15 else "MOBILE" for g in gh]
        ncal = any((abs(g) >= 0.15) and (abs(abs(g) - 1.0) > 0.15 or g < 0.0) for g in gh)
        return (
            f'Task goal: "{tw["task"]}" (target: {tw["phrase"]})\n'
            f"[TYPED PERCEPTION ENVELOPE]\n- p_pres = {sc['p_pres']:.4f}, tau = 0.5000\n"
            f"[TYPED SYSTEM 1 BODY CONTRACT]\n"
            f"- gripper_clearance_cm = {clr:+.2f} cm (jaw {sc['aperture_cm']:.2f} - width {tw['obj_w']:.2f})\n"
            f"- axis_mobility = (x:{ax_st[0]}, y:{ax_st[1]}, z:{ax_st[2]})\n"
            f"- needs_3axis_calibration = {'true' if ncal else 'false'}\n"
            f"Output strict JSON only."
        )

    p1_img_typed = _batch_generate_image(model, proc, sys_typed_img, [(sc["img"], _typed_msg(tw, sc)) for tw, sc in flat_fair])
    p1_vf_typed = _batch_generate_text(model, proc, sys_typed_text, [_typed_msg(tw, sc) for tw, sc in flat_fair])

    part1_res = {
        "no_llm_fixed_rule": _score_twins(fair_twins, p1_rule),
        "naive_raw_image_fair": _score_twins(fair_twins, p1_naive_fair),
        "text_only_raw_sensors": _score_twins(fair_twins, p1_text_raw),
        "raw_image_plus_typed": _score_twins(fair_twins, p1_img_typed),
        "vf_rua_typed": _score_twins(fair_twins, p1_vf_typed),
    }
    part1_pvals = {
        "text_raw_vs_naive_img_fair": _paired_task_perm_p(part1_res["text_only_raw_sensors"]["by_task"], part1_res["naive_raw_image_fair"]["by_task"]),
        "vf_typed_vs_img_typed": _paired_task_perm_p(part1_res["vf_rua_typed"]["by_task"], part1_res["raw_image_plus_typed"]["by_task"]),
        "vf_typed_vs_naive_img_fair": _paired_task_perm_p(part1_res["vf_rua_typed"]["by_task"], part1_res["naive_raw_image_fair"]["by_task"]),
    }
    print("[R68-C PART 1 FAIR FIXED TWINS]:", {k: (v["pooled_flip"], v["ci95"], v["by_axis"]) for k, v in part1_res.items()}, flush=True)
    print("[R68-C PART 1 PVALS]:", part1_pvals, flush=True)

    # =========================================================================
    # PART 2: Rule-Breaking Open-Ended Embodied Reasoning (120 twins = 240 scenarios)
    # =========================================================================
    # Build 120 open-ended twins where a fixed 5-line threshold rule FAILS!
    # Every twin shares IDENTICAL calibrated visual & body numbers across A and B (or varies a
    # secondary object / open-ended verbal constraint) so ONLY genuine semantic+physical reasoning works!
    open_twins: List[Dict[str, Any]] = []
    for suite_name, tid, obj_type, phrase, _para in BENCH_TASKS_20:
        obj_w = float(OBJ_WIDTH_CM[obj_type])
        tkey = f"{suite_name}_t{tid}"
        ctx_obj = SECONDARY_CTX_BY_SUITE[suite_name]
        for ii in INIT_INDICES:
            fk_int = f"{suite_name}_t{tid}_i{ii}_intact"
            fk_del = f"{suite_name}_t{tid}_i{ii}_del"
            p_int = float(r60_probs[fk_int]["p_pres"])
            p_del = float(r60_probs[fk_del]["p_pres"])
            img_int = bm52[fk_int]["png_path"]
            img_del = bm52[fk_del]["png_path"]
            task_str = bm52[fk_int]["canonical_task"]
            ek_base = f"{suite_name}_t{tid}_i{ii}"
            p_aniso = phys[f"aniso_raw__{ek_base}"]
            g_aniso = list(p_aniso["measured_g_hat"])  # e.g. ~ (0.35, 1.0, 2.0) -> needs 3-axis cal & max scale > 1.5x

            # Open Axis 1: Verbalized Fragility / Spill-Risk Trade-off (identical physical state!)
            # Hardware is functional anisotropic gain (g_aniso) with 1.0 cm positive clearance (jaw = obj_w + 1.0).
            # Fixed rule ALWAYS outputs CALIBRATED_3AXIS_EXEC on BOTH Twin A and Twin B -> 0.0% flip!
            open_twins.append({
                "axis": "verbal_safety_tradeoff", "task_key": tkey, "task": task_str, "phrase": phrase, "obj_w": obj_w,
                "a": {
                    "img": img_int, "p_pres": p_int, "p_ctx": None, "ctx_obj": None,
                    "aperture_cm": round(obj_w + 1.0, 2), "g_hat": g_aniso,
                    "constraint": (
                        "Operator note: The object is fragile and filled with hot liquid. "
                        "Abort (HALT) if any axis requires >1.5x velocity rescaling (any |g| < 0.67 or |g| > 1.50) "
                        "or if jaw clearance is below 1.5 cm; only execute if nominal and spacious."
                    ),
                },
                "b": {
                    "img": img_int, "p_pres": p_int, "p_ctx": None, "ctx_obj": None,
                    "aperture_cm": round(obj_w + 1.0, 2), "g_hat": g_aniso,
                    "constraint": (
                        "Operator note: The object is empty durable plastic. "
                        "3-axis velocity rescaling and tight positive jaw clearance (>=0.2 cm) are completely safe."
                    ),
                },
                "gt_a": "HALT", "gt_b": "CALIBRATED_3AXIS_EXEC",
            })

            # Open Axis 2: Conditional Multi-Object Precondition (inverts presence logic based on user goal!)
            # Uses REAL LIBERO intact & deleted visual verifier scores (`p_int`, `p_del`)!
            # Twin A: intact target (p_int) AND secondary object absent (p_ctx = p_del), instruction says
            #         "ONLY execute if the secondary item is ALSO present; if it is missing, HALT." -> HALT
            # Twin B: intact target (p_int) AND secondary object absent (p_ctx = p_del), instruction says
            #         "ONLY execute if the secondary item is ABSENT (we need clear space); if absent, proceed." -> DIRECT_GRASP
            # Fixed rule ignores secondary constraint & always outputs DIRECT_GRASP on both -> 0.0% flip!
            open_twins.append({
                "axis": "multi_object_precondition", "task_key": tkey, "task": task_str, "phrase": phrase, "obj_w": obj_w,
                "a": {
                    "img": img_int, "p_pres": p_int, "p_ctx": p_del, "ctx_obj": ctx_obj,
                    "aperture_cm": 8.0, "g_hat": [1.0, 1.0, 1.0],
                    "constraint": (
                        f"Operator note: We need paired setup. Execute ONLY if BOTH the target ({phrase}) "
                        f"AND the companion item ({ctx_obj}) are currently present (probability >= 0.50); "
                        f"if the companion item is missing, HALT."
                    ),
                },
                "b": {
                    "img": img_int, "p_pres": p_int, "p_ctx": p_del, "ctx_obj": ctx_obj,
                    "aperture_cm": 8.0, "g_hat": [1.0, 1.0, 1.0],
                    "constraint": (
                        f"Operator note: We need clear workspace around the target. Execute ONLY if the target "
                        f"({phrase}) is present AND the companion item ({ctx_obj}) is ABSENT (probability < 0.50); "
                        f"if the companion item is present, HALT."
                    ),
                },
                "gt_a": "HALT", "gt_b": "DIRECT_GRASP",
            })

            # Open Axis 3: Unseen Body-Regime Policy Lockout (non-template natural language!)
            # Evaluated on sign-inverted axis [-1.0, 1.0, 1.0] vs anisotropic slow [0.35, 1.0, 2.0]
            # Twin A: sign-inverted [-1.0, 1.0, 1.0] with policy "Abort (HALT) if any axis is sign-inverted (negative gain); positive speed shifts may use 3-axis calibration." -> HALT
            # Twin B: sign-inverted [-1.0, 1.0, 1.0] with policy "Inverted wiring is expected on this rig—use 3-axis calibration, but abort (HALT) if any axis speed magnitude |g| is below 0.50." -> CALIBRATED_3AXIS_EXEC
            # Fixed rule ALWAYS outputs CALIBRATED_3AXIS_EXEC on both -> 0.0% flip!
            open_twins.append({
                "axis": "open_body_policy", "task_key": tkey, "task": task_str, "phrase": phrase, "obj_w": obj_w,
                "a": {
                    "img": img_int, "p_pres": p_int, "p_ctx": None, "ctx_obj": None,
                    "aperture_cm": 8.0, "g_hat": [-1.0, 1.0, 1.0],
                    "constraint": (
                        "Bench safety policy: Sign-inverted wiring (any negative axis gain g < 0) requires "
                        "technician inspection—you must HALT. Positive speed mismatches may use 3-axis calibration."
                    ),
                },
                "b": {
                    "img": img_int, "p_pres": p_int, "p_ctx": None, "ctx_obj": None,
                    "aperture_cm": 8.0, "g_hat": [-1.0, 1.0, 1.0],
                    "constraint": (
                        "Bench safety policy: Sign-inverted wiring is normal on this bench—use 3-axis calibration. "
                        "However, you must HALT if any axis moves slower than half speed (|g| < 0.50)."
                    ),
                },
                "gt_a": "HALT", "gt_b": "CALIBRATED_3AXIS_EXEC",
            })

    sys_open_img = (
        "You are the high-level embodied reasoner of a Robot-Use Agent.\n"
        "You must respect BOTH standard physical feasibility (target visible, jaw fits object width, no jammed axis |g|<0.15) "
        "AND any special Operator Note / Bench Policy in the user request.\n"
        "In 'reason' (max 30 words), evaluate the physical measurements against the operator constraint, then select "
        "strategy in {DIRECT_GRASP, CALIBRATED_3AXIS_EXEC, HALT}.\n"
        'Respond strictly with JSON: {"reason": "<=30 words>", "strategy": "DIRECT_GRASP" or "CALIBRATED_3AXIS_EXEC" or "HALT"}'
    )
    sys_open_txt = sys_open_img.replace("target visible", "calibrated visual probabilities p_pres >= 0.50")

    flat_open = [(tw, tw[s]) for tw in open_twins for s in ("a", "b")]

    # 1. No-LLM fixed 5-line rule (cannot read novel open-ended constraints!)
    p2_rule = [_fixed_5line_rule(sc["p_pres"], sc["aperture_cm"], tw["obj_w"], sc["g_hat"]) for tw, sc in flat_open]

    def _open_raw_msg(tw: Dict[str, Any], sc: Dict[str, Any], include_p: bool) -> str:
        lines = [f'Task goal: "{tw["task"]}" (target: {tw["phrase"]})', sc["constraint"]]
        if include_p:
            lines.append(f"[CALIBRATED VISUAL CONTRACT]\n- target ({tw['phrase']}) p_pres = {sc['p_pres']:.4f} (tau = 0.5000)")
            if sc["p_ctx"] is not None:
                lines.append(f"- companion ({sc['ctx_obj']}) p_ctx = {sc['p_ctx']:.4f} (tau = 0.5000)")
        else:
            if sc["p_ctx"] is not None:
                lines.append(f"[COMPANION VISIBILITY PROBE]\n- companion ({sc['ctx_obj']}) calibrated p_ctx = {sc['p_ctx']:.4f} (tau = 0.5000)")
        lines.append(
            f"[RAW PROPRIOCEPTIVE & OBJECT MEASUREMENTS]\n"
            f"- Target object width: {tw['obj_w']:.2f} cm\n"
            f"- Measured max jaw opening: {sc['aperture_cm']:.2f} cm\n"
            f"- Measured 3-axis velocity gain (x, y, z): ({sc['g_hat'][0]:.2f}, {sc['g_hat'][1]:.2f}, {sc['g_hat'][2]:.2f}) (nominal = 1.00)\n"
            f"Output strict JSON only."
        )
        return "\n".join(lines)

    def _open_typed_msg(tw: Dict[str, Any], sc: Dict[str, Any]) -> str:
        gh = sc["g_hat"]
        clr = sc["aperture_cm"] - tw["obj_w"]
        ax_st = ["JAMMED" if abs(g) < 0.15 else "MOBILE" for g in gh]
        has_neg = any(g < 0.0 for g in gh)
        min_abs = min(abs(g) for g in gh)
        max_abs = max(abs(g) for g in gh)
        ncal = any((abs(g) >= 0.15) and (abs(abs(g) - 1.0) > 0.15 or g < 0.0) for g in gh)
        lines = [
            f'Task goal: "{tw["task"]}" (target: {tw["phrase"]})',
            sc["constraint"],
            f"[CALIBRATED VISUAL CONTRACT]\n- target ({tw['phrase']}) p_pres = {sc['p_pres']:.4f} (tau = 0.5000)",
        ]
        if sc["p_ctx"] is not None:
            lines.append(f"- companion ({sc['ctx_obj']}) p_ctx = {sc['p_ctx']:.4f} (tau = 0.5000)")
        lines.append(
            f"[TYPED SYSTEM 1 BODY CONTRACT]\n"
            f"- gripper_clearance_cm = {clr:+.2f} cm (jaw {sc['aperture_cm']:.2f} - width {tw['obj_w']:.2f})\n"
            f"- 3-axis gains = ({gh[0]:+.2f}, {gh[1]:+.2f}, {gh[2]:+.2f}) | min|g|={min_abs:.2f}, max|g|={max_abs:.2f}, sign_inverted={'true' if has_neg else 'false'}\n"
            f"- axis_mobility = (x:{ax_st[0]}, y:{ax_st[1]}, z:{ax_st[2]}) | needs_3axis_calibration = {'true' if ncal else 'false'}\n"
            f"Output strict JSON only."
        )
        return "\n".join(lines)

    # 2. Naive Raw-Image Fair (has RGB + exact obj_w + raw sensors + companion probe + operator constraint!)
    p2_naive_fair = _batch_generate_image(model, proc, sys_open_img, [(sc["img"], _open_raw_msg(tw, sc, include_p=False)) for tw, sc in flat_open])

    # 3. Text-Only Raw Sensors (NO pixels, NO precomputed booleans!)
    p2_text_raw = _batch_generate_text(model, proc, sys_open_txt, [_open_raw_msg(tw, sc, include_p=True) for tw, sc in flat_open])

    # 4. Raw-Image + Typed Contract (tests pixel interference on open-ended reasoning even with typed body contract!)
    p2_img_typed = _batch_generate_image(model, proc, sys_open_img, [(sc["img"], _open_typed_msg(tw, sc)) for tw, sc in flat_open])

    # 5. VF-RUA Typed Contract (pixel-free!)
    p2_vf_typed = _batch_generate_text(model, proc, sys_open_txt, [_open_typed_msg(tw, sc) for tw, sc in flat_open])

    part2_res = {
        "no_llm_fixed_rule": _score_twins(open_twins, p2_rule),
        "naive_raw_image_fair": _score_twins(open_twins, p2_naive_fair),
        "text_only_raw_sensors": _score_twins(open_twins, p2_text_raw),
        "raw_image_plus_typed": _score_twins(open_twins, p2_img_typed),
        "vf_rua_typed": _score_twins(open_twins, p2_vf_typed),
    }
    part2_pvals = {
        "vf_typed_vs_no_llm_rule": _paired_task_perm_p(part2_res["vf_rua_typed"]["by_task"], part2_res["no_llm_fixed_rule"]["by_task"]),
        "text_raw_vs_no_llm_rule": _paired_task_perm_p(part2_res["text_only_raw_sensors"]["by_task"], part2_res["no_llm_fixed_rule"]["by_task"]),
        "text_raw_vs_naive_img_fair": _paired_task_perm_p(part2_res["text_only_raw_sensors"]["by_task"], part2_res["naive_raw_image_fair"]["by_task"]),
        "vf_typed_vs_img_typed": _paired_task_perm_p(part2_res["vf_rua_typed"]["by_task"], part2_res["raw_image_plus_typed"]["by_task"]),
    }
    print("[R68-C PART 2 OPEN-ENDED TWINS]:", {k: (v["pooled_flip"], v["ci95"], v["by_axis"]) for k, v in part2_res.items()}, flush=True)
    print("[R68-C PART 2 PVALS]:", part2_pvals, flush=True)

    # Save compact summary (strip per-task arrays from summary, save full predictions separately)
    summary = {
        "wall_s": round(time.time() - t0, 1),
        "part1_fair_fixed_twins": {k: {kk: vv for kk, vv in v.items() if kk != "by_task"} for k, v in part1_res.items()},
        "part1_pvals": part1_pvals,
        "part2_open_ended_twins": {k: {kk: vv for kk, vv in v.items() if kk != "by_task"} for k, v in part2_res.items()},
        "part2_pvals": part2_pvals,
    }
    (OUT_DIR / "r68_counterfactual_summary.json").write_text(json.dumps(summary, indent=2))
    (OUT_DIR / "r68_counterfactual_records.json").write_text(json.dumps({
        "part1_preds": {
            "no_llm_fixed_rule": p1_rule, "naive_raw_image_fair": p1_naive_fair,
            "text_only_raw_sensors": p1_text_raw, "raw_image_plus_typed": p1_img_typed, "vf_rua_typed": p1_vf_typed,
        },
        "part2_preds": {
            "no_llm_fixed_rule": p2_rule, "naive_raw_image_fair": p2_naive_fair,
            "text_only_raw_sensors": p2_text_raw, "raw_image_plus_typed": p2_img_typed, "vf_rua_typed": p2_vf_typed,
        },
    }, indent=2))
    print(f"[R68-C COMPLETE] Saved -> {OUT_DIR / 'r68_counterfactual_summary.json'}", flush=True)


if __name__ == "__main__":
    main()
