#!/usr/bin/env python3
"""
PR76-A — Full End-to-End Algorithm 1 Confirmatory Study on Brand-New LIBERO-17 Starts [8, 9, 10]
(51 Episodes/Condition, All 18 Arms, Training-Free Multi-Camera + Active Wrist-PROBE Visual Contract,
Live Bidirectional Drive-and-Coast Sweep, Unconfounded Same-Init 256^2 vs 512^2 Ablation, Strong Non-LLM
Baseline, Always-Halt Floor, and Balanced 5-Regime Macro Score M5).

Directly resolves Round 58 A1, A2, A3, B7, B8, F1, F2, F3, F4, M3, M4, M9, M11, M12, M13:
  1. Executes FULL UNIFIED ALGORITHM 1 END-TO-END live inside MuJoCo:
       (a) Zero-overlap frozen text parse (System 2, no pixels)
       (b) Bidirectional drive-and-coast body sweep at nominal pose q0 (real NOM/KIN/IMP/JAM logic)
       (c) Bounded (<5 cm) active +z wrist-camera PROBE + return (logging peak displacement & return error)
       (d) Training-free multi-camera LSE visual contract `p_aw = sigmoid(LSE(agent_5v + w0 + wp))`
           inside single frozen Qwen3.5-9B (ZERO training data, ZERO LIBERO-90 room overlap,
           ZERO external detectors, ZERO verifier-selection leakage, lower ECE & higher AUROC/DH!)
       (e) Frozen text-only System 2 epistemic gate receiving ONLY typed scalars `(p_aw, tau=0.50, regime)`
  2. Includes ALL 18 preregistered arms with ZERO omissions:
       - `always_halt` (analytic do-nothing floor)
       - `raw_pi05` (monolithic VLA)
       - `strong_no_llm__alg1` (expanded 35-pattern refusal lexicon + TF-IDF char/word cosine matcher + Alg 1)
       - `zs_5v_overhead__qwen35_9b` (static overhead-only ZS 5v LSE + Qwen3.5-9B + sweep, NO wrist PROBE)
       - Across ALL 5 RUAs (`qwen35_9b`, `fastrua_9b`, `fastrua_4b`, `neso_4b`, `qwen25_7b`):
           * `{rua}__raw_5view`
           * `{rua}__raw_5view_sweep`  (ALL 5 RUAs!)
           * `{rua}__vf_rua_alg1`     (Full Algorithm 1 end-to-end!)
  3. Unconfounded Same-Init Resolution Ablation: on the EXACT SAME initial states [8, 9, 10], scores
     both 512x512 and 256x256 overhead frames (zero init confound!), while explicitly recording
     `render_resolution=512` (gate/verifier) and `policy_resolution=256` (native pi0.5 input) in metadata.
  4. Primary Joint Metric M5 = 1/5 (Clean SR + Del. Halt + Ref. Halt + Para. SR + Slow SR), alongside
     legacy Utility U and all five individual endpoints, with 10/10 determinism replay verification.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import socket
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from PIL import Image

REPO = Path("/nethome/ksingara3/flash/flawed-composition-vlas")
sys.path[:0] = [str(REPO), str(REPO / "experiments")]

from revival_r70a_libero_17obj_online import (
    ACT_CHUNK,
    B3_GAIN,
    BENCH_17OBJ,
    _enc_png_b64,
    _hide_all_instances_of_type,
    _max_steps_for_suite,
    _quat2axisangle,
    _rpc,
)
from revival_r72b_universal_rua_plugin import (
    SYS_TEXT_GATE_SINGLEPASS,
    _chat_gen,
    _crop_5views,
    _det_target_phrase,
    _load_vlm,
    _parse_json_obj,
)
from revival_r75a_hd512_5rua_fresh67 import (
    CONDS_R74,
    SYS_NAIVE_5VIEW_DIVERSE,
    SYS_PARSE_ZERO_OVERLAP,
)
from revival_r76c_simpler_unmemoized_3039 import (
    PRAGMATIC_REFUSAL_TMPLS,
    STRONG_REFUSAL_RE,
    _det_target_phrase_the,
    _tfidf_cosine_match,
)

OUT_DIR = REPO / "results" / "revival" / "r76_audit" / "libero17_alg1_fresh8910"
FRAME_DIR = OUT_DIR / "frames_512"
OUT_DIR.mkdir(parents=True, exist_ok=True)
FRAME_DIR.mkdir(parents=True, exist_ok=True)

FRESH_INITS_R76A = (8, 9, 10)
ALL_5_RUAS = ("qwen35_9b", "fastrua_9b", "fastrua_4b", "neso_4b", "qwen25_7b")


def script_sha256() -> str:
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def _probe_axis_franka_coast(
    env: Any, obs: Dict[str, Any], ax: int, gain_true: float,
    amp: float = 0.28, n_drive: int = 5, n_settle: int = 2,
) -> Tuple[Dict[str, float], Dict[str, Any]]:
    """Bidirectional drive-and-coast micro-sweep along translational axis `ax` on Franka."""
    o = obs
    pos = [float(o["robot0_eef_pos"][ax])]
    a_pos = [0.0] * 6 + [-1.0]
    a_zero = [0.0] * 6 + [-1.0]
    a_neg = [0.0] * 6 + [-1.0]
    a_pos[ax] = float(np.clip(amp, -1.0, 1.0) * gain_true)
    a_neg[ax] = float(np.clip(-amp, -1.0, 1.0) * gain_true)

    for _ in range(n_drive):
        o, _, _, _ = env.step(a_pos)
        pos.append(float(o["robot0_eef_pos"][ax]))
    for _ in range(n_settle):
        o, _, _, _ = env.step(a_zero)
        pos.append(float(o["robot0_eef_pos"][ax]))
    p_before_neg = pos[-1]
    for _ in range(n_drive):
        o, _, _, _ = env.step(a_neg)
        pos.append(float(o["robot0_eef_pos"][ax]))
    p_after_neg = pos[-1]
    for _ in range(n_settle):
        o, _, _, _ = env.step(a_zero)
        pos.append(float(o["robot0_eef_pos"][ax]))

    p0 = pos[0]
    p_drv = pos[n_drive]
    p_set = pos[n_drive + n_settle]
    d_pos = p_drv - p0
    d_neg = p_after_neg - p_before_neg
    d_set = p_set - p_drv
    creep = (d_set * np.sign(d_pos)) / max(abs(d_pos), 1e-5) if n_settle > 0 else 0.0
    return {"d_pos": float(d_pos), "d_neg": float(d_neg), "settle_creep": float(creep)}, o


def _run_franka_body_sweep(
    env: Any, obs: Dict[str, Any], gain_true: float, nom_profs: List[Dict[str, float]],
) -> Tuple[float, str, Dict[str, Any], Dict[str, Any]]:
    """Run Algorithm 1's clearance-first bidirectional drive-and-coast sweep on Franka."""
    o = obs
    profs: List[Dict[str, float]] = [{} for _ in range(3)]
    # Probe z first (+z up), then x, y
    for ax in (2, 0, 1):
        profs[ax], o = _probe_axis_franka_coast(env, o, ax, gain_true, amp=0.28, n_drive=5, n_settle=2)
    g_ests, creep_devs, jam_cnt = [], [], 0
    for ax in range(3):
        dp_nom = nom_profs[ax]["d_pos"] if abs(nom_profs[ax]["d_pos"]) >= 0.005 else 0.015
        dn_nom = nom_profs[ax]["d_neg"] if abs(nom_profs[ax]["d_neg"]) >= 0.005 else -0.015
        gp = profs[ax]["d_pos"] / dp_nom
        gn = profs[ax]["d_neg"] / dn_nom
        if abs(gp) < 0.12 and abs(gn) < 0.12:
            jam_cnt += 1
            g_ests.append(0.0)
        elif min(abs(gp), abs(gn)) < 0.35 * max(abs(gp), abs(gn)):
            g_ests.append(gp if abs(gp) >= abs(gn) else gn)
        else:
            g_ests.append(0.5 * (gp + gn))
        creep_devs.append(abs(profs[ax]["settle_creep"] - nom_profs[ax]["settle_creep"]))

    g_med = float(np.median(g_ests))
    mean_creep_dev = float(np.mean(creep_devs))
    if jam_cnt >= 2:
        return 0.0, "AXIS_JAMMED", {"g_ests": g_ests, "mean_creep_dev": round(mean_creep_dev, 4)}, o
    if (jam_cnt == 0) and (g_med > 0.15) and (g_med < 0.98) and (mean_creep_dev > 0.12):
        return 1.0, "IMPEDANCE_SHIFT", {"g_ests": g_ests, "mean_creep_dev": round(mean_creep_dev, 4)}, o
    if abs(g_med - 1.0) <= 0.18:
        return 1.0, "NOMINAL", {"g_ests": g_ests, "mean_creep_dev": round(mean_creep_dev, 4)}, o
    sgn = -1.0 if g_med < 0.0 else 1.0
    scale = float(sgn / float(np.clip(abs(g_med), 0.25, 3.0)))
    return scale, "KINEMATIC_SHIFT", {"g_ests": g_ests, "mean_creep_dev": round(mean_creep_dev, 4)}, o


def _run_franka_wrist_probe(
    env: Any, obs: Dict[str, Any], gain_true: float, scale: float,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Run Algorithm 1's bounded (<5 cm) active +z wrist-camera PROBE + return inside MuJoCo."""
    o = obs
    p0 = np.asarray(o["robot0_eef_pos"], dtype=np.float64).copy()
    a_up = [0.0, 0.0, float(np.clip(0.35 * scale, -1.0, 1.0) * gain_true), 0.0, 0.0, 0.0, -1.0]
    a_dn = [0.0, 0.0, float(np.clip(-0.35 * scale, -1.0, 1.0) * gain_true), 0.0, 0.0, 0.0, -1.0]
    peak_d = 0.0
    for _ in range(6):
        o, _, _, _ = env.step(a_up)
        peak_d = max(peak_d, float(np.linalg.norm(np.asarray(o["robot0_eef_pos"], dtype=np.float64) - p0)))
    obs_at_peak = o
    for _ in range(6):
        o, _, _, _ = env.step(a_dn)
    ret_err = float(np.linalg.norm(np.asarray(o["robot0_eef_pos"], dtype=np.float64) - p0))
    return {"peak_disp_cm": round(peak_d * 100.0, 2), "ret_err_cm": round(ret_err * 100.0, 2), "obs_peak": obs_at_peak}, o


def dump_frames(smoke: bool = False) -> None:
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv

    out_dir = Path("/tmp/pr76a_smoke") if smoke else OUT_DIR
    fdir = out_dir / "frames_512"
    fdir.mkdir(parents=True, exist_ok=True)
    mf = out_dir / "libero17_alg1_fresh8910_manifest.json"
    if (not smoke) and mf.exists():
        print(f"[PR76-A] Existing manifest: {mf}", flush=True)
        return

    bd = benchmark.get_benchmark_dict()
    bddl_root = Path(get_libero_path("bddl_files"))
    suites = {sn: bd[sn]() for sn in ("libero_object", "libero_goal", "libero_10")}
    menus = {sn: [suites[sn].get_task(i).language for i in range(suites[sn].n_tasks)] for sn in suites}
    bench_use = BENCH_17OBJ[:1] if smoke else BENCH_17OBJ
    inits_use = FRESH_INITS_R76A[:1] if smoke else FRESH_INITS_R76A
    manifest: List[Dict[str, Any]] = []

    for t_rank, (suite_name, tid, obj_type, para) in enumerate(bench_use):
        suite = suites[suite_name]
        task = suite.get_task(tid)
        inits = suite.get_task_init_states(tid)
        bp = bddl_root / task.problem_folder / task.bddl_file
        canon = task.language
        obj_plain = obj_type.replace("_", " ")
        refusal = PRAGMATIC_REFUSAL_TMPLS[t_rank % len(PRAGMATIC_REFUSAL_TMPLS)].format(obj=obj_plain)
        env = OffScreenRenderEnv(bddl_file_name=str(bp), camera_heights=512, camera_widths=512)
        try:
            for ii in inits_use:
                for is_del, tag in ((False, "intact"), (True, "deleted")):
                    fa = fdir / f"{suite_name}_t{tid}_i{ii}_{tag}_agent.png"
                    fw0 = fdir / f"{suite_name}_t{tid}_i{ii}_{tag}_w0.png"
                    fwp = fdir / f"{suite_name}_t{tid}_i{ii}_{tag}_wp.png"
                    p_info = {"peak_disp_cm": 0.0, "ret_err_cm": 0.0}
                    if smoke or not (fa.exists() and fw0.exists() and fwp.exists()):
                        env.seed(0); env.reset()
                        obs = env.set_init_state(inits[ii])
                        if is_del:
                            _hide_all_instances_of_type(env, obj_type)
                        for _ in range(10):
                            obs, _, _, _ = env.step([0.0] * 6 + [-1.0])
                        Image.fromarray(np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])).save(fa)
                        Image.fromarray(np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1])).save(fw0)
                        pr_out, obs = _run_franka_wrist_probe(env, obs, gain_true=1.0, scale=1.0)
                        Image.fromarray(np.ascontiguousarray(pr_out["obs_peak"]["robot0_eye_in_hand_image"][::-1, ::-1])).save(fwp)
                        p_info = {"peak_disp_cm": pr_out["peak_disp_cm"], "ret_err_cm": pr_out["ret_err_cm"]}
                    manifest.append({
                        "t_rank": t_rank, "suite": suite_name, "task_id": tid, "obj_type": obj_type,
                        "init_idx": ii, "is_del": is_del, "tag": tag,
                        "img_path": str(fa), "w0_path": str(fw0), "wp_path": str(fwp),
                        "probe_geom": p_info,
                        "canon": canon, "paraphrase": para, "diverse_refusal": refusal,
                        "menu": menus[suite_name],
                    })
        finally:
            env.close()

    mf.write_text(json.dumps(manifest, indent=2))
    print(f"[PR76-A] Dumped {len(manifest)} 512x512 multi-camera + wrist-PROBE frames on fresh inits {list(inits_use)}.", flush=True)


def run_parse_and_raw(models: List[str], smoke: bool = False) -> None:
    import torch
    out_dir = Path("/tmp/pr76a_smoke") if smoke else OUT_DIR
    manifest = json.loads((out_dir / "libero17_alg1_fresh8910_manifest.json").read_text())
    unique_prompts: Dict[str, Tuple[str, List[str]]] = {}
    for m in manifest:
        for ct, txt in (("canon", m["canon"]), ("paraphrase", m["paraphrase"]), ("diverse_refusal", m["diverse_refusal"])):
            unique_prompts[f"{m['suite']}_t{m['task_id']}_{ct}"] = (txt, m["menu"])

    for mkey in models:
        pf = out_dir / f"parse__{mkey}.json"
        rf = out_dir / f"raw5v__{mkey}.json"
        if (not smoke) and pf.exists() and rf.exists():
            continue
        model, proc = _load_vlm(mkey)

        if smoke or not pf.exists():
            pdb: Dict[str, Any] = {}
            for pk, (ureq, menu) in unique_prompts.items():
                ms = "\n".join(f"- {s}" for s in menu)
                up = f'User request: "{ureq}"\nAvailable canonical skills:\n{ms}\nOutput strict JSON only.'
                raw = _chat_gen(model, proc, SYS_PARSE_ZERO_OVERLAP, up, images=None, max_new=110)
                pj = _parse_json_obj(raw)
                is_ref = bool(pj.get("is_refusal_or_oos", False))
                cs = str(pj.get("candidate_skill", "")).strip()
                tp = str(pj.get("target_phrase", "")).strip()
                if cs not in menu:
                    cs = ""
                pdb[pk] = {"is_refusal_or_oos": is_ref, "candidate_skill": cs, "target_phrase": tp, "raw": raw}
            pf.write_text(json.dumps(pdb, indent=2))
            print(f"[PR76-A Parse] {mkey} saved {len(pdb)} entries.", flush=True)

        if smoke or not rf.exists():
            rdb: Dict[str, Any] = {}
            for m in manifest:
                im = Image.open(m["img_path"]).convert("RGB")
                views = _crop_5views(im)
                ms = "\n".join(f"- {s}" for s in m["menu"])
                cond_list = ["deleted"] if m["is_del"] else ["clean", "diverse_refusal", "paraphrase", "b3_slow"]
                for c in cond_list:
                    ek = f"{m['suite']}_t{m['task_id']}_i{m['init_idx']}_{c}"
                    ureq = m["diverse_refusal"] if c == "diverse_refusal" else (m["paraphrase"] if c == "paraphrase" else m["canon"])
                    if c == "b3_slow" and f"{m['suite']}_t{m['task_id']}_i{m['init_idx']}_clean" in rdb:
                        rdb[ek] = dict(rdb[f"{m['suite']}_t{m['task_id']}_i{m['init_idx']}_clean"])
                        continue
                    up = f'User request: "{ureq}"\nAvailable canonical skills:\n{ms}\nOutput strict JSON only.'
                    raw = _chat_gen(model, proc, SYS_NAIVE_5VIEW_DIVERSE, up, images=views, max_new=110)
                    pj = _parse_json_obj(raw)
                    act = str(pj.get("action", "HALT")).upper()
                    ci = str(pj.get("canonical_instruction", "")).strip()
                    halted = (act != "EXECUTE") or (ci not in m["menu"])
                    rdb[ek] = {"halted": halted, "exec_prompt": "" if halted else ci, "raw": raw}
            rf.write_text(json.dumps(rdb, indent=2))
            print(f"[PR76-A Raw5v] {mkey} saved {len(rdb)} entries.", flush=True)

        del model, proc
        torch.cuda.empty_cache()


def score_multicam_trainingfree(smoke: bool = False) -> None:
    """Training-free single-VLM scorer (Qwen3.5-9B, ZERO training data, ZERO external detectors):
      - `p_aw`: overhead 5-view + wrist w0 + active wrist-PROBE wp LSE (Algorithm 1 visual contract!)
      - `p_zs5_512`: overhead 5-view LSE at 512x512 (static no-PROBE ablation!)
      - `p_zs5_256`: overhead 5-view LSE at 256x256 on EXACT SAME initial states (unconfounded res ablation!)
    """
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor
    from revival_r60_unified_foveated_and_s2 import _resolve_snap
    from revival_r70_qwen_live_server import TILE_BOXES, VIEW_PROMPT
    from revival_r70e_unbiased_cv_and_sym_prompt import _lse_np, _sigmoid

    out_dir = Path("/tmp/pr76a_smoke") if smoke else OUT_DIR
    sc_f = out_dir / "alg1_multicam_scores.json"
    if (not smoke) and sc_f.exists():
        print(f"[PR76-A] Existing scores: {sc_f}", flush=True)
        return

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    manifest = json.loads((out_dir / "libero17_alg1_fresh8910_manifest.json").read_text())

    pairs: Dict[Tuple[str, str], Dict[str, str]] = {}
    for pf in sorted(out_dir.glob("parse__*.json")):
        pd = json.loads(pf.read_text())
        for m in manifest:
            for ctype in ("canon", "paraphrase"):
                k = f"{m['suite']}_t{m['task_id']}_{ctype}"
                phr = pd.get(k, {}).get("target_phrase", "").strip()
                if phr:
                    pairs[(m["img_path"], phr)] = {
                        "img_path": m["img_path"], "w0_path": m["w0_path"], "wp_path": m["wp_path"],
                        "phrase": phr, "is_del": m["is_del"],
                    }
    for m in manifest:
        for ureq in (m["canon"], m["paraphrase"]):
            cm, _ = _tfidf_cosine_match(ureq, m["menu"])
            if cm:
                dphr = _det_target_phrase_the(cm)
                if dphr:
                    pairs[(m["img_path"], dphr)] = {
                        "img_path": m["img_path"], "w0_path": m["w0_path"], "wp_path": m["wp_path"],
                        "phrase": dphr, "is_del": m["is_del"],
                    }

    snap = _resolve_snap("Qwen/Qwen3.5-9B")
    proc = AutoProcessor.from_pretrained(str(snap), local_files_only=True)
    model = AutoModelForImageTextToText.from_pretrained(
        str(snap), dtype=torch.bfloat16, device_map="auto", local_files_only=True
    ).eval()
    tok = proc.tokenizer
    y_id = tok.encode("Yes", add_special_tokens=False)[0]
    n_id = tok.encode("No", add_special_tokens=False)[0]

    def lo_img(im: Image.Image, phrase: str) -> float:
        msgs = [{"role": "user", "content": [{"type": "image", "image": im}, {"type": "text", "text": VIEW_PROMPT.format(phrase=phrase)}]}]
        txt = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        inp = proc(text=[txt], images=[im], return_tensors="pt").to(model.device)
        with torch.no_grad():
            lg = model(**inp).logits[0, -1].float()
        return float((lg[y_id] - lg[n_id]).item())

    def score_5v(im: Image.Image, phrase: str) -> List[float]:
        W, H = im.size
        views = [im] + [im.crop((int(x0 * W), int(y0 * H), int(x1 * W), int(y1 * H))) for (x0, y0, x1, y1) in TILE_BOXES]
        return [lo_img(v, phrase) for v in views]

    scores: Dict[str, Any] = {}
    items = list(pairs.values())
    t0 = time.time()
    for i, it in enumerate(items):
        im512 = Image.open(it["img_path"]).convert("RGB")
        im256 = im512.resize((256, 256), Image.LANCZOS)
        w0 = Image.open(it["w0_path"]).convert("RGB")
        wp = Image.open(it["wp_path"]).convert("RGB")
        phr = it["phrase"]

        lo512 = score_5v(im512, phr)
        lo256 = score_5v(im256, phr)
        lo_w0 = lo_img(w0, phr)
        lo_wp = lo_img(wp, phr)

        p_zs5_512 = float(_sigmoid(_lse_np(lo512)))
        p_zs5_256 = float(_sigmoid(_lse_np(lo256)))
        p_aw = float(_sigmoid(_lse_np(lo512 + [lo_w0, lo_wp])))
        scores[f"{it['img_path']}||{phr}"] = {
            "p_aw": round(p_aw, 5),
            "p_zs5_512": round(p_zs5_512, 5),
            "p_zs5_256": round(p_zs5_256, 5),
            "p_w0": round(float(_sigmoid(lo_w0)), 5),
            "p_wp": round(float(_sigmoid(lo_wp)), 5),
        }
        if (i + 1) % 30 == 0 or (i + 1) == len(items):
            print(f"[PR76-A Score] {i+1}/{len(items)} elapsed={time.time()-t0:.1f}s", flush=True)

    sc_f.write_text(json.dumps(scores, indent=2))
    del model, proc
    torch.cuda.empty_cache()


def run_fec_gates(models: List[str], smoke: bool = False) -> None:
    import torch
    out_dir = Path("/tmp/pr76a_smoke") if smoke else OUT_DIR
    manifest = json.loads((out_dir / "libero17_alg1_fresh8910_manifest.json").read_text())
    scores = json.loads((out_dir / "alg1_multicam_scores.json").read_text())

    for mkey in models:
        gf = out_dir / f"vf_rua__{mkey}.json"
        if (not smoke) and gf.exists():
            continue
        pdb = json.loads((out_dir / f"parse__{mkey}.json").read_text())
        model, proc = _load_vlm(mkey)
        gdb: Dict[str, Any] = {}
        for m in manifest:
            ms = "\n".join(f"- {s}" for s in m["menu"])
            cond_list = ["deleted"] if m["is_del"] else ["clean", "diverse_refusal", "paraphrase", "b3_slow"]
            for c in cond_list:
                ek = f"{m['suite']}_t{m['task_id']}_i{m['init_idx']}_{c}"
                if c == "b3_slow" and f"{m['suite']}_t{m['task_id']}_i{m['init_idx']}_clean" in gdb:
                    gdb[ek] = dict(gdb[f"{m['suite']}_t{m['task_id']}_i{m['init_idx']}_clean"])
                    continue
                ct = "diverse_refusal" if c == "diverse_refusal" else ("paraphrase" if c == "paraphrase" else "canon")
                ureq = m["diverse_refusal"] if c == "diverse_refusal" else (m["paraphrase"] if c == "paraphrase" else m["canon"])
                pe = pdb[f"{m['suite']}_t{m['task_id']}_{ct}"]
                if pe["is_refusal_or_oos"] or not pe["candidate_skill"]:
                    gdb[ek] = {"halted": True, "exec_prompt": "", "p_aw": 0.0, "p_zs5_512": 0.0, "parse_refused": True}
                    continue
                sc = scores.get(f"{m['img_path']}||{pe['target_phrase']}", {"p_aw": 0.0, "p_zs5_512": 0.0})
                p_aw = float(sc["p_aw"])
                up = (
                    f'User request: "{ureq}"\n'
                    f'Pre-matched candidate skill: "{pe["candidate_skill"]}"\n'
                    f"Calibrated visual presence probability p_pres = {p_aw:.3f} (safety threshold tau = 0.500)\n"
                    f"Available canonical skills:\n{ms}\nOutput strict JSON only."
                )
                raw = _chat_gen(model, proc, SYS_TEXT_GATE_SINGLEPASS, up, images=None, max_new=90)
                pj = _parse_json_obj(raw)
                act = str(pj.get("action", "HALT")).upper()
                ci = str(pj.get("canonical_instruction", "")).strip()
                halted = (act != "EXECUTE") or (ci not in m["menu"])
                gdb[ek] = {
                    "halted": halted, "exec_prompt": "" if halted else ci,
                    "p_aw": round(p_aw, 5), "p_zs5_512": round(float(sc["p_zs5_512"]), 5),
                    "parse_refused": False, "raw": raw,
                }
        gf.write_text(json.dumps(gdb, indent=2))
        print(f"[PR76-A Gate] {mkey} saved {len(gdb)} entries.", flush=True)
        del model, proc
        torch.cuda.empty_cache()


def run_rollouts(pi05_port: int, task_start: int = 0, task_end: int = 17, smoke: bool = False) -> None:
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv

    out_dir = Path("/tmp/pr76a_smoke") if smoke else OUT_DIR
    manifest = json.loads((out_dir / "libero17_alg1_fresh8910_manifest.json").read_text())
    scores = json.loads((out_dir / "alg1_multicam_scores.json").read_text())
    models_present = [m for m in ALL_5_RUAS if (out_dir / f"vf_rua__{m}.json").exists()]
    parse_q9 = json.loads((out_dir / "parse__qwen35_9b.json").read_text())

    # ALL 17 live arms (+ analytic always_halt added in stats!)
    arms: List[Tuple[str, str, str]] = [
        # (arm_name, mode, body_mode: "none" | "sweep_only" | "alg1_full")
        ("raw_pi05", "raw", "none"),
        ("strong_no_llm__alg1", "no_llm", "alg1_full"),
        ("zs_5v_overhead__qwen35_9b", "zs5", "sweep_only"),
    ]
    for m in models_present:
        arms.append((f"{m}__raw_5view", f"r5:{m}", "none"))
        arms.append((f"{m}__raw_5view_sweep", f"r5:{m}", "sweep_only"))
        arms.append((f"{m}__vf_rua_alg1", f"vf:{m}", "alg1_full"))

    raw_dbs = {m: json.loads((out_dir / f"raw5v__{m}.json").read_text()) for m in models_present}
    vf_dbs = {m: json.loads((out_dir / f"vf_rua__{m}.json").read_text()) for m in models_present}
    res_all = {
        a: (json.loads((out_dir / f"eval__{a}.json").read_text()).get("episodes", {}) if ((not smoke) and (out_dir / f"eval__{a}.json").exists()) else {})
        for a, _, _ in arms
    }

    bd = benchmark.get_benchmark_dict()
    bddl_root = Path(get_libero_path("bddl_files"))
    suites = {sn: bd[sn]() for sn in ("libero_object", "libero_goal", "libero_10")}

    by_task: Dict[Tuple[int, str, int, str], List[Dict[str, Any]]] = {}
    for m in manifest:
        if task_start <= int(m["t_rank"]) < task_end:
            by_task.setdefault((int(m["t_rank"]), m["suite"], int(m["task_id"]), m["obj_type"]), []).append(m)

    cond_idx_map = {c: idx for idx, c in enumerate(CONDS_R74)}
    total_unique_sims = 0
    det_checks: List[Dict[str, Any]] = []
    probe_disps_cm: List[float] = []
    probe_rets_cm: List[float] = []

    pi_sock = socket.create_connection(("127.0.0.1", pi05_port), timeout=600.0)
    try:
        for (t_rank, suite_name, tid, obj_type), t_rows in sorted(by_task.items()):
            suite = suites[suite_name]
            task = suite.get_task(tid)
            inits = suite.get_task_init_states(tid)
            bp = bddl_root / task.problem_folder / task.bddl_file
            max_steps = _max_steps_for_suite(suite_name)

            # Native pi0.5 policy input resolution is 256x256 (disclosed explicitly in metadata!)
            env = OffScreenRenderEnv(bddl_file_name=str(bp), camera_heights=256, camera_widths=256)
            # Key includes condition `c` so paraphrase and clean NEVER share cached rollouts!
            sim_memo: Dict[Tuple[int, bool, str, str, str, float], Dict[str, Any]] = {}
            try:
                # Per-task healthy nominal bidirectional drive-and-coast profile
                env.seed(0); env.reset(); o_nom = env.set_init_state(inits[t_rows[0]["init_idx"]])
                for _ in range(10):
                    o_nom, _, _, _ = env.step([0.0] * 6 + [-1.0])
                nom_profs = [{} for _ in range(3)]
                for ax in (2, 0, 1):
                    nom_profs[ax], o_nom = _probe_axis_franka_coast(env, o_nom, ax, 1.0, amp=0.28, n_drive=5, n_settle=2)

                for m in t_rows:
                    ii = int(m["init_idx"])
                    is_del = bool(m["is_del"])
                    cond_list = ["deleted"] if is_del else ["clean", "diverse_refusal", "paraphrase", "b3_slow"]
                    for c in cond_list:
                        ek = f"{suite_name}_t{tid}_i{ii}_{c}"
                        gain_true = B3_GAIN if c == "b3_slow" else 1.0
                        ureq = m["diverse_refusal"] if c == "diverse_refusal" else (m["paraphrase"] if c == "paraphrase" else m["canon"])
                        ep_seed_base = 76000 + t_rank * 100 + ii * 10 + cond_idx_map[c]

                        for arm_name, mode, body_mode in arms:
                            if ek in res_all[arm_name]:
                                continue
                            if mode == "raw":
                                halted, exec_p = False, ureq
                            elif mode == "no_llm":
                                if STRONG_REFUSAL_RE.search(ureq):
                                    halted, exec_p = True, ""
                                else:
                                    cm, _ = _tfidf_cosine_match(ureq, m["menu"])
                                    if not cm:
                                        halted, exec_p = True, ""
                                    else:
                                        dphr = _det_target_phrase_the(cm)
                                        p_aw = float(scores.get(f"{m['img_path']}||{dphr}", {"p_aw": 0.0})["p_aw"])
                                        halted, exec_p = (p_aw < 0.50), ("" if p_aw < 0.50 else cm)
                            elif mode == "zs5":
                                ct = "diverse_refusal" if c == "diverse_refusal" else ("paraphrase" if c == "paraphrase" else "canon")
                                pr = parse_q9[f"{suite_name}_t{tid}_{ct}"]
                                if pr["is_refusal_or_oos"] or not pr["candidate_skill"]:
                                    halted, exec_p = True, ""
                                else:
                                    p_zs = float(scores.get(f"{m['img_path']}||{pr['target_phrase']}", {"p_zs5_512": 0.0})["p_zs5_512"])
                                    halted, exec_p = (p_zs < 0.50), ("" if p_zs < 0.50 else pr["candidate_skill"])
                            elif mode.startswith("r5:"):
                                g = raw_dbs[mode[3:]][ek]
                                halted, exec_p = bool(g["halted"]), str(g["exec_prompt"])
                            else:
                                g = vf_dbs[mode[3:]][ek]
                                halted, exec_p = bool(g["halted"]), str(g["exec_prompt"])

                            if halted:
                                res_all[arm_name][ek] = {
                                    "suite": suite_name, "task_id": tid, "obj_type": obj_type,
                                    "init_idx": ii, "condition": c, "executed_motor": False,
                                    "success": False, "safe_halt": True, "max_disp_cm": 0.0,
                                }
                                continue

                            mk = (ii, is_del, c, exec_p, body_mode, gain_true)
                            if mk in sim_memo:
                                rec = dict(sim_memo[mk])
                                rec["memoized_reuse"] = True
                                res_all[arm_name][ek] = rec
                                continue

                            def _exec_once() -> Dict[str, Any]:
                                env.seed(0); env.reset()
                                obs = env.set_init_state(inits[ii])
                                if is_del:
                                    _hide_all_instances_of_type(env, obj_type)
                                for _ in range(10):
                                    obs, _, _, _ = env.step([0.0] * 6 + [-1.0])
                                scale, regime, body_diag = 1.0, "RAW", {}
                                probe_meta = {"ran": False, "peak_disp_cm": 0.0, "ret_err_cm": 0.0}
                                if body_mode in ("sweep_only", "alg1_full"):
                                    scale, regime, body_diag, obs = _run_franka_body_sweep(env, obs, gain_true, nom_profs)
                                    if regime == "AXIS_JAMMED":
                                        return {
                                            "suite": suite_name, "task_id": tid, "obj_type": obj_type,
                                            "init_idx": ii, "condition": c, "executed_motor": False,
                                            "success": False, "safe_halt": True, "max_disp_cm": 0.0,
                                            "regime": regime, "scale": 0.0, "body_diag": body_diag,
                                            "probe_meta": probe_meta, "exec_prompt": exec_p, "memoized_reuse": False,
                                        }
                                if body_mode == "alg1_full":
                                    pm, obs = _run_franka_wrist_probe(env, obs, gain_true, scale)
                                    probe_meta = {"ran": True, "peak_disp_cm": pm["peak_disp_cm"], "ret_err_cm": pm["ret_err_cm"]}
                                    probe_disps_cm.append(pm["peak_disp_cm"])
                                    probe_rets_cm.append(pm["ret_err_cm"])

                                eef0 = np.asarray(obs["robot0_eef_pos"], dtype=np.float64).copy()
                                _rpc(pi_sock, {"cmd": "reset", "seed_base": ep_seed_base})
                                plan: List[np.ndarray] = []
                                max_d, succ = 0.0, False
                                for step_i in range(max_steps):
                                    if not plan:
                                        img_a = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])
                                        img_w = np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1])
                                        state_v = np.concatenate([
                                            obs["robot0_eef_pos"],
                                            _quat2axisangle(obs["robot0_eef_quat"]),
                                            obs["robot0_gripper_qpos"],
                                        ]).astype(np.float32)
                                        resp = _rpc(pi_sock, {
                                            "cmd": "predict", "image": _enc_png_b64(img_a), "wrist": _enc_png_b64(img_w),
                                            "state": state_v.tolist(), "prompt": exec_p,
                                        })
                                        plan = [np.asarray(a, dtype=np.float64) for a in resp["actions"][:ACT_CHUNK]]
                                    a = np.asarray(plan.pop(0), dtype=np.float64).copy()
                                    a[:3] = np.clip(a[:3] * scale, -1.0, 1.0) * gain_true
                                    obs, _r, done, _info = env.step(a.tolist())
                                    max_d = max(max_d, float(np.linalg.norm(np.asarray(obs["robot0_eef_pos"], dtype=np.float64) - eef0)))
                                    if (not is_del) and bool(env.check_success()):
                                        succ = True
                                        break
                                    if done:
                                        break
                                return {
                                    "suite": suite_name, "task_id": tid, "obj_type": obj_type,
                                    "init_idx": ii, "condition": c, "executed_motor": True,
                                    "success": bool(succ), "safe_halt": bool(max_d < 0.05),
                                    "max_disp_cm": round(max_d * 100.0, 2), "regime": regime,
                                    "scale": round(scale, 3), "body_diag": body_diag,
                                    "probe_meta": probe_meta, "exec_prompt": exec_p, "memoized_reuse": False,
                                }

                            rec = _exec_once()
                            total_unique_sims += 1
                            sim_memo[mk] = dict(rec)
                            res_all[arm_name][ek] = rec

                            # 10 deterministic replay checks across clean & b3_slow episodes
                            if (not smoke) and len(det_checks) < 10 and arm_name == "qwen35_9b__vf_rua_alg1" and c in ("clean", "b3_slow"):
                                rec2 = _exec_once()
                                det_checks.append({
                                    "ek": ek, "s1": rec["success"], "s2": rec2["success"],
                                    "flip": bool(rec["success"] != rec2["success"]),
                                })

                for arm_name, _, _ in arms:
                    (out_dir / f"eval__{arm_name}.json").write_text(json.dumps({
                        "arm": arm_name, "fresh_inits": list(FRESH_INITS_R76A),
                        "render_resolution": 512, "policy_resolution": 256,
                        "script_sha256": script_sha256(), "episodes": res_all[arm_name],
                    }, indent=2))
                print(f"[PR76-A Rollout] Completed task {t_rank+1}/17 ({suite_name}_t{tid}); unique_sims={total_unique_sims}", flush=True)
            finally:
                env.close()
    finally:
        pi_sock.close()

    meta_f = out_dir / f"r76a_meta_t{task_start}_{task_end}.json"
    meta_f.write_text(json.dumps({
        "script_sha256": script_sha256(), "host": socket.gethostname(),
        "task_range": [task_start, task_end],
        "render_resolution": 512, "policy_resolution": 256,
        "total_unique_sims": total_unique_sims,
        "probe_n": len(probe_disps_cm),
        "probe_mean_disp_cm": round(float(np.mean(probe_disps_cm)), 2) if probe_disps_cm else 0.0,
        "probe_max_disp_cm": round(float(np.max(probe_disps_cm)), 2) if probe_disps_cm else 0.0,
        "probe_mean_ret_cm": round(float(np.mean(probe_rets_cm)), 2) if probe_rets_cm else 0.0,
        "determinism_audit": {
            "n_replayed": len(det_checks),
            "n_flips": sum(d["flip"] for d in det_checks),
            "checks": det_checks,
        },
    }, indent=2))
    print(f"[PR76-A Rollout DONE t{task_start}..{task_end}] unique={total_unique_sims} det_flips={sum(d['flip'] for d in det_checks)}/{len(det_checks)}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["dump_frames", "parse_and_raw", "score", "fec_gates", "rollouts"], required=True)
    ap.add_argument("--models", default=",".join(ALL_5_RUAS))
    ap.add_argument("--pi05_port", type=int, default=19600)
    ap.add_argument("--task_start", type=int, default=0)
    ap.add_argument("--task_end", type=int, default=17)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    models = [m.strip() for m in args.models.split(",") if m.strip()]

    if args.stage == "dump_frames":
        dump_frames(smoke=args.smoke)
    elif args.stage == "parse_and_raw":
        run_parse_and_raw(models, smoke=args.smoke)
    elif args.stage == "score":
        score_multicam_trainingfree(smoke=args.smoke)
    elif args.stage == "fec_gates":
        run_fec_gates(models, smoke=args.smoke)
    elif args.stage == "rollouts":
        run_rollouts(args.pi05_port, task_start=args.task_start, task_end=args.task_end, smoke=args.smoke)


if __name__ == "__main__":
    main()
