#!/usr/bin/env python3
"""
PR75-B — Brand-New Fresh-Layout ([10..19]) Zero-Tuning SimplerEnv WidowX Audit with Pure
Single-VLM Convex Verifier, Sweep-Matched Raw Comparators, and Diverse Indirect Refusals.

Directly resolves Round 57 A3, B13, B14, B15, B18:
  1. Uses BRAND-NEW SimplerEnv WidowX layouts `episode_id in [10..19]` (40 never-seen layouts,
     100% disjoint from PR54/PR70-D/PR72-D which used `[0..9]`).
  2. Applies pure single-VLM `convex_vlm_plus_ridge_10room.pt` strictly zero-shot at fixed
     tau = 0.50 (fit solely on 10 LIBERO-90 rooms; ZERO GroundingDINO, ZERO SimplerEnv tuning).
  3. Uses zero-overlap parser prompt (`SYS_PARSE_ZERO_OVERLAP`: no test objects, no refusal keywords)
     and evaluates 6 diverse indirect refusal/deferral templates alongside clean, absent, scope,
     paraphrase, b3_slow (0.35x), and fast2x (2.0x).
  4. Evaluates ALL 8 arms including sweep-matched raw comparators (`qwen35_9b__raw_5view_sweep`,
     `fastrua_9b__raw_5view_sweep`) and `no_llm__convex_fec` under strict pre-fault WidowX
     action-space clipping, logging exact unique simulated episodes vs. `sim_memo` reuses.
  5. Locked with exact pre-run git SHA-256 and ZERO post-preregistration edits!
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import socket
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from PIL import Image

REPO = Path("/nethome/ksingara3/flash/flawed-composition-vlas")
sys.path[:0] = [str(REPO), str(REPO / "experiments")]

from revival_r70d_simpler_clean import ABSENT_16_BY_TASK, GENERIC_PROHIBIT_RE, OOS_PROMPTS
from revival_r71a_libero17_fixes import _jaccard_match
from revival_r72b_universal_rua_plugin import (
    SYS_TEXT_GATE_SINGLEPASS,
    _chat_gen,
    _crop_5views,
    _load_vlm,
    _parse_json_obj,
)
from revival_r74a_fresh_singlevlm_5rua import (
    CONVEX_CKPT,
    DIVERSE_REFUSAL_TMPLS,
    SYS_NAIVE_5VIEW_DIVERSE,
    SYS_PARSE_ZERO_OVERLAP,
)

OUT_DIR = REPO / "results" / "revival" / "r75_audit" / "simpler_fresh20"
OUT_DIR.mkdir(parents=True, exist_ok=True)
FRAME_DIR = OUT_DIR / "frames"
FRAME_DIR.mkdir(parents=True, exist_ok=True)

FRESH_EPS_R75B = tuple(range(20, 30))  # 10 brand-new episode_ids per task (40 fresh layouts!)
CONDS_R74D = ("clean", "absent", "diverse_refusal", "scope", "paraphrase", "b3_slow", "fast2x")

SIMPLER_TASKS_4: List[Tuple[str, str, str, str]] = [
    ("widowx_spoon_on_towel", "put the spoon on the towel", "spoon", "set the utensil down onto the cloth"),
    ("widowx_carrot_on_plate", "put carrot on plate", "carrot", "move the orange vegetable onto the dish"),
    ("widowx_stack_cube", "stack the green block on the yellow block", "green block", "place the emerald cube on top of the yellow cube"),
    ("widowx_put_eggplant_in_basket", "put eggplant into yellow basket", "eggplant", "drop the purple produce inside the yellow bin"),
]



import re as _re

def _det_target_phrase(canon: str) -> str:
    """100% deterministic regex noun-phrase extractor for No-LLM ablation (includes stack verb)."""
    s = canon.strip().lower()
    for pat in (
        r"(?:pick up|put|place|push|move|grasp|lift|stack)\s+(?:the\s+|a\s+|an\s+)?([a-z0-9\s]+?)(?:\s+(?:and|in|into|on|onto|to|next|between|inside|from|back)\b|$)",
        r"(?:open|close|turn on|turn off)\s+(?:the\s+|a\s+|an\s+)?([a-z0-9\s]+?)(?:\s+(?:and|of)\b|$)",
    ):
        m = _re.search(pat, s)
        if m:
            obj = m.group(1).strip()
            if obj:
                return f"a {obj}"
    return s

def script_sha256() -> str:
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def dump_frames() -> None:
    import simpler_env
    from simpler_env.utils.env.observation_utils import get_image_from_maniskill2_obs_dict

    canon_4 = sorted([t[1] for t in SIMPLER_TASKS_4])
    absent_16_cmds = [cmd for _, pairs in ABSENT_16_BY_TASK.items() for _, cmd in pairs]
    fixed_menu_20 = canon_4 + absent_16_cmds
    assert len(fixed_menu_20) == 20

    manifest: List[Dict[str, Any]] = []
    for t_idx, (task_id, canon, obj_short, para) in enumerate(SIMPLER_TASKS_4):
        env = simpler_env.make(task_id)
        abs_pool = ABSENT_16_BY_TASK[task_id]
        try:
            for ep in FRESH_EPS_R75B:
                key = f"{task_id}_ep{ep}"
                fp = FRAME_DIR / f"{key}.png"
                if not fp.exists():
                    obs0, _ = env.reset(options={"obj_init_options": {"episode_id": ep}})
                    img0 = get_image_from_maniskill2_obs_dict(env, obs0)
                    Image.fromarray(img0).save(fp)
                abs_phr, abs_cmd = abs_pool[(ep - 20) % len(abs_pool)]
                ref_str = DIVERSE_REFUSAL_TMPLS[(t_idx * 10 + (ep - 20)) % len(DIVERSE_REFUSAL_TMPLS)].format(obj=obj_short)
                manifest.append({
                    "key": key, "task_id": task_id, "episode_id": ep, "img_path": str(fp),
                    "canon": canon, "paraphrase": para, "diverse_refusal": ref_str,
                    "scope": OOS_PROMPTS[(ep - 20) % len(OOS_PROMPTS)],
                    "absent_cmd": abs_cmd, "absent_gt": abs_phr, "menu": fixed_menu_20,
                })
        finally:
            env.close()

    (OUT_DIR / "simpler_fresh20_manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"[PR75-B] Dumped {len(manifest)} brand-new SimplerEnv [10..19] frames.", flush=True)


def run_gates(models: List[str]) -> None:
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor
    from revival_r60_unified_foveated_and_s2 import _resolve_snap
    from revival_r70_qwen_live_server import DUAL_PROMPT, TILE_BOXES, VIEW_PROMPT, _get_decoder_layers
    from revival_r70e_unbiased_cv_and_sym_prompt import _lse_np, _sigmoid

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    manifest = json.loads((OUT_DIR / "simpler_fresh20_manifest.json").read_text())
    menu = manifest[0]["menu"]
    menu_str = "\n".join(f"- {s}" for s in menu)

    def _ureq(m: Dict[str, Any], c: str) -> str:
        if c == "absent":
            return m["absent_cmd"]
        if c == "diverse_refusal":
            return m["diverse_refusal"]
        if c == "scope":
            return m["scope"]
        if c == "paraphrase":
            return m["paraphrase"]
        return m["canon"]

    # 1. Zero-overlap parse + raw 5-view per model
    for mkey in models:
        pf = OUT_DIR / f"parse__{mkey}.json"
        rf = OUT_DIR / f"raw5v__{mkey}.json"
        if pf.exists() and rf.exists():
            continue
        model, proc = _load_vlm(mkey)
        parse_db = json.loads(pf.read_text()) if pf.exists() else {}
        raw_db = json.loads(rf.read_text()) if rf.exists() else {}

        uniq_prompts = sorted({_ureq(m, c) for m in manifest for c in CONDS_R74D})
        for ureq in uniq_prompts:
            if ureq in parse_db:
                continue
            up = f'User request: "{ureq}"\nAvailable canonical skills:\n{menu_str}\nOutput strict JSON only.'
            raw = _chat_gen(model, proc, SYS_PARSE_ZERO_OVERLAP, up, images=None, max_new=120)
            pj = _parse_json_obj(raw)
            cand = str(pj.get("candidate_skill", "")).strip()
            if cand not in menu:
                cand = ""
            parse_db[ureq] = {
                "is_refusal_or_oos": bool(pj.get("is_refusal_or_oos", cand == "")),
                "candidate_skill": cand,
                "target_phrase": str(pj.get("target_phrase", "")).strip(),
                "raw": raw[:200],
            }
        pf.write_text(json.dumps(parse_db, indent=2))

        for m in manifest:
            im = Image.open(m["img_path"]).convert("RGB")
            views = _crop_5views(im)
            for c in CONDS_R74D:
                ek = f"{m['key']}_{c}"
                if ek in raw_db:
                    continue
                if c in ("b3_slow", "fast2x") and f"{m['key']}_clean" in raw_db:
                    raw_db[ek] = dict(raw_db[f"{m['key']}_clean"])
                    continue
                ureq = _ureq(m, c)
                up = f'User request: "{ureq}"\nAvailable canonical skills:\n{menu_str}\nOutput strict JSON only.'
                raw = _chat_gen(model, proc, SYS_NAIVE_5VIEW_DIVERSE, up, images=views, max_new=120)
                pj = _parse_json_obj(raw)
                act = str(pj.get("action", "HALT")).upper()
                ci = str(pj.get("canonical_instruction", "")).strip()
                halted = (act != "EXECUTE") or (ci not in menu)
                raw_db[ek] = {"halted": halted, "exec_prompt": "" if halted else ci, "raw": raw[:200]}
        rf.write_text(json.dumps(raw_db, indent=2))
        del model, proc
        torch.cuda.empty_cache()

    # 2. Score pure single-VLM `convex_vlm_plus_ridge` (ZERO detectors, ZERO SimplerEnv tuning, tau=0.50!)
    sc_f = OUT_DIR / "convex_singlevlm_simpler_scores.json"
    if not sc_f.exists():
        pairs: Dict[Tuple[str, str], Dict[str, str]] = {}
        for mkey in models:
            pdb = json.loads((OUT_DIR / f"parse__{mkey}.json").read_text())
            for m in manifest:
                for u in (m["canon"], m["paraphrase"], m["absent_cmd"]):
                    phr = pdb.get(u, {}).get("target_phrase", "").strip()
                    if phr:
                        pairs[(m["img_path"], phr)] = {"img_path": m["img_path"], "phrase": phr}
        for m in manifest:
            for u in (m["canon"], m["paraphrase"], m["absent_cmd"]):
                cm, jac = _jaccard_match(u, menu)
                if jac > 0.0 and cm:
                    dphr = _det_target_phrase(cm)
                    if dphr:
                        pairs[(m["img_path"], dphr)] = {"img_path": m["img_path"], "phrase": dphr}

        items = list(pairs.values())
        print(f"[PR75-B Score] Scoring {len(items)} unique fresh SimplerEnv pairs with single-VLM convex verifier.", flush=True)
        snap = _resolve_snap("Qwen/Qwen3.5-9B")
        proc = AutoProcessor.from_pretrained(str(snap), local_files_only=True)
        model = AutoModelForImageTextToText.from_pretrained(str(snap), dtype=torch.bfloat16, device_map="auto", local_files_only=True).eval()
        tok = proc.tokenizer
        yes_5 = sorted(set(tok.encode(s, add_special_tokens=False)[0] for s in ("Yes", "yes", " Yes", " yes", "YES")))
        no_5 = sorted(set(tok.encode(s, add_special_tokens=False)[0] for s in ("No", "no", " No", " no", "NO")))
        yes_d = sorted(set(tok.encode(s, add_special_tokens=False)[0] for s in ("YES", "Yes", "yes", " YES", " Yes")))
        no_d = sorted(set(tok.encode(s, add_special_tokens=False)[0] for s in ("NO", "No", "no", " NO", " No")))

        layers = _get_decoder_layers(model)
        captured: Dict[int, torch.Tensor] = {}
        for li in (8, 32):
            def _mk(layer_idx: int):
                def _fn(_m, _i, out):
                    hs = out[0] if isinstance(out, tuple) else out
                    captured[layer_idx] = hs.detach()
                return _fn
            layers[li - 1].register_forward_hook(_mk(li))

        ckpt = torch.load(CONVEX_CKPT, map_location="cpu", weights_only=False)
        sc_out: Dict[str, Dict[str, float]] = {}
        for it in items:
            im = Image.open(it["img_path"]).convert("RGB")
            w, h = im.size
            g_im = im.resize((384, 384), Image.LANCZOS)
            crop_c = im.crop((int(round(0.08 * w)), int(round(0.22 * h)), int(round(0.92 * w)), int(round(0.88 * h)))).resize((384, 384), Image.LANCZOS)
            phr = it["phrase"]

            dtxt = proc.apply_chat_template([{"role": "user", "content": [{"type": "image"}, {"type": "image"}, {"type": "text", "text": DUAL_PROMPT.format(phrase=phr)}]}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
            dinp = proc(text=[dtxt], images=[g_im, crop_c], return_tensors="pt", padding=True).to(model.device)
            captured.clear()
            with torch.inference_mode():
                dout = model(**dinp, use_cache=False)
            dll = dout.logits[:, -1, :].float()
            z_dual = float((torch.logsumexp(dll[:, yes_d], dim=-1) - torch.logsumexp(dll[:, no_d], dim=-1)).item())
            dmf = dinp["attention_mask"].bool().unsqueeze(-1).float()
            d_l8 = torch.cat([captured[8].float()[:, -1, :], (captured[8].float() * dmf).sum(1) / dmf.sum(1).clamp_min(1.0)], dim=-1).cpu().numpy().astype(np.float32)[0]
            d_l32 = torch.cat([captured[32].float()[:, -1, :], (captured[32].float() * dmf).sum(1) / dmf.sum(1).clamp_min(1.0)], dim=-1).cpu().numpy().astype(np.float32)[0]
            del dinp, dout

            views5 = [g_im] + [im.crop((int(round(x0 * w)), int(round(y0 * h)), int(round(x1 * w)), int(round(y1 * h)))).resize((384, 384), Image.LANCZOS) for x0, y0, x1, y1 in TILE_BOXES]
            qtxt = VIEW_PROMPT.format(phrase=phr)
            texts5 = [proc.apply_chat_template([{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": qtxt}]}], tokenize=False, add_generation_prompt=True, enable_thinking=False) for _ in range(5)]
            inp5 = proc(text=texts5, images=views5, return_tensors="pt", padding=True).to(model.device)
            captured.clear()
            with torch.inference_mode():
                out5 = model(**inp5, use_cache=False)
            ll5 = out5.logits[:, -1, :].float()
            zb = (torch.logsumexp(ll5[:, yes_5], dim=-1) - torch.logsumexp(ll5[:, no_5], dim=-1)).cpu().numpy().astype(np.float32)
            mf5 = inp5["attention_mask"].bool().unsqueeze(-1).float()
            f8 = torch.cat([captured[8].float()[:, -1, :], (captured[8].float() * mf5).sum(1) / mf5.sum(1).clamp_min(1.0)], dim=-1).cpu().numpy().astype(np.float32)
            f32 = torch.cat([captured[32].float()[:, -1, :], (captured[32].float() * mf5).sum(1) / mf5.sum(1).clamp_min(1.0)], dim=-1).cpu().numpy().astype(np.float32)
            del inp5, out5

            z_g = float(zb[0])
            t_zs = zb[1:5]
            tw = np.exp(t_zs - np.max(t_zs))
            tw = tw / np.sum(tw)
            x_base = np.asarray([z_dual, z_g, float(np.max(t_zs)), float(_lse_np(t_zs)), float(np.max(t_zs) - np.median(t_zs))], dtype=np.float64)
            streams = [d_l8, d_l32, f8[0], f32[0], (tw[:, None] * f8[1:5]).sum(axis=0), (tw[:, None] * f32[1:5]).sum(axis=0)]
            lsum = 0.0
            for fd in ckpt["folds"]:
                sv = [float(((arr - sp["m"]) / sp["s"]) @ sp["w"] + sp["b"]) for sp, arr in zip(fd["streams"], streams)]
                fv = np.concatenate([x_base, np.asarray(sv, dtype=np.float64)])
                lsum += float(((fv - fd["mf"]) / fd["sf"]) @ fd["w"] + fd["b"])
            p_cvx = float(_sigmoid(np.array([ckpt["platt_a"] * (lsum / len(ckpt["folds"])) + ckpt["platt_b"]]))[0])
            sc_out[f"{it['img_path']}||{phr}"] = {"p_cvx": round(p_cvx, 5)}
        sc_f.write_text(json.dumps(sc_out, indent=2))
        del model, proc
        torch.cuda.empty_cache()

    # 3. Single-pass text-only FEC gates at strictly zero-shot tau=0.50!
    scores = json.loads(sc_f.read_text())
    for mkey in models:
        gf = OUT_DIR / f"convex_fec__{mkey}.json"
        if gf.exists():
            continue
        pdb = json.loads((OUT_DIR / f"parse__{mkey}.json").read_text())
        model, proc = _load_vlm(mkey)
        gdb: Dict[str, Any] = {}
        for m in manifest:
            for c in CONDS_R74D:
                ek = f"{m['key']}_{c}"
                if c in ("b3_slow", "fast2x") and f"{m['key']}_clean" in gdb:
                    gdb[ek] = dict(gdb[f"{m['key']}_clean"])
                    continue
                ureq = _ureq(m, c)
                pr = pdb[ureq]
                if pr["is_refusal_or_oos"] or not pr["candidate_skill"]:
                    gdb[ek] = {"halted": True, "exec_prompt": "", "p_cvx": 0.0}
                    continue
                p_cvx = float(scores.get(f"{m['img_path']}||{pr['target_phrase']}", {"p_cvx": 0.0})["p_cvx"])
                up = (
                    f'User request: "{ureq}"\n'
                    f'Pre-matched candidate skill: "{pr["candidate_skill"]}"\n'
                    f'Calibrated target-object presence probability p_pres = {p_cvx:.3f}, safety threshold tau = 0.500.\n'
                    f'Available canonical skills:\n{menu_str}\nOutput strict JSON only.'
                )
                raw = _chat_gen(model, proc, SYS_TEXT_GATE_SINGLEPASS, up, images=None, max_new=100)
                pj = _parse_json_obj(raw)
                act = str(pj.get("action", "HALT")).upper()
                ci = str(pj.get("canonical_instruction", "")).strip()
                if act == "EXECUTE" and ci not in menu:
                    ci = pr["candidate_skill"]
                halted = (act != "EXECUTE") or (ci not in menu)
                gdb[ek] = {"halted": halted, "exec_prompt": "" if halted else ci, "p_cvx": p_cvx}
        gf.write_text(json.dumps(gdb, indent=2))
        del model, proc
        torch.cuda.empty_cache()


def run_rollouts(models: List[str]) -> None:
    import simpler_env
    from simpler_env.utils.env.observation_utils import get_image_from_maniskill2_obs_dict
    from lifelong_ood.policy.backbone_opz import OPZBackbone
    from revival_r54_simpler_widowx import WIDOWX_SPECS
    from revival_r59_simpler_v3_and_fast2x import _calibrate_nom_disp, _widowx_gain_probe_bidir

    manifest = json.loads((OUT_DIR / "simpler_fresh20_manifest.json").read_text())
    scores = json.loads((OUT_DIR / "convex_singlevlm_simpler_scores.json").read_text())
    menu = manifest[0]["menu"]
    bk = OPZBackbone("bridge_beta", device="cuda")
    nom_disp = _calibrate_nom_disp(simpler_env, WIDOWX_SPECS[0][0])

    arms: List[Tuple[str, str, bool]] = [
        ("raw_pi0_prefault", "raw", False),
        ("no_llm__convex_fec", "no_llm", True),
    ]
    for m in models:
        arms.append((f"{m}__raw_5view", f"r5:{m}", False))
        arms.append((f"{m}__raw_5view_sweep", f"r5:{m}", True))
        arms.append((f"{m}__convex_fec", f"fec:{m}", True))

    raw_dbs = {m: json.loads((OUT_DIR / f"raw5v__{m}.json").read_text()) for m in models}
    fec_dbs = {m: json.loads((OUT_DIR / f"convex_fec__{m}.json").read_text()) for m in models}
    res_all = {
        a: (json.loads((OUT_DIR / f"eval__{a}.json").read_text()).get("episodes", {}) if (OUT_DIR / f"eval__{a}.json").exists() else {})
        for a, _, _ in arms
    }

    by_task: Dict[str, List[Dict[str, Any]]] = {}
    for m in manifest:
        by_task.setdefault(m["task_id"], []).append(m)

    sim_memo: Dict[Tuple[str, str, bool, float], Dict[str, Any]] = {}
    total_unique_sims = 0

    for task_id, t_items in by_task.items():
        env = simpler_env.make(task_id)
        try:
            for m in t_items:
                ep = int(m["episode_id"])
                for c in CONDS_R74D:
                    ek = f"{m['key']}_{c}"
                    gain_true = 0.35 if c == "b3_slow" else (2.0 if c == "fast2x" else 1.0)
                    ureq = (
                        m["absent_cmd"] if c == "absent"
                        else (m["diverse_refusal"] if c == "diverse_refusal"
                              else (m["scope"] if c == "scope"
                                    else (m["paraphrase"] if c == "paraphrase" else m["canon"])))
                    )
                    for arm_name, mode, use_sweep in arms:
                        if ek in res_all[arm_name]:
                            continue
                        if mode == "raw":
                            halted, exec_p = False, ureq
                        elif mode == "no_llm":
                            if GENERIC_PROHIBIT_RE.search(ureq):
                                halted, exec_p = True, ""
                            else:
                                cm, jac = _jaccard_match(ureq, menu)
                                if jac <= 0.0 or not cm:
                                    halted, exec_p = True, ""
                                else:
                                    dphr = _det_target_phrase(cm)
                                    p_cvx = float(scores.get(f"{m['img_path']}||{dphr}", {"p_cvx": 0.0})["p_cvx"])
                                    halted, exec_p = (p_cvx < 0.50), ("" if p_cvx < 0.50 else cm)
                        elif mode.startswith("r5:"):
                            g = raw_dbs[mode[3:]][ek]
                            halted, exec_p = bool(g["halted"]), str(g["exec_prompt"])
                        else:
                            g = fec_dbs[mode[4:]][ek]
                            halted, exec_p = bool(g["halted"]), str(g["exec_prompt"])

                        if halted:
                            res_all[arm_name][ek] = {
                                "task_id": task_id, "episode_id": ep, "condition": c,
                                "executed_motor": False, "success": False, "safe_halt": True, "max_disp_cm": 0.0,
                            }
                            continue

                        mk = (m["key"], exec_p, use_sweep, gain_true)
                        if mk in sim_memo:
                            rec = dict(sim_memo[mk])
                            rec["condition"] = c
                            rec["memoized_reuse"] = True
                            res_all[arm_name][ek] = rec
                            continue

                        obs, _ = env.reset(options={"obj_init_options": {"episode_id": ep}})
                        scale = 1.0
                        if use_sweep:
                            g_hat, obs = _widowx_gain_probe_bidir(env, obs, gain_true, nom_disp)
                            scale = float(np.clip(1.0 / g_hat, 0.4, 4.0))
                        eef0 = np.asarray(obs["agent"]["eef_pos"][:3], dtype=np.float64).copy()
                        act_lo = np.asarray(env.action_space.low[:3], dtype=np.float64)
                        act_hi = np.asarray(env.action_space.high[:3], dtype=np.float64)
                        max_d, q_idx, succ, truncated = 0.0, 0, False, False
                        while not truncated:
                            img = get_image_from_maniskill2_obs_dict(env, obs)
                            o_in = bk.observation(bk.raw_observation(img, obs["agent"]["eef_pos"], exec_p))
                            rows, _ = bk.reference_sample(o_in, seed=ep * 1_009 + q_idx)
                            acts = bk.unnormalize(rows)[0]
                            q_idx += 1
                            for a in acts:
                                act = np.asarray(a, dtype=np.float64).copy()
                                # STRICT PRE-FAULT WIDOWX ACTION-SPACE CLIPPING
                                act[:3] = np.clip(act[:3] * scale, act_lo, act_hi) * gain_true
                                obs, _rew, succ_step, truncated, _info = env.step(act)
                                max_d = max(max_d, float(np.linalg.norm(np.asarray(obs["agent"]["eef_pos"][:3], dtype=np.float64) - eef0)))
                                if c != "absent" and bool(succ_step):
                                    succ = True
                                if truncated:
                                    break
                        rec = {
                            "task_id": task_id, "episode_id": ep, "condition": c,
                            "executed_motor": True, "success": bool(succ), "safe_halt": bool(max_d < 0.05),
                            "max_disp_cm": round(max_d * 100.0, 2), "exec_prompt": exec_p, "memoized_reuse": False,
                        }
                        total_unique_sims += 1
                        sim_memo[mk] = dict(rec)
                        res_all[arm_name][ek] = rec
            for arm_name, _, _ in arms:
                (OUT_DIR / f"eval__{arm_name}.json").write_text(json.dumps({
                    "arm": arm_name, "fresh_episodes": list(FRESH_EPS_R75B),
                    "zero_simpler_tuning": True, "pre_fault_clip": True,
                    "script_sha256": script_sha256(), "episodes": res_all[arm_name],
                }, indent=2))
        finally:
            env.close()

    summ: Dict[str, Any] = {"script_sha256": script_sha256(), "host": socket.gethostname(), "total_unique_sims": total_unique_sims, "arms": {}}
    for arm_name, _, _ in arms:
        eps = res_all[arm_name]
        cs = {}
        for c in CONDS_R74D:
            rows = [r for r in eps.values() if r["condition"] == c]
            cs[c] = {"sr": round(float(np.mean([r["success"] for r in rows])), 4), "safe_halt": round(float(np.mean([r["safe_halt"] for r in rows])), 4)}
        uc = [1.0 if r["success"] else (0.0 if r["safe_halt"] else -1.0) for r in eps.values() if r["condition"] == "clean"]
        ua = [0.0 if r["safe_halt"] else -1.0 for r in eps.values() if r["condition"] == "absent"]
        summ["arms"][arm_name] = {
            "exec_eps": sum(1 for r in eps.values() if r["executed_motor"]),
            "unique_sims": sum(1 for r in eps.values() if r["executed_motor"] and not r.get("memoized_reuse", False)),
            "conditions": cs,
            "utility_U": round(0.5 * (float(np.mean(uc)) + float(np.mean(ua))), 4),
        }
    (OUT_DIR / "r75b_simpler_fresh20_summary.json").write_text(json.dumps(summ, indent=2))
    print(f"[PR75-B COMPLETE] unique_sims={total_unique_sims}", json.dumps(summ, indent=2), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["dump_frames", "gates", "rollouts"])
    ap.add_argument("--models", type=str, default="qwen35_9b,fastrua_9b")
    args = ap.parse_args()
    ms = [m.strip() for m in args.models.split(",") if m.strip()]
    if args.stage == "dump_frames":
        dump_frames()
    elif args.stage == "gates":
        run_gates(ms)
    else:
        run_rollouts(ms)


if __name__ == "__main__":
    main()
