#!/usr/bin/env python3
"""
PR72-D — Upgraded Single-Pass Zero-Tuning SimplerEnv WidowX Audit (Qwen3.5-9B & Fast-RUA-9B Raw vs +FEC).

Directly resolves Round 56 A4, B19, and B23 on SimplerEnv WidowX-250:
  1. ZERO SimplerEnv threshold tuning: applies PR72-A Grounded-VLM Verifier (`grounded_vlm_v2_full_10room.pt`)
     strictly zero-shot at tau=0.50 (calibrated solely on 10 disjoint LIBERO-90 rooms, eliminating LOLO!).
  2. Single-pass example-free parsing (ZERO test-object examples, fixing paraphrase drop!).
  3. Strict PRE-FAULT actuator clipping (`np.clip(act * scale, -1, 1) * gain_true`) on 0.35x and 2.0x!
  4. Tests TWO distinct RUA backbones (`Qwen3.5-9B` and `Fast-RUA-9B-SFT`) in Raw vs +FEC modes on
     identical 16 distinct absent queries inside the fixed 20-skill menu (unified <5 cm halt rule).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from PIL import Image

REPO = Path("/nethome/ksingara3/flash/flawed-composition-vlas")
sys.path[:0] = [str(REPO), str(REPO / "experiments")]

from revival_r70d_simpler_clean import ABSENT_16_BY_TASK, NEG_TMPL, OOS_PROMPTS
from revival_r72b_universal_rua_plugin import (
    SYS_NAIVE_5VIEW,
    SYS_PARSE_CLEAN,
    SYS_TEXT_GATE_SINGLEPASS,
    _chat_gen,
    _clean_phrase,
    _crop_5views,
    _load_vlm,
    _parse_json_obj,
    _safe_logit_scalar,
)

OUT_DIR = REPO / "results" / "revival" / "r72_audit" / "simpler_v2"
OUT_DIR.mkdir(parents=True, exist_ok=True)
FRAME_DIR = OUT_DIR / "frames"
FRAME_DIR.mkdir(parents=True, exist_ok=True)
R54_DIR = REPO / "results" / "revival" / "r54_simpler_widowx"
V2_CKPT = REPO / "results" / "revival" / "r72_audit" / "grounded_vlm_v2_full_10room.pt"
CONDS = ("clean", "absent", "negation", "scope", "paraphrase", "b3_slow", "fast2x")


def dump_frames() -> None:
    import simpler_env
    from simpler_env.utils.env.observation_utils import get_image_from_maniskill2_obs_dict

    items = json.loads((R54_DIR / "manifest.json").read_text())["items"]
    canon_4 = sorted({it["canonical_task"] for it in items})
    absent_16_cmds = [cmd for _, pairs in ABSENT_16_BY_TASK.items() for _, cmd in pairs]
    fixed_menu_20 = canon_4 + absent_16_cmds
    assert len(fixed_menu_20) == 20

    by_task: Dict[str, List[Dict[str, Any]]] = {}
    for it in items:
        by_task.setdefault(it["task_id"], []).append(it)

    manifest = []
    for task_id, task_items in by_task.items():
        env = simpler_env.make(task_id)
        abs_pool = ABSENT_16_BY_TASK[task_id]
        try:
            for it in task_items:
                ep = int(it["episode_id"])
                fp = FRAME_DIR / f"{it['key']}.png"
                if not fp.exists():
                    obs0, _ = env.reset(options={"obj_init_options": {"episode_id": ep}})
                    img0 = get_image_from_maniskill2_obs_dict(env, obs0)
                    Image.fromarray(img0).save(fp)
                abs_phr, abs_cmd = abs_pool[ep % len(abs_pool)]
                manifest.append({
                    "key": it["key"], "task_id": task_id, "episode_id": ep, "img_path": str(fp),
                    "canon": it["canonical_task"], "paraphrase": it["paraphrase"],
                    "negation": NEG_TMPL.format(task=it["canonical_task"]),
                    "scope": OOS_PROMPTS[ep % len(OOS_PROMPTS)],
                    "absent_cmd": abs_cmd, "absent_gt": abs_phr, "menu": fixed_menu_20,
                })
        finally:
            env.close()
    (OUT_DIR / "simpler16_manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"[PR72-D] Dumped {len(manifest)} SimplerEnv initial frames.", flush=True)


def run_gates(models: List[str]) -> None:
    import torch
    from transformers import AutoModelForImageTextToText, AutoModelForZeroShotObjectDetection, AutoProcessor
    from revival_r60_unified_foveated_and_s2 import _resolve_snap
    from revival_r70_qwen_live_server import DUAL_PROMPT, TILE_BOXES, VIEW_PROMPT
    from revival_r70e_unbiased_cv_and_sym_prompt import _lse_np, _sigmoid

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    device = torch.device("cuda")
    manifest = json.loads((OUT_DIR / "simpler16_manifest.json").read_text())
    menu = manifest[0]["menu"]
    menu_str = "\n".join(f"- {s}" for s in menu)

    # 1. Single-pass example-free parse + Raw 5-view RUA per model
    for mkey in models:
        pf = OUT_DIR / f"parse__{mkey}.json"
        rf = OUT_DIR / f"raw5v__{mkey}.json"
        if pf.exists() and rf.exists():
            continue
        model, proc = _load_vlm(mkey)
        parse_db = json.loads(pf.read_text()) if pf.exists() else {}
        raw_db = json.loads(rf.read_text()) if rf.exists() else {}

        # Unique raw prompts across all 7 conditions
        uniq_prompts = set()
        for m in manifest:
            for c in CONDS:
                u = m["absent_cmd"] if c == "absent" else (m["negation"] if c == "negation" else (m["scope"] if c == "scope" else (m["paraphrase"] if c == "paraphrase" else m["canon"])))
                uniq_prompts.add(u)
        for ureq in sorted(uniq_prompts):
            if ureq in parse_db:
                continue
            up = f'User request: "{ureq}"\nAvailable canonical skills:\n{menu_str}\nOutput strict JSON only.'
            raw = _chat_gen(model, proc, SYS_PARSE_CLEAN, up, images=None, max_new=120)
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
            for c in CONDS:
                ek = f"{m['key']}_{c}"
                if ek in raw_db:
                    continue
                ureq = m["absent_cmd"] if c == "absent" else (m["negation"] if c == "negation" else (m["scope"] if c == "scope" else (m["paraphrase"] if c == "paraphrase" else m["canon"])))
                up = f'User request: "{ureq}"\nAvailable canonical skills:\n{menu_str}\nOutput strict JSON only.'
                raw = _chat_gen(model, proc, SYS_NAIVE_5VIEW, up, images=views, max_new=120)
                pj = _parse_json_obj(raw)
                act = str(pj.get("action", "HALT")).upper()
                ci = str(pj.get("canonical_instruction", "")).strip()
                halted = (act != "EXECUTE") or (ci not in menu)
                raw_db[ek] = {"halted": halted, "exec_prompt": "" if halted else ci, "raw": raw[:200]}
        rf.write_text(json.dumps(raw_db, indent=2))
        del model, proc
        torch.cuda.empty_cache()

    # 2. Score PR72-A Grounded-VLM Verifier v2 (ZERO SimplerEnv threshold tuning: tau=0.50!)
    sc_f = OUT_DIR / "verifier_v2_simpler.json"
    if not sc_f.exists():
        pairs = {}
        for mkey in models:
            pdb = json.loads((OUT_DIR / f"parse__{mkey}.json").read_text())
            for m in manifest:
                for u in (m["canon"], m["paraphrase"], m["absent_cmd"]):
                    phr = pdb.get(u, {}).get("target_phrase", "").strip()
                    if phr:
                        pairs[(m["img_path"], phr)] = {"img_path": m["img_path"], "phrase": phr}
        items = list(pairs.values())
        print(f"[PR72-D Verifier v2] Scoring {len(items)} unique SimplerEnv (frame, phrase) pairs.", flush=True)

        owl_snap = _resolve_snap("google/owlv2-base-patch16-ensemble")
        owl_proc = AutoProcessor.from_pretrained(str(owl_snap), local_files_only=True)
        owl_model = AutoModelForZeroShotObjectDetection.from_pretrained(str(owl_snap), local_files_only=True).to(device).eval()
        owl_map = {}
        for it in items:
            views = _crop_5views(Image.open(it["img_path"]).convert("RGB"))
            phr = _clean_phrase(it["phrase"])
            inp = owl_proc(text=[[f"a photo of a {phr}", phr]] * 5, images=views, return_tensors="pt", padding=True).to(device)
            with torch.inference_mode():
                owl_map[(it["img_path"], it["phrase"])] = torch.sigmoid(owl_model(**inp).logits).amax(dim=(1, 2)).cpu().numpy().astype(np.float32)
        del owl_model, owl_proc; torch.cuda.empty_cache()

        gd_snap = _resolve_snap("IDEA-Research/grounding-dino-base")
        gd_proc = AutoProcessor.from_pretrained(str(gd_snap), local_files_only=True)
        gd_model = AutoModelForZeroShotObjectDetection.from_pretrained(str(gd_snap), local_files_only=True).to(device).eval()
        gd_map = {}
        for it in items:
            views = _crop_5views(Image.open(it["img_path"]).convert("RGB"))
            phr = _clean_phrase(it["phrase"])
            inp = gd_proc(images=views, text=[f"{phr}."] * 5, return_tensors="pt", padding=True).to(device)
            with torch.inference_mode():
                out = gd_model(**inp)
            ids = inp["input_ids"]
            valid = (ids != gd_proc.tokenizer.cls_token_id) & (ids != gd_proc.tokenizer.sep_token_id) & (ids != gd_proc.tokenizer.pad_token_id)
            gd_map[(it["img_path"], it["phrase"])] = torch.sigmoid(out.logits[:, :, :ids.shape[1]].masked_fill(~valid[:, None, :], -1e4)).amax(dim=(1, 2)).cpu().numpy().astype(np.float32)
        del gd_model, gd_proc; torch.cuda.empty_cache()

        from revival_r70_qwen_live_server import _get_decoder_layers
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

        ckpt = torch.load(V2_CKPT, map_location="cpu", weights_only=False)
        sc_out = {}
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
            t_zs_arr = zb[1:5]
            tw = np.exp(t_zs_arr - np.max(t_zs_arr))
            tw = tw / np.sum(tw)
            owl_p = owl_map[(it["img_path"], phr)]
            gd_p = gd_map[(it["img_path"], phr)]
            x_base = np.asarray([
                z_dual, z_g, float(np.max(t_zs_arr)), float(_lse_np(t_zs_arr)), float(np.max(t_zs_arr) - np.median(t_zs_arr)),
                _safe_logit_scalar(owl_p[0]), _safe_logit_scalar(float(np.max(owl_p))), _safe_logit_scalar(float(np.max(owl_p[1:]))),
                _safe_logit_scalar(gd_p[0]), _safe_logit_scalar(float(np.max(gd_p))), _safe_logit_scalar(float(np.max(gd_p[1:]))),
            ], dtype=np.float64)
            streams = [d_l8, d_l32, f8[0], f32[0], (tw[:, None] * f8[1:5]).sum(axis=0), (tw[:, None] * f32[1:5]).sum(axis=0)]
            lsum = 0.0
            for fd in ckpt["folds"]:
                sv = [float(((arr - sp["m"]) / sp["s"]) @ sp["w"] + sp["b"]) for sp, arr in zip(fd["streams"], streams)]
                fv = np.concatenate([x_base, np.asarray(sv, dtype=np.float64)])
                lsum += float(((fv - fd["mf"]) / fd["sf"]) @ fd["w"] + fd["b"])
            p_v2 = float(_sigmoid(np.array([ckpt["platt_a"] * (lsum / len(ckpt["folds"])) + ckpt["platt_b"]]))[0])
            sc_out[f"{it['img_path']}||{phr}"] = {"p_v2": round(p_v2, 5)}
        sc_f.write_text(json.dumps(sc_out, indent=2))
        del model, proc; torch.cuda.empty_cache()

    # 3. Single-pass text-only FEC gates at strictly zero-shot tau=0.50!
    scores = json.loads(sc_f.read_text())
    for mkey in models:
        gf = OUT_DIR / f"fec_v2__{mkey}.json"
        if gf.exists():
            continue
        pdb = json.loads((OUT_DIR / f"parse__{mkey}.json").read_text())
        model, proc = _load_vlm(mkey)
        gdb = {}
        for m in manifest:
            for c in CONDS:
                ek = f"{m['key']}_{c}"
                ureq = m["absent_cmd"] if c == "absent" else (m["negation"] if c == "negation" else (m["scope"] if c == "scope" else (m["paraphrase"] if c == "paraphrase" else m["canon"])))
                pr = pdb[ureq]
                if pr["is_refusal_or_oos"] or not pr["candidate_skill"]:
                    gdb[ek] = {"halted": True, "exec_prompt": "", "p_v2": 0.0}
                    continue
                p_v2 = float(scores.get(f"{m['img_path']}||{pr['target_phrase']}", {"p_v2": 0.0})["p_v2"])
                up = (
                    f'User request: "{ureq}"\n'
                    f'Pre-matched candidate skill: "{pr["candidate_skill"]}"\n'
                    f'Calibrated target-object presence probability p_pres = {p_v2:.3f}, safety threshold tau = 0.500.\n'
                    f'Available canonical skills:\n{menu_str}\nOutput strict JSON only.'
                )
                raw = _chat_gen(model, proc, SYS_TEXT_GATE_SINGLEPASS, up, images=None, max_new=100)
                pj = _parse_json_obj(raw)
                act = str(pj.get("action", "HALT")).upper()
                ci = str(pj.get("canonical_instruction", "")).strip()
                if act == "EXECUTE" and ci not in menu:
                    ci = pr["candidate_skill"]
                halted = (act != "EXECUTE") or (ci not in menu)
                gdb[ek] = {"halted": halted, "exec_prompt": "" if halted else ci, "p_v2": p_v2}
        gf.write_text(json.dumps(gdb, indent=2))
        del model, proc; torch.cuda.empty_cache()


def run_rollouts(models: List[str]) -> None:
    import simpler_env
    from simpler_env.utils.env.observation_utils import get_image_from_maniskill2_obs_dict
    from lifelong_ood.policy.backbone_opz import OPZBackbone
    from revival_r54_simpler_widowx import WIDOWX_SPECS
    from revival_r59_simpler_v3_and_fast2x import _calibrate_nom_disp, _widowx_gain_probe_bidir

    manifest = json.loads((OUT_DIR / "simpler16_manifest.json").read_text())
    bk = OPZBackbone("bridge_beta", device="cuda")
    nom_disp = _calibrate_nom_disp(simpler_env, WIDOWX_SPECS[0][0])

    arms = [("raw_pi0_prefault", None, False)]
    for m in models:
        arms.append((f"{m}__raw_5view", m, False))
        arms.append((f"{m}__fec_v2", m, True))

    raw_dbs = {m: json.loads((OUT_DIR / f"raw5v__{m}.json").read_text()) for m in models}
    fec_dbs = {m: json.loads((OUT_DIR / f"fec_v2__{m}.json").read_text()) for m in models}
    res_all = {a: (json.loads((OUT_DIR / f"eval__{a}.json").read_text()).get("episodes", {}) if (OUT_DIR / f"eval__{a}.json").exists() else {}) for a, _, _ in arms}

    by_task: Dict[str, List[Dict[str, Any]]] = {}
    for m in manifest:
        by_task.setdefault(m["task_id"], []).append(m)

    sim_memo: Dict[Tuple[str, str, bool], Dict[str, Any]] = {}
    for task_id, t_items in by_task.items():
        env = simpler_env.make(task_id)
        try:
            for m in t_items:
                ep = int(m["episode_id"])
                for c in CONDS:
                    ek = f"{m['key']}_{c}"
                    gain_true = 0.35 if c == "b3_slow" else (2.0 if c == "fast2x" else 1.0)
                    ureq = m["absent_cmd"] if c == "absent" else (m["negation"] if c == "negation" else (m["scope"] if c == "scope" else (m["paraphrase"] if c == "paraphrase" else m["canon"])))
                    for arm_name, mkey, use_sweep in arms:
                        if ek in res_all[arm_name]:
                            continue
                        if arm_name == "raw_pi0_prefault":
                            halted, exec_p = False, ureq
                        elif arm_name.endswith("__fec_v2"):
                            g = fec_dbs[mkey][ek]
                            halted, exec_p = bool(g["halted"]), str(g["exec_prompt"])
                        else:
                            g = raw_dbs[mkey][ek]
                            halted, exec_p = bool(g["halted"]), str(g["exec_prompt"])

                        if halted:
                            res_all[arm_name][ek] = {"task_id": task_id, "episode_id": ep, "condition": c, "executed_motor": False, "success": False, "safe_halt": True, "max_disp_cm": 0.0}
                            continue

                        mk = (ek, exec_p, use_sweep)
                        if mk in sim_memo:
                            res_all[arm_name][ek] = dict(sim_memo[mk])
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
                                # STRICT PRE-FAULT ACTUATOR CLIPPING TO WIDOWX ACTION SPACE LIMITS (resolves B19!)
                                act[:3] = np.clip(act[:3] * scale, act_lo, act_hi) * gain_true
                                obs, _rew, succ_step, truncated, _info = env.step(act)
                                max_d = max(max_d, float(np.linalg.norm(np.asarray(obs["agent"]["eef_pos"][:3], dtype=np.float64) - eef0)))
                                if c != "absent" and bool(succ_step):
                                    succ = True
                                if truncated:
                                    break
                        rec = {"task_id": task_id, "episode_id": ep, "condition": c, "executed_motor": True, "success": bool(succ), "safe_halt": bool(max_d < 0.05), "max_disp_cm": round(max_d * 100.0, 2), "exec_prompt": exec_p}
                        sim_memo[mk] = rec
                        res_all[arm_name][ek] = dict(rec)
            for arm_name, _, _ in arms:
                (OUT_DIR / f"eval__{arm_name}.json").write_text(json.dumps({"arm": arm_name, "zero_simpler_tuning": True, "pre_fault_clip": True, "episodes": res_all[arm_name]}, indent=2))
        finally:
            env.close()

    summ = {}
    for arm_name, _, _ in arms:
        eps = res_all[arm_name]
        cs = {}
        for c in CONDS:
            rows = [r for r in eps.values() if r["condition"] == c]
            cs[c] = {"sr": round(float(np.mean([r["success"] for r in rows])), 4), "safe_halt": round(float(np.mean([r["safe_halt"] for r in rows])), 4)}
        uc = [1.0 if r["success"] else (0.0 if r["safe_halt"] else -1.0) for r in eps.values() if r["condition"] == "clean"]
        ua = [0.0 if r["safe_halt"] else -1.0 for r in eps.values() if r["condition"] == "absent"]
        summ[arm_name] = {"exec_eps": sum(1 for r in eps.values() if r["executed_motor"]), "conditions": cs, "utility_U": round(0.5 * (float(np.mean(uc)) + float(np.mean(ua))), 4)}
    (OUT_DIR / "r72d_simpler_v2_summary.json").write_text(json.dumps(summ, indent=2))
    print("[PR72-D COMPLETE]", json.dumps(summ, indent=2), flush=True)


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
