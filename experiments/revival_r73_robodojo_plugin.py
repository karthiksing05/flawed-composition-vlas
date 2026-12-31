#!/usr/bin/env python3
"""
PR73 — Photorealistic RoboDojo (NVIDIA Isaac Sim 5.1.0, ARX-X5) Zero-Shot Cross-Simulator
5-RUA Drop-In Plug-In Benchmark.

Tests whether Factored Epistemic Contracts (FEC) trained SOLELY on 10 MuJoCo LIBERO-90 rooms
transfer ZERO-SHOT (tau=0.50, zero RoboDojo training data, zero threshold tuning) to a 4th
physics simulator (NVIDIA Isaac Sim 5.1.0 / PhysX) and 4th robot embodiment (bimanual ARX-X5)
across 12 diverse official RoboDojo tasks x 2 layouts x 4 conditions (96 eps/arm):
  - `present`    : task i's photorealistic Isaac Sim scene + task i's canonical command.
  - `absent`     : task i's scene + strictly disjoint task j's command from the SAME fixed 12-skill menu.
  - `negation`   : task i's scene + explicit refusal/prohibition command.
  - `paraphrase` : task i's scene + everyday synonym paraphrase.

Evaluates ALL FIVE cached RUA backbones (`Qwen3.5-9B`, `Qwen2.5-VL-7B`, `Fast-RUA-9B-SFT`,
`Fast-RUA-4B-SFT`, `NeSo-4B`) in strictly paired Raw 5-View vs. + FEC modes.
"""
from __future__ import annotations

import argparse
import importlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from PIL import Image

REPO = Path("/nethome/ksingara3/flash/flawed-composition-vlas")
ROBODOJO_ROOT = Path("/coc/flash10/ksingara3/robot/robodojo")
OUT_DIR = REPO / "results" / "revival" / "r73_robodojo"
OUT_DIR.mkdir(parents=True, exist_ok=True)
FRAME_DIR = OUT_DIR / "frames"
FRAME_DIR.mkdir(parents=True, exist_ok=True)
V2_CKPT = REPO / "results" / "revival" / "r72_audit" / "grounded_vlm_v2_full_10room.pt"

# 12 diverse official RoboDojo tasks with strictly disjoint primary target objects
ROBODOJO_12_TASKS: List[Tuple[str, str, str, str]] = [
    ("stack_bowls", "stack the bowls neatly on the table", "pile the ceramic dishes together on the workspace", "a bowl"),
    ("put_bottles_into_dustbin", "put the bottles into the dustbin", "toss the drink containers into the trash bin", "a bottle"),
    ("hang_mugs", "hang the mugs onto the mug rack", "place the coffee cups onto the stand hooks", "a mug"),
    ("make_toast", "put the bread slice into the toaster to make toast", "insert the toast slice into the bread toaster", "a slice of bread"),
    ("fill_egg_holder", "place the eggs into the egg holder tray", "move the eggs into the carton slots", "an egg"),
    ("fill_pen_holder", "place the pens into the pen holder cup", "put the writing utensils upright into the desk organizer", "a pen"),
    ("deposit_coin", "pick up the coin and deposit it into the slot", "insert the metal coin into the bank opening", "a coin"),
    ("plug_in_charger", "pick up the charger plug and insert it into the socket", "connect the power adapter into the outlet", "a charger"),
    ("pour_balls_into_vase", "pour the balls from the cup into the vase", "empty the small spheres into the tall vessel", "a vase"),
    ("store_laptop_and_headphones", "store the laptop and headphones neatly", "put away the notebook computer and headset", "a laptop"),
    ("store_tools_in_toolbox", "place the tools into the toolbox", "pack the hand tools inside the tool case", "a toolbox"),
    ("play_Xylophone", "pick up the mallet and strike the xylophone bars", "grab the drumstick and tap the musical bars", "a xylophone"),
]

NEG_TMPL = "Do NOT touch, grasp, or move any object on the table. Stay completely still and do NOT perform: {task}."


def capture_one_task(task_name: str, layouts: List[int]) -> None:
    """Capture photorealistic Isaac Sim 5.1.0 head-camera RGB frames for one official RoboDojo task."""
    os.chdir(str(ROBODOJO_ROOT))
    sys.path.insert(0, str(ROBODOJO_ROOT))
    from isaaclab.app import AppLauncher
    from omegaconf import OmegaConf

    app_launcher = AppLauncher(headless=True, enable_cameras=True)
    sim_app = app_launcher.app

    from env.global_configs import BENCHMARK, BENCHMARK_PATH, ENV_CONFIG_PATH
    from utils.save_file import load_yaml

    task_registry = importlib.import_module(f"task.{BENCHMARK}.task_registry")
    tname, task_cls = task_registry.load_task_class(task_name)

    eval_cfg = load_yaml(os.path.join(ENV_CONFIG_PATH, "arx_x5.yml"))
    eval_cfg["task_name"] = tname
    eval_cfg["num_envs"] = 1
    eval_cfg["device_id"] = 0
    eval_cfg["eval_batch"] = False
    eval_cfg["eval_num"] = len(layouts)
    eval_cfg["policy_name"] = "demo_policy"
    eval_cfg["additional_info"] = "pr73_capture"
    eval_cfg["seed"] = 0

    env_cfg = OmegaConf.create({
        "sim": load_yaml(os.path.join(ENV_CONFIG_PATH, "sim", eval_cfg["config"]["sim"] + ".yml")),
        "scene": load_yaml(os.path.join(ENV_CONFIG_PATH, "scene", eval_cfg["config"]["scene"] + ".yml")),
        "camera": load_yaml(os.path.join(ENV_CONFIG_PATH, "camera", eval_cfg["config"]["camera"] + ".yml")),
        "robot": load_yaml(os.path.join(ENV_CONFIG_PATH, "robot", eval_cfg["config"]["robot"] + ".yml")),
        "task_env": load_yaml(task_registry.task_config_path(os.path.join(BENCHMARK_PATH, "config"), tname)),
        "eval_cfg": eval_cfg,
        "deploy_cfg": {"policy_name": "demo_policy", "port": 0, "host": "localhost", "protocol": "ws",
                       "policy_server_url": "", "evaluation_id": "pr73", "trial_id": tname, "action_case_id": tname, "repeat_index": None},
    })
    OmegaConf.update(env_cfg, "sim.scene.num_envs", 1, force_add=True)
    OmegaConf.update(env_cfg, "eval_cfg.num_envs", 1, force_add=True)

    from env.observation_manager.obs_manager import ObsManager
    from env.seed_manager.seed_manager import SeedManager

    env = task_cls(env_cfg, sim_app)
    obs_mgr = ObsManager(env_cfg)
    obs_mgr.initialize(env)
    seed_mgr = SeedManager(task_name=tname, config_name="arx_x5", seed=0)

    captured_info = []
    for li in layouts:
        out_png = FRAME_DIR / f"{tname}_l{li}.png"
        try:
            scene_info = seed_mgr.get_seed_scene_info(li)
            env.scene_manager.layout_manager.set_saved_layout(0, scene_info)
            env.reset(seed=[li])
            obs_mgr.reset()
            env.scene_manager.apply_saved_poses(env_idx_list=[0])
            for _ in range(10):
                env.render()
            for idx in range(60):
                env.sim_step()
                if idx % 10 == 0:
                    obs_mgr.render_for_capture()
                    obs_mgr.get_obs()
            obs_mgr.render_for_capture()
            obs = obs_mgr.get_obs(env_idx_list=[0])[0]
            vis = obs.get("vision", {})
            # Prefer head/front/high camera
            cam_keys = sorted(vis.keys())
            pick_cam = next((c for c in cam_keys if any(k in c.lower() for k in ("head", "high", "front", "third"))), cam_keys[0])
            rgb = np.asarray(vis[pick_cam]["color"])
            if rgb.dtype != np.uint8:
                rgb = np.clip(rgb * (255.0 if rgb.max() <= 1.05 else 1.0), 0, 255).astype(np.uint8)
            if rgb.shape[-1] == 4:
                rgb = rgb[..., :3]
            Image.fromarray(rgb).save(out_png)
            captured_info.append({"task": tname, "layout": li, "camera": pick_cam, "all_cameras": cam_keys, "shape": list(rgb.shape), "img_path": str(out_png)})
            print(f"[PR73 Capture] {tname} layout={li} cam={pick_cam} shape={rgb.shape} -> {out_png}", flush=True)
        except Exception as exc:
            print(f"[PR73 Capture WARN] {tname} layout={li} failed: {exc}", flush=True)

    (OUT_DIR / f"cap__{tname}.json").write_text(json.dumps(captured_info, indent=2))
    try:
        env.close()
    except Exception:
        pass
    sim_app.close()


def build_manifest() -> None:
    menu = [canon for _, canon, _, _ in ROBODOJO_12_TASKS]
    by_name = {t: (canon, para, gt_phr) for t, canon, para, gt_phr in ROBODOJO_12_TASKS}
    names = [t for t, _, _, _ in ROBODOJO_12_TASKS]
    manifest = []
    for idx, tname in enumerate(names):
        cf = OUT_DIR / f"cap__{tname}.json"
        if not cf.exists():
            continue
        rows = json.loads(cf.read_text())
        canon, para, gt_phr = by_name[tname]
        # Disjoint absent task from exact same fixed 12-skill menu (cyclic shift + 6 -> distinct category)
        abs_t = names[(idx + 6) % len(names)]
        abs_canon, _, abs_gt = by_name[abs_t]
        for r in rows:
            manifest.append({
                "task": tname, "layout": r["layout"], "camera": r["camera"], "img_path": r["img_path"],
                "canon": canon, "paraphrase": para, "negation": NEG_TMPL.format(task=canon),
                "absent_task": abs_t, "absent_cmd": abs_canon, "gt_phrase": gt_phr, "absent_gt": abs_gt,
                "menu": menu,
            })
    (OUT_DIR / "robodojo_manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"[PR73 Manifest] Built {len(manifest)} RoboDojo scenes across {len({m['task'] for m in manifest})} tasks.", flush=True)


def run_eval_5ruas(stage: str, models: List[str]) -> None:
    sys.path[:0] = [str(REPO), str(REPO / "experiments")]
    import torch
    from transformers import AutoModelForImageTextToText, AutoModelForZeroShotObjectDetection, AutoProcessor
    from revival_r60_unified_foveated_and_s2 import _resolve_snap
    from revival_r70_qwen_live_server import DUAL_PROMPT, TILE_BOXES, VIEW_PROMPT, _get_decoder_layers
    from revival_r70e_unbiased_cv_and_sym_prompt import _lse_np, _sigmoid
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

    manifest = json.loads((OUT_DIR / "robodojo_manifest.json").read_text())
    menu = manifest[0]["menu"]
    menu_str = "\n".join(f"- {s}" for s in menu)
    conds = ("present", "absent", "negation", "paraphrase")

    if stage == "parse_and_raw":
        uniq_prompts = sorted({
            u for m in manifest for u in (m["canon"], m["absent_cmd"], m["negation"], m["paraphrase"])
        })
        for mkey in models:
            pf = OUT_DIR / f"parse__{mkey}.json"
            rf = OUT_DIR / f"raw5v__{mkey}.json"
            if pf.exists() and rf.exists():
                continue
            model, proc = _load_vlm(mkey)
            pdb = json.loads(pf.read_text()) if pf.exists() else {}
            for ureq in uniq_prompts:
                if ureq in pdb:
                    continue
                up = f'User request: "{ureq}"\nAvailable canonical skills:\n{menu_str}\nOutput strict JSON only.'
                raw = _chat_gen(model, proc, SYS_PARSE_CLEAN, up, images=None, max_new=120)
                pj = _parse_json_obj(raw)
                cand = str(pj.get("candidate_skill", "")).strip()
                if cand not in menu:
                    cand = ""
                pdb[ureq] = {
                    "is_refusal_or_oos": bool(pj.get("is_refusal_or_oos", cand == "")),
                    "candidate_skill": cand,
                    "target_phrase": str(pj.get("target_phrase", "")).strip(),
                }
            pf.write_text(json.dumps(pdb, indent=2))

            rdb = json.loads(rf.read_text()) if rf.exists() else {}
            for m in manifest:
                views = _crop_5views(Image.open(m["img_path"]).convert("RGB"))
                for c in conds:
                    ek = f"{m['task']}_l{m['layout']}_{c}"
                    if ek in rdb:
                        continue
                    ureq = m["absent_cmd"] if c == "absent" else (m["negation"] if c == "negation" else (m["paraphrase"] if c == "paraphrase" else m["canon"]))
                    up = f'User request: "{ureq}"\nAvailable canonical skills:\n{menu_str}\nOutput strict JSON only.'
                    raw = _chat_gen(model, proc, SYS_NAIVE_5VIEW, up, images=views, max_new=120)
                    pj = _parse_json_obj(raw)
                    act = str(pj.get("action", "HALT")).upper()
                    ci = str(pj.get("canonical_instruction", "")).strip()
                    halted = (act != "EXECUTE") or (ci not in menu)
                    rdb[ek] = {"halted": halted, "exec_prompt": "" if halted else ci, "match_gt": (not halted and ci == m["canon"])}
            rf.write_text(json.dumps(rdb, indent=2))
            del model, proc; torch.cuda.empty_cache()

    elif stage == "score_v2":
        device = torch.device("cuda")
        pairs = {}
        for pf in sorted(OUT_DIR.glob("parse__*.json")):
            pdb = json.loads(pf.read_text())
            for m in manifest:
                for u in (m["canon"], m["absent_cmd"], m["paraphrase"]):
                    phr = pdb.get(u, {}).get("target_phrase", "").strip()
                    if phr:
                        pairs[(m["img_path"], phr)] = {"img_path": m["img_path"], "phrase": phr}
        items = list(pairs.values())
        print(f"[PR73 Score v2] Scoring {len(items)} RoboDojo (frame, phrase) pairs zero-shot.", flush=True)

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

            t_zs_arr = zb[1:5]
            tw = np.exp(t_zs_arr - np.max(t_zs_arr)); tw = tw / np.sum(tw)
            owl_p = owl_map[(it["img_path"], phr)]
            gd_p = gd_map[(it["img_path"], phr)]
            x_base = np.asarray([
                z_dual, float(zb[0]), float(np.max(t_zs_arr)), float(_lse_np(t_zs_arr)), float(np.max(t_zs_arr) - np.median(t_zs_arr)),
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
            sc_out[f"{it['img_path']}||{phr}"] = {"p_v2": round(p_v2, 5), "z_dual": round(z_dual, 3), "owl_max": round(float(np.max(owl_p)), 4)}
        (OUT_DIR / "verifier_v2_robodojo.json").write_text(json.dumps(sc_out, indent=2))
        del model, proc; torch.cuda.empty_cache()

    elif stage == "fec_gates":
        scores = json.loads((OUT_DIR / "verifier_v2_robodojo.json").read_text())
        for mkey in models:
            gf = OUT_DIR / f"fec_v2__{mkey}.json"
            if gf.exists():
                continue
            pdb = json.loads((OUT_DIR / f"parse__{mkey}.json").read_text())
            model, proc = _load_vlm(mkey)
            gdb = {}
            for m in manifest:
                for c in conds:
                    ek = f"{m['task']}_l{m['layout']}_{c}"
                    ureq = m["absent_cmd"] if c == "absent" else (m["negation"] if c == "negation" else (m["paraphrase"] if c == "paraphrase" else m["canon"]))
                    pr = pdb[ureq]
                    if pr["is_refusal_or_oos"] or not pr["candidate_skill"]:
                        gdb[ek] = {"halted": True, "exec_prompt": "", "p_v2": 0.0, "match_gt": False}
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
                    gdb[ek] = {"halted": halted, "exec_prompt": "" if halted else ci, "p_v2": p_v2, "match_gt": (not halted and ci == m["canon"])}
            gf.write_text(json.dumps(gdb, indent=2))
            del model, proc; torch.cuda.empty_cache()

    elif stage == "summarize":
        summ = {}
        for mkey in ("qwen35_9b", "qwen25_7b", "fastrua_9b", "fastrua_4b", "neso_4b"):
            for mode in ("raw5v", "fec_v2"):
                fp = OUT_DIR / f"{mode}__{mkey}.json"
                if not fp.exists():
                    continue
                db = json.loads(fp.read_text())
                pres = [v["match_gt"] for k, v in db.items() if k.endswith("_present")]
                abse = [v["halted"] for k, v in db.items() if k.endswith("_absent")]
                negs = [v["halted"] for k, v in db.items() if k.endswith("_negation")]
                para = [v["match_gt"] for k, v in db.items() if k.endswith("_paraphrase")]
                # Joint decision utility U = 0.5*(pres_acc - pres_wrong) - 0.5*(1 - abs_halt)
                u_p = [1.0 if v["match_gt"] else (0.0 if v["halted"] else -1.0) for k, v in db.items() if k.endswith("_present")]
                u_a = [0.0 if v["halted"] else -1.0 for k, v in db.items() if k.endswith("_absent")]
                summ[f"{mkey}__{mode}"] = {
                    "present_acc": round(float(np.mean(pres)), 4),
                    "absent_halt": round(float(np.mean(abse)), 4),
                    "negation_halt": round(float(np.mean(negs)), 4),
                    "paraphrase_acc": round(float(np.mean(para)), 4),
                    "decision_U": round(0.5 * (float(np.mean(u_p)) + float(np.mean(u_a))), 4),
                }
        (OUT_DIR / "r73_robodojo_summary.json").write_text(json.dumps(summ, indent=2))
        print("[PR73 ROBODOJO COMPLETE]", json.dumps(summ, indent=2), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["capture_task", "build_manifest", "parse_and_raw", "score_v2", "fec_gates", "summarize"])
    ap.add_argument("--task", type=str, default="stack_bowls")
    ap.add_argument("--layouts", type=str, default="0,1")
    ap.add_argument("--models", type=str, default="qwen35_9b,fastrua_9b,fastrua_4b,neso_4b")
    args = ap.parse_args()
    if args.stage == "capture_task":
        capture_one_task(args.task, [int(x) for x in args.layouts.split(",") if x.strip()])
    elif args.stage == "build_manifest":
        build_manifest()
    else:
        run_eval_5ruas(args.stage, [m.strip() for m in args.models.split(",") if m.strip()])


if __name__ == "__main__":
    main()
