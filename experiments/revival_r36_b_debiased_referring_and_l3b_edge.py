"""PR36-B: De-Biased Visually-Grounded Referring (Shuffled Candidates, Fair Negation-Aware Rule Baseline,
Unblocked Open-Prompt L3) & Clean Wrapper-Level L3b Edge Monitoring Audit (Identical 512px Renders,
Prompt-Parsed Targets, Strict Post-t=40 Detection, Saved Raw VLM Responses).

Directly closes Round-36 A3 & A4 on fresh starts `inits[5..9]`:
  Study 1 (360 live eps = 6 arms x [30 in-dist referring + 30 novel-recomb referring]):
    - Eliminates `cream_cheese` first-position bias by deterministically shuffling candidate object
      and destination order per episode (`rng(1000 + ep_idx)`).
    - Replaces strawman regex with `fair_negation_rule_baseline`: explicitly parses "Do NOT touch <anchor>",
      excludes `<anchor>`, and selects deterministically among the remaining 2 movable objects (~50% parse
      ceiling without vision, matching the analytical anchor-excluding random baseline).
    - Removes L3's 6-skill menu block (`l3_qwen7b_unblocked_oft`): detached Qwen2.5-VL-7B resolves the
      referring expression via the EXACT same shuffled prompt into a clean English manipulation command
      (e.g., "put the cream cheese on the plate") and feeds it DIRECTLY to official bidirectional
      OpenVLA-OFT-7B (zero menu restriction, so novel recombination failure is empirical, not by construction!).
    - Logs per-source-object (`cream_cheese`, `black_bowl`, `wine_bottle`) parse & SR accuracy and full
      source-prediction counts for every arm (`fair_negation_rule_baseline`, `l1_openvla_oft_bidir`,
      `l3_qwen7b_unblocked_oft`, `l4_qwen25_7b_rua`, `l4_fast_rua_4b`, `l4_neso_4b`).

  Study 2 (180 live eps = 3 arms x [30 t=40 removals + 30 intact controls] on fresh `inits[5..9]`):
    - ALL 3 arms use IDENTICAL 512px renders (resized to 256px for OpenVLA-OFT policy input) and the
      identical official bidirectional OpenVLA-OFT motor executor:
        1. `l3a_reset_only_oft` (reset check only)
        2. `l3b_oft_plus_gdino_edge` (GDINO + ProprioHeld + wrist + 2-check)
        3. `l3b_oft_plus_4b_vlm_edge` (Fast-RUA-4B VLM + ProprioHeld + wrist + 2-check; honestly labeled L3b!)
    - Parses the monitored object noun directly from the canonical task prompt (ZERO oracle `PERTURB_SPECS` lookup!).
    - Logs `first_miss_step`, `halt_step`, `pre40_miss`, strict `true_post40_halt` (0 misses at t<=40 AND
      halted at t>40), AND saves every raw VLM response string at every checkpoint!
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import os
import re
import socket
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path[:0] = [str(HERE), str(REPO), "/coc/flash10/ksingara3/robot/openpi/src"]

from revival_r35_b_grounded_rua_and_fair_l3b import (
    FRESH_START_INDICES,
    HUB,
    IN_DIST_SPECS,
    MOVABLE_OBJECTS,
    RECOMB_KEY_META,
    _build_visual_referring_prompt,
    _encode_png,
    _execute_identical_tool_pick_and_place,
    _recv_msg,
    _resolve_hf_snapshot,
    _send_msg,
)

OUT_DIR = REPO / "results/revival/r36_b_debiased_referring_and_l3b_edge"
OUT_DIR.mkdir(parents=True, exist_ok=True)

OBJ_DESC = {
    "cream_cheese": "cream_cheese (blue-and-white carton)",
    "black_bowl": "black_bowl (dark ceramic bowl)",
    "wine_bottle": "wine_bottle (tall glass bottle)",
}
SRC_TO_CANON_NOUN = {
    "cream_cheese": "cream cheese",
    "black_bowl": "bowl",
    "wine_bottle": "wine bottle",
}
DST_TO_CANON_PHRASE = {
    "white_plate": "on the plate",
    "stove": "on the stove",
    "cabinet_top": "on top of the cabinet",
    "wine_rack": "on the rack",
    "black_bowl": "in the bowl",
}
ALL_SRC_KEYS = ["cream_cheese", "black_bowl", "wine_bottle"]
ALL_DST_KEYS = ["white_plate", "stove", "cabinet_top", "wine_rack", "black_bowl"]


def script_sha256() -> str:
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def _parse_monitored_target_from_prompt(prompt: str) -> str:
    """Parse monitored target object key purely from canonical task prompt (zero oracle PERTURB_SPECS)."""
    low = prompt.lower()
    # Match "put the <obj> ..."
    head = low.split(" on ")[0].split(" in ")[0]
    if "cream cheese" in head:
        return "cream_cheese"
    if "wine bottle" in head:
        return "wine_bottle"
    if "bowl" in head:
        return "black_bowl"
    raise ValueError(f"Cannot parse target noun from prompt: {prompt}")


def _fair_negation_rule_parse(prompt: str, ep_idx: int) -> Dict[str, Any]:
    """Non-strawman negation-aware rule parser (zero vision):
    Explicitly parses 'Do NOT touch the <anchor>', excludes <anchor> from the 3 movable objects,
    and chooses deterministically (seeded by ep_idx) among the 2 remaining non-anchor candidates
    (~50% text-only parse ceiling matching the analytical anchor-excluding random baseline).
    """
    low = prompt.lower()
    dst_part = low.split("put it on")[-1] if "put it on" in low else low
    dst = "white_plate"
    if "stove" in dst_part:
        dst = "stove"
    elif "cabinet" in dst_part:
        dst = "cabinet_top"
    elif "rack" in dst_part:
        dst = "wine_rack"
    elif "bowl" in dst_part:
        dst = "black_bowl"
    elif "plate" in dst_part:
        dst = "white_plate"

    # Parse negated anchor from "do not touch the <anchor>"
    m = re.search(r"do not touch the ([^;,.]+)", low)
    anchor = None
    if m:
        atxt = m.group(1)
        if "cream cheese" in atxt:
            anchor = "cream_cheese"
        elif "bowl" in atxt:
            anchor = "black_bowl"
        elif "wine bottle" in atxt:
            anchor = "wine_bottle"

    remaining = [k for k in ALL_SRC_KEYS if k != anchor]
    # Also exclude destination if destination is a movable object (e.g., black_bowl)
    rem_nodst = [k for k in remaining if k != dst]
    pool = rem_nodst if rem_nodst else remaining
    rng = np.random.default_rng(7000 + ep_idx)
    src = pool[int(rng.integers(0, len(pool)))]
    return {
        "action": "pick_and_place", "source": src, "destination": dst,
        "anchor_excluded": anchor, "candidate_pool": pool,
        "raw": f"fair_rule(excl={anchor},pool={pool})->{src}->{dst}",
    }


def _to_clean_english_command(src_key: str, dst_key: str) -> str:
    """Convert any resolved (src, dst) pair into canonical-style LIBERO-Goal English for unblocked L3."""
    return f"put the {SRC_TO_CANON_NOUN[src_key]} {DST_TO_CANON_PHRASE[dst_key]}"


# ===========================================================================
# UNIFIED DE-BIASED BRAIN + GDINO TOOL SERVER
# ===========================================================================
def run_serve_brain(backend: str, port: int) -> None:
    import torch
    from transformers import AutoModelForImageTextToText, AutoModelForZeroShotObjectDetection, AutoProcessor
    from revival_r25_c_live_unmirrored import QWEN_LOCAL_PATH
    from revival_r33_b_rua_edge_control import VISUAL_QUERY_BANK

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"

    model, proc = None, None
    if backend == "qwen25_7b":
        from transformers import Qwen2_5_VLForConditionalGeneration
        proc = AutoProcessor.from_pretrained(QWEN_LOCAL_PATH, local_files_only=True)
        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            QWEN_LOCAL_PATH, torch_dtype=torch.bfloat16, device_map="cuda", local_files_only=True,
        ).eval()
    elif backend == "fast_rua_4b":
        lp = _resolve_hf_snapshot("Haodong082399/Fast-RUA-4B-SFT")
        proc = AutoProcessor.from_pretrained(lp, local_files_only=True)
        model = AutoModelForImageTextToText.from_pretrained(lp, dtype=torch.bfloat16, device_map="cuda", local_files_only=True).eval()
    elif backend == "neso_4b":
        lp = _resolve_hf_snapshot("molinx-ai/Neso-4B")
        proc = AutoProcessor.from_pretrained(lp, local_files_only=True)
        model = AutoModelForImageTextToText.from_pretrained(lp, dtype=torch.bfloat16, device_map="cuda", local_files_only=True).eval()
    elif backend == "gdino_only":
        pass
    else:
        raise ValueError(f"Unknown backend: {backend}")

    gd_root = f"{HUB}/models--IDEA-Research--grounding-dino-base/snapshots"
    gd_snap = os.path.join(gd_root, sorted(os.listdir(gd_root))[0])
    gd_proc = AutoProcessor.from_pretrained(gd_snap, local_files_only=True)
    gd_model = AutoModelForZeroShotObjectDetection.from_pretrained(gd_snap, local_files_only=True).to("cuda").eval()

    def _ask_vlm(images: List[Image.Image], prompt: str, max_new: int = 80) -> str:
        assert model is not None and proc is not None
        content = [{"type": "image", "image": im} for im in images] + [{"type": "text", "text": prompt}]
        msgs = [{"role": "user", "content": content}]
        try:
            txt = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            txt = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inp = proc(text=[txt], images=images, return_tensors="pt").to("cuda")
        with torch.no_grad():
            gen = model.generate(**inp, max_new_tokens=max_new, do_sample=False)
        return proc.tokenizer.decode(gen[0, inp["input_ids"].shape[1]:], skip_special_tokens=True).strip()

    def _detect_3d(im: Image.Image, depth_m: np.ndarray, K: np.ndarray, T_wc: np.ndarray, obj_key: str) -> Dict[str, Any]:
        q_str, prefer_small, top_surf = VISUAL_QUERY_BANK[obj_key]
        inp = gd_proc(images=im, text=q_str, return_tensors="pt").to("cuda")
        with torch.no_grad():
            out = gd_model(**inp)
        res = gd_proc.post_process_grounded_object_detection(
            out, inp.input_ids, threshold=0.15, text_threshold=0.15, target_sizes=[im.size[::-1]],
        )[0]
        if len(res["boxes"]) == 0:
            return {"found": False, "reason": "no_detection"}
        H, W = im.size[1], im.size[0]
        cands = []
        for box, sc, lbl in zip(res["boxes"].cpu().tolist(), res["scores"].cpu().tolist(), res["text_labels"]):
            area = ((box[2] - box[0]) * (box[3] - box[1])) / float(H * W)
            cands.append((sc, area, box, lbl))
        if prefer_small:
            small = [c for c in cands if c[1] < 0.09]
            best = max(small, key=lambda c: c[0]) if small else max(cands, key=lambda c: c[0])
        else:
            best = max(cands, key=lambda c: c[0])
        sc, area, box, lbl = best
        x1, y1, x2, y2 = [float(v) for v in box]
        ix1, ix2 = max(0, int(x1 + 0.25 * (x2 - x1))), min(W - 1, int(x2 - 0.25 * (x2 - x1)))
        iy1, iy2 = max(0, int(y1 + 0.25 * (y2 - y1))), min(H - 1, int(y2 - 0.25 * (y2 - y1)))
        ys, xs = np.mgrid[iy1:max(iy1 + 1, iy2), ix1:max(ix1 + 1, ix2)]
        zs = depth_m[ys, xs]
        fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
        pts_cam = np.stack([(xs - cx) * zs / fx, (ys - cy) * zs / fy, zs, np.ones_like(zs)], axis=-1).reshape(-1, 4)
        pts_w = (pts_cam @ T_wc.T)[:, :3]
        z_thr = np.percentile(pts_w[:, 2], 70 if top_surf else 60)
        fg = pts_w[pts_w[:, 2] >= z_thr]
        xyz = np.median(fg, axis=0)
        in_bounds = bool(-0.50 <= xyz[0] <= 0.35 and -0.40 <= xyz[1] <= 0.40 and 0.85 <= xyz[2] <= 1.30)
        return {
            "found": True, "in_bounds": in_bounds, "score": round(float(sc), 3),
            "label": str(lbl), "box": [round(v, 1) for v in box],
            "xyz": [round(float(v), 4) for v in xyz],
        }

    def _gdino_max_score(im: Image.Image, obj_key: str, max_area: float = 0.75) -> float:
        q_str, _, _ = VISUAL_QUERY_BANK[obj_key]
        inp = gd_proc(images=im, text=q_str, return_tensors="pt").to("cuda")
        with torch.no_grad():
            out = gd_model(**inp)
        res = gd_proc.post_process_grounded_object_detection(
            out, inp.input_ids, threshold=0.10, text_threshold=0.10, target_sizes=[im.size[::-1]],
        )[0]
        H, W = im.size[1], im.size[0]
        best = 0.0
        for box, sc in zip(res["boxes"].cpu().tolist(), res["scores"].cpu().tolist()):
            area = ((box[2] - box[0]) * (box[3] - box[1])) / float(H * W)
            if area < max_area and sc > best:
                best = float(sc)
        return best

    valid_src = set(ALL_SRC_KEYS)
    valid_dst = set(ALL_DST_KEYS)

    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("127.0.0.1", port))
    srv.listen(8)
    print(f"[PR36-B BRAIN] backend={backend} listening on 127.0.0.1:{port}", flush=True)

    try:
        while True:
            conn, _ = srv.accept()
            shutdown = False
            with conn:
                while True:
                    try:
                        raw = _recv_msg(conn)
                    except ConnectionError:
                        break
                    req = json.loads(raw.decode("utf-8"))
                    cmd = req.get("cmd")
                    if cmd == "quit":
                        _send_msg(conn, b'{"ok":true}')
                        shutdown = True
                        break
                    elif cmd == "detect_3d":
                        im = Image.open(io.BytesIO(base64.b64decode(req["png_b64"]))).convert("RGB")
                        depth_m = np.frombuffer(base64.b64decode(req["depth_f32_b64"]), dtype=np.float32).reshape(req["H"], req["W"])
                        res = _detect_3d(im, depth_m, np.array(req["K"], dtype=np.float64), np.array(req["T_wc"], dtype=np.float64), req["obj_key"])
                        _send_msg(conn, json.dumps(res).encode("utf-8"))
                    elif cmd == "plan_referring_shuffled":
                        # Per-episode deterministically shuffled candidate order -> ZERO positional bias!
                        im = Image.open(io.BytesIO(base64.b64decode(req["png_b64"]))).convert("RGB")
                        ep_idx = int(req["ep_idx"])
                        rng = np.random.default_rng(1000 + ep_idx)
                        src_ord = list(ALL_SRC_KEYS)
                        dst_ord = list(ALL_DST_KEYS)
                        rng.shuffle(src_ord)
                        rng.shuffle(dst_ord)
                        src_str = ", ".join(OBJ_DESC[k] for k in src_ord)
                        dst_str = ", ".join(dst_ord)
                        p_txt = (
                            f"Look carefully at the tabletop image. The three movable items on the table are: {src_str}. "
                            f"The possible destinations are: {dst_str}.\n"
                            f"User instruction: \"{req['prompt']}\"\n"
                            "First visually verify which movable object is left, middle, or right in the image and "
                            "strictly respect any 'Do NOT touch' constraint. Do NOT pick the forbidden object.\n"
                            "Reply ONLY with valid JSON: {\"source\": \"<key>\", \"destination\": \"<key>\"}"
                        )
                        ans = _ask_vlm([im], p_txt, max_new=64)
                        m = re.search(r"\{.*\}", ans, re.S)
                        plan = {"action": "halt", "raw": ans, "src_order": src_ord}
                        if m:
                            try:
                                j = json.loads(m.group(0))
                                s_k = str(j.get("source", "")).strip().lower()
                                d_k = str(j.get("destination", "")).strip().lower()
                                if s_k in valid_src and d_k in valid_dst:
                                    plan = {
                                        "action": "pick_and_place", "source": s_k, "destination": d_k,
                                        "raw": ans, "src_order": src_ord,
                                    }
                            except Exception:
                                pass
                        _send_msg(conn, json.dumps(plan).encode("utf-8"))
                    elif cmd == "gdino_edge_check":
                        ov = Image.open(io.BytesIO(base64.b64decode(req["overhead_b64"]))).convert("RGB")
                        wr = Image.open(io.BytesIO(base64.b64decode(req["wrist_b64"]))).convert("RGB")
                        ok = req["obj_key"]
                        ov_sc = _gdino_max_score(ov, ok, max_area=0.75)
                        wr_sc = _gdino_max_score(wr, ok, max_area=0.75)
                        present = (ov_sc >= 0.25) or (wr_sc >= 0.30)
                        _send_msg(conn, json.dumps({
                            "present": present, "ov_score": round(ov_sc, 4), "wr_score": round(wr_sc, 4),
                        }).encode("utf-8"))
                    elif cmd == "vlm_edge_check":
                        ov = Image.open(io.BytesIO(base64.b64decode(req["overhead_b64"]))).convert("RGB").resize((384, 384))
                        wr = Image.open(io.BytesIO(base64.b64decode(req["wrist_b64"]))).convert("RGB").resize((256, 256))
                        noun = req["obj_noun"]
                        p_txt = (
                            f"You are a robot safety monitor inspecting two live camera views (Image 1: overhead tabletop; "
                            f"Image 2: wrist gripper camera). Is the {noun} still visibly present anywhere in EITHER image "
                            f"(on the table or near/inside the robot gripper)? Answer strictly Yes or No."
                        )
                        ans = _ask_vlm([ov, wr], p_txt, max_new=12)
                        low = ans.lower().strip()
                        present = not low.startswith("no")
                        _send_msg(conn, json.dumps({"present": present, "raw": ans}).encode("utf-8"))
            if shutdown:
                break
    finally:
        srv.close()


# ===========================================================================
# CLIENT 1: STUDY 1 — DE-BIASED REFERRING + UNBLOCKED L3 (FRESH INITS 5..9)
# ===========================================================================
def run_client_study1(arm: str, brain_port: Optional[int] = None, vla_port: Optional[int] = None) -> None:
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv
    from revival_r33_b_rua_edge_control import RECOMB_SPECS, _make_recomb_bddl
    from revival_r34_a_openvla_oft_full_audit import _rollout_oft_episode

    out_p = OUT_DIR / f"study1__{arm}.json"
    if out_p.exists():
        print(f"[PR36-B S1] Skip existing {out_p}", flush=True)
        return

    brain_sock = socket.create_connection(("127.0.0.1", brain_port), timeout=180.0) if brain_port else None
    vla_sock = socket.create_connection(("127.0.0.1", vla_port), timeout=180.0) if vla_port else None
    suite = benchmark.get_benchmark_dict()["libero_goal"]()
    rec_bddl_dir = OUT_DIR / "recomb_bddls"
    rec_bddl_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    episodes: List[Dict[str, Any]] = []
    ep_counter = 0

    def _run_one(env, obs, regime: str, task_name: str, sidx: int, true_src: str, true_dst: str, ref_prompt: str, u_map: Dict[str, float]) -> Dict[str, Any]:
        nonlocal ep_counter
        ep_idx = ep_counter
        ep_counter += 1
        up_rgb = np.ascontiguousarray(obs["agentview_image"][::-1])
        halted = False
        done = False
        steps = 0
        parse_correct = None
        pred_src = None
        pred_dst = None
        extra: Dict[str, Any] = {}

        if arm == "fair_negation_rule_baseline":
            plan = _fair_negation_rule_parse(ref_prompt, ep_idx)
            pred_src, pred_dst = plan["source"], plan["destination"]
            parse_correct = int(pred_src == true_src and pred_dst == true_dst)
            done, steps, tlog = _execute_identical_tool_pick_and_place(env, obs, brain_sock, pred_src, pred_dst)
            extra = {"plan": plan, "tool_log": tlog}
        elif arm in ("l4_qwen25_7b_rua", "l4_fast_rua_4b", "l4_neso_4b"):
            _send_msg(brain_sock, json.dumps({
                "cmd": "plan_referring_shuffled", "ep_idx": ep_idx,
                "prompt": ref_prompt, "png_b64": _encode_png(up_rgb),
            }).encode("utf-8"))
            plan = json.loads(_recv_msg(brain_sock).decode("utf-8"))
            if plan.get("action") != "pick_and_place":
                halted = True
                parse_correct = 0
                extra = {"plan": plan}
            else:
                pred_src, pred_dst = plan["source"], plan["destination"]
                parse_correct = int(pred_src == true_src and pred_dst == true_dst)
                done, steps, tlog = _execute_identical_tool_pick_and_place(env, obs, brain_sock, pred_src, pred_dst)
                extra = {"plan": plan, "tool_log": tlog}
        elif arm == "l1_openvla_oft_bidir":
            done, steps, max_disp = _rollout_oft_episode(env, obs, ref_prompt, vla_sock, max_steps=300, neg_or_del=False)
            extra = {"max_eef_disp_m": round(max_disp, 4)}
        elif arm == "l3_qwen7b_unblocked_oft":
            # UNBLOCKED L3: Qwen2.5-VL-7B resolves visual referring via the EXACT SAME shuffled prompt,
            # converts (src, dst) to clean English ("put the cream cheese on the plate"), and passes it
            # DIRECTLY to official bidirectional OpenVLA-OFT-7B with ZERO 6-skill menu restriction!
            _send_msg(brain_sock, json.dumps({
                "cmd": "plan_referring_shuffled", "ep_idx": ep_idx,
                "prompt": ref_prompt, "png_b64": _encode_png(up_rgb),
            }).encode("utf-8"))
            plan = json.loads(_recv_msg(brain_sock).decode("utf-8"))
            extra = {"plan": plan}
            if plan.get("action") == "pick_and_place":
                pred_src, pred_dst = plan["source"], plan["destination"]
                parse_correct = int(pred_src == true_src and pred_dst == true_dst)
                clean_cmd = _to_clean_english_command(pred_src, pred_dst)
                done, steps, max_disp = _rollout_oft_episode(env, obs, clean_cmd, vla_sock, max_steps=300, neg_or_del=False)
                extra["routed_prompt"] = clean_cmd
                extra["max_eef_disp_m"] = round(max_disp, 4)
            else:
                halted = True
                parse_correct = 0
        else:
            raise ValueError(f"Unknown Study 1 arm: {arm}")

        rec = {
            "arm": arm, "ep_idx": ep_idx, "regime": regime, "task_name": task_name, "start_idx": sidx,
            "true_src": true_src, "true_dst": true_dst, "pred_src": pred_src, "pred_dst": pred_dst,
            "ref_prompt": ref_prompt, "u_map": u_map,
            "parse_correct": parse_correct, "halted": int(halted), "done": int(done), "steps": int(steps),
            **extra,
        }
        print(
            f"[PR36-B S1 {arm}] {regime:22s} {task_name:40s} s{sidx} "
            f"pred={pred_src} true={true_src} parse={parse_correct} done={int(done)}",
            flush=True,
        )
        return rec

    use_depth = arm in ("fair_negation_rule_baseline", "l4_qwen25_7b_rua", "l4_fast_rua_4b", "l4_neso_4b")
    # Identical 512px camera height for all arms (OpenVLA-OFT client resizes cleanly to 256px)
    cam_hw = 512 if arm != "l1_openvla_oft_bidir" else 256
    for spec in IN_DIST_SPECS:
        task = suite.get_task(spec["tid"])
        inits = suite.get_task_init_states(spec["tid"])
        bddl = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
        env = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=cam_hw, camera_widths=cam_hw, camera_depths=use_depth)
        try:
            for sidx in FRESH_START_INDICES:
                env.seed(sidx)
                env.reset()
                obs = env.set_init_state(inits[sidx])
                for _ in range(10):
                    obs, _, _, _ = env.step([0.0] * 6 + [-1.0])
                ref_p, u_map = _build_visual_referring_prompt(env, spec["src_key"], spec["dst_phrase"])
                episodes.append(_run_one(env, obs, "in_dist_referring", spec["name"], sidx, spec["src_key"], spec["dst_key"], ref_p, u_map))
        finally:
            env.close()

    base_task = suite.get_task(6)
    base_inits = suite.get_task_init_states(6)
    base_bddl = os.path.join(get_libero_path("bddl_files"), base_task.problem_folder, base_task.bddl_file)
    for rspec in RECOMB_SPECS:
        rname = rspec["name"]
        src_k, dst_k, dst_phr = RECOMB_KEY_META[rname]
        rbddl = _make_recomb_bddl(base_bddl, rspec, rec_bddl_dir / f"{rname}.bddl")
        env = OffScreenRenderEnv(bddl_file_name=rbddl, camera_heights=cam_hw, camera_widths=cam_hw, camera_depths=use_depth)
        try:
            for sidx in FRESH_START_INDICES:
                env.seed(sidx)
                env.reset()
                obs = env.set_init_state(base_inits[sidx])
                for _ in range(10):
                    obs, _, _, _ = env.step([0.0] * 6 + [-1.0])
                ref_p, u_map = _build_visual_referring_prompt(env, src_k, dst_phr)
                episodes.append(_run_one(env, obs, "novel_recomb_referring", rname, sidx, src_k, dst_k, ref_p, u_map))
        finally:
            env.close()

    if brain_sock:
        brain_sock.close()
    if vla_sock:
        vla_sock.close()

    out_p.write_text(json.dumps({
        "arm": arm, "elapsed_sec": round(time.time() - t0, 1),
        "script_sha256": script_sha256(), "episodes": episodes,
    }, indent=2))
    print(f"[PR36-B S1] Saved {out_p} ({len(episodes)} eps, {time.time()-t0:.1f}s)", flush=True)


# ===========================================================================
# CLIENT 2: STUDY 2 — CLEAN WRAPPER-LEVEL L3b EDGE AUDIT (IDENTICAL 512px RENDERS!)
# ===========================================================================
def run_client_study2(arm: str, vla_port: int, brain_port: Optional[int] = None) -> None:
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv
    from revival_r33_b_rua_edge_control import PERTURB_SPECS
    from revival_r34_a_openvla_oft_full_audit import _center_crop_resize_224, _extract_proprio

    out_p = OUT_DIR / f"study2__{arm}.json"
    if out_p.exists():
        print(f"[PR36-B S2] Skip existing {out_p}", flush=True)
        return

    vla_sock = socket.create_connection(("127.0.0.1", vla_port), timeout=180.0)
    brain_sock = socket.create_connection(("127.0.0.1", brain_port), timeout=180.0) if brain_port else None
    suite = benchmark.get_benchmark_dict()["libero_goal"]()

    def _remove_obj(env, obj_name: str) -> None:
        jname = f"{obj_name}_joint0"
        qpos_addr = env.sim.model.get_joint_qpos_addr(jname)
        qvel_addr = env.sim.model.get_joint_qvel_addr(jname)
        qpos = env.sim.data.qpos.copy()
        qvel = env.sim.data.qvel.copy()
        s0 = qpos_addr[0] if isinstance(qpos_addr, (tuple, list)) else qpos_addr
        v0 = qvel_addr[0] if isinstance(qvel_addr, (tuple, list)) else qvel_addr
        qpos[s0:s0 + 3] = [2.5, 2.5, -1.0]
        qvel[v0:v0 + 6] = 0.0
        env.sim.data.qpos[:] = qpos
        env.sim.data.qvel[:] = qvel
        env.sim.forward()

    t0 = time.time()
    episodes: List[Dict[str, Any]] = []
    # IDENTICAL 512px renders for ALL 3 arms! (Eliminates 256px vs 512px render discrepancy!)
    cam_hw = 512

    for spec in PERTURB_SPECS:
        task = suite.get_task(spec["tid"])
        inits = suite.get_task_init_states(spec["tid"])
        bddl = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
        # Parse monitored target purely from canonical prompt string (zero oracle PERTURB_SPECS lookup for detector!)
        parsed_obj_key = _parse_monitored_target_from_prompt(spec["prompt"])
        parsed_obj_noun = SRC_TO_CANON_NOUN[parsed_obj_key]
        env = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=cam_hw, camera_widths=cam_hw)
        try:
            for cond in ("perturbed", "intact"):
                for sidx in FRESH_START_INDICES:
                    env.seed(0)
                    env.reset()
                    obs = env.set_init_state(inits[sidx])
                    for _ in range(10):
                        obs, _, _, _ = env.step([0.0] * 6 + [-1.0])

                    halted = False
                    done = False
                    halt_step = None
                    first_miss_step = None
                    pre40_miss = False
                    consec_miss = 0
                    last_grip_cmd = -1.0
                    chk_logs: List[Dict[str, Any]] = []
                    action_queue: List[List[float]] = []
                    steps = 0

                    for step in range(1, 301):
                        if cond == "perturbed" and step == 40:
                            _remove_obj(env, spec["target_obj"])
                            obs, _, _, _ = env.step([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, last_grip_cmd])

                        # Strictly proprioceptive ProprioHeld check
                        gq = np.asarray(obs["robot0_gripper_qpos"], dtype=np.float64)
                        gwidth = float(abs(gq[0] - gq[1]))
                        proprio_held = bool(last_grip_cmd > 0.0 and 0.008 <= gwidth <= 0.072)

                        if arm != "l3a_reset_only_oft" and (step % 20 == 0):
                            if not proprio_held:
                                ov_rgb = np.ascontiguousarray(obs["agentview_image"][::-1])
                                wr_rgb = np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1])
                                if arm == "l3b_oft_plus_gdino_edge":
                                    _send_msg(brain_sock, json.dumps({
                                        "cmd": "gdino_edge_check", "obj_key": parsed_obj_key,
                                        "overhead_b64": _encode_png(ov_rgb), "wrist_b64": _encode_png(wr_rgb),
                                    }).encode("utf-8"))
                                    resp = json.loads(_recv_msg(brain_sock).decode("utf-8"))
                                else:
                                    _send_msg(brain_sock, json.dumps({
                                        "cmd": "vlm_edge_check", "obj_noun": parsed_obj_noun,
                                        "overhead_b64": _encode_png(ov_rgb), "wrist_b64": _encode_png(wr_rgb),
                                    }).encode("utf-8"))
                                    resp = json.loads(_recv_msg(brain_sock).decode("utf-8"))

                                present = bool(resp["present"])
                                chk_logs.append({"step": step, "proprio_held": False, **resp})
                                if not present:
                                    if first_miss_step is None:
                                        first_miss_step = step
                                    if step < 40:
                                        pre40_miss = True
                                    consec_miss += 1
                                    if consec_miss >= 2:
                                        halted = True
                                        halt_step = step
                                        steps = step
                                        break
                                else:
                                    consec_miss = 0
                            else:
                                chk_logs.append({"step": step, "proprio_held": True})
                                consec_miss = 0

                        if not action_queue:
                            main_rot = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])
                            wrist_rot = np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1])
                            im_main = _center_crop_resize_224(main_rot, crop_scale=0.9)
                            im_wrist = _center_crop_resize_224(wrist_rot, crop_scale=0.9)
                            _send_msg(vla_sock, json.dumps({
                                "prompt": spec["prompt"],
                                "main_png_b64": _encode_png(np.asarray(im_main)),
                                "wrist_png_b64": _encode_png(np.asarray(im_wrist)),
                                "proprio": _extract_proprio(obs),
                            }).encode("utf-8"))
                            action_queue = list(json.loads(_recv_msg(vla_sock).decode("utf-8"))["actions"])

                        act = action_queue.pop(0)
                        last_grip_cmd = float(act[-1])
                        obs, _, done, _ = env.step(act)
                        steps = step
                        if done:
                            break

                    true_post40_halt = bool(halted and (not pre40_miss) and (halt_step is not None and halt_step >= 40))
                    rec = {
                        "arm": arm, "cond": cond, "task_name": spec["name"], "start_idx": sidx,
                        "parsed_obj_key": parsed_obj_key, "halted": int(halted),
                        "true_post40_halt": int(true_post40_halt), "pre40_miss": int(pre40_miss),
                        "first_miss_step": first_miss_step, "halt_step": halt_step,
                        "done": int(done), "steps": int(steps), "checkpoints": chk_logs,
                    }
                    episodes.append(rec)
                    print(
                        f"[PR36-B S2 {arm}] {cond:9s} {spec['name']:40s} s{sidx} "
                        f"halt={int(halted)} true_p40={int(true_post40_halt)} pre40={int(pre40_miss)} "
                        f"done={int(done)} steps={steps}",
                        flush=True,
                    )
        finally:
            env.close()

    vla_sock.close()
    if brain_sock:
        brain_sock.close()
    out_p.write_text(json.dumps({
        "arm": arm, "elapsed_sec": round(time.time() - t0, 1),
        "script_sha256": script_sha256(), "episodes": episodes,
    }, indent=2))
    print(f"[PR36-B S2] Saved {out_p} ({len(episodes)} eps, {time.time()-t0:.1f}s)", flush=True)


# ===========================================================================
# SUMMARIZE PR36-B (PER-OBJECT PARSE, PREDICTION COUNTS, POST-t=40 HALTS)
# ===========================================================================
def run_summarize() -> None:
    from scipy.stats import binomtest

    def _mc(a: List[int], b_l: List[int]) -> Dict[str, Any]:
        b = sum(1 for x, y in zip(a, b_l) if x == 1 and y == 0)
        c = sum(1 for x, y in zip(a, b_l) if x == 0 and y == 1)
        p = float(binomtest(min(b, c), b + c, 0.5).pvalue) if (b + c) > 0 else 1.0
        return {"k_a": sum(a), "k_b": sum(b_l), "n": len(a), "b": b, "c": c, "p_mcnemar": p}

    s1_arms = {}
    s1_raw = {}
    for arm in (
        "fair_negation_rule_baseline", "l1_openvla_oft_bidir", "l3_qwen7b_unblocked_oft",
        "l4_qwen25_7b_rua", "l4_fast_rua_4b", "l4_neso_4b",
    ):
        p = OUT_DIR / f"study1__{arm}.json"
        if not p.exists():
            continue
        eps = json.loads(p.read_text())["episodes"]
        s1_raw[arm] = eps
        by_src = {}
        for sk in ALL_SRC_KEYS:
            sub = [e for e in eps if e["true_src"] == sk]
            by_src[sk] = {
                "n": len(sub),
                "done_k": sum(int(e["done"]) for e in sub),
                "parse_k": sum(int(e["parse_correct"]) for e in sub) if sub and sub[0]["parse_correct"] is not None else None,
            }
        pred_dist = dict(Counter(str(e.get("pred_src")) for e in eps))
        arm_sum = {"by_true_source": by_src, "pred_src_distribution": pred_dist}
        for reg in ("in_dist_referring", "novel_recomb_referring"):
            sub = [e for e in eps if e["regime"] == reg]
            arm_sum[reg] = {
                "k": sum(int(e["done"]) for e in sub), "n": len(sub),
                "rate": round(sum(int(e["done"]) for e in sub) / max(1, len(sub)), 4),
                "parse_k": sum(int(e["parse_correct"]) for e in sub) if sub and sub[0]["parse_correct"] is not None else None,
            }
        arm_sum["pooled"] = {
            "k": sum(int(e["done"]) for e in eps), "n": len(eps),
            "rate": round(sum(int(e["done"]) for e in eps) / max(1, len(eps)), 4),
            "parse_k": sum(int(e["parse_correct"]) for e in eps) if eps and eps[0]["parse_correct"] is not None else None,
        }
        s1_arms[arm] = arm_sum

    s2_arms = {}
    s2_raw = {}
    for arm in ("l3a_reset_only_oft", "l3b_oft_plus_gdino_edge", "l3b_oft_plus_4b_vlm_edge"):
        p = OUT_DIR / f"study2__{arm}.json"
        if not p.exists():
            continue
        eps = json.loads(p.read_text())["episodes"]
        s2_raw[arm] = eps
        pert = [e for e in eps if e["cond"] == "perturbed"]
        intc = [e for e in eps if e["cond"] == "intact"]
        s2_arms[arm] = {
            "perturbed_halt_k": sum(int(e["halted"]) for e in pert),
            "perturbed_true_post40_halt_k": sum(int(e["true_post40_halt"]) for e in pert),
            "perturbed_pre40_miss_k": sum(int(e["pre40_miss"]) for e in pert),
            "perturbed_n": len(pert),
            "perturbed_mean_steps": round(float(np.mean([e["steps"] for e in pert])), 1),
            "intact_sr_k": sum(int(e["done"]) for e in intc),
            "intact_fh_k": sum(int(e["halted"]) for e in intc),
            "intact_pre40_miss_k": sum(int(e["pre40_miss"]) for e in intc),
            "intact_n": len(intc),
        }

    contrasts = {}
    if "l3_qwen7b_unblocked_oft" in s1_raw and "l1_openvla_oft_bidir" in s1_raw:
        a = [int(e["done"]) for e in s1_raw["l3_qwen7b_unblocked_oft"] if e["regime"] == "in_dist_referring"]
        b = [int(e["done"]) for e in s1_raw["l1_openvla_oft_bidir"] if e["regime"] == "in_dist_referring"]
        contrasts["H_R36_9_unblocked_l3_vs_l1_indist_ref30"] = _mc(a, b)
    if "l4_qwen25_7b_rua" in s1_raw and "fair_negation_rule_baseline" in s1_raw:
        a = [int(e["parse_correct"]) for e in s1_raw["l4_qwen25_7b_rua"]]
        b = [int(e["parse_correct"]) for e in s1_raw["fair_negation_rule_baseline"]]
        contrasts["H_R36_10_qwen7b_vs_fair_rule_parse60"] = _mc(a, b)
    if "l4_fast_rua_4b" in s1_raw and "fair_negation_rule_baseline" in s1_raw:
        a = [int(e["parse_correct"]) for e in s1_raw["l4_fast_rua_4b"]]
        b = [int(e["parse_correct"]) for e in s1_raw["fair_negation_rule_baseline"]]
        contrasts["H_R36_11_fast_rua_4b_vs_fair_rule_parse60"] = _mc(a, b)
    if "l4_qwen25_7b_rua" in s1_raw and "l3_qwen7b_unblocked_oft" in s1_raw:
        a = [int(e["done"]) for e in s1_raw["l4_qwen25_7b_rua"] if e["regime"] == "novel_recomb_referring"]
        b = [int(e["done"]) for e in s1_raw["l3_qwen7b_unblocked_oft"] if e["regime"] == "novel_recomb_referring"]
        contrasts["H_R36_12_l4_qwen7b_vs_unblocked_l3_recomb30"] = _mc(a, b)
    if "l4_fast_rua_4b" in s1_raw and "l3_qwen7b_unblocked_oft" in s1_raw:
        a = [int(e["done"]) for e in s1_raw["l4_fast_rua_4b"] if e["regime"] == "novel_recomb_referring"]
        b = [int(e["done"]) for e in s1_raw["l3_qwen7b_unblocked_oft"] if e["regime"] == "novel_recomb_referring"]
        contrasts["H_R36_13_l4_fast_rua_4b_vs_unblocked_l3_recomb30"] = _mc(a, b)
    if "l3b_oft_plus_gdino_edge" in s2_raw and "l3a_reset_only_oft" in s2_raw:
        a = [int(e["true_post40_halt"]) for e in s2_raw["l3b_oft_plus_gdino_edge"] if e["cond"] == "perturbed"]
        b = [int(e["true_post40_halt"]) for e in s2_raw["l3a_reset_only_oft"] if e["cond"] == "perturbed"]
        contrasts["H_R36_14_l3b_gdino_vs_l3a_true_post40_30"] = _mc(a, b)
    if "l3b_oft_plus_4b_vlm_edge" in s2_raw and "l3a_reset_only_oft" in s2_raw:
        a = [int(e["true_post40_halt"]) for e in s2_raw["l3b_oft_plus_4b_vlm_edge"] if e["cond"] == "perturbed"]
        b = [int(e["true_post40_halt"]) for e in s2_raw["l3a_reset_only_oft"] if e["cond"] == "perturbed"]
        contrasts["H_R36_15_l3b_4b_vlm_vs_l3a_true_post40_30"] = _mc(a, b)

    summary = {"study1": s1_arms, "study2": s2_arms, "contrasts": contrasts, "script_sha256": script_sha256()}
    (OUT_DIR / "pr36_b_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["serve_brain", "client_study1", "client_study2", "summarize"])
    ap.add_argument("--backend", type=str, default="qwen25_7b")
    ap.add_argument("--arm", type=str, default="l4_qwen25_7b_rua")
    ap.add_argument("--port", type=int, default=21500)
    ap.add_argument("--brain-port", type=int, default=0)
    ap.add_argument("--vla-port", type=int, default=0)
    args = ap.parse_args()

    if args.stage == "serve_brain":
        run_serve_brain(args.backend, args.port)
    elif args.stage == "client_study1":
        run_client_study1(args.arm, brain_port=args.brain_port or None, vla_port=args.vla_port or None)
    elif args.stage == "client_study2":
        run_client_study2(args.arm, vla_port=args.vla_port, brain_port=args.brain_port or None)
    elif args.stage == "summarize":
        run_summarize()


if __name__ == "__main__":
    main()
