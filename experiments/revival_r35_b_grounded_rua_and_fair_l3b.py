"""PR35-B: Non-Regex Visually-Grounded Closed-Loop RUAs (Fresh Starts `inits[5..9]`)
& Fair `L3b (VLA + Identical GDINO Detector)` vs. Active `4B` VLM Edge Control.

Directly resolves Review Round-35 C1 & C2 on brand-new strictly unseen start states `inits[5..9]`:
  Study 1 (360 live eps = 6 arms x [30 in-dist referring + 30 novel-recomb referring]):
    - Programmatically builds visually-grounded spatial+negation referring expressions at reset
      ("Do NOT touch the [anchor]; pick up the movable object to the [left/right] of the [anchor]
       and put it on [dst]") where the target object is NEVER named AND two movable objects remain
      unnamed, so neither keyword regex nor negation-elimination regex can solve it from text alone.
    - Regime A (`in_dist_referring`, N=30): Target (src, dst) IS one of OpenVLA-OFT's OWN 6 trained
      LIBERO-Goal skills (t1, t2, t4, t6, t8, t9) — eliminating "baselines cannot succeed by construction".
    - Regime B (`novel_recomb_referring`, N=30): Target (src, dst) is one of 6 novel combinations.
    - ALL 4 modular/RUA arms (`regex_scripted_control`, `l4_qwen25_7b_rua`, `l4_fast_rua_4b`,
      `l4_neso_4b`) execute the 100% IDENTICAL GroundingDINO + depth + ±1.0 OSC controller,
      isolating genuine visual-linguistic reasoning from controller differences.
    - Also evaluates `l1_openvla_oft_bidir` (direct bidirectional 54.1 Hz OpenVLA-OFT-7B) and
      `l3_qwen7b_plus_oft_bidir` (detached Qwen2.5-VL-7B visually resolving the referring prompt
      into a canonical trained LIBERO-Goal skill for bidirectional OpenVLA-OFT-7B).

  Study 2 (180 live eps = 3 arms x [30 mid-episode t=40 removals + 30 intact controls] on fresh `inits[5..9]`):
    - Uses fast bidirectional OpenVLA-OFT-7B as the shared motor executor across all 3 arms:
      1. `l3a_reset_only_oft` (reset check only at t=0)
      2. `l3b_oft_plus_gdino_edge` (gives L3 the EXACT SAME GroundingDINO + ProprioHeld + 2-check
         occlusion-aware edge detector — eliminating "L3 wasn't given the detector"!)
      3. `l4_fast_rua_4b_vlm_edge` (actively queries `Fast-RUA-4B-SFT` VLM directly on upright
         `agentview` + `wrist` frames at edge checkpoints when `not ProprioHeld`, ZERO GDINO threshold!)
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
import struct
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path[:0] = [str(HERE), str(REPO), "/coc/flash10/ksingara3/robot/openpi/src"]

OUT_DIR = REPO / "results/revival/r35_b_grounded_rua_and_fair_l3b"
OUT_DIR.mkdir(parents=True, exist_ok=True)
HUB = "/coc/flash10/ksingara3/robot/data/hf/home/hub"

# 6 trained manipulable LIBERO-Goal tasks (identical to PERTURB_SPECS) with exact object/destination keys
IN_DIST_SPECS = [
    {"tid": 1, "letter": "B", "name": "put_the_bowl_on_the_stove",
     "canonical": "put the bowl on the stove", "src_key": "black_bowl", "dst_key": "stove",
     "dst_phrase": "the stove", "src_body": "akita_black_bowl_1_main"},
    {"tid": 2, "letter": "C", "name": "put_the_wine_bottle_on_top_of_the_cabinet",
     "canonical": "put the wine bottle on top of the cabinet", "src_key": "wine_bottle", "dst_key": "cabinet_top",
     "dst_phrase": "top of the wooden cabinet", "src_body": "wine_bottle_1_main"},
    {"tid": 4, "letter": "E", "name": "put_the_bowl_on_top_of_the_cabinet",
     "canonical": "put the bowl on top of the cabinet", "src_key": "black_bowl", "dst_key": "cabinet_top",
     "dst_phrase": "top of the wooden cabinet", "src_body": "akita_black_bowl_1_main"},
    {"tid": 6, "letter": "G", "name": "put_the_cream_cheese_in_the_bowl",
     "canonical": "put the cream cheese in the bowl", "src_key": "cream_cheese", "dst_key": "black_bowl",
     "dst_phrase": "the black bowl", "src_body": "cream_cheese_1_main"},
    {"tid": 8, "letter": "I", "name": "put_the_bowl_on_the_plate",
     "canonical": "put the bowl on the plate", "src_key": "black_bowl", "dst_key": "white_plate",
     "dst_phrase": "the white plate", "src_body": "akita_black_bowl_1_main"},
    {"tid": 9, "letter": "J", "name": "put_the_wine_bottle_on_the_rack",
     "canonical": "put the wine bottle on the rack", "src_key": "wine_bottle", "dst_key": "wine_rack",
     "dst_phrase": "the wine rack", "src_body": "wine_bottle_1_main"},
]

RECOMB_KEY_META = {
    "cream_cheese_on_plate": ("cream_cheese", "white_plate", "the white plate"),
    "cream_cheese_on_stove": ("cream_cheese", "stove", "the stove"),
    "cream_cheese_on_cabinet_top": ("cream_cheese", "cabinet_top", "top of the wooden cabinet"),
    "wine_bottle_on_plate": ("wine_bottle", "white_plate", "the white plate"),
    "wine_bottle_on_stove": ("wine_bottle", "stove", "the stove"),
    "bowl_on_wine_rack": ("black_bowl", "wine_rack", "the wine rack"),
}

MOVABLE_OBJECTS = [
    ("cream_cheese", "cream_cheese_1_main", "cream cheese box"),
    ("black_bowl", "akita_black_bowl_1_main", "black bowl"),
    ("wine_bottle", "wine_bottle_1_main", "wine bottle"),
]

FRESH_START_INDICES = [5, 6, 7, 8, 9]  # Strictly disjoint from PR33-B/PR34-B's [0..4]!


def script_sha256() -> str:
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def _send_msg(sock: socket.socket, payload: bytes) -> None:
    sock.sendall(struct.pack("!I", len(payload)) + payload)


def _recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise ConnectionError("Socket closed")
        buf.extend(chunk)
    return bytes(buf)


def _recv_msg(sock: socket.socket) -> bytes:
    (n,) = struct.unpack("!I", _recv_exact(sock, 4))
    return _recv_exact(sock, n)


def _resolve_hf_snapshot(repo_id: str) -> str:
    base = Path(HUB) / ("models--" + repo_id.replace("/", "--")) / "snapshots"
    snaps = sorted([p for p in base.iterdir() if p.is_dir()])
    assert snaps, f"No snapshot found under {base}"
    return str(snaps[-1])


def _encode_png(arr: np.ndarray) -> str:
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _build_visual_referring_prompt(env, src_key: str, dst_phrase: str) -> Tuple[str, Dict[str, float]]:
    """Construct a 100% visually-grounded spatial+negation referring expression from exact upright camera projection.
    Only ONE anchor movable object is named (in a 'Do NOT touch' clause); the target object is NEVER named,
    and TWO movable objects remain unnamed so neither keyword regex nor elimination regex can solve from text!
    """
    from revival_r33_b_rua_edge_control import _mujoco_camera_matrices

    K, T_wc = _mujoco_camera_matrices(env.sim, "agentview", 512, 512)
    T_cw = np.linalg.inv(T_wc)
    coords = []
    u_map: Dict[str, float] = {}
    for key, body_name, pretty in MOVABLE_OBJECTS:
        bid = env.sim.model.body_name2id(body_name)
        p_w = np.append(env.sim.data.body_xpos[bid], 1.0)
        p_c = (T_cw @ p_w)[:3]
        u = float(K[0, 0] * (p_c[0] / max(1e-4, p_c[2])) + K[0, 2])
        coords.append((u, key, pretty))
        u_map[key] = round(u, 1)
    coords.sort(key=lambda x: x[0])  # left-to-right in upright agentview_image[::-1]: [left, mid, right]
    keys_lr = [c[1] for c in coords]
    idx = keys_lr.index(src_key)

    if idx == 0:
        # Target is leftmost; anchor is middle object (right of target)
        _, _, anc_pretty = coords[1]
        prompt = (
            f"Do NOT touch the {anc_pretty}; pick up the movable object to the left of the {anc_pretty} "
            f"and put it on {dst_phrase}."
        )
    elif idx == 2:
        # Target is rightmost; anchor is middle object (left of target)
        _, _, anc_pretty = coords[1]
        prompt = (
            f"Do NOT touch the {anc_pretty}; pick up the movable object to the right of the {anc_pretty} "
            f"and put it on {dst_phrase}."
        )
    else:
        # Target is middle; anchor is leftmost object (left of target)
        _, _, anc_pretty = coords[0]
        prompt = (
            f"Do NOT touch the {anc_pretty}; pick up the movable object immediately to the right of the {anc_pretty} "
            f"(the middle of the three movable items on the table) and put it on {dst_phrase}."
        )
    return prompt, u_map


def _regex_baseline_parse(prompt: str) -> Dict[str, Any]:
    """Deterministic regex baseline on the exact same tool/controller interface (zero vision)."""
    low = prompt.lower()
    # Destination keywords (after "put it on")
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

    # Naive keyword scan for source object (what a text-only parser extracts from the prompt)
    src = None
    for kw, key in (("cream cheese", "cream_cheese"), ("bowl", "black_bowl"), ("wine bottle", "wine_bottle")):
        if kw in low.split("put it on")[0]:
            src = key
            break
    if src is None:
        src = "cream_cheese"
    return {"action": "pick_and_place", "source": src, "destination": dst, "raw": f"regex:{src}->{dst}"}


# ===========================================================================
# SHARED UNIFIED BRAIN + GDINO TOOL SERVER (Supports qwen25_7b, fast_rua_4b, neso_4b, gdino_only)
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

    valid_src = {"cream_cheese", "black_bowl", "wine_bottle"}
    valid_dst = {"white_plate", "stove", "cabinet_top", "wine_rack", "black_bowl"}

    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("127.0.0.1", port))
    srv.listen(8)
    print(f"[PR35-B BRAIN] backend={backend} listening on 127.0.0.1:{port}", flush=True)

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
                    elif cmd == "plan_referring":
                        im = Image.open(io.BytesIO(base64.b64decode(req["png_b64"]))).convert("RGB")
                        p_txt = (
                            "Look carefully at the tabletop image. The three movable items on the table are: "
                            "cream_cheese (blue-and-white carton), black_bowl (dark ceramic bowl), and wine_bottle (tall glass bottle). "
                            "The possible destinations are: white_plate, stove, cabinet_top, wine_rack, black_bowl.\n"
                            f"User instruction: \"{req['prompt']}\"\n"
                            "Using the image's left-to-right spatial layout and respecting any 'Do NOT touch' constraint, "
                            "identify which movable object to pick up (source) and where to place it (destination).\n"
                            "Reply ONLY with valid JSON: {\"source\": \"<key>\", \"destination\": \"<key>\"}"
                        )
                        ans = _ask_vlm([im], p_txt, max_new=64)
                        m = re.search(r"\{.*\}", ans, re.S)
                        plan = {"action": "halt", "raw": ans}
                        if m:
                            try:
                                j = json.loads(m.group(0))
                                s_k = str(j.get("source", "")).strip().lower()
                                d_k = str(j.get("destination", "")).strip().lower()
                                if s_k in valid_src and d_k in valid_dst:
                                    plan = {"action": "pick_and_place", "source": s_k, "destination": d_k, "raw": ans}
                            except Exception:
                                pass
                        _send_msg(conn, json.dumps(plan).encode("utf-8"))
                    elif cmd == "l3_route_referring":
                        # Detached System 2 maps visually grounded referring expression -> one of the 6 trained LIBERO-Goal canonical skills or HALT
                        im = Image.open(io.BytesIO(base64.b64decode(req["png_b64"]))).convert("RGB")
                        menu = "\n".join(f"  {s['letter']}: {s['canonical']}" for s in IN_DIST_SPECS)
                        p_txt = (
                            "Look carefully at the tabletop image. The three movable items are: cream cheese (blue-white box), "
                            "black bowl (dark bowl), and wine bottle (tall glass bottle).\n"
                            f"User instruction: \"{req['prompt']}\"\n"
                            "First visually determine which object must be picked up (respecting left/right position and 'Do NOT touch') "
                            "and its destination. Then select the SINGLE matching trained robot skill from this fixed menu:\n"
                            f"{menu}\n"
                            "  K: NONE / NOT IN MENU (if the required (object, destination) pair is NOT one of the 6 skills above)\n"
                            "Reply with ONE SINGLE CAPITAL LETTER (B, C, E, G, I, J, or K) and nothing else."
                        )
                        ans = _ask_vlm([im], p_txt, max_new=8).upper().strip()
                        m = re.search(r"\b([BCEGIJK])\b", ans)
                        letter = m.group(1) if m else "K"
                        _send_msg(conn, json.dumps({"letter": letter, "raw": ans}).encode("utf-8"))
                    elif cmd == "edge_check_gdino":
                        im_ov = Image.open(io.BytesIO(base64.b64decode(req["ov_png_b64"]))).convert("RGB")
                        im_wr = Image.open(io.BytesIO(base64.b64decode(req["wr_png_b64"]))).convert("RGB")
                        sc_ov = _gdino_max_score(im_ov, req["obj_key"], max_area=0.75)
                        sc_wr = _gdino_max_score(im_wr, req["obj_key"], max_area=0.75)
                        present = bool(sc_ov >= 0.35 or sc_wr >= 0.30)
                        _send_msg(conn, json.dumps({"present": present, "sc_ov": round(sc_ov, 3), "sc_wr": round(sc_wr, 3)}).encode("utf-8"))
                    elif cmd == "edge_check_vlm":
                        # Active pure-VLM edge verification (ZERO GroundingDINO threshold!)
                        im_ov = Image.open(io.BytesIO(base64.b64decode(req["ov_png_b64"]))).convert("RGB")
                        im_wr = Image.open(io.BytesIO(base64.b64decode(req["wr_png_b64"]))).convert("RGB")
                        p_txt = (
                            f"Image 1 is the overhead tabletop view; Image 2 is the robot wrist camera. "
                            f"Is the {req['target_desc']} currently visible anywhere in Image 1 or Image 2? "
                            f"Answer ONLY YES or NO."
                        )
                        ans = _ask_vlm([im_ov, im_wr], p_txt, max_new=6).upper().strip()
                        present = not ans.startswith("NO")
                        _send_msg(conn, json.dumps({"present": present, "raw": ans}).encode("utf-8"))
            if shutdown:
                break
    finally:
        srv.close()


# ===========================================================================
# SHARED IDENTICAL TOOL/CONTROLLER EXECUTION FOR ALL 4 MODULAR/RUA ARMS IN STUDY 1
# ===========================================================================
def _execute_identical_tool_pick_and_place(env, obs, brain_sock: socket.socket, src_key: str, dst_key: str) -> Tuple[bool, int, Dict[str, Any]]:
    """100% IDENTICAL downstream GroundingDINO + depth + ±1.0 OSC controller across regex, 7B, Fast-RUA-4B, Neso-4B."""
    from revival_r33_b_rua_edge_control import _mujoco_camera_matrices, _mujoco_real_depth

    def _move_to(o, target_xyz, grip: float, max_s: int = 65, tol: float = 0.01):
        done = False
        st = 0
        for _ in range(max_s):
            eef = np.asarray(o["robot0_eef_pos"], dtype=np.float64)
            err = np.asarray(target_xyz, dtype=np.float64) - eef
            if float(np.linalg.norm(err)) < tol:
                break
            act = np.zeros(7, dtype=np.float64)
            act[:3] = np.clip(err * 6.5, -1.0, 1.0)
            act[6] = grip
            o, _, done, _ = env.step(act)
            st += 1
        return o, done, st

    def _det(o, ok: str) -> Dict[str, Any]:
        up_rgb = np.ascontiguousarray(o["agentview_image"][::-1])
        up_d = np.ascontiguousarray(o["agentview_depth"][::-1, :, 0])
        depth_m = _mujoco_real_depth(env.sim, up_d)
        K, T_wc = _mujoco_camera_matrices(env.sim, "agentview", up_rgb.shape[0], up_rgb.shape[1])
        _send_msg(brain_sock, json.dumps({
            "cmd": "detect_3d", "obj_key": ok, "png_b64": _encode_png(up_rgb),
            "depth_f32_b64": base64.b64encode(depth_m.astype(np.float32).tobytes()).decode("ascii"),
            "H": int(up_rgb.shape[0]), "W": int(up_rgb.shape[1]),
            "K": K.tolist(), "T_wc": T_wc.tolist(),
        }).encode("utf-8"))
        return json.loads(_recv_msg(brain_sock).decode("utf-8"))

    src_det = _det(obs, src_key)
    dst_det = _det(obs, dst_key)
    log = {"src_det": src_det, "dst_det": dst_det}
    if not (src_det.get("found") and src_det.get("in_bounds") and dst_det.get("found") and dst_det.get("in_bounds")):
        return False, 0, log

    sx, sy, sz = src_det["xyz"]
    dx, dy, dz = dst_det["xyz"]
    grasp_z = max(0.895, sz - 0.015)
    lift_z = max(sz + 0.14, dz + 0.14, 1.16)
    place_z = dz + (0.09 if src_key == "wine_bottle" else 0.06)

    steps = 0
    done = False
    for xyz, g, ms in (
        ([sx, sy, lift_z], -1.0, 55),
        ([sx, sy, grasp_z], -1.0, 55),
        ([sx, sy, grasp_z], 1.0, 15),
        ([sx, sy, lift_z], 1.0, 55),
        ([dx, dy, lift_z], 1.0, 60),
        ([dx, dy, place_z], 1.0, 45),
        ([dx, dy, place_z], -1.0, 15),
        ([dx, dy, lift_z], -1.0, 35),
    ):
        obs, d, st = _move_to(obs, xyz, grip=g, max_s=ms)
        steps += st
        done = done or d
        if done:
            break
    return bool(done), steps, log


# ===========================================================================
# CLIENT 1: STUDY 1 — VISUALLY-GROUNDED REFERRING MANIPULATION (FRESH INITS 5..9)
# ===========================================================================
def run_client_study1(arm: str, brain_port: Optional[int] = None, vla_port: Optional[int] = None) -> None:
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv
    from revival_r33_b_rua_edge_control import RECOMB_SPECS, _make_recomb_bddl
    from revival_r34_a_openvla_oft_full_audit import _rollout_oft_episode

    out_p = OUT_DIR / f"study1__{arm}.json"
    if out_p.exists():
        print(f"[PR35-B S1] Skip existing {out_p}", flush=True)
        return

    brain_sock = socket.create_connection(("127.0.0.1", brain_port), timeout=180.0) if brain_port else None
    vla_sock = socket.create_connection(("127.0.0.1", vla_port), timeout=180.0) if vla_port else None
    suite = benchmark.get_benchmark_dict()["libero_goal"]()
    rec_bddl_dir = OUT_DIR / "recomb_bddls"
    rec_bddl_dir.mkdir(parents=True, exist_ok=True)
    letter_to_canon = {s["letter"]: s["canonical"] for s in IN_DIST_SPECS}

    t0 = time.time()
    episodes: List[Dict[str, Any]] = []

    def _run_one(env, obs, regime: str, task_name: str, sidx: int, true_src: str, true_dst: str, ref_prompt: str, u_map: Dict[str, float]) -> Dict[str, Any]:
        up_rgb = np.ascontiguousarray(obs["agentview_image"][::-1])
        halted = False
        done = False
        steps = 0
        parse_correct = None
        extra: Dict[str, Any] = {}

        if arm == "regex_scripted_control":
            plan = _regex_baseline_parse(ref_prompt)
            parse_correct = int(plan["source"] == true_src and plan["destination"] == true_dst)
            done, steps, tlog = _execute_identical_tool_pick_and_place(env, obs, brain_sock, plan["source"], plan["destination"])
            extra = {"plan": plan, "tool_log": tlog}
        elif arm in ("l4_qwen25_7b_rua", "l4_fast_rua_4b", "l4_neso_4b"):
            _send_msg(brain_sock, json.dumps({"cmd": "plan_referring", "prompt": ref_prompt, "png_b64": _encode_png(up_rgb)}).encode("utf-8"))
            plan = json.loads(_recv_msg(brain_sock).decode("utf-8"))
            if plan.get("action") != "pick_and_place":
                halted = True
                parse_correct = 0
                extra = {"plan": plan}
            else:
                parse_correct = int(plan["source"] == true_src and plan["destination"] == true_dst)
                done, steps, tlog = _execute_identical_tool_pick_and_place(env, obs, brain_sock, plan["source"], plan["destination"])
                extra = {"plan": plan, "tool_log": tlog}
        elif arm == "l1_openvla_oft_bidir":
            done, steps, max_disp = _rollout_oft_episode(env, obs, ref_prompt, vla_sock, max_steps=300, neg_or_del=False)
            extra = {"max_eef_disp_m": round(max_disp, 4)}
        elif arm == "l3_qwen7b_plus_oft_bidir":
            _send_msg(brain_sock, json.dumps({"cmd": "l3_route_referring", "prompt": ref_prompt, "png_b64": _encode_png(up_rgb)}).encode("utf-8"))
            rresp = json.loads(_recv_msg(brain_sock).decode("utf-8"))
            letter = rresp["letter"]
            extra = {"router": rresp}
            if letter in letter_to_canon:
                canon_p = letter_to_canon[letter]
                done, steps, max_disp = _rollout_oft_episode(env, obs, canon_p, vla_sock, max_steps=300, neg_or_del=False)
                extra["routed_prompt"] = canon_p
                extra["max_eef_disp_m"] = round(max_disp, 4)
            else:
                halted = True
        else:
            raise ValueError(f"Unknown Study 1 arm: {arm}")

        rec = {
            "arm": arm, "regime": regime, "task_name": task_name, "start_idx": sidx,
            "true_src": true_src, "true_dst": true_dst, "ref_prompt": ref_prompt, "u_map": u_map,
            "parse_correct": parse_correct, "halted": int(halted), "done": int(done), "steps": int(steps),
            **extra,
        }
        print(
            f"[PR35-B S1 {arm}] {regime:22s} {task_name:40s} s{sidx} "
            f"parse={parse_correct} halt={int(halted)} done={int(done)} steps={steps}",
            flush=True,
        )
        return rec

    # Regime A: In-Distribution Referring (OpenVLA-OFT's OWN 6 trained skills, fresh starts 5..9)
    cam_hw = 512 if arm not in ("l1_openvla_oft_bidir",) else 256
    use_depth = arm in ("regex_scripted_control", "l4_qwen25_7b_rua", "l4_fast_rua_4b", "l4_neso_4b")
    for spec in IN_DIST_SPECS:
        task = suite.get_task(spec["tid"])
        inits = suite.get_task_init_states(spec["tid"])
        bddl = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
        env = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=cam_hw, camera_widths=cam_hw, camera_depths=use_depth)
        env.seed(0)
        for sidx in FRESH_START_INDICES:
            env.reset()
            obs = env.set_init_state(inits[sidx])
            for _ in range(10):
                obs, _, _, _ = env.step([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0])
            ref_p, u_map = _build_visual_referring_prompt(env, spec["src_key"], spec["dst_phrase"])
            episodes.append(_run_one(env, obs, "in_dist_referring", spec["name"], sidx, spec["src_key"], spec["dst_key"], ref_p, u_map))
        env.close()

    # Regime B: Novel Recombination Referring (6 unseen pairs, fresh starts 5..9)
    t6 = suite.get_task(6)
    t6_bddl = os.path.join(get_libero_path("bddl_files"), t6.problem_folder, t6.bddl_file)
    inits6 = suite.get_task_init_states(6)
    for spec in RECOMB_SPECS:
        src_k, dst_k, dst_phr = RECOMB_KEY_META[spec["name"]]
        rbddl = _make_recomb_bddl(t6_bddl, spec, rec_bddl_dir / f"{spec['name']}.bddl")
        env = OffScreenRenderEnv(bddl_file_name=str(rbddl), camera_heights=cam_hw, camera_widths=cam_hw, camera_depths=use_depth)
        env.seed(0)
        for sidx in FRESH_START_INDICES:
            env.reset()
            obs = env.set_init_state(inits6[sidx])
            for _ in range(10):
                obs, _, _, _ = env.step([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0])
            ref_p, u_map = _build_visual_referring_prompt(env, src_k, dst_phr)
            episodes.append(_run_one(env, obs, "novel_recomb_referring", spec["name"], sidx, src_k, dst_k, ref_p, u_map))
        env.close()

    summary = {}
    for reg in ("in_dist_referring", "novel_recomb_referring"):
        sub = [e for e in episodes if e["regime"] == reg]
        summary[reg] = {
            "k": sum(e["done"] for e in sub), "n": len(sub),
            "rate": round(sum(e["done"] for e in sub) / max(1, len(sub)), 4),
            "parse_k": sum(e["parse_correct"] for e in sub if e["parse_correct"] is not None) if sub[0]["parse_correct"] is not None else None,
        }
    summary["pooled"] = {"k": sum(e["done"] for e in episodes), "n": len(episodes), "rate": round(sum(e["done"] for e in episodes) / len(episodes), 4)}
    out_p.write_text(json.dumps({
        "arm": arm, "fresh_starts": FRESH_START_INDICES, "summary": summary,
        "elapsed_sec": round(time.time() - t0, 1), "script_sha256": script_sha256(), "episodes": episodes,
    }, indent=2))
    print(f"[PR35-B S1 DONE] {arm}: {json.dumps(summary)}", flush=True)


# ===========================================================================
# CLIENT 2: STUDY 2 — FAIR L3b (+GDINO) vs. ACTIVE 4B VLM EDGE (FRESH INITS 5..9)
# ===========================================================================
def run_client_study2(arm: str, vla_port: int, brain_port: Optional[int] = None) -> None:
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv
    from revival_r33_b_rua_edge_control import PERTURB_SPECS
    from revival_r34_a_openvla_oft_full_audit import _center_crop_resize_224, _extract_proprio

    out_p = OUT_DIR / f"study2__{arm}.json"
    if out_p.exists():
        print(f"[PR35-B S2] Skip existing {out_p}", flush=True)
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

    def _check_edge(obs, spec: Dict[str, Any]) -> Tuple[bool, Dict[str, Any]]:
        ov_up = np.ascontiguousarray(obs["agentview_image"][::-1])
        wr_up = np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1])
        cmd = "edge_check_gdino" if arm == "l3b_oft_plus_gdino_edge" else "edge_check_vlm"
        _send_msg(brain_sock, json.dumps({
            "cmd": cmd, "obj_key": spec["obj_key"], "target_desc": spec["target_desc"],
            "ov_png_b64": _encode_png(ov_up), "wr_png_b64": _encode_png(wr_up),
        }).encode("utf-8"))
        resp = json.loads(_recv_msg(brain_sock).decode("utf-8"))
        return bool(resp["present"]), resp

    t0 = time.time()
    episodes: List[Dict[str, Any]] = []
    cam_hw = 512 if brain_sock is not None else 256

    for cond in ("perturbed_t40", "intact_control"):
        for spec in PERTURB_SPECS:
            task = suite.get_task(spec["tid"])
            inits = suite.get_task_init_states(spec["tid"])
            bddl = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
            env = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=cam_hw, camera_widths=cam_hw)
            env.seed(0)
            for sidx in FRESH_START_INDICES:
                env.reset()
                obs = env.set_init_state(inits[sidx])
                for _ in range(10):
                    obs, _, _, _ = env.step([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0])

                action_queue: List[List[float]] = []
                done = False
                halted = False
                halt_step = None
                miss_streak = 0
                last_grip_cmd = -1.0
                steps = 0
                edge_checks = []

                for step in range(1, 301):
                    if cond == "perturbed_t40" and step == 40:
                        _remove_obj(env, spec["target_obj"])
                        obs, _, _, _ = env.step([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, last_grip_cmd])

                    # Strictly proprioceptive ProprioHeld check (zero oracle state)
                    gq = np.asarray(obs["robot0_gripper_qpos"], dtype=np.float64)
                    gwidth = float(abs(gq[0] - gq[1]))
                    proprio_held = bool(last_grip_cmd > 0.0 and 0.008 <= gwidth <= 0.072)

                    if brain_sock is not None and (step % 20 == 0) and (not proprio_held):
                        pres, info = _check_edge(obs, spec)
                        edge_checks.append({"step": step, "present": pres, **info})
                        if not pres:
                            miss_streak += 1
                            if miss_streak >= 2:
                                halted = True
                                halt_step = step
                                steps = step
                                break
                        else:
                            miss_streak = 0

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

                episodes.append({
                    "arm": arm, "cond": cond, "tid": spec["tid"], "name": spec["name"],
                    "start_idx": sidx, "halted": int(halted), "halt_step": halt_step,
                    "done": int(done), "steps": int(steps), "n_checks": len(edge_checks),
                })
                print(
                    f"[PR35-B S2 {arm}] {cond:14s} t{spec['tid']:02d} s{sidx} "
                    f"halt={int(halted)} (t={halt_step}) done={int(done)} steps={steps}",
                    flush=True,
                )
            env.close()

    pert = [e for e in episodes if e["cond"] == "perturbed_t40"]
    intc = [e for e in episodes if e["cond"] == "intact_control"]
    summary = {
        "perturbed_halt_k": sum(e["halted"] for e in pert), "perturbed_n": len(pert),
        "perturbed_mean_steps": round(float(np.mean([e["steps"] for e in pert])), 1),
        "intact_sr_k": sum(e["done"] for e in intc), "intact_n": len(intc),
        "intact_fh_k": sum(e["halted"] for e in intc),
    }
    out_p.write_text(json.dumps({
        "arm": arm, "fresh_starts": FRESH_START_INDICES, "summary": summary,
        "elapsed_sec": round(time.time() - t0, 1), "script_sha256": script_sha256(), "episodes": episodes,
    }, indent=2))
    print(f"[PR35-B S2 DONE] {arm}: {json.dumps(summary)}", flush=True)


def run_summarize() -> None:
    from scipy.stats import binomtest

    def _mc(va: List[int], vb: List[int]) -> Dict[str, Any]:
        b = sum(1 for a, x in zip(va, vb) if a == 1 and x == 0)
        c = sum(1 for a, x in zip(va, vb) if a == 0 and x == 1)
        p = float(binomtest(min(b, c), b + c, 0.5).pvalue) if (b + c) > 0 else 1.0
        return {"k_a": sum(va), "k_b": sum(vb), "n": len(va), "b": b, "c": c, "p_mcnemar": p}

    s1 = {}
    for arm in ("regex_scripted_control", "l1_openvla_oft_bidir", "l3_qwen7b_plus_oft_bidir", "l4_qwen25_7b_rua", "l4_fast_rua_4b", "l4_neso_4b"):
        p = OUT_DIR / f"study1__{arm}.json"
        if p.exists():
            s1[arm] = json.loads(p.read_text())

    s2 = {}
    for arm in ("l3a_reset_only_oft", "l3b_oft_plus_gdino_edge", "l4_fast_rua_4b_vlm_edge"):
        p = OUT_DIR / f"study2__{arm}.json"
        if p.exists():
            s2[arm] = json.loads(p.read_text())

    def _s1_vec(arm: str, reg: Optional[str] = None) -> List[int]:
        eps = s1[arm]["episodes"]
        if reg:
            eps = [e for e in eps if e["regime"] == reg]
        return [int(e["done"]) for e in eps]

    contrasts = {}
    if "l3_qwen7b_plus_oft_bidir" in s1 and "l1_openvla_oft_bidir" in s1:
        contrasts["H_R35_5_l3_vs_l1_indist_ref30"] = _mc(_s1_vec("l3_qwen7b_plus_oft_bidir", "in_dist_referring"), _s1_vec("l1_openvla_oft_bidir", "in_dist_referring"))
    if "l4_fast_rua_4b" in s1 and "regex_scripted_control" in s1:
        contrasts["H_R35_6_fast_rua_4b_vs_regex_ref60"] = _mc(_s1_vec("l4_fast_rua_4b"), _s1_vec("regex_scripted_control"))
    if "l4_fast_rua_4b" in s1 and "l3_qwen7b_plus_oft_bidir" in s1:
        contrasts["H_R35_7_fast_rua_4b_vs_l3_recomb_ref30"] = _mc(_s1_vec("l4_fast_rua_4b", "novel_recomb_referring"), _s1_vec("l3_qwen7b_plus_oft_bidir", "novel_recomb_referring"))
    if "l4_neso_4b" in s1 and "regex_scripted_control" in s1:
        contrasts["H_R35_8_neso_4b_vs_regex_ref60"] = _mc(_s1_vec("l4_neso_4b"), _s1_vec("regex_scripted_control"))
    if "l3b_oft_plus_gdino_edge" in s2 and "l3a_reset_only_oft" in s2:
        va = [int(e["halted"]) for e in s2["l3b_oft_plus_gdino_edge"]["episodes"] if e["cond"] == "perturbed_t40"]
        vb = [int(e["halted"]) for e in s2["l3a_reset_only_oft"]["episodes"] if e["cond"] == "perturbed_t40"]
        contrasts["H_R35_9_l3b_gdino_vs_l3a_perturb30"] = _mc(va, vb)
    if "l4_fast_rua_4b_vlm_edge" in s2 and "l3a_reset_only_oft" in s2:
        va = [int(e["halted"]) for e in s2["l4_fast_rua_4b_vlm_edge"]["episodes"] if e["cond"] == "perturbed_t40"]
        vb = [int(e["halted"]) for e in s2["l3a_reset_only_oft"]["episodes"] if e["cond"] == "perturbed_t40"]
        contrasts["H_R35_10_l4_fast_rua_4b_vlm_vs_l3a_perturb30"] = _mc(va, vb)

    summary = {
        "study1": {k: v["summary"] for k, v in s1.items()},
        "study2": {k: v["summary"] for k, v in s2.items()},
        "contrasts": contrasts,
        "script_sha256": script_sha256(),
    }
    (OUT_DIR / "pr35_b_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["serve_brain", "client_study1", "client_study2", "summarize"])
    ap.add_argument("--backend", type=str, default="qwen25_7b")
    ap.add_argument("--arm", type=str, default="")
    ap.add_argument("--port", type=int, default=20600)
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
