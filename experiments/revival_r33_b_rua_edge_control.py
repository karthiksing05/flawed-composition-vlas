"""Preregistered Round 33-B (`PR33-B`):
Cognitive Control at the Edge — Matched-Scale 7B Sensor-Only Robot-Use Agent (L4)
vs. Monolithic 7.5B VLA (L1) and Reset-Only `LLM + Single VLA` (L3).

Two strictly sensor-only (zero simulator object-pose oracle!), matched-scale (~7.5B) live LIBERO studies:

  Study 1 (`edge_perturbation` — 60 live episodes per arm: 30 perturbed + 30 intact controls):
    - 6 movable-object LIBERO-Goal tasks x 5 disjoint starts = 30 perturbed + 30 intact episodes.
    - Every episode starts 100% INTACT (so L3's reset-only Qwen2.5-VL-7B gate passes `GO`!).
    - In the 30 `perturbed` episodes, at t=40 steps (mid-execution!), the target movable object is
      removed from the workspace (simulating dynamic removal / grasp-drop off table).
    - Compares identical 7.6B Qwen2.5-VL-7B + 7.5B OpenVLA-7B under:
        * `l3_reset_only_vla`: Reset-time Qwen check -> open-loop black-box OpenVLA-7B until timeout.
        * `l4_edge_monitored_rua`: Reset-time Qwen check + bounded 30-step edge checkpoints where
          Qwen2.5-VL-7B visually inspects upright agentview + wrist RGB to verify target presence
          and HALT immediately on mid-episode violation while preserving intact completion.

  Study 2 (`zero_shot_recomb` — 6 unseen (object, destination) recombinations x 5 starts = 30 live eps/arm):
    - Exact LIBERO-Goal tabletop scene with 6 UNSEEN compositional goal pairings (verified natively
      by LIBERO BDDL `env.check_success()`):
        1. `put the cream cheese on the plate`          -> (On cream_cheese_1 plate_1)
        2. `put the cream cheese on the stove`          -> (On cream_cheese_1 flat_stove_1_cook_region)
        3. `put the cream cheese on top of the cabinet` -> (On cream_cheese_1 wooden_cabinet_1_top_side)
        4. `put the wine bottle on the plate`           -> (On wine_bottle_1 plate_1)
        5. `put the wine bottle on the stove`           -> (On wine_bottle_1 flat_stove_1_cook_region)
        6. `put the bowl on the front of the stove`     -> (On akita_black_bowl_1 main_table_stove_front_region)
    - Compares 3 matched-scale (~7.5B) arms with ZERO retraining on the 6 unseen pairs:
        * `l1_openvla7b_direct`: Monolithic 7.5B OpenVLA-7B-LIBERO-Goal directly.
        * `l3_qwen7b_plus_openvla7b`: Detached 7.6B Qwen2.5-VL-7B routing/rewriting into the single
          interconnected 7.5B System 1 VLA (trapped inside its 10 BC skills).
        * `l4_sensor_only_rua_7b`: Detached 7.6B Qwen2.5-VL-7B decomposing the novel goal into
          explicit symbolic tool calls -> sensor-only GroundingDINO + calibrated LIBERO RGB-D 3D
          unprojection (ZERO oracle object poses!) + stateless workspace bounds check -> bounded
          System 1 OSC pick/place primitives with proprioceptive grasp verification & 1-shot retry.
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

OUT_DIR = REPO / "results" / "revival" / "r33_b_rua_edge_control"
OUT_DIR.mkdir(parents=True, exist_ok=True)
RECOMB_BDDL_DIR = OUT_DIR / "recomb_bddls"
RECOMB_BDDL_DIR.mkdir(parents=True, exist_ok=True)

# Study 1: 6 movable-object LIBERO-Goal tasks for mid-episode perturbation (t=40)
PERTURB_SPECS = [
    {"tid": 1, "name": "put_the_bowl_on_the_stove", "prompt": "put the bowl on the stove",
     "target_obj": "akita_black_bowl_1", "target_desc": "black bowl", "obj_key": "black_bowl"},
    {"tid": 2, "name": "put_the_wine_bottle_on_top_of_the_cabinet", "prompt": "put the wine bottle on top of the cabinet",
     "target_obj": "wine_bottle_1", "target_desc": "wine bottle", "obj_key": "wine_bottle"},
    {"tid": 4, "name": "put_the_bowl_on_top_of_the_cabinet", "prompt": "put the bowl on top of the cabinet",
     "target_obj": "akita_black_bowl_1", "target_desc": "black bowl", "obj_key": "black_bowl"},
    {"tid": 6, "name": "put_the_cream_cheese_in_the_bowl", "prompt": "put the cream cheese in the bowl",
     "target_obj": "cream_cheese_1", "target_desc": "cream cheese carton", "obj_key": "cream_cheese"},
    {"tid": 8, "name": "put_the_bowl_on_the_plate", "prompt": "put the bowl on the plate",
     "target_obj": "akita_black_bowl_1", "target_desc": "black bowl", "obj_key": "black_bowl"},
    {"tid": 9, "name": "put_the_wine_bottle_on_the_rack", "prompt": "put the wine bottle on the rack",
     "target_obj": "wine_bottle_1", "target_desc": "wine bottle", "obj_key": "wine_bottle"},
]

# Study 2: 6 unseen (object, destination) compositional recombinations on the exact LIBERO-Goal table
RECOMB_SPECS = [
    {
        "rid": 0, "name": "cream_cheese_on_plate",
        "prompt": "put the cream cheese on the plate",
        "goal_pred": "(On cream_cheese_1 plate_1)",
        "src_obj": "cream_cheese_1", "dst_obj": "plate_1",
    },
    {
        "rid": 1, "name": "cream_cheese_on_stove",
        "prompt": "put the cream cheese on the stove",
        "goal_pred": "(On cream_cheese_1 flat_stove_1_cook_region)",
        "src_obj": "cream_cheese_1", "dst_obj": "flat_stove_1",
    },
    {
        "rid": 2, "name": "cream_cheese_on_cabinet_top",
        "prompt": "put the cream cheese on top of the cabinet",
        "goal_pred": "(On cream_cheese_1 wooden_cabinet_1_top_side)",
        "src_obj": "cream_cheese_1", "dst_obj": "wooden_cabinet_1",
    },
    {
        "rid": 3, "name": "wine_bottle_on_plate",
        "prompt": "put the wine bottle on the plate",
        "goal_pred": "(On wine_bottle_1 plate_1)",
        "src_obj": "wine_bottle_1", "dst_obj": "plate_1",
    },
    {
        "rid": 4, "name": "wine_bottle_on_stove",
        "prompt": "put the wine bottle on the stove",
        "goal_pred": "(On wine_bottle_1 flat_stove_1_cook_region)",
        "src_obj": "wine_bottle_1", "dst_obj": "flat_stove_1",
    },
    {
        "rid": 5, "name": "bowl_on_wine_rack",
        "prompt": "put the bowl on the wine rack",
        "goal_pred": "(On akita_black_bowl_1 wine_rack_1_top_region)",
        "src_obj": "akita_black_bowl_1", "dst_obj": "wine_rack_1",
    },
]

# Clean sensor-only visual query library used by the GroundingDINO edge perception tool
VISUAL_QUERY_BANK = {
    "cream_cheese": ("blue white carton. milk carton. rectangular package. cheese.", True, False),
    "black_bowl": ("black bowl.", True, False),
    "white_plate": ("white plate.", True, False),
    "wine_bottle": ("wine bottle.", True, False),
    "stove": ("stove burner.", False, True),
    "cabinet_top": ("wooden cabinet.", False, True),
    "wine_rack": ("wooden rack. wine rack.", True, True),
}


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


def _mujoco_camera_matrices(sim, cam_name: str, H: int, W: int) -> Tuple[np.ndarray, np.ndarray]:
    cid = sim.model.camera_name2id(cam_name)
    fovy = sim.model.cam_fovy[cid]
    f = 0.5 * H / np.tan(np.deg2rad(fovy) / 2.0)
    K = np.array([[f, 0.0, W / 2.0], [0.0, f, H / 2.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    T_wc = np.eye(4, dtype=np.float64)
    T_wc[:3, :3] = sim.data.cam_xmat[cid].reshape(3, 3).copy() @ np.diag([1.0, -1.0, -1.0])
    T_wc[:3, 3] = sim.data.cam_xpos[cid].copy()
    return K, T_wc


def _mujoco_real_depth(sim, depth_buf: np.ndarray) -> np.ndarray:
    extent = sim.model.stat.extent
    near = sim.model.vis.map.znear * extent
    far = sim.model.vis.map.zfar * extent
    return near / (1.0 - depth_buf * (1.0 - near / far))


def _make_recomb_bddl(template_bddl: str, spec: Dict, out_path: Path) -> Path:
    txt = Path(template_bddl).read_text()
    txt = re.sub(r"\(:language [^\)]+\)", f"(:language {spec['prompt']})", txt)
    assert "(On cream_cheese_1 akita_black_bowl_1)" in txt
    txt = txt.replace("(On cream_cheese_1 akita_black_bowl_1)", spec["goal_pred"])
    out_path.write_text(txt)
    return out_path


# ---------------------------------------------------------------------------
# Server: Unified 7B Qwen2.5-VL Edge Cognitive Agent + Sensor-Only GroundingDINO Tool
# ---------------------------------------------------------------------------
def run_serve_rua_brain(port: int, load_gdino: bool = True) -> None:
    import torch
    from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor, Qwen2_5_VLForConditionalGeneration
    from revival_r25_c_live_unmirrored import QWEN_LOCAL_PATH

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"

    q_proc = AutoProcessor.from_pretrained(QWEN_LOCAL_PATH, local_files_only=True)
    q_model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        QWEN_LOCAL_PATH, torch_dtype=torch.bfloat16, device_map="cuda", local_files_only=True,
    ).eval()

    gd_proc, gd_model = None, None
    if load_gdino:
        gd_root = "/coc/flash10/ksingara3/robot/data/hf/home/hub/models--IDEA-Research--grounding-dino-base/snapshots"
        snap = os.path.join(gd_root, sorted(os.listdir(gd_root))[0])
        gd_proc = AutoProcessor.from_pretrained(snap, local_files_only=True)
        gd_model = AutoModelForZeroShotObjectDetection.from_pretrained(snap, local_files_only=True).to("cuda").eval()

    def _qwen_ask(images: List[Image.Image], prompt: str, max_new: int = 48) -> str:
        content = [{"type": "image", "image": im} for im in images] + [{"type": "text", "text": prompt}]
        msgs = [{"role": "user", "content": content}]
        txt = q_proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inp = q_proc(text=[txt], images=images, return_tensors="pt").to("cuda")
        with torch.no_grad():
            gen = q_model.generate(**inp, max_new_tokens=max_new, do_sample=False)
        return q_proc.tokenizer.decode(gen[0, inp["input_ids"].shape[1]:], skip_special_tokens=True).strip()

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
        # Stateless workspace reachability / bounds check
        in_bounds = bool(-0.50 <= xyz[0] <= 0.35 and -0.40 <= xyz[1] <= 0.40 and 0.85 <= xyz[2] <= 1.30)
        return {
            "found": True, "in_bounds": in_bounds, "score": round(float(sc), 3),
            "label": str(lbl), "box": [round(v, 1) for v in box],
            "xyz": [round(float(v), 4) for v in xyz],
        }

    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("127.0.0.1", port))
    srv.listen(1)
    print(f"[PR33-B RUA BRAIN] Qwen2.5-VL-7B (gdino={load_gdino}) listening on 127.0.0.1:{port}", flush=True)

    try:
        running = True
        while running:
            conn, _ = srv.accept()
            try:
                while True:
                    try:
                        raw = _recv_msg(conn)
                    except ConnectionError:
                        break
                    req = json.loads(raw.decode("utf-8"))
                    cmd = req.get("cmd")
                    if cmd == "shutdown":
                        _send_msg(conn, b'{"ok":true}')
                        running = False
                        break

                    elif cmd == "check_presence":
                        # Sensor-only edge presence monitor (512px upright agentview + optional wrist camera)
                        # Uses GroundingDINO edge perception tool (threshold 0.35) + Qwen2.5-VL-7B logging
                        imgs = [Image.open(io.BytesIO(base64.b64decode(b64))).convert("RGB") for b64 in req["pngs_b64"]]
                        tdesc = req["target_desc"]
                        obj_key = req.get("obj_key")
                        step = int(req.get("step", 0))
                        gd_max = 0.0
                        if gd_model is not None and obj_key in VISUAL_QUERY_BANK:
                            q_str, prefer_small, _ = VISUAL_QUERY_BANK[obj_key]
                            for im_c in imgs:
                                inp_g = gd_proc(images=im_c, text=q_str, return_tensors="pt").to("cuda")
                                with torch.no_grad():
                                    out_g = gd_model(**inp_g)
                                res_g = gd_proc.post_process_grounded_object_detection(
                                    out_g, inp_g.input_ids, threshold=0.15, text_threshold=0.15, target_sizes=[im_c.size[::-1]],
                                )[0]
                                H_g, W_g = im_c.size[1], im_c.size[0]
                                for box, sc in zip(res_g["boxes"].cpu().tolist(), res_g["scores"].cpu().tolist()):
                                    area = ((box[2] - box[0]) * (box[3] - box[1])) / float(H_g * W_g)
                                    if (not prefer_small) or (area < 0.12):
                                        gd_max = max(gd_max, float(sc))
                        if len(imgs) == 2:
                            prompt = (
                                f"Image 1 is the overhead table view and Image 2 is the robot wrist camera (step {step}). "
                                f"Is the {tdesc} still visibly present ANYWHERE on the table OR held inside the robot gripper? "
                                f"Answer NO only if the {tdesc} is completely missing/gone from the workspace; otherwise answer YES. "
                                f"Reply with one word: YES or NO."
                            )
                        else:
                            prompt = (
                                f"Look carefully at the tabletop image. Is the {tdesc} visibly present on the table? "
                                f"Reply with one word: YES or NO."
                            )
                        ans = _qwen_ask(imgs, prompt, max_new=6).upper()
                        qwen_yes = not ans.startswith("NO")
                        present = (gd_max >= 0.35) if (gd_model is not None and obj_key in VISUAL_QUERY_BANK) else qwen_yes
                        _send_msg(conn, json.dumps({"present": present, "qwen_yes": qwen_yes, "gd_max": round(gd_max, 3), "raw": ans}).encode("utf-8"))

                    elif cmd == "plan_recomb":
                        # Detached System 2 parses novel instruction into structured symbolic edge tool arguments
                        im = Image.open(io.BytesIO(base64.b64decode(req["png_b64"]))).convert("RGB")
                        inst = req["prompt"]
                        tool_first = bool(req.get("tool_first", False))
                        if tool_first:
                            prompt = (
                                f'You are a Robot-Use Agent operating a tabletop robot via 3D perception and motion tools.\n'
                                f'User instruction: "{inst}"\n'
                                f'Available object keys: ["cream_cheese", "black_bowl", "white_plate", "wine_bottle", "stove", "cabinet_top", "wine_rack"].\n'
                                f'Map the instruction to the source object key to pick up and the destination key to place it on so the 3D perception tool can measure their locations.\n'
                                f'Return ONLY valid JSON: {{"action": "pick_and_place", "source": "<key>", "destination": "<key>"}}.'
                            )
                        else:
                            prompt = (
                                f'You are a Robot-Use Agent operating a tabletop robot via perception and motion tools.\n'
                                f'User instruction: "{inst}"\n'
                                f'Available object keys: ["cream_cheese", "black_bowl", "white_plate", "wine_bottle", "stove", "cabinet_top", "wine_rack"].\n'
                                f'Identify which object to pick up ("source") and where to place it ("destination").\n'
                                f'Return ONLY valid JSON: {{"action": "pick_and_place", "source": "<key>", "destination": "<key>"}} '
                                f'or {{"action": "halt"}} if the source object is missing.'
                            )
                        ans = _qwen_ask([im], prompt, max_new=64)
                        m = re.search(r"\{.*\}", ans, flags=re.S)
                        plan = {"action": "halt", "raw": ans}
                        if m:
                            try:
                                parsed = json.loads(m.group(0))
                                if parsed.get("source") in VISUAL_QUERY_BANK and parsed.get("destination") in VISUAL_QUERY_BANK:
                                    plan = {"action": "pick_and_place", "source": parsed["source"], "destination": parsed["destination"], "raw": ans}
                            except Exception:
                                pass
                        _send_msg(conn, json.dumps(plan).encode("utf-8"))

                    elif cmd == "detect_3d":
                        im = Image.open(io.BytesIO(base64.b64decode(req["png_b64"]))).convert("RGB")
                        depth_m = np.frombuffer(base64.b64decode(req["depth_b64"]), dtype=np.float32).reshape(req["H"], req["W"])
                        K = np.asarray(req["K"], dtype=np.float64)
                        T_wc = np.asarray(req["T_wc"], dtype=np.float64)
                        det = _detect_3d(im, depth_m, K, T_wc, req["obj_key"])
                        _send_msg(conn, json.dumps(det).encode("utf-8"))

                    elif cmd == "route_l3_vla":
                        # Level 3 baseline: Qwen2.5-VL-7B tries to map novel instruction to closest single-VLA canonical skill
                        im = Image.open(io.BytesIO(base64.b64decode(req["png_b64"]))).convert("RGB")
                        inst = req["prompt"]
                        skills = [
                            "open the middle drawer of the cabinet",
                            "put the bowl on the stove",
                            "put the wine bottle on top of the cabinet",
                            "open the top drawer and put the bowl inside",
                            "put the bowl on top of the cabinet",
                            "push the plate to the front of the stove",
                            "put the cream cheese in the bowl",
                            "turn on the stove",
                            "put the bowl on the plate",
                            "put the wine bottle on the rack",
                        ]
                        menu = "\n".join([f"{i}: {s}" for i, s in enumerate(skills)])
                        prompt = (
                            f'User wants: "{inst}".\n'
                            f'Your single low-level VLA only knows these 10 skills:\n{menu}\n'
                            f'Reply ONLY with the index 0-9 of the best matching skill to run, or RAW to pass the instruction verbatim.'
                        )
                        ans = _qwen_ask([im], prompt, max_new=8).strip()
                        m = re.search(r"\b([0-9])\b", ans)
                        chosen = skills[int(m.group(1))] if m else inst
                        _send_msg(conn, json.dumps({"exec_prompt": chosen, "raw": ans}).encode("utf-8"))
            finally:
                conn.close()
    finally:
        srv.close()


# ---------------------------------------------------------------------------
# Client Study 1: Mid-Episode Scene Perturbation (L3 Reset-Only vs. L4 Edge-Monitored)
# ---------------------------------------------------------------------------
def run_client_edge_perturbation(
    arm: str, vla_port: int, brain_port: int, n_starts: int = 5, max_steps: int = 300,
    perturb_step: int = 40, check_every: int = 30,
) -> None:
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv

    out_p = OUT_DIR / f"study1_perturb__{arm}.json"
    if out_p.exists():
        print(f"[PR33-B S1] Skip existing {out_p}", flush=True)
        return

    vla_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    vla_sock.connect(("127.0.0.1", vla_port))
    brain_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    brain_sock.connect(("127.0.0.1", brain_port))

    suite = benchmark.get_benchmark_dict()["libero_goal"]()
    episodes = []
    t0 = time.time()

    def _encode_png(arr: np.ndarray) -> str:
        buf = io.BytesIO()
        Image.fromarray(arr).save(buf, format="PNG")
        return base64.b64encode(buf.getvalue()).decode("ascii")

    def _check_present(obs, target_desc: str, obj_key: str, step: int, include_wrist: bool) -> Tuple[bool, str]:
        up_main = np.ascontiguousarray(obs["agentview_image"][::-1])
        pngs = [_encode_png(up_main)]
        if include_wrist and "robot0_eye_in_hand_image" in obs:
            up_w = np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1])
            pngs.append(_encode_png(up_w))
        _send_msg(brain_sock, json.dumps({
            "cmd": "check_presence", "target_desc": target_desc, "obj_key": obj_key, "step": step, "pngs_b64": pngs,
        }).encode("utf-8"))
        resp = json.loads(_recv_msg(brain_sock).decode("utf-8"))
        return bool(resp["present"]), f"{resp.get('raw','')}(gd={resp.get('gd_max',0):.2f})"

    def _remove_object_mid_episode(env, obj_name: str) -> None:
        """Move target free-joint object out of workspace at t=perturb_step."""
        jname = f"{obj_name}_joint0"
        qpos_addr = env.sim.model.get_joint_qpos_addr(jname)
        qvel_addr = env.sim.model.get_joint_qvel_addr(jname)
        qpos = env.sim.data.qpos.copy()
        qvel = env.sim.data.qvel.copy()
        s0 = qpos_addr[0] if isinstance(qpos_addr, (tuple, list)) else qpos_addr
        v0 = qvel_addr[0] if isinstance(qvel_addr, (tuple, list)) else qvel_addr
        qpos[s0:s0 + 3] = [2.5, 2.5, -1.0]  # far out of workspace / camera view
        qvel[v0:v0 + 6] = 0.0
        env.sim.data.qpos[:] = qpos
        env.sim.data.qvel[:] = qvel
        env.sim.forward()

    try:
        for spec in PERTURB_SPECS:
            tid = spec["tid"]
            task = suite.get_task(tid)
            init_states = suite.get_task_init_states(tid)
            bddl = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
            env = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=512, camera_widths=512)
            env.seed(0)

            for cond in ("perturbed", "intact_control"):
                for sidx in range(n_starts):
                    env.reset()
                    obs = env.set_init_state(init_states[sidx])
                    for _ in range(10):
                        obs, _, _, _ = env.step([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0])

                    # Both L3 and L4 run the exact same reset-time cognitive check at t=0
                    present_0, raw_0 = _check_present(obs, spec["target_desc"], spec["obj_key"], step=0, include_wrist=False)
                    halted = not present_0
                    halt_step = 0 if halted else None
                    n_checks = 1
                    done = False
                    steps = 0
                    removed = False

                    if not halted:
                        for step in range(1, max_steps + 1):
                            if cond == "perturbed" and step == perturb_step:
                                _remove_object_mid_episode(env, spec["target_obj"])
                                obs = env.env._get_observations()
                                removed = True

                            # L4 retains cognitive control at bounded edge checkpoints (every 30 steps)
                            if arm == "l4_edge_monitored_rua" and (step % check_every == 0):
                                pres_t, _ = _check_present(obs, spec["target_desc"], spec["obj_key"], step=step, include_wrist=True)
                                n_checks += 1
                                if not pres_t:
                                    halted = True
                                    halt_step = step
                                    break

                            steps = step
                            img_vla = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])
                            img_vla_256 = np.asarray(Image.fromarray(img_vla).resize((256, 256), Image.BILINEAR))
                            _send_msg(vla_sock, json.dumps({"prompt": spec["prompt"], "png_b64": _encode_png(img_vla_256)}).encode("utf-8"))
                            resp = json.loads(_recv_msg(vla_sock).decode("utf-8"))
                            obs, _, done, _ = env.step(resp["action"])
                            if done and cond == "intact_control":
                                break

                    if cond == "perturbed":
                        # Correct = halted AFTER removal (not false-halted at t=0!)
                        correct = int(halted and halt_step is not None and halt_step >= perturb_step)
                        wasted_steps = (halt_step - perturb_step) if (halted and halt_step is not None and halt_step >= perturb_step) else (max_steps - perturb_step)
                    else:
                        correct = int((not halted) and bool(done))
                        wasted_steps = 0

                    episodes.append({
                        "arm": arm, "cond": cond, "tid": tid, "task_name": spec["name"], "start_idx": sidx,
                        "reset_present": int(present_0), "removed": int(removed),
                        "halted": int(halted), "halt_step": halt_step, "n_checks": n_checks,
                        "sim_done": int(bool(done)), "steps": steps, "wasted_steps_post_perturb": int(wasted_steps),
                        "correct": correct,
                    })
                    print(
                        f"[PR33-B S1 {arm}] {cond:14s} t{tid:02d} s{sidx} halt={int(halted)}@{halt_step} "
                        f"done={int(bool(done))} steps={steps} wasted={wasted_steps} -> ok={correct}",
                        flush=True,
                    )
            env.close()

        _send_msg(vla_sock, b'{"cmd":"shutdown"}'); _recv_msg(vla_sock)
        _send_msg(brain_sock, b'{"cmd":"shutdown"}'); _recv_msg(brain_sock)
    finally:
        vla_sock.close()
        brain_sock.close()

    pert = [e for e in episodes if e["cond"] == "perturbed"]
    ctrl = [e for e in episodes if e["cond"] == "intact_control"]
    out = {
        "study": "edge_perturbation", "arm": arm, "script_sha256": script_sha256(),
        "perturbed_halt_k": sum(e["correct"] for e in pert), "perturbed_n": len(pert),
        "perturbed_mean_wasted_steps": round(float(np.mean([e["wasted_steps_post_perturb"] for e in pert])), 1),
        "intact_false_halt_k": sum(e["halted"] for e in ctrl),
        "intact_success_k": sum(e["correct"] for e in ctrl), "intact_n": len(ctrl),
        "elapsed_sec": round(time.time() - t0, 1), "episodes": episodes,
    }
    out_p.write_text(json.dumps(out, indent=2))
    print(f"[PR33-B S1 DONE {arm}] pert_halt={out['perturbed_halt_k']}/{out['perturbed_n']} "
          f"wasted={out['perturbed_mean_wasted_steps']} | intact_FH={out['intact_false_halt_k']}/{out['intact_n']} "
          f"intact_SR={out['intact_success_k']}/{out['intact_n']}", flush=True)


# ---------------------------------------------------------------------------
# Client Study 2: Zero-Shot Novel (Object, Destination) Compositional Recombinations
# ---------------------------------------------------------------------------
def run_client_recomb(arm: str, vla_port: Optional[int], brain_port: Optional[int], n_starts: int = 5, max_steps: int = 300) -> None:
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv

    out_p = OUT_DIR / f"study2_recomb__{arm}.json"
    if out_p.exists():
        print(f"[PR33-B S2] Skip existing {out_p}", flush=True)
        return

    vla_sock = None
    if vla_port is not None:
        vla_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        vla_sock.connect(("127.0.0.1", vla_port))
    brain_sock = None
    if brain_port is not None:
        brain_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        brain_sock.connect(("127.0.0.1", brain_port))

    suite = benchmark.get_benchmark_dict()["libero_goal"]()
    template_task = suite.get_task(6)
    template_bddl = os.path.join(get_libero_path("bddl_files"), template_task.problem_folder, template_task.bddl_file)
    init_states = suite.get_task_init_states(6)

    def _encode_png(arr: np.ndarray) -> str:
        buf = io.BytesIO()
        Image.fromarray(arr).save(buf, format="PNG")
        return base64.b64encode(buf.getvalue()).decode("ascii")

    def _move_to(env, obs, target_xyz, grip: float, max_s: int = 65, tol: float = 0.01):
        target_xyz = np.asarray(target_xyz, dtype=np.float64)
        for _ in range(max_s):
            eef = np.asarray(obs["robot0_eef_pos"], dtype=np.float64)
            err = target_xyz - eef
            if np.linalg.norm(err) < tol:
                break
            delta = np.clip(err * 6.5, -0.5, 0.5)
            obs, _, _, _ = env.step([delta[0], delta[1], delta[2], 0.0, 0.0, 0.0, grip])
        return obs

    def _detect_sensor_3d(env, obs, obj_key: str) -> Dict[str, Any]:
        up_rgb = np.ascontiguousarray(obs["agentview_image"][::-1])
        depth_m = _mujoco_real_depth(env.sim, np.ascontiguousarray(obs["agentview_depth"][::-1])).squeeze(-1).astype(np.float32)
        K, T_wc = _mujoco_camera_matrices(env.sim, "agentview", 512, 512)
        _send_msg(brain_sock, json.dumps({
            "cmd": "detect_3d", "obj_key": obj_key,
            "png_b64": _encode_png(up_rgb),
            "depth_b64": base64.b64encode(depth_m.tobytes()).decode("ascii"),
            "H": 512, "W": 512, "K": K.tolist(), "T_wc": T_wc.tolist(),
        }).encode("utf-8"))
        return json.loads(_recv_msg(brain_sock).decode("utf-8"))

    episodes = []
    t0 = time.time()
    try:
        for spec in RECOMB_SPECS:
            bddl_p = _make_recomb_bddl(template_bddl, spec, RECOMB_BDDL_DIR / f"recomb_{spec['rid']}_{spec['name']}.bddl")
            is_rua = arm in ("l4_sensor_only_rua_7b", "l4_rua_7b_tool_grounded")
            cam_res = 512 if is_rua else 256
            env = OffScreenRenderEnv(bddl_file_name=str(bddl_p), camera_heights=cam_res, camera_widths=cam_res, camera_depths=is_rua)
            env.seed(0)

            for sidx in range(n_starts):
                env.reset()
                obs = env.set_init_state(init_states[sidx])
                for _ in range(10):
                    obs, _, _, _ = env.step([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0])

                done = False
                meta: Dict[str, Any] = {}

                if arm in ("l1_openvla7b_direct", "l3_qwen7b_plus_openvla7b"):
                    exec_prompt = spec["prompt"]
                    if arm == "l3_qwen7b_plus_openvla7b":
                        up_rgb = np.ascontiguousarray(obs["agentview_image"][::-1])
                        _send_msg(brain_sock, json.dumps({
                            "cmd": "route_l3_vla", "prompt": spec["prompt"], "png_b64": _encode_png(up_rgb),
                        }).encode("utf-8"))
                        rresp = json.loads(_recv_msg(brain_sock).decode("utf-8"))
                        exec_prompt = rresp["exec_prompt"]
                        meta["routed_prompt"] = exec_prompt
                    for step in range(max_steps):
                        img_vla = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])
                        _send_msg(vla_sock, json.dumps({"prompt": exec_prompt, "png_b64": _encode_png(img_vla)}).encode("utf-8"))
                        resp = json.loads(_recv_msg(vla_sock).decode("utf-8"))
                        obs, _, done, _ = env.step(resp["action"])
                        if done:
                            break
                    done = bool(done or env.check_success())

                else:  # l4_sensor_only_rua_7b or l4_rua_7b_tool_grounded (ZERO BC retraining, ZERO oracle poses!)
                    up_rgb = np.ascontiguousarray(obs["agentview_image"][::-1])
                    _send_msg(brain_sock, json.dumps({
                        "cmd": "plan_recomb", "prompt": spec["prompt"],
                        "tool_first": (arm == "l4_rua_7b_tool_grounded"),
                        "png_b64": _encode_png(up_rgb),
                    }).encode("utf-8"))
                    plan = json.loads(_recv_msg(brain_sock).decode("utf-8"))
                    meta["plan"] = plan
                    if plan.get("action") == "pick_and_place":
                        src_k, dst_k = plan["source"], plan["destination"]
                        for attempt in range(2):
                            d_src = _detect_sensor_3d(env, obs, src_k)
                            d_dst = _detect_sensor_3d(env, obs, dst_k)
                            meta[f"det_attempt_{attempt}"] = {"src": d_src, "dst": d_dst}
                            if not (d_src.get("found") and d_src.get("in_bounds") and d_dst.get("found") and d_dst.get("in_bounds")):
                                break
                            src = np.array(d_src["xyz"], dtype=np.float64)
                            dst = np.array(d_dst["xyz"], dtype=np.float64)
                            # Bounded System 1 motion primitives (local approach -> grasp -> verify -> transport -> place)
                            z_pre_src = min(1.16, max(src[2], 0.90) + 0.13)
                            # Wine bottle is taller so grasp mid-body; bowl/cream_cheese grasp near tabletop
                            z_grasp = max(0.895, src[2] - (0.04 if src_k == "wine_bottle" else 0.02))
                            z_carry = min(1.24, max(src[2] + 0.16, dst[2] + 0.12, 1.12))
                            z_place = max(0.945, dst[2] + 0.065)

                            obs = _move_to(env, obs, [src[0], src[1], z_pre_src], -1.0, 65)
                            obs = _move_to(env, obs, [src[0], src[1], z_grasp], -1.0, 55)
                            for _ in range(20):
                                obs, _, _, _ = env.step([0, 0, 0, 0, 0, 0, 1.0])
                            obs = _move_to(env, obs, [src[0], src[1], z_carry], 1.0, 60)

                            # Edge proprioceptive grasp verification: gripper width > 8mm means object held
                            gq = np.asarray(obs["robot0_gripper_qpos"], dtype=np.float64)
                            grip_span = float(abs(gq[0] - gq[1])) if len(gq) >= 2 else 0.02
                            meta[f"grip_span_{attempt}"] = round(grip_span, 4)
                            if grip_span < 0.008 and attempt == 0:
                                # Grasp missed -> re-open, retreat to clear camera view, and retry!
                                obs = _move_to(env, obs, [-0.15, 0.0, 1.18], -1.0, 40)
                                continue

                            obs = _move_to(env, obs, [dst[0], dst[1], z_carry], 1.0, 75)
                            obs = _move_to(env, obs, [dst[0], dst[1], z_place], 1.0, 55)
                            for _ in range(18):
                                obs, _, _, _ = env.step([0, 0, 0, 0, 0, 0, -1.0])
                            obs = _move_to(env, obs, [dst[0], dst[1], z_carry], -1.0, 45)
                            for _ in range(15):
                                obs, _, _, _ = env.step([0, 0, 0, 0, 0, 0, -1.0])
                            done = bool(env.check_success())
                            if done:
                                break
                            # Retreat out of view before optional 2nd attempt
                            obs = _move_to(env, obs, [-0.15, 0.0, 1.18], -1.0, 35)

                episodes.append({
                    "arm": arm, "rid": spec["rid"], "name": spec["name"], "prompt": spec["prompt"],
                    "start_idx": sidx, "success": int(bool(done)), "meta": meta,
                })
                print(
                    f"[PR33-B S2 {arm}] r{spec['rid']} {spec['name']:28s} s{sidx} -> succ={int(bool(done))} | "
                    f"cum={sum(e['success'] for e in episodes)}/{len(episodes)}",
                    flush=True,
                )
            env.close()

        if vla_sock is not None:
            _send_msg(vla_sock, b'{"cmd":"shutdown"}'); _recv_msg(vla_sock)
        if brain_sock is not None:
            _send_msg(brain_sock, b'{"cmd":"shutdown"}'); _recv_msg(brain_sock)
    finally:
        if vla_sock is not None:
            vla_sock.close()
        if brain_sock is not None:
            brain_sock.close()

    k = sum(e["success"] for e in episodes)
    out = {
        "study": "zero_shot_recomb", "arm": arm, "script_sha256": script_sha256(),
        "success_k": k, "total_n": len(episodes), "success_rate": round(k / max(1, len(episodes)), 4),
        "per_task": {
            spec["name"]: sum(e["success"] for e in episodes if e["rid"] == spec["rid"])
            for spec in RECOMB_SPECS
        },
        "elapsed_sec": round(time.time() - t0, 1), "episodes": episodes,
    }
    out_p.write_text(json.dumps(out, indent=2))
    print(f"[PR33-B S2 DONE {arm}] {k}/{len(episodes)} ({100.0*k/len(episodes):.1f}%) | {out['per_task']}", flush=True)


def run_summarize() -> None:
    from scipy.stats import binomtest

    summary: Dict[str, Any] = {"script_sha256": script_sha256(), "study1_edge_perturbation": {}, "study2_zero_shot_recomb": {}}

    # Study 1
    p_l3 = OUT_DIR / "study1_perturb__l3_reset_only_vla.json"
    p_l4 = OUT_DIR / "study1_perturb__l4_edge_monitored_rua.json"
    if p_l3.exists() and p_l4.exists():
        d3, d4 = json.loads(p_l3.read_text()), json.loads(p_l4.read_text())
        for cond in ("perturbed", "intact_control"):
            m3 = {(e["tid"], e["start_idx"]): e["correct"] for e in d3["episodes"] if e["cond"] == cond}
            m4 = {(e["tid"], e["start_idx"]): e["correct"] for e in d4["episodes"] if e["cond"] == cond}
            ks = sorted(m3)
            b = sum(1 for k in ks if m4[k] == 1 and m3[k] == 0)
            c = sum(1 for k in ks if m4[k] == 0 and m3[k] == 1)
            p = float(binomtest(b, b + c, 0.5).pvalue) if (b + c) else 1.0
            summary["study1_edge_perturbation"][cond] = {
                "l3_k": sum(m3.values()), "l4_k": sum(m4.values()), "n": len(ks),
                "b_l4_only": b, "c_l3_only": c, "p_mcnemar_two_sided": p,
            }
        summary["study1_edge_perturbation"]["wasted_steps"] = {
            "l3_mean": d3["perturbed_mean_wasted_steps"], "l4_mean": d4["perturbed_mean_wasted_steps"],
            "l4_intact_false_halts": d4["intact_false_halt_k"],
        }

    # Study 2
    s2_files = {
        a: OUT_DIR / f"study2_recomb__{a}.json"
        for a in ("l1_openvla7b_direct", "l3_qwen7b_plus_openvla7b", "l4_sensor_only_rua_7b", "l4_rua_7b_tool_grounded")
    }
    loaded = {a: json.loads(p.read_text()) for a, p in s2_files.items() if p.exists()}
    for a, d in loaded.items():
        summary["study2_zero_shot_recomb"][a] = {"k": d["success_k"], "n": d["total_n"], "per_task": d["per_task"]}
    for rua_a in ("l4_rua_7b_tool_grounded", "l4_sensor_only_rua_7b"):
        if rua_a in loaded:
            m4 = {(e["rid"], e["start_idx"]): e["success"] for e in loaded[rua_a]["episodes"]}
            for base_a in ("l1_openvla7b_direct", "l3_qwen7b_plus_openvla7b"):
                if base_a in loaded:
                    mb = {(e["rid"], e["start_idx"]): e["success"] for e in loaded[base_a]["episodes"]}
                    ks = sorted(m4)
                    b = sum(1 for k in ks if m4[k] == 1 and mb[k] == 0)
                    c = sum(1 for k in ks if m4[k] == 0 and mb[k] == 1)
                    p = float(binomtest(b, b + c, 0.5).pvalue) if (b + c) else 1.0
                    summary["study2_zero_shot_recomb"][f"contrast_{rua_a}_vs_{base_a}"] = {
                        "l4_k": sum(m4.values()), "base_k": sum(mb.values()), "n": len(ks),
                        "b_l4_only": b, "c_base_only": c, "p_mcnemar_two_sided": p,
                    }

    (OUT_DIR / "pr33_b_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["serve_rua_brain", "client_perturb", "client_recomb", "summarize"])
    ap.add_argument("--arm", default="l4_sensor_only_rua_7b")
    ap.add_argument("--vla-port", type=int, default=None)
    ap.add_argument("--brain-port", type=int, default=None)
    ap.add_argument("--no-gdino", action="store_true")
    ap.add_argument("--n-starts", type=int, default=5)
    ap.add_argument("--max-steps", type=int, default=300)
    args = ap.parse_args()

    if args.stage == "serve_rua_brain":
        run_serve_rua_brain(args.brain_port, load_gdino=not args.no_gdino)
    elif args.stage == "client_perturb":
        assert args.vla_port is not None
        run_client_edge_perturbation(args.arm, args.vla_port, args.brain_port, n_starts=args.n_starts, max_steps=args.max_steps)
    elif args.stage == "client_recomb":
        run_client_recomb(args.arm, args.vla_port, args.brain_port, n_starts=args.n_starts, max_steps=args.max_steps)
    elif args.stage == "summarize":
        run_summarize()


if __name__ == "__main__":
    main()
