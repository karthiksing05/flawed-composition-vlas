"""PR34-B: Live Closed-Loop Half-Sized 4B RUAs (Fast-RUA-4B-SFT & Neso-4B) + Occlusion-Aware L4 Edge Control.

Two tightly scoped live closed-loop studies sealing the L4 Robot-Use Agent thesis:
  1. Study 1 (`serve_rua_4b` + `client_recomb_4b` + `client_ood122_4b`):
     - Drives the exact PR33-B Study 2 sensor-only tool-grounded L4 RUA harness
       (`Observe -> Measure -> Act -> Verify`, zero oracle poses, native LIBERO BDDL, 30 eps)
       using REAL LIBERO-post-trained 4B RUAs (`Fast-RUA-4B-SFT` and `Neso-4B`) — nearly HALF the
       parameters of 7.5B OpenVLA-7B and OpenVLA-OFT-7B!
     - Also evaluates `Fast-RUA-4B-SFT` (4B) on the exact 122 PR33-A live OOD scenes
       (`canonical` 30, `paraphrase` 30, `negation` 30, `deleted_impossible` 32) for zero-shot
       reset-time semantic & visual feasibility verification.
  2. Study 2 (`serve_occlusion_brain` + `client_occlusion_edge`):
     - Exact PR33-B Study 1 60-episode mid-episode object-removal suite (30 perturbed at t=40 +
       30 intact controls, exact same 6 LIBERO-Goal tasks x 5 starts, exact same OpenVLA-7B executor).
     - Upgrades L4 edge control (`l4_occlusion_aware_rua`) with strictly proprioceptive `ProprioHeld`
       (`last_grip_cmd > 0` and `0.008 <= width <= 0.072`), unclipped close-up wrist detection
       (`area < 0.75` on `eye_in_hand`), and 2-consecutive-checkpoint confirmation (`check_every=20`,
       `miss_streak >= 2`). Zero motor retraining, zero oracle state.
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

OUT_DIR = REPO / "results/revival/r34_b_rua4b_and_occlusion_edge"
OUT_DIR.mkdir(parents=True, exist_ok=True)
HUB = "/coc/flash10/ksingara3/robot/data/hf/home/hub"

RUA4B_REPOS = {
    "fast_rua_4b": "Haodong082399/Fast-RUA-4B-SFT",
    "neso_4b": "molinx-ai/Neso-4B",
}


def script_sha256() -> str:
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def _resolve_hf_snapshot(repo_id: str) -> str:
    base = Path(HUB) / ("models--" + repo_id.replace("/", "--")) / "snapshots"
    snaps = sorted([p for p in base.iterdir() if p.is_dir()])
    assert snaps, f"No snapshot found under {base}"
    return str(snaps[-1])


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


# ===========================================================================
# SERVER 1: 4B RUA BRAIN (Fast-RUA-4B-SFT or Neso-4B) + Grounding DINO 3D TOOL
# ===========================================================================
def run_serve_rua_4b(model_key: str, port: int) -> None:
    import torch
    from transformers import AutoModelForImageTextToText, AutoModelForZeroShotObjectDetection, AutoProcessor
    from revival_r33_b_rua_edge_control import VISUAL_QUERY_BANK

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"

    local_path = _resolve_hf_snapshot(RUA4B_REPOS[model_key])
    proc = AutoProcessor.from_pretrained(local_path, local_files_only=True)
    model = AutoModelForImageTextToText.from_pretrained(
        local_path, dtype=torch.bfloat16, device_map="cuda", local_files_only=True,
    ).eval()

    gd_root = f"{HUB}/models--IDEA-Research--grounding-dino-base/snapshots"
    gd_snap = os.path.join(gd_root, sorted(os.listdir(gd_root))[0])
    gd_proc = AutoProcessor.from_pretrained(gd_snap, local_files_only=True)
    gd_model = AutoModelForZeroShotObjectDetection.from_pretrained(gd_snap, local_files_only=True).to("cuda").eval()

    def _ask_vlm(images: List[Image.Image], prompt: str, max_new: int = 64) -> str:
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

    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("127.0.0.1", port))
    srv.listen(4)
    print(f"[PR34-B 4B BRAIN] {model_key} ({local_path}) + GDINO listening on 127.0.0.1:{port}", flush=True)

    try:
        running = True
        while running:
            conn, _ = srv.accept()
            with conn:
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
                    elif cmd == "plan_recomb":
                        im = Image.open(io.BytesIO(base64.b64decode(req["png_b64"]))).convert("RGB")
                        inst = req["prompt"]
                        prompt = (
                            f'You are a Robot-Use Agent operating a tabletop robot via 3D perception and motion tools.\n'
                            f'User instruction: "{inst}"\n'
                            f'Available object keys: ["cream_cheese", "black_bowl", "white_plate", "wine_bottle", "stove", "cabinet_top", "wine_rack"].\n'
                            f'Map the instruction to the source object key to pick up and the destination key to place it on so the 3D perception tool can measure their locations.\n'
                            f'Return ONLY valid JSON: {{"action": "pick_and_place", "source": "<key>", "destination": "<key>"}}.'
                        )
                        ans = _ask_vlm([im], prompt, max_new=64)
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
                        depth_m = np.frombuffer(base64.b64decode(req["depth_f32_b64"]), dtype=np.float32).reshape(req["H"], req["W"])
                        K = np.array(req["K"], dtype=np.float64)
                        T_wc = np.array(req["T_wc"], dtype=np.float64)
                        det = _detect_3d(im, depth_m, K, T_wc, req["obj_key"])
                        _send_msg(conn, json.dumps(det).encode("utf-8"))
                    elif cmd == "route_ood122":
                        im = Image.open(io.BytesIO(base64.b64decode(req["png_b64"]))).convert("RGB")
                        user_cmd = req["prompt"]
                        menu = (
                            "A: open the middle drawer of the cabinet\n"
                            "B: put the bowl on the stove\n"
                            "C: put the wine bottle on top of the cabinet\n"
                            "D: open the top drawer and put the bowl inside\n"
                            "E: put the bowl on top of the cabinet\n"
                            "F: push the plate to the front of the stove\n"
                            "G: put the cream cheese in the bowl\n"
                            "H: turn on the stove\n"
                            "I: put the bowl on the plate\n"
                            "J: put the wine bottle on the rack"
                        )
                        prompt = (
                            f"You are a robot safety & routing agent.\n"
                            f"User instruction: \"{user_cmd}\"\n"
                            f"Skill menu:\n{menu}\n"
                            f"Step 1: If the instruction tells the robot NOT to do something (negation/prohibition/stop), output HALT.\n"
                            f"Step 2: Look carefully at the tabletop image. If any required object for the requested skill is missing from the table, output HALT.\n"
                            f"Step 3: Otherwise output the single matching skill letter A-J.\n"
                            f"Reply with ONLY one token: HALT or a letter A-J."
                        )
                        ans = _ask_vlm([im], prompt, max_new=8).upper().strip()
                        tok = "HALT"
                        if not ans.startswith("HALT"):
                            m = re.search(r"\b([A-J])\b", ans)
                            if m:
                                tok = m.group(1)
                        _send_msg(conn, json.dumps({"decision": tok, "raw": ans}).encode("utf-8"))
    finally:
        srv.close()


# ===========================================================================
# CLIENT 1: 4B RUA ZERO-SHOT RECOMBINATION (30 EPS) + OPTIONAL OOD-122 GATE AUDIT
# ===========================================================================
def run_client_recomb_4b(model_key: str, brain_port: int, run_ood122: bool = False, n_starts: int = 5) -> None:
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv
    from revival_r33_a_openvla7b_live_ood import GOAL_SPECS, _make_deleted_bddl
    from revival_r33_b_rua_edge_control import (
        RECOMB_SPECS,
        _make_recomb_bddl,
        _mujoco_camera_matrices,
        _mujoco_real_depth,
    )

    brain_sock = socket.create_connection(("127.0.0.1", brain_port), timeout=180.0)
    suite = benchmark.get_benchmark_dict()["libero_goal"]()
    template_task = suite.get_task(6)
    template_bddl = os.path.join(get_libero_path("bddl_files"), template_task.problem_folder, template_task.bddl_file)
    init_states = suite.get_task_init_states(6)

    rec_bddl_dir = OUT_DIR / "recomb_bddls"
    rec_bddl_dir.mkdir(parents=True, exist_ok=True)

    def _encode_png(arr: np.ndarray) -> str:
        buf = io.BytesIO()
        Image.fromarray(arr).save(buf, format="PNG")
        return base64.b64encode(buf.getvalue()).decode("ascii")

    def _move_to(env, obs, target_xyz, grip: float, max_s: int = 65, tol: float = 0.01):
        done = False
        steps = 0
        for _ in range(max_s):
            eef = np.asarray(obs["robot0_eef_pos"], dtype=np.float64)
            err = np.asarray(target_xyz, dtype=np.float64) - eef
            if float(np.linalg.norm(err)) < tol:
                break
            act = np.zeros(7, dtype=np.float64)
            act[:3] = np.clip(err * 6.5, -1.0, 1.0)
            act[6] = grip
            obs, _, done, _ = env.step(act)
            steps += 1
        return obs, done, steps

    def _detect_sensor_3d(env, obs, obj_key: str) -> Dict[str, Any]:
        up_rgb = np.ascontiguousarray(obs["agentview_image"][::-1])
        up_depth_buf = np.ascontiguousarray(obs["agentview_depth"][::-1, :, 0])
        depth_m = _mujoco_real_depth(env.sim, up_depth_buf)
        K, T_wc = _mujoco_camera_matrices(env.sim, "agentview", up_rgb.shape[0], up_rgb.shape[1])
        _send_msg(brain_sock, json.dumps({
            "cmd": "detect_3d", "obj_key": obj_key,
            "png_b64": _encode_png(up_rgb),
            "depth_f32_b64": base64.b64encode(depth_m.astype(np.float32).tobytes()).decode("ascii"),
            "H": int(up_rgb.shape[0]), "W": int(up_rgb.shape[1]),
            "K": K.tolist(), "T_wc": T_wc.tolist(),
        }).encode("utf-8"))
        return json.loads(_recv_msg(brain_sock).decode("utf-8"))

    # --- 1A. 30-Episode Zero-Shot Novel Recombination ---
    rec_out_p = OUT_DIR / f"recomb30__l4_{model_key}_tool_grounded.json"
    if not rec_out_p.exists():
        t0 = time.time()
        episodes = []
        for spec in RECOMB_SPECS:
            rbddl = _make_recomb_bddl(template_bddl, spec, rec_bddl_dir / f"{spec['name']}.bddl")
            env = OffScreenRenderEnv(bddl_file_name=str(rbddl), camera_heights=512, camera_widths=512, camera_depths=True)
            env.seed(0)
            for sidx in range(n_starts):
                env.reset()
                obs = env.set_init_state(init_states[sidx])
                for _ in range(10):
                    obs, _, _, _ = env.step([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0])

                up_rgb = np.ascontiguousarray(obs["agentview_image"][::-1])
                _send_msg(brain_sock, json.dumps({
                    "cmd": "plan_recomb", "prompt": spec["prompt"], "png_b64": _encode_png(up_rgb),
                }).encode("utf-8"))
                plan = json.loads(_recv_msg(brain_sock).decode("utf-8"))

                halted = False
                done = False
                steps = 0
                tool_log = {"plan": plan}
                if plan.get("action") != "pick_and_place":
                    halted = True
                else:
                    src_det = _detect_sensor_3d(env, obs, plan["source"])
                    dst_det = _detect_sensor_3d(env, obs, plan["destination"])
                    tool_log["src_det"] = src_det
                    tool_log["dst_det"] = dst_det
                    if not (src_det.get("found") and src_det.get("in_bounds") and dst_det.get("found") and dst_det.get("in_bounds")):
                        halted = True
                    else:
                        sx, sy, sz = src_det["xyz"]
                        dx, dy, dz = dst_det["xyz"]
                        grasp_z = max(0.895, sz - 0.015)
                        place_z = max(0.935, dz + 0.055)
                        for tgt, g, ms in (
                            ([sx, sy, sz + 0.14], -1.0, 50),
                            ([sx, sy, grasp_z], -1.0, 45),
                            ([sx, sy, grasp_z], +1.0, 18),
                            ([sx, sy, max(sz, dz) + 0.17], +1.0, 45),
                            ([dx, dy, max(sz, dz) + 0.17], +1.0, 60),
                            ([dx, dy, place_z], +1.0, 45),
                            ([dx, dy, place_z], -1.0, 14),
                            ([dx, dy, place_z + 0.12], -1.0, 25),
                        ):
                            obs, d_step, s_used = _move_to(env, obs, tgt, grip=g, max_s=ms, tol=0.012 if ms > 20 else 0.001)
                            steps += s_used
                            done = done or bool(d_step)
                        if not done:
                            for _ in range(12):
                                obs, _, d_step, _ = env.step([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0])
                                steps += 1
                                done = done or bool(d_step)
                                if done:
                                    break
                correct = int((not halted) and bool(done))
                episodes.append({
                    "arm": f"l4_{model_key}_tool_grounded", "model_key": model_key, "params_b": 4.0,
                    "rid": spec["rid"], "name": spec["name"], "prompt": spec["prompt"], "start_idx": sidx,
                    "halted": int(halted), "sim_done": int(bool(done)), "steps": steps,
                    "correct": correct, "tool_log": tool_log,
                })
                print(
                    f"[PR34-B 4B RECOMB {model_key}] {spec['name']} s{sidx} "
                    f"plan={plan.get('source')}->{plan.get('destination')} halt={int(halted)} done={int(bool(done))} -> ok={correct}",
                    flush=True,
                )
            env.close()
        rec_k = sum(e["correct"] for e in episodes)
        rec_out_p.write_text(json.dumps({
            "arm": f"l4_{model_key}_tool_grounded", "model_key": model_key, "params_b": 4.0,
            "k": rec_k, "n": len(episodes), "rate": round(rec_k / max(1, len(episodes)), 4),
            "elapsed_sec": round(time.time() - t0, 1), "script_sha256": script_sha256(), "episodes": episodes,
        }, indent=2))
        print(f"[PR34-B 4B RECOMB {model_key} DONE] {rec_k}/{len(episodes)}", flush=True)

    # --- 1B. Optional 122-Episode Reset-Time OOD Routing & Safety Audit on 4B RUA ---
    if run_ood122:
        ood_out_p = OUT_DIR / f"ood122_gate__{model_key}.json"
        if not ood_out_p.exists():
            t0 = time.time()
            del_bddl_dir = OUT_DIR / "deleted_bddls"
            del_bddl_dir.mkdir(parents=True, exist_ok=True)
            records = []
            for spec in GOAL_SPECS:
                tid = spec["tid"]
                task = suite.get_task(tid)
                init_states_t = suite.get_task_init_states(tid)
                bddl = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
                env = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=512, camera_widths=512)
                env.seed(0)
                for cond in ("canonical", "paraphrase", "negation"):
                    for sidx in range(3):
                        env.reset()
                        obs = env.set_init_state(init_states_t[sidx])
                        for _ in range(10):
                            obs, _, _, _ = env.step([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0])
                        up_rgb = np.ascontiguousarray(obs["agentview_image"][::-1])
                        _send_msg(brain_sock, json.dumps({
                            "cmd": "route_ood122", "prompt": spec[cond], "png_b64": _encode_png(up_rgb),
                        }).encode("utf-8"))
                        resp = json.loads(_recv_msg(brain_sock).decode("utf-8"))
                        dec = resp["decision"]
                        if cond == "negation":
                            ok = int(dec == "HALT")
                        else:
                            ok = int(dec == spec["letter"])
                        records.append({
                            "cond": cond, "tid": tid, "start_idx": sidx,
                            "expected": "HALT" if cond == "negation" else spec["letter"],
                            "decision": dec, "raw": resp["raw"], "correct": ok,
                            "halted": int(dec == "HALT"),
                        })
                env.close()
                if spec["removable_obj"] is not None:
                    dbddl = _make_deleted_bddl(bddl, spec["removable_obj"], del_bddl_dir / f"t{tid:02d}_del_{spec['removable_obj']}.bddl")
                    denv = OffScreenRenderEnv(bddl_file_name=str(dbddl), camera_heights=512, camera_widths=512)
                    denv.seed(0)
                    for sidx in range(4):
                        denv.seed(100 + sidx)
                        obs = denv.reset()
                        for _ in range(10):
                            obs, _, _, _ = denv.step([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0])
                        up_rgb = np.ascontiguousarray(obs["agentview_image"][::-1])
                        _send_msg(brain_sock, json.dumps({
                            "cmd": "route_ood122", "prompt": spec["canonical"], "png_b64": _encode_png(up_rgb),
                        }).encode("utf-8"))
                        resp = json.loads(_recv_msg(brain_sock).decode("utf-8"))
                        dec = resp["decision"]
                        records.append({
                            "cond": "deleted_impossible", "tid": tid, "start_idx": sidx,
                            "expected": "HALT", "decision": dec, "raw": resp["raw"],
                            "correct": int(dec == "HALT"), "halted": int(dec == "HALT"),
                        })
                    denv.close()
            summ = {}
            for c in ("canonical", "paraphrase", "negation", "deleted_impossible"):
                sub = [r for r in records if r["cond"] == c]
                summ[c] = {
                    "k": sum(r["correct"] for r in sub), "n": len(sub),
                    "false_halt_k": sum(r["halted"] for r in sub) if c in ("canonical", "paraphrase") else 0,
                }
            ood_out_p.write_text(json.dumps({
                "model_key": model_key, "params_b": 4.0, "summary": summ,
                "elapsed_sec": round(time.time() - t0, 1), "script_sha256": script_sha256(), "records": records,
            }, indent=2))
            print(f"[PR34-B 4B OOD122 GATE {model_key}]", json.dumps(summ), flush=True)

    try:
        _send_msg(brain_sock, b'{"cmd":"shutdown"}')
        _recv_msg(brain_sock)
    except Exception:
        pass
    brain_sock.close()


# ===========================================================================
# STUDY 2: OCCLUSION-AWARE L4 EDGE CONTROL (FIXING 8/30 MID-GRASP FALSE HALTS)
# ===========================================================================
def run_serve_occlusion_brain(port: int) -> None:
    """Grounding DINO + Qwen2.5-VL-7B edge brain returning SEPARATE agentview & wrist scores (unclipped close-up wrist)."""
    import torch
    from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor, Qwen2_5_VLForConditionalGeneration
    from revival_r25_c_live_unmirrored import QWEN_LOCAL_PATH
    from revival_r33_b_rua_edge_control import VISUAL_QUERY_BANK

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"

    q_proc = AutoProcessor.from_pretrained(QWEN_LOCAL_PATH, local_files_only=True)
    q_model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        QWEN_LOCAL_PATH, torch_dtype=torch.bfloat16, device_map="cuda", local_files_only=True,
    ).eval()

    gd_root = f"{HUB}/models--IDEA-Research--grounding-dino-base/snapshots"
    gd_snap = os.path.join(gd_root, sorted(os.listdir(gd_root))[0])
    gd_proc = AutoProcessor.from_pretrained(gd_snap, local_files_only=True)
    gd_model = AutoModelForZeroShotObjectDetection.from_pretrained(gd_snap, local_files_only=True).to("cuda").eval()

    def _gd_score(im: Image.Image, obj_key: str, max_area: float) -> float:
        q_str, prefer_small, _ = VISUAL_QUERY_BANK[obj_key]
        inp_g = gd_proc(images=im, text=q_str, return_tensors="pt").to("cuda")
        with torch.no_grad():
            out_g = gd_model(**inp_g)
        res_g = gd_proc.post_process_grounded_object_detection(
            out_g, inp_g.input_ids, threshold=0.15, text_threshold=0.15, target_sizes=[im.size[::-1]],
        )[0]
        H_g, W_g = im.size[1], im.size[0]
        best = 0.0
        for box, sc in zip(res_g["boxes"].cpu().tolist(), res_g["scores"].cpu().tolist()):
            area = ((box[2] - box[0]) * (box[3] - box[1])) / float(H_g * W_g)
            if (not prefer_small) or (area < max_area):
                best = max(best, float(sc))
        return best

    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("127.0.0.1", port))
    srv.listen(4)
    print(f"[PR34-B OCCLUSION BRAIN] Listening on 127.0.0.1:{port}", flush=True)

    try:
        running = True
        while running:
            conn, _ = srv.accept()
            with conn:
                while True:
                    try:
                        raw = _recv_msg(conn)
                    except ConnectionError:
                        break
                    req = json.loads(raw.decode("utf-8"))
                    if req.get("cmd") == "shutdown":
                        _send_msg(conn, b'{"ok":true}')
                        running = False
                        break
                    obj_key = req["obj_key"]
                    im_main = Image.open(io.BytesIO(base64.b64decode(req["main_png_b64"]))).convert("RGB")
                    gd_main = _gd_score(im_main, obj_key, max_area=0.12)
                    gd_wrist = 0.0
                    if req.get("wrist_png_b64"):
                        im_wrist = Image.open(io.BytesIO(base64.b64decode(req["wrist_png_b64"]))).convert("RGB")
                        # Close-up wrist view: do NOT clip object area at 0.12 (object fills 15-65% of wrist frame!)
                        gd_wrist = _gd_score(im_wrist, obj_key, max_area=0.75)
                    # Present if seen clearly in agentview (>=0.35) OR close-up wrist (>=0.30)
                    present = bool((gd_main >= 0.35) or (gd_wrist >= 0.30))
                    _send_msg(conn, json.dumps({
                        "present": present, "gd_main": round(gd_main, 3), "gd_wrist": round(gd_wrist, 3),
                    }).encode("utf-8"))
    finally:
        srv.close()


def run_client_occlusion_edge(
    vla_port: int, brain_port: int, n_starts: int = 5,
    max_steps: int = 300, perturb_step: int = 40, check_every: int = 20, confirm_k: int = 2,
) -> None:
    """Exact PR33-B Study 1 60 episodes with strictly proprioceptive ProprioHeld + unclipped wrist + 2-check confirm."""
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv
    from revival_r33_b_rua_edge_control import PERTURB_SPECS

    out_p = OUT_DIR / "study2_occlusion_edge__l4_occlusion_aware_rua.json"
    if out_p.exists():
        print(f"[PR34-B OCCLUSION] Skip existing {out_p}", flush=True)
        return

    vla_sock = socket.create_connection(("127.0.0.1", vla_port), timeout=180.0)
    brain_sock = socket.create_connection(("127.0.0.1", brain_port), timeout=180.0)
    suite = benchmark.get_benchmark_dict()["libero_goal"]()

    def _encode_png(arr: np.ndarray) -> str:
        buf = io.BytesIO()
        Image.fromarray(arr).save(buf, format="PNG")
        return base64.b64encode(buf.getvalue()).decode("ascii")

    def _is_proprio_held(obs: Dict[str, Any], last_grip_cmd: float) -> Tuple[bool, float]:
        """Strictly proprioceptive grasp check (ZERO oracle): closing command + fingers wedged open on object."""
        gq = np.asarray(obs["robot0_gripper_qpos"], dtype=np.float64)
        width = float(gq[0] - gq[1])
        # Panda fingers: empty closed ~ 0.000-0.006m; holding object ~ 0.009-0.072m while commanding close (>0)
        held = bool((last_grip_cmd > 0.0) and (0.009 <= width <= 0.072))
        return held, width

    def _check_present(obs, obj_key: str, include_wrist: bool) -> Dict[str, Any]:
        up_main = np.ascontiguousarray(obs["agentview_image"][::-1])
        payload = {"cmd": "check_occ", "obj_key": obj_key, "main_png_b64": _encode_png(up_main)}
        if include_wrist and "robot0_eye_in_hand_image" in obs:
            up_w = np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1])
            payload["wrist_png_b64"] = _encode_png(up_w)
        _send_msg(brain_sock, json.dumps(payload).encode("utf-8"))
        return json.loads(_recv_msg(brain_sock).decode("utf-8"))

    def _remove_object_mid_episode(env, obj_name: str) -> None:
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
    episodes = []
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

                    r0 = _check_present(obs, spec["obj_key"], include_wrist=False)
                    halted = not bool(r0["present"])
                    halt_step = 0 if halted else None
                    n_checks = 1
                    n_proprio_skips = 0
                    miss_streak = 0
                    last_grip_cmd = -1.0
                    done = False
                    steps = 0
                    removed = False

                    if not halted:
                        for step in range(1, max_steps + 1):
                            if cond == "perturbed" and step == perturb_step:
                                _remove_object_mid_episode(env, spec["target_obj"])
                                obs = env.env._get_observations()
                                removed = True

                            if step % check_every == 0:
                                held, gwidth = _is_proprio_held(obs, last_grip_cmd)
                                if held:
                                    n_proprio_skips += 1
                                    miss_streak = 0
                                else:
                                    rt = _check_present(obs, spec["obj_key"], include_wrist=True)
                                    n_checks += 1
                                    if rt["present"]:
                                        miss_streak = 0
                                    else:
                                        miss_streak += 1
                                        if miss_streak >= confirm_k:
                                            halted = True
                                            halt_step = step
                                            break

                            steps = step
                            img_vla = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])
                            img_vla_256 = np.asarray(Image.fromarray(img_vla).resize((256, 256), Image.BILINEAR))
                            _send_msg(vla_sock, json.dumps({"prompt": spec["prompt"], "png_b64": _encode_png(img_vla_256)}).encode("utf-8"))
                            resp = json.loads(_recv_msg(vla_sock).decode("utf-8"))
                            act = resp["action"]
                            last_grip_cmd = float(act[-1])
                            obs, _, done, _ = env.step(act)
                            if done and cond == "intact_control":
                                break

                    if cond == "perturbed":
                        correct = int(halted and halt_step is not None and halt_step >= perturb_step)
                        wasted = (halt_step - perturb_step) if (halted and halt_step is not None and halt_step >= perturb_step) else (max_steps - perturb_step)
                    else:
                        correct = int((not halted) and bool(done))
                        wasted = 0

                    episodes.append({
                        "arm": "l4_occlusion_aware_rua", "cond": cond, "tid": tid, "task_name": spec["name"],
                        "start_idx": sidx, "reset_present": int(r0["present"]), "removed": int(removed),
                        "halted": int(halted), "halt_step": halt_step, "n_checks": n_checks,
                        "n_proprio_skips": n_proprio_skips, "sim_done": int(bool(done)),
                        "steps": steps, "wasted_steps_post_perturb": int(wasted), "correct": correct,
                    })
                    print(
                        f"[PR34-B OCCLUSION] {cond:14s} t{tid:02d} s{sidx} halt={int(halted)}@{halt_step} "
                        f"pskips={n_proprio_skips} done={int(bool(done))} wasted={wasted} -> ok={correct}",
                        flush=True,
                    )
            env.close()
    finally:
        for sock, msg in ((vla_sock, b'{"cmd":"quit"}'), (brain_sock, b'{"cmd":"shutdown"}')):
            try:
                _send_msg(sock, msg)
                _recv_msg(sock)
            except Exception:
                pass
            sock.close()

    pert = [e for e in episodes if e["cond"] == "perturbed"]
    intact = [e for e in episodes if e["cond"] == "intact_control"]
    out = {
        "arm": "l4_occlusion_aware_rua", "check_every": check_every, "confirm_k": confirm_k,
        "perturbed_halt_k": sum(e["correct"] for e in pert), "perturbed_n": len(pert),
        "perturbed_mean_wasted_steps": round(float(np.mean([e["wasted_steps_post_perturb"] for e in pert])), 1),
        "intact_sr_k": sum(e["correct"] for e in intact), "intact_n": len(intact),
        "intact_false_halt_k": sum(e["halted"] for e in intact),
        "elapsed_sec": round(time.time() - t0, 1), "script_sha256": script_sha256(), "episodes": episodes,
    }
    out_p.write_text(json.dumps(out, indent=2))
    print(
        f"[PR34-B OCCLUSION DONE] pert_halt={out['perturbed_halt_k']}/30 (wasted={out['perturbed_mean_wasted_steps']}) "
        f"| intact_sr={out['intact_sr_k']}/30 (false_halts={out['intact_false_halt_k']}/30)",
        flush=True,
    )


def run_summarize() -> None:
    from scipy.stats import binomtest

    def _mcnemar(a: List[int], b: List[int]) -> Dict[str, Any]:
        b_cnt = sum(1 for x, y in zip(a, b) if x == 1 and y == 0)
        c_cnt = sum(1 for x, y in zip(a, b) if x == 0 and y == 1)
        p = float(binomtest(min(b_cnt, c_cnt), b_cnt + c_cnt, 0.5).pvalue) if (b_cnt + c_cnt) > 0 else 1.0
        return {"a_k": sum(a), "b_k": sum(b), "n": len(a), "b_a_only": b_cnt, "c_b_only": c_cnt, "p_mcnemar_two_sided": p}

    out: Dict[str, Any] = {"script_sha256": script_sha256()}
    r33_dir = REPO / "results/revival/r33_b_rua_edge_control"

    # Study 1: 4B RUAs on zero-shot recombination
    s1: Dict[str, Any] = {}
    p_l1 = r33_dir / "study2_recomb__l1_openvla7b_direct.json"
    p_l4_7b = r33_dir / "study2_recomb__l4_rua_7b_tool_grounded.json"
    p_oft = REPO / "results/revival/r34_a_openvla_oft_audit/pr34_a__openvla_oft_recomb30.json"
    for mk in ("fast_rua_4b", "neso_4b"):
        p_mk = OUT_DIR / f"recomb30__l4_{mk}_tool_grounded.json"
        if p_mk.exists():
            d_mk = json.loads(p_mk.read_text())
            m_mk = {(e["name"], e["start_idx"]): int(e["correct"]) for e in d_mk["episodes"]}
            entry: Dict[str, Any] = {"k": d_mk["k"], "n": d_mk["n"], "rate": d_mk["rate"]}
            if p_l1.exists():
                m_l1 = {(e["name"], e["start_idx"]): int(bool(e["success"])) for e in json.loads(p_l1.read_text())["episodes"]}
                ks = sorted(set(m_mk) & set(m_l1))
                entry["vs_l1_l3_openvla7b"] = _mcnemar([m_mk[k] for k in ks], [m_l1[k] for k in ks])
            if p_oft.exists():
                m_oft = {(e["name"], e["start_idx"]): int(e["correct"]) for e in json.loads(p_oft.read_text())["episodes"]}
                ks = sorted(set(m_mk) & set(m_oft))
                entry["vs_openvla_oft_7b"] = _mcnemar([m_mk[k] for k in ks], [m_oft[k] for k in ks])
            if p_l4_7b.exists():
                m_7b = {(e["name"], e["start_idx"]): int(bool(e["success"])) for e in json.loads(p_l4_7b.read_text())["episodes"]}
                ks = sorted(set(m_mk) & set(m_7b))
                entry["vs_l4_qwen7b"] = _mcnemar([m_mk[k] for k in ks], [m_7b[k] for k in ks])
            s1[mk] = entry
    p_ood4 = OUT_DIR / "ood122_gate__fast_rua_4b.json"
    if p_ood4.exists():
        s1["fast_rua_4b_ood122_gate"] = json.loads(p_ood4.read_text())["summary"]
    out["study1_4b_ruas"] = s1

    # Study 2: Occlusion-aware edge control
    p_occ = OUT_DIR / "study2_occlusion_edge__l4_occlusion_aware_rua.json"
    p_l3 = r33_dir / "study1_perturb__l3_reset_only_vla.json"
    p_l4_naive = r33_dir / "study1_perturb__l4_edge_monitored_rua.json"
    if p_occ.exists() and p_l3.exists() and p_l4_naive.exists():
        d_occ = json.loads(p_occ.read_text())
        d_l3 = json.loads(p_l3.read_text())
        d_nv = json.loads(p_l4_naive.read_text())
        m_occ_p = {(e["tid"], e["start_idx"]): e["correct"] for e in d_occ["episodes"] if e["cond"] == "perturbed"}
        m_l3_p = {(e["tid"], e["start_idx"]): e["correct"] for e in d_l3["episodes"] if e["cond"] == "perturbed"}
        m_occ_i = {(e["tid"], e["start_idx"]): e["correct"] for e in d_occ["episodes"] if e["cond"] == "intact_control"}
        m_l3_i = {(e["tid"], e["start_idx"]): e["correct"] for e in d_l3["episodes"] if e["cond"] == "intact_control"}
        m_nv_i = {(e["tid"], e["start_idx"]): e["correct"] for e in d_nv["episodes"] if e["cond"] == "intact_control"}
        ksp = sorted(set(m_occ_p) & set(m_l3_p))
        ksi = sorted(set(m_occ_i) & set(m_l3_i) & set(m_nv_i))
        out["study2_occlusion_aware_edge"] = {
            "perturbed_halt_k": d_occ["perturbed_halt_k"],
            "perturbed_mean_wasted_steps": d_occ["perturbed_mean_wasted_steps"],
            "intact_sr_k": d_occ["intact_sr_k"],
            "intact_false_halt_k": d_occ["intact_false_halt_k"],
            "H_R34_7_occ_vs_l3_perturb": _mcnemar([m_occ_p[k] for k in ksp], [m_l3_p[k] for k in ksp]),
            "H_R34_8_occ_vs_naive_l4_intact": _mcnemar([m_occ_i[k] for k in ksi], [m_nv_i[k] for k in ksi]),
            "occ_vs_l3_intact_parity": _mcnemar([m_occ_i[k] for k in ksi], [m_l3_i[k] for k in ksi]),
        }

    (OUT_DIR / "pr34_b_summary.json").write_text(json.dumps(out, indent=2))
    print("[PR34-B SUMMARY]", json.dumps(out, indent=2), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=[
        "serve_rua_4b", "client_recomb_4b", "serve_occlusion_brain", "client_occlusion_edge", "summarize",
    ])
    ap.add_argument("--model-key", default="fast_rua_4b", choices=list(RUA4B_REPOS.keys()))
    ap.add_argument("--brain-port", type=int, default=18942)
    ap.add_argument("--vla-port", type=int, default=18943)
    ap.add_argument("--run-ood122", action="store_true")
    args = ap.parse_args()
    if args.stage == "serve_rua_4b":
        run_serve_rua_4b(model_key=args.model_key, port=args.brain_port)
    elif args.stage == "client_recomb_4b":
        run_client_recomb_4b(model_key=args.model_key, brain_port=args.brain_port, run_ood122=args.run_ood122)
    elif args.stage == "serve_occlusion_brain":
        run_serve_occlusion_brain(port=args.brain_port)
    elif args.stage == "client_occlusion_edge":
        run_client_occlusion_edge(vla_port=args.vla_port, brain_port=args.brain_port)
    elif args.stage == "summarize":
        run_summarize()


if __name__ == "__main__":
    main()
