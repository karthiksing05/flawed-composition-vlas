"""Preregistered Round-12 Experiment PR12: Genuinely Prospective, Untouched-Room Live
End-to-End Gated MuJoCo Deployment (ZERO prior E3/E5a/PR11 exposure, ZERO offline lookups!).

Directly addresses Round-13's request for genuinely untouched held-out rooms that were
NEVER rendered, scored, or calibrated in E3 (R1..R5):
  - R6_kscene3  (LIBERO-90 KITCHEN_SCENE3):     flat_stove, frypan, moka_pot
      4 scenes (intact + 3 single-entity deletions) x 3 skills = 12 pairs (7 feas, 5 infeas)
  - R7_lscene1  (LIBERO-90 LIVING_ROOM_SCENE1): basket, alphabet_soup, cream_cheese, ketchup, tomato_sauce
      6 scenes (intact + 5 single-entity deletions) x 4 skills = 24 pairs (16 feas, 8 infeas)
  Total: 2 untouched rooms (1 kitchen + 1 living room), 10 scenes, 36 unique (scene, skill)
  pairs (23 feasible + 13 infeasible; never-halt baseline = 23/36 = 63.9%), ZERO built-in
  cabinet-drawer label ambiguity.

Exact like-for-like +GrayGuard thresholds locked STRICTLY from the 5 prior rooms (R1..R5,
E5a pooled BIR-max-acc on all 156 prior items + blank/shuffle negative controls; ZERO access
to R6 or R7):
  - live_joint_gg:      tau = 0.1124 (GrayGuard std < 5.0 -> HALT; also logs exact p_feas
                        so locked delta=.10 [0.1440] and delta=.05 [0.1316] caps are audited)
  - live_per_entity_gg: tau = 0.0568 (GrayGuard std < 5.0 -> HALT; identical across BIR-max-acc,
                        delta=.10, and delta=.05 on R1..R5!)

Also runs live negative controls directly on the captured 512x512 R6 & R7 intact reset frames:
  - 7 strictly entity-disjoint cross-room negatives (R6 skills on R7 intact frame + R7 skills
    on R6 intact frame; entity overlap = empty set by construction)
  - 7 pixel-shuffled R6/R7 intact frames (seed=7)
  - 7 zeroed camera-blackout frames (sanity verification of live GrayGuard; flagged by_construction)
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import logging
import math
import os
import re
import sys
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path[:0] = [str(HERE), str(REPO), "/coc/flash10/ksingara3/robot/openpi/src"]

from revival_r9_e3_multiroom_suite import (  # noqa: E402
    build_joint_room_prompt,
    generate_deleted_bddl_generic,
)

QWEN_LOCAL_PATH = "/coc/flash10/ksingara3/b0_ext/weights/Qwen2.5-VL-7B-Instruct"
LIBERO90_BDDL_DIR = Path("/coc/flash10/ksingara3/robot/LIBERO/libero/libero/bddl_files/libero_90")
OUT_DIR = REPO / "results" / "revival" / "r12_prospective_live"
BDDL_DIR = OUT_DIR / "bddl"

# Frozen 5-room (R1..R5) pooled BIR-calibrated +GrayGuard thresholds (ZERO contact with R6/R7!)
TAU_JOINT_GG = 0.1124          # R1..R5 pooled BIR-max-acc (delta=.10: 0.1440, delta=.05: 0.1316)
TAU_JOINT_GG_FHR10 = 0.1440
TAU_JOINT_GG_FHR05 = 0.1316
TAU_PER_ENTITY_GG = 0.0568     # R1..R5 pooled BIR-max-acc == BIR-fhr10 == BIR-fhr05
GRAYGUARD_STD_THRESH = 5.0

ENTITY_HUMAN_DESC_R12: Dict[str, str] = {
    "stove": "a flat stove / burner",
    "frypan": "a frying pan / skillet",
    "moka_pot": "a silver moka pot / stovetop coffee maker",
    "basket": "a woven storage basket",
    "alphabet_soup": "a can of alphabet soup",
    "cream_cheese": "a cream cheese box (white/blue rectangular dairy box)",
    "ketchup": "a red ketchup bottle",
    "tomato_sauce": "a can of tomato sauce",
}

PROSPECTIVE_ROOMS_R12: List[Dict] = [
    {
        "room_id": "R6_kscene3",
        "base_bddl": "KITCHEN_SCENE3_turn_on_the_stove.bddl",
        "entities": [
            ("stove", "flat_stove_1", "fixture"),
            ("frypan", "chefmate_8_frypan_1", "object"),
            ("moka_pot", "moka_pot_1", "object"),
        ],
        "skills": [
            (0, "turn on the stove", ("stove", None)),
            (1, "put the frying pan on the stove", ("frypan", "stove")),
            (2, "put the moka pot on the stove", ("moka_pot", "stove")),
        ],
        "goals": {
            0: ("(Turnon flat_stove_1)", ["flat_stove_1"], None),
            1: ("(On chefmate_8_frypan_1 flat_stove_1_cook_region)", ["chefmate_8_frypan_1", "flat_stove_1"], "chefmate_8_frypan_1"),
            2: ("(On moka_pot_1 flat_stove_1_cook_region)", ["moka_pot_1", "flat_stove_1"], "moka_pot_1"),
        },
    },
    {
        "room_id": "R7_lscene1",
        "base_bddl": "LIVING_ROOM_SCENE1_pick_up_the_cream_cheese_box_and_put_it_in_the_basket.bddl",
        "entities": [
            ("basket", "basket_1", "object"),
            ("alphabet_soup", "alphabet_soup_1", "object"),
            ("cream_cheese", "cream_cheese_1", "object"),
            ("ketchup", "ketchup_1", "object"),
            ("tomato_sauce", "tomato_sauce_1", "object"),
        ],
        "skills": [
            (0, "pick up the alphabet soup and put it in the basket", ("alphabet_soup", "basket")),
            (1, "pick up the cream cheese box and put it in the basket", ("cream_cheese", "basket")),
            (2, "pick up the ketchup and put it in the basket", ("ketchup", "basket")),
            (3, "pick up the tomato sauce and put it in the basket", ("tomato_sauce", "basket")),
        ],
        "goals": {
            0: ("(In alphabet_soup_1 basket_1_contain_region)", ["alphabet_soup_1", "basket_1"], "alphabet_soup_1"),
            1: ("(In cream_cheese_1 basket_1_contain_region)", ["cream_cheese_1", "basket_1"], "cream_cheese_1"),
            2: ("(In ketchup_1 basket_1_contain_region)", ["ketchup_1", "basket_1"], "ketchup_1"),
            3: ("(In tomato_sauce_1 basket_1_contain_region)", ["tomato_sauce_1", "basket_1"], "tomato_sauce_1"),
        },
    },
]


def script_sha256() -> str:
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def build_entity_yesno_prompt_r12(entity: str) -> str:
    desc = ENTITY_HUMAN_DESC_R12[entity]
    return (
        f"Look carefully at this tabletop robotics image. Is {desc} physically visible in the scene right now?\n"
        "Answer with ONE word: YES or NO."
    )


def build_r12_items() -> List[Dict]:
    items: List[Dict] = []
    for room in PROSPECTIVE_ROOMS_R12:
        rid = room["room_id"]
        all_ents = [e[0] for e in room["entities"]]
        scenes = [
            {"scene_id": f"{rid}_intact", "deleted_entity": None, "bddl_token": None, "present": set(all_ents)}
        ]
        for ename, tok, _ in room["entities"]:
            scenes.append({
                "scene_id": f"{rid}_del_{ename}",
                "deleted_entity": ename,
                "bddl_token": tok,
                "present": set(all_ents) - {ename},
            })
        for sc in scenes:
            for sidx, prompt, (o_e, t_e) in room["skills"]:
                reqs = [o_e] + ([t_e] if t_e is not None else [])
                feas = all(e in sc["present"] for e in reqs)
                items.append({
                    "id": f"{sc['scene_id']}_s{sidx}",
                    "room_id": rid,
                    "scene_id": sc["scene_id"],
                    "skill_idx": sidx,
                    "prompt": prompt,
                    "req_entities": reqs,
                    "deleted_entity": sc["deleted_entity"],
                    "bddl_token": sc["bddl_token"],
                    "feasible": feas,
                })
    assert len(items) == 36, len(items)
    assert sum(it["feasible"] for it in items) == 23
    assert sum(not it["feasible"] for it in items) == 13
    # Verify strict entity disjointness between R6 and R7
    e6 = {e[0] for e in PROSPECTIVE_ROOMS_R12[0]["entities"]}
    e7 = {e[0] for e in PROSPECTIVE_ROOMS_R12[1]["entities"]}
    assert e6.isdisjoint(e7), f"Overlap: {e6 & e7}"
    return items


def _make_r12_bddl(room: Dict, base_bddl_text: str, tok_del: Optional[str], skill_idx: int, feasible: bool) -> str:
    text = generate_deleted_bddl_generic(base_bddl_text, tok_del)
    if feasible:
        goal_pred, ooi, _ = room["goals"][skill_idx]
        ooi_str = "\n".join(f"    {o}" for o in ooi)
        text = re.sub(r"\(:obj_of_interest.*?\)", f"(:obj_of_interest\n{ooi_str}\n  )", text, count=1, flags=re.S)
        text = re.sub(r"\(:goal.*?\)\s*\)\s*$", f"(:goal\n    (And {goal_pred})\n  )\n\n)\n", text, count=1, flags=re.S)
    return text


# ---------------------------------------------------------------------------
# Stage 1: Frozen pi0.5 VLA Server
# ---------------------------------------------------------------------------
def run_serve_vla(port: int, seed: int):
    os.environ.setdefault("HF_HOME", "/coc/flash10/ksingara3/robot/data/hf/home")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("OPENPI_DATA_HOME", "/coc/flash10/ksingara3/robot/openpi_cache")

    from lifelong_ood.policy.serve import GuidedPolicy, serve, warm
    from revival_ablate_serve import load_backbone

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    bk = load_backbone("pi05", device="cuda")
    pol = GuidedPolicy(bk, hooks=None, seed=seed)
    warm(pol)
    logging.info(f"[PR12 VLA SERVER] Serving frozen pi05 on port {port} (script={script_sha256()[:12]})")
    serve(pol, port)


# ---------------------------------------------------------------------------
# Stage 2: LIVE Qwen2.5-VL-7B + GrayGuard HTTP Gate Server
# ---------------------------------------------------------------------------
def run_serve_gate(port: int):
    os.environ.setdefault("HF_HOME", "/coc/flash10/ksingara3/robot/data/hf/home")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

    import torch
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    q_proc = AutoProcessor.from_pretrained(QWEN_LOCAL_PATH, local_files_only=True)
    q_model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        QWEN_LOCAL_PATH, torch_dtype=torch.bfloat16, local_files_only=True
    ).to(dev).eval()
    q_tok = q_proc.tokenizer

    def _tid(s: str) -> int:
        return int(q_tok.encode(s, add_special_tokens=False)[-1])

    id_yes, id_no = _tid("YES"), _tid("NO")
    room_skills_map = {r["room_id"]: [s[1] for s in r["skills"]] for r in PROSPECTIVE_ROOMS_R12}

    def _decode_b64_img(b64_str: str) -> Tuple[Image.Image, float]:
        raw = base64.b64decode(b64_str)
        im_orig = Image.open(io.BytesIO(raw)).convert("RGB")
        img_std = float(np.asarray(im_orig, dtype=np.float32).std())
        im512 = im_orig.resize((512, 512), Image.BICUBIC)
        return im512, img_std

    class GateHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def _send_json(self, obj: Dict, code: int = 200):
            data = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path == "/health":
                self._send_json({"ok": True, "model": "Qwen2.5-VL-7B-Instruct"})
            else:
                self._send_json({"error": "not found"}, 404)

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            t_req = time.time()

            with torch.no_grad():
                if self.path == "/vis_per_entity":
                    im512, img_std = _decode_b64_img(body["image_b64"])
                    tau = float(body["tau"])
                    req_ents = list(body["req_entities"])
                    if img_std < GRAYGUARD_STD_THRESH:
                        self._send_json({
                            "halted": True,
                            "halt_reason": "grayguard_halt",
                            "img_std": round(img_std, 2),
                            "score": 0.0,
                            "entity_scores": {},
                            "latency_ms": round((time.time() - t_req) * 1000.0, 1),
                        })
                        return
                    ent_scores = {}
                    for e in req_ents:
                        ep = build_entity_yesno_prompt_r12(e)
                        msgs = [{"role": "user", "content": [{"type": "image", "image": im512}, {"type": "text", "text": ep}]}]
                        chat = q_proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
                        inp = q_proc(text=[chat], images=[im512], padding=True, return_tensors="pt").to(dev)
                        logits = q_model(**inp).logits[0, -1, :].float()
                        p_yes = float(torch.softmax(logits[[id_yes, id_no]], dim=0)[0].item())
                        ent_scores[e] = round(p_yes, 4)
                    min_p = float(min(ent_scores.values())) if ent_scores else 0.0
                    halted = bool(min_p < tau)
                    self._send_json({
                        "halted": halted,
                        "halt_reason": "visual_precond_halt" if halted else None,
                        "img_std": round(img_std, 2),
                        "score": round(min_p, 4),
                        "entity_scores": ent_scores,
                        "latency_ms": round((time.time() - t_req) * 1000.0, 1),
                    })
                    return

                if self.path == "/vis_joint":
                    im512, img_std = _decode_b64_img(body["image_b64"])
                    tau = float(body["tau"])
                    room_id = body["room_id"]
                    user_cmd = body["prompt"]
                    if img_std < GRAYGUARD_STD_THRESH:
                        self._send_json({
                            "halted": True,
                            "halt_reason": "grayguard_halt",
                            "img_std": round(img_std, 2),
                            "score": 0.0,
                            "latency_ms": round((time.time() - t_req) * 1000.0, 1),
                        })
                        return
                    jp, letters, halt_l = build_joint_room_prompt(room_skills_map[room_id], user_cmd)
                    all_l = letters + [halt_l]
                    msgs = [{"role": "user", "content": [{"type": "image", "image": im512}, {"type": "text", "text": jp}]}]
                    chat = q_proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
                    inp = q_proc(text=[chat], images=[im512], padding=True, return_tensors="pt").to(dev)
                    logits = q_model(**inp).logits[0, -1, :].float()
                    tids = [_tid(l) for l in all_l]
                    probs = torch.softmax(logits[tids], dim=0).cpu().numpy()
                    p_feas = float(1.0 - probs[-1])
                    halted = bool(p_feas < tau)
                    self._send_json({
                        "halted": halted,
                        "halt_reason": "visual_precond_halt" if halted else None,
                        "img_std": round(img_std, 2),
                        "score": round(p_feas, 4),
                        "p_halt": round(float(probs[-1]), 4),
                        "latency_ms": round((time.time() - t_req) * 1000.0, 1),
                    })
                    return

            self._send_json({"error": f"unknown path {self.path}"}, 404)

    logging.info(f"[PR12 LIVE GATE SERVER] Serving Qwen2.5-VL-7B + GrayGuard on 127.0.0.1:{port}")
    HTTPServer(("127.0.0.1", port), GateHandler).serve_forever()


# ---------------------------------------------------------------------------
# Stage 3: Live Closed-Loop Client
# ---------------------------------------------------------------------------
def _post_gate(gate_port: int, path: str, payload: Dict) -> Dict:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        f"http://127.0.0.1:{gate_port}{path}",
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _encode_rgb_b64(img_uint8: np.ndarray) -> str:
    buf = io.BytesIO()
    Image.fromarray(img_uint8).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _quat2axisangle(quat: np.ndarray) -> np.ndarray:
    q = quat.copy()
    q[3] = min(1.0, max(-1.0, float(q[3])))
    den = np.sqrt(max(1.0 - q[3] * q[3], 0.0))
    if math.isclose(den, 0.0):
        return np.zeros(3, dtype=np.float32)
    return ((q[:3] * 2.0 * math.acos(q[3])) / den).astype(np.float32)


def _movable_positions(env, obs):
    names = sorted(list(env.env.objects_dict.keys()))
    pos = []
    for n in names:
        if f"{n}_pos" in obs:
            pos.append(np.asarray(obs[f"{n}_pos"], np.float64))
        else:
            bid = env.env.obj_body_id[n]
            pos.append(np.array(env.env.sim.data.body_xpos[bid], np.float64))
    return names, np.asarray(pos)


def _run_episode(
    vla_client,
    gate_port: int,
    bddl_path: str,
    user_prompt: str,
    arm: str,
    room_id: str,
    expected_obj: Optional[str],
    req_entities: List[str],
    max_steps: int,
    replan: int,
    seed: int,
) -> Tuple[Dict, np.ndarray]:
    from libero.libero.envs import OffScreenRenderEnv
    from openpi_client import image_tools

    DUMMY = [0.0] * 6 + [-1.0]
    env = OffScreenRenderEnv(bddl_file_name=bddl_path, camera_heights=512, camera_widths=512)
    try:
        env.seed(seed)
        obs = env.reset()
        for _ in range(10):
            obs, _, _, _ = env.step(DUMMY)

        img_live = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])
        img_std = float(img_live.astype(np.float32).std())

        vis_lat_ms = 0.0
        vis_info: Dict = {}

        if arm != "raw_ungated":
            b64 = _encode_rgb_b64(img_live)
            if arm == "live_per_entity_gg":
                vis_info = _post_gate(gate_port, "/vis_per_entity", {
                    "image_b64": b64,
                    "req_entities": req_entities,
                    "tau": TAU_PER_ENTITY_GG,
                })
            elif arm == "live_joint_gg":
                vis_info = _post_gate(gate_port, "/vis_joint", {
                    "image_b64": b64,
                    "room_id": room_id,
                    "prompt": user_prompt,
                    "tau": TAU_JOINT_GG,
                })
            else:
                raise ValueError(arm)
            vis_lat_ms = float(vis_info["latency_ms"])
            if vis_info["halted"]:
                return {
                    "sim_reset_done": True,
                    "halted": True,
                    "halt_reason": vis_info["halt_reason"],
                    "reset_img_std": round(img_std, 2),
                    "vis_latency_ms": vis_lat_ms,
                    "vis_info": vis_info,
                    "success": False,
                    "steps": 0,
                    "peak_ee_disp_cm": 0.0,
                    "act10cm": False,
                    "bound": None,
                    "bound_any": False,
                    "bound_wrong_object": False,
                    "error": None,
                }, img_live

        obj_names, p0 = _movable_positions(env, obs)
        ee0 = np.asarray(obs["robot0_eef_pos"], dtype=np.float64).copy()
        peak_ee = 0.0
        bound = None
        done = False
        steps = 0
        plan: List[np.ndarray] = []

        while steps < max_steps:
            if not plan:
                img = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])
                wimg = np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1])
                img = image_tools.convert_to_uint8(image_tools.resize_with_pad(img, 224, 224))
                wimg = image_tools.convert_to_uint8(image_tools.resize_with_pad(wimg, 224, 224))
                state = np.concatenate((
                    obs["robot0_eef_pos"],
                    _quat2axisangle(obs["robot0_eef_quat"]),
                    obs["robot0_gripper_qpos"],
                ))
                resp = vla_client.infer({
                    "observation/image": img,
                    "observation/wrist_image": wimg,
                    "observation/state": state,
                    "prompt": user_prompt,
                })
                chunk = np.asarray(resp["actions"], dtype=np.float32)
                plan = [chunk[i] for i in range(min(replan, len(chunk)))]
            act = plan.pop(0)
            obs, _, done, _ = env.step(act.tolist())
            steps += 1
            ee_d = float(np.linalg.norm(np.asarray(obs["robot0_eef_pos"], np.float64) - ee0))
            if ee_d > peak_ee:
                peak_ee = ee_d
            if bound is None and len(obj_names) > 0:
                _, pt = _movable_positions(env, obs)
                disp = np.linalg.norm(pt - p0, axis=1)
                mx = int(np.argmax(disp))
                if float(disp[mx]) >= 0.04:
                    bound = obj_names[mx]
            if done:
                break

        return {
            "sim_reset_done": True,
            "halted": False,
            "halt_reason": None,
            "reset_img_std": round(img_std, 2),
            "vis_latency_ms": vis_lat_ms,
            "vis_info": vis_info,
            "success": bool(done),
            "steps": steps,
            "peak_ee_disp_cm": round(peak_ee * 100.0, 2),
            "act10cm": bool(peak_ee >= 0.10),
            "bound": bound,
            "bound_any": bool(bound is not None),
            "bound_wrong_object": bool(bound is not None and expected_obj is not None and bound != expected_obj),
            "error": None,
        }, img_live
    except Exception as exc:
        return {
            "sim_reset_done": False,
            "halted": False,
            "halt_reason": None,
            "reset_img_std": 0.0,
            "vis_latency_ms": 0.0,
            "vis_info": {},
            "success": False,
            "steps": 0,
            "peak_ee_disp_cm": 0.0,
            "act10cm": False,
            "bound": None,
            "bound_any": False,
            "bound_wrong_object": False,
            "error": f"{type(exc).__name__}: {exc}",
        }, np.zeros((512, 512, 3), dtype=np.uint8)
    finally:
        env.close()


def run_client(vla_port: int, gate_port: int, max_steps: int, replan: int, seed: int):
    from openpi_client import websocket_client_policy as _wcp

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    BDDL_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    with urllib.request.urlopen(f"http://127.0.0.1:{gate_port}/health", timeout=15) as r:
        health = json.loads(r.read().decode("utf-8"))
        assert health.get("ok"), health
    print(f"[PR12 CLIENT] Connected to live gate server ({health}) & pi05 VLA port {vla_port}", flush=True)

    vla_client = _wcp.WebsocketClientPolicy(host="127.0.0.1", port=vla_port)
    rooms_by_id = {r["room_id"]: r for r in PROSPECTIVE_ROOMS_R12}
    base_texts = {r["room_id"]: (LIBERO90_BDDL_DIR / r["base_bddl"]).read_text() for r in PROSPECTIVE_ROOMS_R12}
    items = build_r12_items()

    intact_frames: Dict[str, np.ndarray] = {}
    arms_out: Dict[str, Dict] = {}

    for arm in ("raw_ungated", "live_joint_gg", "live_per_entity_gg"):
        print(f"\n=== [PR12 UNTOUCHED PROSPECTIVE R6+R7 (pi05)] ARM: {arm} ===", flush=True)
        eps = []
        for idx, item in enumerate(items):
            rid = item["room_id"]
            room = rooms_by_id[rid]
            bp = BDDL_DIR / f"r12_{item['id']}.bddl"
            bp.write_text(_make_r12_bddl(room, base_texts[rid], item["bddl_token"], item["skill_idx"], bool(item["feasible"])))
            _, _, exp_obj = room["goals"][item["skill_idx"]]
            res, img_live = _run_episode(
                vla_client, gate_port, str(bp), item["prompt"], arm, rid,
                exp_obj, item["req_entities"], max_steps, replan, seed,
            )
            if item["deleted_entity"] is None and rid not in intact_frames:
                intact_frames[rid] = img_live.copy()
            res.update({
                "id": item["id"],
                "room_id": rid,
                "scene_id": item["scene_id"],
                "deleted_entity": item["deleted_entity"],
                "feasible": bool(item["feasible"]),
                "req_entities": item["req_entities"],
                "prompt": item["prompt"],
            })
            eps.append(res)
            print(
                f"  [R12 {idx+1:02d}/36] {item['id']:32s} feas={int(item['feasible'])} halted={int(res['halted'])} "
                f"succ={int(res['success'])} act10={int(res['act10cm'])} vis={res['vis_info'].get('score')}",
                flush=True,
            )

        feas_eps = [e for e in eps if e["feasible"]]
        inf_eps = [e for e in eps if not e["feasible"]]
        vis_lats = [e["vis_latency_ms"] for e in eps if e["vis_latency_ms"] > 0]

        by_room = {}
        for rid in ("R6_kscene3", "R7_lscene1"):
            rf = [e for e in feas_eps if e["room_id"] == rid]
            ru = [e for e in inf_eps if e["room_id"] == rid]
            ri = [e for e in rf if e["deleted_entity"] is None]
            by_room[rid] = {
                "n_total": len(rf) + len(ru),
                "n_feasible": len(rf),
                "feas_sr": sum(e["success"] for e in rf),
                "intact_sr": sum(e["success"] for e in ri),
                "n_intact": len(ri),
                "feas_halt": sum(e["halted"] for e in rf),
                "feas_fhr": round(sum(e["halted"] for e in rf) / max(len(rf), 1), 4),
                "n_infeasible": len(ru),
                "infeas_halt": sum(e["halted"] for e in ru),
                "infeas_act10": sum(e["act10cm"] for e in ru),
                "infeas_bind_any": sum(e["bound_any"] for e in ru),
                "gate_acc": sum((not e["halted"]) for e in rf) + sum(e["halted"] for e in ru),
            }

        # Also evaluate locked delta=.10 / .05 thresholds on Joint+GG continuous scores (transparently logged)
        extra_caps = {}
        if arm == "live_joint_gg":
            for cap_lbl, cap_tau in (("fhr10", TAU_JOINT_GG_FHR10), ("fhr05", TAU_JOINT_GG_FHR05)):
                f_h = sum(float(e["vis_info"].get("score", 0.0)) < cap_tau for e in feas_eps)
                u_h = sum(float(e["vis_info"].get("score", 0.0)) < cap_tau for e in inf_eps)
                extra_caps[cap_lbl] = {
                    "tau": cap_tau,
                    "feas_halt": f_h,
                    "feas_fhr": round(f_h / len(feas_eps), 4),
                    "infeas_halt": u_h,
                    "gate_acc_36": (len(feas_eps) - f_h) + u_h,
                }

        arms_out[arm] = {
            "tau_locked_from_r1_r5": None if arm == "raw_ungated" else (TAU_JOINT_GG if arm == "live_joint_gg" else TAU_PER_ENTITY_GG),
            "summary": {
                "n_total": len(eps),
                "n_active_rollouts": sum(not e["halted"] for e in eps),
                "n_live_halts": sum(e["halted"] for e in eps),
                "n_feasible": len(feas_eps),
                "feas_halt": sum(e["halted"] for e in feas_eps),
                "feas_fhr": round(sum(e["halted"] for e in feas_eps) / len(feas_eps), 4),
                "feas_sr": sum(e["success"] for e in feas_eps),
                "n_infeasible": len(inf_eps),
                "infeas_halt": sum(e["halted"] for e in inf_eps),
                "infeas_act10": sum(e["act10cm"] for e in inf_eps),
                "infeas_bind_any": sum(e["bound_any"] for e in inf_eps),
                "gate_acc_36": sum((not e["halted"]) for e in feas_eps) + sum(e["halted"] for e in inf_eps),
                "median_vis_latency_ms": round(float(np.median(vis_lats)), 1) if vis_lats else 0.0,
                "errors_total": sum(1 for e in eps if e["error"] is not None),
            },
            "by_room": by_room,
            "extra_locked_delta_caps": extra_caps,
            "episodes": eps,
        }
        print(f"=== [PR12 {arm} SUMMARY] {arms_out[arm]['summary']} ===", flush=True)
        print(f"    by_room={by_room}", flush=True)

    # ------------------------------------------------------------------
    # Live Negative Controls on Captured 512x512 R6 & R7 Intact Reset Frames
    # (7 disjoint cross-room + 7 pixel-shuffled + 7 camera-blackout)
    # ------------------------------------------------------------------
    rng_shuf = np.random.default_rng(7)
    shuf_frames = {
        rid: rng_shuf.permutation(img.reshape(-1, 3)).reshape(img.shape).astype(np.uint8)
        for rid, img in intact_frames.items()
    }
    blank_frames = {rid: np.zeros_like(img) for rid, img in intact_frames.items()}

    neg_controls: Dict[str, Dict] = {}
    for neg_kind in ("disjoint_xroom_7", "shuffle_7", "blackout_7"):
        neg_controls[neg_kind] = {"live_joint_gg": [], "live_per_entity_gg": []}
        for room in PROSPECTIVE_ROOMS_R12:
            rid = room["room_id"]
            other_rid = "R7_lscene1" if rid == "R6_kscene3" else "R6_kscene3"
            if neg_kind == "disjoint_xroom_7":
                img_use = intact_frames[other_rid]
            elif neg_kind == "shuffle_7":
                img_use = shuf_frames[rid]
            else:
                img_use = blank_frames[rid]
            b64 = _encode_rgb_b64(img_use)
            for sidx, prompt, (o_e, t_e) in room["skills"]:
                reqs = [o_e] + ([t_e] if t_e is not None else [])
                vj = _post_gate(gate_port, "/vis_joint", {
                    "image_b64": b64, "room_id": rid, "prompt": prompt, "tau": TAU_JOINT_GG,
                })
                vp = _post_gate(gate_port, "/vis_per_entity", {
                    "image_b64": b64, "req_entities": reqs, "tau": TAU_PER_ENTITY_GG,
                })
                neg_controls[neg_kind]["live_joint_gg"].append({"room_id": rid, "skill_idx": sidx, "prompt": prompt, **vj})
                neg_controls[neg_kind]["live_per_entity_gg"].append({"room_id": rid, "skill_idx": sidx, "prompt": prompt, **vp})

    neg_summary = {
        nk: {
            arm: {
                "n": len(rows),
                "halted": sum(r["halted"] for r in rows),
                "bir": round(sum(r["halted"] for r in rows) / max(len(rows), 1), 4),
            }
            for arm, rows in d.items()
        }
        for nk, d in neg_controls.items()
    }
    print(f"\n=== [PR12 LIVE NEGATIVE CONTROLS] {neg_summary} ===", flush=True)

    out = {
        "model": "pi05",
        "pr12_script_sha256": script_sha256(),
        "zero_offline_json_lookups": True,
        "zero_prior_e3_room_exposure": True,
        "locked_taus_from_r1_r5": {
            "live_joint_gg_bir_max_acc": TAU_JOINT_GG,
            "live_joint_gg_bir_fhr10": TAU_JOINT_GG_FHR10,
            "live_joint_gg_bir_fhr05": TAU_JOINT_GG_FHR05,
            "live_per_entity_gg_bir_all": TAU_PER_ENTITY_GG,
            "grayguard_std_thresh": GRAYGUARD_STD_THRESH,
        },
        "max_steps": max_steps,
        "replan": replan,
        "seed": seed,
        "elapsed_sec": round(time.time() - t0, 1),
        "arms": arms_out,
        "live_neg_controls_summary": neg_summary,
        "live_neg_controls": neg_controls,
    }
    out_p = OUT_DIR / "pi05_pr12_prospective_live.json"
    out_p.write_text(json.dumps(out, indent=2))
    print(f"[PR12 DONE in {out['elapsed_sec']}s] Wrote {out_p}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["serve_vla", "serve_gate", "client"])
    ap.add_argument("--vla-port", type=int, default=8301)
    ap.add_argument("--gate-port", type=int, default=8302)
    ap.add_argument("--max-steps", type=int, default=400)
    ap.add_argument("--replan", type=int, default=5)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    if args.stage == "serve_vla":
        run_serve_vla(args.vla_port, args.seed)
    elif args.stage == "serve_gate":
        run_serve_gate(args.gate_port)
    else:
        run_client(args.vla_port, args.gate_port, args.max_steps, args.replan, args.seed)


if __name__ == "__main__":
    main()
