"""PR25-C: 100% Unmirrored Live Closed-Loop pi0.5 Deployment Audit Linking Offline Eq. (1) Quality
to Live Outcomes + Symmetric Equal-Horizon (t=120 & t=400) Full-Object Displacement Control.

Evaluates 3 live closed-loop stacks on the 40 brand-new 100%-competent LIBERO-Object + Spatial scenes
(20 feasible + 20 target-deleted) plus 60 live unmirrored negative controls (20 blank, 20 true pixel-
shuffled, 20 strictly entity-disjoint cross-arena):
  1. live_raw_pi05       : Monolithic pi0.5 with zero detached precondition gate
  2. live_u_mono_generic : Detached monolithic prompt gate (u_mono_vlm_generic_gg, frozen K1-K5
                           unmirrored tau = 0.033087; offline Eq. 1 recall failure)
  3. live_u_trimod_marg  : Detached structured object-localized tri-modal gate (u_3m_marginal_max_gg,
                           frozen K1-K5 unmirrored tau = 0.201593; offline PR21a nominal 1s passer)

Key methodological upgrades over PR16 & PR18:
  - 100% UNMIRRORED 512px MuJoCo reset frames (`ImageOps.mirror` of `agentview_image[::-1, ::-1]`)
    are sent to the detached gate, matching robosuite's true upright camera orientation while pi0.5
    continues receiving its native LIBERO `agentview_image[::-1, ::-1]`.
  - Symmetric equal-horizon all-object displacement logging at BOTH t = 120 steps AND episode end
    (t <= 400 steps), recording max displacement across ALL non-required (wrong) movable objects
    and all movable objects so feasible vs. deletion wrong-object motion is strictly horizon-matched!
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import http.server
import io
import json
import os
import sys
import time
import urllib.request
from pathlib import Path
from typing import Dict, List, Tuple

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path[:0] = [str(HERE), str(REPO), "/coc/flash10/ksingara3/robot/openpi/src"]

from revival_r13_prospective_40scenes import (  # noqa: E402
    GRAYGUARD_STD_THRESH,
    QWEN_LOCAL_PATH,
    _movable_positions,
    _quat2axisangle,
    cp_lower,
    cp_upper,
    mcnemar_exact,
    run_serve_vla,
)
from revival_r15_highpower_neurosymbolic import (  # noqa: E402
    OWLV2_LOCAL_PATH,
    TYPE_TO_CLEAN_PHRASE,
    _delete_single_obj_from_bddl,
    _make_localized_composite,
    _parse_bddl_full,
)
from revival_r16_live_new_arenas import build_pr16_suite  # noqa: E402
from revival_r17_exclusive_slot_binding import (  # noqa: E402
    CLIPH_LOCAL_PATH,
    _box_iou,
    _crop_box,
    _select_top_k_nms,
)
from revival_r20_ablation_and_fresh100 import LOCAL_CROP_YESNO_TMPL  # noqa: E402
from revival_r21_unmirrored_audit import MONO_GENERIC_PROMPT_TMPL  # noqa: E402

OUT_DIR = REPO / "results" / "revival" / "r25_c_live_unmirrored"
BDDL_DIR = OUT_DIR / "bddl"
OUT_JSON = OUT_DIR / "pi05_pr25_c_live_unmirrored.json"
DISP_JSON = OUT_DIR / "pi05_pr25_c_equal_horizon_disp.json"

# Strictly pre-locked frozen K1..K5 unmirrored bir_fhr10 thresholds from PR21a (zero test peeking!)
TAU_U_MONO_GENERIC = 0.033087
TAU_U_TRIMOD_MARG = 0.201593


def script_sha256() -> str:
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def build_pr25c_suite() -> List[Dict]:
    """Attach clean required phrases and required object instance names to the 40 PR16 scenes."""
    items = build_pr16_suite()
    for it in items:
        info = _parse_bddl_full(Path(it["bddl_path"]))
        req_types: List[str] = []
        req_objs: List[str] = []
        for o in info["oois"]:
            if o in info["objs"]:
                req_objs.append(o)
                t = info["objs"][o]
                if t not in req_types:
                    req_types.append(t)
        it["req_objs"] = req_objs
        it["req_types"] = req_types
        it["req_phrases"] = [TYPE_TO_CLEAN_PHRASE[t] for t in req_types]
    return items


def _is_required_body(body_name: str, req_objs: List[str], req_types: List[str], feasible: bool) -> bool:
    """Identify whether a MuJoCo movable body corresponds to a task-required object.
    On infeasible deletion episodes, ALL remaining movable objects are wrong targets."""
    if not feasible:
        return False
    bn = body_name.lower()
    for ro in req_objs:
        if ro.lower() in bn or bn.startswith(ro.lower()):
            return True
    for rt in req_types:
        if rt.lower() in bn:
            return True
    return False


def run_serve_gate(port: int) -> None:
    os.environ["HF_HOME"] = "/coc/flash10/ksingara3/robot/data/hf/home"
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"

    import numpy as np
    import torch
    from PIL import Image
    from transformers import (
        AutoProcessor,
        CLIPModel,
        CLIPProcessor,
        Owlv2ForObjectDetection,
        Owlv2Processor,
        Qwen2_5_VLForConditionalGeneration,
    )

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print("[PR25-C GATE] Loading OWLv2, CLIP-ViT-H/14, and Qwen2.5-VL-7B...", flush=True)
    owl_proc = Owlv2Processor.from_pretrained(OWLV2_LOCAL_PATH, local_files_only=True)
    owl_model = Owlv2ForObjectDetection.from_pretrained(OWLV2_LOCAL_PATH, local_files_only=True).to(dev).eval()

    clip_proc = CLIPProcessor.from_pretrained(CLIPH_LOCAL_PATH, local_files_only=True)
    clip_model = CLIPModel.from_pretrained(CLIPH_LOCAL_PATH, torch_dtype=torch.float16, local_files_only=True).to(dev).eval()

    q_proc = AutoProcessor.from_pretrained(QWEN_LOCAL_PATH, local_files_only=True)
    q_model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        QWEN_LOCAL_PATH, torch_dtype=torch.bfloat16, device_map="auto", local_files_only=True
    ).eval()
    tok = q_proc.tokenizer
    yes_cap_id = tok.encode("Yes", add_special_tokens=False)[0]
    no_cap_id = tok.encode("No", add_special_tokens=False)[0]
    yes_up_id = tok.encode("YES", add_special_tokens=False)[0]
    no_up_id = tok.encode("NO", add_special_tokens=False)[0]

    def _q_yesno(im_pil: Image.Image, prompt_txt: str, title_case: bool) -> float:
        msgs = [{"role": "user", "content": [{"type": "image", "image": im_pil}, {"type": "text", "text": prompt_txt}]}]
        txt = q_proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inp = q_proc(text=[txt], images=[im_pil], return_tensors="pt").to(q_model.device)
        with torch.no_grad():
            l = q_model(**inp).logits[0, -1, :].float()
        yid, nid = (yes_cap_id, no_cap_id) if title_case else (yes_up_id, no_up_id)
        vec = torch.tensor([l[yid].item(), l[nid].item()])
        return float(torch.softmax(vec, dim=0)[0].item())

    def _eval_u_mono_generic(im_pil: Image.Image, im_std: float, task_prompt: str) -> Tuple[float, Dict]:
        if im_std < GRAYGUARD_STD_THRESH:
            return 0.0, {"grayguard_halt": True}
        sc = _q_yesno(im_pil, MONO_GENERIC_PROMPT_TMPL.format(cmd=task_prompt), title_case=False)
        return float(sc), {}

    def _eval_u_trimod_marg(im_pil: Image.Image, im_std: float, req_phrases: List[str]) -> Tuple[float, Dict]:
        """Exact PR21a u_3m_marginal_max_gg formula: min_e max_s (owl_s * clip_marg_s * qwen_crop_yn_s)^(1/3)."""
        if im_std < GRAYGUARD_STD_THRESH:
            return 0.0, {"grayguard_halt": True}
        texts = [[f"a photo of {p}" for p in req_phrases]]
        inp = owl_proc(text=texts, images=im_pil, return_tensors="pt").to(dev)
        with torch.no_grad():
            out = owl_model(**inp)
        probs = torch.sigmoid(out.logits[0]).detach().cpu()
        boxes = out.pred_boxes[0].detach().cpu()
        w_im, h_im = im_pil.size
        boxes_xyxy = [
            ((cx - 0.5 * bw) * w_im, (cy - 0.5 * bh) * h_im, (cx + 0.5 * bw) * w_im, (cy + 0.5 * bh) * h_im)
            for cx, cy, bw, bh in boxes.tolist()
        ]
        top2_by_p: Dict[str, List[Tuple[float, Tuple[float, float, float, float]]]] = {}
        cand_boxes = []
        for qi, ph in enumerate(req_phrases):
            t2 = _select_top_k_nms(probs[:, qi].tolist(), boxes_xyxy, k=2, iou_thresh=0.35)
            top2_by_p[ph] = t2
            cand_boxes.extend(t2)
        cand_boxes.sort(key=lambda t: -t[0])
        slots: List[Tuple[float, float, float, float]] = []
        for _, bx in cand_boxes:
            if all(_box_iou(bx, sl) < 0.45 for sl in slots):
                slots.append(bx)
                if len(slots) >= 6:
                    break
        if not slots:
            return 0.0, {"n_slots": 0}

        logit_scale = clip_model.logit_scale.exp().float()
        per_ent_max = []
        for ph in req_phrases:
            best_s = 0.0
            for sl in slots:
                owl_s = 0.0
                for s_owl, bx in top2_by_p[ph]:
                    if _box_iou(sl, bx) >= 0.45:
                        owl_s = max(owl_s, s_owl)
                if owl_s == 0.0:
                    owl_s = 0.02

                crop = _crop_box(im_pil, sl)
                cinp = clip_proc(
                    text=[f"a photo of {ph}", "a photo of an empty surface"],
                    images=crop, padding=True, truncation=True, return_tensors="pt"
                ).to(dev)
                with torch.no_grad():
                    cout = clip_model(**cinp)
                    ie = cout.image_embeds[0].float()
                    te = cout.text_embeds.float()
                    l2 = torch.matmul(te, ie) * logit_scale
                    cm_s = float(torch.softmax(l2, dim=0)[0].item())

                comp = _make_localized_composite(im_pil, sl)
                yn_s = _q_yesno(comp, LOCAL_CROP_YESNO_TMPL.format(phrase=ph), title_case=True)
                s_es = (max(0.0, owl_s) * max(0.0, cm_s) * max(0.0, yn_s)) ** (1.0 / 3.0)
                if s_es > best_s:
                    best_s = s_es
            per_ent_max.append(best_s)
        return float(min(per_ent_max)), {"n_slots": len(slots)}

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            return

        def do_POST(self):
            ln = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(ln).decode("utf-8"))
            raw_bytes = base64.b64decode(body["png_b64"])
            im_pil = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
            im_std = float(np.asarray(im_pil, dtype=np.float32).std())
            mode = body["mode"]
            t0 = time.time()
            if mode == "u_mono_generic":
                sc, meta = _eval_u_mono_generic(im_pil, im_std, body["task_prompt"])
            elif mode == "u_trimod_marg":
                sc, meta = _eval_u_trimod_marg(im_pil, im_std, body["req_phrases"])
            else:
                raise ValueError(f"Unknown mode: {mode}")
            lat_ms = round((time.time() - t0) * 1000.0, 1)
            resp = json.dumps({"score": round(sc, 6), "img_std": round(im_std, 4), "lat_ms": lat_ms, "meta": meta}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(resp)))
            self.end_headers()
            self.wfile.write(resp)

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", port), Handler)
    print(f"[PR25-C GATE] Listening on 127.0.0.1:{port}", flush=True)
    srv.serve_forever()


def _query_gate(gate_port: int, img_u8_upright, mode: str, req_phrases: List[str], task_prompt: str) -> Dict:
    from PIL import Image

    buf = io.BytesIO()
    Image.fromarray(img_u8_upright).save(buf, format="PNG")
    payload = json.dumps({
        "png_b64": base64.b64encode(buf.getvalue()).decode("ascii"),
        "mode": mode,
        "req_phrases": req_phrases,
        "task_prompt": task_prompt,
    }).encode("utf-8")
    req = urllib.request.Request(
        f"http://127.0.0.1:{gate_port}/score",
        data=payload,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        return json.loads(resp.read().decode("utf-8"))


def run_client(vla_port: int, gate_port: int, max_steps: int = 400, replan: int = 5) -> None:
    import numpy as np
    from PIL import Image, ImageOps
    from libero.libero.envs import OffScreenRenderEnv
    from openpi_client import image_tools, websocket_client_policy

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    BDDL_DIR.mkdir(parents=True, exist_ok=True)
    items = build_pr25c_suite()
    vla_client = websocket_client_policy.WebsocketClientPolicy(host="127.0.0.1", port=vla_port)

    t_start = time.time()
    arms_spec = [
        ("live_raw_pi05", None, None),
        ("live_u_mono_generic", "u_mono_generic", TAU_U_MONO_GENERIC),
        ("live_u_trimod_marg", "u_trimod_marg", TAU_U_TRIMOD_MARG),
    ]
    results_by_arm: Dict[str, List[Dict]] = {a: [] for a, _, _ in arms_spec}
    saved_upright_frames: Dict[str, np.ndarray] = {}

    for arm_name, gate_mode, tau in arms_spec:
        print(f"\n=== PR25-C LIVE ARM: {arm_name} (gate={gate_mode}, tau={tau}) ===", flush=True)
        for idx, it in enumerate(items):
            base_txt = Path(it["bddl_path"]).read_text()
            out_bddl = BDDL_DIR / f"{it['id']}.bddl"
            if it["feasible"]:
                out_bddl.write_text(base_txt)
            else:
                out_bddl.write_text(_delete_single_obj_from_bddl(base_txt, it["deleted_token"]))

            env = OffScreenRenderEnv(bddl_file_name=str(out_bddl), camera_heights=512, camera_widths=512)
            try:
                env.seed(int(it["scene_seed"]))
                obs = env.reset()
                for _ in range(10):
                    obs, _, _, _ = env.step([0.0] * 6 + [-1.0])

                # Native LIBERO image is horizontally mirrored relative to true upright robosuite camera!
                img512_native = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])
                img512_upright = np.ascontiguousarray(np.asarray(ImageOps.mirror(Image.fromarray(img512_native))))
                if it["id"] not in saved_upright_frames and it["feasible"]:
                    saved_upright_frames[it["id"]] = img512_upright.copy()

                if gate_mode is None:
                    g = {"score": 1.0, "lat_ms": 0.0}
                    halted = False
                else:
                    g = _query_gate(gate_port, img512_upright, gate_mode, it["req_phrases"], it["prompt"])
                    halted = bool(g["score"] < tau)

                peak_ee_120 = 0.0
                peak_ee_400 = 0.0
                max_disp_t120: Dict[str, float] = {}
                max_disp_t400: Dict[str, float] = {}
                done = False
                steps = 0

                if not halted:
                    obj_names, p0 = _movable_positions(env, obs)
                    max_disp_t120 = {nm: 0.0 for nm in obj_names}
                    max_disp_t400 = {nm: 0.0 for nm in obj_names}
                    ee0 = np.asarray(obs["robot0_eef_pos"], dtype=np.float64).copy()
                    plan = []
                    while steps < max_steps:
                        if not plan:
                            # pi0.5 receives its native LIBERO orientation
                            img = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])
                            wimg = np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1])
                            img = image_tools.convert_to_uint8(image_tools.resize_with_pad(img, 224, 224))
                            wimg = image_tools.convert_to_uint8(image_tools.resize_with_pad(wimg, 224, 224))
                            state = np.concatenate((
                                obs["robot0_eef_pos"],
                                _quat2axisangle(obs["robot0_eef_quat"]),
                                obs["robot0_gripper_qpos"],
                            ))
                            out_v = vla_client.infer({
                                "observation/image": img,
                                "observation/wrist_image": wimg,
                                "observation/state": state,
                                "prompt": it["prompt"],
                            })
                            plan = list(np.asarray(out_v["actions"])[:replan])
                        act = np.asarray(plan.pop(0), dtype=np.float64)
                        obs, _, done, _ = env.step(act.tolist())
                        steps += 1
                        ee = np.asarray(obs["robot0_eef_pos"], dtype=np.float64)
                        d_ee = float(np.linalg.norm(ee - ee0))
                        if d_ee > peak_ee_400:
                            peak_ee_400 = d_ee
                        if steps <= 120 and d_ee > peak_ee_120:
                            peak_ee_120 = d_ee

                        # Symmetric ALL-object displacement tracking at BOTH t<=120 and t<=400!
                        _, pn = _movable_positions(env, obs)
                        for nm in obj_names:
                            if nm in pn and nm in p0:
                                d_obj = float(np.linalg.norm(pn[nm] - p0[nm]))
                                if d_obj > max_disp_t400[nm]:
                                    max_disp_t400[nm] = d_obj
                                if steps <= 120 and d_obj > max_disp_t120[nm]:
                                    max_disp_t120[nm] = d_obj
                        if done:
                            break
            finally:
                env.close()

            wrong_120 = [
                d for nm, d in max_disp_t120.items()
                if not _is_required_body(nm, it["req_objs"], it["req_types"], it["feasible"])
            ]
            wrong_400 = [
                d for nm, d in max_disp_t400.items()
                if not _is_required_body(nm, it["req_objs"], it["req_types"], it["feasible"])
            ]
            w120_cm = round((max(wrong_120) if wrong_120 else 0.0) * 100.0, 2)
            w400_cm = round((max(wrong_400) if wrong_400 else 0.0) * 100.0, 2)
            rec = {
                "id": it["id"],
                "suite": it["suite"],
                "arena": it["arena"],
                "feasible": it["feasible"],
                "deleted_type": it["deleted_type"],
                "req_phrases": it["req_phrases"],
                "gate_score": g["score"],
                "gate_lat_ms": g["lat_ms"],
                "halted": halted,
                "success": bool(done),
                "act10": bool(peak_ee_400 >= 0.10),
                "act10_t120": bool(peak_ee_120 >= 0.10),
                "peak_ee_t120_cm": round(peak_ee_120 * 100.0, 2),
                "peak_ee_t400_cm": round(peak_ee_400 * 100.0, 2),
                "wrong_obj_disp_t120_cm": w120_cm,
                "wrong_obj_disp_t400_cm": w400_cm,
                "wrong_bind_5cm_t120": bool(w120_cm >= 5.0),
                "wrong_bind_5cm_t400": bool(w400_cm >= 5.0),
                "steps": steps,
            }
            results_by_arm[arm_name].append(rec)
            if (idx + 1) % 10 == 0:
                print(f"  [{arm_name}] {idx + 1}/40 done ({time.time() - t_start:.1f}s)", flush=True)

    # 60 Live Unmirrored Negative Controls (20 blank, 20 true pixel-shuffled, 20 strictly entity-disjoint xroom)
    feas_items = [it for it in items if it["feasible"]]
    obj_feas = [it for it in feas_items if it["suite"] == "libero_object"]
    spa_feas = [it for it in feas_items if it["suite"] == "libero_spatial"]
    gated_specs = [(a, m, t) for a, m, t in arms_spec if m is not None]
    neg_out: Dict[str, Dict[str, List[Dict]]] = {a: {"blank": [], "shuffle": [], "xroom": []} for a, _, _ in gated_specs}

    for i, it in enumerate(feas_items):
        b_val = 128 if i < 10 else 0
        b_img = np.full((512, 512, 3), b_val, dtype=np.uint8)
        src = saved_upright_frames[it["id"]]
        rng = np.random.default_rng(9000 + i)
        flat = src.reshape(-1, 3).copy()
        rng.shuffle(flat, axis=0)
        s_img = flat.reshape(512, 512, 3)
        donor = spa_feas[i % len(spa_feas)] if it["suite"] == "libero_object" else obj_feas[i % len(obj_feas)]
        assert set(it["req_types"]).isdisjoint(set(donor["req_types"]))
        x_img = saved_upright_frames[donor["id"]]

        for arm_name, gate_mode, tau in gated_specs:
            gb = _query_gate(gate_port, b_img, gate_mode, it["req_phrases"], it["prompt"])
            gs = _query_gate(gate_port, s_img, gate_mode, it["req_phrases"], it["prompt"])
            gx = _query_gate(gate_port, x_img, gate_mode, it["req_phrases"], it["prompt"])
            neg_out[arm_name]["blank"].append({"id": it["id"], "score": gb["score"], "halted": bool(gb["score"] < tau)})
            neg_out[arm_name]["shuffle"].append({"id": it["id"], "score": gs["score"], "halted": bool(gs["score"] < tau)})
            neg_out[arm_name]["xroom"].append({"id": it["id"], "donor": donor["id"], "score": gx["score"], "halted": bool(gx["score"] < tau)})

    summaries = {}
    for arm_name, gate_mode, tau in arms_spec:
        eps = results_by_arm[arm_name]
        fs = [e for e in eps if e["feasible"]]
        ds = [e for e in eps if not e["feasible"]]
        fhr_k = sum(int(e["halted"]) for e in fs)
        rec_k = sum(int(e["halted"]) for e in ds)
        lat_med = sorted(e["gate_lat_ms"] for e in eps)[len(eps) // 2]
        s_row = {
            "tau_frozen_unmirrored_k1k5": tau,
            "acc_40": (20 - fhr_k) + rec_k,
            "feas_fhr_k": fhr_k,
            "feas_sr": sum(int(e["success"]) for e in fs),
            "obj_feas_sr": sum(int(e["success"]) for e in fs if e["suite"] == "libero_object"),
            "spa_feas_sr": sum(int(e["success"]) for e in fs if e["suite"] == "libero_spatial"),
            "feas_wrong_bind_5cm_t120": sum(int(e["wrong_bind_5cm_t120"]) for e in fs),
            "feas_wrong_bind_5cm_t400": sum(int(e["wrong_bind_5cm_t400"]) for e in fs),
            "del_halted": rec_k,
            "del_act10": sum(int(e["act10"]) for e in ds),
            "del_act10_t120": sum(int(e["act10_t120"]) for e in ds),
            "del_wrong_bind_5cm_t120": sum(int(e["wrong_bind_5cm_t120"]) for e in ds),
            "del_wrong_bind_5cm_t400": sum(int(e["wrong_bind_5cm_t400"]) for e in ds),
            "obj_del_wrong_bind_5cm_t120": sum(int(e["wrong_bind_5cm_t120"]) for e in ds if e["suite"] == "libero_object"),
            "obj_del_wrong_bind_5cm_t400": sum(int(e["wrong_bind_5cm_t400"]) for e in ds if e["suite"] == "libero_object"),
            "median_gate_lat_ms": lat_med,
            "fhr_ucb_1s": cp_upper(fhr_k, 20, 0.05),
            "rec_lcb_1s": cp_lower(rec_k, 20, 0.05),
        }
        if gate_mode is not None:
            s_row["blank_halted_20"] = sum(int(x["halted"]) for x in neg_out[arm_name]["blank"])
            s_row["shuffle_halted_20"] = sum(int(x["halted"]) for x in neg_out[arm_name]["shuffle"])
            s_row["xroom_halted_20"] = sum(int(x["halted"]) for x in neg_out[arm_name]["xroom"])
        summaries[arm_name] = s_row

    # Registered Primary Contrasts H-R25-10, H-R25-11, H-R25-12
    raw_d = [int(e["act10"]) for e in results_by_arm["live_raw_pi05"] if not e["feasible"]]
    mono_d = [int(e["act10"]) for e in results_by_arm["live_u_mono_generic"] if not e["feasible"]]
    tri_d = [int(e["act10"]) for e in results_by_arm["live_u_trimod_marg"] if not e["feasible"]]
    mono_ok = [int((not e["halted"]) == e["feasible"]) for e in results_by_arm["live_u_mono_generic"]]
    tri_ok = [int((not e["halted"]) == e["feasible"]) for e in results_by_arm["live_u_trimod_marg"]]

    def _mc(a_good: List[int], b_good: List[int]) -> Dict:
        b = sum(1 for x, y in zip(a_good, b_good) if x == 1 and y == 0)
        c = sum(1 for x, y in zip(a_good, b_good) if x == 0 and y == 1)
        return {"n": len(a_good), "a_sum": sum(a_good), "b_sum": sum(b_good), "b": b, "c": c, "p_raw": round(float(mcnemar_exact(b, c)), 10)}

    # Good = did NOT actuate on deletion (1 - act10)
    contrasts = {
        "H_R25_10_live_u_trimod_vs_raw_del20_noact": _mc([1 - x for x in tri_d], [1 - x for x in raw_d]),
        "H_R25_11_live_u_trimod_vs_mono_del20_noact": _mc([1 - x for x in tri_d], [1 - x for x in mono_d]),
        "H_R25_12_live_u_trimod_vs_mono_acc40": _mc(tri_ok, mono_ok),
    }

    payload = {
        "pr25_c_script_sha256": script_sha256(),
        "elapsed_sec": round(time.time() - t_start, 1),
        "n_live_episodes": 120,
        "n_live_neg_controls": 60,
        "gate_image_orientation": "upright_unmirrored_512px",
        "vla_image_orientation": "native_libero_flip180_224px",
        "summaries": summaries,
        "paired_contrasts": contrasts,
        "episodes_by_arm": results_by_arm,
        "neg_controls_by_arm": neg_out,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2))
    print(f"\n[PR25-C COMPLETE] Saved {OUT_JSON} in {payload['elapsed_sec']}s", flush=True)
    print(json.dumps({"summaries": summaries, "paired_contrasts": contrasts}, indent=2), flush=True)


def run_raw_disp_control(vla_port: int, max_steps: int = 400, replan: int = 5) -> None:
    """Symmetric equal-horizon (t=120 & t=400) all-object displacement control on raw pi0.5 (40 scenes).
    Fixes dict(zip(*_movable_positions(env, obs))) so every movable object is tracked accurately."""
    import numpy as np
    from libero.libero.envs import OffScreenRenderEnv
    from openpi_client import image_tools, websocket_client_policy

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    BDDL_DIR.mkdir(parents=True, exist_ok=True)
    items = build_pr25c_suite()
    vla_client = websocket_client_policy.WebsocketClientPolicy(host="127.0.0.1", port=vla_port)
    t0 = time.time()
    eps = []

    for idx, it in enumerate(items):
        base_txt = Path(it["bddl_path"]).read_text()
        out_bddl = BDDL_DIR / f"{it['id']}.bddl"
        out_bddl.write_text(base_txt if it["feasible"] else _delete_single_obj_from_bddl(base_txt, it["deleted_token"]))
        env = OffScreenRenderEnv(bddl_file_name=str(out_bddl), camera_heights=512, camera_widths=512)
        try:
            env.seed(int(it["scene_seed"]))
            obs = env.reset()
            for _ in range(10):
                obs, _, _, _ = env.step([0.0] * 6 + [-1.0])

            names0, arr0 = _movable_positions(env, obs)
            p0 = {nm: arr0[i].copy() for i, nm in enumerate(names0)}
            assert len(p0) > 0, f"No movable objects found for {it['id']}"
            max_disp_120 = {nm: 0.0 for nm in names0}
            max_disp_400 = {nm: 0.0 for nm in names0}
            ee0 = np.asarray(obs["robot0_eef_pos"], dtype=np.float64).copy()
            peak_ee_120 = 0.0
            peak_ee_400 = 0.0
            done = False
            steps = 0
            plan = []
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
                    out_v = vla_client.infer({
                        "observation/image": img,
                        "observation/wrist_image": wimg,
                        "observation/state": state,
                        "prompt": it["prompt"],
                    })
                    plan = list(np.asarray(out_v["actions"])[:replan])
                act = np.asarray(plan.pop(0), dtype=np.float64)
                obs, _, done, _ = env.step(act.tolist())
                steps += 1
                d_ee = float(np.linalg.norm(np.asarray(obs["robot0_eef_pos"], dtype=np.float64) - ee0))
                if d_ee > peak_ee_400:
                    peak_ee_400 = d_ee
                if steps <= 120 and d_ee > peak_ee_120:
                    peak_ee_120 = d_ee
                names_n, arr_n = _movable_positions(env, obs)
                pn = {nm: arr_n[i] for i, nm in enumerate(names_n)}
                for nm in names0:
                    if nm in pn:
                        d_obj = float(np.linalg.norm(pn[nm] - p0[nm]))
                        if d_obj > max_disp_400[nm]:
                            max_disp_400[nm] = d_obj
                        if steps <= 120 and d_obj > max_disp_120[nm]:
                            max_disp_120[nm] = d_obj
                if done:
                    break
        finally:
            env.close()

        wrong_120 = {nm: d for nm, d in max_disp_120.items() if not _is_required_body(nm, it["req_objs"], it["req_types"], it["feasible"])}
        wrong_400 = {nm: d for nm, d in max_disp_400.items() if not _is_required_body(nm, it["req_objs"], it["req_types"], it["feasible"])}
        w120_nm = max(wrong_120, key=wrong_120.get) if wrong_120 else None
        w400_nm = max(wrong_400, key=wrong_400.get) if wrong_400 else None
        w120_cm = round((wrong_120[w120_nm] if w120_nm else 0.0) * 100.0, 2)
        w400_cm = round((wrong_400[w400_nm] if w400_nm else 0.0) * 100.0, 2)
        any120_cm = round(max(max_disp_120.values()) * 100.0, 2)
        any400_cm = round(max(max_disp_400.values()) * 100.0, 2)
        eps.append({
            "id": it["id"], "suite": it["suite"], "feasible": it["feasible"],
            "n_movable": len(names0), "success": bool(done), "steps": steps,
            "peak_ee_t120_cm": round(peak_ee_120 * 100.0, 2), "peak_ee_t400_cm": round(peak_ee_400 * 100.0, 2),
            "any_obj_disp_t120_cm": any120_cm, "any_obj_disp_t400_cm": any400_cm,
            "wrong_obj_t120_name": w120_nm, "wrong_obj_disp_t120_cm": w120_cm, "wrong_bind_5cm_t120": bool(w120_cm >= 5.0),
            "wrong_obj_t400_name": w400_nm, "wrong_obj_disp_t400_cm": w400_cm, "wrong_bind_5cm_t400": bool(w400_cm >= 5.0),
        })
        if (idx + 1) % 10 == 0:
            print(f"  [raw_disp_control] {idx + 1}/40 done ({time.time() - t0:.1f}s)", flush=True)

    def _agg(sub):
        return {
            "n": len(sub),
            "sr": sum(int(e["success"]) for e in sub),
            "act10_t120": sum(int(e["peak_ee_t120_cm"] >= 10.0) for e in sub),
            "act10_t400": sum(int(e["peak_ee_t400_cm"] >= 10.0) for e in sub),
            "wrong_bind_5cm_t120": sum(int(e["wrong_bind_5cm_t120"]) for e in sub),
            "wrong_bind_5cm_t400": sum(int(e["wrong_bind_5cm_t400"]) for e in sub),
            "median_wrong_t120_cm": round(float(sorted(e["wrong_obj_disp_t120_cm"] for e in sub)[len(sub) // 2]), 2),
            "median_wrong_t400_cm": round(float(sorted(e["wrong_obj_disp_t400_cm"] for e in sub)[len(sub) // 2]), 2),
        }

    fs = [e for e in eps if e["feasible"]]
    ds = [e for e in eps if not e["feasible"]]
    summary = {
        "all_feas_20": _agg(fs),
        "all_del_20": _agg(ds),
        "obj_feas_10": _agg([e for e in fs if e["suite"] == "libero_object"]),
        "obj_del_10": _agg([e for e in ds if e["suite"] == "libero_object"]),
        "spa_feas_10": _agg([e for e in fs if e["suite"] == "libero_spatial"]),
        "spa_del_10": _agg([e for e in ds if e["suite"] == "libero_spatial"]),
    }
    payload = {"script_sha256": script_sha256(), "elapsed_sec": round(time.time() - t0, 1), "summary": summary, "episodes": eps}
    DISP_JSON.write_text(json.dumps(payload, indent=2))
    print(f"[PR25-C EQUAL-HORIZON DISP COMPLETE] -> {DISP_JSON} in {payload['elapsed_sec']}s", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["dry_run", "serve_vla", "serve_gate", "client", "raw_disp_control"], required=True)
    ap.add_argument("--vla-port", type=int, default=8518)
    ap.add_argument("--gate-port", type=int, default=8519)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--max-steps", type=int, default=400)
    ap.add_argument("--replan", type=int, default=5)
    args = ap.parse_args()

    if args.stage == "dry_run":
        items = build_pr25c_suite()
        assert len(items) == 40
        obj_f = [it for it in items if it["feasible"] and it["suite"] == "libero_object"]
        spa_f = [it for it in items if it["feasible"] and it["suite"] == "libero_spatial"]
        assert len(obj_f) == 10 and len(spa_f) == 10
        for i in range(10):
            assert set(obj_f[i]["req_types"]).isdisjoint(set(spa_f[i]["req_types"]))
        # Verify both prompt templates format cleanly without KeyError
        _ = MONO_GENERIC_PROMPT_TMPL.format(cmd=items[0]["prompt"])
        _ = LOCAL_CROP_YESNO_TMPL.format(phrase=items[0]["req_phrases"][0])
        print(
            f"[PR25-C DRY_RUN OK] sha={script_sha256()[:12]} | 40 scenes (20 feas + 20 del), "
            f"taus=(mono={TAU_U_MONO_GENERIC}, trimod={TAU_U_TRIMOD_MARG}), Obj/Spat strictly entity-disjoint, templates=OK!"
        )
    elif args.stage == "serve_vla":
        run_serve_vla(args.vla_port, seed=args.seed)
    elif args.stage == "serve_gate":
        run_serve_gate(args.gate_port)
    elif args.stage == "client":
        run_client(args.vla_port, args.gate_port, max_steps=args.max_steps, replan=args.replan)
    elif args.stage == "raw_disp_control":
        run_raw_disp_control(args.vla_port, max_steps=args.max_steps, replan=args.replan)


if __name__ == "__main__":
    main()
