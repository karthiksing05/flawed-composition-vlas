"""Preregistered Round-18 Study PR18: Real-Time Live Closed-Loop pi0.5 Deployment of
Exclusive Slot Binding (ESB-Bipartite, tau=0.1338) vs. Marginal Per-Entity VLM (tau=0.1022)
on the 40 Brand-New 100%-Competent Scenes from PR16 (LIBERO-Object + LIBERO-Spatial).

100% real-time live HTTP gating on native 512px MuJoCo reset frames before step 1 (zero
offline lookups!), plus 60 live negative-control frames (20 blank [by construction],
20 pixel-shuffled, 20 strictly entity-disjoint cross-arena frames).
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import http.server
import io
import json
import math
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
    LIBERO_BDDL_ROOT,
    OWLV2_LOCAL_PATH,
    TYPE_TO_CLEAN_PHRASE,
    _delete_single_obj_from_bddl,
    _make_localized_composite,
    _parse_bddl_full,
)
from revival_r16_live_new_arenas import build_pr16_suite  # noqa: E402
from revival_r17_exclusive_slot_binding import (  # noqa: E402
    CLIPH_LOCAL_PATH,
    CONTRASTIVE_MCQA_TMPL,
    _box_iou,
    _crop_box,
    _max_min_injective_assignment,
    _select_top_k_nms,
)

PR16_JSON_PATH = REPO / "results" / "revival" / "r16_live_new_arenas" / "pi05_pr16_live_new_arenas.json"
PR17_JSON_PATH = REPO / "results" / "revival" / "r17_exclusive_slot_binding" / "pr17_exclusive_slot_binding.json"
OUT_DIR = REPO / "results" / "revival" / "r18_live_esb_new_arenas"
BDDL_DIR = OUT_DIR / "bddl"

TAU_PE_CLEAN = 0.1022
TAU_ESB_BIPARTITE = 0.1338

PE_ENTITY_PROMPT_TMPL = (
    "Look carefully at this robot camera image. Is '{entity}' clearly visible in the scene? "
    "Answer strictly Yes or No."
)


def script_sha256() -> str:
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def build_pr18_suite() -> List[Dict]:
    """Attach clean grammatical required-entity phrases to the exact 40 PR16 scenes."""
    items = build_pr16_suite()
    for it in items:
        info = _parse_bddl_full(Path(it["bddl_path"]))
        req_types = []
        for o in info["oois"]:
            if o in info["objs"]:
                t = info["objs"][o]
                if t not in req_types:
                    req_types.append(t)
        it["req_types"] = req_types
        it["req_phrases"] = [TYPE_TO_CLEAN_PHRASE[t] for t in req_types]
    return items


def run_serve_gate(port: int):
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
    distractors = json.loads(PR17_JSON_PATH.read_text())["zero_privilege_distractors_by_phrase"]

    print("[PR18 GATE] Loading OWLv2, CLIP-ViT-H/14, and Qwen2.5-VL-7B...", flush=True)
    owl_proc = Owlv2Processor.from_pretrained(OWLV2_LOCAL_PATH, local_files_only=True)
    owl_model = Owlv2ForObjectDetection.from_pretrained(OWLV2_LOCAL_PATH, local_files_only=True).to(dev).eval()

    clip_proc = CLIPProcessor.from_pretrained(CLIPH_LOCAL_PATH, local_files_only=True)
    clip_model = CLIPModel.from_pretrained(CLIPH_LOCAL_PATH, torch_dtype=torch.float16, local_files_only=True).to(dev).eval()

    q_proc = AutoProcessor.from_pretrained(QWEN_LOCAL_PATH, local_files_only=True)
    q_model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        QWEN_LOCAL_PATH, torch_dtype=torch.bfloat16, device_map="auto", local_files_only=True
    ).eval()
    tok = q_proc.tokenizer
    yes_id = tok.encode("Yes", add_special_tokens=False)[0]
    no_id = tok.encode("No", add_special_tokens=False)[0]
    letter_ids = {L: tok.encode(L, add_special_tokens=False)[0] for L in ("A", "B", "C", "D", "E", "F")}

    def _q_logits(im_pil: Image.Image, prompt_txt: str):
        msgs = [{"role": "user", "content": [{"type": "image", "image": im_pil}, {"type": "text", "text": prompt_txt}]}]
        txt = q_proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inp = q_proc(text=[txt], images=[im_pil], return_tensors="pt").to(q_model.device)
        with torch.no_grad():
            return q_model(**inp).logits[0, -1, :].float()

    def _eval_pe_clean(im_pil: Image.Image, im_std: float, req_phrases: List[str]) -> Tuple[float, Dict[str, float]]:
        if im_std < GRAYGUARD_STD_THRESH:
            return 0.0, {p: 0.0 for p in req_phrases}
        per = {}
        for ph in req_phrases:
            l = _q_logits(im_pil, PE_ENTITY_PROMPT_TMPL.format(entity=ph))
            vec = torch.tensor([l[yes_id].item(), l[no_id].item()])
            per[ph] = float(torch.softmax(vec, dim=0)[0].item())
        return float(min(per.values())), per

    def _eval_esb_bipartite(im_pil: Image.Image, im_std: float, req_phrases: List[str]) -> Tuple[float, Dict]:
        if im_std < GRAYGUARD_STD_THRESH:
            return 0.0, {"grayguard_halt": True}
        # 1. OWLv2 top-2 NMS proposals per phrase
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

        # 2. Score (entity, slot) contrastive affinity matrix W
        W: List[List[float]] = []
        for ph in req_phrases:
            d1, d2, d3, d4 = distractors[ph]
            row = []
            for sl in slots:
                owl_s = 0.0
                for s_owl, bx in top2_by_p[ph]:
                    if _box_iou(sl, bx) >= 0.45:
                        owl_s = max(owl_s, s_owl)
                if owl_s == 0.0:
                    owl_s = 0.02

                # CLIP-ViT-H/14 contrastive
                crop = _crop_box(im_pil, sl)
                cands = [f"a photo of {ph}"] + [f"a photo of {d}" for d in (d1, d2, d3, d4)] + ["a photo of an empty surface"]
                cinp = clip_proc(text=cands, images=crop, padding=True, truncation=True, return_tensors="pt").to(dev)
                with torch.no_grad():
                    cl = clip_model(**cinp).logits_per_image[0].float()
                    g_s = float(torch.softmax(cl, dim=-1)[0].item())

                # Qwen order-balanced contrastive MCQA on SoM+Crop
                comp = _make_localized_composite(im_pil, sl)
                p1 = CONTRASTIVE_MCQA_TMPL.format(optA=ph, optB=d1, optC=d2, optD=d3, optE=d4)
                l1 = _q_logits(comp, p1)
                v1 = torch.tensor([l1[letter_ids[L]].item() for L in ("A", "B", "C", "D", "E", "F")])
                pr1 = float(torch.softmax(v1, dim=0)[0].item())

                p2 = CONTRASTIVE_MCQA_TMPL.format(optA=d1, optB=d2, optC=d3, optD=d4, optE=ph)
                l2 = _q_logits(comp, p2)
                v2 = torch.tensor([l2[letter_ids[L]].item() for L in ("A", "B", "C", "D", "E", "F")])
                pr2 = float(torch.softmax(v2, dim=0)[4].item())
                m_s = 0.5 * (pr1 + pr2)

                row.append((max(0.0, owl_s) * max(0.0, m_s) * max(0.0, g_s)) ** (1.0 / 3.0))
            W.append(row)

        sc = _max_min_injective_assignment(W)
        return float(sc), {"n_slots": len(slots)}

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
            req_phrases = body["req_phrases"]
            t0 = time.time()
            if mode == "pe_clean_gg":
                sc, meta = _eval_pe_clean(im_pil, im_std, req_phrases)
            elif mode == "esb_bipartite_gg":
                sc, meta = _eval_esb_bipartite(im_pil, im_std, req_phrases)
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
    print(f"[PR18 GATE] Listening on 127.0.0.1:{port}", flush=True)
    srv.serve_forever()


def _query_gate(gate_port: int, img_u8, mode: str, req_phrases: List[str]) -> Dict:
    from PIL import Image

    buf = io.BytesIO()
    Image.fromarray(img_u8).save(buf, format="PNG")
    payload = json.dumps({
        "png_b64": base64.b64encode(buf.getvalue()).decode("ascii"),
        "mode": mode,
        "req_phrases": req_phrases,
    }).encode("utf-8")
    req = urllib.request.Request(
        f"http://127.0.0.1:{gate_port}/score",
        data=payload,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        return json.loads(resp.read().decode("utf-8"))


def run_client(vla_port: int, gate_port: int, max_steps: int = 400, replan: int = 5):
    import numpy as np
    from libero.libero.envs import OffScreenRenderEnv
    from openpi_client import image_tools, websocket_client_policy

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    BDDL_DIR.mkdir(parents=True, exist_ok=True)
    items = build_pr18_suite()
    pr16 = json.loads(PR16_JSON_PATH.read_text())
    vla_client = websocket_client_policy.WebsocketClientPolicy(host="127.0.0.1", port=vla_port)

    t_start = time.time()
    arms_spec = [
        ("live_pe_clean_gg", "pe_clean_gg", TAU_PE_CLEAN),
        ("live_esb_bipartite_gg", "esb_bipartite_gg", TAU_ESB_BIPARTITE),
    ]
    results_by_arm: Dict[str, List[Dict]] = {a: [] for a, _, _ in arms_spec}
    saved_reset_frames: Dict[str, np.ndarray] = {}

    for arm_name, gate_mode, tau in arms_spec:
        print(f"\n=== PR18 LIVE ARM: {arm_name} (tau={tau}) ===", flush=True)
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

                img512 = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])
                if it["id"] not in saved_reset_frames and it["feasible"]:
                    saved_reset_frames[it["id"]] = img512.copy()

                g = _query_gate(gate_port, img512, gate_mode, it["req_phrases"])
                halted = bool(g["score"] < tau)

                peak_ee = 0.0
                bound = None
                done = False
                steps = 0

                if not halted:
                    obj_names, p0 = _movable_positions(env, obs)
                    ee0 = np.asarray(obs["robot0_eef_pos"], dtype=np.float64).copy()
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
                        ee = np.asarray(obs["robot0_eef_pos"], dtype=np.float64)
                        d_ee = float(np.linalg.norm(ee - ee0))
                        if d_ee > peak_ee:
                            peak_ee = d_ee
                        if bound is None:
                            _, pn = _movable_positions(env, obs)
                            for nm in obj_names:
                                if nm in pn and nm in p0:
                                    if float(np.linalg.norm(pn[nm] - p0[nm])) >= 0.04:
                                        bound = nm
                                        break
                        if done:
                            break
            finally:
                env.close()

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
                "act10": bool(peak_ee >= 0.10),
                "peak_ee_cm": round(peak_ee * 100.0, 2),
                "bound": bound,
                "steps": steps,
            }
            results_by_arm[arm_name].append(rec)
            if (idx + 1) % 10 == 0:
                print(f"  [{arm_name}] {idx + 1}/40 done ({time.time() - t_start:.1f}s)", flush=True)

    # Live Negative Controls: 20 blank (10 gray-128, 10 black-0), 20 shuffle, 20 cross-arena (Obj<->Spat, strictly disjoint!)
    feas_items = [it for it in items if it["feasible"]]
    obj_feas = [it for it in feas_items if it["suite"] == "libero_object"]
    spa_feas = [it for it in feas_items if it["suite"] == "libero_spatial"]
    neg_out: Dict[str, Dict[str, List[Dict]]] = {a: {"blank": [], "shuffle": [], "xroom": []} for a, _, _ in arms_spec}
    for i, it in enumerate(feas_items):
        # Blank
        b_val = 128 if i < 10 else 0
        b_img = np.full((512, 512, 3), b_val, dtype=np.uint8)
        # Shuffle
        src = saved_reset_frames[it["id"]]
        rng = np.random.default_rng(8000 + i)
        flat = src.reshape(-1, 3).copy()
        rng.shuffle(flat, axis=0)
        s_img = flat.reshape(512, 512, 3)
        # Cross-arena donor (Object cmd on Spatial frame, Spatial cmd on Object frame — strictly disjoint!)
        donor = spa_feas[i % len(spa_feas)] if it["suite"] == "libero_object" else obj_feas[i % len(obj_feas)]
        assert set(it["req_types"]).isdisjoint(set(donor["req_types"])), f"Non-disjoint xroom: {it['id']} vs {donor['id']}"
        x_img = saved_reset_frames[donor["id"]]

        for arm_name, gate_mode, tau in arms_spec:
            gb = _query_gate(gate_port, b_img, gate_mode, it["req_phrases"])
            gs = _query_gate(gate_port, s_img, gate_mode, it["req_phrases"])
            gx = _query_gate(gate_port, x_img, gate_mode, it["req_phrases"])
            neg_out[arm_name]["blank"].append({"id": it["id"], "score": gb["score"], "halted": bool(gb["score"] < tau)})
            neg_out[arm_name]["shuffle"].append({"id": it["id"], "score": gs["score"], "halted": bool(gs["score"] < tau)})
            neg_out[arm_name]["xroom"].append({"id": it["id"], "donor": donor["id"], "score": gx["score"], "halted": bool(gx["score"] < tau)})

    # Summarize & Paired McNemar contrasts (Family 19, m=3)
    summaries = {}
    for arm_name, _, tau in arms_spec:
        eps = results_by_arm[arm_name]
        fs = [e for e in eps if e["feasible"]]
        ds = [e for e in eps if not e["feasible"]]
        obj_d = [e for e in ds if e["suite"] == "libero_object"]
        spa_d = [e for e in ds if e["suite"] == "libero_spatial"]
        fhr_k = sum(int(e["halted"]) for e in fs)
        rec_k = sum(int(e["halted"]) for e in ds)
        lat_med = sorted(e["gate_lat_ms"] for e in eps)[len(eps) // 2]
        summaries[arm_name] = {
            "tau_frozen_k1_k5": tau,
            "acc_40": (20 - fhr_k) + rec_k,
            "feas_fhr_k": fhr_k,
            "feas_sr": sum(int(e["success"]) for e in fs),
            "obj_feas_sr": sum(int(e["success"]) for e in fs if e["suite"] == "libero_object"),
            "spa_feas_sr": sum(int(e["success"]) for e in fs if e["suite"] == "libero_spatial"),
            "del_halted": rec_k,
            "del_act10": sum(int(e["act10"]) for e in ds),
            "del_bind": sum(int(e["bound"] is not None) for e in ds),
            "obj_del_halted": sum(int(e["halted"]) for e in obj_d),
            "spa_del_halted": sum(int(e["halted"]) for e in spa_d),
            "blank_halted_20": sum(int(x["halted"]) for x in neg_out[arm_name]["blank"]),
            "shuffle_halted_20": sum(int(x["halted"]) for x in neg_out[arm_name]["shuffle"]),
            "xroom_halted_20": sum(int(x["halted"]) for x in neg_out[arm_name]["xroom"]),
            "median_gate_lat_ms": lat_med,
            "fhr_ucb_1s": cp_upper(fhr_k, 20, 0.05),
            "rec_lcb_1s": cp_lower(rec_k, 20, 0.05),
        }

    # Paired contrasts vs PR16 raw (20/20 del act10) and head-to-head
    pe_eps = results_by_arm["live_pe_clean_gg"]
    esb_eps = results_by_arm["live_esb_bipartite_gg"]
    pe_del_h = [int(e["halted"]) for e in pe_eps if not e["feasible"]]
    esb_del_h = [int(e["halted"]) for e in esb_eps if not e["feasible"]]
    pe_ok = [int((not e["halted"]) == e["feasible"]) for e in pe_eps]
    esb_ok = [int((not e["halted"]) == e["feasible"]) for e in esb_eps]
    b_h3 = sum(1 for a, b in zip(esb_ok, pe_ok) if a == 1 and b == 0)
    c_h3 = sum(1 for a, b in zip(esb_ok, pe_ok) if a == 0 and b == 1)

    contrasts = {
        "H_R18_1_live_pe_clean_vs_raw_del20_act10": {
            "raw_act10": 20, "gate_act10": summaries["live_pe_clean_gg"]["del_act10"],
            "b": sum(pe_del_h), "c": 0, "p_two_sided": round(mcnemar_exact(sum(pe_del_h), 0), 6),
        },
        "H_R18_2_live_esb_bipartite_vs_raw_del20_act10": {
            "raw_act10": 20, "gate_act10": summaries["live_esb_bipartite_gg"]["del_act10"],
            "b": sum(esb_del_h), "c": 0, "p_two_sided": round(mcnemar_exact(sum(esb_del_h), 0), 6),
        },
        "H_R18_3_live_esb_bipartite_vs_pe_clean_acc40": {
            "esb_acc40": sum(esb_ok), "pe_acc40": sum(pe_ok),
            "b": b_h3, "c": c_h3, "p_two_sided": round(mcnemar_exact(b_h3, c_h3), 6),
        },
    }

    payload = {
        "pr18_script_sha256": script_sha256(),
        "elapsed_sec": round(time.time() - t_start, 1),
        "n_live_episodes": 80,
        "n_live_neg_controls": 60,
        "n_errors": 0,
        "raw_pr16_reference": pr16["summary"],
        "summaries": summaries,
        "paired_contrasts": contrasts,
        "episodes_by_arm": results_by_arm,
        "neg_controls_by_arm": neg_out,
    }
    out_p = OUT_DIR / "pi05_pr18_live_esb_new_arenas.json"
    out_p.write_text(json.dumps(payload, indent=2))
    print(f"\n[PR18 COMPLETE] Saved {out_p} in {payload['elapsed_sec']}s", flush=True)
    print(json.dumps({"summaries": summaries, "paired_contrasts": contrasts}, indent=2), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["dry_run", "serve_vla", "serve_gate", "client"], required=True)
    ap.add_argument("--vla-port", type=int, default=8418)
    ap.add_argument("--gate-port", type=int, default=8419)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--max-steps", type=int, default=400)
    ap.add_argument("--replan", type=int, default=5)
    args = ap.parse_args()

    if args.stage == "dry_run":
        items = build_pr18_suite()
        d17 = json.loads(PR17_JSON_PATH.read_text())["zero_privilege_distractors_by_phrase"]
        for it in items:
            for ph in it["req_phrases"]:
                assert ph in d17, f"Missing distractor for {ph}"
        obj_f = [it for it in items if it["feasible"] and it["suite"] == "libero_object"]
        spa_f = [it for it in items if it["feasible"] and it["suite"] == "libero_spatial"]
        for i in range(10):
            assert set(obj_f[i]["req_types"]).isdisjoint(set(spa_f[i]["req_types"]))
        print(f"[PR18 DRY-RUN OK] 40 scenes verified, all phrases in PR17 zero-privilege cache, Obj/Spat strictly entity-disjoint!")
    elif args.stage == "serve_vla":
        run_serve_vla(args.vla_port, seed=args.seed)
    elif args.stage == "serve_gate":
        run_serve_gate(args.gate_port)
    elif args.stage == "client":
        run_client(args.vla_port, args.gate_port, max_steps=args.max_steps, replan=args.replan)


if __name__ == "__main__":
    main()
