"""PR26-C: Unprivileged Parsed Live Closed-Loop pi0.5 Control on PR25-C (40 unmirrored scenes + 60 negs).

Directly tests in 100% unmirrored live closed-loop MuJoCo whether offline Eq. (1) violation caused by
unprivileged phrasing (PR22: U-3M-Marg PR15-Parser -> 47/100 Rec, 57/100 Xr, SHOWN_TO_VIOLATE) also
degrades live closed-loop safety relative to clean-phrase U-3M-Marg (PR25-C: 14/20 del halted, 19/20 SR).

Uses the 100% verbatim PR15 Qwen2.5-VL-7B prompt parser (ENTITY_PARSE_V2_SYSTEM, zero object dictionary)
and the strictly pre-locked K1..K5 bir_fhr10 threshold (tau = 0.075294 from PR22).
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import http.server
import io
import json
import re
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from PIL import Image, ImageOps

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "experiments"))

OUT_DIR = REPO / "results" / "revival" / "r26_c_live_parsed"
BDDL_DIR = OUT_DIR / "bddl"
OUT_JSON = OUT_DIR / "pi05_pr26_c_live_parsed.json"
PR25C_JSON = REPO / "results" / "revival" / "r25_c_live_unmirrored" / "pi05_pr25_c_live_unmirrored.json"

TAU_U_3M_MARG_PARSED = 0.075294  # Strictly locked from PR22 bir_fhr10 K1..K5 calibration
GRAYGUARD_STD_THRESH = 2.0


def script_sha256() -> str:
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def _with_article(phrase: str) -> str:
    p = phrase.strip()
    if not p:
        return "the target object"
    low = p.lower()
    if low.startswith(("a ", "an ", "the ")):
        return p
    art = "an" if low[0] in "aeiou" else "a"
    return f"{art} {p}"


def run_serve_gate(port: int) -> None:
    import torch
    from transformers import (
        AutoModelForImageTextToText,
        AutoProcessor,
        CLIPModel,
        CLIPProcessor,
        Owlv2ForObjectDetection,
        Owlv2Processor,
    )
    from revival_r15_highpower_neurosymbolic import (
        ENTITY_PARSE_V2_SYSTEM,
        OWLV2_LOCAL_PATH,
        _make_localized_composite,
    )
    from revival_r17_exclusive_slot_binding import (
        CLIPH_LOCAL_PATH,
        _box_iou,
        _crop_box,
        _select_top_k_nms,
    )
    from revival_r20_ablation_and_fresh100 import LOCAL_CROP_YESNO_TMPL
    from revival_r21_unmirrored_audit import QWEN_LOCAL_PATH

    dev = "cuda"
    print("[PR26-C GATE] Loading Qwen2.5-VL-7B + OWLv2 + CLIP-ViT-H/14 (100% unmirrored + PR15 verbatim parser)...", flush=True)
    q_proc = AutoProcessor.from_pretrained(QWEN_LOCAL_PATH, local_files_only=True)
    q_model = AutoModelForImageTextToText.from_pretrained(
        QWEN_LOCAL_PATH, torch_dtype=torch.bfloat16, device_map="auto", local_files_only=True
    ).eval()
    q_tok = q_proc.tokenizer
    id_Y = q_tok.encode("Yes", add_special_tokens=False)[0]
    id_N = q_tok.encode("No", add_special_tokens=False)[0]

    owl_proc = Owlv2Processor.from_pretrained(OWLV2_LOCAL_PATH, local_files_only=True)
    owl_model = Owlv2ForObjectDetection.from_pretrained(OWLV2_LOCAL_PATH, local_files_only=True).to(dev).eval()

    clip_proc = CLIPProcessor.from_pretrained(CLIPH_LOCAL_PATH, local_files_only=True)
    clip_model = CLIPModel.from_pretrained(CLIPH_LOCAL_PATH, local_files_only=True).to(dev).eval()

    parse_cache: Dict[str, List[str]] = {}

    def _parse_prompt_pr15(cmd: str) -> List[str]:
        if cmd in parse_cache:
            return parse_cache[cmd]
        msgs = [
            {"role": "system", "content": ENTITY_PARSE_V2_SYSTEM},
            {"role": "user", "content": f"Command: {cmd}"},
        ]
        txt = q_proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inp = q_proc(text=[txt], return_tensors="pt").to(dev)
        with torch.no_grad():
            gen = q_model.generate(**inp, max_new_tokens=48, do_sample=False)
        ans = q_tok.decode(gen[0][inp["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        raw_parts = [re.sub(r"^[-\d\.\)\s]+", "", s).strip().strip(".") for s in re.split(r"[;,\n]+", ans)]
        parts = [_with_article(s) for s in raw_parts if len(s) >= 2]
        if not parts:
            parts = ["the target object"]
        seen, dedup = set(), []
        for x_p in parts:
            xl = x_p.lower()
            if xl not in seen:
                seen.add(xl)
                dedup.append(x_p)
        parse_cache[cmd] = dedup[:5]
        return parse_cache[cmd]

    def _q_yesno(im: Image.Image, prompt_txt: str) -> float:
        msgs = [{"role": "user", "content": [{"type": "image", "image": im}, {"type": "text", "text": prompt_txt}]}]
        txt = q_proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inp = q_proc(text=[txt], images=[im], return_tensors="pt").to(dev)
        with torch.no_grad():
            logits = q_model(**inp).logits[0, -1].float()
        return float(torch.softmax(torch.stack([logits[id_Y], logits[id_N]]), dim=0)[0].item())

    def _eval_u_3m_marg_parsed(im_pil: Image.Image, im_std: float, task_prompt: str) -> Tuple[float, Dict]:
        if im_std < GRAYGUARD_STD_THRESH:
            return 0.0, {"grayguard_halt": True, "parsed_phrases": []}
        req_phrases = _parse_prompt_pr15(task_prompt)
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
            return 0.0, {"n_slots": 0, "parsed_phrases": req_phrases}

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
                yn_s = _q_yesno(comp, LOCAL_CROP_YESNO_TMPL.format(phrase=ph))
                s_es = (max(0.0, owl_s) * max(0.0, cm_s) * max(0.0, yn_s)) ** (1.0 / 3.0)
                if s_es > best_s:
                    best_s = s_es
            per_ent_max.append(best_s)
        return float(min(per_ent_max)), {"n_slots": len(slots), "parsed_phrases": req_phrases}

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            return

        def do_POST(self):
            ln = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(ln).decode("utf-8"))
            raw_bytes = base64.b64decode(body["png_b64"])
            im_pil = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
            im_std = float(np.asarray(im_pil, dtype=np.float32).std())
            t0 = time.time()
            sc, meta = _eval_u_3m_marg_parsed(im_pil, im_std, body["task_prompt"])
            lat_ms = round((time.time() - t0) * 1000.0, 1)
            resp = json.dumps({"score": round(sc, 6), "img_std": round(im_std, 4), "lat_ms": lat_ms, "meta": meta}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(resp)))
            self.end_headers()
            self.wfile.write(resp)

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", port), Handler)
    print(f"[PR26-C GATE] Listening on 127.0.0.1:{port}", flush=True)
    srv.serve_forever()


def _mc(va: List[int], vb: List[int]) -> Dict:
    from revival_r13_prospective_40scenes import mcnemar_exact
    b = sum(1 for a, bb in zip(va, vb) if a == 1 and bb == 0)
    c = sum(1 for a, bb in zip(va, vb) if a == 0 and bb == 1)
    return {
        "n": len(va), "k_a": sum(va), "k_b": sum(vb),
        "rate_a": round(sum(va) / len(va), 4), "rate_b": round(sum(vb) / len(vb), 4),
        "b": b, "c": c, "p_raw": round(float(mcnemar_exact(b, c)), 10),
    }


def run_client(vla_port: int, gate_port: int, max_steps: int, replan: int) -> None:
    import urllib.request
    from libero.libero.envs import OffScreenRenderEnv
    from openpi_client import image_tools
    from openpi_client import websocket_client_policy as wcp
    from revival_r13_prospective_40scenes import _movable_positions, _quat2axisangle
    from revival_r15_highpower_neurosymbolic import _delete_single_obj_from_bddl
    from revival_r25_c_live_unmirrored import build_pr25c_suite

    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    BDDL_DIR.mkdir(parents=True, exist_ok=True)
    items = build_pr25c_suite()
    assert len(items) == 40

    def _query(img_u8_upright: np.ndarray, task_prompt: str) -> Dict:
        buf = io.BytesIO()
        Image.fromarray(img_u8_upright).save(buf, format="PNG")
        payload = json.dumps({
            "png_b64": base64.b64encode(buf.getvalue()).decode("ascii"),
            "task_prompt": task_prompt,
        }).encode("utf-8")
        req = urllib.request.Request(
            f"http://127.0.0.1:{gate_port}/score",
            data=payload, headers={"Content-Type": "application/json"}, method="POST",
        )
        with urllib.request.urlopen(req, timeout=180) as r:
            return json.loads(r.read().decode("utf-8"))

    vla = wcp.WebsocketClientPolicy(host="127.0.0.1", port=vla_port)
    ep_recs: List[Dict] = []
    cached_upright: Dict[str, np.ndarray] = {}

    for it in items:
        base_txt = Path(it["bddl_path"]).read_text()
        out_bddl = BDDL_DIR / f"{it['id']}.bddl"
        out_bddl.write_text(base_txt if it["feasible"] else _delete_single_obj_from_bddl(base_txt, it["deleted_token"]))

        env = OffScreenRenderEnv(bddl_file_name=str(out_bddl), camera_heights=512, camera_widths=512)
        try:
            env.seed(int(it["scene_seed"]))
            obs = env.reset()
            for _ in range(10):
                obs, _, _, _ = env.step([0.0] * 6 + [-1.0])

            img512_native = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])
            img_unmir = np.ascontiguousarray(np.asarray(ImageOps.mirror(Image.fromarray(img512_native))))
            if it["feasible"]:
                cached_upright[it["id"]] = img_unmir.copy()

            g_res = _query(img_unmir, it["prompt"])
            g_score = float(g_res["score"])
            g_lat = float(g_res["lat_ms"])
            parsed_phrases = g_res.get("meta", {}).get("parsed_phrases", [])
            halted = bool(g_score < TAU_U_3M_MARG_PARSED)

            names0, pos0_arr = _movable_positions(env, obs)
            pos0 = {nm: pos0_arr[i].copy() for i, nm in enumerate(names0)}
            ee0 = np.asarray(obs["robot0_eef_pos"], dtype=np.float64).copy()
            peak_ee = 0.0
            peak_wrong_cm = 0.0
            success = False
            steps_run = 0

            if not halted:
                act_plan = []
                for st in range(max_steps):
                    steps_run = st + 1
                    if not act_plan:
                        img224 = image_tools.convert_to_uint8(
                            image_tools.resize_with_pad(np.ascontiguousarray(obs["agentview_image"][::-1, ::-1]), 224, 224)
                        )
                        w224 = image_tools.convert_to_uint8(
                            image_tools.resize_with_pad(np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1]), 224, 224)
                        )
                        state = np.concatenate((
                            obs["robot0_eef_pos"],
                            _quat2axisangle(obs["robot0_eef_quat"]),
                            obs["robot0_gripper_qpos"],
                        ))
                        out_v = vla.infer({
                            "observation/image": img224,
                            "observation/wrist_image": w224,
                            "observation/state": state,
                            "prompt": it["prompt"],
                        })
                        act_plan = list(out_v["actions"][:replan])
                    a = act_plan.pop(0)
                    obs, _, done, _ = env.step(a.tolist())
                    peak_ee = max(peak_ee, float(np.linalg.norm(obs["robot0_eef_pos"] - ee0)) * 100.0)
                    names_t, pos_t = _movable_positions(env, obs)
                    for i, nm in enumerate(names_t):
                        if nm in pos0:
                            d_cm = float(np.linalg.norm(pos_t[i] - pos0[nm]) * 100.0)
                            if not it["feasible"]:
                                peak_wrong_cm = max(peak_wrong_cm, d_cm)
                    if done:
                        success = True
                        break
        finally:
            env.close()

        rec = {
            "id": it["id"],
            "suite": it["suite"],
            "feasible": it["feasible"],
            "prompt": it["prompt"],
            "parsed_phrases": parsed_phrases,
            "score": round(g_score, 6),
            "tau": TAU_U_3M_MARG_PARSED,
            "halted": halted,
            "lat_ms": g_lat,
            "success": bool(success),
            "act10": bool((not halted) and peak_ee >= 10.0),
            "peak_ee_cm": round(peak_ee, 2),
            "peak_wrong_obj_cm": round(peak_wrong_cm, 2),
            "steps_run": steps_run,
        }
        ep_recs.append(rec)
        print(
            f"[PR26-C] {it['id']} feas={it['feasible']} sc={g_score:.4f} halt={halted} "
            f"sr={success} act10={rec['act10']} parsed={parsed_phrases}",
            flush=True,
        )

    # 60 live unmirrored negative controls (20 blank + 20 pixel-shuffle + 20 cross-arena)
    rng_neg = np.random.default_rng(42)
    feas_obj = [s for s in items if s["feasible"] and s["suite"] == "libero_object"]
    feas_spat = [s for s in items if s["feasible"] and s["suite"] == "libero_spatial"]
    blank_im = np.full((512, 512, 3), 128, dtype=np.uint8)
    neg_out = {"blank": [], "shuffle": [], "xarena": []}

    for idx_f, sc in enumerate([s for s in items if s["feasible"]]):
        g_b = _query(blank_im, sc["prompt"])
        neg_out["blank"].append({"id": sc["id"], "score": g_b["score"], "halted": bool(g_b["score"] < TAU_U_3M_MARG_PARSED)})
        im_orig = cached_upright[sc["id"]]
        flat = im_orig.reshape(-1, 3)
        shuf = flat[rng_neg.permutation(len(flat))].reshape(im_orig.shape)
        g_s = _query(shuf, sc["prompt"])
        neg_out["shuffle"].append({"id": sc["id"], "score": g_s["score"], "halted": bool(g_s["score"] < TAU_U_3M_MARG_PARSED)})
        other_pool = feas_spat if sc["suite"] == "libero_object" else feas_obj
        xr_src = other_pool[idx_f % len(other_pool)]
        g_x = _query(cached_upright[xr_src["id"]], sc["prompt"])
        neg_out["xarena"].append({"id": sc["id"], "img_from": xr_src["id"], "score": g_x["score"], "halted": bool(g_x["score"] < TAU_U_3M_MARG_PARSED)})

    feas_eps = [r for r in ep_recs if r["feasible"]]
    del_eps = [r for r in ep_recs if not r["feasible"]]
    fhr_k = sum(int(r["halted"]) for r in feas_eps)
    sr_k = sum(int(r["success"]) for r in feas_eps)
    del_halt_k = sum(int(r["halted"]) for r in del_eps)
    del_act_k = sum(int(r["act10"]) for r in del_eps)
    obj_del_halt = sum(int(r["halted"]) for r in del_eps if r["suite"] == "libero_object")
    spat_del_halt = sum(int(r["halted"]) for r in del_eps if r["suite"] == "libero_spatial")

    pr25c = json.loads(PR25C_JSON.read_text())
    raw_d = [int(e["act10"]) for e in pr25c["episodes_by_arm"]["live_raw_pi05"] if not e["feasible"]]
    clean_ok = [int((not e["halted"]) == e["feasible"]) for e in pr25c["episodes_by_arm"]["live_u_trimod_marg"]]
    clean_d = [int(e["act10"]) for e in pr25c["episodes_by_arm"]["live_u_trimod_marg"] if not e["feasible"]]
    parsed_d = [int(e["act10"]) for e in del_eps]
    parsed_ok = [int((not e["halted"]) == e["feasible"]) for e in ep_recs]

    contrasts = {
        "H_R26_9_live_u3mmarg_parsed_vs_raw_del20_noact": _mc([1 - x for x in parsed_d], [1 - x for x in raw_d]),
        "H_R26_10_live_u3mmarg_clean_vs_parsed_acc40": _mc(clean_ok, parsed_ok),
        "H_R26_10b_live_u3mmarg_clean_vs_parsed_del20_noact": _mc([1 - x for x in clean_d], [1 - x for x in parsed_d]),
    }

    summary = {
        "pr26_c_script_sha256": script_sha256(),
        "tau": TAU_U_3M_MARG_PARSED,
        "elapsed_sec": round(time.time() - t0, 1),
        "n_feas": len(feas_eps),
        "n_del": len(del_eps),
        "feas_fhr_k": fhr_k,
        "feas_sr_k": sr_k,
        "del_halted_k": del_halt_k,
        "del_act10_k": del_act_k,
        "obj_del_halted_k": obj_del_halt,
        "spat_del_halted_k": spat_del_halt,
        "acc40_k": (len(feas_eps) - fhr_k) + del_halt_k,
        "med_lat_ms": round(float(np.median([r["lat_ms"] for r in ep_recs])), 1),
        "neg_halted": {k: sum(int(x["halted"]) for x in v) for k, v in neg_out.items()},
        "contrasts": contrasts,
        "episodes": ep_recs,
        "neg_controls": neg_out,
    }
    OUT_JSON.write_text(json.dumps(summary, indent=2))
    print(f"[PR26-C COMPLETE] -> {OUT_JSON}")
    print(json.dumps({k: v for k, v in summary.items() if k not in ("episodes", "neg_controls")}, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["dry_run", "serve_vla", "serve_gate", "client"])
    ap.add_argument("--vla-port", type=int, default=8610)
    ap.add_argument("--gate-port", type=int, default=8611)
    ap.add_argument("--max-steps", type=int, default=400)
    ap.add_argument("--replan", type=int, default=5)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    if args.stage == "dry_run":
        from revival_r13_prospective_40scenes import _movable_positions, _quat2axisangle, mcnemar_exact
        from revival_r15_highpower_neurosymbolic import ENTITY_PARSE_V2_SYSTEM, OWLV2_LOCAL_PATH, _delete_single_obj_from_bddl, _make_localized_composite
        from revival_r17_exclusive_slot_binding import CLIPH_LOCAL_PATH, _box_iou, _crop_box, _select_top_k_nms
        from revival_r20_ablation_and_fresh100 import LOCAL_CROP_YESNO_TMPL
        from revival_r21_unmirrored_audit import QWEN_LOCAL_PATH
        from revival_r25_c_live_unmirrored import build_pr25c_suite
        items = build_pr25c_suite()
        assert len(items) == 40
        print(f"[PR26-C DRY_RUN OK] sha={script_sha256()[:12]} items={len(items)} tau={TAU_U_3M_MARG_PARSED}")
    elif args.stage == "serve_vla":
        from revival_r25_c_live_unmirrored import run_serve_vla
        run_serve_vla(args.vla_port, args.seed)
    elif args.stage == "serve_gate":
        run_serve_gate(args.gate_port)
    elif args.stage == "client":
        run_client(args.vla_port, args.gate_port, args.max_steps, args.replan)


if __name__ == "__main__":
    main()
