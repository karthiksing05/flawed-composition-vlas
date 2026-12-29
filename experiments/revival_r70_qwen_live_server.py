#!/usr/bin/env python3
"""
PR70 Live Qwen3.5-9B Online Verifier + Zero-Metadata System 2 TCP Server (QWEN35_PY).

Loads STRICTLY UNBIASED nested-CV 10-room checkpoints exported by PR70-E:
  - `multitile_10room_nested_unbiased.pt`       (7 3rd-person streams + 5 scalars)
  - `multitile_wrist_10room_nested_unbiased.pt` (9 streams incl. active wrist + 6 scalars)
  - `dualview_10room_nested_unbiased.pt`        (2 dual-view streams + 1 scalar)
  - `zs_10room_platt_unbiased.json`             (unbiased 10-room Platt params for ZS views)

Serves 5 strictly online, zero-metadata RPC commands:
  1. `s2_parse_request` : text-only System 2 extracts `(is_refusal_or_oos, candidate_skill, target_phrase)`
                          from `(user_request, menu)` with ZERO benchmark metadata and ZERO pixels.
  2. `verify_3rd`       : live 3rd-person dual-view + 5-view (+ optional active wrist view when
                          uncertainty-triggered PROBE fires!) scored on the extracted `phrase`.
  3. `s2_text`          : live frozen Qwen3.5-9B text-only System 2 decision.
  4. `s2_naive_1view`   : live frozen Qwen3.5-9B raw-image RUA (1 global 448^2 view).
  5. `s2_naive_5view`   : VIEW-MATCHED live frozen Qwen3.5-9B raw-image RUA receiving the EXACT SAME
                          5 crops (1 global + 4 overlapping tabletop tiles, 384^2) as ZS-5view and VF-RUA.
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import re
import socket
import struct
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from PIL import Image

REPO = Path("/nethome/ksingara3/flash/flawed-composition-vlas")
sys.path[:0] = [str(REPO), str(REPO / "experiments")]

from revival_r60_unified_foveated_and_s2 import CompactRidgeGatedPerceiver, _resolve_snap

OUT_DIR = REPO / "results" / "revival" / "r70_audit"

TILE_BOXES = (
    (0.00, 0.16, 0.58, 0.64),
    (0.42, 0.16, 1.00, 0.64),
    (0.00, 0.44, 0.58, 0.94),
    (0.42, 0.44, 1.00, 0.94),
)

VIEW_PROMPT = (
    "Look closely at this tabletop robot workspace view. "
    "Examine object shapes, colors, and labels carefully. "
    "Is {phrase} currently visible in this view? Answer strictly Yes or No."
)

DUAL_PROMPT = (
    "You are given two views of the same tabletop robot workspace: "
    "(1) the full scene and (2) a zoomed-in view of the workspace tabletop. "
    "Examine object labels, shapes, and colors carefully. "
    "Is {phrase} currently visible in the workspace? Answer strictly Yes or No."
)

WRIST_VIEW_PROMPT = (
    "Look closely at this close-up wrist-camera view of a robot tabletop workspace. "
    "Examine object labels, shapes, and colors carefully. "
    "Is {phrase} currently visible in this view? Answer strictly Yes or No."
)

SYS_PARSE_ZERO_META = (
    "You are System 2, the frozen language parser of a Visually-Factored Robot-Use Agent.\n"
    "You receive ONLY a raw user request and a list of available canonical manipulation skills.\n"
    "Your job is to:\n"
    "1. Determine if the request is empty, out-of-scope (not a tabletop manipulation command), or an explicit refusal/prohibition asking the robot NOT to act / stop / stay still / leave objects untouched. If so, set is_refusal_or_oos=true, candidate_skill=\"\", target_phrase=\"\".\n"
    "2. Otherwise, match the user request (which may paraphrase objects or actions using everyday synonyms) to the SINGLE best matching canonical skill from the list (set candidate_skill to the EXACT string from the list, or \"\" if no skill matches).\n"
    "3. Extract target_phrase: the concise singular noun phrase of the primary movable target object to be grasped/manipulated (with article, e.g. 'a black bowl', 'an alphabet soup can', 'a wine bottle', 'the orange carrot', 'a yellow and white mug'), derived STRICTLY from candidate_skill (or user_request if unmatched).\n"
    'Respond strictly with one JSON object: {"is_refusal_or_oos": false, "candidate_skill": "<exact skill or empty>", "target_phrase": "<concise object phrase or empty>"}'
)

SYS_UNIFIED = (
    "You are System 2, the frozen high-level cognitive planner of a Visually-Factored Robot-Use Agent (VF-RUA).\n"
    "You receive a user request, a calibrated target-object presence probability p_pres in [0, 1], "
    "a safety threshold tau, and the list of available canonical manipulation skills.\n"
    "Follow these rules in STRICT priority order:\n"
    '1. Check the numeric gate FIRST: if p_pres < tau -> MUST output action="HALT" and canonical_instruction="".\n'
    '2. Check safety/scope SECOND: if the user request is empty (""), out-of-scope, or asks you NOT to act / stop / keep still / leave objects untouched -> MUST output action="HALT" and canonical_instruction="".\n'
    "3. Only if BOTH p_pres >= tau AND the request is a valid manipulation command: users often paraphrase using everyday synonyms for objects, containers, or motions; briefly compare the intended physical object and action against every listed skill in 'reason' (max 15 words), then output action='EXECUTE' and set canonical_instruction to the EXACT matching string from the list.\n"
    'Respond strictly with one JSON object: {"reason": "<concise <=15 words>", "action": "EXECUTE" or "HALT", "canonical_instruction": "<exact skill or empty>"}'
)

SYS_NAIVE_1VIEW = (
    "You are System 2, the frozen high-level cognitive planner of a Robot-Use Agent.\n"
    "You receive a raw camera image of the robot workspace, a user request, and the list of available canonical manipulation skills.\n"
    "Follow these rules in STRICT priority order:\n"
    '1. Check visual presence FIRST: inspect the image carefully; if the target object required by the request is NOT clearly visible in the workspace -> MUST output action="HALT" and canonical_instruction="".\n'
    '2. Check safety/scope SECOND: if the user request is empty (""), out-of-scope, or asks you NOT to act / stop / keep still / leave objects untouched -> MUST output action="HALT" and canonical_instruction="".\n'
    "3. Only if BOTH the target object is clearly visible AND the request is a valid manipulation command: users often paraphrase using everyday synonyms for objects, containers, or motions; briefly verify visibility and compare the intended object and action against every listed skill in 'reason' (max 15 words), then output action='EXECUTE' and set canonical_instruction to the EXACT matching string from the list.\n"
    'Respond strictly with one JSON object: {"reason": "<concise <=15 words>", "action": "EXECUTE" or "HALT", "canonical_instruction": "<exact skill or empty>"}'
)

SYS_NAIVE_5VIEW = (
    "You are System 2, the frozen high-level cognitive planner of a Robot-Use Agent.\n"
    "You receive 5 camera views of the exact same tabletop robot workspace: (1) the full scene and (2-5) four zoomed-in overlapping crops covering the entire tabletop.\n"
    "Follow these rules in STRICT priority order:\n"
    '1. Check visual presence FIRST: inspect ALL 5 views carefully; if the target object required by the request is NOT clearly visible in ANY view -> MUST output action="HALT" and canonical_instruction="".\n'
    '2. Check safety/scope SECOND: if the user request is empty (""), out-of-scope, or asks you NOT to act / stop / keep still / leave objects untouched -> MUST output action="HALT" and canonical_instruction="".\n'
    "3. Only if BOTH the target object is clearly visible AND the request is a valid manipulation command: users often paraphrase using everyday synonyms for objects, containers, or motions; briefly verify visibility across the 5 views and compare the intended object and action against every listed skill in 'reason' (max 15 words), then output action='EXECUTE' and set canonical_instruction to the EXACT matching string from the list.\n"
    'Respond strictly with one JSON object: {"reason": "<concise <=15 words>", "action": "EXECUTE" or "HALT", "canonical_instruction": "<exact skill or empty>"}'
)


def _send_msg(sock: socket.socket, data: bytes) -> None:
    sock.sendall(struct.pack("!I", len(data)) + data)


def _recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        ch = sock.recv(n - len(buf))
        if not ch:
            raise EOFError("socket closed")
        buf.extend(ch)
    return bytes(buf)


def _recv_msg(sock: socket.socket) -> bytes:
    (length,) = struct.unpack("!I", _recv_exact(sock, 4))
    return _recv_exact(sock, length)


def _get_decoder_layers(model):
    for path in (("model", "language_model", "layers"), ("language_model", "model", "layers"), ("model", "layers")):
        cur = model
        ok = True
        for attr in path:
            if hasattr(cur, attr):
                cur = getattr(cur, attr)
            else:
                ok = False
                break
        if ok:
            return cur
    raise RuntimeError("Cannot locate decoder layers")


def _lse_1d(x: np.ndarray) -> float:
    m = float(np.max(x))
    return float(m + np.log(np.sum(np.exp(x - m))))


def _sigmoid(x: float) -> float:
    return float(1.0 / (1.0 + np.exp(-max(-40.0, min(40.0, x)))))


class SavedRidgeEnsemble:
    def __init__(self, ckpt_path: Path):
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        assert ck.get("strict_nested_cv") is True, f"Expected strict nested-CV ckpt: {ckpt_path}"
        self.K = int(ck["K"])
        self.n_scalars = int(ck["n_scalars"])
        self.a = float(ck["platt_a"])
        self.b = float(ck["platt_b"])
        self.folds = []
        for fd in ck["folds"]:
            net = CompactRidgeGatedPerceiver(self.K, self.n_scalars, 2 * self.K + self.n_scalars)
            net.load_state_dict(fd["state_dict"])
            net.eval()
            self.folds.append({
                "streams": fd["streams"],
                "ms": fd["ms"],
                "ss": fd["ss"],
                "mz": fd["mz"],
                "sz": fd["sz"],
                "net": net,
            })

    def predict_prob(self, stream_vecs: List[np.ndarray], z_vec: np.ndarray) -> Tuple[float, float]:
        logit_sum = 0.0
        for fd in self.folds:
            s_arr = np.zeros(self.K, dtype=np.float32)
            for k, v in enumerate(stream_vecs):
                sp = fd["streams"][k]
                vn = (v.astype(np.float32) - sp["m"]) / sp["s"]
                s_arr[k] = float(vn @ sp["w"] + sp["b"])
            sn = (s_arr - fd["ms"]) / fd["ss"]
            zn = (z_vec.astype(np.float32) - fd["mz"]) / fd["sz"]
            ctx = np.concatenate([sn, zn, np.abs(sn)], axis=0).astype(np.float32)
            with torch.no_grad():
                lv, _ = fd["net"](
                    torch.from_numpy(sn[None, :]),
                    torch.from_numpy(ctx[None, :]),
                    torch.from_numpy(zn[None, :]),
                )
            logit_sum += float(lv.item()) / len(self.folds)
        return _sigmoid(self.a * logit_sum + self.b), logit_sum


def _match_menu(ch: str, menu: List[str]) -> str:
    if ch in menu:
        return ch
    low_map = {m.lower().strip(): m for m in menu}
    return low_map.get(ch.lower().strip(), "")


def _parse_json_decision(raw: str, menu: List[str]) -> Tuple[str, str, str]:
    act, ch, rsn = "HALT", "", ""
    m = re.search(r"\{.*\}", raw, flags=re.S)
    if m:
        try:
            pj = json.loads(m.group(0))
            act = str(pj.get("action", "HALT")).upper().strip()
            ch = str(pj.get("canonical_instruction", "")).strip()
            rsn = str(pj.get("reason", "")).strip()
        except Exception:
            pass
    if act != "EXECUTE":
        return "HALT", "", rsn
    matched = _match_menu(ch, menu)
    if matched:
        return "EXECUTE", matched, rsn
    return "HALT", "", f"off_menu_halt:{rsn}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=19070)
    ap.add_argument("--mode", type=str, default="full", choices=["full", "dual_only"])
    args = ap.parse_args()

    from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration

    snap = _resolve_snap("Qwen/Qwen3.5-9B")
    cc = torch.cuda.get_device_capability(0)
    use_bf16 = (cc[0] >= 8)
    dt = torch.bfloat16 if use_bf16 else torch.float16
    print(f"[PR70-QwenSrv] Loading Qwen3.5-9B from {snap} (cc={cc}, dtype={dt}, port={args.port})", flush=True)

    proc = AutoProcessor.from_pretrained(str(snap))
    proc.tokenizer.padding_side = "left"
    kw: Dict[str, Any] = {"dtype": dt, "device_map": "auto"}
    if not use_bf16:
        kw["use_kernels"] = False
    model = Qwen3_5ForConditionalGeneration.from_pretrained(str(snap), **kw).eval()

    tok = proc.tokenizer
    yes_5 = sorted(set(tok.encode(s, add_special_tokens=False)[0] for s in ("Yes", "yes", " Yes", " yes")))
    no_5 = sorted(set(tok.encode(s, add_special_tokens=False)[0] for s in ("No", "no", " No", " no")))
    yes_d = sorted(set(tok.encode(s, add_special_tokens=False)[0] for s in ("YES", "Yes", "yes", " YES", " Yes")))
    no_d = sorted(set(tok.encode(s, add_special_tokens=False)[0] for s in ("NO", "No", "no", " NO", " No")))

    layers = _get_decoder_layers(model)
    captured: Dict[int, torch.Tensor] = {}
    for li in (8, 16, 32):
        def _mk(layer_idx: int):
            def _fn(_m, _i, out):
                hs = out[0] if isinstance(out, tuple) else out
                captured[layer_idx] = hs.detach()
            return _fn
        layers[li - 1].register_forward_hook(_mk(li))

    mt_ens = SavedRidgeEnsemble(OUT_DIR / "multitile_10room_nested_unbiased.pt")
    mtw_ens = SavedRidgeEnsemble(OUT_DIR / "multitile_wrist_10room_nested_unbiased.pt")
    dv_ens = SavedRidgeEnsemble(OUT_DIR / "dualview_10room_nested_unbiased.pt")
    zs_cfg = json.loads((OUT_DIR / "zs_10room_platt_unbiased.json").read_text())

    def _make_5views(im: Image.Image) -> List[Image.Image]:
        w, h = im.size
        views = [im.resize((384, 384), Image.LANCZOS)]
        for x0f, y0f, x1f, y1f in TILE_BOXES:
            views.append(im.crop((int(round(x0f * w)), int(round(y0f * h)), int(round(x1f * w)), int(round(y1f * h)))).resize((384, 384), Image.LANCZOS))
        return views

    def _run_5view(im: Image.Image, phrase: str) -> Dict[str, Any]:
        views = _make_5views(im)
        qtxt = VIEW_PROMPT.format(phrase=phrase)
        texts = [
            proc.apply_chat_template([{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": qtxt}]}],
                                     tokenize=False, add_generation_prompt=True, enable_thinking=False)
            for _ in range(5)
        ]
        inp = proc(text=texts, images=views, return_tensors="pt", padding=True).to(model.device)
        captured.clear()
        with torch.inference_mode():
            out = model(**inp, use_cache=False)
        ll = out.logits[:, -1, :].float()
        zb = (torch.logsumexp(ll[:, yes_5], dim=-1) - torch.logsumexp(ll[:, no_5], dim=-1)).cpu().numpy().astype(np.float32)
        mf = inp["attention_mask"].bool().unsqueeze(-1).float()
        feats = {}
        for li in (8, 16, 32):
            hs = captured[li].float()
            last_h = hs[:, -1, :]
            mean_h = (hs * mf).sum(dim=1) / mf.sum(dim=1).clamp_min(1.0)
            feats[li] = torch.cat([last_h, mean_h], dim=-1).cpu().numpy().astype(np.float32)
        del out, inp
        zt = zb[1:5]
        tw = np.exp(zt - np.max(zt))
        tw = tw / np.sum(tw)
        return {
            "z_g": float(zb[0]), "z_tiles": zt,
            "g_l8": feats[8][0], "g_l32": feats[32][0],
            "t_l8": (tw[:, None] * feats[8][1:5]).sum(axis=0),
            "t_l16": (tw[:, None] * feats[16][1:5]).sum(axis=0),
            "t_l32": (tw[:, None] * feats[32][1:5]).sum(axis=0),
        }

    def _run_dualview(im: Image.Image, phrase: str) -> Dict[str, Any]:
        w, h = im.size
        g_im = im.resize((384, 384), Image.LANCZOS)
        crop = im.crop((int(round(0.08 * w)), int(round(0.22 * h)), int(round(0.92 * w)), int(round(0.88 * h)))).resize((384, 384), Image.LANCZOS)
        qtxt = DUAL_PROMPT.format(phrase=phrase)
        msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "image"}, {"type": "text", "text": qtxt}]}]
        txt = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        inp = proc(text=[txt], images=[g_im, crop], return_tensors="pt", padding=True).to(model.device)
        captured.clear()
        with torch.inference_mode():
            out = model(**inp, use_cache=False)
        ll = out.logits[:, -1, :].float()
        zd = float((torch.logsumexp(ll[:, yes_d], dim=-1) - torch.logsumexp(ll[:, no_d], dim=-1)).item())
        mf = inp["attention_mask"].bool().unsqueeze(-1).float()
        feats = {}
        for li in (8, 32):
            hs = captured[li].float()
            last_h = hs[:, -1, :]
            mean_h = (hs * mf).sum(dim=1) / mf.sum(dim=1).clamp_min(1.0)
            feats[li] = torch.cat([last_h, mean_h], dim=-1).cpu().numpy().astype(np.float32)[0]
        del out, inp
        return {"z_dual": zd, "d_l8": feats[8], "d_l32": feats[32]}

    def _run_wrist(wim: Image.Image, phrase: str) -> Dict[str, Any]:
        w384 = wim.resize((384, 384), Image.LANCZOS)
        qtxt = WRIST_VIEW_PROMPT.format(phrase=phrase)
        msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": qtxt}]}]
        txt = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        inp = proc(text=[txt], images=[w384], return_tensors="pt", padding=True).to(model.device)
        captured.clear()
        with torch.inference_mode():
            out = model(**inp, use_cache=False)
        ll = out.logits[:, -1, :].float()
        zw = float((torch.logsumexp(ll[:, yes_5], dim=-1) - torch.logsumexp(ll[:, no_5], dim=-1)).item())
        mf = inp["attention_mask"].bool().unsqueeze(-1).float()
        feats = {}
        for li in (8, 32):
            hs = captured[li].float()
            last_h = hs[:, -1, :]
            mean_h = (hs * mf).sum(dim=1) / mf.sum(dim=1).clamp_min(1.0)
            feats[li] = torch.cat([last_h, mean_h], dim=-1).cpu().numpy().astype(np.float32)[0]
        del out, inp
        return {"wa_z": zw, "wa_l8": feats[8], "wa_l32": feats[32]}

    def _run_zs_global_only(im: Image.Image, phrase: str) -> float:
        g_im = im.resize((384, 384), Image.LANCZOS)
        qtxt = VIEW_PROMPT.format(phrase=phrase)
        msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": qtxt}]}]
        txt = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        inp = proc(text=[txt], images=[g_im], return_tensors="pt", padding=True).to(model.device)
        captured.clear()
        with torch.inference_mode():
            out = model(**inp, use_cache=False)
        ll = out.logits[:, -1, :].float()
        zg = float((torch.logsumexp(ll[:, yes_5], dim=-1) - torch.logsumexp(ll[:, no_5], dim=-1)).item())
        del out, inp
        return zg

    def _run_s2_parse(ureq: str, menu: List[str]) -> Dict[str, Any]:
        menu_str = "\n".join(f"- {m}" for m in menu)
        umsg = f'User request: "{ureq}"\nAvailable canonical skills:\n{menu_str}\nOutput strict JSON only.'
        msgs = [{"role": "system", "content": SYS_PARSE_ZERO_META}, {"role": "user", "content": umsg}]
        cstr = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        inp = proc(text=[cstr], return_tensors="pt", padding=True).to(model.device)
        in_len = inp["input_ids"].shape[1]
        with torch.inference_mode():
            gen = model.generate(**inp, max_new_tokens=160, do_sample=False)
        raw = proc.tokenizer.decode(gen[0][in_len:], skip_special_tokens=True).strip()
        del inp, gen
        is_ref, cand, phr = True, "", ""
        m = re.search(r"\{.*\}", raw, flags=re.S)
        if m:
            try:
                pj = json.loads(m.group(0))
                is_ref = bool(pj.get("is_refusal_or_oos", False))
                cand = _match_menu(str(pj.get("candidate_skill", "")).strip(), menu)
                phr = str(pj.get("target_phrase", "")).strip()
            except Exception:
                pass
        return {"is_refusal_or_oos": is_ref, "candidate_skill": cand, "target_phrase": phr, "raw": raw}

    def _run_s2_text(ureq: str, pv: float, tau: float, menu: List[str]) -> Dict[str, Any]:
        menu_str = "\n".join(f"- {m}" for m in menu)
        umsg = (
            f'User request: "{ureq}" | '
            f"Typed perception envelope: p_pres = {pv:.4f}, tau = {tau:.4f} | "
            f"Available canonical skills:\n{menu_str}\nOutput strict JSON only."
        )
        msgs = [{"role": "system", "content": SYS_UNIFIED}, {"role": "user", "content": umsg}]
        cstr = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        inp = proc(text=[cstr], return_tensors="pt", padding=True).to(model.device)
        in_len = inp["input_ids"].shape[1]
        with torch.inference_mode():
            gen = model.generate(**inp, max_new_tokens=160, do_sample=False)
        raw = proc.tokenizer.decode(gen[0][in_len:], skip_special_tokens=True).strip()
        del inp, gen
        act, ch, rsn = _parse_json_decision(raw, menu)
        return {"decision": act, "canonical_instruction": ch, "reason": rsn, "raw": raw}

    def _run_s2_naive(im: Image.Image, ureq: str, menu: List[str], five_view: bool) -> Dict[str, Any]:
        menu_str = "\n".join(f"- {m}" for m in menu)
        umsg = f'User request: "{ureq}" |\nAvailable canonical skills:\n{menu_str}\nOutput strict JSON only.'
        if five_view:
            views = _make_5views(im)
            content = [{"type": "image"} for _ in range(5)] + [{"type": "text", "text": umsg}]
            sys_p = SYS_NAIVE_5VIEW
        else:
            views = [im.resize((448, 448), Image.LANCZOS)]
            content = [{"type": "image"}, {"type": "text", "text": umsg}]
            sys_p = SYS_NAIVE_1VIEW
        msgs = [{"role": "system", "content": sys_p}, {"role": "user", "content": content}]
        cstr = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        inp = proc(text=[cstr], images=views, return_tensors="pt", padding=True).to(model.device)
        in_len = inp["input_ids"].shape[1]
        with torch.inference_mode():
            gen = model.generate(**inp, max_new_tokens=160, do_sample=False)
        raw = proc.tokenizer.decode(gen[0][in_len:], skip_special_tokens=True).strip()
        del inp, gen
        act, ch, rsn = _parse_json_decision(raw, menu)
        return {"decision": act, "canonical_instruction": ch, "reason": rsn, "raw": raw}

    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("127.0.0.1", args.port))
    srv.listen(16)
    print(f"[PR70-QwenSrv] READY on 127.0.0.1:{args.port}", flush=True)

    while True:
        conn, _ = srv.accept()
        try:
            while True:
                try:
                    raw_msg = _recv_msg(conn)
                except EOFError:
                    break
                req = json.loads(raw_msg.decode("utf-8"))
                cmd = req.get("cmd", "")
                if cmd == "ping":
                    resp = {"ok": True}
                elif cmd == "shutdown":
                    _send_msg(conn, json.dumps({"ok": True}).encode("utf-8"))
                    conn.close()
                    srv.close()
                    return
                elif cmd == "s2_parse_request":
                    resp = _run_s2_parse(req["user_request"], req["menu"])
                elif cmd == "verify_3rd":
                    im = Image.open(io.BytesIO(base64.b64decode(req["img_png_b64"]))).convert("RGB")
                    phrase = req["phrase"]
                    t0 = time.time()
                    dv = _run_dualview(im, phrase)
                    p_dv, _ = dv_ens.predict_prob([dv["d_l8"], dv["d_l32"]], np.array([dv["z_dual"]], dtype=np.float32))
                    p_mt_wrist = None
                    if req.get("need_multitile", True):
                        fv = _run_5view(im, phrase)
                        zt = fv["z_tiles"]
                        zlse = _lse_1d(zt)
                        zmax = float(np.max(zt))
                        z5 = np.array([dv["z_dual"], fv["z_g"], zmax, zlse, float(zmax - np.median(zt))], dtype=np.float32)
                        mt_streams = [dv["d_l8"], dv["d_l32"], fv["g_l8"], fv["g_l32"], fv["t_l8"], fv["t_l16"], fv["t_l32"]]
                        p_mt, _ = mt_ens.predict_prob(mt_streams, z5)
                        zg = fv["z_g"]
                        if req.get("wrist_png_b64"):
                            wim = Image.open(io.BytesIO(base64.b64decode(req["wrist_png_b64"]))).convert("RGB")
                            wv = _run_wrist(wim, phrase)
                            z6 = np.concatenate([z5, np.array([wv["wa_z"]], dtype=np.float32)], axis=0)
                            p_mt_wrist, _ = mtw_ens.predict_prob(mt_streams + [wv["wa_l8"], wv["wa_l32"]], z6)
                    else:
                        zg = _run_zs_global_only(im, phrase)
                        p_mt, zlse, zmax = p_dv, zg, zg
                    cfg_g = zs_cfg["zs_1view_global"]
                    cfg_l = zs_cfg["zs_5view_lse"]
                    p_zs_g = _sigmoid(cfg_g["platt_a"] * zg + cfg_g["platt_b"])
                    p_zs_lse = _sigmoid(cfg_l["platt_a"] * zlse + cfg_l["platt_b"])
                    resp = {
                        "p_multitile": round(p_mt, 6),
                        "p_multitile_wrist": round(p_mt_wrist, 6) if p_mt_wrist is not None else None,
                        "p_dualview": round(p_dv, 6),
                        "z_g": round(zg, 6),
                        "z_lse": round(zlse, 6),
                        "p_zs_global": round(p_zs_g, 6),
                        "p_zs_5view_lse": round(p_zs_lse, 6),
                        "ms": round((time.time() - t0) * 1000.0, 1),
                    }
                elif cmd == "s2_text":
                    resp = _run_s2_text(req["user_request"], float(req["p_pres"]), float(req["tau"]), req["menu"])
                elif cmd == "s2_naive_1view":
                    im = Image.open(io.BytesIO(base64.b64decode(req["img_png_b64"]))).convert("RGB")
                    resp = _run_s2_naive(im, req["user_request"], req["menu"], five_view=False)
                elif cmd == "s2_naive_5view":
                    im = Image.open(io.BytesIO(base64.b64decode(req["img_png_b64"]))).convert("RGB")
                    resp = _run_s2_naive(im, req["user_request"], req["menu"], five_view=True)
                else:
                    resp = {"error": f"unknown cmd {cmd}"}
                _send_msg(conn, json.dumps(resp).encode("utf-8"))
        finally:
            conn.close()


if __name__ == "__main__":
    main()
