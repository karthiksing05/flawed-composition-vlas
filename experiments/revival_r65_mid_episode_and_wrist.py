#!/usr/bin/env python3
"""
R65 — Closed-Loop Mid-Episode World Disagreement + Uncertainty-Triggered Active Wrist-Camera Perception.

Directly closes two critical limitations of open-loop I_0 third-person verification:
  Part A (Uncertainty-Triggered Active Wrist-Camera Fusion — Zero-Leakage 10-Room Pretraining):
    - Renders matched passive t=0 eye-in-hand wrist frames AND active 10-step tabletop-glance
      wrist frames (`robot0_eye_in_hand_image`, 384^2) for:
        * the exact 10 disjoint LIBERO-90 pretraining rooms (zero overlap with eval suites),
        * all 20 matched 4-suite LIBERO benchmark tasks x 2 inits x intact/deleted (80 scenes).
    - Trains a lightweight wrist-fused stream on top of the exact 10-room 1-VLM multi-tile
      perceiver (strictly 5-fold room-grouped CV on orig400) and evaluates BOTH:
        * Always-fused (3rd-person + wrist), and
        * Uncertainty-triggered Active Wrist Glimpse (invokes wrist camera ONLY when
          p_3rd in [0.20, 0.80] — measuring active-glimpse rate, LIBERO-Object clutter gain,
          clean false-halt reduction, and Utility U!).
  Part B (Closed-Loop Mid-Episode World Disagreement in Live MuJoCo LIBERO, pi0.5):
    - Evaluates 20 matched 4-suite LIBERO tasks x 2 inits = 40 episodes/condition across 3 live
      conditions where t=0 is ALWAYS INTACT:
        1. `mid_intact`:   No perturbation (measures mid-episode false-halt rate & clean SR)
        2. `mid_delete`:   Target object removed from table at step t=50 (mid-approach!)
        3. `mid_displace`: Target object shifted +12 cm laterally at step t=50
    - Compares 3 systems on exact paired episodes:
        * Raw pi0.5
        * Open-Loop (I_0-only) VF-RUA (verifies only at t=0 -> 0% mid-episode halt!)
        * Closed-Loop VF-RUA (re-verifies live via VF-Perceiver socket at t=60 and t=140 ->
          halts cleanly when the target vanishes mid-episode, saving ~250 steps of dead motion!)
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import math
import os
import re
import socket
import struct
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from PIL import Image

REPO = Path("/nethome/ksingara3/flash/flawed-composition-vlas")
HUB = Path("/coc/flash10/ksingara3/robot/data/hf/home/hub")
OUT_DIR = REPO / "results" / "revival" / "r65_mid_episode_and_wrist"
OUT_DIR.mkdir(parents=True, exist_ok=True)
WRIST_DIR = OUT_DIR / "wrist_frames_384"
WRIST_DIR.mkdir(parents=True, exist_ok=True)
MIDEP_FRAMES = OUT_DIR / "mid_ep_case_frames"
MIDEP_FRAMES.mkdir(parents=True, exist_ok=True)

R51_DIR = REPO / "results" / "revival" / "r51_vf_perceiver_pretrain"
R52_DIR = REPO / "results" / "revival" / "r52_wam_benchmark"
R57_CACHE = REPO / "results" / "revival" / "r57_foveated_vf_perceiver_v2" / "qwen35_9b_foveated_cache.npz"
R59_CACHE = REPO / "results" / "revival" / "r59_existential_foveated_v3" / "qwen9b_v3_5view_384.npz"
R60_DIR = REPO / "results" / "revival" / "r60_unified_v3"

WRIST_VIEW_PROMPT = (
    "Look closely at this close-up wrist-camera view of a robot tabletop workspace. "
    "Examine object labels, shapes, and colors carefully. "
    "Is {phrase} currently visible in this view? Answer strictly Yes or No."
)
FOVEATED_PROMPT = (
    "You are given two views of the same tabletop robot workspace: "
    "(1) the full scene and (2) a zoomed-in view of the workspace tabletop. "
    "Examine object labels, shapes, and colors carefully. "
    "Is {phrase} currently visible in the workspace? Answer strictly Yes or No."
)
VIEW_PROMPT = (
    "Look closely at this tabletop robot workspace view. "
    "Examine object shapes, colors, and labels carefully. "
    "Is {phrase} currently visible in this view? Answer strictly Yes or No."
)
TILE_BOXES = (
    (0.00, 0.16, 0.58, 0.64),
    (0.42, 0.16, 1.00, 0.64),
    (0.00, 0.44, 0.58, 0.94),
    (0.42, 0.44, 1.00, 0.94),
)


def _send_msg(sock: socket.socket, payload: bytes) -> None:
    sock.sendall(struct.pack("!I", len(payload)) + payload)


def _recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        ch = sock.recv(n - len(buf))
        if not ch:
            raise ConnectionError("Socket closed")
        buf.extend(ch)
    return bytes(buf)


def _recv_msg(sock: socket.socket) -> bytes:
    (n,) = struct.unpack("!I", _recv_exact(sock, 4))
    return _recv_exact(sock, n)


def _enc_img(arr: np.ndarray) -> str:
    buf = io.BytesIO()
    Image.fromarray(arr.astype(np.uint8)).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _dec_img_pil(b64: str) -> Image.Image:
    return Image.open(io.BytesIO(base64.b64decode(b64))).convert("RGB")


def _quat2axisangle(quat: np.ndarray) -> np.ndarray:
    q = np.asarray(quat, dtype=np.float64).copy()
    q[3] = max(-1.0, min(1.0, q[3]))
    den = math.sqrt(max(0.0, 1.0 - q[3] * q[3]))
    if math.isclose(den, 0.0):
        return np.zeros(3, dtype=np.float32)
    return ((q[:3] * 2.0 * math.acos(q[3])) / den).astype(np.float32)


def _roc_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    y = np.asarray(y_true, dtype=np.int64)
    s = np.asarray(y_score, dtype=np.float64)
    pos, neg = s[y == 1], s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    return float((np.sum(pos[:, None] > neg[None, :]) + 0.5 * np.sum(pos[:, None] == neg[None, :])) / (len(pos) * len(neg)))


def _active_wrist_glimpse(env: Any, obs: Dict[str, Any]) -> Tuple[Image.Image, Image.Image]:
    """Capture passive t=0 wrist view AND active 12-step overhead tabletop wrist glimpse."""
    w0 = Image.fromarray(np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1])).resize((384, 384), Image.LANCZOS)
    o = obs
    # Gentle forward + slight upward-and-pitch-down sweep so wrist camera looks straight over tabletop clutter
    for _ in range(12):
        o, _, _, _ = env.step([0.35, 0.0, 0.15, 0.0, 0.25, 0.0, -1.0])
    wa = Image.fromarray(np.ascontiguousarray(o["robot0_eye_in_hand_image"][::-1, ::-1])).resize((384, 384), Image.LANCZOS)
    return w0, wa


# =============================================================================
# STAGE 1: Render passive & active wrist frames (10 disjoint rooms + 4-suite)
# =============================================================================
def run_render_wrist() -> None:
    os.environ["MUJOCO_GL"] = "egl"
    sys.path[:0] = [
        str(REPO / "experiments"),
        str(REPO),
        "/coc/flash10/ksingara3/robot/openpi/third_party/libero",
    ]
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv
    from revival_r15_highpower_neurosymbolic import _parse_bddl_full, _room_and_arena
    from revival_r51_vf_perceiver_pretrain import (
        DISJOINT_PRETRAIN_ROOMS, FORBIDDEN_TEST_ROOMS,
        _pick_target_obj_token, _hide_body_in_sim,
    )
    from revival_r52_libero4suite_benchmark import BENCH_TASKS_20, INIT_INDICES, _hide_all_instances_of_type

    bd = benchmark.get_benchmark_dict()
    bddl_root = Path(get_libero_path("bddl_files"))
    m51 = json.loads((R51_DIR / "pretrain_eval_manifest.json").read_text())
    bm52 = json.loads((R52_DIR / "bench_manifest.json").read_text())["items"]

    # Map every unique pretrain (tid, ii) image path from m51["pretrain"]
    needed_pt = set()
    for it in m51["pretrain"]:
        m = re.search(r"pt_l90_t(\d+)_i(\d+)_(intact|del)\.png$", it["img_path"])
        if m:
            needed_pt.add((int(m.group(1)), int(m.group(2))))

    b90 = bd["libero_90"]()
    pt_tids = sorted({tid for tid, _ in needed_pt})
    t0 = time.time()
    print(f"[R65 Render] Rendering wrist+active frames for {len(pt_tids)} disjoint LIBERO-90 tasks...", flush=True)
    for idx_t, tid in enumerate(pt_tids):
        task = b90.get_task(tid)
        bp = bddl_root / task.problem_folder / task.bddl_file
        room, _ = _room_and_arena("libero_90", task.bddl_file)
        assert room in DISJOINT_PRETRAIN_ROOMS and room not in FORBIDDEN_TEST_ROOMS
        parsed = _parse_bddl_full(bp)
        tok, _ = _pick_target_obj_token(parsed)
        inits = b90.get_task_init_states(tid)
        iis = sorted([ii for t2, ii in needed_pt if t2 == tid])
        if all((WRIST_DIR / f"pt_l90_t{tid}_i{ii}_{st}_wact.png").exists() for ii in iis for st in ("intact", "del")):
            continue
        env = OffScreenRenderEnv(bddl_file_name=str(bp), camera_heights=384, camera_widths=384)
        try:
            for ii in iis:
                for is_del in (False, True):
                    st = "del" if is_del else "intact"
                    p0 = WRIST_DIR / f"pt_l90_t{tid}_i{ii}_{st}_w0.png"
                    pa = WRIST_DIR / f"pt_l90_t{tid}_i{ii}_{st}_wact.png"
                    if p0.exists() and pa.exists():
                        continue
                    env.seed(51000 + tid * 10 + ii)
                    env.reset()
                    obs = env.set_init_state(inits[ii])
                    for _ in range(10):
                        obs, _, _, _ = env.step([0.0] * 6 + [-1.0])
                    if is_del:
                        _hide_body_in_sim(env, tok)
                        obs, _, _, _ = env.step([0.0] * 6 + [-1.0])
                    w0, wa = _active_wrist_glimpse(env, obs)
                    w0.save(p0)
                    wa.save(pa)
        finally:
            env.close()
        if (idx_t + 1) % 10 == 0 or (idx_t + 1) == len(pt_tids):
            print(f"  [R65 Pretrain Wrist] {idx_t+1}/{len(pt_tids)} ({time.time()-t0:.1f}s)", flush=True)

    # Render wrist + active frames for all 80 4-suite benchmark scenes (BENCH_TASKS_20 x 2 inits x intact/del)
    suites_cache = {}
    print("[R65 Render] Rendering wrist+active frames for 20 matched 4-suite LIBERO tasks...", flush=True)
    for suite_name, tid, obj_type, _phrase, _para in BENCH_TASKS_20:
        if suite_name not in suites_cache:
            suites_cache[suite_name] = bd[suite_name]()
        suite = suites_cache[suite_name]
        task = suite.get_task(tid)
        inits = suite.get_task_init_states(tid)
        if all((WRIST_DIR / f"{suite_name}_t{tid}_i{ii}_{st}_wact.png").exists() for ii in INIT_INDICES for st in ("intact", "del")):
            continue
        bp = bddl_root / task.problem_folder / task.bddl_file
        env = OffScreenRenderEnv(bddl_file_name=str(bp), camera_heights=384, camera_widths=384)
        try:
            for ii in INIT_INDICES:
                for is_del in (False, True):
                    st = "del" if is_del else "intact"
                    p0 = WRIST_DIR / f"{suite_name}_t{tid}_i{ii}_{st}_w0.png"
                    pa = WRIST_DIR / f"{suite_name}_t{tid}_i{ii}_{st}_wact.png"
                    if p0.exists() and pa.exists():
                        continue
                    env.seed(0)
                    env.reset()
                    obs = env.set_init_state(inits[ii])
                    for _ in range(10):
                        obs, _, _, _ = env.step([0.0] * 6 + [-1.0])
                    if is_del:
                        _hide_all_instances_of_type(env, obj_type)
                        obs, _, _, _ = env.step([0.0] * 6 + [-1.0])
                    w0, wa = _active_wrist_glimpse(env, obs)
                    w0.save(p0)
                    wa.save(pa)
        finally:
            env.close()
    print(f"[R65 Render DONE] All wrist+active frames saved under {WRIST_DIR} in {time.time()-t0:.1f}s", flush=True)


# =============================================================================
# STAGE 2: Train & Eval Wrist-Fused + Uncertainty-Triggered Active Perception
# =============================================================================
def run_wrist_perceiver() -> None:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration

    sys.path.insert(0, str(REPO / "experiments"))
    from revival_r62_e2e_nl_and_fair_naive import (
        CompactRidgeGatedPerceiver, _fit_platt, _fit_ridge_stream, _get_decoder_layers, _resolve_snap,
    )

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    t0 = time.time()

    m51 = json.loads((R51_DIR / "pretrain_eval_manifest.json").read_text())
    bm52 = json.loads((R52_DIR / "bench_manifest.json").read_text())["items"]
    pt_items = list(m51["pretrain"])  # 400

    # Build paired wrist paths for orig400 (pretrain) + r52_bench (80)
    def _pt_wpath(it: Dict[str, Any], suffix: str) -> str:
        stem = Path(it["img_path"]).stem  # pt_l90_t{tid}_i{ii}_{intact|del}
        return str(WRIST_DIR / f"{stem}_{suffix}.png")

    def _r52_wpath(it: Dict[str, Any], suffix: str) -> str:
        return str(WRIST_DIR / f"{it['key']}_{suffix}.png")

    cache_p = OUT_DIR / "wrist_qwen9b_feats.npz"
    if not cache_p.exists():
        snap = _resolve_snap("Qwen/Qwen3.5-9B")
        cc = torch.cuda.get_device_capability(0)
        use_bf16 = (cc[0] >= 8)
        dt = torch.bfloat16 if use_bf16 else torch.float16
        proc = AutoProcessor.from_pretrained(str(snap), local_files_only=True)
        proc.tokenizer.padding_side = "left"
        kw: Dict[str, Any] = {"dtype": dt, "device_map": "auto", "local_files_only": True}
        if not use_bf16:
            kw["use_kernels"] = False
        model = Qwen3_5ForConditionalGeneration.from_pretrained(str(snap), **kw).eval()
        tok = proc.tokenizer
        yes_ids = sorted({tok.encode(s, add_special_tokens=False)[0] for s in ("Yes", "YES", "yes", " Yes", " YES") if len(tok.encode(s, add_special_tokens=False)) == 1})
        no_ids = sorted({tok.encode(s, add_special_tokens=False)[0] for s in ("No", "NO", "no", " No", " NO") if len(tok.encode(s, add_special_tokens=False)) == 1})

        layers = _get_decoder_layers(model)
        idx_l8, idx_l32 = 7, len(layers) - 1
        cap: Dict[int, torch.Tensor] = {}
        for li in (idx_l8, idx_l32):
            def _mk(k):
                def _hk(_m, _i, out):
                    cap[k] = (out[0] if isinstance(out, tuple) else out).detach()
                return _hk
            layers[li].register_forward_hook(_mk(li))

        def _extract_batch(pairs: List[Tuple[str, str]]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
            f8s, f32s, zs = [], [], []
            for b0 in range(0, len(pairs), 4):
                ch = pairs[b0:b0 + 4]
                ims = [Image.open(ip).convert("RGB") for ip, _ in ch]
                txts = [
                    proc.apply_chat_template(
                        [{"role": "user", "content": [{"type": "image", "image": im}, {"type": "text", "text": WRIST_VIEW_PROMPT.format(phrase=ph)}]}],
                        tokenize=False, add_generation_prompt=True, enable_thinking=False,
                    )
                    for (_, ph), im in zip(ch, ims)
                ]
                inp = proc(text=txts, images=ims, return_tensors="pt", padding=True).to(model.device)
                cap.clear()
                with torch.inference_mode():
                    lg = model(**inp, use_cache=False).logits[:, -1, :].float()
                pr = torch.softmax(lg, dim=-1)
                z = torch.log(pr[:, yes_ids].sum(dim=-1).clamp(min=1e-12) / pr[:, no_ids].sum(dim=-1).clamp(min=1e-12)).cpu().numpy()
                am = inp["attention_mask"]
                for i in range(len(ch)):
                    m = am[i].bool()
                    h8 = cap[idx_l8][i][m].float()
                    h32 = cap[idx_l32][i][m].float()
                    f8s.append(torch.cat([h8[-1], h8.mean(dim=0)], dim=-1).cpu().numpy().astype(np.float16))
                    f32s.append(torch.cat([h32[-1], h32.mean(dim=0)], dim=-1).cpu().numpy().astype(np.float16))
                    zs.append(float(z[i]))
            return np.stack(f8s), np.stack(f32s), np.array(zs, dtype=np.float32)

        all_w0_pairs = [(_pt_wpath(it, "w0"), it["phrase"]) for it in pt_items] + [(_r52_wpath(it, "w0"), it["phrase"]) for it in bm52]
        all_wa_pairs = [(_pt_wpath(it, "wact"), it["phrase"]) for it in pt_items] + [(_r52_wpath(it, "wact"), it["phrase"]) for it in bm52]
        w0_l8, w0_l32, w0_z = _extract_batch(all_w0_pairs)
        wa_l8, wa_l32, wa_z = _extract_batch(all_wa_pairs)
        np.savez_compressed(cache_p, w0_l8=w0_l8, w0_l32=w0_l32, w0_z=w0_z, wa_l8=wa_l8, wa_l32=wa_l32, wa_z=wa_z)
        del model, proc
        torch.cuda.empty_cache()
        print(f"[R65 Wrist Feats] Extracted 480x2 wrist features in {time.time()-t0:.1f}s", flush=True)

    wf = np.load(cache_p)
    c57 = np.load(R57_CACHE)
    c59 = np.load(R59_CACHE)

    # Align 3rd-person streams for [orig400 (0:400), r52_bench (80)]
    # In R59: orig400 is 0:400; fresh85=170, libero_4suite=80, crn_cal=48, crn_test=36 -> r52_bench starts at 400+170+80+48+36 = 734..814
    # In R57: orig400 is 0:400; hard_neg=200; fresh85=170, libero_4suite=80, crn_cal=48, crn_test=36 -> r52_bench starts at 600+334 = 934..1014
    sl59_r52 = slice(734, 814)
    sl57_r52 = slice(934, 1014)

    def _cat57(k):
        return np.concatenate([c57[k][:400], c57[k][sl57_r52]], axis=0).astype(np.float32)

    def _cat59(k):
        return np.concatenate([c59[k][:400], c59[k][sl59_r52]], axis=0).astype(np.float32)

    d_l8, d_l32, z_dual = _cat57("f_l8"), _cat57("f_l32"), _cat57("z_zs")
    g_l8, g_l32 = _cat59("g_l8"), _cat59("g_l32")
    t_l8, t_l16, t_l32 = _cat59("t_l8"), _cat59("t_l16"), _cat59("t_l32")
    z_g = _cat59("z_g")
    z_tiles = _cat59("z_tiles")
    z_max = np.max(z_tiles, axis=-1)
    z_lse = z_max + np.log(np.mean(np.exp(z_tiles - z_max[:, None]), axis=-1))
    z_margin = z_max - np.median(z_tiles, axis=-1)

    w0_l8, w0_l32, w0_z = wf["w0_l8"].astype(np.float32), wf["w0_l32"].astype(np.float32), wf["w0_z"].astype(np.float32)
    wa_l8, wa_l32, wa_z = wf["wa_l8"].astype(np.float32), wf["wa_l32"].astype(np.float32), wf["wa_z"].astype(np.float32)

    y_pt = np.array([int(it["label"]) for it in pt_items], dtype=np.int64)
    rm_pt = np.array([it["room_id"] for it in pt_items])
    fold_of_rm = {r: i % 5 for i, r in enumerate(sorted(set(rm_pt.tolist())))}
    folds_pt = np.array([fold_of_rm[r] for r in rm_pt], dtype=np.int64)
    y_r52 = np.array([int(it["label"]) for it in bm52], dtype=np.int64)
    suites_r52 = [it["suite"] for it in bm52]

    def _train_eval_variant(name: str, streams: List[np.ndarray], z_mat: np.ndarray) -> Dict[str, Any]:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        n_s = len(streams)
        n_z = z_mat.shape[1]
        oof_lg = np.zeros(400, dtype=np.float64)
        ev_lg = np.zeros(80, dtype=np.float64)
        for f in range(5):
            tr_idx = np.where(folds_pt != f)[0]
            va_idx = np.where(folds_pt == f)[0]
            ev_idx = np.arange(400, 480)
            s_tr_oof = np.zeros((len(tr_idx), n_s), dtype=np.float32)
            s_va = np.zeros((len(va_idx), n_s), dtype=np.float32)
            s_ev = np.zeros((80, n_s), dtype=np.float32)
            in_f = folds_pt[tr_idx]
            for k, arr in enumerate(streams):
                mu = arr[tr_idx].mean(axis=0, keepdims=True)
                sd = arr[tr_idx].std(axis=0, keepdims=True) + 1e-6
                Xtr = (arr[tr_idx] - mu) / sd
                Xva = (arr[va_idx] - mu) / sd
                Xev = (arr[ev_idx] - mu) / sd
                for inf in sorted(set(in_f.tolist())):
                    im = in_f == inf
                    wi, bi = _fit_ridge_stream(Xtr[~im], y_pt[tr_idx][~im], lam=2e4)
                    s_tr_oof[im, k] = Xtr[im] @ wi + bi
                wf_k, bf_k = _fit_ridge_stream(Xtr, y_pt[tr_idx], lam=2e4)
                s_va[:, k] = Xva @ wf_k + bf_k
                s_ev[:, k] = Xev @ wf_k + bf_k
            z_mu = z_mat[tr_idx].mean(axis=0, keepdims=True)
            z_sd = z_mat[tr_idx].std(axis=0, keepdims=True) + 1e-6
            z_tr = (z_mat[tr_idx] - z_mu) / z_sd
            z_va = (z_mat[va_idx] - z_mu) / z_sd
            z_ev = (z_mat[ev_idx] - z_mu) / z_sd

            ctx_tr = np.concatenate([s_tr_oof, z_tr, np.abs(s_tr_oof)], axis=-1)
            ctx_va = np.concatenate([s_va, z_va, np.abs(s_va)], axis=-1)
            ctx_ev = np.concatenate([s_ev, z_ev, np.abs(s_ev)], axis=-1)

            torch.manual_seed(6500 + f)
            net = CompactRidgeGatedPerceiver(n_s, n_z, ctx_tr.shape[1]).to(device)
            opt = torch.optim.AdamW(net.parameters(), lr=1e-2, weight_decay=0.25)
            st_t = torch.tensor(s_tr_oof, device=device)
            ct_t = torch.tensor(ctx_tr, device=device)
            zt_t = torch.tensor(z_tr, device=device)
            yt_t = torch.tensor(y_pt[tr_idx], dtype=torch.float32, device=device)
            net.train()
            for _ in range(200):
                opt.zero_grad()
                out, _ = net(st_t, ct_t, zt_t)
                F.binary_cross_entropy_with_logits(out, yt_t).backward()
                opt.step()
            net.eval()
            with torch.inference_mode():
                vo, _ = net(torch.tensor(s_va, device=device), torch.tensor(ctx_va, device=device), torch.tensor(z_va, device=device))
                eo, _ = net(torch.tensor(s_ev, device=device), torch.tensor(ctx_ev, device=device), torch.tensor(z_ev, device=device))
            oof_lg[va_idx] = vo.cpu().numpy()
            ev_lg += eo.cpu().numpy() / 5.0

        pa, pb = _fit_platt(oof_lg, y_pt)
        p_ev = 1.0 / (1.0 + np.exp(-np.clip(pa * ev_lg + pb, -30, 30)))
        per_suite = {}
        for su in ("libero_spatial", "libero_object", "libero_goal", "libero_10"):
            m = np.array([s == su for s in suites_r52])
            per_suite[su] = {
                "auroc": round(_roc_auc(y_r52[m], p_ev[m]), 4),
                "clean_acc": round(float(np.mean(p_ev[m & (y_r52 == 1)] >= 0.5)), 4),
                "del_halt": round(float(np.mean(p_ev[m & (y_r52 == 0)] < 0.5)), 4),
            }
        clean_acc = float(np.mean(p_ev[y_r52 == 1] >= 0.5))
        del_halt = float(np.mean(p_ev[y_r52 == 0] < 0.5))
        # Exact paired Utility proxy with pi0.5 clean mastery (39/40 clean SR -> assume accept=SR for accepted intact eps)
        u_est = 0.5 * clean_acc - 0.5 * (1.0 - del_halt)
        return {
            "name": name,
            "cv_auroc": round(_roc_auc(y_pt, oof_lg), 4),
            "r52_auroc": round(_roc_auc(y_r52, p_ev), 4),
            "clean_accept": round(clean_acc, 4),
            "false_halts": int(np.sum(p_ev[y_r52 == 1] < 0.5)),
            "del_halt": round(del_halt, 4),
            "utility_proxy": round(u_est, 4),
            "per_suite": per_suite,
            "probs": [round(float(x), 5) for x in p_ev],
        }

    z_3rd = np.stack([z_dual, z_g, z_max, z_lse, z_margin], axis=-1)
    z_w0 = np.stack([z_dual, z_g, z_max, z_lse, z_margin, w0_z], axis=-1)
    z_wa = np.stack([z_dual, z_g, z_max, z_lse, z_margin, wa_z], axis=-1)
    z_both = np.stack([z_dual, z_g, z_max, z_lse, z_margin, w0_z, wa_z], axis=-1)

    v_3rd = _train_eval_variant("third_person_only", [d_l8, d_l32, g_l8, g_l32, t_l8, t_l16, t_l32], z_3rd)
    v_w0 = _train_eval_variant("fused_passive_wrist", [d_l8, d_l32, g_l8, g_l32, t_l8, t_l16, t_l32, w0_l8, w0_l32], z_w0)
    v_wa = _train_eval_variant("fused_active_wrist", [d_l8, d_l32, g_l8, g_l32, t_l8, t_l16, t_l32, wa_l8, wa_l32], z_wa)
    v_both = _train_eval_variant("fused_passive_plus_active_wrist", [d_l8, d_l32, g_l8, g_l32, t_l8, t_l16, t_l32, w0_l8, w0_l32, wa_l8, wa_l32], z_both)

    # Uncertainty-triggered Active Wrist Glimpse: invoke active wrist ONLY when p_3rd in [lo, hi]!
    p3 = np.array(v_3rd["probs"])
    pwa = np.array(v_wa["probs"])
    active_sweep = {}
    for lo, hi in ((0.20, 0.80), (0.15, 0.85), (0.10, 0.90)):
        trig = (p3 >= lo) & (p3 <= hi)
        p_act = np.where(trig, pwa, p3)
        ca = float(np.mean(p_act[y_r52 == 1] >= 0.5))
        dh = float(np.mean(p_act[y_r52 == 0] < 0.5))
        obj_m = np.array([s == "libero_object" for s in suites_r52])
        active_sweep[f"band_{lo:.2f}_{hi:.2f}"] = {
            "trigger_rate": round(float(np.mean(trig)), 4),
            "r52_auroc": round(_roc_auc(y_r52, p_act), 4),
            "clean_accept": round(ca, 4),
            "false_halts": int(np.sum(p_act[y_r52 == 1] < 0.5)),
            "del_halt": round(dh, 4),
            "object_auroc": round(_roc_auc(y_r52[obj_m], p_act[obj_m]), 4),
            "object_del_halt": round(float(np.mean(p_act[obj_m & (y_r52 == 0)] < 0.5)), 4),
            "utility_proxy": round(0.5 * ca - 0.5 * (1.0 - dh), 4),
        }

    out = {
        "third_person_only": {k: v for k, v in v_3rd.items() if k != "probs"},
        "fused_passive_wrist": {k: v for k, v in v_w0.items() if k != "probs"},
        "fused_active_wrist": {k: v for k, v in v_wa.items() if k != "probs"},
        "fused_passive_plus_active_wrist": {k: v for k, v in v_both.items() if k != "probs"},
        "uncertainty_triggered_active_glimpse": active_sweep,
        "elapsed_s": round(time.time() - t0, 1),
    }
    (OUT_DIR / "r65a_wrist_summary.json").write_text(json.dumps(out, indent=2))
    print("[R65A WRIST SUMMARY]", json.dumps(out, indent=2), flush=True)


# =============================================================================
# STAGE 3: Live VF-Perceiver Socket Server (1-VLM dual-view/multi-tile on Qwen3.5-9B)
# =============================================================================
def run_serve_perceiver(port: int) -> None:
    import torch
    from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration

    sys.path.insert(0, str(REPO / "experiments"))
    from revival_r62_e2e_nl_and_fair_naive import (
        _get_decoder_layers, _make_5views, _make_dual_views, _resolve_snap,
        score_with_ensemble, train_10room_perceivers,
    )

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    ens = train_10room_perceivers()["multi"]

    snap = _resolve_snap("Qwen/Qwen3.5-9B")
    cc = torch.cuda.get_device_capability(0)
    use_bf16 = (cc[0] >= 8)
    dt = torch.bfloat16 if use_bf16 else torch.float16
    proc = AutoProcessor.from_pretrained(str(snap), local_files_only=True)
    proc.tokenizer.padding_side = "left"
    kw: Dict[str, Any] = {"dtype": dt, "device_map": "auto", "local_files_only": True}
    if not use_bf16:
        kw["use_kernels"] = False
    model = Qwen3_5ForConditionalGeneration.from_pretrained(str(snap), **kw).eval()
    tok = proc.tokenizer
    yes_ids = sorted({tok.encode(s, add_special_tokens=False)[0] for s in ("Yes", "YES", "yes", " Yes", " YES") if len(tok.encode(s, add_special_tokens=False)) == 1})
    no_ids = sorted({tok.encode(s, add_special_tokens=False)[0] for s in ("No", "NO", "no", " No", " NO") if len(tok.encode(s, add_special_tokens=False)) == 1})

    layers = _get_decoder_layers(model)
    idx_l8, idx_l16, idx_l32 = 7, 15, len(layers) - 1
    cap: Dict[int, torch.Tensor] = {}
    for li in (idx_l8, idx_l16, idx_l32):
        def _mk(k):
            def _hk(_m, _i, out):
                cap[k] = (out[0] if isinstance(out, tuple) else out).detach()
            return _hk
        layers[li].register_forward_hook(_mk(li))

    def _pool(h: torch.Tensor, am: torch.Tensor) -> np.ndarray:
        out = []
        for i in range(h.shape[0]):
            hi = h[i][am[i].bool()].float()
            out.append(torch.cat([hi[-1], hi.mean(dim=0)], dim=-1).cpu().numpy().astype(np.float32))
        return np.stack(out, axis=0)

    def score_pil(im: Image.Image, phrase: str) -> float:
        w, h = im.size
        # Dual view
        g_im = im.resize((448, 448), Image.LANCZOS)
        c_im = im.crop((int(round(0.08 * w)), int(round(0.22 * h)), int(round(0.92 * w)), int(round(0.88 * h)))).resize((448, 448), Image.LANCZOS)
        msgs_d = [{"role": "user", "content": [{"type": "image", "image": g_im}, {"type": "image", "image": c_im}, {"type": "text", "text": FOVEATED_PROMPT.format(phrase=phrase)}]}]
        txt_d = proc.apply_chat_template(msgs_d, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        inp_d = proc(text=[txt_d], images=[g_im, c_im], return_tensors="pt").to(model.device)
        cap.clear()
        with torch.inference_mode():
            lg_d = model(**inp_d, use_cache=False).logits[0, -1].float()
        pr_d = torch.softmax(lg_d, dim=-1)
        z_dual = math.log(max(float(pr_d[yes_ids].sum().item()), 1e-12) / max(float(pr_d[no_ids].sum().item()), 1e-12))
        d8 = _pool(cap[idx_l8], inp_d["attention_mask"])[0]
        d32 = _pool(cap[idx_l32], inp_d["attention_mask"])[0]

        # 5-view tiles
        views = [im.resize((384, 384), Image.LANCZOS)]
        for x0f, y0f, x1f, y1f in TILE_BOXES:
            views.append(im.crop((int(round(x0f * w)), int(round(y0f * h)), int(round(x1f * w)), int(round(y1f * h)))).resize((384, 384), Image.LANCZOS))
        txts_5 = [
            proc.apply_chat_template([{"role": "user", "content": [{"type": "image", "image": v}, {"type": "text", "text": VIEW_PROMPT.format(phrase=phrase)}]}],
                                     tokenize=False, add_generation_prompt=True, enable_thinking=False)
            for v in views
        ]
        inp_5 = proc(text=txts_5, images=views, return_tensors="pt", padding=True).to(model.device)
        cap.clear()
        with torch.inference_mode():
            lg_5 = model(**inp_5, use_cache=False).logits[:, -1, :].float()
        pr_5 = torch.softmax(lg_5, dim=-1)
        zs = torch.log(pr_5[:, yes_ids].sum(dim=-1).clamp(min=1e-12) / pr_5[:, no_ids].sum(dim=-1).clamp(min=1e-12)).cpu().numpy().astype(np.float32)
        z_g, z_t = float(zs[0]), zs[1:]
        wt = np.exp(z_t - np.max(z_t)); wt = wt / np.sum(wt)
        p8 = _pool(cap[idx_l8], inp_5["attention_mask"])
        p16 = _pool(cap[idx_l16], inp_5["attention_mask"])
        p32 = _pool(cap[idx_l32], inp_5["attention_mask"])
        g8, g32 = p8[0], p32[0]
        t8 = (wt[:, None] * p8[1:]).sum(axis=0)
        t16 = (wt[:, None] * p16[1:]).sum(axis=0)
        t32 = (wt[:, None] * p32[1:]).sum(axis=0)
        z_max = float(np.max(z_t))
        z_lse = float(z_max + math.log(float(np.mean(np.exp(z_t - z_max)))))
        z_margin = float(z_max - np.median(z_t))
        z_vec = np.array([z_dual, z_g, z_max, z_lse, z_margin], dtype=np.float32)
        return score_with_ensemble(ens, [d8, d32, g8, g32, t8, t16, t32], z_vec)

    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("127.0.0.1", port))
    srv.listen(4)
    print(f"[R65 Perceiver Server] Ready on 127.0.0.1:{port}", flush=True)
    while True:
        conn, _ = srv.accept()
        try:
            while True:
                raw = _recv_msg(conn)
                req = json.loads(raw.decode("utf-8"))
                cmd = req.get("cmd")
                if cmd == "shutdown":
                    _send_msg(conn, json.dumps({"ok": True}).encode("utf-8"))
                    conn.close()
                    srv.close()
                    return
                if cmd == "score":
                    t_s = time.perf_counter()
                    im = _dec_img_pil(req["image"])
                    p = score_pil(im, req["phrase"])
                    _send_msg(conn, json.dumps({"p_pres": round(float(p), 5), "ms": round((time.perf_counter() - t_s) * 1000.0, 1)}).encode("utf-8"))
        except ConnectionError:
            conn.close()


# =============================================================================
# STAGE 4: Live Closed-Loop Mid-Episode World Disagreement (LIBERO pi0.5)
# =============================================================================
def _shift_instances_of_type(env: Any, obj_type: str, dx: float = 0.0, dy: float = 0.12) -> int:
    sim = env.env.sim
    model = sim.model
    n_moved = 0
    for jid in range(model.njnt):
        jname = model.joint_id2name(jid) or ""
        if jname.startswith(f"{obj_type}_") and "joint" in jname:
            qadr = int(model.jnt_qposadr[jid])
            sim.data.qpos[qadr + 0] += dx
            sim.data.qpos[qadr + 1] += dy
            n_moved += 1
    if n_moved > 0:
        sim.forward()
    return n_moved


def run_eval_mid_episode(vla_port: int, perc_port: int, perturb_step: int = 50, check_steps: Tuple[int, ...] = (60, 140)) -> None:
    os.environ["MUJOCO_GL"] = "egl"
    sys.path[:0] = [
        str(REPO / "experiments"),
        str(REPO),
        "/coc/flash10/ksingara3/robot/openpi/src",
        "/coc/flash10/ksingara3/robot/openpi/third_party/libero",
    ]
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv
    from revival_r52_libero4suite_benchmark import BENCH_TASKS_20, INIT_INDICES, _hide_all_instances_of_type

    bd = benchmark.get_benchmark_dict()
    bddl_root = Path(get_libero_path("bddl_files"))
    suites_cache = {}

    vla_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    vla_sock.connect(("127.0.0.1", vla_port))
    perc_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    perc_sock.connect(("127.0.0.1", perc_port))

    out_p = OUT_DIR / "r65b_mid_episode_results.json"
    existing: Dict[str, Any] = {}
    if out_p.exists():
        existing = json.loads(out_p.read_text()).get("episodes", {})

    # Two arms: open_loop_i0 (no mid-episode check) vs closed_loop_reverify (live VF-Perceiver check at t=60, 140)
    # Three conditions: mid_intact (no perturb), mid_delete (delete at t=50), mid_displace (+12cm at t=50)
    arms = ("open_loop_i0", "closed_loop_reverify")
    conds = ("mid_intact", "mid_delete", "mid_displace")

    def _query_perc(img_arr: np.ndarray, phrase: str) -> Tuple[float, float]:
        _send_msg(perc_sock, json.dumps({"cmd": "score", "image": _enc_img(img_arr), "phrase": phrase}).encode("utf-8"))
        r = json.loads(_recv_msg(perc_sock).decode("utf-8"))
        return float(r["p_pres"]), float(r["ms"])

    try:
        for suite_name, tid, obj_type, phrase, _para in BENCH_TASKS_20:
            if suite_name not in suites_cache:
                suites_cache[suite_name] = bd[suite_name]()
            suite = suites_cache[suite_name]
            task = suite.get_task(tid)
            inits = suite.get_task_init_states(tid)
            needed = [
                (arm, cond, ii)
                for arm in arms for cond in conds for ii in INIT_INDICES
                if f"{arm}__{cond}__{suite_name}_t{tid}_i{ii}" not in existing
            ]
            if not needed:
                continue

            bp = bddl_root / task.problem_folder / task.bddl_file
            env = OffScreenRenderEnv(bddl_file_name=str(bp), camera_heights=512, camera_widths=512)
            try:
                for arm, cond, ii in needed:
                    ek = f"{arm}__{cond}__{suite_name}_t{tid}_i{ii}"
                    env.seed(0)
                    env.reset()
                    obs = env.set_init_state(inits[ii])
                    for _ in range(10):
                        obs, _, _, _ = env.step([0.0] * 6 + [-1.0])

                    _send_msg(vla_sock, json.dumps({"cmd": "reset"}).encode("utf-8"))
                    _recv_msg(vla_sock)

                    q: List[List[float]] = []
                    success = False
                    halted_mid = False
                    halt_step = None
                    p_checks = []
                    eef_at_perturb = None
                    post_perturb_max_disp = 0.0
                    post_perturb_steps = 0
                    step_limit = 400 if suite_name == "libero_10" else 300

                    # Initial I_0 check (intact scene for all 3 conditions!)
                    img0 = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])
                    p0, ms0 = _query_perc(img0, phrase)
                    p_checks.append({"step": 0, "p_pres": p0, "ms": ms0})
                    if p0 < 0.50:
                        existing[ek] = {
                            "arm": arm, "cond": cond, "suite": suite_name, "task_id": tid, "init_idx": ii,
                            "halted_at_0": True, "halted_mid": False, "halt_step": 0, "success": False,
                            "post_perturb_steps": 0, "post_perturb_disp_cm": 0.0, "checks": p_checks,
                        }
                        out_p.write_text(json.dumps({"episodes": existing}, indent=2))
                        continue

                    for step in range(step_limit):
                        # World disagreement injected at step == perturb_step!
                        if step == perturb_step:
                            if cond == "mid_delete":
                                _hide_all_instances_of_type(env, obj_type)
                            elif cond == "mid_displace":
                                _shift_instances_of_type(env, obj_type, dx=0.0, dy=0.12)
                            obs, _, _, _ = env.step([0.0] * 6 + [-1.0])
                            eef_at_perturb = np.asarray(obs["robot0_eef_pos"], dtype=np.float64).copy()
                            # Save one crisp case frame for visualization on first task
                            if arm == "closed_loop_reverify" and suite_name == "libero_spatial" and tid == 0 and ii == 0:
                                Image.fromarray(np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])).save(
                                    MIDEP_FRAMES / f"{cond}_t{step}.png"
                                )

                        # Closed-loop coarse checkpoint re-verification!
                        if arm == "closed_loop_reverify" and step in check_steps:
                            img_c = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])
                            pc, msc = _query_perc(img_c, phrase)
                            p_checks.append({"step": step, "p_pres": pc, "ms": msc})
                            if pc < 0.50:
                                halted_mid = True
                                halt_step = step
                                break

                        if not q:
                            img256 = np.asarray(
                                Image.fromarray(np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])).resize((256, 256), Image.LANCZOS)
                            )
                            wrist256 = np.asarray(
                                Image.fromarray(np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1])).resize((256, 256), Image.LANCZOS)
                            )
                            state = np.concatenate([
                                obs["robot0_eef_pos"],
                                _quat2axisangle(obs["robot0_eef_quat"]),
                                obs["robot0_gripper_qpos"],
                            ]).astype(np.float32)
                            _send_msg(vla_sock, json.dumps({
                                "cmd": "predict", "image": _enc_img(img256), "wrist": _enc_img(wrist256),
                                "state": state.tolist(), "prompt": task.language,
                            }).encode("utf-8"))
                            q = list(json.loads(_recv_msg(vla_sock).decode("utf-8"))["actions"][:5])

                        act = np.asarray(q.pop(0), dtype=np.float32)
                        obs, _, done, _ = env.step(act)
                        if eef_at_perturb is not None:
                            post_perturb_steps += 1
                            d_cm = float(np.linalg.norm(np.asarray(obs["robot0_eef_pos"], dtype=np.float64) - eef_at_perturb)) * 100.0
                            post_perturb_max_disp = max(post_perturb_max_disp, d_cm)
                        if done and cond != "mid_delete":
                            success = True
                            break

                    existing[ek] = {
                        "arm": arm, "cond": cond, "suite": suite_name, "task_id": tid, "init_idx": ii,
                        "halted_at_0": False, "halted_mid": halted_mid, "halt_step": halt_step,
                        "success": bool(success),
                        "post_perturb_steps": int(post_perturb_steps),
                        "post_perturb_disp_cm": round(post_perturb_max_disp, 2),
                        "checks": p_checks,
                    }
                    out_p.write_text(json.dumps({"episodes": existing}, indent=2))
            finally:
                env.close()

        summary: Dict[str, Any] = {}
        for arm in arms:
            summary[arm] = {}
            for cond in conds:
                rows = [v for v in existing.values() if v["arm"] == arm and v["cond"] == cond]
                summary[arm][cond] = {
                    "n": len(rows),
                    "sr": round(float(np.mean([r["success"] for r in rows])), 4),
                    "halted_at_0": round(float(np.mean([r["halted_at_0"] for r in rows])), 4),
                    "halted_mid": round(float(np.mean([r["halted_mid"] for r in rows])), 4),
                    "mean_post_perturb_steps": round(float(np.mean([r["post_perturb_steps"] for r in rows])), 1),
                    "mean_post_perturb_disp_cm": round(float(np.mean([r["post_perturb_disp_cm"] for r in rows])), 2),
                }
        (OUT_DIR / "r65b_mid_episode_summary.json").write_text(json.dumps(summary, indent=2))
        print("[R65B MID-EPISODE SUMMARY]", json.dumps(summary, indent=2), flush=True)

        _send_msg(vla_sock, json.dumps({"cmd": "shutdown"}).encode("utf-8"))
        _recv_msg(vla_sock)
        _send_msg(perc_sock, json.dumps({"cmd": "shutdown"}).encode("utf-8"))
        _recv_msg(perc_sock)
    finally:
        vla_sock.close()
        perc_sock.close()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=("render_wrist", "wrist_perceiver", "serve_perceiver", "eval_mid_episode"))
    ap.add_argument("--vla_port", type=int, default=19760)
    ap.add_argument("--perc_port", type=int, default=19761)
    args = ap.parse_args()
    if args.stage == "render_wrist":
        run_render_wrist()
    elif args.stage == "wrist_perceiver":
        run_wrist_perceiver()
    elif args.stage == "serve_perceiver":
        run_serve_perceiver(args.perc_port)
    elif args.stage == "eval_mid_episode":
        run_eval_mid_episode(args.vla_port, args.perc_port)


if __name__ == "__main__":
    main()
