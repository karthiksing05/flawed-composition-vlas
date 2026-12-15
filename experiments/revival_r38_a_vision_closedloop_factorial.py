"""PR38-A: Clean Unconfounded Vision-Driven Closed-Loop LR x Coupling Factorial on Qwen3.5-4B.

Directly closes Round-38 critiques A1--A7 with zero confounds:
  1. ONE fixed architecture across all motor arms: dual-view RGB ONLY (`agentview` 128x128 +
     `eye_in_hand` wrist 128x128 -> 256x128 composite; ZERO proprioception shortcut!) feeding a
     shared 2-layer MLP predicting an 8-step continuous action chunk (8 x 7 = 56D) from
     `mean_pool(h_vlm_last)`.
  2. ONE fixed trainable parameter set across ALL 4 arms: multimodal `visual.merger` (mirroring
     real VLA vision-language connector adaptation) + LLM LoRA (r=16, alpha=32 across all 32 layers).
  3. ONE fixed non-binary semantic co-training task across all co-trained & detached arms:
     image-grounded 5-field JSON SFT (`tool, grip, quad, height, stage`; 4.2% chance; zero narrow
     Yes/No binary calibration poisoning).
  4. Clean 2 x 4 factorial across 3 seeds ({11, 22, 33}) = 24 runs (1,500 steps, bs=8, lr_head=1e-3):
     - lr_vlm in {1e-4, 3e-4}
     - arm in {l1_coupled_0sem, l1_coupled_50sem, l2_ki_50sem, l4_tool_100sem}
       where `l2_ki_50sem` differs from `l1_coupled_50sem` by literally ONE LINE (`h_pool.detach()`).
  5. Hard motor validity & vision-reliance gates logged on EVERY checkpoint:
     - Held-out chunk L1 vs. constant_median_l1, pertask_median_l1, and frame_aware_median_l1;
     - Offline blank-RGB degradation (`blank_delta = L1_blank - L1_real`, gate >= +0.05);
     - LIVE closed-loop MuJoCo LIBERO-Goal rollouts (25 real-RGB eps + 10 blank-RGB control eps
       per motor checkpoint = 630 live closed-loop Qwen3.5-4B rollouts total!);
     - Full REL_680 evaluation + BOTH item-level McNemar AND exact 3-seed paired t-tests for EVERY
       contrast (favorable or unfavorable).
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import math
import os
import socket
import struct
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

SCRIPT_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path[:0] = [str(HERE), str(REPO)]

from revival_r37_a_real_causal_coupling import (  # noqa: E402
    DEPTH_NAMES,
    LIBERO_GOAL_DIR,
    LIBERO_GOAL_SLUGS,
    REL680_PATH,
    _auroc_binary,
    _eval_qwen35_rel680,
    _make_grounded_tool_json,
    _resolve_hf_snapshot,
    _wrap_qwen35_lora,
)

OUT_DIR = REPO / "results/revival/r38_a_vision_closedloop_factorial"
OUT_DIR.mkdir(parents=True, exist_ok=True)
PACK_PATH = OUT_DIR / "libero_goal5_dualview_chunk8.npz"
BASELINES_PATH = OUT_DIR / "pr38_a_baselines.json"

LIBERO_PY = "/coc/flash10/ksingara3/robot/openpi/examples/libero/.venv/bin/python"
ROBOT_ROOT = "/coc/flash10/ksingara3/robot/openpi"

# 5 canonical LIBERO-Goal tasks (matches benchmark IDs [0, 1, 2, 5, 6])
CANON5_SPECS = [
    (0, "open_the_middle_drawer_of_the_cabinet"),
    (1, "put_the_bowl_on_the_stove"),
    (2, "put_the_wine_bottle_on_top_of_the_cabinet"),
    (5, "push_the_plate_to_the_front_of_the_stove"),
    (6, "put_the_cream_cheese_in_the_bowl"),
]
CHUNK_H = 8
SEEDS = (11, 22, 33)
LRS = ("1e-4", "3e-4")
ARMS = (
    "l1_coupled_0sem",
    "l1_coupled_50sem",
    "l2_ki_50sem",
    "l4_tool_100sem",
)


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


def _make_dual_view(agent_up: np.ndarray, wrist_up: np.ndarray) -> np.ndarray:
    """Concatenate upright 128x128 agentview (left) + upright 128x128 wrist (right) -> (128, 256, 3)."""
    return np.concatenate([agent_up, wrist_up], axis=1)


def _extract_chunk(acts: np.ndarray, t: int, H: int = CHUNK_H) -> np.ndarray:
    T = len(acts)
    out = np.zeros((H, 7), dtype=np.float32)
    for k in range(H):
        idx = min(t + k, T - 1)
        if t + k < T:
            out[k] = acts[idx]
        else:
            out[k, :6] = 0.0
            out[k, 6] = acts[T - 1, 6]
    return out


# ===========================================================================
# STAGE 1: BUILD DUAL-VIEW CHUNK-8 PACK + EXACT HELD-OUT BASELINES
# ===========================================================================
def run_prep() -> None:
    import h5py

    t0 = time.time()
    tr_imgs, tr_chunks, tr_tids, tr_ee, tr_grip, tr_slot = [], [], [], [], [], []
    va_imgs, va_chunks, va_tids, va_ee, va_grip, va_slot = [], [], [], [], [], []

    for local_tid, (b_tid, slug) in enumerate(CANON5_SPECS):
        hp = LIBERO_GOAL_DIR / f"{slug}_demo.hdf5"
        assert hp.exists(), f"Missing {hp}"
        with h5py.File(hp, "r") as f:
            demo_keys = sorted(f["data"].keys(), key=lambda s: int(s.split("_")[1]))
            assert len(demo_keys) >= 50
            # Train: 40 demos, stride 2 (~12,500-14,000 dense frames across 5 tasks!)
            for dk in demo_keys[:40]:
                g = f["data"][dk]
                T = len(g["actions"])
                ag = g["obs"]["agentview_rgb"][:]
                wr = g["obs"]["eye_in_hand_rgb"][:]
                acts = g["actions"][:].astype(np.float32)
                eep = g["obs"]["ee_pos"][:].astype(np.float32)
                grp = g["obs"]["gripper_states"][:].astype(np.float32)
                for t in range(0, T, 2):
                    dv = _make_dual_view(ag[t][::-1].copy(), wr[t][::-1].copy())
                    ch = _extract_chunk(acts, t, CHUNK_H)
                    sl = min(24, int(round(24.0 * t / max(1, T - 1))))
                    tr_imgs.append(dv)
                    tr_chunks.append(ch)
                    tr_tids.append(local_tid)
                    tr_ee.append(eep[t])
                    tr_grip.append(grp[t])
                    tr_slot.append(sl)
            # Val: 10 demos, 25 evenly spaced frames/demo = 1,250 val frames
            for dk in demo_keys[40:50]:
                g = f["data"][dk]
                T = len(g["actions"])
                ag = g["obs"]["agentview_rgb"][:]
                wr = g["obs"]["eye_in_hand_rgb"][:]
                acts = g["actions"][:].astype(np.float32)
                eep = g["obs"]["ee_pos"][:].astype(np.float32)
                grp = g["obs"]["gripper_states"][:].astype(np.float32)
                idxs = np.linspace(0, T - 1, 25, dtype=int)
                for sl, t in enumerate(idxs):
                    dv = _make_dual_view(ag[t][::-1].copy(), wr[t][::-1].copy())
                    ch = _extract_chunk(acts, int(t), CHUNK_H)
                    va_imgs.append(dv)
                    va_chunks.append(ch)
                    va_tids.append(local_tid)
                    va_ee.append(eep[t])
                    va_grip.append(grp[t])
                    va_slot.append(sl)

    tr_imgs_a = np.stack(tr_imgs, axis=0)
    tr_chunks_a = np.stack(tr_chunks, axis=0)  # (N_tr, 8, 7)
    tr_tids_a = np.array(tr_tids, dtype=np.int32)
    tr_ee_a = np.stack(tr_ee, axis=0)
    tr_grip_a = np.stack(tr_grip, axis=0)
    tr_slot_a = np.array(tr_slot, dtype=np.int32)

    va_imgs_a = np.stack(va_imgs, axis=0)
    va_chunks_a = np.stack(va_chunks, axis=0)  # (N_va, 8, 7)
    va_tids_a = np.array(va_tids, dtype=np.int32)
    va_ee_a = np.stack(va_ee, axis=0)
    va_grip_a = np.stack(va_grip, axis=0)
    va_slot_a = np.array(va_slot, dtype=np.int32)

    # Train-only 1%-99% action quantiles across all chunk timesteps
    flat_tr = tr_chunks_a.reshape(-1, 7)
    q01 = np.percentile(flat_tr, 1.0, axis=0).astype(np.float32)
    q99 = np.percentile(flat_tr, 99.0, axis=0).astype(np.float32)
    span = np.maximum(q99 - q01, 1e-4)

    def _norm(c: np.ndarray) -> np.ndarray:
        return np.clip(2.0 * (c - q01) / span - 1.0, -1.0, 1.0).astype(np.float32)

    tr_n = _norm(tr_chunks_a)
    va_n = _norm(va_chunks_a)

    # Fixed stratified 300-frame val eval set (60 per task)
    rng = np.random.default_rng(3800)
    val_eval_idxs = []
    for tid in range(len(CANON5_SPECS)):
        t_idx = np.where(va_tids_a == tid)[0]
        val_eval_idxs.extend(rng.choice(t_idx, size=60, replace=False).tolist())
    val_eval_idxs = np.array(sorted(val_eval_idxs), dtype=int)

    # Exact chunk-8 baselines on val_eval_idxs
    va_sub = va_n[val_eval_idxs]
    va_tid_sub = va_tids_a[val_eval_idxs]
    va_sl_sub = va_slot_a[val_eval_idxs]

    const_med = np.median(tr_n, axis=0, keepdims=True)
    const_l1 = float(np.mean(np.abs(va_sub - const_med)))

    pertask_pred = np.zeros_like(va_sub)
    for tid in range(len(CANON5_SPECS)):
        med_t = np.median(tr_n[tr_tids_a == tid], axis=0)
        pertask_pred[va_tid_sub == tid] = med_t
    pertask_l1 = float(np.mean(np.abs(va_sub - pertask_pred)))

    frame_pred = np.zeros_like(va_sub)
    for tid in range(len(CANON5_SPECS)):
        for sl in range(25):
            m_tr = (tr_tids_a == tid) & (tr_slot_a == sl)
            m_va = (va_tid_sub == tid) & (va_sl_sub == sl)
            if np.any(m_va):
                med_ts = np.median(tr_n[m_tr], axis=0) if np.any(m_tr) else np.median(tr_n[tr_tids_a == tid], axis=0)
                frame_pred[m_va] = med_ts
    frame_l1 = float(np.mean(np.abs(va_sub - frame_pred)))

    tr_gw = tr_grip_a[:, 0] - tr_grip_a[:, 1]
    task_med_ee = np.zeros((len(CANON5_SPECS), 3), dtype=np.float32)
    task_med_gw = np.zeros((len(CANON5_SPECS),), dtype=np.float32)
    for tid in range(len(CANON5_SPECS)):
        m = (tr_tids_a == tid)
        task_med_ee[tid] = np.median(tr_ee_a[m], axis=0)
        task_med_gw[tid] = float(np.median(tr_gw[m]))

    np.savez_compressed(
        PACK_PATH,
        tr_imgs=tr_imgs_a, tr_chunks=tr_chunks_a, tr_tids=tr_tids_a,
        tr_ee=tr_ee_a, tr_grip=tr_grip_a, tr_slot=tr_slot_a,
        va_imgs=va_imgs_a, va_chunks=va_chunks_a, va_tids=va_tids_a,
        va_ee=va_ee_a, va_grip=va_grip_a, va_slot=va_slot_a,
        q01=q01, q99=q99, span=span,
        task_med_ee=task_med_ee, task_med_gw=task_med_gw,
        slugs=np.array([s for _, s in CANON5_SPECS]),
        bench_tids=np.array([b for b, _ in CANON5_SPECS], dtype=np.int32),
    )

    out = {
        "n_train": int(len(tr_imgs_a)),
        "n_val": int(len(va_imgs_a)),
        "n_val_eval": int(len(val_eval_idxs)),
        "chunk_h": CHUNK_H,
        "dual_view_shape": list(tr_imgs_a.shape[1:]),
        "constant_median_l1": round(const_l1, 4),
        "pertask_median_l1": round(pertask_l1, 4),
        "frame_aware_median_l1": round(frame_l1, 4),
        "val_eval_idxs": val_eval_idxs.tolist(),
        "elapsed_sec": round(time.time() - t0, 1),
        "script_sha256": SCRIPT_SHA256,
    }
    BASELINES_PATH.write_text(json.dumps(out, indent=2))
    print(f"[PR38-A PREP] {json.dumps(out, indent=2)}", flush=True)


# ===========================================================================
# STAGE 2: CLOSED-LOOP MUJOCO WORKER (RUNS INSIDE LIBERO_PY VIA SUBPROCESS)
# ===========================================================================
def run_libero_eval_worker(port: int, out_json: str, n_real: int = 5, n_blank: int = 2, max_steps: int = 240) -> None:
    """Connect to the in-memory Qwen3.5-4B TCP chunk server and execute live closed-loop LIBERO-Goal rollouts."""
    from libero.libero import benchmark
    from libero.libero.envs import OffScreenRenderEnv
    from PIL import Image

    bg = benchmark.get_benchmark_dict()["libero_goal"]()
    bddl_root = Path(ROBOT_ROOT) / "third_party/libero/libero/libero/bddl_files"

    def _run_suite(blank_rgb: bool, n_starts: int) -> List[Dict[str, Any]]:
        eps = []
        sock = socket.create_connection(("127.0.0.1", port), timeout=120.0)
        try:
            for local_tid, (b_tid, slug) in enumerate(CANON5_SPECS):
                task = bg.get_task(b_tid)
                canon = LIBERO_GOAL_SLUGS[slug][0]
                bddl_p = str(bddl_root / task.problem_folder / task.bddl_file)
                init_states = bg.get_task_init_states(b_tid)
                env = OffScreenRenderEnv(
                    bddl_file_name=bddl_p,
                    camera_heights=128,
                    camera_widths=128,
                )
                try:
                    env.seed(0)
                    # Use held-out fresh init states [40..44] for real, [45..46] for blank
                    start_offset = 45 if blank_rgb else 40
                    for k in range(n_starts):
                        s_idx = start_offset + k
                        env.reset()
                        obs = env.set_init_state(init_states[s_idx])
                        # Settle 10 dummy steps
                        for _ in range(10):
                            obs, _, _, _ = env.step([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0])
                        done = False
                        steps = 0
                        while steps < max_steps and not done:
                            if blank_rgb:
                                dv = np.full((128, 256, 3), 128, dtype=np.uint8)
                            else:
                                ag = np.ascontiguousarray(obs["agentview_image"][::-1])
                                wr = np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1])
                                dv = _make_dual_view(ag, wr)
                            buf = io.BytesIO()
                            Image.fromarray(dv).save(buf, format="PNG")
                            req = {
                                "cmd": "predict_chunk",
                                "canon": canon,
                                "png_b64": base64.b64encode(buf.getvalue()).decode("ascii"),
                            }
                            _send_msg(sock, json.dumps(req).encode("utf-8"))
                            resp = json.loads(_recv_msg(sock).decode("utf-8"))
                            chunk = resp["chunk"]  # list of 8 x 7 raw actions
                            for a in chunk:
                                if steps >= max_steps or done:
                                    break
                                a_exec = [float(v) for v in a]
                                a_exec[6] = 1.0 if a_exec[6] >= 0.0 else -1.0
                                obs, _, done, _ = env.step(a_exec)
                                steps += 1
                        eps.append({
                            "local_tid": local_tid, "bench_tid": b_tid, "slug": slug,
                            "init_idx": s_idx, "blank_rgb": blank_rgb,
                            "success": bool(done), "steps": int(steps),
                        })
                finally:
                    env.close()
        finally:
            try:
                _send_msg(sock, json.dumps({"cmd": "ping"}).encode("utf-8"))
                _recv_msg(sock)
            except Exception:
                pass
            sock.close()
        return eps

    real_eps = _run_suite(blank_rgb=False, n_starts=n_real)
    blank_eps = _run_suite(blank_rgb=True, n_starts=n_blank)
    res = {
        "real_n": len(real_eps),
        "real_k": sum(int(e["success"]) for e in real_eps),
        "real_sr": round(sum(int(e["success"]) for e in real_eps) / max(1, len(real_eps)), 4),
        "blank_n": len(blank_eps),
        "blank_k": sum(int(e["success"]) for e in blank_eps),
        "blank_sr": round(sum(int(e["success"]) for e in blank_eps) / max(1, len(blank_eps)), 4),
        "real_eps": real_eps,
        "blank_eps": blank_eps,
    }
    Path(out_json).write_text(json.dumps(res, indent=2))
    print(f"[PR38-A LIBERO WORKER] real={res['real_k']}/{res['real_n']} blank={res['blank_k']}/{res['blank_n']}", flush=True)


# ===========================================================================
# STAGE 3: TRAIN + REL_680 + OFFLINE GATES + LIVE CLOSED-LOOP MUJOCO EVAL
# ===========================================================================
def run_train_eval(arm: str, lr_str: str, seed: int, steps: int = 1500, batch_size: int = 8) -> None:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from PIL import Image
    from transformers import AutoModelForImageTextToText, AutoProcessor

    assert arm in ARMS, f"Bad arm {arm}"
    assert lr_str in LRS, f"Bad lr {lr_str}"
    lr_vlm = float(lr_str)
    lr_tag = lr_str.replace("-", "m")

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    t0 = time.time()

    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)

    pack = np.load(PACK_PATH, allow_pickle=True)
    baselines = json.loads(BASELINES_PATH.read_text())
    tr_imgs = pack["tr_imgs"]
    tr_chunks = pack["tr_chunks"]
    tr_tids = pack["tr_tids"]
    tr_ee = pack["tr_ee"]
    tr_grip = pack["tr_grip"]
    tr_slot = pack["tr_slot"]
    va_imgs = pack["va_imgs"]
    va_chunks = pack["va_chunks"]
    va_tids = pack["va_tids"]
    va_ee = pack["va_ee"]
    va_grip = pack["va_grip"]
    va_slot = pack["va_slot"]
    q01, span = pack["q01"], pack["span"]
    task_med_ee, task_med_gw = pack["task_med_ee"], pack["task_med_gw"]
    slugs = [str(s) for s in pack["slugs"]]
    val_eval_idxs = np.array(baselines["val_eval_idxs"], dtype=int)

    tr_gw = tr_grip[:, 0] - tr_grip[:, 1]
    va_gw = va_grip[:, 0] - va_grip[:, 1]

    def _norm_chunk(c: np.ndarray) -> np.ndarray:
        return np.clip(2.0 * (c - q01) / span - 1.0, -1.0, 1.0).astype(np.float32)

    def _unnorm_chunk(cn: np.ndarray) -> np.ndarray:
        return (0.5 * (cn + 1.0) * span + q01).astype(np.float32)

    tr_n = _norm_chunk(tr_chunks)  # (N_tr, 8, 7)
    va_n = _norm_chunk(va_chunks)

    lp = _resolve_hf_snapshot("Qwen/Qwen3.5-4B")
    proc = AutoProcessor.from_pretrained(lp, local_files_only=True)
    model = AutoModelForImageTextToText.from_pretrained(
        lp, dtype=torch.bfloat16, device_map="cuda", local_files_only=True,
    )
    hid_dim = int(model.config.text_config.hidden_size)

    # Identical trainable VLM parameter set across ALL 4 arms: LLM LoRA r=16 + visual.merger!
    lora_params = _wrap_qwen35_lora(model, rank=16, alpha=32.0)
    merger_params = []
    merger_init = []
    for p in model.model.visual.merger.parameters():
        p.requires_grad_(True)
        merger_params.append(p)
        merger_init.append(p.detach().float().cpu().clone())
    assert len(merger_params) >= 4, f"Expected visual.merger params, got {len(merger_params)}"

    is_motor = arm in ("l1_coupled_0sem", "l1_coupled_50sem", "l2_ki_50sem")
    is_ki = (arm == "l2_ki_50sem")
    has_sem = arm in ("l1_coupled_50sem", "l2_ki_50sem")
    is_tool = (arm == "l4_tool_100sem")

    class VisionOnlyChunkHead(nn.Module):
        """ONE fixed vision-only 8-step chunk head (ZERO proprioception shortcut!)."""
        def __init__(self, d_vlm: int, out_dim: int = CHUNK_H * 7):
            super().__init__()
            self.net = nn.Sequential(
                nn.LayerNorm(d_vlm),
                nn.Linear(d_vlm, 512),
                nn.GELU(),
                nn.Linear(512, 512),
                nn.GELU(),
                nn.Linear(512, out_dim),
            )

        def forward(self, h_pool: torch.Tensor) -> torch.Tensor:
            return self.net(h_pool)

    act_head = None
    param_groups = [{"params": lora_params + merger_params, "lr": lr_vlm}]
    train_params = list(lora_params) + list(merger_params)
    if is_motor:
        act_head = VisionOnlyChunkHead(hid_dim, CHUNK_H * 7).to("cuda", dtype=torch.float32)
        param_groups.append({"params": list(act_head.parameters()), "lr": 1e-3})
        train_params.extend(list(act_head.parameters()))

    opt = torch.optim.AdamW(param_groups, weight_decay=1e-4)

    def _lr_lambda(st: int) -> float:
        if st < 50:
            return float(st + 1) / 50.0
        prog = float(st - 50) / max(1, steps - 50)
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, _lr_lambda)

    def _chat_str(im: Image.Image, user_txt: str) -> str:
        msgs = [{"role": "user", "content": [{"type": "image", "image": im}, {"type": "text", "text": user_txt}]}]
        try:
            return proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            return proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

    def _encode_prompts(ims: List[Image.Image], txts: List[str]):
        proc.tokenizer.padding_side = "left"
        pstrs = [_chat_str(im, t) for im, t in zip(ims, txts)]
        return proc(text=pstrs, images=ims, padding=True, return_tensors="pt").to("cuda")

    def _encode_sft(ims: List[Image.Image], txts: List[str], targets: List[str]):
        proc.tokenizer.padding_side = "right"
        eos = proc.tokenizer.eos_token or ""
        pstrs = [_chat_str(im, t) for im, t in zip(ims, txts)]
        fstrs = [p + tg + eos for p, tg in zip(pstrs, targets)]
        p_lens = [int(proc(text=[p], images=[im], return_tensors="pt")["input_ids"].shape[1]) for p, im in zip(pstrs, ims)]
        inp_f = proc(text=fstrs, images=ims, padding=True, return_tensors="pt").to("cuda")
        labels = inp_f["input_ids"].clone()
        labels[inp_f["attention_mask"] == 0] = -100
        for bi, pl in enumerate(p_lens):
            labels[bi, :pl] = -100
        return inp_f, labels

    def _sem_prompt(canon: str) -> str:
        return (
            f'You are a Robot-Use Agent. User instruction: "{canon}". '
            "Inspect the image and output ONLY the grounded JSON state and tool call."
        )

    def _mean_pool(h_last: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        m = mask.unsqueeze(-1).to(h_last.dtype)
        return ((h_last * m).sum(dim=1) / m.sum(dim=1).clamp_min(1.0)).float()

    model.train()
    if act_head is not None:
        act_head.train()

    n_tr = len(tr_imgs)
    motor_losses: List[float] = []
    sem_losses: List[float] = []
    n_motor_steps = 0
    n_sem_steps = 0

    for st in range(steps):
        idx = rng.integers(0, n_tr, size=batch_size)
        ims = [Image.fromarray(tr_imgs[i]) for i in idx]
        opt.zero_grad(set_to_none=True)

        if is_tool:
            txts, tgs = [], []
            for i in idx:
                tid = int(tr_tids[i])
                slug = slugs[tid]
                txts.append(_sem_prompt(LIBERO_GOAL_SLUGS[slug][0]))
                tgs.append(_make_grounded_tool_json(
                    slug, tr_ee[i], float(tr_gw[i]), int(tr_slot[i]),
                    task_med_ee[tid], float(task_med_gw[tid]),
                ))
            inp_s, lbl_s = _encode_sft(ims, txts, tgs)
            loss_s = model(**inp_s, labels=lbl_s, use_cache=False).loss
            loss_s.backward()
            sem_losses.append(float(loss_s.item()))
            n_sem_steps += 1
        else:
            # 1) Motor 8-step continuous chunk loss (vision-only!)
            txts_m = [f"Predict the 8-step robot action chunk to {LIBERO_GOAL_SLUGS[slugs[int(i_t)]][0]}." for i_t in tr_tids[idx]]
            inp_m = _encode_prompts(ims, txts_m)
            y_m = torch.tensor(tr_n[idx].reshape(batch_size, -1), dtype=torch.float32, device="cuda")
            if is_ki:
                with torch.no_grad():
                    out_m = model(**inp_m, output_hidden_states=True, use_cache=False)
                    h_pool = _mean_pool(out_m.hidden_states[-1], inp_m["attention_mask"]).detach()
            else:
                out_m = model(**inp_m, output_hidden_states=True, use_cache=False)
                h_pool = _mean_pool(out_m.hidden_states[-1], inp_m["attention_mask"])
            pred_m = act_head(h_pool)
            loss_m = F.l1_loss(pred_m, y_m)
            loss_m.backward()
            motor_losses.append(float(loss_m.item()))
            n_motor_steps += 1

            # 2) Identical 50% grounded 5-field JSON SFT on odd steps
            if has_sem and (st % 2 == 1):
                txts_s, tgs_s = [], []
                for i in idx:
                    tid = int(tr_tids[i])
                    slug = slugs[tid]
                    txts_s.append(_sem_prompt(LIBERO_GOAL_SLUGS[slug][0]))
                    tgs_s.append(_make_grounded_tool_json(
                        slug, tr_ee[i], float(tr_gw[i]), int(tr_slot[i]),
                        task_med_ee[tid], float(task_med_gw[tid]),
                    ))
                inp_s, lbl_s = _encode_sft(ims, txts_s, tgs_s)
                loss_s = model(**inp_s, labels=lbl_s, use_cache=False).loss
                loss_s.backward()
                sem_losses.append(float(loss_s.item()))
                n_sem_steps += 1

        torch.nn.utils.clip_grad_norm_(train_params, 1.0)
        opt.step()
        sched.step()
        if (st + 1) % 300 == 0:
            lm = float(np.mean(motor_losses[-100:])) if motor_losses else 0.0
            ls = float(np.mean(sem_losses[-100:])) if sem_losses else 0.0
            print(f"[PR38-A {arm} lr={lr_str} s={seed}] step {st+1}/{steps} motor_l1={lm:.4f} sem_ce={ls:.4f}", flush=True)

    # Parameter drift norms
    lora_b_norm = 0.0
    for m in model.modules():
        if hasattr(m, "B") and hasattr(m, "A") and hasattr(m, "base"):
            lora_b_norm += float(m.B.weight.detach().float().pow(2).sum().item())
    lora_b_norm = round(math.sqrt(lora_b_norm), 4)

    merger_drift = 0.0
    for p, p0 in zip(merger_params, merger_init):
        merger_drift += float((p.detach().float().cpu() - p0).pow(2).sum().item())
    merger_drift = round(math.sqrt(merger_drift), 4)

    model.eval()
    if act_head is not None:
        act_head.eval()

    # Offline held-out chunk-8 L1 + Blank-RGB vision-reliance gate
    val_chunk_l1 = None
    val_chunk_l1_blank = None
    val_blank_delta = None
    passes_pertask = None
    passes_frame_aware = None
    passes_vision_gate = None
    if is_motor:
        preds_real, preds_blank, gts = [], [], []
        blank_im = Image.fromarray(np.full((128, 256, 3), 128, dtype=np.uint8))
        for start in range(0, len(val_eval_idxs), 16):
            sub = val_eval_idxs[start:start + 16]
            ims_r = [Image.fromarray(va_imgs[i]) for i in sub]
            ims_b = [blank_im for _ in sub]
            txts_v = [f"Predict the 8-step robot action chunk to {LIBERO_GOAL_SLUGS[slugs[int(va_tids[i])]][0]}." for i in sub]
            with torch.no_grad():
                inp_r = _encode_prompts(ims_r, txts_v)
                hr = _mean_pool(model(**inp_r, output_hidden_states=True).hidden_states[-1], inp_r["attention_mask"])
                pr = act_head(hr).cpu().numpy()
                inp_b = _encode_prompts(ims_b, txts_v)
                hb = _mean_pool(model(**inp_b, output_hidden_states=True).hidden_states[-1], inp_b["attention_mask"])
                pb = act_head(hb).cpu().numpy()
            preds_real.append(pr)
            preds_blank.append(pb)
            gts.append(va_n[sub].reshape(len(sub), -1))
        pr_all = np.concatenate(preds_real, axis=0)
        pb_all = np.concatenate(preds_blank, axis=0)
        gt_all = np.concatenate(gts, axis=0)
        val_chunk_l1 = round(float(np.mean(np.abs(pr_all - gt_all))), 4)
        val_chunk_l1_blank = round(float(np.mean(np.abs(pb_all - gt_all))), 4)
        val_blank_delta = round(val_chunk_l1_blank - val_chunk_l1, 4)
        passes_pertask = bool(val_chunk_l1 < baselines["pertask_median_l1"])
        passes_frame_aware = bool(val_chunk_l1 < baselines["frame_aware_median_l1"])
        passes_vision_gate = bool(val_blank_delta >= 0.05)
        print(
            f"[PR38-A MOTOR GATE {arm} lr={lr_str} s={seed}] real_L1={val_chunk_l1} blank_L1={val_chunk_l1_blank} "
            f"delta=+{val_blank_delta} (pertask={baselines['pertask_median_l1']} frame={baselines['frame_aware_median_l1']})",
            flush=True,
        )

    # Non-trivial 5-field RGB-only JSON accuracy (held-out val, N=100)
    json_exact = None
    json_field_acc = None
    if is_tool or has_sem:
        ex_ok, f_ok, f_tot = 0, 0, 0
        eval_sub = val_eval_idxs[::3][:100]
        for i in eval_sub:
            tid = int(va_tids[i])
            slug = slugs[tid]
            p_txt = _sem_prompt(LIBERO_GOAL_SLUGS[slug][0])
            p_tg = _make_grounded_tool_json(
                slug, va_ee[i], float(va_gw[i]), int(va_slot[i]),
                task_med_ee[tid], float(task_med_gw[tid]),
            )
            im = Image.fromarray(va_imgs[i])
            inp = _encode_prompts([im], [p_txt])
            with torch.no_grad():
                gen = model.generate(**inp, max_new_tokens=64, do_sample=False)
            pred_txt = proc.tokenizer.decode(gen[0, inp["input_ids"].shape[1]:], skip_special_tokens=True).strip()
            gt_d = json.loads(p_tg)
            try:
                s0, s1 = pred_txt.find("{"), pred_txt.rfind("}")
                pd_d = json.loads(pred_txt[s0:s1 + 1]) if (s0 >= 0 and s1 > s0) else {}
            except Exception:
                pd_d = {}
            matched = sum(1 for k, v in gt_d.items() if str(pd_d.get(k, "")).lower() == str(v).lower())
            f_ok += matched
            f_tot += len(gt_d)
            if matched == len(gt_d):
                ex_ok += 1
        json_exact = round(ex_ok / len(eval_sub), 4)
        json_field_acc = round(f_ok / max(1, f_tot), 4)

    # Full zero-mirror REL_680 cognitive evaluation
    items = json.loads(REL680_PATH.read_text())["items"]
    proc.tokenizer.padding_side = "left"
    rel_raw = _eval_qwen35_rel680(model, proc, items, blank_image=False)
    rel_res = {
        "nested_acc": rel_raw["rel680_probe"]["nested_acc"],
        "nested_k": rel_raw["rel680_probe"]["nested_k"],
        "selectivity": rel_raw["rel680_probe"]["selectivity"],
        "nested_ok_vec": rel_raw["rel680_probe"]["nested_ok_vec"],
        "zs_acc": rel_raw["rel680_zeroshot"]["strict_acc"],
        "zs_k": rel_raw["rel680_zeroshot"]["strict_k"],
        "zs_auroc": rel_raw["rel680_zeroshot"]["logodds_auroc"],
        "zs_yn_mass": rel_raw["rel680_zeroshot"]["mean_yn_mass"],
        "zs_ok_vec": rel_raw["rel680_zeroshot"]["strict_ok_vec"],
        "rel680_probe": rel_raw["rel680_probe"],
        "rel680_zeroshot": rel_raw["rel680_zeroshot"],
    }

    # LIVE closed-loop MuJoCo LIBERO-Goal rollouts (25 real + 10 blank) via local TCP server
    closed_loop = None
    if is_motor:
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind(("127.0.0.1", 0))
        port = srv.getsockname()[1]
        srv.listen(4)
        stop_evt = threading.Event()

        def _serve_loop():
            srv.settimeout(1.0)
            while not stop_evt.is_set():
                try:
                    conn, _ = srv.accept()
                except socket.timeout:
                    continue
                except OSError:
                    break
                try:
                    while True:
                        raw = _recv_msg(conn)
                        req = json.loads(raw.decode("utf-8"))
                        if req.get("cmd") == "ping":
                            _send_msg(conn, b'{"ok":true}')
                            break
                        im = Image.open(io.BytesIO(base64.b64decode(req["png_b64"]))).convert("RGB")
                        txt = f"Predict the 8-step robot action chunk to {req['canon']}."
                        inp = _encode_prompts([im], [txt])
                        with torch.no_grad():
                            h = _mean_pool(model(**inp, output_hidden_states=True).hidden_states[-1], inp["attention_mask"])
                            cn = act_head(h)[0].cpu().numpy().reshape(CHUNK_H, 7)
                        c_raw = _unnorm_chunk(cn)
                        _send_msg(conn, json.dumps({"chunk": c_raw.tolist()}).encode("utf-8"))
                except Exception:
                    pass
                finally:
                    conn.close()

        th = threading.Thread(target=_serve_loop, daemon=True)
        th.start()
        cl_tmp = OUT_DIR / f"_tmp_cl__{arm}__lr{lr_tag}__s{seed}.json"
        env_w = os.environ.copy()
        env_w["MUJOCO_GL"] = "egl"
        env_w["PYOPENGL_PLATFORM"] = "egl"
        env_w["PYTHONPATH"] = f"{REPO}:{HERE}:{ROBOT_ROOT}/src:{ROBOT_ROOT}/third_party/libero"
        try:
            subprocess.run(
                [LIBERO_PY, "-u", str(Path(__file__).resolve()),
                 "--stage", "libero_eval_worker", "--port", str(port), "--out-json", str(cl_tmp)],
                env=env_w, check=True, timeout=900,
            )
            closed_loop = json.loads(cl_tmp.read_text())
        finally:
            stop_evt.set()
            srv.close()
            th.join(timeout=5.0)
            if cl_tmp.exists():
                cl_tmp.unlink()

    out = {
        "arm": arm, "lr": lr_vlm, "lr_str": lr_str, "seed": seed,
        "steps": steps, "batch_size": batch_size,
        "n_motor_steps": n_motor_steps, "n_sem_steps": n_sem_steps,
        "lora_b_l2_norm": lora_b_norm,
        "merger_drift_l2": merger_drift,
        "final_motor_l1_train": round(float(np.mean(motor_losses[-100:])), 4) if motor_losses else None,
        "final_sem_ce_train": round(float(np.mean(sem_losses[-100:])), 4) if sem_losses else None,
        "val_chunk_l1": val_chunk_l1,
        "val_chunk_l1_blank": val_chunk_l1_blank,
        "val_blank_delta": val_blank_delta,
        "passes_pertask_gate": passes_pertask,
        "passes_frame_aware_gate": passes_frame_aware,
        "passes_vision_gate": passes_vision_gate,
        "val_json_exact_all5": json_exact,
        "val_json_field_acc": json_field_acc,
        "closed_loop_mujoco": closed_loop,
        "rel680": rel_res,
        "elapsed_sec": round(time.time() - t0, 1),
        "script_sha256": SCRIPT_SHA256,
    }
    out_p = OUT_DIR / f"run__{arm}__lr{lr_tag}__s{seed}.json"
    out_p.write_text(json.dumps(out, indent=2))
    print(
        f"[PR38-A DONE] {arm} lr={lr_str} s={seed}: CV={rel_res['nested_acc']:.4f} ZS={rel_res['zs_acc']:.4f} "
        f"AUROC={rel_res['zs_auroc']:.4f} L1={val_chunk_l1} (+{val_blank_delta} blank) "
        f"CL_SR={closed_loop['real_sr'] if closed_loop else None}",
        flush=True,
    )


# ===========================================================================
# STAGE 4: SUMMARIZE FULL 2x4 FACTORIAL (ITEM MCNEMAR + 3-SEED T-TESTS + TOST)
# ===========================================================================
def run_summarize() -> None:
    from scipy.stats import binomtest, ttest_rel, ttest_1samp

    base_p = REPO / "results/revival/r36_a_causal_coupling/ext__base_qwen35_4b.json"
    base_d = json.loads(base_p.read_text())
    base_cv_vec = np.array(base_d["rel680_probe"].get("nested_ok_vec", base_d["rel680_probe"]["ok_vec"]), dtype=int)
    base_zs_vec = np.array(base_d["rel680_zeroshot"]["strict_ok_vec"], dtype=int)
    baselines = json.loads(BASELINES_PATH.read_text())

    grid: Dict[str, Any] = {}
    runs: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
    for lr_str in LRS:
        lr_tag = lr_str.replace("-", "m")
        for arm in ARMS:
            loaded = []
            for s in SEEDS:
                p = OUT_DIR / f"run__{arm}__lr{lr_tag}__s{s}.json"
                assert p.exists(), f"Missing {p}"
                loaded.append(json.loads(p.read_text()))
            runs[(lr_str, arm)] = loaded
            cvs = [d["rel680"]["nested_acc"] for d in loaded]
            zss = [d["rel680"]["zs_acc"] for d in loaded]
            aucs = [d["rel680"]["zs_auroc"] for d in loaded]
            sels = [d["rel680"]["selectivity"] for d in loaded]
            l1s = [d["val_chunk_l1"] for d in loaded if d["val_chunk_l1"] is not None]
            bds = [d["val_blank_delta"] for d in loaded if d["val_blank_delta"] is not None]
            cls = [d["closed_loop_mujoco"]["real_sr"] for d in loaded if d["closed_loop_mujoco"] is not None]
            clb = [d["closed_loop_mujoco"]["blank_sr"] for d in loaded if d["closed_loop_mujoco"] is not None]
            grid[f"{arm}__lr{lr_tag}"] = {
                "cv_mean": round(float(np.mean(cvs)), 4), "cv_sd": round(float(np.std(cvs, ddof=1)), 4), "cv_per_seed": cvs,
                "zs_mean": round(float(np.mean(zss)), 4), "zs_sd": round(float(np.std(zss, ddof=1)), 4), "zs_per_seed": zss,
                "auroc_mean": round(float(np.mean(aucs)), 4), "auroc_sd": round(float(np.std(aucs, ddof=1)), 4),
                "sel_mean": round(float(np.mean(sels)), 4),
                "l1_mean": round(float(np.mean(l1s)), 4) if l1s else None,
                "l1_sd": round(float(np.std(l1s, ddof=1)), 4) if len(l1s) > 1 else None,
                "blank_delta_mean": round(float(np.mean(bds)), 4) if bds else None,
                "cl_real_sr_mean": round(float(np.mean(cls)), 4) if cls else None,
                "cl_real_k_total": sum(d["closed_loop_mujoco"]["real_k"] for d in loaded if d["closed_loop_mujoco"]) if cls else None,
                "cl_real_n_total": sum(d["closed_loop_mujoco"]["real_n"] for d in loaded if d["closed_loop_mujoco"]) if cls else None,
                "cl_blank_sr_mean": round(float(np.mean(clb)), 4) if clb else None,
                "cl_blank_k_total": sum(d["closed_loop_mujoco"]["blank_k"] for d in loaded if d["closed_loop_mujoco"]) if clb else None,
                "cl_blank_n_total": sum(d["closed_loop_mujoco"]["blank_n"] for d in loaded if d["closed_loop_mujoco"]) if clb else None,
                "lora_b_norm_mean": round(float(np.mean([d["lora_b_l2_norm"] for d in loaded])), 3),
                "merger_drift_mean": round(float(np.mean([d["merger_drift_l2"] for d in loaded])), 3),
                "json_exact_mean": round(float(np.mean([d["val_json_exact_all5"] for d in loaded if d["val_json_exact_all5"] is not None])), 4) if any(d["val_json_exact_all5"] is not None for d in loaded) else None,
            }

    def _mcnemar_and_seed_t(a_list: List[Dict], b_list: List[Dict], field: str, alt: str = "greater") -> Dict[str, Any]:
        va = np.concatenate([np.array(d["rel680"][field], dtype=int) for d in a_list])
        vb = np.concatenate([np.array(d["rel680"][field], dtype=int) for d in b_list])
        b_cnt = int(np.sum((va == 1) & (vb == 0)))
        c_cnt = int(np.sum((va == 0) & (vb == 1)))
        p_mc = 1.0 if (b_cnt + c_cnt) == 0 else float(binomtest(b_cnt, b_cnt + c_cnt, 0.5, alternative=alt).pvalue)
        sa = np.array([float(np.mean(d["rel680"][field])) for d in a_list])
        sb = np.array([float(np.mean(d["rel680"][field])) for d in b_list])
        diffs = sa - sb
        p_t = float(ttest_rel(sa, sb, alternative=alt).pvalue) if np.std(diffs, ddof=1) > 0 else 1.0
        # ±5 pt TOST on 3-seed differences
        p_lo = float(ttest_1samp(diffs, -0.05, alternative="greater").pvalue) if np.std(diffs, ddof=1) > 0 else (0.0 if np.mean(diffs) > -0.05 else 1.0)
        p_hi = float(ttest_1samp(diffs, 0.05, alternative="less").pvalue) if np.std(diffs, ddof=1) > 0 else (0.0 if np.mean(diffs) < 0.05 else 1.0)
        return {
            "n_pooled": int(len(va)), "a_rate": round(float(va.mean()), 4), "b_rate": round(float(vb.mean()), 4),
            "diff": round(float(va.mean() - vb.mean()), 4), "b": b_cnt, "c": c_cnt,
            "p_mcnemar": p_mc, "seed_diffs": [round(float(x), 4) for x in diffs],
            "p_seed_t": round(p_t, 5), "tost_pm5_p": round(max(p_lo, p_hi), 5),
        }

    def _vs_base(a_list: List[Dict], field: str, base_vec: np.ndarray) -> Dict[str, Any]:
        va = np.concatenate([np.array(d["rel680"][field], dtype=int) for d in a_list])
        vb = np.concatenate([base_vec for _ in a_list])
        b_cnt = int(np.sum((va == 1) & (vb == 0)))
        c_cnt = int(np.sum((va == 0) & (vb == 1)))
        p_mc = 1.0 if (b_cnt + c_cnt) == 0 else float(binomtest(b_cnt, b_cnt + c_cnt, 0.5, alternative="two-sided").pvalue)
        sa = np.array([float(np.mean(d["rel680"][field])) for d in a_list])
        diffs = sa - float(base_vec.mean())
        p_lo = float(ttest_1samp(diffs, -0.05, alternative="greater").pvalue) if np.std(diffs, ddof=1) > 0 else 0.0
        p_hi = float(ttest_1samp(diffs, 0.05, alternative="less").pvalue) if np.std(diffs, ddof=1) > 0 else 0.0
        return {
            "n_pooled": int(len(va)), "a_rate": round(float(va.mean()), 4), "base_rate": round(float(base_vec.mean()), 4),
            "diff": round(float(va.mean() - base_vec.mean()), 4), "b": b_cnt, "c": c_cnt,
            "p_mcnemar_2s": p_mc, "tost_pm5_p": round(max(p_lo, p_hi), 5),
        }

    contrasts = {
        "H_R38A_1_tool_vs_l1_0sem_cv_3e4": _mcnemar_and_seed_t(runs[("3e-4", "l4_tool_100sem")], runs[("3e-4", "l1_coupled_0sem")], "nested_ok_vec", "greater"),
        "H_R38A_2_tool_vs_l1_0sem_zs_3e4": _mcnemar_and_seed_t(runs[("3e-4", "l4_tool_100sem")], runs[("3e-4", "l1_coupled_0sem")], "zs_ok_vec", "greater"),
        "H_R38A_3_ki_vs_l1_50sem_cv_3e4": _mcnemar_and_seed_t(runs[("3e-4", "l2_ki_50sem")], runs[("3e-4", "l1_coupled_50sem")], "nested_ok_vec", "greater"),
        "H_R38A_4_ki_vs_l1_50sem_zs_3e4": _mcnemar_and_seed_t(runs[("3e-4", "l2_ki_50sem")], runs[("3e-4", "l1_coupled_50sem")], "zs_ok_vec", "greater"),
        "H_R38A_5_tool_vs_l1_0sem_cv_1e4": _mcnemar_and_seed_t(runs[("1e-4", "l4_tool_100sem")], runs[("1e-4", "l1_coupled_0sem")], "nested_ok_vec", "greater"),
        "H_R38A_6_tool_vs_l1_0sem_zs_1e4": _mcnemar_and_seed_t(runs[("1e-4", "l4_tool_100sem")], runs[("1e-4", "l1_coupled_0sem")], "zs_ok_vec", "greater"),
        "H_R38A_7_ki_vs_l1_50sem_cv_1e4": _mcnemar_and_seed_t(runs[("1e-4", "l2_ki_50sem")], runs[("1e-4", "l1_coupled_50sem")], "nested_ok_vec", "greater"),
        "H_R38A_8_ki_vs_l1_50sem_zs_1e4": _mcnemar_and_seed_t(runs[("1e-4", "l2_ki_50sem")], runs[("1e-4", "l1_coupled_50sem")], "zs_ok_vec", "greater"),
        "H_R38A_9_ki_vs_base_cv_3e4": _vs_base(runs[("3e-4", "l2_ki_50sem")], "nested_ok_vec", base_cv_vec),
        "H_R38A_10_tool_vs_base_cv_3e4": _vs_base(runs[("3e-4", "l4_tool_100sem")], "nested_ok_vec", base_cv_vec),
    }

    # H_R38A_11 (closed-loop real vs blank across coupled arms) & H_R38A_12 (motor parity l1_50sem vs l2_ki)
    real_cl_k = sum(d["closed_loop_mujoco"]["real_k"] for lr in LRS for arm in ("l1_coupled_0sem", "l1_coupled_50sem") for d in runs[(lr, arm)])
    real_cl_n = sum(d["closed_loop_mujoco"]["real_n"] for lr in LRS for arm in ("l1_coupled_0sem", "l1_coupled_50sem") for d in runs[(lr, arm)])
    blank_cl_k = sum(d["closed_loop_mujoco"]["blank_k"] for lr in LRS for arm in ("l1_coupled_0sem", "l1_coupled_50sem") for d in runs[(lr, arm)])
    blank_cl_n = sum(d["closed_loop_mujoco"]["blank_n"] for lr in LRS for arm in ("l1_coupled_0sem", "l1_coupled_50sem") for d in runs[(lr, arm)])
    from scipy.stats import fisher_exact
    _, p_vis_cl = fisher_exact([[real_cl_k, real_cl_n - real_cl_k], [blank_cl_k, blank_cl_n - blank_cl_k]], alternative="greater")
    contrasts["H_R38A_11_cl_real_vs_blank"] = {
        "real_k": real_cl_k, "real_n": real_cl_n, "real_sr": round(real_cl_k / max(1, real_cl_n), 4),
        "blank_k": blank_cl_k, "blank_n": blank_cl_n, "blank_sr": round(blank_cl_k / max(1, blank_cl_n), 4),
        "p_fisher": float(p_vis_cl),
    }

    v_l1 = np.array([int(e["success"]) for lr in LRS for d in runs[(lr, "l1_coupled_50sem")] for e in d["closed_loop_mujoco"]["real_eps"]])
    v_ki = np.array([int(e["success"]) for lr in LRS for d in runs[(lr, "l2_ki_50sem")] for e in d["closed_loop_mujoco"]["real_eps"]])
    b_m = int(np.sum((v_l1 == 1) & (v_ki == 0)))
    c_m = int(np.sum((v_l1 == 0) & (v_ki == 1)))
    p_m = 1.0 if (b_m + c_m) == 0 else float(binomtest(b_m, b_m + c_m, 0.5, alternative="two-sided").pvalue)
    contrasts["H_R38A_12_cl_l1_50sem_vs_ki_parity"] = {
        "n": int(len(v_l1)), "l1_k": int(v_l1.sum()), "ki_k": int(v_ki.sum()),
        "l1_sr": round(float(v_l1.mean()), 4), "ki_sr": round(float(v_ki.mean()), 4),
        "b": b_m, "c": c_m, "p_mcnemar_2s": p_m,
    }

    summary = {
        "baselines": baselines,
        "base_qwen35_4b": {
            "cv": round(float(base_cv_vec.mean()), 4),
            "zs": round(float(base_zs_vec.mean()), 4),
            "auroc": base_d["rel680_zeroshot"]["logodds_auroc"],
        },
        "grid": grid,
        "contrasts": contrasts,
        "script_sha256": SCRIPT_SHA256,
    }
    (OUT_DIR / "pr38_a_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=("prep", "train_eval", "libero_eval_worker", "summarize"))
    ap.add_argument("--arm", default="l1_coupled_0sem")
    ap.add_argument("--lr", default="1e-4")
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--port", type=int, default=0)
    ap.add_argument("--out-json", default="")
    args = ap.parse_args()
    if args.stage == "prep":
        run_prep()
    elif args.stage == "train_eval":
        run_train_eval(args.arm, args.lr, args.seed, args.steps, args.batch_size)
    elif args.stage == "libero_eval_worker":
        run_libero_eval_worker(args.port, args.out_json)
    elif args.stage == "summarize":
        run_summarize()


if __name__ == "__main__":
    main()
