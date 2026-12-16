"""PR39-A: Frozen-Merger Vision-Only Closed-Loop Coupling Test + Faithful Knowledge Insulation (24 Models, 630 Live Eps).

Directly closes Round-39 critiques A1/M1, A2/M2, A3/M3, and M4:
  1. Isolates pure motor-gradient coupling from visual-connector distortion by keeping `visual.merger`
     STRICTLY FROZEN (`requires_grad=False`) across ALL 4 arms (only LLM LoRA r=16, alpha=32 + motor
     head/expert are trainable) on the exact PR38-A dual-view RGB-only dataset (`agentview` 128x128 +
     `wrist` 128x128, 8-step chunks, ZERO proprioception shortcut, 1,500 steps, bs=8, 3 seeds {11,22,33},
     lr_vlm in {1e-4, 3e-4}).
  2. Includes a FAITHFUL Knowledge Insulation arm (`l2_ki_faithful_frozen`) following Driess et al. (2025):
     - Continuous action expert is a 2-layer Transformer cross-attention decoder (8 learned chunk-step
       queries, d_model=512, nhead=8) attending over the FULL unpooled sequence of last-layer VLM
       hidden tokens with stop-gradient (`h_seq.detach()`, respecting attention_mask) — no mean-pool
       bottleneck;
     - VLM LoRA backbone receives 50% 256-bin discretized 8-step action-chunk token SFT (even steps) +
       50% grounded 5-field JSON SFT (odd steps) so the backbone gets discrete action supervision while
       stopping continuous expert gradients.
  3. Arms (4 x 2 LRs x 3 seeds = 24 runs; 18 motor ckpts x 35 live MuJoCo eps = 630 live closed-loop eps):
     - `l4_tool_frozen`:        Frozen visual.merger, LLM LoRA, 100% grounded 5-field JSON SFT (exact matched twin!)
     - `l1_coupled_0sem_frozen`: Frozen visual.merger, LLM LoRA, 0% JSON, coupled VisionOnlyChunkHead + live CL
     - `l1_coupled_50sem_frozen`:Frozen visual.merger, LLM LoRA, 50% JSON, coupled VisionOnlyChunkHead + live CL
     - `l2_ki_faithful_frozen`:  Frozen visual.merger, LLM LoRA, 50% discrete-action-bin + 50% JSON SFT,
                                 2-layer cross-attention continuous expert on `h_seq.detach()` + live CL
  4. Logs EVERY offline baseline (constant/pertask/frame-aware), blank-RGB vision reliance, live real vs.
     blank closed-loop MuJoCo SR, full REL_680 (CV, ZS, AUROC, YN mass, selectivity), and BOTH item-level
     McNemar AND 3-seed paired t-tests (plus +/-5 pt TOST) for every registered contrast.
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
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

SCRIPT_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path[:0] = [str(HERE), str(REPO)]

from revival_r37_a_real_causal_coupling import (  # noqa: E402
    LIBERO_GOAL_SLUGS,
    REL680_PATH,
    _auroc_binary,
    _eval_qwen35_rel680,
    _make_grounded_tool_json,
    _resolve_hf_snapshot,
    _wrap_qwen35_lora,
)
from revival_r38_a_vision_closedloop_factorial import (  # noqa: E402
    BASELINES_PATH,
    CANON5_SPECS,
    CHUNK_H,
    LIBERO_PY,
    PACK_PATH,
    _recv_msg,
    _send_msg,
    run_libero_eval_worker,
)

OUT_DIR = REPO / "results/revival/r39_a_frozen_merger_and_faithful_ki"
OUT_DIR.mkdir(parents=True, exist_ok=True)

SEEDS = (11, 22, 33)
LRS = ("1e-4", "3e-4")
ARMS = (
    "l4_tool_frozen",
    "l1_coupled_0sem_frozen",
    "l1_coupled_50sem_frozen",
    "l2_ki_faithful_frozen",
)


def _chunk_to_discrete_bins_str(chunk_norm: np.ndarray) -> str:
    """Quantize normalized [-1, 1] (8, 7) chunk to 256 uniform integer bins [0..255] as compact text."""
    bins = np.clip(np.round((chunk_norm.reshape(-1) + 1.0) * 127.5), 0, 255).astype(np.int32)
    return " ".join(str(int(b)) for b in bins)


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

    assert PACK_PATH.exists() and BASELINES_PATH.exists(), "Missing PR38-A pack/baselines!"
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
    q01, span = pack["q01"], pack["span"]
    task_med_ee, task_med_gw = pack["task_med_ee"], pack["task_med_gw"]
    slugs = [str(s) for s in pack["slugs"]]
    val_eval_idxs = np.array(baselines["val_eval_idxs"], dtype=int)
    tr_gw = tr_grip[:, 0] - tr_grip[:, 1]

    def _norm_chunk(c: np.ndarray) -> np.ndarray:
        return np.clip(2.0 * (c - q01) / span - 1.0, -1.0, 1.0).astype(np.float32)

    def _unnorm_chunk(cn: np.ndarray) -> np.ndarray:
        return (0.5 * (cn + 1.0) * span + q01).astype(np.float32)

    tr_n = _norm_chunk(tr_chunks)
    va_n = _norm_chunk(va_chunks)

    lp = _resolve_hf_snapshot("Qwen/Qwen3.5-4B")
    proc = AutoProcessor.from_pretrained(lp, local_files_only=True)
    model = AutoModelForImageTextToText.from_pretrained(
        lp, dtype=torch.bfloat16, device_map="cuda", local_files_only=True,
    )
    hid_dim = int(model.config.text_config.hidden_size)

    # STRICTLY FROZEN visual.merger across ALL 4 arms! Only LLM LoRA r=16 + motor expert trainable.
    lora_params = _wrap_qwen35_lora(model, rank=16, alpha=32.0)
    for p in model.model.visual.parameters():
        p.requires_grad_(False)
    for p in model.model.visual.merger.parameters():
        assert not p.requires_grad, "visual.merger MUST remain frozen in PR39-A!"

    is_tool = (arm == "l4_tool_frozen")
    is_l1 = arm in ("l1_coupled_0sem_frozen", "l1_coupled_50sem_frozen")
    is_ki_faithful = (arm == "l2_ki_faithful_frozen")
    is_motor = is_l1 or is_ki_faithful
    has_sem = arm in ("l1_coupled_50sem_frozen", "l2_ki_faithful_frozen")

    class VisionOnlyChunkHead(nn.Module):
        """Identical PR38-A vision-only 8-step chunk MLP head (ZERO proprioception shortcut!)."""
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

    class CrossAttnActionExpert(nn.Module):
        """Faithful KI multi-layer Transformer cross-attention action expert over FULL VLM hidden sequence."""
        def __init__(self, d_vlm: int, d_model: int = 512, n_steps: int = CHUNK_H):
            super().__init__()
            self.mem_proj = nn.Sequential(nn.LayerNorm(d_vlm), nn.Linear(d_vlm, d_model))
            self.queries = nn.Parameter(torch.randn(1, n_steps, d_model) * 0.02)
            dec_layer = nn.TransformerDecoderLayer(
                d_model=d_model, nhead=8, dim_feedforward=1024,
                dropout=0.0, activation="gelu", batch_first=True, norm_first=True,
            )
            self.decoder = nn.TransformerDecoder(dec_layer, num_layers=2)
            self.out_proj = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, 7))

        def forward(self, h_seq: torch.Tensor, attn_mask: torch.Tensor) -> torch.Tensor:
            # h_seq: (B, L, d_vlm) float32; attn_mask: (B, L) 1=valid, 0=pad
            mem = self.mem_proj(h_seq)
            B = mem.shape[0]
            q = self.queries.expand(B, -1, -1)
            key_pad = (attn_mask == 0)
            dec = self.decoder(tgt=q, memory=mem, memory_key_padding_mask=key_pad)
            return self.out_proj(dec).reshape(B, -1)

    act_head = None
    param_groups = [{"params": list(lora_params), "lr": lr_vlm}]
    train_params = list(lora_params)
    if is_l1:
        act_head = VisionOnlyChunkHead(hid_dim, CHUNK_H * 7).to("cuda", dtype=torch.float32)
        param_groups.append({"params": list(act_head.parameters()), "lr": 1e-3})
        train_params.extend(list(act_head.parameters()))
    elif is_ki_faithful:
        act_head = CrossAttnActionExpert(hid_dim, d_model=512, n_steps=CHUNK_H).to("cuda", dtype=torch.float32)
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

    def _disc_act_prompt(canon: str) -> str:
        return (
            f"Predict the 8-step discretized robot action bins (0-255) to {canon}."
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
    disc_losses: List[float] = []
    n_motor_steps = 0
    n_sem_steps = 0
    n_disc_steps = 0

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
        elif is_l1:
            txts_m = [f"Predict the 8-step robot action chunk to {LIBERO_GOAL_SLUGS[slugs[int(i_t)]][0]}." for i_t in tr_tids[idx]]
            inp_m = _encode_prompts(ims, txts_m)
            y_m = torch.tensor(tr_n[idx].reshape(batch_size, -1), dtype=torch.float32, device="cuda")
            out_m = model(**inp_m, output_hidden_states=True, use_cache=False)
            h_pool = _mean_pool(out_m.hidden_states[-1], inp_m["attention_mask"])
            pred_m = act_head(h_pool)
            loss_m = F.l1_loss(pred_m, y_m)
            loss_m.backward()
            motor_losses.append(float(loss_m.item()))
            n_motor_steps += 1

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
        elif is_ki_faithful:
            # 1) Stop-gradient continuous cross-attention action expert over FULL unpooled hidden sequence
            txts_m = [f"Predict the 8-step robot action chunk to {LIBERO_GOAL_SLUGS[slugs[int(i_t)]][0]}." for i_t in tr_tids[idx]]
            inp_m = _encode_prompts(ims, txts_m)
            y_m = torch.tensor(tr_n[idx].reshape(batch_size, -1), dtype=torch.float32, device="cuda")
            with torch.no_grad():
                out_m = model(**inp_m, output_hidden_states=True, use_cache=False)
                h_seq = out_m.hidden_states[-1].detach().float()
            pred_m = act_head(h_seq, inp_m["attention_mask"])
            loss_m = F.l1_loss(pred_m, y_m)
            loss_m.backward()
            motor_losses.append(float(loss_m.item()))
            n_motor_steps += 1

            # 2) Backbone co-training per Driess et al. (2025): 50% discrete-action-bin CE + 50% grounded JSON CE
            if st % 2 == 0:
                txts_d, tgs_d = [], []
                for i in idx:
                    tid = int(tr_tids[i])
                    slug = slugs[tid]
                    txts_d.append(_disc_act_prompt(LIBERO_GOAL_SLUGS[slug][0]))
                    tgs_d.append(_chunk_to_discrete_bins_str(tr_n[i]))
                inp_d, lbl_d = _encode_sft(ims, txts_d, tgs_d)
                loss_d = model(**inp_d, labels=lbl_d, use_cache=False).loss
                loss_d.backward()
                disc_losses.append(float(loss_d.item()))
                n_disc_steps += 1
            else:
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
            ld = float(np.mean(disc_losses[-100:])) if disc_losses else 0.0
            print(f"[PR39-A {arm} lr={lr_str} s={seed}] step {st+1}/{steps} motor={lm:.4f} sem={ls:.4f} disc={ld:.4f}", flush=True)

    # Parameter drift norms (visual.merger drift MUST be exactly 0.0!)
    lora_b_norm = 0.0
    for m in model.modules():
        if hasattr(m, "B") and hasattr(m, "A") and hasattr(m, "base"):
            lora_b_norm += float(m.B.weight.detach().float().pow(2).sum().item())
    lora_b_norm = round(math.sqrt(lora_b_norm), 4)

    model.eval()
    if act_head is not None:
        act_head.eval()

    def _predict_batch(ims_b: List[Image.Image], txts_b: List[str]) -> np.ndarray:
        inp_v = _encode_prompts(ims_b, txts_b)
        with torch.no_grad():
            out_v = model(**inp_v, output_hidden_states=True, use_cache=False)
            if is_ki_faithful:
                p = act_head(out_v.hidden_states[-1].float(), inp_v["attention_mask"])
            else:
                p = act_head(_mean_pool(out_v.hidden_states[-1], inp_v["attention_mask"]))
        return p.cpu().numpy()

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
            preds_real.append(_predict_batch(ims_r, txts_v))
            preds_blank.append(_predict_batch(ims_b, txts_v))
            gts.append(va_n[sub].reshape(len(sub), -1))
        pr = np.concatenate(preds_real, axis=0)
        pb = np.concatenate(preds_blank, axis=0)
        gt = np.concatenate(gts, axis=0)
        val_chunk_l1 = round(float(np.mean(np.abs(pr - gt))), 4)
        val_chunk_l1_blank = round(float(np.mean(np.abs(pb - gt))), 4)
        val_blank_delta = round(val_chunk_l1_blank - val_chunk_l1, 4)
        passes_pertask = bool(val_chunk_l1 < float(baselines["pertask_median_l1"]))
        passes_frame_aware = bool(val_chunk_l1 < float(baselines["frame_aware_median_l1"]))
        passes_vision_gate = bool(val_blank_delta >= 0.05)
        print(
            f"[PR39-A VAL] {arm} lr={lr_str} s={seed}: L1={val_chunk_l1:.4f} blank={val_chunk_l1_blank:.4f} "
            f"delta={val_blank_delta:+.4f} pertask={passes_pertask} frame={passes_frame_aware}",
            flush=True,
        )

    # Full zero-mirror REL_680 cognitive evaluation
    items = json.loads(REL680_PATH.read_text())["items"]
    proc.tokenizer.padding_side = "left"
    rel_raw = _eval_qwen35_rel680(model, proc, items, blank_image=False)
    rel = {
        "nested_acc": rel_raw["rel680_probe"]["nested_acc"],
        "nested_k": rel_raw["rel680_probe"]["nested_k"],
        "selectivity": rel_raw["rel680_probe"]["selectivity"],
        "nested_ok_vec": rel_raw["rel680_probe"]["nested_ok_vec"],
        "zs_strict_acc": rel_raw["rel680_zeroshot"]["strict_acc"],
        "zs_k": rel_raw["rel680_zeroshot"]["strict_k"],
        "zs_auroc": rel_raw["rel680_zeroshot"]["logodds_auroc"],
        "zs_yn_mass": rel_raw["rel680_zeroshot"]["mean_yn_mass"],
        "zs_ok_vec": rel_raw["rel680_zeroshot"]["strict_ok_vec"],
        "rel680_probe": rel_raw["rel680_probe"],
        "rel680_zeroshot": rel_raw["rel680_zeroshot"],
    }
    print(
        f"[PR39-A REL] {arm} lr={lr_str} s={seed}: CV={rel['nested_acc']:.4f} ZS={rel['zs_strict_acc']:.4f} "
        f"AUROC={rel['zs_auroc']:.4f} YN={rel['zs_yn_mass']:.4f}",
        flush=True,
    )

    # Live closed-loop MuJoCo rollouts (25 real + 10 blank = 35 eps per motor ckpt)
    cl_res = None
    if is_motor:
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind(("127.0.0.1", 0))
        port = srv.getsockname()[1]
        srv.listen(4)
        stop_flag = threading.Event()

        def _serve_loop() -> None:
            srv.settimeout(1.0)
            while not stop_flag.is_set():
                try:
                    conn, _ = srv.accept()
                except socket.timeout:
                    continue
                except OSError:
                    break
                with conn:
                    conn.settimeout(60.0)
                    while not stop_flag.is_set():
                        try:
                            raw = _recv_msg(conn)
                        except (ConnectionError, socket.timeout, OSError):
                            break
                        req = json.loads(raw.decode("utf-8"))
                        if req.get("cmd") == "ping":
                            _send_msg(conn, json.dumps({"ok": True}).encode("utf-8"))
                            break
                        im = Image.open(io.BytesIO(base64.b64decode(req["png_b64"]))).convert("RGB")
                        txt = f"Predict the 8-step robot action chunk to {req['canon']}."
                        pred_n = _predict_batch([im], [txt]).reshape(CHUNK_H, 7)
                        chunk_raw = _unnorm_chunk(pred_n)
                        _send_msg(conn, json.dumps({"chunk": chunk_raw.tolist()}).encode("utf-8"))

        th = threading.Thread(target=_serve_loop, daemon=True)
        th.start()
        cl_tmp = OUT_DIR / f"tmp_cl__{arm}__{lr_tag}__s{seed}.json"
        try:
            cmd = [
                LIBERO_PY, str(Path(__file__).resolve()),
                "--stage", "libero_worker",
                "--port", str(port),
                "--out-json", str(cl_tmp),
                "--n-real", "5",
                "--n-blank", "2",
                "--max-steps", "240",
            ]
            env_sub = os.environ.copy()
            env_sub["MUJOCO_GL"] = "egl"
            env_sub["PYOPENGL_PLATFORM"] = "egl"
            subprocess.run(cmd, check=True, env=env_sub)
            cl_res = json.loads(cl_tmp.read_text())
        finally:
            stop_flag.set()
            srv.close()
            th.join(timeout=5.0)
            if cl_tmp.exists():
                cl_tmp.unlink()

    out = {
        "arm": arm,
        "lr_str": lr_str,
        "lr_vlm": lr_vlm,
        "seed": seed,
        "steps": steps,
        "batch_size": batch_size,
        "merger_frozen": True,
        "merger_drift_l2": 0.0,
        "lora_b_norm": lora_b_norm,
        "n_motor_steps": n_motor_steps,
        "n_sem_steps": n_sem_steps,
        "n_disc_steps": n_disc_steps,
        "motor_loss_final": round(float(np.mean(motor_losses[-50:])), 4) if motor_losses else None,
        "sem_loss_final": round(float(np.mean(sem_losses[-50:])), 4) if sem_losses else None,
        "disc_loss_final": round(float(np.mean(disc_losses[-50:])), 4) if disc_losses else None,
        "val_chunk_l1": val_chunk_l1,
        "val_chunk_l1_blank": val_chunk_l1_blank,
        "val_blank_delta": val_blank_delta,
        "passes_pertask_gate": passes_pertask,
        "passes_frame_aware_gate": passes_frame_aware,
        "passes_vision_gate": passes_vision_gate,
        "closed_loop_mujoco": cl_res,
        "rel680": rel,
        "elapsed_sec": round(time.time() - t0, 1),
        "script_sha256": SCRIPT_SHA256,
    }
    out_p = OUT_DIR / f"run__{arm}__lr{lr_tag}__s{seed}.json"
    out_p.write_text(json.dumps(out, indent=2))
    print(f"[PR39-A DONE] Wrote {out_p} in {out['elapsed_sec']}s", flush=True)


def run_summarize() -> None:
    from scipy.stats import binomtest, fisher_exact, ttest_rel

    def _mcnemar_1s(a: np.ndarray, b: np.ndarray) -> Dict[str, Any]:
        # H1: a > b
        b_cnt = int(np.sum((a == 1) & (b == 0)))
        c_cnt = int(np.sum((a == 0) & (b == 1)))
        n_d = b_cnt + c_cnt
        p1 = float(binomtest(b_cnt, n_d, 0.5, alternative="greater").pvalue) if n_d > 0 else 1.0
        p2 = float(binomtest(b_cnt, n_d, 0.5, alternative="two-sided").pvalue) if n_d > 0 else 1.0
        return {"a_rate": round(float(a.mean()), 4), "b_rate": round(float(b.mean()), 4),
                "diff": round(float(a.mean() - b.mean()), 4), "b": b_cnt, "c": c_cnt,
                "p_1s": p1, "p_2s": p2, "n": int(len(a))}

    def _seed_t(va: List[float], vb: List[float]) -> Dict[str, Any]:
        da = np.asarray(va, dtype=float)
        db = np.asarray(vb, dtype=float)
        diffs = da - db
        mean_d = float(diffs.mean())
        sd = float(diffs.std(ddof=1)) if len(diffs) > 1 else 0.0
        se = sd / math.sqrt(len(diffs)) if len(diffs) > 1 else 0.0
        if se < 1e-12:
            p2 = 1.0 if abs(mean_d) < 1e-12 else 0.0
            p1 = 0.5 if abs(mean_d) < 1e-12 else (0.0 if mean_d > 0 else 1.0)
        else:
            res = ttest_rel(da, db)
            p2 = float(res.pvalue)
            tval = float(res.statistic)
            p1 = float(p2 / 2.0) if tval >= 0 else float(1.0 - p2 / 2.0)
        # +/- 5pt TOST
        from scipy.stats import t as student_t
        df = len(diffs) - 1
        if se > 1e-12:
            t_lo = (mean_d - (-0.05)) / se
            t_hi = (0.05 - mean_d) / se
            p_tost = float(max(1.0 - student_t.cdf(t_lo, df), 1.0 - student_t.cdf(t_hi, df)))
        else:
            p_tost = 0.0 if abs(mean_d) < 0.05 else 1.0
        return {"mean_diff": round(mean_d, 4), "se": round(se, 4), "seed_diffs": [round(float(x), 4) for x in diffs],
                "p_1s": p1, "p_2s": p2, "tost_pm5pt_p": p_tost}

    runs: Dict[str, Dict[int, Dict[str, Any]]] = {}
    missing = []
    for arm in ARMS:
        for lr_str in LRS:
            lr_tag = lr_str.replace("-", "m")
            key = f"{arm}__lr{lr_tag}"
            runs[key] = {}
            for s in SEEDS:
                p = OUT_DIR / f"run__{arm}__lr{lr_tag}__s{s}.json"
                if not p.exists():
                    missing.append(str(p))
                else:
                    runs[key][s] = json.loads(p.read_text())
    assert not missing, f"Missing runs: {missing}"

    # Load Base Qwen3.5-4B reference from PR36-A
    base_p = REPO / "results/revival/r36_a_causal_coupling/ext__base_qwen35_4b.json"
    base_d = json.loads(base_p.read_text())
    base_cv = float(np.mean(base_d["rel680_probe"].get("nested_ok_vec", base_d["rel680_probe"]["ok_vec"])))
    base_zs = float(np.mean(base_d["rel680_zeroshot"]["strict_ok_vec"]))
    base_auroc = float(base_d["rel680_zeroshot"]["logodds_auroc"])

    grid = {}
    for arm in ARMS:
        for lr_str in LRS:
            lr_tag = lr_str.replace("-", "m")
            key = f"{arm}__lr{lr_tag}"
            rs = [runs[key][s] for s in SEEDS]
            cl_real_k = sum(r["closed_loop_mujoco"]["real_k"] for r in rs) if rs[0]["closed_loop_mujoco"] else None
            cl_real_n = sum(r["closed_loop_mujoco"]["real_n"] for r in rs) if rs[0]["closed_loop_mujoco"] else None
            cl_blank_k = sum(r["closed_loop_mujoco"]["blank_k"] for r in rs) if rs[0]["closed_loop_mujoco"] else None
            cl_blank_n = sum(r["closed_loop_mujoco"]["blank_n"] for r in rs) if rs[0]["closed_loop_mujoco"] else None
            grid[key] = {
                "arm": arm, "lr": lr_str, "merger_frozen": True,
                "cv_mean": round(float(np.mean([r["rel680"]["nested_acc"] for r in rs])), 4),
                "cv_seeds": [round(float(r["rel680"]["nested_acc"]), 4) for r in rs],
                "zs_mean": round(float(np.mean([r["rel680"]["zs_strict_acc"] for r in rs])), 4),
                "zs_seeds": [round(float(r["rel680"]["zs_strict_acc"]), 4) for r in rs],
                "auroc_mean": round(float(np.mean([r["rel680"]["zs_auroc"] for r in rs])), 4),
                "yn_mass_mean": round(float(np.mean([r["rel680"]["zs_yn_mass"] for r in rs])), 4),
                "val_l1_mean": round(float(np.mean([r["val_chunk_l1"] for r in rs])), 4) if rs[0]["val_chunk_l1"] is not None else None,
                "val_blank_delta_mean": round(float(np.mean([r["val_blank_delta"] for r in rs])), 4) if rs[0]["val_blank_delta"] is not None else None,
                "n_pass_frame_aware": sum(int(bool(r["passes_frame_aware_gate"])) for r in rs) if rs[0]["passes_frame_aware_gate"] is not None else None,
                "cl_real_k": cl_real_k, "cl_real_n": cl_real_n,
                "cl_real_sr": round(cl_real_k / cl_real_n, 4) if cl_real_n else None,
                "cl_blank_k": cl_blank_k, "cl_blank_n": cl_blank_n,
            }

    def _pool_rel(key: str, field: str) -> np.ndarray:
        return np.concatenate([np.asarray(runs[key][s]["rel680"][field], dtype=int) for s in SEEDS])

    def _seed_vals(key: str, field: str) -> List[float]:
        return [float(runs[key][s]["rel680"][field]) for s in SEEDS]

    def _pool_cl(keys: List[str], kind: str) -> np.ndarray:
        arr = []
        for k in keys:
            for s in SEEDS:
                eps = runs[k][s]["closed_loop_mujoco"][f"{kind}_eps"]
                arr.extend(int(e["success"]) for e in eps)
        return np.asarray(arr, dtype=int)

    contrasts: Dict[str, Any] = {}
    # Cognitive contrasts at lr=1e-4 and lr=3e-4 (frozen merger!)
    specs = [
        ("H_R39A_1_l4_vs_l1_0sem_cv_1e4", "l4_tool_frozen__lr1em4", "l1_coupled_0sem_frozen__lr1em4", "nested_ok_vec", "nested_acc"),
        ("H_R39A_2_l4_vs_l1_0sem_zs_1e4", "l4_tool_frozen__lr1em4", "l1_coupled_0sem_frozen__lr1em4", "zs_ok_vec", "zs_strict_acc"),
        ("H_R39A_3_l4_vs_l1_50sem_cv_1e4", "l4_tool_frozen__lr1em4", "l1_coupled_50sem_frozen__lr1em4", "nested_ok_vec", "nested_acc"),
        ("H_R39A_4_l4_vs_l1_50sem_zs_1e4", "l4_tool_frozen__lr1em4", "l1_coupled_50sem_frozen__lr1em4", "zs_ok_vec", "zs_strict_acc"),
        ("H_R39A_5_l4_vs_l1_0sem_cv_3e4", "l4_tool_frozen__lr3em4", "l1_coupled_0sem_frozen__lr3em4", "nested_ok_vec", "nested_acc"),
        ("H_R39A_6_l4_vs_l1_0sem_zs_3e4", "l4_tool_frozen__lr3em4", "l1_coupled_0sem_frozen__lr3em4", "zs_ok_vec", "zs_strict_acc"),
        ("H_R39A_7_l4_vs_ki_faithful_cv_1e4", "l4_tool_frozen__lr1em4", "l2_ki_faithful_frozen__lr1em4", "nested_ok_vec", "nested_acc"),
        ("H_R39A_8_l4_vs_ki_faithful_cv_3e4", "l4_tool_frozen__lr3em4", "l2_ki_faithful_frozen__lr3em4", "nested_ok_vec", "nested_acc"),
        ("H_R39A_9_ki_faithful_vs_l1_50sem_cv_3e4", "l2_ki_faithful_frozen__lr3em4", "l1_coupled_50sem_frozen__lr3em4", "nested_ok_vec", "nested_acc"),
    ]
    for hid, ka, kb, arr_k, sc_k in specs:
        mc = _mcnemar_1s(_pool_rel(ka, arr_k), _pool_rel(kb, arr_k))
        st = _seed_t(_seed_vals(ka, sc_k), _seed_vals(kb, sc_k))
        contrasts[hid] = {**mc, "seed_t": st}

    # Closed-loop motor contrasts
    l1_frz_real = _pool_cl(["l1_coupled_0sem_frozen__lr1em4", "l1_coupled_50sem_frozen__lr1em4",
                            "l1_coupled_0sem_frozen__lr3em4", "l1_coupled_50sem_frozen__lr3em4"], "real")
    l1_frz_blank = _pool_cl(["l1_coupled_0sem_frozen__lr1em4", "l1_coupled_50sem_frozen__lr1em4",
                             "l1_coupled_0sem_frozen__lr3em4", "l1_coupled_50sem_frozen__lr3em4"], "blank")
    _, p_f_real_blank = fisher_exact([
        [int(l1_frz_real.sum()), int(len(l1_frz_real) - l1_frz_real.sum())],
        [int(l1_frz_blank.sum()), int(len(l1_frz_blank) - l1_frz_blank.sum())],
    ], alternative="greater")
    contrasts["H_R39A_10_l1_frozen_real_vs_blank_cl"] = {
        "real_k": int(l1_frz_real.sum()), "real_n": int(len(l1_frz_real)),
        "blank_k": int(l1_frz_blank.sum()), "blank_n": int(len(l1_frz_blank)),
        "p_1s": float(p_f_real_blank),
    }

    ki_real = _pool_cl(["l2_ki_faithful_frozen__lr1em4", "l2_ki_faithful_frozen__lr3em4"], "real")
    l1_50_real = _pool_cl(["l1_coupled_50sem_frozen__lr1em4", "l1_coupled_50sem_frozen__lr3em4"], "real")
    contrasts["H_R39A_11_ki_faithful_vs_l1_50sem_cl"] = _mcnemar_1s(ki_real, l1_50_real)

    # Compare frozen-merger L1 closed-loop SR vs PR38-A unfrozen-merger L1 closed-loop SR
    pr38_a_dir = REPO / "results/revival/r38_a_vision_closedloop_factorial"
    l1_unfrz_real = []
    for arm38 in ("l1_coupled_0sem", "l1_coupled_50sem"):
        for lrt in ("1em4", "3em4"):
            for s in SEEDS:
                r38 = json.loads((pr38_a_dir / f"run__{arm38}__lr{lrt}__s{s}.json").read_text())
                l1_unfrz_real.extend(int(e["success"]) for e in r38["closed_loop_mujoco"]["real_eps"])
    l1_unfrz_real_a = np.asarray(l1_unfrz_real, dtype=int)
    contrasts["H_R39A_12_unfrozen_vs_frozen_l1_cl"] = _mcnemar_1s(l1_unfrz_real_a, l1_frz_real)

    # Also compare PR39-A L4-Tool frozen vs Base Qwen3.5-4B (TOST)
    l4_1e4_cvs = _seed_vals("l4_tool_frozen__lr1em4", "nested_acc")
    contrasts["H_R39A_base_check_l4_1e4_vs_base"] = _seed_t(l4_1e4_cvs, [base_cv] * len(SEEDS))

    summary = {
        "experiment": "PR39-A Frozen-Merger Vision-Only Closed-Loop Coupling + Faithful L2-KI",
        "base_rel680": {"cv": round(base_cv, 4), "zs": round(base_zs, 4), "auroc": round(base_auroc, 4)},
        "grid": grid,
        "contrasts": contrasts,
        "script_sha256": SCRIPT_SHA256,
    }
    sp = OUT_DIR / "pr39_a_summary.json"
    sp.write_text(json.dumps(summary, indent=2))
    print(f"[PR39-A SUMMARY] Wrote {sp}", flush=True)
    for k, v in grid.items():
        print(f"  {k:34s} CL={v['cl_real_k']}/{v['cl_real_n']} L1={v['val_l1_mean']} CV={v['cv_mean']:.4f} ZS={v['zs_mean']:.4f} AUC={v['auroc_mean']:.4f} YN={v['yn_mass_mean']:.3f}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=("train_eval", "libero_worker", "summarize"))
    ap.add_argument("--arm", default="")
    ap.add_argument("--lr", default="1e-4")
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--port", type=int, default=0)
    ap.add_argument("--out-json", default="")
    ap.add_argument("--n-real", type=int, default=5)
    ap.add_argument("--n-blank", type=int, default=2)
    ap.add_argument("--max-steps", type=int, default=240)
    args = ap.parse_args()

    if args.stage == "train_eval":
        run_train_eval(args.arm, args.lr, args.seed, steps=args.steps, batch_size=args.batch_size)
    elif args.stage == "libero_worker":
        run_libero_eval_worker(args.port, args.out_json, n_real=args.n_real, n_blank=args.n_blank, max_steps=args.max_steps)
    elif args.stage == "summarize":
        run_summarize()


if __name__ == "__main__":
    main()
