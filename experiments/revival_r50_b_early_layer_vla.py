#!/usr/bin/env python3
"""PR50-B: VLA-Side Best-of-Both-Worlds — Frozen-Connector Early-Layer (L8) vs. Deep-Layer (L32) VLA (Family 67, m=4).

Directly tests whether tapping the motor action head at early geometry-preserving layer L8
(`out_m.hidden_states[8]`) instead of final language layer L32 (`out_m.hidden_states[-1]`) inside a
frozen-connector Qwen3.5-4B VLA simultaneously:
  1. Preserves or improves live closed-loop vision-only manipulation SR (comparing directly against
     PR39-A's 0%-JSON L32 twin [72.0%] and PR41-B's 100%-JSON L32 twin [74.7%]), AND
  2. Architecturally insulates upper reasoning layers L9-L32 from ALL motor gradients, preserving
     REL-680 zero-shot Yes/No accuracy and Y/N format mass even at 0% JSON co-training (where L32
     dropped Y/N mass to 63.0%).

Exact parity with PR39-A & PR41-B:
  - Dual-view RGB only (zero proprioception shortcut), 8-step action chunks, 1,500 motor steps,
    batch size 8, LoRA rank 16, strictly frozen visual.merger, lr = 3e-4, seeds {11, 22, 33}.
  - 2 arms x 3 seeds = 6 models x 35 live real + 14 live blank MuJoCo rollouts = 210 live real + 84 blank eps.
    * `l1_0sem_frozen_l8`:   Frozen visual.merger, L8 motor tap, 1,500 motor steps + 0 JSON steps
    * `l1_100sem_frozen_l8`: Frozen visual.merger, L8 motor tap, 1,500 motor steps + 1,500 JSON steps

Preregistered Family 67 (m=4):
  H-R50B-1: Closed-loop live SR (105 eps): l1_100sem_frozen_l8 vs PR41-B l1_coupled_100sem_frozen (L32)
  H-R50B-2: Closed-loop live SR (105 eps): l1_0sem_frozen_l8 vs PR39-A l1_coupled_0sem_frozen (L32)
  H-R50B-3: REL-680 ZS (2,040 item-by-seed & 3-seed t): l1_0sem_frozen_l8 vs PR39-A l1_coupled_0sem_frozen (L32)
  H-R50B-4: REL-680 ZS (2,040 item-by-seed & 3-seed t): l1_100sem_frozen_l8 vs PR41-B l1_coupled_100sem_frozen (L32)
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
from scipy import stats

SCRIPT_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path[:0] = [str(HERE), str(REPO)]

from revival_r37_a_real_causal_coupling import (  # noqa: E402
    LIBERO_GOAL_SLUGS,
    REL680_PATH,
    _eval_qwen35_rel680,
    _make_grounded_tool_json,
    _resolve_hf_snapshot,
    _wrap_qwen35_lora,
)
from revival_r38_a_vision_closedloop_factorial import (  # noqa: E402
    BASELINES_PATH,
    CHUNK_H,
    LIBERO_PY,
    PACK_PATH,
    _recv_msg,
    _send_msg,
)
from revival_r39_a_frozen_merger_and_faithful_ki import OUT_DIR as PR39A_DIR  # noqa: E402
from revival_r41_b_jsondose_matched import (  # noqa: E402
    OUT_DIR as PR41B_DIR,
    _exact_mcnemar_1s,
    _paired_t_and_tost,
)

OUT_DIR = REPO / "results" / "revival" / "r50_b_early_layer_vla"
OUT_DIR.mkdir(parents=True, exist_ok=True)

SEEDS = (11, 22, 33)
LR_STR = "3e-4"
ARMS = ("l1_0sem_frozen_l8", "l1_100sem_frozen_l8")
TAP_LAYER_IDX = 8  # Early geometry-preserving L8 (vs -1 = L32 in PR39-A/PR41-B)


def _holm(pvals: List[float]) -> List[float]:
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    adj = [1.0] * m
    prev = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, max(prev, (m - rank) * float(pvals[idx])))
        adj[idx] = val
        prev = val
    return adj


def run_train_eval(arm: str, seed: int, batch_size: int = 8) -> None:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from PIL import Image
    from transformers import AutoModelForImageTextToText, AutoProcessor

    assert arm in ARMS, f"Bad arm {arm}"
    out_p = OUT_DIR / f"run__{arm}__lr3em4__s{seed}.json"
    if out_p.exists():
        print(f"[PR50-B] Skip existing {out_p}", flush=True)
        return

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    t0 = time.time()

    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)

    pack = np.load(PACK_PATH, allow_pickle=True)
    baselines = json.loads(BASELINES_PATH.read_text())
    tr_imgs, tr_chunks, tr_tids = pack["tr_imgs"], pack["tr_chunks"], pack["tr_tids"]
    tr_ee, tr_grip, tr_slot = pack["tr_ee"], pack["tr_grip"], pack["tr_slot"]
    va_imgs, va_chunks, va_tids = pack["va_imgs"], pack["va_chunks"], pack["va_tids"]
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

    # STRICTLY FROZEN visual.merger (exact parity with PR39-A & PR41-B)
    lora_params = _wrap_qwen35_lora(model, rank=16, alpha=32.0)
    for p in model.model.visual.parameters():
        p.requires_grad_(False)
    for p in model.model.visual.merger.parameters():
        assert not p.requires_grad

    use_sem = (arm == "l1_100sem_frozen_l8")
    steps = 1500
    lr_vlm = float(LR_STR)

    class VisionOnlyChunkHead(nn.Module):
        def __init__(self, d_vlm: int, out_dim: int = CHUNK_H * 7):
            super().__init__()
            self.net = nn.Sequential(
                nn.LayerNorm(d_vlm), nn.Linear(d_vlm, 512), nn.GELU(),
                nn.Linear(512, 512), nn.GELU(), nn.Linear(512, out_dim),
            )

        def forward(self, h_pool: torch.Tensor) -> torch.Tensor:
            return self.net(h_pool)

    act_head = VisionOnlyChunkHead(hid_dim, CHUNK_H * 7).to("cuda", dtype=torch.float32)
    param_groups = [
        {"params": list(lora_params), "lr": lr_vlm},
        {"params": list(act_head.parameters()), "lr": 1e-3},
    ]
    train_params = list(lora_params) + list(act_head.parameters())
    opt = torch.optim.AdamW(param_groups, weight_decay=1e-4)

    def _lr_lambda(st: int) -> float:
        w = 50
        if st < w:
            return float(st + 1) / float(w)
        prog = float(st - w) / max(1, steps - w)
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
        return proc(text=[_chat_str(im, t) for im, t in zip(ims, txts)], images=ims, padding=True, return_tensors="pt").to("cuda")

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

    def _mean_pool(h_layer: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        m = mask.unsqueeze(-1).to(h_layer.dtype)
        return ((h_layer * m).sum(dim=1) / m.sum(dim=1).clamp_min(1.0)).float()

    model.train()
    act_head.train()
    n_tr = len(tr_imgs)
    motor_losses, sem_losses = [], []
    n_motor_steps, n_sem_steps = 0, 0

    for st in range(steps):
        idx = rng.integers(0, n_tr, size=batch_size)
        ims = [Image.fromarray(tr_imgs[i]) for i in idx]
        opt.zero_grad(set_to_none=True)

        txts_m = [f"Predict the 8-step robot action chunk to {LIBERO_GOAL_SLUGS[slugs[int(i_t)]][0]}." for i_t in tr_tids[idx]]
        inp_m = _encode_prompts(ims, txts_m)
        y_m = torch.tensor(tr_n[idx].reshape(batch_size, -1), dtype=torch.float32, device="cuda")
        out_m = model(**inp_m, output_hidden_states=True, use_cache=False)
        # KEY ARCHITECTURAL CHANGE: Tap early geometry-preserving L8 (insulating L9-L32 from motor gradients!)
        pred_m = act_head(_mean_pool(out_m.hidden_states[TAP_LAYER_IDX], inp_m["attention_mask"]))
        loss_m = F.l1_loss(pred_m, y_m)
        loss_m.backward()
        motor_losses.append(float(loss_m.item()))
        n_motor_steps += 1

        if use_sem:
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
        if (st + 1) % 250 == 0:
            lm = float(np.mean(motor_losses[-100:]))
            ls = float(np.mean(sem_losses[-100:])) if sem_losses else 0.0
            print(f"[PR50-B {arm} s={seed}] step {st+1}/{steps} motor={lm:.4f} sem={ls:.4f}", flush=True)

    # Verify upper-layer LoRA drift norm (for 0sem_L8, layers 9..32 should have EXACTLY 0.0 drift!)
    lower_norm_sq, upper_norm_sq = 0.0, 0.0
    for name, m in model.named_modules():
        if hasattr(m, "B") and hasattr(m, "A") and hasattr(m, "base"):
            val = float(m.B.weight.detach().float().pow(2).sum().item())
            # Qwen3.5 text layers are named *.layers.{idx}.*
            import re
            mm = re.search(r"layers\.(\d+)\.", name)
            if mm and int(mm.group(1)) >= TAP_LAYER_IDX:
                upper_norm_sq += val
            else:
                lower_norm_sq += val

    model.eval()
    act_head.eval()

    def _predict_batch(ims_b: List[Image.Image], txts_b: List[str]) -> np.ndarray:
        inp_v = _encode_prompts(ims_b, txts_b)
        with torch.no_grad():
            out_v = model(**inp_v, output_hidden_states=True, use_cache=False)
            p = act_head(_mean_pool(out_v.hidden_states[TAP_LAYER_IDX], inp_v["attention_mask"]))
        return p.cpu().numpy()

    preds_r, preds_b, gts = [], [], []
    blank_im = Image.fromarray(np.full((128, 256, 3), 128, dtype=np.uint8))
    for start in range(0, len(val_eval_idxs), 16):
        sub = val_eval_idxs[start:start + 16]
        ims_r = [Image.fromarray(va_imgs[i]) for i in sub]
        txts_v = [f"Predict the 8-step robot action chunk to {LIBERO_GOAL_SLUGS[slugs[int(va_tids[i])]][0]}." for i in sub]
        preds_r.append(_predict_batch(ims_r, txts_v))
        preds_b.append(_predict_batch([blank_im] * len(sub), txts_v))
        gts.append(va_n[sub].reshape(len(sub), -1))
    pr, pb, gt = np.concatenate(preds_r), np.concatenate(preds_b), np.concatenate(gts)
    val_chunk_l1 = round(float(np.mean(np.abs(pr - gt))), 4)
    val_chunk_l1_blank = round(float(np.mean(np.abs(pb - gt))), 4)
    val_blank_delta = round(val_chunk_l1_blank - val_chunk_l1, 4)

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
    }
    print(f"[PR50-B REL] {arm} s={seed}: CV={rel['nested_acc']:.4f} ZS={rel['zs_strict_acc']:.4f} AUROC={rel['zs_auroc']:.4f} YN={rel['zs_yn_mass']:.4f} upper_lora={math.sqrt(upper_norm_sq):.4f}", flush=True)

    # Closed-loop vision-only MuJoCo evaluation (exact PR39-A/PR41-B worker!)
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
                    _send_msg(conn, json.dumps({"chunk": _unnorm_chunk(pred_n).tolist()}).encode("utf-8"))

    th = threading.Thread(target=_serve_loop, daemon=True)
    th.start()
    cl_tmp = OUT_DIR / f"_cl_{arm}_s{seed}.json"
    env_w = os.environ.copy()
    env_w["MUJOCO_GL"] = "egl"
    env_w["PYOPENGL_PLATFORM"] = "egl"
    env_w["PYTHONPATH"] = f"{REPO}:{HERE}:/coc/flash10/ksingara3/robot/openpi/src:/coc/flash10/ksingara3/robot/openpi/third_party/libero"
    try:
        subprocess.run(
            [str(LIBERO_PY), "-u", str(HERE / "revival_r39_a_frozen_merger_and_faithful_ki.py"),
             "--stage", "libero_worker", "--port", str(port), "--out-json", str(cl_tmp),
             "--n-real", "5", "--n-blank", "2", "--max-steps", "240"],
            check=True, env=env_w,
        )
        cl_res = json.loads(cl_tmp.read_text())
    finally:
        stop_flag.set()
        srv.close()
        th.join(timeout=5.0)
        if cl_tmp.exists():
            cl_tmp.unlink()
    print(f"[PR50-B CL] {arm} s={seed}: real={cl_res['real_k']}/{cl_res['real_n']} blank={cl_res['blank_k']}/{cl_res['blank_n']}", flush=True)

    rec = {
        "arm": arm, "lr": LR_STR, "seed": seed, "tap_layer": TAP_LAYER_IDX,
        "steps": steps, "batch_size": batch_size, "visual_merger_frozen": True,
        "n_motor_steps": n_motor_steps, "n_sem_steps": n_sem_steps,
        "lower_lora_b_norm": round(math.sqrt(lower_norm_sq), 4),
        "upper_lora_b_norm": round(math.sqrt(upper_norm_sq), 4),
        "val_chunk_l1": val_chunk_l1, "val_chunk_l1_blank": val_chunk_l1_blank, "val_blank_delta": val_blank_delta,
        "rel680": rel, "closed_loop": cl_res,
        "elapsed_sec": round(time.time() - t0, 1), "script_sha256": SCRIPT_SHA256,
    }
    tmp = out_p.with_suffix(f".tmp.{os.getpid()}.json")
    tmp.write_text(json.dumps(rec, indent=2))
    os.replace(tmp, out_p)
    print(f"[PR50-B SAVED] {out_p} ({rec['elapsed_sec']}s)", flush=True)


def run_summarize() -> None:
    def _load(d: Path, arm: str):
        return [json.loads((d / f"run__{arm}__lr3em4__s{s}.json").read_text()) for s in SEEDS]

    r_l8_0 = _load(OUT_DIR, "l1_0sem_frozen_l8")
    r_l8_100 = _load(OUT_DIR, "l1_100sem_frozen_l8")
    r_l32_0 = _load(PR39A_DIR, "l1_coupled_0sem_frozen")
    r_l32_100 = _load(PR41B_DIR, "l1_coupled_100sem_frozen")

    def _cl(r: Dict[str, Any]) -> Dict[str, Any]:
        return r.get("closed_loop") or r["closed_loop_mujoco"]

    def _agg(runs):
        k = sum(int(_cl(r)["real_k"]) for r in runs)
        n = sum(int(_cl(r)["real_n"]) for r in runs)
        bk = sum(int(_cl(r)["blank_k"]) for r in runs)
        bn = sum(int(_cl(r)["blank_n"]) for r in runs)
        return {
            "cl_real_k": k, "cl_real_n": n, "cl_real_sr": round(k / max(1, n), 4),
            "cl_blank_k": bk, "cl_blank_n": bn,
            "val_l1": round(float(np.mean([r["val_chunk_l1"] for r in runs])), 4),
            "cv": round(float(np.mean([r["rel680"]["nested_acc"] for r in runs])), 4),
            "zs": round(float(np.mean([r["rel680"]["zs_strict_acc"] for r in runs])), 4),
            "auroc": round(float(np.mean([r["rel680"]["zs_auroc"] for r in runs])), 4),
            "yn_mass": round(float(np.mean([r["rel680"]["zs_yn_mass"] for r in runs])), 4),
            "upper_lora_norm": round(float(np.mean([r.get("upper_lora_b_norm", -1.0) for r in runs])), 4),
        }

    def _fisher_cl(ra, rb):
        ka = sum(int(_cl(r)["real_k"]) for r in ra)
        na = sum(int(_cl(r)["real_n"]) for r in ra)
        kb = sum(int(_cl(r)["real_k"]) for r in rb)
        nb = sum(int(_cl(r)["real_n"]) for r in rb)
        _, p = stats.fisher_exact([[kb, nb - kb], [ka, na - ka]])
        return {"a_sr": round(ka / na, 4), "b_sr": round(kb / nb, 4), "diff": round(kb / nb - ka / na, 4), "p_2sided": float(p)}

    def _cmp_zs(ra, rb):
        va = [int(x) for r in ra for x in r["rel680"]["zs_ok_vec"]]
        vb = [int(x) for r in rb for x in r["rel680"]["zs_ok_vec"]]
        sa = [float(r["rel680"]["zs_strict_acc"]) for r in ra]
        sb = [float(r["rel680"]["zs_strict_acc"]) for r in rb]
        return {**_exact_mcnemar_1s(va, vb), "seed_t": _paired_t_and_tost(sa, sb)}

    f67 = {
        "H_R50B_1_cl_l8_100_vs_l32_100": _fisher_cl(r_l32_100, r_l8_100),
        "H_R50B_2_cl_l8_0_vs_l32_0": _fisher_cl(r_l32_0, r_l8_0),
        "H_R50B_3_zs_l8_0_vs_l32_0": _cmp_zs(r_l32_0, r_l8_0),
        "H_R50B_4_zs_l8_100_vs_l32_100": _cmp_zs(r_l32_100, r_l8_100),
    }
    raw_ps = [
        f67["H_R50B_1_cl_l8_100_vs_l32_100"]["p_2sided"],
        f67["H_R50B_2_cl_l8_0_vs_l32_0"]["p_2sided"],
        f67["H_R50B_3_zs_l8_0_vs_l32_0"]["p_2s"],
        f67["H_R50B_4_zs_l8_100_vs_l32_100"]["p_2s"],
    ]
    for (k, v), hp in zip(f67.items(), _holm(raw_ps)):
        v["p_holm_family"] = round(float(hp), 6)

    out = {
        "experiment": "PR50-B_early_layer_l8_vla",
        "script_sha256": SCRIPT_SHA256,
        "arms": {
            "l1_0sem_frozen_l8": _agg(r_l8_0),
            "l1_100sem_frozen_l8": _agg(r_l8_100),
            "ref_l1_0sem_frozen_l32": _agg(r_l32_0),
            "ref_l1_100sem_frozen_l32": _agg(r_l32_100),
        },
        "family_67_tests": f67,
    }
    (OUT_DIR / "pr50_b_summary.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["run", "summarize"])
    ap.add_argument("--arm", default="l1_100sem_frozen_l8")
    ap.add_argument("--seed", type=int, default=11)
    args = ap.parse_args()
    if args.stage == "run":
        run_train_eval(args.arm, args.seed)
    else:
        run_summarize()
