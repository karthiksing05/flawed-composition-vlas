"""PR41-B: Exact JSON-Dose-Matched Frozen-Connector Coupling Control (12 Models, 210 Live Eps).

Directly resolves the JSON-dose confound in PR39-A where L4-Tool trained on 1,500 JSON steps
while L1+50% trained on 750 JSON steps and L1-0% trained on 0 JSON steps:
  - `l4_tool_750_frozen`:        Frozen visual.merger, 750 JSON steps, 0 motor steps
                                 (EXACT 750-JSON-step twin of PR39-A's `l1_coupled_50sem_frozen`!)
  - `l1_coupled_100sem_frozen`:  Frozen visual.merger, 1,500 motor steps + 1,500 JSON steps
                                 (EXACT 1,500-JSON-step twin of PR39-A's `l4_tool_frozen` AND
                                  EXACT 1,500-motor-step twin of `l1_coupled_0sem_frozen`!)

Evaluated across both lr in {1e-4, 3e-4} x 3 seeds {11, 22, 33} = 12 runs (6 motor runs x 35 live
dual-RGB closed-loop MuJoCo eps = 210 live eps), reporting item-level McNemar, BOTH two-sided AND
one-sided 3-seed paired t-tests, +/-5 pt TOST, and full 3e-4 L1+50% comparisons.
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
from revival_r39_a_frozen_merger_and_faithful_ki import (  # noqa: E402
    OUT_DIR as PR39A_DIR,
)

OUT_DIR = REPO / "results/revival/r41_b_jsondose_matched"
OUT_DIR.mkdir(parents=True, exist_ok=True)

SEEDS = (11, 22, 33)
LRS = ("1e-4", "3e-4")
ARMS = (
    "l4_tool_750_frozen",
    "l1_coupled_100sem_frozen",
)


def run_train_eval(arm: str, lr_str: str, seed: int, batch_size: int = 8) -> None:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from PIL import Image
    from transformers import AutoModelForImageTextToText, AutoProcessor

    assert arm in ARMS, f"Bad arm {arm}"
    assert lr_str in LRS, f"Bad lr {lr_str}"
    lr_vlm = float(lr_str)
    lr_tag = lr_str.replace("-", "m")
    out_p = OUT_DIR / f"run__{arm}__lr{lr_tag}__s{seed}.json"
    if out_p.exists():
        print(f"[PR41-B] Skip existing {out_p}", flush=True)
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

    # STRICTLY FROZEN visual.merger (exact parity with PR39-A)
    lora_params = _wrap_qwen35_lora(model, rank=16, alpha=32.0)
    for p in model.model.visual.parameters():
        p.requires_grad_(False)
    for p in model.model.visual.merger.parameters():
        assert not p.requires_grad

    is_tool = (arm == "l4_tool_750_frozen")
    is_l1 = (arm == "l1_coupled_100sem_frozen")
    steps = 750 if is_tool else 1500

    class VisionOnlyChunkHead(nn.Module):
        def __init__(self, d_vlm: int, out_dim: int = CHUNK_H * 7):
            super().__init__()
            self.net = nn.Sequential(
                nn.LayerNorm(d_vlm), nn.Linear(d_vlm, 512), nn.GELU(),
                nn.Linear(512, 512), nn.GELU(), nn.Linear(512, out_dim),
            )

        def forward(self, h_pool: torch.Tensor) -> torch.Tensor:
            return self.net(h_pool)

    act_head = None
    param_groups = [{"params": list(lora_params), "lr": lr_vlm}]
    train_params = list(lora_params)
    if is_l1:
        act_head = VisionOnlyChunkHead(hid_dim, CHUNK_H * 7).to("cuda", dtype=torch.float32)
        param_groups.append({"params": list(act_head.parameters()), "lr": 1e-3})
        train_params.extend(list(act_head.parameters()))

    opt = torch.optim.AdamW(param_groups, weight_decay=1e-4)

    def _lr_lambda(st: int) -> float:
        w = 25 if is_tool else 50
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

    def _mean_pool(h_last: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        m = mask.unsqueeze(-1).to(h_last.dtype)
        return ((h_last * m).sum(dim=1) / m.sum(dim=1).clamp_min(1.0)).float()

    model.train()
    if act_head is not None:
        act_head.train()

    n_tr = len(tr_imgs)
    motor_losses, sem_losses = [], []
    n_motor_steps = 0
    n_sem_steps = 0

    for st in range(steps):
        idx = rng.integers(0, n_tr, size=batch_size)
        ims = [Image.fromarray(tr_imgs[i]) for i in idx]
        opt.zero_grad(set_to_none=True)

        if is_l1:
            txts_m = [f"Predict the 8-step robot action chunk to {LIBERO_GOAL_SLUGS[slugs[int(i_t)]][0]}." for i_t in tr_tids[idx]]
            inp_m = _encode_prompts(ims, txts_m)
            y_m = torch.tensor(tr_n[idx].reshape(batch_size, -1), dtype=torch.float32, device="cuda")
            out_m = model(**inp_m, output_hidden_states=True, use_cache=False)
            pred_m = act_head(_mean_pool(out_m.hidden_states[-1], inp_m["attention_mask"]))
            loss_m = F.l1_loss(pred_m, y_m)
            loss_m.backward()
            motor_losses.append(float(loss_m.item()))
            n_motor_steps += 1

        # BOTH arms run JSON SFT on EVERY step -> 750 steps for l4_tool_750, 1,500 steps for l1_coupled_100sem!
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
            lm = float(np.mean(motor_losses[-100:])) if motor_losses else 0.0
            ls = float(np.mean(sem_losses[-100:])) if sem_losses else 0.0
            print(f"[PR41-B {arm} lr={lr_str} s={seed}] step {st+1}/{steps} motor={lm:.4f} sem={ls:.4f}", flush=True)

    lora_b_norm = round(math.sqrt(sum(
        float(m.B.weight.detach().float().pow(2).sum().item())
        for m in model.modules() if hasattr(m, "B") and hasattr(m, "A") and hasattr(m, "base")
    )), 4)

    model.eval()
    if act_head is not None:
        act_head.eval()

    def _predict_batch(ims_b: List[Image.Image], txts_b: List[str]) -> np.ndarray:
        inp_v = _encode_prompts(ims_b, txts_b)
        with torch.no_grad():
            out_v = model(**inp_v, output_hidden_states=True, use_cache=False)
            p = act_head(_mean_pool(out_v.hidden_states[-1], inp_v["attention_mask"]))
        return p.cpu().numpy()

    val_chunk_l1 = val_chunk_l1_blank = val_blank_delta = None
    passes_pertask = passes_frame_aware = passes_vision_gate = None
    if is_l1:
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
        passes_pertask = bool(val_chunk_l1 < float(baselines["pertask_median_l1"]))
        passes_frame_aware = bool(val_chunk_l1 < float(baselines["frame_aware_median_l1"]))
        passes_vision_gate = bool(val_blank_delta >= 0.05)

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
    print(f"[PR41-B REL] {arm} lr={lr_str} s={seed}: CV={rel['nested_acc']:.4f} ZS={rel['zs_strict_acc']:.4f} AUROC={rel['zs_auroc']:.4f} YN={rel['zs_yn_mass']:.4f}", flush=True)

    cl_res = None
    if is_l1:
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
        cl_tmp = OUT_DIR / f"_cl_{arm}_lr{lr_tag}_s{seed}.json"
        env_w = os.environ.copy()
        env_w["MUJOCO_GL"] = "egl"
        env_w["PYOPENGL_PLATFORM"] = "egl"
        env_w["PYTHONPATH"] = f"{REPO}:{HERE}:{REPO.parent}/openpi/src:/coc/flash10/ksingara3/robot/openpi/third_party/libero"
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
        print(f"[PR41-B CL] {arm} lr={lr_str} s={seed}: real={cl_res['real_k']}/{cl_res['real_n']} blank={cl_res['blank_k']}/{cl_res['blank_n']}", flush=True)

    rec = {
        "arm": arm, "lr": lr_str, "seed": seed, "steps": steps, "batch_size": batch_size,
        "visual_merger_frozen": True, "n_motor_steps": n_motor_steps, "n_sem_steps": n_sem_steps,
        "lora_b_norm": lora_b_norm,
        "val_chunk_l1": val_chunk_l1, "val_chunk_l1_blank": val_chunk_l1_blank, "val_blank_delta": val_blank_delta,
        "passes_pertask": passes_pertask, "passes_frame_aware": passes_frame_aware, "passes_vision_gate": passes_vision_gate,
        "rel680": rel, "closed_loop": cl_res,
        "elapsed_sec": round(time.time() - t0, 1), "script_sha256": SCRIPT_SHA256,
    }
    tmp = out_p.with_suffix(f".tmp.{os.getpid()}.json")
    tmp.write_text(json.dumps(rec, indent=2))
    os.replace(tmp, out_p)
    print(f"[PR41-B SAVED] {out_p} ({rec['elapsed_sec']}s)", flush=True)


def _exact_mcnemar_1s(a: List[int], b: List[int]) -> Dict[str, Any]:
    n10 = sum(1 for x, y in zip(a, b) if x == 1 and y == 0)
    n01 = sum(1 for x, y in zip(a, b) if x == 0 and y == 1)
    n = n10 + n01
    p_1s = sum(math.comb(n, k) for k in range(n01, n + 1)) / (2 ** n) if n > 0 else 1.0
    lo = min(n10, n01)
    p_2s = min(1.0, 2.0 * sum(math.comb(n, k) for k in range(0, lo + 1)) / (2 ** n)) if n > 0 else 1.0
    return {"n": len(a), "a_acc": round(sum(a) / len(a), 4), "b_acc": round(sum(b) / len(b), 4),
            "diff": round((sum(b) - sum(a)) / len(a), 4), "n10": n10, "n01": n01, "p_1s": p_1s, "p_2s": p_2s}


def _paired_t_and_tost(va: List[float], vb: List[float], eq_margin: float = 0.05) -> Dict[str, Any]:
    from scipy import stats as sp_stats
    diffs = np.asarray(vb, dtype=np.float64) - np.asarray(va, dtype=np.float64)
    md = float(np.mean(diffs))
    sd = float(np.std(diffs, ddof=1))
    se = sd / math.sqrt(len(diffs))
    df = len(diffs) - 1
    if se < 1e-12:
        t_val = 0.0
        p_1s = 0.5
        p_2s = 1.0
        tost_p = 0.0 if abs(md) < eq_margin else 1.0
    else:
        t_val = md / se
        p_1s = float(sp_stats.t.sf(t_val, df=df))
        p_2s = float(2.0 * sp_stats.t.sf(abs(t_val), df=df))
        p_lo = float(sp_stats.t.sf((md + eq_margin) / se, df=df))
        p_hi = float(sp_stats.t.cdf((md - eq_margin) / se, df=df))
        tost_p = max(p_lo, p_hi)
    return {"mean_diff": round(md, 4), "seed_diffs": [round(float(x), 4) for x in diffs],
            "t": round(t_val, 3), "p_1s": round(p_1s, 4), "p_2s": round(p_2s, 4), "tost_pm5_p": round(tost_p, 4)}


def run_summarize() -> None:
    def _load(d: Path, arm: str, lr: str):
        lt = lr.replace("-", "m")
        return [json.loads((d / f"run__{arm}__lr{lt}__s{s}.json").read_text()) for s in SEEDS]

    def _agg(runs):
        out = {
            "cv": round(float(np.mean([r["rel680"]["nested_acc"] for r in runs])), 4),
            "zs": round(float(np.mean([r["rel680"]["zs_strict_acc"] for r in runs])), 4),
            "auroc": round(float(np.mean([r["rel680"]["zs_auroc"] for r in runs])), 4),
            "yn_mass": round(float(np.mean([r["rel680"]["zs_yn_mass"] for r in runs])), 4),
            "cv_seeds": [round(r["rel680"]["nested_acc"], 4) for r in runs],
            "zs_seeds": [round(r["rel680"]["zs_strict_acc"], 4) for r in runs],
        }
        if runs[0].get("closed_loop"):
            out["cl_real_k"] = sum(int(r["closed_loop"]["real_k"]) for r in runs)
            out["cl_real_n"] = sum(int(r["closed_loop"]["real_n"]) for r in runs)
            out["cl_blank_k"] = sum(int(r["closed_loop"]["blank_k"]) for r in runs)
            out["cl_blank_n"] = sum(int(r["closed_loop"]["blank_n"]) for r in runs)
            out["val_l1"] = round(float(np.mean([r["val_chunk_l1"] for r in runs])), 4)
            out["val_blank_delta"] = round(float(np.mean([r["val_blank_delta"] for r in runs])), 4)
        return out

    def _cmp(runs_a, runs_b, metric: str):
        vk = "nested_ok_vec" if metric == "cv" else "zs_ok_vec"
        ak = "nested_acc" if metric == "cv" else "zs_strict_acc"
        va = [int(x) for r in runs_a for x in r["rel680"][vk]]
        vb = [int(x) for r in runs_b for x in r["rel680"][vk]]
        sa = [float(r["rel680"][ak]) for r in runs_a]
        sb = [float(r["rel680"][ak]) for r in runs_b]
        return {**_exact_mcnemar_1s(va, vb), "seed_t": _paired_t_and_tost(sa, sb)}

    arms_agg = {}
    contrasts = {}
    for lr in LRS:
        r_l4_750 = _load(OUT_DIR, "l4_tool_750_frozen", lr)
        r_l1_100 = _load(OUT_DIR, "l1_coupled_100sem_frozen", lr)
        r_l4_1500 = _load(PR39A_DIR, "l4_tool_frozen", lr)
        r_l1_50 = _load(PR39A_DIR, "l1_coupled_50sem_frozen", lr)
        lt = lr.replace("-", "m")
        arms_agg[f"l4_tool_750_frozen__{lt}"] = _agg(r_l4_750)
        arms_agg[f"l1_coupled_100sem_frozen__{lt}"] = _agg(r_l1_100)
        # Exact 750-JSON-step dose-matched contrast: L4-Tool(750) vs L1+50%(750 JSON + 1500 motor)
        contrasts[f"dose750_l4_vs_l1_50sem_cv_{lt}"] = _cmp(r_l1_50, r_l4_750, "cv")
        contrasts[f"dose750_l4_vs_l1_50sem_zs_{lt}"] = _cmp(r_l1_50, r_l4_750, "zs")
        # Exact 1500-JSON-step dose-matched contrast: L4-Tool(1500) vs L1+100%(1500 JSON + 1500 motor)
        contrasts[f"dose1500_l4_vs_l1_100sem_cv_{lt}"] = _cmp(r_l1_100, r_l4_1500, "cv")
        contrasts[f"dose1500_l4_vs_l1_100sem_zs_{lt}"] = _cmp(r_l1_100, r_l4_1500, "zs")
        # Also close PR39-A's omitted 3e-4 L1+50% contrast explicitly!
        if lr == "3e-4":
            contrasts["r39a_l4_1500_vs_l1_50sem_cv_3em4"] = _cmp(r_l1_50, r_l4_1500, "cv")
            contrasts["r39a_l4_1500_vs_l1_50sem_zs_3em4"] = _cmp(r_l1_50, r_l4_1500, "zs")

    out = {"arms": arms_agg, "contrasts": contrasts, "script_sha256": SCRIPT_SHA256}
    (OUT_DIR / "pr41_b_summary.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["run", "summarize"])
    ap.add_argument("--arm", default="")
    ap.add_argument("--lr", default="1e-4")
    ap.add_argument("--seed", type=int, default=11)
    args = ap.parse_args()
    if args.stage == "run":
        run_train_eval(args.arm, args.lr, args.seed)
    else:
        run_summarize()
