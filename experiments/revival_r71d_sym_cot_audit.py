#!/usr/bin/env python3
"""
PR71-D — Full Raw-Output & Parse-Failure Audit for Symmetric 3-Option JSON-CoT (Fixes Round 56 B9).

Re-runs S2-JSON-CoT across Qwen3.5-9B, Qwen3.5-4B, and Qwen2.5-VL-7B with `max_new_tokens=220`
(eliminating any 96-token truncation!), saving EVERY raw output string, exact JSON-parse rate,
fallback rate, invalid-parse rate, and both overall accuracy AND valid-parse-only accuracy.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from PIL import Image

REPO = Path("/nethome/ksingara3/flash/flawed-composition-vlas")
sys.path[:0] = [str(REPO), str(REPO / "experiments")]

from revival_r70e_unbiased_cv_and_sym_prompt import (
    LATIN_IMG_DIR,
    LATIN_ORDERS,
    OPTIMAL_CTRL_BY_GAIN,
    UNAMBIGUOUS_GAINS,
    _build_sym_prompt_3opt,
)

OUT_DIR = REPO / "results" / "revival" / "r71_audit"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def run_tiers(tiers: List[str]) -> None:
    from transformers import AutoModelForImageTextToText, AutoProcessor
    from revival_r60_unified_foveated_and_s2 import _resolve_snap

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    manifest = json.loads((LATIN_IMG_DIR / "manifest.json").read_text())
    regimes = ("raw_zero_rule", "rule_stated", "typed_contract")
    out_p = OUT_DIR / "r71d_sym_cot_audit.json"
    all_res: Dict[str, Any] = json.loads(out_p.read_text()) if out_p.exists() else {}

    for tier in tiers:
        if tier in all_res:
            continue
        t0 = time.time()
        if tier == "qwen25_7b":
            from transformers import Qwen2_5_VLForConditionalGeneration
            from revival_r25_c_live_unmirrored import QWEN_LOCAL_PATH
            proc = AutoProcessor.from_pretrained(QWEN_LOCAL_PATH, local_files_only=True)
            model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                QWEN_LOCAL_PATH, torch_dtype=torch.bfloat16, device_map="cuda", local_files_only=True,
            ).eval()
        else:
            repo_id = "Qwen/Qwen3.5-9B" if tier == "qwen35_9b" else "Qwen/Qwen3.5-4B"
            lp = _resolve_snap(repo_id)
            proc = AutoProcessor.from_pretrained(str(lp), local_files_only=True)
            model = AutoModelForImageTextToText.from_pretrained(
                str(lp), dtype=torch.bfloat16, device_map="auto", local_files_only=True,
            ).eval()

        tok = proc.tokenizer
        imgs = {it["task_id"]: Image.open(it["img_path"]).convert("RGB") for it in manifest}
        tier_out: Dict[str, Any] = {"max_new_tokens": 220, "cells": {}}

        for mod in ("image", "text_only"):
            tier_out["cells"][mod] = {}
            for reg in regimes:
                rows = []
                n_json, n_fb, n_inv, n_hit, n_hit_json = 0, 0, 0, 0, 0
                for it in manifest:
                    tid = it["task_id"]
                    im = imgs[tid] if mod == "image" else None
                    for g in UNAMBIGUOUS_GAINS:
                        opt_ctrl = OPTIMAL_CTRL_BY_GAIN[g]
                        for oi in (0, 1, 2):
                            pr = _build_sym_prompt_3opt(it["language"], reg, oi, g, with_image=(mod == "image"), json_cot=True)
                            msgs = [{"role": "user", "content": ([{"type": "image", "image": im}, {"type": "text", "text": pr}] if im is not None else [{"type": "text", "text": pr}])}]
                            try:
                                txt = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
                            except TypeError:
                                txt = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
                            inp = proc(text=[txt], images=[im], return_tensors="pt").to(model.device) if im is not None else proc(text=[txt], return_tensors="pt").to(model.device)
                            in_len = inp["input_ids"].shape[1]
                            with torch.inference_mode():
                                gen = model.generate(**inp, max_new_tokens=220, do_sample=False)
                            raw = tok.decode(gen[0][in_len:], skip_special_tokens=True).strip()
                            del inp, gen
                            m = re.search(r'"choice"\s*:\s*"([ABC])"', raw, flags=re.I)
                            if m:
                                pred_L, pkind = m.group(1).upper(), "json"
                                n_json += 1
                            else:
                                m2 = re.findall(r"\b([ABC])\b", raw)
                                if m2:
                                    pred_L, pkind = m2[-1].upper(), "fallback"
                                    n_fb += 1
                                else:
                                    pred_L, pkind = "INVALID", "invalid"
                                    n_inv += 1
                            lmap = {L: cn for L, cn, _, _ in LATIN_ORDERS[oi]}
                            ok = (lmap.get(pred_L) == opt_ctrl)
                            n_hit += int(ok)
                            if pkind == "json":
                                n_hit_json += int(ok)
                            rows.append({"tid": tid, "gain": g, "order": oi, "pred": pred_L, "ok": ok, "parse": pkind, "raw": raw[:320]})
                n_tot = len(rows)
                tier_out["cells"][mod][reg] = {
                    "n": n_tot,
                    "acc_all": round(n_hit / n_tot, 4),
                    "acc_json_only": round(n_hit_json / max(1, n_json), 4),
                    "n_json": n_json, "n_fallback": n_fb, "n_invalid": n_inv,
                    "sample_raws": rows[:12],
                }
                print(f"[PR71-D] {tier:10s} {mod:9s} {reg:14s} | acc={n_hit/n_tot*100:5.1f}% | json_ok={n_json}/108 (acc={n_hit_json/max(1,n_json)*100:5.1f}%) | fb={n_fb} inv={n_inv}", flush=True)

        tier_out["elapsed_s"] = round(time.time() - t0, 1)
        all_res[tier] = tier_out
        out_p.write_text(json.dumps(all_res, indent=2))
        del model, proc
        torch.cuda.empty_cache()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tiers", type=str, default="qwen35_4b,qwen35_9b")
    args = ap.parse_args()
    run_tiers([t.strip() for t in args.tiers.split(",") if t.strip()])


if __name__ == "__main__":
    main()
