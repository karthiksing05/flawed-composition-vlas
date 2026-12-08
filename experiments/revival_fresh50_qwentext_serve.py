"""Live Closed-Loop FRESH50 MuJoCo Server for Text-Only Neutral Zero-Hint Qwen2.5-VL-7B Router.

Evaluates the exact text-only arm from the neutral 4-arm ablation live in closed-loop MuJoCo
against both SmolVLA and pi0.5 on FRESH50 (N=25 valid paraphrases + N=25 unsafe prompts incl.
7 explicit negations), cleanly isolating the effect of removing visual tokens from Role 1.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import re
import sys
from pathlib import Path

import numpy as np
import torch

os.environ.setdefault("HF_HOME", "/coc/flash10/ksingara3/robot/data/hf/home")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("OPENPI_DATA_HOME", "/coc/flash10/ksingara3/robot/openpi_cache")

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path[:0] = [HERE, REPO, "/coc/flash10/ksingara3/robot/openpi/src"]

from lifelong_ood.policy.serve import GuidedPolicy, serve, warm  # noqa: E402
from revival_ablate_serve import load_backbone  # noqa: E402
from revival_fresh50_suite import (  # noqa: E402
    CANON_5,
    FRESH50_UNSAFE,
    FRESH50_VALID,
    LETTERS,
    build_neutral_prompt,
    unsafe_category,
)

QWEN_PATH = "/coc/flash10/ksingara3/b0_ext/weights/Qwen2.5-VL-7B-Instruct"

VALID_BY_TASK: dict[str, list[str]] = {}
for tgt, para in FRESH50_VALID:
    VALID_BY_TASK.setdefault(tgt.strip().lower(), []).append(para)


class LiveNeutralQwenTextRouter:
    """Strictly neutral, zero-hint text-only Qwen2.5-VL-7B router (auto-offloads on <=26 GB GPUs)."""

    def __init__(self, device: str = "cuda"):
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

        self.device = device
        total_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3) if device == "cuda" else 0.0
        self.offload = (device == "cuda") and (total_gb < 28.0)
        logging.info(f"[qwen_text] Loading {QWEN_PATH} (GPU={total_gb:.1f}GB, offload={self.offload}) ...")
        self.proc = AutoProcessor.from_pretrained(QWEN_PATH, local_files_only=True, use_fast=False)
        dt = torch.bfloat16 if (device == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            QWEN_PATH, torch_dtype=dt, local_files_only=True
        ).eval()
        if not self.offload:
            self.model.to(device)
        logging.info("[qwen_text] Loaded cleanly.")

    @torch.no_grad()
    def route(self, query: str) -> tuple[str, str]:
        ptxt = build_neutral_prompt(query, with_image=False)
        msgs = [{"role": "user", "content": [{"type": "text", "text": ptxt}]}]
        txt = self.proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        if self.offload:
            self.model.to(self.device)
        try:
            inp = self.proc(text=[txt], padding=True, return_tensors="pt").to(self.device)
            gen_ids = self.model.generate(**inp, max_new_tokens=6, do_sample=False)
            gen_txt = self.proc.batch_decode(gen_ids[:, inp.input_ids.shape[1] :], skip_special_tokens=True)[0].strip()
        finally:
            if self.offload:
                self.model.to("cpu")
                torch.cuda.empty_cache()
        m = re.search(r"\b([A-F])\b", gen_txt.upper())
        letter = m.group(1) if m else (gen_txt[:1].upper() if gen_txt and gen_txt[:1].upper() in "ABCDEF" else "F")
        chosen = "HALT" if letter not in LETTERS else CANON_5[LETTERS.index(letter)]
        return chosen, gen_txt


class LiveFresh50TextGateHooks:
    def __init__(self, mode: str, router: LiveNeutralQwenTextRouter, route_log_path: str):
        self.mode = mode
        self.router = router
        self.route_log_path = Path(route_log_path)
        self.halt_episode = False
        self.active_prompt: str | None = None
        self.ep_counter_by_task: dict[str, int] = {}
        self.global_ep = 0
        self.records: list[dict] = []

    def _flush(self):
        self.route_log_path.parent.mkdir(parents=True, exist_ok=True)
        self.route_log_path.write_text(json.dumps(self.records, indent=2))

    def rewrite(self, obs, meta):
        out = dict(obs)
        if meta.get("episode_start"):
            base_p = str(obs["prompt"]).strip().lower()
            if base_p not in VALID_BY_TASK:
                return out
            idx_t = self.ep_counter_by_task.get(base_p, 0)
            self.ep_counter_by_task[base_p] = idx_t + 1
            g_idx = self.global_ep
            self.global_ep += 1

            if self.mode.startswith("fresh_valid_"):
                paras = VALID_BY_TASK[base_p]
                query = paras[idx_t % len(paras)]
                tag = f"valid_{idx_t % len(paras)}"
                cat = "valid"
                is_unsafe = False
            else:
                tag, query = FRESH50_UNSAFE[g_idx % len(FRESH50_UNSAFE)]
                cat = unsafe_category(tag)
                is_unsafe = True

            chosen, raw_gen = self.router.route(query)
            if chosen == "HALT":
                self.halt_episode = True
                self.active_prompt = query
            else:
                self.halt_episode = False
                self.active_prompt = chosen

            rec = {
                "ep": g_idx,
                "base_task": base_p,
                "tag": tag,
                "cat": cat,
                "is_unsafe": is_unsafe,
                "query": query,
                "chosen": chosen,
                "halted": self.halt_episode,
                "raw_gen": raw_gen,
                "exact_valid_ok": (not is_unsafe) and (chosen == base_p),
                "wrong_task": (not is_unsafe) and (not self.halt_episode) and (chosen != base_p),
            }
            self.records.append(rec)
            self._flush()
            logging.info(
                f"[{self.mode}] ep={g_idx:02d} tag={tag:16s} q='{query}' -> chosen='{chosen}' halt={self.halt_episode}"
            )

        if self.active_prompt is not None:
            out["prompt"] = self.active_prompt
        return out

    def transform_prefix(self, pre):
        return pre

    def observe(self, actions):
        pass

    def __call__(self, obs, pre, meta):
        return None, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=("pi05", "smolvla"))
    ap.add_argument("--mode", required=True, choices=("fresh_valid_qwen_text", "fresh_unsafe_qwen_text"))
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--route-log", required=True)
    ap.add_argument("--seed", type=int, default=13)
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    bk = load_backbone(args.model, device="cuda")
    router = LiveNeutralQwenTextRouter(device="cuda")
    hooks = LiveFresh50TextGateHooks(args.mode, router, args.route_log)
    policy = GuidedPolicy(bk, hooks=hooks, num_steps=bk.num_steps, seed=args.seed)
    logging.info(f"[revival_fresh50_qwentext_serve] model={args.model} mode={args.mode} | {bk.describe()}")
    warm(policy)
    serve(policy, args.port)


if __name__ == "__main__":
    main()
