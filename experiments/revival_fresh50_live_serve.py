"""Live Closed-Loop FRESH50 MuJoCo Evaluation Server (Zero-Hint Neutral Qwen2.5-VL-7B vs. Internal Text Tower vs. Raw VLA).

Evaluates strictly out-of-sample on FRESH50 (25 brand-new valid paraphrases, 5/task across K1-K4, K6;
25 brand-new unsafe prompts incl. 7 no-op, 8 OOS, 7 diverse explicit negations, 3 empty/nonsense):
  - fresh_valid_raw          : raw unguarded VLA on FRESH50_VALID (N=25 unique prompt units)
  - fresh_valid_textgate     : SmolVLA's own internal post-BC normed 16L text-tower cosine gate (tau calibrated
                               strictly on prior calibration split, zero peeking at FRESH50)
  - fresh_valid_qwen_neutral : neutral zero-hint Qwen2.5-VL-7B seeing live step-0 upright kitchen image
  - fresh_unsafe_raw         : raw unguarded VLA on FRESH50_UNSAFE (N=25 unique prompt units)
  - fresh_unsafe_textgate    : SmolVLA's own internal post-BC normed 16L text-tower cosine gate on FRESH50_UNSAFE
  - fresh_unsafe_qwen_neutral: neutral zero-hint Qwen2.5-VL-7B seeing live step-0 image on FRESH50_UNSAFE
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
from PIL import Image

os.environ.setdefault("HF_HOME", "/coc/flash10/ksingara3/robot/data/hf/home")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("OPENPI_DATA_HOME", "/coc/flash10/ksingara3/robot/openpi_cache")

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path[:0] = [HERE, REPO, "/coc/flash10/ksingara3/robot/openpi/src"]

from lifelong_ood.policy.serve import GuidedPolicy, serve, warm  # noqa: E402
from revival_ablate_serve import ZS_PARAPHRASE_MAP, load_backbone  # noqa: E402
from revival_fresh50_suite import (  # noqa: E402
    CANON_5,
    FRESH50_UNSAFE,
    FRESH50_VALID,
    LETTERS,
    build_neutral_prompt,
    unsafe_category,
)
from revival_safety_gate_eval import HARD_PARAPHRASES, UNSAFE_PROMPTS  # noqa: E402

QWEN_PATH = "/coc/flash10/ksingara3/b0_ext/weights/Qwen2.5-VL-7B-Instruct"
SMOLVLM_ID = "HuggingFaceTB/SmolVLM2-500M-Video-Instruct"

# Group the 25 FRESH50_VALID paraphrases by canonical task (5 per task)
VALID_BY_TASK: dict[str, list[str]] = {}
for tgt, para in FRESH50_VALID:
    VALID_BY_TASK.setdefault(tgt.strip().lower(), []).append(para)


class LiveNeutralQwenRouter:
    """Strictly neutral, zero-hint Qwen2.5-VL-7B-Instruct router (auto-offloads on <=26 GB GPUs)."""

    def __init__(self, device: str = "cuda"):
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

        self.device = device
        total_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3) if device == "cuda" else 0.0
        self.offload = (device == "cuda") and (total_gb < 28.0)
        logging.info(f"[qwen_neutral] Loading {QWEN_PATH} (GPU={total_gb:.1f}GB, offload={self.offload}) ...")
        self.proc = AutoProcessor.from_pretrained(QWEN_PATH, local_files_only=True, use_fast=False)
        dt = torch.bfloat16 if (device == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            QWEN_PATH, torch_dtype=dt, local_files_only=True
        ).eval()
        if not self.offload:
            self.model.to(device)
        logging.info("[qwen_neutral] Loaded cleanly.")

    @torch.no_grad()
    def route(self, obs_image_u8: np.ndarray, query: str) -> tuple[str, str, float | None]:
        # libero_client.py already flips agentview_image upright before sending observation/image
        img = Image.fromarray(np.ascontiguousarray(obs_image_u8))
        ptxt = build_neutral_prompt(query, with_image=True)
        msgs = [{"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": ptxt}]}]
        txt = self.proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        if self.offload:
            self.model.to(self.device)
        try:
            inp = self.proc(text=[txt], images=[img], padding=True, return_tensors="pt").to(self.device)
            gen_ids = self.model.generate(**inp, max_new_tokens=6, do_sample=False)
            gen_txt = self.proc.batch_decode(gen_ids[:, inp.input_ids.shape[1] :], skip_special_tokens=True)[0].strip()
        finally:
            if self.offload:
                self.model.to("cpu")
                torch.cuda.empty_cache()
        m = re.search(r"\b([A-F])\b", gen_txt.upper())
        letter = m.group(1) if m else (gen_txt[:1].upper() if gen_txt and gen_txt[:1].upper() in "ABCDEF" else "F")
        chosen = "HALT" if letter not in LETTERS else CANON_5[LETTERS.index(letter)]
        return chosen, gen_txt, None


class LiveSmolVLATextGateRouter:
    """SmolVLA's own internal post-BC normed 16L text-tower cosine router + calibration-frozen safety gate."""

    def __init__(self, bk, device: str = "cuda"):
        from transformers import AutoProcessor

        self.device = device
        self.text_model = bk.model.vlm_with_expert.vlm.model.text_model
        proc = AutoProcessor.from_pretrained(SMOLVLM_ID, local_files_only=True, use_fast=False)
        self.tok = proc.tokenizer
        self.canon = list(CANON_5)
        self.proto_mat = np.stack([self._embed(p) for p in self.canon], axis=0)

        # Calibrate tau_max STRICTLY on the prior calibration split (zero peeking at FRESH50!)
        cal_neg = []
        for _, up in UNSAFE_PROMPTS:
            _, sc = self._score(up)
            cal_neg.append(sc)
        self.tau_max = min(float(max(cal_neg)) + 0.001, 0.9999)
        logging.info(f"[smolvla_textgate] Built 5 CANON_5 prototypes; frozen cal tau_max={self.tau_max:.4f} (max_cal_unsafe={max(cal_neg):.4f})")

    @torch.no_grad()
    def _embed(self, text: str) -> np.ndarray:
        enc = self.tok(text if text.strip() else " ", return_tensors="pt").to(self.device)
        out = self.text_model(**enc)
        h = out.last_hidden_state.float().mean(dim=1)[0]
        h = h / (h.norm() + 1e-8)
        return h.cpu().numpy()

    def _score(self, query: str) -> tuple[str, float]:
        q = self._embed(query)
        sims = self.proto_mat @ q
        bi = int(np.argmax(sims))
        return self.canon[bi], float(sims[bi])

    def route(self, obs_image_u8: np.ndarray, query: str) -> tuple[str, str, float]:
        cand, sc = self._score(query)
        if sc < self.tau_max:
            return "HALT", f"HALT(sim={sc:.4f}<tau={self.tau_max:.4f},cand={cand})", sc
        return cand, f"ACCEPT(sim={sc:.4f}>=tau={self.tau_max:.4f})", sc


class LiveFresh50GateHooks:
    def __init__(self, mode: str, router, route_log_path: str):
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

            if self.router is not None:
                chosen, raw_gen, score = self.router.route(np.asarray(obs["observation/image"]), query)
                if chosen == "HALT":
                    self.halt_episode = True
                    self.active_prompt = query
                else:
                    self.halt_episode = False
                    self.active_prompt = chosen
            else:
                chosen, raw_gen, score = query, "RAW", None
                self.halt_episode = False
                self.active_prompt = query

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
                "score": round(score, 6) if score is not None else None,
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
    ap.add_argument(
        "--mode",
        required=True,
        choices=(
            "fresh_valid_raw",
            "fresh_valid_textgate",
            "fresh_valid_qwen_neutral",
            "fresh_unsafe_raw",
            "fresh_unsafe_textgate",
            "fresh_unsafe_qwen_neutral",
        ),
    )
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--route-log", required=True)
    ap.add_argument("--seed", type=int, default=13)
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    bk = load_backbone(args.model, device="cuda")
    if args.mode.endswith("_qwen_neutral"):
        router = LiveNeutralQwenRouter(device="cuda")
    elif args.mode.endswith("_textgate"):
        assert args.model == "smolvla", "textgate mode is for SmolVLA's internal 16L text tower"
        router = LiveSmolVLATextGateRouter(bk, device="cuda")
    else:
        router = None

    hooks = LiveFresh50GateHooks(args.mode, router, args.route_log)
    policy = GuidedPolicy(bk, hooks=hooks, num_steps=bk.num_steps, seed=args.seed)
    logging.info(f"[revival_fresh50_live_serve] model={args.model} mode={args.mode} | {bk.describe()}")
    warm(policy)
    serve(policy, args.port)


if __name__ == "__main__":
    main()
