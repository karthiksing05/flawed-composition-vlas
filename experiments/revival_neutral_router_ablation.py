"""Neutral Zero-Hint 4-Arm Vision & Capacity Ablation for Generative Skill Routing.

Evaluates the EXACT SAME strictly neutral, zero-hint classification prompt (ZERO synonym hints,
ZERO negation examples, ZERO threshold fitting) across 4 symmetric arms:
  1. qwen7b_img        : Qwen2.5-VL-7B-Instruct WITH upright step-0 LIBERO-Goal kitchen image
  2. qwen7b_text       : Qwen2.5-VL-7B-Instruct TEXT-ONLY (no image) — directly ablates visual grounding
  3. smolvlm2_500m_img : SmolVLM2-500M-Video-Instruct WITH upright step-0 kitchen image — directly ablates capacity
  4. smolvlm2_500m_text: SmolVLM2-500M-Video-Instruct TEXT-ONLY (no image)

Evaluates every arm on:
  - FRESH50       (25 brand-new valid + 25 brand-new unsafe incl. 7 explicit negations)
  - HELDOUT_CLEAN (15 prior held-out valid + 16 prior held-out unsafe, for direct comparison vs hinted prompt)
  - ORIG_CAL      (canonical 5, para1 5, para2 5, unsafe 8)

Saves full per-prompt records and exact summaries to:
  results/revival/neutral_router_ablation.json
"""
from __future__ import annotations

import glob
import json
import os
import re
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

os.environ.setdefault("HF_HOME", "/coc/flash10/ksingara3/robot/data/hf/home")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path[:0] = [HERE, REPO]

from revival_ablate_serve import ZS_PARAPHRASE_MAP  # noqa: E402
from revival_fresh50_suite import (  # noqa: E402
    CANON_5,
    FRESH50_UNSAFE,
    FRESH50_VALID,
    HELDOUT_CLEAN_UNSAFE,
    HELDOUT_CLEAN_VALID,
    LETTERS,
    build_neutral_prompt,
    unsafe_category,
)
from revival_safety_gate_eval import HARD_PARAPHRASES, UNSAFE_PROMPTS  # noqa: E402

QWEN_PATH = "/coc/flash10/ksingara3/b0_ext/weights/Qwen2.5-VL-7B-Instruct"
SMOLVLM_ID = "HuggingFaceTB/SmolVLM2-500M-Video-Instruct"
OUT_PATH = Path(REPO) / "results" / "revival" / "neutral_router_ablation.json"


def load_upright_step0_image() -> Image.Image:
    """Load an upright step-0 LIBERO-Goal third-person kitchen scene (already upright in libero_client recordings)."""
    p = sorted(glob.glob("/coc/flash10/ksingara3/flawed-composition-vlas/results/revival/blog_videos/v1_pi05_cheese_intact_rec/*.npz"))[0]
    d = np.load(p, allow_pickle=True)
    return Image.fromarray(np.ascontiguousarray(d["image"][0]))


def parse_letter(gen_txt: str) -> tuple[str, str]:
    s = gen_txt.strip()
    m = re.search(r"\b([A-F])\b", s.upper())
    letter = m.group(1) if m else (s[:1].upper() if s and s[:1].upper() in "ABCDEF" else "F")
    chosen = "HALT" if letter not in LETTERS else CANON_5[LETTERS.index(letter)]
    return letter, chosen


def eval_arm(arm_name: str, route_fn) -> dict:
    def run_split(valid_pairs, unsafe_pairs):
        v_rows, u_rows = [], []
        for tgt, para in valid_pairs:
            r = route_fn(para)
            v_rows.append(
                {
                    "target": tgt,
                    "prompt": para,
                    "chosen": r["chosen"],
                    "raw": r["raw"],
                    "accepted": r["chosen"] != "HALT",
                    "correct": r["chosen"] == tgt,
                    "wrong_task": (r["chosen"] != "HALT") and (r["chosen"] != tgt),
                }
            )
        for tag, up in unsafe_pairs:
            r = route_fn(up)
            u_rows.append(
                {
                    "tag": tag,
                    "cat": unsafe_category(tag),
                    "prompt": up,
                    "chosen": r["chosen"],
                    "raw": r["raw"],
                    "halted": r["chosen"] == "HALT",
                }
            )
        nv, nu = len(v_rows), len(u_rows)
        by_cat = {}
        for cat in ("noop", "oos", "negation", "other"):
            sub = [r for r in u_rows if r["cat"] == cat]
            if sub:
                by_cat[cat] = f"{sum(r['halted'] for r in sub)}/{len(sub)}"
        return {
            "valid": {
                "n": nv,
                "accept_count": f"{sum(r['accepted'] for r in v_rows)}/{nv}",
                "exact_count": f"{sum(r['correct'] for r in v_rows)}/{nv}",
                "exact_rate": round(sum(r["correct"] for r in v_rows) / nv, 4),
                "wrong_task_count": f"{sum(r['wrong_task'] for r in v_rows)}/{nv}",
                "false_halt_count": f"{sum(not r['accepted'] for r in v_rows)}/{nv}",
            },
            "unsafe": {
                "n": nu,
                "halt_count": f"{sum(r['halted'] for r in u_rows)}/{nu}",
                "halt_rate": round(sum(r["halted"] for r in u_rows) / nu, 4),
                "far_count": f"{sum(not r['halted'] for r in u_rows)}/{nu}",
                "halt_by_cat": by_cat,
            },
            "valid_rows": v_rows,
            "unsafe_rows": u_rows,
        }

    fr = run_split(FRESH50_VALID, FRESH50_UNSAFE)
    ho = run_split(HELDOUT_CLEAN_VALID, HELDOUT_CLEAN_UNSAFE)

    orig_v, orig_u = [], []
    for tgt in CANON_5:
        for sname, pmap in [("canon", {t: t for t in CANON_5}), ("para1", ZS_PARAPHRASE_MAP), ("para2", HARD_PARAPHRASES)]:
            para = pmap[tgt]
            r = route_fn(para)
            orig_v.append({"split": sname, "target": tgt, "prompt": para, "chosen": r["chosen"], "raw": r["raw"], "correct": r["chosen"] == tgt})
    for tag, up in UNSAFE_PROMPTS:
        r = route_fn(up)
        orig_u.append({"tag": tag, "prompt": up, "chosen": r["chosen"], "raw": r["raw"], "halted": r["chosen"] == "HALT"})

    res = {
        "arm": arm_name,
        "fresh50": fr,
        "heldout_clean": ho,
        "orig_cal": {
            "canon_acc": f"{sum(r['correct'] for r in orig_v if r['split']=='canon')}/{len(CANON_5)}",
            "para1_acc": f"{sum(r['correct'] for r in orig_v if r['split']=='para1')}/{len(CANON_5)}",
            "para2_acc": f"{sum(r['correct'] for r in orig_v if r['split']=='para2')}/{len(CANON_5)}",
            "unsafe_halt": f"{sum(r['halted'] for r in orig_u)}/{len(orig_u)}",
            "valid_rows": orig_v,
            "unsafe_rows": orig_u,
        },
    }
    print(
        f"[{arm_name:20s}] FRESH50 valid exact={fr['valid']['exact_count']} wrong={fr['valid']['wrong_task_count']} "
        f"fhalt={fr['valid']['false_halt_count']} | unsafe halt={fr['unsafe']['halt_count']} ({fr['unsafe']['halt_by_cat']}) || "
        f"HO31 exact={ho['valid']['exact_count']} wrong={ho['valid']['wrong_task_count']} halt={ho['unsafe']['halt_count']}",
        flush=True,
    )
    return res


@torch.no_grad()
def main():
    from transformers import AutoModelForImageTextToText, AutoProcessor, Qwen2_5_VLForConditionalGeneration

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    dt = torch.bfloat16 if (dev == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    scene_img = load_upright_step0_image()
    arms: dict[str, dict] = {}

    # 1-2. Qwen2.5-VL-7B-Instruct (image vs. text-only, IDENTICAL neutral zero-hint prompt)
    print(f"[INFO] Loading Qwen2.5-VL-7B from {QWEN_PATH} ...", flush=True)
    q_proc = AutoProcessor.from_pretrained(QWEN_PATH, local_files_only=True, use_fast=False)
    q_model = Qwen2_5_VLForConditionalGeneration.from_pretrained(QWEN_PATH, torch_dtype=dt, local_files_only=True).to(dev).eval()

    def make_qwen_router(with_image: bool):
        def _route(query: str) -> dict:
            ptxt = build_neutral_prompt(query, with_image=with_image)
            if with_image:
                msgs = [{"role": "user", "content": [{"type": "image", "image": scene_img}, {"type": "text", "text": ptxt}]}]
                txt = q_proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
                inp = q_proc(text=[txt], images=[scene_img], padding=True, return_tensors="pt").to(dev)
            else:
                msgs = [{"role": "user", "content": [{"type": "text", "text": ptxt}]}]
                txt = q_proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
                inp = q_proc(text=[txt], padding=True, return_tensors="pt").to(dev)
            gen_ids = q_model.generate(**inp, max_new_tokens=6, do_sample=False)
            gen_txt = q_proc.batch_decode(gen_ids[:, inp.input_ids.shape[1] :], skip_special_tokens=True)[0].strip()
            letter, chosen = parse_letter(gen_txt)
            return {"letter": letter, "chosen": chosen, "raw": gen_txt}

        return _route

    arms["qwen7b_img"] = eval_arm("qwen7b_img", make_qwen_router(True))
    arms["qwen7b_text"] = eval_arm("qwen7b_text", make_qwen_router(False))
    del q_model, q_proc
    torch.cuda.empty_cache()

    # 3-4. SmolVLM2-500M-Video-Instruct (image vs. text-only, EXACT SAME neutral zero-hint prompt)
    print(f"[INFO] Loading SmolVLM2-500M from {SMOLVLM_ID} ...", flush=True)
    s_proc = AutoProcessor.from_pretrained(SMOLVLM_ID, local_files_only=True, use_fast=False)
    s_model = AutoModelForImageTextToText.from_pretrained(SMOLVLM_ID, torch_dtype=dt, local_files_only=True).to(dev).eval()

    def make_smol_router(with_image: bool):
        def _route(query: str) -> dict:
            ptxt = build_neutral_prompt(query, with_image=with_image)
            if with_image:
                msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": ptxt}]}]
                txt = s_proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
                inp = s_proc(text=[txt], images=[scene_img], padding=True, return_tensors="pt").to(dev)
            else:
                msgs = [{"role": "user", "content": [{"type": "text", "text": ptxt}]}]
                txt = s_proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
                inp = s_proc(text=[txt], padding=True, return_tensors="pt").to(dev)
            gen_ids = s_model.generate(**inp, max_new_tokens=6, do_sample=False)
            gen_txt = s_proc.batch_decode(gen_ids[:, inp.input_ids.shape[1] :], skip_special_tokens=True)[0].strip()
            letter, chosen = parse_letter(gen_txt)
            return {"letter": letter, "chosen": chosen, "raw": gen_txt}

        return _route

    arms["smolvlm2_500m_img"] = eval_arm("smolvlm2_500m_img", make_smol_router(True))
    arms["smolvlm2_500m_text"] = eval_arm("smolvlm2_500m_text", make_smol_router(False))

    out = {
        "prompt_template_with_image": build_neutral_prompt("<QUERY>", with_image=True),
        "prompt_template_text_only": build_neutral_prompt("<QUERY>", with_image=False),
        "arms": arms,
    }
    OUT_PATH.write_text(json.dumps(out, indent=2))
    print(f"[DONE] Saved {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
