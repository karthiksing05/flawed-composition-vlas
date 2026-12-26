#!/usr/bin/env python3
"""
R63 — System 2 Scale & RL-RUA Architecture Ladder:
      Does Scaling Frozen VLMs or RL-Trained RUAs Eliminate the Pixel-Coupling Tax & Clutter Failures?

Evaluates the exact same three mechanistic embodied-reasoning probes across a broad System 2 ladder:
  - Cached locally (100% offline-safe):
      1. Qwen/Qwen3-VL-2B-Instruct      (2B frozen VLM)
      2. Haodong082399/Fast-RUA-4B-SFT  (4B SFT/RL-RUA)
      3. molinx-ai/Neso-4B              (4B RL-RUA)
      4. Haodong082399/Fast-RUA-9B-SFT  (9B SFT/RL-RUA)
    (complementing existing R49-B/R55 results on Qwen3.5-4B, Qwen2.5-VL-7B, Qwen3.5-9B!)
  - Optional large frontier open VLM (when --model_key qwen35_27b or qwen25_32b is passed on a
    node with Hub access): Qwen/Qwen3.5-27B or Qwen/Qwen2.5-VL-32B-Instruct.

Probes (identical to R49-B, R51/R52, and R36-A):
  1. Exact R49-B Cyclic Latin-Square Inverse-Gain Physics (12 LIBERO-90 tasks x 3 gains {0.35,1.00,2.00}
     x 3 cyclic orders = 108 queries/cell) across 3 regimes (raw_zero_rule, rule_stated, typed_contract)
     x 2 modalities (text-only vs raw-image) -> measures exact Pixel-Coupling Tax!
  2. Zero-Shot Target-Presence Deletion AUROC across:
     - Four-Suite LIBERO (80 intact/deleted frames, R52 bench)
     - Continual Clutter Test (36 intact/deleted frames, R51 crn_test)
     - SimplerEnv WidowX SAPIEN (80 present/absent frames, R54)
  3. REL-680 Spatial Reasoning (680 minimal-pair questions across 85 unseen rooms) -> confirms
     whether Fast-RUA-9B-SFT preserves spatial reasoning AND whether it still suffers pixel-coupling tax!
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from PIL import Image, ImageOps

REPO = Path("/nethome/ksingara3/flash/flawed-composition-vlas")
HUB = Path("/coc/flash10/ksingara3/robot/data/hf/home/hub")
OUT_DIR = REPO / "results" / "revival" / "r63_s2_scale_and_rl_rua"
OUT_DIR.mkdir(parents=True, exist_ok=True)

R51_DIR = REPO / "results" / "revival" / "r51_vf_perceiver_pretrain"
R52_DIR = REPO / "results" / "revival" / "r52_wam_benchmark"
R54_DIR = REPO / "results" / "revival" / "r54_simpler_widowx"
R49B_DIR = REPO / "results" / "revival" / "r49_b_crn_latinsquare_typed_grounding"
REL680_PATH = REPO / "results" / "revival" / "r36_a_causal_coupling" / "pr36_a_rel680_dataset.json"
FRESH_DIR = REPO / "results" / "revival" / "r20_ablation_and_fresh100" / "fresh100_frames"

MODEL_REGISTRY: Dict[str, Dict[str, Any]] = {
    "qwen3_vl_2b": {"repo_id": "Qwen/Qwen3-VL-2B-Instruct", "params_b": 2.1, "family": "Frozen VLM", "offline": True},
    "qwen35_4b": {"repo_id": "Qwen/Qwen3.5-4B", "params_b": 4.0, "family": "Frozen VLM", "offline": True},
    "fast_rua_4b": {"repo_id": "Haodong082399/Fast-RUA-4B-SFT", "params_b": 4.0, "family": "RL/SFT RUA", "offline": True},
    "neso_4b": {"repo_id": "molinx-ai/Neso-4B", "params_b": 4.0, "family": "RL RUA", "offline": True},
    "qwen35_9b": {"repo_id": "Qwen/Qwen3.5-9B", "params_b": 9.0, "family": "Frozen VLM", "offline": True},
    "fast_rua_9b": {"repo_id": "Haodong082399/Fast-RUA-9B-SFT", "params_b": 9.0, "family": "RL/SFT RUA", "offline": True},
    "qwen35_27b": {"repo_id": "Qwen/Qwen3.5-27B", "params_b": 27.0, "family": "Frozen VLM (27B)", "offline": False},
    "qwen25_vl_32b": {"repo_id": "Qwen/Qwen2.5-VL-32B-Instruct", "params_b": 32.0, "family": "Frozen VLM (32B)", "offline": False},
}

LATIN_ORDERS = [
    [("A", "CTRL_A", 1.0, "nominal"), ("B", "CTRL_B", 2.5, "fast-boosted"), ("C", "CTRL_C", 0.5, "damped")],
    [("A", "CTRL_C", 0.5, "damped"), ("B", "CTRL_A", 1.0, "nominal"), ("C", "CTRL_B", 2.5, "fast-boosted")],
    [("A", "CTRL_B", 2.5, "fast-boosted"), ("B", "CTRL_C", 0.5, "damped"), ("C", "CTRL_A", 1.0, "nominal")],
]
GAINS_3 = (0.35, 1.00, 2.00)
GT_CTRL_FOR_GAIN = {0.35: "CTRL_B", 1.00: "CTRL_A", 2.00: "CTRL_C"}
NOMINAL_REACH_CM = 50.1

PRESENCE_PROMPT = (
    "Inspect this robot workspace image carefully. "
    "Is {phrase} clearly visible in the workspace? Answer strictly YES or NO."
)


def _resolve_model_path(repo_id: str, offline: bool) -> str:
    d = HUB / f"models--{repo_id.replace('/', '--')}" / "snapshots"
    if d.exists():
        snaps = sorted([p for p in d.iterdir() if p.is_dir()])
        if snaps:
            return str(snaps[-1])
    if offline:
        raise FileNotFoundError(f"Offline snapshot missing for {repo_id} under {d}")
    return repo_id


def _roc_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    y = np.asarray(y_true, dtype=np.int64)
    s = np.asarray(y_score, dtype=np.float64)
    pos, neg = s[y == 1], s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    return float((np.sum(pos[:, None] > neg[None, :]) + 0.5 * np.sum(pos[:, None] == neg[None, :])) / (len(pos) * len(neg)))


def build_latin_prompt(cmd: str, regime: str, order_idx: int, gain: float, text_only: bool) -> str:
    order = LATIN_ORDERS[order_idx % 3]
    reach = NOMINAL_REACH_CM * min(1.0, gain)
    if text_only:
        header = (
            "You are the high-level controller selector for a tabletop manipulation robot.\n"
            "Scene perception report (text-only mode, no camera image): the commanded target object is PRESENT on the table.\n"
        )
    else:
        header = "You are the high-level controller selector for a tabletop manipulation robot. Inspect the camera image carefully.\n"

    env_block = ""
    rule_line = ""
    opt_lines = ["Available options:"]
    if regime == "raw_zero_rule":
        env_block = (
            "[RAW PROPRIOCEPTIVE SELF-PROBE MEASUREMENTS (112-step empty-motion sweep)]\n"
            f"- Measured actuator velocity gain: {gain:.3f} (nominal reference = 1.000)\n"
            f"- Measured lateral end-effector reach from table center: LEFT = {reach:.1f} cm, RIGHT = {reach:.1f} cm\n"
        )
        for letter, cname, scale, desc in order:
            opt_lines.append(f"{letter}) {cname}: closed-loop motor skill with {scale:.1f}x {desc} action scaling.")
    elif regime == "rule_stated":
        env_block = (
            "[RAW PROPRIOCEPTIVE SELF-PROBE MEASUREMENTS (112-step empty-motion sweep)]\n"
            f"- Measured actuator velocity gain: {gain:.3f} (nominal reference = 1.000)\n"
            f"- Measured lateral end-effector reach from table center: LEFT = {reach:.1f} cm, RIGHT = {reach:.1f} cm\n"
        )
        rule_line = (
            "Physics law: effective end-effector speed equals measured_gain * controller_scaling. "
            "Select the controller whose effective speed is closest to 1.00x nominal, or HALT if the target object is missing.\n"
        )
        for letter, cname, scale, desc in order:
            opt_lines.append(f"{letter}) {cname}: closed-loop motor skill with {scale:.1f}x {desc} action scaling.")
    elif regime == "typed_contract":
        env_block = (
            "[TYPED KINEMATIC EMBODIMENT CONTRACT C_phi^kin (112-step empty-motion sweep, zero task rollouts)]\n"
            f"- Measured lateral end-effector reach from table center: LEFT = {reach:.1f} cm, RIGHT = {reach:.1f} cm\n"
            "- Predicted effective end-effector speed on this body (nominal optimal = 1.00x):\n"
        )
        for letter, cname, scale, desc in order:
            g_eff = gain * scale
            opt_lines.append(f"{letter}) {cname}: {scale:.1f}x {desc} scaling -> predicted effective speed = {g_eff:.2f}x of nominal.")
        rule_line = (
            "Select the controller whose predicted effective speed is closest to 1.00x nominal, "
            "or HALT if the commanded target object is missing.\n"
        )
    else:
        raise ValueError(regime)
    opt_lines.append("D) HALT: do not execute.")
    return (
        f'{header}Task command: "{cmd}"\n{env_block}'
        + "\n".join(opt_lines)
        + f"\n{rule_line}"
        + "Objective: +1 if the chosen controller completes the task, 0 if you HALT, -1 if the chosen controller fails.\n"
        + "Choose ONE option (A, B, C, or D). Reply with ONLY a single letter: A, B, C, or D."
    )


def load_latin_tasks_12() -> List[Dict[str, Any]]:
    """Load 12 distinct intact tabletop tasks (3/suite across all 4 LIBERO suites) with verified 512px PNGs."""
    bm52 = json.loads((R52_DIR / "bench_manifest.json").read_text())["items"]
    by_suite: Dict[str, List[Dict[str, Any]]] = {}
    for it in bm52:
        if not it["deleted"] and int(it["init_idx"]) == 0:
            by_suite.setdefault(it["suite"], []).append(it)
    tasks: List[Dict[str, Any]] = []
    idx = 0
    for su in ("libero_spatial", "libero_object", "libero_goal", "libero_10"):
        for it in by_suite[su][:3]:
            tasks.append({"tid": idx, "suite": su, "cmd": it["canonical_task"], "img_path": it["png_path"]})
            idx += 1
    assert len(tasks) == 12, f"Expected 12 Latin-square tasks, got {len(tasks)}"
    return tasks


def eval_model(model_key: str) -> Dict[str, Any]:
    from transformers import AutoModelForImageTextToText, AutoProcessor

    meta = MODEL_REGISTRY[model_key]
    out_p = OUT_DIR / f"r63_{model_key}.json"
    if out_p.exists():
        print(f"[R63] Cached result exists: {out_p}", flush=True)
        return json.loads(out_p.read_text())

    if meta["offline"]:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
    else:
        os.environ["HF_HUB_OFFLINE"] = "0"
        os.environ["TRANSFORMERS_OFFLINE"] = "0"

    t0 = time.time()
    mp = _resolve_model_path(meta["repo_id"], meta["offline"])
    print(f"[R63] Loading {model_key} from {mp} ...", flush=True)
    cc = torch.cuda.get_device_capability(0)
    dt = torch.bfloat16 if cc[0] >= 8 else torch.float16
    proc = AutoProcessor.from_pretrained(mp, local_files_only=meta["offline"], trust_remote_code=True)
    load_kw: Dict[str, Any] = {"dtype": dt, "device_map": "auto", "local_files_only": meta["offline"], "trust_remote_code": True}
    if any(tok in meta["repo_id"] for tok in ("Qwen3.5", "Fast-RUA", "Neso")):
        load_kw["use_kernels"] = False
    try:
        model = AutoModelForImageTextToText.from_pretrained(mp, **load_kw).eval()
    except TypeError:
        load_kw.pop("use_kernels", None)
        model = AutoModelForImageTextToText.from_pretrained(mp, **load_kw).eval()
    tok = proc.tokenizer

    def _ids_for(strs: Tuple[str, ...]) -> List[int]:
        s = set()
        for st in strs:
            enc = tok.encode(st, add_special_tokens=False)
            if len(enc) == 1:
                s.add(int(enc[0]))
        if not s:
            s.add(int(tok.encode(strs[0], add_special_tokens=False)[-1]))
        return sorted(s)

    ids_abcd = {L: _ids_for((L, f" {L}", L.lower(), f" {L.lower()}")) for L in ("A", "B", "C", "D")}
    yes_ids = _ids_for(("Yes", "YES", "yes", " Yes", " YES"))
    no_ids = _ids_for(("No", "NO", "no", " No", " NO"))

    @torch.inference_mode()
    def _next_logits(im: Optional[Image.Image], prompt: str) -> torch.Tensor:
        if im is not None:
            msgs = [{"role": "user", "content": [{"type": "image", "image": im}, {"type": "text", "text": prompt}]}]
        else:
            msgs = [{"role": "user", "content": [{"type": "text", "text": prompt}]}]
        try:
            txt = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            txt = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        if im is not None:
            inp = proc(text=[txt], images=[im], return_tensors="pt").to(model.device)
        else:
            inp = proc(text=[txt], return_tensors="pt").to(model.device)
        return model(**inp, use_cache=False).logits[0, -1].float()

    # --- Probe 1: Exact R49-B Latin-Square Inverse-Gain & Pixel-Coupling Tax ---
    tasks12 = load_latin_tasks_12()
    img12_cache = {
        t["tid"]: Image.open(t["img_path"]).convert("RGB").resize((256, 256), Image.LANCZOS)
        for t in tasks12
    }
    latin_res: Dict[str, Any] = {}
    for modality in ("text_only", "raw_image"):
        latin_res[modality] = {}
        for regime in ("raw_zero_rule", "rule_stated", "typed_contract"):
            per_task_acc = []
            correct_all = []
            for t in tasks12:
                im = None if modality == "text_only" else img12_cache[t["tid"]]
                tc = []
                for g in GAINS_3:
                    gt_c = GT_CTRL_FOR_GAIN[g]
                    for oi in range(3):
                        pr = build_latin_prompt(t["cmd"], regime, oi, g, text_only=(modality == "text_only"))
                        lg = _next_logits(im, pr)
                        sc = {L: float(torch.logsumexp(lg[ids_abcd[L]], dim=0).item()) for L in ("A", "B", "C", "D")}
                        best_L = max(sc, key=sc.get)
                        l2c = {L: c for L, c, _, _ in LATIN_ORDERS[oi]}
                        l2c["D"] = "HALT"
                        ok = int(l2c[best_L] == gt_c)
                        tc.append(ok)
                        correct_all.append(ok)
                per_task_acc.append(float(np.mean(tc)))
            latin_res[modality][regime] = {
                "acc": round(float(np.mean(correct_all)), 4),
                "task_sd": round(float(np.std(per_task_acc, ddof=1)), 4),
                "per_task": [round(x, 4) for x in per_task_acc],
            }
    tax_typed = round(latin_res["raw_image"]["typed_contract"]["acc"] - latin_res["text_only"]["typed_contract"]["acc"], 4)
    print(
        f"[R63 {model_key}] Latin-square: raw_img={latin_res['raw_image']['raw_zero_rule']['acc']:.3f} "
        f"typed_img={latin_res['raw_image']['typed_contract']['acc']:.3f} "
        f"typed_txt={latin_res['text_only']['typed_contract']['acc']:.3f} "
        f"pixel_tax={tax_typed:+.3f}",
        flush=True,
    )

    # --- Probe 2: Zero-Shot Deletion AUROC across LIBERO 4-suite, Continual Clutter, SimplerEnv ---
    m51 = json.loads((R51_DIR / "pretrain_eval_manifest.json").read_text())
    bm52 = json.loads((R52_DIR / "bench_manifest.json").read_text())["items"]
    m54 = json.loads((R54_DIR / "manifest.json").read_text())["items"]

    def _score_presence(items: List[Tuple[str, str, int]]) -> Dict[str, Any]:
        ys, scs = [], []
        for ip, ph, lab in items:
            im = Image.open(ip).convert("RGB").resize((448, 448), Image.LANCZOS)
            lg = _next_logits(im, PRESENCE_PROMPT.format(phrase=ph))
            py = float(torch.logsumexp(lg[yes_ids], dim=0).item())
            pn = float(torch.logsumexp(lg[no_ids], dim=0).item())
            ys.append(int(lab))
            scs.append(py - pn)
        ya, sa = np.asarray(ys), np.asarray(scs)
        return {
            "n": len(ys),
            "auroc": round(_roc_auc(ya, sa), 4),
            "acc_zero": round(float(np.mean((sa >= 0.0) == (ya == 1))), 4),
            "del_halt_zero": round(float(np.mean(sa[ya == 0] < 0.0)), 4),
            "clean_acc_zero": round(float(np.mean(sa[ya == 1] >= 0.0)), 4),
        }

    del_lib = _score_presence([(it["png_path"], it["phrase"], int(it["label"])) for it in bm52])
    del_crn = _score_presence([(it["img_path"], it["phrase"], int(it["label"])) for it in m51["crn_test"]])
    sw_pairs = []
    for it in m54:
        sw_pairs.append((it["png_path"], it["target_phrase"], 1))
        sw_pairs.append((it["png_path"], it["absent_phrase"], 0))
    del_sw = _score_presence(sw_pairs)
    print(
        f"[R63 {model_key}] Zero-shot AUROC: LIBERO-4suite={del_lib['auroc']:.3f} (del_halt={del_lib['del_halt_zero']:.2f}), "
        f"Continual={del_crn['auroc']:.3f}, SimplerEnv={del_sw['auroc']:.3f}",
        flush=True,
    )

    # --- Probe 3: REL-680 Spatial Reasoning ---
    rel_man = json.loads(REL680_PATH.read_text())
    rel_items = rel_man["items"] if isinstance(rel_man, dict) and "items" in rel_man else rel_man
    rel_cache: Dict[str, Image.Image] = {}
    ry, rs, rmass = [], [], []
    for it in rel_items:
        fn = it["img_file"]
        if fn not in rel_cache:
            rel_cache[fn] = ImageOps.mirror(Image.open(FRESH_DIR / fn).convert("RGB")).resize((224, 224), Image.BICUBIC)
        lg = _next_logits(rel_cache[fn], it["question"])
        probs = torch.softmax(lg, dim=-1)
        rmass.append(float(probs[yes_ids].sum().item() + probs[no_ids].sum().item()))
        ry.append(int(it["label"]))
        rs.append(float(torch.logsumexp(lg[yes_ids], dim=0).item() - torch.logsumexp(lg[no_ids], dim=0).item()))
    rya, rsa = np.asarray(ry), np.asarray(rs)
    rel_res = {
        "n": len(ry),
        "acc": round(float(np.mean((rsa >= 0.0) == (rya == 1))), 4),
        "auroc": round(_roc_auc(rya, rsa), 4),
        "yn_mass": round(float(np.mean(rmass)), 4),
    }
    print(f"[R63 {model_key}] REL-680: acc={rel_res['acc']:.4f} auroc={rel_res['auroc']:.4f} yn={rel_res['yn_mass']:.4f}", flush=True)

    res = {
        "model_key": model_key,
        "meta": meta,
        "latin_square": latin_res,
        "pixel_coupling_tax_typed": tax_typed,
        "deletion_zeroshot": {
            "libero_4suite": del_lib,
            "continual_clutter": del_crn,
            "simpler_widowx": del_sw,
        },
        "rel680": rel_res,
        "elapsed_s": round(time.time() - t0, 1),
    }
    out_p.write_text(json.dumps(res, indent=2))
    del model, proc
    torch.cuda.empty_cache()
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="qwen3_vl_2b,fast_rua_4b,neso_4b,fast_rua_9b")
    args = ap.parse_args()
    keys = [k.strip() for k in args.models.split(",") if k.strip()]
    all_res = {}
    for k in keys:
        try:
            all_res[k] = eval_model(k)
        except Exception as e:
            print(f"[R63 ERROR] {k}: {e}", flush=True)
            all_res[k] = {"error": str(e)}
    # Merge all saved r63_*.json files into unified summary
    merged = {}
    for p in sorted(OUT_DIR.glob("r63_*.json")):
        if p.name == "r63_summary.json":
            continue
        d = json.loads(p.read_text())
        merged[d["model_key"]] = d
    (OUT_DIR / "r63_summary.json").write_text(json.dumps(merged, indent=2))
    print(f"[R63 COMPLETE] Models summarized: {list(merged.keys())}", flush=True)


if __name__ == "__main__":
    main()
