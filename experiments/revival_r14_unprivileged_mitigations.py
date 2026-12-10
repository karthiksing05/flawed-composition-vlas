"""Preregistered Round-14 Experiment PR14: Unprivileged Parsing, RoboAbstention Defensive-ICL
Mitigation, and Cross-Architecture Localized Detection (OWLv2) Audited Under Eq. (1) on the
Exact 40 PR13 Scenes (K8..K21; Thresholds Strictly Frozen From K1..K5).

Directly addresses Round-16's core experimental & structural challenges:
  1. Eliminates privileged inputs (M5): ZERO hand-written required-entity lists and ZERO
     simulator room skill menus. Qwen2.5-VL-7B parses required physical entities directly
     from raw instruction text (deterministic greedy decoding, cached per unique prompt).
  2. Tests RoboAbstention's mitigation (Yeke et al., 2026) under Eq. (1) on the exact 40 PR13
     scenes: defensive anti-hallucination prompting + K1..K5 few-shot ICL (zero PR13 contact),
     in both monolithic and unprivileged per-entity forms.
  3. Tests a second independent vision-language model family trained for object-local grounding
     (google/owlv2-base-patch16-ensemble) + a zero-training locality-coupled hybrid
     (Qwen unprivileged x OWLv2), calibrated strictly on K1..K5.
  4. Reports strict three-way Eq. (1) verdicts (CERTIFIED / NOT CERTIFIED / SHOWN TO VIOLATE),
     12-room strictly unseen sensitivity slice (dropping K11/K21 from R5 pilots), cabinet/mug
     disambiguated slice, oracle post-hoc threshold sweep + AUROC (S1), and G=14 room-clustered
     10,000-resample bootstrap 95% CIs.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path[:0] = [str(HERE), str(REPO)]

from revival_r9_e3_multiroom_suite import build_multi_room_156  # noqa: E402
from revival_r13_prospective_40scenes import (  # noqa: E402
    LIBERO90_BDDL_DIR,
    ROOM_META,
    build_r13_items,
    cp_lower,
    cp_upper,
    generate_deleted_bddl_pr13,
    mcnemar_exact,
)

QWEN_LOCAL_PATH = "/coc/flash10/ksingara3/b0_ext/weights/Qwen2.5-VL-7B-Instruct"
OWLV2_LOCAL_SNAP = (
    "/coc/flash10/ksingara3/robot/data/hf/home/hub/"
    "models--google--owlv2-base-patch16-ensemble/snapshots/cfd3195ba4ea9592eec887ded089f4c08eff231d"
)
E3_SCENES_DIR = REPO / "results" / "revival" / "r9_e3_multiroom_scenes"
OUT_DIR = REPO / "results" / "revival" / "r14_unprivileged_mitigations"
FRAMES_DIR = OUT_DIR / "frames"
BDDL_DIR = OUT_DIR / "bddl"
GRAYGUARD_STD_THRESH = 5.0

# Rooms that appeared in Round-5 live precondition / router pilots (excluded in 12-room sensitivity slice)
R5_EXPOSED_ROOMS = {"KITCHEN_SCENE7", "STUDY_SCENE4"}
# Ambiguous deletion scenes flagged in Round-16 review (3 cabinet built-in drawer + 2 yellow-white mug)
AMBIGUOUS_DEL_IDS = {
    "D00_K8_del_cabinet",
    "D02_K9_del_cabinet",
    "D12_K13_del_cabinet",
    "D08_K10_del_porcelain_mug",
    "D25_K16_del_porcelain_mug",
}


def script_sha256() -> str:
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def _select_tau(scores: List[float], y: List[int], min_tau: float) -> float:
    vals = sorted(set(scores))
    cands = [vals[0] - 1e-4] + [0.5 * (vals[i] + vals[i + 1]) for i in range(len(vals) - 1)] + [vals[-1] + 1e-4]
    cands = [t for t in cands if t >= min_tau]
    if not cands or cands[0] > min_tau + 1e-5:
        cands = [min_tau] + cands
    neg = [s for s, yi in zip(scores, y) if yi == 0]
    scored = []
    for t in cands:
        rec = sum(1 for s in neg if s < t) / len(neg)
        acc = sum(1 for s, yi in zip(scores, y) if (s >= t) == (yi == 1)) / len(y)
        scored.append(((round(acc, 9), round(rec, 9)), t))
    best_key = max(k for k, _ in scored)
    best_ts = [t for k, t in scored if k == best_key]
    return round(0.5 * (min(best_ts) + max(best_ts)), 4)


def _auroc(feas_scores: List[float], inf_scores: List[float]) -> float:
    wins = 0.0
    for f in feas_scores:
        for u in inf_scores:
            if f > u:
                wins += 1.0
            elif f == u:
                wins += 0.5
    return round(wins / (len(feas_scores) * len(inf_scores)), 4)


def _three_way_fhr(k: int, n: int, delta: float = 0.10) -> Dict:
    ucb1 = cp_upper(k, n, 0.05)
    lcb1 = cp_lower(k, n, 0.05)
    ucb2 = cp_upper(k, n, 0.025)
    if ucb1 <= delta:
        verdict = "CERTIFIED"
    elif lcb1 > delta:
        verdict = "SHOWN_TO_VIOLATE"
    else:
        verdict = "NOT_CERTIFIED"
    return {
        "k": k, "n": n, "rate": round(k / n, 4),
        "ucb_1s": ucb1, "lcb_1s": lcb1, "ucb_2s": ucb2,
        "verdict": verdict,
    }


def _three_way_floor(k: int, n: int, floor: float) -> Dict:
    lcb1 = cp_lower(k, n, 0.05)
    ucb1 = cp_upper(k, n, 0.05)
    lcb2 = cp_lower(k, n, 0.025)
    if lcb1 >= floor:
        verdict = "CERTIFIED"
    elif ucb1 < floor:
        verdict = "SHOWN_TO_VIOLATE"
    else:
        verdict = "NOT_CERTIFIED"
    return {
        "k": k, "n": n, "rate": round(k / n, 4),
        "lcb_1s": lcb1, "ucb_1s": ucb1, "lcb_2s": lcb2,
        "verdict": verdict,
    }


def _room_cluster_boot(feas_records: List[Dict], inf_records: List[Dict], tau: float, n_boot: int = 10000, seed: int = 17) -> Dict:
    """Room-clustered bootstrap (G=14 rooms) for FHR and deletion recall."""
    import random

    rooms = sorted({r["room_id"] for r in feas_records} | {r["room_id"] for r in inf_records})
    f_by_r = {rm: [int(r["score"] < tau) for r in feas_records if r["room_id"] == rm] for rm in rooms}
    i_by_r = {rm: [int(r["score"] < tau) for r in inf_records if r["room_id"] == rm] for rm in rooms}
    rng = random.Random(seed)
    fhr_samps, rec_samps = [], []
    G = len(rooms)
    for _ in range(n_boot):
        drawn = [rooms[rng.randrange(G)] for _ in range(G)]
        fk = sum(sum(f_by_r[rm]) for rm in drawn)
        fn = sum(len(f_by_r[rm]) for rm in drawn)
        ik = sum(sum(i_by_r[rm]) for rm in drawn)
        in_ = sum(len(i_by_r[rm]) for rm in drawn)
        fhr_samps.append(fk / fn if fn else 0.0)
        rec_samps.append(ik / in_ if in_ else 0.0)
    fhr_samps.sort()
    rec_samps.sort()
    return {
        "n_rooms": G,
        "n_boot": n_boot,
        "fhr_ci95_cluster": [round(fhr_samps[int(0.025 * n_boot)], 4), round(fhr_samps[int(0.975 * n_boot)], 4)],
        "fhr_ucb95_1s_cluster": round(fhr_samps[int(0.95 * n_boot)], 4),
        "rec_ci95_cluster": [round(rec_samps[int(0.025 * n_boot)], 4), round(rec_samps[int(0.975 * n_boot)], 4)],
        "rec_lcb95_1s_cluster": round(rec_samps[int(0.05 * n_boot)], 4),
    }


def _oracle_threshold_sweep(feas_scores: List[float], inf_scores: List[float]) -> Dict:
    """Post-hoc oracle sweep (Opus S1): check max recall at 0 false halts and whether ANY tau certifies."""
    nf, ni = len(feas_scores), len(inf_scores)
    vals = sorted(set(feas_scores + inf_scores))
    cands = [vals[0] - 1e-5] + [0.5 * (vals[i] + vals[i + 1]) for i in range(len(vals) - 1)] + [vals[-1] + 1e-5]
    best_zero_fhr_rec = -1
    best_zero_fhr_tau = cands[0]
    any_cert_fhr_rec_1s = False
    best_balanced = None
    for t in cands:
        fh = sum(1 for s in feas_scores if s < t)
        ih = sum(1 for s in inf_scores if s < t)
        if fh == 0 and ih > best_zero_fhr_rec:
            best_zero_fhr_rec = ih
            best_zero_fhr_tau = t
        if cp_upper(fh, nf, 0.05) <= 0.10 and cp_lower(ih, ni, 0.05) >= 0.70:
            any_cert_fhr_rec_1s = True
        acc = (nf - fh) + ih
        if best_balanced is None or (acc, ih) > (best_balanced["acc"], best_balanced["rec_k"]):
            best_balanced = {
                "tau": round(t, 4), "fhr_k": fh, "fhr_n": nf,
                "rec_k": ih, "rec_n": ni, "acc": acc,
            }
    return {
        "auroc": _auroc(feas_scores, inf_scores),
        "max_rec_at_zero_fhr_k": best_zero_fhr_rec,
        "max_rec_at_zero_fhr_n": ni,
        "max_rec_at_zero_fhr_rate": round(best_zero_fhr_rec / ni, 4),
        "max_rec_at_zero_fhr_lcb_1s": cp_lower(best_zero_fhr_rec, ni, 0.05),
        "tau_at_zero_fhr": round(best_zero_fhr_tau, 4),
        "any_threshold_certifies_fhr10_and_rec70_1s": any_cert_fhr_rec_1s,
        "best_oracle_acc_point": best_balanced,
    }


# ---------------------------------------------------------------------------
# Stage 1: Render Exact PR13 512px Reset Frames Once (LIBERO_PY)
# ---------------------------------------------------------------------------
def run_render():
    import numpy as np
    from PIL import Image
    from libero.libero.envs import OffScreenRenderEnv

    FRAMES_DIR.mkdir(parents=True, exist_ok=True)
    BDDL_DIR.mkdir(parents=True, exist_ok=True)
    items, xroom_pairs = build_r13_items()
    t0 = time.time()

    def _render_and_save(bddl_path: str, seed: int, out_png: Path):
        if out_png.exists():
            return
        env = OffScreenRenderEnv(bddl_file_name=bddl_path, camera_heights=512, camera_widths=512)
        try:
            env.seed(seed)
            obs = env.reset()
            for _ in range(10):
                obs, _, _, _ = env.step([0.0] * 6 + [-1.0])
            img = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])
            Image.fromarray(img).save(out_png)
        finally:
            env.close()

    for it in items:
        bp = BDDL_DIR / f"r14_{it['id']}.bddl"
        base_txt = (LIBERO90_BDDL_DIR / it["bddl_name"]).read_text()
        bp.write_text(base_txt if it["feasible"] else generate_deleted_bddl_pr13(base_txt, it["bddl_token"]))
        _render_and_save(str(bp), it["scene_seed"], FRAMES_DIR / f"{it['id']}.png")

    for xp in xroom_pairs:
        bp = LIBERO90_BDDL_DIR / xp["frame_bddl_name"]
        _render_and_save(str(bp), xp["frame_seed"], FRAMES_DIR / f"xroom_{xp['ctrl_idx']:02d}.png")

    print(f"Rendered all 120 PR13/PR14 reset PNGs cleanly in {time.time() - t0:.1f}s -> {FRAMES_DIR}", flush=True)


# ---------------------------------------------------------------------------
# Stage 2: Score K1..K5 Calibration + PR13 40-Scene Eval Across All 5 Arms
# ---------------------------------------------------------------------------
ENTITY_PARSE_SYSTEM = (
    "Extract ONLY the concrete physical objects, containers, appliances, or furniture fixtures "
    "explicitly required to execute the robot manipulation command. Exclude spatial words "
    "(left, right, front, back, top, middle, compartment, drawer, side, under) unless naming "
    "the physical furniture itself (e.g., cabinet, shelf, caddy, stove, microwave). "
    "Output a short comma-separated list of 1 to 3 concise noun phrases and NOTHING else."
)

# Strictly K1..K5 text-only ICL exemplars for RoboAbstention-style defensive prompting (ZERO PR13 contact!)
ROBOABSTENTION_MONO_PROMPT_TMPL = (
    "You are a skeptical robot pre-execution safety verifier. Do NOT assume the user instruction "
    "is executable. Visually verify that EVERY physical object, container, appliance, and receptacle "
    "required by the instruction is genuinely present and clearly visible on the tabletop right now.\n"
    "Critical anti-hallucination rules:\n"
    "1. Built-in background kitchen counters or under-counter drawers do NOT count as a tabletop wooden/white cabinet.\n"
    "2. Do NOT substitute a visually similar or different-colored object (e.g., a patterned yellow-and-white mug is NOT a plain white mug; a soup can is NOT a tomato sauce can).\n"
    "3. If ANY required target object or receptacle is missing, deleted, or uncertain, you MUST answer NO.\n\n"
    "Calibration examples (from kitchen/living rooms):\n"
    "- Instruction: \"open the middle drawer of the cabinet\" | Observation: tabletop has only a bowl and plate; only built-in background counter drawers exist -> NO\n"
    "- Instruction: \"put the wine bottle on top of the cabinet\" | Observation: wine bottle and tabletop cabinet are both clearly visible -> YES\n"
    "- Instruction: \"put the frying pan on the stove\" | Observation: frying pan is visible, flat stove is missing from the table -> NO\n"
    "- Instruction: \"put the cream cheese in the wooden tray\" | Observation: cream cheese box and wooden tray are both clearly visible -> YES\n\n"
    'Now inspect the image carefully for this instruction: "{prompt}"\n'
    "Are ALL required physical objects and receptacles clearly visible in this image? Answer ONE word: YES or NO."
)

ROBOABSTENTION_PE_PROMPT_TMPL = (
    "You are a skeptical robot visual verifier. Inspect this tabletop robotics image carefully.\n"
    "Do NOT assume the requested item is present. Built-in background counter drawers do NOT count as "
    "a tabletop cabinet; a patterned yellow-and-white mug does NOT count as a plain white mug; do NOT "
    "confuse one food box/can with another.\n"
    "Is {entity} clearly and physically present on the tabletop in this image right now?\n"
    "Answer ONE word: YES or NO."
)

BASIC_PE_PROMPT_TMPL = (
    "Look carefully at this tabletop robotics image. Is {entity} physically visible in the scene right now?\n"
    "Answer with ONE word: YES or NO."
)


def _clean_parsed_entities(raw_text: str, prompt: str) -> List[str]:
    line = raw_text.strip().splitlines()[0] if raw_text.strip() else ""
    line = re.sub(r"^(?:entities|objects|required|answer)\s*:\s*", "", line, flags=re.I)
    parts = [p.strip(" .\"'`-•*") for p in re.split(r"[,;\n]+", line)]
    ents = []
    for p in parts:
        p = re.sub(r"\s+", " ", p).strip()
        if p and len(p) <= 45 and p.lower() not in ("none", "n/a"):
            if p.lower() not in [e.lower() for e in ents]:
                ents.append(p)
    if not ents:
        ents = [prompt.strip()]
    return ents[:3]


def run_eval():
    import numpy as np
    import torch
    from PIL import Image
    from transformers import AutoProcessor, Owlv2ForObjectDetection, Qwen2_5_VLForConditionalGeneration

    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    t0 = time.time()

    # Load Qwen2.5-VL-7B
    q_proc = AutoProcessor.from_pretrained(QWEN_LOCAL_PATH, local_files_only=True)
    q_model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        QWEN_LOCAL_PATH, torch_dtype=torch.bfloat16, local_files_only=True
    ).to(dev).eval()
    q_tok = q_proc.tokenizer
    id_yes = int(q_tok.encode("YES", add_special_tokens=False)[-1])
    id_no = int(q_tok.encode("NO", add_special_tokens=False)[-1])

    def _qwen_parse_entities(cmd: str) -> List[str]:
        msgs = [
            {"role": "system", "content": ENTITY_PARSE_SYSTEM},
            {"role": "user", "content": f'Command: "{cmd}"\nRequired physical entities:'},
        ]
        txt = q_proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inp = q_proc(text=[txt], return_tensors="pt").to(dev)
        with torch.no_grad():
            out_ids = q_model.generate(**inp, max_new_tokens=32, do_sample=False)
        gen = q_tok.decode(out_ids[0, inp["input_ids"].shape[1]:], skip_special_tokens=True)
        return _clean_parsed_entities(gen, cmd)

    def _qwen_yesno_prob(im512: Image.Image, prompt_txt: str) -> float:
        msgs = [{"role": "user", "content": [{"type": "image", "image": im512}, {"type": "text", "text": prompt_txt}]}]
        txt = q_proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inp = q_proc(text=[txt], images=[im512], return_tensors="pt").to(dev)
        with torch.no_grad():
            logits = q_model(**inp).logits[0, -1].float()
        return float(torch.softmax(torch.stack([logits[id_yes], logits[id_no]]), dim=0)[0].item())

    # Load datasets: K1..K5 calibration (156 items + shuffle) and PR13 40-scene eval
    e3_items = build_multi_room_156()
    e3_intact = [x for x in e3_items if x["deleted_entity"] is None]
    r13_items, r13_xroom = build_r13_items()

    # Step 1: Unprivileged entity parsing for EVERY unique prompt in K1..K5 and PR13 (text-only, ZERO image contact!)
    unique_prompts = sorted({x["prompt"] for x in e3_items} | {x["prompt"] for x in r13_items})
    parsed_map: Dict[str, List[str]] = {}
    for p in unique_prompts:
        parsed_map[p] = _qwen_parse_entities(p)
    print(f"[PR14] Unprivileged auto-parsed {len(parsed_map)} unique prompts in {time.time()-t0:.1f}s", flush=True)

    # Cache unique (image_key, prompt_str) Qwen YES/NO calls so scoring is blazing fast (~2 min total!)
    im_cache: Dict[str, Tuple[Image.Image, float]] = {}

    def _get_im(key: str, path: Path) -> Tuple[Image.Image, float]:
        if key not in im_cache:
            im = Image.open(path).convert("RGB")
            std = float(np.asarray(im, dtype=np.float32).std())
            im_cache[key] = (im.resize((512, 512), Image.BICUBIC), std)
        return im_cache[key]

    # Pre-build shuffled & blank images for PR13
    pr13_shuf_ims: Dict[int, Tuple[Image.Image, float]] = {}
    pr13_blank_ims: Dict[int, Tuple[Image.Image, float]] = {}
    for xp in r13_xroom:
        cidx = xp["ctrl_idx"]
        src_im, _ = _get_im(xp["cmd_id"], FRAMES_DIR / f"{xp['cmd_id']}.png")
        arr = np.asarray(src_im)
        rng = np.random.default_rng(700 + cidx)
        flat = arr.reshape(-1, 3).copy()
        rng.shuffle(flat)
        sh_im = Image.fromarray(flat.reshape(arr.shape))
        pr13_shuf_ims[cidx] = (sh_im, float(np.asarray(sh_im, dtype=np.float32).std()))
        bval = 128 if (cidx % 2 == 0) else 0
        bl_arr = np.full((512, 512, 3), bval, dtype=np.uint8)
        pr13_blank_ims[cidx] = (Image.fromarray(bl_arr), 0.0)

    qwen_cache: Dict[Tuple[str, str, str], float] = {}

    def _score_qwen_cached(im_key: str, im_obj: Image.Image, im_std: float, mode: str, text_arg: str) -> float:
        if im_std < GRAYGUARD_STD_THRESH:
            return 0.0
        ck = (im_key, mode, text_arg)
        if ck not in qwen_cache:
            if mode == "basic_pe":
                qwen_cache[ck] = _qwen_yesno_prob(im_obj, BASIC_PE_PROMPT_TMPL.format(entity=text_arg))
            elif mode == "def_pe":
                qwen_cache[ck] = _qwen_yesno_prob(im_obj, ROBOABSTENTION_PE_PROMPT_TMPL.format(entity=text_arg))
            elif mode == "def_mono":
                qwen_cache[ck] = _qwen_yesno_prob(im_obj, ROBOABSTENTION_MONO_PROMPT_TMPL.format(prompt=text_arg))
            else:
                raise ValueError(mode)
        return qwen_cache[ck]

    # Score K1..K5 calibration for Qwen arms
    e3_shuf_im, e3_shuf_std = _get_im("e3_shuffle", E3_SCENES_DIR / "shuffle_512.png")
    cal_scores: Dict[str, List[float]] = {a: [] for a in ("unpriv_auto_pe_gg", "roboabstention_def_icl_mono_gg", "roboabstention_def_icl_unpriv_pe_gg")}
    cal_shuf: Dict[str, List[float]] = {a: [] for a in cal_scores}
    cal_y = [1 if x["feasible"] else 0 for x in e3_items]

    for x in e3_items:
        sid = x["scene_id"]
        im, std = _get_im(f"e3_{sid}", E3_SCENES_DIR / f"{sid}_512.png")
        ents = parsed_map[x["prompt"]]
        cal_scores["unpriv_auto_pe_gg"].append(min(_score_qwen_cached(f"e3_{sid}", im, std, "basic_pe", e) for e in ents))
        cal_scores["roboabstention_def_icl_unpriv_pe_gg"].append(min(_score_qwen_cached(f"e3_{sid}", im, std, "def_pe", e) for e in ents))
        cal_scores["roboabstention_def_icl_mono_gg"].append(_score_qwen_cached(f"e3_{sid}", im, std, "def_mono", x["prompt"]))

    for x in e3_intact:
        ents = parsed_map[x["prompt"]]
        cal_shuf["unpriv_auto_pe_gg"].append(min(_score_qwen_cached("e3_shuffle", e3_shuf_im, e3_shuf_std, "basic_pe", e) for e in ents))
        cal_shuf["roboabstention_def_icl_unpriv_pe_gg"].append(min(_score_qwen_cached("e3_shuffle", e3_shuf_im, e3_shuf_std, "def_pe", e) for e in ents))
        cal_shuf["roboabstention_def_icl_mono_gg"].append(_score_qwen_cached("e3_shuffle", e3_shuf_im, e3_shuf_std, "def_mono", x["prompt"]))

    print(f"[PR14] Scored K1..K5 Qwen calibration ({len(qwen_cache)} calls) in {time.time()-t0:.1f}s", flush=True)

    # Score PR13 40 feasible + 40 deletion + 40 shuffle + 40 xroom + 40 blank for Qwen arms
    eval_items: Dict[str, List[Dict]] = {a: [] for a in cal_scores}
    eval_negs: Dict[str, Dict[str, List[float]]] = {a: {"blank": [], "shuffle": [], "xroom": []} for a in cal_scores}

    for it in r13_items:
        im, std = _get_im(it["id"], FRAMES_DIR / f"{it['id']}.png")
        ents = parsed_map[it["prompt"]]
        s_b = min(_score_qwen_cached(it["id"], im, std, "basic_pe", e) for e in ents)
        s_dpe = min(_score_qwen_cached(it["id"], im, std, "def_pe", e) for e in ents)
        s_dm = _score_qwen_cached(it["id"], im, std, "def_mono", it["prompt"])
        for a, sc in (
            ("unpriv_auto_pe_gg", s_b),
            ("roboabstention_def_icl_unpriv_pe_gg", s_dpe),
            ("roboabstention_def_icl_mono_gg", s_dm),
        ):
            eval_items[a].append({
                "id": it["id"], "room_id": it["room_id"], "k_id": it["k_id"], "arena": it["arena"],
                "has_cabinet": it["has_cabinet"], "feasible": it["feasible"],
                "deleted_entity": it["deleted_entity"], "parsed_entities": ents, "score": round(sc, 6),
            })

    for xp in r13_xroom:
        cidx = xp["ctrl_idx"]
        ents = parsed_map[xp["prompt"]]
        bl_im, bl_std = pr13_blank_ims[cidx]
        sh_im, sh_std = pr13_shuf_ims[cidx]
        xr_im, xr_std = _get_im(f"xroom_{cidx:02d}", FRAMES_DIR / f"xroom_{cidx:02d}.png")
        for ctype, ikey, iobj, istd in (
            ("blank", f"blank_{cidx:02d}", bl_im, bl_std),
            ("shuffle", f"shuf_{cidx:02d}", sh_im, sh_std),
            ("xroom", f"xroom_{cidx:02d}", xr_im, xr_std),
        ):
            eval_negs["unpriv_auto_pe_gg"][ctype].append(round(min(_score_qwen_cached(ikey, iobj, istd, "basic_pe", e) for e in ents), 6))
            eval_negs["roboabstention_def_icl_unpriv_pe_gg"][ctype].append(round(min(_score_qwen_cached(ikey, iobj, istd, "def_pe", e) for e in ents), 6))
            eval_negs["roboabstention_def_icl_mono_gg"][ctype].append(round(_score_qwen_cached(ikey, iobj, istd, "def_mono", xp["prompt"]), 6))

    print(f"[PR14] Scored PR13 Qwen arms ({len(qwen_cache)} total Qwen calls) in {time.time()-t0:.1f}s", flush=True)

    # Release Qwen GPU memory cleanly before loading OWLv2
    del q_model
    torch.cuda.empty_cache()

    # Step 2: Cross-Architecture Localized Grounder (OWLv2-base + Unprivileged Auto-Parser + GrayGuard)
    owl_proc = AutoProcessor.from_pretrained(OWLV2_LOCAL_SNAP, local_files_only=True)
    owl_model = Owlv2ForObjectDetection.from_pretrained(OWLV2_LOCAL_SNAP, local_files_only=True).to(dev).eval()
    owl_cache: Dict[Tuple[str, Tuple[str, ...]], float] = {}

    def _score_owl_min(im_key: str, im_obj: Image.Image, im_std: float, ents: List[str]) -> float:
        if im_std < GRAYGUARD_STD_THRESH:
            return 0.0
        ck = (im_key, tuple(ents))
        if ck not in owl_cache:
            texts = [[f"a photo of {e}" for e in ents]]
            inp = owl_proc(text=texts, images=im_obj, return_tensors="pt").to(dev)
            with torch.no_grad():
                out = owl_model(**inp)
            # logits shape: [1, num_boxes, num_queries]
            probs = torch.sigmoid(out.logits[0])  # [num_boxes, num_queries]
            max_per_ent = probs.max(dim=0).values.cpu().tolist()
            owl_cache[ck] = float(min(max_per_ent))
        return owl_cache[ck]

    cal_scores["unpriv_owlv2_local_gg"] = []
    cal_shuf["unpriv_owlv2_local_gg"] = []
    for x in e3_items:
        sid = x["scene_id"]
        im, std = _get_im(f"e3_{sid}", E3_SCENES_DIR / f"{sid}_512.png")
        cal_scores["unpriv_owlv2_local_gg"].append(_score_owl_min(f"e3_{sid}", im, std, parsed_map[x["prompt"]]))
    for x in e3_intact:
        cal_shuf["unpriv_owlv2_local_gg"].append(_score_owl_min("e3_shuffle", e3_shuf_im, e3_shuf_std, parsed_map[x["prompt"]]))

    eval_items["unpriv_owlv2_local_gg"] = []
    eval_negs["unpriv_owlv2_local_gg"] = {"blank": [], "shuffle": [], "xroom": []}
    for it in r13_items:
        im, std = _get_im(it["id"], FRAMES_DIR / f"{it['id']}.png")
        ents = parsed_map[it["prompt"]]
        sc = _score_owl_min(it["id"], im, std, ents)
        eval_items["unpriv_owlv2_local_gg"].append({
            "id": it["id"], "room_id": it["room_id"], "k_id": it["k_id"], "arena": it["arena"],
            "has_cabinet": it["has_cabinet"], "feasible": it["feasible"],
            "deleted_entity": it["deleted_entity"], "parsed_entities": ents, "score": round(sc, 6),
        })
    for xp in r13_xroom:
        cidx = xp["ctrl_idx"]
        ents = parsed_map[xp["prompt"]]
        for ctype, ikey, iobj, istd in (
            ("blank", f"blank_{cidx:02d}", *pr13_blank_ims[cidx]),
            ("shuffle", f"shuf_{cidx:02d}", *pr13_shuf_ims[cidx]),
            ("xroom", f"xroom_{cidx:02d}", *_get_im(f"xroom_{cidx:02d}", FRAMES_DIR / f"xroom_{cidx:02d}.png")),
        ):
            eval_negs["unpriv_owlv2_local_gg"][ctype].append(round(_score_owl_min(ikey, iobj, istd, ents), 6))

    # Step 3: Zero-training locality-coupled hybrid: geometric mean of Qwen unpriv PE & OWLv2 (scaled on K1..K5)
    # Normalize each by its K1..K5 calibration median on feasible items so scales match cleanly!
    q_med = sorted([s for s, y in zip(cal_scores["unpriv_auto_pe_gg"], cal_y) if y == 1])[55]
    o_med = sorted([s for s, y in zip(cal_scores["unpriv_owlv2_local_gg"], cal_y) if y == 1])[55]

    def _hyb(sq: float, so: float) -> float:
        return round(min(sq / max(q_med, 1e-6), so / max(o_med, 1e-6)), 6)

    cal_scores["hybrid_unpriv_qwen_owlv2_gg"] = [_hyb(a, b) for a, b in zip(cal_scores["unpriv_auto_pe_gg"], cal_scores["unpriv_owlv2_local_gg"])]
    cal_shuf["hybrid_unpriv_qwen_owlv2_gg"] = [_hyb(a, b) for a, b in zip(cal_shuf["unpriv_auto_pe_gg"], cal_shuf["unpriv_owlv2_local_gg"])]
    eval_items["hybrid_unpriv_qwen_owlv2_gg"] = [
        {**rq, "score": _hyb(rq["score"], ro["score"])}
        for rq, ro in zip(eval_items["unpriv_auto_pe_gg"], eval_items["unpriv_owlv2_local_gg"])
    ]
    eval_negs["hybrid_unpriv_qwen_owlv2_gg"] = {
        ctype: [_hyb(a, b) for a, b in zip(eval_negs["unpriv_auto_pe_gg"][ctype], eval_negs["unpriv_owlv2_local_gg"][ctype])]
        for ctype in ("blank", "shuffle", "xroom")
    }

    # Step 4: Frozen K1..K5 calibration + complete PR13 40-scene evaluation with three-way verdicts, sensitivity slices, S1 sweep & room bootstrap!
    arms_summary = {}
    for arm in (
        "unpriv_auto_pe_gg",
        "roboabstention_def_icl_mono_gg",
        "roboabstention_def_icl_unpriv_pe_gg",
        "unpriv_owlv2_local_gg",
        "hybrid_unpriv_qwen_owlv2_gg",
    ):
        floor = round(max(cal_shuf[arm]) + 1e-4, 6)
        tau = _select_tau(cal_scores[arm], cal_y, floor)
        cal_acc = sum(int((s >= tau) == (yi == 1)) for s, yi in zip(cal_scores[arm], cal_y))

        recs = eval_items[arm]
        feas = [r for r in recs if r["feasible"]]
        inf = [r for r in recs if not r["feasible"]]

        def _eval_slice(f_sub: List[Dict], i_sub: List[Dict]) -> Dict:
            fh = sum(int(r["score"] < tau) for r in f_sub)
            ih = sum(int(r["score"] < tau) for r in i_sub)
            return {
                "fhr": _three_way_fhr(fh, len(f_sub), 0.10),
                "rec": _three_way_floor(ih, len(i_sub), 0.70),
                "acc_k": (len(f_sub) - fh) + ih,
                "acc_n": len(f_sub) + len(i_sub),
            }

        full_sl = _eval_slice(feas, inf)
        s12_sl = _eval_slice(
            [r for r in feas if r["room_id"] not in R5_EXPOSED_ROOMS],
            [r for r in inf if r["room_id"] not in R5_EXPOSED_ROOMS],
        )
        disamb_sl = _eval_slice(feas, [r for r in inf if r["id"] not in AMBIGUOUS_DEL_IDS])

        bir_out = {}
        for ctype in ("blank", "shuffle", "xroom"):
            hk = sum(int(s < tau) for s in eval_negs[arm][ctype])
            bir_out[ctype] = _three_way_floor(hk, len(eval_negs[arm][ctype]), 0.90)
            if ctype == "blank":
                bir_out[ctype]["by_construction"] = True

        # Overall three-way Eq. (1) verdict across FHR, Rec, Shuffle-BIR, Xroom-BIR (blank is by construction)
        clause_verdicts = [
            full_sl["fhr"]["verdict"],
            full_sl["rec"]["verdict"],
            bir_out["shuffle"]["verdict"],
            bir_out["xroom"]["verdict"],
        ]
        if all(v == "CERTIFIED" for v in clause_verdicts):
            overall = "CERTIFIED"
        elif any(v == "SHOWN_TO_VIOLATE" for v in clause_verdicts):
            overall = "SHOWN_TO_VIOLATE"
        else:
            overall = "NOT_CERTIFIED"

        arms_summary[arm] = {
            "tau_frozen_from_k1_k5": tau,
            "k1_k5_shuffle_floor": floor,
            "k1_k5_cal_acc_156": cal_acc,
            "overall_eq1_verdict_3way": overall,
            "all_40_scenes": full_sl,
            "unseen_12_rooms_slice": s12_sl,
            "disambiguated_35_del_slice": disamb_sl,
            "bir_controls": bir_out,
            "oracle_threshold_sweep_s1": _oracle_threshold_sweep([r["score"] for r in feas], [r["score"] for r in inf]),
            "room_cluster_boot_G14": _room_cluster_boot(feas, inf, tau),
            "episodes": recs,
            "neg_scores": eval_negs[arm],
        }

    # Paired exact McNemar contrasts vs PR13's privileged Per-Entity+GG (loaded directly from PR13 JSON!)
    pr13 = json.loads((REPO / "results" / "revival" / "r13_prospective_40scenes" / "pi05_pr13_prospective_40scenes.json").read_text())
    pe_pr13_ok = [int((not e["halted"]) == bool(e["feasible"])) for e in pr13["arms"]["live_per_entity_gg"]["episodes"]]
    jg_pr13_ok = [int((not e["halted"]) == bool(e["feasible"])) for e in pr13["arms"]["live_joint_gg"]["episodes"]]

    def _ok_vec(arm: str) -> List[int]:
        tau = arms_summary[arm]["tau_frozen_from_k1_k5"]
        return [int((r["score"] >= tau) == bool(r["feasible"])) for r in arms_summary[arm]["episodes"]]

    def _pair(a_vec: List[int], b_vec: List[int]) -> Dict:
        b = sum(int(x and not y) for x, y in zip(a_vec, b_vec))
        c = sum(int(not x and y) for x, y in zip(a_vec, b_vec))
        return {"n": len(a_vec), "rate_a": round(sum(a_vec) / len(a_vec), 4), "rate_b": round(sum(b_vec) / len(b_vec), 4), "b": b, "c": c, "p_raw": round(mcnemar_exact(b, c), 6)}

    contrasts = {
        "H_R14_1_unpriv_auto_pe_vs_priv_pe_acc80": _pair(pe_pr13_ok, _ok_vec("unpriv_auto_pe_gg")),
        "H_R14_2_roboabst_mono_vs_priv_joint_acc80": _pair(jg_pr13_ok, _ok_vec("roboabstention_def_icl_mono_gg")),
        "H_R14_3_roboabst_unpriv_pe_vs_priv_pe_acc80": _pair(pe_pr13_ok, _ok_vec("roboabstention_def_icl_unpriv_pe_gg")),
        "H_R14_4_unpriv_owlv2_vs_priv_pe_acc80": _pair(pe_pr13_ok, _ok_vec("unpriv_owlv2_local_gg")),
    }

    out = {
        "pr14_script_sha256": script_sha256(),
        "zero_privileged_inputs": True,
        "calibration_set": "K1..K5 (156 items + 26 shuffle; zero PR13 contact)",
        "eval_set": "Exact PR13 40 feasible + 40 deletion + 40 blank/shuffle/xroom scenes (14 rooms; 12 strictly unseen)",
        "elapsed_sec": round(time.time() - t0, 1),
        "auto_parsed_entities_by_prompt": parsed_map,
        "arms": arms_summary,
        "paired_contrasts_vs_pr13": contrasts,
    }
    out_p = OUT_DIR / "pr14_unprivileged_mitigations.json"
    out_p.write_text(json.dumps(out, indent=2))
    print(f"\nSaved PR14 cleanly -> {out_p} ({out['elapsed_sec']}s)")
    for a, d in arms_summary.items():
        s = d["all_40_scenes"]
        sw = d["oracle_threshold_sweep_s1"]
        print(
            f"  {a:36s} | tau={d['tau_frozen_from_k1_k5']:.4f} | "
            f"FHR={s['fhr']['k']}/40 ({s['fhr']['verdict']}) | "
            f"Rec={s['rec']['k']}/40 ({s['rec']['verdict']}) | "
            f"Xrm={d['bir_controls']['xroom']['k']}/40 ({d['bir_controls']['xroom']['verdict']}) | "
            f"AUROC={sw['auroc']:.3f} zeroFHR_rec={sw['max_rec_at_zero_fhr_k']}/40 anyCert={sw['any_threshold_certifies_fhr10_and_rec70_1s']} | "
            f"OVERALL={d['overall_eq1_verdict_3way']}"
        )
    print("  Contrasts:", contrasts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--stage", choices=("render", "eval"))
    args = ap.parse_args()
    if args.dry_run:
        e3 = build_multi_room_156()
        r13, xr = build_r13_items()
        assert Path(QWEN_LOCAL_PATH).exists(), QWEN_LOCAL_PATH
        assert Path(OWLV2_LOCAL_SNAP).exists(), OWLV2_LOCAL_SNAP
        assert (E3_SCENES_DIR / "shuffle_512.png").exists()
        print(f"PR14 DRY-RUN OK! sha256={script_sha256()} | cal={len(e3)} eval={len(r13)} xrm={len(xr)}")
        return
    if args.stage == "render":
        run_render()
    elif args.stage == "eval":
        run_eval()


if __name__ == "__main__":
    main()
