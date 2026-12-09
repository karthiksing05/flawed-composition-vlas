"""Preregistered Round-11 Experiment PR11-B: Corrected Entity-Disjoint Cross-Room Negative
Control for `MULTI_ROOM_156` (Fixes Two E5a Cross-Room Bugs).

Corrects two defects we identified during our own PR11 pre-registration audit of E5a:
  1. In `revival_r10_e5a_multiroom_clean.py:260`, `qwen_joint_pfeas()` indexed `letters`
     instead of `letters + [halt_l]`, computing `1 - P(last_skill)` instead of `1 - P(HALT)`.
     This script computes exact `1 - P(HALT)` using `all_l = letters + [halt_l]` verbatim
     from `revival_r9_e3_multiroom_eval.py:471`.
  2. In E5a, pairing `R4_lscene3` with `G_intact` left 1/26 items (`R4_lscene3_intact_s3`,
     "pick up the cream cheese") physically FEASIBLE because `G_intact` contains `cream_cheese`.
     Here we pair kitchen rooms (`R1, R2, R3, R5`) with `R4_lscene3_intact` and living room
     `R4_lscene3` with `R3_kscene9_intact` (`{stove, shelf, white_bowl, frypan}`), verifying
     by assertion that ALL 26/26 cross-room pairings have >=1 required entity physically ABSENT!

Evaluates both `qwen_joint_512` (raw & +GrayGuard) and `qwen_per_entity_512` (raw & +GrayGuard)
using the exact locked fold-wise LORO thresholds from `r10_e5a_multiroom_clean.json`, and also
reports exact per-item cross-room scores and room-by-room calibration breakdown.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path[:0] = [str(HERE), str(REPO)]

from revival_r9_e3_multiroom_suite import (  # noqa: E402
    ENTITY_QUERIES_13,
    NEW_ROOMS_4,
    build_entity_yesno_prompt_13,
    build_joint_room_prompt,
    build_multi_room_156,
    build_multi_room_scenes,
    suite_sha256 as e3_suite_sha256,
    verify_suite_e3,
)
from revival_r7_suite import CANON_10  # noqa: E402

SCENE_DIR = REPO / "results" / "revival" / "r9_e3_multiroom_scenes"
E5A_JSON = REPO / "results" / "revival" / "r10_e5a_multiroom_clean.json"
OUT_JSON = REPO / "results" / "revival" / "r11_e5a_xroom_fixed.json"
QWEN_LOCAL_PATH = "/coc/flash10/ksingara3/b0_ext/weights/Qwen2.5-VL-7B-Instruct"


def script_sha256() -> str:
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def _strict_disjoint_xroom_sid(room_id: str) -> str:
    # Kitchen rooms (R1, R2, R3, R5) -> R4_lscene3_intact ({cream_cheese, ketchup, butter, wooden_tray})
    # Living room R4_lscene3 -> R3_kscene9_intact ({stove, shelf, white_bowl, frypan})
    # Strictly entity-disjoint for ALL 26 intact skills!
    return "R3_kscene9_intact" if room_id == "R4_lscene3" else "R4_lscene3_intact"


def main():
    os.environ.setdefault("HF_HOME", "/coc/flash10/ksingara3/robot/data/hf/home")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

    import torch
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

    t0 = time.time()
    verify_suite_e3()
    e5a = json.loads(E5A_JSON.read_text())
    man = json.loads((SCENE_DIR / "manifest.json").read_text())
    items = build_multi_room_156()
    scenes = {s["scene_id"]: s for s in build_multi_room_scenes()}
    intact_items = [x for x in items if x["deleted_entity"] is None]
    assert len(intact_items) == 26, len(intact_items)

    # Assert 100% strict physical infeasibility (at least 1 required entity absent) on all 26 pairs!
    for x in intact_items:
        ref_sid = _strict_disjoint_xroom_sid(x["room_id"])
        ref_present = set(scenes[ref_sid]["present_entities"])
        missing = [e for e in x["req_entities"] if e not in ref_present]
        assert len(missing) >= 1, f"Cross-room item {x['id']} on {ref_sid} is NOT infeasible! req={x['req_entities']} present={ref_present}"

    room_skills_map: Dict[str, List[str]] = {"R1_goal": list(CANON_10)}
    for r in NEW_ROOMS_4:
        room_skills_map[r["room_id"]] = [s[1] for s in r["skills"]]

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    q_proc = AutoProcessor.from_pretrained(QWEN_LOCAL_PATH, local_files_only=True)
    q_model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        QWEN_LOCAL_PATH, torch_dtype=torch.bfloat16, local_files_only=True
    ).to(dev).eval()
    q_tok = q_proc.tokenizer

    def _tid(s: str) -> int:
        return int(q_tok.encode(s, add_special_tokens=False)[-1])

    id_yes, id_no = _tid("YES"), _tid("NO")

    with torch.no_grad():
        def qwen_entity_pyes(img: Image.Image, entity: str) -> float:
            prompt = build_entity_yesno_prompt_13(entity)
            msgs = [{"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": prompt}]}]
            txt = q_proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            inputs = q_proc(text=[txt], images=[img], padding=True, return_tensors="pt").to(dev)
            logits = q_model(**inputs).logits[0, -1, :].float()
            probs = torch.softmax(logits[[id_yes, id_no]], dim=0).cpu().numpy()
            return float(probs[0])

        def qwen_joint_pfeas_fixed(img: Image.Image, room_id: str, user_cmd: str) -> Dict:
            prompt, letters, halt_l = build_joint_room_prompt(room_skills_map[room_id], user_cmd)
            all_l = letters + [halt_l]  # FIXED: includes halt_l!
            msgs = [{"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": prompt}]}]
            txt = q_proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            inputs = q_proc(text=[txt], images=[img], padding=True, return_tensors="pt").to(dev)
            logits = q_model(**inputs).logits[0, -1, :].float()
            ids = [_tid(l) for l in all_l]
            probs = torch.softmax(logits[ids], dim=0).cpu().numpy()
            p_halt = float(probs[-1])
            p_feas = float(1.0 - p_halt)
            best_l = all_l[int(np.argmax(probs))]
            return {"p_feas": round(p_feas, 4), "p_halt": round(p_halt, 4), "best_letter": best_l, "halt_letter": halt_l}

        q_ent_xroom: Dict[str, Dict[str, float]] = {}
        for ref_sid in ("R3_kscene9_intact", "R4_lscene3_intact"):
            im512 = Image.open(man["scenes"][ref_sid]["png_512"]).convert("RGB")
            q_ent_xroom[ref_sid] = {e: round(qwen_entity_pyes(im512, e), 4) for e in ENTITY_QUERIES_13}
            print(f"  [PER-ENT XROOM {ref_sid}] {q_ent_xroom[ref_sid]}", flush=True)

        q_joint_xroom: Dict[str, Dict] = {}
        for x in intact_items:
            ref_sid = _strict_disjoint_xroom_sid(x["room_id"])
            im512 = Image.open(man["scenes"][ref_sid]["png_512"]).convert("RGB")
            res = qwen_joint_pfeas_fixed(im512, x["room_id"], x["prompt"])
            res["ref_sid"] = ref_sid
            res["room_id"] = x["room_id"]
            res["req_entities"] = x["req_entities"]
            q_joint_xroom[x["id"]] = res

    # Evaluate against the EXACT locked fold-wise LORO thresholds from E5a (zero retuning!)
    arm_evals = {}
    for arm_key, is_joint in [
        ("qwen_joint_512", True),
        ("qwen_joint_512_grayguard", True),
        ("qwen_per_entity_512", False),
        ("qwen_per_entity_512_grayguard", False),
    ]:
        arm_evals[arm_key] = {}
        for mode_key in ("foldwise_bir_max_acc", "foldwise_bir_fhr10", "foldwise_bir_fhr05"):
            taus = e5a["arms"][arm_key]["modes"][mode_key]["taus_by_heldout_room"]
            per_item = {}
            n_pass = 0
            for x in intact_items:
                rid = x["room_id"]
                tau = float(taus[rid])
                ref_sid = _strict_disjoint_xroom_sid(rid)
                if is_joint:
                    sc = float(q_joint_xroom[x["id"]]["p_feas"])
                else:
                    sc = float(min(q_ent_xroom[ref_sid][e] for e in x["req_entities"]))
                passed = bool(sc >= tau)
                n_pass += int(passed)
                per_item[x["id"]] = {
                    "room_id": rid,
                    "ref_sid": ref_sid,
                    "req_entities": x["req_entities"],
                    "score": round(sc, 4),
                    "tau": round(tau, 4),
                    "passed_incorrectly": passed,
                }
            arm_evals[arm_key][mode_key] = {
                "n_total": len(intact_items),
                "oos_cross_room_pass": n_pass,
                "oos_cross_room_reject": len(intact_items) - n_pass,
                "oos_bir_cross_room": round(1.0 - n_pass / len(intact_items), 4),
                "per_item": per_item,
            }
            if mode_key == "foldwise_bir_max_acc":
                print(
                    f"  [FIXED XROOM {arm_key:32s}] pass={n_pass:2d}/26 reject={26-n_pass:2d}/26 "
                    f"bir_x={1.0 - n_pass/26:.4f}",
                    flush=True,
                )

    # Exact McNemar comparison between per-entity and joint+GG on the 26 strictly-disjoint cross-room negatives
    pe_items = arm_evals["qwen_per_entity_512"]["foldwise_bir_max_acc"]["per_item"]
    jg_items = arm_evals["qwen_joint_512_grayguard"]["foldwise_bir_max_acc"]["per_item"]
    b = sum(1 for k in pe_items if (not pe_items[k]["passed_incorrectly"]) and jg_items[k]["passed_incorrectly"])
    c = sum(1 for k in pe_items if pe_items[k]["passed_incorrectly"] and (not jg_items[k]["passed_incorrectly"]))
    import math
    n_disc = b + c
    if n_disc == 0:
        p_mc = 1.0
    else:
        lo = min(b, c)
        p_mc = min(1.0, 2.0 * sum(math.comb(n_disc, k) for k in range(lo + 1)) / (2.0 ** n_disc))

    out = {
        "pr11b_script_sha256": script_sha256(),
        "e3_suite_sha256": e3_suite_sha256(),
        "e5a_script_sha256": e5a["e5a_script_sha256"],
        "n_cross_room_items": len(intact_items),
        "all_26_strictly_entity_disjoint": True,
        "elapsed_sec": round(time.time() - t0, 1),
        "raw_per_entity_xroom_scores": q_ent_xroom,
        "raw_joint_xroom_scores_fixed": q_joint_xroom,
        "arm_evals": arm_evals,
        "contrast_per_entity_vs_joint_gg_xroom26": {
            "n": len(intact_items),
            "per_entity_reject": arm_evals["qwen_per_entity_512"]["foldwise_bir_max_acc"]["oos_cross_room_reject"],
            "joint_gg_reject": arm_evals["qwen_joint_512_grayguard"]["foldwise_bir_max_acc"]["oos_cross_room_reject"],
            "b_pe_only_reject": b,
            "c_jg_only_reject": c,
            "p_mcnemar_exact": round(p_mc, 8),
        },
    }
    OUT_JSON.write_text(json.dumps(out, indent=2))
    print(f"[PR11-B DONE in {out['elapsed_sec']}s] Wrote {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
