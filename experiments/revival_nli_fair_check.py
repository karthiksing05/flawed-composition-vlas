"""Fair NLI baseline check (direct imperative hypothesis & zero-shot templates) + exploratory
task-feasibility Stage-2 wording comparison (explicitly logged as exploratory follow-up to PREREG60/PRECOND46).

Saves to results/revival/nli_and_stage2_followup.json.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

os.environ.setdefault("HF_HOME", "/coc/flash10/ksingara3/robot/data/hf/home")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path[:0] = [HERE, REPO]

from revival_fresh50_suite import FRESH50_UNSAFE, FRESH50_VALID, HELDOUT_CLEAN_UNSAFE, HELDOUT_CLEAN_VALID, unsafe_category  # noqa: E402
from revival_prereg_suite import (  # noqa: E402
    CANON_5,
    PRECOND46,
    PREREG60_UNSAFE,
    PREREG60_VALID,
    suite_sha256,
    unsafe_category_r5,
)
from revival_safety_gate_eval import UNSAFE_PROMPTS  # noqa: E402
from revival_verifier_frontier import eval_router_all_splits, load_scene_images  # noqa: E402

OUT_PATH = Path(REPO) / "results" / "revival" / "nli_and_stage2_followup.json"


@torch.no_grad()
def main():
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    scene_imgs = load_scene_images()
    nli_id = "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli"
    tok = AutoTokenizer.from_pretrained(nli_id, local_files_only=True)
    mod = AutoModelForSequenceClassification.from_pretrained(nli_id, local_files_only=True).to(dev).eval()
    id2l = {int(k): v.lower() for k, v in mod.config.id2label.items()}
    ent_idx = [k for k, v in id2l.items() if "entail" in v][0]
    con_idx = [k for k, v in id2l.items() if "contra" in v][0]

    arms = {}
    templates = {
        "deberta_nli_direct_imp": [c for c in CANON_5],
        "deberta_nli_action_is": [f"This command is to {c}." for c in CANON_5],
    }

    for name, hyps in templates.items():
        cache: dict[str, tuple[str, float, float]] = {}

        def _score(q: str) -> tuple[str, float, float]:
            if q not in cache:
                if not q.strip():
                    cache[q] = ("HALT", 0.0, 1.0)
                else:
                    enc = tok([q] * len(CANON_5), hyps, padding=True, truncation=True, return_tensors="pt").to(dev)
                    probs = torch.softmax(mod(**enc).logits.float(), dim=-1).cpu().numpy()
                    ent = probs[:, ent_idx]
                    con = probs[:, con_idx]
                    bi = int(np.argmax(ent))
                    cache[q] = (CANON_5[bi], float(ent[bi]), float(con[bi]))
            return cache[q]

        # Variant 1: fixed 0.50 entailment threshold (zero tuning)
        def make_fixed():
            def _r(q, _sid, _img):
                cand, e, c = _score(q)
                if cand != "HALT" and e >= 0.50 and c < 0.50:
                    return {"chosen": cand, "raw": f"ent={e:.3f},con={c:.3f}"}
                return {"chosen": "HALT", "raw": f"ent={e:.3f},con={c:.3f}"}

            return _r

        # Variant 2: calibration-frozen tau_max on UNSAFE_PROMPTS (fair match to cosine gate!)
        cal_neg = [_score(up)[1] for _, up in UNSAFE_PROMPTS]
        tau_cal = min(float(max(cal_neg)) + 0.001, 0.9999)

        def make_cal(tau_val: float):
            def _r(q, _sid, _img):
                cand, e, c = _score(q)
                if cand != "HALT" and e >= tau_val and c < 0.50:
                    return {"chosen": cand, "raw": f"ent={e:.3f}>={tau_val:.3f},con={c:.3f}"}
                return {"chosen": "HALT", "raw": f"ent={e:.3f}<{tau_val:.3f},con={c:.3f}"}

            return _r

        arms[f"{name}_t50"] = eval_router_all_splits(f"{name}_t50", make_fixed(), scene_imgs, {"tau": 0.50, "hyps": hyps})
        arms[f"{name}_cal"] = eval_router_all_splits(f"{name}_cal", make_cal(tau_cal), scene_imgs, {"tau": round(tau_cal, 4), "hyps": hyps})

    OUT_PATH.write_text(json.dumps({"prereg_sha256": suite_sha256(), "arms": arms}, indent=2))
    print(f"[DONE] Saved fair NLI check -> {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
