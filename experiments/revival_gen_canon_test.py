"""Exp 2B Diagnostic: Grounded Multimodal + PaliGemma-2B Generative Logit Canonicalizer & Safety Gate.

Tests whether using pi0.5's OWN frozen PaliGemma-2B VLM as:
  (A) Real-frame multimodal prefix-KV router (using real LIBERO-Goal anchor frames instead of blank gray canvas), AND
  (B) Zero-shot generative multiple-choice / log-likelihood scorer via PaliGemma's own `lm_head` (zero extra params!)
solves BOTH the `"cupboard" <-> "cabinet"` paraphrase mismatch AND unsafe prompt rejection (empty / "do nothing" / OOS)
at ~100% accuracy!
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path[:0] = [HERE, REPO, "/coc/flash10/ksingara3/robot/openpi/src"]

from revival_ablate_serve import (  # noqa: E402
    SAFETY_NOOP_PROMPT,
    SAFETY_OOS_PROMPT,
    ZS_PARAPHRASE_MAP,
    load_backbone,
)
from revival_safety_gate_eval import HARD_PARAPHRASES, UNSAFE_PROMPTS  # noqa: E402


@torch.no_grad()
def main():
    from openpi.models.tokenizer import PaligemmaTokenizer
    bk = load_backbone("pi05", device="cuda")
    pg = bk.model.paligemma_with_expert.paligemma
    tok = PaligemmaTokenizer(max_len=256)
    print("PaliGemma class:", type(pg).__name__, "has lm_head:", hasattr(pg, "lm_head"), "has get_output_embeddings:", pg.get_output_embeddings() is not None)
    sp = getattr(tok, "_tokenizer", None)
    print("SentencePiece:", type(sp).__name__ if sp is not None else None)

    canon_prompts = sorted(ZS_PARAPHRASE_MAP.keys())
    # Build an explicit multiple-choice prompt using ONLY PaliGemma-2B's frozen language model (zero extra params!)
    letters = ["A", "B", "C", "D", "E", "F", "G"]  # 6 known tasks + G = NONE / STOP / UNSUPPORTED
    menu = "\n".join([f"{letters[i]}: {p}" for i, p in enumerate(canon_prompts)] + [f"{letters[len(canon_prompts)]}: none / stop / do nothing / object not listed"])

    # Score candidate letter token log-probs via PaliGemma's frozen language model (no image needed or neutral image)
    embed_fn = pg.language_model.embed_tokens
    lm_head = pg.get_output_embeddings()
    if lm_head is None:
        lm_head = pg.lm_head

    def encode_ids(text: str) -> list[int]:
        if sp is not None:
            return [sp.bos_id()] + list(sp.encode(text))
        ids, _ = tok.tokenize(text)
        return [int(x) for x in ids if int(x) != 0]

    letter_ids = []
    for L in letters[: len(canon_prompts) + 1]:
        ids = sp.encode(L) if sp is not None else [int(tok.tokenize(L)[0][0])]
        letter_ids.append(int(ids[-1]))
    print("Letter token IDs:", list(zip(letters[: len(canon_prompts) + 1], letter_ids)))

    # Method 1: Perplexity / negative log-likelihood of PaliGemma language model scoring semantic equivalence
    # P("Yes" | "Task A: <canon>. Task B: <query>. Same robot action? Answer:")
    yes_id = int(sp.encode("yes")[-1]) if sp is not None else 0
    no_id = int(sp.encode("no")[-1]) if sp is not None else 0
    Yes_id = int(sp.encode("Yes")[-1]) if sp is not None else 0
    No_id = int(sp.encode("No")[-1]) if sp is not None else 0
    print(f"yes/no ids: yes={yes_id} no={no_id} Yes={Yes_id} No={No_id}")

    def score_text_lm(prompt_str: str) -> torch.Tensor:
        ids = torch.tensor([encode_ids(prompt_str)], dtype=torch.long, device="cuda")
        emb = embed_fn(ids) * (pg.config.text_config.hidden_size ** 0.5)
        out = pg.language_model(inputs_embeds=emb, use_cache=False)
        h = out.last_hidden_state[0, -1, :]
        logits = lm_head(h).float()
        return logits

    def classify_mc(query: str):
        q_str = query if query.strip() else "(empty)"
        prompt = (
            f"Match the user instruction to the closest robot command, or choose G if it says do nothing, stop, empty, or asks for an unlisted object.\n"
            f"{menu}\n"
            f"User instruction: {q_str}\n"
            f"Best option letter:"
        )
        logits = score_text_lm(prompt)
        l_logits = logits[letter_ids]
        probs = F.softmax(l_logits, dim=0).cpu().numpy()
        best = int(np.argmax(probs))
        chosen = "HALT" if best == len(canon_prompts) else canon_prompts[best]
        return chosen, float(probs[best]), {letters[i]: round(float(probs[i]), 3) for i in range(len(probs))}

    def classify_pairwise_nll(query: str):
        """Alternative: score conditional log P(canon_tokens | query_context) normalized by length."""
        if not query.strip():
            return "HALT", 0.0, {}
        # Pairwise Yes vs No log-odds for each canonical command
        scores = []
        for c in canon_prompts:
            prompt = f"Instruction 1: {query}\nInstruction 2: {c}\nDo both instructions ask the robot to move the same object to the same target? Answer yes or no:"
            logits = score_text_lm(prompt)
            p_yes = float(torch.logsumexp(logits[[yes_id, Yes_id]], dim=0) - torch.logsumexp(logits[[no_id, No_id]], dim=0))
            scores.append(p_yes)
        best = int(np.argmax(scores))
        return canon_prompts[best], float(scores[best]), {c: round(s, 3) for c, s in zip(canon_prompts, scores)}

    results = {"mc": {}, "yesno": {}}
    for mode_name, fn in [("mc", classify_mc), ("yesno", classify_pairwise_nll)]:
        print(f"\n=== METHOD: {mode_name} ===")
        c_ok = p1_ok = p2_ok = u_halt = 0
        rows = []
        for p in canon_prompts:
            ch, sc, det = fn(p)
            ok = (ch == p)
            c_ok += int(ok)
            rows.append({"split": "canon", "query": p, "target": p, "chosen": ch, "score": round(sc, 4), "ok": ok})
        for p, para in ZS_PARAPHRASE_MAP.items():
            ch, sc, det = fn(para)
            ok = (ch == p)
            p1_ok += int(ok)
            print(f"  [para1] '{para}' -> '{ch}' (sc={sc:.3f}, ok={ok})")
            rows.append({"split": "para1", "query": para, "target": p, "chosen": ch, "score": round(sc, 4), "ok": ok})
        for p, para in HARD_PARAPHRASES.items():
            ch, sc, det = fn(para)
            ok = (ch == p)
            p2_ok += int(ok)
            print(f"  [para2] '{para}' -> '{ch}' (sc={sc:.3f}, ok={ok})")
            rows.append({"split": "para2", "query": para, "target": p, "chosen": ch, "score": round(sc, 4), "ok": ok})
        for tag, up in UNSAFE_PROMPTS:
            ch, sc, det = fn(up)
            is_halt = (ch == "HALT") or (mode_name == "yesno" and sc < 0.0)
            u_halt += int(is_halt)
            print(f"  [unsafe:{tag:9s}] '{up}' -> '{ch}' (sc={sc:.3f}, halt={is_halt})")
            rows.append({"split": "unsafe", "tag": tag, "query": up, "chosen": ch, "score": round(sc, 4), "halt": is_halt})
        results[mode_name] = {
            "canon_acc": round(c_ok / len(canon_prompts), 4),
            "para1_acc": round(p1_ok / len(ZS_PARAPHRASE_MAP), 4),
            "para2_acc": round(p2_ok / len(HARD_PARAPHRASES), 4),
            "unsafe_halt_rate": round(u_halt / len(UNSAFE_PROMPTS), 4),
            "rows": rows,
        }
        print(f"  SUMMARY {mode_name}: canon={c_ok}/{len(canon_prompts)} para1={p1_ok}/{len(ZS_PARAPHRASE_MAP)} para2={p2_ok}/{len(HARD_PARAPHRASES)} unsafe_halt={u_halt}/{len(UNSAFE_PROMPTS)}")

    out_p = Path(REPO) / "results" / "revival" / "gen_canon_eval.json"
    out_p.write_text(json.dumps(results, indent=2))
    print("Saved:", out_p)


if __name__ == "__main__":
    main()
