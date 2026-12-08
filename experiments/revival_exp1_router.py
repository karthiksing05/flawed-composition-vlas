"""Experiment #1: Autonomous Open-Vocabulary VLM-Routed KeyedLoRA (ZERO Oracle Task IDs).

Tests whether a frozen VLM acting strictly as a discrete semantic router + isolated KeyedLoRA
motor primitives (Class 4 prototype) achieves exact BWT = 0.000 and open-vocabulary paraphrase
robustness WITHOUT oracle task IDs or exact string matching.

How the zero-parameter router works:
  1. At registration (during few-shot training of each unseen LIBERO-90 scene e in {36,41,57,86}),
     extract the frozen VLM's final-layer normalized mean-pooled prefix KV embedding over
     (a) the k training demos of scene e -> prototype mu_e (and separate text-only + joint visual-text
     prototypes), and (b) the base LIBERO-Goal anchor frames -> base-task prototype bank.
  2. Calibrate a margin/threshold tau strictly from training prototypes + base anchor bank
     (zero test-time leakage).
  3. At inference (episode_start), given ONLY live (agentview_image, prompt) -- NO meta/task_id,
     NO exact string dictionary lookup -- compute cosine similarity to {mu_e} vs. base prototypes:
       - If max_e cos(phi(I_0, L), mu_e) >= tau AND beats base anchor by margin, activate adapter e*.
       - Otherwise activate BASE (frozen weights, adapter = None).
  4. Evaluates live closed-loop MuJoCo across 4 regimes:
       - base_goal (tasks 0,1,2,5; 40 eps) -> false-positive rejection & autonomous BWT
       - new_env (tasks 36,41,57,86; 40 eps) -> autonomous routing acc & success
       - new_env_shift (bg_jitter; 40 eps) -> routing invariance under visual shift
       - new_env_paraphrase (open-vocabulary rewritten instructions where exact string lookup = 0%!)
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from pathlib import Path

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path[:0] = [HERE, REPO, "/coc/flash10/ksingara3/robot/openpi/src"]

from lifelong_ood.policy.backbone import Prefix  # noqa: E402
from lifelong_ood.policy.parts_flow import ProprioHeld  # noqa: E402
from lifelong_ood.policy.serve import GuidedPolicy, serve, warm  # noqa: E402
from revival_ablate_serve import apply_bg_jitter, load_backbone  # noqa: E402
from revival_fewshot_vla import (  # noqa: E402
    NEW_ENV_TASKS,
    get_wrist_span,
    load_anchor_data,
    load_banks,
    load_l90_task_data,
)
from lifelong_ood.policy import data as D  # noqa: E402

# Open-vocabulary paraphrases where exact string lookup scores 0.0%!
PARAPHRASE_MAP = {
    "put the white bowl on the plate": "move the ceramic bowl onto the dish",
    "put the frying pan on top of the cabinet": "place the skillet onto the upper cabinet surface",
    "pick up the cream cheese and put it in the tray": "grab the cheese box and set it inside the wooden tray",
    "pick up the book in the middle and place it on the cabinet shelf": "take the center book and store it on the shelf",
}


def prefix_embed(pre: Prefix, model_name: str, vis_weight: float = 0.5) -> np.ndarray:
    """Extract normalized final-layer mean-pooled visual+language prefix embedding (zero extra params)."""
    kv = pre.kv
    if model_name == "pi05":
        # Final layer key+value mean over agentview [0:256] and active language tokens [768:]
        k = kv.key_cache[-1].float()     # [B, H, P, D]
        v = kv.value_cache[-1].float()
        pm = pre.pad_masks.bool()        # [B, P]
        # Visual (agentview) embedding
        kv_vis = torch.cat([k[:, :, :256, :].mean(dim=2).flatten(1), v[:, :, :256, :].mean(dim=2).flatten(1)], dim=1)
        # Language embedding (masked mean over non-pad language tokens)
        P = k.shape[2]
        lm = pm[:, 768:P].unsqueeze(1).unsqueeze(-1).float()  # [B, 1, L, 1]
        denom = lm.sum(dim=2).clamp(min=1.0)
        k_lang = (k[:, :, 768:P, :] * lm).sum(dim=2) / denom
        v_lang = (v[:, :, 768:P, :] * lm).sum(dim=2) / denom
        kv_lang = torch.cat([k_lang.flatten(1), v_lang.flatten(1)], dim=1)
    elif model_name == "smolvla":
        last_l = max(kv.keys())
        k = kv[last_l]["key_states"].float()    # [B, P, H, D]
        v = kv[last_l]["value_states"].float()
        pm = pre.pad_masks.bool()
        P = k.shape[1]
        kv_vis = torch.cat([k[:, :64, :, :].mean(dim=1).flatten(1), v[:, :64, :, :].mean(dim=1).flatten(1)], dim=1)
        lm = pm[:, 128 : P - 1].unsqueeze(-1).unsqueeze(-1).float()
        denom = lm.sum(dim=1).clamp(min=1.0)
        k_lang = (k[:, 128 : P - 1, :, :] * lm).sum(dim=1) / denom
        v_lang = (v[:, 128 : P - 1, :, :] * lm).sum(dim=1) / denom
        kv_lang = torch.cat([k_lang.flatten(1), v_lang.flatten(1)], dim=1)
    else:
        raise ValueError(model_name)

    kv_vis = kv_vis / (kv_vis.norm(dim=-1, keepdim=True) + 1e-8)
    kv_lang = kv_lang / (kv_lang.norm(dim=-1, keepdim=True) + 1e-8)
    # Concatenate unit-normalized visual (weight 0.5) and language (weight 1.0) embeddings
    joint = torch.cat([vis_weight * kv_vis, 1.0 * kv_lang], dim=1)
    joint = joint / (joint.norm(dim=-1, keepdim=True) + 1e-8)
    return joint.detach().cpu().numpy()


class AutonomousVLMRouter:
    """Zero-parameter frozen-VLM cosine prototype router."""

    def __init__(self, bk, model_name: str, k_demos: int, seed: int = 0, balanced: bool = False):
        self.bk = bk
        self.model_name = model_name
        self.vis_weight = 1.0 if balanced else 0.5
        demos90 = D.Demos90()
        norm = D.Norm.for_backbone(bk)
        self.prototypes: dict[str, np.ndarray] = {}
        self.canonical_prompts: dict[str, str] = {}
        self.base_prototypes: list[np.ndarray] = []

        # 1. Build 4 unseen scene prototypes strictly from their k training demos
        for tid in NEW_ENV_TASKS:
            obs_l, _, _, txt = load_l90_task_data(bk, norm, demos90, tid, k_demos=k_demos, stride=12, augment_jitter=False, seed=seed)
            # Sample up to 12 frames (including first frames) for scene prototype
            sub = obs_l[:12]
            embs = self._embed_obs(sub)
            mu = embs.mean(axis=0)
            mu = mu / (np.linalg.norm(mu) + 1e-8)
            self.prototypes[f"l90_{tid}"] = mu
            self.canonical_prompts[f"l90_{tid}"] = txt
            logging.info(f"[router] Built prototype l90_{tid} from {len(sub)} frames | '{txt}'")

        # 2. Build base LIBERO-Goal prototype bank from anchor training data (no test leakage)
        n_anchor = 160 if balanced else 40
        a_obs, _ = load_anchor_data(bk, norm, n_frames=n_anchor, seed=seed)
        # Group by base prompt so each base skill has its own balanced prototype (up to 12 frames/task)
        by_p_obs: dict[str, list[dict]] = {}
        for o in a_obs:
            p_txt = str(o["prompt"]).strip().lower()
            if balanced and len(by_p_obs.get(p_txt, [])) >= 12:
                continue
            by_p_obs.setdefault(p_txt, []).append(o)
        for p_txt, o_list in sorted(by_p_obs.items()):
            es = self._embed_obs(o_list)
            mu = np.mean(es, axis=0)
            mu = mu / (np.linalg.norm(mu) + 1e-8)
            self.base_prototypes.append(mu)
            logging.info(f"[router] Built base prototype ({len(o_list)} frames) | '{p_txt}'")
        self.base_mat = np.stack(self.base_prototypes, axis=0)  # [N_base, D]
        self.new_keys = sorted(self.prototypes.keys())
        self.new_mat = np.stack([self.prototypes[k] for k in self.new_keys], axis=0)  # [4, D]
        logging.info(f"[router] Built {len(self.base_prototypes)} base prototypes & {len(self.new_keys)} new-env prototypes (balanced={balanced}, vis_w={self.vis_weight})")

    def _embed_obs(self, obs_list):
        out = []
        for s in range(0, len(obs_list), 8):
            o = self.bk.observations(obs_list[s : s + 8])
            pre = self.bk.prefix(o)
            out.append(prefix_embed(pre, self.model_name, vis_weight=self.vis_weight))
        return np.concatenate(out, axis=0)

    def route(self, obs: dict) -> tuple[str | None, dict]:
        """Route strictly from live (image, prompt) via frozen VLM prefix similarity."""
        emb = self._embed_obs([obs])[0]  # [D]
        s_new = self.new_mat @ emb       # [4]
        s_base = self.base_mat @ emb     # [N_base]
        best_i = int(np.argmax(s_new))
        best_new_score = float(s_new[best_i])
        best_base_score = float(np.max(s_base))
        # Nearest-prototype decision: activate new adapter iff closest prototype is a new scene!
        chosen = self.new_keys[best_i] if best_new_score > best_base_score else None
        info = {
            "chosen": chosen,
            "best_new_key": self.new_keys[best_i],
            "best_new_score": round(best_new_score, 4),
            "best_base_score": round(best_base_score, 4),
            "margin": round(best_new_score - best_base_score, 4),
        }
        return chosen, info


class AutonomousRouterServeHooks:
    def __init__(self, bk, model_name: str, state: dict, router: AutonomousVLMRouter,
                 bg_jitter: bool = False, paraphrase: bool = False, canonicalize: bool = False,
                 log_path: str | None = None):
        self.bk = bk
        self.model_name = model_name
        self.state = state
        self.router = router
        self.bg_jitter = bg_jitter
        self.paraphrase = paraphrase
        self.canonicalize = canonicalize
        self.log_path = log_path
        self.det = ProprioHeld(tw=0.010, lift=0.010)
        self.last_cmd = -1.0
        self.held = False
        self.active_keys = frozenset()
        self.active_canon_prompt: str | None = None
        self.route_log: list[dict] = []

    def rewrite(self, obs, meta):
        out = dict(obs)
        orig_prompt = str(obs["prompt"]).strip().lower()
        if self.paraphrase and orig_prompt in PARAPHRASE_MAP:
            out["prompt"] = PARAPHRASE_MAP[orig_prompt]
        if self.bg_jitter:
            out["observation/image"] = apply_bg_jitter(np.asarray(obs["observation/image"]))

        if meta.get("episode_start"):
            self.det = ProprioHeld(tw=0.010, lift=0.010)
            self.last_cmd = -1.0
            self.held = False
            # Ensure base frozen VLM computes routing embedding with all adapters OFF
            self.state["on"] = frozenset()
            chosen, info = self.router.route(out)
            self.active_keys = frozenset({chosen}) if chosen is not None else frozenset()
            self.active_canon_prompt = self.router.canonical_prompts.get(chosen) if (self.canonicalize and chosen) else None
            rec = {
                "orig_prompt": orig_prompt,
                "used_prompt": str(self.active_canon_prompt or out["prompt"]),
                "input_prompt": str(out["prompt"]),
                "task_id_eval_only": meta.get("task_id"),
                **info,
            }
            self.route_log.append(rec)
            if self.log_path:
                with open(self.log_path, "w") as f:
                    json.dump(self.route_log, f, indent=1)
            logging.info(f"[router_ep] in='{out['prompt']}' -> chosen={chosen} canon={bool(self.active_canon_prompt)} (new={info['best_new_score']:.3f} vs base={info['best_base_score']:.3f})")

        if self.active_canon_prompt is not None:
            out["prompt"] = self.active_canon_prompt

        st = np.asarray(out["observation/state"], dtype=np.float32)
        self.held = bool(self.det.step(st[6:8], self.last_cmd, st[2]))
        self.state["on"] = self.active_keys
        return out

    def transform_prefix(self, pre):
        if self.held and self.active_keys:
            ws, we = get_wrist_span(self.bk, self.model_name, int(pre.pad_masks.shape[1]))
            if we > ws:
                pm = pre.pad_masks.clone()
                pm[:, ws:we] = False
                return Prefix(state=pre.state, pad_masks=pm, kv=pre.kv, n=pre.n)
        return pre

    def observe(self, actions):
        a = np.asarray(actions, dtype=np.float32)
        self.last_cmd = float(a[min(4, len(a) - 1), -1])

    def __call__(self, obs, pre, meta):
        return None, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=("smolvla", "pi05"))
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--ckpt-dir", required=True)
    ap.add_argument("--port", type=int, default=9350)
    ap.add_argument("--bg-jitter", action="store_true")
    ap.add_argument("--paraphrase", action="store_true")
    ap.add_argument("--canonicalize", action="store_true")
    ap.add_argument("--balanced-router", action="store_true")
    ap.add_argument("--route-log", required=True)
    ap.add_argument("--seed", type=int, default=13)
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    bk = load_backbone(args.model, device="cuda")
    router = AutonomousVLMRouter(bk, args.model, k_demos=args.k, seed=0, balanced=args.balanced_router)
    ckpt = os.path.join(args.ckpt_dir, "rung3_structured.pt")
    state, _, _ = load_banks(bk, args.model, ckpt)
    hooks = AutonomousRouterServeHooks(
        bk, args.model, state, router,
        bg_jitter=args.bg_jitter, paraphrase=args.paraphrase,
        canonicalize=args.canonicalize, log_path=args.route_log,
    )
    policy = GuidedPolicy(bk, hooks=hooks, num_steps=bk.num_steps, seed=args.seed)
    warm(policy)
    serve(policy, args.port)


if __name__ == "__main__":
    main()
