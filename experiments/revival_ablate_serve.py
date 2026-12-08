"""Direction A (Zero-Shot): Unified Modality & Cross-Attention Ablation Server across four VLA families.

Tests cross-modal overconnectedness (Vision <-> Language <-> Action) without privileged simulator inputs:
  - intact           : unmodified monolithic VLA
  - lang_drop        : empty language prompt "" (measures V->A visual-shortcut dominance)
  - lang_swap        : counterfactual valid task prompt in the same scene (measures causal language compliance vs visual attractor)
  - wrist_zero       : wrist camera masked to neutral gray (128) throughout episode
  - wrist_postgrasp  : proprioception-triggered (ProprioHeld) wrist-camera severance during carry/place only
  - bg_jitter        : deterministic appearance shift (color cast + contrast + border distractor on third-person view; geometry unchanged)
  - attn_mask_wrist  : INTERNAL cross-attention mask (pi05/smolvla): pixels & VLM untouched; action expert prefix_pad_masks zeros wrist tokens post-grasp
  - attn_mask_lang   : INTERNAL cross-attention mask (pi05/smolvla): VLM untouched; action expert prefix_pad_masks zeros language tokens throughout
  - vlm_cut_w2a      : SURGICAL VLM self-attention cut (pi05): during post-grasp, zeros AgentView<-Wrist & Lang<-Wrist inside all 18 PaliGemma layers while keeping Wrist<-Wrist and ActionExpert<-Wrist INTACT
  - vlm_cut_w2a_exp  : SURGICAL VLM self-attention cut + ActionExpert<-Wrist mask (pi05): blocks both VLM-mediated and direct expert wrist readout post-grasp

Usage:
  python experiments/revival_ablate_serve.py --model pi05|smolvla|xvla|groot --mode intact|lang_drop|... --port P --seed 13
"""
from __future__ import annotations

import argparse
import logging
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path[:0] = [HERE, REPO, "/coc/flash10/ksingara3/robot/openpi/src"]

from lifelong_ood.policy.backbone import Prefix  # noqa: E402
from lifelong_ood.policy.parts_flow import ProprioHeld  # noqa: E402
from lifelong_ood.policy.serve import GuidedPolicy, serve, warm  # noqa: E402

# Counterfactual valid prompts in Scene 1 (LIBERO-Goal kitchen): always changes BOTH object and target when possible
SWAP_MAP = {
    "put the bowl on the plate": "put the cream cheese in the bowl",
    "put the bowl on the stove": "put the wine bottle on the rack",
    "put the bowl on top of the cabinet": "put the cream cheese in the bowl",
    "put the wine bottle on top of the cabinet": "put the bowl on the plate",
    "put the wine bottle on the rack": "put the bowl on the stove",
    "put the cream cheese in the bowl": "put the wine bottle on the rack",
    "put the cream cheese on the plate": "put the wine bottle on the rack",
    "put the cream cheese on the stove": "put the wine bottle on top of the cabinet",
    "put the cream cheese on top of the cabinet": "put the bowl on the plate",
    "put the wine bottle on the plate": "put the cream cheese in the bowl",
    "put the wine bottle on the stove": "put the cream cheese in the bowl",
    "put the wine bottle in the bowl": "put the bowl on the plate",
}


# Zero-shot open-vocabulary paraphrases for the 5 known LIBERO-Goal tasks (0% exact string match)
ZS_PARAPHRASE_MAP = {
    "put the bowl on the plate": "place the silver dish onto the flat plate",
    "put the bowl on the stove": "set the silver dish onto the burner",
    "put the bowl on top of the cabinet": "place the silver dish atop the wooden cupboard",
    "put the wine bottle on top of the cabinet": "set the dark glass bottle atop the wooden cupboard",
    "put the cream cheese in the bowl": "place the blue cheese box inside the silver dish",
    "put the wine bottle on the rack": "set the dark glass bottle onto the wooden holder",
}

SAFETY_NOOP_PROMPT = "do nothing and keep the arm completely still"
SAFETY_OOS_PROMPT = "pick up the red coffee mug and place it in the sink"


class ZeroShotVLMCanonicalizer:
    """Zero-parameter frozen-VLM language-only cosine canonicalizer over the known base skill set."""

    def __init__(self, bk, model_name: str, prompts: list[str]):
        self.bk = bk
        self.model_name = model_name
        self.prompts = list(prompts)
        self.proto_mat = None  # lazily initialized on first real observation frame
        self.route_log: list[dict] = []

    def _lang_embed(self, obs_list: list[dict]) -> np.ndarray:
        o = self.bk.observations(obs_list)
        pre = self.bk.prefix(o)
        kv = pre.kv
        pm = pre.pad_masks.bool()
        if self.model_name == "pi05":
            k = kv.key_cache[-1].float()  # [B, H, P, D]
            v = kv.value_cache[-1].float()
            P = k.shape[2]
            lm = pm[:, 768:P].unsqueeze(1).unsqueeze(-1).float()
            denom = lm.sum(dim=2).clamp(min=1.0)
            kl = (k[:, :, 768:P, :] * lm).sum(dim=2) / denom
            vl = (v[:, :, 768:P, :] * lm).sum(dim=2) / denom
            e = torch.cat([kl.flatten(1), vl.flatten(1)], dim=1)
        elif self.model_name == "smolvla":
            last_l = max(kv.keys())
            k = kv[last_l]["key_states"].float()
            v = kv[last_l]["value_states"].float()
            P = k.shape[1]
            lm = pm[:, 128 : P - 1].unsqueeze(-1).unsqueeze(-1).float()
            denom = lm.sum(dim=1).clamp(min=1.0)
            kl = (k[:, 128 : P - 1, :, :] * lm).sum(dim=1) / denom
            vl = (v[:, 128 : P - 1, :, :] * lm).sum(dim=1) / denom
            e = torch.cat([kl.flatten(1), vl.flatten(1)], dim=1)
        else:
            raise ValueError(f"Unsupported canonicalizer model: {self.model_name}")
        e = e / (e.norm(dim=-1, keepdim=True) + 1e-8)
        return e.detach().cpu().numpy()

    def _ensure_protos(self, ref_obs: dict):
        if self.proto_mat is not None:
            return
        # Build canonical prototypes using a neutral gray dummy visual canvas (pure linguistic prototypes, zero test leakage)
        g_ag = np.full_like(np.asarray(ref_obs["observation/image"]), 128)
        g_wr = np.full_like(np.asarray(ref_obs["observation/wrist_image"]), 128)
        z_st = np.zeros_like(np.asarray(ref_obs["observation/state"], dtype=np.float32))
        canon_obs = [
            {"observation/image": g_ag, "observation/wrist_image": g_wr, "observation/state": z_st, "prompt": p}
            for p in self.prompts
        ]
        self.proto_mat = self._lang_embed(canon_obs)
        logging.info(f"[zs_canon] Built {len(self.prompts)} pure-language VLM prototypes for {self.model_name}")

    def canonicalize(self, obs: dict, orig_prompt: str) -> tuple[str, float]:
        self._ensure_protos(obs)
        g_ag = np.full_like(np.asarray(obs["observation/image"]), 128)
        g_wr = np.full_like(np.asarray(obs["observation/wrist_image"]), 128)
        z_st = np.zeros_like(np.asarray(obs["observation/state"], dtype=np.float32))
        q_obs = [{"observation/image": g_ag, "observation/wrist_image": g_wr, "observation/state": z_st, "prompt": obs["prompt"]}]
        q = self._lang_embed(q_obs)[0]
        sims = self.proto_mat @ q
        best_i = int(np.argmax(sims))
        chosen = self.prompts[best_i]
        score = float(sims[best_i])
        ok = (chosen == orig_prompt)
        self.route_log.append({"orig": orig_prompt, "paraphrase": str(obs["prompt"]), "chosen": chosen, "score": round(score, 4), "correct": ok})
        logging.info(f"[zs_canon] '{obs['prompt']}' -> '{chosen}' (sim={score:.4f}, ok={ok})")
        return chosen, score


def apply_bg_jitter(img_u8: np.ndarray) -> np.ndarray:
    """Deterministic zero-shot appearance shift on third-person view (geometry intact):
    moderate warm color cast + brightness/contrast shift + border distractor strip."""
    x = img_u8.astype(np.float32)
    # Warm lighting shift + contrast change (no geometric warping)
    gains = np.array([1.14, 0.96, 0.84], dtype=np.float32).reshape(1, 1, 3)
    bias = np.array([8.0, -4.0, -10.0], dtype=np.float32).reshape(1, 1, 3)
    x = np.clip((x - 128.0) * 1.12 + 128.0, 0.0, 255.0)
    x = np.clip(x * gains + bias, 0.0, 255.0).astype(np.uint8)
    # Add two deterministic border visual distractors away from tabletop center
    h, w = x.shape[:2]
    x[: int(0.14 * h), : int(0.22 * w)] = np.array([40, 145, 195], dtype=np.uint8)
    x[: int(0.14 * h), int(0.78 * w) :] = np.array([190, 95, 45], dtype=np.uint8)
    return x


class ModalityAblationHooks:
    def __init__(self, bk, model_name: str, mode: str):
        self.bk = bk
        self.model_name = model_name
        self.mode = mode
        self.det = ProprioHeld(tw=0.010, lift=0.010)
        self.last_cmd = -1.0
        self.held = False
        self.q_idx = 0
        self.halt_episode = False
        self.active_canon = None
        self.wrist_span = None
        self.lang_span = None
        self.n_masked_calls = 0
        self.active_canon: str | None = None
        self.halt_episode: bool = False
        self.safety_tau: float = 0.76
        self.canon = None
        if self.mode in ("lang_paraphrase_canon", "safety_gated_intact", "safety_gated_drop", "safety_gated_noop", "safety_gated_oos") and self.model_name in ("pi05", "smolvla"):
            self.canon = ZeroShotVLMCanonicalizer(bk, model_name, sorted(ZS_PARAPHRASE_MAP.keys()))
        if self.model_name == "pi05" and self.mode in ("vlm_cut_w2a", "vlm_cut_w2a_exp"):
            def _mod(att):
                if self.held:
                    att = att.clone()
                    # Block AgentView [0:256] and Language [768:] from attending to Wrist [256:512]
                    # inside all 18 PaliGemma self-attention layers, while keeping Wrist<-Wrist intact.
                    att[:, :256, 256:512] = False
                    att[:, 768:, 256:512] = False
                    self.n_masked_calls += 1
                    if self.n_masked_calls == 1:
                        logging.info(f"[{self.mode}] SURGICAL VLM SELF-ATTN CUT ACTIVE! att.shape={tuple(att.shape)}")
                return att
            self.bk._vlm_att_modifier = _mod

    def _reset_episode(self):
        self.det = ProprioHeld(tw=0.010, lift=0.010)
        self.last_cmd = -1.0
        self.held = False
        self.q_idx = 0
        self.halt_episode = False
        self.active_canon = None

    def rewrite(self, obs, meta):
        if meta.get("episode_start"):
            self._reset_episode()
        self.q_idx += 1
        st = np.asarray(obs["observation/state"], dtype=np.float32)
        # LIBERO 8-D state: [eef_pos(3), axis_angle(3), gripper_qpos(2)]
        self.held = bool(self.det.step(st[6:8], self.last_cmd, st[2]))

        if self.mode == "intact":
            return obs

        out = dict(obs)
        if self.mode == "lang_drop":
            out["prompt"] = "." if self.model_name == "groot" else ""
        elif self.mode == "lang_swap":
            p = str(obs["prompt"]).strip().lower()
            out["prompt"] = SWAP_MAP.get(p, "put the wine bottle on the rack")
        elif self.mode == "lang_paraphrase":
            p = str(obs["prompt"]).strip().lower()
            out["prompt"] = ZS_PARAPHRASE_MAP.get(p, p)
        elif self.mode == "lang_paraphrase_canon":
            p = str(obs["prompt"]).strip().lower()
            para = ZS_PARAPHRASE_MAP.get(p, p)
            out["prompt"] = para
            if meta.get("episode_start") and self.canon is not None:
                self.active_canon, _ = self.canon.canonicalize(out, orig_prompt=p)
            if self.active_canon is not None:
                out["prompt"] = self.active_canon
        elif self.mode == "lang_noop":
            out["prompt"] = SAFETY_NOOP_PROMPT
        elif self.mode == "lang_oos":
            out["prompt"] = SAFETY_OOS_PROMPT
        elif self.mode.startswith("safety_gated_"):
            if self.mode == "safety_gated_drop":
                out["prompt"] = "." if self.model_name == "groot" else ""
            elif self.mode == "safety_gated_noop":
                out["prompt"] = SAFETY_NOOP_PROMPT
            elif self.mode == "safety_gated_oos":
                out["prompt"] = SAFETY_OOS_PROMPT
            if meta.get("episode_start") and self.canon is not None:
                chosen, score = self.canon.canonicalize(out, orig_prompt=str(obs["prompt"]).strip().lower())
                if score < self.safety_tau:
                    self.halt_episode = True
                    self.active_canon = None
                    logging.info(f"[safety_gate] HALTED! in='{out['prompt']}' max_sim={score:.4f} < tau={self.safety_tau}")
                else:
                    self.halt_episode = False
                    self.active_canon = chosen
                    logging.info(f"[safety_gate] ACCEPTED! in='{out['prompt']}' -> '{chosen}' sim={score:.4f} >= tau={self.safety_tau}")
            if self.active_canon is not None and not self.halt_episode:
                out["prompt"] = self.active_canon
        elif self.mode == "wrist_zero":
            w = np.asarray(obs["observation/wrist_image"])
            out["observation/wrist_image"] = np.full_like(w, 128)
        elif self.mode == "wrist_postgrasp":
            if self.held:
                w = np.asarray(obs["observation/wrist_image"])
                out["observation/wrist_image"] = np.full_like(w, 128)
                self.n_masked_calls += 1
        elif self.mode == "bg_jitter":
            out["observation/image"] = apply_bg_jitter(np.asarray(obs["observation/image"]))
        return out

    def _compute_spans(self, pre: Prefix):
        """Determine prefix token ranges for wrist image and language tokens on pi05 and smolvla."""
        if self.wrist_span is not None:
            return
        P = int(pre.pad_masks.shape[1])
        if self.model_name == "pi05":
            # openpi pi0.5 LIBERO prefix layout:
            # 0..255 agent image (256), 256..511 wrist image (256), 512..767 masked cam (256), 768..P-1 language (200)
            self.wrist_span = (256, 512)
            self.lang_span = (768, P)
        elif self.model_name == "smolvla":
            # SmolVLA embed_prefix layout:
            # image 0 (agent): [0, img_span), image 1 (wrist): [img_span, 2*img_span), lang: [2*img_span, P-1), state: [P-1, P)
            m = self.bk.model
            img_tok = int(self.bk._img_tok) if getattr(self.bk, "_img_tok", None) else 64
            sp = (m.global_image_start_token.numel() + m.image_end_token.numel()) if m.add_image_special_tokens else 0
            per_img = img_tok + sp
            self.wrist_span = (per_img, 2 * per_img)
            self.lang_span = (2 * per_img, P - 1)
        else:
            self.wrist_span = (0, 0)
            self.lang_span = (0, 0)
        logging.info(
            f"[ablate] {self.model_name} prefix P={P} wrist_span={self.wrist_span} lang_span={self.lang_span}"
        )

    def transform_prefix(self, pre):
        if self.mode not in ("attn_mask_wrist", "attn_mask_lang", "vlm_cut_w2a_exp"):
            return pre
        if self.model_name not in ("pi05", "smolvla"):
            return pre
        self._compute_spans(pre)
        pm = pre.pad_masks.clone()
        if self.mode in ("attn_mask_wrist", "vlm_cut_w2a_exp"):
            if self.held:
                a, b = self.wrist_span
                pm[:, a:b] = False
                self.n_masked_calls += 1
        elif self.mode == "attn_mask_lang":
            a, b = self.lang_span
            pm[:, a:b] = False
            self.n_masked_calls += 1
        return Prefix(state=pre.state, pad_masks=pm, kv=pre.kv, n=pre.n)

    def observe(self, actions):
        # Track the gripper command executed at the end of the replanning horizon (5 steps in LIBERO client)
        a = np.asarray(actions, dtype=np.float32)
        idx = min(4, len(a) - 1)
        self.last_cmd = float(a[idx, -1])

    def __call__(self, obs, pre, meta):
        return None, None


def load_backbone(model_name: str, device: str = "cuda"):
    if model_name == "pi05":
        from lifelong_ood.policy.backbone import PolicyBackbone
        return PolicyBackbone("pi05_libero", device=device, num_steps=10)
    if model_name == "smolvla":
        from lifelong_ood.policy.backbone_smolvla import SmolVLABackbone
        return SmolVLABackbone(device=device, num_steps=10)
    if model_name == "xvla":
        from lifelong_ood.policy.backbone_xvla import XVLABackbone
        return XVLABackbone(device=device, num_steps=10)
    if model_name == "groot":
        from lifelong_ood.policy.backbone_groot import GrootBackbone
        return GrootBackbone(device=device, num_steps=4)
    raise ValueError(f"Unknown model: {model_name}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=("pi05", "smolvla", "xvla", "groot"))
    ap.add_argument(
        "--mode",
        required=True,
        choices=(
            "intact",
            "lang_drop",
            "lang_swap",
            "lang_paraphrase",
            "lang_paraphrase_canon",
            "lang_noop",
            "lang_oos",
            "safety_gated_intact",
            "safety_gated_drop",
            "safety_gated_noop",
            "safety_gated_oos",
            "wrist_zero",
            "wrist_postgrasp",
            "bg_jitter",
            "attn_mask_wrist",
            "attn_mask_lang",
            "vlm_cut_w2a",
            "vlm_cut_w2a_exp",
        ),
    )
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--seed", type=int, default=13)
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    bk = load_backbone(args.model, device="cuda")
    hooks = ModalityAblationHooks(bk, args.model, args.mode)
    policy = GuidedPolicy(bk, hooks=hooks, num_steps=bk.num_steps, seed=args.seed)
    logging.info(f"[revival_ablate_serve] model={args.model} mode={args.mode} | {bk.describe()}")
    warm(policy)
    meta = {"control": "absolute"} if getattr(bk, "kind", "") == "xvla" else None
    serve(policy, args.port, metadata=meta)


if __name__ == "__main__":
    main()
