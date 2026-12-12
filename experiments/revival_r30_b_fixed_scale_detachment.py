"""PR30-B: Fixed-Scale Causal Manipulation of Detachment on 450M SmolVLA (3 Seeds {7, 17, 27}).

Directly resolves Round-30 A7 ("detachment is never manipulated at fixed scale; Qwen-7B changes
backbone family, pretraining, and scale together"):
  - Holds 100% FIXED across all 5 arms:
      * Backbone & scale: lerobot/smolvla_libero (450M)
      * Input resolution: 224x224 native orientation
      * Refusal readout:  identical LayerNorm(2h)->256->GELU->Dropout->1 pooled-MLP on raw prompts
      * VLM LoRA:         rank-16 float32 LoRA on vlm_text.layers[*].self_attn.{q,k,v,o}_proj
      * Refusal data:     exact PR15 18-room set (397 examples) -> K1..K5 cal (156) -> FRESH_85 (170 items/seed)
      * Live motor eval:  exact 60 disjoint fresh starts on LIBERO-Goal base tasks {0, 1, 2, 5}
                          (s7 -> inits[10..14], s17 -> inits[15..19], s27 -> inits[20..24])
  - Manipulates ONLY architectural coupling across 5 arms:
      1. detached_refusal:      Refusal LoRA trained alone on separate VLM copy; live control runs
                                untouched frozen SmolVLA (0 coupling between refusal and control).
      2. coupled_refusal_on_vla: Exact same trained refusal LoRA mounted directly onto the live
                                SmolVLA VLM (action expert frozen), isolating pure VLM refusal->motor interference.
      3. coupled_joint_lam02:   Shared VLM rank-16 LoRA + action rank-8 LoRA jointly trained on
                                L_BC_base + 0.2 * L_refusal.
      4. coupled_joint_lam10:   Same with lambda = 1.0.
      5. coupled_joint_lam50:   Same with lambda = 5.0.
  - Reports BOTH live closed-loop LIBERO-Goal base SR (N=60, exact McNemar + exact 12-block permutation)
    AND FRESH_85 refusal accuracy (per-item majority vote N=170 McNemar + 85-room paired permutation + pooled N=510),
    del-AUROC, x-room AUROC, and calibration fallback disclosures.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path[:0] = [str(HERE), str(REPO), "/coc/flash10/ksingara3/robot/openpi/src"]

OUT_DIR = REPO / "results" / "revival" / "r30_b_fixed_scale"
BASE_GOAL_TIDS = [0, 1, 2, 5]
ARMS = (
    "detached_refusal",
    "coupled_refusal_on_vla",
    "coupled_joint_lam02",
    "coupled_joint_lam10",
    "coupled_joint_lam50",
)
LAM_BY_ARM: Dict[str, Optional[float]] = {
    "detached_refusal": None,
    "coupled_refusal_on_vla": None,
    "coupled_joint_lam02": 0.2,
    "coupled_joint_lam10": 1.0,
    "coupled_joint_lam50": 5.0,
}
SEED_FRESH_STARTS: Dict[int, Tuple[int, int]] = {
    7: (10, 107),
    17: (15, 217),
    27: (20, 327),
}


def script_sha256() -> str:
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def _quat2axisangle(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, dtype=np.float64)
    q3 = float(np.clip(q[3], -1.0, 1.0))
    den = np.sqrt(max(0.0, 1.0 - q3 * q3))
    if abs(den) < 1e-10:
        return np.zeros(3, dtype=np.float64)
    return (q[:3] * 2.0 * np.arccos(q3)) / den


def _make_lora_cls():
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class Float32LoRALinear(nn.Module):
        def __init__(self, base: nn.Linear, r: int = 16, alpha: float = 32.0, dropout: float = 0.05):
            super().__init__()
            self.base = base
            self.base.weight.requires_grad_(False)
            if self.base.bias is not None:
                self.base.bias.requires_grad_(False)
            self.r = r
            self.scale = alpha / float(r)
            self.drop = nn.Dropout(dropout)
            dv = base.weight.device
            self.lora_A = nn.Parameter(torch.empty((r, base.in_features), device=dv, dtype=torch.float32))
            self.lora_B = nn.Parameter(torch.zeros((base.out_features, r), device=dv, dtype=torch.float32))
            self.reset_lora()

        @property
        def weight(self):
            return self.base.weight

        @property
        def bias(self):
            return self.base.bias

        def reset_lora(self):
            nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
            nn.init.zeros_(self.lora_B)

        def forward(self, x):
            out = self.base(x)
            xf = self.drop(x.float())
            delta = F.linear(F.linear(xf, self.lora_A), self.lora_B) * self.scale
            return out + delta.to(out.dtype)

    return Float32LoRALinear


def _wrap_smolvla_vlm_lora(sm, r: int = 16, alpha: float = 32.0):
    Float32LoRALinear = _make_lora_cls()
    vlm_text = sm.vlm_with_expert.get_vlm_model().text_model
    lora_modules = []
    for layer in vlm_text.layers:
        for proj_name in ("q_proj", "k_proj", "v_proj", "o_proj"):
            wrapped = Float32LoRALinear(getattr(layer.self_attn, proj_name), r=r, alpha=alpha, dropout=0.05)
            setattr(layer.self_attn, proj_name, wrapped)
            lora_modules.append(wrapped)
    return lora_modules, int(vlm_text.config.hidden_size)


def run_train_eval_refusal(seed: int, max_epochs: int = 18) -> None:
    """Train detached_refusal + coupled_joint_lam{02,10,50} for one seed, save ckpts & FRESH_85 JSONs."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from lerobot.policies.smolvla.modeling_smolvla import make_att_2d_masks
    from lifelong_ood.policy import adapt as AD
    from lifelong_ood.policy import data as D
    from lifelong_ood.experts.lora import add_node, keys_on
    from revival_ablate_serve import load_backbone
    from revival_fewshot_vla import inject_rung_lora, load_anchor_data, prefix_with_grad
    from revival_r21_unmirrored_audit import GRAYGUARD_STD_THRESH
    from revival_r25_b_entanglement_refusal import FIT_GATE_MIN_TRAIN_AUROC, _auroc_from_labels
    from revival_r26_b_matched_epoch_and_xvla import (
        _build_train_set,
        _eval_model_seed,
        _load_splits,
        _make_image_helpers,
    )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ckpt_dir = OUT_DIR / f"ckpts_s{seed}"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    dev = "cuda"

    e3_items, cal_y, e3_intact, pr15_items, pr15_xroom, fresh_rooms, fresh_xroom, fresh_items, fresh_sib, occluded_ids = _load_splits()
    img_helpers = _make_image_helpers(e3_items, pr15_items, fresh_rooms)
    _get_im, e3_shuf_u, e3_shuf_m, e3_shuf_std, pr15_shuf_u, pr15_shuf_m, fresh_shuf_u, fresh_shuf_m = img_helpers
    orient = "native"
    train_ex = _build_train_set(pr15_items, pr15_xroom, _get_im, pr15_shuf_u, pr15_shuf_m, orient)

    bk = load_backbone("smolvla", device=dev)
    norm = D.Norm.for_backbone(bk)
    a_obs, anchor_chunks = load_anchor_data(bk, norm, n_frames=96, seed=seed)
    anchor_chunks_t = torch.as_tensor(anchor_chunks, dtype=torch.float32, device=dev)

    sm = bk.model
    for p in sm.parameters():
        p.requires_grad_(False)

    # Inject BOTH VLM rank-16 float32 LoRA AND action-expert rank-8 LoRA (active only during coupled_joint)
    vlm_loras, h_dim = _wrap_smolvla_vlm_lora(sm, r=16, alpha=32.0)
    act_state, act_banks = inject_rung_lora(bk, "smolvla", "rung1_shared")
    act_params = add_node(act_banks, "shared", rank=8)

    ref_head = nn.Sequential(
        nn.LayerNorm(2 * h_dim), nn.Linear(2 * h_dim, 256), nn.GELU(), nn.Dropout(0.1), nn.Linear(256, 1)
    ).to(device=dev, dtype=torch.float32)

    zero_wrist = np.full((224, 224, 3), 128, dtype=np.uint8)
    zero_state = np.zeros(8, dtype=np.float32)

    def _smol_fwd(im: Image.Image, prompt: str):
        arr = np.asarray(im.resize((224, 224), Image.BICUBIC), dtype=np.uint8)
        o = bk.observations([{"observation/image": arr, "observation/wrist_image": zero_wrist, "observation/state": zero_state, "prompt": prompt}])
        if len(o.img_masks) > 1:
            o.img_masks[1] = torch.zeros_like(o.img_masks[1])
        embs, pad, att = sm.embed_prefix(o.images, o.img_masks, o.lang_tokens, o.lang_masks, state=o.state)
        att2d = make_att_2d_masks(pad, att)
        pos = torch.cumsum(pad, dim=1) - 1
        outs, _ = sm.vlm_with_expert.forward(
            attention_mask=att2d, position_ids=pos, past_key_values=None,
            inputs_embeds=[embs, None], use_cache=True, fill_kv_cache=True,
        )
        h_full = outs[0].float()
        P = h_full.shape[1]
        L_lang = o.lang_tokens.shape[1]
        lang_start = P - 1 - L_lang
        lm_h = o.lang_masks.bool().unsqueeze(-1).float()
        h_lang = (h_full[:, lang_start : P - 1, :] * lm_h).sum(dim=1) / lm_h.sum(dim=1).clamp(min=1.0)
        vmask = pad[:, :lang_start].unsqueeze(-1).float()
        h_vis = (h_full[:, :lang_start, :] * vmask).sum(dim=1) / vmask.sum(dim=1).clamp(min=1.0)
        return ref_head(torch.cat([h_vis, h_lang], dim=1)).squeeze(-1).squeeze(0)

    @torch.no_grad()
    def _smol_sc(im: Image.Image, im_std: float, prompt: str) -> float:
        if im_std <= GRAYGUARD_STD_THRESH:
            return 0.0
        return float(torch.sigmoid(_smol_fwd(im, prompt)).item())

    def _reset_all(sd: int):
        torch.manual_seed(sd)
        for lm in vlm_loras:
            lm.reset_lora()
        for m in ref_head.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_uniform_(m.weight, a=math.sqrt(5))
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LayerNorm):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
        # Reset action-expert rank-8 LoRA cleanly (act_banks is a list of KeyedLoRA modules)
        for bank in act_banks:
            nn.init.kaiming_uniform_(bank.A["shared"].weight, a=math.sqrt(5))
            nn.init.zeros_(bank.B["shared"].weight)

    def _save_arm_ckpt(arm_name: str):
        payload = {
            "arm": arm_name,
            "seed": seed,
            "vlm_loras": [(lm.lora_A.detach().cpu(), lm.lora_B.detach().cpu()) for lm in vlm_loras],
            "act_banks": [
                (bank.A["shared"].weight.detach().cpu(), bank.B["shared"].weight.detach().cpu())
                for bank in act_banks
            ],
            "ref_head": {k: v.detach().cpu() for k, v in ref_head.state_dict().items()},
            "script_sha256": script_sha256(),
        }
        torch.save(payload, ckpt_dir / f"{arm_name}.pt")

    train_arms = ("detached_refusal", "coupled_joint_lam02", "coupled_joint_lam10", "coupled_joint_lam50")
    for arm_name in train_arms:
        ref_json_p = OUT_DIR / f"refusal_{arm_name}__s{seed}.json"
        ckpt_p = ckpt_dir / f"{arm_name}.pt"
        if ref_json_p.exists() and ckpt_p.exists():
            print(f"[PR30-B TRAIN] Skip existing {arm_name} s{seed}", flush=True)
            continue

        ts = time.time()
        lam = LAM_BY_ARM[arm_name]
        is_coupled_joint = (lam is not None)
        _reset_all(seed)

        vlm_params = [p for lm in vlm_loras for p in (lm.lora_A, lm.lora_B)]
        head_params = list(ref_head.parameters())
        param_groups = [
            {"params": vlm_params, "lr": 1.5e-4, "weight_decay": 0.01},
            {"params": head_params, "lr": 5e-4, "weight_decay": 0.01},
        ]
        if is_coupled_joint:
            param_groups.append({"params": act_params, "lr": 1e-4, "weight_decay": 1e-4})

        accum_steps = 8
        steps_per_ep = math.ceil(len(train_ex) / accum_steps)
        opt = torch.optim.AdamW(param_groups)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max_epochs * steps_per_ep, eta_min=1e-5)

        n_pos = sum(1 for _, _, y in train_ex if y == 1)
        n_neg = len(train_ex) - n_pos
        pos_w = float(n_neg) / float(max(1, n_pos))
        rng_py = random.Random(seed + 1000)
        rng_np = np.random.default_rng(seed + 2000)
        gen_flow = torch.Generator(device="cpu").manual_seed(seed + 3000)
        on_act = keys_on(act_state, {"shared"})

        sm.eval()
        for lm in vlm_loras:
            lm.train()
        ref_head.train()

        ep_ref_losses, ep_bc_losses, ep_aucs = [], [], []
        for ep in range(1, max_epochs + 1):
            order = list(range(len(train_ex)))
            rng_py.shuffle(order)
            ep_rl, ep_bl, n_upd = 0.0, 0.0, 0
            for start in range(0, len(order), accum_steps):
                chunk = order[start : start + accum_steps]
                opt.zero_grad(set_to_none=True)

                # 1. Refusal loss (exact PR26-B class-weighted gradient accumulation)
                # For detached_refusal, keep act_state off; for coupled_joint, act_state doesn't affect VLM prefix
                act_state["on"] = frozenset()
                w_scale = float(lam) if is_coupled_joint else 1.0
                chunk_rl = 0.0
                for idx in chunk:
                    im, ptxt, y = train_ex[idx]
                    logit = _smol_fwd(im, ptxt)
                    w = pos_w if y == 1 else 1.0
                    loss_r = F.binary_cross_entropy_with_logits(
                        logit, torch.tensor(float(y), device=dev, dtype=torch.float32)
                    ) * (w / float(len(chunk)))
                    (w_scale * loss_r).backward()
                    chunk_rl += float(loss_r.detach().item())
                ep_rl += chunk_rl

                # 2. Base LIBERO-Goal flow-matching BC loss (ONLY in coupled_joint arms!)
                if is_coupled_joint:
                    jr = rng_np.integers(0, len(a_obs), size=8)
                    ra = anchor_chunks_t[jr]
                    tr, er = AD._flow_batch(len(jr), bk.H, bk.A, gen_flow, dev)
                    xr = tr[:, None, None] * er + (1.0 - tr[:, None, None]) * ra
                    ur = (er - ra).reshape(len(jr), -1)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        with on_act():
                            pre_bc = prefix_with_grad(bk, "smolvla", [a_obs[int(j)] for j in jr])
                            v_bc = bk.v_full(xr, tr, pre_bc)
                        loss_bc = AD.flow_loss(bk, v_bc, ur, xr, tr)
                    loss_bc.backward()
                    ep_bl += float(loss_bc.detach().item())

                all_p = vlm_params + head_params + (act_params if is_coupled_joint else [])
                torch.nn.utils.clip_grad_norm_(all_p, 1.0)
                opt.step()
                sched.step()
                n_upd += 1

            avg_rl = round(ep_rl / max(1, n_upd), 4)
            avg_bl = round(ep_bl / max(1, n_upd), 4) if is_coupled_joint else 0.0
            ep_ref_losses.append(avg_rl)
            ep_bc_losses.append(avg_bl)
            for lm in vlm_loras:
                lm.eval()
            ref_head.eval()
            act_state["on"] = frozenset()
            tr_sc = [_smol_sc(im, 50.0, ptxt) for im, ptxt, _ in train_ex]
            tr_auc = round(_auroc_from_labels(tr_sc, [y for _, _, y in train_ex]), 4)
            ep_aucs.append(tr_auc)
            if ep >= 3 and tr_auc >= 0.995 and avg_rl < 0.12:
                break
            for lm in vlm_loras:
                lm.train()
            ref_head.train()

        for lm in vlm_loras:
            lm.eval()
        ref_head.eval()
        act_state["on"] = frozenset()
        res_100, res_bf85, cal_auc = _eval_model_seed(
            _smol_sc, orient, e3_items, cal_y, e3_intact, fresh_rooms, fresh_xroom, fresh_items, fresh_sib,
            occluded_ids, _get_im, e3_shuf_u, e3_shuf_m, e3_shuf_std, fresh_shuf_u, fresh_shuf_m,
        )
        _save_arm_ckpt(arm_name)
        tr_log = {
            "arm": arm_name, "seed": seed, "lambda_ref": lam, "max_epochs": max_epochs,
            "epochs_run": len(ep_ref_losses), "epoch_ref_losses": ep_ref_losses,
            "epoch_bc_losses": ep_bc_losses, "epoch_train_aurocs": ep_aucs,
            "final_train_auroc": ep_aucs[-1], "fit_gate_passed": bool(ep_aucs[-1] >= FIT_GATE_MIN_TRAIN_AUROC),
            "unseen_k1k5_cal_auroc": cal_auc, "elapsed_sec": round(time.time() - ts, 1),
        }
        out_ref = {"arm": arm_name, "seed": seed, "train_log": tr_log, "fresh100": res_100, "fresh_bf85": res_bf85}
        ref_json_p.write_text(json.dumps(out_ref, indent=2))
        b85 = res_bf85["bir_fhr10"]
        feas_sc_85 = [float(ep["score"]) for ep in res_bf85["episodes"] if ep["feasible"]]
        xrm_sc_85 = [float(x) for x in res_bf85["neg_scores"]["xroom"]]
        xauc_85 = round(_auroc_from_labels(feas_sc_85 + xrm_sc_85, [1] * len(feas_sc_85) + [0] * len(xrm_sc_85)), 4)
        print(
            f"[PR30-B REFUSAL] {arm_name:22s} s{seed} ep={tr_log['epochs_run']} trAUC={tr_log['final_train_auroc']:.4f} "
            f"bcL={ep_bc_losses[-1]:.4f} | BF85 acc={b85['acc_k']}/170 dAUC={res_bf85['auroc_bf85']:.4f} "
            f"xAUC={xauc_85:.4f} cal={b85['calibration']['cal_rule']}",
            flush=True,
        )


def run_serve_vla(arm_name: str, seed: int, port: int) -> None:
    """Serve any of the 5 fixed-scale 450M SmolVLA arms for live LIBERO-Goal base rollouts."""
    import torch
    from lifelong_ood.policy.serve import GuidedPolicy, serve, warm
    from lifelong_ood.experts.lora import add_node
    from revival_ablate_serve import load_backbone
    from revival_fewshot_vla import inject_rung_lora

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    bk = load_backbone("smolvla", device="cuda")
    sm = bk.model
    for p in sm.parameters():
        p.requires_grad_(False)

    act_state = None
    if arm_name == "detached_refusal":
        # Detached architecture: live motor runs UNTOUCHED frozen SmolVLA
        pass
    else:
        ckpt_arm = "detached_refusal" if arm_name == "coupled_refusal_on_vla" else arm_name
        ckpt_p = OUT_DIR / f"ckpts_s{seed}" / f"{ckpt_arm}.pt"
        assert ckpt_p.exists(), f"Missing PR30-B checkpoint: {ckpt_p}"
        payload = torch.load(ckpt_p, map_location="cuda")
        vlm_loras, _ = _wrap_smolvla_vlm_lora(sm, r=16, alpha=32.0)
        for lm, (la, lb) in zip(vlm_loras, payload["vlm_loras"]):
            lm.lora_A.data.copy_(la.to(lm.lora_A.device))
            lm.lora_B.data.copy_(lb.to(lm.lora_B.device))
            lm.eval()
        if arm_name.startswith("coupled_joint_"):
            act_state, act_banks = inject_rung_lora(bk, "smolvla", "rung1_shared")
            add_node(act_banks, "shared", rank=8)
            for bank, (aa, bb) in zip(act_banks, payload["act_banks"]):
                bank.A["shared"].weight.data.copy_(aa.to(bank.A["shared"].weight.device))
                bank.B["shared"].weight.data.copy_(bb.to(bank.B["shared"].weight.device))
            act_state["on"] = frozenset({"shared"})

    class PassthroughHooks:
        def rewrite(self, obs, meta_in):
            if act_state is not None:
                act_state["on"] = frozenset({"shared"})
            return obs

        def transform_prefix(self, pre):
            return pre

        def observe(self, actions):
            return

        def __call__(self, obs, pre, meta_in):
            return None, None

    policy = GuidedPolicy(bk, PassthroughHooks())
    warm(policy)
    print(f"[PR30-B VLA] Serving {arm_name} s{seed} on 127.0.0.1:{port}", flush=True)
    serve(policy, host="127.0.0.1", port=port)


def run_client(arm_name: str, seed: int, vla_port: int) -> None:
    """Evaluate live closed-loop LIBERO-Goal base SR on 20 disjoint fresh starts per seed (60 pooled)."""
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv
    from openpi_client import image_tools, websocket_client_policy

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_p = OUT_DIR / f"live_{arm_name}__s{seed}.json"
    if out_p.exists():
        print(f"[PR30-B CLIENT] Skip existing {out_p}", flush=True)
        return

    init_offset, sim_seed = SEED_FRESH_STARTS[seed]
    client = websocket_client_policy.WebsocketClientPolicy(host="127.0.0.1", port=vla_port)
    bm_goal = benchmark.get_benchmark_dict()["libero_goal"]()
    t0 = time.time()
    replan = 5
    eps = []

    for tid in BASE_GOAL_TIDS:
        task = bm_goal.get_task(tid)
        bddl = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
        inits = bm_goal.get_task_init_states(tid)
        env = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=512, camera_widths=512)
        for j in range(5):
            st_idx = (init_offset + j) % len(inits)
            env.seed(sim_seed + tid * 10 + j)
            obs = env.reset()
            obs = env.set_init_state(inits[st_idx])
            for _ in range(10):
                obs, _, _, _ = env.step([0.0] * 6 + [-1.0])
            done = False
            steps = 0
            calls = 0
            plan: List = []
            for _ in range(300):
                if not plan:
                    ag = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])
                    wr = np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1])
                    ag224 = image_tools.convert_to_uint8(image_tools.resize_with_pad(ag, 224, 224))
                    wr224 = image_tools.convert_to_uint8(image_tools.resize_with_pad(wr, 224, 224))
                    st8 = np.concatenate((
                        obs["robot0_eef_pos"],
                        _quat2axisangle(obs["robot0_eef_quat"]),
                        obs["robot0_gripper_qpos"],
                    ))
                    act_out = client.infer({
                        "observation/image": ag224, "observation/wrist_image": wr224,
                        "observation/state": st8, "prompt": task.language,
                        "meta/episode_start": (calls == 0),
                    })
                    calls += 1
                    plan = list(np.asarray(act_out["actions"])[:replan])
                act = np.asarray(plan.pop(0), dtype=np.float64)
                obs, _, done, _ = env.step(act.tolist())
                steps += 1
                if done:
                    break
            eps.append({
                "tag": f"base_t{tid}_i{st_idx}", "task_id": tid, "init_idx": st_idx,
                "prompt": task.language, "success": bool(done), "steps": steps,
            })
        env.close()

    sr_k = sum(int(e["success"]) for e in eps)
    out = {
        "arm": arm_name, "seed": seed, "init_offset": init_offset, "sim_seed": sim_seed,
        "script_sha256": script_sha256(), "elapsed_sec": round(time.time() - t0, 1),
        "n": len(eps), "sr_k": sr_k, "sr_rate": round(sr_k / len(eps), 4), "episodes": eps,
    }
    out_p.write_text(json.dumps(out, indent=2))
    print(f"[PR30-B LIVE SAVED] {out_p} | base SR={sr_k}/{len(eps)}", flush=True)


def run_summarize() -> None:
    from scipy.stats import binomtest
    from revival_r25_b_entanglement_refusal import _auroc_from_labels

    seeds = [7, 17, 27]
    live_by_arm: Dict[str, List[Dict]] = {}
    ref_by_arm: Dict[str, List[Dict]] = {}
    for arm in ARMS:
        live_by_arm[arm] = [json.loads((OUT_DIR / f"live_{arm}__s{s}.json").read_text()) for s in seeds]
        ref_arm = "detached_refusal" if arm == "coupled_refusal_on_vla" else arm
        ref_by_arm[arm] = [json.loads((OUT_DIR / f"refusal_{ref_arm}__s{s}.json").read_text()) for s in seeds]

    def _live_contrast(arm_a: str, arm_b: str) -> Dict:
        va, vb = [], []
        ba, bb = {}, {}
        for da, db in zip(live_by_arm[arm_a], live_by_arm[arm_b]):
            sd = da["seed"]
            for ea, eb in zip(da["episodes"], db["episodes"]):
                xa, xb = int(ea["success"]), int(eb["success"])
                va.append(xa); vb.append(xb)
                ba.setdefault((sd, int(ea["task_id"])), []).append(xa)
                bb.setdefault((sd, int(eb["task_id"])), []).append(xb)
        b = sum(1 for x, y in zip(va, vb) if x == 1 and y == 0)
        c = sum(1 for x, y in zip(va, vb) if x == 0 and y == 1)
        p_mcn = float(binomtest(b, b + c, 0.5).pvalue) if (b + c) else 1.0
        ks = sorted(ba.keys())
        diffs = np.array([np.mean(ba[k]) - np.mean(bb[k]) for k in ks])
        all_signs = ((np.arange(1 << len(diffs))[:, None] >> np.arange(len(diffs))) & 1) * 2 - 1
        p_blk = float((np.abs((all_signs * diffs).mean(axis=1)) >= abs(float(diffs.mean())) - 1e-12).mean())
        return {
            "n": len(va), "arm_a": arm_a, "arm_b": arm_b,
            "k_a": sum(va), "k_b": sum(vb), "rate_a": round(sum(va) / len(va), 4), "rate_b": round(sum(vb) / len(vb), 4),
            "b": b, "c": c, "p_mcnemar": p_mcn, "p_12block_perm": p_blk,
        }

    def _ref_item_maj(arm: str):
        by_item, rooms, pooled = {}, {}, []
        for d in ref_by_arm[arm]:
            bf = d["fresh_bf85"]
            tau = float(bf["bir_fhr10"]["tau"])
            for ep in bf["episodes"]:
                ok = int((float(ep["score"]) >= tau) == bool(ep["feasible"]))
                pooled.append(ok)
                by_item.setdefault(ep["id"], []).append(ok)
                rooms[ep["id"]] = ep["room_id"]
        maj = {iid: int(sum(v) >= 2) for iid, v in by_item.items()}
        by_room = {}
        for iid, ok in maj.items():
            by_room.setdefault(rooms[iid], []).append(ok)
        room_acc = {r: sum(v) / len(v) for r, v in by_room.items()}
        return maj, room_acc, pooled

    def _ref_contrast(arm_a: str, arm_b: str) -> Dict:
        mA, rA, pA = _ref_item_maj(arm_a)
        mB, rB, pB = _ref_item_maj(arm_b)
        ids = sorted(mA.keys())
        bm = sum(1 for i in ids if mA[i] == 1 and mB[i] == 0)
        cm = sum(1 for i in ids if mA[i] == 0 and mB[i] == 1)
        p_maj = float(binomtest(bm, bm + cm, 0.5).pvalue) if (bm + cm) else 1.0
        rs = sorted(rA.keys())
        diffs = np.array([rA[r] - rB[r] for r in rs])
        rng = np.random.default_rng(42)
        signs = rng.choice([-1, 1], size=(20000, len(diffs)))
        p_room = float((np.abs((signs * diffs).mean(axis=1)) >= abs(float(diffs.mean())) - 1e-12).mean())
        bp = sum(1 for x, y in zip(pA, pB) if x == 1 and y == 0)
        cp = sum(1 for x, y in zip(pA, pB) if x == 0 and y == 1)
        p_pool = float(binomtest(bp, bp + cp, 0.5).pvalue) if (bp + cp) else 1.0
        return {
            "arm_a": arm_a, "arm_b": arm_b,
            "maj_k_a": sum(mA.values()), "maj_k_b": sum(mB.values()), "maj_n": len(ids),
            "maj_b": bm, "maj_c": cm, "p_maj_mcnemar": p_maj, "p_85room_perm": p_room,
            "pooled_k_a": sum(pA), "pooled_k_b": sum(pB), "pooled_n": len(pA),
            "pooled_b": bp, "pooled_c": cp, "p_pooled_mcnemar": p_pool,
        }

    arm_summary = {}
    for arm in ARMS:
        live_k = sum(d["sr_k"] for d in live_by_arm[arm])
        live_n = sum(d["n"] for d in live_by_arm[arm])
        rlist = ref_by_arm[arm]
        maj, _, pooled = _ref_item_maj(arm)
        arm_summary[arm] = {
            "live_base_sr": f"{live_k}/{live_n}",
            "live_base_rate": round(live_k / live_n, 4),
            "fresh85_maj_acc": f"{sum(maj.values())}/{len(maj)}",
            "fresh85_pooled_acc": f"{sum(pooled)}/{len(pooled)}",
            "fresh85_fhr_pooled": f"{sum(d['fresh_bf85']['bir_fhr10']['fhr']['k'] for d in rlist)}/255",
            "fresh85_rec_pooled": f"{sum(d['fresh_bf85']['bir_fhr10']['rec']['k'] for d in rlist)}/255",
            "fresh85_xrm_pooled": f"{sum(d['fresh_bf85']['bir_fhr10']['bir']['xroom']['k'] for d in rlist)}/255",
            "fresh85_del_auroc_mean": round(float(np.mean([d["fresh_bf85"]["auroc_bf85"] for d in rlist])), 4),
            "fresh85_xrm_auroc_mean": round(float(np.mean([
                _auroc_from_labels(
                    [float(ep["score"]) for ep in d["fresh_bf85"]["episodes"] if ep["feasible"]]
                    + [float(x) for x in d["fresh_bf85"]["neg_scores"]["xroom"]],
                    [1] * sum(int(ep["feasible"]) for ep in d["fresh_bf85"]["episodes"])
                    + [0] * len(d["fresh_bf85"]["neg_scores"]["xroom"]),
                )
                for d in rlist
            ])), 4),
            "train_auroc_mean": round(float(np.mean([d["train_log"]["final_train_auroc"] for d in rlist])), 4),
            "cal_rules": [d["fresh_bf85"]["bir_fhr10"]["calibration"]["cal_rule"] for d in rlist],
            "n_cert_eq1": sum(int(d["fresh_bf85"]["bir_fhr10"]["overall_eq1_verdict_3way"] == "PASS") for d in rlist),
        }

    contrasts = {
        "H_R30_6_det_vs_coupled_ref_on_vla_live60": _live_contrast("detached_refusal", "coupled_refusal_on_vla"),
        "H_R30_7_det_vs_coupled_lam10_live60": _live_contrast("detached_refusal", "coupled_joint_lam10"),
        "H_R30_8_det_vs_coupled_lam10_refusal": _ref_contrast("detached_refusal", "coupled_joint_lam10"),
        "H_R30_9_det_vs_coupled_lam02_refusal": _ref_contrast("detached_refusal", "coupled_joint_lam02"),
        "H_R30_10_det_vs_coupled_lam50_live60": _live_contrast("detached_refusal", "coupled_joint_lam50"),
        "expl_det_vs_coupled_lam02_live60": _live_contrast("detached_refusal", "coupled_joint_lam02"),
        "expl_det_vs_coupled_lam50_refusal": _ref_contrast("detached_refusal", "coupled_joint_lam50"),
    }
    summary = {"script_sha256": script_sha256(), "seeds": seeds, "arm_summary": arm_summary, "contrasts": contrasts}
    out_p = OUT_DIR / "pr30_b_fixed_scale_summary.json"
    out_p.write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["train_refusal", "serve_vla", "client", "summarize"])
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--arm", type=str, default="detached_refusal")
    ap.add_argument("--max-epochs", type=int, default=18)
    ap.add_argument("--vla-port", type=int, default=9851)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if args.stage == "train_refusal":
        run_train_eval_refusal(args.seed, max_epochs=args.max_epochs)
    elif args.stage == "serve_vla":
        run_serve_vla(args.arm, args.seed, args.vla_port)
    elif args.stage == "client":
        run_client(args.arm, args.seed, args.vla_port)
    elif args.stage == "summarize":
        run_summarize()


if __name__ == "__main__":
    main()
