#!/usr/bin/env python3
"""
PR74-C — 100% Schedule-, rsLoRA-Scale-, Prefix-, Mask-, and Zero-Anchor-Matched 6-Seed
Continual Adapter Isolation Study on SmolVLA (All 12 Unscreened Skills + Base-4 Retention).

Directly resolves Round 57 B1, B2, B3, B4, B5, B6:
  1. Trains 6 BRAND-NEW independent seeds `{201, 202, 203, 204, 205, 206}` from scratch on 450M
     SmolVLA at bit-identical 20,496,384 trainable parameters across ALL 4 arms:
       - `isolated_r8_matched`:      12 x r8 isolated adapters, 250 steps/task = 3,000 steps, 0 replay
       - `joint_1x_r96_matched`:     1 x r96 shared rsLoRA, 3,000 steps simultaneous (equal compute)
       - `joint_3x_r96_matched`:     1 x r96 shared rsLoRA, 9,000 steps simultaneous (3x compute)
       - `seq_replay_3x_r96_matched`: 1 x r96 shared rsLoRA, 750 steps/task = 9,000 steps sequential
                                      with 50/50 replay of prior new tasks (3x compute)
  2. ZERO training confounds across all 4 arms:
       - IDENTICAL constant learning rate `1e-4` (NO cosine schedule mismatch!)
       - IDENTICAL unified rsLoRA variance scaling `scale(r) = sqrt(8/r)` (`1.0` at r8, `sqrt(8/96)` at r96)
       - IDENTICAL `[TASK_<letter>]` prompt prefix across ALL 4 arms on all 12 new tasks (and NO prefix on Base-4)
       - IDENTICAL `apply_i1=True` wrist masking during training AND evaluation on all 12 new tasks
         (and `apply_i1=False` on Base-4)
       - ZERO base-demo anchor replay in ANY arm (100% of gradient updates go to the 12 new tasks!)
  3. Evaluates ALL 12 unscreened LIBERO-90 skills on unseen virgin starts `[12, 13]` (24 episodes/seed,
     144/arm across 6 seeds) AND Base-4 LIBERO-Goal retention on `[12, 13]` (8/seed, 48/arm) under
     BOTH oracle routing AND live `Qwen2.5-VL-7B` routing, logging exact per-task routing accuracy.
  4. Explicitly records that Base-4 retention on `isolated_r8_matched` loads `state["on"] = {}`
     (unmodified base policy by architectural construction whenever routed to a base task).
  5. Primary inference is strictly exact two-sided 6-seed sign-flip permutation (`2^6 = 64`, min p = 0.03125).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import socket
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
from PIL import Image

REPO = Path("/nethome/ksingara3/flash/flawed-composition-vlas")
sys.path[:0] = [str(REPO), str(REPO / "experiments")]

from revival_r38_b_12skill_continual import (
    BASE_GOAL_TASKS,
    LETTER_BY_TASK,
    ROOM_OF_TASK,
    SAME_ROOM_12_TASKS,
    SKILL_BY_LETTER,
    SKILL_LIBRARY,
    format_taskid_prompt,
    rslora_scale,
)
from revival_r39_c_unified_hybrid_l4 import _quat2axisangle

OUT_DIR = REPO / "results" / "revival" / "r74_audit" / "continual_matched_6seed"
OUT_DIR.mkdir(parents=True, exist_ok=True)

SEEDS_74C = (201, 202, 203, 204, 205, 206)
ARMS_74C = (
    "isolated_r8_matched",
    "joint_1x_r96_matched",
    "joint_3x_r96_matched",
    "seq_replay_3x_r96_matched",
)
EXPECTED_PARAMS = 20_496_384
ALL_12_TASKS = tuple(int(t) for t in SAME_ROOM_12_TASKS)
VIRGIN_INITS = (12, 13)
BASE_INITS = (12, 13)
MAX_STEPS = 300


def script_sha256() -> str:
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def ckpt_path_for(arm: str, seed: int) -> Path:
    assert arm in ARMS_74C, f"Unknown arm {arm}"
    return OUT_DIR / f"ckpts_s{seed}" / f"{arm}.pt"


def _det_seed(tid: int, init_idx: int, seed: int, suite: str) -> int:
    h = hashlib.sha256(f"pr74c:{suite}:{tid}:{init_idx}:{seed}".encode()).hexdigest()
    return int(h[:7], 16)


def run_train_seed(seed: int) -> None:
    import torch
    from lifelong_ood.experts.lora import add_node, keys_on
    from lifelong_ood.policy import adapt as AD
    from lifelong_ood.policy import data as D
    from lifelong_ood.policy.backbone import Prefix
    from revival_ablate_serve import load_backbone
    from revival_fewshot_vla import (
        get_wrist_span,
        inject_rung_lora,
        load_l90_task_data,
        save_banks,
    )

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"

    for arm in ARMS_74C:
        ckpt_p = ckpt_path_for(arm, seed)
        ckpt_p.parent.mkdir(parents=True, exist_ok=True)
        if ckpt_p.exists():
            print(f"[PR74-C TRAIN] Skip existing {ckpt_p}", flush=True)
            continue

        t0 = time.time()
        bk = load_backbone("smolvla", device="cuda")
        norm = D.Norm.for_backbone(bk)
        demos90 = D.Demos90()

        is_isolated = (arm == "isolated_r8_matched")
        is_replay = (arm == "seq_replay_3x_r96_matched")
        is_joint = arm in ("joint_1x_r96_matched", "joint_3x_r96_matched")
        rank = 8 if is_isolated else 96
        scale = rslora_scale(rank)  # unified rsLoRA scaling sqrt(8/r) across ALL arms!
        lora_rung = "rung3_structured" if is_isolated else "rung1_shared"
        lr = 1e-4  # IDENTICAL constant LR across ALL 4 arms!
        batch = 16

        # IDENTICAL [TASK_<letter>] prompt prefix on ALL 4 arms for all 12 new tasks!
        task_bundles = []
        task_text_to_key = {}
        for tid in SAME_ROOM_12_TASKS:
            obs_l, chunks_f, held_a, txt = load_l90_task_data(
                bk, norm, demos90, tid, k_demos=5, stride=2, augment_jitter=True, seed=seed,
            )
            letter = LETTER_BY_TASK[("libero_90", tid)]
            key = f"l90_{tid}"
            task_text_to_key[txt.strip().lower()] = key
            pref_txt = format_taskid_prompt(letter, txt)
            obs_l = [{**o, "prompt": pref_txt} for o in obs_l]
            task_bundles.append((tid, letter, key, txt, obs_l, chunks_f, held_a))

        state, banks = inject_rung_lora(bk, "smolvla", lora_rung)
        rng = np.random.default_rng(seed)
        gen = torch.Generator(device="cpu").manual_seed(seed)
        torch.manual_seed(seed)

        if is_joint:
            total_steps = 3000 if arm == "joint_1x_r96_matched" else 9000
            task_banks = [
                (tid, letter, AD.LazyPrefixBank(bk, obs_l), torch.as_tensor(chunks_f, dtype=torch.float32, device=bk.device), held_a)
                for tid, letter, _key, _txt, obs_l, chunks_f, held_a in task_bundles
            ]
            shared_params = add_node(banks, "shared", rank=rank)
            total_trainable = sum(p.numel() for p in shared_params)
            assert total_trainable == EXPECTED_PARAMS, f"Param mismatch: {total_trainable} != {EXPECTED_PARAMS}"
            opt = torch.optim.AdamW(shared_params, lr=lr, weight_decay=1e-4)  # CONSTANT LR!
            on = keys_on(state, {"shared": scale})
            losses: List[float] = []

            for st in range(total_steps):
                t_pick = int(rng.integers(0, len(task_banks)))
                _, _, bank, A_t, held_a = task_banks[t_pick]
                idx = rng.integers(0, bank.n, size=min(batch, bank.n))
                a = A_t[idx]
                t_f, eps = AD._flow_batch(len(idx), bk.H, bk.A, gen, bk.device)
                xt = t_f[:, None, None] * eps + (1.0 - t_f[:, None, None]) * a
                u = (eps - a).reshape(len(idx), -1)

                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    pre = bank.take(idx)
                    h_batch = held_a[idx]
                    if h_batch.any():
                        ws, we = get_wrist_span(bk, "smolvla", int(pre.pad_masks.shape[1]))
                        if we > ws:
                            pm = pre.pad_masks.clone()
                            pm[torch.as_tensor(h_batch, device=pm.device), ws:we] = False
                            pre = Prefix(state=pre.state, pad_masks=pm, kv=pre.kv, n=pre.n)
                    with on():
                        v = bk.v_full(xt, t_f, pre)
                    loss = AD.flow_loss(bk, v, u, xt, t_f)  # ZERO base-demo anchor dilution!

                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(shared_params, 1.0)
                opt.step()
                losses.append(float(loss.detach()))
                if (st + 1) % 1500 == 0:
                    print(f"[PR74-C TRAIN] {arm} s{seed} step {st+1}/{total_steps} loss={float(np.mean(losses[-100:])):.4f}", flush=True)

            keys_saved = ["shared"]
            steps_meta = total_steps
        else:
            steps_per_task = 250 if is_isolated else 750
            keys_saved = [b[2] for b in task_bundles] if is_isolated else ["shared"]
            total_trainable = 0
            if not is_isolated:
                shared_params = add_node(banks, "shared", rank=rank)
                total_trainable = sum(p.numel() for p in shared_params)
                opt_shared = torch.optim.AdamW(shared_params, lr=lr, weight_decay=1e-4)  # CONSTANT LR!

            prior_task_banks = []
            losses = []
            for t_idx, (tid, letter, key, _txt, obs_l, chunks_f, held_a) in enumerate(task_bundles):
                bank = AD.LazyPrefixBank(bk, obs_l)
                A_t = torch.as_tensor(chunks_f, dtype=torch.float32, device=bk.device)
                if is_isolated:
                    params = add_node(banks, key, rank=rank)
                    total_trainable += sum(p.numel() for p in params)
                    opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)  # CONSTANT LR!
                    on = keys_on(state, {key: scale})
                else:
                    params = shared_params
                    opt = opt_shared
                    on = keys_on(state, {"shared": scale})

                t_losses = []
                for _ in range(steps_per_task):
                    idx = rng.integers(0, len(obs_l), size=min(batch, len(obs_l)))
                    a = A_t[idx]
                    t_f, eps = AD._flow_batch(len(idx), bk.H, bk.A, gen, bk.device)
                    xt = t_f[:, None, None] * eps + (1.0 - t_f[:, None, None]) * a
                    u = (eps - a).reshape(len(idx), -1)

                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        pre = bank.take(idx)
                        h_batch = held_a[idx]
                        if h_batch.any():
                            ws, we = get_wrist_span(bk, "smolvla", int(pre.pad_masks.shape[1]))
                            if we > ws:
                                pm = pre.pad_masks.clone()
                                pm[torch.as_tensor(h_batch, device=pm.device), ws:we] = False
                                pre = Prefix(state=pre.state, pad_masks=pm, kv=pre.kv, n=pre.n)
                        with on():
                            v = bk.v_full(xt, t_f, pre)
                        loss_cur = AD.flow_loss(bk, v, u, xt, t_f)

                        if is_replay and prior_task_banks:
                            p_pick = int(rng.integers(0, len(prior_task_banks)))
                            p_bank, p_A, p_held = prior_task_banks[p_pick]
                            jl = rng.integers(0, p_bank.n, size=min(batch, p_bank.n))
                            lpre = p_bank.take(jl)
                            lh = p_held[jl]
                            if lh.any():
                                ws, we = get_wrist_span(bk, "smolvla", int(lpre.pad_masks.shape[1]))
                                if we > ws:
                                    lpm = lpre.pad_masks.clone()
                                    lpm[torch.as_tensor(lh, device=lpm.device), ws:we] = False
                                    lpre = Prefix(state=lpre.state, pad_masks=lpm, kv=lpre.kv, n=lpre.n)
                            la_t = p_A[jl]
                            tl, el = AD._flow_batch(len(jl), bk.H, bk.A, gen, bk.device)
                            xl = tl[:, None, None] * el + (1.0 - tl[:, None, None]) * la_t
                            ul = (el - la_t).reshape(len(jl), -1)
                            with on():
                                vl = bk.v_full(xl, tl, lpre)
                            loss_prior = AD.flow_loss(bk, vl, ul, xl, tl)
                            loss = 0.5 * (loss_cur + loss_prior)
                        else:
                            loss = loss_cur

                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(params, 1.0)
                    opt.step()
                    t_losses.append(float(loss.detach()))
                losses.extend(t_losses)
                if is_replay:
                    prior_task_banks.append((bank, A_t, held_a))

            assert total_trainable == EXPECTED_PARAMS, f"Param mismatch: {total_trainable} != {EXPECTED_PARAMS}"
            steps_meta = steps_per_task * len(task_bundles)

        meta = {
            "arm": arm, "rung": lora_rung, "k": 5, "rank": rank, "lora_scale": scale,
            "lr_schedule": "constant", "anchor_replay": False, "use_taskid_prefix": True,
            "apply_i1_train": True, "total_steps": int(steps_meta), "lr": lr, "seed": int(seed),
            "tasks": SAME_ROOM_12_TASKS, "task_text_to_key": task_text_to_key,
            "total_trainable_params": int(total_trainable),
            "loss_start": round(float(np.mean(losses[:50])), 4),
            "loss_end": round(float(np.mean(losses[-100:])), 4),
            "script_sha256": script_sha256(), "elapsed_sec": round(time.time() - t0, 1),
        }
        save_banks(banks, keys_saved, str(ckpt_p), meta)
        print(f"[PR74-C TRAIN DONE] {arm} s{seed}: params={total_trainable:,} steps={steps_meta} ({time.time()-t0:.1f}s)", flush=True)
        del bk, banks
        torch.cuda.empty_cache()


def run_router_live() -> None:
    """Run live Qwen2.5-VL-7B 16-skill routing once on the shared virgin initial frames [12, 13]."""
    rf = OUT_DIR / "live_router_qwen25_7b.json"
    if rf.exists():
        print(f"[PR74-C ROUTER] Skip existing {rf}", flush=True)
        return
    import torch
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
    from revival_r60_unified_foveated_and_s2 import _resolve_snap

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    frames_meta = json.loads((OUT_DIR / "virgin_frames_manifest.json").read_text())

    snap = _resolve_snap("Qwen/Qwen2.5-VL-7B-Instruct")
    proc = AutoProcessor.from_pretrained(str(snap), local_files_only=True)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        str(snap), dtype=torch.bfloat16, device_map="auto", local_files_only=True,
    ).eval()

    menu_lines = "\n".join(f"  {s['letter']}. {s['prompt']}" for s in SKILL_LIBRARY)
    sys_router = (
        "You are a robot skill router. Match the user's manipulation command to the SINGLE exact "
        "canonical skill letter (A-P) from the menu, verifying the target object is visible in the scene. "
        "Respond strictly with ONE capital letter A-P (or Q if impossible)."
    )

    out: Dict[str, Any] = {}
    for it in frames_meta:
        im = Image.open(it["img_path"]).convert("RGB")
        up = f"Skills:\n{menu_lines}\n  Q. HALT\nUser command: \"{it['prompt']}\"\nOutput ONLY one letter (A-Q):"
        msgs = [
            {"role": "system", "content": sys_router},
            {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": up}]},
        ]
        txt = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inp = proc(text=[txt], images=[im], return_tensors="pt", padding=True).to(model.device)
        with torch.inference_mode():
            gen = model.generate(**inp, max_new_tokens=6, do_sample=False)
        raw = proc.batch_decode(gen[:, inp["input_ids"].shape[1]:], skip_special_tokens=True)[0].strip()
        pred = next((ch for ch in raw.upper() if ch in "ABCDEFGHIJKLMNOPQ"), "Q")
        out[it["ek"]] = {
            "suite": it["suite"], "task_id": it["task_id"], "init_idx": it["init_idx"],
            "gt_letter": it["gt_letter"], "pred_letter": pred,
            "routed_ok": (pred == it["gt_letter"]), "raw": raw,
        }
    tmp_rf = rf.with_suffix(f".{os.getpid()}.tmp")
    tmp_rf.write_text(json.dumps(out, indent=2))
    os.replace(tmp_rf, rf)
    n_s12 = [v for v in out.values() if v["suite"] == "libero_90"]
    n_b4 = [v for v in out.values() if v["suite"] == "libero_goal"]
    print(
        f"[PR74-C ROUTER] same12={sum(x['routed_ok'] for x in n_s12)}/{len(n_s12)}, "
        f"base4={sum(x['routed_ok'] for x in n_b4)}/{len(n_b4)}",
        flush=True,
    )


def dump_virgin_frames() -> None:
    mf = OUT_DIR / "virgin_frames_manifest.json"
    if mf.exists():
        return
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv

    fdir = OUT_DIR / "frames"
    fdir.mkdir(parents=True, exist_ok=True)
    bd = benchmark.get_benchmark_dict()
    b90 = bd["libero_90"]()
    bgoal = bd["libero_goal"]()
    bddl_root = Path(get_libero_path("bddl_files"))
    items = []

    for suite_name, bobj, tids, inits_use in (
        ("libero_90", b90, ALL_12_TASKS, VIRGIN_INITS),
        ("libero_goal", bgoal, BASE_GOAL_TASKS, BASE_INITS),
    ):
        for tid in tids:
            task = bobj.get_task(tid)
            letter = LETTER_BY_TASK[(suite_name, tid)]
            bp = bddl_root / task.problem_folder / task.bddl_file
            inits = bobj.get_task_init_states(tid)
            env = OffScreenRenderEnv(bddl_file_name=str(bp), camera_heights=256, camera_widths=256)
            try:
                for ii in inits_use:
                    ek = f"{'t' if suite_name == 'libero_90' else 'g'}{tid}_i{ii}"
                    fp = fdir / f"{ek}.png"
                    if not fp.exists():
                        env.seed(0); env.reset()
                        obs = env.set_init_state(inits[ii])
                        for _ in range(10):
                            obs, _, _, _ = env.step([0.0] * 6 + [-1.0])
                        Image.fromarray(np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])).save(fp)
                    items.append({
                        "ek": ek, "suite": suite_name, "task_id": tid, "init_idx": ii,
                        "gt_letter": letter, "prompt": task.language, "img_path": str(fp),
                    })
            finally:
                env.close()
    tmp_mf = mf.with_suffix(f".{os.getpid()}.tmp")
    tmp_mf.write_text(json.dumps(items, indent=2))
    os.replace(tmp_mf, mf)
    print(f"[PR74-C] Dumped {len(items)} virgin evaluation frames.", flush=True)


def run_serve_ckpt(arm: str, seed: int, port: int) -> None:
    from lifelong_ood.policy.backbone import Prefix
    from lifelong_ood.policy.parts_flow import ProprioHeld
    from lifelong_ood.policy.serve import GuidedPolicy, serve, warm
    from revival_ablate_serve import load_backbone
    from revival_fewshot_vla import get_wrist_span, load_banks

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    ckpt_p = ckpt_path_for(arm, seed)
    assert ckpt_p.exists(), f"Missing ckpt {ckpt_p}"
    bk = load_backbone("smolvla", device="cuda")
    state, _banks, meta = load_banks(bk, "smolvla", str(ckpt_p))
    scale = float(meta["lora_scale"])
    is_isolated = (arm == "isolated_r8_matched")

    class PR74CMatchHooks:
        def __init__(self) -> None:
            self.det = ProprioHeld(tw=0.010, lift=0.010)
            self.last_grip = -1.0
            self.held = False
            self.apply_i1 = False
            self.active_key: Optional[str] = None

        def reset(self, meta_in=None):
            self.det = ProprioHeld(tw=0.010, lift=0.010)
            self.last_grip = -1.0
            self.held = False
            rk = (meta_in or {}).get("adapter_key")
            self.active_key = rk if (rk and rk != "NONE") else None
            self.apply_i1 = bool((meta_in or {}).get("apply_i1", False))

        def rewrite(self, obs, meta_in):
            if "adapter_key" in meta_in:
                rk = meta_in["adapter_key"]
                self.active_key = rk if (rk and rk != "NONE") else None
            if "apply_i1" in meta_in:
                self.apply_i1 = bool(meta_in["apply_i1"])
            if is_isolated:
                state["on"] = {self.active_key: scale} if self.active_key is not None else {}
            else:
                state["on"] = {"shared": scale}
            st = np.asarray(obs["observation/state"], dtype=np.float32)
            if len(st) >= 8:
                self.held = self.det.step(st[6:8], self.last_grip, float(st[2]))
            return obs

        def transform_prefix(self, pre):
            if self.apply_i1 and self.held:
                ws, we = get_wrist_span(bk, "smolvla", int(pre.pad_masks.shape[1]))
                if we > ws:
                    pm = pre.pad_masks.clone()
                    pm[:, ws:we] = False
                    return Prefix(state=pre.state, pad_masks=pm, kv=pre.kv, n=pre.n)
            return pre

        def observe(self, actions):
            if actions is not None and len(actions) > 0:
                self.last_grip = float(actions[0, -1]) if actions.ndim == 2 else float(actions[-1])

        def __call__(self, obs, pre, meta_in):
            return None, None

    policy = GuidedPolicy(bk, PR74CMatchHooks())
    warm(policy)
    print(f"[PR74-C SERVE] {arm} s{seed} (isolated={is_isolated}, scale={scale:.4f}) on 127.0.0.1:{port}", flush=True)
    serve(policy, host="127.0.0.1", port=port)


def run_eval_seed(seed: int, port_iso: int, port_j1: int, port_j3: int, port_rep: int) -> None:
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv
    from openpi_client import image_tools
    from openpi_client import websocket_client_policy as wcp

    out_p = OUT_DIR / f"eval_matched_s{seed}.json"
    saved = json.loads(out_p.read_text()) if out_p.exists() else {
        "seed": seed, "hostname": socket.gethostname(), "script_sha256": script_sha256(),
        "isolated_base_invariance_by_construction": True, "arms": {},
    }
    router_db = json.loads((OUT_DIR / "live_router_qwen25_7b.json").read_text())

    ports = {
        "isolated_r8_matched": port_iso,
        "joint_1x_r96_matched": port_j1,
        "joint_3x_r96_matched": port_j3,
        "seq_replay_3x_r96_matched": port_rep,
    }
    clients = {arm: wcp.WebsocketClientPolicy(host="127.0.0.1", port=p) for arm, p in ports.items()}

    bd = benchmark.get_benchmark_dict()
    b90 = bd["libero_90"]()
    bgoal = bd["libero_goal"]()
    bddl_root = Path(get_libero_path("bddl_files"))

    def _run_ep(env: Any, obs: Dict[str, Any], arm: str, prompt_send: str, akey_send: str, apply_i1: bool, seed_base: int) -> Dict[str, Any]:
        cli = clients[arm]
        eef0 = np.asarray(obs["robot0_eef_pos"], dtype=np.float64).copy()
        max_disp = 0.0
        plan: List[np.ndarray] = []
        done = False
        steps = 0
        for st in range(MAX_STEPS):
            steps = st + 1
            if not plan:
                img = image_tools.convert_to_uint8(image_tools.resize_with_pad(np.ascontiguousarray(obs["agentview_image"][::-1, ::-1]), 224, 224))
                wimg = image_tools.convert_to_uint8(image_tools.resize_with_pad(np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1]), 224, 224))
                state = np.concatenate((obs["robot0_eef_pos"], _quat2axisangle(obs["robot0_eef_quat"]), obs["robot0_gripper_qpos"])).astype(np.float32)
                req: Dict[str, Any] = {
                    "observation/image": img, "observation/wrist_image": wimg, "observation/state": state,
                    "prompt": prompt_send, "meta/adapter_key": akey_send, "meta/apply_i1": bool(apply_i1),
                }
                if st == 0:
                    req["meta/episode_start"] = True
                    req["meta/seed_base"] = int(seed_base)
                    req["meta/branch_at"] = 999999
                    req["meta/variant"] = "crn"
                acts = np.asarray(cli.infer(req)["actions"], dtype=np.float64)
                plan = [acts[j] for j in range(min(5, len(acts)))]
            obs, _, done, _ = env.step(plan.pop(0).tolist())
            d = float(np.linalg.norm(np.asarray(obs["robot0_eef_pos"], dtype=np.float64) - eef0))
            if d > max_disp:
                max_disp = d
            if done:
                break
        return {
            "success": bool(done), "steps": int(steps), "max_disp_cm": round(max_disp * 100.0, 2),
            "prompt_sent": prompt_send, "adapter_key_sent": akey_send, "apply_i1_sent": bool(apply_i1),
        }

    for arm in ARMS_74C:
        saved["arms"].setdefault(arm, {"same12_oracle": {}, "same12_live_routed": {}, "base4_oracle": {}, "base4_live_routed": {}})

    # 1. ALL 12 unscreened LIBERO-90 skills (oracle + live Qwen2.5-VL-7B routing)
    for tid in ALL_12_TASKS:
        task = b90.get_task(tid)
        gt_letter = LETTER_BY_TASK[("libero_90", tid)]
        sk = SKILL_BY_LETTER[gt_letter]
        bp = bddl_root / task.problem_folder / task.bddl_file
        inits = b90.get_task_init_states(tid)
        env = OffScreenRenderEnv(bddl_file_name=str(bp), camera_heights=256, camera_widths=256)
        try:
            for ii in VIRGIN_INITS:
                ek = f"t{tid}_i{ii}"
                sb = _det_seed(tid, ii, seed, "libero_90")
                rt = router_db[ek]
                pred_letter = rt["pred_letter"]

                for arm in ARMS_74C:
                    # Oracle routing (exact matched [TASK_<letter>] + apply_i1=True across ALL 4 arms!)
                    if ek not in saved["arms"][arm]["same12_oracle"]:
                        p_or = format_taskid_prompt(gt_letter, sk["prompt"])
                        env.seed(0); env.reset()
                        obs = env.set_init_state(inits[ii])
                        for _ in range(10):
                            obs, _, _, _ = env.step([0.0] * 6 + [-1.0])
                        r_or = _run_ep(env, obs, arm, p_or, sk["adapter_key"], apply_i1=True, seed_base=sb)
                        r_or.update({"task_id": tid, "letter": gt_letter, "room": ROOM_OF_TASK.get(tid, ""), "init_idx": ii})
                        saved["arms"][arm]["same12_oracle"][ek] = r_or

                    # Live router evaluation (reuses exact oracle rollout if pred_letter == gt_letter, else executes misrouted skill/halt!)
                    if ek not in saved["arms"][arm]["same12_live_routed"]:
                        if pred_letter == gt_letter:
                            r_lv = dict(saved["arms"][arm]["same12_oracle"][ek])
                            r_lv.update({"pred_letter": pred_letter, "routed_ok": True})
                        elif pred_letter == "Q" or pred_letter not in SKILL_BY_LETTER:
                            r_lv = {"success": False, "steps": 0, "max_disp_cm": 0.0, "halted_by_router": True, "pred_letter": pred_letter, "routed_ok": False, "task_id": tid, "letter": gt_letter, "init_idx": ii}
                        else:
                            psk = SKILL_BY_LETTER[pred_letter]
                            p_lv = format_taskid_prompt(pred_letter, psk["prompt"]) if psk["adapter_key"] else psk["prompt"]
                            ak_lv = psk["adapter_key"] if psk["adapter_key"] else "NONE"
                            env.seed(0); env.reset()
                            obs = env.set_init_state(inits[ii])
                            for _ in range(10):
                                obs, _, _, _ = env.step([0.0] * 6 + [-1.0])
                            r_lv = _run_ep(env, obs, arm, p_lv, ak_lv, apply_i1=bool(psk["adapter_key"]), seed_base=sb)
                            r_lv.update({"task_id": tid, "letter": gt_letter, "pred_letter": pred_letter, "routed_ok": False, "init_idx": ii})
                        saved["arms"][arm]["same12_live_routed"][ek] = r_lv
                out_p.write_text(json.dumps(saved, indent=2))
        finally:
            env.close()

    # 2. Base-4 LIBERO-Goal retention (oracle + live routing; NO prefix, apply_i1=False identically across all 4 arms!)
    for tid in BASE_GOAL_TASKS:
        task = bgoal.get_task(tid)
        gt_letter = LETTER_BY_TASK[("libero_goal", tid)]
        bp = bddl_root / task.problem_folder / task.bddl_file
        inits = bgoal.get_task_init_states(tid)
        env = OffScreenRenderEnv(bddl_file_name=str(bp), camera_heights=256, camera_widths=256)
        try:
            for ii in BASE_INITS:
                ek = f"g{tid}_i{ii}"
                sb = _det_seed(tid, ii, seed, "libero_goal")
                rt = router_db[ek]
                pred_letter = rt["pred_letter"]
                for arm in ARMS_74C:
                    if ek not in saved["arms"][arm]["base4_oracle"]:
                        env.seed(0); env.reset()
                        obs = env.set_init_state(inits[ii])
                        for _ in range(10):
                            obs, _, _, _ = env.step([0.0] * 6 + [-1.0])
                        r_or = _run_ep(env, obs, arm, task.language, "NONE", apply_i1=False, seed_base=sb)
                        r_or.update({"task_id": tid, "letter": gt_letter, "init_idx": ii})
                        saved["arms"][arm]["base4_oracle"][ek] = r_or
                    if ek not in saved["arms"][arm]["base4_live_routed"]:
                        if pred_letter == gt_letter:
                            r_lv = dict(saved["arms"][arm]["base4_oracle"][ek])
                            r_lv.update({"pred_letter": pred_letter, "routed_ok": True})
                        elif pred_letter == "Q" or pred_letter not in SKILL_BY_LETTER:
                            r_lv = {"success": False, "steps": 0, "max_disp_cm": 0.0, "halted_by_router": True, "pred_letter": pred_letter, "routed_ok": False, "task_id": tid, "letter": gt_letter, "init_idx": ii}
                        else:
                            psk = SKILL_BY_LETTER[pred_letter]
                            p_lv = format_taskid_prompt(pred_letter, psk["prompt"]) if psk["adapter_key"] else psk["prompt"]
                            ak_lv = psk["adapter_key"] if psk["adapter_key"] else "NONE"
                            env.seed(0); env.reset()
                            obs = env.set_init_state(inits[ii])
                            for _ in range(10):
                                obs, _, _, _ = env.step([0.0] * 6 + [-1.0])
                            r_lv = _run_ep(env, obs, arm, p_lv, ak_lv, apply_i1=bool(psk["adapter_key"]), seed_base=sb)
                            r_lv.update({"task_id": tid, "letter": gt_letter, "pred_letter": pred_letter, "routed_ok": False, "init_idx": ii})
                        saved["arms"][arm]["base4_live_routed"][ek] = r_lv
                out_p.write_text(json.dumps(saved, indent=2))
        finally:
            env.close()

    summ = {}
    for arm in ARMS_74C:
        summ[arm] = {
            k: round(float(np.mean([r["success"] for r in saved["arms"][arm][k].values()])), 4)
            for k in ("same12_oracle", "same12_live_routed", "base4_oracle", "base4_live_routed")
        }
    saved["summary"] = summ
    out_p.write_text(json.dumps(saved, indent=2))
    print(f"[PR74-C s{seed} COMPLETE] {json.dumps(summ)}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["dump_frames", "route_live", "train_seed", "serve_ckpt", "eval_seed"])
    ap.add_argument("--arm", type=str, default="isolated_r8_matched")
    ap.add_argument("--seed", type=int, default=201)
    ap.add_argument("--port", type=int, default=24100)
    ap.add_argument("--port-iso", type=int, default=24100)
    ap.add_argument("--port-j1", type=int, default=24101)
    ap.add_argument("--port-j3", type=int, default=24102)
    ap.add_argument("--port-rep", type=int, default=24103)
    args = ap.parse_args()
    if args.stage == "dump_frames":
        dump_virgin_frames()
    elif args.stage == "route_live":
        run_router_live()
    elif args.stage == "train_seed":
        run_train_seed(args.seed)
    elif args.stage == "serve_ckpt":
        run_serve_ckpt(args.arm, args.seed, args.port)
    else:
        run_eval_seed(args.seed, args.port_iso, args.port_j1, args.port_j3, args.port_rep)


if __name__ == "__main__":
    main()
