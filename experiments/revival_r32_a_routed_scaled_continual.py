"""PR32-A: Routed, rsLoRA-Scaled, Task-ID-Conditioned 8-Task Same-Room Continual Benchmark.

Directly resolves Round-32 critiques A1, A2, and A3:
  1. NO ORACLE ADAPTER KEYS (A1): All 4 arms run behind the IDENTICAL live System-2
     multimodal Qwen2.5-VL-7B 12-skill router (4 base LIBERO-Goal + 8 interleaved same-room
     LIBERO-90 skills across LIVING_ROOM_SCENE3 & KITCHEN_SCENE4). Every episode logs
     `gate_letter`, `expected_letter`, `routing_correct`, `exec_prompt`, and `adapter_key`.
  2. PROPER rsLoRA RANK SCALING + EQUALIZED TASK-ID CONDITIONING + SANITY CONTROL (A2):
     - Applies Kalajdzievski (2023) rsLoRA scaling `scale = sqrt(8.0 / rank)` via KeyedLoRA's
       native dict weights (`scale = 0.353553` for rank-64, `1.0` for rank-8).
     - Includes `--stage sanity_r64`: single-task `t55` control comparing unscaled (1.0) vs.
       rsLoRA-scaled (`sqrt(8/64)`) rank-64 before evaluating continual interference.
     - Equalizes task-ID access: all shared rank-64 arms receive explicit router-emitted task
       tokens (`[TASK_E] .. [TASK_L]`) prepended to the canonical prompt during both training
       and live evaluation.
     - Matches current-task effective steps: `replay_tuned_r64_rs_taskid` runs 750 steps/task
       (3x total compute = full 250 current-task-equivalent steps under 1:1:1 balanced replay
       with cosine LR schedule), eliminating the 167-vs-250 step imbalance.
  3. POWERED 3-SEED CLUSTERED & TASK-LEVEL INFERENCE (A3):
     - 3 seeds ({11, 22, 33}) x 60 strictly disjoint starts (20 base + 40 same-room-8) x 4 arms
       = 720 live episodes (+ 20 single-task sanity episodes = 740 live episodes), exact bit-
       identical 13,664,256 trainable parameters per arm (asserted at runtime).
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import http.server
import io
import json
import math
import os
import sys
import time
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "experiments"))

OUT_DIR = REPO / "results" / "revival" / "r32_a_routed_scaled_continual"

# Interleaved 8 tasks across 2 shared rooms (4 LIVING_ROOM_SCENE3 + 4 KITCHEN_SCENE4)
SAME_ROOM_8_TASKS = [55, 24, 56, 25, 57, 26, 58, 27]
BASE_GOAL_TASKS = [0, 1, 2, 5]
ROOM_OF_TASK = {
    55: "LIVING_ROOM_SCENE3", 56: "LIVING_ROOM_SCENE3",
    57: "LIVING_ROOM_SCENE3", 58: "LIVING_ROOM_SCENE3",
    24: "KITCHEN_SCENE4", 25: "KITCHEN_SCENE4",
    26: "KITCHEN_SCENE4", 27: "KITCHEN_SCENE4",
}

SKILL_LIBRARY: List[Dict] = [
    {"letter": "A", "suite": "libero_goal", "task_id": 0,  "adapter_key": None,     "prompt": "open the middle drawer of the cabinet"},
    {"letter": "B", "suite": "libero_goal", "task_id": 1,  "adapter_key": None,     "prompt": "put the bowl on the stove"},
    {"letter": "C", "suite": "libero_goal", "task_id": 2,  "adapter_key": None,     "prompt": "put the wine bottle on top of the cabinet"},
    {"letter": "D", "suite": "libero_goal", "task_id": 5,  "adapter_key": None,     "prompt": "push the plate to the front of the stove"},
    {"letter": "E", "suite": "libero_90",   "task_id": 55, "adapter_key": "l90_55", "prompt": "pick up the alphabet soup and put it in the tray"},
    {"letter": "F", "suite": "libero_90",   "task_id": 24, "adapter_key": "l90_24", "prompt": "put the black bowl in the bottom drawer of the cabinet"},
    {"letter": "G", "suite": "libero_90",   "task_id": 56, "adapter_key": "l90_56", "prompt": "pick up the butter and put it in the tray"},
    {"letter": "H", "suite": "libero_90",   "task_id": 25, "adapter_key": "l90_25", "prompt": "put the black bowl on top of the cabinet"},
    {"letter": "I", "suite": "libero_90",   "task_id": 57, "adapter_key": "l90_57", "prompt": "pick up the cream cheese and put it in the tray"},
    {"letter": "J", "suite": "libero_90",   "task_id": 26, "adapter_key": "l90_26", "prompt": "put the wine bottle in the bottom drawer of the cabinet"},
    {"letter": "K", "suite": "libero_90",   "task_id": 58, "adapter_key": "l90_58", "prompt": "pick up the ketchup and put it in the tray"},
    {"letter": "L", "suite": "libero_90",   "task_id": 27, "adapter_key": "l90_27", "prompt": "put the wine bottle on the wine rack"},
]
SKILL_BY_LETTER = {s["letter"]: s for s in SKILL_LIBRARY}
LETTER_BY_TASK = {(s["suite"], s["task_id"]): s["letter"] for s in SKILL_LIBRARY}

SEED_START_CONFIG = {
    11: {"init_offset": 10, "n_trials": 5, "sim_seed": 101},
    22: {"init_offset": 15, "n_trials": 5, "sim_seed": 202},
    33: {"init_offset": 20, "n_trials": 5, "sim_seed": 303},
}

ARMS = (
    "mono_r64_rs_taskid",
    "replay_r64_rs_taskid",
    "replay_tuned_r64_rs_taskid",
    "detached_iso_r8_routed",
)

SANITY_ARMS = ("sanity_t55_r64_unscaled", "sanity_t55_r64_rslora")


def rslora_scale(rank: int) -> float:
    """Rank-stabilized LoRA scaling (Kalajdzievski 2023): 1.0 at r=8, sqrt(8/r) for r>8."""
    return float(math.sqrt(8.0 / float(rank)))


def format_taskid_prompt(letter: str, canon_prompt: str) -> str:
    """Explicit task-ID token prefix for shared arms (equalizes task-ID access with isolated keys)."""
    return f"[TASK_{letter}] {canon_prompt}"


def script_sha256() -> str:
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def build_router_prompt(user_cmd: str) -> str:
    menu = "\n".join(f"  {s['letter']}. {s['prompt']}" for s in SKILL_LIBRARY)
    return (
        "You are a multimodal robot skill router. Look at the scene image and the user command.\n"
        "Select the SINGLE letter (A-L) whose skill matches the user command and scene objects, "
        "or M if the command is invalid, impossible, or out of scope.\n"
        f"Skills:\n{menu}\n"
        "  M. HALT / impossible / out of scope\n"
        f"User command: \"{user_cmd}\"\n"
        "Respond with ONLY the single capital letter (A-M):"
    )


def _encode_png_b64(img_rgb_u8: np.ndarray) -> str:
    from PIL import Image
    buf = io.BytesIO()
    Image.fromarray(img_rgb_u8).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _post_json(url: str, payload: Dict, timeout: float = 120.0) -> Dict:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def run_train_sanity() -> None:
    """Single-task rank-64 sanity control on t55 (seed=11): unscaled (1.0) vs. rsLoRA (sqrt(8/64))."""
    import torch
    from lifelong_ood.experts.lora import add_node, keys_on
    from lifelong_ood.policy import adapt as AD
    from lifelong_ood.policy import data as D
    from lifelong_ood.policy.backbone import Prefix
    from revival_ablate_serve import load_backbone
    from revival_fewshot_vla import get_wrist_span, inject_rung_lora, load_l90_task_data, save_banks

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    ckpt_dir = OUT_DIR / "ckpts_sanity"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    seed = 11
    tid = 55
    letter = LETTER_BY_TASK[("libero_90", tid)]

    for arm, scale in (("sanity_t55_r64_unscaled", 1.0), ("sanity_t55_r64_rslora", rslora_scale(64))):
        ckpt_p = ckpt_dir / f"{arm}.pt"
        if ckpt_p.exists():
            print(f"[PR32-A SANITY] Skip existing {ckpt_p}", flush=True)
            continue
        t0 = time.time()
        bk = load_backbone("smolvla", device="cuda")
        norm = D.Norm.for_backbone(bk)
        demos90 = D.Demos90()
        obs_l, chunks_f, held_a, txt = load_l90_task_data(
            bk, norm, demos90, tid, k_demos=5, stride=2, augment_jitter=True, seed=seed,
        )
        # Apply same task-ID prompt prefix as shared arms
        tid_prompt = format_taskid_prompt(letter, txt)
        obs_l = [{**o, "prompt": tid_prompt} for o in obs_l]

        state, banks = inject_rung_lora(bk, "smolvla", "rung1_shared")
        params = add_node(banks, "shared", rank=64)
        opt = torch.optim.AdamW(params, lr=1e-4, weight_decay=1e-4)
        rng = np.random.default_rng(seed)
        gen = torch.Generator(device="cpu").manual_seed(seed)
        torch.manual_seed(seed)

        bank = AD.LazyPrefixBank(bk, obs_l)
        A_t = torch.as_tensor(chunks_f, dtype=torch.float32, device=bk.device)
        on = keys_on(state, {"shared": scale})
        losses = []
        for _ in range(250):
            idx = rng.integers(0, len(obs_l), size=min(16, len(obs_l)))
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
                loss = AD.flow_loss(bk, v, u, xt, t_f)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            losses.append(float(loss.detach()))
        meta = {
            "arm": arm, "rung": "rung1_shared", "rank": 64, "lora_scale": scale,
            "steps": 250, "lr": 1e-4, "seed": seed, "tid": tid, "letter": letter,
            "use_taskid_prefix": True, "script_sha256": script_sha256(),
            "loss_start": round(losses[0], 4), "loss_end": round(losses[-1], 4),
            "elapsed_sec": round(time.time() - t0, 1),
        }
        save_banks(banks, ["shared"], str(ckpt_p), meta)
        print(f"[PR32-A SANITY] {arm} scale={scale:.4f} loss {losses[0]:.4f}->{losses[-1]:.4f} ({time.time()-t0:.1f}s)", flush=True)
        del bk, state, banks
        torch.cuda.empty_cache()


def run_train(seed: int) -> None:
    """Train all 4 exact-parameter-matched, rsLoRA-scaled, task-ID-conditioned arms for one seed."""
    import torch
    from lifelong_ood.experts.lora import add_node, keys_on
    from lifelong_ood.policy import adapt as AD
    from lifelong_ood.policy import data as D
    from lifelong_ood.policy.backbone import Prefix
    from revival_ablate_serve import load_backbone
    from revival_fewshot_vla import (
        get_wrist_span,
        inject_rung_lora,
        load_anchor_data,
        load_l90_task_data,
        save_banks,
    )

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"

    ckpt_dir = OUT_DIR / f"ckpts_s{seed}"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    param_counts: Dict[str, int] = {}
    for arm in ARMS:
        ckpt_p = ckpt_dir / f"{arm}.pt"
        if ckpt_p.exists():
            print(f"[PR32-A TRAIN] Skip existing {ckpt_p}", flush=True)
            continue

        t0 = time.time()
        is_isolated = arm == "detached_iso_r8_routed"
        is_replay = arm in ("replay_r64_rs_taskid", "replay_tuned_r64_rs_taskid")
        is_tuned = arm == "replay_tuned_r64_rs_taskid"
        use_taskid_prefix = not is_isolated

        rank = 8 if is_isolated else 64
        scale = rslora_scale(rank)
        # 750 steps/task for replay_tuned = 3x steps -> full 250 current-task-equivalent steps under 1:1:1 balanced loss
        steps = 750 if is_tuned else 250
        lr = 1e-4
        batch = 16
        k = 5
        lora_rung = "rung2_isolated" if is_isolated else "rung1_shared"

        bk = load_backbone("smolvla", device="cuda")
        norm = D.Norm.for_backbone(bk)
        demos90 = D.Demos90()

        task_bundles = []
        task_text_to_key: Dict[str, str] = {}
        for tid in SAME_ROOM_8_TASKS:
            obs_l, chunks_f, held_a, txt = load_l90_task_data(
                bk, norm, demos90, tid, k_demos=k, stride=2,
                augment_jitter=True, seed=seed,
            )
            letter = LETTER_BY_TASK[("libero_90", tid)]
            key = f"l90_{tid}"
            task_text_to_key[txt.strip().lower()] = key
            if use_taskid_prefix:
                pref_txt = format_taskid_prompt(letter, txt)
                obs_l = [{**o, "prompt": pref_txt} for o in obs_l]
            task_bundles.append((tid, letter, key, txt, obs_l, chunks_f, held_a))
        print(
            f"[PR32-A TRAIN] {arm} s{seed}: loaded 8 tasks (rank={rank}, scale={scale:.4f}, steps={steps}, taskid_prefix={use_taskid_prefix})",
            flush=True,
        )

        anchor_bank, anchor_chunks = None, None
        if is_replay:
            a_obs, anchor_chunks = load_anchor_data(bk, norm, n_frames=96, seed=seed)
            anchor_bank = AD.LazyPrefixBank(bk, a_obs)

        state, banks = inject_rung_lora(bk, "smolvla", lora_rung)
        shared_mode = not is_isolated
        keys_saved = ["shared"] if shared_mode else [b[2] for b in task_bundles]

        total_trainable = 0
        if shared_mode:
            shared_params = add_node(banks, "shared", rank=rank)
            total_trainable = sum(p.numel() for p in shared_params)
            opt_shared = torch.optim.AdamW(shared_params, lr=lr, weight_decay=1e-4)

        rng = np.random.default_rng(seed)
        gen = torch.Generator(device="cpu").manual_seed(seed)
        torch.manual_seed(seed)
        prior_task_banks: List[tuple] = []

        for t_idx, (tid, letter, key, txt, obs_l, chunks_f, held_a) in enumerate(task_bundles):
            bank = AD.LazyPrefixBank(bk, obs_l)
            A_t = torch.as_tensor(chunks_f, dtype=torch.float32, device=bk.device)

            if is_isolated:
                params = add_node(banks, key, rank=rank)
                total_trainable += sum(p.numel() for p in params)
                opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
                sched = None
                on = keys_on(state, {key: scale})
            else:
                params = shared_params
                if is_tuned:
                    for pg in opt_shared.param_groups:
                        pg["lr"] = lr
                    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt_shared, T_max=steps, eta_min=1e-5)
                else:
                    sched = None
                opt = opt_shared
                on = keys_on(state, {"shared": scale})

            losses = []
            for _ in range(steps):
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

                    if is_replay and anchor_bank is not None:
                        rb_sz = max(6, batch // 2) if is_tuned else max(4, batch // 2)
                        jr = rng.integers(0, anchor_bank.n, size=min(rb_sz, anchor_bank.n))
                        rpre = anchor_bank.take(jr)
                        ra = torch.as_tensor(anchor_chunks[jr], dtype=torch.float32, device=bk.device)
                        tr, er = AD._flow_batch(len(jr), bk.H, bk.A, gen, bk.device)
                        xr = tr[:, None, None] * er + (1.0 - tr[:, None, None]) * ra
                        ur = (er - ra).reshape(len(jr), -1)
                        with on():
                            vr = bk.v_full(xr, tr, rpre)
                        loss_base = AD.flow_loss(bk, vr, ur, xr, tr)

                        if prior_task_banks:
                            p_pick = int(rng.integers(0, len(prior_task_banks)))
                            p_bank, p_A, p_held = prior_task_banks[p_pick]
                            jl = rng.integers(0, p_bank.n, size=min(rb_sz, p_bank.n))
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
                            if is_tuned:
                                # Balanced 1:1:1 with 750 steps => 250 current-task-equivalent gradient steps
                                loss = (loss_cur + loss_base + loss_prior) / 3.0
                            else:
                                loss = loss_cur + 0.5 * loss_base + 0.5 * loss_prior
                        else:
                            loss = 0.5 * (loss_cur + loss_base) if is_tuned else (loss_cur + 0.5 * loss_base)
                    else:
                        loss = loss_cur

                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                if sched is not None:
                    sched.step()
                losses.append(float(loss.detach()))

            print(f"[PR32-A TRAIN] {arm} s{seed} ({t_idx+1}/8) tid={tid} ({letter}) loss {losses[0]:.4f}->{losses[-1]:.4f}", flush=True)
            if is_replay:
                prior_task_banks.append((bank, A_t, held_a))

        param_counts[arm] = int(total_trainable)
        meta = {
            "arm": arm, "rung": lora_rung, "k": k, "rank": rank, "lora_scale": scale,
            "steps": steps, "lr": lr, "seed": seed, "use_taskid_prefix": use_taskid_prefix,
            "tasks": SAME_ROOM_8_TASKS, "task_text_to_key": task_text_to_key,
            "total_trainable_params": int(total_trainable),
            "script_sha256": script_sha256(),
            "elapsed_sec": round(time.time() - t0, 1),
        }
        save_banks(banks, keys_saved, str(ckpt_p), meta)
        print(f"[PR32-A TRAIN] Saved {ckpt_p} (params={total_trainable:,}, scale={scale:.4f}, {time.time() - t0:.1f}s)", flush=True)
        del bk, state, banks, prior_task_banks
        torch.cuda.empty_cache()

    if len(param_counts) == len(ARMS):
        uniq = set(param_counts.values())
        assert len(uniq) == 1, f"Parameter budget mismatch across arms: {param_counts}"
        print(f"[PR32-A PARAM PARITY VERIFIED] All 4 arms have exact trainable params = {next(iter(uniq)):,}", flush=True)


def run_serve_router(port: int) -> None:
    """Serve the live System-2 Multimodal Qwen2.5-VL-7B 12-skill router (A-L + M=HALT)."""
    import torch
    from PIL import Image
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
    from revival_r25_c_live_unmirrored import QWEN_LOCAL_PATH

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    device = "cuda"

    q_proc = AutoProcessor.from_pretrained(QWEN_LOCAL_PATH, local_files_only=True)
    q_model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        QWEN_LOCAL_PATH, torch_dtype=torch.bfloat16, device_map="cuda", local_files_only=True,
    ).eval()

    letters = [s["letter"] for s in SKILL_LIBRARY] + ["M"]
    letter_ids = [int(q_proc.tokenizer.encode(ch, add_special_tokens=False)[-1]) for ch in letters]

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            return

        def do_POST(self):
            ln = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(ln).decode("utf-8"))
            raw_png = base64.b64decode(body["png_b64"])
            user_cmd = str(body.get("user_prompt", ""))
            im_pil = Image.open(io.BytesIO(raw_png)).convert("RGB")
            t0 = time.time()
            ptxt = build_router_prompt(user_cmd)
            msgs = [{"role": "user", "content": [{"type": "image", "image": im_pil}, {"type": "text", "text": ptxt}]}]
            txt = q_proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            inp = q_proc(text=[txt], images=[im_pil], return_tensors="pt").to(device)
            with torch.no_grad():
                logits = q_model(**inp).logits[0, -1, letter_ids].float()
                probs = torch.softmax(logits, dim=0).cpu().tolist()
            best_i = int(np.argmax(probs))
            letter = letters[best_i]
            l_prob = float(probs[best_i])
            if letter == "M":
                resp = {
                    "decision": "HALT", "letter": "M", "letter_prob": round(l_prob, 4),
                    "canon_prompt": None, "adapter_key": None,
                    "lat_ms": round((time.time() - t0) * 1000.0, 2),
                }
            else:
                sk = SKILL_BY_LETTER[letter]
                resp = {
                    "decision": "ACT", "letter": letter, "letter_prob": round(l_prob, 4),
                    "canon_prompt": sk["prompt"], "adapter_key": sk["adapter_key"],
                    "lat_ms": round((time.time() - t0) * 1000.0, 2),
                }
            data = json.dumps(resp).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", port), Handler)
    print(f"[PR32-A SYSTEM-2 ROUTER] Listening on 127.0.0.1:{port}", flush=True)
    srv.serve_forever()


def run_serve_vla(arm: str, port: int, seed: int, is_sanity: bool = False) -> None:
    """Serve any PR32-A arm with explicit router-provided adapter_key / rsLoRA scale."""
    from lifelong_ood.policy.backbone import Prefix
    from lifelong_ood.policy.parts_flow import ProprioHeld
    from lifelong_ood.policy.serve import GuidedPolicy, serve, warm
    from revival_ablate_serve import load_backbone
    from revival_fewshot_vla import get_wrist_span, load_banks

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"

    ckpt_p = (OUT_DIR / "ckpts_sanity" / f"{arm}.pt") if is_sanity else (OUT_DIR / f"ckpts_s{seed}" / f"{arm}.pt")
    assert ckpt_p.exists(), f"Missing PR32-A checkpoint: {ckpt_p}"

    bk = load_backbone("smolvla", device="cuda")
    state, _banks, meta = load_banks(bk, "smolvla", str(ckpt_p))
    scale = float(meta["lora_scale"])
    is_isolated = (arm == "detached_iso_r8_routed")

    class PR32Hooks:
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
            self.active_key = (meta_in or {}).get("adapter_key") or None

        def rewrite(self, obs, meta_in):
            # Router passes adapter_key via meta/adapter_key (NO oracle string lookup inside VLA!)
            if "adapter_key" in meta_in:
                rk = meta_in["adapter_key"]
                self.active_key = rk if (rk and rk != "NONE") else None
            if is_isolated:
                state["on"] = {self.active_key: scale} if self.active_key is not None else {}
            else:
                state["on"] = {"shared": scale}
            self.apply_i1 = self.active_key is not None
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

    policy = GuidedPolicy(bk, hooks=PR32Hooks())
    warm(policy)
    print(f"[PR32-A VLA] Serving {arm} s{seed} (scale={scale:.4f}, iso={is_isolated}) on 127.0.0.1:{port}", flush=True)
    serve(policy, port, host="127.0.0.1")


def run_client(arm: str, seed: int, vla_port: int, router_port: Optional[int], is_sanity: bool = False) -> None:
    """Evaluate one PR32-A arm behind the live System-2 Qwen2.5-VL-7B router (or sanity t55 control)."""
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv
    from openpi_client import image_tools
    from openpi_client import websocket_client_policy as wcp

    out_p = (OUT_DIR / f"eval_{arm}.json") if is_sanity else (OUT_DIR / f"eval_{arm}__s{seed}.json")
    if out_p.exists():
        print(f"[PR32-A CLIENT] Skip existing {out_p}", flush=True)
        return

    cfg = SEED_START_CONFIG[seed]
    init_offset = int(cfg["init_offset"])
    n_trials = 10 if is_sanity else int(cfg["n_trials"])
    sim_seed = int(cfg["sim_seed"])
    use_taskid_prefix = (arm != "detached_iso_r8_routed")

    client = wcp.WebsocketClientPolicy(host="127.0.0.1", port=vla_port)
    b_goal = benchmark.get_benchmark_dict()["libero_goal"]()
    b_90 = benchmark.get_benchmark_dict()["libero_90"]()

    def _quat2axisangle(quat):
        q = np.asarray(quat, dtype=np.float64)
        q3 = float(np.clip(q[3], -1.0, 1.0))
        den = math.sqrt(max(0.0, 1.0 - q3 * q3))
        if math.isclose(den, 0.0):
            return np.zeros(3, dtype=np.float64)
        return (q[:3] * 2.0 * math.acos(q3)) / den

    def _eval_ep(suite_name: str, suite_obj, tid: int, init_idx: int, max_steps: int = 400) -> Dict:
        task = suite_obj.get_task(tid)
        init_states = suite_obj.get_task_init_states(tid)
        bddl = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
        env = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=256, camera_widths=256)
        env.seed(sim_seed + init_idx)
        env.reset()
        obs = env.set_init_state(init_states[init_idx % len(init_states)])
        for _ in range(10):
            obs, _, _, _ = env.step([0.0] * 6 + [-1.0])

        user_prompt = task.language
        expected_letter = LETTER_BY_TASK[(suite_name, int(tid))]

        if is_sanity:
            gate_letter = expected_letter
            routing_correct = True
            halted = False
            adapter_key = f"l90_{tid}"
            exec_prompt = format_taskid_prompt(expected_letter, user_prompt)
            router_lat_ms = 0.0
        else:
            assert router_port is not None
            # Unmirrored upright RGB frame for System-2 Qwen2.5-VL-7B router
            img_upr = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])
            img_unmir = np.ascontiguousarray(img_upr[:, ::-1])
            gout = _post_json(
                f"http://127.0.0.1:{router_port}/route",
                {"png_b64": _encode_png_b64(img_unmir), "user_prompt": user_prompt},
                timeout=120.0,
            )
            gate_letter = str(gout["letter"])
            routing_correct = (gate_letter == expected_letter)
            halted = (gout["decision"] == "HALT")
            adapter_key = gout.get("adapter_key")
            canon_p = gout.get("canon_prompt") or user_prompt
            router_lat_ms = float(gout.get("lat_ms", 0.0))
            if halted:
                env.close()
                return {
                    "task_id": int(tid), "room": ROOM_OF_TASK.get(int(tid), "LIBERO_GOAL"),
                    "init_idx": int(init_idx), "user_prompt": user_prompt,
                    "expected_letter": expected_letter, "gate_letter": gate_letter,
                    "routing_correct": routing_correct, "halted": True,
                    "adapter_key": None, "exec_prompt": None,
                    "router_lat_ms": router_lat_ms, "success": False, "steps": 0,
                }
            # Shared arms get explicit router-emitted task token for E..L; isolated gets adapter_key
            if use_taskid_prefix and adapter_key is not None:
                exec_prompt = format_taskid_prompt(gate_letter, canon_p)
            else:
                exec_prompt = canon_p

        plan: List[np.ndarray] = []
        done = False
        steps = 0
        for step in range(max_steps):
            steps = step + 1
            if not plan:
                img_a = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])
                img_w = np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1])
                img_a_224 = image_tools.convert_to_uint8(image_tools.resize_with_pad(img_a, 224, 224))
                img_w_224 = image_tools.convert_to_uint8(image_tools.resize_with_pad(img_w, 224, 224))
                state_vec = np.concatenate((
                    obs["robot0_eef_pos"],
                    _quat2axisangle(obs["robot0_eef_quat"]),
                    obs["robot0_gripper_qpos"],
                ))
                el = {
                    "observation/image": img_a_224,
                    "observation/wrist_image": img_w_224,
                    "observation/state": state_vec,
                    "prompt": exec_prompt,
                    "meta/episode_start": (step == 0),
                    "meta/adapter_key": adapter_key if adapter_key is not None else "NONE",
                }
                chunk = np.asarray(client.infer(el)["actions"], dtype=np.float64)
                plan = list(chunk[:5])
            act = plan.pop(0).tolist()
            obs, _, done, _ = env.step(act)
            if done:
                break
        env.close()
        return {
            "task_id": int(tid),
            "room": ROOM_OF_TASK.get(int(tid), "LIBERO_GOAL"),
            "init_idx": int(init_idx),
            "user_prompt": user_prompt,
            "expected_letter": expected_letter,
            "gate_letter": gate_letter,
            "routing_correct": routing_correct,
            "halted": False,
            "adapter_key": adapter_key,
            "exec_prompt": exec_prompt,
            "router_lat_ms": router_lat_ms,
            "success": bool(done),
            "steps": int(steps),
        }

    t0 = time.time()
    if is_sanity:
        eps = [_eval_ep("libero_90", b_90, 55, init_offset + k) for k in range(n_trials)]
        sr_k = sum(int(e["success"]) for e in eps)
        payload = {
            "arm": arm, "seed": seed, "tid": 55, "n": len(eps), "sr_k": sr_k,
            "sr_rate": round(sr_k / len(eps), 4), "script_sha256": script_sha256(),
            "elapsed_sec": round(time.time() - t0, 1), "episodes": eps,
        }
        out_p.write_text(json.dumps(payload, indent=2))
        print(f"[PR32-A SANITY SAVED] {out_p} | t55 SR={sr_k}/{len(eps)}", flush=True)
        return

    eps_by_reg: Dict[str, List[Dict]] = {"base_goal": [], "same_room_8": []}
    for tid in BASE_GOAL_TASKS:
        for k in range(n_trials):
            eps_by_reg["base_goal"].append(_eval_ep("libero_goal", b_goal, tid, init_offset + k))
    for tid in SAME_ROOM_8_TASKS:
        for k in range(n_trials):
            eps_by_reg["same_room_8"].append(_eval_ep("libero_90", b_90, tid, init_offset + k))

    metrics = {
        reg: {
            "n": len(el),
            "sr_k": sum(int(e["success"]) for e in el),
            "sr_rate": round(sum(int(e["success"]) for e in el) / len(el), 4),
            "route_ok_k": sum(int(e["routing_correct"]) for e in el),
            "halt_k": sum(int(e["halted"]) for e in el),
        }
        for reg, el in eps_by_reg.items()
    }
    payload = {
        "arm": arm, "seed": seed, "init_offset": init_offset, "sim_seed": sim_seed,
        "script_sha256": script_sha256(), "elapsed_sec": round(time.time() - t0, 1),
        "metrics": metrics, "episodes_by_regime": eps_by_reg,
    }
    out_p.write_text(json.dumps(payload, indent=2))
    print(f"[PR32-A SAVED] {out_p} | metrics={metrics}", flush=True)


def run_summarize() -> None:
    """Summarize PR32-A with 24-block (seed x task), exact 8-task 2^8, McNemar, and router audit."""
    from scipy.stats import binomtest

    seeds = [11, 22, 33]
    by_arm = {arm: [json.loads((OUT_DIR / f"eval_{arm}__s{s}.json").read_text()) for s in seeds] for arm in ARMS}
    sanity = {}
    for sarm in SANITY_ARMS:
        sp = OUT_DIR / f"eval_{sarm}.json"
        if sp.exists():
            sd = json.loads(sp.read_text())
            sanity[sarm] = {"sr_k": sd["sr_k"], "n": sd["n"], "sr_rate": sd["sr_rate"]}

    def _collect(arm: str, reg: str):
        vec, by_blk, by_task, by_room = [], {}, {}, {}
        rt_ok = halt_k = 0
        for sd, d in zip(seeds, by_arm[arm]):
            for ep in d["episodes_by_regime"][reg]:
                ok = int(bool(ep["success"]))
                vec.append(ok)
                rt_ok += int(bool(ep["routing_correct"]))
                halt_k += int(bool(ep["halted"]))
                tid = int(ep["task_id"])
                rm = str(ep["room"])
                by_blk.setdefault((sd, tid), []).append(ok)
                by_task.setdefault(tid, []).append(ok)
                by_room.setdefault(rm, []).append(ok)
        blk_m = {k: float(np.mean(v)) for k, v in by_blk.items()}
        tsk_m = {k: float(np.mean(v)) for k, v in by_task.items()}
        return vec, blk_m, tsk_m, by_task, by_room, rt_ok, halt_k

    def _contrast(arm_a: str, arm_b: str, reg: str) -> Dict:
        va, ba, ta, raw_ta, _, _, _ = _collect(arm_a, reg)
        vb, bb, tb, raw_tb, _, _, _ = _collect(arm_b, reg)
        b = sum(1 for x, y in zip(va, vb) if x == 1 and y == 0)
        c = sum(1 for x, y in zip(va, vb) if x == 0 and y == 1)
        p_mc = float(binomtest(b, b + c, 0.5).pvalue) if (b + c) else 1.0

        bkeys = sorted(ba.keys())
        bdiffs = np.array([ba[k] - bb[k] for k in bkeys], dtype=np.float64)
        if len(bdiffs) <= 12:
            signs = ((np.arange(1 << len(bdiffs))[:, None] >> np.arange(len(bdiffs))) & 1) * 2 - 1
        else:
            signs = np.random.default_rng(42).choice([-1, 1], size=(50000, len(bdiffs)))
        p_blk = float((np.abs((signs * bdiffs).mean(axis=1)) >= abs(float(bdiffs.mean())) - 1e-12).mean())

        tkeys = sorted(ta.keys())
        tdiffs = np.array([ta[k] - tb[k] for k in tkeys], dtype=np.float64)
        tsigns = ((np.arange(1 << len(tkeys))[:, None] >> np.arange(len(tkeys))) & 1) * 2 - 1
        p_tsk = float((np.abs((tsigns * tdiffs).mean(axis=1)) >= abs(float(tdiffs.mean())) - 1e-12).mean())

        return {
            "n": len(va), "arm_a": arm_a, "arm_b": arm_b, "regime": reg,
            "k_a": sum(va), "k_b": sum(vb),
            "rate_a": round(sum(va) / len(va), 4), "rate_b": round(sum(vb) / len(vb), 4),
            "b": b, "c": c, "p_mcnemar": p_mc,
            "n_blocks": len(bkeys), "p_block_perm": round(p_blk, 6),
            "n_tasks": len(tkeys), "p_task_perm_exact": round(p_tsk, 6),
            "per_task": {f"t{k}": {"a": f"{sum(raw_ta[k])}/{len(raw_ta[k])}", "b": f"{sum(raw_tb[k])}/{len(raw_tb[k])}"} for k in tkeys},
        }

    arm_summary = {}
    for arm in ARMS:
        arm_summary[arm] = {}
        for reg in ("base_goal", "same_room_8"):
            v, _, _, raw_t, raw_r, rt_ok, hk = _collect(arm, reg)
            arm_summary[arm][reg] = {
                "n": len(v), "sr_k": sum(v), "sr_rate": round(sum(v) / len(v), 4),
                "route_ok_k": rt_ok, "halt_k": hk,
                "by_room": {rm: f"{sum(vs)}/{len(vs)}" for rm, vs in sorted(raw_r.items())},
                "by_task": {f"t{t}": f"{sum(vs)}/{len(vs)}" for t, vs in sorted(raw_t.items())},
            }

    summary = {
        "script_sha256": script_sha256(),
        "seeds": seeds,
        "tasks": SAME_ROOM_8_TASKS,
        "sanity_r64": sanity,
        "arm_summary": arm_summary,
        "contrasts": {
            "H_R32_1_det_routed_vs_replay_rs_taskid_same8": _contrast("detached_iso_r8_routed", "replay_r64_rs_taskid", "same_room_8"),
            "H_R32_2_det_routed_vs_replay_tuned_rs_taskid_same8": _contrast("detached_iso_r8_routed", "replay_tuned_r64_rs_taskid", "same_room_8"),
            "H_R32_3_det_routed_vs_mono_rs_taskid_same8": _contrast("detached_iso_r8_routed", "mono_r64_rs_taskid", "same_room_8"),
            "H_R32_4_det_routed_vs_replay_rs_taskid_base": _contrast("detached_iso_r8_routed", "replay_r64_rs_taskid", "base_goal"),
            "H_R32_5_det_routed_vs_replay_tuned_rs_taskid_base": _contrast("detached_iso_r8_routed", "replay_tuned_r64_rs_taskid", "base_goal"),
            "expl_tuned_vs_matched_replay_rs_same8": _contrast("replay_tuned_r64_rs_taskid", "replay_r64_rs_taskid", "same_room_8"),
        },
    }
    out_p = OUT_DIR / "pr32_a_routed_scaled_summary.json"
    out_p.write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=("train_sanity", "train", "serve_router", "serve_vla", "client", "summarize"))
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--arm", type=str, default="detached_iso_r8_routed")
    ap.add_argument("--vla-port", type=int, default=10300)
    ap.add_argument("--router-port", type=int, default=10400)
    ap.add_argument("--sanity", action="store_true")
    args = ap.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    if args.stage == "train_sanity":
        run_train_sanity()
    elif args.stage == "train":
        run_train(args.seed)
    elif args.stage == "serve_router":
        run_serve_router(args.router_port)
    elif args.stage == "serve_vla":
        run_serve_vla(args.arm, args.vla_port, args.seed, is_sanity=args.sanity)
    elif args.stage == "client":
        run_client(args.arm, args.seed, args.vla_port, None if args.sanity else args.router_port, is_sanity=args.sanity)
    elif args.stage == "summarize":
        run_summarize()


if __name__ == "__main__":
    main()
