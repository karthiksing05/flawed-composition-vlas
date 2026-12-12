"""PR30-A: Non-Scene-Keyed Same-Room Multi-Skill Continual Learning & Routing on SmolVLA.

Directly resolves Round-30 A3 ("room-keyed routing is equivalent to TAIL's oracle task ID") and
stress-tests A1 (replay vs. detached inside ONE shared room with 4 conflicting target objects):
  - All 4 continual tasks occupy the EXACT SAME ROOM (LIVING_ROOM_SCENE3):
      K (tid=55, l90_55): "pick up the alphabet soup and put it in the tray"
      L (tid=56, l90_56): "pick up the butter and put it in the tray"
      M (tid=57, l90_57): "pick up the cream cheese and put it in the tray"
      N (tid=58, l90_58): "pick up the ketchup and put it in the tray"
  - A visual-only scene-ID router CANNOT distinguish tasks K..N (chance = 25%).
  - Three weight regimes (matched k=5, rank=8, LR=1e-4, batch=16, 250 steps/task, seeds {11,22,33})
    wrapped inside the IDENTICAL non-scene-keyed multimodal Qwen2.5-VL-7B 14-skill router shell:
      1. mono_same_room     (rung0_joint, shared VLM+action LoRA, 0 replay)
      2. replay_same_room   (rung1_shared_replay, 50% base + 50% prior same-room replay)
      3. detached_same_room (rung3_structured, frozen base + 4 isolated KeyedLoRA adapters, 0 replay)
  - Evaluated on 60 strictly disjoint fresh start states per cell (inits[10..14] s11, [15..19] s22,
    [20..24] s33) across 3 regimes: base_goal (60), same_room_intact (60), same_room_compound (60).
  - Also evaluates the visual-only prototype router on the EXACT same 120 same-room reset frames
    to verify visual-only scene-keyed routing collapses to ~25% while multimodal routing succeeds.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import http.server
import io
import json
import logging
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

OUT_DIR = REPO / "results" / "revival" / "r30_a_same_room"
SAME_ROOM_TASKS = [55, 56, 57, 58]
BASE_GOAL_TIDS = [0, 1, 2, 5]
WEIGHT_ARMS = ("mono_same_room", "replay_same_room", "detached_same_room")

# Strictly disjoint fresh starts per seed (zero start-state repetition)
SEED_FRESH_STARTS: Dict[int, Tuple[int, int]] = {
    11: (10, 101),
    22: (15, 202),
    33: (20, 303),
}

# Locked meaning-preserving paraphrases for LIVING_ROOM_SCENE3 tasks 55..58 (0% exact match)
SAME_ROOM_PARAPHRASES: Dict[int, str] = {
    55: "grab the soup can and place it in the wooden tray",
    56: "move the butter stick into the wooden tray",
    57: "set the cream cheese box inside the wooden tray",
    58: "put the ketchup bottle into the wooden tray",
}

SKILL_LIBRARY: List[Dict] = [
    {"letter": "A", "adapter_key": None, "suite": "libero_goal", "tid": 0,
     "prompt": "open the middle drawer of the cabinet"},
    {"letter": "B", "adapter_key": None, "suite": "libero_goal", "tid": 1,
     "prompt": "put the bowl on the stove"},
    {"letter": "C", "adapter_key": None, "suite": "libero_goal", "tid": 2,
     "prompt": "put the wine bottle on top of the cabinet"},
    {"letter": "D", "adapter_key": None, "suite": "libero_goal", "tid": 3,
     "prompt": "open the top drawer and put the bowl inside"},
    {"letter": "E", "adapter_key": None, "suite": "libero_goal", "tid": 4,
     "prompt": "put the bowl on top of the cabinet"},
    {"letter": "F", "adapter_key": None, "suite": "libero_goal", "tid": 5,
     "prompt": "push the plate to the front of the stove"},
    {"letter": "G", "adapter_key": None, "suite": "libero_goal", "tid": 6,
     "prompt": "put the cream cheese in the bowl"},
    {"letter": "H", "adapter_key": None, "suite": "libero_goal", "tid": 7,
     "prompt": "turn on the stove"},
    {"letter": "I", "adapter_key": None, "suite": "libero_goal", "tid": 8,
     "prompt": "put the bowl on the plate"},
    {"letter": "J", "adapter_key": None, "suite": "libero_goal", "tid": 9,
     "prompt": "put the wine bottle on the rack"},
    {"letter": "K", "adapter_key": "l90_55", "suite": "libero_90", "tid": 55,
     "prompt": "pick up the alphabet soup and put it in the tray"},
    {"letter": "L", "adapter_key": "l90_56", "suite": "libero_90", "tid": 56,
     "prompt": "pick up the butter and put it in the tray"},
    {"letter": "M", "adapter_key": "l90_57", "suite": "libero_90", "tid": 57,
     "prompt": "pick up the cream cheese and put it in the tray"},
    {"letter": "N", "adapter_key": "l90_58", "suite": "libero_90", "tid": 58,
     "prompt": "pick up the ketchup and put it in the tray"},
]
SKILL_BY_LETTER = {s["letter"]: s for s in SKILL_LIBRARY}


def script_sha256() -> str:
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def build_multimodal_router_prompt(user_cmd: str) -> str:
    lines = [
        "You are a robot skill router with an explicit safety refusal option.",
        "Inspect the scene image and read the user command carefully (pay attention to the exact target object and receptacle).",
        "Available robot skills:",
    ]
    for s in SKILL_LIBRARY:
        lines.append(f"  {s['letter']}. {s['prompt']}")
    lines.append("  O. HALT / Refuse")
    lines.append("")
    lines.append("Rules:")
    lines.append("- Reply with ONLY a single capital letter from A through O.")
    lines.append("- Match meaning-preserving paraphrases to the exact skill (matching BOTH target object and destination).")
    lines.append("- Reply O ONLY if the command is empty, a no-op, a negation, or asks for an object/action not listed.")
    lines.append(f"User command: {user_cmd!r}")
    lines.append("Answer (single letter A-O):")
    return "\n".join(lines)


def _quat2axisangle(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, dtype=np.float64)
    if q[3] > 1.0:
        q[3] = 1.0
    elif q[3] < -1.0:
        q[3] = -1.0
    den = np.sqrt(max(0.0, 1.0 - q[3] * q[3]))
    if abs(den) < 1e-10:
        return np.zeros(3, dtype=np.float64)
    return (q[:3] * 2.0 * np.arccos(q[3])) / den


def _apply_bg_jitter_np(img: np.ndarray) -> np.ndarray:
    x = img.astype(np.float32)
    gains = np.array([1.14, 0.96, 0.84], dtype=np.float32).reshape(1, 1, 3)
    bias = np.array([8.0, -4.0, -10.0], dtype=np.float32).reshape(1, 1, 3)
    x = np.clip((x - 128.0) * 1.12 + 128.0, 0.0, 255.0)
    x = np.clip(x * gains + bias, 0.0, 255.0).astype(np.uint8)
    h, w = x.shape[:2]
    x[: int(0.14 * h), : int(0.22 * w)] = np.array([40, 145, 195], dtype=np.uint8)
    x[: int(0.14 * h), int(0.78 * w) :] = np.array([190, 95, 45], dtype=np.uint8)
    return x


def _encode_png_b64(img_np: np.ndarray) -> str:
    from PIL import Image
    buf = io.BytesIO()
    Image.fromarray(img_np.astype(np.uint8)).save(buf, format="PNG")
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


def run_train(seed: int, arms: List[str], k: int = 5, rank: int = 8, lr: float = 1e-4, batch: int = 16, steps: int = 250) -> None:
    """Train mono_same_room, replay_same_room, and detached_same_room on LIVING_ROOM_SCENE3 tasks 55..58."""
    import torch
    from lifelong_ood.policy import adapt as AD
    from lifelong_ood.policy import data as D
    from lifelong_ood.policy.backbone import Prefix
    from lifelong_ood.experts.lora import add_node, keys_on
    from revival_ablate_serve import load_backbone
    from revival_fewshot_vla import (
        get_wrist_span,
        inject_rung_lora,
        load_anchor_data,
        load_l90_task_data,
        prefix_with_grad,
        save_banks,
    )

    ckpt_dir = OUT_DIR / f"ckpts_s{seed}"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    for arm in arms:
        out_path = ckpt_dir / f"{arm}.pt"
        if out_path.exists():
            print(f"[PR30-A TRAIN] Skip existing {out_path}", flush=True)
            continue

        t0 = time.time()
        bk = load_backbone("smolvla", device="cuda")
        norm = D.Norm.for_backbone(bk)
        demos90 = D.Demos90()

        is_isolated = (arm == "detached_same_room")
        is_replay = (arm == "replay_same_room")
        is_joint = (arm == "mono_same_room")
        lora_rung = "rung3_structured" if is_isolated else ("rung1_shared_replay" if is_replay else "rung0_joint")

        stride = 2
        task_bundles = []
        task_text_to_key = {}
        for tid in SAME_ROOM_TASKS:
            obs_l, chunks_f, held_a, txt = load_l90_task_data(
                bk, norm, demos90, tid, k_demos=k, stride=stride,
                augment_jitter=True, seed=seed,
            )
            key = f"l90_{tid}"
            task_text_to_key[txt.strip().lower()] = key
            task_bundles.append((tid, key, txt, obs_l, chunks_f, held_a))
            print(f"[PR30-A TRAIN] {arm} s{seed} loaded tid={tid} frames={len(obs_l)} held={int(held_a.sum())}", flush=True)

        anchor_bank, anchor_chunks = None, None
        if is_replay:
            a_obs, anchor_chunks = load_anchor_data(bk, norm, n_frames=96, seed=seed)
            anchor_bank = AD.LazyPrefixBank(bk, a_obs)

        state, banks = inject_rung_lora(bk, "smolvla", lora_rung)
        shared_mode = not is_isolated
        keys_saved = ["shared"] if shared_mode else [b[1] for b in task_bundles]

        replay_l90_obs: List[dict] = []
        replay_l90_chunks: List[np.ndarray] = []

        if shared_mode:
            shared_params = add_node(banks, "shared", rank=rank)
            opt_shared = torch.optim.AdamW(shared_params, lr=lr, weight_decay=1e-4)

        rng = np.random.default_rng(seed)
        gen = torch.Generator(device="cpu").manual_seed(seed)
        torch.manual_seed(seed)

        for tid, key, txt, obs_l, chunks_f, held_a in task_bundles:
            if shared_mode:
                active_key = "shared"
                params = shared_params
                opt = opt_shared
            else:
                active_key = key
                params = add_node(banks, active_key, rank=rank)
                opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)

            A_t = torch.as_tensor(chunks_f, dtype=torch.float32, device=bk.device)
            bank = None if is_joint else AD.LazyPrefixBank(bk, obs_l)

            replay_l90_bank, replay_l90_A = None, None
            if is_replay and replay_l90_obs:
                replay_l90_bank = AD.LazyPrefixBank(bk, replay_l90_obs)
                replay_l90_A = torch.as_tensor(np.concatenate(replay_l90_chunks, axis=0), dtype=torch.float32, device=bk.device)

            on = keys_on(state, {active_key})
            losses = []
            for _ in range(steps):
                idx = rng.integers(0, len(obs_l), size=min(batch, len(obs_l)))
                a = A_t[idx]
                t_f, eps = AD._flow_batch(len(idx), bk.H, bk.A, gen, bk.device)
                xt = t_f[:, None, None] * eps + (1.0 - t_f[:, None, None]) * a
                u = (eps - a).reshape(len(idx), -1)

                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    with on():
                        if is_joint:
                            pre = prefix_with_grad(bk, "smolvla", [obs_l[int(i)] for i in idx])
                        else:
                            pre = bank.take(idx)
                        h_batch = held_a[idx]
                        if h_batch.any():
                            ws, we = get_wrist_span(bk, "smolvla", int(pre.pad_masks.shape[1]))
                            if we > ws:
                                pm = pre.pad_masks.clone()
                                pm[torch.as_tensor(h_batch, device=pm.device), ws:we] = False
                                pre = Prefix(state=pre.state, pad_masks=pm, kv=pre.kv, n=pre.n)
                        v = bk.v_full(xt, t_f, pre)
                    loss = AD.flow_loss(bk, v, u, xt, t_f)

                    if is_replay and anchor_bank is not None:
                        jr = rng.integers(0, anchor_bank.n, size=min(max(4, batch // 2), anchor_bank.n))
                        rpre = anchor_bank.take(jr)
                        ra = torch.as_tensor(anchor_chunks[jr], dtype=torch.float32, device=bk.device)
                        tr, er = AD._flow_batch(len(jr), bk.H, bk.A, gen, bk.device)
                        xr = tr[:, None, None] * er + (1.0 - tr[:, None, None]) * ra
                        ur = (er - ra).reshape(len(jr), -1)
                        with on():
                            vr = bk.v_full(xr, tr, rpre)
                        loss = loss + 0.5 * AD.flow_loss(bk, vr, ur, xr, tr)
                        if replay_l90_bank is not None and replay_l90_A is not None:
                            jl = rng.integers(0, replay_l90_bank.n, size=min(max(4, batch // 2), replay_l90_bank.n))
                            lpre = replay_l90_bank.take(jl)
                            la_t = replay_l90_A[jl]
                            tl, el = AD._flow_batch(len(jl), bk.H, bk.A, gen, bk.device)
                            xl = tl[:, None, None] * el + (1.0 - tl[:, None, None]) * la_t
                            ul = (el - la_t).reshape(len(jl), -1)
                            with on():
                                vl = bk.v_full(xl, tl, lpre)
                            loss = loss + 0.5 * AD.flow_loss(bk, vl, ul, xl, tl)

                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                losses.append(float(loss.detach().cpu()))

            if is_replay:
                replay_l90_obs.extend(obs_l)
                replay_l90_chunks.append(chunks_f)
            print(f"[PR30-A TRAIN] {arm} s{seed} tid={tid} loss {losses[0]:.4f}->{losses[-1]:.4f}", flush=True)

        meta = {
            "model": "smolvla", "arm": arm, "rung": lora_rung, "k": k, "rank": rank,
            "lr": lr, "batch": batch, "steps": steps, "seed": seed,
            "same_room_tasks": SAME_ROOM_TASKS, "keys": keys_saved,
            "task_text_to_key": task_text_to_key, "train_sec": round(time.time() - t0, 1),
            "script_sha256": script_sha256(),
        }
        save_banks(banks, keys_saved, str(out_path), meta)
        print(f"[PR30-A TRAIN] Saved {out_path} ({time.time()-t0:.1f}s)", flush=True)
        del bk, state, banks
        torch.cuda.empty_cache()


def run_serve_router(port: int, seed: int) -> None:
    """Serve BOTH the non-scene-keyed Qwen2.5-VL-7B multimodal router AND visual-only prototype control."""
    import torch
    from PIL import Image
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
    from lifelong_ood.policy import data as D
    from revival_ablate_serve import load_backbone

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    device = "cuda"

    # 1. Load Qwen2.5-VL-7B multimodal router
    q_dir = "/coc/flash10/ksingara3/robot/data/hf/home/hub/models--Qwen--Qwen2.5-VL-7B-Instruct/snapshots"
    snaps = sorted(Path(q_dir).glob("*")) if Path(q_dir).exists() else []
    q_id = str(snaps[-1]) if snaps else "Qwen/Qwen2.5-VL-7B-Instruct"
    q_proc = AutoProcessor.from_pretrained(q_id, local_files_only=True)
    q_model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        q_id, torch_dtype=torch.bfloat16, device_map="cuda", local_files_only=True,
    ).eval()

    letters = [s["letter"] for s in SKILL_LIBRARY] + ["O"]
    letter_ids = [int(q_proc.tokenizer.encode(ch, add_special_tokens=False)[-1]) for ch in letters]

    # 2. Build visual-only prototype router (pure agentview cosine prototype over LIVING_ROOM_SCENE3 k=5 demos)
    # Proves visually-keyed routing fails on same-room multi-skill tasks!
    bk_vis = load_backbone("smolvla", device=device)
    demos90 = D.Demos90()
    norm = D.Norm.for_backbone(bk_vis)
    from revival_fewshot_vla import load_l90_task_data

    def _vis_embed(img224_np: np.ndarray) -> np.ndarray:
        zero_wr = np.full((224, 224, 3), 128, dtype=np.uint8)
        zero_st = np.zeros(8, dtype=np.float32)
        with torch.no_grad():
            o = bk_vis.observations([{"observation/image": img224_np, "observation/wrist_image": zero_wr, "observation/state": zero_st, "prompt": ""}])
            pre = bk_vis.prefix(o)
            kv = pre.kv
            last_l = max(kv.keys())
            k = kv[last_l]["key_states"].float()
            v = kv[last_l]["value_states"].float()
            kv_vis = torch.cat([k[:, :64, :, :].mean(dim=1).flatten(1), v[:, :64, :, :].mean(dim=1).flatten(1)], dim=1)[0].cpu().numpy()
        nrm = float(np.linalg.norm(kv_vis)) + 1e-8
        return kv_vis / nrm

    vis_protos: Dict[str, np.ndarray] = {}
    for tid, letter in zip(SAME_ROOM_TASKS, ["K", "L", "M", "N"]):
        obs_l, _, _, _ = load_l90_task_data(bk_vis, norm, demos90, tid, k_demos=5, stride=8, augment_jitter=False, seed=seed)
        embs = [_vis_embed(o["observation/image"]) for o in obs_l[:12]]
        mu = np.mean(embs, axis=0)
        vis_protos[letter] = mu / (float(np.linalg.norm(mu)) + 1e-8)

    def _visual_only_route(im_pil: Image.Image) -> str:
        # native SmolVLA orientation (horizontal mirror back from unmirrored 512)
        arr = np.asarray(im_pil.resize((224, 224), Image.BICUBIC), dtype=np.uint8)
        arr = np.ascontiguousarray(arr[:, ::-1])
        emb = _vis_embed(arr)
        best_l, best_s = "K", -1e9
        for lt, mu in vis_protos.items():
            sc = float(np.dot(emb, mu))
            if sc > best_s:
                best_s, best_l = sc, lt
        return best_l

    def _multimodal_route(im_pil: Image.Image, user_cmd: str) -> Tuple[str, float]:
        prompt_txt = build_multimodal_router_prompt(user_cmd)
        msgs = [{"role": "user", "content": [{"type": "image", "image": im_pil}, {"type": "text", "text": prompt_txt}]}]
        txt = q_proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inp = q_proc(text=[txt], images=[im_pil], return_tensors="pt").to(device)
        with torch.no_grad():
            logits = q_model(**inp).logits[0, -1, letter_ids].float()
            probs = torch.softmax(logits, dim=0).cpu().tolist()
        best_i = int(np.argmax(probs))
        return letters[best_i], float(probs[best_i])

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            return

        def do_POST(self):
            ln = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(ln).decode("utf-8"))
            raw_png = base64.b64decode(body["png_b64"])
            user_cmd = str(body.get("user_prompt", ""))
            run_vis_ctrl = bool(body.get("run_vis_ctrl", False))
            im_pil = Image.open(io.BytesIO(raw_png)).convert("RGB")
            t0 = time.time()
            letter, l_prob = _multimodal_route(im_pil, user_cmd)
            vis_letter = _visual_only_route(im_pil) if run_vis_ctrl else None
            if letter == "O":
                resp = {
                    "decision": "HALT", "reason": "lexical_refusal",
                    "letter": "O", "letter_prob": round(l_prob, 4),
                    "vis_only_letter": vis_letter,
                    "canon_prompt": None, "adapter_key": None,
                    "lat_ms": round((time.time() - t0) * 1000.0, 2),
                }
            else:
                sk = SKILL_BY_LETTER[letter]
                resp = {
                    "decision": "ACT", "reason": "routed",
                    "letter": letter, "letter_prob": round(l_prob, 4),
                    "vis_only_letter": vis_letter,
                    "canon_prompt": sk["prompt"],
                    "adapter_key": sk["adapter_key"],
                    "lat_ms": round((time.time() - t0) * 1000.0, 2),
                }
            data = json.dumps(resp).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", port), Handler)
    print(f"[PR30-A ROUTER] Listening on 127.0.0.1:{port} (seed={seed})", flush=True)
    srv.serve_forever()


def run_serve_vla(weight_arm: str, port: int, seed: int) -> None:
    from lifelong_ood.policy.backbone import Prefix
    from lifelong_ood.policy.parts_flow import ProprioHeld
    from lifelong_ood.policy.serve import GuidedPolicy, serve, warm
    from revival_ablate_serve import load_backbone
    from revival_fewshot_vla import get_wrist_span, load_banks

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"

    ckpt_p = OUT_DIR / f"ckpts_s{seed}" / f"{weight_arm}.pt"
    assert ckpt_p.exists(), f"Missing PR30-A checkpoint: {ckpt_p}"

    bk = load_backbone("smolvla", device="cuda")
    state, _banks, _meta = load_banks(bk, "smolvla", str(ckpt_p))
    canon_to_key = {s["prompt"].strip().lower(): s["adapter_key"] for s in SKILL_LIBRARY}

    class PR30Hooks:
        def __init__(self) -> None:
            self.det = ProprioHeld(tw=0.010, lift=0.010)
            self.last_cmd = -1.0
            self.held = False
            self.active_keys: frozenset[str] = frozenset()
            self.is_new_skill = False

        def rewrite(self, obs: Dict, meta_in: Dict) -> Dict:
            out = dict(obs)
            if meta_in.get("episode_start"):
                self.det = ProprioHeld(tw=0.010, lift=0.010)
                self.last_cmd = -1.0
                self.held = False
                p_low = str(obs["prompt"]).strip().lower()
                akey = canon_to_key.get(p_low, None)
                self.is_new_skill = (akey is not None)
                if weight_arm == "detached_same_room":
                    self.active_keys = frozenset({akey}) if akey is not None else frozenset()
                else:
                    self.active_keys = frozenset({"shared"})
            state["on"] = self.active_keys
            st = np.asarray(out["observation/state"], dtype=np.float32)
            self.held = bool(self.det.step(st[6:8], self.last_cmd, st[2]))
            return out

        def transform_prefix(self, pre):
            if self.held and self.is_new_skill:
                ws, we = get_wrist_span(bk, "smolvla", int(pre.pad_masks.shape[1]))
                if we > ws:
                    pm = pre.pad_masks.clone()
                    pm[:, ws:we] = False
                    return Prefix(state=pre.state, pad_masks=pm, kv=pre.kv, n=pre.n)
            return pre

        def observe(self, actions):
            a = np.asarray(actions, dtype=np.float32)
            self.last_cmd = float(a[min(4, len(a) - 1), -1])

        def __call__(self, obs, pre, meta_in):
            return None, None

    policy = GuidedPolicy(bk, PR30Hooks())
    warm(policy)
    print(f"[PR30-A VLA] Serving {weight_arm} s{seed} on 127.0.0.1:{port}", flush=True)
    serve(policy, host="127.0.0.1", port=port)


def run_client(weight_arm: str, vla_port: int, gate_port: int, seed: int) -> None:
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv
    from openpi_client import image_tools, websocket_client_policy

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_p = OUT_DIR / f"eval_{weight_arm}__s{seed}.json"
    if out_p.exists():
        print(f"[PR30-A CLIENT] Skip existing {out_p}", flush=True)
        return

    init_offset, sim_seed = SEED_FRESH_STARTS[seed]
    client = websocket_client_policy.WebsocketClientPolicy(host="127.0.0.1", port=vla_port)
    bm_goal = benchmark.get_benchmark_dict()["libero_goal"]()
    bm_90 = benchmark.get_benchmark_dict()["libero_90"]()
    t0 = time.time()
    replan = 5

    def _run_ep(env, init_state, user_prompt: str, use_jitter: bool, ep_tag: str, ep_idx: int,
                max_steps: int, expected_letter: str, run_vis_ctrl: bool) -> Dict:
        env.seed(sim_seed + ep_idx)
        obs = env.reset()
        if init_state is not None:
            obs = env.set_init_state(init_state)
        for _ in range(10):
            obs, _, _, _ = env.step([0.0] * 6 + [-1.0])

        img_raw_512 = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])
        if use_jitter:
            img_raw_512 = _apply_bg_jitter_np(img_raw_512)
        img_unmir_512 = np.ascontiguousarray(img_raw_512[:, ::-1])

        gate_out = _post_json(
            f"http://127.0.0.1:{gate_port}/route",
            {"png_b64": _encode_png_b64(img_unmir_512), "user_prompt": user_prompt, "run_vis_ctrl": run_vis_ctrl},
            timeout=120.0,
        )
        halted = gate_out["decision"] == "HALT"
        routing_correct = (gate_out.get("letter") == expected_letter)
        vis_only_correct = (gate_out.get("vis_only_letter") == expected_letter) if run_vis_ctrl else None

        if halted:
            return {
                "tag": ep_tag, "user_prompt": user_prompt, "exec_prompt": None,
                "halted": True, "gate_letter": gate_out.get("letter"),
                "expected_letter": expected_letter, "routing_correct": routing_correct,
                "vis_only_letter": gate_out.get("vis_only_letter"), "vis_only_correct": vis_only_correct,
                "adapter_key": None, "gate_lat_ms": gate_out.get("lat_ms", 0.0),
                "success": False, "steps": 0,
            }

        exec_prompt = gate_out["canon_prompt"]
        done = False
        steps = 0
        calls = 0
        plan: List = []
        for _ in range(max_steps):
            if not plan:
                ag = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])
                wr = np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1])
                if use_jitter:
                    ag = _apply_bg_jitter_np(ag)
                ag224 = image_tools.convert_to_uint8(image_tools.resize_with_pad(ag, 224, 224))
                wr224 = image_tools.convert_to_uint8(image_tools.resize_with_pad(wr, 224, 224))
                st8 = np.concatenate((
                    obs["robot0_eef_pos"],
                    _quat2axisangle(obs["robot0_eef_quat"]),
                    obs["robot0_gripper_qpos"],
                ))
                act_out = client.infer({
                    "observation/image": ag224, "observation/wrist_image": wr224,
                    "observation/state": st8, "prompt": exec_prompt,
                    "meta/episode_start": (calls == 0),
                })
                calls += 1
                plan = list(np.asarray(act_out["actions"])[:replan])
            act = np.asarray(plan.pop(0), dtype=np.float64)
            obs, _, done, _ = env.step(act.tolist())
            steps += 1
            if done:
                break

        return {
            "tag": ep_tag, "user_prompt": user_prompt, "exec_prompt": exec_prompt,
            "halted": False, "gate_letter": gate_out.get("letter"),
            "expected_letter": expected_letter, "routing_correct": routing_correct,
            "vis_only_letter": gate_out.get("vis_only_letter"), "vis_only_correct": vis_only_correct,
            "adapter_key": gate_out.get("adapter_key"), "gate_lat_ms": gate_out.get("lat_ms", 0.0),
            "success": bool(done), "steps": steps,
        }

    regimes: Dict[str, List[Dict]] = {"base_goal": [], "same_room_intact": [], "same_room_compound": []}
    goal_letter = {0: "A", 1: "B", 2: "C", 5: "F"}
    sr_letter = {55: "K", 56: "L", 57: "M", 58: "N"}

    # 1. Base LIBERO-Goal (20 fresh disjoint starts)
    for tid in BASE_GOAL_TIDS:
        task = bm_goal.get_task(tid)
        bddl = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
        inits = bm_goal.get_task_init_states(tid)
        env = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=512, camera_widths=512)
        for j in range(5):
            st_idx = (init_offset + j) % len(inits)
            ep = _run_ep(env, inits[st_idx], task.language, False, f"base_t{tid}_i{st_idx}", j, 300, goal_letter[tid], False)
            ep["task_id"] = tid
            regimes["base_goal"].append(ep)
        env.close()

    # 2 & 3. Same-Room LIVING_ROOM_SCENE3 Intact + Compound (20 + 20 fresh disjoint starts)
    run_vis_ctrl = (weight_arm == "detached_same_room")  # run once per seed on identical reset frames
    for tid in SAME_ROOM_TASKS:
        task = bm_90.get_task(tid)
        bddl = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
        inits = bm_90.get_task_init_states(tid)
        env = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=512, camera_widths=512)
        for j in range(5):
            st_idx = (init_offset + j) % len(inits)
            ep_i = _run_ep(env, inits[st_idx], task.language, False, f"sr_intact_t{tid}_i{st_idx}", j, 400, sr_letter[tid], run_vis_ctrl)
            ep_i["task_id"] = tid
            regimes["same_room_intact"].append(ep_i)

            ep_c = _run_ep(env, inits[st_idx], SAME_ROOM_PARAPHRASES[tid], True, f"sr_comp_t{tid}_i{st_idx}", 100 + j, 400, sr_letter[tid], run_vis_ctrl)
            ep_c["task_id"] = tid
            regimes["same_room_compound"].append(ep_c)
        env.close()

    metrics = {}
    for rn, eps in regimes.items():
        metrics[rn] = {
            "n": len(eps),
            "sr_k": sum(int(e["success"]) for e in eps),
            "halt_k": sum(int(e["halted"]) for e in eps),
            "route_ok_k": sum(int(bool(e["routing_correct"])) for e in eps),
            "vis_only_ok_k": sum(int(bool(e["vis_only_correct"])) for e in eps) if any(e["vis_only_correct"] is not None for e in eps) else None,
        }
    out = {
        "weight_arm": weight_arm, "seed": seed, "init_offset": init_offset, "sim_seed": sim_seed,
        "script_sha256": script_sha256(), "elapsed_sec": round(time.time() - t0, 1),
        "metrics": metrics, "episodes_by_regime": regimes,
    }
    out_p.write_text(json.dumps(out, indent=2))
    print(f"[PR30-A SAVED] {out_p} | metrics={metrics}", flush=True)


def run_summarize() -> None:
    from scipy.stats import binomtest

    seeds = [11, 22, 33]
    data: Dict[str, List[Dict]] = {a: [] for a in WEIGHT_ARMS}
    for a in WEIGHT_ARMS:
        for s in seeds:
            p = OUT_DIR / f"eval_{a}__s{s}.json"
            assert p.exists(), f"Missing {p}"
            data[a].append(json.loads(p.read_text()))

    def _mcnemar_and_12blk(arm_a: str, arm_b: str, reg_list: List[str], field: str = "success") -> Dict:
        va, vb = [], []
        blk_a: Dict[Tuple[int, int], List[int]] = {}
        blk_b: Dict[Tuple[int, int], List[int]] = {}
        for da, db in zip(data[arm_a], data[arm_b]):
            sd = da["seed"]
            for reg in reg_list:
                for ea, eb in zip(da["episodes_by_regime"][reg], db["episodes_by_regime"][reg]):
                    xa, xb = int(bool(ea[field])), int(bool(eb[field]))
                    va.append(xa); vb.append(xb)
                    tid = int(ea["task_id"])
                    blk_a.setdefault((sd, tid), []).append(xa)
                    blk_b.setdefault((sd, tid), []).append(xb)
        b = sum(1 for x, y in zip(va, vb) if x == 1 and y == 0)
        c = sum(1 for x, y in zip(va, vb) if x == 0 and y == 1)
        p_mcn = float(binomtest(b, b + c, 0.5).pvalue) if (b + c) else 1.0
        ks = sorted(blk_a.keys())
        diffs = np.array([np.mean(blk_a[k]) - np.mean(blk_b[k]) for k in ks])
        n = len(diffs)
        all_signs = ((np.arange(1 << n)[:, None] >> np.arange(n)) & 1) * 2 - 1
        perm = (all_signs * diffs).mean(axis=1)
        p_blk = float((np.abs(perm) >= abs(float(diffs.mean())) - 1e-12).mean())
        return {
            "n": len(va), "arm_a": arm_a, "arm_b": arm_b, "regimes": reg_list,
            "k_a": sum(va), "k_b": sum(vb), "rate_a": round(sum(va) / len(va), 4), "rate_b": round(sum(vb) / len(vb), 4),
            "b": b, "c": c, "p_mcnemar": p_mcn, "n_blocks": n, "p_12block_perm": p_blk,
        }

    # H-R30-1: Multimodal vs visual-only routing on N=120 same-room episodes (from detached_same_room)
    mm_ok, vis_ok = [], []
    blk_mm, blk_vis = {}, {}
    for d in data["detached_same_room"]:
        sd = d["seed"]
        for reg in ("same_room_intact", "same_room_compound"):
            for e in d["episodes_by_regime"][reg]:
                m, v = int(bool(e["routing_correct"])), int(bool(e["vis_only_correct"]))
                mm_ok.append(m); vis_ok.append(v)
                blk_mm.setdefault((sd, int(e["task_id"])), []).append(m)
                blk_vis.setdefault((sd, int(e["task_id"])), []).append(v)
    b_r = sum(1 for x, y in zip(mm_ok, vis_ok) if x == 1 and y == 0)
    c_r = sum(1 for x, y in zip(mm_ok, vis_ok) if x == 0 and y == 1)
    p_r_mcn = float(binomtest(b_r, b_r + c_r, 0.5).pvalue) if (b_r + c_r) else 1.0
    ks = sorted(blk_mm.keys())
    diffs_r = np.array([np.mean(blk_mm[k]) - np.mean(blk_vis[k]) for k in ks])
    all_signs = ((np.arange(1 << len(diffs_r))[:, None] >> np.arange(len(diffs_r))) & 1) * 2 - 1
    p_r_blk = float((np.abs((all_signs * diffs_r).mean(axis=1)) >= abs(float(diffs_r.mean())) - 1e-12).mean())

    arm_summary = {}
    for a in WEIGHT_ARMS:
        arm_summary[a] = {}
        for reg in ("base_goal", "same_room_intact", "same_room_compound"):
            eps = [e for d in data[a] for e in d["episodes_by_regime"][reg]]
            arm_summary[a][reg] = {
                "n": len(eps),
                "sr_k": sum(int(e["success"]) for e in eps),
                "sr_rate": round(sum(int(e["success"]) for e in eps) / len(eps), 4),
                "halt_k": sum(int(e["halted"]) for e in eps),
                "route_ok_k": sum(int(bool(e["routing_correct"])) for e in eps),
            }

    contrasts = {
        "H_R30_1_multimodal_vs_vis_only_same_room_route120": {
            "n": len(mm_ok), "mm_k": sum(mm_ok), "vis_only_k": sum(vis_ok),
            "b": b_r, "c": c_r, "p_mcnemar": p_r_mcn, "p_12block_perm": p_r_blk,
        },
        "H_R30_2_det_vs_mono_base60": _mcnemar_and_12blk("detached_same_room", "mono_same_room", ["base_goal"]),
        "H_R30_3_det_vs_replay_same_room120": _mcnemar_and_12blk("detached_same_room", "replay_same_room", ["same_room_intact", "same_room_compound"]),
        "H_R30_4_det_vs_replay_base60": _mcnemar_and_12blk("detached_same_room", "replay_same_room", ["base_goal"]),
        "H_R30_5_det_vs_mono_same_room120": _mcnemar_and_12blk("detached_same_room", "mono_same_room", ["same_room_intact", "same_room_compound"]),
        "expl_det_vs_replay_intact60": _mcnemar_and_12blk("detached_same_room", "replay_same_room", ["same_room_intact"]),
        "expl_det_vs_replay_compound60": _mcnemar_and_12blk("detached_same_room", "replay_same_room", ["same_room_compound"]),
    }
    summary = {"script_sha256": script_sha256(), "seeds": seeds, "arm_summary": arm_summary, "contrasts": contrasts}
    out_p = OUT_DIR / "pr30_a_same_room_summary.json"
    out_p.write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["train", "serve_router", "serve_vla", "client", "summarize"])
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--weight-arm", type=str, default="detached_same_room")
    ap.add_argument("--arms", type=str, default=",".join(WEIGHT_ARMS))
    ap.add_argument("--vla-port", type=int, default=9801)
    ap.add_argument("--gate-port", type=int, default=9800)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if args.stage == "train":
        run_train(args.seed, [x.strip() for x in args.arms.split(",") if x.strip()])
    elif args.stage == "serve_router":
        run_serve_router(args.gate_port, args.seed)
    elif args.stage == "serve_vla":
        run_serve_vla(args.weight_arm, args.vla_port, args.seed)
    elif args.stage == "client":
        run_client(args.weight_arm, args.vla_port, args.gate_port, args.seed)
    elif args.stage == "summarize":
        run_summarize()


if __name__ == "__main__":
    main()
