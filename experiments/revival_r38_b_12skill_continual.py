"""PR38-B: Powered 12-Skill Shared-Room Continual Isolation Across 3 Physical Arenas (3 Seeds, 960 Live Eps).

Directly closes Round-38 critique A8 (continual task-level power against the strongest L3 replay baselines):
  1. Expands PR32-A's 8-skill 2-room benchmark to 12 interleaved shared-room skills across ALL 3
     physical LIBERO-90 arena types (4 skills/room):
       - LIVING_ROOM_SCENE3: 55, 56, 57, 58
       - KITCHEN_SCENE4:     24, 25, 26, 27
       - STUDY_SCENE1:       73, 74, 75, 76
     Interleaved arrival order: [55, 24, 73, 56, 25, 74, 57, 26, 75, 58, 27, 76].
  2. Live System-2 16-skill multimodal Qwen2.5-VL-7B router (4 base LIBERO-Goal A-D + 12 shared-room
     LIBERO-90 E-P + Q=HALT; zero oracle adapter keys).
  3. Exact bit-identical 20,496,384 trainable parameters across all 4 arms:
       - L4-Skills (`detached_iso_r8_routed`): 12 x rank-8 isolated adapters (0 replay)
       - L3 shared arms (`mono_r96_rs_taskid`, `replay_1x_r96_rs_taskid`, `replay_3x_r96_rs_taskid`):
         1 x rank-96 shared adapter with rsLoRA scale sqrt(8/96) + router-emitted [TASK_E..P] prefix.
  4. 3 seeds ({11, 22, 33}) x (60 same-12 + 20 base) x 4 arms = 960 live episodes, reporting exact
     12-task paired permutation, exact 12-task sign, 36-block permutation, and paired McNemar tests.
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
from typing import Dict, List, Optional

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "experiments"))

OUT_DIR = REPO / "results" / "revival" / "r38_b_12skill_continual"
OUT_DIR.mkdir(parents=True, exist_ok=True)

SAME_ROOM_12_TASKS = [55, 24, 73, 56, 25, 74, 57, 26, 75, 58, 27, 76]
BASE_GOAL_TASKS = [0, 1, 2, 5]
ROOM_OF_TASK = {
    55: "LIVING_ROOM_SCENE3", 56: "LIVING_ROOM_SCENE3", 57: "LIVING_ROOM_SCENE3", 58: "LIVING_ROOM_SCENE3",
    24: "KITCHEN_SCENE4", 25: "KITCHEN_SCENE4", 26: "KITCHEN_SCENE4", 27: "KITCHEN_SCENE4",
    73: "STUDY_SCENE1", 74: "STUDY_SCENE1", 75: "STUDY_SCENE1", 76: "STUDY_SCENE1",
}

SKILL_LIBRARY: List[Dict] = [
    {"letter": "A", "suite": "libero_goal", "task_id": 0,  "adapter_key": None,     "prompt": "open the middle drawer of the cabinet"},
    {"letter": "B", "suite": "libero_goal", "task_id": 1,  "adapter_key": None,     "prompt": "put the bowl on the stove"},
    {"letter": "C", "suite": "libero_goal", "task_id": 2,  "adapter_key": None,     "prompt": "put the wine bottle on top of the cabinet"},
    {"letter": "D", "suite": "libero_goal", "task_id": 5,  "adapter_key": None,     "prompt": "push the plate to the front of the stove"},
    {"letter": "E", "suite": "libero_90",   "task_id": 55, "adapter_key": "l90_55", "prompt": "pick up the alphabet soup and put it in the tray"},
    {"letter": "F", "suite": "libero_90",   "task_id": 24, "adapter_key": "l90_24", "prompt": "put the black bowl in the bottom drawer of the cabinet"},
    {"letter": "G", "suite": "libero_90",   "task_id": 73, "adapter_key": "l90_73", "prompt": "pick up the book and place it in the front compartment of the caddy"},
    {"letter": "H", "suite": "libero_90",   "task_id": 56, "adapter_key": "l90_56", "prompt": "pick up the butter and put it in the tray"},
    {"letter": "I", "suite": "libero_90",   "task_id": 25, "adapter_key": "l90_25", "prompt": "put the black bowl on top of the cabinet"},
    {"letter": "J", "suite": "libero_90",   "task_id": 74, "adapter_key": "l90_74", "prompt": "pick up the book and place it in the left compartment of the caddy"},
    {"letter": "K", "suite": "libero_90",   "task_id": 57, "adapter_key": "l90_57", "prompt": "pick up the cream cheese and put it in the tray"},
    {"letter": "L", "suite": "libero_90",   "task_id": 26, "adapter_key": "l90_26", "prompt": "put the wine bottle in the bottom drawer of the cabinet"},
    {"letter": "M", "suite": "libero_90",   "task_id": 75, "adapter_key": "l90_75", "prompt": "pick up the book and place it in the right compartment of the caddy"},
    {"letter": "N", "suite": "libero_90",   "task_id": 58, "adapter_key": "l90_58", "prompt": "pick up the ketchup and put it in the tray"},
    {"letter": "O", "suite": "libero_90",   "task_id": 27, "adapter_key": "l90_27", "prompt": "put the wine bottle on the wine rack"},
    {"letter": "P", "suite": "libero_90",   "task_id": 76, "adapter_key": "l90_76", "prompt": "pick up the yellow and white mug and place it to the right of the caddy"},
]
SKILL_BY_LETTER = {s["letter"]: s for s in SKILL_LIBRARY}
LETTER_BY_TASK = {(s["suite"], s["task_id"]): s["letter"] for s in SKILL_LIBRARY}

SEED_START_CONFIG = {
    11: {"init_offset": 10, "n_trials": 5, "sim_seed": 101},
    22: {"init_offset": 15, "n_trials": 5, "sim_seed": 202},
    33: {"init_offset": 20, "n_trials": 5, "sim_seed": 303},
}

ARMS = (
    "mono_r96_rs_taskid",
    "replay_1x_r96_rs_taskid",
    "replay_3x_r96_rs_taskid",
    "detached_iso_r8_routed",
)


def rslora_scale(rank: int) -> float:
    return float(math.sqrt(8.0 / float(rank)))


def format_taskid_prompt(letter: str, canon_prompt: str) -> str:
    return f"[TASK_{letter}] {canon_prompt}"


def script_sha256() -> str:
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def build_router_prompt(user_cmd: str) -> str:
    menu = "\n".join(f"  {s['letter']}. {s['prompt']}" for s in SKILL_LIBRARY)
    return (
        "You are a multimodal robot skill router. Look at the scene image and the user command.\n"
        "Select the SINGLE letter (A-P) whose skill matches the user command and scene objects, "
        "or Q if the command is invalid, impossible, or out of scope.\n"
        f"Skills:\n{menu}\n"
        "  Q. HALT / impossible / out of scope\n"
        f'User command: "{user_cmd}"\n'
        "Respond with ONLY the single capital letter (A-Q):"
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


def run_train(arm: str, seed: int) -> None:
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

    assert arm in ARMS
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"

    ckpt_dir = OUT_DIR / f"ckpts_s{seed}"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_p = ckpt_dir / f"{arm}.pt"
    if ckpt_p.exists():
        print(f"[PR38-B TRAIN] Skip existing {ckpt_p}", flush=True)
        return

    t0 = time.time()
    is_isolated = (arm == "detached_iso_r8_routed")
    is_replay = arm in ("replay_1x_r96_rs_taskid", "replay_3x_r96_rs_taskid")
    is_3x = (arm == "replay_3x_r96_rs_taskid")
    use_taskid_prefix = not is_isolated

    rank = 8 if is_isolated else 96
    scale = rslora_scale(rank)
    steps = 750 if is_3x else 250
    lr = 1e-4
    batch = 16
    k = 5
    lora_rung = "rung2_isolated" if is_isolated else "rung1_shared"

    bk = load_backbone("smolvla", device="cuda")
    norm = D.Norm.for_backbone(bk)
    demos90 = D.Demos90()

    task_bundles = []
    task_text_to_key: Dict[str, str] = {}
    for tid in SAME_ROOM_12_TASKS:
        obs_l, chunks_f, held_a, txt = load_l90_task_data(
            bk, norm, demos90, tid, k_demos=k, stride=2, augment_jitter=True, seed=seed,
        )
        letter = LETTER_BY_TASK[("libero_90", tid)]
        key = f"l90_{tid}"
        task_text_to_key[txt.strip().lower()] = key
        if use_taskid_prefix:
            pref_txt = format_taskid_prompt(letter, txt)
            obs_l = [{**o, "prompt": pref_txt} for o in obs_l]
        task_bundles.append((tid, letter, key, txt, obs_l, chunks_f, held_a))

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
            if is_3x:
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
                    rb_sz = max(6, batch // 2) if is_3x else max(4, batch // 2)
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
                        loss = ((loss_cur + loss_base + loss_prior) / 3.0) if is_3x else (loss_cur + 0.5 * loss_base + 0.5 * loss_prior)
                    else:
                        loss = (0.5 * (loss_cur + loss_base)) if is_3x else (loss_cur + 0.5 * loss_base)
                else:
                    loss = loss_cur

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            if sched is not None:
                sched.step()
            losses.append(float(loss.detach()))

        print(f"[PR38-B TRAIN] {arm} s{seed} ({t_idx+1}/12) tid={tid} ({letter}) loss {losses[0]:.4f}->{losses[-1]:.4f}", flush=True)
        if is_replay:
            prior_task_banks.append((bank, A_t, held_a))

    meta = {
        "arm": arm, "rung": lora_rung, "k": k, "rank": rank, "lora_scale": scale,
        "steps": steps, "lr": lr, "seed": seed, "use_taskid_prefix": use_taskid_prefix,
        "tasks": SAME_ROOM_12_TASKS, "task_text_to_key": task_text_to_key,
        "total_trainable_params": int(total_trainable),
        "script_sha256": script_sha256(),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    save_banks(banks, keys_saved, str(ckpt_p), meta)
    print(f"[PR38-B TRAIN] Saved {ckpt_p} (params={total_trainable:,}, scale={scale:.4f}, {time.time() - t0:.1f}s)", flush=True)


def run_serve_router(port: int) -> None:
    import torch
    from PIL import Image
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
    from revival_r25_c_live_unmirrored import QWEN_LOCAL_PATH

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"

    q_proc = AutoProcessor.from_pretrained(QWEN_LOCAL_PATH, local_files_only=True)
    q_model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        QWEN_LOCAL_PATH, torch_dtype=torch.bfloat16, device_map="cuda", local_files_only=True,
    ).eval()

    letters = [s["letter"] for s in SKILL_LIBRARY] + ["Q"]
    letter_ids = [int(q_proc.tokenizer.encode(ch, add_special_tokens=False)[-1]) for ch in letters]

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            return

        def do_POST(self):
            ln = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(ln).decode("utf-8"))
            im_pil = Image.open(io.BytesIO(base64.b64decode(body["png_b64"]))).convert("RGB")
            user_cmd = str(body.get("user_prompt", ""))
            t0 = time.time()
            ptxt = build_router_prompt(user_cmd)
            msgs = [{"role": "user", "content": [{"type": "image", "image": im_pil}, {"type": "text", "text": ptxt}]}]
            txt = q_proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            inp = q_proc(text=[txt], images=[im_pil], return_tensors="pt").to("cuda")
            with torch.no_grad():
                logits = q_model(**inp).logits[0, -1, letter_ids].float()
                probs = torch.softmax(logits, dim=0).cpu().tolist()
            best_i = int(np.argmax(probs))
            letter = letters[best_i]
            l_prob = float(probs[best_i])
            if letter == "Q":
                resp = {"decision": "HALT", "letter": "Q", "letter_prob": round(l_prob, 4), "canon_prompt": None, "adapter_key": None, "lat_ms": round((time.time() - t0) * 1000.0, 2)}
            else:
                sk = SKILL_BY_LETTER[letter]
                resp = {"decision": "ACT", "letter": letter, "letter_prob": round(l_prob, 4), "canon_prompt": sk["prompt"], "adapter_key": sk["adapter_key"], "lat_ms": round((time.time() - t0) * 1000.0, 2)}
            data = json.dumps(resp).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", port), Handler)
    print(f"[PR38-B ROUTER] Listening on 127.0.0.1:{port}", flush=True)
    srv.serve_forever()


def run_serve_vla(arm: str, port: int, seed: int) -> None:
    from lifelong_ood.policy.backbone import Prefix
    from lifelong_ood.policy.parts_flow import ProprioHeld
    from lifelong_ood.policy.serve import GuidedPolicy, serve, warm
    from revival_ablate_serve import load_backbone
    from revival_fewshot_vla import get_wrist_span, load_banks

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    ckpt_p = OUT_DIR / f"ckpts_s{seed}" / f"{arm}.pt"
    assert ckpt_p.exists(), f"Missing {ckpt_p}"

    bk = load_backbone("smolvla", device="cuda")
    state, _banks, meta = load_banks(bk, "smolvla", str(ckpt_p))
    scale = float(meta["lora_scale"])
    is_isolated = (arm == "detached_iso_r8_routed")

    class PR38BHooks:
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

    policy = GuidedPolicy(bk, hooks=PR38BHooks())
    warm(policy)
    print(f"[PR38-B VLA] Serving {arm} s{seed} (scale={scale:.4f}, iso={is_isolated}) on 127.0.0.1:{port}", flush=True)
    serve(policy, port, host="127.0.0.1")


def run_client(arm: str, seed: int, vla_port: int, router_port: int) -> None:
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv
    from openpi_client import image_tools
    from openpi_client import websocket_client_policy as wcp

    out_p = OUT_DIR / f"eval_{arm}__s{seed}.json"
    if out_p.exists():
        print(f"[PR38-B CLIENT] Skip existing {out_p}", flush=True)
        return

    cfg = SEED_START_CONFIG[seed]
    init_offset = int(cfg["init_offset"])
    n_trials = int(cfg["n_trials"])
    sim_seed = int(cfg["sim_seed"])
    use_taskid_prefix = (arm != "detached_iso_r8_routed")

    client = wcp.WebsocketClientPolicy(host="127.0.0.1", port=vla_port)
    b_goal = benchmark.get_benchmark_dict()["libero_goal"]()
    b_90 = benchmark.get_benchmark_dict()["libero_90"]()

    def _quat2axisangle(quat):
        q = np.asarray(quat, dtype=np.float64)
        q3 = float(np.clip(q[3], -1.0, 1.0))
        den = math.sqrt(max(0.0, 1.0 - q3 * q3))
        return np.zeros(3, dtype=np.float64) if math.isclose(den, 0.0) else (q[:3] * 2.0 * math.acos(q3)) / den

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

        img_unmir = np.ascontiguousarray(obs["agentview_image"][::-1])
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

        if halted:
            env.close()
            return {
                "suite": suite_name, "task_id": int(tid), "init_idx": int(init_idx),
                "expected_letter": expected_letter, "gate_letter": gate_letter,
                "routing_correct": routing_correct, "halted": True, "success": False, "steps": 0,
            }

        exec_prompt = format_taskid_prompt(gate_letter, canon_p) if (use_taskid_prefix and adapter_key is not None) else canon_p
        done = False
        steps = 0
        plan = []
        for step in range(max_steps):
            steps = step + 1
            if not plan:
                img = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])
                wimg = np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1])
                img = image_tools.convert_to_uint8(image_tools.resize_with_pad(img, 224, 224))
                wimg = image_tools.convert_to_uint8(image_tools.resize_with_pad(wimg, 224, 224))
                st = np.concatenate((obs["robot0_eef_pos"], _quat2axisangle(obs["robot0_eef_quat"]), obs["robot0_gripper_qpos"]))
                req = {
                    "observation/image": img,
                    "observation/wrist_image": wimg,
                    "observation/state": st,
                    "prompt": exec_prompt,
                    "meta/episode_start": (step == 0),
                    "meta/adapter_key": adapter_key if adapter_key is not None else "NONE",
                }
                resp = client.infer(req)
                plan = list(np.asarray(resp["actions"], dtype=np.float64)[:5])
            act = plan.pop(0)
            obs, _, done, _ = env.step(act.tolist())
            if done:
                break
        env.close()
        return {
            "suite": suite_name, "task_id": int(tid), "init_idx": int(init_idx),
            "expected_letter": expected_letter, "gate_letter": gate_letter,
            "routing_correct": routing_correct, "halted": False, "success": bool(done), "steps": int(steps),
        }

    base_eps = [_eval_ep("libero_goal", b_goal, tid, init_offset + k) for tid in BASE_GOAL_TASKS for k in range(n_trials)]
    same_eps = [_eval_ep("libero_90", b_90, tid, init_offset + k) for tid in SAME_ROOM_12_TASKS for k in range(n_trials)]

    out = {
        "arm": arm, "seed": seed,
        "base_n": len(base_eps), "base_k": sum(int(e["success"]) for e in base_eps),
        "base_route_ok": sum(int(e["routing_correct"]) for e in base_eps),
        "same12_n": len(same_eps), "same12_k": sum(int(e["success"]) for e in same_eps),
        "same12_route_ok": sum(int(e["routing_correct"]) for e in same_eps),
        "base_eps": base_eps, "same12_eps": same_eps,
        "script_sha256": script_sha256(),
    }
    out_p.write_text(json.dumps(out, indent=2))
    print(f"[PR38-B DONE] {arm} s{seed}: base={out['base_k']}/{out['base_n']} same12={out['same12_k']}/{out['same12_n']} route={out['same12_route_ok']}/{out['same12_n']}", flush=True)


def run_summarize() -> None:
    from scipy.stats import binomtest

    arms_data: Dict[str, List[Dict]] = {}
    summary_arms: Dict[str, Any] = {}
    for arm in ARMS:
        loaded = []
        for s in (11, 22, 33):
            p = OUT_DIR / f"eval_{arm}__s{s}.json"
            assert p.exists(), f"Missing {p}"
            loaded.append(json.loads(p.read_text()))
        arms_data[arm] = loaded
        bk = sum(d["base_k"] for d in loaded)
        bn = sum(d["base_n"] for d in loaded)
        sk = sum(d["same12_k"] for d in loaded)
        sn = sum(d["same12_n"] for d in loaded)
        per_task = {}
        for tid in SAME_ROOM_12_TASKS:
            tk = sum(int(e["success"]) for d in loaded for e in d["same12_eps"] if e["task_id"] == tid)
            tn = sum(1 for d in loaded for e in d["same12_eps"] if e["task_id"] == tid)
            per_task[str(tid)] = {"k": tk, "n": tn, "sr": round(tk / max(1, tn), 4), "room": ROOM_OF_TASK[tid]}
        summary_arms[arm] = {
            "base_k": bk, "base_n": bn, "base_sr": round(bk / max(1, bn), 4),
            "same12_k": sk, "same12_n": sn, "same12_sr": round(sk / max(1, sn), 4),
            "same12_route_ok": sum(d["same12_route_ok"] for d in loaded),
            "base_route_ok": sum(d["base_route_ok"] for d in loaded),
            "per_task": per_task,
        }

    def _contrast(arm_a: str, arm_b: str, split: str) -> Dict[str, Any]:
        key = "same12_eps" if split == "same12" else "base_eps"
        va = np.array([int(e["success"]) for d in arms_data[arm_a] for e in d[key]])
        vb = np.array([int(e["success"]) for d in arms_data[arm_b] for e in d[key]])
        b_cnt = int(np.sum((va == 1) & (vb == 0)))
        c_cnt = int(np.sum((va == 0) & (vb == 1)))
        p_mc = 1.0 if (b_cnt + c_cnt) == 0 else float(binomtest(b_cnt, b_cnt + c_cnt, 0.5, alternative="greater").pvalue)

        tlist = SAME_ROOM_12_TASKS if split == "same12" else BASE_GOAL_TASKS
        # Exact task-level paired permutation (2^12 = 4096 exact enumerations!)
        tdiffs = []
        for tid in tlist:
            ka = sum(int(e["success"]) for d in arms_data[arm_a] for e in d[key] if e["task_id"] == tid)
            kb = sum(int(e["success"]) for d in arms_data[arm_b] for e in d[key] if e["task_id"] == tid)
            tdiffs.append(ka - kb)
        tdiffs_a = np.array(tdiffs, dtype=float)
        obs_sum = float(tdiffs_a.sum())
        n_t = len(tdiffs_a)
        ge = 0
        for mask in range(1 << n_t):
            s_val = 0.0
            for i in range(n_t):
                s_val += tdiffs_a[i] if ((mask >> i) & 1) else -tdiffs_a[i]
            if s_val >= obs_sum - 1e-9:
                ge += 1
        p_task_perm_1s = ge / float(1 << n_t)
        pos = int(np.sum(tdiffs_a > 0))
        neg = int(np.sum(tdiffs_a < 0))
        p_task_sign_1s = 1.0 if (pos + neg) == 0 else float(binomtest(pos, pos + neg, 0.5, alternative="greater").pvalue)

        # 36-block (12 tasks x 3 seeds) Monte Carlo paired permutation (50,000 draws)
        bdiffs = []
        for d_a, d_b in zip(arms_data[arm_a], arms_data[arm_b]):
            for tid in tlist:
                ka = sum(int(e["success"]) for e in d_a[key] if e["task_id"] == tid)
                kb = sum(int(e["success"]) for e in d_b[key] if e["task_id"] == tid)
                bdiffs.append(ka - kb)
        bdiffs_a = np.array(bdiffs, dtype=float)
        rng = np.random.default_rng(3802)
        signs = rng.choice([-1.0, 1.0], size=(50000, len(bdiffs_a)))
        p_blk_1s = float(np.mean((signs @ bdiffs_a) >= (float(bdiffs_a.sum()) - 1e-9)))

        return {
            "n": int(len(va)), "a_k": int(va.sum()), "b_k": int(vb.sum()),
            "a_sr": round(float(va.mean()), 4), "b_sr": round(float(vb.mean()), 4),
            "b": b_cnt, "c": c_cnt, "p_mcnemar_1s": p_mc,
            "task_diffs": [int(x) for x in tdiffs], "task_wins": pos, "task_losses": neg,
            "p_task_perm_1s": round(p_task_perm_1s, 6), "p_task_sign_1s": round(p_task_sign_1s, 6),
            "p_block_perm_1s": round(p_blk_1s, 6),
        }

    contrasts = {
        "H_R38B_1_l4_vs_mono_same12": _contrast("detached_iso_r8_routed", "mono_r96_rs_taskid", "same12"),
        "H_R38B_2_l4_vs_rep1x_same12": _contrast("detached_iso_r8_routed", "replay_1x_r96_rs_taskid", "same12"),
        "H_R38B_3_l4_vs_rep3x_same12": _contrast("detached_iso_r8_routed", "replay_3x_r96_rs_taskid", "same12"),
        "H_R38B_4_l4_vs_mono_base": _contrast("detached_iso_r8_routed", "mono_r96_rs_taskid", "base"),
        "H_R38B_5_l4_vs_rep1x_base": _contrast("detached_iso_r8_routed", "replay_1x_r96_rs_taskid", "base"),
        "H_R38B_6_l4_vs_rep3x_base": _contrast("detached_iso_r8_routed", "replay_3x_r96_rs_taskid", "base"),
    }
    out = {"arms": summary_arms, "contrasts": contrasts, "script_sha256": script_sha256()}
    (OUT_DIR / "pr38_b_summary.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=("train", "serve_router", "serve_vla", "client", "summarize"))
    ap.add_argument("--arm", default="detached_iso_r8_routed")
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--port", type=int, default=8780)
    ap.add_argument("--vla-port", type=int, default=8781)
    ap.add_argument("--router-port", type=int, default=8780)
    args = ap.parse_args()
    if args.stage == "train":
        run_train(args.arm, args.seed)
    elif args.stage == "serve_router":
        run_serve_router(args.port)
    elif args.stage == "serve_vla":
        run_serve_vla(args.arm, args.port, args.seed)
    elif args.stage == "client":
        run_client(args.arm, args.seed, args.vla_port, args.router_port)
    elif args.stage == "summarize":
        run_summarize()


if __name__ == "__main__":
    main()
