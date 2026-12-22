#!/usr/bin/env python3
"""PR52 Smoke Test + LaWAM REL-680 Cognitive Audit.

Verifies BOTH released open-weight World Action Models (WAMs) live in LIBERO MuJoCo:
  1. FastWAM (`lerobot/fastwam_libero_uncond_2cam224`, arXiv:2603.16666)
  2. LaWAM   (`jialei02/lawam_libero_sft_release`, CoRL 2026 / arXiv:2606.15768)

Also runs the mechanistic REL-680 cognitive audit on `LaWAM`:
  - Base untouched `Qwen/Qwen3-VL-2B-Instruct` on `REL-680` (680 balanced Yes/No spatial-relational VQA items)
  - `LaWAM`-grafted `Qwen3-VL-2B`: loads `LaWAM`'s trained `visual.*` (including unfrozen `visual.merger`)
    and `language_model.layers.0..15` into `Qwen3-VL-2B-Instruct` while keeping untouched upper layers
    `16..27` + `norm` + `lm_head` — directly measuring whether latent-world-action fine-tuning
    corrupts the shared vision-language connector!

Architecture:
  - `--mode serve_fastwam --port P`  (runs in /coc/flash10/ksingara3/robot/wam/.venv)
  - `--mode serve_lawam   --port P`  (runs in /coc/flash10/ksingara3/robot/wam/.venv)
  - `--mode client_smoke  --port P --model_tag fastwam|lawam` (runs in LIBERO python)
  - `--mode lawam_rel680`            (runs in /coc/flash10/ksingara3/robot/wam/.venv)
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import math
import os
import socket
import struct
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
from PIL import Image

REPO = Path(__file__).resolve().parent.parent
OUT_DIR = REPO / "results" / "revival" / "r52_wam_benchmark"
OUT_DIR.mkdir(parents=True, exist_ok=True)
HUB = Path("/coc/flash10/ksingara3/robot/data/hf/home/hub")
REL680_PATH = REPO / "results" / "revival" / "r36_a_causal_coupling" / "pr36_a_rel680_dataset.json"
FRESH_DIR = REPO / "results" / "revival" / "r20_ablation_and_fresh100" / "fresh100_frames"


def _resolve_snap(repo_id: str) -> Path:
    d = HUB / f"models--{repo_id.replace('/', '--')}" / "snapshots"
    snaps = sorted([p for p in d.iterdir() if p.is_dir()])
    assert snaps, f"No local HF snapshot for {repo_id} under {d}"
    return snaps[-1]


def _send_msg(sock: socket.socket, payload: bytes) -> None:
    sock.sendall(struct.pack("!I", len(payload)) + payload)


def _recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise ConnectionError("Socket closed")
        buf.extend(chunk)
    return bytes(buf)


def _recv_msg(sock: socket.socket) -> bytes:
    (n,) = struct.unpack("!I", _recv_exact(sock, 4))
    return _recv_exact(sock, n)


def _enc_img(arr: np.ndarray) -> str:
    buf = io.BytesIO()
    Image.fromarray(arr.astype(np.uint8)).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _dec_img(b64: str) -> np.ndarray:
    return np.asarray(Image.open(io.BytesIO(base64.b64decode(b64))).convert("RGB"))


def _quat2axisangle(quat: np.ndarray) -> np.ndarray:
    q = np.asarray(quat, dtype=np.float64).copy()
    if q[3] > 1.0:
        q[3] = 1.0
    elif q[3] < -1.0:
        q[3] = -1.0
    den = math.sqrt(max(0.0, 1.0 - q[3] * q[3]))
    if math.isclose(den, 0.0):
        return np.zeros(3, dtype=np.float32)
    return ((q[:3] * 2.0 * math.acos(q[3])) / den).astype(np.float32)


def _load_lawam_model_and_stats(device: str = "cuda"):
    import torch
    import yaml
    from lerobot.policies.lawam.configuration_lawam import LaWAMConfig
    from lerobot.policies.lawam.modeling_lawam import LaWAMModel

    lawam_snap = _resolve_snap("jialei02/lawam_libero_sft_release")
    qwen3vl_snap = _resolve_snap("Qwen/Qwen3-VL-2B-Instruct")
    cfg_raw = yaml.safe_load((lawam_snap / "config.yaml").read_text())
    norm_stats = json.loads((lawam_snap / "dataset_statistics.json").read_text())

    am = cfg_raw["framework"]["action_model"]
    fc = am["flow_cfg"]
    fr = cfg_raw["trainer"]["freeze"]

    cfg = LaWAMConfig(
        n_obs_steps=1,
        chunk_size=int(am.get("action_horizon", 50)),
        action_horizon=8,
        n_action_steps=8,
        num_video_frames=2,
        base_vlm="Qwen/Qwen3-VL-2B-Instruct",
        lam_dim=1024,
        lam_num_heads=16,
        lam_ffn_expansion_factor=4,
        lam_enc_layers=24,
        lam_code_dim=32,
        lam_max_state_dim=14,
        lam_num_queries=1,
        lam_dec_layers=12,
        lam_dropout=0.0,
        lam_vq_layer_norm=True,
        lam_norm_latents=True,
        lam_norm_latents_type="ln",
        lam_enc_modal_mask=True,
        lam_latent_layer_to_use=-2,
        lam_num_embodiments=32,
        lam_image_hw=(256, 256),
        lam_patch_size=16,
        lam_decoder_last_ln=True,
        dinov3_hidden_size=768,
        dinov3_intermediate_size=3072,
        dinov3_num_hidden_layers=12,
        dinov3_num_attention_heads=12,
        dinov3_num_register_tokens=4,
        latent_action_placeholder_token=str(am.get("latent_action_placeholder_token", "<ACT_PH>")),
        num_action_queries=int(am.get("num_action_queries", 8)),
        flow_action_num_queries=int(am.get("flow_action_num_queries", 8)),
        perceptual_weight=float(am.get("perceptual_weight", 0.1)),
        enable_loss_distill=bool(am.get("enable_loss_distill", True)),
        lam_encoder_distill_weight=float(am.get("lam_encoder_distill_weight", 0.1)),
        future_prediction=bool(am.get("future_prediction", True)),
        detach_future_feature=bool(am.get("detach_future_feature", True)),
        repeated_diffusion_steps=int(am.get("repeated_diffusion_steps", 2)),
        flow_action_dim=int(fc.get("action_dim", 32)),
        flow_hidden_dim=int(fc.get("hidden_dim", 1024)),
        flow_num_layers=int(fc.get("num_layers", 16)),
        flow_attention_heads=int(fc.get("attention_heads", 16)),
        flow_vlm_dim=int(fc.get("vlm_dim", 2048)),
        flow_use_state=bool(fc.get("use_state", False)),
        flow_state_dim=int(fc.get("state_dim", 32)),
        flow_cfg_drop_prob=float(fc.get("cfg_drop_prob", 0.0)),
        flow_cfg_guidance_scale=float(fc.get("cfg_guidance_scale", 1.0)),
        flow_num_inference_steps=int(fc.get("num_inference_steps", 10)),
        flow_num_timestep_buckets=int(fc.get("num_timestep_buckets", 1000)),
        flow_interleave_self_attention=bool(fc.get("interleave_self_attention", True)),
        flow_use_alternate_vldit=bool(fc.get("use_alternate_vldit", True)),
        flow_attend_text_every_n_blocks=int(fc.get("attend_text_every_n_blocks", 2)),
        flow_noise_beta_alpha=float(fc.get("noise_beta_alpha", 1.5)),
        flow_noise_beta_beta=float(fc.get("noise_beta_beta", 1.0)),
        flow_noise_s=float(fc.get("noise_s", 0.999)),
        flow_use_action_positional_embeddings=bool(fc.get("use_action_positional_embeddings", True)),
        freeze_vision_backbone=bool(fr.get("freeze_vision_backbone", False)),
        freeze_llm_backbone=bool(fr.get("freeze_llm_backbone", False)),
        freeze_embedding=bool(fr.get("freeze_embedding", True)),
        unfreeze_vision_merger=bool(fr.get("unfreeze_vision_merger", True)),
        unfreeze_lam_decoder=bool(fr.get("unfreeze_lam_decoder", True)),
        keep_llm_first_n_layers=int(fr.get("keep_llm_first_n_layers", 16)),
        unfreeze_llm_last_n_layers=int(fr.get("unfreeze_llm_last_n_layers", -1)),
        device="cpu",
    )

    t0 = time.time()
    model = LaWAMModel(cfg)
    ckpt_path = lawam_snap / "final_model" / "pytorch_model.pt"
    sd_raw = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model_sd = model.state_dict()
    sd = {}
    for k, v in sd_raw.items():
        if k in model_sd:
            sd[k] = v
        else:
            k_alt = k.replace(
                "policy_backend.lam.vision_encoder.model.",
                "policy_backend.lam.vision_encoder.model.model.",
            )
            if k_alt in model_sd:
                sd[k_alt] = v
            else:
                sd[k] = v
    filtered = {k: v for k, v in sd.items() if k in model_sd}
    unexpected = sorted(set(sd.keys()) - set(model_sd.keys()))
    missing = sorted(set(model_sd.keys()) - set(sd.keys()))
    res = model.load_state_dict(filtered, strict=False)
    print(
        f"[LaWAM] Loaded {len(filtered)}/{len(model_sd)} keys in {time.time()-t0:.1f}s "
        f"(missing={len(missing)}, unexpected={len(unexpected)}, res_missing={len(res.missing_keys)})",
        flush=True,
    )
    if missing[:5]:
        print(f"[LaWAM] Sample missing: {missing[:5]}", flush=True)
    if unexpected[:5]:
        print(f"[LaWAM] Sample unexpected: {unexpected[:5]}", flush=True)
    model = model.to(device=device).eval()
    return model, cfg, norm_stats, len(missing), len(unexpected)


def serve_fastwam(port: int) -> None:
    import torch
    from lerobot.policies.fastwam.modeling_fastwam import FastWAMPolicy
    from lerobot.policies.fastwam.processor_fastwam import make_fastwam_pre_post_processors_from_pretrained

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"

    snap = str(_resolve_snap("lerobot/fastwam_libero_uncond_2cam224"))
    t0 = time.time()
    policy = FastWAMPolicy.from_pretrained(snap, local_files_only=True, strict=False).to("cuda").eval()
    preproc, postproc = make_fastwam_pre_post_processors_from_pretrained(
        policy.config,
        snap,
        preprocessor_overrides={"device_processor": {"device": "cuda"}},
    )
    print(f"[FastWAM] Ready on cuda in {time.time()-t0:.1f}s (horizon={policy.config.action_horizon})", flush=True)

    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("127.0.0.1", port))
    srv.listen(4)
    print(f"[FastWAM] Listening on 127.0.0.1:{port}", flush=True)

    try:
        while True:
            conn, _ = srv.accept()
            with conn:
                while True:
                    try:
                        raw = _recv_msg(conn)
                    except ConnectionError:
                        break
                    req = json.loads(raw.decode("utf-8"))
                    cmd = req.get("cmd", "predict")
                    if cmd == "shutdown":
                        _send_msg(conn, json.dumps({"ok": True}).encode("utf-8"))
                        return
                    if cmd == "reset":
                        policy.reset()
                        _send_msg(conn, json.dumps({"ok": True}).encode("utf-8"))
                        continue
                    img = _dec_img(req["image"])
                    wrist = _dec_img(req["wrist"])
                    state = np.asarray(req["state"], dtype=np.float32)
                    prompt = str(req["prompt"])

                    # Resize to 224x224 float32 in [0, 1] CHW
                    im1 = np.asarray(Image.fromarray(img).resize((224, 224), Image.BILINEAR), dtype=np.float32) / 255.0
                    im2 = np.asarray(Image.fromarray(wrist).resize((224, 224), Image.BILINEAR), dtype=np.float32) / 255.0
                    batch = {
                        "observation.images.image": torch.from_numpy(im1).permute(2, 0, 1),
                        "observation.images.image2": torch.from_numpy(im2).permute(2, 0, 1),
                        "observation.state": torch.from_numpy(state),
                        "task": prompt,
                    }
                    batch = preproc(batch)
                    batch["prompt"] = prompt
                    with torch.inference_mode():
                        chunk = policy.predict_action_chunk(batch)  # [1, H, 7]
                    # Postprocess each step
                    steps_out = []
                    for t in range(int(chunk.shape[1])):
                        act_t = postproc(chunk[:, t])
                        steps_out.append(act_t[0].detach().cpu().numpy().tolist())
                    _send_msg(conn, json.dumps({"ok": True, "actions": steps_out}).encode("utf-8"))
    finally:
        srv.close()


def serve_lawam(port: int) -> None:
    import torch
    from lerobot.policies.lawam.latent_world.batch_utils import build_placeholder_masks, imagenet_normalize_video_
    from lerobot.policies.lawam.latent_world.processor_utils import LatentWorldProcessorSpec, load_latent_world_processor
    from lerobot.policies.lawam.latent_world.vlm_adapter import (
        DEFAULT_LATENT_WORLD_POLICY_COT_PROMPT,
        DEFAULT_LATENT_WORLD_TEMPORAL_COT_PROMPT,
        build_qwenvl_messages,
    )

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"

    model, cfg, norm_stats, n_miss, n_unexp = _load_lawam_model_and_stats("cuda")
    processor, _, ph_id = load_latent_world_processor(
        LatentWorldProcessorSpec(
            model_id="Qwen/Qwen3-VL-2B-Instruct",
            placeholder_token=cfg.latent_action_placeholder_token,
        )
    )
    act_stats = norm_stats["franka"]["action"]
    act_high = np.asarray(act_stats.get("max", act_stats.get("q99")), dtype=np.float32)
    act_low = np.asarray(act_stats.get("min", act_stats.get("q01")), dtype=np.float32)
    act_mask = np.asarray(act_stats.get("mask", np.ones_like(act_low, dtype=bool)), dtype=bool)

    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("127.0.0.1", port))
    srv.listen(4)
    print(f"[LaWAM] Listening on 127.0.0.1:{port}", flush=True)

    try:
        while True:
            conn, _ = srv.accept()
            with conn:
                while True:
                    try:
                        raw = _recv_msg(conn)
                    except ConnectionError:
                        break
                    req = json.loads(raw.decode("utf-8"))
                    cmd = req.get("cmd", "predict")
                    if cmd == "shutdown":
                        _send_msg(conn, json.dumps({"ok": True}).encode("utf-8"))
                        return
                    if cmd == "reset":
                        _send_msg(conn, json.dumps({"ok": True}).encode("utf-8"))
                        continue
                    img = _dec_img(req["image"])
                    wrist = _dec_img(req["wrist"])
                    prompt = str(req["prompt"])

                    im1_pil = Image.fromarray(img).resize((256, 256), Image.BILINEAR)
                    im2_pil = Image.fromarray(wrist).resize((256, 256), Image.BILINEAR)
                    im1_t = torch.from_numpy(np.asarray(im1_pil, dtype=np.float32) / 255.0).permute(2, 0, 1)
                    im2_t = torch.from_numpy(np.asarray(im2_pil, dtype=np.float32) / 255.0).permute(2, 0, 1)

                    qwen_inputs = processor.apply_chat_template(
                        build_qwenvl_messages(
                            images=[[im1_t]],
                            wrist_images=[[im2_t]],
                            instructions=[prompt],
                            placeholder_token=cfg.latent_action_placeholder_token,
                            act_queries=cfg.num_action_queries,
                            flow_queries=cfg.flow_action_num_queries,
                            cot_prompt_before_wrist=DEFAULT_LATENT_WORLD_TEMPORAL_COT_PROMPT,
                            cot_prompt_after_wrist=DEFAULT_LATENT_WORLD_POLICY_COT_PROMPT,
                        ),
                        tokenize=True,
                        add_generation_prompt=True,
                        return_dict=True,
                        processor_kwargs={
                            "padding": True,
                            "return_tensors": "pt",
                            "device": "cuda",
                            "do_rescale": False,
                        },
                    )
                    qwen_inputs = {k: v.to("cuda") if torch.is_tensor(v) else v for k, v in qwen_inputs.items()}
                    act_mask_q, flow_mask_q = build_placeholder_masks(
                        qwen_inputs["input_ids"],
                        act_queries=cfg.num_action_queries,
                        flow_queries=cfg.flow_action_num_queries,
                        placeholder_id=ph_id,
                    )
                    primary_video = im1_t.unsqueeze(0).unsqueeze(0).to(device="cuda", dtype=torch.float32).clone()
                    imagenet_normalize_video_(primary_video)
                    batch = {
                        "pixel_values": qwen_inputs["pixel_values"],
                        "input_ids": qwen_inputs["input_ids"],
                        "attention_mask": qwen_inputs["attention_mask"],
                        "act_placeholder_mask": act_mask_q.to("cuda"),
                        "flow_placeholder_mask": flow_mask_q.to("cuda"),
                        "image_grid_thw": qwen_inputs.get("image_grid_thw"),
                        "primary_video": primary_video,
                        "primary_image": primary_video[:, 0],
                        "state": torch.zeros((1, 32), device="cuda", dtype=torch.float32),
                        "state_mask": torch.zeros((1, 32), device="cuda", dtype=torch.bool),
                        "embodiment_id": torch.tensor([25], device="cuda", dtype=torch.long),
                        "action_hz": torch.tensor([20.0], device="cuda", dtype=torch.float32),
                    }
                    with torch.inference_mode():
                        out = model.predict_action(batch)
                    acts_t = out["normalized_actions"] if isinstance(out, dict) else out
                    if acts_t.ndim == 2:
                        acts_t = acts_t.unsqueeze(0)
                    norm_act = acts_t[0, :8, :7].float().cpu().numpy()
                    norm_act = np.clip(norm_act, -1.0, 1.0)
                    norm_act[:, -1] = np.where(norm_act[:, -1] < 0.5, 0.0, 1.0)
                    denorm = 0.5 * (norm_act + 1.0) * (act_high - act_low) + act_low
                    raw_act = np.where(act_mask, denorm, norm_act)
                    # Binarize gripper for LIBERO: invert(_binarize) => 2*(v>0.5) - 1
                    raw_act[:, -1] = 2.0 * (raw_act[:, -1] > 0.5).astype(np.float32) - 1.0
                    _send_msg(conn, json.dumps({"ok": True, "actions": raw_act.tolist()}).encode("utf-8"))
    finally:
        srv.close()


def run_client_smoke(port: int, model_tag: str, flip_img: bool = True, n_eps: int = 2) -> None:
    sys.path.insert(0, "/coc/flash10/ksingara3/robot/openpi/third_party/libero")
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv

    bdict = benchmark.get_benchmark_dict()
    suite = bdict["libero_goal"]()
    task = suite.get_task(0)
    init_states = suite.get_task_init_states(0)
    bddl = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
    env = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=256, camera_widths=256)

    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.connect(("127.0.0.1", port))

    results = []
    chunk_exec = 8
    try:
        for ep in range(n_eps):
            env.seed(0)
            env.reset()
            obs = env.set_init_state(init_states[ep])
            for _ in range(10):
                obs, _, _, _ = env.step([0.0] * 6 + [-1.0])
            _send_msg(sock, json.dumps({"cmd": "reset"}).encode("utf-8"))
            _recv_msg(sock)

            q = []
            success = False
            t0 = time.time()
            max_disp = 0.0
            eef0 = np.asarray(obs["robot0_eef_pos"], dtype=np.float64).copy()
            for step in range(300):
                if not q:
                    img = obs["agentview_image"][::-1, ::-1] if flip_img else obs["agentview_image"]
                    wrist = obs["robot0_eye_in_hand_image"][::-1, ::-1] if flip_img else obs["robot0_eye_in_hand_image"]
                    state = np.concatenate([
                        obs["robot0_eef_pos"],
                        _quat2axisangle(obs["robot0_eef_quat"]),
                        obs["robot0_gripper_qpos"],
                    ]).astype(np.float32)
                    req = {
                        "cmd": "predict",
                        "image": _enc_img(np.ascontiguousarray(img)),
                        "wrist": _enc_img(np.ascontiguousarray(wrist)),
                        "state": state.tolist(),
                        "prompt": task.language,
                    }
                    _send_msg(sock, json.dumps(req).encode("utf-8"))
                    resp = json.loads(_recv_msg(sock).decode("utf-8"))
                    q = list(resp["actions"][:chunk_exec])
                act = q.pop(0)
                obs, reward, done, info = env.step(act)
                disp = float(np.linalg.norm(np.asarray(obs["robot0_eef_pos"], dtype=np.float64) - eef0)) * 100.0
                max_disp = max(max_disp, disp)
                if done:
                    success = True
                    break
            dt = time.time() - t0
            print(f"[SMOKE {model_tag}] ep={ep} flip={flip_img} success={success} steps={step+1} disp={max_disp:.1f}cm dt={dt:.1f}s", flush=True)
            results.append({"ep": ep, "flip": flip_img, "success": success, "steps": step + 1, "max_disp_cm": round(max_disp, 2), "dt_s": round(dt, 2)})
        _send_msg(sock, json.dumps({"cmd": "shutdown"}).encode("utf-8"))
        _recv_msg(sock)
    finally:
        sock.close()
        env.close()

    out_p = OUT_DIR / f"smoke_{model_tag}.json"
    out_p.write_text(json.dumps({"model_tag": model_tag, "task": task.language, "results": results}, indent=2))
    print(f"[SMOKE {model_tag}] Saved -> {out_p}", flush=True)


def run_lawam_rel680() -> None:
    """Mechanistic cognitive drift test on released LaWAM's Qwen3-VL-2B backbone vs untouched base."""
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"

    manifest = json.loads(REL680_PATH.read_text())
    items = manifest["items"] if isinstance(manifest, dict) and "items" in manifest else manifest
    print(f"[LaWAM REL-680] Loaded {len(items)} items from {REL680_PATH}", flush=True)

    qwen3vl_snap = str(_resolve_snap("Qwen/Qwen3-VL-2B-Instruct"))
    lawam_snap = _resolve_snap("jialei02/lawam_libero_sft_release")

    proc = AutoProcessor.from_pretrained(qwen3vl_snap, local_files_only=True)
    tok = proc.tokenizer
    yes_ids = [i for s in ("Yes", "YES", "yes", " Yes") for i in [tok.encode(s, add_special_tokens=False)] if len(i) == 1]
    no_ids = [i for s in ("No", "NO", "no", " No") for i in [tok.encode(s, add_special_tokens=False)] if len(i) == 1]
    yes_ids = sorted(set(i[0] for i in yes_ids))
    no_ids = sorted(set(i[0] for i in no_ids))

    from PIL import ImageOps
    def eval_model(model, tag: str) -> Dict[str, Any]:
        correct = 0
        yn_masses = []
        scores = []
        labels = []
        img_cache: Dict[str, Image.Image] = {}
        t0 = time.time()
        for idx, it in enumerate(items):
            fn = it["img_file"]
            if fn not in img_cache:
                img_cache[fn] = ImageOps.mirror(Image.open(FRESH_DIR / fn).convert("RGB")).resize((224, 224), Image.BICUBIC)
            img = img_cache[fn]
            q = it["question"]
            y = int(it["label"])
            msgs = [{"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": q}]}]
            try:
                text = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
            except TypeError:
                text = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            inputs = proc(text=[text], images=[img], return_tensors="pt").to("cuda")
            with torch.inference_mode():
                logits = model(**inputs).logits[0, -1].float()
            probs = torch.softmax(logits, dim=-1)
            p_yes = float(probs[yes_ids].sum().item())
            p_no = float(probs[no_ids].sum().item())
            yn_mass = p_yes + p_no
            pred = 1 if p_yes >= p_no else 0
            correct += int(pred == y)
            yn_masses.append(yn_mass)
            scores.append(math.log(max(p_yes, 1e-12) / max(p_no, 1e-12)))
            labels.append(y)
            if (idx + 1) % 200 == 0:
                print(f"  [{tag}] {idx+1}/{len(items)} acc={correct/(idx+1):.3f} yn={np.mean(yn_masses):.3f}", flush=True)
        # AUROC
        y_arr = np.asarray(labels, dtype=np.int64)
        s_arr = np.asarray(scores, dtype=np.float64)
        pos, neg = s_arr[y_arr == 1], s_arr[y_arr == 0]
        auroc = float((np.sum(pos[:, None] > neg[None, :]) + 0.5 * np.sum(pos[:, None] == neg[None, :])) / (len(pos) * len(neg)))
        res = {
            "tag": tag,
            "n": len(items),
            "acc": round(correct / len(items), 4),
            "auroc": round(auroc, 4),
            "yn_mass": round(float(np.mean(yn_masses)), 4),
            "dt_s": round(time.time() - t0, 1),
            "per_item_correct": [int((s >= 0) == y) for s, y in zip(scores, labels)],
        }
        print(f"[LaWAM REL-680] {tag}: acc={res['acc']:.4f} auroc={res['auroc']:.4f} yn_mass={res['yn_mass']:.4f} ({res['dt_s']}s)", flush=True)
        return res

    base_model = AutoModelForImageTextToText.from_pretrained(
        qwen3vl_snap, torch_dtype=torch.bfloat16, local_files_only=True
    ).to("cuda").eval()
    base_res = eval_model(base_model, "qwen3_vl_2b_base")

    # Graft LaWAM's trained visual + merger + L0..15 weights onto base_model
    ckpt = torch.load(lawam_snap / "final_model" / "pytorch_model.pt", map_location="cpu", weights_only=False)
    base_sd = base_model.state_dict()
    grafted_keys = 0
    merger_l2 = 0.0
    vis_l2 = 0.0
    llm_l2 = 0.0
    for k, v in ckpt.items():
        if not k.startswith("policy_backend.vlm."):
            continue
        sub_k = k[len("policy_backend.vlm."):]
        if sub_k in base_sd and tuple(base_sd[sub_k].shape) == tuple(v.shape):
            diff_sq = float(((base_sd[sub_k].float().cpu() - v.float().cpu()) ** 2).sum().item())
            if "merger" in sub_k:
                merger_l2 += diff_sq
            elif "visual" in sub_k:
                vis_l2 += diff_sq
            else:
                llm_l2 += diff_sq
            base_sd[sub_k] = v.to(dtype=base_sd[sub_k].dtype, device=base_sd[sub_k].device)
            grafted_keys += 1
    base_model.load_state_dict(base_sd, strict=True)
    print(
        f"[LaWAM REL-680] Grafted {grafted_keys} VLM keys "
        f"(merger_l2={math.sqrt(merger_l2):.3f}, vis_l2={math.sqrt(vis_l2):.3f}, llm_l2={math.sqrt(llm_l2):.3f})",
        flush=True,
    )
    graft_res = eval_model(base_model, "lawam_grafted_qwen3_vl_2b")

    summary = {
        "qwen3_vl_2b_base": {k: v for k, v in base_res.items() if k != "per_item_correct"},
        "lawam_grafted_qwen3_vl_2b": {k: v for k, v in graft_res.items() if k != "per_item_correct"},
        "lawam_native_has_lm_head": False,
        "lawam_native_keep_llm_layers": 16,
        "grafted_vlm_keys": grafted_keys,
        "drift_l2": {
            "visual_merger": round(math.sqrt(merger_l2), 4),
            "visual_other": round(math.sqrt(vis_l2), 4),
            "llm_layers_0_15": round(math.sqrt(llm_l2), 4),
        },
        "delta_acc": round(graft_res["acc"] - base_res["acc"], 4),
        "delta_auroc": round(graft_res["auroc"] - base_res["auroc"], 4),
        "delta_yn_mass": round(graft_res["yn_mass"] - base_res["yn_mass"], 4),
    }
    out_p = OUT_DIR / "lawam_rel680_audit.json"
    out_p.write_text(json.dumps(summary, indent=2))
    print(f"[LaWAM REL-680] Saved -> {out_p}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=("serve_fastwam", "serve_lawam", "client_smoke", "lawam_rel680"))
    ap.add_argument("--port", type=int, default=19520)
    ap.add_argument("--model_tag", default="fastwam")
    ap.add_argument("--n_eps", type=int, default=2)
    args = ap.parse_args()
    if args.mode == "serve_fastwam":
        serve_fastwam(args.port)
    elif args.mode == "serve_lawam":
        serve_lawam(args.port)
    elif args.mode == "client_smoke":
        run_client_smoke(args.port, args.model_tag, flip_img=True, n_eps=args.n_eps)
    elif args.mode == "lawam_rel680":
        run_lawam_rel680()


if __name__ == "__main__":
    main()
