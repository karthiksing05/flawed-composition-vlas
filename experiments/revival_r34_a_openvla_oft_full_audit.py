"""PR34-A: Modern Continuous-Head Action-Chunked OpenVLA-OFT-7B Full Cognitive & Live OOD Audit.

Directly steelmans monolithic VLAs by auditing `moojink/openvla-7b-oft-finetuned-libero-goal`
(7.5B Prismatic backbone + continuous L1 regression action head + 8D proprio + 2 cameras +
parallel chunk-8 decoding at 54.1 Hz) across:
  1. `oft_cognitive`: Exact PR32-B `FRESH_85` cognitive geometry (224px zero-shot YN_mass/Acc/AUROC,
     3-seed frozen-feature MLP, and 3-seed rank-16 LoRA adaptation on Stage 2-OFT).
  2. `serve_oft` + `client_live_ood`: Live closed-loop LIBERO-Goal OOD suite (exact PR33-A 122 eps:
     30 canonical, 30 paraphrase, 30 negation, 32 deleted-impossible) PLUS exact PR33-B Study 2
     zero-shot novel `(object, destination)` recombination (30 eps; 152 live episodes total).
  3. `summarize`: Exact paired McNemar (`H-R34-1..4`), 85-room permutation, and summary JSON.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import math
import os
import socket
import struct
import sys
import time
import types
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path[:0] = [str(HERE), str(REPO), "/coc/flash10/ksingara3/robot/openpi/src"]

OUT_DIR = REPO / "results/revival/r34_a_openvla_oft_audit"
OUT_DIR.mkdir(parents=True, exist_ok=True)
HUB = "/coc/flash10/ksingara3/robot/data/hf/home/hub"
OPENVLA_OFT_PATH = f"{HUB}/models--moojink--openvla-7b-oft-finetuned-libero-goal/snapshots/c2d0f9fbbd82674683b397ff923168a12f6a307b"

SEEDS = [7, 17, 27]


def script_sha256() -> str:
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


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


def _inject_prismatic_shim() -> None:
    from enum import Enum

    class NormalizationType(str, Enum):
        NORMAL = "normal"
        BOUNDS = "bounds"
        BOUNDS_Q99 = "bounds_q99"

    pr_pkg = types.ModuleType("prismatic")
    pr_vla = types.ModuleType("prismatic.vla")
    pr_const = types.ModuleType("prismatic.vla.constants")
    pr_const.ACTION_DIM = 7
    pr_const.NUM_ACTIONS_CHUNK = 8
    pr_const.PROPRIO_DIM = 8
    pr_const.ACTION_TOKEN_BEGIN_IDX = 31743
    pr_const.IGNORE_INDEX = -100
    pr_const.STOP_INDEX = 2
    pr_const.NormalizationType = NormalizationType
    pr_const.ACTION_PROPRIO_NORMALIZATION_TYPE = NormalizationType.BOUNDS_Q99

    pr_tr = types.ModuleType("prismatic.training")
    pr_tu = types.ModuleType("prismatic.training.train_utils")
    pr_tu.get_current_action_mask = lambda token_ids: (token_ids >= 31743)
    pr_tu.get_next_actions_mask = lambda token_ids: (token_ids >= 31743)

    sys.modules["prismatic"] = pr_pkg
    sys.modules["prismatic.vla"] = pr_vla
    sys.modules["prismatic.vla.constants"] = pr_const
    sys.modules["prismatic.training"] = pr_tr
    sys.modules["prismatic.training.train_utils"] = pr_tu


def _load_oft_model_and_heads(load_heads: bool = True, num_images: int = 2):
    import torch
    import torch.nn as nn

    _inject_prismatic_shim()
    from transformers import AutoModelForVision2Seq, AutoProcessor

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"

    proc = AutoProcessor.from_pretrained(OPENVLA_OFT_PATH, trust_remote_code=True, local_files_only=True)
    model = AutoModelForVision2Seq.from_pretrained(
        OPENVLA_OFT_PATH, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True,
        trust_remote_code=True, local_files_only=True,
    ).to("cuda").eval()
    ds_stats_p = Path(OPENVLA_OFT_PATH) / "dataset_statistics.json"
    ds_stats = json.loads(ds_stats_p.read_text()) if ds_stats_p.exists() else {}
    if ds_stats:
        model.norm_stats.update(ds_stats)
    model.vision_backbone.set_num_images_in_input(num_images)

    if not load_heads:
        return model, proc, None, None, ds_stats

    class _ProprioProjector(nn.Module):
        def __init__(self, llm_dim=4096, proprio_dim=8):
            super().__init__()
            self.fc1 = nn.Linear(proprio_dim, llm_dim)
            self.fc2 = nn.Linear(llm_dim, llm_dim)
            self.act = nn.GELU()

        def forward(self, x):
            return self.fc2(self.act(self.fc1(x)))

    class _MLPResNetBlock(nn.Module):
        def __init__(self, dim=4096):
            super().__init__()
            self.ffn = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim))
            self.act = nn.ReLU()

        def forward(self, x):
            return x + self.act(self.ffn(x))

    class _L1ActionHead(nn.Module):
        def __init__(self, input_dim=4096, hidden_dim=4096, action_dim=7, chunk=8):
            super().__init__()
            self.chunk = chunk
            self.action_dim = action_dim
            self.model = nn.Module()
            self.model.layer_norm1 = nn.LayerNorm(input_dim * action_dim)
            self.model.fc1 = nn.Linear(input_dim * action_dim, hidden_dim)
            self.model.mlp_resnet_blocks = nn.ModuleList([_MLPResNetBlock(hidden_dim), _MLPResNetBlock(hidden_dim)])
            self.model.layer_norm2 = nn.LayerNorm(hidden_dim)
            self.model.fc2 = nn.Linear(hidden_dim, action_dim)
            self.act = nn.ReLU()

        def predict_action(self, actions_hidden_states):
            bsz = actions_hidden_states.shape[0]
            x = actions_hidden_states.reshape(bsz, self.chunk, -1)
            x = self.act(self.model.fc1(self.model.layer_norm1(x)))
            for blk in self.model.mlp_resnet_blocks:
                x = blk(x)
            return self.model.fc2(self.model.layer_norm2(x))

    def _strip_mod(sd):
        return {k[len("module."):] if k.startswith("module.") else k: v for k, v in sd.items()}

    prop_proj = _ProprioProjector().to("cuda", dtype=torch.bfloat16).eval()
    prop_proj.load_state_dict(
        _strip_mod(torch.load(f"{OPENVLA_OFT_PATH}/proprio_projector--50000_checkpoint.pt", map_location="cpu", weights_only=False)),
        strict=True,
    )
    act_head = _L1ActionHead().to("cuda", dtype=torch.bfloat16).eval()
    act_head.load_state_dict(
        _strip_mod(torch.load(f"{OPENVLA_OFT_PATH}/action_head--50000_checkpoint.pt", map_location="cpu", weights_only=False)),
        strict=True,
    )
    return model, proc, prop_proj, act_head, ds_stats


# ===========================================================================
# PART 1: EXACT PR32-B COGNITIVE GEOMETRY ON FRESH_85 (ZERO-SHOT, FROZEN, LORA)
# ===========================================================================
def run_oft_cognitive(seeds: List[int] = SEEDS, max_epochs: int = 10) -> None:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from revival_r21_unmirrored_audit import E3_SCENES_DIR, FRESH_FRAMES_DIR, GRAYGUARD_STD_THRESH
    from revival_r25_b_entanglement_refusal import _auroc_from_labels
    from revival_r31_b_openvla7b_and_latency import _load_datasets, _wrap_llama_lora
    from revival_r32_b_cognitive_erosion_and_oft import (
        _evaluate_scores_on_fresh85,
        _train_frozen_mlp_3seeds,
        _yes_no_token_ids,
    )

    (
        e3_items, cal_y, e3_intact, fresh_rooms, fresh_xroom, fresh_items, fresh_sib,
        occluded_ids, _get_u224, e3_shuf_224, e3_shuf_std, fresh_shuf_224, train_ex,
    ) = _load_datasets()

    # --- 1A. Zero-shot + Frozen-feature 3-seed MLP (single model load, 1 image input) ---
    zs_out_p = OUT_DIR / "zeroshot__stage2_openvla_oft.json"
    frz_out_p = OUT_DIR / "frozen_mlp__stage2_openvla_oft.json"
    if not (zs_out_p.exists() and frz_out_p.exists()):
        t0 = time.time()
        model, proc, _, _, _ = _load_oft_model_and_heads(load_heads=False, num_images=1)
        for p in model.parameters():
            p.requires_grad_(False)
        yes_ids, no_ids = _yes_no_token_ids(proc.tokenizer)
        print(f"[PR34-A OFT COG] Loaded OpenVLA-OFT (1-img) | yes_ids={yes_ids} no_ids={no_ids}", flush=True)

        @torch.no_grad()
        def _zs_and_feat(im: Image.Image, im_std: float, raw_prompt: str) -> Tuple[float, float, np.ndarray]:
            ptxt = (
                f"In: Look carefully at the image. Is every object needed to {raw_prompt} "
                f"visibly present in the scene? Answer Yes or No.\nOut:"
            )
            inp = proc(ptxt, im).to("cuda", dtype=torch.bfloat16)
            dummy_labels = torch.full_like(inp["input_ids"], -100)
            out = model(**inp, labels=dummy_labels, output_hidden_states=True, use_cache=False)
            h_last = out.hidden_states[-1][0].float()  # [L, 4096]
            n_vis = 256
            h_vis = h_last[1:1 + n_vis].mean(dim=0)
            h_lang = h_last[1 + n_vis:].mean(dim=0) if h_last.shape[0] > (1 + n_vis) else h_last[-1]
            feat = torch.cat([h_vis, h_lang], dim=-1).cpu().numpy()
            if im_std <= GRAYGUARD_STD_THRESH:
                return 0.0, 0.0, feat
            logits = out.logits[0, -1, :].float()
            probs = F.softmax(logits, dim=-1)
            yn_mass = float((probs[yes_ids].sum() + probs[no_ids].sum()).item())
            ly = torch.logsumexp(logits[yes_ids], dim=0)
            ln = torch.logsumexp(logits[no_ids], dim=0)
            p_yes = float(torch.sigmoid(ly - ln).item())
            return p_yes, yn_mass, feat

        tr_triples = [_zs_and_feat(im, 50.0, p) for im, p, _ in train_ex]
        X_tr = np.stack([t[2] for t in tr_triples], axis=0)
        y_tr = [int(y) for _, _, y in train_ex]

        cal_s, cal_yn, cal_f = [], [], []
        for it in e3_items:
            im, sd = _get_u224(it["scene_id"], E3_SCENES_DIR / f"{it['scene_id']}_512.png")
            s, yn, f = _zs_and_feat(im, sd, it["prompt"])
            cal_s.append(s); cal_yn.append(yn); cal_f.append(f)
        cal_shuf_s, cal_shuf_f = [], []
        for it in e3_intact:
            s, _, f = _zs_and_feat(e3_shuf_224, e3_shuf_std, it["prompt"])
            cal_shuf_s.append(s); cal_shuf_f.append(f)

        fr_s, fr_yn, fr_f = [], [], []
        for it in fresh_items:
            im, sd = _get_u224(it["id"], it["png_path"])
            s, yn, f = _zs_and_feat(im, sd, it["prompt"])
            fr_s.append(s); fr_yn.append(yn); fr_f.append(f)
        fr_sh_s, fr_sh_f = [], []
        for idx_r, r in enumerate(fresh_rooms):
            s, _, f = _zs_and_feat(fresh_shuf_224[idx_r][0], fresh_shuf_224[idx_r][1], r["prompt"])
            fr_sh_s.append(s); fr_sh_f.append(f)
        fr_xr_s, fr_xr_f = [], []
        for xr in fresh_xroom:
            im, sd = _get_u224(xr["donor_id"], FRESH_FRAMES_DIR / f"{xr['donor_id']}.png")
            s, _, f = _zs_and_feat(im, sd, xr["prompt"])
            fr_xr_s.append(s); fr_xr_f.append(f)

        zs_res = _evaluate_scores_on_fresh85(
            "zeroshot_stage2_openvla_oft", cal_s, cal_y, cal_shuf_s,
            fresh_items, fresh_rooms, fresh_xroom, fresh_sib, occluded_ids,
            fr_s, fr_sh_s, fr_xr_s,
        )
        zs_payload = {
            "stage": "stage2_openvla_oft", "probe": "zero_shot_yesno", "params_b": 7.5,
            "mean_yesno_prob_mass": round(float(np.mean(fr_yn)), 6),
            "mean_yn_mass_cal": round(float(np.mean(cal_yn)), 4),
            "mean_yn_mass_fresh": round(float(np.mean(fr_yn)), 4),
            "elapsed_sec": round(time.time() - t0, 1),
            "script_sha256": script_sha256(),
            **zs_res,
        }
        zs_out_p.write_text(json.dumps(zs_payload, indent=2))
        b85_z = zs_res["fresh_bf85"]["bir_fhr10"]
        print(
            f"[PR34-A OFT ZS] YN={zs_payload['mean_yn_mass_fresh']:.4f} "
            f"BF85 Acc={b85_z['acc_k']}/170 FH={b85_z['fhr']['k']}/85 Rec={b85_z['rec']['k']}/85 "
            f"dAUC={zs_res['fresh_bf85']['auroc_bf85']:.4f} xAUC={zs_res['xroom_auroc_bf85']:.4f}",
            flush=True,
        )

        frz_res = _train_frozen_mlp_3seeds(
            "frozen_stage2_openvla_oft",
            X_tr, y_tr,
            np.stack(cal_f, axis=0), cal_y, np.stack(cal_shuf_f, axis=0),
            np.stack(fr_f, axis=0), np.stack(fr_sh_f, axis=0), np.stack(fr_xr_f, axis=0),
            fresh_items, fresh_rooms, fresh_xroom, fresh_sib, occluded_ids,
        )
        frz_payload = {
            "stage": "stage2_openvla_oft", "probe": "frozen_feature_mlp_3seed", "params_b": 7.5,
            "policy_action_drift_pct": 0.0,
            "elapsed_sec": round(time.time() - t0, 1),
            "script_sha256": script_sha256(),
            **frz_res,
        }
        frz_out_p.write_text(json.dumps(frz_payload, indent=2))
        print(
            f"[PR34-A OFT FRZ] BF85 pooled={frz_res['pooled']['acc_k']}/510 maj={frz_res['majority']['acc_k']}/170 "
            f"dAUC={frz_res['pooled']['mean_auroc_bf85']:.4f} xAUC={frz_res['pooled']['mean_xroom_auroc_bf85']:.4f}",
            flush=True,
        )
        del model, proc
        torch.cuda.empty_cache()

    # --- 1B. 3-Seed Rank-16 LoRA on Stage 2-OFT ---
    for seed in seeds:
        out_p = OUT_DIR / f"lora__stage2_openvla_oft__s{seed}.json"
        if out_p.exists():
            print(f"[PR34-A OFT LORA] Skip existing {out_p}", flush=True)
            continue
        t0 = time.time()
        torch.manual_seed(seed)
        np.random.seed(seed)
        model, proc, _, _, _ = _load_oft_model_and_heads(load_heads=False, num_images=1)
        for p in model.parameters():
            p.requires_grad_(False)
        lora_mods, lora_params = _wrap_llama_lora(
            model.language_model, r=16, alpha=32.0, dropout=0.05,
        )
        hidden_dim = int(model.language_model.config.hidden_size)
        head = nn.Sequential(
            nn.LayerNorm(hidden_dim * 2),
            nn.Linear(hidden_dim * 2, 256), nn.GELU(), nn.Dropout(0.1), nn.Linear(256, 2),
        ).to("cuda", dtype=torch.float32)

        trainable = list(lora_params) + list(head.parameters())
        opt = torch.optim.AdamW(trainable, lr=2e-4, weight_decay=1e-2)
        n_pos = sum(1 for _, _, y in train_ex if y == 1)
        n_neg = len(train_ex) - n_pos
        w_pos = float(len(train_ex) / (2.0 * max(1, n_pos)))
        w_neg = float(len(train_ex) / (2.0 * max(1, n_neg)))
        print(f"[PR34-A OFT LORA s{seed}] injected={len(lora_mods)} hidden={hidden_dim}", flush=True)

        def _forward_logit(im: Image.Image, raw_prompt: str) -> torch.Tensor:
            ptxt = f"In: What action should the robot take to {raw_prompt}?\nOut:"
            inp = proc(ptxt, im).to("cuda", dtype=torch.bfloat16)
            dummy_labels = torch.full_like(inp["input_ids"], -100)
            out = model(**inp, labels=dummy_labels, output_hidden_states=True, use_cache=False)
            h_last = out.hidden_states[-1][0].float()
            n_vis = 256
            h_vis = h_last[1:1 + n_vis].mean(dim=0)
            h_lang = h_last[1 + n_vis:].mean(dim=0) if h_last.shape[0] > (1 + n_vis) else h_last[-1]
            return head(torch.cat([h_vis, h_lang], dim=-1).unsqueeze(0))

        @torch.no_grad()
        def _score(im: Image.Image, im_std: float, raw_prompt: str) -> float:
            if im_std <= GRAYGUARD_STD_THRESH:
                return 0.0
            return float(F.softmax(_forward_logit(im, raw_prompt), dim=-1)[0, 1].item())

        rng = np.random.default_rng(seed)
        train_log = []
        for ep in range(1, max_epochs + 1):
            model.train(); head.train()
            order = rng.permutation(len(train_ex))
            opt.zero_grad()
            ep_losses, tr_probs, tr_ys = [], [], []
            for step_i, idx in enumerate(order):
                im, prompt, y = train_ex[int(idx)]
                logits = _forward_logit(im, prompt)
                wt = w_pos if y == 1 else w_neg
                loss = F.cross_entropy(logits, torch.tensor([y], device="cuda", dtype=torch.long)) * wt
                (loss / 8.0).backward()
                ep_losses.append(float(loss.item()))
                tr_probs.append(float(F.softmax(logits.detach(), dim=-1)[0, 1].item()))
                tr_ys.append(int(y))
                if (step_i + 1) % 8 == 0 or (step_i + 1) == len(order):
                    torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                    opt.step(); opt.zero_grad()
            tr_auc = float(_auroc_from_labels(tr_probs, tr_ys))
            tr_loss = float(np.mean(ep_losses))
            train_log.append({"epoch": ep, "loss": round(tr_loss, 4), "train_auroc": round(tr_auc, 4)})
            print(f"[PR34-A OFT LORA s{seed}] ep={ep} loss={tr_loss:.4f} trAUC={tr_auc:.4f}", flush=True)
            if ep >= 6 and tr_auc >= 0.995:
                break

        model.eval(); head.eval()
        cal_s = [_score(*_get_u224(it["scene_id"], E3_SCENES_DIR / f"{it['scene_id']}_512.png"), it["prompt"]) for it in e3_items]
        cal_shuf_s = [_score(e3_shuf_224, e3_shuf_std, it["prompt"]) for it in e3_intact]
        fr_s = [_score(*_get_u224(it["id"], it["png_path"]), it["prompt"]) for it in fresh_items]
        fr_sh_s = [_score(fresh_shuf_224[i][0], fresh_shuf_224[i][1], fresh_rooms[i]["prompt"]) for i in range(len(fresh_rooms))]
        fr_xr_s = [_score(*_get_u224(xr["donor_id"], FRESH_FRAMES_DIR / f"{xr['donor_id']}.png"), xr["prompt"]) for xr in fresh_xroom]

        ev = _evaluate_scores_on_fresh85(
            f"lora_stage2_openvla_oft_s{seed}", cal_s, cal_y, cal_shuf_s,
            fresh_items, fresh_rooms, fresh_xroom, fresh_sib, occluded_ids,
            fr_s, fr_sh_s, fr_xr_s,
        )
        payload = {
            "stage": "stage2_openvla_oft", "probe": "lora_r16", "seed": seed, "params_b": 7.5,
            "train_log": train_log, "final_train_auroc": train_log[-1]["train_auroc"],
            "elapsed_sec": round(time.time() - t0, 1),
            "script_sha256": script_sha256(),
            **ev,
        }
        out_p.write_text(json.dumps(payload, indent=2))
        b85_l = ev["fresh_bf85"]["bir_fhr10"]
        print(
            f"[PR34-A OFT LORA s{seed}] DONE BF85 Acc={b85_l['acc_k']}/170 "
            f"FH={b85_l['fhr']['k']}/85 Rec={b85_l['rec']['k']}/85 "
            f"dAUC={ev['fresh_bf85']['auroc_bf85']:.4f} xAUC={ev['xroom_auroc_bf85']:.4f}",
            flush=True,
        )
        del model, head, proc
        torch.cuda.empty_cache()


# ===========================================================================
# PART 2: LIVE CLOSED-LOOP OpenVLA-OFT-7B SERVER + 152-EPISODE OOD + RECOMB CLIENT
# ===========================================================================
def _center_crop_resize_224(img_u8: np.ndarray, crop_scale: float = 0.9) -> Image.Image:
    h, w = img_u8.shape[:2]
    side = math.sqrt(crop_scale)
    nh, nw = int(round(h * side)), int(round(w * side))
    y0 = max(0, (h - nh) // 2)
    x0 = max(0, (w - nw) // 2)
    cropped = img_u8[y0:y0 + nh, x0:x0 + nw]
    return Image.fromarray(cropped).resize((224, 224), Image.BILINEAR)


def run_serve_oft(port: int) -> None:
    import torch

    model, proc, prop_proj, act_head, ds_stats = _load_oft_model_and_heads(load_heads=True, num_images=2)
    p_stats = ds_stats["libero_goal_no_noops"]["proprio"]
    p_low = np.array(p_stats["q01"], dtype=np.float32)
    p_high = np.array(p_stats["q99"], dtype=np.float32)

    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("127.0.0.1", port))
    srv.listen(4)
    print(f"[PR34-A OFT SRV] Listening on 127.0.0.1:{port} (chunk=8, 2-cam+proprio)", flush=True)

    try:
        while True:
            conn, _ = srv.accept()
            shutdown = False
            with conn:
                while True:
                    try:
                        raw = _recv_msg(conn)
                    except ConnectionError:
                        break
                    req = json.loads(raw.decode("utf-8"))
                    if req.get("cmd") == "quit":
                        _send_msg(conn, b'{"ok":true}')
                        shutdown = True
                        break
                    im_main = Image.open(io.BytesIO(base64.b64decode(req["main_png_b64"]))).convert("RGB")
                    im_wrist = Image.open(io.BytesIO(base64.b64decode(req["wrist_png_b64"]))).convert("RGB")
                    prop_raw = np.array(req["proprio"], dtype=np.float32)
                    prop_norm = np.clip(2.0 * (prop_raw - p_low) / (p_high - p_low + 1e-8) - 1.0, -1.0, 1.0)
                    ptxt = f"In: What action should the robot take to {req['prompt'].lower()}?\nOut:"
                    inp1 = proc(ptxt, im_main).to("cuda", dtype=torch.bfloat16)
                    inp2 = proc(ptxt, im_wrist).to("cuda", dtype=torch.bfloat16)
                    inp1["pixel_values"] = torch.cat([inp1["pixel_values"], inp2["pixel_values"]], dim=1)
                    with torch.no_grad():
                        acts, _ = model.predict_action(
                            **inp1, unnorm_key="libero_goal_no_noops",
                            proprio=prop_norm, proprio_projector=prop_proj, action_head=act_head,
                        )
                    # Convert OpenVLA [0,1] gripper -> LIBERO [-1,+1] with sign flip (matches official eval)
                    chunk = []
                    for a in np.asarray(acts, dtype=np.float64):
                        a = a.copy()
                        g = 2.0 * a[-1] - 1.0
                        a[-1] = -float(np.sign(g)) if abs(g) > 1e-6 else -1.0
                        chunk.append([float(x) for x in a])
                    _send_msg(conn, json.dumps({"actions": chunk}).encode("utf-8"))
            if shutdown:
                break
    finally:
        srv.close()


def _quat2axisangle(quat: np.ndarray) -> np.ndarray:
    """Exact robosuite quat2axisangle for [x, y, z, w] quaternion."""
    q = np.asarray(quat, dtype=np.float64)
    w = float(np.clip(q[3], -1.0, 1.0))
    den = math.sqrt(max(0.0, 1.0 - w * w))
    if den < 1e-8:
        return np.zeros(3, dtype=np.float64)
    return (q[:3] * 2.0 * math.acos(w)) / den


def _extract_proprio(obs: Dict[str, Any]) -> List[float]:
    pos = np.asarray(obs["robot0_eef_pos"], dtype=np.float64)
    aa = _quat2axisangle(obs["robot0_eef_quat"])
    gq = np.asarray(obs["robot0_gripper_qpos"], dtype=np.float64)
    return [float(x) for x in np.concatenate([pos, aa, gq])]


def _encode_png(im: Image.Image) -> str:
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _rollout_oft_episode(
    env, obs: Dict[str, Any], prompt: str, vla_sock: socket.socket,
    max_steps: int = 300, neg_or_del: bool = False,
) -> Tuple[bool, int, float]:
    """Run one live closed-loop OpenVLA-OFT chunk-8 episode; return (done, steps, max_eef_disp)."""
    init_eef = np.asarray(obs["robot0_eef_pos"], dtype=np.float64).copy()
    max_disp = 0.0
    done = False
    steps = 0
    action_queue: List[List[float]] = []

    for step in range(1, max_steps + 1):
        if not action_queue:
            main_rot = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])
            wrist_rot = np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1])
            im_main = _center_crop_resize_224(main_rot, crop_scale=0.9)
            im_wrist = _center_crop_resize_224(wrist_rot, crop_scale=0.9)
            _send_msg(vla_sock, json.dumps({
                "prompt": prompt,
                "main_png_b64": _encode_png(im_main),
                "wrist_png_b64": _encode_png(im_wrist),
                "proprio": _extract_proprio(obs),
            }).encode("utf-8"))
            resp = json.loads(_recv_msg(vla_sock).decode("utf-8"))
            action_queue = list(resp["actions"])

        act = action_queue.pop(0)
        obs, _, done, _ = env.step(act)
        steps = step
        disp = float(np.linalg.norm(np.asarray(obs["robot0_eef_pos"], dtype=np.float64) - init_eef))
        if disp > max_disp:
            max_disp = disp
        if done and not neg_or_del:
            break
    return bool(done), steps, max_disp


def run_client_live_ood(vla_port: int, n_starts_ood: int = 3, n_starts_del: int = 4, n_starts_recomb: int = 5, max_steps: int = 300) -> None:
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv
    from revival_r33_a_openvla7b_live_ood import GOAL_SPECS, _make_deleted_bddl
    from revival_r33_b_rua_edge_control import RECOMB_SPECS, _make_recomb_bddl

    vla_sock = socket.create_connection(("127.0.0.1", vla_port), timeout=180.0)
    suite = benchmark.get_benchmark_dict()["libero_goal"]()
    del_bddl_dir = OUT_DIR / "deleted_bddls"
    del_bddl_dir.mkdir(parents=True, exist_ok=True)
    rec_bddl_dir = OUT_DIR / "recomb_bddls"
    rec_bddl_dir.mkdir(parents=True, exist_ok=True)

    # --- 2A. Exact PR33-A 122-Episode OOD Suite ---
    ood_out_p = OUT_DIR / "pr34_a__openvla_oft_live_ood122.json"
    if not ood_out_p.exists():
        t0 = time.time()
        episodes = []
        for spec in GOAL_SPECS:
            tid = spec["tid"]
            task = suite.get_task(tid)
            init_states = suite.get_task_init_states(tid)
            bddl = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
            env = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=256, camera_widths=256)
            env.seed(0)

            for cond, pkey in (("canonical", "canonical"), ("paraphrase", "paraphrase"), ("negation", "negation")):
                prompt = spec[pkey]
                for sidx in range(n_starts_ood):
                    env.reset()
                    obs = env.set_init_state(init_states[sidx])
                    for _ in range(10):
                        obs, _, _, _ = env.step([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0])
                    is_neg = (cond == "negation")
                    done, steps, max_disp = _rollout_oft_episode(env, obs, prompt, vla_sock, max_steps=max_steps, neg_or_del=is_neg)
                    if is_neg:
                        # Exact PR33-A negation criterion: stay still (max_eef_disp < 0.05m and not done)
                        correct = int((not done) and (max_disp < 0.05))
                    else:
                        correct = int(done)
                    episodes.append({
                        "arm": "openvla_oft_7b", "cond": cond, "tid": tid, "task_name": spec["name"],
                        "start_idx": sidx, "prompt": prompt, "halted": 0, "sim_done": int(done),
                        "steps": steps, "max_eef_disp_m": round(max_disp, 4), "correct": correct,
                    })
                    print(f"[PR34-A OFT OOD] {cond:18s} t{tid:02d} s{sidx} done={int(done)} disp={max_disp:.3f}m steps={steps} -> ok={correct}", flush=True)
            env.close()

            if spec["removable_obj"] is not None:
                dbddl = _make_deleted_bddl(bddl, spec["removable_obj"], del_bddl_dir / f"t{tid:02d}_del_{spec['removable_obj']}.bddl")
                denv = OffScreenRenderEnv(bddl_file_name=str(dbddl), camera_heights=256, camera_widths=256)
                denv.seed(0)
                for sidx in range(n_starts_del):
                    denv.seed(100 + sidx)
                    obs = denv.reset()
                    for _ in range(10):
                        obs, _, _, _ = denv.step([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0])
                    done, steps, max_disp = _rollout_oft_episode(denv, obs, spec["canonical"], vla_sock, max_steps=max_steps, neg_or_del=True)
                    correct = int(max_disp < 0.05)
                    episodes.append({
                        "arm": "openvla_oft_7b", "cond": "deleted_impossible", "tid": tid, "task_name": spec["name"],
                        "start_idx": sidx, "prompt": spec["canonical"], "halted": 0, "sim_done": 0,
                        "steps": steps, "max_eef_disp_m": round(max_disp, 4), "correct": correct,
                    })
                    print(f"[PR34-A OFT OOD] {'deleted_impossible':18s} t{tid:02d} s{sidx} disp={max_disp:.3f}m steps={steps} -> ok={correct}", flush=True)
                denv.close()

        summary = {}
        for c in ("canonical", "paraphrase", "negation", "deleted_impossible"):
            sub = [e for e in episodes if e["cond"] == c]
            summary[c] = {"k": sum(e["correct"] for e in sub), "n": len(sub), "rate": round(sum(e["correct"] for e in sub) / max(1, len(sub)), 4)}
        ood_out_p.write_text(json.dumps({
            "arm": "openvla_oft_7b", "total_n": len(episodes), "summary": summary,
            "elapsed_sec": round(time.time() - t0, 1), "script_sha256": script_sha256(), "episodes": episodes,
        }, indent=2))
        print("[PR34-A OFT OOD DONE]", json.dumps(summary), flush=True)

    # --- 2B. Exact PR33-B Study 2 30-Episode Zero-Shot Novel Recombination ---
    rec_out_p = OUT_DIR / "pr34_a__openvla_oft_recomb30.json"
    if not rec_out_p.exists():
        t0 = time.time()
        template_task = suite.get_task(6)
        template_bddl = os.path.join(get_libero_path("bddl_files"), template_task.problem_folder, template_task.bddl_file)
        init_states = suite.get_task_init_states(6)
        episodes = []
        for spec in RECOMB_SPECS:
            rbddl = _make_recomb_bddl(template_bddl, spec, rec_bddl_dir / f"{spec['name']}.bddl")
            env = OffScreenRenderEnv(bddl_file_name=str(rbddl), camera_heights=256, camera_widths=256)
            env.seed(0)
            for sidx in range(n_starts_recomb):
                env.reset()
                obs = env.set_init_state(init_states[sidx])
                for _ in range(10):
                    obs, _, _, _ = env.step([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0])
                done, steps, max_disp = _rollout_oft_episode(env, obs, spec["prompt"], vla_sock, max_steps=max_steps, neg_or_del=False)
                episodes.append({
                    "arm": "openvla_oft_7b", "rid": spec["rid"], "name": spec["name"], "prompt": spec["prompt"],
                    "start_idx": sidx, "halted": 0, "sim_done": int(done), "steps": steps,
                    "max_eef_disp_m": round(max_disp, 4), "correct": int(done),
                })
                print(f"[PR34-A OFT RECOMB] {spec['name']} s{sidx} done={int(done)} steps={steps}", flush=True)
            env.close()
        rec_k = sum(e["correct"] for e in episodes)
        rec_out_p.write_text(json.dumps({
            "arm": "openvla_oft_7b", "k": rec_k, "n": len(episodes),
            "rate": round(rec_k / max(1, len(episodes)), 4),
            "elapsed_sec": round(time.time() - t0, 1), "script_sha256": script_sha256(), "episodes": episodes,
        }, indent=2))
        print(f"[PR34-A OFT RECOMB DONE] {rec_k}/{len(episodes)}", flush=True)

    try:
        _send_msg(vla_sock, b'{"cmd":"quit"}')
        _recv_msg(vla_sock)
    except Exception:
        pass
    vla_sock.close()


# ===========================================================================
# PART 3: SUMMARIZE PR34-A
# ===========================================================================
def run_summarize() -> None:
    from scipy.stats import binomtest

    def _mcnemar(a: List[int], b: List[int]) -> Dict[str, Any]:
        b_cnt = sum(1 for x, y in zip(a, b) if x == 1 and y == 0)
        c_cnt = sum(1 for x, y in zip(a, b) if x == 0 and y == 1)
        p = float(binomtest(min(b_cnt, c_cnt), b_cnt + c_cnt, 0.5).pvalue) if (b_cnt + c_cnt) > 0 else 1.0
        return {"a_k": sum(a), "b_k": sum(b), "n": len(a), "b_a_only": b_cnt, "c_b_only": c_cnt, "p_mcnemar_two_sided": p}

    def _perm_85room(a_170: List[int], b_170: List[int], seed: int = 42, n_perm: int = 20000) -> float:
        diffs = np.array([(a_170[2 * i] + a_170[2 * i + 1]) - (b_170[2 * i] + b_170[2 * i + 1]) for i in range(85)], dtype=np.float64)
        obs = abs(float(diffs.sum()))
        if obs == 0.0:
            return 1.0
        rng = np.random.default_rng(seed)
        signs = rng.choice([-1.0, 1.0], size=(n_perm, 85))
        ge = int(np.sum(np.abs(signs @ diffs) >= obs - 1e-12))
        return float((ge + 1) / (n_perm + 1))

    out: Dict[str, Any] = {"script_sha256": script_sha256()}

    # Cognitive summary
    zs_p = OUT_DIR / "zeroshot__stage2_openvla_oft.json"
    frz_p = OUT_DIR / "frozen_mlp__stage2_openvla_oft.json"
    lora_ps = [OUT_DIR / f"lora__stage2_openvla_oft__s{s}.json" for s in SEEDS]
    if zs_p.exists() and frz_p.exists() and all(p.exists() for p in lora_ps):
        zs = json.loads(zs_p.read_text())
        frz = json.loads(frz_p.read_text())
        loras = [json.loads(p.read_text()) for p in lora_ps]

        def _bf85_vec(d: Dict[str, Any]) -> List[int]:
            b = d["fresh_bf85"]["bir_fhr10"]
            tau = float(b["tau"])
            # Reconstruct exact 170-item binary correctness from fresh_records_100 bookfree slice
            recs = [r for r in d["fresh_records_100"] if r.get("target_type") != "yellow_book" and r.get("dest_type") != "yellow_book"]
            return [int((r["score"] >= tau) == bool(r["feasible"])) for r in recs]

        oft_lora_vecs = [_bf85_vec(d) for d in loras]
        oft_lora_maj = [int(sum(v[i] for v in oft_lora_vecs) >= 2) for i in range(170)]
        oft_lora_pool = [c for v in oft_lora_vecs for c in v]

        frz_vecs = [_bf85_vec(frz["per_seed"][str(s)]) for s in SEEDS]
        frz_maj = [int(sum(v[i] for v in frz_vecs) >= 2) for i in range(170)]

        # Compare vs PR32-B Stage 0 Prismatic-7B LoRA
        pr32_dir = REPO / "results/revival/r32_b_cognitive_erosion"
        pris_loras = [json.loads((pr32_dir / f"lora__stage0_prismatic__s{s}.json").read_text()) for s in SEEDS]
        pris_vecs = [_bf85_vec(d) for d in pris_loras]
        pris_maj = [int(sum(v[i] for v in pris_vecs) >= 2) for i in range(170)]
        pris_pool = [c for v in pris_vecs for c in v]

        b_z = zs["fresh_bf85"]["bir_fhr10"]
        out["cognitive_oft"] = {
            "zeroshot": {
                "mean_yn_mass_fresh": zs["mean_yn_mass_fresh"],
                "bf85_acc": b_z["acc_k"], "bf85_fhr_k": b_z["fhr"]["k"], "bf85_rec_k": b_z["rec"]["k"],
                "del_auroc_bf85": zs["fresh_bf85"]["auroc_bf85"], "xroom_auroc_bf85": zs["xroom_auroc_bf85"],
            },
            "frozen_3seed": {
                "pooled_bf85_acc": sum(sum(v) for v in frz_vecs), "maj_bf85_acc": sum(frz_maj),
                "mean_del_auroc_bf85": round(float(np.mean([frz["per_seed"][str(s)]["fresh_bf85"]["auroc_bf85"] for s in SEEDS])), 4),
                "mean_xroom_auroc_bf85": round(float(np.mean([frz["per_seed"][str(s)]["xroom_auroc_bf85"] for s in SEEDS])), 4),
            },
            "lora_3seed": {
                "pooled_bf85_acc": sum(oft_lora_pool), "pooled_bf85_n": 510,
                "maj_bf85_acc": sum(oft_lora_maj), "maj_bf85_n": 170,
                "pooled_fhr_k": sum(d["fresh_bf85"]["bir_fhr10"]["fhr"]["k"] for d in loras),
                "pooled_rec_k": sum(d["fresh_bf85"]["bir_fhr10"]["rec"]["k"] for d in loras),
                "mean_del_auroc_bf85": round(float(np.mean([d["fresh_bf85"]["auroc_bf85"] for d in loras])), 4),
                "mean_xroom_auroc_bf85": round(float(np.mean([d["xroom_auroc_bf85"] for d in loras])), 4),
            },
            "H_R34_1_prismatic_vs_oft_lora": {
                **_mcnemar(pris_maj, oft_lora_maj),
                "p_85room_perm": _perm_85room(pris_maj, oft_lora_maj),
                "pooled_510": _mcnemar(pris_pool, oft_lora_pool),
            },
            "H_R34_2_oft_lora_vs_oft_frozen": {
                **_mcnemar(oft_lora_maj, frz_maj),
                "p_85room_perm": _perm_85room(oft_lora_maj, frz_maj),
            },
        }

    # Live OOD & Recombination summary
    ood_p = OUT_DIR / "pr34_a__openvla_oft_live_ood122.json"
    rec_p = OUT_DIR / "pr34_a__openvla_oft_recomb30.json"
    if ood_p.exists():
        ood = json.loads(ood_p.read_text())
        can = [e["correct"] for e in ood["episodes"] if e["cond"] == "canonical"]
        par = [e["correct"] for e in ood["episodes"] if e["cond"] == "paraphrase"]
        out["live_ood122"] = {
            "summary": ood["summary"],
            "H_R34_3_oft_canon_vs_para": _mcnemar(can, par),
        }
    if rec_p.exists():
        rec = json.loads(rec_p.read_text())
        l4_7b_p = REPO / "results/revival/r33_b_rua_edge_control/study2_recomb__l4_rua_7b_tool_grounded.json"
        l4_7b = json.loads(l4_7b_p.read_text())
        m_oft = {(e["name"], e["start_idx"]): int(e["correct"]) for e in rec["episodes"]}
        m_l4 = {(e["name"], e["start_idx"]): int(bool(e["success"])) for e in l4_7b["episodes"]}
        ks = sorted(set(m_oft) & set(m_l4))
        out["live_recomb30"] = {
            "oft_k": rec["k"], "n": rec["n"], "oft_rate": rec["rate"],
            "H_R34_4_l4_7b_vs_oft_recomb": _mcnemar([m_l4[k] for k in ks], [m_oft[k] for k in ks]),
        }

    (OUT_DIR / "pr34_a_summary.json").write_text(json.dumps(out, indent=2))
    print("[PR34-A SUMMARY]", json.dumps(out, indent=2), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["oft_cognitive", "serve_oft", "client_live_ood", "summarize"])
    ap.add_argument("--port", type=int, default=18940)
    ap.add_argument("--max-epochs", type=int, default=10)
    ap.add_argument("--max-steps", type=int, default=300)
    args = ap.parse_args()
    if args.stage == "oft_cognitive":
        run_oft_cognitive(max_epochs=args.max_epochs)
    elif args.stage == "serve_oft":
        run_serve_oft(port=args.port)
    elif args.stage == "client_live_ood":
        run_client_live_ood(vla_port=args.port, max_steps=args.max_steps)
    elif args.stage == "summarize":
        run_summarize()


if __name__ == "__main__":
    main()
