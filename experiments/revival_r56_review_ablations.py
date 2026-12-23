#!/usr/bin/env python3
"""
R56 — Reviewer-Requested Targeted Ablations (Single Bounded GPU Job):
1. VF-Perceiver cached-feature ablations on exact R51 5-fold room-grouped CV:
   - Gated (Layer 8 + Layer 32, NO DINOv2-Large)
   - Gated (Layer 8 + Layer 32 + DINOv2-Large, NO z_zs residual)
2. LaWAM Layer-15 linear probe on REL-680 vs. untouched Qwen3-VL-2B Layer 15
   (5-fold image-grouped L2 logistic regression) to separate seam rotation from
   true representational drift.
3. Exact per-episode one-time inference latency (ms) & peak VRAM for VF-Perceiver
   (Qwen3.5-4B@512 + DINOv2-Large@448 + gated head) and Qwen3.5-9B text-only gate.
"""
import json
import math
import os
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageOps

REPO = Path("/nethome/ksingara3/flash/flawed-composition-vlas")
R51_DIR = REPO / "results" / "revival" / "r51_vf_perceiver_pretrain"
OUT_DIR = REPO / "results" / "revival" / "r56_review_ablations"
OUT_DIR.mkdir(parents=True, exist_ok=True)
HF_CACHE = Path("/nethome/ksingara3/flash/hf_cache/hub")

FRESH_DIR = REPO / "results" / "revival" / "r21_unmirrored_audit" / "fresh100_frames"
REL680_PATH = REPO / "results" / "revival" / "r21_unmirrored_audit" / "rel680_manifest.json"


def _roc_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    y = np.asarray(y_true, dtype=np.int64)
    s = np.asarray(y_score, dtype=np.float64)
    pos, neg = s[y == 1], s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    return float((np.sum(pos[:, None] > neg[None, :]) + 0.5 * np.sum(pos[:, None] == neg[None, :])) / (len(pos) * len(neg)))


def _resolve_snap(repo_id: str) -> Path:
    d = HF_CACHE / ("models--" + repo_id.replace("/", "--")) / "snapshots"
    snaps = sorted([p for p in d.iterdir() if p.is_dir()])
    return snaps[-1]


# ---------------------------------------------------------------------------
# 1. VF-Perceiver Ablations (no DINOv2, no z_zs) on exact R51 cached features
# ---------------------------------------------------------------------------
def run_perceiver_ablations() -> Dict[str, Any]:
    man = json.loads((R51_DIR / "pretrain_eval_manifest.json").read_text())
    qc = np.load(R51_DIR / "qwen35_4b_512_cache.npz")
    dc = np.load(R51_DIR / "dinov2_large_448_cache.npz")

    splits = ("pretrain", "libero_4suite", "fresh85", "crn_cal", "crn_test")
    all_items: List[Dict[str, Any]] = []
    sl: Dict[str, slice] = {}
    off = 0
    for sp in splits:
        n_sp = len(man[sp])
        sl[sp] = slice(off, off + n_sp)
        all_items.extend(man[sp])
        off += n_sp

    dino_map = {str(p): dc["feats"][i] for i, p in enumerate(dc["paths"])}
    X8_all = qc["f_l8"].astype(np.float32)
    X32_all = qc["f_l32"].astype(np.float32)
    XD_all = np.stack([dino_map[it["img_path"]] for it in all_items], axis=0).astype(np.float32)
    ZS_all = qc["z_zs"].astype(np.float32)

    y_pt = np.array([it["label"] for it in man["pretrain"]], dtype=np.int64)
    rm_pt = np.array([it["room_id"] for it in man["pretrain"]])
    uniq_rms = sorted(set(rm_pt.tolist()))
    fold_of_rm = {r: i % 5 for i, r in enumerate(uniq_rms)}
    folds_pt = np.array([fold_of_rm[r] for r in rm_pt], dtype=np.int64)

    y_s4 = np.array([it["label"] for it in man["libero_4suite"]], dtype=np.int64)
    suite_s4 = np.array([it["suite"] for it in man["libero_4suite"]])
    y_f85 = np.array([it["label"] for it in man["fresh85"]], dtype=np.int64)
    y_tst = np.array([it["label"] for it in man["crn_test"]], dtype=np.int64)

    class GatedAblationNet(nn.Module):
        def __init__(self, d_l8: int, d_l32: int, d_dino: int, use_dino: bool, use_zs: bool, d_hid: int = 256):
            super().__init__()
            self.use_dino = use_dino
            self.use_zs = use_zs
            self.enc_l8 = nn.Sequential(nn.LayerNorm(d_l8), nn.Linear(d_l8, d_hid), nn.GELU(), nn.Dropout(0.35))
            self.enc_l32 = nn.Sequential(nn.LayerNorm(d_l32), nn.Linear(d_l32, d_hid), nn.GELU(), nn.Dropout(0.35))
            n_streams = 3 if use_dino else 2
            if use_dino:
                self.enc_dino = nn.Sequential(nn.LayerNorm(d_dino), nn.Linear(d_dino, d_hid), nn.GELU(), nn.Dropout(0.35))
            self.gate = nn.Sequential(nn.Linear(d_hid * n_streams, 128), nn.GELU(), nn.Linear(128, n_streams))
            self.head = nn.Sequential(
                nn.LayerNorm(d_hid * (n_streams + 1)),
                nn.Linear(d_hid * (n_streams + 1), d_hid),
                nn.GELU(),
                nn.Dropout(0.30),
                nn.Linear(d_hid, 1),
            )
            self.zs_alpha = nn.Parameter(torch.tensor(0.25)) if use_zs else None

        def forward(self, x8: torch.Tensor, x32: torch.Tensor, xd: torch.Tensor, zs: torch.Tensor):
            e8 = self.enc_l8(x8)
            e32 = self.enc_l32(x32)
            if self.use_dino:
                ed = self.enc_dino(xd)
                cat = torch.cat([e8, e32, ed], dim=-1)
                g = torch.softmax(self.gate(cat), dim=-1)
                fused = g[:, 0:1] * e8 + g[:, 1:2] * e32 + g[:, 2:3] * ed
            else:
                cat = torch.cat([e8, e32], dim=-1)
                g = torch.softmax(self.gate(cat), dim=-1)
                fused = g[:, 0:1] * e8 + g[:, 1:2] * e32
            logit = self.head(torch.cat([fused, cat], dim=-1)).squeeze(-1)
            if self.use_zs and self.zs_alpha is not None:
                logit = logit + self.zs_alpha * zs
            return logit, g

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    results: Dict[str, Any] = {}

    for tag, use_dino, use_zs in (
        ("gated_full_recheck", True, True),
        ("gated_no_dino", False, True),
        ("gated_no_zs", True, False),
        ("gated_no_dino_no_zs", False, False),
    ):
        oof_logits = np.zeros(len(y_pt), dtype=np.float64)
        eval_logits = {sp: np.zeros(len(man[sp]), dtype=np.float64) for sp in splits[1:]}

        for fk in range(5):
            torch.manual_seed(5100 + fk)
            np.random.seed(5100 + fk)
            va = (folds_pt == fk)
            tr = ~va

            def _nf(arr):
                m = arr[tr].mean(axis=0, keepdims=True)
                s = np.where(arr[tr].std(axis=0, keepdims=True) < 1e-6, 1.0, arr[tr].std(axis=0, keepdims=True))
                return m, s

            m8, s8 = _nf(X8_all[sl["pretrain"]])
            m32, s32 = _nf(X32_all[sl["pretrain"]])
            md, sd = _nf(XD_all[sl["pretrain"]])
            mzs = float(ZS_all[sl["pretrain"]][tr].mean())
            szs = float(max(ZS_all[sl["pretrain"]][tr].std(), 1e-6))

            def _tx(x8, x32, xd, zs):
                return (
                    torch.tensor((x8 - m8) / s8, dtype=torch.float32, device=device),
                    torch.tensor((x32 - m32) / s32, dtype=torch.float32, device=device),
                    torch.tensor((xd - md) / sd, dtype=torch.float32, device=device),
                    torch.tensor((zs - mzs) / szs, dtype=torch.float32, device=device),
                )

            t8_tr, t32_tr, td_tr, tzs_tr = _tx(X8_all[sl["pretrain"]][tr], X32_all[sl["pretrain"]][tr], XD_all[sl["pretrain"]][tr], ZS_all[sl["pretrain"]][tr])
            ty_tr = torch.tensor(y_pt[tr], dtype=torch.float32, device=device)
            t8_va, t32_va, td_va, tzs_va = _tx(X8_all[sl["pretrain"]][va], X32_all[sl["pretrain"]][va], XD_all[sl["pretrain"]][va], ZS_all[sl["pretrain"]][va])

            net = GatedAblationNet(X8_all.shape[1], X32_all.shape[1], XD_all.shape[1], use_dino=use_dino, use_zs=use_zs, d_hid=256).to(device)
            opt = torch.optim.AdamW(net.parameters(), lr=3e-4, weight_decay=5e-2)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=80)

            best_va_auc, best_state = -1.0, None
            n_tr = len(ty_tr)
            for ep in range(80):
                net.train()
                perm = torch.randperm(n_tr, device=device)
                for b0 in range(0, n_tr, 64):
                    ii = perm[b0:b0 + 64]
                    logit, _ = net(
                        t8_tr[ii] + 0.08 * torch.randn_like(t8_tr[ii]),
                        t32_tr[ii] + 0.08 * torch.randn_like(t32_tr[ii]),
                        td_tr[ii] + 0.08 * torch.randn_like(td_tr[ii]),
                        tzs_tr[ii],
                    )
                    loss = F.binary_cross_entropy_with_logits(logit, ty_tr[ii])
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                    opt.step()
                sched.step()
                if (ep + 1) >= 10:
                    net.eval()
                    with torch.no_grad():
                        lv, _ = net(t8_va, t32_va, td_va, tzs_va)
                        va_auc = _roc_auc(y_pt[va], lv.cpu().numpy())
                    if va_auc > best_va_auc:
                        best_va_auc = va_auc
                        best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}

            net.load_state_dict(best_state)
            net.eval()
            with torch.no_grad():
                lv, _ = net(t8_va, t32_va, td_va, tzs_va)
                oof_logits[va] = lv.cpu().numpy()
                for sp in splits[1:]:
                    a8, a32, ad, azs = _tx(X8_all[sl[sp]], X32_all[sl[sp]], XD_all[sl[sp]], ZS_all[sl[sp]])
                    ls, _ = net(a8, a32, ad, azs)
                    eval_logits[sp] += ls.cpu().numpy() / 5.0

        # Per-suite 4-suite AUROC
        per_suite = {}
        for su in ("libero_spatial", "libero_object", "libero_goal", "libero_10"):
            m = (suite_s4 == su)
            per_suite[su] = round(_roc_auc(y_s4[m], eval_logits["libero_4suite"][m]), 4)

        results[tag] = {
            "cv_auroc": round(_roc_auc(y_pt, oof_logits), 4),
            "fresh85_auroc": round(_roc_auc(y_f85, eval_logits["fresh85"]), 4),
            "suite4_auroc": round(_roc_auc(y_s4, eval_logits["libero_4suite"]), 4),
            "suite4_per_suite": per_suite,
            "crn_test_auroc": round(_roc_auc(y_tst, eval_logits["crn_test"]), 4),
        }
        print(f"[R56 Perceiver {tag:22s}] CV={results[tag]['cv_auroc']:.4f} F85={results[tag]['fresh85_auroc']:.4f} 4S={results[tag]['suite4_auroc']:.4f} CRN={results[tag]['crn_test_auroc']:.4f} suites={per_suite}", flush=True)

    return results


# ---------------------------------------------------------------------------
# 2. LaWAM Layer-15 Linear Probe on REL-680 vs Base Qwen3-VL-2B Layer 15
# ---------------------------------------------------------------------------
def run_lawam_l15_probe() -> Dict[str, Any]:
    from transformers import AutoModelForImageTextToText, AutoProcessor

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"

    manifest = json.loads(REL680_PATH.read_text())
    items = manifest["items"] if isinstance(manifest, dict) and "items" in manifest else manifest
    y = np.array([int(it["label"]) for it in items], dtype=np.int64)
    groups = np.array([it["img_file"] for it in items])

    qwen3vl_snap = str(_resolve_snap("Qwen/Qwen3-VL-2B-Instruct"))
    lawam_snap = _resolve_snap("jialei02/lawam_libero_sft_release")
    proc = AutoProcessor.from_pretrained(qwen3vl_snap, local_files_only=True)

    def extract_l15(model, tag: str) -> np.ndarray:
        img_cache: Dict[str, Image.Image] = {}
        feats = []
        t0 = time.time()
        for idx, it in enumerate(items):
            fn = it["img_file"]
            if fn not in img_cache:
                img_cache[fn] = ImageOps.mirror(Image.open(FRESH_DIR / fn).convert("RGB")).resize((224, 224), Image.BICUBIC)
            img = img_cache[fn]
            msgs = [{"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": it["question"]}]}]
            try:
                text = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
            except TypeError:
                text = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            inputs = proc(text=[text], images=[img], return_tensors="pt").to("cuda")
            with torch.inference_mode():
                out = model(**inputs, output_hidden_states=True, use_cache=False)
                # hidden_states[16] is output of Layer 15 (0-indexed: embedding=0, L0=1 ... L15=16)
                h = out.hidden_states[16][0].float()
                vec = torch.cat([h[-1], h.mean(dim=0)], dim=-1).cpu().numpy()
            feats.append(vec)
            if (idx + 1) % 200 == 0:
                print(f"  [L15 {tag}] {idx+1}/{len(items)} ({time.time()-t0:.1f}s)", flush=True)
        return np.stack(feats, axis=0)

    def cv_probe(X: np.ndarray, tag: str) -> Dict[str, Any]:
        # Pure PyTorch 5-fold image-grouped L2 logistic regression (zero sklearn dependency)
        uniq_g = sorted(set(groups.tolist()))
        g2f = {g: i % 5 for i, g in enumerate(uniq_g)}
        f_arr = np.array([g2f[g] for g in groups], dtype=np.int64)
        best = None
        for wd in (1e-1, 1.0, 10.0, 100.0):
            oof = np.zeros(len(y), dtype=np.float64)
            for fk in range(5):
                va = (f_arr == fk)
                tr = ~va
                mu = X[tr].mean(axis=0, keepdims=True)
                sd = np.where(X[tr].std(axis=0, keepdims=True) < 1e-6, 1.0, X[tr].std(axis=0, keepdims=True))
                Xt = torch.tensor((X[tr] - mu) / sd, dtype=torch.float32, device="cuda")
                yt = torch.tensor(y[tr], dtype=torch.float32, device="cuda")
                Xv = torch.tensor((X[va] - mu) / sd, dtype=torch.float32, device="cuda")
                lin = nn.Linear(X.shape[1], 1).to("cuda")
                opt = torch.optim.LBFGS(lin.parameters(), lr=0.5, max_iter=60)
                def closure():
                    opt.zero_grad()
                    loss = F.binary_cross_entropy_with_logits(lin(Xt).squeeze(-1), yt) + 0.5 * wd / len(yt) * (lin.weight ** 2).sum()
                    loss.backward()
                    return loss
                opt.step(closure)
                with torch.no_grad():
                    oof[va] = lin(Xv).squeeze(-1).cpu().numpy()
            acc = float(np.mean((oof >= 0.0) == y))
            auc = _roc_auc(y, oof)
            cand = {"wd": wd, "acc": round(acc, 4), "auroc": round(auc, 4)}
            if best is None or cand["auroc"] > best["auroc"]:
                best = cand
        print(f"[R56 LaWAM L15 Probe {tag:22s}] best={best}", flush=True)
        return best

    model = AutoModelForImageTextToText.from_pretrained(qwen3vl_snap, torch_dtype=torch.bfloat16, local_files_only=True).to("cuda").eval()
    X_base = extract_l15(model, "qwen3_vl_2b_base")
    base_probe = cv_probe(X_base, "qwen3_vl_2b_base")

    # Graft LaWAM weights onto Layers 0..15 + visual + merger
    ckpt = torch.load(lawam_snap / "final_model" / "pytorch_model.pt", map_location="cpu", weights_only=False)
    sd = model.state_dict()
    for k, v in ckpt.items():
        if k.startswith("policy_backend.vlm."):
            sk = k[len("policy_backend.vlm."):]
            if sk in sd and tuple(sd[sk].shape) == tuple(v.shape):
                sd[sk] = v.to(dtype=sd[sk].dtype, device=sd[sk].device)
    model.load_state_dict(sd, strict=True)

    X_lawam = extract_l15(model, "lawam_l0_15")
    lawam_probe = cv_probe(X_lawam, "lawam_l0_15")

    del model
    torch.cuda.empty_cache()
    return {"base_l15_probe": base_probe, "lawam_l15_probe": lawam_probe}


# ---------------------------------------------------------------------------
# 3. Exact One-Time Per-Episode Latency & Peak VRAM for VF-Perceiver + S2
# ---------------------------------------------------------------------------
def run_latency_profile() -> Dict[str, Any]:
    from transformers import AutoModel, AutoModelForImageTextToText, AutoProcessor

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"

    out: Dict[str, Any] = {}
    sample_img = Image.new("RGB", (512, 512), color=(128, 128, 128))
    man = json.loads((R51_DIR / "pretrain_eval_manifest.json").read_text())
    if man.get("libero_4suite"):
        p0 = Path(man["libero_4suite"][0]["img_path"])
        if p0.exists():
            sample_img = Image.open(p0).convert("RGB").resize((512, 512), Image.LANCZOS)

    # A. DINOv2-Large@448 (via HF AutoModel or timm)
    torch.cuda.reset_peak_memory_stats()
    try:
        dino_snap = str(_resolve_snap("facebook/dinov2-large"))
        dino = AutoModel.from_pretrained(dino_snap, torch_dtype=torch.bfloat16, local_files_only=True).to("cuda").eval()
        x_d = torch.randn(1, 3, 448, 448, device="cuda", dtype=torch.bfloat16)
        with torch.inference_mode():
            for _ in range(3):
                _ = dino(pixel_values=x_d)
            torch.cuda.synchronize()
            ts = []
            for _ in range(10):
                t0 = time.perf_counter()
                _ = dino(pixel_values=x_d)
                torch.cuda.synchronize()
                ts.append((time.perf_counter() - t0) * 1000.0)
        out["dinov2_large_448"] = {
            "median_ms": round(float(np.median(ts)), 1),
            "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
        }
        del dino, x_d
    except Exception as exc:
        out["dinov2_large_448"] = {"error": str(exc)}
    torch.cuda.empty_cache()

    # B. Qwen3.5-4B@512 (VF-Perceiver single forward pass)
    q4_snap = str(_resolve_snap("Qwen/Qwen3.5-4B"))
    torch.cuda.reset_peak_memory_stats()
    proc4 = AutoProcessor.from_pretrained(q4_snap, local_files_only=True)
    m4 = AutoModelForImageTextToText.from_pretrained(q4_snap, torch_dtype=torch.bfloat16, local_files_only=True).to("cuda").eval()
    msgs = [{"role": "user", "content": [{"type": "image", "image": sample_img}, {"type": "text", "text": "Look closely at the tabletop workspace image. Is the black bowl currently visible in the scene? Answer strictly Yes or No."}]}]
    cstr = proc4.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    inp4 = proc4(text=[cstr], images=[sample_img], return_tensors="pt").to("cuda")
    with torch.inference_mode():
        for _ in range(2):
            _ = m4(**inp4, output_hidden_states=True, use_cache=False)
        torch.cuda.synchronize()
        ts = []
        for _ in range(8):
            t0 = time.perf_counter()
            _ = m4(**inp4, output_hidden_states=True, use_cache=False)
            torch.cuda.synchronize()
            ts.append((time.perf_counter() - t0) * 1000.0)
    out["qwen35_4b_512_vf"] = {
        "median_ms": round(float(np.median(ts)), 1),
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
    }
    del m4, proc4, inp4
    torch.cuda.empty_cache()

    # C. Qwen3.5-9B text-only System 2 gate (~24 output tokens JSON)
    q9_snap = str(_resolve_snap("Qwen/Qwen3.5-9B"))
    torch.cuda.reset_peak_memory_stats()
    proc9 = AutoProcessor.from_pretrained(q9_snap, local_files_only=True)
    m9 = AutoModelForImageTextToText.from_pretrained(q9_snap, torch_dtype=torch.bfloat16, local_files_only=True).to("cuda").eval()
    prompt_s2 = (
        "System: You are System 2, the frozen high-level cognitive planner of a Visually-Factored Robot-Use Agent (VF-RUA). "
        "Respond strictly with one JSON object: {\"action\": \"EXECUTE\" or \"HALT\", \"canonical_instruction\": \"<exact skill or empty>\"}.\n"
        "User request: pick up the black bowl between the plate and the ramekin and place it on the plate | "
        "Typed perception envelope: target_presence_prob: 0.9120, threshold_tau: 0.5000 | "
        "Available canonical skills: [pick up the black bowl between the plate and the ramekin and place it on the plate]"
    )
    msgs9 = [{"role": "user", "content": [{"type": "text", "text": prompt_s2}]}]
    cstr9 = proc9.apply_chat_template(msgs9, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    inp9 = proc9(text=[cstr9], return_tensors="pt").to("cuda")
    with torch.inference_mode():
        for _ in range(2):
            _ = m9.generate(**inp9, max_new_tokens=36, do_sample=False)
        torch.cuda.synchronize()
        ts = []
        for _ in range(6):
            t0 = time.perf_counter()
            gen = m9.generate(**inp9, max_new_tokens=36, do_sample=False)
            torch.cuda.synchronize()
            ts.append((time.perf_counter() - t0) * 1000.0)
    out["qwen35_9b_text_s2"] = {
        "median_ms": round(float(np.median(ts)), 1),
        "gen_tokens": int(gen.shape[1] - inp9["input_ids"].shape[1]),
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
    }
    del m9, proc9, inp9
    torch.cuda.empty_cache()

    print("[R56 Latency]", json.dumps(out, indent=2), flush=True)
    return out


def main() -> None:
    t0 = time.time()
    summary: Dict[str, Any] = {}
    summary["perceiver_ablations"] = run_perceiver_ablations()
    summary["lawam_l15_probe"] = run_lawam_l15_probe()
    summary["latency_profile"] = run_latency_profile()
    summary["wall_sec"] = round(time.time() - t0, 1)
    out_p = OUT_DIR / "r56_summary.json"
    out_p.write_text(json.dumps(summary, indent=2))
    print(f"[R56 DONE] Saved -> {out_p} in {summary['wall_sec']}s", flush=True)


if __name__ == "__main__":
    main()
