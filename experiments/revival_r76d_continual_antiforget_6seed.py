#!/usr/bin/env python3
"""
PR76-D — Schedule-Matched Continual Skill Memory WITH Real Anti-Forgetting Baselines
(25% Base-Demo Anchor Replay + O-LoRA Orthogonal Subspace Regularization), 8 Base Tasks
(2^8 exact task-level power), and Non-Trivial Paraphrased Live Routing (Zero String Lookup).

Directly resolves Round 58 B9 and M6:
  1. Keeps 100% matched constant LR (1e-4), unified rsLoRA scaling sqrt(8/r), identical [TASK_X]
     prefix & wrist masking, and bit-identical 20,496,384 trainable parameters across ALL 4 arms:
       - `isolated_r8_matched`:            12 x r8 isolated adapters, 3,000 steps, 0% base replay
       - `joint_3x_r96_basereplay25`:      1 x r96 shared, 9,000 steps (3x), WITH 25% base-demo replay!
       - `seq_olora_3x_r96_basereplay25`:  1 x r96 shared, 9,000 steps sequential (3x), WITH O-LoRA
                                           orthogonal subspace penalty + 50% prior-new + 25% base replay!
       - `joint_3x_r96_noreplay`:          1 x r96 shared, 9,000 steps (3x), 0% base replay (floor)
  2. Doubles base retention benchmark from 4 -> 8 LIBERO-Goal tasks (`[0, 1, 2, 3, 4, 5, 6, 7]`)
     so exact task-level sign-flip has 2^8 = 256 permutations (min p = 0.0078 instead of 0.125!).
  3. Evaluates live frozen Qwen2.5-VL-7B routing on NATURAL PARAPHRASED user requests sharing ZERO
     exact strings with the 20-skill menu (8 base + 12 new), eliminating trivial exact-string lookup!
  4. Trains 6 BRAND-NEW seeds `{301, 302, 303, 304, 305, 306}` evaluated on brand-new starts `[14, 15]`.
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
    SAME_ROOM_12_TASKS,
    format_taskid_prompt,
    rslora_scale,
)
from revival_r39_c_unified_hybrid_l4 import _quat2axisangle

OUT_DIR = REPO / "results" / "revival" / "r76_audit" / "continual_antiforget_6seed"
OUT_DIR.mkdir(parents=True, exist_ok=True)

SEEDS_76D = (301, 302, 303, 304, 305, 306)
ARMS_76D = (
    "isolated_r8_matched",
    "joint_3x_r96_basereplay25",
    "seq_olora_3x_r96_basereplay25",
    "joint_3x_r96_noreplay",
)
EXPECTED_PARAMS = 20_496_384
ALL_12_TASKS = tuple(int(t) for t in SAME_ROOM_12_TASKS)
BASE_GOAL_8_TASKS = (0, 1, 2, 3, 4, 5, 6, 7)
VIRGIN_INITS = (14, 15)
BASE_INITS = (14, 15)
MAX_STEPS = 300

# Natural everyday paraphrases (ZERO exact match to canonical menu strings!) for non-trivial live routing!
PARAPHRASE_BY_TASK: Dict[tuple, str] = {
    # 8 Base LIBERO-Goal tasks
    ("libero_goal", 0): "slide open the center cabinet drawer",
    ("libero_goal", 1): "set the ceramic bowl onto the burner",
    ("libero_goal", 2): "lift the bottle of wine onto the cabinet top",
    ("libero_goal", 3): "open up the upper drawer and place the bowl in it",
    ("libero_goal", 4): "set the ceramic bowl onto the top surface of the cabinet",
    ("libero_goal", 5): "shove the dish toward the front edge of the stove",
    ("libero_goal", 6): "drop the cream cheese brick inside the bowl",
    ("libero_goal", 7): "activate the kitchen stove knob",
    # 12 New LIBERO-90 shared-room skills
    ("libero_90", 55): "grab the soup can and set it inside the serving tray",
    ("libero_90", 24): "stow the dark bowl inside the lowest cabinet drawer",
    ("libero_90", 69): "move the chocolate dessert box to the left side of the dish",
    ("libero_90", 56): "lift the stick of butter and place it onto the tray",
    ("libero_90", 25): "set the dark bowl up on the top of the cabinet",
    ("libero_90", 70): "move the chocolate dessert box to the right side of the dish",
    ("libero_90", 57): "grab the cream cheese package and put it into the tray",
    ("libero_90", 26): "stash the wine bottle inside the bottom cabinet drawer",
    ("libero_90", 71): "set the crimson coffee cup onto the dinner plate",
    ("libero_90", 59): "take the jar of tomato sauce and place it on the tray",
    ("libero_90", 27): "rest the bottle of wine onto the wooden wine holder",
    ("libero_90", 72): "set the plain white coffee cup onto the dinner plate",
}


def script_sha256() -> str:
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def ckpt_path_for(arm: str, seed: int, out_dir: Path = OUT_DIR) -> Path:
    assert arm in ARMS_76D, f"Unknown arm {arm}"
    return out_dir / f"ckpts_s{seed}" / f"{arm}.pt"


def _det_seed(tid: int, init_idx: int, seed: int, suite: str) -> int:
    h = hashlib.sha256(f"pr76d:{suite}:{tid}:{init_idx}:{seed}".encode()).hexdigest()
    return int(h[:7], 16)


def _build_skill_menu_20() -> List[Dict[str, Any]]:
    from libero.libero import benchmark
    bd = benchmark.get_benchmark_dict()
    bgoal = bd["libero_goal"]()
    b90 = bd["libero_90"]()
    letters = "ABCDEFGHIJKLMNOPQRST"
    menu: List[Dict[str, Any]] = []
    idx = 0
    for tid in BASE_GOAL_8_TASKS:
        menu.append({
            "letter": letters[idx], "suite": "libero_goal", "task_id": int(tid),
            "adapter_key": None, "prompt": bgoal.get_task(tid).language,
            "paraphrase": PARAPHRASE_BY_TASK[("libero_goal", tid)],
        })
        idx += 1
    for tid in ALL_12_TASKS:
        menu.append({
            "letter": letters[idx], "suite": "libero_90", "task_id": int(tid),
            "adapter_key": f"l90_{tid}", "prompt": b90.get_task(tid).language,
            "paraphrase": PARAPHRASE_BY_TASK[("libero_90", tid)],
        })
        idx += 1
    return menu


def run_train_seed(seed: int, smoke: bool = False) -> None:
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
    out_dir = Path("/tmp/pr76d_smoke") if smoke else OUT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    menu = _build_skill_menu_20()
    letter_by_task = {(s["suite"], s["task_id"]): s["letter"] for s in menu}
    tasks_use = ALL_12_TASKS[:2] if smoke else ALL_12_TASKS
    arms_use = ARMS_76D if not smoke else ("isolated_r8_matched", "seq_olora_3x_r96_basereplay25")

    for arm in arms_use:
        ckpt_p = ckpt_path_for(arm, seed, out_dir=out_dir)
        ckpt_p.parent.mkdir(parents=True, exist_ok=True)
        if (not smoke) and ckpt_p.exists():
            print(f"[PR76-D TRAIN] Skip existing {ckpt_p}", flush=True)
            continue

        t0 = time.time()
        bk = load_backbone("smolvla", device="cuda")
        norm = D.Norm.for_backbone(bk)
        demos90 = D.Demos90()

        is_isolated = (arm == "isolated_r8_matched")
        is_olora = (arm == "seq_olora_3x_r96_basereplay25")
        use_base_replay = arm in ("joint_3x_r96_basereplay25", "seq_olora_3x_r96_basereplay25")
        rank = 8 if is_isolated else 96
        scale = rslora_scale(rank)
        lora_rung = "rung3_structured" if is_isolated else "rung1_shared"
        lr = 1e-4
        batch = 16

        # Load base-demo anchor bank for shared anti-forgetting baselines (25% base replay)
        anchor_bank, anchor_A = None, None
        if use_base_replay:
            a_obs, a_chunks = load_anchor_data(bk, norm, n_frames=96, seed=seed)
            anchor_bank = AD.LazyPrefixBank(bk, a_obs)
            anchor_A = torch.as_tensor(a_chunks, dtype=torch.float32, device=bk.device)

        task_bundles = []
        task_text_to_key = {}
        for tid in tasks_use:
            obs_l, chunks_f, held_a, txt = load_l90_task_data(
                bk, norm, demos90, tid, k_demos=5, stride=2, augment_jitter=True, seed=seed,
            )
            letter = letter_by_task[("libero_90", tid)]
            key = f"l90_{tid}"
            task_text_to_key[txt.strip().lower()] = key
            pref_txt = format_taskid_prompt(letter, txt)
            obs_l = [{**o, "prompt": pref_txt} for o in obs_l]
            task_bundles.append((tid, letter, key, txt, obs_l, chunks_f, held_a))

        state, banks = inject_rung_lora(bk, "smolvla", lora_rung)
        rng = np.random.default_rng(seed)
        gen = torch.Generator(device="cpu").manual_seed(seed)
        torch.manual_seed(seed)

        def _base_anchor_loss(on_ctx) -> Any:
            jr = rng.integers(0, anchor_bank.n, size=min(batch, anchor_bank.n))
            rpre = anchor_bank.take(jr)
            ra = anchor_A[jr]
            tr, er = AD._flow_batch(len(jr), bk.H, bk.A, gen, bk.device)
            xr = tr[:, None, None] * er + (1.0 - tr[:, None, None]) * ra
            ur = (er - ra).reshape(len(jr), -1)
            with on_ctx():
                vr = bk.v_full(xr, tr, rpre)
            return AD.flow_loss(bk, vr, ur, xr, tr)

        losses: List[float] = []
        if arm in ("joint_3x_r96_basereplay25", "joint_3x_r96_noreplay"):
            total_steps = 20 if smoke else 9000
            task_banks = [
                (tid, letter, AD.LazyPrefixBank(bk, obs_l), torch.as_tensor(chunks_f, dtype=torch.float32, device=bk.device), held_a)
                for tid, letter, _key, _txt, obs_l, chunks_f, held_a in task_bundles
            ]
            shared_params = add_node(banks, "shared", rank=rank)
            total_trainable = sum(p.numel() for p in shared_params)
            if not smoke:
                assert total_trainable == EXPECTED_PARAMS, f"Param mismatch: {total_trainable}"
            opt = torch.optim.AdamW(shared_params, lr=lr, weight_decay=1e-4)
            on = keys_on(state, {"shared": scale})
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
                    loss_new = AD.flow_loss(bk, v, u, xt, t_f)
                    if use_base_replay and anchor_bank is not None:
                        loss_anc = _base_anchor_loss(on)
                        loss = 0.75 * loss_new + 0.25 * loss_anc
                    else:
                        loss = loss_new
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(shared_params, 1.0)
                opt.step()
                losses.append(float(loss.detach()))
            keys_saved = ["shared"]
            steps_meta = total_steps
        else:
            steps_per_task = 10 if smoke else (250 if is_isolated else 750)
            keys_saved = [b[2] for b in task_bundles] if is_isolated else ["shared"]
            total_trainable = 0
            if not is_isolated:
                shared_params = add_node(banks, "shared", rank=rank)
                total_trainable = sum(p.numel() for p in shared_params)
                opt_shared = torch.optim.AdamW(shared_params, lr=lr, weight_decay=1e-4)

            # For O-LoRA: store frozen snapshots of previous task LoRA A-subspaces (normalized)
            prev_A_snaps: List[List[Any]] = []
            prior_task_banks = []
            olora_lam = 0.05

            for _t_idx, (tid, letter, key, _txt, obs_l, chunks_f, held_a) in enumerate(task_bundles):
                bank = AD.LazyPrefixBank(bk, obs_l)
                A_t = torch.as_tensor(chunks_f, dtype=torch.float32, device=bk.device)
                if is_isolated:
                    params = add_node(banks, key, rank=rank)
                    total_trainable += sum(p.numel() for p in params)
                    opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
                    on = keys_on(state, {key: scale})
                else:
                    params = shared_params
                    opt = opt_shared
                    on = keys_on(state, {"shared": scale})
                    # Identify LoRA down-projection (A) matrices for O-LoRA orthogonality penalty
                    cur_A_mats = [p for p in shared_params if p.ndim == 2 and p.shape[0] == rank]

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

                        if is_olora:
                            loss_total = loss_cur
                            if prior_task_banks:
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
                                loss_total = 0.5 * (loss_cur + loss_prior)
                            if use_base_replay and anchor_bank is not None:
                                loss_anc = _base_anchor_loss(on)
                                loss_total = 0.75 * loss_total + 0.25 * loss_anc
                            if prev_A_snaps:
                                # O-LoRA orthogonal subspace penalty against frozen prior A snapshots
                                orth_pen = torch.tensor(0.0, device=bk.device, dtype=torch.float32)
                                for snap_list in prev_A_snaps:
                                    for p_cur, p_old in zip(cur_A_mats, snap_list):
                                        gram = torch.matmul(p_cur.float(), p_old.T)
                                        orth_pen = orth_pen + (gram.pow(2).mean())
                                loss_total = loss_total + olora_lam * (orth_pen / max(len(prev_A_snaps) * len(cur_A_mats), 1))
                            loss = loss_total
                        else:
                            loss = loss_cur

                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(params, 1.0)
                    opt.step()
                    losses.append(float(loss.detach()))

                if is_olora:
                    prior_task_banks.append((bank, A_t, held_a))
                    prev_A_snaps.append([p.detach().float().clone() for p in cur_A_mats])

            if not smoke:
                assert total_trainable == EXPECTED_PARAMS, f"Param mismatch: {total_trainable}"
            steps_meta = steps_per_task * len(task_bundles)

        meta = {
            "arm": arm, "rung": lora_rung, "k": 5, "rank": rank, "lora_scale": scale,
            "lr_schedule": "constant", "anchor_replay_frac": 0.25 if use_base_replay else 0.0,
            "olora_lam": 0.05 if is_olora else 0.0, "use_taskid_prefix": True,
            "apply_i1_train": True, "total_steps": int(steps_meta), "lr": lr, "seed": int(seed),
            "tasks": list(tasks_use), "task_text_to_key": task_text_to_key,
            "total_trainable_params": int(total_trainable),
            "script_sha256": script_sha256(), "elapsed_sec": round(time.time() - t0, 1),
        }
        tmp_ckpt = ckpt_p.with_suffix(f".{os.getpid()}.tmp")
        save_banks(banks, keys_saved, str(tmp_ckpt), meta)
        os.replace(tmp_ckpt, ckpt_p)
        print(f"[PR76-D TRAIN DONE] {arm} s{seed} steps={steps_meta} dt={meta['elapsed_sec']}s", flush=True)
        del bk
        torch.cuda.empty_cache()


def dump_virgin_frames(smoke: bool = False) -> None:
    out_dir = Path("/tmp/pr76d_smoke") if smoke else OUT_DIR
    mf = out_dir / "virgin_frames_manifest.json"
    if (not smoke) and mf.exists():
        return
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv

    fdir = out_dir / "frames"
    fdir.mkdir(parents=True, exist_ok=True)
    bd = benchmark.get_benchmark_dict()
    b90 = bd["libero_90"]()
    bgoal = bd["libero_goal"]()
    bddl_root = Path(get_libero_path("bddl_files"))
    menu = _build_skill_menu_20()
    by_st = {(s["suite"], s["task_id"]): s for s in menu}

    t12 = ALL_12_TASKS[:1] if smoke else ALL_12_TASKS
    b8 = BASE_GOAL_8_TASKS[:1] if smoke else BASE_GOAL_8_TASKS
    inits_use = VIRGIN_INITS[:1] if smoke else VIRGIN_INITS
    items = []

    for suite_name, bobj, tids in (("libero_90", b90, t12), ("libero_goal", bgoal, b8)):
        for tid in tids:
            task = bobj.get_task(tid)
            s_info = by_st[(suite_name, tid)]
            bp = bddl_root / task.problem_folder / task.bddl_file
            inits = bobj.get_task_init_states(tid)
            env = OffScreenRenderEnv(bddl_file_name=str(bp), camera_heights=256, camera_widths=256)
            try:
                for ii in inits_use:
                    ek = f"{'t' if suite_name == 'libero_90' else 'g'}{tid}_i{ii}"
                    fp = fdir / f"{ek}.png"
                    if smoke or not fp.exists():
                        env.seed(0); env.reset()
                        obs = env.set_init_state(inits[ii])
                        for _ in range(10):
                            obs, _, _, _ = env.step([0.0] * 6 + [-1.0])
                        Image.fromarray(np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])).save(fp)
                    items.append({
                        "ek": ek, "suite": suite_name, "task_id": int(tid), "init_idx": int(ii),
                        "gt_letter": s_info["letter"], "prompt": task.language,
                        "paraphrase": s_info["paraphrase"], "img_path": str(fp),
                    })
            finally:
                env.close()
    mf.write_text(json.dumps({"menu": menu, "items": items}, indent=2))
    print(f"[PR76-D] Dumped {len(items)} virgin frames (12 new + 8 base).", flush=True)


def run_paraphrased_live_router(smoke: bool = False) -> None:
    """NON-TRIVIAL live routing: frozen Qwen3.5-9B routes NATURAL PARAPHRASED user requests
    (ZERO exact string match to the 20-skill canonical menu!)."""
    out_dir = Path("/tmp/pr76d_smoke") if smoke else OUT_DIR
    rf = out_dir / "live_router_paraphrase_qwen35_9b.json"
    if (not smoke) and rf.exists():
        print(f"[PR76-D ROUTER] Skip existing {rf}", flush=True)
        return
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor
    from revival_r60_unified_foveated_and_s2 import _resolve_snap

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    md = json.loads((out_dir / "virgin_frames_manifest.json").read_text())
    menu, frames_meta = md["menu"], md["items"]

    snap = _resolve_snap("Qwen/Qwen3.5-9B")
    proc = AutoProcessor.from_pretrained(str(snap), local_files_only=True)
    model = AutoModelForImageTextToText.from_pretrained(
        str(snap), dtype=torch.bfloat16, device_map="auto", local_files_only=True,
    ).eval()

    menu_lines = "\n".join(f"  {s['letter']}. {s['prompt']}" for s in menu)
    sys_router = (
        "You are a robot skill router. The user speaks in everyday phrasing that does not match "
        "menu wording verbatim. Match the user's request to the SINGLE best canonical skill letter "
        "(A-T) from the menu, verifying the target object is visible in the scene. "
        "Respond strictly with ONE capital letter A-T (or U if impossible)."
    )

    out: Dict[str, Any] = {}
    for it in frames_meta:
        im = Image.open(it["img_path"]).convert("RGB")
        up = f"Skills:\n{menu_lines}\n  U. HALT\nUser request: \"{it['paraphrase']}\"\nOutput ONLY one letter (A-U):"
        msgs = [
            {"role": "system", "content": sys_router},
            {"role": "user", "content": [{"type": "image", "image": im}, {"type": "text", "text": up}]},
        ]
        txt = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        inp = proc(text=[txt], images=[im], return_tensors="pt", padding=True).to(model.device)
        with torch.inference_mode():
            gen = model.generate(**inp, max_new_tokens=6, do_sample=False)
        raw = proc.batch_decode(gen[:, inp["input_ids"].shape[1]:], skip_special_tokens=True)[0].strip()
        pred = next((ch for ch in raw.upper() if ch in "ABCDEFGHIJKLMNOPQRSTU"), "U")
        out[it["ek"]] = {
            "suite": it["suite"], "task_id": it["task_id"], "init_idx": it["init_idx"],
            "paraphrase": it["paraphrase"], "canon": it["prompt"],
            "gt_letter": it["gt_letter"], "pred_letter": pred,
            "routed_ok": (pred == it["gt_letter"]), "raw": raw,
        }
    rf.write_text(json.dumps(out, indent=2))
    n_s12 = [v for v in out.values() if v["suite"] == "libero_90"]
    n_b8 = [v for v in out.values() if v["suite"] == "libero_goal"]
    print(
        f"[PR76-D PARAPHRASE ROUTER] same12={sum(x['routed_ok'] for x in n_s12)}/{len(n_s12)}, "
        f"base8={sum(x['routed_ok'] for x in n_b8)}/{len(n_b8)}",
        flush=True,
    )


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

    class PR76DHooks:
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

    policy = GuidedPolicy(bk, PR76DHooks())
    warm(policy)
    print(f"[PR76-D SERVE] {arm} s{seed} on 127.0.0.1:{port}", flush=True)
    serve(policy, host="127.0.0.1", port=port)


def run_eval_seed(seed: int, port_iso: int, port_jr: int, port_ol: int, port_jn: int) -> None:
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv
    from openpi_client import image_tools
    from openpi_client import websocket_client_policy as wcp

    out_p = OUT_DIR / f"eval_antiforget_s{seed}.json"
    md = json.loads((OUT_DIR / "virgin_frames_manifest.json").read_text())
    menu = md["menu"]
    by_letter = {s["letter"]: s for s in menu}
    by_st = {(s["suite"], s["task_id"]): s for s in menu}
    router_db = json.loads((OUT_DIR / "live_router_paraphrase_qwen35_9b.json").read_text())

    saved = json.loads(out_p.read_text()) if out_p.exists() else {
        "seed": seed, "hostname": socket.gethostname(), "script_sha256": script_sha256(),
        "isolated_base_invariance_by_construction": True, "paraphrased_live_routing": True,
        "arms": {},
    }
    ports = {
        "isolated_r8_matched": port_iso,
        "joint_3x_r96_basereplay25": port_jr,
        "seq_olora_3x_r96_basereplay25": port_ol,
        "joint_3x_r96_noreplay": port_jn,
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
        done, succ = False, False
        for step_i in range(MAX_STEPS):
            if not plan:
                img = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])
                wimg = np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1])
                img = image_tools.convert_to_uint8(image_tools.resize_with_pad(img, 224, 224))
                wimg = image_tools.convert_to_uint8(image_tools.resize_with_pad(wimg, 224, 224))
                st = np.concatenate([
                    obs["robot0_eef_pos"],
                    _quat2axisangle(obs["robot0_eef_quat"]),
                    obs["robot0_gripper_qpos"],
                ]).astype(np.float32)
                req = {
                    "observation/image": img,
                    "observation/wrist_image": wimg,
                    "observation/state": st,
                    "prompt": prompt_send,
                    "adapter_key": akey_send,
                    "apply_i1": apply_i1,
                    "seed": int(seed_base + step_i),
                }
                if step_i == 0:
                    cli.reset({"adapter_key": akey_send, "apply_i1": apply_i1})
                out_a = np.asarray(cli.infer(req)["actions"], dtype=np.float32)
                plan = list(out_a[:5])
            a = np.asarray(plan.pop(0), dtype=np.float64)
            obs, _r, done, _info = env.step(a)
            max_disp = max(max_disp, float(np.linalg.norm(np.asarray(obs["robot0_eef_pos"], dtype=np.float64) - eef0)))
            if bool(env.check_success()):
                succ = True
                break
            if done:
                break
        return {"success": bool(succ), "max_disp_cm": round(max_disp * 100.0, 2)}

    for arm in ARMS_76D:
        if arm in saved["arms"] and len(saved["arms"][arm].get("base8_live", {})) == len(BASE_GOAL_8_TASKS) * len(BASE_INITS):
            continue
        arm_res = {"new12_oracle": {}, "new12_live": {}, "base8_live": {}}

        for suite_name, bobj, tids, inits_use in (
            ("libero_90", b90, ALL_12_TASKS, VIRGIN_INITS),
            ("libero_goal", bgoal, BASE_GOAL_8_TASKS, BASE_INITS),
        ):
            for tid in tids:
                task = bobj.get_task(tid)
                s_gt = by_st[(suite_name, tid)]
                bp = bddl_root / task.problem_folder / task.bddl_file
                inits = bobj.get_task_init_states(tid)
                env = OffScreenRenderEnv(bddl_file_name=str(bp), camera_heights=256, camera_widths=256)
                try:
                    for ii in inits_use:
                        ek = f"{'t' if suite_name == 'libero_90' else 'g'}{tid}_i{ii}"
                        rt = router_db[ek]
                        pred_l = rt["pred_letter"]
                        s_pred = by_letter.get(pred_l)

                        if suite_name == "libero_90":
                            # 1. Oracle routed
                            env.seed(0); env.reset(); obs = env.set_init_state(inits[ii])
                            for _ in range(10):
                                obs, _, _, _ = env.step([0.0] * 6 + [-1.0])
                            p_orc = format_taskid_prompt(s_gt["letter"], s_gt["prompt"])
                            ak_orc = s_gt["adapter_key"] or "NONE"
                            r_orc = _run_ep(env, obs, arm, p_orc, ak_orc, True, _det_seed(tid, ii, seed, "orc"))
                            arm_res["new12_oracle"][ek] = r_orc

                            # 2. Paraphrased live routed
                            if s_pred is None:
                                arm_res["new12_live"][ek] = {"success": False, "halted": True, "routed_ok": False}
                            elif pred_l == s_gt["letter"]:
                                arm_res["new12_live"][ek] = {**r_orc, "routed_ok": True, "pred_letter": pred_l}
                            else:
                                env.seed(0); env.reset(); obs = env.set_init_state(inits[ii])
                                for _ in range(10):
                                    obs, _, _, _ = env.step([0.0] * 6 + [-1.0])
                                p_lv = format_taskid_prompt(s_pred["letter"], s_pred["prompt"]) if s_pred["suite"] == "libero_90" else s_pred["prompt"]
                                ak_lv = s_pred["adapter_key"] or "NONE"
                                r_lv = _run_ep(env, obs, arm, p_lv, ak_lv, s_pred["suite"] == "libero_90", _det_seed(tid, ii, seed, "live"))
                                arm_res["new12_live"][ek] = {**r_lv, "routed_ok": False, "pred_letter": pred_l}
                        else:
                            # Base-8 under paraphrased live routing
                            if s_pred is None:
                                arm_res["base8_live"][ek] = {"success": False, "halted": True, "routed_ok": False}
                            else:
                                env.seed(0); env.reset(); obs = env.set_init_state(inits[ii])
                                for _ in range(10):
                                    obs, _, _, _ = env.step([0.0] * 6 + [-1.0])
                                p_lv = format_taskid_prompt(s_pred["letter"], s_pred["prompt"]) if s_pred["suite"] == "libero_90" else s_pred["prompt"]
                                ak_lv = s_pred["adapter_key"] or "NONE"
                                r_lv = _run_ep(env, obs, arm, p_lv, ak_lv, s_pred["suite"] == "libero_90", _det_seed(tid, ii, seed, "base"))
                                arm_res["base8_live"][ek] = {**r_lv, "routed_ok": (pred_l == s_gt["letter"]), "pred_letter": pred_l}
                finally:
                    env.close()

        saved["arms"][arm] = arm_res
        out_p.write_text(json.dumps(saved, indent=2))
        s_orc = float(np.mean([v["success"] for v in arm_res["new12_oracle"].values()]))
        s_lv = float(np.mean([v["success"] for v in arm_res["new12_live"].values()]))
        s_b8 = float(np.mean([v["success"] for v in arm_res["base8_live"].values()]))
        print(f"[PR76-D EVAL] s{seed} {arm:30s} new12_orc={s_orc*100:5.1f}% new12_live={s_lv*100:5.1f}% base8_live={s_b8*100:5.1f}%", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["dump_frames", "router", "train", "serve", "eval"], required=True)
    ap.add_argument("--seed", type=int, default=301)
    ap.add_argument("--arm", type=str, default="isolated_r8_matched")
    ap.add_argument("--port", type=int, default=19700)
    ap.add_argument("--port_iso", type=int, default=19700)
    ap.add_argument("--port_jr", type=int, default=19701)
    ap.add_argument("--port_ol", type=int, default=19702)
    ap.add_argument("--port_jn", type=int, default=19703)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    if args.stage == "dump_frames":
        dump_virgin_frames(smoke=args.smoke)
    elif args.stage == "router":
        run_paraphrased_live_router(smoke=args.smoke)
    elif args.stage == "train":
        run_train_seed(args.seed, smoke=args.smoke)
    elif args.stage == "serve":
        run_serve_ckpt(args.arm, args.seed, args.port)
    elif args.stage == "eval":
        run_eval_seed(args.seed, args.port_iso, args.port_jr, args.port_ol, args.port_jn)


if __name__ == "__main__":
    main()
