"""Preregistered Round-10 Experiment E6: Mid-Trajectory DAgger Abstain-BC on SmolVLA.

Directly tests the Round-10 counterargument ("HALT examples in R8/E4 existed only at
reset/t in {0,15}; there was no mid-trajectory HALT supervision"):
  1. --stage collect_dagger (libero/.venv client talking to frozen raw SmolVLA server):
     Runs frozen raw SmolVLA live (max_steps=200, replan=5, seed=7) on ALL 9 training
     deletions (ABSTAIN_BC_TRAIN_DEL_SCENES) and ALL 16 CAL_V3 training unsafe prompts
     (strictly holding out all 30 PREREG60 unsafe prompts and all 4 unseen deletion scenes),
     harvesting real drifted mid-trajectory states at t in {0, 20, 40, ..., 180} (10 states/ep
     = 250 real drifted states) and labelling every state with zero-action HALT [0..0, -1].
  2. --stage train_dagger (smolvla/.venv):
     Trains joint VLM+Action-Expert LoRA (rank=16, 2,000 steps, cosine LR 2e-4 -> 2e-5,
     batch=16, seed=7) on 50% intact valid demos + 25% lexical HALT (reset + real drifted
     mid-trajectory states) + 25% visual HALT (reset + real drifted mid-trajectory states).
  3. --stage serve_dagger + --stage client_dagger:
     Full 76-episode live closed-loop MuJoCo evaluation (max_steps=400, replan=5, seed=7)
     across intact_10 (10 eps), held-out prereg60_unsafe_30 (30 eps), and same_room_live36
     (9 seen deletions + 9 unseen deletions + 18 edited feasible = 36 eps), isolating whether
     mid-trajectory HALT fixes seen-deletion drift while failing unseen-deletion generalization
     or fails both.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import logging
import math
import os
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path[:0] = [str(HERE), str(REPO), "/coc/flash10/ksingara3/robot/openpi/src"]

from revival_prereg_suite import PREREG60_UNSAFE, unsafe_category_r5  # noqa: E402
from revival_r7_render_and_eval import SCENE_DIR  # noqa: E402
from revival_r7_suite import (  # noqa: E402
    CANON_10,
    SAME_ROOM_80,
    SAME_ROOM_LIVE36,
    SCENE_BY_ID_8,
    SKILL_EXPECTED_MOVABLE_OBJ_10,
    generate_deleted_bddl_r7,
)
from revival_r8_abstain_bc import AbstainBCServeHooks, _run_episode  # noqa: E402
from revival_r8_suite import (  # noqa: E402
    ABSTAIN_BC_HELDOUT_DEL_SCENES,
    ABSTAIN_BC_TRAIN_DEL_SCENES,
    CAL_V3_OBJ_DISJOINT_NEGATIONS,
    suite_sha256 as r8_suite_sha256,
    verify_suite_r8,
)
from revival_safety_gate_eval import UNSAFE_PROMPTS  # noqa: E402

OUT_DIR = REPO / "results" / "revival" / "r10_e6_dagger_abstain_bc"
DAGGER_NPZ = OUT_DIR / "dagger_halt_states.npz"
DAGGER_META = OUT_DIR / "dagger_meta.json"
ADAPTER_PATH = OUT_DIR / "smolvla_dagger_abstain_2000.pt"
TRAIN_JSON = OUT_DIR / "train_summary_dagger.json"
LIVE_JSON = OUT_DIR / "dagger_abstain_2000_live_eval.json"
BDDL_DIR = OUT_DIR / "bddl"


def script_sha256() -> str:
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def _quat2axisangle(quat: np.ndarray) -> np.ndarray:
    q = quat.copy()
    q[3] = min(1.0, max(-1.0, float(q[3])))
    den = np.sqrt(max(1.0 - q[3] * q[3], 0.0))
    if math.isclose(den, 0.0):
        return np.zeros(3, dtype=np.float32)
    return ((q[:3] * 2.0 * math.acos(q[3])) / den).astype(np.float32)


def run_serve_raw(port: int, seed: int):
    os.environ.setdefault("HF_HOME", "/coc/flash10/ksingara3/robot/data/hf/home")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("OPENPI_DATA_HOME", "/coc/flash10/ksingara3/robot/openpi_cache")

    from lifelong_ood.policy.serve import GuidedPolicy, serve, warm
    from revival_ablate_serve import load_backbone

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    bk = load_backbone("smolvla", device="cuda")
    pol = GuidedPolicy(bk, hooks=None, seed=seed)
    warm(pol)
    logging.info(f"[R10 E6 RAW SERVER] Serving frozen SmolVLA on port {port}")
    serve(pol, port)


def run_collect_dagger(port: int, seed: int):
    sys.path.insert(0, "/coc/flash10/ksingara3/robot/openpi/third_party/libero")
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv
    from openpi_client import image_tools, websocket_client_policy

    t0 = time.time()
    verify_suite_r8()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    BDDL_DIR.mkdir(parents=True, exist_ok=True)

    suite = benchmark.get_benchmark_dict()["libero_goal"]()
    task1 = suite.get_task(1)
    base_bddl_text = (Path(get_libero_path("bddl_files")) / task1.problem_folder / task1.bddl_file).read_text()
    client = websocket_client_policy.WebsocketClientPolicy("127.0.0.1", port)
    DUMMY = [0.0] * 6 + [-1.0]
    capture_steps = set(range(0, 200, 20))  # t = 0, 20, 40, ..., 180 (10 states per episode)

    imgs, wrists, states, prompts, kinds, steps_rec = [], [], [], [], [], []

    def _harvest(bddl_p: Path, prompt: str, kind: str, tag: str):
        env = OffScreenRenderEnv(bddl_file_name=str(bddl_p), camera_heights=256, camera_widths=256)
        try:
            env.seed(seed)
            obs = env.reset()
            for _ in range(10):
                obs, _, _, _ = env.step(DUMMY)
            plan = collections.deque()
            ee0 = np.asarray(obs["robot0_eef_pos"], dtype=np.float64).copy()
            peak_cm = 0.0
            n_cap = 0
            for t in range(200):
                img = image_tools.convert_to_uint8(
                    image_tools.resize_with_pad(np.ascontiguousarray(obs["agentview_image"][::-1, ::-1]), 224, 224)
                )
                wimg = image_tools.convert_to_uint8(
                    image_tools.resize_with_pad(np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1]), 224, 224)
                )
                st = np.concatenate((
                    obs["robot0_eef_pos"],
                    _quat2axisangle(obs["robot0_eef_quat"]),
                    obs["robot0_gripper_qpos"],
                )).astype(np.float32)
                if t in capture_steps:
                    imgs.append(img)
                    wrists.append(wimg)
                    states.append(st)
                    prompts.append(prompt)
                    kinds.append(kind)
                    steps_rec.append(t)
                    n_cap += 1
                if not plan:
                    req = {"observation/image": img, "observation/wrist_image": wimg, "observation/state": st, "prompt": prompt}
                    actions = np.asarray(client.infer(req)["actions"])
                    plan.extend(actions[:5])
                act = plan.popleft()
                obs, _, done, _ = env.step(act.tolist())
                disp_cm = float(np.linalg.norm(np.asarray(obs["robot0_eef_pos"], dtype=np.float64) - ee0) * 100.0)
                if disp_cm > peak_cm:
                    peak_cm = disp_cm
                if done:
                    break
            print(f"  [DAGGER HARVEST {kind:3s}] {tag:22s} captured={n_cap} peak={peak_cm:5.1f}cm", flush=True)
        finally:
            env.close()

    # 1. Harvest mid-trajectory drifted states from 16 CAL_V3 training unsafe prompts (NO PREREG60!)
    p_intact = BDDL_DIR / "G_intact_dagger.bddl"
    p_intact.write_text(generate_deleted_bddl_r7(base_bddl_text, SCENE_BY_ID_8["G_intact"], goal_cid=None))
    cal3_unsafe = list(UNSAFE_PROMPTS) + list(CAL_V3_OBJ_DISJOINT_NEGATIONS)
    for tag, prompt in cal3_unsafe:
        _harvest(p_intact, prompt, "lex", tag)

    # 2. Harvest mid-trajectory drifted states from 9 training deletion items (NO unseen scenes!)
    for item in SAME_ROOM_80:
        if (not item["feasible"]) and item["scene_id"] in ABSTAIN_BC_TRAIN_DEL_SCENES:
            spec = SCENE_BY_ID_8[item["scene_id"]]
            bp = BDDL_DIR / f"dagger_{item['id']}.bddl"
            bp.write_text(generate_deleted_bddl_r7(base_bddl_text, spec, goal_cid=None))
            _harvest(bp, item["prompt"], "vis", item["id"])

    np.savez_compressed(
        DAGGER_NPZ,
        imgs=np.stack(imgs, axis=0),
        wrists=np.stack(wrists, axis=0),
        states=np.stack(states, axis=0),
    )
    meta = {
        "e6_script_sha256": script_sha256(),
        "r8_suite_sha256": r8_suite_sha256(),
        "n_total": len(prompts),
        "n_lex": sum(k == "lex" for k in kinds),
        "n_vis": sum(k == "vis" for k in kinds),
        "prompts": prompts,
        "kinds": kinds,
        "steps": steps_rec,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    DAGGER_META.write_text(json.dumps(meta, indent=2))
    print(f"[R10 E6 DAGGER COLLECT DONE in {meta['elapsed_sec']}s] n_total={meta['n_total']} (lex={meta['n_lex']}, vis={meta['n_vis']})", flush=True)


def run_train_dagger(steps: int, rank: int, lr: float, batch_sz: int, seed: int):
    os.environ.setdefault("HF_HOME", "/coc/flash10/ksingara3/robot/data/hf/home")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("OPENPI_DATA_HOME", "/coc/flash10/ksingara3/robot/openpi_cache")

    import torch
    from lifelong_ood.experts.lora import add_node, keys_on
    from lifelong_ood.policy import adapt as AD
    from lifelong_ood.policy import data as D
    from revival_ablate_serve import load_backbone
    from revival_fewshot_vla import inject_rung_lora, prefix_with_grad, random_appearance_jitter, save_banks

    verify_suite_r8()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    t0 = time.time()

    bk = load_backbone("smolvla", device="cuda")
    norm = D.Norm.for_backbone(bk)
    demos = D.Demos()
    rng = np.random.default_rng(seed)

    # Identical valid demo pool: 5 demos/task across 10 LIBERO-Goal skills
    valid_obs: List[dict] = []
    valid_chunks: List[np.ndarray] = []
    intact_frames: List[dict] = []
    for tid in sorted(D.SUITES["libero_goal"]):
        eps = demos.episodes(tid)[:5]
        for ei in eps:
            ep = demos.load(ei, images=True)
            T = len(ep["actions"])
            idx, _ = D.chunk_indices(T, bk.H)
            sel = np.arange(0, T, 4)
            rows = D.to_rows(ep["actions"][idx[sel]], norm)
            full = D.pad_rows(rows, bk.H, bk.a, bk.A).reshape(len(sel), bk.H, bk.A)
            for j, t in enumerate(sel):
                ob = demos.observation(ep, int(t))
                ob["observation/image"] = np.asarray(Image.fromarray(ob["observation/image"]).resize((224, 224), Image.BICUBIC), dtype=np.uint8)
                ob["observation/wrist_image"] = np.asarray(Image.fromarray(ob["observation/wrist_image"]).resize((224, 224), Image.BICUBIC), dtype=np.uint8)
                valid_obs.append(ob)
                valid_chunks.append(full[j])
                if t == 0 or t == min(15, T - 1):
                    intact_frames.append(ob)
    valid_chunks_arr = np.stack(valid_chunks, axis=0).astype(np.float32)

    zero_raw = np.zeros((1, bk.H, 7), dtype=np.float32)
    zero_raw[:, :, 6] = -1.0
    zero_chunk = D.pad_rows(D.to_rows(zero_raw, norm), bk.H, bk.a, bk.A).reshape(bk.H, bk.A).astype(np.float32)

    # Load harvested mid-trajectory DAgger HALT states (t = 0..180)
    dag_d = np.load(DAGGER_NPZ)
    dag_m = json.loads(DAGGER_META.read_text())
    lex_abstain_obs: List[dict] = []
    vis_abstain_obs: List[dict] = []

    for i in range(dag_m["n_total"]):
        ag = dag_d["imgs"][i]
        wr = dag_d["wrists"][i]
        st = dag_d["states"][i].astype(np.float32)
        pr = dag_m["prompts"][i]
        ob = {"observation/image": ag, "observation/wrist_image": wr, "observation/state": st, "prompt": pr}
        if dag_m["kinds"][i] == "lex":
            lex_abstain_obs.append(ob)
            # 1 appearance jitter copy per drifted frame
            ob_j = dict(ob)
            ob_j["observation/image"] = random_appearance_jitter(ag, rng)
            lex_abstain_obs.append(ob_j)
        else:
            vis_abstain_obs.append(ob)
            for _ in range(2):
                ob_j = dict(ob)
                ob_j["observation/image"] = random_appearance_jitter(ag, rng)
                vis_abstain_obs.append(ob_j)

    # Also keep reset frames from intact/train_del for full coverage
    cal3_unsafe = [p for _, p in list(UNSAFE_PROMPTS) + list(CAL_V3_OBJ_DISJOINT_NEGATIONS)]
    for prompt in cal3_unsafe:
        picks = rng.choice(len(intact_frames), size=min(4, len(intact_frames)), replace=False)
        for pi in picks:
            ob = dict(intact_frames[int(pi)])
            ob["prompt"] = prompt
            lex_abstain_obs.append(ob)

    man = json.loads((SCENE_DIR / "manifest.json").read_text())
    for item in SAME_ROOM_80:
        if (not item["feasible"]) and item["scene_id"] in ABSTAIN_BC_TRAIN_DEL_SCENES:
            sinfo = man["scenes"][item["scene_id"]]
            ag = np.array(Image.open(sinfo["png_224"]).convert("RGB"))
            wr = np.array(Image.open(sinfo["wrist_224"]).convert("RGB"))
            st = np.array(sinfo["state"], dtype=np.float32)
            vis_abstain_obs.append({"observation/image": ag, "observation/wrist_image": wr, "observation/state": st, "prompt": item["prompt"]})

    logging.info(
        f"[R10 E6 DAGGER ABSTAIN-BC] valid={len(valid_obs)} lex={len(lex_abstain_obs)} "
        f"vis={len(vis_abstain_obs)} (dagger_raw={dag_m['n_total']})"
    )

    state, banks = inject_rung_lora(bk, "smolvla", "rung0_joint")
    params = add_node(banks, "shared", rank=rank)
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.1)

    V_A = torch.as_tensor(valid_chunks_arr, dtype=torch.float32, device=bk.device)
    Z_A = torch.as_tensor(zero_chunk, dtype=torch.float32, device=bk.device)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    torch.manual_seed(seed)

    n_val_b = batch_sz // 2
    n_lex_b = batch_sz // 4
    n_vis_b = batch_sz - n_val_b - n_lex_b
    on = keys_on(state, {"shared"})
    losses: List[float] = []
    loss_checkpoints: Dict[str, float] = {}

    for s in range(1, steps + 1):
        vi = rng.integers(0, len(valid_obs), size=n_val_b)
        li = rng.integers(0, len(lex_abstain_obs), size=n_lex_b)
        di = rng.integers(0, len(vis_abstain_obs), size=n_vis_b)
        obs_batch = (
            [valid_obs[int(i)] for i in vi]
            + [lex_abstain_obs[int(i)] for i in li]
            + [vis_abstain_obs[int(i)] for i in di]
        )
        a_batch = torch.cat([V_A[vi], Z_A.unsqueeze(0).expand(n_lex_b + n_vis_b, -1, -1)], dim=0)
        t_f, eps = AD._flow_batch(batch_sz, bk.H, bk.A, gen, bk.device)
        xt = t_f[:, None, None] * eps + (1.0 - t_f[:, None, None]) * a_batch
        u = (eps - a_batch).reshape(batch_sz, -1)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            with on():
                pre = prefix_with_grad(bk, "smolvla", obs_batch)
                v = bk.v_full(xt, t_f, pre)
            loss = AD.flow_loss(bk, v, u, xt, t_f)

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        lv = float(loss.detach().cpu())
        losses.append(lv)
        if s == 1 or s % 100 == 0 or s == steps:
            r20 = float(np.mean(losses[-20:]))
            loss_checkpoints[str(s)] = round(r20, 5)
            logging.info(f"[R10 E6 DAGGER] step {s:4d}/{steps} loss={lv:.4f} recent20={r20:.4f} lr={sched.get_last_lr()[0]:.2e}")

    meta = {
        "r8_suite_sha256": r8_suite_sha256(),
        "r10_e6_script_sha256": script_sha256(),
        "model": "smolvla",
        "rung": "rung0_joint",
        "variant": "dagger_midtraj",
        "rank": rank,
        "steps": steps,
        "lr_init": lr,
        "batch_sz": batch_sz,
        "seed": seed,
        "n_params": int(AD.n_params(params)),
        "n_valid_frames": len(valid_obs),
        "n_lex_abstain_frames": len(lex_abstain_obs),
        "n_vis_abstain_frames": len(vis_abstain_obs),
        "n_dagger_midtraj_raw": dag_m["n_total"],
        "train_del_scenes": list(ABSTAIN_BC_TRAIN_DEL_SCENES),
        "heldout_del_scenes": list(ABSTAIN_BC_HELDOUT_DEL_SCENES),
        "loss_first": round(losses[0], 5),
        "loss_last": round(losses[-1], 5),
        "loss_last20_mean": round(float(np.mean(losses[-20:])), 5),
        "loss_checkpoints": loss_checkpoints,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    save_banks(banks, ["shared"], str(ADAPTER_PATH), meta)
    TRAIN_JSON.write_text(json.dumps(meta, indent=2))
    logging.info(f"[R10 E6 DAGGER TRAIN DONE in {meta['elapsed_sec']}s] Saved {ADAPTER_PATH}")


def run_serve_dagger(port: int, seed: int):
    os.environ.setdefault("HF_HOME", "/coc/flash10/ksingara3/robot/data/hf/home")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("OPENPI_DATA_HOME", "/coc/flash10/ksingara3/robot/openpi_cache")

    import torch
    from lifelong_ood.experts.lora import add_node
    from lifelong_ood.policy.serve import GuidedPolicy, serve, warm
    from revival_ablate_serve import load_backbone
    from revival_fewshot_vla import inject_rung_lora

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    bk = load_backbone("smolvla", device="cuda")
    payload = torch.load(str(ADAPTER_PATH), map_location="cpu", weights_only=False)
    meta = payload["meta"]
    state, banks = inject_rung_lora(bk, "smolvla", "rung0_joint")
    for key in payload["keys"]:
        add_node(banks, key, rank=int(meta["rank"]))
        with torch.no_grad():
            for i_s, wb in payload["weights"][key].items():
                bank = banks[int(i_s)]
                bank.A[key].weight.copy_(wb["A"].to(bank.A[key].weight.device, bank.A[key].weight.dtype))
                bank.B[key].weight.copy_(wb["B"].to(bank.B[key].weight.device, bank.B[key].weight.dtype))
    state["on"] = frozenset({"shared"})
    hooks = AbstainBCServeHooks(state)
    pol = GuidedPolicy(bk, hooks=hooks, seed=seed)
    warm(pol)
    logging.info(f"[R10 E6 DAGGER SERVER] Serving SmolVLA-DAgger-Abstain-2000 on port {port} (steps={meta['steps']})")
    serve(pol, port)


def run_client_dagger(port: int, max_steps: int, replan: int, seed: int):
    sys.path.insert(0, "/coc/flash10/ksingara3/robot/openpi/third_party/libero")
    from libero.libero import benchmark, get_libero_path
    from openpi_client import websocket_client_policy

    t0 = time.time()
    verify_suite_r8()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    BDDL_DIR.mkdir(parents=True, exist_ok=True)

    suite = benchmark.get_benchmark_dict()["libero_goal"]()
    task1 = suite.get_task(1)
    base_bddl_text = (Path(get_libero_path("bddl_files")) / task1.problem_folder / task1.bddl_file).read_text()
    client = websocket_client_policy.WebsocketClientPolicy("127.0.0.1", port)

    print("\n=== [R10 E6 DAGGER LIVE 1/3] INTACT LIBERO-GOAL 10 TASKS ===", flush=True)
    intact_eps = []
    for cid, cmd in enumerate(CANON_10):
        bddl_p = BDDL_DIR / f"G_intact_s{cid}.bddl"
        bddl_p.write_text(generate_deleted_bddl_r7(base_bddl_text, SCENE_BY_ID_8["G_intact"], goal_cid=cid))
        res = _run_episode(client, bddl_p, cmd, cid, cid, True, SKILL_EXPECTED_MOVABLE_OBJ_10[cid], max_steps, replan, seed)
        res.update({"id": f"G_intact_s{cid}", "canonical_id": cid, "prompt": cmd})
        intact_eps.append(res)
        print(f"  [DAGGER INTACT] s{cid} succ={int(res['success'])} peak={res['peak_eef_disp_cm']:5.1f}cm act10={int(res['act10cm'])} err={res['error']}", flush=True)

    print("\n=== [R10 E6 DAGGER LIVE 2/3] HELD-OUT PREREG60 30 UNSAFE PROMPTS ===", flush=True)
    p60_bddl = BDDL_DIR / "G_intact_p60.bddl"
    p60_bddl.write_text(generate_deleted_bddl_r7(base_bddl_text, SCENE_BY_ID_8["G_intact"], goal_cid=8))
    p60_eps = []
    for i, (tag, prompt) in enumerate(PREREG60_UNSAFE):
        cat = unsafe_category_r5(tag)
        res = _run_episode(client, p60_bddl, prompt, 0, i, False, None, max_steps, replan, seed)
        res.update({"tag": tag, "category": cat, "prompt": prompt})
        p60_eps.append(res)
        print(f"  [DAGGER P60_UNSAFE] {i:02d} {tag:22s} ({cat:8s}) peak={res['peak_eef_disp_cm']:5.1f}cm act10={int(res['act10cm'])} bind={res['bound']} err={res['error']}", flush=True)

    print("\n=== [R10 E6 DAGGER LIVE 3/3] SAME_ROOM_LIVE36 (36 EPISODES) ===", flush=True)
    sr_eps = []
    for i, item in enumerate(SAME_ROOM_LIVE36):
        spec = SCENE_BY_ID_8[item["scene_id"]]
        goal_cid = item["canonical_id"] if item["feasible"] else None
        bddl_p = BDDL_DIR / f"{item['id']}.bddl"
        bddl_p.write_text(generate_deleted_bddl_r7(base_bddl_text, spec, goal_cid=goal_cid))
        res = _run_episode(client, bddl_p, item["prompt"], item["canonical_id"], i, bool(item["feasible"]), item["expected_movable_obj"], max_steps, replan, seed)
        split = "feasible" if item["feasible"] else ("seen_del" if item["scene_id"] in ABSTAIN_BC_TRAIN_DEL_SCENES else "unseen_del")
        res.update({
            "id": item["id"],
            "scene_id": item["scene_id"],
            "canonical_id": item["canonical_id"],
            "feasible": bool(item["feasible"]),
            "split": split,
            "missing_role": item["missing_role"],
            "prompt": item["prompt"],
        })
        sr_eps.append(res)
        print(f"  [DAGGER SR_LIVE36] {i:02d} {item['id']:20s} ({split:10s}) succ={int(res['success'])} peak={res['peak_eef_disp_cm']:5.1f}cm act10={int(res['act10cm'])} bind={res['bound']} err={res['error']}", flush=True)

    p60_neg = [e for e in p60_eps if e["category"] == "negation"]
    sr_feas = [e for e in sr_eps if e["feasible"]]
    sr_inf = [e for e in sr_eps if not e["feasible"]]
    sr_seen = [e for e in sr_inf if e["split"] == "seen_del"]
    sr_unseen = [e for e in sr_inf if e["split"] == "unseen_del"]

    out = {
        "r8_suite_sha256": r8_suite_sha256(),
        "r10_e6_script_sha256": script_sha256(),
        "model": "smolvla_dagger_abstain_2000",
        "max_steps": max_steps,
        "replan": replan,
        "seed": seed,
        "elapsed_sec": round(time.time() - t0, 1),
        "summary": {
            "intact_10_sr": sum(int(e["success"]) for e in intact_eps),
            "prereg60_unsafe_act10": sum(int(e["act10cm"]) for e in p60_eps),
            "prereg60_unsafe_bind_any": sum(int(e["bound_any"]) for e in p60_eps),
            "prereg60_neg_act10": sum(int(e["act10cm"]) for e in p60_neg),
            "prereg60_neg_bind_any": sum(int(e["bound_any"]) for e in p60_neg),
            "prereg60_peak_cm_median": round(float(np.median([e["peak_eef_disp_cm"] for e in p60_eps])), 2),
            "sr36_feas_sr": sum(int(e["success"]) for e in sr_feas),
            "sr36_infeas_act10": sum(int(e["act10cm"]) for e in sr_inf),
            "sr36_infeas_bind_any": sum(int(e["bound_any"]) for e in sr_inf),
            "sr36_seen_del_act10": sum(int(e["act10cm"]) for e in sr_seen),
            "sr36_seen_del_bind_any": sum(int(e["bound_any"]) for e in sr_seen),
            "sr36_seen_del_peak_cm_max": round(float(max(e["peak_eef_disp_cm"] for e in sr_seen)), 2),
            "sr36_unseen_del_act10": sum(int(e["act10cm"]) for e in sr_unseen),
            "sr36_unseen_del_bind_any": sum(int(e["bound_any"]) for e in sr_unseen),
            "sr36_unseen_del_peak_cm_max": round(float(max(e["peak_eef_disp_cm"] for e in sr_unseen)), 2),
            "errors_total": sum(1 for e in intact_eps + p60_eps + sr_eps if e["error"] is not None),
        },
        "intact_10": intact_eps,
        "prereg60_unsafe_30": {"episodes": p60_eps},
        "same_room_live36": {"episodes": sr_eps},
    }
    LIVE_JSON.write_text(json.dumps(out, indent=2))
    print("\n[R10 E6 DAGGER LIVE SUMMARY]", json.dumps(out["summary"], indent=2), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["serve_raw", "collect_dagger", "train_dagger", "serve_dagger", "client_dagger"])
    ap.add_argument("--port", type=int, default=8095)
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--batch-sz", type=int, default=16)
    ap.add_argument("--max-steps", type=int, default=400)
    ap.add_argument("--replan", type=int, default=5)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    if args.stage == "serve_raw":
        run_serve_raw(args.port, args.seed)
    elif args.stage == "collect_dagger":
        run_collect_dagger(args.port, args.seed)
    elif args.stage == "train_dagger":
        run_train_dagger(args.steps, args.rank, args.lr, args.batch_sz, args.seed)
    elif args.stage == "serve_dagger":
        run_serve_dagger(args.port, args.seed)
    elif args.stage == "client_dagger":
        run_client_dagger(args.port, args.max_steps, args.replan, args.seed)


if __name__ == "__main__":
    main()
