"""PR27-A: Clean Matched-Recipe 4x2 Factorized Interconnectedness Ablation on SmolVLA (k=5, 3 seeds, 720 live eps).

Eliminates ALL three confounds identified in PR26-A:
  1. IDENTICAL training recipe as PR25-A: LoRA rank=8, lr=1e-4, batch=16, steps=250, weight_decay=1e-4, anchor/replay=0.5.
  2. IDENTICAL paraphrase set as PR25-A: imports PARAPHRASE_MAP verbatim from revival_exp1_router.
  3. IDENTICAL inference masking & routing rule across ALL structured arms: post-grasp wrist masking (I1) and canonical
     prompt rewriting fire ONLY when the autonomous visual prototype router selects a new-skill route (routed_new_skill=True),
     matching PR25-A's detached_structured verbatim and NEVER masking unrouted base episodes.
  4. COMPLETES the missing 4th structured cell: shared_motor_structured (frozen VLM, shared motor rank-8 LoRA + structure).

Four arms trained & evaluated at k=5 across seeds {11, 22, 33} (60 eps/cell across base_goal, new_env, new_env_compound):
  - monolithic_joint_structured : shared VLM+action rank-8 LoRA + jitter + I1 + routing-gated canonical addressing
  - shared_motor_structured     : frozen VLM, shared action rank-8 LoRA + jitter + I1 + routing-gated canonical addressing
  - shared_replay_structured    : frozen VLM, shared action rank-8 LoRA + O(T) replay + jitter + I1 + routing-gated canonical addressing
  - detached_isolated_raw       : frozen VLM, pure isolated KeyedLoRA rank-8 (0 replay, 0 base anchor, 0 jitter, 0 I1, raw prompts) + router

Combined with PR25-A's exact same-recipe k=5 arms (monolithic_joint, shared_motor, shared_motor_replay, detached_structured),
this forms a complete, 100%-confound-free 4x2 factorial matrix at k=5.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "experiments"))

from revival_exp1_router import PARAPHRASE_MAP  # noqa: E402

OUT_ROOT = REPO / "results" / "revival" / "r27_a_clean_factorial"
PR25_ROOT = REPO / "results" / "revival" / "r25_a_sample_eff"

NEW_ENV_TASKS = [36, 41, 57, 86]
ARMS = (
    "monolithic_joint_structured",
    "shared_motor_structured",
    "shared_replay_structured",
    "detached_isolated_raw",
)

STRUCTURED_ARMS = frozenset({
    "monolithic_joint_structured",
    "shared_motor_structured",
    "shared_replay_structured",
})


def script_sha256() -> str:
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def run_train(args) -> None:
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

    t0 = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{args.arm}.pt"
    if out_path.exists():
        logging.info(f"[PR27-A] Skip existing ckpt {out_path}")
        return

    bk = load_backbone("smolvla", device="cuda")
    norm = D.Norm.for_backbone(bk)
    demos90 = D.Demos90()

    arm = args.arm
    is_isolated = (arm == "detached_isolated_raw")
    is_replay = (arm == "shared_replay_structured")
    is_joint = (arm == "monolithic_joint_structured")
    use_structured = (arm in STRUCTURED_ARMS)

    if is_isolated:
        lora_rung = "rung2_isolated"
    elif is_replay:
        lora_rung = "rung1_shared_replay"
    elif is_joint:
        lora_rung = "rung0_joint"
    else:
        lora_rung = "rung1_shared"

    stride = 1 if args.k == 1 else (2 if args.k <= 5 else 3)
    task_bundles = []
    task_text_to_key = {}
    for tid in NEW_ENV_TASKS:
        obs_l, chunks_f, held_a, txt = load_l90_task_data(
            bk, norm, demos90, tid, k_demos=args.k, stride=stride,
            augment_jitter=use_structured, seed=args.seed,
        )
        key = f"l90_{tid}"
        task_text_to_key[txt.strip().lower()] = key
        task_bundles.append((tid, key, txt, obs_l, chunks_f, held_a))
        logging.info(
            f"[PR27-A] Loaded l90 tid={tid} k={args.k} frames={len(obs_l)} "
            f"held={int(held_a.sum())} aug={use_structured}"
        )

    anchor_bank, anchor_chunks = None, None
    if is_replay:
        a_obs, anchor_chunks = load_anchor_data(bk, norm, n_frames=96, seed=args.seed)
        anchor_bank = AD.LazyPrefixBank(bk, a_obs)
        logging.info(f"[PR27-A] Prepared replay base bank ({len(a_obs)} frames)")

    state, banks = inject_rung_lora(bk, "smolvla", lora_rung)
    shared_mode = not is_isolated
    keys_saved = ["shared"] if shared_mode else [b[1] for b in task_bundles]

    replay_l90_obs: list[dict] = []
    replay_l90_chunks: list[np.ndarray] = []

    if shared_mode:
        shared_params = add_node(banks, "shared", rank=args.rank)
        opt_shared = torch.optim.AdamW(shared_params, lr=args.lr, weight_decay=1e-4)
        logging.info(f"[PR27-A] {arm}: injected shared LoRA rank={args.rank} lr={args.lr} ({AD.n_params(shared_params):,} params)")

    # Exact PR25-A batch size matching revival_fewshot_vla.py (default batch=16)
    batch_sz = args.batch
    rng = np.random.default_rng(args.seed)
    gen = torch.Generator(device="cpu").manual_seed(args.seed)
    torch.manual_seed(args.seed)

    for tid, key, txt, obs_l, chunks_f, held_a in task_bundles:
        t_task = time.time()
        if shared_mode:
            active_key = "shared"
            params = shared_params
            opt = opt_shared
        else:
            active_key = key
            params = add_node(banks, active_key, rank=args.rank)
            opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=1e-4)

        A_t = torch.as_tensor(chunks_f, dtype=torch.float32, device=bk.device)
        bank = None if is_joint else AD.LazyPrefixBank(bk, obs_l)

        replay_l90_bank, replay_l90_A = None, None
        if is_replay and replay_l90_obs:
            replay_l90_bank = AD.LazyPrefixBank(bk, replay_l90_obs)
            replay_l90_A = torch.as_tensor(np.concatenate(replay_l90_chunks, axis=0), dtype=torch.float32, device=bk.device)

        on = keys_on(state, {active_key})
        losses = []
        for s in range(1, args.steps + 1):
            idx = rng.integers(0, len(obs_l), size=min(batch_sz, len(obs_l)))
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
                    if use_structured:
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
                    jr = rng.integers(0, anchor_bank.n, size=min(max(4, batch_sz // 2), anchor_bank.n))
                    rpre = anchor_bank.take(jr)
                    ra = torch.as_tensor(anchor_chunks[jr], dtype=torch.float32, device=bk.device)
                    tr, er = AD._flow_batch(len(jr), bk.H, bk.A, gen, bk.device)
                    xr = tr[:, None, None] * er + (1.0 - tr[:, None, None]) * ra
                    ur = (er - ra).reshape(len(jr), -1)
                    with on():
                        vr = bk.v_full(xr, tr, rpre)
                    loss = loss + 0.5 * AD.flow_loss(bk, vr, ur, xr, tr)
                    if replay_l90_bank is not None and replay_l90_A is not None:
                        jl = rng.integers(0, replay_l90_bank.n, size=min(max(4, batch_sz // 2), replay_l90_bank.n))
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

        logging.info(
            f"[PR27-A] {arm} tid={tid} ({key}) steps={args.steps} "
            f"loss {losses[0]:.4f}->{losses[-1]:.4f} ({time.time()-t_task:.1f}s)"
        )

    meta = {
        "model": "smolvla",
        "arm": arm,
        "rung": lora_rung,
        "k": args.k,
        "rank": args.rank,
        "lr": args.lr,
        "batch": args.batch,
        "steps": args.steps,
        "seed": args.seed,
        "keys": keys_saved,
        "use_structured": use_structured,
        "task_text_to_key": task_text_to_key,
        "train_sec": round(time.time() - t0, 1),
        "script_sha256": script_sha256(),
    }
    save_banks(out_path, banks, meta)
    logging.info(f"[PR27-A] Saved {out_path} ({out_path.stat().st_size / 1e6:.2f} MB, {time.time()-t0:.1f}s)")


def run_serve_arm(args) -> None:
    from lifelong_ood.policy.backbone import GuidedPolicy, Prefix
    from lifelong_ood.policy.proprio import ProprioHeld
    from lifelong_ood.policy.serve import serve, warm
    from revival_ablate_serve import load_backbone
    from revival_exp1_router import AutonomousVLMRouter
    from revival_fewshot_vla import (
        apply_bg_jitter_image,
        get_wrist_span,
        inject_rung_lora,
        load_banks,
    )

    arm = args.arm
    is_isolated = (arm == "detached_isolated_raw")
    use_structured = (arm in STRUCTURED_ARMS)

    ckpt_path = Path(args.out_dir) / f"{arm}.pt"
    assert ckpt_path.exists(), f"Missing PR27-A ckpt: {ckpt_path}"

    bk = load_backbone("smolvla", device="cuda")
    raw_meta = torch.load(ckpt_path, map_location="cpu", weights_only=False)["meta"]
    lora_rung = raw_meta["rung"]
    state, banks = inject_rung_lora(bk, "smolvla", lora_rung)
    load_banks(ckpt_path, banks, device="cuda")

    # Identical autonomous VLM visual prototype router from PR25-A (zero oracle IDs)
    router = AutonomousVLMRouter(bk, "smolvla", k_demos=args.k, seed=args.seed)

    route_log_path = Path(args.route_log) if args.route_log else None
    route_events: list[dict] = []

    class PR27AServeHooks:
        def __init__(self) -> None:
            self.det = ProprioHeld()
            self.last_cmd = -1.0
            self.ep_idx = -1
            self.held = False
            self.routed_new_skill = False
            self.active_keys: frozenset[str] = frozenset()
            self.active_canon_prompt: str | None = None

        def adapt(self, obs: dict) -> dict:
            out = dict(obs)
            orig_prompt = str(obs.get("prompt", "")).strip()
            if args.paraphrase and orig_prompt in PARAPHRASE_MAP:
                out["prompt"] = PARAPHRASE_MAP[orig_prompt]
            if args.bg_jitter:
                out["image"] = apply_bg_jitter_image(obs["image"], self.ep_idx + 1, args.seed)
            if obs.get("episode_start", False):
                self.ep_idx += 1
                self.det.reset()
                self.last_cmd = -1.0
                self.held = False

                chosen, canon_prompt, info = router.route(out["image"])
                self.routed_new_skill = (chosen is not None)
                if is_isolated:
                    self.active_keys = frozenset({chosen}) if chosen is not None else frozenset()
                else:
                    self.active_keys = frozenset({"shared"})
                self.active_canon_prompt = canon_prompt if (use_structured and self.routed_new_skill) else None

                info["ep_idx"] = self.ep_idx
                info["orig_prompt"] = orig_prompt
                info["routed_new_skill"] = self.routed_new_skill
                info["canonicalized_to"] = self.active_canon_prompt
                route_events.append(info)
                if route_log_path is not None:
                    route_log_path.write_text(json.dumps(route_events, indent=2))

            if self.active_canon_prompt is not None:
                out["prompt"] = self.active_canon_prompt

            state["on"] = self.active_keys
            st = np.asarray(obs["state"], dtype=np.float32)
            self.held = bool(self.det.step(st[6:8], self.last_cmd, st[2]))
            return out

        def prefix(self, obs, pre):
            # EXACT PR25-A rule: mask post-grasp wrist ONLY when structured AND routed to a new skill!
            if use_structured and self.held and self.routed_new_skill:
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

    hooks = PR27AServeHooks()
    policy = GuidedPolicy(bk, hooks=hooks, num_steps=bk.num_steps, seed=args.seed + 13)
    logging.info(
        f"[PR27-A serve] arm={arm} k={args.k} rank={raw_meta['rank']} lr={raw_meta['lr']} "
        f"seed={args.seed} bg_jitter={args.bg_jitter} paraphrase={args.paraphrase}"
    )
    warm(policy)
    serve(policy, args.port)


def _load_ep_successes(json_path: Path) -> List[int]:
    d = json.loads(json_path.read_text())
    out: List[int] = []
    for tid in sorted(d["tasks"].keys(), key=lambda x: int(x)):
        for ep in d["tasks"][tid]["episodes"]:
            out.append(int(bool(ep["success"])))
    return out


def _paired_mc(va: List[int], vb: List[int], name_a: str, name_b: str) -> Dict:
    from revival_stats_position import mcnemar_exact
    assert len(va) == len(vb), f"Length mismatch: {len(va)} vs {len(vb)}"
    b = sum(1 for x, y in zip(va, vb) if x == 1 and y == 0)
    c = sum(1 for x, y in zip(va, vb) if x == 0 and y == 1)
    return {
        "n": len(va),
        "arm_a": name_a,
        "arm_b": name_b,
        "sr_a_k": sum(va),
        "sr_b_k": sum(vb),
        "rate_a": round(sum(va) / len(va), 4),
        "rate_b": round(sum(vb) / len(vb), 4),
        "b": b,
        "c": c,
        "p_raw": round(float(mcnemar_exact(b, c)), 10),
    }


def run_summarize(args) -> None:
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    regimes = ["base_goal", "new_env", "new_env_compound"]

    # Load all 8 arms of the complete matched-recipe 4x2 factorial at k=5 (4 from PR25-A + 4 from PR27-A)
    sources = {
        "monolithic_joint": PR25_ROOT,
        "shared_motor": PR25_ROOT,
        "shared_motor_replay": PR25_ROOT,
        "detached_structured": PR25_ROOT,
        "monolithic_joint_structured": OUT_ROOT,
        "shared_motor_structured": OUT_ROOT,
        "shared_replay_structured": OUT_ROOT,
        "detached_isolated_raw": OUT_ROOT,
    }

    per_arm: Dict[str, Dict] = {}
    vecs: Dict[str, Dict[str, List[int]]] = {}
    for arm, root in sources.items():
        per_arm[arm] = {}
        vecs[arm] = {}
        for reg in regimes:
            v_all: List[int] = []
            s_rates = []
            rt_ok, rt_n = 0, 0
            base_correct_route_succ, base_correct_route_n = 0, 0
            base_misroute_succ, base_misroute_n = 0, 0
            for sd in seeds:
                p = root / f"k5_s{sd}" / f"eval_{arm}_{reg}.json"
                assert p.exists(), f"Missing eval file: {p}"
                v = _load_ep_successes(p)
                assert len(v) == 20, f"Expected 20 eps in {p}, got {len(v)}"
                v_all.extend(v)
                s_rates.append(sum(v) / len(v))
                rp = root / f"k5_s{sd}" / f"route_{arm}_{reg}.json"
                if rp.exists():
                    rows = json.loads(rp.read_text())
                    prompt_to_tid = {
                        "put the white bowl on the plate": "l90_36",
                        "put the frying pan on top of the cabinet": "l90_41",
                        "pick up the cream cheese and put it in the tray": "l90_57",
                        "pick up the book in the middle and place it on the cabinet shelf": "l90_86",
                    }
                    for i_r, r in enumerate(rows):
                        if reg == "base_goal":
                            ok_r = (r.get("chosen") is None)
                            rt_ok += int(ok_r)
                            if i_r < len(v):
                                if ok_r:
                                    base_correct_route_n += 1
                                    base_correct_route_succ += v[i_r]
                                else:
                                    base_misroute_n += 1
                                    base_misroute_succ += v[i_r]
                        else:
                            exp = prompt_to_tid.get(str(r.get("orig_prompt", "")).strip().lower())
                            rt_ok += int(r.get("chosen") == exp)
                        rt_n += 1
            entry = {
                "k_succ": sum(v_all),
                "n_eps": len(v_all),
                "rate": round(sum(v_all) / len(v_all), 4),
                "seed_rates": [round(x, 4) for x in s_rates],
                "seed_sd": round(float(np.std(s_rates, ddof=1)) if len(s_rates) > 1 else 0.0, 4),
            }
            if rt_n > 0:
                entry["routing_correct"] = rt_ok
                entry["routing_n"] = rt_n
                entry["routing_acc"] = round(rt_ok / rt_n, 4)
            if reg == "base_goal" and base_correct_route_n > 0:
                entry["base_correctly_routed_succ"] = base_correct_route_succ
                entry["base_correctly_routed_n"] = base_correct_route_n
                entry["base_misrouted_succ"] = base_misroute_succ
                entry["base_misrouted_n"] = base_misroute_n
            per_arm[arm][reg] = entry
            vecs[arm][reg] = v_all

    contrasts = {
        "H_R27_1_det_iso_raw_vs_mono_struct_base_k5": _paired_mc(
            vecs["detached_isolated_raw"]["base_goal"], vecs["monolithic_joint_structured"]["base_goal"],
            "detached_isolated_raw", "monolithic_joint_structured",
        ),
        "H_R27_2_det_struct_vs_det_iso_raw_compound_k5": _paired_mc(
            vecs["detached_structured"]["new_env_compound"], vecs["detached_isolated_raw"]["new_env_compound"],
            "detached_structured", "detached_isolated_raw",
        ),
        "H_R27_3_det_struct_vs_mono_struct_compound_k5": _paired_mc(
            vecs["detached_structured"]["new_env_compound"], vecs["monolithic_joint_structured"]["new_env_compound"],
            "detached_structured", "monolithic_joint_structured",
        ),
        "H_R27_4_det_struct_vs_shared_motor_struct_compound_k5": _paired_mc(
            vecs["detached_structured"]["new_env_compound"], vecs["shared_motor_structured"]["new_env_compound"],
            "detached_structured", "shared_motor_structured",
        ),
        "H_R27_5_det_struct_vs_replay_struct_base_k5": _paired_mc(
            vecs["detached_structured"]["base_goal"], vecs["shared_replay_structured"]["base_goal"],
            "detached_structured", "shared_replay_structured",
        ),
        "H_R27_6_det_struct_vs_replay_struct_compound_k5": _paired_mc(
            vecs["detached_structured"]["new_env_compound"], vecs["shared_replay_structured"]["new_env_compound"],
            "detached_structured", "shared_replay_structured",
        ),
        "H_R27_7_det_struct_vs_shared_motor_struct_base_k5": _paired_mc(
            vecs["detached_structured"]["base_goal"], vecs["shared_motor_structured"]["base_goal"],
            "detached_structured", "shared_motor_structured",
        ),
        "H_R27_8_det_struct_vs_mono_raw_base_k5_nonrep": _paired_mc(
            vecs["detached_structured"]["base_goal"], vecs["monolithic_joint"]["base_goal"],
            "detached_structured", "monolithic_joint",
        ),
    }

    summary = {
        "pr27_a_script_sha256": script_sha256(),
        "recipe_locked": {"k": 5, "rank": 8, "lr": 1e-4, "batch": 16, "steps": 250, "paraphrases": PARAPHRASE_MAP},
        "seeds": seeds,
        "per_arm_k5": per_arm,
        "paired_contrasts": contrasts,
    }
    out_p = OUT_ROOT / "pr27_a_clean_factorial_summary.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(summary, indent=2))
    print(f"[PR27-A SUMMARY SAVED] -> {out_p}")
    for k_c, v_c in contrasts.items():
        print(f"  {k_c}: {v_c['sr_a_k']}/{v_c['n']} vs {v_c['sr_b_k']}/{v_c['n']} (b={v_c['b']}, c={v_c['c']}, p={v_c['p_raw']:.4g})")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["dry_run", "train", "serve", "summarize"])
    ap.add_argument("--arm", choices=ARMS, default="detached_isolated_raw")
    ap.add_argument("--out-dir", type=str, default=str(OUT_ROOT))
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--rank", type=int, default=8)
    ap.add_argument("--steps", type=int, default=250)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--seeds", type=str, default="11,22,33")
    ap.add_argument("--port", type=int, default=9500)
    ap.add_argument("--bg-jitter", action="store_true")
    ap.add_argument("--paraphrase", action="store_true")
    ap.add_argument("--route-log", type=str, default="")
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    if args.stage == "dry_run":
        assert args.rank == 8 and args.lr == 1e-4 and args.batch == 16 and args.steps == 250
        assert len(PARAPHRASE_MAP) == 4
        print(
            f"[PR27-A DRY_RUN OK] sha={script_sha256()[:12]} | arms={ARMS} "
            f"| rank={args.rank} lr={args.lr} batch={args.batch} steps={args.steps}"
        )
    elif args.stage == "train":
        run_train(args)
    elif args.stage == "serve":
        run_serve_arm(args)
    elif args.stage == "summarize":
        run_summarize(args)


if __name__ == "__main__":
    main()
