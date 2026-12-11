"""PR25-A: Multi-Seed Interconnectedness Ablation Ladder for Sample-Efficient Skill Acquisition (SmolVLA).

Systematically ablates interconnectedness out of a deployed monolithic VLA (lerobot/smolvla_libero)
across 3 independent seeds {11, 22, 33} and sample budgets k in {1, 3, 5} demonstrations per task
(sequential adaptation over 4 unseen LIBERO-90 environments: tasks 36, 41, 57, 86):

  1. monolithic_joint    : Shared LoRA across BOTH VLM + Action Expert (maximum interconnectedness)
  2. shared_motor        : Frozen VLM + shared unkeyed Action-Expert LoRA (ablates VLM coupling)
  3. shared_motor_replay : shared_motor + O(T) experience replay (base + past LIBERO-90 demos)
  4. detached_structured : Full interconnectedness ablation (Agentic Stack):
                           - Frozen VLM + task-isolated KeyedLoRA per skill (exact Delta_base = 0)
                           - Proprioceptive post-grasp wrist-token masking (I1) + appearance jitter
                           - Zero-parameter autonomous frozen-VLM cosine prototype router (NO oracle IDs!)
                           - Canonical prompt addressing (detached linguistic stability)

Live closed-loop evaluation per (arm, k, seed):
  - base_goal         : LIBERO-Goal tasks 0, 1, 2, 5 (retention / catastrophic forgetting)
  - new_env           : LIBERO-90 tasks 36, 41, 57, 86 (sample-efficiency acquisition curve)
  - new_env_compound  : LIBERO-90 tasks 36, 41, 57, 86 + simultaneous bg_jitter + unseen paraphrases!
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path[:0] = [str(HERE), str(REPO), "/coc/flash10/ksingara3/robot/openpi/src"]

from revival_exp1_router import PARAPHRASE_MAP  # noqa: E402
from revival_fewshot_vla import NEW_ENV_TASKS  # noqa: E402
from revival_r13_prospective_40scenes import mcnemar_exact  # noqa: E402

ARM_TO_TRAIN_RUNG = {
    "monolithic_joint": "rung0_joint",
    "shared_motor": "rung1_shared",
    "shared_motor_replay": "rung1_shared_replay",
    "detached_structured": "rung3_structured",
}

OUT_ROOT = REPO / "results" / "revival" / "r25_a_sample_eff"


def script_sha256() -> str:
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def run_serve_arm(args) -> None:
    """Serve any PR25-A arm with optional bg_jitter and unseen open-vocabulary paraphrase."""
    from lifelong_ood.policy.backbone import Prefix
    from lifelong_ood.policy.parts_flow import ProprioHeld
    from lifelong_ood.policy.serve import GuidedPolicy, serve, warm
    from revival_ablate_serve import apply_bg_jitter, load_backbone
    from revival_exp1_router import AutonomousVLMRouter
    from revival_fewshot_vla import get_wrist_span, load_banks

    bk = load_backbone("smolvla", device="cuda")
    train_rung = ARM_TO_TRAIN_RUNG[args.arm]
    ckpt = os.path.join(args.out_dir, f"{train_rung}.pt")
    state, _, meta = load_banks(bk, "smolvla", ckpt)

    router = None
    if args.arm == "detached_structured":
        router = AutonomousVLMRouter(bk, "smolvla", k_demos=args.k, seed=args.seed, balanced=True)

    class PR25AServeHooks:
        def __init__(self):
            self.det = ProprioHeld(tw=0.010, lift=0.010)
            self.last_cmd = -1.0
            self.held = False
            self.active_keys = frozenset()
            self.active_canon_prompt: str | None = None
            self.route_log: List[Dict] = []

        def rewrite(self, obs, meta_in):
            out = dict(obs)
            orig_prompt = str(obs["prompt"]).strip().lower()
            if args.paraphrase and orig_prompt in PARAPHRASE_MAP:
                out["prompt"] = PARAPHRASE_MAP[orig_prompt]
            if args.bg_jitter:
                out["observation/image"] = apply_bg_jitter(np.asarray(obs["observation/image"]))

            if meta_in.get("episode_start"):
                self.det = ProprioHeld(tw=0.010, lift=0.010)
                self.last_cmd = -1.0
                self.held = False
                if args.arm == "detached_structured" and router is not None:
                    # Strictly detached routing from live (image, prompt) with base weights only!
                    state["on"] = frozenset()
                    chosen, info = router.route(out)
                    self.active_keys = frozenset({chosen}) if chosen is not None else frozenset()
                    self.active_canon_prompt = router.canonical_prompts.get(chosen) if chosen is not None else None
                    info["orig_prompt"] = orig_prompt
                    info["served_prompt"] = str(out["prompt"])
                    info["canonicalized_to"] = self.active_canon_prompt
                    self.route_log.append(info)
                    if args.route_log:
                        Path(args.route_log).write_text(json.dumps(self.route_log, indent=2))
                else:
                    self.active_keys = frozenset({"shared"})
                    self.active_canon_prompt = None

            if args.arm == "detached_structured" and self.active_canon_prompt is not None:
                out["prompt"] = self.active_canon_prompt

            state["on"] = self.active_keys
            st = np.asarray(out["observation/state"], dtype=np.float32)
            self.held = bool(self.det.step(st[6:8], self.last_cmd, st[2]))
            return out

        def transform_prefix(self, pre):
            if args.arm == "detached_structured" and self.held and self.active_keys:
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

    hooks = PR25AServeHooks()
    policy = GuidedPolicy(bk, hooks=hooks, num_steps=bk.num_steps, seed=args.seed + 13)
    logging.info(
        f"[PR25-A serve] arm={args.arm} k={args.k} seed={args.seed} "
        f"bg_jitter={args.bg_jitter} paraphrase={args.paraphrase}"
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


def _routing_acc(route_log_path: Path, is_base: bool) -> Dict:
    if not route_log_path.exists():
        return {"n": 0, "correct": 0, "acc": None}
    rows = json.loads(route_log_path.read_text())
    prompt_to_tid = {
        "put the white bowl on the plate": "l90_36",
        "put the frying pan on top of the cabinet": "l90_41",
        "pick up the cream cheese and put it in the tray": "l90_57",
        "pick up the book in the middle and place it on the cabinet shelf": "l90_86",
    }
    ok = 0
    for r in rows:
        if is_base:
            ok += int(r["chosen"] is None)
        else:
            exp = prompt_to_tid.get(r["orig_prompt"].strip().lower())
            ok += int(r["chosen"] == exp)
    return {"n": len(rows), "correct": ok, "acc": round(ok / max(1, len(rows)), 4)}


def run_summarize(args) -> None:
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    ks_all = [1, 3, 5]
    regimes = ["base_goal", "new_env", "new_env_compound"]
    arms_spec = {
        "monolithic_joint": [1, 3, 5],
        "shared_motor": [1, 3, 5],
        "shared_motor_replay": [1, 5],
        "detached_structured": [1, 3, 5],
    }

    per_cell: Dict[str, Dict] = {}
    pooled_vecs: Dict[str, Dict[str, List[int]]] = {}

    for arm, ks in arms_spec.items():
        pooled_vecs[arm] = {r: [] for r in regimes}
        for k in ks:
            key = f"{arm}_k{k}"
            cell_reg: Dict[str, Dict] = {}
            for reg in regimes:
                seed_rates = []
                vec_all: List[int] = []
                rt_ok, rt_n = 0, 0
                for sd in seeds:
                    p = OUT_ROOT / f"k{k}_s{sd}" / f"eval_{arm}_{reg}.json"
                    assert p.exists(), f"Missing PR25-A eval file: {p}"
                    v = _load_ep_successes(p)
                    assert len(v) == 20, f"Expected 20 eps in {p}, got {len(v)}"
                    vec_all.extend(v)
                    seed_rates.append(sum(v) / len(v))
                    if arm == "detached_structured":
                        rl = _routing_acc(OUT_ROOT / f"k{k}_s{sd}" / f"route_{arm}_{reg}.json", is_base=(reg == "base_goal"))
                        rt_ok += rl["correct"]
                        rt_n += rl["n"]
                cell_reg[reg] = {
                    "k_succ": sum(vec_all),
                    "n_eps": len(vec_all),
                    "rate": round(sum(vec_all) / len(vec_all), 4),
                    "seed_rates": [round(x, 4) for x in seed_rates],
                    "seed_sd": round(float(np.std(seed_rates, ddof=1)) if len(seed_rates) > 1 else 0.0, 4),
                }
                if arm == "detached_structured" and rt_n > 0:
                    cell_reg[reg]["routing_correct"] = rt_ok
                    cell_reg[reg]["routing_n"] = rt_n
                    cell_reg[reg]["routing_acc"] = round(rt_ok / rt_n, 4)
                pooled_vecs[arm][reg].extend(vec_all)
            per_cell[key] = cell_reg

    # Build k in {1, 5} matched subset for detached_structured vs shared_motor_replay
    det_k15_comp: List[int] = []
    for k in (1, 5):
        for sd in seeds:
            det_k15_comp.extend(_load_ep_successes(OUT_ROOT / f"k{k}_s{sd}" / "eval_detached_structured_new_env_compound.json"))

    contrasts = {
        "H_R25_1_detached_vs_monolithic_base_k135": _paired_mc(
            pooled_vecs["detached_structured"]["base_goal"],
            pooled_vecs["monolithic_joint"]["base_goal"],
            "detached_structured", "monolithic_joint",
        ),
        "H_R25_2_detached_vs_shared_base_k135": _paired_mc(
            pooled_vecs["detached_structured"]["base_goal"],
            pooled_vecs["shared_motor"]["base_goal"],
            "detached_structured", "shared_motor",
        ),
        "H_R25_3_detached_vs_monolithic_newenv_k135": _paired_mc(
            pooled_vecs["detached_structured"]["new_env"],
            pooled_vecs["monolithic_joint"]["new_env"],
            "detached_structured", "monolithic_joint",
        ),
        "H_R25_4_detached_vs_monolithic_compound_k135": _paired_mc(
            pooled_vecs["detached_structured"]["new_env_compound"],
            pooled_vecs["monolithic_joint"]["new_env_compound"],
            "detached_structured", "monolithic_joint",
        ),
        "H_R25_5_detached_vs_shared_compound_k135": _paired_mc(
            pooled_vecs["detached_structured"]["new_env_compound"],
            pooled_vecs["shared_motor"]["new_env_compound"],
            "detached_structured", "shared_motor",
        ),
        "H_R25_6_detached_vs_replay_compound_k15": _paired_mc(
            det_k15_comp,
            pooled_vecs["shared_motor_replay"]["new_env_compound"],
            "detached_structured_k15", "shared_motor_replay_k15",
        ),
    }

    summary = {
        "pr25_a_script_sha256": script_sha256(),
        "seeds": seeds,
        "ks": ks_all,
        "trials_per_task_per_seed": 5,
        "per_cell": per_cell,
        "paired_contrasts": contrasts,
    }
    out_p = OUT_ROOT / "pr25_a_sample_eff_summary.json"
    out_p.write_text(json.dumps(summary, indent=2))
    print(f"[PR25-A SUMMARY SAVED] -> {out_p}")
    print(json.dumps(contrasts, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["dry_run", "serve", "summarize"])
    ap.add_argument("--arm", choices=list(ARM_TO_TRAIN_RUNG.keys()), default="detached_structured")
    ap.add_argument("--out-dir", type=str, default=str(OUT_ROOT))
    ap.add_argument("--k", type=int, default=1)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--seeds", type=str, default="11,22,33")
    ap.add_argument("--port", type=int, default=9300)
    ap.add_argument("--bg-jitter", action="store_true")
    ap.add_argument("--paraphrase", action="store_true")
    ap.add_argument("--route-log", type=str, default="")
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    if args.stage == "dry_run":
        assert len(NEW_ENV_TASKS) == 4 and len(PARAPHRASE_MAP) == 4
        print(
            f"[PR25-A DRY_RUN OK] sha={script_sha256()[:12]} | arms={list(ARM_TO_TRAIN_RUNG.keys())} "
            f"| tasks={NEW_ENV_TASKS} | paraphrases={len(PARAPHRASE_MAP)}"
        )
    elif args.stage == "serve":
        run_serve_arm(args)
    elif args.stage == "summarize":
        run_summarize(args)


if __name__ == "__main__":
    main()
