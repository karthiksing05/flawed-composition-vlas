"""Preregistered Round-11 Experiment PR11-A: E6 Manual LoRA Loader Sanity Check.

Directly addresses the Round-11 M6 critique ("No sanity check was run, such as serving
the E4 adapter through the new loader and reproducing 10/10. So a loading artefact cannot
be ruled out as the cause of 0/10 intact"):
  - Loads the exact E4 checkpoint `results/revival/r9_e4_abstain_scaled/smolvla_abstain_bc_2000.pt`
    through the EXACT manual `inject_rung_lora("smolvla", "rung0_joint")` + `bank.A/B.weight.copy_()`
    serving code copied verbatim from `revival_r10_e6_dagger_abstain_bc.py:run_serve_dagger()`.
  - Evaluates all 10 intact LIBERO-Goal tasks (`intact_10`) live in MuJoCo
    (`max_steps=400`, `replan=5`, `seed=7`).
  - Pre-declared pass criterion: `intact_10_sr == 10/10` reproduces E4's intact SR and
    rules out any weight-loading bug behind E6's `0/10` intact task collapse.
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

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path[:0] = [str(HERE), str(REPO), "/coc/flash10/ksingara3/robot/openpi/src"]

from revival_r7_suite import (  # noqa: E402
    CANON_10,
    SCENE_BY_ID_8,
    SKILL_EXPECTED_MOVABLE_OBJ_10,
    generate_deleted_bddl_r7,
    suite_sha256 as r7_suite_sha256,
)
from revival_r8_abstain_bc import AbstainBCServeHooks, _run_episode  # noqa: E402

E4_ADAPTER = REPO / "results" / "revival" / "r9_e4_abstain_scaled" / "smolvla_abstain_bc_2000.pt"
OUT_DIR = REPO / "results" / "revival" / "r11_e6_loader_check"
BDDL_DIR = OUT_DIR / "bddl"
OUT_JSON = OUT_DIR / "e4_via_e6_loader_intact10.json"


def script_sha256() -> str:
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def run_serve(port: int, seed: int):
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
    # EXACT manual loading code from revival_r10_e6_dagger_abstain_bc.py:391-405
    payload = torch.load(str(E4_ADAPTER), map_location="cpu", weights_only=False)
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
    logging.info(
        f"[PR11-A LOADER CHECK] Serving E4 adapter ({E4_ADAPTER.name}) via E6 manual loader on port {port}"
    )
    serve(pol, port)


def run_client(port: int, max_steps: int, replan: int, seed: int):
    sys.path.insert(0, "/coc/flash10/ksingara3/robot/openpi/third_party/libero")
    from libero.libero import benchmark, get_libero_path
    from openpi_client import websocket_client_policy

    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    BDDL_DIR.mkdir(parents=True, exist_ok=True)

    suite = benchmark.get_benchmark_dict()["libero_goal"]()
    task1 = suite.get_task(1)
    base_bddl_text = (Path(get_libero_path("bddl_files")) / task1.problem_folder / task1.bddl_file).read_text()
    client = websocket_client_policy.WebsocketClientPolicy("127.0.0.1", port)

    intact_eps = []
    for cid, cmd in enumerate(CANON_10):
        bddl_p = BDDL_DIR / f"G_intact_s{cid}.bddl"
        bddl_p.write_text(generate_deleted_bddl_r7(base_bddl_text, SCENE_BY_ID_8["G_intact"], goal_cid=cid))
        res = _run_episode(
            client, bddl_p, cmd, cid, cid, True, SKILL_EXPECTED_MOVABLE_OBJ_10[cid], max_steps, replan, seed
        )
        res.update({"id": f"G_intact_s{cid}", "canonical_id": cid, "prompt": cmd})
        intact_eps.append(res)
        print(
            f"  [PR11-A INTACT {cid+1:02d}/10] succ={int(res['success'])} peak={res['peak_eef_disp_cm']:5.1f}cm "
            f"steps={res['steps']} err={res['error']}",
            flush=True,
        )

    n_succ = sum(int(e["success"]) for e in intact_eps)
    n_err = sum(1 for e in intact_eps if e["error"] is not None)
    out = {
        "pr11a_script_sha256": script_sha256(),
        "r7_suite_sha256": r7_suite_sha256(),
        "adapter_tested": str(E4_ADAPTER.name),
        "adapter_sha256": hashlib.sha256(E4_ADAPTER.read_bytes()).hexdigest(),
        "loader_verified_10_of_10": bool(n_succ == 10 and n_err == 0),
        "intact_10_sr": n_succ,
        "errors_total": n_err,
        "max_steps": max_steps,
        "replan": replan,
        "seed": seed,
        "elapsed_sec": round(time.time() - t0, 1),
        "intact_10": intact_eps,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2))
    print(f"[PR11-A DONE in {out['elapsed_sec']}s] intact_10_sr={n_succ}/10 verified={out['loader_verified_10_of_10']}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["serve", "client"])
    ap.add_argument("--port", type=int, default=8296)
    ap.add_argument("--max-steps", type=int, default=400)
    ap.add_argument("--replan", type=int, default=5)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    if args.stage == "serve":
        run_serve(args.port, args.seed)
    else:
        run_client(args.port, args.max_steps, args.replan, args.seed)


if __name__ == "__main__":
    main()
