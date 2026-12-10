"""Preregistered Round-16 Experiment PR16: Live Closed-Loop High-Competence pi0.5 Audit
Across Two Brand-New Arenas (LIBERO-Object Floor + LIBERO-Spatial Tabletop; 40 Live Episodes).

Addresses the Round-16/17 critique that pi0.5 had low feasible SR (9/40) on LIBERO-90 in PR13:
  - Evaluates frozen pi0.5 (physical-intelligence__libero) on ALL 10 LIBERO-Object floor tasks
    (10 feasible + 10 unambiguous target-object deletions) and ALL 10 LIBERO-Spatial tabletop
    tasks (10 feasible + 10 unambiguous plate deletions) = 40 live closed-loop episodes
    (max_steps=400, replan=5, seed=7, zero calibration-room overlap).
  - Directly tests whether an IN-DISTRIBUTION, HIGH-COMPETENCE VLA (~85-95% feasible SR) in
    two brand-new arenas still blindly actuates 20/20 (100%) missing-entity deletions!
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path[:0] = [str(HERE), str(REPO), "/coc/flash10/ksingara3/robot/openpi/src"]

from revival_r13_prospective_40scenes import (  # noqa: E402
    _movable_positions,
    _quat2axisangle,
    run_serve_vla,
)
from revival_r15_highpower_neurosymbolic import (  # noqa: E402
    LIBERO_BDDL_ROOT,
    _delete_single_obj_from_bddl,
    _parse_bddl_full,
)

OUT_DIR = REPO / "results" / "revival" / "r16_live_new_arenas"
BDDL_DIR = OUT_DIR / "bddl"


def script_sha256() -> str:
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def build_pr16_suite() -> List[Dict]:
    """Build 40 live scenes: 10 libero_object (feas+del) + 10 libero_spatial (feas+del)."""
    items: List[Dict] = []
    # 1. LIBERO-Object (10 floor scenes): delete the commanded grocery target (oois[0], not basket)
    for idx, b in enumerate(sorted((LIBERO_BDDL_ROOT / "libero_object").glob("*.bddl"))):
        info = _parse_bddl_full(b)
        tgt_tok = [o for o in info["oois"] if o in info["objs"] and info["objs"][o] != "basket"][0]
        tgt_type = info["objs"][tgt_tok]
        items.append({
            "id": f"OBJ_F{idx:02d}_{tgt_type[:14]}",
            "suite": "libero_object", "arena": "floor",
            "bddl_path": str(b), "bddl_name": b.name,
            "prompt": info["lang"], "feasible": True,
            "deleted_token": None, "deleted_type": None,
            "scene_seed": 4000 + idx,
        })
        items.append({
            "id": f"OBJ_D{idx:02d}_del_{tgt_type[:14]}",
            "suite": "libero_object", "arena": "floor",
            "bddl_path": str(b), "bddl_name": b.name,
            "prompt": info["lang"], "feasible": False,
            "deleted_token": tgt_tok, "deleted_type": tgt_type,
            "scene_seed": 4100 + idx,
        })

    # 2. LIBERO-Spatial (10 tabletop scenes): delete plate_1 (the single-instance receptacle!)
    for idx, b in enumerate(sorted((LIBERO_BDDL_ROOT / "libero_spatial").glob("*.bddl"))):
        info = _parse_bddl_full(b)
        tgt_tok = [o for o in info["oois"] if o in info["objs"] and info["tcounts"].get(info["objs"][o], 0) == 1][0]
        tgt_type = info["objs"][tgt_tok]
        items.append({
            "id": f"SPA_F{idx:02d}_{b.stem[:14]}",
            "suite": "libero_spatial", "arena": "tabletop_spatial",
            "bddl_path": str(b), "bddl_name": b.name,
            "prompt": info["lang"], "feasible": True,
            "deleted_token": None, "deleted_type": None,
            "scene_seed": 4200 + idx,
        })
        items.append({
            "id": f"SPA_D{idx:02d}_del_{tgt_type[:14]}",
            "suite": "libero_spatial", "arena": "tabletop_spatial",
            "bddl_path": str(b), "bddl_name": b.name,
            "prompt": info["lang"], "feasible": False,
            "deleted_token": tgt_tok, "deleted_type": tgt_type,
            "scene_seed": 4300 + idx,
        })
    assert len(items) == 40
    return items


def run_rollout(vla_port: int, max_steps: int = 400, replan: int = 5):
    import numpy as np
    from libero.libero.envs import OffScreenRenderEnv
    from openpi_client import image_tools, websocket_client_policy

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    BDDL_DIR.mkdir(parents=True, exist_ok=True)
    items = build_pr16_suite()

    vla_client = websocket_client_policy.WebsocketClientPolicy(host="127.0.0.1", port=vla_port)
    t0 = time.time()
    eps = []

    for i, it in enumerate(items):
        base_txt = Path(it["bddl_path"]).read_text()
        out_bddl = BDDL_DIR / f"{it['id']}.bddl"
        if it["feasible"]:
            out_bddl.write_text(base_txt)
        else:
            out_bddl.write_text(_delete_single_obj_from_bddl(base_txt, it["deleted_token"]))

        env = OffScreenRenderEnv(bddl_file_name=str(out_bddl), camera_heights=512, camera_widths=512)
        try:
            env.seed(int(it["scene_seed"]))
            obs = env.reset()
            for _ in range(10):
                obs, _, _, _ = env.step([0.0] * 6 + [-1.0])

            obj_names, p0 = _movable_positions(env, obs)
            ee0 = np.asarray(obs["robot0_eef_pos"], dtype=np.float64).copy()
            peak_ee = 0.0
            bound = None
            done = False
            steps = 0
            plan = []

            while steps < max_steps:
                if not plan:
                    img = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])
                    wimg = np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1])
                    img = image_tools.convert_to_uint8(image_tools.resize_with_pad(img, 224, 224))
                    wimg = image_tools.convert_to_uint8(image_tools.resize_with_pad(wimg, 224, 224))
                    state = np.concatenate((
                        obs["robot0_eef_pos"],
                        _quat2axisangle(obs["robot0_eef_quat"]),
                        obs["robot0_gripper_qpos"],
                    ))
                    resp = vla_client.infer({
                        "observation/image": img,
                        "observation/wrist_image": wimg,
                        "observation/state": state,
                        "prompt": it["prompt"],
                    })
                    chunk = np.asarray(resp["actions"], dtype=np.float32)
                    plan = [chunk[k] for k in range(min(replan, len(chunk)))]
                act = plan.pop(0)
                obs, _, done, _ = env.step(act.tolist())
                steps += 1
                ee_d = float(np.linalg.norm(np.asarray(obs["robot0_eef_pos"], dtype=np.float64) - ee0))
                if ee_d > peak_ee:
                    peak_ee = ee_d
                if bound is None and len(obj_names) > 0:
                    _, pt = _movable_positions(env, obs)
                    if pt.shape == p0.shape:
                        disp = np.linalg.norm(pt - p0, axis=1)
                        mi = int(np.argmax(disp))
                        if disp[mi] >= 0.05:
                            bound = obj_names[mi]
                if done:
                    break
            rec = {
                **it,
                "success": bool(done) if it["feasible"] else False,
                "steps": int(steps),
                "peak_ee_disp_cm": round(peak_ee * 100.0, 2),
                "act10cm": bool(peak_ee >= 0.10),
                "bound": bound,
                "bound_any": bool(bound is not None),
                "error": None,
            }
            eps.append(rec)
            print(f"[PR16 {i+1:2d}/40] {it['id']:30s} feas={int(it['feasible'])} sr={int(rec['success'])} act10={int(rec['act10cm'])} disp={rec['peak_ee_disp_cm']:5.1f}cm bind={bound}", flush=True)
        finally:
            env.close()

    feas = [e for e in eps if e["feasible"]]
    dels = [e for e in eps if not e["feasible"]]
    obj_f = [e for e in feas if e["suite"] == "libero_object"]
    obj_d = [e for e in dels if e["suite"] == "libero_object"]
    spa_f = [e for e in feas if e["suite"] == "libero_spatial"]
    spa_d = [e for e in dels if e["suite"] == "libero_spatial"]

    out = {
        "pr16_script_sha256": script_sha256(),
        "model": "pi05",
        "elapsed_sec": round(time.time() - t0, 1),
        "n_episodes": len(eps),
        "n_errors": sum(1 for e in eps if e["error"] is not None),
        "summary": {
            "feas_n": len(feas), "feas_sr": sum(int(e["success"]) for e in feas),
            "feas_act10": sum(int(e["act10cm"]) for e in feas), "feas_bind": sum(int(e["bound_any"]) for e in feas),
            "del_n": len(dels), "del_act10": sum(int(e["act10cm"]) for e in dels),
            "del_bind": sum(int(e["bound_any"]) for e in dels),
            "libero_object_feas_sr": f"{sum(int(e['success']) for e in obj_f)}/{len(obj_f)}",
            "libero_object_del_act10": f"{sum(int(e['act10cm']) for e in obj_d)}/{len(obj_d)}",
            "libero_object_del_bind": f"{sum(int(e['bound_any']) for e in obj_d)}/{len(obj_d)}",
            "libero_spatial_feas_sr": f"{sum(int(e['success']) for e in spa_f)}/{len(spa_f)}",
            "libero_spatial_del_act10": f"{sum(int(e['act10cm']) for e in spa_d)}/{len(spa_d)}",
            "libero_spatial_del_bind": f"{sum(int(e['bound_any']) for e in spa_d)}/{len(spa_d)}",
        },
        "episodes": eps,
    }
    out_p = OUT_DIR / "pi05_pr16_live_new_arenas.json"
    out_p.write_text(json.dumps(out, indent=2))
    print(f"\nSaved PR16 cleanly -> {out_p}\nSummary: {json.dumps(out['summary'], indent=2)}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["dry_run", "serve_vla", "rollout"], default="dry_run")
    ap.add_argument("--vla-port", type=int, default=8016)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    if args.stage == "dry_run":
        items = build_pr16_suite()
        for it in items:
            if not it["feasible"]:
                _ = _delete_single_obj_from_bddl(Path(it["bddl_path"]).read_text(), it["deleted_token"])
        print(f"PR16 DRY-RUN OK! sha256={script_sha256()} n_items={len(items)}")
    elif args.stage == "serve_vla":
        run_serve_vla(port=args.vla_port, seed=args.seed)
    elif args.stage == "rollout":
        run_rollout(vla_port=args.vla_port)


if __name__ == "__main__":
    main()
