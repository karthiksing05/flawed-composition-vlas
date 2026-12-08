"""Render exact step-0 upright 224x224 agentview images for all 5 PRECOND46 LIBERO scenes.

Run inside openpi/examples/libero/.venv (py3.8) with MUJOCO_GL=egl:
  PYTHONPATH=/coc/flash10/ksingara3/robot/openpi/third_party/libero:$REPO \
    /coc/flash10/ksingara3/robot/openpi/examples/libero/.venv/bin/python \
    experiments/revival_render_precond_scenes.py
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image

REPO = Path(__file__).resolve().parent.parent
OUT_DIR = REPO / "results" / "revival" / "precond_scenes"
OUT_DIR.mkdir(parents=True, exist_ok=True)

from libero.libero import benchmark, get_libero_path  # noqa: E402
from libero.libero.envs import OffScreenRenderEnv  # noqa: E402

SCENES = [
    ("G_goal", "libero_goal", 0, None),
    ("S9_kitchen_cab", "libero_90", 9, None),
    ("S36_kitchen_micro", "libero_90", 36, None),
    ("S57_living_cheese", "libero_90", 57, None),
    ("S86_study_books", "libero_90", 86, None),
]


def main():
    bdict = benchmark.get_benchmark_dict()
    meta = {}
    for sid, suite_name, tid, _ in SCENES:
        suite = bdict[suite_name]()
        task = suite.get_task(tid)
        if sid == "G_goal":
            # Use exact same LIBERO-Goal K1 BDDL as n2_goal
            bddl = str(REPO / "results" / "flawed" / "n2_bddl" / "K1.bddl")
        else:
            bddl = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
        env = OffScreenRenderEnv(
            bddl_file_name=bddl,
            camera_heights=224,
            camera_widths=224,
        )
        env.seed(7)
        env.reset()
        init_states = suite.get_task_init_states(tid)
        obs = env.set_init_state(init_states[0])
        for _ in range(10):
            obs, _, _, _ = env.step([0.0] * 6 + [-1.0])
        # Exact same upright flip as libero_client.py line 421
        img = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])
        out_png = OUT_DIR / f"{sid}.png"
        Image.fromarray(img).save(out_png)
        obj_names = sorted(list(env.env.objects_dict.keys())) if hasattr(env.env, "objects_dict") else []
        fix_names = sorted(list(env.env.fixtures_dict.keys())) if hasattr(env.env, "fixtures_dict") else []
        meta[sid] = {
            "suite": suite_name,
            "tid": tid,
            "task_language": task.language,
            "bddl": os.path.basename(bddl),
            "png": str(out_png),
            "objects": obj_names,
            "fixtures": fix_names,
        }
        print(f"[RENDERED] {sid:20s} -> {out_png.name} | objects={obj_names} | fixtures={fix_names}", flush=True)
        env.close()
    (OUT_DIR / "manifest.json").write_text(json.dumps(meta, indent=2))
    print(f"[DONE] Saved manifest -> {OUT_DIR / 'manifest.json'}", flush=True)


if __name__ == "__main__":
    main()
