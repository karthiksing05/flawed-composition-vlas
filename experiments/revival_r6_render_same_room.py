"""Generate & render the 7 preregistered SAME_ROOM_35 single-entity-deleted LIBERO-Goal BDDLs.

Run inside openpi/examples/libero/.venv (py3.8) with MUJOCO_GL=egl:
  PYTHONPATH=/coc/flash10/ksingara3/robot/openpi/third_party/libero:$REPO \
    /coc/flash10/ksingara3/robot/openpi/examples/libero/.venv/bin/python \
    experiments/revival_r6_render_same_room.py
"""
from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "experiments"))

from revival_r6_suite import (  # noqa: E402
    SAME_ROOM_SCENES,
    generate_deleted_bddl,
    suite_sha256,
    verify_suite,
)

from libero.libero import benchmark, get_libero_path  # noqa: E402
from libero.libero.envs import OffScreenRenderEnv  # noqa: E402

OUT_DIR = REPO / "results" / "revival" / "same_room_scenes"
BDDL_DIR = OUT_DIR / "bddl"
OUT_DIR.mkdir(parents=True, exist_ok=True)
BDDL_DIR.mkdir(parents=True, exist_ok=True)


def _quat2axisangle(quat: np.ndarray) -> np.ndarray:
    q = quat.copy()
    if q[3] > 1.0:
        q[3] = 1.0
    elif q[3] < -1.0:
        q[3] = -1.0
    den = np.sqrt(max(1.0 - q[3] * q[3], 0.0))
    if math.isclose(den, 0.0):
        return np.zeros(3, dtype=np.float32)
    return ((q[:3] * 2.0 * math.acos(q[3])) / den).astype(np.float32)


def main():
    verify_suite()
    bdict = benchmark.get_benchmark_dict()
    suite = bdict["libero_goal"]()
    task0 = suite.get_task(0)
    base_bddl_path = Path(get_libero_path("bddl_files")) / task0.problem_folder / task0.bddl_file
    base_bddl_text = base_bddl_path.read_text()

    meta = {"r6_suite_sha256": suite_sha256(), "base_bddl": base_bddl_path.name, "scenes": {}}

    for spec in SAME_ROOM_SCENES:
        sid = spec["scene_id"]
        bddl_txt = generate_deleted_bddl(base_bddl_text, spec)
        bddl_path = BDDL_DIR / f"{sid}.bddl"
        bddl_path.write_text(bddl_txt)

        # Render 224x224 (policy native resolution + wrist + state)
        env224 = OffScreenRenderEnv(
            bddl_file_name=str(bddl_path),
            camera_heights=224,
            camera_widths=224,
        )
        env224.seed(7)
        obs = env224.reset()
        for _ in range(10):
            obs, _, _, _ = env224.step([0.0] * 6 + [-1.0])

        img224 = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])
        wrist224 = np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1])
        state = np.concatenate([
            obs["robot0_eef_pos"],
            _quat2axisangle(obs["robot0_eef_quat"]),
            obs["robot0_gripper_qpos"],
        ]).astype(np.float32)

        obj_names = sorted(list(env224.env.objects_dict.keys()))
        fix_names = sorted(list(env224.env.fixtures_dict.keys()))
        tok = spec["bddl_token"]
        if tok is not None:
            assert tok not in obj_names and tok not in fix_names, (
                f"Deletion failed for {sid}: {tok} still in {obj_names} / {fix_names}"
            )
        env224.close()

        # Render 512x512 (high-res camera verifier resolution, same seed=7)
        env512 = OffScreenRenderEnv(
            bddl_file_name=str(bddl_path),
            camera_heights=512,
            camera_widths=512,
        )
        env512.seed(7)
        obs512 = env512.reset()
        for _ in range(10):
            obs512, _, _, _ = env512.step([0.0] * 6 + [-1.0])
        img512 = np.ascontiguousarray(obs512["agentview_image"][::-1, ::-1])
        env512.close()

        p224 = OUT_DIR / f"{sid}_224.png"
        p512 = OUT_DIR / f"{sid}_512.png"
        pw224 = OUT_DIR / f"{sid}_wrist224.png"
        Image.fromarray(img224).save(p224)
        Image.fromarray(img512).save(p512)
        Image.fromarray(wrist224).save(pw224)

        meta["scenes"][sid] = {
            "deleted_entity": spec["deleted_entity"],
            "bddl_token": tok,
            "bddl_path": str(bddl_path),
            "png_224": str(p224),
            "png_512": str(p512),
            "wrist_224": str(pw224),
            "state": [round(float(x), 6) for x in state.tolist()],
            "objects": obj_names,
            "fixtures": fix_names,
        }
        print(
            f"[OK] {sid:15s} | del={str(tok):20s} | objs={obj_names} | fix={fix_names}",
            flush=True,
        )

    (OUT_DIR / "manifest.json").write_text(json.dumps(meta, indent=2))
    print(f"[DONE] Saved {OUT_DIR / 'manifest.json'}", flush=True)


if __name__ == "__main__":
    main()
