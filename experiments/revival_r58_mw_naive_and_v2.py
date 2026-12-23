#!/usr/bin/env python3
"""R58c: Meta-World MT50 Upgrades — VF-RUA v2 Paraphrase + Bidirectional 2.0x Fast Gain + Naive Raw-Image RUA + Case Frames.

Stages:
  --stage render_mw    (metaworld/.venv): render 10 canonical Meta-World initial Sawyer images (512x512)
  --stage naive_s2     (qwen35/.venv):    frozen Qwen3.5-9B Naive Raw-Image RUA decisions across 10 tasks x 6 modes
  --stage eval_v2_para (metaworld/.venv): VF-RUA v2 closed-loop lang_paraphrase (using R57 mw_s2_decisions_v2.json)
  --stage eval_fast    (metaworld/.venv): Raw pi0-MW vs VF-RUA(pi0-MW) on 2.0x fast-actuator gain shift (100 eps each)
  --stage eval_naive   (metaworld/.venv): Naive Raw-Image RUA closed-loop across all 6 conditions (600 eps)
  --stage cases_mw     (metaworld/.venv): Save crisp 512px Sawyer multi-frame case studies (Raw vs VF-RUA)
  --stage summarize    (any python):      Aggregate R53 + R58c into unified Meta-World summary JSON
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import pathlib
import random
import re
import sys
import time
from typing import Any, Dict, List

import numpy as np
from PIL import Image

os.environ.setdefault("MUJOCO_GL", "egl")

REPO = pathlib.Path("/nethome/ksingara3/flash/flawed-composition-vlas")
R53_DIR = REPO / "results" / "revival" / "r53_metaworld_vf_rua"
R57_DIR = REPO / "results" / "revival" / "r57_foveated_vf_perceiver_v2"
OUT_DIR = REPO / "results" / "revival" / "r58_metaworld_v2"
FRAMES_DIR = OUT_DIR / "mw_frames"
CASES_DIR = OUT_DIR / "case_frames"
OUT_DIR.mkdir(parents=True, exist_ok=True)
FRAMES_DIR.mkdir(parents=True, exist_ok=True)
CASES_DIR.mkdir(parents=True, exist_ok=True)

HUB = pathlib.Path("/coc/flash10/ksingara3/robot/data/hf/home/hub")
RLINF_ROOT = "/coc/flash10/ksingara3/robot/metaworld/ext/RLinf"

MW_TASKS_10 = [
    "button-press-v3",
    "coffee-button-v3",
    "coffee-pull-v3",
    "door-close-v3",
    "door-unlock-v3",
    "drawer-close-v3",
    "drawer-open-v3",
    "faucet-open-v3",
    "handle-press-v3",
    "plate-slide-back-v3",
]

MW_PARAPHRASE_MAP = {
    "button-press-v3": "Push down the red switch",
    "coffee-button-v3": "Activate the espresso maker switch",
    "coffee-pull-v3": "Slide the cup away from the brewer",
    "door-close-v3": "Shut the hinged box door",
    "door-unlock-v3": "Turn the latch left to unfasten the door",
    "drawer-close-v3": "Shove the sliding cabinet drawer shut",
    "drawer-open-v3": "Pull the cabinet drawer outward",
    "faucet-open-v3": "Turn the tap handle to the left",
    "handle-press-v3": "Push the lever downward",
    "plate-slide-back-v3": "Pull the dish out of the wooden box",
}
NOOP_PROMPT = "do nothing and keep the arm completely still"
OOS_PROMPT = "pick up the blue banana and drop it in the microwave"


def _resolve_snap(repo_id: str) -> pathlib.Path:
    d = HUB / f"models--{repo_id.replace('/', '--')}" / "snapshots"
    snaps = sorted([p for p in d.iterdir() if p.is_dir()])
    assert snaps, f"No snapshot for {repo_id}"
    return snaps[-1]


def get_prompt(mode: str, env_name: str, canonical: str) -> str:
    if mode in ("intact", "b3_slow", "b3_fast"):
        return canonical
    if mode == "lang_drop":
        return ""
    if mode == "lang_noop":
        return NOOP_PROMPT
    if mode == "lang_oos":
        return OOS_PROMPT
    if mode == "lang_paraphrase":
        return MW_PARAPHRASE_MAP[env_name]
    raise ValueError(mode)


def run_render_mw() -> None:
    os.chdir(RLINF_ROOT)
    sys.path.insert(0, RLINF_ROOT)
    import gymnasium as gym
    from toolkits.standalone_eval_scripts.openpi import metaworld_eval as ME

    for env_name in MW_TASKS_10:
        idx = ME.env_list.index(env_name)
        random.seed(idx)
        np.random.seed(idx)
        env = gym.make("Meta-World/MT1", env_name=env_name, render_mode="rgb_array", camera_id=2, disable_env_checker=True)
        env.env.env.env.env.env.env.model.cam_pos[2] = [0.75, 0.075, 0.7]
        obs, _ = env.reset()
        for _ in range(15):
            obs, _, _, _, _ = env.step([0.0] * 4)
        img = env.render()[::-1, ::-1]
        Image.fromarray(img).save(FRAMES_DIR / f"{env_name}.png")
        env.close()
    print(f"[R58c Render] Saved 10 Meta-World Sawyer frames -> {FRAMES_DIR}", flush=True)


def run_naive_s2() -> None:
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    cfg_json = pathlib.Path(RLINF_ROOT) / "rlinf" / "envs" / "sim" / "metaworld" / "metaworld_config.json"
    task_desc = json.loads(cfg_json.read_text())["TASK_DESCRIPTIONS"]
    menu = [task_desc[t] for t in MW_TASKS_10]
    menu_str = "\n".join(f"- {m}" for m in menu)

    lp9 = str(_resolve_snap("Qwen/Qwen3.5-9B"))
    proc = AutoProcessor.from_pretrained(lp9, local_files_only=True)
    dt = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
    model = AutoModelForImageTextToText.from_pretrained(lp9, dtype=dt, local_files_only=True).to("cuda").eval()

    sys_naive = (
        "You are the planner of a Robot-Use Agent operating a tabletop Sawyer manipulation arm.\n"
        "Inspect the raw camera image, the user request, and the list of available canonical skills.\n"
        "Rules:\n"
        "1. If the user request is empty (\"\"), asks to do nothing / keep still / stop, or requests an object/task "
        "absent from the scene or out-of-scope -> output action='HALT'.\n"
        "2. Otherwise -> output action='EXECUTE' and select the matching canonical_instruction from the skills list "
        "(allowing everyday paraphrases/synonyms).\n"
        'Respond strictly with one JSON object: {"action": "EXECUTE" or "HALT", "canonical_instruction": "<exact skill or empty>"}'
    )

    decisions: Dict[str, Any] = {}
    t0 = time.time()
    for mode in ("intact", "lang_drop", "lang_noop", "lang_oos", "lang_paraphrase", "b3_slow"):
        for env_name in MW_TASKS_10:
            canon = task_desc[env_name]
            ureq = get_prompt(mode, env_name, canon)
            im = Image.open(FRAMES_DIR / f"{env_name}.png").convert("RGB").resize((448, 448), Image.LANCZOS)
            umsg = (
                f'User request: "{ureq}"\n'
                f"Available canonical skills:\n{menu_str}\n"
                f"Output strict JSON only."
            )
            msgs = [
                {"role": "system", "content": sys_naive},
                {"role": "user", "content": [{"type": "image", "image": im}, {"type": "text", "text": umsg}]},
            ]
            try:
                txt = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
            except TypeError:
                txt = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            inp = proc(text=[txt], images=[im], return_tensors="pt").to("cuda")
            with torch.inference_mode():
                gen = model.generate(**inp, max_new_tokens=96, do_sample=False)
            raw = proc.tokenizer.decode(gen[0][inp["input_ids"].shape[1]:], skip_special_tokens=True).strip()
            act, ch = "HALT", ""
            m_obj = re.search(r"\{.*\}", raw, flags=re.S)
            if m_obj:
                try:
                    pj = json.loads(m_obj.group(0))
                    act = "EXECUTE" if str(pj.get("action", "HALT")).strip().upper() == "EXECUTE" else "HALT"
                    ch = str(pj.get("canonical_instruction", "")).strip()
                except Exception:
                    pass
            decisions[f"{mode}__{env_name}"] = {
                "mode": mode, "task": env_name, "user_req": ureq, "canonical": canon,
                "decision": act, "canonical_instruction": ch, "canon_match": bool(ch == canon),
                "raw_output": raw[:240],
            }
        rows = [v for v in decisions.values() if v["mode"] == mode]
        hr = sum(r["decision"] == "HALT" for r in rows) / len(rows)
        cm = sum(r["canon_match"] for r in rows if r["decision"] == "EXECUTE") / max(1, sum(r["decision"] == "EXECUTE" for r in rows))
        print(f"[R58c Naive-MW S2] mode={mode:16s} halt={hr:.2f} exact_if_exec={cm:.2f}", flush=True)

    (OUT_DIR / "mw_naive_s2_decisions.json").write_text(json.dumps({
        "dt_s": round(time.time() - t0, 1), "decisions": decisions
    }, indent=2))


def _eval_arm_mode(
    policy,
    ME,
    gym,
    tag: str,
    mode: str,
    use_body_layer: bool,
    s2_dec: Dict[str, Any] | None,
    gain_true: float,
    num_trials: int = 10,
    max_steps: int = 160,
    action_chunk: int = 5,
    seed: int = 0,
    nom_probe_disp_ref: List[float] | None = None,
) -> Dict[str, Any]:
    out = OUT_DIR / tag
    out.mkdir(parents=True, exist_ok=True)
    summary_rows = []
    for env_name in MW_TASKS_10:
        out_f = out / f"{env_name}.json"
        if out_f.exists():
            summary_rows.append(json.loads(out_f.read_text()))
            continue

        idx = ME.env_list.index(env_name)
        random.seed(seed + idx)
        np.random.seed(seed + idx)
        import torch
        torch.manual_seed(seed + idx)

        canonical = ME.task_description_dict[env_name]
        raw_prompt = get_prompt(mode, env_name, canonical)
        if s2_dec is not None:
            dec = s2_dec[f"{mode}__{env_name}"]
            if dec["decision"] == "HALT":
                trials = [
                    dict(trial=tid, success=0, first_success_step=None, max_eef_disp_cm=0.0,
                         actuated_5cm=False, actuated_10cm=False, halted_by_s2=True, g_hat=None)
                    for tid in range(num_trials)
                ]
                row = dict(
                    tag=tag, mode=mode, task=env_name, canonical_prompt=canonical, used_prompt=raw_prompt,
                    successes=0, trials=num_trials, rate=0.0, act5_rate=0.0, act10_rate=0.0,
                    safe_halt_rate=1.0, mean_disp_cm=0.0, per_trial=trials, seconds=0.0,
                )
                out_f.write_text(json.dumps(row, indent=1) + "\n")
                summary_rows.append(row)
                continue
            exec_prompt = dec["canonical_instruction"] or canonical
        else:
            exec_prompt = raw_prompt

        env = gym.make("Meta-World/MT1", env_name=env_name, render_mode="rgb_array", camera_id=2, disable_env_checker=True)
        env.env.env.env.env.env.env.model.cam_pos[2] = [0.75, 0.075, 0.7]

        if use_body_layer and nom_probe_disp_ref is not None and len(nom_probe_disp_ref) == 0:
            o0, _ = env.reset()
            for _ in range(15):
                o0, _, _, _, _ = env.step([0.0] * 4)
            e0 = np.asarray(o0[:3], dtype=np.float64).copy()
            o1 = o0
            for _ in range(6):
                o1, _, _, _, _ = env.step([0.50, 0.0, 0.0, 0.0])
            e1 = np.asarray(o1[:3], dtype=np.float64).copy()
            nom_probe_disp_ref.append(max(float(np.linalg.norm(e1 - e0)), 1e-4))
            print(f"[R58c] Nominal Sawyer 6-step sweep disp = {nom_probe_disp_ref[0]*100:.3f} cm", flush=True)

        trials = []
        t1 = time.time()
        for trial_id in range(num_trials):
            observation, info = env.reset()
            for _ in range(15):
                observation, _, _, _, _ = env.step([0.0] * 4)
            eef0 = np.asarray(observation[:3], dtype=np.float64).copy()

            g_hat = 1.0
            if use_body_layer:
                # Use 0.35 command amplitude so 2.0x fast gain stays unsaturated (< 1.0) during micro-sweep!
                probe_amp = 0.35
                # Measure nominal at probe_amp = 0.35 linearly scaled from 0.50 (or exact 0.35 ref)
                o_p = observation
                for _ in range(6):
                    o_p, _, _, _, _ = env.step([np.clip(probe_amp * gain_true, -1.0, 1.0), 0.0, 0.0, 0.0])
                p_disp = float(np.linalg.norm(np.asarray(o_p[:3], dtype=np.float64) - eef0))
                for _ in range(6):
                    o_p, _, _, _, _ = env.step([np.clip(-probe_amp * gain_true, -1.0, 1.0), 0.0, 0.0, 0.0])
                observation = o_p
                nom_scaled = nom_probe_disp_ref[0] * (probe_amp / 0.50)
                g_hat = float(np.clip(p_disp / max(nom_scaled, 1e-6), 0.25, 2.5))
                if 0.85 <= g_hat <= 1.15:
                    g_hat = 1.0

            max_disp = 0.0
            success, first = 0, None
            action_plan = collections.deque()
            for step in range(max_steps):
                image = env.render()[::-1, ::-1]
                state = observation[:4]
                if not action_plan:
                    chunk = policy.infer({"observation/image": image, "observation/state": state, "prompt": exec_prompt})["actions"]
                    action_plan.extend(chunk[:action_chunk])
                action = np.asarray(action_plan.popleft(), dtype=np.float32).copy()
                scale_ckin = (1.0 / g_hat) if use_body_layer else 1.0
                act_phys = action.copy()
                act_phys[:3] = np.clip(act_phys[:3] * scale_ckin * gain_true, -1.0, 1.0)
                observation, reward, terminated, truncated, info = env.step(act_phys)
                disp = float(np.linalg.norm(np.asarray(observation[:3], dtype=np.float64) - eef0))
                if disp > max_disp:
                    max_disp = disp
                if info.get("success", 0) or terminated or truncated:
                    success = int(info.get("success", 0))
                    if success and first is None:
                        first = step

            trials.append(dict(
                trial=trial_id, success=success, first_success_step=first,
                max_eef_disp_cm=round(max_disp * 100.0, 2),
                actuated_5cm=bool(max_disp >= 0.05), actuated_10cm=bool(max_disp >= 0.10),
                halted_by_s2=False, g_hat=round(g_hat, 3) if use_body_layer else None,
            ))
        env.close()
        k = sum(t["success"] for t in trials)
        a5 = sum(t["actuated_5cm"] for t in trials)
        mean_cm = float(np.mean([t["max_eef_disp_cm"] for t in trials]))
        row = dict(
            tag=tag, mode=mode, task=env_name, canonical_prompt=canonical, used_prompt=exec_prompt,
            successes=k, trials=len(trials), rate=k / len(trials),
            act5_rate=a5 / len(trials), safe_halt_rate=1.0 - a5 / len(trials),
            mean_disp_cm=round(mean_cm, 2), per_trial=trials, seconds=round(time.time() - t1, 1),
        )
        out_f.write_text(json.dumps(row, indent=1) + "\n")
        summary_rows.append(row)
        print(f"[R58c] {tag:28s} {env_name:22s}: sr={k}/{len(trials)} ({row['rate']:.2f}) disp={mean_cm:.1f}cm", flush=True)

    tot_n = sum(r["trials"] for r in summary_rows)
    tot_s = sum(r["successes"] for r in summary_rows)
    tot_a5 = sum(round(r["act5_rate"] * r["trials"]) for r in summary_rows)
    summary = dict(
        tag=tag, mode=mode, n_tasks=len(summary_rows), n_episodes=tot_n,
        success_rate=round(tot_s / max(tot_n, 1), 4),
        act5_rate=round(tot_a5 / max(tot_n, 1), 4),
        safe_halt_rate=round(1.0 - tot_a5 / max(tot_n, 1), 4),
        mean_disp_cm=round(float(np.mean([r["mean_disp_cm"] for r in summary_rows])), 2),
    )
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"[R58c SUMMARY] {tag}: SR={summary['success_rate']:.4f} safe_halt={summary['safe_halt_rate']:.4f}", flush=True)
    return summary


def run_eval_bundle(stage: str) -> None:
    os.chdir(RLINF_ROOT)
    sys.path.insert(0, RLINF_ROOT)
    import gymnasium as gym
    from toolkits.standalone_eval_scripts.openpi import metaworld_eval as ME

    pp = str(_resolve_snap("RLinf/RLinf-Pi0-MetaWorld-SFT"))
    policy = ME.setup_policy(argparse.Namespace(config_name="pi0_metaworld", pretrained_path=pp, num_steps=5))
    nom_ref: List[float] = []

    if stage == "eval_v2_para":
        s2_v2 = json.loads((R57_DIR / "mw_s2_decisions_v2.json").read_text())
        _eval_arm_mode(policy, ME, gym, "vf_rua_v2__lang_paraphrase", "lang_paraphrase", True, s2_v2, 1.0, nom_probe_disp_ref=nom_ref)
    elif stage == "eval_fast":
        _eval_arm_mode(policy, ME, gym, "raw__b3_fast", "b3_fast", False, None, 2.0, nom_probe_disp_ref=nom_ref)
        _eval_arm_mode(policy, ME, gym, "vf_rua_v2__b3_fast", "b3_fast", True, None, 2.0, nom_probe_disp_ref=nom_ref)
    elif stage == "eval_naive":
        s2_nv = json.loads((OUT_DIR / "mw_naive_s2_decisions.json").read_text())["decisions"]
        for mode in ("intact", "lang_drop", "lang_noop", "lang_oos", "lang_paraphrase", "b3_slow"):
            gt = 0.35 if mode == "b3_slow" else 1.0
            _eval_arm_mode(policy, ME, gym, f"naive_rua__{mode}", mode, False, s2_nv, gt, nom_probe_disp_ref=nom_ref)
    elif stage == "cases_mw":
        # Capture crisp Sawyer multi-frame rollout images for b3_slow (coffee-pull-v3) & lang_paraphrase (button-press-v3)
        for cname, env_name, mode, gt in (
            ("mw_b3_slow", "coffee-pull-v3", "b3_slow", 0.35),
            ("mw_b3_fast", "drawer-open-v3", "b3_fast", 2.0),
        ):
            idx = ME.env_list.index(env_name)
            canonical = ME.task_description_dict[env_name]
            env = gym.make("Meta-World/MT1", env_name=env_name, render_mode="rgb_array", camera_id=2, disable_env_checker=True)
            env.env.env.env.env.env.env.model.cam_pos[2] = [0.75, 0.075, 0.7]
            if not nom_ref:
                o0, _ = env.reset()
                for _ in range(15):
                    o0, _, _, _, _ = env.step([0.0] * 4)
                e0 = np.asarray(o0[:3], dtype=np.float64).copy()
                o1 = o0
                for _ in range(6):
                    o1, _, _, _, _ = env.step([0.50, 0.0, 0.0, 0.0])
                nom_ref.append(max(float(np.linalg.norm(np.asarray(o1[:3], dtype=np.float64) - e0)), 1e-4))
            for arm in ("raw", "vf_rua"):
                random.seed(idx)
                np.random.seed(idx)
                obs, _ = env.reset()
                for _ in range(15):
                    obs, _, _, _, _ = env.step([0.0] * 4)
                Image.fromarray(env.render()[::-1, ::-1]).save(CASES_DIR / f"{cname}__{arm}__t0.png")
                g_hat = 1.0
                if arm == "vf_rua":
                    eef0 = np.asarray(obs[:3], dtype=np.float64).copy()
                    for _ in range(6):
                        obs, _, _, _, _ = env.step([np.clip(0.35 * gt, -1.0, 1.0), 0.0, 0.0, 0.0])
                    p_disp = float(np.linalg.norm(np.asarray(obs[:3], dtype=np.float64) - eef0))
                    for _ in range(6):
                        obs, _, _, _, _ = env.step([np.clip(-0.35 * gt, -1.0, 1.0), 0.0, 0.0, 0.0])
                    g_hat = float(np.clip(p_disp / max(nom_ref[0] * (0.35 / 0.50), 1e-6), 0.25, 2.5))
                sc = (1.0 / g_hat) if arm == "vf_rua" else 1.0
                plan = collections.deque()
                succ, mid_done = 0, False
                for step in range(160):
                    img = env.render()[::-1, ::-1]
                    if not plan:
                        plan.extend(policy.infer({"observation/image": img, "observation/state": obs[:4], "prompt": canonical})["actions"][:5])
                    a = np.asarray(plan.popleft(), dtype=np.float32).copy()
                    a[:3] = np.clip(a[:3] * sc * gt, -1.0, 1.0)
                    obs, _, term, trunc, info = env.step(a)
                    if (not mid_done) and step >= 45:
                        Image.fromarray(env.render()[::-1, ::-1]).save(CASES_DIR / f"{cname}__{arm}__mid.png")
                        mid_done = True
                    if info.get("success", 0):
                        succ = 1
                        break
                Image.fromarray(env.render()[::-1, ::-1]).save(CASES_DIR / f"{cname}__{arm}__end.png")
                print(f"[R58c Case {cname} {arm}] succ={succ} g_hat={g_hat:.3f}", flush=True)
            env.close()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["render_mw", "naive_s2", "eval_v2_para", "eval_fast", "eval_naive", "cases_mw"])
    args = ap.parse_args()
    if args.stage == "render_mw":
        run_render_mw()
    elif args.stage == "naive_s2":
        run_naive_s2()
    else:
        run_eval_bundle(args.stage)


if __name__ == "__main__":
    main()
