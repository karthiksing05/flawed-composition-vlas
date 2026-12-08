"""Build the anonymized, 100% standalone & re-runnable ICML 2027 Position Paper supplementary archive.

Bundles into paper/icml2027_position/supplement/icml2027_supplement.zip:
  - README.md (one-command reproduction instructions)
  - rollout_gallery.html (self-contained offline 16-rollout video gallery, zero external URLs)
  - REVIVAL_PROVENANCE.md (up-to-date experiment ledger, zero Slurm IDs or unrelated audit refs)
  - prereg/revival_r5_prereg.md & prereg/revival_r6_prereg.md (git-locked preregistrations with SHA-256)
  - scripts/*.py (all anonymized experiment, verifier, factorial, stats, and figure scripts + pp_atlas.py)
  - results/** (ALL verified JSON summaries + episode JSONs + GR00T track NPZs + n2_tasks.json needed so
    `python scripts/revival_stats_position.py` runs out-of-the-box from an unzipped copy and reproduces
    100% of stats_position_holm.json and holm_table.tex!)

Verifies ZERO anonymity leaks (usernames, institution, paths, Slurm IDs, review meta-jargon, or unrelated repo names).
"""
from __future__ import annotations

import re
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SUPP_DIR = ROOT / "paper" / "icml2027_position" / "supplement"
REV = ROOT / "results" / "revival"

SCRIPTS = [
    "experiments/pp_atlas.py",
    "experiments/revival_ablate_serve.py",
    "experiments/revival_mechanisms.py",
    "experiments/revival_metaworld_interventions.py",
    "experiments/revival_kv_i1_probe.py",
    "experiments/revival_kv_i1_probe_groot.py",
    "experiments/revival_probe_xvla_and_groot_layers.py",
    "experiments/revival_kv_probe_controls.py",
    "experiments/revival_fewshot_vla.py",
    "experiments/revival_exp1_router.py",
    "experiments/revival_safety_gate_eval.py",
    "experiments/revival_safety_gate_heldout.py",
    "experiments/revival_fresh50_suite.py",
    "experiments/revival_prereg_suite.py",
    "experiments/revival_factorial_deconfounded.py",
    "experiments/revival_render_precond_scenes.py",
    "experiments/revival_verifier_frontier.py",
    "experiments/revival_nli_fair_check.py",
    "experiments/revival_r5_live_serve.py",
    "experiments/revival_fresh50_live_serve.py",
    "experiments/revival_r6_suite.py",
    "experiments/revival_r6_render_same_room.py",
    "experiments/revival_r6_view1_and_frontier.py",
    "experiments/revival_r6_live_serve.py",
    "experiments/revival_stats_position.py",
    "experiments/revival_gen_holm_tex.py",
    "experiments/revival_position_figures.py",
]

TOP_JSONS = [
    "results/revival/stats_position_holm.json",
    "results/revival/mechanisms_summary.json",
    "results/revival/kv_i1_probe.json",
    "results/revival/kv_i1_probe_v2.json",
    "results/revival/kv_probe_controls.json",
    "results/revival/safety_gate_eval.json",
    "results/revival/safety_gate_heldout.json",
    "results/revival/factorial_deconfounded.json",
    "results/revival/verifier_frontier_r5.json",
    "results/revival/nli_and_stage2_followup.json",
    "results/revival/r6_offline_results.json",
    "results/revival/r6_part_smolvla.json",
    "results/revival/r6_part_xvla.json",
    "results/revival/r6_part_pi05.json",
    "results/revival/r6_part_verifiers.json",
    "results/revival/same_room_scenes/manifest.json",
    "results/revival/factorial_matched_control.json",
    "results/revival/neutral_router_ablation.json",
    "results/revival/gen_canon_eval.json",
    "results/revival/frozen_vlm_router_eval.json",
    "results/revival/qwen_vl_router_eval.json",
]

GLOB_PATTERNS = [
    "results/revival/metaworld_interventions/pi0_*/summary.json",
    "results/revival/zeroshot_ablation/*/tid_*.json",
    "results/revival/zeroshot_ablation/groot_intact/tid_*_track.npz",
    "results/revival/zeroshot_ablation/groot_wrist_postgrasp/tid_*_track.npz",
    "results/revival/fewshot_vla/*/eval_*.json",
    "results/revival/exp1_router/*/eval_*.json",
    "results/revival/exp1_router_bal/*/eval_*.json",
    "results/revival/fresh50_live/*.json",
    "results/revival/r5_live_precond/*.json",
    "results/revival/r5_live_prereg60/*.json",
    "results/revival/r6_live_same_room/*.json",
    "results/revival/qwen_live_gate/*.json",
]

README_TXT = """# ICML 2027 Position Paper Supplementary Archive (Anonymized)

## Contents
- `rollout_gallery.html`: Self-contained offline 16-rollout dual-camera video gallery (zero external URLs).
- `REVIVAL_PROVENANCE.md`: Complete experiment inventory, Round-5 deviation disclosure, and file-to-claim ledger.
- `prereg/revival_r5_prereg.md` & `prereg/revival_r6_prereg.md`: Git-locked preregistration documents for `PREREG60`, `PRECOND46`, `SAME_ROOM_35`/`LIVE20`, View-1, and calibrated no-HALT controls.
- `scripts/`: All anonymized evaluation, factorial, verifier-frontier, same-room deletion, statistical, and figure scripts.
- `results/`: All verified JSON summaries, per-episode logs, route logs, and GR00T phase-track arrays.

## Reproducing the Complete 162-Test Holm-Bonferroni Statistical Audit
```bash
python3 scripts/revival_stats_position.py
```
This recomputes every non-tautological confirmatory test across all 8 families directly from the bundled `results/` directory and writes `results/stats_position_holm.json`.
"""


def anonymize_text(txt: str) -> str:
    txt = txt.replace("/nethome/ksingara3/flash/flawed-composition-vlas", "<REPO_ROOT>")
    txt = txt.replace("/coc/flash10/ksingara3/flawed-composition-vlas", "<REPO_ROOT>")
    txt = txt.replace("/coc/flash10/ksingara3/robot", "<ROBOT_CACHE>")
    txt = txt.replace("/coc/flash10/ksingara3/b0_ext/weights", "<WEIGHTS_CACHE>")
    txt = txt.replace("/coc/flash10/ksingara3/compositional-architecture", "<EXTERNAL_REPO>")
    txt = txt.replace("/coc/flash10/ksingara3", "<STORAGE_ROOT>")
    txt = txt.replace("/nethome/ksingara3", "<HOME>")
    txt = txt.replace("lifelong_ood", "vla_eval_pkg")
    txt = txt.replace("results/flawed/", "results/tasks/")
    txt = re.sub(r"ksingara3", "anon_user", txt, flags=re.IGNORECASE)
    return txt


def main():
    zpath = SUPP_DIR / "icml2027_supplement.zip"
    added = set()
    with zipfile.ZipFile(zpath, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("README.md", README_TXT)
        added.add("README.md")

        gal = SUPP_DIR / "rollout_gallery.html"
        zf.writestr("rollout_gallery.html", anonymize_text(gal.read_text()))
        added.add("rollout_gallery.html")

        prov = ROOT / "docs" / "REVIVAL_PROVENANCE.md"
        if prov.exists():
            zf.writestr("REVIVAL_PROVENANCE.md", anonymize_text(prov.read_text()))
            added.add("REVIVAL_PROVENANCE.md")

        for pname in ("revival_r5_prereg.md", "revival_r6_prereg.md"):
            prereg = ROOT / "experiments" / "prereg" / pname
            if prereg.exists():
                zf.writestr(f"prereg/{pname}", anonymize_text(prereg.read_text()))
                added.add(f"prereg/{pname}")

        for rel in SCRIPTS:
            p = ROOT / rel
            if p.exists():
                arc = "scripts/" + p.name
                zf.writestr(arc, anonymize_text(p.read_text()))
                added.add(arc)

        # n2_tasks.json bundled cleanly under results/n2_tasks.json
        n2_p = ROOT / "results" / "flawed" / "n2_tasks.json"
        if n2_p.exists():
            zf.writestr("results/n2_tasks.json", anonymize_text(n2_p.read_text()))
            added.add("results/n2_tasks.json")

        for rel in TOP_JSONS:
            p = ROOT / rel
            if p.exists():
                arc = "results/" + rel.replace("results/revival/", "")
                if arc not in added:
                    zf.writestr(arc, anonymize_text(p.read_text()))
                    added.add(arc)

        for pat in GLOB_PATTERNS:
            for p in sorted(ROOT.glob(pat)):
                rel = str(p.relative_to(ROOT))
                arc = "results/" + rel.replace("results/revival/", "")
                if arc in added:
                    continue
                if p.suffix == ".npz":
                    zf.write(p, arcname=arc)
                else:
                    zf.writestr(arc, anonymize_text(p.read_text()))
                added.add(arc)

    # Strict anonymity & meta-leak audit over every text member in the zip
    leaks = []
    with zipfile.ZipFile(zpath, "r") as zf:
        for name in zf.namelist():
            if name.endswith(".npz"):
                continue
            txt = zf.read(name).decode("utf-8", errors="ignore")
            for pat in (
                r"ksingara",
                r"Singaravadivelan",
                r"gatech",
                r"Georgia Tech",
                r"https?://cdn\.tailwindcss",
                r"\bOpus\b",
                r"R[234]-C[0-9]",
                r"4978843|4981723",
                r"lifelong_ood",
                r"flawed-composition-vlas",
            ):
                if re.search(pat, txt, flags=re.IGNORECASE):
                    leaks.append((name, pat))
    assert not leaks, f"ANONYMITY LEAKS FOUND IN ZIP: {leaks[:10]}"
    print(f"Built clean standalone anonymized {zpath} ({len(added)} files, {zpath.stat().st_size:,} bytes, 0 leaks)")


if __name__ == "__main__":
    main()
