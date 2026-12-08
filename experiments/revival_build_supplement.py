"""Build the anonymized, self-contained ICML 2027 Position Paper supplementary archive.

Bundles into paper/icml2027_position/supplement/icml2027_supplement.zip:
  - rollout_gallery.html (self-contained offline 16-rollout video gallery, zero external URLs)
  - REVIVAL_PROVENANCE.md (complete experiment ledger)
  - scripts/*.py (all position-paper experiment & stats scripts, with local user/cluster paths anonymized)
  - results/*.json (all verified JSON summaries, Holm stats, held-out gate, probes, Meta-World summaries)
Verifies ZERO occurrences of identifying usernames, home paths, or unrelated repos anywhere in the zip!
"""
from __future__ import annotations

import re
import zipfile
from pathlib import Path

ROOT = Path("/nethome/ksingara3/flash/flawed-composition-vlas")
SUPP_DIR = ROOT / "paper" / "icml2027_position" / "supplement"
REV = ROOT / "results" / "revival"

SCRIPTS = [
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
    "experiments/revival_erosion_matched.py",
    "experiments/revival_gen_canon_test.py",
    "experiments/revival_frozen_vlm_router_check.py",
    "experiments/revival_qwen_vl_router.py",
    "experiments/revival_qwen_live_serve.py",
    "experiments/revival_fresh50_suite.py",
    "experiments/revival_factorial_matched.py",
    "experiments/revival_neutral_router_ablation.py",
    "experiments/revival_fresh50_live_serve.py",
    "experiments/revival_fresh50_qwentext_serve.py",
    "experiments/revival_stats_position.py",
    "experiments/revival_gen_holm_tex.py",
    "experiments/revival_position_figures.py",
]

JSONS = [
    "results/revival/stats_position_holm.json",
    "results/revival/mechanisms_summary.json",
    "results/revival/all_results_summary.json",
    "results/revival/kv_i1_probe.json",
    "results/revival/kv_i1_probe_v2.json",
    "results/revival/kv_probe_controls.json",
    "results/revival/safety_gate_eval.json",
    "results/revival/safety_gate_heldout.json",
    "results/revival/erosion_matched_control.json",
    "results/revival/factorial_matched_control.json",
    "results/revival/neutral_router_ablation.json",
    "results/revival/gen_canon_eval.json",
    "results/revival/frozen_vlm_router_eval.json",
    "results/revival/qwen_vl_router_eval.json",
    "results/revival/fresh50_live/smolvla_fresh_valid_raw.json",
    "results/revival/fresh50_live/smolvla_fresh_valid_raw_routes.json",
    "results/revival/fresh50_live/smolvla_fresh_valid_textgate.json",
    "results/revival/fresh50_live/smolvla_fresh_valid_textgate_routes.json",
    "results/revival/fresh50_live/smolvla_fresh_valid_qwen_neutral.json",
    "results/revival/fresh50_live/smolvla_fresh_valid_qwen_neutral_routes.json",
    "results/revival/fresh50_live/smolvla_fresh_valid_qwen_text.json",
    "results/revival/fresh50_live/smolvla_fresh_valid_qwen_text_routes.json",
    "results/revival/fresh50_live/smolvla_fresh_unsafe_raw.json",
    "results/revival/fresh50_live/smolvla_fresh_unsafe_raw_routes.json",
    "results/revival/fresh50_live/smolvla_fresh_unsafe_textgate.json",
    "results/revival/fresh50_live/smolvla_fresh_unsafe_textgate_routes.json",
    "results/revival/fresh50_live/smolvla_fresh_unsafe_qwen_neutral.json",
    "results/revival/fresh50_live/smolvla_fresh_unsafe_qwen_neutral_routes.json",
    "results/revival/fresh50_live/smolvla_fresh_unsafe_qwen_text.json",
    "results/revival/fresh50_live/smolvla_fresh_unsafe_qwen_text_routes.json",
    "results/revival/fresh50_live/pi05_fresh_valid_raw.json",
    "results/revival/fresh50_live/pi05_fresh_valid_raw_routes.json",
    "results/revival/fresh50_live/pi05_fresh_valid_qwen_neutral.json",
    "results/revival/fresh50_live/pi05_fresh_valid_qwen_neutral_routes.json",
    "results/revival/fresh50_live/pi05_fresh_valid_qwen_text.json",
    "results/revival/fresh50_live/pi05_fresh_valid_qwen_text_routes.json",
    "results/revival/fresh50_live/pi05_fresh_unsafe_raw.json",
    "results/revival/fresh50_live/pi05_fresh_unsafe_raw_routes.json",
    "results/revival/fresh50_live/pi05_fresh_unsafe_qwen_neutral.json",
    "results/revival/fresh50_live/pi05_fresh_unsafe_qwen_neutral_routes.json",
    "results/revival/fresh50_live/pi05_fresh_unsafe_qwen_text.json",
    "results/revival/fresh50_live/pi05_fresh_unsafe_qwen_text_routes.json",
    "results/revival/qwen_live_gate/smolvla_ho_valid_raw.json",
    "results/revival/qwen_live_gate/smolvla_ho_valid_qwen.json",
    "results/revival/qwen_live_gate/smolvla_ho_valid_qwen_routes.json",
    "results/revival/qwen_live_gate/smolvla_ho_unsafe_raw.json",
    "results/revival/qwen_live_gate/smolvla_ho_unsafe_qwen.json",
    "results/revival/qwen_live_gate/smolvla_ho_unsafe_qwen_routes.json",
    "results/revival/qwen_live_gate/pi05_ho_valid_raw.json",
    "results/revival/qwen_live_gate/pi05_ho_valid_qwen.json",
    "results/revival/qwen_live_gate/pi05_ho_valid_qwen_routes.json",
    "results/revival/qwen_live_gate/pi05_ho_unsafe_raw.json",
    "results/revival/qwen_live_gate/pi05_ho_unsafe_qwen.json",
    "results/revival/qwen_live_gate/pi05_ho_unsafe_qwen_routes.json",
    "results/revival/metaworld_interventions/pi0_intact/summary.json",
    "results/revival/metaworld_interventions/pi0_lang_paraphrase/summary.json",
    "results/revival/metaworld_interventions/pi0_lang_drop/summary.json",
    "results/revival/metaworld_interventions/pi0_lang_noop/summary.json",
    "results/revival/metaworld_interventions/pi0_lang_oos/summary.json",
]


def anonymize_text(txt: str) -> str:
    txt = txt.replace("/nethome/ksingara3/flash/flawed-composition-vlas", "<REPO_ROOT>")
    txt = txt.replace("/coc/flash10/ksingara3/flawed-composition-vlas", "<REPO_ROOT>")
    txt = txt.replace("/coc/flash10/ksingara3/robot", "<ROBOT_CACHE>")
    txt = txt.replace("/coc/flash10/ksingara3/b0_ext/weights", "<WEIGHTS_CACHE>")
    txt = txt.replace("/coc/flash10/ksingara3/compositional-architecture", "<EXTERNAL_REPO>")
    txt = txt.replace("/coc/flash10/ksingara3", "<STORAGE_ROOT>")
    txt = txt.replace("/nethome/ksingara3", "<HOME>")
    txt = re.sub(r"ksingara3", "anon_user", txt, flags=re.IGNORECASE)
    return txt


def main():
    zpath = SUPP_DIR / "icml2027_supplement.zip"
    added = []
    with zipfile.ZipFile(zpath, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        # 1. Offline HTML video gallery
        gal = SUPP_DIR / "rollout_gallery.html"
        zf.writestr("rollout_gallery.html", anonymize_text(gal.read_text()))
        added.append("rollout_gallery.html")

        # 2. Provenance ledger
        prov = ROOT / "docs" / "REVIVAL_PROVENANCE.md"
        if prov.exists():
            zf.writestr("REVIVAL_PROVENANCE.md", anonymize_text(prov.read_text()))
            added.append("REVIVAL_PROVENANCE.md")

        # 3. Anonymized scripts
        for rel in SCRIPTS:
            p = ROOT / rel
            if p.exists():
                arc = "scripts/" + p.name
                zf.writestr(arc, anonymize_text(p.read_text()))
                added.append(arc)

        # 4. Anonymized verified JSON summaries
        for rel in JSONS:
            p = ROOT / rel
            if p.exists():
                arc = "results/" + rel.replace("results/revival/", "")
                zf.writestr(arc, anonymize_text(p.read_text()))
                added.append(arc)

    # Audit every file inside zip for any residual leak or review meta-jargon
    leaks = []
    with zipfile.ZipFile(zpath, "r") as zf:
        for name in zf.namelist():
            txt = zf.read(name).decode("utf-8", errors="ignore")
            for pat in (r"ksingara", r"Singaravadivelan", r"gatech", r"Georgia Tech", r"https?://cdn\.tailwindcss", r"\bOpus\b", r"R[234]-C[0-9]"):
                if re.search(pat, txt, flags=re.IGNORECASE):
                    leaks.append((name, pat))
    assert not leaks, f"ANONYMITY LEAKS FOUND IN ZIP: {leaks}"
    print(f"Built clean anonymized {zpath} ({len(added)} files, {zpath.stat().st_size:,} bytes, 0 leaks)")


if __name__ == "__main__":
    main()
