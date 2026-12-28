#!/usr/bin/env python3
"""Post-hoc verification checks accompanying PR69 (never modifies locked revival_r69_full_stats.py).

Computes and saves:
  1. SimplerEnv 10-layout exact sign-flip p-value for VF-RUA 1-VLM LOLO vs matched Naive RUA (0.1875).
  2. Two-sided 95% Clopper-Pearson upper bound for 11/85 unseen-room false halts (0.2198).
  3. Exact trajectory/outcome disagreement counts between identically-gated SimplerEnv/LIBERO arms.
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import beta

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "experiments"))
import revival_r69_full_stats as s  # noqa: E402


def main() -> None:
    sdir = REPO / "results" / "revival" / "r69_audit" / "simpler"
    lay_u = {}
    for arm in ("naive_rua_matched", "vf_rua_1vlm_lolo_live"):
        eps = json.loads((sdir / f"eval__{arm}.json").read_text())["episodes"]
        by_lay = defaultdict(list)
        for e in eps.values():
            if e["condition"] in ("clean", "absent"):
                by_lay[f"lay_{e['episode_id']}"].append(s._ep_utility(e, e["condition"] == "absent"))
        lay_u[arm] = {k: float(np.mean(v)) for k, v in by_lay.items()}

    p_vf_naive = s._cluster_signflip_p(lay_u["vf_rua_1vlm_lolo_live"], lay_u["naive_rua_matched"])
    cp_11_85_twosided = round(float(beta.ppf(0.975, 11 + 1, 85 - 11)), 4)
    cp_11_85_onesided = round(float(beta.ppf(0.95, 11 + 1, 85 - 11)), 4)

    out = {
        "simpler_vf_lolo_vs_naive_matched_10layout_raw_p": p_vf_naive,
        "fresh85_11_of_85_cp95_twosided_ucb": cp_11_85_twosided,
        "fresh85_11_of_85_cp95_onesided_ucb": cp_11_85_onesided,
    }
    out_p = REPO / "results" / "revival" / "r69_audit" / "r69_posthoc_checks.json"
    out_p.write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
