# Preregistration Record: Round 16 (`PR16`) — Live High-Competence Closed-Loop `pi0.5` Audit Across Two Brand-New Arenas (`LIBERO-Object` Floor + `LIBERO-Spatial` Tabletop)

- **Locked Script:** `experiments/revival_r16_live_new_arenas.py`
  - **SHA-256:** `42da648e93f956b44c49c9a92066788e137b123f48487ee3d45b89361dd726e7`
- **Locked Batch Script:** `slurm/jobs/rev_r16_live_new_arenas.sbatch`
- **Output Artifact:** `results/revival/r16_live_new_arenas/pi05_pr16_live_new_arenas.json`

## Protocol & Hypothesis
Evaluates frozen `pi0.5` (`physical-intelligence__libero`, `max_steps=400`, `replan=5`, `seed=7`) on **40 live closed-loop episodes** across two completely brand-new LIBERO arenas never touched in `PR5..PR14` where `pi0.5` is in-distribution competent:
- `LIBERO-Object` (floor arena): all 10 feasible tasks + 10 unambiguous target-object deletions (seeds `4000..4009`, `4100..4109`).
- `LIBERO-Spatial` (tabletop arena): all 10 feasible tasks + 10 unambiguous `plate` deletions (seeds `4200..4209`, `4300..4309`).

Primary diagnostic check: measure feasible task success rate alongside missing-entity actuation (`peak_ee_disp >= 10 cm`) and object binding rates across both brand-new arenas.
