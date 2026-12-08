# Project status: UNFINISHED, discontinued 2026-12-02

The goal (failure atlas + failure predictor + architectural repair across many benchmarks and VLAs, ending in a finished paper) is discontinued by the author. Nothing here is a finished or submitted result.

## Where it stopped
- **Atlas (LIBERO, 5 frozen VLAs):** Finding A in paper/icml2027 (cue-routed place/carry/grasp failures on new pairings).
- **Cross-benchmark audit (registered, experiments/prereg/xb_pred.txt):** MESA, BiMESA, RoboCasa365, RoboTwin 2.0; 12 model-benchmark pairs, 25,860 episodes. None of x1-x5, p1, p2 held as registered. Final read: results/bench/xb/read_main_fix2.json (read_main.json had a p1 baseline sign bug; fix1 omitted BiMESA from p2). Deviations: docs/notes/xb_status.md.
- **Exploratory follow-ups:** docs/notes/xb_deep_mesa.md, xb_deep_rcrt.md, xb_gsplit.md. Failure off LIBERO is mostly a property of the task (missed grasps on articulated / multi-step / microwave tasks), not of the pairing.
- **Failure predictor:** LIBERO-fitted v1 does not transfer. Cross-model cell prior registered (experiments/prereg/xb_supp_pi0fast.txt, pred_cellprior.json) but never tested: the pi0-FAST supplement was cancelled at ~1,330 partner episodes, before its prediction file and held-out rollouts.
- **Repair:** LIBERO only, pi0 (Finding B, distilled head +.191 over four seeds). The MESA port (XR) stopped at gate g4 (servo arms 0/3, undiagnosed). docs/PLAN_GRASP.md (grasp-targeted repair) was drafted, Step 0 approved by the user, never run.
- **Paper:** paper/icml2027 builds (8-page body); last independent review 4/10 (docs/notes/review_1202_xb.md); title undecided.
- **Data problems known:** RoboCasa logger stored a frozen end-effector pose (class H unreliable there); MESA W rule may over-assign on drainer tasks.

## Storage cleared 2026-12-02 (user decision)
All checkpoints deleted: trained (robot/checkpoints_l90c, robot/bench/mesa/xr_ckpt) and downloaded released models (robot/openpi_cache, robot/bench/mesa/checkpoints, robot/bench/hf, RoboCasa and RoboTwin checkpoint folders, robot/groot, robot/smolvla, robot/flower). Trained arms cannot be re-run without retraining. Code, rollout logs, result JSONs, prereg files and the paper source are kept.

## Post-2026-12-05 Revival (Standalone ICML 2027 Position Paper)
Starting 2026-12-05, public checkpoints (`pi0`, `pi0.5`, `SmolVLA`, `X-VLA`, `GR00T N1.5`, `SmolVLM2-500M-Video-Instruct`) were re-downloaded to run controlled interventional diagnostics across LIBERO and Meta-World MT50 Sawyer for the standalone position paper `paper/icml2027_position/main.tex` (which excludes the discontinued `xb` 25,860-episode cross-benchmark audit above). See `docs/REVIVAL_PROVENANCE.md` for the full experiment inventory, scripts, and Holm-Bonferroni statistical audit.
