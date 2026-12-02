# XB status (pre-registration experiments/prereg/xb_pred.txt, commit 3b1bca90)

Scripts: `experiments/xb_cells.py`, `xb_roll_{mesa,robocasa,robotwin}.py`, `xb_serve_groot15.py`, `xb_predict.py`, `xb_read.py`, `xb_classes.py`; job scripts and the job id table in `docs/notes/xb_jobs/`
(`xb_jobids.tsv`). Logs: `/coc/flash10/ksingara3/.claude_tmp/pp/xb_*`. Outputs: `results/bench/xb/` (cells_*.json, reset/, roll/, rt_seeds/, rt_patched/, pred_*.json, read_main.json).
Ledger rows (written before any cell draw or rollout, job 4875946): `ledger/m3_prereg/m3_prereg__{mesa,bimesa,robocasa365,robotwin2}__xb__s0__3b1bca90.json`.

## Pipeline state
See the last section (updated by hand at each check).  Order followed: ledger -> cells -> policy-free checks (forced pair, placeability, expert-seed filter, reset-state pass) -> partner rollouts ->
predictions (before any held-out rollout; each held-out job refuses to start without `pred_<bench>.json`) -> held-out rollouts -> `xb_read.py`.

## Deviations and clarifications (every one is a choice the file did not fix, or a departure forced by the cluster)
1. **Dependencies.** `sbatch --dependency=afterok:...` is rejected on this cluster ("Job dependency problem") and `afterany` was not honoured (a job with `afterany` on pending jobs started at once).
   Held-out rollout jobs are therefore guarded inside the wrapper (`xb_roll_*.sh` exit 4 unless `results/bench/xb/pred_<bench>.json` exists) and are submitted only after the prediction job has finished.
   One premature `cells_robotwin_final.json` (6 cells, written by a job that ran before its prep jobs) was renamed `INVALID_premature_cells_robotwin_final.json` and regenerated; no rollout had read it (4 RoboTwin jobs submitted with that dependency were cancelled before starting).
2. **Lost jobs.** About 25 jobs that sacct still shows PENDING vanished from squeue; they were resubmitted by `docs/notes/xb_jobs/submit_stage1.sh` (episodes are resumable: an existing episode json is skipped).
3. **RoboCasa placeability check, first run invalid.** My snapshot code called `env.env` on a gym wrapper and every spawn "failed" with an AttributeError; the 0-cell output was renamed `INVALID_bug_cells_robocasa_final.json`
   and the check was rerun (job xb_rc_check2) with the unwrapped env.  Replacement logic is unchanged (3 resets, next draw).
4. **RoboCasa training data for the zero-count cells.** The held-out and partner cells are drawn from the 300-task human data (`pepijn223/robocasa_pretrain_human300_v4` audit), not the atomic-only mirror,
   because the released checkpoints also saw the composite tasks.  Cells are (object category, family) with the object forced by `obj_groups=<category>`.
5. **RoboCasa X-VLA (deksprime/xvla-base-robocasa-human300-ri) and the other models:** see "Models" below.
6. **RoboTwin expert filter.** The expert-solvable seeds per forced pair are found once, policy free (`xb_roll_robotwin.py --mode prep`: scan seeds from 100000, run the scripted expert, keep the first 10 it solves),
   and stored with the episode_info used for the language instruction; policy rollouts replay those seeds without re-running the expert.  The registered rule (same seeds for held-out and partner cells, expert failures skipped) is unchanged.
   Prep covers the first 24 draws per type; the first 20 feasible draws are the cells (`xb_cells.py robotwin_final`).
7. **v2 predictor not applied** (the file says "where the probe exists"; no language-attention probe exists for any xb model).  Both frozen files were hash-checked (6bd3f414, f00ec7c1).
8. **v1 features.** f_obj_targets / f_tgt_holders = training partner counts from the same inventory the cells use (log inside the frozen model); f_tc_conflict = the object has a trained partner receptacle other than the instructed one;
   geometry features use the xy distances at reset between the instructed object and the receptacles present in the scene (MESA: objects whose category contains a receptacle word; RoboCasa: fixtures); RoboTwin has no competing receptacle,
   so f_nearer_conf / f_near_margin / f_instr_rank take v1's impute values.  Where the instructed object or receptacle cannot be matched by name the episode takes impute values (matched share is logged in `pred_<bench>.json`).
   v0 cue vote = `fp_build.vote_score(votes, instruction, 2)` with votes {nearest receptacle: 1} + {each trained partner receptacle: +1}.  b2 score = 1 - base rate.
9. **Failure-class thresholds** (not in the file): lifted = 2 cm; held at the end = within 8 cm of the end effector (RoboTwin: still 2 cm above rest); on a non-instructed receptacle = within 10 cm xy of its centre
   (RoboCasa: inside half the fixture size + 5 cm).  See `experiments/xb_classes.py`.
10. **Python on the login node.** I ran one empty `python3 - <<EOF` heredoc by mistake while editing a file (no script, no memory use); everything else ran under sbatch.
11. **Unwanted smoke episodes.** The first MESA pi0.5 smoke job wrote 4 partner episodes into `roll/mesa/pi05/apple_tray_on`; they are valid partner episodes of the same protocol and are kept.

## Models (state at the first status check, 2026-11-26 ~04:40)
| Benchmark | Model | Server / env | State |
|---|---|---|---|
| xbM MESA | pi0, pi0.5, pi0-FAST | openpi venv + `openpi-mesa/src` on PYTHONPATH | partner rollouts running; pi0.5 partner complete (2,950 episodes) |
| xbM MESA | GR00T N1.6 | mesa-GR00T (`bench/mesa/groot_venv`, flash-attn built) | smoke OK; partner rollouts running |
| xbB BiMESA | pi0.5, pi0, pi0-FAST, GR00T N1.6 | same servers, bimanual configs | pi0.5 partner running clean, others queued; smoke (GR00T) OK |
| xbC RoboCasa365 | pi0, pi0.5 | openpi venv + fork (`bench/robocasa/openpi-robocasa`) + `shim/` that mocks `robocasa.*` for the server | partner rollouts running |
| xbC RoboCasa365 | GR00T N1.5 | `bench/robocasa/groot15_venv` (torch 2.5.1, flash-attn wheel), HTTP server `xb_serve_groot15.py`, client adapter in `xb_roll_robocasa.py` | env imports OK; smoke job queued (candidate: activated by the driver only after an episode exists) |
| xbC RoboCasa365 | X-VLA (community) | not wired | **excluded**: the checkpoint's input state is 8-dimensional and its images are 256/256/224 while the dataset it cites (`pepijn223/robocasa_pretrain_human300_v4`) has a 16-dim state; no documented mapping, no published number to reproduce (k1-type exclusion) |
| xbC | SmolVLA, GR00T N1.6 community, lerobot/pi05_robocasa | - | excluded in the registration |
| xbT RoboTwin | X-VLA (cotrain, ee) | xvla_env + XPolicyLab server | partner rollouts running clean (first episodes successful) |
| xbT RoboTwin | pi0.5 (cotrain, joint) | openpi venv + `Pi_05/openpi/src` + `extra_pylibs` (msgpack-numpy, websockets) | smoke OK (episode succeeded); partner jobs queued |
| xbT RoboTwin | SmolVLA | lerobot 0.4.4 venv + `extra_pylibs` | smoke queued (candidate) |

RoboCasa cell shortfall (policy-free placeability check, 3 resets per object): counter->microwave 2 of 10 held-out cells spawn (canned food, tupperware), counter->sink 5 (rolling pin, whisk, pan, tomato, mug), counter->cabinet 9;
10 partner cells per family.  The candidate lists have no further draws, so the held-out set is 16 cells instead of 30 (n_short logged in `cells_robocasa_final.json`).  Most zero-count candidates are ineligible for the family
(the microwave family samples microwavable food only; the object config requires `graspable` and, for the microwave, `microwavable`), which is why they have zero training count.

## Code hashes at the first status check (first 12 hex of sha256)
- `experiments/xb_cells.py` 2bee859b1d36
- `experiments/xb_roll_mesa.py` 7d0f3c80ca73
- `experiments/xb_roll_robocasa.py` 94b176ac3456
- `experiments/xb_roll_robotwin.py` 794567ff73f8
- `experiments/xb_serve_groot15.py` b6548044a50c
- `experiments/xb_predict.py` c768b166a98c
- `experiments/xb_read.py` e2ca8a9c8991
- `experiments/xb_classes.py` 998b782a6c34
- `experiments/xb_driver.py` 8fd6d291dd27
- `docs/notes/xb_jobs/submit_stage1.sh` 683faf954979
- `docs/notes/xb_jobs/xb_cpu.sh` 7b979d7ba7c4
- `docs/notes/xb_jobs/xb_driver.sh` 7b979d7ba7c4
- `docs/notes/xb_jobs/xb_fix_groot15.sh` 53219fb9da15
- `docs/notes/xb_jobs/xb_lib.sh` c19467af36df
- `docs/notes/xb_jobs/xb_reset_mesa.sh` fee706cf0065
- `docs/notes/xb_jobs/xb_reset_rc.sh` 79c3b4e018c0
- `docs/notes/xb_jobs/xb_roll_mesa.sh` c12a1e91ce00
- `docs/notes/xb_jobs/xb_roll_robocasa.sh` 0ba00e048da2
- `docs/notes/xb_jobs/xb_roll_rt.sh` cc3f362b2bb9
- `docs/notes/xb_jobs/xb_setup_groot15.sh` faac6ba5d727
- `docs/notes/xb_jobs/xb_setup_groot_mesa.sh` 8b86e8268af6
- `docs/notes/xb_jobs/xb_setup_mesa.sh` 69cc621d2e22
- `docs/notes/xb_jobs/xb_setup_rcclient.sh` 21b5e2a80433
- `docs/notes/xb_jobs/xb_setup_rc.sh` 845f2a21d19f
- `docs/notes/xb_jobs/xb_setup_rtextra.sh` 077c439e9cfc
- `docs/notes/xb_jobs/xb_setup_rt.sh` c7394855f95a

## Pipeline driver
`experiments/xb_driver.py` runs as `xb_driver` (CPU sbatch, resubmits itself every 25 minutes, at most 60 iterations): resubmits incomplete rollout chunks, runs `xb_predict.py` for a benchmark once all its active models
have every partner episode (and the policy-free reset pass exists), only then submits that benchmark's held-out jobs (which also refuse to start without `pred_<bench>.json`), and finally runs `xb_classes.py` and `xb_read.py`
(no read while any expected cell is incomplete: k2).  Log: `results/bench/xb/driver.log`.  Active/candidate models: `results/bench/xb/active_models.json`, `candidate_models.json`.
GPU-h guard: sacct elapsed x GPUs of all `xb_*` jobs, no submissions at >= 285, job wrappers skip at >= 296.
- 2026-12-01 deviation: Slurm accounting DB down after the 11-26 outage; GPU-h guard falls back to 90 (pre-outage, last read 85.85) + gpu_ledger.tsv starts with log-mtime ends, each capped at 4 h. Driver restarted 4878974 (iteration 9).
- 2026-12-01 deviation (xbfix 1): xb_mesa_pi0fast_* / xb_bimesa_pi0fast_* failed at `AutoProcessor.from_pretrained("physical-intelligence/fast")` (openpi-mesa tokenizer.py default) because the FAST tokenizer was never cached under HF_HOME=bench/hf (jobs run HF_HUB_OFFLINE=1). Downloaded with CPU job xbfix_fast_dl (4883950, online, snapshot ec4d7aa7) and verified offline loading with xbfix_fast_ld; the xb jobs stay offline, no script changed.
- 2026-12-01 deviation (xbfix 2): xb_rt_pi05_* died with the pydantic/pydantic-core SystemError.  Cause: xb_setup_rtextra.sh (re-run 2026-11-26 04:15 to add SmolVLA deps, `pydantic>=2.5` with --no-deps) put pydantic 2.14.4 (needs core 2.50.5, absent) in `robot/bench/robotwin/extra_pylibs`, which sits first on the pi0.5 and SmolVLA server PYTHONPATH and shadows the venvs' own pydantic (2.11.5/core 2.33.2; 2.13.5/core 2.46.5).  The 11-25 pi0.5 smoke predates it.  Server side only; X-VLA (xvla_env) and the client (bench env) never use extra_pylibs.  Fix: moved `pydantic` + `pydantic-2.14.4.dist-info` to `robot/bench/robotwin/extra_pylibs_removed/` (environment only, no .sh edited).  CPU import check xbfix_imp: pi0.5 and SmolVLA server envs import cleanly with their own pydantic.  GPU smoke episode xbfix_rt_smoke (4883949, pi05, place_a2b_right, chunk 7/60, SMOKE) queued.
- 2026-12-01 22:50: SmolVLA smoke resubmitted as xb_smoke_rt_smolvlad (4885841) after the pydantic fix (its 11-26 smokes died on the same SystemError).
- 2026-12-02 00:10 (deviation, infrastructure only): overcap preempted most xb jobs 22:47-23:55 on 1 Dec; the driver resubmitted them (episodes resume).  MAX_ITER raised 60 -> 150 in xb_driver.py so the driver outlives the slower pi0-FAST runs; no stage rule changed.
- 2026-12-02 (deviation, registered-test scope): GR00T N1.5 on RoboCasa365 was activated (smoke episode) after pred_robocasa.json was written for pi0 and pi0.5, and its held-out rollouts are complete.  A prediction written now would follow its held-out rollouts, which the registration forbids, so GR00T N1.5 enters x3 and x5 but not p1/p2 (xb_read.py already skips models without predictions).  Reported as such.
- 2026-12-02 01:20: smolvlad failed offline: SmolVLM2-500M-Video-Instruct tokenizer not cached. CPU job xbfix_smol_dl (4887542) fetched its json/txt/jinja files (no weights) to the default HF cache; offline AutoTokenizer load ok (49280). Smoke resubmitted as xb_smoke_rt_smolvlae (4887552).
- 2026-12-02 03:15 (deviation, budget; needs user sign-off): pi0-FAST paused on MESA and BiMESA.  Measured rate ~29 episodes per GPU-h (939 episodes, 32.6 ledger GPU-h); its remaining ~5,960 partner + held-out episodes need ~205 GPU-h with 140.6 of the registered 300 used, so it cannot finish under the cap, and because xb_predict waits for every active model's partners it was blocking the MESA/BiMESA predictions of pi0, pi0.5 and GR00T N1.6.  Done: results/bench/xb/excluded_models.json (reason inside); pi0fast removed from active_models.json (copy active_models_pre1202.json); its 8 queued/running jobs cancelled (episodes kept, resumable); xb_predict.py, xb_read.py and xb_classes.py skip excluded models (compile + import check xbfix_pyc 4888151 ok).  Effect on tests: x1 and x4 still need 3 testable models with E > 0, now out of 3 instead of 4 (stricter).  pi0-FAST is reported as excluded for budget with its partner episodes descriptive only.  Reversal = user-approved budget raise, then a separate pre-held-out prediction file for pi0-FAST.
- 2026-12-02 03:00: SmolVLA (RoboTwin) smoke passed (xb_smoke_rt_smolvlae 4887552, episode written); the driver activates it next iteration.
- 2026-12-02 03:20 (driver bug fixed, no data affected): pred_robotwin.json was written at 02:11 for X-VLA and pi0.5 (SmolVLA not yet active).  On activating SmolVLA at 03:03 the driver submitted its partner AND held-out jobs together, because held-out gating was per benchmark.  The four SmolVLA held-out jobs (4888187-90) were cancelled while still pending; no SmolVLA held-out episode exists.  Fix: held-out jobs of a model absent from pred_<bench>.json wait for its partners, then `xb_predict.py <bench> <model>` writes pred_<bench>_<model>.json by the same frozen rule (refuses if any held-out episode of that model exists), and only then are its held-out jobs submitted; xb_read.py uses that file for p1/p2.  GR00T N1.5 (RoboCasa) stays out of p1/p2 (its held-out episodes predate any prediction).  Compile/import check xbfix_pyc 4888211 ok.
- 2026-12-02 03:35 CORRECTION of the 00:10 GR00T N1.5 entry above: that entry is wrong.  pred_robocasa.json (written 2026-11-26 06:39:39, sha 6918e48b...) already contains groot15 (base rate .727 over 600 partner episodes), and the earliest RoboCasa held-out episode of any model is 06:48:34, after it.  GR00T N1.5 is therefore a full participant in x3, x5, p1 and p2 as registered; no deviation.  (The repeated 'activated robocasa/groot15' log line only reflects that active_models.json was never updated by hand; harmless.)
- 2026-12-02 06:40 (infrastructure): SmolVLA partner jobs failed repeatedly overnight (36 server logs, LocalEntryNotFoundError for the SmolVLM2 tokenizer under HF_HUB_OFFLINE) although the 02:50 smoke loaded it from ~/.cache/huggingface; cause not pinned down (intermittent on the shared nethome cache).  Fix: tokenizer/config files copied (dereferenced) to robot/bench/hf_local/SmolVLM2-500M-Video-Instruct and the checkpoint's policy_preprocessor.json tokenizer_name pointed there (original kept as policy_preprocessor.json.orig_1202).  Same files, so the policy is unchanged.  Failed jobs wrote no episodes; their short GPU time is in the ledger.

## 2026-12-02 11:10 — user approved a GPU budget raise: pi0-FAST resumes as a registered supplement
- User (2026-12-02): "Raise GPU budget". New xb cap 450 GPU-h (was 300); pi0-FAST needs ~205 GPU-h on top of ~190 used, the rest is margin for requeue double counting.
- The main read (x1-x5, p1/p2 over the models already registered: MESA/BiMESA pi0, pi05, groot; RoboCasa; RoboTwin incl. SmolVLA) runs unchanged with pi0-FAST still in excluded_models.json, so it is not delayed by days.
- pi0-FAST has 0 held-out episodes (MESA partners 452, BiMESA 495 so far).  Order rule kept: partners finish -> frozen pred_<bench>_pi0fast.json (xb_predict.py <bench> pi0fast, asserts no held-out episode exists) -> only then its held-out rollouts -> a separate supplementary read reported beside the main one.
- Partner jobs submitted by hand with CAP_H=450 in the environment (no .sh edited); the driver's own 285 guard is untouched and stops at the main read.

## 2026-12-02 12:40 — XB read landed; deviation fix1 (b2 sign bug in xb_read.py)
- read_main.json (12:28, registered read, kept unchanged) scored the b2 baseline as auc(y, -b2), but pred_<bench>.json stores b2 = 1 - base (already a failure score), so b2 was ranked backwards and p1 read SUPPORTED spuriously.
- Fix: auc(y, b2) at both call sites; output path via XB_READ_OUT.  Corrected read = read_main_fix1.json (job 4891798).  Every E, interval, x1-x5 and p2 is identical; only the p1 b2 column changes.
- Corrected p1: v1 vs b2 AUC  MESA .612 vs .706 (diff -.09 [-.31,+.14]), RoboCasa .265 vs .667 (-.37 [-.56,+.07]), RoboTwin .764 vs .859 (-.09 [-.16,-.03]).  p1 NOT SUPPORTED; v1 loses to the base rate everywhere.
- Registered outcomes (fix1): x1 no (pi0 E +.130 [-.006,+.257], pi05 +.126 [-.002,+.262]; groot untestable, partner .290 < .30; pi0fast excluded for budget, supplement running); x2 no (only smolvla equivalent, tost .031; pi05 .0545; xvla .306); x3 no, sign reversed (E -.03 to -.09); x4 no (+.07 to +.12, wide); x5 rho -.219 [-.403,-.024] nominal yes, Holm adj .065 does not survive; p1 no; p2 no (v0 AUC .530 [.446,.608]).
- 12:55 exploratory G-split (agent commit 61f3144a0; docs/notes/xb_gsplit.md): MESA held-out raises per-episode reach-to-other-object rate +.040 to +.071 (lower bounds -.002 to +.004); BiMESA flat. Spot-check (job 4891817): eef and object poses share a frame. Partner-count medians (held-out min): MESA 1, BiMESA 2, RoboCasa 4, RoboTwin 7.
- 13:20 pi0-FAST supplement jobs 4891448-55 died at startup: hand-submitted from the login node without HF_HOME (driver-submitted jobs inherit HF_HOME=bench/hf from xb_cpu.sh), so the offline FAST tokenizer lookup missed the cache.  No episodes written.  Resubmitted with HF_HOME=/coc/flash10/ksingara3/robot/bench/hf in --export.
- 13:40 deviation fix2: xb_read.py pooled p2 over mesa/robocasa/robotwin only; registration says "pooled over all benchmarks" -> BiMESA added (p1 unchanged, still xbM/xbC/xbT).  read_main_fix2.json: p2 AUC .530 [.441,.614], n 226 (fix1 .530 [.446,.608], n 202); all else identical.  Found by the Opus review docs/notes/review_1202_xb.md (4/10).
- Paper revised per that review: XB is its own section (sec:xb); abstract/intro/discussion say the audit does not find the atlas beyond LIBERO; sparsity-alone claim withdrawn (MESA as sparse as LIBERO, E .13 vs .45); untestable GR00T no longer cited as evidence; x1 untestable incl. pi0-FAST budget stop; RoboCasa placeability 16/30; class thresholds unregistered; BiMESA exploratory split corrected; probe figure moved to appendix D for the 8-page limit.  Title unchanged pending the user.
- 13:55 DATA PROBLEM (found by the exploratory deep_rcrt agent, verified by job eefchk: eef range exactly 0 in 15/15 sampled RoboCasa episodes across pi0/pi05/groot15; MESA eef moves normally): the RoboCasa rollout logger stores a frozen eef (initial pose).  E, x1-x5, p1/p2 use the benchmark checker and are unaffected.  cls_rc class H ("object within 8 cm of eef at the end") is therefore unreliable on RoboCasa and, because H is tested before W/O, may absorb W/O episodes (pi05 H .175 partner / .087 held-out).  Paper must flag RoboCasa H.  RoboTwin has no eef (gripper widths in track cols 7-8 used instead).
- deep_rcrt (agent commit 99272c540, docs/notes/xb_deep_rcrt.md): RoboCasa cell identity carries .75 of success variance (models agree, rho .61-.81); microwave family is the failure region (.20-.47 vs .61-.89); failures run to the horizon; W = neighbouring fixture of another class (median .12-.15 m); held-out "easier" is family composition + closer placement (within family -.03 [-.09,+.03]).  RoboTwin: model .44 > cell .28 of variance; G = attempted grasps that miss/push (A pushed 35-53%); A-category training count +.38*.
- 14:20 Paper: exploratory per-benchmark failure analysis folded in (app:xb-deep + tab:xb-deep; one main-text paragraph in sec:xb); RoboCasa frozen-eef and MESA drainer-W caveats stated.  Agent commits cc05795a2 (deep_mesa), 99272c540 (deep_rcrt).  Two overclaims in my draft corrected before build (G largest except pi05 on MESA/BiMESA; RoboCasa closed-on-nothing only for pi0/pi05).
- 14:45 xbs registered (experiments/prereg/xb_supp_pi0fast.txt, commit 57c1e7e7c) before any pi0-FAST outcome was read.  pred_cellprior.json sha256 f19982447b32de66504e06f0297d139213b1f6650e5ede09f43b681e0dddba99 (76 MESA + 62 BiMESA cells, 50 eps per source model per cell).
- 2026-12-02 15:10 PROJECT DISCONTINUED by the user (unfinished; docs/STATUS_UNFINISHED.md).  All xb_/xr_/nphp_/nphj_ jobs cancelled (68), servo debug agent stopped, pi0-FAST supplement cancelled before its prediction file (xbs never read).  Checkpoints deleted on user instruction.
