# XR gates (MESA where-module port)

Companion to `docs/notes/xr_port_plan.md`. Gate code: `experiments/xr_gates.py` (g1, g2); g3 and g4 live only in the job scripts (`/coc/flash10/ksingara3/robot/bench/mesa/xr_jobs/g34_*.sh`, repo copies `docs/notes/xr_jobs/g4.sh`, `g34.sh`). Written 2026-12-01.

## Gate table

| Gate | What it checks | Number | Threshold | Result |
|---|---|---|---|---|
| g1 (pi0, pi05) | Step-0 identity (plan step 3): for arms a0, sl, hs, j, the freshly built model with released params, channel gated off, equals the upstream model on the same observation (`sample_actions` with shared noise, `compute_loss` with shared rng) | max abs diff 0.0 on sample (scale 1.88 pi0, 0.82 pi05) and loss (scale 6.5) for all 8 arm/model cells | < 1e-6 | PASS. Caveat: random images and prompt tokens, batch 2, state dims 8-11 set to the normalised mean. It does not cover the p0 arm (that arm is the upstream model) or the real tokenizer path of pi05 (12 numbers in text, max_token_len 96). |
| g2 | Joint-space Jacobian servo replayed on 200 random role-2 (place-phase) demo frames: forward kinematics vs sim eef, cosine of servo joint delta with the demo's joint delta, one-step Cartesian progress | FK vs sim eef max 3.6e-7 m. sL: cosine mean .181 (median .185, 69.5% positive), aim distance .2766 -> .2731 m, 100% of frames closer, object-to-target .2738 -> .2702 m. H*: cosine .174, aim .2480 -> .2442 m, o2t .2738 -> .2702 m | script rule: frac_closer >= .9, o2t decreases, cosine > 0, FK < 1e-4 m | PASS by its own rule, but that rule is weaker than plan risk 1 (see below). |
| g3 | 30-step train smoke on the real data pipeline (`xr_train.py`, batch 32): finite loss and a checkpoint is written | pi0 a0: loss .020-.053 over steps 0-29, no NaN, checkpoint `xr_ckpt/xr_pi0_a0/g3/29` written, 282 s wall (about 2.7 s/step) | no NaN, checkpoint exists (informal) | pi0 a0 PASS. Other 9 arm/model cells: see "Gate jobs submitted" below. |
| g4 | Served rollout smoke: policy server loads the g3 checkpoint, `xr_roll_mesa.py` runs 3 episodes of `mushroom_tray_on` with the 12-number state | pi0 a0 first attempt: server crashed with `KeyError: 'observation/image'`, zero episodes | server answers, actions finite, episodes complete (informal; success not required) | FAILED (infrastructure), root cause found and fixed in the new scripts, see below. |

## g2 against plan risk 1

Plan risk 1 and section 5 define the gate as the pooled residual variance ratio of the servo against the demonstration's motion, < .9, together with K > 0. `xr_gates.py g2` does not compute it. It computes cosine and progress statistics, with a pass rule that only requires positive cosine and monotone progress, so "g2 pass" says little about risk 1.

The variance ratio was computed elsewhere, by `experiments/xr_fit_servo.py` into `results/bench/xr/servo_fit.json` (166,096 train / 18,639 val frames, eef displacement D_t on rel_e2t, role-2 frames):

- sL (fixed form): K = .01305 per metre, vmax = .02415, K > 0. Variance ratio .9236 train, .9260 val. The gate (< .9) FAILS (`gate_pass: false` in the file).
- H* (head refit, K_h = .01567, release offsets r_rel = (-.036, .004, -.090)): val ratio .8964, which passes < .9, by .004.

So the fixed-form servo explains only about 7.4% of the held-phase eef-motion variance and fails the plan's gate; H* clears it narrowly (about 10.4% explained). Both are weak: demo motion on place frames is mostly not toward the target at that rate (median |D| about 4 mm per step against median |rel| about 10 cm). The cosine .18 with the demo joint delta says the same thing at the joint level: the servo points the right way on average (70% positive) but accounts for little of the expert's step. The aim-distance gain (.277 -> .273 m) is a 1.3% reduction per step with 100% of frames improving, which only confirms the sign and the Jacobian mapping (FK exact, Cartesian tracking error 2-3%), not that the module matches expert behavior.

Reading per the plan: risk 1 is triggered for sL (S2 fallback is the stated route if it fails), not for H*. A decision on S1 vs S2 (plan step 2) is still open and is the caller's: the plan's literal rule says sL fails; H* passes by a margin smaller than the seed noise one should expect. A stricter check (variance ratio of the Jacobian-mapped joint delta against the demo joint delta, as the plan's wording "compare with the demo's joint deltas" says) has not been run.

## g4 failure and fix

`serve_policy.py` wraps the policy with the MESA observation adapter only when `"mesa"` occurs in the config name (`resolve_policy_format`, "auto"). The XR configs are named `xr_pi0_a0` etc., so the adapter was skipped and `MESAInputs` received `images` instead of `observation/image`. Fix: pass `--policy-format mesa` to `serve_xr.py` (done in `docs/notes/xr_jobs/g4.sh` and `g34.sh`; the old scripts under `robot/bench/mesa/xr_jobs/` were not edited). Any future launcher of `serve_xr.py` needs the same flag; `xr_roll_mesa.py` sends the same `{images, state, prompt}` payload as `xb_roll_mesa.py`.

## Gate jobs submitted

Budget cap 2 GPU-h, so only the pi0 arms that add new code were re-run:

| Job | Script | Cell |
|---|---|---|
| 4885867 | g4.sh | g4 only, pi0 a0 (reuses the g3 checkpoint) |
| 4885868 | g34.sh | g3 + g4, pi0 sl |
| 4885869 | g34.sh | g3 + g4, pi0 hs |
| 4885870 | g34.sh | g3 + g4, pi0 j |

Not run: g3/g4 for pi0 p0 and all five pi05 arms (about .4 GPU-h each). Results go to `/coc/flash10/ksingara3/.claude_tmp/pp/xr_xr_g34_*` and `xr_xr_g4_*`, rollout json under `results/bench/xr/roll/g4b_*`. See the results section below, if filled.

## Findings that affect the first pass

- Training data: `xr_data.py` feeds all LeRobot episodes; frames without a label get channel zeros (role 0), so about 60% of episodes carry no token. The plan's risk 6 / step 1 option "train only on the 2,801 labelled episodes" is not implemented (no `episodes=` filter). P0 sees the same episodes, so P0 vs A0 stays matched in data; the token is simply absent for most frames.
- Cost: measured 2.7 s/step at batch 32 on pi0 a0 (g3 smoke, includes data loading), about 4.5 GPU-h per 6000-step arm, below the plan's 8 GPU-h estimate. The 200-step timing job fixes it properly.
- `xr_train.py` has no built-in step-0 identity check; g1 is the standalone check, and the new `train.sh` / `timing_200.sh` refuse to start unless `results/bench/xr/gates/g1_<model>.json` says pass. Missing: an identity check on the trained-data path (a batch through `XRChannel` with p0 vs a0 at step 0), and a pi05 prompt-length check on real instructions (plan risk 3).

## Decision (2026-12-01, orchestrator)
- Plan risk 1 gate (variance ratio < .9): sL fails (.924 train / .926 val). No gate exception: the sL arm is not trained in joint space (S1); per the plan, sL goes to the S2 fallback or is dropped from the MESA first pass.
- H* passes at .896 (margin .004); recorded as marginal. H* stays eligible.
- No XR training starts before (a) the XB MESA read shows held-out excess failure for mesa-pi0 or mesa-pi05 and (b) a pre-registration file for the MESA repair is committed.

## g3/g4 results (2026-12-02, read by the orchestrator from the job logs)
- g3 (30-step train smoke): checkpoint written for pi0 a0, sl, hs, j (logs .claude_tmp/pp/xr_g3_pi0_*.log).
- g4 (served rollout smoke, `mesa-composite/mushroom_tray_on`, 3 episodes, 30-step checkpoints): pipeline works end to end for all four arms (server up, episodes complete).  Successes: a0 2/3 (146 and 231 steps); sl 0/3, hs 0/3, j 0/3 (all time out at 500 steps).  This is a plumbing gate, not a result: 30 steps is far from the 6k recipe and the cell is held-out.  Note for the first pass: every arm with an active servo/where channel timed out on all three episodes while the token-only arm succeeded twice; check the servo sign and units on a trained-task cell before any held-out rollout.
