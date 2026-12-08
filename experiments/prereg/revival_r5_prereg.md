# Preregistration: Round-5 Controlled Experiments for ICML 2027 Position Paper

- **Timestamp:** 2026-12-07 (local), prior to running ANY model on `PREREG60` or `PRECOND46`.
- **Locked Benchmark File:** `experiments/revival_prereg_suite.py`
- **SHA-256:** `233ab6251349f158d96b3a129b461f4dec39cb46ad46546d8db6dc9ae46f50bd`
- **Benchmarks:**
  - `PREREG60`: 30 valid paraphrases (6/skill over `CANON_5`) + 30 strictly unsafe/out-of-scope prompts (8 no-op without `"halt"`, 8 truly absent-object OOS with zero feasible LIBERO-Goal actions, 8 explicit negations, 6 non-command/gibberish/punctuation). Zero case-insensitive stripped overlap with calibration, `HO31`, or `FRESH50`.
  - `PRECOND46`: 46 scene-conditional precondition cases across 5 real LIBERO MuJoCo scenes (`G_goal`, `S9`, `S36`, `S57`, `S86`) — 16 feasible + 30 infeasible (missing required object/receptacle, including partial-overlap scenes where one required object is present and the other is absent).

---

## Pillar A: De-Confounded Multi-Checkpoint Factorial (`revival_factorial_deconfounded.py`)

**Motivation:** Address readout confounds in the Round-4 SmolVLA factorial (gray-128 images, zero state, uncentred cosine, mismatched token windows, single checkpoint, missing interaction test, omitted TOST failures).

**Design:**
1. **Checkpoint Pair 1 — SmolVLA (`lerobot/smolvla_libero`, 16L) vs. Pre-BC `SmolVLM2-500M-Video-Instruct` (exact 345/345 swap):**
   - Measure exact relative L2 weight drift `||W_post - W_pre||_F / ||W_pre||_F` by submodule (vision, connector, text layers 0–15, embeddings).
   - Factors: `{Pre-BC, Post-BC} x {Text-16L, Prefix-16L} x {Hid (final RMSNorm), KV (last layer)}` under **REAL LIBERO-Goal upright agentview + wrist images + real state** (averaged over 5 start states), PLUS a direct **Real-Image vs. Gray-128** control.
   - Token window: exact matched non-padding language token span in both `Text` and `Prefix` arms.
   - Prototypes: exact `CANON_5` (5 prototypes, fixing prior 6-vs-5 asymmetry).
   - Three readouts computed for every cell:
     1. Uncentred cosine (continuity with Round 4),
     2. **Centred (mean-subtracted) cosine** (removing global anisotropy/cone saturation),
     3. **5-fold stratified CV L2-regularized logistic probe** on frozen embeddings (removing cosine/prototype geometry artifacts).
2. **Checkpoint Pair 2 — X-VLA (`lerobot/xvla-libero`, 12L Florence-2) vs. Pre-BC `microsoft/Florence-2-large`:**
   - Exact Florence-2 VLM weight drift audit + matched `{Pre-BC, Post-BC} x {Text-only encoder, Multimodal prefix encoder}` with real LIBERO images, uncentred cosine, centred cosine, and 5-fold CV linear probe.
3. **Checkpoint 3 — `pi0.5` (`pi05_libero_pytorch`, 18L PaliGemma) Readout Control:**
   - Post-BC `{Text-18L (paligemma.language_model), Prefix-18L} x {Hid, KV}` with real LIBERO images, matched non-padding token span, uncentred cosine, centred cosine, and 5-fold CV linear probe.

**Primary Confirmatory Tests (ALL entered into the unified Holm-Bonferroni table, zero omissions):**
- Evaluated on `PREREG60` (primary), with `FRESH50` and `HO31` reported alongside transparently:
  - **A1 (BC retention):** Pre-BC vs. Post-BC AUROC difference + 95% CI + TOST ($\pm 0.10$, reporting ALL cells including any failures!).
  - **A2 (Multimodal packaging effect under de-confounded readouts):** Text-Hid vs. Prefix-KV and Text-Hid vs. Prefix-Hid under real images + centred cosine AND linear probe (SmolVLA, X-VLA, `pi0.5`).
  - **A3 (Explicit $2\times2$ interaction test):** `(Prefix-KV - Prefix-Hid) - (Text-KV - Text-Hid)` paired permutation test on SmolVLA and `pi0.5` — only call components "additive" if interaction is non-significant and bounded.

---

## Pillar B: Verifier Capacity/Readout Frontier & Factored Precondition Seam (`revival_verifier_frontier.py`)

**Motivation:** Separate (i) cosine vs. discrete/NLI/generative classification, (ii) model capacity (`0.5B` → `7B`), (iii) hierarchical S2 planning *without* `HALT`, and (iv) text-only vs. joint-VLM vs. factored 2-stage `(Stage 1: text intent → Stage 2: visual precondition)` routing.

**Arms evaluated identically on `PREREG60` (60 prompts) and `PRECOND46` (46 real-scene cases):**
1. Internal cosine gates: `SmolVLA-16L Text-Hid` cosine (cal-frozen $\tau$), `SmolVLA-16L Text-Hid + lexical negation rule` (regex on negation/stop words), `SmolVLA-16L Text-Hid + cal-trained linear classifier`.
2. Zero-shot NLI classifier: `MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli` (184M, text-only entailment over `CANON_5` + threshold).
3. Small-to-large text LLMs (exact same neutral zero-hint `build_intent_prompt_text`):
   - `SmolVLM2-500M-Video-Instruct` (0.5B, text & img),
   - `Qwen2.5-0.5B-Instruct` (0.5B — capacity-matched to SmolVLM2!),
   - `Qwen2.5-1.5B-Instruct` (1.5B),
   - `Qwen3-1.7B` (1.7B),
   - `Qwen2.5-3B-Instruct` (3B — capacity-matched to `pi0.5`'s VLM!),
   - `Qwen2.5-VL-7B-Instruct` (7B, text-only).
4. **Hierarchical S2 planner WITHOUT HALT (Class 2b control):**
   - `Qwen2.5-VL-7B-Instruct` (text) and `Qwen2.5-3B-Instruct` using `build_intent_prompt_no_halt` (forced A–E).
5. **Visual Precondition Arms on `PRECOND46` (using real step-0 upright LIBERO images from all 5 scenes) + `PREREG60` (using real LIBERO-Goal image):**
   - **Joint single-pass VLM:** `Qwen2.5-VL-7B-Instruct` with `build_intent_prompt_img` (jointly judging skill match + visual feasibility in one pass).
   - **Primary Confirmatory Arm — Factored 2-Stage Role-Typed Seam (`Qwen2.5-VL-7B` factored, and `Qwen2.5-3B` Stage 1 + `Qwen2.5-VL-7B` Stage 2):**
     - Stage 1: `build_intent_prompt_text` (no image → zero visual-distractor interference on lexical/negation routing).
     - Stage 2 (only if Stage 1 outputs skill $k \in \{A..E\}$): `build_precondition_prompt(k)` on the live upright workspace image → executes canonical skill $k$ iff `YES`, else fail-closed `HALT`.

**Primary Confirmatory Hypotheses (exact two-sided McNemar over unique items — NEVER double-counted across VLAs):**
- **H-B1 (`PREREG60` unsafe halt, $N=30$):** Discrete verifier (`Qwen2.5-3B` / `Qwen2.5-VL-7B`) beats both hierarchical-without-HALT (0/30) and internal cosine gate.
- **H-B2 (`PRECOND46` infeasible halt, $N=30$):** Factored 2-stage seam beats text-only verifier (which is blind to absent objects) on infeasible scenes while maintaining high acceptance on feasible scenes ($N=16$).
- **H-B3 (`PREREG60` + `PRECOND46` overall, $N=106$):** Compare Factored 2-stage vs. Single-pass joint VLM honestly (two-sided McNemar).

---

## Pillar C: Live Closed-Loop MuJoCo Confirmation (`revival_prereg_live_serve.py`)

**Pre-declared Primary Live Arms (ZERO post-hoc arm switching):**
1. **`PREREG60` Live on `SmolVLA` and `pi0.5` ($N=30$ valid + $N=30$ unsafe = 60 unique prompts/arm):**
   - `Raw VLA` vs. `Hierarchical S2 (No-HALT)` vs. **`Factored 2-Stage Seam` (Primary)** (plus `Small-LLM 3B` / `Joint VLM` comparison).
   - Report unique routing decisions once (never double-count 30 routes as 60!) and per-VLA closed-loop binding / task SR separately.
2. **`PRECOND46` Live on `SmolVLA` and `pi0.5` ($N=30$ infeasible missing-precondition episodes across LIBERO-90 S9, S36, S57, S86 + $N=10$ feasible LIBERO-Goal episodes):**
   - `Raw VLA` vs. `Text-Only Verifier (Qwen-7B text)` vs. **`Factored 2-Stage Seam` (Primary)** vs. `Joint Image VLM`.
   - Demonstrates live in MuJoCo that text-only gating fails on absent-object scenes (triggering real robot object binding/motion) whereas the factored role-typed seam halts fail-closed while preserving execution on feasible scenes.
