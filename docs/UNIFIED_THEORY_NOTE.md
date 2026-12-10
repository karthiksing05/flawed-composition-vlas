# Unified Theory of Structured Interfaces, Role Purity, and Bounded Contracts in Embodied VLAs

**Purpose:** Master theoretical synthesis uniting our three active threads:
1. [`docs/THEORY_COMPOSITION.md`](THEORY_COMPOSITION.md) — Principles **P1–P5** (*"what" is private to a role, "where" is shared, and identity is an address*).
2. [`paper/icml2027/main.tex`](../paper/icml2027/main.tex) (*Routed by Cues*) — Motor/action-side failure atlas (`F1`, `F1m`, `F2`, `F6`, `F7`), `Finding B` (reading a token without a fixed-form controller fails), and the 25,860-episode cross-benchmark scope bound (`XB`).
3. [`paper/icml2027_position/main.tex`](../paper/icml2027_position/main.tex) (*Refusal and Precondition Interfaces as First-Class Auditable Contracts*) — Universal `105/105` missing-entity actuation, finite-sample Eq. (1) deployment contracts, **Visual Role Aliasing (Proposition 1)**, **Exclusive Slot Binding (`PR17` / `PR19`)**, and **Contract-Consistent Calibration (Proposition 2)**.

---

## 1. The Central Unifying Thesis

End-to-end Vision-Language-Action (VLA) models collapse three distinct functional layers—**(i) Pre-Execution Semantic & Visual Precondition Verification**, **(ii) Role-Pure Entity Binding**, and **(iii) Closed-Loop Geometric Motor Control**—into one dense continuous token-to-action map. Across both papers, our evidence shows that **making VLAs more symbolic does *not* mean discarding learned motor backbones** (hand-scripted IK loses to $\pi_{0.5}$: `15–20/60` vs. `31/60`, `PR9/PR9b`), **nor does it mean assuming LIBERO's recombination collapse transfers universally** (`XB`: `0/5` Holm survivors across 25,860 episodes on MESA, BiMESA, RoboCasa365, and RoboTwin 2.0).

Instead, **the same structural defect—violating Role Purity (`P2`) and replacing fixed combinatorial/geometric owners (`P3`) with unconstrained dense learners (`P1`)—governs failure on BOTH sides of the perception–action boundary**, while **explicit discrete addressing (`P5`) and confidence-bounded contracts (`P6`)** are what turn learned visuomotor backbones into auditable, composable, fail-closed robotic systems.

---

## 2. Exact Duality Table: Action Side vs. Precondition / Interface Side

| Unified Principle | Symbolic Property | Action / Motor Side (`THEORY_COMPOSITION.md` + `paper/icml2027`) | Precondition / Interface Side (`paper/icml2027_position`) | Key Empirical Evidence (Positive, Negative & Contrary) |
|---|---|---|---|---|
| **P1. Shortcut** | Anti-Shortcut / **Stability** | Covarying cues in training let dense BC memorize pairs (`F1` place follows held object on LIBERO; `E = +.450` on $\pi_{0.5}$). | Supervised 5-room `LoRA` (`PR15`) memorizes K1–K5 room cues (`98.1%` in-room) and collapses out-of-room (`57/100` rec. at `0.5`, `40/97` FHR at calibrated $\tau = 0.9995$, Holm-8 $p = 6.8 \times 10^{-15}$). | *Bounded honestly:* LIBERO's `F1` collapse did not replicate in `XB` (`E \le .13`, `0/5` Holm), whereas `P1` room-overfitting in `PR15` LoRA and `105/105` blind deletion actuation hold across all 4 LIBERO suites. |
| **P2. Purity (Exclusive Role Binding)** | **Locality** | Each motor phase reads only its active role's identity and treats non-active objects as pure geometry (`Role Views` lift $\pi_{0.5}$ `.450 -> .817` / `.938`; `F7` resolver `.40 -> 1.00`). | **Proposition 1 (Visual Role Aliasing):** Independent marginal verification $s_{\text{marg}}(e^\ast) = \max_b p(e^\ast \mid b)$ lets $K$ surviving siblings alias into the deleted slot with error $\ge 1 - (1-q)^K \to 1$. **`100%` (`18/18`)** of `Per-Ent Clean` misses and **`96.4%` (`27/28`)** of `Loc-Ver Fused` misses occur under sibling clutter ($p \le 2.6 \times 10^{-7}$). | *Breakthrough (`PR17`):* Zero-privilege **Exclusive Slot Binding (`ESB`)** breaks the perceptual certifiability ceiling (**AUROC `0.9412`**, oracle recall **`79/100`**, first `anyCert = True`), **without privileged simulator masks**. *Extension (`PR19`):* **Scene-Exhaustive ESB (`SE-ESB`)** eliminates unclaimed-sibling aliasing via prompt-blind open-set scene inventory + global Hungarian matching. |
| **P3. Fixed Rule (Non-Learned Combiner)** | **Physicality / Boundedness** | Reading a target token is insufficient without a fixed-form owner (`Finding B`: retrained $\pi_0$ reads token at `.542` share yet trails fixed servo by `.21–.26`; distilled fixed-form head gains `+.191`, while free-form learned head is n.s. $p=.262$). | Exact **1-to-1 combinatorial bottleneck / Hungarian assignment** + deterministic **GrayGuard** sensor guard (`10/10` blackouts by construction) outperform unconstrained learned combiners (`PR15 LoRA`) and naive crop heuristics (`Loc-Ver Crop` `74.6%`, $p_{\text{fam}} = .016$). | *Negative physicality control:* Naive real-depth GDINO height heuristics add **`0/156`** (`52/156` = RGB, `H-R10-1 p = 1.0`), proving physicality requires *object-centric exclusive binding / geometry*, not ad-hoc depth thresholds. |
| **P4. Sparse Exceptions** | **Sparsity** | Cross-role interactions (e.g., bottle's $81^\circ$ grasp turn, release height) pass through a narrow, counted channel; dense cross-stream mixing breaks composition. | Explicit **`HALT`** channel (`60/60` argmax vs. `46–50/60` closed menu) + sparse isolated skill adapters (`KeyedLoRA` $\Delta\theta_{\text{base}} = 0$ vs. `-72.5` to `-92.5` pt shared forgetting). | *Honest mixed evidence:* On $\pi_{0.5}$ continual onboarding, 50/50 replay beats isolated adapters on new scenes (`0.800` vs. `0.425`, $p_{\text{fam}} = .018$) at the cost of $O(T)$ replay memory. |
| **P5. Addressing** | **Sparsity** & **Locality** | Identity is an *address* that selects which skill/part executes, never a dense feature fed directly to unconstrained motor mixing. | Upstream canonicalizer + `HALT` gate addresses frozen VLA skills (`3 -> 30/30` SmolVLA paraphrases, `0/30` unsafe binds, `~40 ms`), and `ESB` assigns each discrete entity phrase to an exclusive physical box slot. | *Verified live:* `PR18` confirms `Live ESB Bipartite` preserves **`20/20` (100%)** feasible SR on brand-new `LIBERO-Object + Spatial` arenas while halting `10/10` Spatial deletions (`12/20` total). |
| **P6. Contract-Consistent Calibration** *(New!)* | **Stability** & **Boundedness** | Statistical discipline: held-out state sets, multi-seed intervals, and pre-registered decision rules prevent overfitting to development states. | **Proposition 2 (Point-Calibration Inconsistency):** Calibrating $\tau$ to empirical $\widehat{\mathrm{FHR}}_{\text{cal}} \le \delta$ (`bir_fhr10`) fails finite-sample Eq. (1) certification $\mathrm{UCB}_{1-\alpha}(\widehat{\mathrm{FHR}}_{\text{test}}) \le \delta$ with probability $> 1-\alpha$ even under zero shift. | **Contract-Consistent `CP-UCB10` calibration** on `K1..K5` immediately cuts `PR17` `ESB` FHR from `6–11/97` to **`3/97` (`UCB 0.078 <= 0.10`, CERTIFIED)** with zero test-room contact; `PR19` tests joint `SE-ESB + CP-UCB10` / `Group-DRO` certification. |

---

## 3. Formal Propositions Linking Both Papers

### Proposition 1 (Visual Role Aliasing — Perceptual Dual of P2 Purity)
Let a scene contain surviving physical objects $\mathcal{O}$ with queried entity $e^\ast \notin \mathcal{O}$, and let $\mathcal{S} \subseteq \mathcal{O}$ be the $K = |\mathcal{S}|$ surviving same-superclass visual siblings. Any marginal verifier computing $s_{\text{marg}}(e^\ast) = \max_{b \in \mathcal{B}} p(e^\ast \mid b)$ with independent per-sibling aliasing probability $\ge q > 0$ suffers false acceptance probability:
$$\Pr\!\big[s_{\text{marg}}(e^\ast) \ge \tau \mid e^\ast \notin \mathcal{O}\big] \;\ge\; 1 - (1 - q)^K \;\xrightarrow{K \to \infty}\; 1,$$
even if its no-sibling ($K=0$) deletion recall is $100\%$.

### Proposition 1b (Unclaimed-Sibling Aliasing in Incomplete Bipartite Graphs)
Enforcing 1-to-1 exclusive assignment only over the $M$ entities named in the user prompt ($M \le 2$) eliminates aliasing among prompt entities, but leaves the $K_{\text{unclaimed}} = |\mathcal{S} \setminus \mathcal{E}_{\text{prompt}}|$ surviving clutter siblings without slots—restoring the bound $1 - (1 - q)^{K_{\text{unclaimed}}}$. **Scene-Exhaustive Exclusive Slot Binding (`SE-ESB`, `PR19`)** closes this gap without privileged room lexicons by discovering open-set physical scene rivals via a prompt-blind inventory, filtering near-synonyms via CLIP text-cosine similarity, and solving global 1-to-1 Hungarian assignment across all prompt and discovered slots so surviving siblings claim their own physical boxes.

### Proposition 2 (Inconsistency of Point-Rate Calibration under Finite-Sample Safety Contracts)
Suppose $\widehat{\mathrm{FHR}}_{\text{test}}(\tau) \sim \frac{1}{n}\mathrm{Binomial}(n, p(\tau))$ and a calibration procedure selects $\tau$ targeting empirical point rate $p(\tau) \approx \delta$ (e.g., `bir_fhr10` with $\delta = 0.10$). Then for any finite $n$ and one-sided Clopper–Pearson confidence level $1 - \alpha$ ($\alpha = 0.05$), the largest certifiable error count $k^\ast(n, \delta, \alpha) = \max\{k : \mathrm{UCB}_{1-\alpha}(k, n) \le \delta\}$ satisfies $\Pr[\mathrm{Binomial}(n, \delta) \le k^\ast] \le \alpha$ by definition of the Clopper–Pearson pivot. Hence **even under zero distribution shift ($P_{\text{test}} = P_{\text{cal}}$)**, a point-calibrated gate fails Eq. (1) FHR certification at least $(1 - \alpha) = 95\%$ of the time. **Contract-Consistent Calibration (`CP-UCB`)** resolves this mismatch by capping $\mathrm{UCB}_{1-\alpha}(\widehat{\mathrm{FHR}}_{\text{cal}}(\tau), n_{\text{cal}}) \le \delta$ strictly on calibration rooms (`K1..K5`).

---

## 4. How the Two ICML 2027 Papers Complement Each Other (Zero Dual-Submission Overlap)

1. **`paper/icml2027` (*Routed by Cues* — Empirical/Mechanistic Paper):**
   - **Focus:** Action-side compositional recombination failures on known-object / novel-target pairings (`F1`, `F1m`, `F2`, `F6`, `F7`), `Finding B` (token reading vs. fixed-form servo control), activation patching, data-dose grid, and the 25,860-episode `XB` audit.
   - **Open gap acknowledged in its abstract:** Repairs rely on privileged simulator/depth perception on LIBERO.
2. **`paper/icml2027_position` (*Refusal & Precondition Interfaces* — Position Paper):**
   - **Focus:** Deployment safety contracts (Eq. 1), universal `105/105` missing-entity actuation and `70–100%` unsafe-prompt binding across 5 VLAs and 2 simulators, lexical refusal vs. continuous Abstain-BC, negative controls (hand-scripted IK, real-depth heuristics, supervised K1–K5 LoRA collapse), and **unprivileged perceptual Role Purity (`Visual Role Aliasing` -> `ESB` / `SE-ESB` + `CP-UCB` calibration)** across all 4 LIBERO suites (`N=97/100`, `G=18` rooms) and live closed-loop new arenas (`PR18`).
   - **Bridge back to `Routed by Cues`:** `ESB` / `SE-ESB` demonstrates that **P2 Purity + P3 Fixed Combiner + P5 Addressing** work directly from raw 512px RGB pixels with *zero privileged simulator masks*, pointing to an unprivileged visual front-end for future role-pure VLA architectures!

---

## 5. Next-Horizon Research Roadmap (Beyond ICML 2027)
1. **Unprivileged Visual Role Views for Motor Policies:** Feed `SE-ESB`'s exclusively bound physical boxes directly into `THEORY_COMPOSITION.md`'s §3 `Role Views` (masking non-active objects to neutral geometry during carry/place) — removing the privileged-mask limitation of *Routed by Cues*!
2. **Dynamic Mid-Rollout Precondition Monitoring:** Extend reset-frame Eq. (1) contracts to continuous phase-transition precondition checks (detecting dropped objects, dynamic occlusion, or mid-rollout entity disappearance).
3. **Cross-Embodiment & Real-Hardware Certification:** Run the standardized 5-axis Eq. (1) benchmark ($n \ge 100$ scenes, room-clustered CIs, three-way verdicts) on physical robot tabletops and directly compare `SE-ESB` wrappers against end-to-end learned-refusal VLAs (`IVA`, `IIST`, `RationalVLA`) under our symmetric falsification criterion.
