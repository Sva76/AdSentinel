# AdSentinel 2.7 — ablation and external validation
## Pre-registration, v3.2 — FROZEN

**This version is frozen. Its SHA-256 is the pre-registration hash. No clause below is
changed after the first model of the experiment is fitted; anything learned afterwards
goes into the results, never back into this document.**

Supersedes v3.1 (`94e70fd7de2178f5b386e1649dc623cc4257d83d715167602ca4b4bb62b87924`),
v3 (`6e4d1db5784d8767c1116504dad3275cfd3807ae21321db34d6d855dfb835480`),
v2 (`6777e82c090bf1b4f3d87d9e133b192b04e19620ce7b52e390a28bf08e7e2475`),
v1 (`3492d1497fddb57aceb9e18c01d0e7bd2fc3267a17b43f8c718499ae20811250`) and
v0 (`3fc0521f850ff20353f415873d9f5a6968a81fe7ba30f61438691ae0f32b46e5`). Section 11 carries
the full history. No version is deleted.

**The experimental design is unchanged.** 15 cells, 10 seeds, the same hypotheses, as
approved in all three reviews. v3 corrects inferential rules and one factual claim about
what the data contains.

**Two findings from reading the source and the data decide this version.** Section 2.1
settles the Click leakage question — the implementation is clean, and the v2 description
of it was wrong. Section 5.1 reports that the cluster bootstrap promised in v1 and v2
**cannot be implemented as specified**, and says what replaces it.

---

## 0. Design sensitivity and outcome categories

### 0.1 The MDE is a sensitivity indicator, not a decision rule

> **MDE = 2.8016 × SE(Δρ)**, SE from the bootstrap of this run.

Reported beside every comparison; never a decision criterion. Three declared limitations:
it is a normal approximation; it uses the **nominal, unadjusted** α, so true sensitivity
under the multiplicity control of 5.5 is **worse** than printed; and it is not an
equivalence margin.

### 0.2 Four outcome categories

| Outcome | Criterion |
|---|---|
| **SUPPORTS** | Holm-adjusted bootstrap p < 0.05 for superiority, Δρ > 0 |
| **REFUTES** | Holm-adjusted bootstrap p < 0.05 for superiority, Δρ < 0 |
| **EQUIVALENT** | TOST passes at **Δ = 0.03** after Holm adjustment |
| **INCONCLUSIVE** | none of the above |

**Precedence.** If superiority is significant *and* TOST passes, the result is
**SUPPORTS (TRIVIAL)** when Δρ > 0 and **REFUTES (TRIVIAL)** when Δρ < 0 — statistically
detectable, scientifically negligible. Superiority takes precedence in both directions;
the qualifier is mandatory and never dropped. The two trivial labels are symmetric: a
negligible harm is reported with the same force as a negligible benefit.

**Equivalence margin Δ = 0.03, on scientific grounds alone.** v2 set Δ = 0.10 and
justified it by what the design could demonstrate. That reasoning is backwards — a margin
chosen for attainability declares equivalent whatever the study is too small to resolve —
and it is withdrawn. Effects of 0.036–0.068 are the ones this project treats as
scientifically interesting, so the margin must sit **below** them: **Δ = 0.03**.

**The consequence, declared in advance — unlikely, not impossible.** TOST at Δ = 0.03
needs SE(Δρ) < 0.01824. For paired Spearman estimators,
SE(Δρ) = √(2(1−r)/(n−1)), where **r is the correlation between the two arms' estimators**.
That formula reproduces the planning table exactly (n = 242, r = 0.9 → MDE 0.081), so the
question is simply what r the arms achieve:

| assay group | n | r required for EQUIVALENT at Δ = 0.03 |
|---|---|---|
| HIC, SEC, SMAC, AC-SINS ×2 | 242 | 0.9599 |
| Tonset, Tm1 | 234 | 0.9612 |
| PR_CHO, PR_Ova | 197 | 0.9674 |
| Tm2 | 193 | 0.9681 |
| HAC | 94 | 0.9845 |

Equivalently, at the r = 0.9 the planning table assumes, n ≈ 604–619 would be needed —
2.5× to 6.6× the data available.

So **EQUIVALENT is unlikely, and it is not impossible.** It is reached if two arms that
differ by a single feature block pair above r ≈ 0.96, which is high but not out of reach;
r = 0.9 was a planning guess, never a measurement. The realized r is computed from the
bootstrap and reported beside every equivalence test, so whether the category was within
reach is visible from the results rather than assumed here.

This is the difference from v1's deleted NULL category, and it is a difference in kind.
NULL was **logically** impossible: its two conditions contradicted each other, so no
sample size, no pairing and no data could ever satisfy it. EQUIVALENT at Δ = 0.03 is a
coherent rule that this run may or may not have the precision to satisfy. A rule that
could be met is honest even when it probably will not be; a rule that nothing could ever
meet is not.

An interval check against Δ = 0.10 is also printed, as **descriptive sensitivity only**.
It is never reported as an equivalence claim and never enters a decision.

### 0.3 Pooling across assays does not automatically buy power

> Var(mean) = (Var/k) · [1 + (k−1)·ρ_inter]

| ρ_inter | eff. k (11 global) | MDE ratio | eff. k (3 thermal) | MDE ratio |
|---|---|---|---|---|
| 0.0 | 11.00 | 0.302 | 3.00 | 0.577 |
| 0.2 | 3.67 | 0.522 | 2.14 | 0.683 |
| 0.4 | 2.20 | 0.674 | 1.67 | 0.775 |
| 0.6 | 1.57 | 0.798 | 1.36 | 0.856 |
| 0.8 | 1.22 | 0.905 | 1.15 | 0.931 |
| 1.0 | 1.00 | 1.000 | 1.00 | 1.000 |

At ρ_inter = 1 the pooled endpoint has exactly the power of a single assay. ρ_inter is
estimated by the bootstrap and reported.

---

## 1. What is already known

- Click chose `full_esm` in **120 of 130** assay-seed runs; the exception is Tm1
  (`body50_pinze`, 10 of 10).
- `body50_pinze` changes **two** things against `full_esm` — it adds the Pinze *and* cuts
  ESM from 1280 to 50 dimensions. Tm1 is confounded.
- **Eleven assays are eligible** (split-half lower CI bound > 0.5), from
  `docs/assay_reliability.md` at commit `14c2f7a`: HIC 0.997, HAC 0.996, PR_CHO 0.990,
  Tm2 0.984, PR_Ova 0.982, AC-SINS pH 7.4 0.956 [0.934, 0.972], Tonset 0.951, SEC 0.944,
  SMAC 0.931, Tm1 0.907, AC-SINS pH 6.0 0.814.
- **Purity** (ICC 0.047, split-half −0.062 [−0.396, +0.185], ceiling CI [0.000, 0.570])
  and **Titer** (not estimable) are excluded from **endpoints**, not from the experiment.
  Low reliability bounds what a correlation on that target *means* biologically; it does
  not make a comparison between two arms on that target invalid as a comparison of
  predictive performance. Both are therefore scored, reported and treated as
  **exploratory**, and no biological claim rests on either. v2 excluded them too broadly.
- The GDPa1 linker comparison is **INCONCLUSIVE**: its effects (0.036–0.068) sit below the
  planning MDE. The only comparison exceeding it was on Purity, which is uninterpretable
  biologically.
- **GDPa4's 71 monospecifics are all GDPa1 antibodies, and Ginkgo describes them as 65
  parentals plus 6 bridging controls.** Both are true and they were never in conflict.
  Measured from `GDPa4_OPEN_sequences.csv`: of 71 monospecific rows, **71 match GDPa1 by
  exact VH|VL sequence and 71 by name; 0 match neither** (sealed label files were not
  opened). The 65 / 6 split is Ginkgo's own README, reported by the fourth review; it
  describes **experimental function**, not provenance, and a bridging control may equally
  be a GDPa1 member. The distributed file carries no column marking the split — its
  monospecific rows vary only in `comments`, `status` and `highest_clinical_trial` — and
  the README could not be re-read in this session, so that figure is recorded on the
  fourth review's authority, not verified here. For this protocol only the membership
  matters: **all 71 are GDPa1 training data.**

---

## 2. The design

Unchanged and approved: the 2 × 4 × 2 factorial, Body × ESM × Pinze, 15 fitted cells
(`b0_esm0` excluded as an empty matrix).

| Body | ESM none | ESM PCA-20 | ESM PCA-50 | ESM full 1280 |
|---|---|---|---|---|
| **ON**, Pinze OFF | `b1_esm0` | `b1_esm20` | `b1_esm50` | `b1_esmfull` = `full_esm` |
| **ON**, Pinze ON | `b1_esm0_pz` = `pinze_only` | `b1_esm20_pz` = `body20_pinze` | `b1_esm50_pz` = `body50_pinze` | `b1_esmfull_pz` |
| **OFF**, Pinze OFF | — excluded | `b0_esm20` | `b0_esm50` | `b0_esmfull` |
| **OFF**, Pinze ON | `b0_esm0_pz` | `b0_esm20_pz` | `b0_esm50_pz` | `b0_esmfull_pz` |

**Contrast counts, enumerated from the cell layout rather than asserted: 7 Pinze
contrasts** (Body ON at all four ESM levels; Body OFF at PCA-20, PCA-50, full) **and
7 Body contrasts** (Pinze ON at all four ESM levels; Pinze OFF at PCA-20, PCA-50, full).

**Aggregation, specified.** For a block and an assay, the effect is the **unweighted mean
of that block's matched paired contrasts** on that assay — seven for Pinze, seven for
Body. Endpoints then pool those per-assay effects as in section 4. No weighting by n, no
selection of a subset.

### 2.1 Click does not leak. The v2 description of it was wrong.

The third review inferred, from v2 section 2.1, that Click selects one configuration by
majority vote across outer folds and then uses it to produce all out-of-fold predictions —
which would let fold *k*'s labels influence fold *k*'s own prediction through the votes of
the other folds. **That inference was correct given what v2 said. v2 described the wrong
method.** The source at commit `14c2f7a`:

- `src/adsentinel/train_cv.py` line 79 calls **`click.run_cv(...)`**, not
  `select_config(...)`.
- Inside `ClickSelector.run_cv`, for **each outer fold**: the inner leave-one-fold-out CV
  scores every configuration using `outer_train = folds != outer_fold` only; `best` is
  taken per outer fold; the model is then fitted on `outer_train` with **that fold's own
  `best`** and predicts `outer_val`.
- The majority vote exists in `run_cv` only as `self.selected_configs[target_name]`, a
  **reporting field**. It never touches `oof_preds`.
- `select_config`, the majority-vote method v2 described, is called in exactly one place:
  `src/adsentinel/predict.py` line 102 — the **heldout path**, where it selects using the
  GDPa1 training labels and folds alone. That is legitimate, and is precisely what the
  third review itself endorses for GDPa3.

**Conclusion: the configuration used to predict fold *k* is chosen without fold *k*'s
labels. There is no leakage through this mechanism, and the historical AdSentinel 2.7
cross-validation metrics are not contaminated by it.** No re-evaluation of past
performance is required on this account.

### 2.2 Click's comparators, corrected for what Click actually is

- **K1 — Click vs fixed `full_esm`.** Unchanged. The only comparator with a genuinely
  different selection rule.
- **K2 — per-fold selection scored with the full stacked model** instead of the
  `Ridge(alpha=1.0)` proxy. Isolates the cost of the selection criterion differing from
  the fitted model. **Scoped to 1 seed × the 3 thermal assays** (cost, section 3.2).
- **K3 — path-consistency check.** v2 defined K3 as pooled-score versus majority-vote
  aggregation. That does not apply: `run_cv` does not vote at all. K3 is respecified as
  the comparison between the **per-fold** selections `run_cv` makes and the **majority
  vote** `select_config` produces for the heldout path, per assay and seed. It asks
  whether the two code paths would choose the same configuration. It reuses scores already
  computed and **costs nothing**.
- The silent `body20_pinze` fallback (`best = ... if scores else "body20_pinze"`) is
  instrumented: every firing is counted and reported.

### 2.3 The 3D axis uses a fixed reference

The geometry block is added to **`b1_esmfull` (`full_esm`), fixed in advance** — chosen
because Click selected it in 120 of 130 prior runs, a fact established before this
protocol and not from this run. One paired contrast on the 326-structure feature set.
Exploratory.

---

## 3. Protocol

246 GDPa1 antibodies, official folds `hierarchical_cluster_IgG_isotype_stratified_fold`
(sizes 54, 49, 48, 46, 49). Thirteen assays scored, eleven eligible for endpoints. Fifteen
cells. Ten seeds: 1, 7, 13, 42, 101, 123, 777, 2024, 20261214, 31337. All arms share folds
and splits within a seed; every contrast is paired at the antibody level. PCA fitted inside
the training fold only. Per-antibody out-of-fold predictions saved for every cell, seed and
assay.

### 3.1 Seeds are not ten independent experiments

They share the antibodies and the fixed folds and vary only internal randomness, so they
measure **algorithmic** variance. Δρ is computed per seed, averaged across the ten, and
that average is what the bootstrap resamples. The across-seed SD is reported in its own
column and **never folded into the interval**. A contrast whose seed SD exceeds its |Δρ|
is flagged **SEED-UNSTABLE** — which matters, since the measured spread (HIC 0.408–0.441,
Tm2 0.104–0.158) is of the same magnitude as the effects under test.

### 3.2 Cost, with K2 and K3 counted

| component | Ridge-class fits | XGBoost fits |
|---|---|---|
| main grid, 15 × 13 × 10 × 5 outer folds = 9,750 outer trainings | 58,500 | 9,750 |
| K1, Ridge-scored inner CV | 39,000 | 0 |
| K2 at full scope (13 assays × 10 seeds) | 234,000 | 39,000 |
| K3, path-consistency | 0 | 0 |
| permutation diagnostic, B = 200, 3 assays | ~198,000 | 0 |
| **total at full scope** | **529,500** | **48,750** |

v2 reported 295,500 and 9,750 because it omitted K2, which alone **quadruples** the
XGBoost work. **K2 is scoped to 1 seed × 3 thermal assays — 5,400 Ridge and 900
XGBoost, 43× cheaper** — because it is exploratory.

> **No full run starts before a smoke test:** one assay, one seed, all 15 cells, timed,
> reporting seconds per outer training and projected wall-clock including every block above.

**Cut order if the budget binds, fixed in advance: (1) the permutation diagnostic,
(2) K2's remaining scope, (3) run the grid in stages across sessions.** The grid is not
reduced and **the seeds are not reduced** — v2 contradicted itself between sections 3.2
and 9 on this point; the seeds stand at ten, as approved in all three reviews.

---

## 4. Endpoints: four confirmatory tests, everything else exploratory

**Confirmatory family — Holm across all four together:**

| ID | Contrast | Endpoint |
|---|---|---|
| **C1** | Pinze ON vs OFF | **Endpoint T**: pooled Δρ over Tonset, Tm1, Tm2 |
| **C2** | `b1_esm50_pz` vs `b1_esm50` | **Tm1 alone** |
| **C3** | Body ON vs OFF | **Endpoint G**: pooled Δρ over the 11 eligible assays |
| **C4** | **Thermal selectivity of the Pinze** | **Δ_sel** = mean Δρ(thermal) − mean Δρ(non-thermal) |

**C4 is new and replaces v2's "Pinze on Endpoint G".** Showing that the Pinze improve the
thermal assays is not the same as showing they act **selectively** on them: a block that
improved everything equally would pass the first and fail the second, and selectivity is
what the hypothesis actually claims. Δ_sel is a difference of differences computed from
predictions the design already produces — **no extra training**. Its interval comes from
the same joint bootstrap, so the correlation between the two halves is carried properly.

C1 tests the project's scientific hypothesis. **C2 is the direct test of the hypothesis
formed on 15 December** — that the `body50_pinze` advantage on Tm1 survives once ESM-50
without the Pinze is controlled for — named confirmatory in advance so that it cannot
later be presented as an incidental finding, and so that section 6's prediction, which
calls it the most likely to be wrong, is adjudicated against a declared test.

**Everything else is exploratory**: the remaining Body and Pinze contrasts, the ESM axis,
K1/K2/K3, the 3D arm, Purity, Titer and every per-assay breakdown. Nominal intervals, no
correction, **no confirmatory claim may rest on one**.

---

## 5. Statistics

### 5.1 The cluster bootstrap cannot be implemented as v1 and v2 promised

v1 and v2 both specified a "joint cluster bootstrap over antibody clusters". **GDPa1 v1.2
does not distribute cluster membership.** Its 30 columns include
`hierarchical_cluster_fold`, `random_fold` and
`hierarchical_cluster_IgG_isotype_stratified_fold` — three **fold** assignments, five
blocks each — and no antibody-level cluster identifier. The clustering that produced the
folds was not published with the data.

Reconstruction from the AHo-aligned sequences was attempted. Single-linkage on
(1 − identity) over the concatenated heavy and light AHo alignments, against the official
folds:

| identity threshold | clusters | clusters straddling folds | largest | singletons |
|---|---|---|---|---|
| 0.05 | 243 | 0 | 2 | 240 |
| 0.10 | 238 | 2 | 2 | 230 |
| 0.15 | 197 | 10 | 17 | 177 |
| 0.20 | 94 | 11 | 67 | 76 |
| 0.25 | 43 | 8 | 167 | 33 |

The only threshold whose clusters respect the official fold boundaries is 0.05, where the
clusters are near-singletons (243 for 246 antibodies) and a bootstrap over them is an
antibody bootstrap under another name. At thresholds that yield real clusters they straddle
folds, because the official folds are **also isotype-stratified** — the stratification step
destroys the containment that would let the clustering be recovered. **Ginkgo's clusters
cannot be reconstructed from what is distributed.**

The repository had already recorded this. `docs/linker_comparison.md` states that the
bootstrap resamples antibodies rather than clusters and that a cluster bootstrap would give
wider intervals; `docs/3D_results.md` notes that with only five folds a fold-level bootstrap
is crude. **v1 and v2 promised an instrument the project had already documented as
unavailable.** That is an error of mine, not of either review.

**What replaces it: three bootstraps, all reported, 10,000 resamples each, seed 20261214,
all operating on the saved out-of-fold predictions with no refitting.**

| | unit | n units | expected behaviour |
|---|---|---|---|
| **B-primary** | clusters reconstructed at identity threshold **0.15**, declared as *this protocol's* definition and not Ginkgo's | 197 | the operative interval |
| **B-narrow** | individual antibodies | 246 | usually the narrowest, because it ignores within-cluster dependence |
| **B-wide** | the five official folds | 5 | usually the widest, and unstable: five resampling units |

The threshold 0.15 is fixed in advance. The 10 clusters that straddle folds are reported,
not removed. Every draw is applied to the **whole result matrix at once** — every assay,
cell, contrast and seed-average together — so the inter-assay correlation of section 0.3 is
carried by the resampling and need not be modelled.

**Decision rules use B-primary.** B-narrow and B-wide are reported beside it on every
confirmatory contrast, as comparators.

> **They are not proven bounds.** Nothing guarantees that an antibody bootstrap is
> always narrower than a cluster bootstrap, or that a five-unit block bootstrap is always
> wider: with only five resampling units B-wide is unstable and can come out narrower by
> chance. The expected ordering is the usual one, not a theorem, and the three are
> reported as three estimates rather than as a bracket.

If the three agree, within-cluster dependence is not biting on these contrasts. If
B-primary is materially wider than B-narrow, that is evidence **about these contrasts**
that antibody-level intervals understate uncertainty on quantities of this kind, and it is
a reason to **re-examine** the intervals this project has already published — on
reliability and on the linker comparison — not a demonstration that they are optimistic.
Those were computed on different quantities, and whether the same gap applies to them is
an empirical question this run does not answer.

> **Declared limitations.** (i) The clusters are this protocol's own reconstruction, not
> the ones behind the official folds; they are a proxy for sequence-similarity dependence,
> not a recovery of Ginkgo's design. (ii) No model is refitted, so all three intervals are
> **conditional on the fitted models** and cover the sampling of antibodies, not the
> variability of the training procedure. A fully unconditional bootstrap would need
> ~10,000 × 9,750 trainings and is not feasible. Every interval carries both qualifiers.

### 5.2 Bootstrap p-values, defined

For a contrast with bootstrap replicates Δρ*₁…Δρ*_B:

> p = 2 · min( #{Δρ* ≤ 0}, #{Δρ* ≥ 0} ) / B, floored at 1/(B+1) and capped at 1.

With B = 10,000 the floor is 9.999 × 10⁻⁵, which leaves ample room under Holm at m = 8
(the strictest threshold there is 0.00625).
TOST p-values are the two one-sided bootstrap tail probabilities against −Δ and +Δ; the
TOST p is their maximum.

### 5.3 Multiplicity: Holm, not BH

Holm is uniformly at least as strict as BH and is valid under **arbitrary** dependence;
C1–C4 share antibodies, folds and fitted models and are strongly dependent, so BH's
conditions are not assured.

**The family holds eight p-values, not four.** v3 stated that superiority and equivalence
tests for a contrast enter the same family and then applied Holm at m = 4. That was
internally inconsistent. Each of C1–C4 contributes **one superiority test and one TOST
equivalence test**, so m = 8, with thresholds α/(m−i+1):

| rank i | Holm threshold α/(m−i+1) |
|---|---|
| 1 | 0.00625 |
| 2 | 0.00714 |
| 3 | 0.00833 |
| 4 | 0.01000 |
| 5 | 0.01250 |
| 6 | 0.01667 |
| 7 | 0.02500 |
| 8 | 0.05000 |

> **The cost of this, declared.** Section 0.2 states in advance that EQUIVALENT at
> Δ = 0.03 is almost certainly unreachable at this sample size. Four tests that will not
> reject still sort last in Holm's step-down, so the four superiority tests occupy ranks
> 1–4 of 8 and face 0.00625, 0.00714, 0.00833 and 0.01000 in place of 0.01250, 0.01667,
> 0.02500 and 0.05000 — between **2.0× and 5.0× stricter**. A test that cannot reject
> contributes no false positives, so this is a power cost with no error-rate benefit. It
> is adopted because the fourth review requires one family, and the cost is recorded here
> rather than hidden. Anyone preferring two families of four should say so before the
> freeze; the protocol is coherent either way and the thresholds for both are above.

**Intervals versus decisions.** Decisions are taken on **Holm-adjusted p-values**.
Nominal 95% intervals are reported for description and are explicitly labelled as **not**
the decision instrument — v2 left these two in conflict and the third review was right to
flag it. Exploratory results carry nominal intervals and no correction.

### 5.4 The permutation is a diagnostic, with a quantitative halt rule

Permuting labels destroys **all** signal, so it tests "this pipeline predicts nothing", not
"the Pinze add nothing over ESM". It is a leakage and optimism diagnostic; the inferential
instrument is the bootstrap.

- **Scheme, now exactly specified.** Clusters are the B-primary clusters of 5.1. Clusters
  are grouped by **exact size**; within each exact-size group a random derangement
  reassigns whole label blocks. A cluster whose size is unique to it cannot move and is
  left in place. The **achieved permutation rate** — the fraction of antibodies whose label
  moved — is computed and reported for each draw; below 0.8 the scheme is reported as
  degraded and the diagnostic is read as such. No truncation, padding or resampling of
  mismatched blocks: a block is swapped whole or not at all.
- **B = 200**, one seed, full pipeline including per-fold Click selection, on three assays
  named in advance: **Tm1**, **HIC**, **AC-SINS pH 6.0**.
- **Halt rule, both conditions required.** Under permutation Spearman ρ has mean 0 and
  SD ≈ 1/√(n−1) = 0.064 at n = 242, so **a non-zero permuted ρ is expected and is not
  leakage**. The run halts only if **(a)** the mean permuted ρ differs from zero at
  p < 0.001 over the B draws **and (b)** |mean permuted ρ| > 0.05.
- No permutation p-value feeds any decision.

> **Correction carried from v2.** v1 claimed that with B = 200 no per-assay permutation
> test could reach significance after BH. That was wrong: BH compares the i-th ordered
> p against (i/m)·α, and with B = 200, m = 13, two tests at the floor already suffice.
> Withdrawn in v2, restated here for the record.

---

## 6. Predictions, frozen before the run

Unchanged since v0.

| Component | Prediction |
|---|---|
| Body | Small positive contribution, probably inconclusive per assay |
| Pinze | Positive on the thermal assays only; inconclusive elsewhere |
| Pinze selectivity (**C4**) | Δ_sel positive — the thermal gain exceeds the non-thermal gain |
| Click | Marginal over all comparators, because it almost always picks the same configuration |
| ESM-2 | The dominant block on all non-thermal assays |
| 3D | Selective: HIC and SMAC |
| Tm1 (**C2**) | The `body50_pinze` win survives when ESM-50 without Pinze is controlled for — **this is the prediction most likely to be wrong** |
| Overall | More inconclusive results than conclusions |

---

## 7. External validation on GDPa3

GDPa3 is spent once and is **not** used for the ablation: at n = 80 the planning MDE is
0.143, roughly three times the effects of interest.

Two questions and no others:

1. **What does the frozen AdSentinel 2.7 achieve on antibodies never used for training?**
   A level, not a difference. Per assay, with a bootstrap interval.
2. **Linker-matched versus mismatched embeddings**, one paired comparison. Declared in
   advance as likely INCONCLUSIVE.

For GDPa3 the configuration is selected on **all of GDPa1**, via `select_config` as
`predict.py` already does. With no outer fold to protect, this is correct, and all three
reviews agree on it.

### 7.1 Sequence similarity bounds the scope of the claim

GDPa3 shares **zero identical** VH|VL sequences with GDPa1 — which excludes duplication,
not similarity. Computed and reported whatever the result: maximum pairwise identity of
each GDPa3 antibody against the whole GDPa1 training set, for VH, VL and the
concatenation, with the full distribution; and endpoint 1 reported **overall and
stratified** by nearest-neighbour identity at < 80%, 80–90%, > 90%, bins fixed in advance.

A result holding only in the > 90% stratum **bounds the scope of the generalisation claim
to near neighbours**. It is not a demonstration of memorisation — similar antibodies can
genuinely have similar properties, and that is biology. Distinguishing the two would need
a held-out set with controlled identity, which this design does not have.

### 7.2 Two failure modes that are silent if ignored

- GDPa3 carries **no AHo alignments**. ANARCI runs on the 80 before the zoom block and
  **must raise and halt on any numbering failure**, never return zeros — the failure mode
  fixed for the ESM block in PR #6. Regression test required.
- GDPa3 identifiers do not match the competition file; all 80 VH|VL pairs are identical, so
  the join is on **sequence**. A fallback to name must raise.

### 7.3 Freeze checklist, completed and hashed before any label is read

Model weights and the fitted pipeline; the embedding matrices with their generation
parameters (model string, layer, pooling, linker form); all seeds; the preprocessing chain
including fitted PCA objects and the isotype encoding; the metric definitions and scoring
code; **the cluster definition of 5.1, including the threshold and the resulting
assignment**; the per-antibody predictions. The SHA-256 of the bundle is recorded before
the labels are touched.

---

## 8. What this cannot establish

- Nothing about GDPa4 or GDPa5. All 71 GDPa4 monospecifics are GDPa1 antibodies
  (section 1); GDPa5 is VHH-Fc with no light chain, which this pipeline cannot process
  without silently producing zeros.
- Nothing causal about *why* a component helps where it does.
- Nothing beyond this assay platform and these 326 antibodies.
- Nothing biological from Purity or Titer.
- Nothing unconditional about training variability (5.1).
- Nothing confirmatory from any exploratory contrast (section 4).
- Nothing about dependence structure finer than this protocol's own reconstructed clusters,
  since the real ones are not distributed (5.1).
- EQUIVALENT is expected to be unreachable at this sample size (0.2).

---

## 9. Compute budget — settled

**15 cells, 10 seeds, 9,750 outer trainings.** Approved in all three reviews. Seeds are not
reduced. Smoke test first; cut order in 3.2.

---

## 10. Nothing is open

Both points v3 left open are settled.

1. **The three-bootstrap scheme of 5.1 is approved**, with the threshold 0.15
   (85% identity) accepted as this protocol's operating definition, and with the
   bracket claim corrected: B-narrow and B-wide are comparators, not proven bounds.
2. **GDPa4 is reconciled.** The measurement (71 of 71 in GDPa1) and Ginkgo's README
   (65 parentals + 6 bridging controls) describe different things — provenance and
   experimental function — and are both recorded in section 1.

The design, the endpoints, the predictions and the inferential rules are all settled.
This document is ready to freeze.

---

## 11. Revision history

### v3.1 → v3.2 (one precision; frozen)

| # | Change | Raised by |
|---|---|---|
| 1 | Section 0.2: "EQUIVALENT will almost certainly never be assigned" replaced by the pairing correlation that would attain it (r ≈ 0.96, 0.985 for HAC), with the realized r reported beside every equivalence test. Low probability is not mathematical impossibility, and v3.1 blurred the two | review 4 |

Holm at m = 8 is retained on the fourth review's explicit decision: less power in exchange
for stricter overall false-positive control.

### v3 → v3.1 (four corrections, no change of method)

| # | Change | Raised by |
|---|---|---|
| 1 | Holm family corrected from **m = 4 to m = 8**: each confirmatory contrast contributes a superiority *and* a TOST p-value, which v3 asserted and then failed to apply. The resulting power cost is computed and declared | review 4 |
| 2 | **REFUTES (TRIVIAL)** added for symmetry with SUPPORTS (TRIVIAL) | review 4 |
| 3 | B-narrow and B-wide demoted from "lower and upper bound" to comparators: the ordering is expected, not guaranteed, and with five units B-wide can come out narrower by chance | review 4 |
| 4 | The claim that a B-primary / B-narrow gap would show every published interval to be optimistic is withdrawn: it would be evidence about these contrasts and a reason to re-examine the published ones, nothing more | review 4 |
| 5 | GDPa4 reconciled: 71/71 membership (measured) and 65 + 6 function (Ginkgo's README, on review 4's authority — the distributed file carries no such split and the README was not re-read here) | review 4 |

### v2 → v3

| # | Change | Raised by |
|---|---|---|
| 1 | **Click acquitted**: `run_cv` selects per outer fold; the majority vote is a reporting field; `select_config` is used only on the heldout path. No leakage, no re-evaluation of past metrics needed. v2 described the wrong method | review 3, settled from source |
| 2 | **The cluster bootstrap of v1 and v2 is not implementable**: GDPa1 ships no cluster membership and the clustering cannot be reconstructed. Replaced by three declared bootstraps (B-primary / B-narrow / B-wide) | found while checking review 3's point 1 |
| 3 | Equivalence margin 0.10 → **0.03** on scientific grounds; v2's attainability-based justification withdrawn; unreachability at this n declared in advance | review 3 |
| 4 | **Holm replaces BH** on the confirmatory family; bootstrap p-values defined; interval-versus-decision conflict resolved; SUPPORTS (TRIVIAL) precedence rule added | review 3 |
| 5 | **C4 replaced by the thermal-selectivity contrast** Δ_sel; block aggregation specified; contrast counts enumerated from the layout | review 3 |
| 6 | v1's NULL described as near-vacuous rather than provably empty: the proof assumed symmetric intervals, and percentile bootstrap intervals are not symmetric | review 3 |
| 7 | Purity and Titer restored as exploratory targets; excluded from endpoints and biological claims only | review 3 |
| 8 | **GDPa4: measurement contradicts the review** — 71 of 71 monospecifics match GDPa1 by sequence and by name, 0 match neither | review 3, measured |
| 9 | Permutation scheme for unequal cluster sizes specified exactly: exact-size derangement, whole blocks, achieved rate reported | review 3 |
| 10 | Seed contradiction between v2 sections 3.2 and 9 resolved: seeds are not reduced | review 3 |
| 11 | K2 counted (234,000 Ridge + 39,000 XGB, 4× the XGBoost of v2) and scoped to 1 seed × 3 thermal; K3 respecified as a free path-consistency check | review 3 |

### v1 → v2

NULL deleted as vacuous and replaced by TOST; MDE demoted to a sensitivity indicator; v1's
BH claim withdrawn; confirmatory family introduced; bootstrap conditionality declared;
eligible assays corrected 10 → 11; permutation halt rule quantified; GDPa3 "memorisation"
softened to a scope bound; 3D anchored to a fixed configuration; Click comparators
rewritten from source; cost restated with a mandatory smoke test; external-validation
freeze checklist added. All from review 2.

### v0 → v1

Body actually ablated (15 cells); MDE realized from the bootstrap SE; the pooling-power
claim withdrawn; thermal endpoint added; permutation reclassified as a diagnostic and made
cluster-level; joint bootstrap; seeds averaged rather than treated as replicates; Click
comparators; Purity wording; linker reclassified NULL → INCONCLUSIVE; GDPa3 identity
analysis; ANARCI must halt. All from review 1.

Every substantive change across three revisions came from review or from checking the
source and the data. The scientific predictions of section 6 are unchanged from v0, which
is the point of having frozen them.
