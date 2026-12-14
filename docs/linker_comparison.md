# Is the linker worth keeping? 2.7a vs 2.7b

**Status: confirmatory. Pre-registered before anything was fitted.**
Pre-registration: [`linker_comparison_preregistration.txt`](linker_comparison_preregistration.txt),
SHA-256 `f803094e012c4dab0cc8c435b6746173f73bccbf6dd9e74d2f26d17422dd265d`, verified identical
to the text in the notebook as delivered, before the run.

**Headline: null. Neither representation is better. The pre-specified negative control
fired, and what it exposed is a flaw in the method, not in the data.**

## The question

Both arms matched — each trains and validates on the same representation. **2.7a** uses
embeddings pooled over `VH + GGGGSGGGGSGGGGS + VL`, **2.7b** over plain `VH + VL`.
`Δ = ρ(2.7b) − ρ(2.7a)`; positive favours plain.

The lead came from the mismatch experiment, which reported Δ favouring plain on PR_CHO
(10/10 seeds) and Tm2 (9/10) among five assays. Testing that on those same five would be
circular, so the **primary endpoint is the eight assays that did not generate it**:
Purity, SEC %Monomer, SMAC, HAC, PR_Ova, AC-SINS pH 6.0, Tonset, Tm1. Model: the full
Click + XGBoost stack, ten seeds, paired within seed, official cluster-aware folds.

## Result

| Assay | Δ | 95% CI | p (BH) | seeds favouring plain | verdict |
|---|---|---|---|---|---|
| Tonset | +0.068 | [−0.023, +0.159] | 0.187 | 10/10 | null |
| AC-SINS pH 6.0 | +0.039 | [−0.059, +0.137] | 0.366 | 7/10 | null |
| SEC %Monomer | +0.037 | [−0.030, +0.097] | 0.243 | 10/10 | null |
| PR_Ova | +0.034 | [−0.008, +0.079] | 0.187 | 9/10 | null |
| Tm1 | +0.013 | [−0.053, +0.081] | 0.457 | 7/10 | null |
| HAC | +0.002 | [−0.062, +0.064] | 0.477 | 8/10 | null |
| SMAC | +0.001 | [−0.089, +0.088] | 0.477 | 7/10 | null |
| **Purity** | **−0.168** | **[−0.276, −0.062]** | **0.006** | 0/10 | favours the **linker** |

**0 of 8 favour plain.** The rule required at least two favouring plain and none favouring
the linker. It fails on the first clause alone, so the verdict does not depend on how
Purity is handled.

Secondary — the five that generated the lead: PR_CHO +0.039 (10/10 seeds, p BH 0.226) and
Tm2 +0.072 (9/10 seeds, p BH 0.116) keep their direction but **neither survives once a
sampling interval is attached**. HIC 5/10 and Titer 6/10 are coin flips.

That is the first lesson, and it is about the earlier experiment: **sign consistency
across ten seeds looked like evidence and was not.** Ten seeds share the same 246
antibodies and the same folds; they speak to the pipeline's own randomness, never to
sampling. The leads did not survive the first interval that addressed sampling.

## The control fired, and the reason matters

Purity was pre-specified as a negative control, on the grounds that its published column
has no reproducible ranking (split-half −0.062, 95% CI [−0.396, +0.185],
[`assay_reliability.md`](assay_reliability.md)), so any Δ there must be noise. The
pre-registration said that if it fired, the analysis was miscalibrated.

It fired at Δ = −0.168, p (BH) = 0.006, 10/10 seeds.

Two things were checked before concluding anything:

1. **Is the reliability figure measuring the right target?** Yes. The published Purity
   value is *exactly* the mean of its batch-1 replicates — verified, identical to 1e-6,
   as are HIC and SEC %Monomer. So the column really does have near-zero replicate
   reproducibility, and the ceiling really is near zero.
2. **Is the 2.7a arm's own correlation remarkable?** It reaches ρ = +0.137 on Purity.
   At n = 242 that is a nominal p = 0.034 — marginal. Across thirteen assays and two arms
   there are twenty-six such chances, so one marginal hit is what you would expect.

**The flaw is in the statistic, not the data.** A bootstrap confidence interval on Δ
measures how precisely Δ is estimated on *this* sample. It does not test whether Δ could
have arisen from nothing: resampling the same antibodies preserves a chance alignment
rather than breaking it. So a bootstrap CI can exclude zero for a quantity that is pure
sample-specific noise — and on Purity, where there is nothing to predict, that is exactly
what it did.

The control therefore did its job, by a route its author did not anticipate. It was
written to catch miscalibration and it caught a **method** error: this design needs a
permutation null — labels shuffled within folds, the whole Click selection and fit
repeated — not a bootstrap interval, to support a claim of this kind. Two reviews and the
author converged on the permutation control independently; the control firing is the
demonstration of why it is needed.

Separately, the control's stated rationale was wrong when written. "Any delta on Purity is
noise by construction" contradicts this repository's own reliability document, which says
the Purity ceiling is **not** bounded away from zero and its interval reaches 0.57. A
negative control must be something that *cannot* carry signal. Purity was never that.

## A cross-assay pattern, found after the fact

Eleven of the thirteen assays have a positive mean Δ — everything except AC-SINS pH 7.4
(−0.010) and Purity (−0.150). A sign test across assays gives p = 0.023.

**This is exploratory and weaker than it looks**, for two reasons that have to travel with
the number:

- **It was not pre-specified.** The registered rule was per-assay. A pattern across assays
  was noticed after seeing the table, which is the circumstance the pre-registration
  exists to make visible.
- **The thirteen assays are not independent.** They are measured on the same 246
  antibodies and several are biophysically related: pairwise |Spearman| between the
  columns has a median of 0.113 but reaches 0.785, with 19% of pairs above 0.3. A sign
  test assumes independence, so the effective number of tests is below thirteen and the
  nominal p is optimistic by an unknown factor.

What it is worth saying: no single assay is distinguishable, and the direction leans one
way more often than a coin would. That is a reason to design a test for it, not to
conclude it.

## Three limitations in how this was analysed

Raised in review and all three correct.

1. **The bootstrap resamples antibodies, not clusters.** The folds are cluster-aware
   precisely because antibodies within a hierarchical cluster are not independent, and
   the interval ignores that structure. A cluster bootstrap would give **wider**
   intervals. Every null here would stay null; the one result that is "significant" —
   Purity, the control — would become less so.
2. **The archive does not ship per-antibody predictions**, so the bootstrap cannot be
   recomputed from it. The notebook deletes them before packaging, to keep the zip small.
   That was the wrong trade: it makes the headline statistic unverifiable by anyone but
   the person who ran it. A re-run should keep them.
3. **The permutation null is still missing.** As above, it is the control this design
   needs, and nothing here substitutes for it.

## What this does and does not establish

- **Neither representation is generally better** on these 246 antibodies. Nothing in the
  primary set reaches significance in either direction except the control.
- The PR_CHO and Tm2 leads are **not confirmed**.
- Nothing here speaks to GDPa3, to the competition heldout, or to any other antibody set.
- The claims rest on a bootstrap interval that, as above, cannot distinguish a real effect
  from a sample-specific alignment. **Every number in this document inherits that
  limitation**, including the nulls.

## The geometry, corrected

An earlier reading of this data reported that 92.9% of the variance of the
linker-minus-plain difference lies on one direction, and took that to mean the linker adds
a near-constant vector. That SVD was **uncentred**, so it measured alignment with the mean
rather than constancy. Centred, the first direction holds **16.4%**, and 70 of 246
directions are needed for 90% of the variance.

What does hold: the mean difference vector has norm 0.436 against a typical per-antibody
residual of 0.118, and every antibody's difference lies within 25° of the mean direction
(cosines 0.909 to 0.983). So there is a strong common shift plus a high-dimensional
per-antibody perturbation.

The common shift is **predictively inert, by construction**: ridge absorbs a constant
per-feature shift into its unpenalised intercept, and a tree split `x ≤ t` becomes
`x ≤ t+c` — the same partition. Verified: removing the mean difference vector from the
2.7a features changes ridge's out-of-fold correlation by exactly 0.00e+00 on Purity,
Tonset and SEC %Monomer. So whatever difference the two representations make comes
entirely from the per-antibody residual, which is spread over tens of directions. There is
no single "linker signature" to isolate or subtract: inserting the linker changes the
attention context differently for every sequence.

## Files

[`linker_comparison_primary.csv`](linker_comparison_primary.csv),
[`linker_comparison_secondary.csv`](linker_comparison_secondary.csv),
[`linker_comparison_per_seed.csv`](linker_comparison_per_seed.csv) (every seed).
