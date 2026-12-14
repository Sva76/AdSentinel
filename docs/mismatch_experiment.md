# Does the embedding mismatch explain the heldout collapse?

**Status: confirmatory. Pre-registered before any sequence was embedded.**
Pre-registration: [`mismatch_experiment_preregistration.txt`](mismatch_experiment_preregistration.txt),
SHA-256 `122b53ee93fea44c99380ed900c3b971988fa8aa2af011688e512c1f4239ca88`.

**Headline: the primary endpoint is null. The mismatch is real, its cost is small, and it
does not explain the heldout collapse.**

## Why it was run

The 246 training vectors were pooled over `VH + GGGGSGGGGSGGGGS + VL`; the 80 competition
heldout embeddings over plain `VH + VL`. Both verified directly (see
[`../data/README.md`](../data/README.md)). An earlier draft of this repository argued that
this mismatch explained the heldout collapse better than overfitting did, on the grounds
that a small systematic perturbation would preserve a strong signal and destroy weak ones
— which is the pattern observed. That was a story that fitted the data. This experiment
was built to test it rather than keep telling it.

## Design

A 2×2 on the 246 GDPa1 antibodies, where the experimental values exist, so the answer does
not depend on the private GDPa3 labels. Official cluster-aware folds throughout.

| arm | trained on | validated on |
|---|---|---|
| A | with linker | with linker |
| B | with linker | **without** linker — the mismatch as it happened |
| C | without linker | without linker |
| D | without linker | with linker |

Within a pair the **fitted model is identical**: A and B share one model, trained on the
with-linker matrix, and differ only in which matrix it is applied to. So the comparison
isolates the representation and nothing else.

Primary endpoint: `Δ = ρ(A) − ρ(B)` on ESM-only ridge, deterministic given the folds;
interval from a paired bootstrap over antibodies, 4000 resamples, Benjamini-Hochberg
across the five submission assays. Secondary: the same on the full Click + XGBoost
pipeline over ten pre-registered seeds.

**Gate**, pre-registered: ten of the 246 were regenerated with the linker and compared to
the stored vectors. Maximum absolute component difference **9.5 × 10⁻⁷** against a 10⁻⁴
threshold — the notebook reproduces the original procedure, so an arm difference cannot be
an artefact of the notebook.

## Result

![Primary and secondary endpoints of the pre-registered mismatch experiment](figures/mismatch_experiment.png)

Primary, ESM-only ridge:

| Assay | n | Δ(A−B) | 95% CI | p (BH) | meets the rule |
|---|---|---|---|---|---|
| HIC | 242 | +0.031 | [−0.005, +0.065] | 0.111 | no |
| Titer | 239 | +0.031 | [−0.004, +0.067] | 0.111 | no |
| Tm2 | 193 | +0.038 | [−0.037, +0.112] | 0.211 | no |
| PR_CHO | 197 | +0.008 | [−0.021, +0.037] | 0.290 | no |
| AC-SINS pH 7.4 | 242 | −0.024 | [−0.056, +0.008] | 0.117 | no |

**0 of 5.** Every interval crosses zero. By the rule fixed in advance, the result is null.

Secondary, full 2.7 stack, ten seeds, paired within seed:

| Assay | mean Δ | range | seeds sharing the sign |
|---|---|---|---|
| Titer | +0.081 | [+0.004, +0.143] | 10/10 positive |
| PR_CHO | +0.044 | [+0.010, +0.084] | 10/10 positive |
| HIC | +0.042 | [+0.013, +0.079] | 10/10 positive |
| Tm2 | −0.034 | [−0.079, +0.025] | 9/10 **negative** |
| AC-SINS pH 7.4 | +0.019 | [−0.038, +0.079] | 7/10 positive |

Three assays show a consistent cost; Tm2 consistently goes the other way, i.e. the
mismatch slightly *helps* it. The pre-registration says the secondary cannot overturn a
null primary, and it does not.

That the effect appears on the stack and not on ridge is mechanically unsurprising:
gradient-boosted trees split on absolute feature values and are far more exposed to a
systematic covariate shift than a linear model, which can absorb part of it. **Ridge was
chosen as the primary endpoint for its low variance, and that choice made the primary
relatively insensitive to the effect being looked for.** That is a design error, and it is
recorded rather than repaired: moving the primary to the stack after seeing the result is
exactly the move the pre-registration exists to prevent. A new pre-registered experiment
with the stack as primary would be legitimate; reinterpreting this one would not.

## How much of the collapse does it explain?

Taking the secondary at face value — the most favourable reading available:

| Assay | CV | heldout | drop | mismatch effect | share of the drop |
|---|---|---|---|---|---|
| PR_CHO | 0.429 | 0.054 | 0.375 | +0.044 | **12%** |
| AC-SINS pH 7.4 | 0.370 | 0.038 | 0.332 | +0.019 | **6%** |
| Titer | 0.286 | −0.028 | 0.314 | +0.081 | **26%** |
| HIC | 0.428 | 0.495 | — | +0.042 | did not collapse |
| Tm2 | 0.182 | 0.203 | — | −0.034 | did not collapse |

HIC and Tm2 scored **higher** on the heldout than in cross-validation, so for those there
is no collapse to explain. Where there was a collapse, the mismatch accounts for between
6% and 26% of it, and that is an upper bound: this experiment holds the antibody
population constant, while the real heldout also changed population (GDPa3 is 100% IgG1,
enriched for long CDR-H3).

**So the mismatch should be fixed, and fixing it will not recover the submission.** The
larger part of the collapse remains unexplained by anything measured here, and the
competition's own finding — that cross-validation scores systematically exceeded held-out
performance across submissions — remains the better account of it.

## Also pre-specified

Is the plain procedure better than the linker one outright? `Δ(C−A)` favours plain on 6 of
13 assays and the linker on 7, with no assay beyond ±0.04. **No evidence either way.** The
hypothesis that the linker was a mistake from the start is not supported.

## Files

[`mismatch_primary_bootstrap.csv`](mismatch_primary_bootstrap.csv),
[`mismatch_ridge_2x2.csv`](mismatch_ridge_2x2.csv) (all four arms, all thirteen assays),
[`mismatch_stack_per_seed.csv`](mismatch_stack_per_seed.csv) (every seed, not just the
summary).
