# AdSentinel

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25301796.svg)](https://doi.org/10.5281/zenodo.25301796)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

Work on the **GDPa1** antibody developability benchmark (Ginkgo Antibody Developability
Benchmark). Two things live here, and the first is probably the more useful of the two:

1. **A reliability audit of the GDPa1 assay columns** — how much reproducible rank
   information each of the thirteen assays actually carries, measured from the replicate
   data in the dataset itself. It changes how the leaderboard should be read.
   → [`docs/assay_reliability.md`](docs/assay_reliability.md)
2. **AdSentinel 2.7**, an adaptive sequence-based model for the same benchmark, plus a
   3D structural layer added in December 2026. The code was written with AI assistance —
   see [How this work was made](#how-this-work-was-made).
   → [below](#2-adsentinel-27--the-model), and [`docs/3D_results.md`](docs/3D_results.md)
3. **A pre-registered ablation and a frozen external validation on GDPa3**, run in
   December 2026 against a protocol frozen before any execution. The Body block is
   confirmed to add information, pooled across the eligible assays; the CDR-zoom
   contrasts are underpowered rather than negative; seven of twelve assays transfer out
   of distribution.
   → [`docs/ablation_gdpa1.md`](docs/ablation_gdpa1.md) and
   [`docs/gdpa3_external_validation.md`](docs/gdpa3_external_validation.md)

---

# 1. How much of each GDPa1 column is predictable at all

Papers on GDPa1 report Spearman correlations against the published assay values. A
correlation of 0.40 reads as mediocre and a correlation of 0.00 reads as failure.
Neither reading is safe until you know how much reproducible ranking the target column
contains: an assay that cannot reproduce its own ranking cannot be predicted by
anything, and a model scoring zero against it is at the ceiling rather than below it.

GDPa1 ships replicate measurements, so this can be measured instead of assumed.
`reliability` is the ICC of a single replicate raised to the number of replicates
behind each published value; `ceiling` is √reliability, the highest correlation any
predictor can reach against a target that noisy; `split-half` is an independent
rank-based estimate of the same thing, and is the one to trust for a Spearman metric.
`best ρ here` is the best out-of-fold Spearman over the **thirteen-assay model sweep** in
[`notebooks/AdSentinel_3D_02_Predictive_Validation.ipynb`](notebooks/AdSentinel_3D_02_Predictive_Validation.ipynb)
— sequence lengths, ESM-2, 3D geometry and their combinations, ridge, on the official
cluster-aware folds. That sweep is the only set of models run across **all thirteen**
assays, which is why the ceiling is compared against it. It is **not** AdSentinel 2.7:
2.7 is a different pipeline (Click + XGBoost stacking) trained on five assays only, and
on Tm2 it and the sequence+isotype baseline both score higher than this column — see
[below](#results) and the note under that table.

| Assay | split-half reliability | 95% CI | ceiling | 95% CI | best ρ here | gap |
|---|---|---|---|---|---|---|
| Titer | not estimable | — | — | — | 0.293 | — |
| Purity | **−0.062** | **[−0.396, +0.185]** | 0.299 | **[0.000, 0.570]** | −0.006 | — |
| SEC %Monomer | 0.944 | [0.917, 0.963] | 0.960 | [0.902, 0.986] | −0.018 | **0.98** |
| SMAC | 0.931 | [0.900, 0.952] | 1.000 | [0.999, 1.000] | 0.483 | 0.52 |
| HIC | 0.997 | [0.996, 0.998] | 0.999 | [0.998, 0.999] | 0.595 | 0.40 |
| HAC | 0.996 | [0.988, 0.998] | 0.988 | [0.962, 1.000] | 0.742 | 0.25 |
| PR_CHO | 0.990 | [0.981, 0.994] | 0.995 | [0.992, 0.997] | 0.551 | 0.44 |
| PR_Ova | 0.982 | [0.972, 0.989] | 0.990 | [0.984, 0.994] | 0.510 | 0.48 |
| AC-SINS pH 6.0 | 0.814 | [0.739, 0.866] | 0.979 | [0.953, 0.991] | 0.157 | 0.82 |
| AC-SINS pH 7.4 | 0.956 | [0.934, 0.972] | 0.988 | [0.980, 0.993] | 0.447 | 0.54 |
| Tonset | 0.951 | [0.923, 0.968] | 0.993 | [0.990, 0.995] | −0.043 | **1.04** |
| Tm1 | 0.907 | [0.849, 0.946] | 0.985 | [0.975, 0.991] | 0.075 | **0.91** |
| Tm2 | 0.984 | [0.968, 0.992] | 0.996 | [0.995, 0.998] | 0.046 | **0.95** |

Intervals are 95% percentile intervals from a **cluster bootstrap**: 10,000 resamples of
antibodies with replacement, each antibody's replicates travelling with it, seed 20261214.
Split-half point estimates are given **untruncated**, not clipped at zero — which is why
Purity now reads −0.062 rather than the 0.000 reported before the bootstrap.

![Reliability of the thirteen GDPa1 assay columns, with bootstrap intervals](docs/figures/reliability_gdpa1.png)

**The published Purity column does not reproduce its own ranking — and the uncertainty
is very wide.** Split-half −0.062, 95% CI [−0.396, +0.185], with **68.8% of resamples at
or below zero**. The ICC-based ceiling of 0.299 carries an interval of [0.000, 0.570].
Every model in the sweep lands between −0.12 and −0.01.

Stated precisely, because the stronger version is not what was measured: the data are
consistent with this column carrying **no** reproducible rank information, and that is
where most of the resamples sit — but they are **not** consistent with a confident claim
that the ceiling is zero, since the interval reaches 0.57. Nor does any of this establish
that the underlying property is unpredictable; a better assay, or replicates spanning
batches, could show otherwise. What does follow, and is enough for a leaderboard: a
correlation reported against this column, in either direction, cannot be distinguished
from noise.

**SEC %Monomer and the three thermal assays are reliable and unpredicted.** Their
split-halves are 0.944, 0.951, 0.906 and 0.985: the rankings are real. Yet every model
here sits between −0.04 and +0.08, a gap of roughly 0.9 to 1.0 — by a wide margin the
largest in the table, and not attributable to assay noise. For the thermal assays there
is a concrete candidate explanation. Every representation in that sweep is computed on
the **Fv** (≈ 228 of ≈ 465 residues) and none of them encodes isotype. Heavy-chain
isotype alone — one three-level categorical variable, ridge, out-of-fold on the same
official folds — reaches **+0.389 on Tonset, +0.259 on Tm1 and +0.180 on Tm2**.

The one model in this repository that does encode isotype behaves accordingly: the
sequence + isotype baseline scores **0.251 on Tm2**, above both the sweep (0.046) and
isotype alone (0.180). That figure is from the original results table and has never been
re-run, so treat it as unverified — but its direction is the point. On the thermal
assays, what moves the needle here is isotype and not the Fv representation.

That is an association, not a demonstration. The reading it suggests — that the thermal
signal sits largely in the constant domains, which no model here looks at — is
consistent with what the assay measures (the CH2 transition is the first to unfold in an
IgG), but isotype co-varies with germline usage, format and development era, so a
confound is not excluded. Treat it as the hypothesis the data point to, and one that a
model with the full heavy chain would test directly.

**HIC, HAC, PR_CHO and PR_Ova are where modelling has room and partly works.** Gaps of
0.25 to 0.48 against reliable targets — the assays where an improvement is both possible
and attributable to the model rather than to the assay.

**The caveats are load-bearing, not boilerplate.** The replicates are *technical*,
within production batch 1: they measure repeatability on the same material, not
batch-to-batch variability. Every reliability figure is therefore an **upper bound** and
every ceiling is **optimistic**; a cross-batch ceiling would be lower and the gaps
smaller. The near-perfect ICCs for HIC and SMAC should be read as a symptom of exactly
that. √reliability is exact for Pearson and only approximate for Spearman, and
Spearman-Brown applied to medians of 1 to 3 replicates is a further approximation, not an
identity. The intervals are percentile intervals, with no bias correction. Titer has no
replicated measurements and is not estimable. Full method, per-assay detail and the
remaining caveats are in [`docs/assay_reliability.md`](docs/assay_reliability.md);
reproduce the table with:

```bash
python scripts/assay_reliability.py \
  --xlsx data/GDPa1_v1.2_20250814_full.xlsx \
  --csv  data/GDPa1_v1.2_20250814.csv \
  --out  outputs/assay_reliability_bootstrap.csv
```

This analysis is **exploratory and was not pre-registered**. It is a measurement about
the benchmark, not about AdSentinel, and anyone with the official GDPa1 release can
check every number in it.

---

# 2. AdSentinel 2.7 — the model

AdSentinel 2.7 is an adaptive sequence-based model for predicting antibody
developability properties on GDPa1. It operates on three feature blocks:

- **Block 1 – Body** (global): sequence physicochemical features + isotype encoding
- **Block 2 – Pinze** (zoom): CDR-specific descriptors (hydropathy patches, charge
  density, sticky regions, loop lengths)
- **Block 3 – ESM**: ESM-2 mean-pooled embeddings (1280-dim, pre-computed)

The **Click mechanism** selects the combination of these blocks per target property
using nested cross-validation, on the premise that different biophysical properties
depend on different levels of molecular detail.

## How Click works

- **Outer loop**: cluster-aware folds (official GDPa1 fold column) — honest evaluation
- **Inner loop**: tests each feature configuration and selects the best per target

| Config | Features | Dimensions |
|--------|----------|------------|
| `full_esm` | Global + full ESM-2 | ~1289 |
| `body50_pinze` | Global + CDR zoom + ESM PCA-50 | ~101 |
| `body20_pinze` | Global + CDR zoom + ESM PCA-20 | ~71 |
| `pinze_only` | Global + CDR zoom, no ESM | ~51 |

## Architecture

**Level 1 – Feature blocks**: global (composition, length, isotype); zoom (per-CDR
hydropathy, charge patches, sticky regions via sliding window); ESM-2 embeddings,
optionally PCA-compressed.

**Level 2 – Click selection**: nested CV tests each feature combination and selects the
best configuration per target.

**Level 3 – Regression**: ridge produces baseline predictions, XGBoost learns residual
nonlinear structure, out-of-fold stacking prevents leakage between the two levels.

> **December 2026: the linker was tested and kept.** A pre-registered comparison of the
> two representations — `VH + GGGGSGGGGSGGGGS + VL` against plain `VH + VL`, both arms
> matched — came out **null**: 0 of 8 primary assays favour either one. See
> [`docs/linker_comparison.md`](docs/linker_comparison.md), which also records why its
> negative control fired and what that exposed about the statistic used.

Every fitted transformation is fitted **once, on the training rows only**, and reused
everywhere else. Three bugs of that one family were found and fixed in December 2026:
the PCA was fitted on all rows inside the CV (leaking the validation fold), `predict.py`
fitted it twice independently (two different bases, so trained coefficients landed on
the wrong axes), and the isotype one-hot was built with `pd.get_dummies` on whichever
frame was being encoded, so its columns did not mean the same thing in training and at
prediction time. None of the three changed a published figure — the first two because
the PCA configurations never won the Click vote on the targets reported here, the third
because the training set contains all three isotypes either way. All five CV
correlations reproduce to the digit after the fixes.

## CDR zoom features

Extracted per CDR (H1, H2, H3, L1, L2, L3) from the AHo-aligned sequences supplied with
GDPa1:

- **Length**: CDR loop length (CDR-H3 ranges 4–22 residues in GDPa1)
- **Hydropathy**: mean, max, std of Kyte-Doolittle scores per CDR
- **Charge**: net charge and absolute charge density per CDR (histidine included)
- **Sticky patch**: maximum hydropathy in a sliding 5-residue window

## Results

Evaluated on the official GDPa1 cluster-aware fold column, with nested CV for
configuration selection.

| Property | Spearman ρ | Click config | p-value |
|-----------|-----------|--------------|---------|
| HIC | **0.428** | full_esm (5/5) | 3.3e-12 |
| AC-SINS (pH 7.4) | **0.370** | full_esm (4/5) | 3.0e-09 |
| PR_CHO | **0.429** | full_esm (5/5) | 3.1e-10 |
| Tm2 | **0.182** | full_esm (3/5), body20+pinze (2/5) | 1.1e-02 |
| Titer | **0.286** | full_esm (5/5) | 7.1e-06 |

Baseline, sequence + isotype only, no ESM: HIC 0.304, Tm2 0.251, AC-SINS pH 7.4 0.238,
PR_CHO 0.177, Titer 0.091 (n.s.).

Heldout set (competition submission): HIC 0.495, Tm2 0.203, PR_CHO 0.054, AC-SINS 0.038,
Titer −0.028.

> **The heldout path in this repository cannot reproduce that submission, and did not
> produce it.** Two bugs, both fixed in December 2026, made `python -m adsentinel.predict`
> incapable of generating a valid submission:
>
> 1. **No embeddings exist for the heldout antibodies.** The competition heldout set is
>    GDPa3, whose 80 antibodies share no identifier with the 246 in the ESM vectors file
>    — the match rate is **0/80**. `build_esm_features` filled the gap with 1280-dimensional
>    zero vectors and printed `[ESM] Matched 0/80` as if it were a statistic. An all-zero
>    input is a point the model never sees in training, where every component is non-zero
>    (up to |4.98|); with the block zeroed, prediction spread collapses by 6–14× and the
>    ranking no longer even agrees with a model trained without ESM (ρ = 0.05–0.24, negative
>    on Tm2). It is now a hard error.
> 2. **The isotype one-hot was not aligned.** GDPa1 holds IgG1/IgG2/IgG4 (9 global
>    features), GDPa3 is 100% IgG1 (7), so the script died on a shape mismatch. A heldout
>    set of IgG1 and IgG4 would instead have matched at 8 columns on both sides and fed
>    IgG4's indicator into the column learned as IgG2 — no error, wrong answer.
>
> HIC = 0.495 **strongly suggests** the submitted predictions were generated elsewhere
> (a notebook) with real embeddings for the 80, since zero-filling collapses prediction
> spread by 6–14×. That is an inference, not a demonstration: Spearman is invariant to
> scale, so a collapsed spread can still rank. Settling it requires scoring zero-filled
> predictions against the true GDPa3 values, which has not been done. Until then the
> heldout figures above are **probably** not an artefact of the zero-fill, and the
> narrower claim is the certain one: nothing in this repository reproduces them.
>
> **A separate defect in the same path has been measured**: the private archive of
> heldout embeddings was generated **without the 15-residue linker** that the training
> vectors use. 80/80 heldout tensors match `len(VH) + len(VL)` exactly, and the 246
> training generation logs record the embedded string as `VH + linker + VL`,
> character-for-character, 246/246. Both sides measured. Training and test features were
> built two different ways. See [`data/README.md`](data/README.md).
>
> **That defect does not explain these figures.** An earlier version of this note claimed
> it was a better explanation than overfitting. A pre-registered experiment has since
> tested that claim and it does not hold — see
> [`docs/mismatch_experiment.md`](docs/mismatch_experiment.md). On the primary endpoint no
> assay met the decision rule; on the secondary the cost is real but small, +0.04 to
> +0.08, against observed drops of 0.31 to 0.38. On a matched population the mismatch
> accounts for roughly 6% to 26% of the collapse — not an upper bound, since the effect
> could be larger on a population further from the training set. The rest is unexplained.
> **Done, December 2026.** The heldout embeddings were regenerated with the linker and
> the model was validated against the released GDPa3 labels under a frozen protocol. The
> figures in this note are superseded for the purpose of judging the model: see
> [`docs/gdpa3_external_validation.md`](docs/gdpa3_external_validation.md). They are left
> here because they document how the competition submission was actually produced, which
> the new run does not change.
>
> The collapse from CV to heldout on PR_CHO, AC-SINS and Titer is consistent with the
> competition's own published finding, that cross-validation scores on the public
> training set systematically exceeded held-out performance across submissions.

> **Reproduction note, December 2026.** Two figures in this table did not reproduce on
> a first re-run. The cause has since been established, and it is not the embedding
> file: re-running with the recovered original ESM-2 vectors — verified identical
> component by component to the ones behind the published table — changes nothing.
>
> **This pipeline is seed-sensitive, and the table reports single-run point estimates.**
> Click selects a configuration per fold through an inner split, and XGBoost is fitted
> on top of ridge; both move with the seed. Across four seeds on the official folds:
>
> | Property | published | seed 42 | seed 1 | seed 7 | seed 123 | range |
> |---|---|---|---|---|---|---|
> | HIC | 0.428 | 0.427 | 0.437 | 0.408 | 0.441 | 0.408–0.441 |
> | AC-SINS pH 7.4 | 0.370 | 0.367 | 0.347 | 0.410 | 0.404 | 0.347–0.410 |
> | PR_CHO | 0.429 | 0.462 | 0.443 | 0.444 | 0.423 | 0.423–0.462 |
> | Tm2 | 0.182 | 0.154 | 0.104 | 0.158 | 0.129 | 0.104–0.158 |
> | Titer | 0.286 | 0.295 | 0.279 | 0.252 | 0.325 | 0.252–0.325 |
>
> Four of the five published figures fall inside the seed-to-seed range, PR_CHO
> included — so PR_CHO was never a discrepancy, only run-to-run variation. **Tm2 does
> not**: 0.182 lies above all four runs, whose maximum is 0.158. Its p-value also moves
> from 0.028 to 0.151 across these seeds, so Tm2's significance does not survive a
> change of seed.
>
> Read the whole table as point estimates carrying a run-to-run spread of roughly ±0.03
> — not as stable figures to three decimals — and read Tm2 as unverified. The table is
> left as originally reported rather than quietly updated. Reproduce any row with
> `--seed`.

Read all of these against section 1: HIC and PR_CHO are measured against reliable
targets with real room left. Tm2 is measured against a reliable target
(split-half 0.984) that **no Fv-sequence model here comes near** — the thirteen-assay
sweep reaches 0.046 — so 0.182 sits far closer to the noise floor than to the ceiling of
0.996. The exception, and it is informative rather than contradictory, is the
sequence + isotype baseline at 0.251: the only model in this table that encodes isotype
is the only one that moves on Tm2.

## 3D structural layer (December 2026)

326 Fv structures were predicted with ABodyBuilder2 and converted into geometric
features (SASA, spatial aggregation propensity, VH–VL interface burial, ensemble
spread). One pre-registered confirmatory comparison was run on the official folds.
Incremental value over the sequence baseline is confirmed for **HIC** (Δρ = +0.063
[+0.036, +0.093]) and **SMAC** (Δρ = +0.036 [+0.021, +0.052]), both surviving
Benjamini-Hochberg correction across thirteen assays; eleven of thirteen assays show no
gain. The gain is demonstrated on short-CDR-H3 antibodies and not on the regime the
heldout set is enriched for. Radius of gyration was dropped after being measured as a
chain-length proxy. Full detail, status labels and negative results:
[`docs/3D_results.md`](docs/3D_results.md).

---

# 3. Pre-registered ablation and external validation (December 2026)

Everything above this line was measured without a protocol fixed in advance. This
section was not.

## The ablation on GDPa1

A 2×4×2 factorial over 15 fitted cells, against protocol **v3.2**, SHA-256
`2c30d8dd43e20e01365f2e1075a2f664c3d965bd54c3c75a8470cc39e2707b9f`, frozen before any
run and carried through four external reviews.

| Contrast | Δρ | 95% CI | Holm *p* | outcome |
|---|---|---|---|---|
| C1 Pinze / thermal | +0.0275 | [−0.0021, +0.0583] | 0.4410 | INCONCLUSIVE |
| C2 Pinze @ esm50 / Tm1 | +0.0616 | [−0.0089, +0.1378] | 0.4470 | INCONCLUSIVE |
| **C3 Body / global** | **+0.1664** | **[+0.1264, +0.2056]** | **0.0008** | **SUPPORTS** |
| C4 thermal selectivity | +0.0337 | [−0.0022, +0.0710] | 0.4410 | INCONCLUSIVE |

**The Body block adds information**, and the result survives Holm correction over eight
tests at 62× below α.

What C3 measures, stated precisely: it is the **main effect of Body ON vs OFF, pooled
over the eleven eligible assays** and over the paired cells of the factorial, as the
frozen protocol defines Endpoint G. It is *not* the increment of Body specifically on
top of full 1280-dimensional ESM-2 — that is a separate, finer question. The design
produces the per-ESM-level breakdown as an exploratory output, and this repository does
not report it, because it was not written to a result file and is therefore not
verifiable from what is published here.

**The three CDR-zoom contrasts are underpowered, not negative.** All three fall below
their own MDE and realized power is ~43%, 38%, 43%. Deciding them would take roughly
**603–666 antibodies**, 2.5–2.8× GDPa1. No equivalence is demonstrated either: every
TOST returns *p* = 1.0.

**Click shows no average advantage**: Click4 − fixed = −0.0003, Click15 − fixed =
−0.0079, none distinguishable from zero. Separately, per-fold selection and the
majority vote agree on only **46.2%** of folds over 15 configurations, with 0 of 130
runs unanimous — the cross-validation path and the prediction path would use different
configurations in a substantial fraction of cases.

A 600-permutation diagnostic with cluster-level derangement came back clean on all
three assays tested. Total compute: 19 h 41 min.
→ [`docs/ablation_gdpa1.md`](docs/ablation_gdpa1.md)

## The external validation on GDPa3

The model was fitted on all 246 GDPa1 antibodies, frozen, hashed, and only then scored
against the 80 released GDPa3 antibodies. The gate recomputes the bundle hash and loads
the predictions and the scoring procedure from the verified archive, not from memory.

**Seven of twelve assays have a 95% interval excluding zero**: HAC +0.49, PR_Ova +0.44,
HIC +0.41, Tm2 +0.30, AC-SINS pH 6.0 +0.25, SMAC +0.23, PR_CHO +0.23. Five do not,
SEC %Monomer being the only negative one at −0.13.

**No duplicates, and no near neighbours above 90%.** Maximum identity of any GDPa3
antibody to the whole training set is **88.1%**, so the `>90%` stratum fixed in advance
is empty, and no VH|VL pair is shared with GDPa1. That **excludes duplication, not
similarity** — the frozen protocol says so in those words. An antibody at 88% identity
is still a close relative, and the result does not rule out that the model is keying on
neighbours; it rules out that it is reading back rows it was trained on. Across the two
populated strata there is no systematic advantage for the closer one, which is evidence
against a near-neighbour effect without settling it.

Against [Jiang et al. 2026](https://doi.org/10.1021/acs.jcim.6c02385), who ran the same
GDPa1→GDPa3 design with descriptors and frozen embeddings, the mean over the seven
matched assays is +0.152 against their best of +0.139 — but above their best on only 2
of 7, and **numerically below the competition winners on all five** assays they cover.
Neither comparison carries a test: Jiang et al. publish no intervals, and the winners'
figures are single values whose own uncertainty is not reported, so *comparable* is the
defensible word for the first and *numerically below* for the second. On HIC and Titer
the winner falls outside AdSentinel's interval, which is a weaker statement than a
paired test of the difference and should not be read as one.
→ [`docs/gdpa3_external_validation.md`](docs/gdpa3_external_validation.md)

## ESM-2 regeneration, verified

Fresh ESM-2 inference from sequence reproduces all 246 published training vectors:
minimum cosine **0.9999999999997**, maximum absolute difference 3.8 × 10⁻⁶. This closes
the first of the two open questions in [`data/README.md`](data/README.md) — the recipe
documented there is the one the vectors were generated with, now verified against the
model and not only against stored tensors.

## What is frozen and what is not redistributed

The frozen protocol, its addendum and the validation notebook are versioned here:
[`docs/PROTOCOL_ablation_v3.2_FROZEN.md`](docs/PROTOCOL_ablation_v3.2_FROZEN.md),
[`docs/ADDENDUM_01_isotype_in_body.md`](docs/ADDENDUM_01_isotype_in_body.md),
[`notebooks/AdSentinel_gdpa3_external.ipynb`](notebooks/AdSentinel_gdpa3_external.ipynb).

No GDPa1 or GDPa3 data, no labels, no embeddings and no fitted models are redistributed
here. The frozen bundle holds them and has stayed private. What is published is the
procedure and the numbers computed with it.

---

# Quickstart

```bash
git clone https://github.com/Sva76/AdSentinel.git
cd AdSentinel
pip install -r requirements.txt
```

Place the official GDPa1 training CSV and the ESM vectors in `data/` — see
[`data/README.md`](data/README.md) for how to obtain and regenerate them.

Click cross-validation:

```bash
python -m adsentinel.train_cv \
  --train-csv data/GDPa1_v1.2_20250814.csv \
  --out-csv outputs/gdpa1_cv_predictions.csv
```

Train on the full dataset and generate heldout predictions. **This requires ESM-2
embeddings for the antibodies being predicted**; the vectors file covers the 246 GDPa1
training antibodies only, so on the competition heldout set this now stops with an
error instead of silently predicting from zeros:

```bash
python -m adsentinel.predict \
  --train-csv data/GDPa1_v1.2_20250814.csv \
  --heldout-csv data/heldout-set-sequences.csv \
  --out-train-csv outputs/gdpa1_train_predictions.csv \
  --out-heldout-csv outputs/gdpa1_heldout_predictions.csv
```

Tests: `pytest tests/` (3 pass, 1 `xfail` — a documented disagreement between a test and
the implementation over `aa_fraction('')`).

---

# Repository structure

```
AdSentinel/
├── README.md
├── LICENSE                     # Apache 2.0 — code and documentation only
├── NOTICE
├── THIRD_PARTY_NOTICES.md
├── CITATION.cff
├── requirements.txt
│
├── src/adsentinel/
│   ├── features.py             # three-block feature pipeline (global + zoom + ESM)
│   ├── model.py                # AdSentinelRegressor + ClickSelector
│   ├── train_cv.py             # Click cross-validation
│   ├── predict.py              # Click train + heldout prediction
│   └── esm_utils.py
│
├── scripts/
│   └── assay_reliability.py    # reproduces the section 1 table and its intervals
│
├── tests/
│   └── test_features.py
│
├── notebooks/
│   ├── AdSentinel_3D_01_ABodyBuilder2.ipynb         # 326 structures + features
│   ├── AdSentinel_3D_02_Predictive_Validation.ipynb # confirmatory comparison
│   ├── AdSentinel_3D_03_Diagnostica.ipynb           # diagnostics
│   ├── AdSentinel_ablation_full_GDPa1.ipynb         # the 2x4x2 pre-registered ablation
│   └── AdSentinel_gdpa3_external.ipynb              # frozen external validation
│
├── docs/
│   ├── assay_reliability.md    # how much of each GDPa1 column is predictable
│   ├── assay_reliability_bootstrap.csv   # full bootstrap output
│   ├── figures/                # figures for the docs
│   ├── 3D_results.md           # December 2026 addendum: what was measured
│   ├── 3D_verification_and_theory.md
│   ├── PROTOCOL_ablation_v3.2_FROZEN.md  # frozen before any run, 2026-12-15
│   ├── ADDENDUM_01_isotype_in_body.md    # withdraws an overstated claim
│   ├── ablation_gdpa1.md       # the 2x4x2 ablation: Body, Pinze, Click
│   ├── gdpa3_external_validation.md      # twelve assays on 80 unseen antibodies
│   └── expected_outputs/       # aggregate result tables for comparison
│
├── data/
│   └── README.md               # how to obtain GDPa1 and regenerate the derived files
│                               # (no data is versioned: see that file for the reason)
│
└── outputs/                    # generated prediction files (created at runtime)
```

---

# Reproducibility

The model uses:

- 5-fold cluster-aware cross-validation (official GDPa1 fold column)
- Nested CV for Click configuration selection, with the PCA fitted inside the training
  fold only
- Spearman correlation as primary metric
- Out-of-fold stacking to prevent leakage between ridge and XGBoost
- Deterministic given a seed — but **not stable across seeds**: the reported
  correlations carry a run-to-run spread of roughly ±0.03, measured in the
  reproduction note above. A single-seed point estimate from this pipeline should not
  be compared against another model's to three decimals.

## Reproducing from the official datasets alone

No GDPa1 or GDPa3 data is redistributed here, and neither are the two files derived
from it that the pipeline needs. Both can be rebuilt from the official datasets, so the
repository is self-sufficient for anyone who holds them:

```bash
pip install -r requirements.txt
# ANARCI also needs HMMER, which no requirements file can install:
#   conda install -c bioconda anarci hmmer     (or apt-get install hmmer)

# 1. the ESM-2 vectors — about ten minutes on CPU, under a minute on a GPU
python scripts/regenerate_esm_vectors.py \
    --csv data/GDPa1_v1.2_20250814.csv --out data/AbSentinel_vectors_1280.csv

# 2. the B-primary clusters used by the ablation's bootstrap
python scripts/build_bprimary_clusters.py \
    --csv data/GDPa1_v1.2_20250814.csv --out b_primary_clusters.npy

# 3. the section 1 reliability audit, from the official workbook
python scripts/assay_reliability.py --xlsx GDPa1_v1.2_20250814_full.xlsx \
    --csv data/GDPa1_v1.2_20250814.csv

# 4. AdSentinel with Body, Pinze and Click, on the official folds
python -m adsentinel.train_cv \
    --train-csv data/GDPa1_v1.2_20250814.csv --out-csv oof.csv --seed 42
```

Then `notebooks/AdSentinel_ablation_full_GDPa1.ipynb` and
`notebooks/AdSentinel_gdpa3_external.ipynb` for the ablation and the external
validation.

**One thing to know about step 1.** A regenerated vectors file is numerically the
original — minimum cosine 0.9999999999997 over all 246, maximum absolute difference
3.8e-06 — but not byte-identical, so its SHA-256 will not match the one the ablation
recorded. The GDPa3 notebook checks that hash and halts. Set `ALLOW_REGENERATED = True`
in its input cell to proceed; the manifest then records which inputs were regenerated.

What is **not** reproducible, stated plainly:

- The official GDPa1 CSV and the pre-computed ESM-2 embeddings are not versioned here;
  [`data/README.md`](data/README.md) explains why and how to obtain them, and records
  the original generation procedure, recovered and verified in December 2026 (VH +
  a 15-residue `GGGGSGGGGSGGGGS` linker + VL, layer 33, mean-pooled with the linker
  included), so they can be regenerated.
- One of the five figures in the 2.7 results table (Tm2) does not reproduce under any
  seed tried; the other four fall inside the seed-to-seed range. See the reproduction
  note above.
- The heldout submission is **not reproducible from this repository as it stands**, and
  **should not be reproduced as it was**. The embeddings for those 80 antibodies are not
  versioned here and are not redistributed, for the licence reasons in
  [`data/README.md`](data/README.md). The private archive of their per-residue
  representations has now been examined, and it was generated **without the 15-residue
  linker** that the 246 training vectors use — 80/80 tensors match `len(VH) + len(VL)`
  exactly, while the 246 generation logs record the embedded string as
  `VH + linker + VL` character-for-character, 246/246. The
  submission was therefore made with training and test features built two different ways.
  Regenerating the 80 with the linker was the fix, and it has since been done: the
  model was refitted on all 246 and scored against the released GDPa3 labels under a
  frozen protocol, with linker-matched and linker-mismatched embeddings as a paired
  comparison. See [`docs/gdpa3_external_validation.md`](docs/gdpa3_external_validation.md).
  The submission itself remains irreproducible from this repository, and that does not
  change.
- The section 1 reliability analysis and the 3D results **do** reproduce bit-identically
  from the scripts and notebooks here, given the official dataset.
- The section 3 ablation and external validation reproduce from
  [`notebooks/AdSentinel_gdpa3_external.ipynb`](notebooks/AdSentinel_gdpa3_external.ipynb)
  given the official datasets and the ESM vectors. The notebook refuses to run against a
  protocol whose hash differs from the frozen one, against input files whose hashes
  differ from those used in the ablation, or against sealed labels not bound to the CSV
  they were sealed from. ESM-2 regeneration is verified against all 246 published
  training vectors before anything is frozen.

The 3D results carry their own status labels in
[`docs/3D_results.md`](docs/3D_results.md): one confirmatory comparison, the rest
exploratory.

---

# Citing this work

Archived on Zenodo with a DOI per release.

> Vargiu, S. (2026). *AdSentinel* (v2.7.0). Zenodo.
> https://doi.org/10.5281/zenodo.25301796

Cite the **concept DOI** `10.5281/zenodo.25301796`, which always resolves to the latest
version. The v2.7.0 snapshot has its own DOI, `10.5281/zenodo.25301797`, for when a
specific version matters. Machine-readable metadata is in
[`CITATION.cff`](CITATION.cff).

The DOI covers this repository's code and documentation. It does **not** cover the GDPa1
or GDPa3 datasets, which are Ginkgo Datapoints' and carry their own licence and
attribution — see below.

---

# Data attribution

This work is built on the **GDPa1** dataset (Ginkgo Antibody Developability Benchmark), published by
Ginkgo Datapoints:

> **GDPa1**, © Ginkgo Datapoints — https://huggingface.co/datasets/ginkgo-datapoints/GDPa1
> Licensed CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/) for commercial use not involving
> the sale, transfer or licensing of the dataset or of any data or information contained in it, as
> stated in the dataset's `LICENSE.md`.

No GDPa1 data, and no file derived from it, is redistributed in this repository — see
[`data/README.md`](data/README.md) for what must be obtained from the official source and why.
The Spearman correlations and the assay reliability coefficients reported here and in `docs/` are
results computed on that dataset, not the dataset. The Apache 2.0 licence of this repository covers
the code and documentation only.

Structures are predicted with **ABodyBuilder2** (ImmuneBuilder; Abanades et al., *Communications
Biology*, 2023) and numbered with **ANARCI**; embeddings come from **ESM-2**
(`esm2_t33_650M_UR50D`). None of these models' weights are redistributed here either.

---

# Positioning

What this repository is:

- A measurement of how much of GDPa1 is predictable at all, reproducible from the
  official data, with its caveats stated rather than buried
- An adaptive sequence baseline for developability ranking, with the feature set
  selected per target
- A 3D structural layer with one confirmed result on two assays out of thirteen, and
  the eleven negative results reported alongside it
- A pre-registered ablation against a protocol frozen before any run, and an external
  validation on 80 antibodies the model had never seen, with the inconclusive contrasts
  reported as inconclusive rather than as absence of effect

What it is not:

- Not a 3D-aware physics model
- Not state of the art on the GDPa1 leaderboard: on the five assays the 2025 competition
  covered, this model is numerically below the winning entries on all five
- Not a validated instrument: nothing here has been tested in a laboratory

---

# How this work was made

The research question, the direction of the investigation, and the decisions about what
to test, what to count as evidence and what to withdraw are the author's. The technical
implementation is not. The author does not program: every script, notebook and analysis
in this repository was written with AI assistance, and run and directed by the author.

This is stated rather than left to be inferred, because a reader deciding how much
weight to put on these results is entitled to know how they were produced.

It is also why the work is built the way it is. Code written this way needs checks that
do not depend on trusting the person — or the tool — that wrote it, and those checks are
the structure of this repository: protocols frozen with published SHA-256 hashes before
any run, external review of the protocol and of the notebooks before they were executed,
confidence intervals and multiplicity correction on every confirmatory claim, negative
and inconclusive results reported as such, and claims narrowed when a review found them
stronger than the evidence behind them. The record of that last one is deliberately kept
in the open: see [`docs/ADDENDUM_01_isotype_in_body.md`](docs/ADDENDUM_01_isotype_in_body.md),
which withdraws a claim made in an earlier version, and the commit history.
