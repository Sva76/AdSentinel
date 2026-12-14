# How much of each GDPa1 assay column is predictable at all

**Status: exploratory, but fully reproducible.** This is a measurement about the
*benchmark*, not about AdSentinel. It was not pre-registered. Anyone with access to
the official GDPa1 release can reproduce every number below.

## The question

Model papers on GDPa1 report Spearman correlations against the published assay values.
A correlation of 0.40 reads as "mediocre" and a correlation of 0.00 reads as "failed".
Neither reading is safe until you know how much reproducible rank information the
target column contains. An assay that cannot reproduce its own ranking cannot be
predicted by anything, and a model that scores zero against it is at the ceiling,
not below it.

GDPa1 ships replicate measurements in `Assay Data - tidy format`, so this can be
measured instead of assumed.

## Method

For each assay, restricted to **production batch 1**, keeping only antibodies with at
least two replicate measurements:

1. **ICC(1,1)** — one-way random-effects intraclass correlation with unequal group
   sizes, i.e. the reliability of a *single* replicate measurement. Computed from
   mean squares between and within antibodies, with the standard `k0` correction for
   unequal group sizes.
2. **Reliability of the published value** — the ICC raised to the number of replicates
   actually behind each published aggregate, via the Spearman–Brown prophecy formula
   with `k` = the median replicate count for that assay.
3. **Attenuation ceiling** = `sqrt(reliability)`. This is the highest correlation any
   predictor — perfect or not — can reach against a target measured with that much
   noise.
4. **Split-half**, computed independently of 1-3 and of any distributional assumption:
   the replicates of each antibody are shuffled, split in two, each half reduced to its
   median, and the Spearman correlation between the two halves of the *ranking* is taken
   and Spearman–Brown corrected. Repeated 200 times; the median is reported.

The split-half estimate is the one to trust for a rank metric. ICC assumes additive,
homoscedastic noise and an interval scale; split-half assumes none of that, and it is
measuring the same thing that Spearman will later be measuring.

## Results

`k` is the median number of replicates behind a published value. `best ρ here` is the
best Spearman correlation reached by any of the model variants evaluated in
[`notebooks/AdSentinel_3D_02_Predictive_Validation.ipynb`](../notebooks/AdSentinel_3D_02_Predictive_Validation.ipynb)
on the official cluster-aware folds — these are *this repository's* models, not the
benchmark leaderboard.

| Assay | n | k | reliability | ceiling | split-half | best ρ here | gap to ceiling |
|---|---|---|---|---|---|---|---|
| Titer | — | — | not estimable | — | — | 0.293 | — |
| Purity | 235 | 2 | 0.089 | 0.299 | **0.000** | −0.006 | 0.31 |
| SEC %Monomer | 235 | 2 | 0.921 | 0.960 | 0.944 | −0.018 | **0.98** |
| SMAC | 235 | 2 | 0.9996 | 0.9998 | 0.931 | 0.483 | 0.52 |
| HIC | 235 | 2 | 0.998 | 0.999 | 0.997 | 0.595 | 0.40 |
| HAC | 90 | 2 | 0.976 | 0.988 | 0.996 | 0.742 | 0.25 |
| PR_CHO | 197 | 5 | 0.989 | 0.995 | 0.990 | 0.551 | 0.44 |
| PR_Ova | 197 | 5 | 0.981 | 0.990 | 0.981 | 0.510 | 0.48 |
| AC-SINS pH 6.0 | 242 | 4 | 0.959 | 0.979 | 0.812 | 0.157 | 0.82 |
| AC-SINS pH 7.4 | 242 | 4 | 0.975 | 0.988 | 0.957 | 0.447 | 0.54 |
| Tonset | 234 | 6 | 0.986 | 0.993 | 0.951 | −0.043 | **1.04** |
| Tm1 | 234 | 6 | 0.970 | 0.985 | 0.906 | 0.075 | **0.91** |
| Tm2 | 193 | 6 | 0.993 | 0.996 | 0.985 | 0.046 | **0.95** |

Reproduce with `scripts/assay_reliability.py` (needs the official GDPa1 release with
the tidy replicate sheet, which is not versioned here — see [`../data/README.md`](../data/README.md)).

## What follows

**Purity carries no reproducible ranking.** Split-half is 0.000 and the reliability of
a single replicate is 0.047. The nominal ceiling of 0.30 is itself resting on an ICC
indistinguishable from zero, so the honest statement is that the ceiling is not
bounded away from zero at all. Every model variant tried here lands between −0.12 and
−0.01 on Purity. That is not model failure. There is no ranking in that column to
recover, and reporting a correlation against it — positive or negative — is reporting
noise.

**SEC %Monomer and the three thermal assays are reliable and unpredicted.** This is
the interesting part of the table. SEC %Monomer has a split-half of 0.944; Tonset,
Tm1 and Tm2 have split-halves of 0.951, 0.906 and 0.985. The ranking is real and
reproducible. Yet every model tried here — ESM-2 embeddings, physicochemical
features, CDR descriptors, 3D geometry from 326 ABodyBuilder2 structures, and their
combinations — sits between −0.04 and +0.08. The gap to the ceiling is roughly 0.9 to
1.0, the largest in the table by a wide margin, and it cannot be explained by assay
noise. Either the Fv sequence and the Fv fold do not determine these properties, or
the representations in use do not expose what does. For the thermal assays there is a
concrete candidate: every sequence representation here is computed on the **Fv**
(≈ 228 residues of a ≈ 465-residue IgG), while heavy-chain isotype alone — a single
three-level categorical variable, ridge-regressed out-of-fold on the official
isotype-stratified folds — reaches **+0.389 on Tonset, +0.259 on Tm1 and +0.180 on
Tm2**. That is better than every sequence and structure model in this repository, on
all three assays. The thermal signal is substantially in the constant domains, and
the constant domains are outside the window these models look through.

**HIC, HAC, PR_CHO and PR_Ova are where modelling has room and partly works.** Gaps of
0.25 to 0.48 against reliable targets. These are the assays where an improvement is
both possible and attributable to the model rather than to the assay.

## Caveats

These matter more than the numbers.

- **The replicates are technical, within production batch 1.** They capture
  measurement repeatability of the same material, not biological or
  production-to-production variability. Every reliability figure here is therefore an
  **upper bound** on the reliability of the published value, and every ceiling is
  **optimistic**. A true ceiling computed across batches would be lower, which would
  shrink the gaps — for SEC and the thermal assays, which have gaps near 1.0, it would
  not shrink them to zero.
- **The near-perfect ICCs for HIC and SMAC (0.998, 0.9996) should be read as a
  symptom of that**, not as a claim that chromatographic retention is noiseless. They
  are consistent with replicate injections of the same prepared material.
- **`sqrt(reliability)` is exact for Pearson and approximate for Spearman.** The
  split-half column is the direct rank-based estimate and is the one to quote where
  the two disagree. They broadly agree except for AC-SINS pH 6.0 (0.979 vs 0.812) and
  SMAC (0.9998 vs 0.931).
- **Titer is not estimable.** No antibody in batch 1 has two Titer measurements.
  Its 0.293 is reported without a reference point.
- **HAC rests on 90 antibodies**, the others on 193-242.
- These are reliability figures for the *GDPa1 v1.2* release. They were not re-derived
  for later versions, though the thirteen assay columns were verified identical
  between v1.2 and v1.4 (max |Δ| = 0.0000).
