# How much of each GDPa1 assay column is predictable at all

**Status: exploratory, but fully reproducible.** This is a measurement about the
*benchmark*, not about AdSentinel. It was not pre-registered. Anyone with the official
GDPa1 release can reproduce every number below with `scripts/assay_reliability.py`.

## The question

Model papers on GDPa1 report Spearman correlations against the published assay values.
A correlation of 0.40 reads as "mediocre" and a correlation of 0.00 reads as "failed".
Neither reading is safe until you know how much reproducible rank information the target
column contains: an assay that cannot reproduce its own ranking cannot be predicted by
anything, and a model that scores zero against it is at the ceiling, not below it.

GDPa1 ships replicate measurements in `Assay Data - tidy format`, so this can be measured
instead of assumed.

## Three quantities, kept apart

They are routinely conflated, and conflating them is how an assay's noise gets read as a
model's failure:

| | what it is | how it is estimated here |
|---|---|---|
| **Experimental reliability** | how well the published value reproduces its own ranking | ICC(1,1), and independently a rank-based split-half |
| **Estimated ceiling** | the highest correlation any predictor could reach against a target that noisy | `sqrt(reliability)` — exact for Pearson, approximate for Spearman |
| **Actual predictability** | what a model in fact achieves | best out-of-fold Spearman, per stated perimeter |

## Method

Restricted to **production batch 1**, keeping antibodies with at least two replicates.
Batch 1 only, because replicates across production batches are not comparable and pooling
them would conflate measurement noise with production variability.

1. **ICC(1,1)** — one-way random-effects intraclass correlation with unequal group sizes,
   i.e. the reliability of a *single* replicate measurement, with the standard `k0`
   correction.
2. **Reliability of the published value** — the ICC raised to the number of replicates
   behind each published aggregate, by Spearman-Brown, with `k` = the median replicate
   count for that assay.
3. **Estimated ceiling** = `sqrt(reliability)`.
4. **Split-half**, computed independently of 1-3 and of any distributional assumption:
   each antibody's replicates are shuffled, split in two, each half reduced to its median,
   and the Spearman correlation between the two *rankings* is taken and Spearman-Brown
   corrected. Point estimate: median of 200 repeats.

The split-half estimate is the one to trust for a rank metric. ICC assumes additive,
homoscedastic noise and an interval scale; split-half assumes none of that, and it is
measuring the same thing that Spearman will later be measuring.

**Uncertainty.** 95% percentile intervals from a **cluster bootstrap**: antibodies
resampled with replacement, each antibody's replicates travelling with it, because
replicates within an antibody are not independent observations. **10,000 resamples,
seed 20261214**, one random split per resample so the interval carries both the sampling
and the split randomness. Point estimates and intervals are reported **untruncated** as
well as clipped to [0, 1]: a reliability estimate can legitimately come out negative when
a column has no between-antibody variance beyond noise, and clipping that to 0.000 hides
it. For Purity it did.

## Results

![Reliability of the thirteen GDPa1 assay columns, with bootstrap intervals](figures/reliability_gdpa1.png)

*Left: split-half reliability of each published assay value, point estimate untruncated,
with 95% cluster-bootstrap intervals; n antibodies in brackets. Right: the estimated
ceiling against the best Spearman reached by the thirteen-assay model sweep in
`notebooks/AdSentinel_3D_02_Predictive_Validation.ipynb`. Titer is omitted: no antibody in
batch 1 has two Titer measurements. The replicates are technical and within one batch, so
every reliability is an upper bound and every ceiling optimistic.*

Reliability, raw and clipped, with intervals:

| Assay | n | k | ICC(1,1) | split-half (raw) | 95% CI (raw) | at or below 0 |
|---|---|---|---|---|---|---|
| Purity | 235 | 2 | 0.047 | **−0.062** | [−0.396, +0.185] | **68.8%** |
| AC-SINS pH 6.0 | 242 | 4 | 0.853 | 0.814 | [0.739, 0.866] | 0% |
| Tm1 | 234 | 6 | 0.842 | 0.907 | [0.849, 0.946] | 0% |
| SMAC | 235 | 2 | 0.999 | 0.931 | [0.900, 0.952] | 0% |
| SEC %Monomer | 235 | 2 | 0.853 | 0.944 | [0.917, 0.963] | 0% |
| Tonset | 234 | 6 | 0.921 | 0.951 | [0.923, 0.968] | 0% |
| AC-SINS pH 7.4 | 242 | 4 | 0.908 | 0.956 | [0.934, 0.972] | 0% |
| PR_Ova | 197 | 5 | 0.910 | 0.982 | [0.972, 0.989] | 0% |
| Tm2 | 193 | 6 | 0.957 | 0.984 | [0.968, 0.992] | 0% |
| PR_CHO | 197 | 5 | 0.948 | 0.990 | [0.981, 0.994] | 0% |
| HAC | 90 | 2 | 0.953 | 0.996 | [0.988, 0.998] | 0% |
| HIC | 235 | 2 | 0.997 | 0.997 | [0.996, 0.998] | 0% |
| Titer | — | — | not estimable | — | — | — |

Ceiling against predictability. `sweep` is the best out-of-fold Spearman over the
**thirteen-assay model sweep** in `notebooks/AdSentinel_3D_02_Predictive_Validation.ipynb`
(sequence lengths, ESM-2, 3D geometry and their combinations, ridge). It is **not**
AdSentinel 2.7, which is a different pipeline on five assays; where 2.7 and its baseline
exist they are given too, and on Tm2 they are higher:

| Assay | ceiling | 95% CI | sweep | AdSentinel 2.7 | baseline (seq+isotype) |
|---|---|---|---|---|---|
| Purity | 0.299 | **[0.000, 0.570]** | −0.006 | — | — |
| SEC %Monomer | 0.960 | [0.902, 0.986] | −0.018 | — | — |
| SMAC | 1.000 | [0.999, 1.000] | 0.483 | — | — |
| HIC | 0.999 | [0.998, 0.999] | 0.595 | 0.427 | 0.304 |
| HAC | 0.988 | [0.962, 1.000] | 0.742 | — | — |
| PR_CHO | 0.995 | [0.992, 0.997] | 0.551 | 0.462 | 0.177 |
| PR_Ova | 0.990 | [0.984, 0.994] | 0.510 | — | — |
| AC-SINS pH 6.0 | 0.979 | [0.953, 0.991] | 0.157 | — | — |
| AC-SINS pH 7.4 | 0.988 | [0.980, 0.993] | 0.447 | 0.367 | 0.238 |
| Tonset | 0.993 | [0.990, 0.995] | −0.043 | — | — |
| Tm1 | 0.985 | [0.975, 0.991] | 0.075 | — | — |
| Tm2 | 0.996 | [0.995, 0.998] | 0.046 | 0.154 | **0.251** |

AdSentinel 2.7 figures are the seed-42 re-run; the baseline is as originally published and
has never been re-run — see the reproduction note in the main README.

Full output, including every percentile of the bootstrap distribution, is in
[`assay_reliability_bootstrap.csv`](assay_reliability_bootstrap.csv).

## What follows

**The published Purity column does not reproduce its own ranking — and its uncertainty is
very wide.** The split-half point estimate is **−0.062**, not the 0.000 reported before
the bootstrap: 0.000 was that estimate clipped at zero, which hid its sign. The 95%
interval is **[−0.396, +0.185]** and **68.8% of resamples fall at or below zero**. The
ICC-based ceiling, 0.299, carries an interval of **[0.000, 0.570]**.

Stated precisely: the data are consistent with the published Purity column carrying **no**
reproducible rank information, and that is where the bulk of the resamples sit. They are
**not** consistent with a confident claim that the ceiling is zero — the interval reaches
0.57, and a model scoring 0.3 on Purity could not be dismissed on this evidence alone.
Nor does any of this establish that the underlying property is unpredictable: a better
assay, or replicates spanning batches, could show otherwise. What does follow, and is
enough for a leaderboard: **a correlation reported against this column, in either
direction, cannot be distinguished from noise.**

**SEC %Monomer and the three thermal assays are reliable and unpredicted.** Their
split-half intervals are tight and far from zero — SEC [0.917, 0.963], Tonset
[0.923, 0.968], Tm1 [0.849, 0.946], Tm2 [0.968, 0.992]. The ranking is real. Yet the
thirteen-assay sweep lands between −0.043 and +0.075 on all four, a gap of roughly 0.9 to
1.0 that assay noise does not explain.

For the thermal assays there is a concrete candidate. Every representation in that sweep
is computed on the **Fv** (≈ 228 residues of a ≈ 465-residue IgG) and none of them encodes
isotype. Heavy-chain isotype alone — one three-level categorical variable, ridge,
out-of-fold on the same official folds — reaches **+0.389 on Tonset, +0.259 on Tm1 and
+0.180 on Tm2**. And the one model here that *does* encode isotype behaves accordingly:
the sequence + isotype baseline scores **0.251 on Tm2**, above both the sweep (0.046) and
isotype alone. That figure is unverified, but its direction is the point: on the thermal
assays what moves the needle is isotype.

This is an association, not a causal demonstration. The natural reading — that the
thermal signal sits largely in the constant domains, which none of these models sees —
is consistent with the CH2 domain being the first transition to unfold in an IgG, but
isotype co-varies with germline usage, format and development era, so a confound is not
excluded. It is the hypothesis the data point to, and a model given the full heavy chain
would test it directly.

**HIC, HAC, PR_CHO and PR_Ova are where modelling has room and partly works.** Gaps of
0.25 to 0.48 against reliable targets — the assays where an improvement is both possible
and attributable to the model rather than to the assay.

## Caveats

These matter more than the numbers.

- **The replicates are technical, within production batch 1.** They capture measurement
  repeatability of the same material, not biological or production-to-production
  variability. Every reliability figure here is therefore an **upper bound**, and every
  ceiling **optimistic**. A true cross-batch ceiling would be lower, which would shrink
  the gaps — for SEC and the thermal assays, whose gaps approach 1.0, not to zero.
- **The near-perfect ICCs for HIC and SMAC (0.997, 0.999) should be read as a symptom of
  that**, not as a claim that chromatographic retention is noiseless. They are consistent
  with replicate injections of the same prepared material.
- **`sqrt(reliability)` is exact for Pearson and approximate for Spearman.** Where the two
  columns disagree, the split-half is the direct rank-based estimate and is the one to
  quote. They disagree most on AC-SINS pH 6.0 (0.979 vs 0.814) and SMAC (1.000 vs 0.931).
- **Spearman-Brown applied to medians of replicates is a further approximation.** The
  formula was derived for sums of parallel items; here each half is the median of 1 to 3
  values, which is neither a sum nor parallel in the strict sense. It is the conventional
  correction for a split-half design and is used as such, not as an identity.
- **The bootstrap interval is a percentile interval**, with no bias correction or
  acceleration. For Purity, whose distribution is skewed and straddles zero, a BCa
  interval could differ.
- **Titer is not estimable.** No antibody in batch 1 has two Titer measurements. Its
  predictability figures are reported with no reference point.
- **HAC rests on 90 antibodies**, the others on 193-242, which is why its intervals are
  the widest of the reliable group.
- These are reliability figures for the **GDPa1 v1.2** release. They were not re-derived
  for later versions, though the thirteen assay columns were verified identical between
  v1.2 and v1.4 (max |Δ| = 0.0000).

## Reproducing

```bash
python scripts/assay_reliability.py \
  --xlsx data/GDPa1_v1.2_20250814_full.xlsx \
  --csv  data/GDPa1_v1.2_20250814.csv \
  --out  outputs/assay_reliability_bootstrap.csv
```

Everything is seeded; two runs give bit-identical output. The official GDPa1 release is
not versioned here — see [`../data/README.md`](../data/README.md).
