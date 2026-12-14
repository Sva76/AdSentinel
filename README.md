# AdSentinel

Work on the **GDPa1** antibody developability benchmark (Ginkgo Antibody Developability
Benchmark). Two things live here, and the first is probably the more useful of the two:

1. **A reliability audit of the GDPa1 assay columns** — how much reproducible rank
   information each of the thirteen assays actually carries, measured from the replicate
   data in the dataset itself. It changes how the leaderboard should be read.
   → [`docs/assay_reliability.md`](docs/assay_reliability.md)
2. **AdSentinel 2.7**, an adaptive sequence-based model for the same benchmark, plus a
   3D structural layer added in December 2026.
   → [below](#2-adsentinel-27--the-model), and [`docs/3D_results.md`](docs/3D_results.md)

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
`best ρ here` is the best out-of-fold Spearman reached by **any** model variant in this
repository — sequence, CDR descriptors, ESM-2, 3D geometry, and combinations — on the
official cluster-aware folds.

| Assay | reliability | ceiling | split-half | best ρ here | gap |
|---|---|---|---|---|---|
| Titer | not estimable | — | — | 0.293 | — |
| Purity | 0.089 | 0.299 | **0.000** | −0.006 | 0.31 |
| SEC %Monomer | 0.921 | 0.960 | 0.944 | −0.018 | **0.98** |
| SMAC | 0.9996 | 0.9998 | 0.931 | 0.483 | 0.52 |
| HIC | 0.998 | 0.999 | 0.997 | 0.595 | 0.40 |
| HAC | 0.976 | 0.988 | 0.996 | 0.742 | 0.25 |
| PR_CHO | 0.989 | 0.995 | 0.990 | 0.551 | 0.44 |
| PR_Ova | 0.981 | 0.990 | 0.981 | 0.510 | 0.48 |
| AC-SINS pH 6.0 | 0.959 | 0.979 | 0.812 | 0.157 | 0.82 |
| AC-SINS pH 7.4 | 0.975 | 0.988 | 0.957 | 0.447 | 0.54 |
| Tonset | 0.986 | 0.993 | 0.951 | −0.043 | **1.04** |
| Tm1 | 0.970 | 0.985 | 0.906 | 0.075 | **0.91** |
| Tm2 | 0.993 | 0.996 | 0.985 | 0.046 | **0.95** |

**Purity carries no reproducible ranking.** Split-half 0.000; the reliability of a
single replicate is 0.047, so even the nominal ceiling of 0.30 rests on an ICC
indistinguishable from zero. Every model variant tried here lands between −0.12 and
−0.01. That is not model failure — there is no ranking in that column to recover, and a
correlation reported against it, in either direction, is a report about noise.

**SEC %Monomer and the three thermal assays are reliable and unpredicted.** Their
split-halves are 0.944, 0.951, 0.906 and 0.985: the rankings are real. Yet every model
here sits between −0.04 and +0.08, a gap of roughly 0.9 to 1.0 — by a wide margin the
largest in the table, and not attributable to assay noise. For the thermal assays there
is a concrete candidate explanation: every sequence representation here is computed on
the **Fv** (≈ 228 of ≈ 465 residues), while heavy-chain isotype alone — one
three-level categorical variable — reaches **+0.389 on Tonset, +0.259 on Tm1 and +0.180
on Tm2**, beating every sequence and structure model in this repository on all three.
The thermal signal is substantially in the constant domains, which are outside the
window these models look through.

**HIC, HAC, PR_CHO and PR_Ova are where modelling has room and partly works.** Gaps of
0.25 to 0.48 against reliable targets — the assays where an improvement is both possible
and attributable to the model rather than to the assay.

**The caveats are load-bearing, not boilerplate.** The replicates are *technical*,
within production batch 1: they measure repeatability on the same material, not
batch-to-batch variability. Every reliability figure is therefore an **upper bound** and
every ceiling is **optimistic**; a cross-batch ceiling would be lower and the gaps
smaller. The near-perfect ICCs for HIC and SMAC should be read as a symptom of exactly
that. √reliability is exact for Pearson and only approximate for Spearman. Titer has no
replicated measurements and is not estimable. Full method, per-assay detail and the
remaining caveats are in [`docs/assay_reliability.md`](docs/assay_reliability.md);
reproduce the table with:

```bash
python scripts/assay_reliability.py \
  --xlsx data/GDPa1_v1.2_20250814_full.xlsx \
  --csv  data/GDPa1_v1.2_20250814.csv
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
> HIC = 0.495 is not compatible with a zero-filled ESM block, so the submitted
> predictions were evidently generated elsewhere (a notebook) with real embeddings for
> the 80, and the heldout figures above are **not** an artefact of the zero-fill. What
> follows is narrower and still true: nothing in this repository reproduces them.
> Regenerating heldout embeddings would be required, and
> [`data/README.md`](data/README.md) records that the original generation procedure is
> not preserved here.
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
targets with real room left; Tm2 is measured against a reliable target that no model
here predicts, so 0.182 is close to the noise floor rather than to the ceiling.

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
│   └── assay_reliability.py    # reproduces the section 1 table
│
├── tests/
│   └── test_features.py
│
├── notebooks/                  # 3D structural layer (December 2026)
│   ├── AdSentinel_3D_01_ABodyBuilder2.ipynb         # 326 structures + features
│   ├── AdSentinel_3D_02_Predictive_Validation.ipynb # confirmatory comparison
│   └── AdSentinel_3D_03_Diagnostica.ipynb           # diagnostics
│
├── docs/
│   ├── assay_reliability.md    # how much of each GDPa1 column is predictable
│   ├── 3D_results.md           # December 2026 addendum: what was measured
│   ├── 3D_verification_and_theory.md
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

What is **not** reproducible, stated plainly:

- The official GDPa1 CSV and the pre-computed ESM-2 embeddings are not versioned here;
  [`data/README.md`](data/README.md) explains why and how to obtain them, and records
  one real gap — the exact generation procedure for the original embeddings is not
  preserved in this repository.
- One of the five figures in the 2.7 results table (Tm2) does not reproduce under any
  seed tried; the other four fall inside the seed-to-seed range. See the reproduction
  note above.
- The heldout submission is **not reproducible from this repository at all**, for the
  reasons given under the heldout figures: there are no embeddings for those 80
  antibodies here, and the procedure that generated the original ones is not preserved.
- The section 1 reliability analysis and the 3D results **do** reproduce bit-identically
  from the scripts and notebooks here, given the official dataset.

The 3D results carry their own status labels in
[`docs/3D_results.md`](docs/3D_results.md): one confirmatory comparison, the rest
exploratory.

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

What it is not:

- Not a 3D-aware physics model
- Not state of the art on the GDPa1 leaderboard
- Not a validated instrument: nothing here has been tested in a laboratory, and the
  heldout correlations rest on a single competition submission
