# AdSentinel 2.7 – Antibody Developability Model with Click Mechanism

AdSentinel 2.7 is an adaptive sequence-based model for predicting antibody developability properties on the **GDPa1 dataset** (Ginkgo Antibody Developability Benchmark).

> **December 2026 addendum.** A 3D structural layer has since been built and measured on all 326
> GDPa1 antibodies. Some statements below are superseded by that work — see
> [`docs/3D_results.md`](docs/3D_results.md). The text below is kept as originally written, because
> it was accurate when written; superseded is not the same as wrong.

The model operates on three feature blocks:

- **Block 1 – Body** (global): sequence physicochemical features + isotype encoding
- **Block 2 – Pinze** (zoom): CDR-specific descriptors (hydropathy patches, charge density, sticky regions, loop lengths)
- **Block 3 – ESM**: ESM-2 mean-pooled embeddings (1280-dim, pre-computed)

The **Click mechanism** automatically selects the optimal combination of these blocks for each target property using nested cross-validation — because different biophysical properties depend on different levels of molecular detail.

---

# How Click Works

Each antibody property responds to a different level of structural information:

- **HIC** (hydrophobicity) is driven by global sequence composition → Click selects full ESM
- **Tm2** (thermostability) depends on 3D packing → Click selects compressed ESM + CDR zoom
- **AC-SINS** (self-association) depends on surface patches → Click adapts per fold

> Superseded in part: on HIC, 14 geometric descriptors alone reach ρ = 0.563 against 0.531 for ESM-2
> alone, so HIC is not driven by sequence composition alone. See
> [`docs/3D_results.md`](docs/3D_results.md) §3–4.

The mechanism uses nested CV:

- **Outer loop**: cluster-aware folds (honest evaluation)
- **Inner loop**: tests each feature configuration and selects the best per target

Available configurations:

| Config | Features | Dimensions |
|--------|----------|------------|
| `full_esm` | Global + full ESM-2 | ~1289 |
| `body50_pinze` | Global + CDR zoom + ESM PCA-50 | ~101 |
| `body20_pinze` | Global + CDR zoom + ESM PCA-20 | ~71 |
| `pinze_only` | Global + CDR zoom, no ESM | ~51 |

---

# Target Properties (GDPa1)

The model predicts five biophysical properties:

- **HIC** – Hydrophobic Interaction Chromatography retention time
- **AC-SINS_pH7.4** – Self-association
- **PR_CHO** – Polyreactivity in CHO cells
- **Tm2** – CH2 domain thermostability
- **Titer** – Expression yield

---

# Quickstart

## 1️⃣ Clone the repository

```bash
git clone https://github.com/Sva76/AdSentinel.git
cd AdSentinel
```

## 2️⃣ Install dependencies

```bash
pip install -r requirements.txt
```

## 3️⃣ Run Click cross-validation (GDPa1)

Place the official GDPa1 training CSV and ESM vectors inside the `data/` folder.

```bash
python -m adsentinel.train_cv \
  --train-csv data/GDPa1_v1.2_20250814.csv \
  --out-csv outputs/gdpa1_cv_predictions.csv
```

This will:

- Load GDPa1 training data
- Build three feature blocks (global, CDR zoom, ESM)
- Run Click nested CV to select best configuration per target
- Train Ridge → XGBoost ensemble with OOF stacking
- Print Spearman correlations per property
- Save out-of-fold predictions to CSV

---

## 4️⃣ Train on full dataset and generate heldout predictions

```bash
python -m adsentinel.predict \
  --train-csv data/GDPa1_v1.2_20250814.csv \
  --heldout-csv data/heldout-set-sequences.csv \
  --out-train-csv outputs/gdpa1_train_predictions.csv \
  --out-heldout-csv outputs/gdpa1_heldout_predictions.csv
```

This will:

- Run Click to select best config per target
- Train on the full training set with selected configs
- Generate predictions for the heldout/test set
- Export submission-ready CSV files

---

# Results

## Click CV (sequence + CDR zoom + ESM-2, adaptive selection)

Evaluated using the official GDPa1 cluster-aware fold column with nested CV for configuration selection.

| Property | Spearman ρ | Click config | p-value |
|-----------|-----------|--------------|---------|
| HIC | **0.428** | full_esm (5/5) | 3.3e-12 |
| AC-SINS (pH 7.4) | **0.370** | full_esm (4/5) | 3.0e-09 |
| PR_CHO | **0.429** | full_esm (5/5) | 3.1e-10 |
| Tm2 | **0.182** | full_esm (3/5), body20+pinze (2/5) | 1.1e-02 |
| Titer | **0.286** | full_esm (5/5) | 7.1e-06 |

All five properties show statistically significant ranking signal.

**Key finding**: With 246 samples, ESM embeddings dominate for most targets. The CDR zoom features show potential for Tm2 (where Click is split between configurations), suggesting that with larger datasets the zoom features would contribute more signal.

## Baseline comparison (sequence + isotype only, no ESM)

| Property | Spearman ρ |
|-----------|-----------|
| HIC | 0.304 |
| Tm2 | 0.251 |
| AC-SINS (pH 7.4) | 0.238 |
| PR_CHO | 0.177 |
| Titer | 0.091 (n.s.) |

## Heldout Test Set (competition submission)

| Property | Spearman ρ (heldout) | Comment |
|-----------|---------------------|----------|
| HIC | 0.495 | Strong sequence signal |
| Tm2 | 0.203 | Limited without 3D information |
| PR_CHO | 0.054 | Weak sequence signal |
| AC-SINS | 0.038 | Weak sequence signal |
| Titer | -0.028 | No detectable sequence signal |

---

## Model Architecture

AdSentinel uses a two-level architecture:

**Level 1 – Feature blocks**:
- Global (body): sequence composition, length, isotype
- Zoom (pinze): per-CDR hydropathy, charge patches, sticky regions via sliding window
- ESM: pre-trained protein language model embeddings (optionally PCA-compressed)

**Level 2 – Click selection**:
- Nested CV tests each feature combination
- Selects the best configuration per target property
- Adapts to dataset size (more features useful with more data)

**Level 3 – Regression**:
- Ridge regression produces baseline predictions
- XGBoost learns residual nonlinear structure
- OOF stacking prevents data leakage

---

## CDR Zoom Features

The zoom features extract local molecular descriptors from each CDR region (H1, H2, H3, L1, L2, L3) using AHo numbering alignment:

- **Length**: CDR loop length (especially CDR-H3, range 4–22 residues in GDPa1)
- **Hydropathy**: mean, max, std of Kyte-Doolittle scores per CDR
- **Charge**: net charge and absolute charge density per CDR (includes histidine)
- **Sticky patch**: maximum hydropathy in a sliding 5-residue window — detects the "stickiest" surface spot

These features model the antibody's "clamp" regions that drive non-specific interactions, self-association, and polyreactivity.

---

## Future Work

**More data**: The Click mechanism showed that CDR zoom features have potential for Tm2 but need more training samples to outperform raw ESM. With larger datasets (>1000 antibodies), the zoom features are expected to contribute significantly.

**3D structural extension**: A structural layer has been designed and validated on a single AlphaFold-Multimer structure. Planned features include radius of gyration, SASA, VH–VL interface compactness, pLDDT confidence metrics, and PAE cross-chain scores. See `docs/` for the full design document.

> **Done, December 2026** — see [`docs/3D_results.md`](docs/3D_results.md). 326 structures were built
> with ABodyBuilder2 rather than AlphaFold-Multimer, so pLDDT and PAE do not exist in this pipeline
> (the equivalent is the four-model ensemble spread, in Å²), and radius of gyration was dropped after
> being measured as a chain-length proxy. Incremental value is confirmed for HIC and SMAC only, and
> is demonstrated on short-CDR-H3 antibodies — not on the regime the heldout set is enriched for.

**Per-target model specialization**: The Click mechanism could be extended to also select different model hyperparameters (not just feature sets) per target.

---

# Repository Structure

```
AdSentinel/
├── README.md
├── LICENSE
├── requirements.txt
│
├── src/
│   └── adsentinel/
│       ├── __init__.py
│       ├── features.py        # three-block feature pipeline (global + zoom + ESM)
│       ├── model.py           # AdSentinelRegressor + ClickSelector
│       ├── train_cv.py        # Click cross-validation
│       └── predict.py         # Click train + heldout prediction
│
├── notebooks/                 # 3D structural layer (December 2026)
│   ├── AdSentinel_3D_01_ABodyBuilder2.ipynb        # 326 structures + features
│   ├── AdSentinel_3D_02_Predictive_Validation.ipynb # confirmatory comparison
│   └── AdSentinel_3D_03_Diagnostica.ipynb           # diagnostics
│
├── docs/
│   ├── 3D_verification_and_theory.md # 3D structural extension design document
│   └── 3D_results.md          # December 2026 addendum: what was measured
│
├── data/
│   └── README.md              # how to obtain GDPa1 and regenerate the derived files
│                              # (no data is versioned: see that file for the reason)
│
└── outputs/                   # generated prediction files (created at runtime)
```

---

# Reproducibility

The model uses:

- 5-fold cluster-aware cross-validation (official GDPa1 fold column)
- Nested CV for Click configuration selection (no data leakage)
- Spearman correlation as primary metric
- Deterministic random seeds
- Out-of-fold stacking to prevent leakage
- Explicit three-block feature computation pipeline

The results in this README require the official GDPa1 CSV from Ginkgo and the pre-computed ESM-2
embeddings, neither of which is versioned here — `data/README.md` explains why and how to obtain
them, and records one real gap: the exact generation procedure for the original embeddings is not
preserved in this repository. The 3D results are reported separately in
[`docs/3D_results.md`](docs/3D_results.md), with their own status labels: one confirmatory comparison,
the rest exploratory.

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
The Spearman correlations reported here and in `docs/` are results computed on that dataset, not
the dataset. The Apache 2.0 licence of this repository covers the code and documentation only.

Structures are predicted with **ABodyBuilder2** (ImmuneBuilder; Abanades et al., *Communications
Biology*, 2023) and numbered with **ANARCI**; embeddings come from **ESM-2**
(`esm2_t33_650M_UR50D`). None of these models' weights are redistributed here either.

---

# Positioning

AdSentinel 2.7 is:

✅ Adaptive (Click selects features per target)

✅ Interpretable (CDR zoom features have biological meaning)

✅ Modular and reproducible

✅ Designed for extension (3D features, larger datasets)

❌ Not a 3D-aware physics model (yet)

It should be viewed as an **adaptive sequence baseline** for antibody developability ranking. The Click mechanism ensures the model uses the right level of detail for each property, and is designed to improve automatically as more training data becomes available.
