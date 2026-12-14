# AdSentinel 3D — Measured Results (December 2026 Addendum)

**Status of this document.** This is an addendum, not a revision. It records what was measured
between the original 3D design note (`3D_verification_and_theory.md`, written when no structures
were available) and December 2026. Where it contradicts that note, this document is the later
evidence; the earlier note is kept as written, because it was an accurate statement of the design at
the time.

**Read the status labels.** Section 3 is *confirmatory*: hypotheses and models were fixed before the
data were examined. Sections 4 to 6 are *exploratory and irreversibly so*: those hypotheses were
formed by looking at the same 246 antibodies, so pre-registering them now and re-running on the same
data would not make them confirmatory. Only data never touched can do that.

---

## 1. What changed relative to the original design note

The original note assumed AlphaFold2 / ESMFold structures with `plddt_scores.json` and `pae.json`.
The pipeline actually built uses **ABodyBuilder2** (ImmuneBuilder), for three reasons:

- it requires **no MSA**, so no sequence is sent to an external alignment service;
- it is over a hundred times faster than AlphaFold-Multimer on antibody Fv, with CDR-H3 RMSD 2.81 Å
  against 2.90 Å (Abanades et al., *Commun Biol* 2023);
- it predicts an ensemble of four models and returns a per-residue error estimate.

Consequences for the original design:

- **No pLDDT, no PAE.** ABodyBuilder2 provides neither. The equivalent quantity is the spread of the
  four-model ensemble: `(aligned_traces - aligned_traces.mean(0)).square().sum(-1)`, i.e. the squared
  deviation of each CA position across models, in **Å²** — a variance-like quantity, not a distance.
  Ratios computed on it are on a squared scale.
- **Radius of gyration, asphericity and mean interface distance were dropped.** All Fv domains share
  the same fold and differ by about 12% in residue count (VH 111–132, VL 104–113 numbered). For a
  globular domain Rg scales roughly as N^0.38, so these quantities vary by a few percent and what
  varies is chain length, which is available from sequence alone. Measured on the full set, three of
  the retained features still correlate with length at rho 0.78–0.82 (`cdr_h3_len`, `sasa_cdr`,
  `sasa_cdr_frac`); see section 2.
- **The masking strategy of the original note was kept and is correct.** Antibodies without a
  structure are excluded and listed, never filled with zeros. Zero-filling makes the fallback an
  implicit "structure missing" indicator that a model can exploit.

Only the Fv (VH/VL) is modelled. There is no Fc. This matters in section 5.

## 2. What was produced

| | |
|---|---|
| Structures predicted | **326 / 326**, zero failures |
| ANARCI IMGT numbering | 326 / 326, zero failures |
| Time per antibody (T4 GPU) | median 7.6 s, mean 10.2 s, max 30.5 s |
| Total wall time | ~55 min |
| Structural features | 18, no missing values |

Geometric quality control on a random sample of 25 structures: median **2** non-bonded heavy-atom
contacts below 2.6 Å (worst case 4), median CA–CA distance 3.84 Å. Hydrogens added by the OpenMM
refinement must be excluded from any clash count, otherwise beta-sheet hydrogen bonds are counted as
clashes.

Run-to-run reproducibility was measured on an accidental independent replicate of the same 10
antibodies: the network is deterministic to the last digit (ensemble error estimates identical);
only the OpenMM refinement varies. Test-retest reliability of the features ranges from 0.949
(`sap_max`) to 1.000, so reproducibility costs at most 3–5% of attainable correlation. Threshold-based
binary summaries are **not** stable at that level and should not be used as evidence.

One methodological correction worth recording: the hydrophobic-patch features use the
**Black & Mould** scale centred on glycine, as in the original Spatial Aggregation Propensity.
Kyte–Doolittle must not be used here: it was built for transmembrane propensity and scores tyrosine
and tryptophan as hydrophilic. Tyrosine is the most frequent CDR residue in this set (12.1% of 494
CDR residues over 10 structures), and with Kyte–Doolittle the hydrophobic-patch maximum fell in the
framework in 10 cases out of 10; with Black & Mould it falls in a CDR in 5–6 cases out of 10.

## 3. Confirmatory result: incremental predictive value

Pre-specified before looking at any outcome: chain-length features (`n_res`, `n_res_H`, `n_res_L`,
`cdr_h3_len`) belong to the **baseline**, so geometry must earn signal beyond length; no feature is
dropped; the primary comparison is model B minus model A, paired per antibody on the official
`hierarchical_cluster_IgG_isotype_stratified_fold`; scaler and ridge alpha are fitted inside the
training fold only; Benjamini-Hochberg correction across 13 assays.

- **A** = ESM-2 (1280) + length features
- **B** = A + 14 geometric features

Two assays of thirteen survive correction:

| Assay | A | B | Δρ | 95% bootstrap interval | BH-adjusted bootstrap tail |
|---|---|---|---|---|---|
| **HIC** | 0.530 | **0.594** | **+0.0633** | [+0.0362, +0.0928] | < 5e-4 |
| **SMAC** | 0.248 | **0.284** | **+0.0359** | [+0.0205, +0.0516] | < 5e-4 |

**On the statistics, read this before the numbers.** The quantity in the last column is not an exact
p-value under a null hypothesis: it is the fraction of bootstrap resamples whose difference crosses
zero, Benjamini-Hochberg adjusted. With B = 4000 resamples the smallest resolvable value is
2/B = 5e-4, so a reported 0 means "no resample crossed zero", i.e. below 5e-4 — never zero. An
earlier version of this document wrote "< 1e-4", which is below the resolution of the procedure and
was wrong. The resampling is over individual antibodies and does **not** respect the cluster
structure of the folds; a cluster-level bootstrap would be more conservative. Treat the Δρ values
and intervals as observed quantities, not as a demonstrated significance level.

**Robustness to the cluster structure.** The per-antibody bootstrap above ignores the fact that the
folds are sequence-similarity clusters. Two cluster-respecting checks were run on the same
out-of-fold predictions:

- **Cluster bootstrap** (the five folds resampled with replacement, 4000 draws): HIC
  [+0.0487, +0.0781], SMAC [+0.0258, +0.0459]; no draw fell at or below zero. These intervals come
  out *narrower* than the per-antibody ones, which is an artefact of resampling five large and
  fairly homogeneous blocks — with only five clusters a cluster bootstrap is crude and should not be
  read as a tighter result.
- **Jackknife, leaving out one fold at a time**: HIC +0.0566 to +0.0659, SMAC +0.0290 to +0.0407.
  The sign and order of magnitude survive the removal of any single fold, so **no single cluster
  drives the result**.

Neither check converts the bootstrap tail into a valid null-hypothesis test. They establish
robustness, not significance.

Both results are **compatible with** a contribution from exposed surface hydrophobicity, which is
what the patch features measure; the comparison between models does not isolate a causal mechanism.
The remaining eleven assays show no gain surviving correction; HAC rises by +0.046 but its interval
includes zero (n = 94).

**Negative controls behave as required.** Adding 14 Gaussian variables, or the same geometry shuffled
across antibodies, does not reproduce the gain:

| | baseline A | + 14 random | + shuffled geometry | + real geometry |
|---|---|---|---|---|
| HIC | 0.530 | 0.523 | 0.525 | **0.594** |
| SMAC | 0.248 | 0.237 | 0.253 | **0.284** |

### 3.1 The limitation that qualifies this result

The gain is concentrated where the heldout set is not.

| | n | Δρ HIC | 95% CI |
|---|---|---|---|
| CDR-H3 ≤ 12 | 130 | **+0.111** | [+0.060, +0.164] |
| CDR-H3 > 12 | 112 | +0.026 | [−0.006, +0.060] |
| CDR-H3 ≥ 20 | 5 | — | not determinable |

SMAC shows the same pattern (+0.042 against +0.020 with an interval crossing zero).

The heldout set is a different population from the training set. All 246 training antibodies carry
real drug names; all 80 heldout antibodies are code-named. Measured:

- CDR-H3 of 20 residues or more: **5 / 246 training (2.0%) against 20 / 80 heldout (25.0%)**;
- CDR-H3 modelled with ensemble spread above 5 Å²: **1.2% against 13.8%**;
- median `ens_err_cdrh3_mean`: 0.68 Å² against 2.00 Å² (BH-corrected p < 1e-4);
- rho between CDR-H3 length and its ensemble spread: 0.625.

A caution on what this measures: a wider ensemble spread means the structure **prediction** is less
certain, not that the error against the real structure has been measured — no experimental structures
are involved anywhere here. The step from "wider ensemble spread" to "noisier features" is an
inference, not a measurement. What is directly measured is that the heldout set is enriched for long
CDR-H3 and that long CDR-H3 goes with wider spread, and that cross-validation on the training set
cannot detect any of it. **The +0.063 on HIC should not be presented
as an expected leaderboard gain.**

An earlier version of this document claimed the heldout scores in the main README corroborate this:
of five properties, HIC rose from 0.428 in CV to 0.495 on heldout, while PR_CHO (0.429 → 0.054),
AC-SINS (0.370 → 0.038) and Titer (0.286 → −0.028) collapsed. **That corroboration is withdrawn**,
because a simpler explanation has since been found and not yet ruled out.

`features.py` matches each antibody against the ESM CSV by name and, when a name is absent, appends
a **vector of zeros** rather than failing. `AbSentinel_vectors_1280.csv` contains exactly the 246
training antibodies and **none of the 80 heldout ones**. So unless a second vectors file was supplied
at submission time, every heldout antibody was predicted with an all-zero ESM block — a model trained
on real embeddings and applied to zeros. That alone could produce the collapse, and it would make the
historical heldout figures a measurement of the fallback rather than of the model.

Which of the two explanations holds is not established here. The covariate shift documented above is
measured directly and stands on its own evidence; what no longer stands is using the heldout scores
as independent support for it.

## 4. Exploratory: how the two sources should be combined

Geometry alone (14 features) reaches 0.483 on SMAC against 0.247 for ESM-2 alone (1280 dimensions),
and 0.563 against 0.531 on HIC. Length alone reaches 0.217 and 0.165, so this is not length.

Late fusion — two independent regressors, blend weights learned by inner CV inside each training fold
— gives SMAC 0.284 → **0.475** and HIC 0.594 → **0.647**. On eleven of thirteen assays it is neutral
or worse (AC-SINS pH6.0 loses 0.077).

**A proposed mechanism was tested and falsified.** The hypothesis was that a single shared ridge
penalty smothers 14 features among 1280. This was tested by multiplying the standardised geometric
block by a factor `g`, equivalent to penalising it `g²` times less, with `g` chosen by inner CV.
**The inner CV selects g = 1 in all five folds for all four assays tested, and performance does not
change in the third decimal.** The mechanism is therefore not the shared penalty. A remaining
untested candidate: with one alpha selected for squared error, the ESM block absorbs variance the
geometry would explain, the two blocks being correlated. Note also that only g ≥ 1 was tested.

What the blend actually does is **select a source per property**, not fuse. Weights, corrected for
the dispersion of each base model's predictions (raw weights overstate geometry, because a model with
compressed predictions needs a larger coefficient for the same contribution):

| Assay | geometry share (raw) | geometry share (scale-corrected) | per-fold stability |
|---|---|---|---|
| SMAC | 68% | **61%** | sign consistent, magnitude 0.48–1.15 |
| HIC | 52% | **50%** | **sd 0.04 / 0.05 — stable** |
| HAC | 42% | 38% | sign consistent |
| AC-SINS pH6.0 | 40% | 38% | **unstable: sd 0.67 vs mean 0.32, sign flips** |
| PR_CHO | 29% | 21% | sign consistent |
| AC-SINS pH7.4 | 9% | 5% | **consistent with zero: sd 0.13 vs mean −0.09** |

On SMAC late fusion reaches 0.475 against 0.483 for geometry alone, so there it is selecting rather
than fusing. On HIC it reaches 0.647, above both sources: there the complementarity is real, and it is
also the only assay whose blend weights are stable across all five folds. AC-SINS pH6.0 is the assay
where late fusion loses most, and its coefficients are not interpretable — consistent with chasing
noise.

## 5. Exploratory: thermal assays and an informational gap

Five assays show negative rho for **every** model tested, baseline included. Two distinct causes.

`Purity` and `SEC %Monomer` do not correlate even with each other (rho −0.020) and have coefficients
of variation of 0.04–0.05. This does **not** prove they are unpredictable — they plausibly measure
different phenomena, covalent fragmentation against non-covalent aggregation — but no model tested
here predicts them.

`Tonset`, `Tm1` and `Tm2` do carry real between-antibody signal, and the gap is informational. An
isotype one-hot — three categories — predicts them better than 1280 ESM-2 dimensions:

| | isotype only | ESM-2 only | ESM-2 + isotype |
|---|---|---|---|
| Tonset | **+0.352** | −0.154 | +0.155 |
| Tm2 | **+0.310** | −0.099 | −0.009 |
| Tm1 | **+0.228** | −0.032 | +0.014 |

The isotype effect is large (Kruskal p = 6.3e-18 on Tonset; IgG4 median 57.5 °C against 61.3 °C for
IgG1), and the embeddings cannot see it: classifying IgG1/2/4 from ESM-2 gives 56.9% accuracy, below
the 68.7% obtained by always answering IgG1. The embeddings cover VH+VL only, 228 residues against 465
for the whole heavy chain.

**Three cautions, which must not be dropped:**

1. **This applies to the ESM-only baseline used in these notebooks, not to AdSentinel 2.7**, whose
   global block already includes isotype encoding. There is no missing +0.31 to recover in the
   shipped model. The main README's own baseline table already showed the same thing from another
   direction: sequence + isotype without ESM reaches Tm2 = 0.251 against 0.182 for the full Click
   model. This addendum supplies the mechanism for an observation already in the repository.
2. Isotype **predicts**; these data do not show that CH2 is the dominant cause. That the first
   thermal transition of an intact IgG is CH2 is an interpretation from the literature, not a result
   of these notebooks. Isotype may also proxy development era, target class or manufacturing platform.
3. `Tonset` and `Tm1` derive from the **same melting curve**, so their mutual correlation of +0.545 is
   partly guaranteed by construction and does not demonstrate experimental reproducibility. The
   independent evidence that the signal is real is that isotype, which does not come from that curve,
   predicts them out of fold.

Because only the Fv is modelled, **no structural feature in this pipeline can address thermostability**.
That is a limit of what was modelled, not of structure prediction.

## 6. What is not established

- **Whether geometry improves AdSentinel 2.7.** It was never tested. The confirmatory comparison in
  section 3 is against the baseline defined there — ESM-2 plus length features — and not against the
  shipped Click pipeline, which has a different global block (isotype, physicochemical features), CDR
  zoom features, per-target configuration selection and a Ridge→XGBoost stack. A gain over this
  baseline is not a gain over that model, and the two have not been compared.
- Whether the HIC and SMAC gains transfer to the heldout population. Not determinable here.
- The mechanism by which early concatenation loses the geometric signal. Falsified hypothesis in
  section 4; no confirmed replacement.
- Whether late fusion helps overall. It does not: eleven of thirteen assays are neutral or worse.
- Significance of the fusion differences. No confidence intervals were computed; for a comparison
  generated from these same data a bootstrap would be descriptive, not evidential.
- Whether any form of separate block regularisation helps. Only one parametrisation, over g ∈ [1, 64],
  was tested.

## 7. Reproducing this

```
notebooks/AdSentinel_3D_01_ABodyBuilder2.ipynb        # 326 structures + features (GPU useful, ~1 h)
notebooks/AdSentinel_3D_02_Predictive_Validation.ipynb # confirmatory comparison (CPU, ~2 min)
notebooks/AdSentinel_3D_03_Diagnostica.ipynb           # diagnostics (CPU, ~10 min)
```

Notebooks 02 and 03 need three files in `data/`, **none of which is versioned here** — see
`data/README.md` for why and for how to obtain each: the official GDPa1 CSV from Ginkgo,
`AbSentinel_vectors_1280.csv`, and `structural_features.csv` (produced by notebook 01). The 326 PDB
structures (93 MB) are not versioned either. All three notebooks look for their inputs in `data/`,
in the extracted-zip folders and in the working directory, so either layout works.

The ESM-2 generation procedure, which this repository did not record, was recovered in December 2026
from the project's original archives and is now documented in `data/README.md`: model
`esm2_t33_650M_UR50D`, layer 33, `VH + "GGGGSGGGGSGGGGS" + VL` with a 15-residue linker — not the
plain concatenation stated earlier — and an arithmetic mean over residues. Verified against the
stored per-residue embeddings for 246/246 training antibodies. Three things remain unverified and
are listed there, including the convention for the 80 heldout antibodies, whose generation logs do
not exist.

Notebook 01 is published with `MODE = 'smoke'`, which predicts 10 structures as a check. **To
regenerate all 326, set `MODE = 'full'` in its first cell.** The notebooks are published without
executed outputs; the outputs they are expected to produce are in `docs/expected_outputs/`, so a
reproduction can be checked by diffing against them rather than by reading prose.

Notebooks 02 and 03 were executed independently on two machines and produced results identical to the
bit, bootstrap included.

Dependencies for notebook 01 that are not obvious: `pip install ImmuneBuilder` is not sufficient.
`anarci` is not among its declared dependencies but is imported; `refine.py` imports `pdbfixer` at
module level, so `openmm` and `pdbfixer` are needed even without refinement; ANARCI calls the external
`hmmscan` binary, which is not bundled (HMMER must be installed by the system package manager); and
the four model weight files are downloaded from `zenodo.org` on first instantiation.
