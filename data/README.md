# Data

This folder is **not** versioned with the GDPa1 data (because of size and license).

## Required files

Download from the Ginkgo / Hugging Face AbDev challenge space and place here:

- `GDPa1_v1.2_20250814.csv` — training set with targets and fold assignments
- `heldout-set-sequences.csv` — heldout test set (sequences only)
- `AbSentinel_vectors_1280.csv` — pre-computed ESM-2 mean-pooled embeddings (246 antibodies × 1280 dimensions)

## Derived files are deliberately NOT versioned here

Two derived files are needed by the pipeline and the 3D notebooks. Neither is in this repository, by
choice:

| File | Needed by | How to obtain it |
|---|---|---|
| `AbSentinel_vectors_1280.csv` | the main pipeline (`features.py`) and notebooks 02–03 | regenerate — see below |
| `structural_features.csv` | notebooks 02–03 | run `notebooks/AdSentinel_3D_01_ABodyBuilder2.ipynb` with `MODE = 'full'` (~1 h on a T4 GPU) |

Both are derived from GDPa1, published by Ginkgo Datapoints under CC BY 4.0 with a stated carve-out
for commercial use involving the sale, transfer or licensing of the dataset or of any data or
information contained in it (https://huggingface.co/datasets/ginkgo-datapoints/GDPa1, `LICENSE.md`).
CC BY 4.0 does permit redistribution and derivatives with attribution, and redistributing them for
free is not a sale. But the licence does not address derived data explicitly, and "transfer" is open
to a broad reading, so they are not redistributed here: **a question of interpretation that does not
need to be answered is better left unasked.** Anyone can obtain GDPa1 from the official source.

If this is ever clarified with Ginkgo, the attribution to use is:

> Derived from the GDPa1 dataset, © Ginkgo Datapoints, licensed CC BY 4.0 with the commercial
> carve-out stated in the dataset's LICENSE.md.

### The original generation procedure, recovered December 2026

The procedure was **not** recorded in this repository — `esm_utils.py` has its body commented out —
but it has since been recovered from the project's original ESM archives and verified numerically
against the stored per-residue embeddings. It is documented here so that the repository, and not
only a private archive, holds the record:

| | |
|---|---|
| Model | `esm2_t33_650M_UR50D` (650M parameters, 33 layers, 1280 dimensions) |
| Representation layer | 33 |
| Chain order | VH then VL |
| Linker | `GGGGSGGGGSGGGGS` — three GGGGS repeats, 15 residues |
| Pooling | arithmetic mean over residues, **linker included** |

```python
sequence  = vh + "GGGGSGGGGSGGGGS" + vl
embedding = out["representations"][33]
vector    = embedding.mean(dim=0)       # 1280-dim
```

Note this is **not** the plain `VH + VL` concatenation described in earlier versions of this file.

Verification performed: the mean was recomputed from the stored per-residue embeddings of all 246
training antibodies and compared against the stored mean vectors — 246/246 identical, maximum
absolute error 0.0 across 314,880 components. The 246 generation logs also match all 246 GDPa1
sequences exactly.

**Verified: the recovered vectors are the original file.** Mean vectors recomputed from the stored
per-residue embeddings were compared against the original CSV, aligned by label: 314,880 of 314,880
components identical, maximum absolute error 0.0, cosine similarity 1.0000000000 for every antibody.
The two files have different SHA-256 only because of line endings — the original uses CRLF, the
recomputed one LF, a difference of exactly 247 bytes for 246 rows plus header. The numbers are the
same.

**Resolved: the saved tensors already exclude BOS and EOS.** For all 246 antibodies the number of
rows in the stored per-residue tensor equals the length of `VH + linker + VL` exactly. So, starting
from the stored tensors, the mean must be taken over the whole tensor; re-applying `[1:-1]`
introduces an error of 0.0039 to 0.0184 per component. Starting from the raw model output, stripping
the special tokens is the correct step — which is what the commented code in `esm_utils.py` does.
Both conventions are right for their own starting point, and confusing them is how a reproduction
drifts.

**Still open.** Two things, and they should not be assumed:

1. ~~whether a fresh ESM-2 inference from sequence reproduces these vectors.~~ **Closed,
   December 2026.** Fresh inference was run from sequence for all 246 training antibodies and
   compared against the published vectors: minimum cosine 0.9999999999997, maximum absolute
   difference 3.8e-06 — float32 precision noise. The recipe as written above is the one the
   vectors were generated with, now verified against the model and not only against stored
   tensors. The per-antibody table is in the frozen bundle; the summary is in
   [`../docs/gdpa3_external_validation.md`](../docs/gdpa3_external_validation.md).
2. the convention for the 80 heldout antibodies, for which **no generation logs exist** — only the
   per-residue embeddings. The linker and the pooling are assumed to be the same, not shown to be.

One more detail from the audit: 244 of the 246 training logs name `esm2_t33_650M_UR50D` explicitly.
Two (`budigalimab`, `girentuximab`) do not carry the textual reference, though both hold layer-33
representations of 1280 dimensions. The model is inferred for those two, not read.

To make a regeneration checkable, the SHA-256 of the two original files is published here. A
checksum is not the data and redistributes nothing, but it lets anyone confirm they hold the exact
file the reported results were computed from:

```
1f7a819e9a06b6e2b7056c2bc6ae323fa99c53ec0eec6fa248263c137b78c573  AbSentinel_vectors_1280.csv
7ec44af8d01189248667c8240bc911b8c4928499911d9630c26cbdbf7badd532  structural_features.csv
```

When the vectors file is absent, `load_esm_vectors()` returns `None` and Click falls back to
`pinze_only`. That fallback is intentional, but it changes the results, so it now emits a loud
`UserWarning` instead of passing silently.

## Without ESM embeddings

If you don't have the ESM vectors file, AdSentinel will run with global + CDR zoom features only (no ESM). The Click mechanism will automatically select `pinze_only` configuration.

## Generating ESM embeddings from scratch

### The heldout embeddings use a DIFFERENT procedure (measured December 2026)

The 80 competition heldout antibodies (GDPa3) have their own archive of per-residue
representations, held privately and not versioned here. It was examined directly in
December 2026, and it does not match the procedure above.

Each file holds `{'entry_id': str, 'per_residue_representations': {33: Tensor(L, 1280)}}`.
All 80 entry ids are unique, match their file name and match a GDPa3 antibody; every
tensor is `(L, 1280)` float32 and finite; L runs from 218 to 241. **Layer 33 is recorded
in the file itself, not inferred.**

The sequence that was embedded is settled by the length, exactly:

| hypothesis | matches |
|---|---|
| `len(VH) + len(VL)` — plain concatenation | **80 / 80** |
| `len(VH) + 15 + len(VL)` — the procedure above | **0 / 80** (all short by exactly 15) |
| either, plus BOS and EOS | 0 / 80 |

So the heldout embeddings were generated **without the linker**, while the 246 training
vectors were generated **with** it. A model trained on one and applied to the other is
being given features built two different ways. That is a train/test feature mismatch, and
it produces the signature actually observed in the competition submission: cross-validation
holds up, the heldout collapses on the weaker targets, and the strongest target (HIC)
survives — the linker is only 6.1% of the pooled residues, so a small systematic
perturbation passes a strong signal and destroys weak ones.

**Both sides are measured.** The 246 were confirmed from their own generation logs, one
per antibody, which record the literal string handed to the model. For all 246 that string
is **character-for-character** `VH + "GGGGSGGGGSGGGGS" + VL`:

| check, over the 246 generation logs | result |
|---|---|
| sequence line parsed, antibody matched to GDPa1 | 246 / 246 |
| embedded string `== VH + linker + VL` | **246 / 246** |
| embedded string `== VH + VL` (plain) | **0 / 246** |
| linker substring present | 246 / 246 |
| model named in the log | `esm2_t33_650M_UR50D`, all 246 |
| representation layer in the log | 33, all 246 |
| logged `Sequence length` equals the logged string | 246 / 246 |

This is stronger than inferring the procedure from a tensor's length: it is the input
itself. Embedded lengths run 235-255 for the 246 and 218-241 for the 80; add the linker to
the 80 and they would run 233-256, overlapping. The length difference between the two
archives **is** the linker, not a difference in antibody size.

So the mismatch is established symmetrically, on both sides, by direct measurement.

The systematic offset between the two sets of mean vectors is 8% of the mean vector norm,
with 258 of 1280 components shifted by more than one within-set standard deviation and a
separation of 4.29 sd along the discriminating direction. **That figure is an upper bound
on the artefact, not a measurement of it**: GDPa1 and GDPa3 are genuinely different
antibody sets (GDPa3 is 100% IgG1, GDPa1 is mixed), so part of the separation is real.
Decomposing it requires regenerating the 80 with the linker and comparing.

If you want to regenerate the embeddings:

```bash
pip install torch fair-esm
```

Then run ESM-2 (`esm2_t33_650M_UR50D`) on `VH + "GGGGSGGGGSGGGGS" + VL` — note the 15-residue
linker, not a plain concatenation — take the layer-33 representation, mean-pool over residues
(linker included), and save as CSV with columns `label, d0, d1, ..., d1279`, where `label` is the
antibody name. See "The original generation procedure" above for how this was established and for
what is still unverified.

## Usage

```bash
# Click cross-validation
python -m adsentinel.train_cv \
  --train-csv data/GDPa1_v1.2_20250814.csv \
  --out-csv outputs/gdpa1_cv_predictions.csv

# Train + heldout prediction
python -m adsentinel.predict \
  --train-csv data/GDPa1_v1.2_20250814.csv \
  --heldout-csv data/heldout-set-sequences.csv \
  --out-train-csv outputs/gdpa1_train_preds.csv \
  --out-heldout-csv outputs/gdpa1_heldout_preds.csv
