# Third-party notices

Apache 2.0 covers the original AdSentinel code and documentation. It does **not** replace the
licences of third-party components, models, model weights or data used or referenced here. This file
lists what the project depends on and how each licence was established, because "compatible" asserted
without a source is not worth much.

## How each entry was established

- **metadata** — read from the installed distribution's own metadata, so it reflects the version
  actually used.
- **binary** — printed by the program itself.
- **project** — taken from the project's published licence, not verified against the installed copy.
- **unverified** — not established. Listed so the gap is visible rather than implied to be closed.

## Data

| Component | Licence | Source | Obligation here |
|---|---|---|---|
| **GDPa1** (Ginkgo Antibody Developability Benchmark), © Ginkgo Datapoints | CC BY 4.0, with a stated carve-out for commercial use involving the sale, transfer or licensing of the dataset or of any data or information contained in it | project — https://huggingface.co/datasets/ginkgo-datapoints/GDPa1 `LICENSE.md` | Attribution, given in the README. **No GDPa1 data and no file derived from it is redistributed in this repository.** Reported correlations are results computed on the dataset, not the dataset. |

## Models and model weights

| Component | Licence | Source | Notes |
|---|---|---|---|
| ImmuneBuilder / ABodyBuilder2 (code) | BSD 3-Clause | metadata (v1.2) | Abanades et al., *Communications Biology*, 2023 |
| ABodyBuilder2 (model weights) | **unverified** — downloaded from Zenodo at first use | unverified | Not redistributed here. Verify before redistributing any predicted structure. |
| ESM-2 `esm2_t33_650M_UR50D` / fair-esm | MIT | project | Weights not redistributed here. Used only to produce embeddings, which are also not redistributed. |
| ANARCI | **unverified** — the PyPI distribution carries no licence in its metadata; the OPIG project is BSD 3-Clause | metadata (absent) + project | Worth confirming against the installed copy. |

## Software dependencies

| Component | Licence | Source |
|---|---|---|
| HMMER 3.4 (`hmmscan`, required at runtime by ANARCI) | BSD — "Freely distributed under the BSD open source license", © Howard Hughes Medical Institute | binary |
| pdbfixer 1.12.0 | MIT | metadata |
| OpenMM 8.6.1 | metadata reports "Python Software Foundation License (BSD-style)" | metadata | 
| Biopython 1.88 | **unverified** — no licence in metadata; the project is dual Biopython Licence Agreement / BSD 3-Clause | metadata (absent) + project |
| NumPy, pandas, SciPy, scikit-learn | BSD 3-Clause | metadata / project |
| PyTorch | BSD 3-Clause | project |
| XGBoost | Apache 2.0 | project |

Note on OpenMM: this does **not** match the "MIT / LGPL" that a preliminary audit reported. The
installed metadata is what is recorded above; the discrepancy is left visible rather than resolved by
picking whichever reading is convenient.

## Declared dependencies are incomplete

`requirements.txt` lists only `pandas`, `numpy`, `scikit-learn`, `xgboost`, `scipy` — the main
pipeline. The 3D notebooks additionally need `ImmuneBuilder`, `anarci`, `openmm`, `pdbfixer`,
`biopython`, and the system package **HMMER** (`hmmscan`), which no Python requirements file can
install. Installation steps are in the first cells of
`notebooks/AdSentinel_3D_01_ABodyBuilder2.ipynb`.

## Limits of this file

This is a list of the licences of the direct components, not a dependency audit. Transitive
dependencies have not been enumerated, versions other than those installed have not been checked, and
nothing here is a legal opinion. Before presenting this project in a commercial context, have the
licences of GDPa1, of the ABodyBuilder2 weights and of the transitive dependency tree reviewed by
someone qualified to do it.
