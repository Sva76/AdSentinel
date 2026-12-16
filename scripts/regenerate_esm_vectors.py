#!/usr/bin/env python3
"""Regenerate the 1280-dimensional ESM-2 vectors for the GDPa1 antibodies.

The vectors file is not redistributed here, for the licence reasons in
`data/README.md`. This script rebuilds it from the official GDPa1 sequences
using the recipe recorded there, so the repository is self-sufficient for anyone
holding the dataset.

The recipe, and it is not the obvious one:

    sequence  = VH + "GGGGSGGGGSGGGGS" + VL      # a 15-residue linker, included
    model     = esm2_t33_650M_UR50D
    layer     = 33
    vector    = per-residue representation, arithmetic mean, linker included

Plain `VH + VL` is a different recipe and gives different vectors. The 246
generation logs record the embedded string character-for-character as the form
above, 246/246.

Verified December 2026: fresh inference from sequence reproduces the published
vectors to float32 precision — minimum cosine 0.9999999999997 over all 246,
maximum absolute difference 3.8e-06. So a regenerated file is numerically the
original, though not byte-identical: the CSV text differs in the last digits and
the SHA-256 will not match. Use --compare to check a regeneration against a copy
of the published file.

Usage:
    python scripts/regenerate_esm_vectors.py \
        --csv data/GDPa1_v1.2_20250814.csv \
        --out AbSentinel_vectors_1280.csv

Needs `fair-esm` and `torch`. On CPU this takes roughly ten minutes for 246
sequences; on a GPU, under a minute.
"""
import argparse
import sys
import time

import numpy as np
import pandas as pd

MODEL = "esm2_t33_650M_UR50D"
LAYER = 33
LINKER = "GGGGSGGGGSGGGGS"


def embedder():
    try:
        import esm
        import torch
    except ImportError:
        sys.exit("needs fair-esm and torch:  pip install fair-esm torch")

    model, alphabet = esm.pretrained.load_model_and_alphabet(MODEL)
    model.eval()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    batch_converter = alphabet.get_batch_converter()
    print(f"model {MODEL}, layer {LAYER}, device {device}")

    def embed(seq):
        _, _, toks = batch_converter([("q", seq)])
        with torch.no_grad():
            out = model(toks.to(device), repr_layers=[LAYER])
        # [1:-1] strips BOS and EOS; the mean then covers the linker as well
        v = out["representations"][LAYER][0, 1:-1].mean(0)
        return v.cpu().numpy().astype(np.float64)

    return embed


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--csv", required=True, help="official GDPa1 CSV")
    p.add_argument("--out", default="AbSentinel_vectors_1280.csv")
    p.add_argument("--compare", default=None,
                   help="an existing vectors CSV to check the regeneration against")
    a = p.parse_args()

    df = pd.read_csv(a.csv)
    for col in ("antibody_name", "vh_protein_sequence", "vl_protein_sequence"):
        if col not in df.columns:
            sys.exit(f"{a.csv} has no column {col!r}")

    embed = embedder()
    rows, t0 = [], time.time()
    for i, r in df.iterrows():
        rows.append(embed(r["vh_protein_sequence"] + LINKER + r["vl_protein_sequence"]))
        if len(rows) % 25 == 0 or len(rows) == len(df):
            el = time.time() - t0
            print(f"  {len(rows)}/{len(df)}  {el/60:.1f} min")
    V = np.array(rows)

    if (np.abs(V).sum(axis=1) == 0).any():
        sys.exit("some rows came out all zero: the model did not run")

    out = pd.DataFrame(V, columns=[str(i) for i in range(V.shape[1])])
    out.insert(0, "label", df["antibody_name"].to_numpy())
    out.to_csv(a.out, index=False)
    print(f"\nwritten {a.out}  {V.shape}")

    if a.compare:
        ref = pd.read_csv(a.compare).set_index("label")
        missing = [n for n in df["antibody_name"] if n not in ref.index]
        if missing:
            sys.exit(f"{a.compare} is missing {len(missing)} labels, e.g. {missing[:3]}")
        R = np.array([ref.loc[n].to_numpy(dtype=float) for n in df["antibody_name"]])
        cos = (V * R).sum(1) / (np.linalg.norm(V, axis=1) * np.linalg.norm(R, axis=1))
        print(f"\nagainst {a.compare}:")
        print(f"  minimum cosine        {cos.min():.13f}")
        print(f"  mean cosine           {cos.mean():.13f}")
        print(f"  max absolute diff     {np.abs(V - R).max():.3e}")
        print("  float32 precision noise is ~1e-06; a pooling-convention difference "
              "shows up at ~1e-02")


if __name__ == "__main__":
    main()
