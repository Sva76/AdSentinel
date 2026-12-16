#!/usr/bin/env python3
"""Rebuild the B-primary cluster assignment used by the pre-registered ablation.

This is the procedure that produced `b_primary_clusters.npy`, lifted from the
ablation notebook so that it can be run on its own. Nothing is redistributed
here: the assignment is derived from the AHo alignments that GDPa1 itself ships,
so anyone holding the official dataset can regenerate it.

Why this exists at all. GDPa1 v1.2 distributes the fold assignment but not the
cluster membership behind it, so Ginkgo's own clustering cannot be recovered
from the public file. The 197 clusters produced here are a *reconstruction* at a
declared identity threshold, not Ginkgo's clusters, and the protocol treats them
as such: B-primary is one of three bootstrap comparators, not the ground truth.

Usage:
    python scripts/build_bprimary_clusters.py \
        --csv data/GDPa1_v1.2_20250814.csv \
        --out b_primary_clusters.npy

Expected on GDPa1 v1.2 at the default threshold: 197 clusters, largest 17,
10 straddling the official folds, permutation rate 0.862.
"""
import argparse
import sys

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform

THRESHOLD = 0.15
FOLD_COL = "hierarchical_cluster_IgG_isotype_stratified_fold"


def pairwise_identity(heavy_aho, light_aho):
    """Identity matrix over concatenated AHo alignments, gap-gap positions ignored."""
    A = np.array([list(str(h) + str(l)) for h, l in zip(heavy_aho, light_aho)])
    n = len(A)
    ident = np.zeros((n, n))
    for i in range(n):
        occupied = (A[i] != "-") | (A != "-")
        ident[i] = ((A[i] == A) & occupied).sum(1) / np.maximum(occupied.sum(1), 1)
    np.fill_diagonal(ident, 1.0)
    return ident


def build(df, threshold=THRESHOLD):
    ident = pairwise_identity(df["heavy_aligned_aho"], df["light_aligned_aho"])
    D = 1 - ident
    np.fill_diagonal(D, 0.0)
    D = (D + D.T) / 2
    Z = linkage(squareform(D, checks=False), method="single")
    return fcluster(Z, t=threshold, criterion="distance")


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--csv", required=True, help="official GDPa1 CSV")
    p.add_argument("--out", default="b_primary_clusters.npy")
    p.add_argument("--threshold", type=float, default=THRESHOLD)
    a = p.parse_args()

    df = pd.read_csv(a.csv)
    for col in ("heavy_aligned_aho", "light_aligned_aho"):
        if col not in df.columns:
            sys.exit(f"{a.csv} has no column {col!r}: this needs the AHo alignments "
                     "that GDPa1 v1.2 ships.")

    clusters = build(df, a.threshold)
    sizes = pd.Series(clusters).value_counts()
    print(f"threshold {a.threshold}")
    print(f"  clusters           {sizes.size}")
    print(f"  largest            {sizes.max()}")
    print(f"  singletons         {(sizes == 1).sum()}")

    if FOLD_COL in df.columns:
        straddle = (pd.DataFrame({"c": clusters, "f": df[FOLD_COL]})
                    .groupby("c")["f"].nunique() > 1).sum()
        print(f"  straddling folds   {straddle} (reported, not removed)")

    by_size = sizes.value_counts()
    rate = sum(s * c for s, c in by_size.items() if c >= 2) / sizes.sum()
    print(f"  permutation rate   {rate:.3f}"
          + ("  [DEGRADED, below the 0.8 floor]" if rate < 0.8 else "  [above the 0.8 floor]"))

    np.save(a.out, clusters)
    print(f"\nwritten {a.out}  ({len(clusters)} assignments)")


if __name__ == "__main__":
    main()
