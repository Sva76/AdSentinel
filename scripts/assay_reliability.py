"""Measure how much reproducible rank information each GDPa1 assay column carries.

This script reproduces the table in ``docs/assay_reliability.md``. It reads the
official GDPa1 release, which is NOT versioned in this repository: see
``data/README.md`` for how to obtain it.

Two inputs:

  --xlsx   the full GDPa1 workbook, which must contain the sheet
           'Assay Data - tidy format' with one row per replicate measurement.
  --csv    (optional) the flat GDPa1 CSV, used only for the isotype check.

Usage:

    python scripts/assay_reliability.py \
        --xlsx data/GDPa1_v1.2_20250814_full.xlsx \
        --csv  data/GDPa1_v1.2_20250814.csv \
        --out  outputs/assay_reliability.csv

Everything is seeded; two runs give bit-identical output.
"""

import argparse

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

# Published assay name -> column name in the tidy replicate sheet.
ASSAY_COLUMNS = {
    "Titer": "titer",
    "Purity": "purity_%lc+hc",
    "SEC %Monomer": "sec_%monomer",
    "SMAC": "smac_rt",
    "HIC": "hic_rt",
    "HAC": "hac_rt",
    "PR_CHO": "polyreactivity_prscore_cho",
    "PR_Ova": "polyreactivity_prscore_ova",
    "AC-SINS_pH6.0": "acsins_dLmax_ph6.0",
    "AC-SINS_pH7.4": "acsins_dLmax_ph7.4",
    "Tonset": "tonset_nanodsf",
    "Tm1": "tm1_nanodsf",
    "Tm2": "tm2_nanodsf",
}

TIDY_SHEET = "Assay Data - tidy format"
MIN_ANTIBODIES = 20
SPLIT_HALF_REPEATS = 200
SEED = 0


def icc_1_1(groups):
    """ICC(1,1) for a one-way random-effects model with unequal group sizes.

    ``groups`` is a sequence of lists, one per antibody, holding that antibody's
    replicate measurements. Returns the reliability of a SINGLE measurement,
    clipped to [0, 1].
    """
    n_total = sum(len(v) for v in groups)
    n_groups = len(groups)
    grand_mean = np.mean([x for v in groups for x in v])

    ms_between = sum(
        len(v) * (np.mean(v) - grand_mean) ** 2 for v in groups
    ) / (n_groups - 1)
    ms_within = sum(
        np.sum((np.asarray(v) - np.mean(v)) ** 2) for v in groups
    ) / (n_total - n_groups)

    # Correction for unequal group sizes.
    k0 = (n_total - sum(len(v) ** 2 for v in groups) / n_total) / (n_groups - 1)

    denom = ms_between + (k0 - 1) * ms_within
    if denom <= 0:
        return np.nan
    return float(np.clip((ms_between - ms_within) / denom, 0.0, 1.0))


def spearman_brown(r, k):
    """Reliability of an average of ``k`` measurements, each with reliability ``r``."""
    if r <= 0:
        return 0.0
    return k * r / (1 + (k - 1) * r)


def split_half_rank_reliability(groups, rng, repeats=SPLIT_HALF_REPEATS):
    """Rank-based reliability: split each antibody's replicates in two, reduce each
    half to its median, correlate the two resulting rankings, Spearman-Brown correct.

    Makes no distributional assumption, and measures the same quantity that a
    Spearman evaluation will later measure. Returns the median over ``repeats``.
    """
    estimates = []
    for _ in range(repeats):
        half_a, half_b = [], []
        for v in groups:
            vv = np.asarray(v, dtype=float).copy()
            rng.shuffle(vv)
            h = len(vv) // 2
            half_a.append(np.median(vv[:h]))
            half_b.append(np.median(vv[h : 2 * h] if len(vv) >= 2 * h else vv[h:]))
        r = spearmanr(half_a, half_b).statistic
        if np.isfinite(r) and r > -1:
            estimates.append(2 * r / (1 + r))
    if not estimates:
        return np.nan
    return float(np.clip(np.nanmedian(estimates), 0.0, 1.0))


def reliability_table(xlsx_path):
    rng = np.random.default_rng(SEED)
    tidy = pd.read_excel(xlsx_path, sheet_name=TIDY_SHEET)

    # Batch 1 only: replicates across batches are not comparable, and mixing them
    # would conflate measurement noise with production variability.
    batch1 = tidy[tidy.production_batch == 1]

    rows = []
    for assay, column in ASSAY_COLUMNS.items():
        d = batch1[["antibody_name", column]].dropna()
        groups = d.groupby("antibody_name")[column].apply(list)
        groups = groups[groups.apply(len) >= 2]

        if len(groups) < MIN_ANTIBODIES:
            rows.append({"assay": assay, "n_antibodies": len(groups)})
            continue

        groups = list(groups)
        icc = icc_1_1(groups)
        k_median = int(np.median([len(v) for v in groups]))
        published_reliability = spearman_brown(icc, k_median)

        rows.append(
            {
                "assay": assay,
                "n_antibodies": len(groups),
                "median_replicates": k_median,
                "icc_single_replicate": icc,
                "published_reliability": published_reliability,
                "attenuation_ceiling": np.sqrt(max(published_reliability, 0.0)),
                "split_half": split_half_rank_reliability(groups, rng),
            }
        )

    return pd.DataFrame(rows).set_index("assay")


def isotype_check(csv_path):
    """Out-of-fold Spearman of heavy-chain isotype ALONE on the thermal assays.

    Uses the official isotype-stratified cluster fold column, so the comparison is
    on the same evaluation protocol as every model in this repository.
    """
    from sklearn.linear_model import RidgeCV

    d = pd.read_csv(csv_path)
    fold_column = "hierarchical_cluster_IgG_isotype_stratified_fold"
    X = pd.get_dummies(d["hc_subtype"].astype(str), prefix="iso").astype(float).values

    out = {}
    for assay in ["Tonset", "Tm1", "Tm2"]:
        y = d[assay].values
        folds = d[fold_column].values
        usable = ~pd.isna(y) & ~pd.isna(folds)

        pred = np.full(len(y), np.nan)
        for fold in np.unique(folds[usable]):
            train = usable & (folds != fold)
            test = usable & (folds == fold)
            model = RidgeCV(alphas=np.logspace(-3, 3, 13)).fit(X[train], y[train])
            pred[test] = model.predict(X[test])

        scored = usable & ~np.isnan(pred)
        out[assay] = (
            float(spearmanr(pred[scored], y[scored]).statistic),
            int(scored.sum()),
        )
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--xlsx", required=True, help="GDPa1 workbook with the tidy replicate sheet")
    parser.add_argument("--csv", default=None, help="flat GDPa1 CSV (for the isotype check)")
    parser.add_argument("--out", default=None, help="where to write the reliability table")
    args = parser.parse_args()

    table = reliability_table(args.xlsx)
    pd.set_option("display.width", 200)
    print(table.round(4).to_string())

    if args.out:
        table.to_csv(args.out)
        print(f"\nwritten: {args.out}")

    if args.csv:
        print("\nIsotype alone, out-of-fold on the official isotype-stratified folds:")
        for assay, (rho, n) in isotype_check(args.csv).items():
            print(f"  {assay}: rho = {rho:+.3f}  (n = {n})")


if __name__ == "__main__":
    main()
