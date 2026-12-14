"""Measure how much reproducible rank information each GDPa1 assay column carries.

Reproduces the table and the figure in ``docs/assay_reliability.md``. It reads the
official GDPa1 release, which is NOT versioned in this repository: see
``data/README.md`` for how to obtain it.

Three quantities are reported, and they are deliberately kept apart:

  1. experimental reliability - how well the published assay value reproduces its
     own ranking, estimated two ways (ICC-based and rank-based split-half);
  2. estimated ceiling - sqrt(reliability), the highest correlation any predictor
     could reach against a target measured with that much noise;
  3. actual predictability - the best Spearman correlation a model here reaches.

Uncertainty on (1) and (2) comes from a cluster bootstrap: antibodies are
resampled with replacement and each antibody's replicates travel with it, because
the replicates within an antibody are not independent observations.

Usage:

    python scripts/assay_reliability.py \
        --xlsx data/GDPa1_v1.2_20250814_full.xlsx \
        --csv  data/GDPa1_v1.2_20250814.csv \
        --out  outputs/assay_reliability_bootstrap.csv

Everything is seeded; two runs give bit-identical output.
"""

import argparse

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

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
POINT_SPLITS = 200
BOOTSTRAP = 10_000
SEED = 20261214


def pack(batch1, assay):
    """Replicate values of one assay as a padded (n_antibodies, max_replicates) array.

    Batch 1 only: replicates across production batches are not comparable, and
    pooling them would conflate measurement noise with production variability.
    """
    d = batch1[["antibody_name", ASSAY_COLUMNS[assay]]].dropna()
    groups = d.groupby("antibody_name")[ASSAY_COLUMNS[assay]].apply(list)
    groups = [np.asarray(v, float) for v in groups if len(v) >= 2]
    if len(groups) < MIN_ANTIBODIES:
        return None

    m = len(groups)
    kmax = max(len(v) for v in groups)
    values = np.full((m, kmax), np.nan)
    for i, v in enumerate(groups):
        values[i, : len(v)] = v
    counts = np.array([len(v) for v in groups], float)
    return values, counts


def icc_1_1(index, n, s, ss_within):
    """ICC(1,1), one-way random effects, unequal group sizes, vectorised over draws.

    ``index`` is (draws, n_antibodies) of antibody indices. Returned RAW: it is NOT
    clipped to [0, 1], so a column with no between-antibody variance beyond noise
    can come back negative. That is information, not an error.
    """
    m = index.shape[1]
    nb, sb, sw = n[index], s[index], ss_within[index]
    total = nb.sum(1)
    grand = sb.sum(1) / total
    mean_i = (s / n)[index]

    ms_between = (nb * (mean_i - grand[:, None]) ** 2).sum(1) / (m - 1)
    ms_within = sw.sum(1) / (total - m)
    k0 = (total - (nb**2).sum(1) / total) / (m - 1)  # unequal group sizes

    denom = ms_between + (k0 - 1) * ms_within
    return np.where(denom > 0, (ms_between - ms_within) / denom, np.nan)


def spearman_brown(reliability, k):
    """Reliability of a mean of k measurements, each with the given reliability."""
    return k * reliability / (1 + (k - 1) * reliability)


def split_half(index, values, n, rng):
    """Rank-based reliability: one random split per draw, Spearman-Brown corrected.

    Each antibody's replicates are shuffled and split in two, each half reduced to
    its median, and the two resulting RANKINGS correlated. This makes no
    distributional assumption and measures the same thing a Spearman evaluation
    will later measure, so it is the estimate to trust for a rank metric.

    Note two approximations: the halves are medians of very few replicates (2 to 6),
    and Spearman-Brown was derived for sums of parallel items, so applying it to a
    correlation of medians is an approximation, not an identity.

    Returned RAW: can fall outside [0, 1].
    """
    values_b, n_b = values[index], n[index]
    key = rng.random(values_b.shape)
    key[np.isnan(values_b)] = np.inf  # padding sorts last
    shuffled = np.take_along_axis(values_b, np.argsort(key, axis=2), axis=2)

    pos = np.arange(values_b.shape[2])[None, None, :]
    h = (n_b // 2)[:, :, None]
    first = np.where(pos < h, shuffled, np.nan)
    second = np.where((pos >= h) & (pos < 2 * h), shuffled, np.nan)
    a, b = np.nanmedian(first, axis=2), np.nanmedian(second, axis=2)

    ra, rb = rankdata(a, axis=1), rankdata(b, axis=1)
    ra = ra - ra.mean(1, keepdims=True)
    rb = rb - rb.mean(1, keepdims=True)
    r = (ra * rb).sum(1) / np.sqrt((ra**2).sum(1) * (rb**2).sum(1))
    return np.where(r > -1, 2 * r / (1 + r), np.nan)


def reliability_table(xlsx_path, bootstrap=BOOTSTRAP, seed=SEED):
    tidy = pd.read_excel(xlsx_path, sheet_name=TIDY_SHEET)
    batch1 = tidy[tidy.production_batch == 1]

    rows = []
    for assay in ASSAY_COLUMNS:
        packed = pack(batch1, assay)
        if packed is None:
            rows.append({"assay": assay, "n_antibodies": 0, "estimable": False})
            continue

        values, n = packed
        m = len(n)
        s = np.nansum(values, 1)
        ss_within = np.nansum(values**2, 1) - s**2 / n
        k = int(np.median(n))

        # --- point estimates on the observed sample ---
        rng = np.random.default_rng(seed)
        observed = np.arange(m)[None, :]
        icc = float(icc_1_1(observed, n, s, ss_within)[0])
        sh = float(np.nanmedian([float(split_half(observed, values, n, rng)[0])
                                 for _ in range(POINT_SPLITS)]))

        # --- cluster bootstrap over antibodies, replicates kept together ---
        rng = np.random.default_rng(seed)
        icc_b, sh_b = [], []
        for start in range(0, bootstrap, 1000):
            chunk = min(1000, bootstrap - start)
            index = rng.integers(0, m, size=(chunk, m))
            icc_b.append(icc_1_1(index, n, s, ss_within))
            sh_b.append(split_half(index, values, n, rng))
        icc_b = np.concatenate(icc_b)
        sh_b = np.concatenate(sh_b)

        rel_b = spearman_brown(np.clip(icc_b, 0, 1), k)
        ceiling_b = np.sqrt(np.clip(rel_b, 0, 1))

        pct = lambda x: np.nanpercentile(x, [2.5, 97.5])
        icc_lo, icc_hi = pct(icc_b)
        ceil_lo, ceil_hi = pct(ceiling_b)
        sh_lo_raw, sh_hi_raw = pct(sh_b)
        sh_lo, sh_hi = pct(np.clip(sh_b, 0, 1))

        rows.append({
            "assay": assay, "n_antibodies": m, "median_replicates": k, "estimable": True,
            # (1) experimental reliability - raw and clipped kept separate
            "icc_raw": icc, "icc_clipped": float(np.clip(icc, 0, 1)),
            "icc_lo": icc_lo, "icc_hi": icc_hi,
            "frac_draws_icc_le_0": float(np.mean(icc_b <= 0)),
            "split_half_raw": sh, "split_half_clipped": float(np.clip(sh, 0, 1)),
            "split_half_lo_raw": sh_lo_raw, "split_half_hi_raw": sh_hi_raw,
            "split_half_lo": sh_lo, "split_half_hi": sh_hi,
            "frac_draws_sh_le_0": float(np.mean(sh_b <= 0)),
            "published_reliability": spearman_brown(float(np.clip(icc, 0, 1)), k),
            # (2) estimated ceiling
            "ceiling": float(np.sqrt(max(spearman_brown(float(np.clip(icc, 0, 1)), k), 0))),
            "ceiling_lo": ceil_lo, "ceiling_hi": ceil_hi,
            "bootstrap_resamples": bootstrap, "seed": seed,
        })

    return pd.DataFrame(rows).set_index("assay")


def isotype_check(csv_path):
    """(3) Out-of-fold Spearman of heavy-chain isotype ALONE on the thermal assays.

    Uses the official isotype-stratified cluster fold column, so this is on the same
    evaluation protocol as every model in this repository.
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
            pred[test] = RidgeCV(alphas=np.logspace(-3, 3, 13)).fit(X[train], y[train]).predict(X[test])

        scored = usable & ~np.isnan(pred)
        out[assay] = (float(spearmanr(pred[scored], y[scored]).statistic), int(scored.sum()))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--xlsx", required=True, help="GDPa1 workbook with the tidy replicate sheet")
    parser.add_argument("--csv", default=None, help="flat GDPa1 CSV (for the isotype check)")
    parser.add_argument("--out", default=None, help="where to write the table")
    parser.add_argument("--bootstrap", type=int, default=BOOTSTRAP)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()

    table = reliability_table(args.xlsx, bootstrap=args.bootstrap, seed=args.seed)
    pd.set_option("display.width", 250)

    print(f"cluster bootstrap: {args.bootstrap} resamples, seed {args.seed}; antibodies "
          "resampled with replacement, replicates kept with their antibody\n")
    print("(1) experimental reliability, raw (untruncated) and clipped to [0, 1]")
    print(table.loc[table.estimable == True,
          ["n_antibodies", "median_replicates", "icc_raw", "icc_clipped",
           "split_half_raw", "split_half_clipped"]].round(4).to_string())
    print("\n    95% percentile intervals, and how often a resample falls at or below zero")
    print(table.loc[table.estimable == True,
          ["split_half_lo_raw", "split_half_hi_raw", "frac_draws_sh_le_0",
           "icc_lo", "icc_hi", "frac_draws_icc_le_0"]].round(4).to_string())
    print("\n(2) estimated ceiling = sqrt(reliability)")
    print(table.loc[table.estimable == True,
          ["ceiling", "ceiling_lo", "ceiling_hi"]].round(4).to_string())

    if args.out:
        table.to_csv(args.out)
        print(f"\nwritten: {args.out}")

    if args.csv:
        print("\n(3) predictability: isotype alone, out-of-fold on the official folds")
        for assay, (rho, n) in isotype_check(args.csv).items():
            print(f"    {assay}: rho = {rho:+.3f}  (n = {n})")


if __name__ == "__main__":
    main()
