"""comboscreen: a small, honest analysis module for drug combination screens.

Input: a plate table with columns well_row, well_col, dose_a, dose_b, signal
(viability readout, higher = more cells alive). Output: cleaned data, single
agent dose-response fits, Bliss and HSA excess matrices, bootstrap confidence
intervals, and QC flags for plate edge effects and outlier wells.

Runs on synthetic data by default so it can be shared without any lab data.
"""
import numpy as np
import pandas as pd
from scipy.optimize import curve_fit

# ---------- synthetic plate ----------

def hill(dose, top, bottom, ec50, slope):
    """Four parameter logistic: response falls from top to bottom as dose rises."""
    dose = np.asarray(dose, float)
    return bottom + (top - bottom) / (1.0 + (dose / ec50) ** slope)

def simulate_plate(seed=7, n_doses=6, reps=3, edge_loss=0.12, n_outliers=3,
                   synergy_strength=0.25, noise=0.04):
    """Simulate a combination matrix with replicates, an evaporation edge
    effect and a few bad wells. Ground truth synergy is a Bliss bump in the
    middle of the matrix, so the analysis can be checked against it."""
    rng = np.random.default_rng(seed)
    doses_a = np.r_[0, np.logspace(-2, 1, n_doses - 1)]
    doses_b = np.r_[0, np.logspace(-1, 2, n_doses - 1)]
    rows = []
    for rep in range(reps):
        for i, da in enumerate(doses_a):
            for j, db in enumerate(doses_b):
                fa = hill(da, 1.0, 0.05, 0.4, 1.3)
                fb = hill(db, 1.0, 0.10, 6.0, 1.1)
                expected = fa * fb  # Bliss independence
                bump = synergy_strength * np.exp(-((np.log10(da + 1e-3) + 0.4) ** 2 +
                       (np.log10(db + 1e-3) - 0.8) ** 2) / 0.8) if da > 0 and db > 0 else 0
                true = np.clip(expected - bump * expected * 2.0, 0.01, 1.2)
                rows.append(dict(rep=rep, ia=i, ib=j, dose_a=da, dose_b=db,
                                 true=true, signal=true + rng.normal(0, noise)))
    df = pd.DataFrame(rows)
    # lay replicates out as three 6x6 blocks on a 6 x 18 strip, so "edge" is physical
    df["well_row"] = df["ia"]
    df["well_col"] = df["ib"] + df["rep"] * n_doses
    n_cols = n_doses * reps
    edge = (df.well_row.isin([0, n_doses - 1])) | (df.well_col.isin([0, n_cols - 1]))
    df.loc[edge, "signal"] *= (1 - edge_loss)
    out_idx = rng.choice(df.index, n_outliers, replace=False)
    df.loc[out_idx, "signal"] += rng.choice([-0.5, 0.6], n_outliers)
    df["is_edge_truth"] = edge
    df["is_outlier_truth"] = df.index.isin(out_idx)
    return df

# ---------- QC ----------

def edge_effect(df, n_cols=None):
    """Compare edge wells to inner wells with the same dose pair (so dose does
    not masquerade as an edge effect). Returns median ratio and a bootstrap CI."""
    n_rows = df.well_row.max() + 1
    n_cols = n_cols or df.well_col.max() + 1
    edge = df.well_row.isin([0, n_rows - 1]) | df.well_col.isin([0, n_cols - 1])
    d = df.assign(edge=edge)
    g = d.groupby(["dose_a", "dose_b", "edge"]).signal.median().unstack()
    g = g.dropna()
    ratios = (g[True] / g[False]).values if len(g) else np.array([np.nan])
    rng = np.random.default_rng(0)
    boots = [np.median(rng.choice(ratios, len(ratios))) for _ in range(2000)]
    return float(np.median(ratios)), tuple(np.percentile(boots, [2.5, 97.5]))

def flag_outliers(df, k=5.0):
    """Flag wells far from their replicate-group median, judged against a POOLED
    robust noise level (MAD of all residuals). Three replicates are too few to
    estimate noise per group, so the noise is learned across the whole plate.
    Flagged wells are replaced by the group median so no cell ends up empty."""
    d = df.copy()
    med = d.groupby(["dose_a", "dose_b"]).signal.transform("median")
    resid = d.signal - med
    sigma = 1.4826 * np.median(np.abs(resid[resid != 0])) or 1e-9
    d["outlier"] = resid.abs() > k * sigma
    d["signal_raw"] = d.signal
    d.loc[d.outlier, "signal"] = med[d.outlier]
    return d

def correct_edge(df, ratio):
    d = df.copy()
    n_rows = d.well_row.max() + 1
    n_cols = d.well_col.max() + 1
    edge = d.well_row.isin([0, n_rows - 1]) | d.well_col.isin([0, n_cols - 1])
    d.loc[edge, "signal"] = d.loc[edge, "signal"] / ratio
    return d

# ---------- dose response ----------

def fit_single(doses, resp):
    """Fit a four parameter logistic with bounds; return params or None."""
    m = doses > 0
    x, y = np.asarray(doses)[m], np.asarray(resp)[m]
    p0 = [max(y.max(), 1.0), max(y.min(), 0.0), np.median(x), 1.0]
    try:
        p, _ = curve_fit(hill, x, y, p0=p0, bounds=([0.5, -0.2, x.min() / 100, 0.2],
                         [1.5, 0.6, x.max() * 100, 6.0]), maxfev=20000)
        return p
    except Exception:
        return None

# ---------- synergy ----------

def synergy_matrices(df):
    """Mean normalised response per dose pair, then Bliss and HSA excess.
    Excess > 0 means the combination killed MORE than expected."""
    d = df
    ctrl = d[(d.dose_a == 0) & (d.dose_b == 0)].signal.mean()
    m = d.groupby(["dose_a", "dose_b"]).signal.mean().unstack() / ctrl
    fa = m.loc[:, 0].values[:, None]          # drug A alone, per row
    fb = m.loc[0, :].values[None, :]          # drug B alone, per column
    bliss_expected = fa * fb
    hsa_expected = np.minimum(fa, fb)
    return m, bliss_expected - m, hsa_expected - m

def _t_interval(x, level=0.95):
    """t-interval for the mean of x over axis 0 (the replicates), ignoring NaN."""
    from scipy import stats
    n = np.sum(~np.isnan(x), axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        mean = np.nansum(x, axis=0) / n
        sd = np.sqrt(np.nansum((x - mean) ** 2, axis=0) / (n - 1))
        half = stats.t.ppf(0.5 + level / 2, n - 1) * sd / np.sqrt(n)
    return mean - half, mean + half

def bootstrap_ci(df, level=0.95):
    """Mean Bliss excess over combination wells, with a t-interval across
    replicates (the replicate is the experimental unit). The name is kept so
    run_demo.py still works, but this is no longer a bootstrap: resampling
    only 3 replicates gives too few distinct resamples and intervals that
    are too narrow."""
    per_rep = np.array([np.nanmean(synergy_matrices(df[df.rep == r])[1].values[1:, 1:])
                        for r in df.rep.unique()])
    lo, hi = _t_interval(per_rep, level)
    return per_rep.mean(), (lo, hi)

def cell_ci(df, level=0.95):
    """Per-cell CI of Bliss excess: t-interval across replicates (see bootstrap_ci)."""
    per_rep = np.array([synergy_matrices(df[df.rep == r])[1].values
                        for r in df.rep.unique()])
    return _t_interval(per_rep, level)
