"""Tests against known truth: plant a known answer in synthetic data, then
check that the analysis finds it, and does not find what was not planted."""
import numpy as np

from comboscreen import (
    bootstrap_ci,
    cell_ci,
    correct_edge,
    edge_effect,
    flag_outliers,
    simulate_plate,
)

N_NULL_PLATES = 200      # plates with no synergy planted
N_PLANTED_PLATES = 100   # plates with synergy_strength = 0.25
N_PIPELINE_PLATES = 60   # full pipeline, with edge effect and bad wells


def starred(synergy_strength, seed):
    """6x6 True/False grid: True where the 95% CI lower bound is above zero,
    which is a star in the demo plot. Row = drug A dose index, column = drug B."""
    df = simulate_plate(seed=seed, synergy_strength=synergy_strength,
                        edge_loss=0, n_outliers=0)
    lo, _hi = cell_ci(df)
    return lo > 0


def test_no_false_stars_when_no_synergy_is_planted():
    grids = np.array([starred(0.0, s) for s in range(N_NULL_PLATES)])
    rate = grids[:, 1:, 1:].mean()      # combination cells only, as in the demo
    assert rate < 0.05, (f"false-star rate {rate:.3f} per cell; "
                         "a 95% interval should give about 0.025")


def test_overall_interval_rarely_excludes_zero_when_no_synergy():
    excluded = 0
    for s in range(N_NULL_PLATES):
        df = simulate_plate(seed=s, synergy_strength=0, edge_loss=0, n_outliers=0)
        _est, (lo, hi) = bootstrap_ci(df)
        excluded += (lo > 0) or (hi < 0)
    share = excluded / N_NULL_PLATES
    assert share < 0.10, (f"interval excluded zero in {share:.2f} of plates; "
                          "a 95% interval should do so in about 0.05")


def test_planted_synergy_is_found_where_it_was_planted():
    grids = np.array([starred(0.25, s) for s in range(N_PLANTED_PLATES)])
    centre = grids[:, 3, 3].mean()      # the bump is centred near this cell
    corner = grids[:, 1, 1].mean()      # far from the bump
    assert centre > 0.5, f"centre cell starred in only {centre:.2f} of plates"
    assert corner < 0.10, f"far corner starred in {corner:.2f} of plates"


def test_full_pipeline_no_false_stars_when_no_synergy_is_planted():
    """Same as the first test, but with the edge effect and bad wells switched
    on and the QC steps applied exactly as run_demo.py applies them."""
    grids = []
    for s in range(N_PIPELINE_PLATES):
        df = simulate_plate(seed=s, synergy_strength=0)
        ratio, _ = edge_effect(df)
        df = flag_outliers(df)
        clean = correct_edge(df, ratio)
        lo, _hi = cell_ci(clean)
        grids.append(lo > 0)
    rate = np.array(grids)[:, 1:, 1:].mean()
    assert rate < 0.06, f"false-star rate {rate:.3f} per cell after QC"
