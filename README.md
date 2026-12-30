# comboscreen

A small analysis module for drug combination screens. It runs on synthetic data, so it can be shared and tested without any lab data.

## What it does
1. Simulates a dose matrix (6 x 6 doses, 3 replicates) with a planted synergy region, an evaporation edge effect and a few bad wells, so every step can be checked against known truth.
2. Edge effect: compares edge wells with inner wells of the same dose pair and reports a ratio with a bootstrap CI over dose pairs.
3. Outlier wells: robust, replicate-based flags judged against a pooled noise level (three replicates are too few to estimate noise per group).
4. Single agent curves: four-parameter logistic fits with bounds.
5. Synergy: Bliss and HSA excess matrices.
6. Confidence intervals: t-intervals across replicates (the experimental unit), per cell and overall.

## Result on the synthetic plate
- 3 of 3 planted outlier wells flagged, 0 false alarms.
- Single agent fit recovers the true parameters (EC50 0.384 vs 0.4, slope 1.32 vs 1.3).
- Mean Bliss excess over all combination wells: 0.021, 95% interval -0.006 to 0.049. The interval includes zero, so this plate does not establish synergy on the plate-wide average.
- Per-cell stars mark cells worth a second look, not confirmed synergy.

## Is the method honest? A test against known truth
`test_comboscreen.py` sets the planted synergy to zero and checks what the analysis reports when there is nothing to find.

- With no synergy planted, across 200 plates: about 2.5% of cells are starred, matching what a 95% interval should give. The plate-wide interval excludes zero in about 5% of plates, as it should.
- With synergy planted, across 100 plates: the cell at the centre of the planted bump is starred in most plates, while a cell far from it is starred about as often as chance.
- The same zero-synergy check passes with the edge effect and bad wells switched on, so the QC steps do not manufacture stars.

An earlier version resampled the 3 replicates with the bootstrap. Three replicates give only 27 distinct resamples, so the intervals came out far too narrow: about 10 to 13% of cells were starred when nothing was planted, and the plate-wide interval excluded zero in about 22% of plates. The t-interval replaced it. It is less sensitive, which is the price of a calibrated interval on three replicates.

## Limits, stated plainly
- Even with calibrated intervals, a plate with no synergy at all shows about 0.6 false stars on average, and at least one star in roughly 40% of plates. A single star is not a finding.
- The edge-effect estimate (0.905, bootstrap CI 0.77 to 1.05 against a true 0.88) is too noisy on one small plate to justify automatic correction. Treat it as a flag to look at, not a fix to apply blindly.
- Bliss and HSA are reference models, not truth. Different models can disagree, and the HSA panel shows exactly that: it reports an excess on plates where nothing was planted.
- Three replicates is few. Intervals are wide and only large effects are detectable.
- Synthetic data cannot show how this behaves on real assay noise. The next step would be a public combination dataset.
- Normalisation assumes the untreated wells are a good control.

## Run it

    uv run python run_demo.py
    uv run pytest

Written with Claude, reviewed and tested by me.

## A caveat about the demo
`run_demo.py` applies `correct_edge` and prints the result as "corrected", so the
demo does the very thing the limits section advises against. It is there to show
the size of the difference the correction makes, not as a recommendation. On a
real plate, use the edge ratio to decide whether to repeat the plate or drop the
edge wells, rather than dividing them by a noisy estimate.
