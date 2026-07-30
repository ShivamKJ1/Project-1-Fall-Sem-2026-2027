# Week 6 Part 8

## Objective

Assess whether saved baseline-model forecasts differ significantly in accuracy from saved XGBoost forecasts without retraining models or changing predictions.

## Models Compared

XGBoost, LSTM, Stacking Ensemble, TFT, Weighted Ensemble

## DM Test Methodology

For each aligned forecast series, prediction errors (`actual - prediction`), absolute errors, and squared errors were calculated. The two-sided Diebold–Mariano statistic tests the mean squared-loss differential, defined as baseline squared error minus XGBoost squared error. Its long-run variance uses a Bartlett-kernel HAC estimator with an automatic `floor(n^(1/3))` lag. P-values use `scipy.stats.norm` when available, otherwise a standard-normal approximation.

## Results Table

| comparison | dm_statistic | p_value | significant_at_0_05 | better_model | mean_error_difference |
| --- | --- | --- | --- | --- | --- |
| LSTM vs XGBoost | 15.8541 | 0.000000 | True | XGBoost | 3562.5071 |
| Stacking Ensemble vs XGBoost | 17.1040 | 0.000000 | True | XGBoost | 33303.1432 |
| TFT vs XGBoost | 15.8435 | 0.000000 | True | XGBoost | 5246.2594 |
| Weighted Ensemble vs XGBoost | 15.0275 | 0.000000 | True | XGBoost | 2380.3170 |


## Interpretation

A positive mean squared-error difference means XGBoost has lower average squared loss; a negative value favours the baseline.

## Statistical Significance

4 of 4 comparisons are significant at α = 0.05.

## Conclusion

The DM test results quantify whether observed loss differences versus XGBoost are unlikely under equal predictive accuracy.
