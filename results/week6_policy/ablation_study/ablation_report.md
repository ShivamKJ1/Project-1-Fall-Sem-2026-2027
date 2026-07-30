# Week 6 Part 6: Ablation Study

## Objective

Evaluate the importance of different feature groups by removing each group
from the trained Week 4 XGBoost model and measuring the resulting
performance degradation.

## Baseline Model Performance

| Metric | Value |
|---|---:|
| RMSE | 1362.5343 |
| MAE | 842.2631 |
| R² | 0.9943 |
| MAPE | 3.5144% |

## Feature Group Results

| Feature Group | Removed Features | Number of Features | RMSE | MAE | R² | MAPE | Accuracy Drop (%) | Performance Change (%) | Status |
|---|---|---|---|---|---|---|---|---|---|
| Economic | gdp | 1 | 1455.8513 | 876.0195 | 0.9935 | 3.0561 | 0.0806 | 6.8488 | Evaluated |
| Climate | temperature, solar_radiation, wind_speed | 3 | 2339.6182 | 1666.0887 | 0.9833 | 7.3957 | 1.1090 | 71.7108 | Evaluated |
| Renewable |  | 0 | Not available | Not available | Not available | Not available | Not available | Not available | Skipped: no matching features |
| Grid Infrastructure |  | 0 | Not available | Not available | Not available | Not available | Not available | Not available | Skipped: no matching features |
| Demand Management |  | 0 | Not available | Not available | Not available | Not available | Not available | Not available | Skipped: no matching features |
| Calendar | day_of_week, month, is_weekend | 3 | 4162.8364 | 2864.1503 | 0.9472 | 9.7450 | 4.7438 | 205.5216 | Evaluated |
| Historical Demand | energy_lag_1, energy_lag_7, energy_lag_30, rolling_mean_7, rolling_mean_30, lag_1, lag_24, lag_168, rolling_mean_24, rolling_mean_168, rolling_std_24 | 11 | 29893.9199 | 23935.2816 | -1.7243 | 66.3627 | 273.4139 | 2093.9939 | Evaluated |
| Other | country, hour | 2 | 1403.0918 | 877.3372 | 0.9940 | 3.7636 | 0.0344 | 2.9766 | Evaluated |

## Interpretation

Historical Demand produced the largest relative accuracy drop (273.4139%), indicating the strongest measured contribution under zero-value ablation.

## Warnings

- No warnings were recorded.

## Conclusion

The ablation study quantifies the contribution of each feature group to
forecasting performance. Larger accuracy drops indicate that the removed
feature group contributes more strongly to predictive performance.

## Output Location

All Week 6 Part 6 outputs are stored in:

`results/week6_policy/ablation_study`
