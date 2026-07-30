# Week 6 Part 5: Cross-Regional Validation

## Objective

Evaluate whether the existing Week 4 XGBoost model performs consistently across Europe and India without retraining the model.

## Methodology

The final 15% of unique dates was reconstructed as the Week 4 chronological test period. The persisted Week 4 preprocessing pipeline transformed each regional subset, and the persisted XGBoost model generated predictions. MAE, RMSE, R², MAPE, sample counts, mean prediction, and mean actual demand were then calculated from finite actual-prediction pairs.

## Regional Dataset Description

Detected region column: **None**  
Detected country column: **country**  
Europe samples: **2808**  
India samples: **0**

## Performance Table

```text
Region  Samples           MAE          RMSE            R2          MAPE Mean Prediction   Mean Actual
Europe     2808      842.2631     1362.5343        0.9943        3.5144      29892.3821    29617.6810
 India        0 Not available Not available Not available Not available   Not available Not available
```

## Interpretation

Lower MAE, RMSE, and MAPE indicate lower prediction error, while higher R² indicates that more variation in observed demand is explained. R² is not reported when it is statistically undefined for the available subset.

## Comparison between Europe and India

A direct comparison is unavailable because one or both regions have no evaluable samples.

## Limitations

- Regional membership is inferred from the available dataset metadata.
- MAPE excludes zero actual values to avoid division by zero.
- Cross-region error levels can reflect different energy-demand scales, coverage, and sample sizes.
- No explicit region column was found; Europe and India are inferred from the country column.
- India could not be evaluated because its test subset is empty or unavailable.

## Conclusion

This validation preserves the trained Week 4 XGBoost model and preprocessing pipeline while documenting regional performance and any unavailable subsets.

## Future Work

Future work can add verified regional metadata, assess scale-normalised error measures, and repeat the validation on additional held-out time periods.
