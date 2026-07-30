# Scenario Analysis Report

## Objective

Assess how policy-sensitive input changes affect the trained XGBoost model.

## Scenarios Tested

GDP, Temperature, Solar Radiation and Wind Speed variations.

### Selected Features

- GDP: gdp
- Temperature: temperature
- Solar Radiation: solar_radiation
- Wind Speed: wind_speed

## Forecast Observations

            scenario  scenario_group modified_feature  scenario_change  mean_forecast  median_forecast  maximum_forecast  minimum_forecast  percentage_change_from_baseline
            Baseline        Baseline                              0.00      27344.118        26972.631         82766.945          4519.696                            0.000
             GDP +5%             GDP              gdp             0.05      27338.256        26965.779         82740.562          4519.696                           -0.021
            GDP +10%             GDP              gdp             0.10      27348.545        26954.994         82330.859          4519.696                            0.016
            GDP +20%             GDP              gdp             0.20      27370.140        26953.757         81257.641          4538.824                            0.095
             GDP -5%             GDP              gdp            -0.05      27346.294        26972.547         82766.945          4519.696                            0.008
            GDP -10%             GDP              gdp            -0.10      27339.953        26965.695         82766.945          4519.696                           -0.015
    Temperature +2°C     Temperature      temperature             2.00      27272.587        27016.475         82440.211          4519.696                           -0.262
    Temperature +5°C     Temperature      temperature             5.00      27242.764        27088.778         77996.227          4560.446                           -0.371
    Temperature -2°C     Temperature      temperature            -2.00      27456.027        26954.335         83365.898          4537.475                            0.409
    Temperature -5°C     Temperature      temperature            -5.00      27671.208        27066.232         83365.898          4580.264                            1.196
Solar Radiation +10% Solar Radiation  solar_radiation             0.10      27330.845        26961.825         82660.133          4519.696                           -0.049
Solar Radiation -10% Solar Radiation  solar_radiation            -0.10      27360.063        26985.940         82879.680          4519.696                            0.058
     Wind Speed +10%      Wind Speed       wind_speed             0.10      27351.031        26972.631         82766.945          4519.696                            0.025
     Wind Speed -10%      Wind Speed       wind_speed            -0.10      27337.380        26972.631         82766.945          4519.696                           -0.025

## Key Insights

Best Scenario: Temperature -5°C (27671.208)

Worst Scenario: Temperature +5°C (27242.764)

## Policy Implications

Scenario analysis provides sensitivity information for planners and policymakers.
