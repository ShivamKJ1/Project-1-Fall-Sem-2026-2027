# Project-1-Fall-Sem-2026-2027

## EDA and Preprocessing Update (2026-05-24)

### 1. Project Overview
This project integrates three data streams for daily energy-demand forecasting:
- ENTSO-E: high-frequency electricity load observations used as the primary demand target.
- World Bank (WDI): GDP per capita indicators used as macroeconomic context.
- NASA POWER: daily meteorological variables (temperature, solar radiation, wind speed).

### 2. Data Processing Steps
- Merging approach: datasets were aligned and merged at daily frequency using a composite key (`country`, `date`).
- GDP transformation: yearly GDP values were expanded to daily frequency through date indexing and forward filling within each country.
- Missing-value handling: numerical fields were interpolated (country-wise, time-ordered), then completed with forward-fill/backward-fill to preserve continuity.
- Outlier treatment: extreme values were winsorized using IQR-based capping rather than row deletion to retain temporal structure.
Outlier capping summary:
- energy_demand: capped outside [-33363.474, 83617.801] (below=0, above=8)
- temperature: capped outside [-8.359, 34.651] (below=4, above=0)
- gdp: capped outside [4253.518, 72341.536] (below=0, above=0)

### 3. EDA Summary
- Temporal profiles show clear country-level demand trajectories and non-stationary periods over the analysis horizon.
- Monthly aggregation indicates seasonality patterns in average demand.
- Weekly aggregation highlights demand variation across days of week.
- Correlation structure across engineered and raw numerical features was inspected via matrix and heatmap.
- Statistical observation snapshot: Strongest absolute correlations are led by: rolling_mean_7 vs rolling_mean_30 (0.995), rolling_mean_30 vs rolling_mean_7 (0.995), energy_demand vs energy_lag_7 (0.990), energy_lag_7 vs energy_demand (0.990), energy_lag_1 vs rolling_mean_7 (0.989). Energy-demand/temperature correlation is -0.196. Energy-demand/GDP correlation is 0.197.

### 4. Feature Engineering
The final cleaned dataset includes forecasting-oriented features:
- Lag features: `energy_lag_1`, `energy_lag_7`, `energy_lag_30`
- Rolling averages: `rolling_mean_7`, `rolling_mean_30`
- Time-derived features: `day_of_week`, `month`, `is_weekend`

### 5. Challenges Faced
- Multi-source temporal harmonization was required due to mixed frequencies (15-minute energy, daily weather, yearly GDP).
- Cross-country alignment required strict key consistency in names and date formats.
- Coverage differences introduced sparse areas for some variables and boundary dates.
- Time continuity checks reported a total of 0 missing country-days across country ranges.

### 6. Final Dataset Description
- Output file: `final_cleaned_dataset.csv`
- Rows: 20376
- Countries: 7
- Columns: country, date, energy_demand, gdp, temperature, solar_radiation, wind_speed, energy_lag_1, energy_lag_7, energy_lag_30, rolling_mean_7, rolling_mean_30, day_of_week, month, is_weekend


## Week 3 ? Feature Engineering & Baseline Modeling

### Scope
Week 3 established the baseline forecasting framework for the research pipeline, bridging cleaned multi-source data and advanced explainable models.

### Core Feature Engineering
- Temporal lag features were constructed (`lag_1`, `lag_24`, `lag_168`) to encode short, medium, and weekly-scale memory effects.
- Rolling descriptors (`rolling_mean_24`, `rolling_mean_168`, `rolling_std_24`) were added to capture local trend and volatility.
- Calendar covariates (`hour`, `day_of_week`, `month`, `is_weekend`) were included for periodic demand structure.
- Economic continuity assumptions were formalized through country-wise forward-fill plus interpolation of GDP signals.

### Stationarity Diagnostics
- Augmented Dickey-Fuller (ADF) and KPSS tests were executed to assess stochastic properties of the demand process.
- Dual-test interpretation was used to avoid overreliance on a single null hypothesis and to inform ARIMA appropriateness.

### Baseline Model Suite
- Persistence baselines: naive (`t-1`) and seasonal naive (`t-24`).
- Classical statistical baseline: ARIMA(1,1,1) on aggregated demand signal.
- Supervised ML baselines: Linear Regression and Random Forest.
- Evaluation metrics: MAE, RMSE, MAPE, and R? on a strict chronological split (70/15/15).

### GPU Readiness Note
- CUDA device detection and optional cuML Random Forest integration were included.
- Week 3 remains predominantly CPU-oriented due to baseline model profile.
- GPU utilization is prepared for Week 4 sequence models (LSTM/Transformer) where acceleration is materially beneficial.

### Key Findings
- Naive approaches provide lower-bound performance but fail to capture nonlinear exogenous interactions.
- Linear Regression benefits from engineered covariates but remains constrained by linear assumptions.
- Random Forest provides a stronger nonlinear benchmark and motivates transition to higher-capacity learners.
- Week 3 outputs are saved for reproducibility: `data/processed/week3_features.csv` and `results/week3_baselines.csv`.


## Week 4 ? Main Model Training

### Scope
Week 4 extends the forecasting pipeline from baseline benchmarking to advanced model development and model-combination strategies suitable for research publication.

### Implemented Components
- **XGBoost**: GPU-aware tabular forecasting with time-series-aware hyperparameter search.
- **LSTM (PyTorch)**: two-layer recurrent architecture with dropout, mini-batch training, gradient clipping, learning-rate scheduling, and early stopping.
- **Temporal Fusion Transformer (TFT)**: attention-based temporal model via `pytorch-forecasting` with robust fallback behavior if dependency constraints are encountered.
- **Ensembles**:
  - weighted averaging (XGBoost + LSTM + optional TFT),
  - leakage-aware stacking with a meta-learner.

### Engineering and Reproducibility Practices
- CUDA device detection and conditional GPU execution.
- Memory-safe training defaults for RTX 4050 (moderate hidden size, conservative batch sizes, early stopping).
- Structured output persistence for models, predictions, metrics, and run configuration.
- Graceful optional integration of Weights & Biases for experiment tracking.

### Saved Artifacts
- Notebook: `week4_main_model_training.ipynb`
- Models: `models/`
- Comparison metrics: `results/week4_model_comparison.csv`
- Predictions: `results/week4_predictions.csv`
- Plots: `results/plots/`

### Research Interpretation Summary
Week 4 is designed to quantify the performance gains from nonlinear and deep temporal learning relative to Week 3 baselines while preserving methodological rigor under chronological validation. Ensemble modeling is incorporated to reduce model-specific failure modes and improve robustness for downstream policy and planning applications.


## Week 4 ? Main Model Training (Executed)

### Execution Summary
Week 4 notebook execution was completed end-to-end on the local GPU-enabled environment.

### Implemented and Executed
- XGBoost with `GridSearchCV` + `TimeSeriesSplit` and GPU-enabled histogram training.
- LSTM (2-layer, dropout=0.2) with proper feature and target scaling, inverse transformation of predictions, early stopping, gradient clipping, and scheduler.
- Ensemble methods: weighted averaging and stacking meta-learner.
- Full comparison against Week 3 baselines with MAE, RMSE, MAPE, sMAPE, and R?.

### TFT Status
- TFT pipeline and training code were implemented with memory-safe defaults and GPU trainer settings.
- Runtime compatibility mismatch between installed `pytorch-forecasting` and Lightning module interfaces triggered the notebook?s guarded fallback path.
- The notebook handled this safely (no hard crash), logged the reason, and completed all other outputs.

### Artifacts Generated
- Models: `models/xgboost_best.pkl`, `models/lstm_best.pth`, `models/stacking_meta.pkl`
- Metrics: `results/week4_model_comparison.csv`
- Predictions: `results/predictions/week4_ensemble_predictions.csv`
- Plots: `results/plots/` (XGBoost, LSTM, comparison visuals)
- Logs/config: `results/logs/week4_metrics_log.json`, `results/week4_run_config.json`


### Raw Data google drive link - https://drive.google.com/drive/folders/1JLykj1mpT1t_jnPh-wQ7jvpgWiNV3oD7?usp=sharing