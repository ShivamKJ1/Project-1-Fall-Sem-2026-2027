import math
from pathlib import Path
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# Week 6 Part 8: Statistical Significance Analysis (Diebold-Mariano test)
# This section reads saved prediction artifacts only. It never trains models or
# overwrites any existing prediction file.

def find_project_root():
    """Find the folder containing the project notebooks and results directory."""
    start = Path.cwd().resolve()
    candidates = [start, *start.parents]
    for candidate in candidates:
        if (candidate / "week6_policy_analysis.ipynb").exists():
            return candidate
        matches = list(candidate.glob("*/week6_policy_analysis.ipynb"))
        if matches:
            return matches[0].parent.resolve()
    return start


PROJECT_ROOT = find_project_root()
DM_OUTPUT_DIR = PROJECT_ROOT / "results" / "week6_policy" / "statistical_tests"
DM_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
ALPHA = 0.05

try:
    from scipy.stats import norm

    def normal_two_sided_p_value(statistic):
        return float(2.0 * norm.sf(abs(statistic)))
except (ImportError, AttributeError):
    warnings.warn("SciPy is unavailable; using the standard-normal approximation.")

    def normal_two_sided_p_value(statistic):
        return float(math.erfc(abs(float(statistic)) / np.sqrt(2.0)))


def normalise_model_name(value):
    """Return a clear, stable display name for a saved-model prediction label."""
    text = str(value).strip().lower().replace("-", "_").replace(" ", "_")
    text = text.replace("_predictions", "").replace("_prediction", "")
    text = text.replace("_forecast", "").replace("forecast_", "")
    text = text.replace("_pred", "").replace("pred_", "")
    aliases = {
        "xgb": "XGBoost", "xgboost": "XGBoost",
        "random_forest": "Random Forest", "randomforest": "Random Forest", "rf": "Random Forest",
        "linear_regression": "Linear Regression", "linear": "Linear Regression", "lr": "Linear Regression",
        "decision_tree": "Decision Tree", "decisiontree": "Decision Tree", "dt": "Decision Tree",
        "lstm": "LSTM", "tft": "TFT", "naive_t_1": "Naive t-1", "naive": "Naive",
        "weighted": "Weighted Ensemble", "weighted_ensemble": "Weighted Ensemble",
        "stacking": "Stacking Ensemble", "stacking_ensemble": "Stacking Ensemble",
        "ensemble": "Ensemble",
    }
    return aliases.get(text, text.replace("_", " ").title())


def prediction_columns(frame):
    """Identify saved forecast columns without assuming a fixed file layout."""
    excluded = {"actual", "actual_demand", "y_true", "true", "target", "demand", "load"}
    columns = []
    for column in frame.columns:
        key = str(column).strip().lower()
        if key in excluded:
            continue
        if any(token in key for token in ("pred", "forecast", "prediction", "yhat", "estimate")):
            if pd.api.types.is_numeric_dtype(frame[column]):
                columns.append(column)
    return columns


def actual_column(frame):
    """Find the target column in a previously saved prediction table."""
    priorities = ("actual", "actual_demand", "y_true", "true", "target", "demand", "load")
    lookup = {str(column).strip().lower(): column for column in frame.columns}
    for name in priorities:
        if name in lookup and pd.api.types.is_numeric_dtype(frame[lookup[name]]):
            return lookup[name]
    return None


def collect_saved_predictions(root):
    """Collect all usable model predictions from CSV artifacts, read-only."""
    discovered = {}
    csv_files = sorted(root.rglob("*.csv"))
    for csv_path in csv_files:
        if DM_OUTPUT_DIR in csv_path.parents:
            continue
        if not any(token in str(csv_path).lower() for token in ("pred", "forecast", "week4", "model")):
            continue
        try:
            frame = pd.read_csv(csv_path)
            truth_column = actual_column(frame)
            if truth_column is None:
                continue
            truth = pd.to_numeric(frame[truth_column], errors="coerce")
            for column in prediction_columns(frame):
                values = pd.to_numeric(frame[column], errors="coerce")
                valid = truth.notna() & values.notna()
                if valid.sum() < 2:
                    continue
                name = normalise_model_name(column)
                candidate = pd.DataFrame({"actual": truth[valid].to_numpy(), "prediction": values[valid].to_numpy()})
                # Preserve the largest compatible saved series when duplicate exports exist.
                if name not in discovered or len(candidate) > len(discovered[name]["data"]):
                    discovered[name] = {"data": candidate, "source": csv_path}
        except (FileNotFoundError, KeyError, AttributeError, ValueError, pd.errors.ParserError) as error:
            print(f"[WARNING] Could not read prediction file {csv_path}: {error}")
    return discovered


def diebold_mariano(loss_baseline, loss_xgboost, max_lag=None):
    """Two-sided DM test using a Bartlett-kernel HAC long-run variance estimate."""
    differential = np.asarray(loss_baseline, dtype=float) - np.asarray(loss_xgboost, dtype=float)
    differential = differential[np.isfinite(differential)]
    n_obs = len(differential)
    if n_obs < 2:
        return np.nan, np.nan, n_obs, np.nan
    mean_difference = float(np.mean(differential))
    if max_lag is None:
        max_lag = min(n_obs - 1, max(0, int(np.floor(n_obs ** (1.0 / 3.0)))))
    centred = differential - mean_difference
    long_run_variance = float(np.mean(centred * centred))
    for lag in range(1, max_lag + 1):
        covariance = float(np.mean(centred[lag:] * centred[:-lag]))
        long_run_variance += 2.0 * (1.0 - lag / (max_lag + 1.0)) * covariance
    variance_of_mean = long_run_variance / n_obs
    if not np.isfinite(variance_of_mean) or variance_of_mean <= np.finfo(float).eps:
        statistic = 0.0 if np.isclose(mean_difference, 0.0) else np.sign(mean_difference) * np.inf
        p_value = 1.0 if np.isclose(mean_difference, 0.0) else 0.0
    else:
        statistic = mean_difference / np.sqrt(variance_of_mean)
        p_value = normal_two_sided_p_value(statistic)
    return float(statistic), float(p_value), n_obs, mean_difference


def save_figure(fig, stem):
    png_path = DM_OUTPUT_DIR / f"{stem}.png"
    pdf_path = DM_OUTPUT_DIR / f"{stem}.pdf"
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    fig.savefig(pdf_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return png_path, pdf_path


def placeholder_figure(title, message, stem):
    fig, axis = plt.subplots(figsize=(9, 5))
    axis.axis("off")
    axis.text(0.5, 0.58, title, ha="center", va="center", fontsize=15, fontweight="bold")
    axis.text(0.5, 0.42, message, ha="center", va="center", fontsize=11, wrap=True)
    return save_figure(fig, stem)


saved_predictions = collect_saved_predictions(PROJECT_ROOT)
if "XGBoost" not in saved_predictions:
    print("[WARNING] XGBoost prediction file was not found; DM comparisons cannot be calculated.")

expected_baselines = ["Random Forest", "Linear Regression", "Decision Tree"]
for expected_model in expected_baselines:
    if expected_model not in saved_predictions:
        print(f"[WARNING] {expected_model} prediction file was not found; it will be skipped.")

results_columns = [
    "baseline_model", "comparison", "n_observations", "baseline_mae", "xgboost_mae",
    "baseline_mse", "xgboost_mse", "mean_absolute_error_difference",
    "mean_squared_error_difference", "mean_error_difference", "dm_statistic", "p_value",
    "alpha", "significant_at_0_05", "better_model", "baseline_prediction_source", "xgboost_prediction_source",
]
results = []
error_distributions = []

if "XGBoost" in saved_predictions:
    xgb_data = saved_predictions["XGBoost"]["data"].reset_index(drop=True)
    for baseline_name, payload in sorted(saved_predictions.items()):
        if baseline_name == "XGBoost":
            continue
        baseline_data = payload["data"].reset_index(drop=True)
        n_common = min(len(xgb_data), len(baseline_data))
        if n_common < 2:
            print(f"[WARNING] {baseline_name} has fewer than two observations shared with XGBoost; skipped.")
            continue
        actual = xgb_data.loc[:n_common - 1, "actual"].to_numpy(dtype=float)
        xgb_prediction = xgb_data.loc[:n_common - 1, "prediction"].to_numpy(dtype=float)
        baseline_prediction = baseline_data.loc[:n_common - 1, "prediction"].to_numpy(dtype=float)
        valid = np.isfinite(actual) & np.isfinite(xgb_prediction) & np.isfinite(baseline_prediction)
        actual, xgb_prediction, baseline_prediction = actual[valid], xgb_prediction[valid], baseline_prediction[valid]
        if len(actual) < 2:
            print(f"[WARNING] {baseline_name} has no usable aligned values; skipped.")
            continue
        baseline_error = actual - baseline_prediction
        xgb_error = actual - xgb_prediction
        baseline_squared, xgb_squared = baseline_error ** 2, xgb_error ** 2
        baseline_absolute, xgb_absolute = np.abs(baseline_error), np.abs(xgb_error)
        statistic, p_value, n_obs, mean_difference = diebold_mariano(baseline_squared, xgb_squared)
        better_model = "XGBoost" if mean_difference > 0 else baseline_name if mean_difference < 0 else "Tie"
        results.append({
            "baseline_model": baseline_name,
            "comparison": f"{baseline_name} vs XGBoost",
            "n_observations": n_obs,
            "baseline_mae": float(np.mean(baseline_absolute)), "xgboost_mae": float(np.mean(xgb_absolute)),
            "baseline_mse": float(np.mean(baseline_squared)), "xgboost_mse": float(np.mean(xgb_squared)),
            "mean_absolute_error_difference": float(np.mean(baseline_absolute - xgb_absolute)),
            "mean_squared_error_difference": mean_difference,
            "mean_error_difference": float(np.mean(baseline_error - xgb_error)),
            "dm_statistic": statistic, "p_value": p_value, "alpha": ALPHA,
            "significant_at_0_05": bool(p_value < ALPHA), "better_model": better_model,
            "baseline_prediction_source": str(payload["source"].relative_to(PROJECT_ROOT)),
            "xgboost_prediction_source": str(saved_predictions["XGBoost"]["source"].relative_to(PROJECT_ROOT)),
        })
        error_distributions.extend([
            {"model": baseline_name, "absolute_error": value} for value in baseline_absolute
        ])
        if not any(item["model"] == "XGBoost" for item in error_distributions):
            error_distributions.extend([{"model": "XGBoost", "absolute_error": value} for value in xgb_absolute])

dm_test_results = pd.DataFrame(results, columns=results_columns)
dm_summary = dm_test_results[[
    "baseline_model", "comparison", "dm_statistic", "p_value", "significant_at_0_05",
    "better_model", "mean_error_difference", "mean_squared_error_difference", "n_observations",
]].copy()
dm_results_path = DM_OUTPUT_DIR / "dm_test_results.csv"
dm_summary_path = DM_OUTPUT_DIR / "dm_summary.csv"
dm_test_results.to_csv(dm_results_path, index=False)
dm_summary.to_csv(dm_summary_path, index=False)

if not dm_test_results.empty:
    plot_data = dm_test_results.sort_values("dm_statistic")

    # -------------------------------------------------
    # DM Statistic Bar Chart
    # -------------------------------------------------
    fig, axis = plt.subplots(figsize=(10, 5.5))
    colours = [
        "#1f77b4" if value >= 0 else "#d62728"
        for value in plot_data["dm_statistic"]
    ]
    axis.bar(
        plot_data["baseline_model"],
        plot_data["dm_statistic"],
        color=colours,
        edgecolor="black",
        linewidth=0.5,
    )
    axis.axhline(0, color="black", linewidth=0.8)
    axis.set_title("Diebold-Mariano Statistics: Baseline vs XGBoost")
    axis.set_xlabel("Baseline model")
    axis.set_ylabel("DM statistic (positive favours XGBoost)")
    axis.tick_params(axis="x", rotation=25)
    save_figure(fig, "dm_statistics_bar_chart")

    # -------------------------------------------------
    # P-value Comparison
    # -------------------------------------------------
    fig, axis = plt.subplots(figsize=(10, 5.5))

    colours = [
        "#2ca02c" if value < ALPHA else "#7f7f7f"
        for value in plot_data["p_value"]
    ]

    axis.bar(
        plot_data["baseline_model"],
        plot_data["p_value"],
        color=colours,
        edgecolor="black",
        linewidth=0.5,
    )

    axis.axhline(
        ALPHA,
        color="#d62728",
        linestyle="--",
        linewidth=1.2,
        label="α = 0.05",
    )

    axis.set_title("DM Test p-value Comparison")
    axis.set_xlabel("Baseline model")
    axis.set_ylabel("Two-sided p-value")
    axis.tick_params(axis="x", rotation=25)
    axis.legend(frameon=True)

    save_figure(fig, "p_value_comparison")

    # -------------------------------------------------
    # Absolute Error Distribution
    # -------------------------------------------------
    fig, axis = plt.subplots(figsize=(10, 5.5))

    distribution_frame = pd.DataFrame(error_distributions)

    labels = list(dict.fromkeys(distribution_frame["model"]))

    values = [
        distribution_frame.loc[
            distribution_frame["model"] == label,
            "absolute_error"
        ].to_numpy()
        for label in labels
    ]

    # Compatible with old and new Matplotlib versions
    try:
        axis.boxplot(
            values,
            tick_labels=labels,
            showfliers=False,
        )
    except TypeError:
        axis.boxplot(
            values,
            labels=labels,
            showfliers=False,
        )

    axis.set_title("Absolute Prediction Error Distributions")
    axis.set_xlabel("Model")
    axis.set_ylabel("Absolute Error")
    axis.tick_params(axis="x", rotation=25)

    save_figure(fig, "model_error_distribution")

    # -------------------------------------------------
    # Significance Heatmap
    # -------------------------------------------------
    matrix = (
        dm_test_results["significant_at_0_05"]
        .astype(int)
        .to_numpy()
        .reshape(-1, 1)
    )

    fig, axis = plt.subplots(
        figsize=(5.5, max(3.5, 0.65 * len(plot_data) + 1.8))
    )

    image = axis.imshow(
        matrix,
        cmap=plt.cm.RdYlGn,
        vmin=0,
        vmax=1,
        aspect="auto",
    )

    axis.set_xticks([0], ["XGBoost"])
    axis.set_yticks(
        range(len(dm_test_results)),
        dm_test_results["baseline_model"],
    )

    axis.set_title("Statistical Significance (α = 0.05)")

    for row_index, significant in enumerate(matrix[:, 0]):
        axis.text(
            0,
            row_index,
            "Significant" if significant else "Not significant",
            ha="center",
            va="center",
            fontsize=9,
        )

    fig.colorbar(
        image,
        ax=axis,
        ticks=[0, 1],
        label="Significant",
    )

    save_figure(fig, "significance_heatmap")

else:
    message = (
        "No aligned baseline and XGBoost saved predictions were available. "
        "Empty outputs were created safely."
    )

    placeholder_figure(
        "DM statistics",
        message,
        "dm_statistics_bar_chart",
    )

    placeholder_figure(
        "DM test p-values",
        message,
        "p_value_comparison",
    )

    placeholder_figure(
        "Model error distributions",
        message,
        "model_error_distribution",
    )

    placeholder_figure(
        "Statistical significance heatmap",
        message,
        "significance_heatmap",
    )


if dm_test_results.empty:
    table_markdown = "No valid baseline-versus-XGBoost comparison was available."
    interpretation = "Saved predictions did not contain both XGBoost and at least one aligned baseline series."
    significance = "No statistical-significance decision can be made from the available artifacts."
    conclusion = "Run this cell again after saving compatible baseline and XGBoost prediction series; no existing result was changed."
else:
    report_table = dm_test_results[["comparison", "dm_statistic", "p_value", "significant_at_0_05", "better_model", "mean_error_difference"]].copy()
    report_table["dm_statistic"] = report_table["dm_statistic"].map(lambda value: f"{value:.4f}")
    report_table["p_value"] = report_table["p_value"].map(lambda value: f"{value:.6f}")
    report_table["mean_error_difference"] = report_table["mean_error_difference"].map(lambda value: f"{value:.4f}")
    table_markdown = "| " + " | ".join(report_table.columns) + " |\n"
    table_markdown += "| " + " | ".join(["---"] * len(report_table.columns)) + " |\n"
    for _, report_row in report_table.iterrows():
        table_markdown += "| " + " | ".join(str(value) for value in report_row) + " |\n"
    significant_count = int(dm_test_results["significant_at_0_05"].sum())
    interpretation = "A positive mean squared-error difference means XGBoost has lower average squared loss; a negative value favours the baseline."
    significance = f"{significant_count} of {len(dm_test_results)} comparisons are significant at α = 0.05."
    conclusion = "The DM test results quantify whether observed loss differences versus XGBoost are unlikely under equal predictive accuracy."

models_compared = ", ".join(["XGBoost"] + dm_test_results["baseline_model"].tolist()) if not dm_test_results.empty else "XGBoost (no compatible baseline found)"
report_text = f"""# Week 6 Part 8

## Objective

Assess whether saved baseline-model forecasts differ significantly in accuracy from saved XGBoost forecasts without retraining models or changing predictions.

## Models Compared

{models_compared}

## DM Test Methodology

For each aligned forecast series, prediction errors (`actual - prediction`), absolute errors, and squared errors were calculated. The two-sided Diebold–Mariano statistic tests the mean squared-loss differential, defined as baseline squared error minus XGBoost squared error. Its long-run variance uses a Bartlett-kernel HAC estimator with an automatic `floor(n^(1/3))` lag. P-values use `scipy.stats.norm` when available, otherwise a standard-normal approximation.

## Results Table

{table_markdown}

## Interpretation

{interpretation}

## Statistical Significance

{significance}

## Conclusion

{conclusion}
"""
dm_report_path = DM_OUTPUT_DIR / "dm_report.md"
dm_report_path.write_text(report_text, encoding="utf-8")

expected_outputs = [
    dm_results_path, dm_summary_path, dm_report_path,
    DM_OUTPUT_DIR / "dm_statistics_bar_chart.png", DM_OUTPUT_DIR / "dm_statistics_bar_chart.pdf",
    DM_OUTPUT_DIR / "p_value_comparison.png", DM_OUTPUT_DIR / "p_value_comparison.pdf",
    DM_OUTPUT_DIR / "model_error_distribution.png", DM_OUTPUT_DIR / "model_error_distribution.pdf",
    DM_OUTPUT_DIR / "significance_heatmap.png", DM_OUTPUT_DIR / "significance_heatmap.pdf",
]
for output_path in expected_outputs:
    try:
        if not output_path.exists() or output_path.stat().st_size == 0:
            raise FileNotFoundError(f"Output missing or empty: {output_path}")
        if output_path.suffix == ".csv":
            pd.read_csv(output_path)
        elif output_path.suffix == ".md":
            if "# Week 6 Part 8" not in output_path.read_text(encoding="utf-8"):
                raise ValueError("Required report heading is missing")
        print(f"[VALIDATED] {output_path}")
    except (FileNotFoundError, AttributeError, ValueError, KeyError) as error:
        print(f"[WARNING] Output validation failed for {output_path}: {error}")

print(f"Week 6 Part 8 completed. Outputs: {DM_OUTPUT_DIR}")
