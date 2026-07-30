"""Week 6 Part 9: final validation of previously generated project outputs."""

from pathlib import Path

import pandas as pd


def find_project_root() -> Path:
    """Return the folder containing the Week 6 notebook."""
    start = Path.cwd().resolve()
    for candidate in (start, *start.parents):
        if (candidate / "week6_policy_analysis.ipynb").exists():
            return candidate
        matches = list(candidate.glob("*/week6_policy_analysis.ipynb"))
        if matches:
            return matches[0].parent.resolve()
    return start


PROJECT_ROOT = find_project_root()
VALIDATION_DIR = PROJECT_ROOT / "results" / "week6_policy" / "final_validation"
VALIDATION_DIR.mkdir(parents=True, exist_ok=True)

# (relative path, expected Markdown title).  These are existing outputs only.
REQUIRED_FILES = [
    ("models/xgboost_best.pkl", None),
    ("models/lstm_best.pth", None),
    ("models/tft_best.ckpt", None),
    ("models/stacking_meta.pkl", None),
    ("results/week3_baselines.csv", None),
    ("results/week4_model_comparison.csv", None),
    ("results/ensemble_metrics.csv", None),
    ("results/predictions/week4_ensemble_predictions.csv", None),
    ("results/predictions/ensemble_predictions.csv", None),
    ("results/week5_xai/week5_summary.csv", None),
    ("results/week5_xai/week5_completion_report.md", "# Week 5 XAI Completion Report"),
    ("results/week5_xai/shap/shap_summary_plot.png", None),
    ("results/week5_xai/shap/shap_beeswarm_plot.png", None),
    ("results/week5_xai/shap/shap_global_feature_importance_bar.png", None),
    ("results/week5_xai/shap/shap_waterfall_representative_prediction.png", None),
    ("results/week5_xai/lime/lime_summary.csv", None),
    ("results/week5_xai/integrated_gradients/integrated_gradients_summary.csv", None),
    ("results/week5_xai/temporal/temporal_drift_summary.csv", None),
    ("results/week5_xai/svs/svs_summary.csv", None),
    ("results/week6_policy/policy_mapping/policy_feature_mapping.csv", None),
    ("results/week6_policy/policy_mapping/policy_summary.csv", None),
    ("results/week6_policy/policy_mapping/top20_policy_features.csv", None),
    ("results/week6_policy/policy_mapping/policy_feature_importance_bar.png", None),
    ("results/week6_policy/policy_mapping/policy_category_heatmap.png", None),
    ("results/week6_policy/policy_mapping/policy_recommendations.md", "# Policy Mapping Recommendations"),
    ("results/week6_policy/scenario_analysis/baseline_predictions.csv", None),
    ("results/week6_policy/scenario_analysis/scenario_predictions.csv", None),
    ("results/week6_policy/scenario_analysis/scenario_summary.csv", None),
    ("results/week6_policy/scenario_analysis/scenario_statistics.csv", None),
    ("results/week6_policy/scenario_analysis/scenario_comparison_heatmap.png", None),
    ("results/week6_policy/scenario_analysis/baseline_vs_scenario_forecast_comparison.png", None),
    ("results/week6_policy/scenario_analysis/scenario_analysis_report.md", "# Scenario Analysis Report"),
    ("results/week6_policy/actionability/policy_actionability_scores.csv", None),
    ("results/week6_policy/actionability/expert_scores.csv", None),
    ("results/week6_policy/actionability/plots/policy_actionability_bar_chart.png", None),
    ("results/week6_policy/actionability/plots/expert_agreement_heatmap.png", None),
    ("results/week6_policy/actionability/actionability_report.md", "# Week 6 Part 4: Policy Actionability Score"),
    ("results/week6_policy/cross_regional_validation/cross_regional_validation.csv", None),
    ("results/week6_policy/cross_regional_validation/prediction_vs_actual_india.png", None),
    ("results/week6_policy/cross_regional_validation/prediction_vs_actual_europe.png", None),
    ("results/week6_policy/cross_regional_validation/regional_performance_comparison.png", None),
    ("results/week6_policy/cross_regional_validation/cross_regional_validation.md", "# Week 6 Part 5: Cross-Regional Validation"),
    ("results/week6_policy/ablation_study/ablation_results.csv", None),
    ("results/week6_policy/ablation_study/ablation_summary.csv", None),
    ("results/week6_policy/ablation_study/accuracy_drop_by_feature_group.png", None),
    ("results/week6_policy/ablation_study/feature_group_importance_ranking.png", None),
    ("results/week6_policy/ablation_study/ablation_report.md", "# Week 6 Part 6: Ablation Study"),
    ("results/week6_policy/statistical_tests/dm_test_results.csv", None),
    ("results/week6_policy/statistical_tests/dm_summary.csv", None),
    ("results/week6_policy/statistical_tests/dm_statistics_bar_chart.png", None),
    ("results/week6_policy/statistical_tests/significance_heatmap.png", None),
    ("results/week6_policy/statistical_tests/p_value_comparison.png", None),
    ("results/week6_policy/statistical_tests/dm_report.md", "# Week 6 Part 8"),
    ("results/week6_policy/final_summary/week6_master_summary.csv", None),
    ("results/week6_policy/final_summary/week6_completion_report.csv", None),
    ("results/week6_policy/final_summary/week6_completion_status.png", None),
    ("results/week6_policy/final_summary/week6_final_report.md", "# Week 6 Final Summary"),
]


def validate_file(relative_path: str, expected_title: str | None) -> dict:
    """Validate one saved output without changing the source artifact."""
    path = PROJECT_ROOT / relative_path
    result = {"File": relative_path, "Status": "Validated", "Size (KB)": 0.0, "Validation": "PASS"}
    try:
        if not path.exists() or not path.is_file():
            result.update(Status="File is missing", Validation="FAILED")
            return result

        size = path.stat().st_size
        result["Size (KB)"] = round(size / 1024, 2)
        if size == 0:
            result.update(Status="File is empty", Validation="FAILED")
            return result

        if path.suffix.lower() == ".csv":
            try:
                pd.read_csv(path)
                result["Status"] = "CSV successfully read"
            except Exception as error:
                result.update(Status=f"CSV unreadable: {type(error).__name__}", Validation="FAILED")
        elif path.suffix.lower() == ".md":
            try:
                content = path.read_text(encoding="utf-8")
                if expected_title and expected_title not in content:
                    result.update(Status="Expected Markdown title not found", Validation="FAILED")
                else:
                    result["Status"] = "Markdown title validated"
            except Exception as error:
                result.update(Status=f"Markdown unreadable: {type(error).__name__}", Validation="FAILED")
        elif path.suffix.lower() in {".png", ".jpg", ".jpeg", ".gif", ".bmp", ".tiff"}:
            result["Status"] = "Image exists and is non-empty"
        else:
            result["Status"] = "File exists and is non-empty"
    except Exception as error:
        result.update(Status=f"Validation error: {type(error).__name__}", Validation="FAILED")
    return result


results = []
for relative_path, expected_title in REQUIRED_FILES:
    record = validate_file(relative_path, expected_title)
    results.append(record)
    print(f"[{record['Validation']}] {Path(relative_path).name}")

summary = pd.DataFrame(results, columns=["File", "Status", "Size (KB)", "Validation"])
summary.to_csv(VALIDATION_DIR / "validation_summary.csv", index=False)

missing = summary.loc[summary["Status"] == "File is missing", "File"].tolist()
warnings = summary.loc[summary["Validation"] != "PASS", ["File", "Status"]].values.tolist()
overall_result = "PASS" if not warnings else "WARNING"

report = [
    "# Week 6 Part 9", "", "## Objective", "",
    "Perform final validation of existing project outputs without retraining models or overwriting prediction files.",
    "", "## Files Validated", "", f"- Total files checked: {len(summary)}",
    f"- Passed: {(summary['Validation'] == 'PASS').sum()}",
    f"- Failed: {(summary['Validation'] == 'FAILED').sum()}", "", "## Validation Summary", "",
    "| Validation | Count |", "|---|---:|",
    f"| PASS | {(summary['Validation'] == 'PASS').sum()} |",
    f"| WARNING | {(summary['Validation'] == 'WARNING').sum()} |",
    f"| FAILED | {(summary['Validation'] == 'FAILED').sum()} |", "", "## Missing Files", "",
]
report.extend([f"- `{item}`" for item in missing] or ["- No required files are missing."])
report.extend(["", "## Warnings", ""])
report.extend([f"- `{path}`: {status}" for path, status in warnings] or ["- No validation warnings were found."])
report.extend(["", "## Overall Result", "", f"**{overall_result}**", ""])
(VALIDATION_DIR / "validation_report.md").write_text("\n".join(report), encoding="utf-8")

print("\n========================================")
print("Week 6 Part 9 completed successfully.")
print("Project validation finished.")
print("========================================")
