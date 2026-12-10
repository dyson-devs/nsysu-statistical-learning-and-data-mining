# -*- coding: utf-8 -*-
"""評估模組：包含預測指標、Diebold-Mariano 統計檢定、X69 負對照安慰劑檢定、SHAP 解釋性與視覺化繪圖。"""

from src.evaluation.metrics import (
    compute_regression_metrics,
    compute_interval_metrics,
    diebold_mariano_test,
    evaluate_dm_across_predictions,
    run_x69_negative_control_test,
)
from src.evaluation.explainability import (
    categorize_feature_domain,
    categorize_weather_lag_bucket,
    compute_shap_analysis,
)
from src.evaluation.plotting import (
    setup_chinese_font,
    plot_ablation_comparison,
    plot_shap_top15,
    plot_weather_lag_contributions,
    plot_forecast_intervals,
)

__all__ = [
    "compute_regression_metrics",
    "compute_interval_metrics",
    "diebold_mariano_test",
    "evaluate_dm_across_predictions",
    "run_x69_negative_control_test",
    "categorize_feature_domain",
    "categorize_weather_lag_bucket",
    "compute_shap_analysis",
    "setup_chinese_font",
    "plot_ablation_comparison",
    "plot_shap_top15",
    "plot_weather_lag_contributions",
    "plot_forecast_intervals",
]
