#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
腳本 03：模型訓練、三組消融實驗、Diebold-Mariano 統計檢定與 X69 負對照檢定
輸出產物：
1. outputs/metrics/expanding_window_cv.csv       (2016-2023 擴展窗口交叉驗證結果)
2. outputs/metrics/ablation_results_all.csv      (所有作物 × 市場 × 預測視界之完整評估指標)
3. outputs/metrics/ablation_summary_by_crop_horizon.csv (依作物與預測視界彙整之消融對比表)
4. outputs/metrics/dm_test_results.csv           (Tier 2 vs Tier 1 Diebold-Mariano 統計顯著性檢定)
5. outputs/metrics/model_comparison.csv          (LightGBM vs XGBoost vs CatBoost 架構比較)
6. outputs/metrics/negative_control_check.csv    (X69 進口富士蘋果強制掛載台灣氣象站安慰劑檢定)
7. outputs/models/*.joblib                       (最佳模型權重與分位數回歸模型)
8. data/predictions/test_predictions.parquet     (2024-2025 測試集逐日預測與 80% 預測區間)
"""

import sys
from pathlib import Path
import logging
import yaml
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models.trainer import TimeSeriesTrainer, classify_feature_columns
from src.evaluation.metrics import (
    evaluate_dm_across_predictions,
    run_x69_negative_control_test,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
)
logger = logging.getLogger("03_train_and_evaluate")


def load_project_config(config_path: Path) -> dict:
    if config_path.exists():
        with open(config_path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f) or {}
    return {}


def main() -> None:
    config = load_project_config(PROJECT_ROOT / "configs" / "config.yaml")

    processed_dir = PROJECT_ROOT / "data" / "processed"
    feat_parquet = processed_dir / "features_dataset.parquet"
    feat_csv = processed_dir / "features_dataset.csv"

    if feat_parquet.exists():
        logger.info(f"讀取特徵寬表: {feat_parquet}")
        df = pd.read_parquet(feat_parquet)
    elif feat_csv.exists():
        logger.info(f"讀取特徵寬表: {feat_csv}")
        df = pd.read_csv(feat_csv)
    else:
        raise FileNotFoundError(
            f"找不到特徵寬表 ({feat_parquet} 或 {feat_csv})，請先執行 scripts/02_build_features.py！"
        )

    df["date"] = pd.to_datetime(df["date"])
    df["crop_code"] = df["crop_code"].astype(str)
    df["market_code"] = df["market_code"].astype(str)

    split_cfg = config.get("split", config.get("splits", {}))
    train_start = split_cfg.get("train_start", "2016-01-01")
    train_end = split_cfg.get("train_end", "2022-12-31")
    val_start = split_cfg.get("val_start", "2023-01-01")
    val_end = split_cfg.get("val_end", "2023-12-31")
    test_start = split_cfg.get("test_start", "2024-01-01")
    test_end = split_cfg.get("test_end", "2025-12-31")
    horizons = config.get("horizons", [1, 3, 7, 14])

    feature_cols_map = classify_feature_columns(df)
    logger.info(
        f"特徵分類完成: 價量動態={len(feature_cols_map['price_cols'])} 欄, "
        f"日曆節慶={len(feature_cols_map['calendar_cols'])} 欄, "
        f"產區氣象={len(feature_cols_map['weather_cols'])} 欄"
    )

    trainer = TimeSeriesTrainer(
        train_start=train_start,
        train_end=train_end,
        val_start=val_start,
        val_end=val_end,
        test_start=test_start,
        test_end=test_end,
        horizons=horizons,
        model_types=("lightgbm", "xgboost", "catboost"),
        early_stopping_rounds=50,
    )

    logger.info("步驟 1/4：執行 5-Fold 擴展窗口時間序列交叉驗證 (2016–2023)...")
    cv_df = trainer.run_expanding_window_cv(df, feature_cols_map)

    logger.info("步驟 2/4：執行三組消融實驗 (Tier 0 vs Tier 1 vs Tier 2) 與分位數回歸...")
    results_df, model_comp_df, predictions_df = trainer.run_ablation_experiment(
        df, feature_cols_map, train_quantiles=True
    )

    logger.info("步驟 3/4：執行 Diebold-Mariano (DM) 統計顯著性檢定...")
    dm_df = evaluate_dm_across_predictions(predictions_df)

    logger.info("步驟 4/4：執行 X69 進口富士蘋果負對照安慰劑檢定...")
    neg_ctrl_df = run_x69_negative_control_test(
        df=df,
        feature_cols_map=feature_cols_map,
        domestic_dm_df=dm_df,
        horizons=horizons,
        train_end=train_end,
        val_start=val_start,
        val_end=val_end,
        test_start=test_start,
        test_end=test_end,
    )

    metrics_dir = PROJECT_ROOT / "outputs" / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)

    if not cv_df.empty:
        cv_df.to_csv(metrics_dir / "expanding_window_cv.csv", index=False, encoding="utf-8-sig")

    if not results_df.empty:
        results_df.to_csv(metrics_dir / "ablation_results_all.csv", index=False, encoding="utf-8-sig")
        summary_df = (
            results_df.groupby(["crop_code", "horizon", "tier"], as_index=False)[
                ["MAE", "RMSE", "MAPE", "sMAPE", "R2", "PICP_80", "MPIW_80", "Pinball_Loss"]
            ]
            .mean()
        )
        summary_df.to_csv(
            metrics_dir / "ablation_summary_by_crop_horizon.csv", index=False, encoding="utf-8-sig"
        )

    if not dm_df.empty:
        dm_df.to_csv(metrics_dir / "dm_test_results.csv", index=False, encoding="utf-8-sig")

    if not model_comp_df.empty:
        model_comp_df.to_csv(metrics_dir / "model_comparison.csv", index=False, encoding="utf-8-sig")

    if not neg_ctrl_df.empty:
        neg_ctrl_df.to_csv(metrics_dir / "negative_control_check.csv", index=False, encoding="utf-8-sig")

    models_dir = PROJECT_ROOT / "outputs" / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    for (crop, market, h, tier_tag), wrapper in trainer.trained_models.items():
        wrapper.save(models_dir / f"{crop}_{market}_h{h}_{tier_tag}.joblib")
    for (crop, market, h), q_wrapper in trainer.quantile_models.items():
        q_wrapper.save(models_dir / f"{crop}_{market}_h{h}_QuantileLGB.joblib")

    pred_dir = PROJECT_ROOT / "data" / "predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)
    if not predictions_df.empty:
        predictions_df.to_parquet(pred_dir / "test_predictions.parquet", index=False)
        predictions_df.to_csv(pred_dir / "test_predictions.csv", index=False, encoding="utf-8-sig")

    logger.info("============================================================")
    logger.info("階段 3 模型訓練、消融實驗與統計檢定全部完成！")
    logger.info(f"評估指標輸出目錄: {metrics_dir}")
    logger.info(f"模型權重輸出目錄: {models_dir}")
    logger.info("============================================================")


if __name__ == "__main__":
    main()
