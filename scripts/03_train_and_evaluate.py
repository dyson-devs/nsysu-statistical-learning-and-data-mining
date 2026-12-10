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
from src.features.optimizations import build_horizon_feature_maps, filter_mango_tail_volume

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

    df = filter_mango_tail_volume(df, train_end=train_end, min_volume_ratio=0.05, target_crop="R1")
    feature_cols_map = classify_feature_columns(df)
    logger.info(
        f"特徵分類完成: 價量動態={len(feature_cols_map['price_cols'])} 欄, "
        f"日曆節慶={len(feature_cols_map['calendar_cols'])} 欄, "
        f"產區氣象={len(feature_cols_map['weather_cols'])} 欄"
    )

    short_feature_cols_map, long_feature_cols_map = build_horizon_feature_maps(
        feature_cols_map, short_horizon_cutoff=3
    )
    logger.info(
        f"視界特徵分流完成: 短期(h<=3)氣象={len(short_feature_cols_map['weather_cols'])} 欄, "
        f"中長期(h>3)氣象(含異常值)={len(long_feature_cols_map['weather_cols'])} 欄"
    )

    short_horizons = [h for h in horizons if h <= 3]
    long_horizons = [h for h in horizons if h > 3]

    cv_parts, res_parts, comp_parts, pred_parts = [], [], [], []
    merged_trained_models = {}
    merged_quantile_models = {}

    for group_name, sub_horizons, sub_fmap in [
        ("短期視界 (h<=3, 價量+節慶主導)", short_horizons, short_feature_cols_map),
        ("中長期視界 (h>3, 完整氣象+異常值)", long_horizons, long_feature_cols_map),
    ]:
        if not sub_horizons:
            continue
        logger.info(f"正在訓練與評估【{group_name}】horizons={sub_horizons}...")
        sub_trainer = TimeSeriesTrainer(
            train_start=train_start,
            train_end=train_end,
            val_start=val_start,
            val_end=val_end,
            test_start=test_start,
            test_end=test_end,
            horizons=sub_horizons,
            model_types=("lightgbm", "xgboost", "catboost"),
            early_stopping_rounds=50,
        )
        sub_cv = sub_trainer.run_expanding_window_cv(df, sub_fmap)
        sub_res, sub_comp, sub_pred = sub_trainer.run_ablation_experiment(
            df, sub_fmap, train_quantiles=True
        )
        if not sub_cv.empty:
            cv_parts.append(sub_cv)
        if not sub_res.empty:
            res_parts.append(sub_res)
        if not sub_comp.empty:
            comp_parts.append(sub_comp)
        if not sub_pred.empty:
            pred_parts.append(sub_pred)
        merged_trained_models.update(sub_trainer.trained_models)
        merged_quantile_models.update(sub_trainer.quantile_models)

    cv_df = pd.concat(cv_parts, ignore_index=True) if cv_parts else pd.DataFrame()
    results_df = pd.concat(res_parts, ignore_index=True) if res_parts else pd.DataFrame()
    model_comp_df = pd.concat(comp_parts, ignore_index=True) if comp_parts else pd.DataFrame()
    predictions_df = pd.concat(pred_parts, ignore_index=True) if pred_parts else pd.DataFrame()

    class _MergedTrainerHolder:
        trained_models = merged_trained_models
        quantile_models = merged_quantile_models

    trainer = _MergedTrainerHolder()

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
