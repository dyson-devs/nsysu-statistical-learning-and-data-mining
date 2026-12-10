#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
腳本 04：SHAP 可解釋性分析、視覺化圖表生成與繁體中文自動化實驗報告 (outputs/REPORT.md)
"""

import sys
from pathlib import Path
from datetime import datetime
import logging
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models.tree_models import TreeRegressorWrapper
from src.models.trainer import classify_feature_columns
from src.evaluation.explainability import compute_shap_analysis
from src.evaluation.plotting import (
    CROP_NAME_MAP,
    plot_ablation_comparison,
    plot_shap_top15,
    plot_weather_lag_contributions,
    plot_forecast_intervals,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
)
logger = logging.getLogger("04_generate_report")


def _df_to_markdown(df: pd.DataFrame, float_fmt: str = ".2f") -> str:
    if df.empty:
        return "_（無可用數據）_\n"
    cols = list(df.columns)
    header = "| " + " | ".join(str(c) for c in cols) + " |"
    sep = "| " + " | ".join("---" for _ in cols) + " |"
    rows = []
    for _, r in df.iterrows():
        cells = []
        for c in cols:
            val = r[c]
            if isinstance(val, float):
                if np.isnan(val):
                    cells.append("N/A")
                else:
                    cells.append(format(val, float_fmt))
            else:
                cells.append(str(val))
        rows.append("| " + " | ".join(cells) + " |")
    return "\n".join([header, sep] + rows) + "\n"


def load_saved_tier2_models(models_dir: Path) -> dict:
    models = {}
    if not models_dir.exists():
        return models
    for p in sorted(models_dir.glob("*_Tier2.joblib")):
        stem = p.stem
        parts = stem.split("_")
        if len(parts) >= 4 and parts[-1] == "Tier2":
            crop = parts[0]
            h_str = parts[-2]
            market = "_".join(parts[1:-2])
            if h_str.startswith("h") and h_str[1:].isdigit():
                h = int(h_str[1:])
                models[(crop, market, h, "Tier2")] = TreeRegressorWrapper.load(p)
    return models


def main() -> None:
    processed_dir = PROJECT_ROOT / "data" / "processed"
    pred_dir = PROJECT_ROOT / "data" / "predictions"
    metrics_dir = PROJECT_ROOT / "outputs" / "metrics"
    models_dir = PROJECT_ROOT / "outputs" / "models"
    figures_dir = PROJECT_ROOT / "outputs" / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    feat_parquet = processed_dir / "features_dataset.parquet"
    feat_csv = processed_dir / "features_dataset.csv"
    df = pd.read_parquet(feat_parquet) if feat_parquet.exists() else pd.read_csv(feat_csv)
    df["date"] = pd.to_datetime(df["date"])
    feature_cols_map = classify_feature_columns(df)

    pred_parquet = pred_dir / "test_predictions.parquet"
    pred_csv = pred_dir / "test_predictions.csv"
    predictions_df = (
        pd.read_parquet(pred_parquet)
        if pred_parquet.exists()
        else (pd.read_csv(pred_csv) if pred_csv.exists() else pd.DataFrame())
    )

    summary_path = metrics_dir / "ablation_summary_by_crop_horizon.csv"
    dm_path = metrics_dir / "dm_test_results.csv"
    neg_path = metrics_dir / "negative_control_check.csv"
    cv_path = metrics_dir / "expanding_window_cv.csv"
    mcomp_path = metrics_dir / "model_comparison.csv"

    summary_df = pd.read_csv(summary_path) if summary_path.exists() else pd.DataFrame()
    dm_df = pd.read_csv(dm_path) if dm_path.exists() else pd.DataFrame()
    neg_df = pd.read_csv(neg_path) if neg_path.exists() else pd.DataFrame()
    cv_df = pd.read_csv(cv_path) if cv_path.exists() else pd.DataFrame()
    mcomp_df = pd.read_csv(mcomp_path) if mcomp_path.exists() else pd.DataFrame()

    logger.info("步驟 1/3：計算最佳樹模型 SHAP Values 與氣象滯後期貢獻...")
    trained_models = load_saved_tier2_models(models_dir)
    shap_imp_df, lag_contrib_df = compute_shap_analysis(
        trained_models=trained_models,
        df=df,
        feature_cols_map=feature_cols_map,
    )
    if not shap_imp_df.empty:
        shap_imp_df.to_csv(metrics_dir / "shap_feature_importance.csv", index=False, encoding="utf-8-sig")
    if not lag_contrib_df.empty:
        lag_contrib_df.to_csv(metrics_dir / "shap_weather_lag_contributions.csv", index=False, encoding="utf-8-sig")

    logger.info("步驟 2/3：生成消融對比圖、SHAP Top-15 圖與 2024–2025 預測區間走勢圖...")
    plot_ablation_comparison(summary_df, dm_df, figures_dir)
    plot_shap_top15(shap_imp_df, figures_dir, target_horizon=7)
    plot_weather_lag_contributions(lag_contrib_df, figures_dir)
    plot_forecast_intervals(predictions_df, df, figures_dir, target_horizon=7)

    logger.info("步驟 3/3：自動撰寫實驗總結報告 outputs/REPORT.md...")
    report_lines = [
        "# 台灣水果批發市場價格氣象預測系統 (2016–2025) — 實驗評估報告",
        "",
        f"- **報告生成時間**：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        "- **研究期間與切分**：訓練集 `2016–2022` (7年) ｜ 驗證集 `2023` (1年，用於 Early Stopping 與 CQR 區間校準) ｜ 盲測集 `2024–2025` (2年 Hold-out Test)",
        "- **領域約束與建模機制**：嚴格基於實際交易日序列計算滯後與多步預測視界 ($h \\in \\{1, 3, 7, 14\\}$)，絕不補造休市日；採用對數報酬率目標 $r_{t+h}=\\ln(y_{t+h}/y_t)$ 解除高價天花板限制，並以驗證集保形校準 (CQR) 輸出 80% 預測區間。",
        "",
        "---",
        "",
        "## 1. 消融實驗總體表現 (Tier 0 vs Tier 1 vs Tier 2)",
        "",
        "本實驗針對五大批發市場（台北一 `109`、台北二 `104`、三重 `241`、台中 `400`、高雄 `800`）的四種國產水果（香蕉 `A1`、珍珠芭樂 `P1`、木瓜 `I1`、愛文芒果 `R1`）與負對照組（進口富士蘋果 `X69`），比較三組模型架構於 **2024–2025 盲測集** 之表現：",
        "- **Tier 0 (Naive 基準)**：持續法 ($\\hat{y}_{t+h} = y_t$) 與去年同期季節基準 (Seasonal Naive)",
        "- **Tier 1 (無氣象模型)**：歷史價量動態 + 國曆週期 + 台灣五大農曆節慶特徵 (`Price + Calendar`)",
        "- **Tier 2 (完整氣象模型)**：Tier 1 特徵 + 產區多尺度農業氣象特徵 (`Price + Calendar + Weather`) + CQR 校準 80% 預測區間",
        "",
    ]

    if not summary_df.empty:
        disp_sum = summary_df.copy()
        disp_sum["作物"] = disp_sum["crop_code"].map(lambda c: CROP_NAME_MAP.get(c, c))
        disp_sum = disp_sum[
            ["作物", "horizon", "tier", "MAE", "RMSE", "MAPE", "sMAPE", "R2", "PICP_80"]
        ].rename(
            columns={
                "horizon": "視界(h)",
                "tier": "模型層級",
                "PICP_80": "80%區間覆蓋率(PICP)",
            }
        )
        report_lines.append("### 1.1 各作物與預測視界平均評估指標表 (2024–2025 Hold-out Test)")
        report_lines.append("")
        report_lines.append(_df_to_markdown(disp_sum, float_fmt=".3f"))

    report_lines.extend([
        "---",
        "",
        "## 2. Diebold-Mariano (DM) 統計顯著性檢定 (Tier 2 vs Tier 1)",
        "",
        "採用 **Diebold-Mariano 檢定**（含 Newey-West HAC 序列相關修正與 Harvey-Leybourne-Newbold 小樣本修正）檢驗 $H_0: E[|e_{\\text{Tier1}}|] = E[|e_{\\text{Tier2}}|]$（正值表示加入氣象後誤差下降）：",
        "",
    ])

    if not dm_df.empty:
        dm_agg = (
            dm_df.groupby(["crop_code", "horizon"], as_index=False)
            .agg(
                市場數=("market_code", "count"),
                Tier1_平均MAE=("tier1_mae", "mean"),
                Tier2_平均MAE=("tier2_mae", "mean"),
                MAE改善率_pct=("mae_improvement_pct", "mean"),
                平均DM統計量=("dm_stat_mae", "mean"),
                顯著市場比例_p05=("significant_p05", lambda s: f"{int(s.sum())}/{len(s)}"),
            )
        )
        dm_agg["作物"] = dm_agg["crop_code"].map(lambda c: CROP_NAME_MAP.get(c, c))
        dm_agg = dm_agg[
            ["作物", "horizon", "市場數", "Tier1_平均MAE", "Tier2_平均MAE", "MAE改善率_pct", "平均DM統計量", "顯著市場比例_p05"]
        ].rename(columns={"horizon": "視界(h)", "MAE改善率_pct": "MAE改善率(%)"})
        report_lines.append(_df_to_markdown(dm_agg, float_fmt=".3f"))

    report_lines.extend([
        "---",
        "",
        "## 3. 負對照組 (`X69` 進口富士蘋果) 安慰劑檢定驗證",
        "",
        "進口富士蘋果 (`X69`) 產地位於國外，理論上不應受台灣本島產區（屏東高樹、高雄旗山、台南左鎮）的逐日氣象波動影響。本實驗強制將台灣南部果樹產區氣象特徵掛載至 `X69` 訓練 Tier 2 安慰劑模型，以排除季節性共線性導致的偽相關：",
        "",
    ])

    if not neg_df.empty:
        neg_agg = (
            neg_df.groupby(["horizon"], as_index=False)
            .agg(
                X69_Tier1_MAE=("tier1_mae", "mean"),
                X69_安慰劑Tier2_MAE=("placebo_tier2_mae", "mean"),
                X69誤差改善率_pct=("x69_mae_improvement_pct", "mean"),
                國產水果平均改善率_pct=("domestic_avg_mae_improvement_pct", "mean"),
                平均DM_p值=("dm_p_value", "mean"),
                檢定通過市場數=("placebo_check_passed", lambda s: f"{int(s.sum())}/{len(s)}"),
            )
            .rename(
                columns={
                    "horizon": "視界(h)",
                    "X69誤差改善率_pct": "X69誤差改善率(%)",
                    "國產水果平均改善率_pct": "國產水果平均改善率(%)",
                }
            )
        )
        report_lines.append(_df_to_markdown(neg_agg, float_fmt=".3f"))

        overall_pass_rate = float(neg_df["placebo_check_passed"].mean()) * 100.0
        mean_x69_imp = float(neg_df["x69_mae_improvement_pct"].mean())
        mean_dom_imp = float(neg_df["domestic_avg_mae_improvement_pct"].mean())
        report_lines.append(
            f"> **負對照檢定摘要**：X69 進口富士蘋果在掛載台灣產區氣象站後，安慰劑無假性顯著通過率為 **{overall_pass_rate:.1f}%**"
            f"（X69 平均 MAE 改善率 `{mean_x69_imp:+.2f}%` vs 國產水果平均改善率 `{mean_dom_imp:+.2f}%`）。"
        )
        report_lines.append("")

    report_lines.extend([
        "---",
        "",
        "## 4. SHAP 可解釋性分析與農業氣象滯後期貢獻拆解",
        "",
    ])

    if not lag_contrib_df.empty:
        lag_agg = (
            lag_contrib_df.groupby(["crop_code"], as_index=False)[
                [
                    "price_domain_share_pct",
                    "calendar_domain_share_pct",
                    "weather_domain_share_pct",
                    "weather_short_1_7d_share_of_weather_pct",
                    "weather_mid_14_30d_share_of_weather_pct",
                    "weather_long_31_90d_share_of_weather_pct",
                ]
            ]
            .mean()
        )
        lag_agg["作物"] = lag_agg["crop_code"].map(lambda c: CROP_NAME_MAP.get(c, c))
        lag_agg = lag_agg[
            [
                "作物",
                "price_domain_share_pct",
                "calendar_domain_share_pct",
                "weather_domain_share_pct",
                "weather_short_1_7d_share_of_weather_pct",
                "weather_mid_14_30d_share_of_weather_pct",
                "weather_long_31_90d_share_of_weather_pct",
            ]
        ].rename(
            columns={
                "price_domain_share_pct": "價量動態貢獻(%)",
                "calendar_domain_share_pct": "日曆節慶貢獻(%)",
                "weather_domain_share_pct": "氣象特徵總貢獻(%)",
                "weather_short_1_7d_share_of_weather_pct": "氣象內部:短期1-7日(%)",
                "weather_mid_14_30d_share_of_weather_pct": "氣象內部:中期14-30日(%)",
                "weather_long_31_90d_share_of_weather_pct": "氣象內部:長期31-180日(%)",
            }
        )
        report_lines.append("### 4.1 各作物特徵領域與氣象滯後時間尺度 SHAP 貢獻佔比")
        report_lines.append("")
        report_lines.append(_df_to_markdown(lag_agg, float_fmt=".2f"))

    if not shap_imp_df.empty:
        top_w = (
            shap_imp_df[shap_imp_df["feature_domain"] == "產區農業氣象特徵"]
            .groupby(["crop_code", "feature", "weather_lag_bucket"], as_index=False)["mean_abs_shap"]
            .mean()
            .sort_values(["crop_code", "mean_abs_shap"], ascending=[True, False])
        )
        top_w_per_crop = top_w.groupby("crop_code").head(5).copy()
        top_w_per_crop["作物"] = top_w_per_crop["crop_code"].map(lambda c: CROP_NAME_MAP.get(c, c))
        top_w_per_crop = top_w_per_crop[["作物", "feature", "weather_lag_bucket", "mean_abs_shap"]].rename(
            columns={"feature": "關鍵氣象特徵", "weather_lag_bucket": "滯後時間尺度", "mean_abs_shap": "平均|SHAP|"}
        )
        report_lines.append("### 4.2 各國產作物 Top-5 最具影響力之產區氣象特徵")
        report_lines.append("")
        report_lines.append(_df_to_markdown(top_w_per_crop, float_fmt=".4f"))

    if not cv_df.empty or not mcomp_df.empty:
        report_lines.extend([
            "---",
            "",
            "## 5. 時間序列擴展窗口交叉驗證 (2016–2023) 與多模型比較",
            "",
        ])
        if not cv_df.empty:
            cv_agg = (
                cv_df.groupby(["val_year", "horizon"], as_index=False)[
                    ["tier1_mae", "tier2_mae", "mae_improvement_pct"]
                ]
                .mean()
                .rename(
                    columns={
                        "val_year": "驗證年份",
                        "horizon": "視界(h)",
                        "tier1_mae": "Tier1_MAE",
                        "tier2_mae": "Tier2_MAE",
                        "mae_improvement_pct": "MAE改善率(%)",
                    }
                )
            )
            report_lines.append("### 5.1 5-Fold Expanding Window CV 逐年驗證表現")
            report_lines.append("")
            report_lines.append(_df_to_markdown(cv_agg, float_fmt=".3f"))

        if not mcomp_df.empty:
            mc_agg = (
                mcomp_df.groupby(["model_type", "horizon"], as_index=False)[
                    ["tier1_test_mae", "tier2_test_mae", "mae_gain_pct"]
                ]
                .mean()
                .rename(
                    columns={
                        "model_type": "樹模型架構",
                        "horizon": "視界(h)",
                        "tier1_test_mae": "Tier1_測試MAE",
                        "tier2_test_mae": "Tier2_測試MAE",
                        "mae_gain_pct": "MAE改善率(%)",
                    }
                )
            )
            report_lines.append("### 5.2 LightGBM vs XGBoost vs CatBoost 測試集表現比較")
            report_lines.append("")
            report_lines.append(_df_to_markdown(mc_agg, float_fmt=".3f"))

    report_lines.extend([
        "---",
        "",
        "## 6. 自動生成視覺化圖表清單 (`outputs/figures/`)",
        "",
        "- `ablation_mae_comparison.png`：各作物於 $h=1, 3, 7, 14$ 交易日之 Tier 0 / Tier 1 / Tier 2 MAE 對比圖",
        "- `ablation_gain_by_horizon.png`：加入產區氣象特徵之誤差改善百分比與 Diebold-Mariano 顯著性標記圖",
        "- `shap_top15_{crop_code}_h7.png`：各國產水果之 SHAP 特徵重要度 Top-15 水平長條圖",
        "- `shap_weather_lag_breakdown.png`：短期 (1–7日)、中期 (14–30日)、長期 (31–180日) 氣象滯後期貢獻佔比拆解圖",
        "- `forecast_interval_{crop_code}_{market}_h7.png`：2024–2025 盲測集實際價格 vs CQR 校準後 80% 預測區間與極端颱風豪雨事件標註走勢圖",
        "",
    ])

    report_path = PROJECT_ROOT / "outputs" / "REPORT.md"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(report_lines), encoding="utf-8")

    logger.info("============================================================")
    logger.info(f"自動化實驗報告與圖表生成完成！報告路徑: {report_path}")
    logger.info("============================================================")


if __name__ == "__main__":
    main()
