#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
階段 1 執行腳本：原始資料清洗、驗證與雙層級資料集建構

使用方式：
    python scripts/01_prepare_data.py
    python scripts/01_prepare_data.py --config configs/config.yaml --no-force-rebuild
"""

import argparse
import logging
import sys
from pathlib import Path
import pandas as pd

# 確保專案根目錄在 sys.path 中，支援從任意工作目錄執行
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config_loader import load_config
from src.data.clean_market import clean_market_data
from src.data.clean_weather import clean_weather_data
from src.data.dataset_builder import build_datasets


def setup_logging() -> None:
    """設定繁體中文日誌輸出格式。"""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def print_market_summary(df_market: pd.DataFrame, config: dict) -> None:
    """印出農糧批發市場清洗後資料摘要（筆數、日期範圍、價格與交易間隔統計）。"""
    print("\n" + "=" * 88)
    print("【1. 農糧批發市場清洗摘要 (market_clean.parquet)】")
    print("=" * 88)
    print(f"總交易紀錄筆數：{len(df_market):,} 筆（嚴格保留實際交易日，無補造休市日）")
    print(
        f"整體日期範圍：{df_market['date'].min().strftime('%Y-%m-%d')} "
        f"至 {df_market['date'].max().strftime('%Y-%m-%d')}"
    )

    rows = []
    for (crop_code, market_code), grp in df_market.groupby(["crop_code", "market_code"]):
        grp = grp.sort_values("date")
        day_diff = grp["date"].diff().dt.days.dropna()
        rows.append(
            {
                "作物": f"{crop_code}({config['crops'][crop_code]['name']})",
                "市場": f"{market_code}({config['markets'][market_code]['name']})",
                "交易日數": len(grp),
                "起始日": grp["date"].min().strftime("%Y-%m-%d"),
                "結束日": grp["date"].max().strftime("%Y-%m-%d"),
                "均價平均(元)": round(float(grp["avg_price"].mean()), 2),
                "均價中位數": round(float(grp["avg_price"].median()), 2),
                "日均量(kg)": round(float(grp["volume_kg"].mean()), 1),
                "間隔中位數(天)": float(day_diff.median()) if len(day_diff) > 0 else 0.0,
                "最大間隔(天)": int(day_diff.max()) if len(day_diff) > 0 else 0,
            }
        )
    summary_df = pd.DataFrame(rows)
    print(summary_df.to_string(index=False))


def print_weather_summary(df_weather_long: pd.DataFrame, config: dict) -> None:
    """印出各產區氣象站清洗後筆數與關鍵欄位缺值率 (%)。"""
    print("\n" + "=" * 88)
    print("【2. 產區氣象站逐日資料清洗摘要 (weather_clean.parquet)】")
    print("=" * 88)
    print(
        f"總站日紀錄數：{len(df_weather_long):,} 筆"
        f"（{df_weather_long['station_id'].nunique()} 測站 x "
        f"{df_weather_long['date'].nunique()} 日曆天）"
    )
    print(
        f"整體日期範圍：{df_weather_long['date'].min().strftime('%Y-%m-%d')} "
        f"至 {df_weather_long['date'].max().strftime('%Y-%m-%d')}"
    )

    key_vars = ["StnPres", "Tx", "TxMaxAbs", "TxMinAbs", "RH", "WS", "WSGust", "Precp", "SunShine"]
    rows = []
    for stn_id, grp in df_weather_long.groupby("station_id"):
        stn_info = config["stations"][stn_id]
        row = {
            "測站": f"{stn_id}({stn_info['name']}-{stn_info['county']})",
            "總日數": len(grp),
        }
        for v in key_vars:
            miss_pct = float(grp[v].isna().mean() * 100.0)
            row[f"{v}缺值%"] = f"{miss_pct:.1f}%"
        rows.append(row)
    summary_df = pd.DataFrame(rows)
    print(summary_df.to_string(index=False))


def print_dataset_summary(
    df_mkt: pd.DataFrame,
    df_nat: pd.DataFrame,
    config: dict,
) -> None:
    """印出雙層級監督式資料集切分筆數、預測目標有效筆數與負對照檢查摘要。"""
    print("\n" + "=" * 88)
    print("【3. 雙層級監督式學習基礎資料集摘要】")
    print("=" * 88)

    for title, df_ds in [
        ("Level A: 各批發市場個別預測資料集 (dataset_market.parquet)", df_mkt),
        ("Level B: 全台五大市場加權均價資料集 (dataset_national.parquet)", df_nat),
    ]:
        print(f"\n--- {title} ---")
        print(f"總筆數：{len(df_ds):,} 筆 | 總欄位數：{df_ds.shape[1]} 欄")
        split_counts = df_ds["split"].value_counts().to_dict()
        print(
            f"資料集切分：Train (2016-2022) = {split_counts.get('train', 0):,} 筆 | "
            f"Val (2023) = {split_counts.get('val', 0):,} 筆 | "
            f"Test (2024-2025) = {split_counts.get('test', 0):,} 筆"
        )

        rows = []
        for crop_code, grp in df_ds.groupby("crop_code"):
            wx_valid_rate = float(grp["wx_mean_Tx"].notna().mean() * 100.0)
            med_h7 = grp["horizon_calendar_days_h7"].median()
            rows.append(
                {
                    "作物": f"{crop_code}({config['crops'][crop_code]['name']})",
                    "總樣本數": len(grp),
                    "h=1有效數": int(grp["y_target_h1"].notna().sum()),
                    "h=3有效數": int(grp["y_target_h3"].notna().sum()),
                    "h=7有效數": int(grp["y_target_h7"].notna().sum()),
                    "h=14有效數": int(grp["y_target_h14"].notna().sum()),
                    "h=7日曆間隔中位數": round(float(med_h7), 1) if pd.notna(med_h7) else "N/A",
                    "產區氣溫覆蓋率": f"{wx_valid_rate:.1f}%",
                }
            )
        print(pd.DataFrame(rows).to_string(index=False))

    print("\n" + "=" * 88)
    print("階段 1 資料清洗與雙層級資料集建構完成！所有領域約束檢查皆已通過。")
    print("=" * 88 + "\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="台灣水果批發市場價格氣象預測系統 - 階段 1 資料清洗與建構"
    )
    parser.add_argument(
        "--config",
        type=str,
        default=str(PROJECT_ROOT / "configs" / "config.yaml"),
        help="YAML 設定檔路徑（預設：configs/config.yaml）",
    )
    parser.add_argument(
        "--no-force-rebuild",
        action="store_true",
        help="若已存在處理後的 parquet 檔則直接讀取，不從 raw data 重新建置",
    )
    return parser.parse_args()


def main() -> None:
    setup_logging()
    args = parse_args()
    force_rebuild = not args.no_force_rebuild

    config = load_config(args.config)
    df_market = clean_market_data(
        config=config,
        project_root=PROJECT_ROOT,
        force_rebuild=force_rebuild,
    )
    df_weather_long, df_weather_wide = clean_weather_data(
        config=config,
        project_root=PROJECT_ROOT,
        force_rebuild=force_rebuild,
    )
    df_mkt_ds, df_nat_ds = build_datasets(
        df_market=df_market,
        df_weather_wide=df_weather_wide,
        config=config,
        project_root=PROJECT_ROOT,
    )

    print_market_summary(df_market, config)
    print_weather_summary(df_weather_long, config)
    print_dataset_summary(df_mkt_ds, df_nat_ds, config)


if __name__ == "__main__":
    main()
