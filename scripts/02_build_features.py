#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
階段 2 執行腳本：領域特徵工程建構（歷史價量＋空間價差＋台灣農曆節慶＋多尺度農業氣象）

使用方式：
    python scripts/02_build_features.py
    python scripts/02_build_features.py --config configs/config.yaml
"""

import argparse
import logging
import sys
from pathlib import Path
from typing import Any, Dict, Tuple
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config_loader import load_config, resolve_path
from src.features.calendar_features import (
    add_calendar_features,
    get_calendar_feature_columns,
)
from src.features.price_features import (
    add_price_features,
    get_price_feature_columns,
)
from src.features.weather_features import (
    add_weather_features,
    get_weather_feature_columns,
)
from src.features.optimizations import add_weather_anomaly_features

logger = logging.getLogger(__name__)


def setup_logging() -> None:
    """設定繁體中文日誌輸出格式。"""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def build_feature_tables(
    config: Dict[str, Any],
    project_root: Path = PROJECT_ROOT,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    讀取階段 1 產出的資料集與氣象寬表，建立雙層級監督式學習特徵寬表：
    1. data/processed/features_dataset.parquet（主特徵寬表：各批發市場個別預測層級）
    2. data/processed/features_national.parquet（全台五大市場交易量加權均價層級）
    """
    market_clean_path = resolve_path(config, "market_clean_parquet", project_root)
    weather_wide_path = resolve_path(config, "weather_wide_parquet", project_root)
    dataset_market_path = resolve_path(config, "dataset_market_parquet", project_root)
    dataset_national_path = resolve_path(config, "dataset_national_parquet", project_root)

    for req_path in [market_clean_path, weather_wide_path, dataset_market_path, dataset_national_path]:
        if not req_path.exists():
            raise FileNotFoundError(
                f"找不到階段 1 產出檔案：{req_path}，請先執行 `python scripts/01_prepare_data.py`。"
            )

    df_market_clean = pd.read_parquet(market_clean_path)
    df_weather_wide = pd.read_parquet(weather_wide_path)
    df_mkt_base = pd.read_parquet(dataset_market_path)
    df_nat_base = pd.read_parquet(dataset_national_path)

    # 1. Level A：各批發市場個別預測特徵寬表
    logger.info("正在建構 Level A（各批發市場個別預測）特徵寬表...")
    df_mkt_feat = add_price_features(
        df=df_mkt_base,
        config=config,
        df_market_reference=df_market_clean,
    )
    df_mkt_feat = add_calendar_features(df_mkt_feat)
    df_mkt_feat = add_weather_features(
        df=df_mkt_feat,
        df_weather_wide=df_weather_wide,
        config=config,
    )
    df_mkt_feat = add_weather_anomaly_features(df_mkt_feat)

    # 2. Level B：全台五大市場交易量加權均價特徵寬表
    logger.info("正在建構 Level B（全台五大市場加權均價）特徵寬表...")
    df_nat_feat = add_price_features(
        df=df_nat_base,
        config=config,
        df_market_reference=df_market_clean,
    )
    df_nat_feat = add_calendar_features(df_nat_feat)
    df_nat_feat = add_weather_features(
        df=df_nat_feat,
        df_weather_wide=df_weather_wide,
        config=config,
    )
    df_nat_feat = add_weather_anomaly_features(df_nat_feat)

    out_features_path = project_root / config["paths"].get(
        "features_dataset_parquet", "data/processed/features_dataset.parquet"
    )
    out_national_features_path = project_root / config["paths"].get(
        "features_national_parquet", "data/processed/features_national.parquet"
    )
    out_features_path.parent.mkdir(parents=True, exist_ok=True)

    df_mkt_feat.to_parquet(out_features_path, index=False)
    df_nat_feat.to_parquet(out_national_features_path, index=False)

    logger.info(
        "已輸出主特徵寬表：%s（%d 筆 x %d 欄）",
        out_features_path,
        len(df_mkt_feat),
        df_mkt_feat.shape[1],
    )
    logger.info(
        "已輸出全台加權特徵寬表：%s（%d 筆 x %d 欄）",
        out_national_features_path,
        len(df_nat_feat),
        df_nat_feat.shape[1],
    )
    return df_mkt_feat, df_nat_feat


def print_feature_summary(
    df_mkt_feat: pd.DataFrame,
    df_nat_feat: pd.DataFrame,
    config: Dict[str, Any],
) -> None:
    """印出特徵工程統計摘要與負對照組隔離驗證結果。"""
    price_cols = get_price_feature_columns(df_mkt_feat)
    cal_cols = get_calendar_feature_columns(df_mkt_feat)
    wx_cols = get_weather_feature_columns(df_mkt_feat)

    print("\n" + "=" * 88)
    print("【階段 2 特徵工程建構摘要 (features_dataset.parquet)】")
    print("=" * 88)
    print(f"Level A 主特徵寬表維度：{df_mkt_feat.shape[0]:,} 筆 x {df_mkt_feat.shape[1]} 欄")
    print(f"Level B 全台加權寬表維度：{df_nat_feat.shape[0]:,} 筆 x {df_nat_feat.shape[1]} 欄")
    print(f"  - 歷史價量與空間價差特徵：{len(price_cols)} 欄")
    print(f"  - 國曆週期與台灣農曆節慶特徵：{len(cal_cols)} 欄")
    print(f"  - 多尺度農業氣象特徵：{len(wx_cols)} 欄")
    print(f"  - 建模特徵總計：{len(price_cols) + len(cal_cols) + len(wx_cols)} 欄")

    rows = []
    for crop_code, grp in df_mkt_feat.groupby("crop_code"):
        wx_cov = float(grp[wx_cols].notna().mean().mean() * 100.0) if wx_cols else 0.0
        rows.append(
            {
                "作物": f"{crop_code}({config['crops'][crop_code]['name']})",
                "樣本數": len(grp),
                "價量特徵非空率": f"{grp[price_cols].notna().mean().mean() * 100:.1f}%",
                "節慶特徵非空率": f"{grp[cal_cols].notna().mean().mean() * 100:.1f}%",
                "氣象特徵非空率": f"{wx_cov:.1f}%",
                "跨季斷檔(>30天)次數": int((grp["is_off_season_reopen"] == 1).sum()),
            }
        )
    print("\n" + pd.DataFrame(rows).to_string(index=False))
    print("\n" + "=" * 88)
    print("階段 2 特徵工程建構完成！建議立即執行 `pytest tests/` 驗證零資料洩漏。")
    print("=" * 88 + "\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="台灣水果批發市場價格氣象預測系統 - 階段 2 特徵工程建構"
    )
    parser.add_argument(
        "--config",
        type=str,
        default=str(PROJECT_ROOT / "configs" / "config.yaml"),
        help="YAML 設定檔路徑（預設：configs/config.yaml）",
    )
    return parser.parse_args()


def main() -> None:
    setup_logging()
    args = parse_args()
    config = load_config(args.config)
    df_mkt_feat, df_nat_feat = build_feature_tables(config=config, project_root=PROJECT_ROOT)
    print_feature_summary(df_mkt_feat, df_nat_feat, config)


if __name__ == "__main__":
    main()
