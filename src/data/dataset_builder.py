# -*- coding: utf-8 -*-
"""
監督式學習雙層級資料集建構模組 (Dataset Builder)

核心領域規則：
1. 嚴禁補造休市日：所有預測視界 h in [1, 3, 7, 14] 皆沿著「實際交易日序列」向後平移 shift(-h)，
   並同步記錄實際經過的日曆天數 horizon_calendar_days_h{h} 與距前一交易日天數 days_since_prev_trade。
2. 建構雙層級資料集：
   - Level A (dataset_market.parquet): 各批發市場個別預測 (date, crop_code, market_code)
   - Level B (dataset_national.parquet): 全台五大市場交易量加權均價預測 (date, crop_code)
3. 負對照組 (X69 進口富士蘋果) 嚴格不配對台灣產區氣象站，其所有產區氣象特徵皆設為 NaN。
"""

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np
import pandas as pd

from src.config_loader import get_project_root, resolve_path

logger = logging.getLogger(__name__)


def assign_time_splits(dates: pd.Series, config: Dict[str, Any]) -> pd.Series:
    """依設定檔嚴格時間邊界切分 train / val / test（嚴禁隨機抽樣）。"""
    splits = config["splits"]
    train_start = pd.Timestamp(splits["train"]["start"])
    train_end = pd.Timestamp(splits["train"]["end"])
    val_start = pd.Timestamp(splits["val"]["start"])
    val_end = pd.Timestamp(splits["val"]["end"])
    test_start = pd.Timestamp(splits["test"]["start"])
    test_end = pd.Timestamp(splits["test"]["end"])

    split_labels = pd.Series("unassigned", index=dates.index, dtype="object")
    split_labels[(dates >= train_start) & (dates <= train_end)] = "train"
    split_labels[(dates >= val_start) & (dates <= val_end)] = "val"
    split_labels[(dates >= test_start) & (dates <= test_end)] = "test"
    return split_labels


def add_trading_day_targets(
    df: pd.DataFrame,
    group_cols: List[str],
    price_col: str,
    horizons: List[int],
) -> pd.DataFrame:
    """
    沿著「實際交易日序列」計算：
    - days_since_prev_trade: 距離上一個實際交易日的日曆天數（捕捉休市與季節斷檔）
    - y_target_h{h}: 未來第 h 個實際交易日的平均價
    - target_date_h{h}: 未來第 h 個實際交易日的日期
    - horizon_calendar_days_h{h}: 未來第 h 個實際交易日與當日的實際日曆天數差
    - y_return_h{h}: 未來第 h 個實際交易日相對於當日的價格報酬率
    """
    out = df.sort_values(group_cols + ["date"]).reset_index(drop=True).copy()
    grouped = out.groupby(group_cols, sort=False)

    out["days_since_prev_trade"] = grouped["date"].diff().dt.days

    for h in horizons:
        target_price = grouped[price_col].shift(-h)
        target_date = grouped["date"].shift(-h)
        cal_days = (target_date - out["date"]).dt.days

        out[f"y_target_h{h}"] = target_price
        out[f"target_date_h{h}"] = target_date
        out[f"horizon_calendar_days_h{h}"] = cal_days
        out[f"y_return_h{h}"] = (target_price - out[price_col]) / out[price_col]

    return out


def build_national_weighted_market(df_market: pd.DataFrame) -> pd.DataFrame:
    """
    從已清洗的各市場交易資料彙整「全台五大市場交易量加權均價」時間序列 (date, crop_code)。
    僅在該作物於當日至少有一個批發市場開市交易時產生紀錄，絕不補造休市日。
    """
    price_cols = ["upper_price", "middle_price", "lower_price", "avg_price"]
    group_keys = ["date", "crop_code"]

    base = (
        df_market.groupby(group_keys, as_index=False, sort=True)
        .agg(
            crop_name=("crop_name", "first"),
            volume_kg=("volume_kg", "sum"),
            active_market_count=("market_code", "nunique"),
        )
    )

    work = df_market[group_keys + price_cols + ["volume_kg"]].copy()
    valid_vol = work["volume_kg"].where(work["volume_kg"] > 0, np.nan)

    for col in price_cols:
        valid_mask = work[col].notna() & valid_vol.notna()
        tmp = pd.DataFrame(
            {
                "date": work["date"],
                "crop_code": work["crop_code"],
                "w_price": work[col].where(valid_mask, 0.0) * valid_vol.where(valid_mask, 0.0),
                "w_vol": valid_vol.where(valid_mask, 0.0),
                "raw_price": work[col],
            }
        )
        grp = tmp.groupby(group_keys, as_index=False, sort=True).agg(
            sum_w_price=("w_price", "sum"),
            sum_w_vol=("w_vol", "sum"),
            fallback_mean=("raw_price", "mean"),
        )
        base[col] = np.where(
            grp["sum_w_vol"] > 0,
            grp["sum_w_price"] / grp["sum_w_vol"],
            grp["fallback_mean"],
        )

    ordered_cols = [
        "date",
        "crop_code",
        "crop_name",
        "upper_price",
        "middle_price",
        "lower_price",
        "avg_price",
        "volume_kg",
        "active_market_count",
    ]
    return base[ordered_cols].sort_values(["crop_code", "date"]).reset_index(drop=True)


def attach_crop_weather(
    df: pd.DataFrame,
    df_weather_wide: pd.DataFrame,
    config: Dict[str, Any],
) -> pd.DataFrame:
    """
    依作物專屬產區測站映射 (crop_stations) 對齊交易日 t 的產區氣象觀測值：
    - 對國產水果 (A1, P1, I1, R1)：計算當日配對測站之跨站平均 (wx_mean_*)、
      跨站最大值 (wx_max_*)、跨站最小值 (wx_min_*) 與有效測站數 (wx_station_avail_count)，
      並保留配對測站個別觀測欄位 ({stn}_{var})。
    - 對負對照組 (X69 進口富士蘋果)：crop_stations['X69'] == []，嚴格將所有產區氣象特徵設為 NaN。
    """
    target_vars: List[str] = config["weather_cleaning"]["target_columns"]
    all_stations: List[str] = list(config["stations"].keys())
    crop_stations_map: Dict[str, List[str]] = config["crop_stations"]

    wx_indexed = df_weather_wide.set_index("date")
    all_stn_cols = [f"{stn}_{var}" for stn in all_stations for var in target_vars]

    crop_frames: List[pd.DataFrame] = []
    for crop_code, df_crop in df.groupby("crop_code", sort=False):
        part = df_crop.copy()
        assigned_stns = crop_stations_map.get(crop_code, [])

        # 初始化所有測站原始欄位為 NaN
        for col in all_stn_cols:
            part[col] = np.nan

        if len(assigned_stns) == 0:
            # 負對照組 X69：嚴格不配對台灣產區氣象站
            part["wx_station_avail_count"] = 0
            for var in target_vars:
                part[f"wx_mean_{var}"] = np.nan
                part[f"wx_max_{var}"] = np.nan
                part[f"wx_min_{var}"] = np.nan
        else:
            aligned_wx = wx_indexed.reindex(part["date"])
            # 僅填入該作物所屬產區測站的觀測欄位
            for stn in assigned_stns:
                for var in target_vars:
                    col_name = f"{stn}_{var}"
                    if col_name in aligned_wx.columns:
                        part[col_name] = aligned_wx[col_name].to_numpy()

            # 計算當日配對產區測站之跨站摘要統計（skipna=True；若所有配對站皆缺測則保留 NaN）
            tx_cols = [f"{stn}_Tx" for stn in assigned_stns if f"{stn}_Tx" in aligned_wx.columns]
            if tx_cols:
                part["wx_station_avail_count"] = (
                    aligned_wx[tx_cols].notna().sum(axis=1).to_numpy()
                )
            else:
                part["wx_station_avail_count"] = 0

            for var in target_vars:
                var_cols = [
                    f"{stn}_{var}" for stn in assigned_stns if f"{stn}_{var}" in aligned_wx.columns
                ]
                sub_mat = aligned_wx[var_cols]
                part[f"wx_mean_{var}"] = sub_mat.mean(axis=1, skipna=True).to_numpy()
                part[f"wx_max_{var}"] = sub_mat.max(axis=1, skipna=True).to_numpy()
                part[f"wx_min_{var}"] = sub_mat.min(axis=1, skipna=True).to_numpy()

        crop_frames.append(part)

    result = pd.concat(crop_frames, ignore_index=True)
    sort_cols = (
        ["crop_code", "market_code", "date"]
        if "market_code" in result.columns
        else ["crop_code", "date"]
    )
    return result.sort_values(sort_cols).reset_index(drop=True)


def build_datasets(
    df_market: pd.DataFrame,
    df_weather_wide: pd.DataFrame,
    config: Dict[str, Any],
    project_root: Optional[Union[str, Path]] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    建構並儲存雙層級監督式學習基礎資料集：
    1. dataset_market.parquet: 各市場個別預測層級 (date, crop_code, market_code)
    2. dataset_national.parquet: 全台五大市場加權均價層級 (date, crop_code)
    """
    root = Path(project_root) if project_root is not None else get_project_root()
    out_market_ds = resolve_path(config, "dataset_market_parquet", root)
    out_national_ds = resolve_path(config, "dataset_national_parquet", root)
    out_market_ds.parent.mkdir(parents=True, exist_ok=True)

    horizons: List[int] = list(config["forecast"]["horizons"])

    # Level A: 各市場個別預測資料集
    df_mkt = add_trading_day_targets(
        df=df_market,
        group_cols=["crop_code", "market_code"],
        price_col="avg_price",
        horizons=horizons,
    )
    df_mkt["split"] = assign_time_splits(df_mkt["date"], config)
    df_mkt = attach_crop_weather(df_mkt, df_weather_wide, config)

    # Level B: 全台五大市場交易量加權均價資料集
    df_nat_base = build_national_weighted_market(df_market)
    df_nat = add_trading_day_targets(
        df=df_nat_base,
        group_cols=["crop_code"],
        price_col="avg_price",
        horizons=horizons,
    )
    df_nat["split"] = assign_time_splits(df_nat["date"], config)
    df_nat = attach_crop_weather(df_nat, df_weather_wide, config)

    # 驗證負對照組 X69 在兩層級資料集中皆無任何非空氣象特徵
    wx_cols = [
        c
        for c in df_mkt.columns
        if c.startswith("wx_mean_") or c.startswith("wx_max_") or c.startswith("wx_min_")
    ]
    x69_non_null_mkt = int(df_mkt.loc[df_mkt["crop_code"] == "X69", wx_cols].notna().sum().sum())
    x69_non_null_nat = int(df_nat.loc[df_nat["crop_code"] == "X69", wx_cols].notna().sum().sum())
    if x69_non_null_mkt != 0 or x69_non_null_nat != 0:
        raise AssertionError("負對照組 X69 出現非空產區氣象特徵，違反領域隔離規則！")

    df_mkt.to_parquet(out_market_ds, index=False)
    df_nat.to_parquet(out_national_ds, index=False)
    logger.info(
        "已建構雙層級基礎資料集：各市場層級 %s（%d 筆）、全台加權層級 %s（%d 筆）",
        out_market_ds,
        len(df_mkt),
        out_national_ds,
        len(df_nat),
    )
    return df_mkt, df_nat
