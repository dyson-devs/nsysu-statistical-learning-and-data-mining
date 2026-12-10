# -*- coding: utf-8 -*-
"""
資料清洗與管線領域約束單元測試 (test_data_pipeline.py)

驗證項目：
1. 民國年日期轉換（105.01.01 -> 2016-01-01, 114.12.31 -> 2025-12-31, 閏年 105.02.29）。
2. 交易量加權均價計算與「嚴禁補造週一/國定假日休市日」約束。
3. 氣象微量雨 'T' -> 0.0、特殊缺值符號 -> NaN、物理極值過濾 -> NaN。
4. 作物產區測站映射與負對照組 X69（進口富士蘋果）完全不配對台灣產區氣象站。
"""

import numpy as np
import pandas as pd
import pytest

from src.config_loader import load_config
from src.data.clean_market import clean_market_records, roc_to_gregorian
from src.data.clean_weather import clean_single_weather_series
from src.data.dataset_builder import add_trading_day_targets, attach_crop_weather


@pytest.fixture(scope="module")
def config():
    return load_config()


def test_roc_to_gregorian():
    """驗證民國年字串轉西元日期。"""
    assert roc_to_gregorian("105.01.01") == pd.Timestamp("2016-01-01")
    assert roc_to_gregorian("105.02.29") == pd.Timestamp("2016-02-29")
    assert roc_to_gregorian("114/12/31") == pd.Timestamp("2025-12-31")
    assert roc_to_gregorian("1121015") == pd.Timestamp("2023-10-15")
    assert pd.isna(roc_to_gregorian("invalid_date"))
    assert pd.isna(roc_to_gregorian(None))


def test_weighted_average_price_and_no_fake_holidays(config):
    """驗證同日多筆紀錄之交易量加權均價計算，以及嚴格保留休市日缺口（不補造週一紀錄）。"""
    raw_df = pd.DataFrame(
        [
            {
                "交易日期": "105.01.02",
                "種類代碼": "N05",
                "作物代號": "A1",
                "作物名稱": "香蕉",
                "市場代號": "104",
                "市場名稱": "台北二",
                "上價": 60.0,
                "中價": 50.0,
                "下價": 40.0,
                "平均價": 50.0,
                "交易量": 100.0,
            },
            {
                "交易日期": "105.01.02",
                "種類代碼": "N05",
                "作物代號": "A1",
                "作物名稱": "香蕉",
                "市場代號": "104",
                "市場名稱": "台北二",
                "上價": 90.0,
                "中價": 80.0,
                "下價": 70.0,
                "平均價": 80.0,
                "交易量": 300.0,
            },
            {
                "交易日期": "105.01.03",
                "種類代碼": "N05",
                "作物代號": "A1",
                "作物名稱": "香蕉",
                "市場代號": "104",
                "市場名稱": "台北二",
                "上價": 70.0,
                "中價": 60.0,
                "下價": 50.0,
                "平均價": 60.0,
                "交易量": 200.0,
            },
            {
                "交易日期": "105.01.05",
                "種類代碼": "N05",
                "作物代號": "A1",
                "作物名稱": "香蕉",
                "市場代號": "104",
                "市場名稱": "台北二",
                "上價": 75.0,
                "中價": 65.0,
                "下價": 55.0,
                "平均價": 65.0,
                "交易量": 250.0,
            },
            {
                "交易日期": "105.01.06",
                "種類代碼": "N05",
                "作物代號": "A1",
                "作物名稱": "香蕉",
                "市場代號": "104",
                "市場名稱": "台北二",
                "上價": 0.0,
                "中價": 0.0,
                "下價": 0.0,
                "平均價": 0.0,
                "交易量": 0.0,
            },
        ]
    )

    cleaned = clean_market_records(raw_df, config)
    assert len(cleaned) == 3
    assert pd.Timestamp("2016-01-04") not in set(cleaned["date"])

    # 驗證加權均價: (50*100 + 80*300) / (100 + 300) = 29000 / 400 = 72.5
    day1 = cleaned.loc[cleaned["date"] == pd.Timestamp("2016-01-02")].iloc[0]
    assert np.isclose(day1["avg_price"], 72.5)
    assert np.isclose(day1["volume_kg"], 400.0)

    # 驗證實際交易日目標平移與間隔天數
    ds = add_trading_day_targets(
        df=cleaned,
        group_cols=["crop_code", "market_code"],
        price_col="avg_price",
        horizons=[1, 3, 7, 14],
    )
    tue_row = ds.loc[ds["date"] == pd.Timestamp("2016-01-05")].iloc[0]
    assert np.isclose(tue_row["days_since_prev_trade"], 2.0)

    sun_row = ds.loc[ds["date"] == pd.Timestamp("2016-01-03")].iloc[0]
    assert np.isclose(sun_row["y_target_h1"], 65.0)
    assert np.isclose(sun_row["horizon_calendar_days_h1"], 2.0)


def test_weather_cleaning_tokens_and_bounds(config):
    """驗證氣象微量雨 'T' 轉 0.0、特殊符號轉 NaN 與物理極值過濾。"""
    wx_cfg = config["weather_cleaning"]
    trace_tokens = set(wx_cfg["trace_rain_tokens"])
    missing_tokens = set(wx_cfg["missing_tokens"])

    precp_raw = pd.Series(["T", "t", "0.5", "X", "...", "--", "/", "", "-5.0", "120.4"])
    precp_clean = clean_single_weather_series(
        precp_raw, "Precp", wx_cfg["physical_bounds"]["Precp"], trace_tokens, missing_tokens
    )
    assert precp_clean.iloc[0] == 0.0
    assert precp_clean.iloc[1] == 0.0
    assert np.isclose(precp_clean.iloc[2], 0.5)
    assert precp_clean.iloc[3:9].isna().all()
    assert np.isclose(precp_clean.iloc[9], 120.4)

    tx_raw = pd.Series(["25.3", "-25.0", "55.0", "X", "18.0"])
    tx_clean = clean_single_weather_series(
        tx_raw, "Tx", wx_cfg["physical_bounds"]["Tx"], trace_tokens, missing_tokens
    )
    assert np.isclose(tx_clean.iloc[0], 25.3)
    assert pd.isna(tx_clean.iloc[1])
    assert pd.isna(tx_clean.iloc[2])
    assert pd.isna(tx_clean.iloc[3])
    assert np.isclose(tx_clean.iloc[4], 18.0)


def test_crop_station_mapping_and_negative_control_x69(config):
    """驗證產區測站映射與負對照組 X69（進口富士蘋果）完全不配對台灣產區氣象站。"""
    dates = pd.to_datetime(["2016-01-02", "2016-01-03"])
    df_mkt = pd.DataFrame(
        [
            {"date": dates[0], "crop_code": "R1", "market_code": "104", "avg_price": 80.0, "volume_kg": 500.0},
            {"date": dates[1], "crop_code": "R1", "market_code": "104", "avg_price": 85.0, "volume_kg": 600.0},
            {"date": dates[0], "crop_code": "X69", "market_code": "104", "avg_price": 110.0, "volume_kg": 400.0},
            {"date": dates[1], "crop_code": "X69", "market_code": "104", "avg_price": 112.0, "volume_kg": 450.0},
        ]
    )

    wx_wide = pd.DataFrame({"date": dates})
    for stn in config["stations"].keys():
        for var in config["weather_cleaning"]["target_columns"]:
            wx_wide[f"{stn}_{var}"] = np.nan
    wx_wide["C0X200_Tx"] = [22.0, 24.0]
    wx_wide["C0R470_Tx"] = [26.0, 28.0]

    attached = attach_crop_weather(df_mkt, wx_wide, config)

    # 愛文芒果 R1 僅配對 C0X200 (左鎮)，不應吃到 C0R470 的 26.0/28.0
    r1_rows = attached[attached["crop_code"] == "R1"].sort_values("date")
    assert np.allclose(r1_rows["wx_mean_Tx"].to_numpy(), [22.0, 24.0])

    # 進口富士蘋果 X69 嚴格無配對台灣氣象站，所有氣象特徵必須為 NaN
    x69_rows = attached[attached["crop_code"] == "X69"]
    wx_cols = [
        c
        for c in attached.columns
        if c.startswith("wx_mean_") or c.startswith("wx_max_") or c.startswith("wx_min_")
    ]
    assert x69_rows[wx_cols].isna().all().all()
    assert (x69_rows["wx_station_avail_count"] == 0).all()
