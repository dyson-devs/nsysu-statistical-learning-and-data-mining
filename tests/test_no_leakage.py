# -*- coding: utf-8 -*-
"""
嚴格零未來資訊洩漏與特徵白名單單元測試 (test_no_leakage.py)

核心驗證邏輯：
1. 完整模擬階段 1 目標建構 (`add_trading_day_targets` + `attach_crop_weather`) 與階段 2 特徵工程，
   驗證 `classify_feature_columns()` 嚴格排除 `y_target_h*`、`y_return_h*`、`target_date_h*`、
   `horizon_calendar_days_h*` 及所有原始測站欄位（如 `C0R470_Tx`、`C0R470_StnPres`）。
2. 選取測試集日期 t，對所有 > t（包含 t+1 及之後所有交易日與日曆日）的價格、交易量
   以及產區氣象觀測數值進行劇烈竄改後，重新執行完整特徵工程管線。
   斷言日期 <= t 的所有特徵欄位（含新增之 91–180 日長期氣象特徵）必須 100% 完全不變！
"""

import numpy as np
import pandas as pd
import pytest

from src.config_loader import load_config
from src.data.dataset_builder import add_trading_day_targets, attach_crop_weather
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
from src.models.trainer import classify_feature_columns


@pytest.fixture(scope="module")
def config():
    return load_config()


def _build_synthetic_panel(config):
    """建立橫跨多作物（含季節性 R1 與負對照 X69）、多市場（104, 109, 400, 800）與連續 240 天氣象之測試資料。"""
    rng = np.random.default_rng(2026)
    all_calendar_days = pd.date_range("2024-03-01", periods=240, freq="D")
    trading_days = all_calendar_days[all_calendar_days.dayofweek != 0]

    market_rows = []
    for crop_code in ["A1", "R1", "X69"]:
        for mkt_code in ["104", "109", "400", "800"]:
            for idx, dt in enumerate(trading_days):
                if crop_code == "R1" and (
                    pd.Timestamp("2024-07-01") <= dt <= pd.Timestamp("2024-08-10")
                ):
                    continue
                base_p = 45.0 + 10.0 * np.sin(idx / 7.0) + float(rng.normal(0, 2.0))
                if mkt_code in ["104", "109"]:
                    base_p += 6.0
                vol = 1000.0 + 200.0 * np.cos(idx / 5.0) + float(rng.uniform(50, 300))
                market_rows.append(
                    {
                        "date": dt,
                        "crop_code": crop_code,
                        "market_code": mkt_code,
                        "upper_price": round(base_p * 1.2, 2),
                        "middle_price": round(base_p, 2),
                        "lower_price": round(base_p * 0.8, 2),
                        "avg_price": round(base_p, 2),
                        "volume_kg": round(vol, 1),
                    }
                )

    df_mkt = pd.DataFrame(market_rows)

    wx_data = {"date": all_calendar_days}
    for stn in config["stations"].keys():
        wx_data[f"{stn}_StnPres"] = rng.uniform(1002.0, 1018.0, size=len(all_calendar_days))
        wx_data[f"{stn}_Tx"] = rng.uniform(22.0, 32.0, size=len(all_calendar_days))
        wx_data[f"{stn}_TxMaxAbs"] = wx_data[f"{stn}_Tx"] + rng.uniform(
            2.0, 6.0, size=len(all_calendar_days)
        )
        wx_data[f"{stn}_TxMinAbs"] = wx_data[f"{stn}_Tx"] - rng.uniform(
            2.0, 5.0, size=len(all_calendar_days)
        )
        wx_data[f"{stn}_RH"] = rng.uniform(65.0, 95.0, size=len(all_calendar_days))
        wx_data[f"{stn}_RHMin"] = wx_data[f"{stn}_RH"] - 15.0
        wx_data[f"{stn}_WS"] = rng.uniform(0.5, 4.5, size=len(all_calendar_days))
        wx_data[f"{stn}_WSGust"] = rng.uniform(3.0, 15.0, size=len(all_calendar_days))
        wx_data[f"{stn}_Precp"] = np.where(
            rng.random(len(all_calendar_days)) < 0.25,
            rng.uniform(1.0, 65.0, size=len(all_calendar_days)),
            0.0,
        )
        wx_data[f"{stn}_SunShine"] = rng.uniform(0.0, 11.0, size=len(all_calendar_days))
        wx_data[f"{stn}_GloblRad"] = rng.uniform(5.0, 26.0, size=len(all_calendar_days))

    df_wx_wide = pd.DataFrame(wx_data)
    return df_mkt, df_wx_wide, trading_days


def _run_full_pipeline_with_targets(
    df_mkt: pd.DataFrame, df_wx_wide: pd.DataFrame, config: dict
) -> pd.DataFrame:
    """完整模擬階段 1 + 階段 2 產出特徵寬表（包含 y_target_h* 與 y_return_h*）。"""
    df_base = add_trading_day_targets(
        df=df_mkt,
        group_cols=["crop_code", "market_code"],
        price_col="avg_price",
        horizons=[1, 3, 7, 14],
    )
    df_base = attach_crop_weather(df_base, df_wx_wide, config)
    df_feat = add_price_features(df=df_base, config=config, df_market_reference=df_mkt)
    df_feat = add_calendar_features(df_feat)
    df_feat = add_weather_features(df=df_feat, df_weather_wide=df_wx_wide, config=config)
    return df_feat


def test_feature_whitelist_blocks_target_and_return_leakage(config):
    """驗證 classify_feature_columns() 嚴格阻擋 y_return_h*、y_target_h* 與原始測站欄位。"""
    df_mkt_orig, df_wx_orig, _ = _build_synthetic_panel(config)
    feat_df = _run_full_pipeline_with_targets(df_mkt_orig, df_wx_orig, config)

    cols_map = classify_feature_columns(feat_df)
    all_model_features = set(cols_map["tier2_cols"])

    forbidden_cols = {
        "y_target_h1",
        "y_target_h3",
        "y_target_h7",
        "y_target_h14",
        "y_return_h1",
        "y_return_h3",
        "y_return_h7",
        "y_return_h14",
        "target_date_h1",
        "horizon_calendar_days_h7",
        "C0R470_Tx",
        "C0R470_StnPres",
        "C0X200_Precp",
    }
    leaked = all_model_features.intersection(forbidden_cols)
    assert len(leaked) == 0, f"偵測到未來目標或原始測站欄位外洩進訓練特徵：{sorted(leaked)}"
    assert "wx_typhoon_wind_days_91_180d" in cols_map["weather_cols"]


def test_no_future_leakage_on_cutoff_date_t(config):
    """
    核心無洩漏測試：
    選定測試集某日 t（第 170 個交易日），竄改 t+1 及之後所有未來日期的市場價量與產區氣象數值，
    重新執行完整階段 1 + 階段 2 管線後，斷言日期 t（及所有 <= t 日期）的所有建模特徵值 100% 完全不變。
    """
    df_mkt_orig, df_wx_orig, trading_days = _build_synthetic_panel(config)
    cutoff_t = trading_days[170]

    feat_orig = _run_full_pipeline_with_targets(df_mkt_orig, df_wx_orig, config)

    df_mkt_tampered = df_mkt_orig.copy()
    future_mkt_mask = df_mkt_tampered["date"] > cutoff_t
    assert future_mkt_mask.sum() > 0

    df_mkt_tampered.loc[future_mkt_mask, "avg_price"] = (
        df_mkt_tampered.loc[future_mkt_mask, "avg_price"] * 88.0 + 777.0
    )
    df_mkt_tampered.loc[future_mkt_mask, "upper_price"] = 9999.0
    df_mkt_tampered.loc[future_mkt_mask, "middle_price"] = 8888.0
    df_mkt_tampered.loc[future_mkt_mask, "lower_price"] = 7777.0
    df_mkt_tampered.loc[future_mkt_mask, "volume_kg"] = 999999.0

    df_wx_tampered = df_wx_orig.copy()
    future_wx_mask = df_wx_tampered["date"] > cutoff_t
    assert future_wx_mask.sum() > 0

    for col in df_wx_tampered.columns:
        if col != "date":
            df_wx_tampered.loc[future_wx_mask, col] = 999.9

    feat_tampered = _run_full_pipeline_with_targets(df_mkt_tampered, df_wx_tampered, config)

    cols_map = classify_feature_columns(feat_orig)
    feature_cols = cols_map["tier2_cols"]
    assert len(feature_cols) >= 75, f"特徵數量異常過少：{len(feature_cols)}"

    orig_at_t = (
        feat_orig.loc[
            feat_orig["date"] == cutoff_t, ["crop_code", "market_code", "date"] + feature_cols
        ]
        .sort_values(["crop_code", "market_code"])
        .reset_index(drop=True)
    )
    tampered_at_t = (
        feat_tampered.loc[
            feat_tampered["date"] == cutoff_t, ["crop_code", "market_code", "date"] + feature_cols
        ]
        .sort_values(["crop_code", "market_code"])
        .reset_index(drop=True)
    )
    assert len(orig_at_t) > 0
    pd.testing.assert_frame_equal(
        orig_at_t,
        tampered_at_t,
        check_exact=False,
        rtol=1e-12,
        atol=1e-12,
    )

    orig_le_t = (
        feat_orig.loc[
            feat_orig["date"] <= cutoff_t, ["crop_code", "market_code", "date"] + feature_cols
        ]
        .sort_values(["crop_code", "market_code", "date"])
        .reset_index(drop=True)
    )
    tampered_le_t = (
        feat_tampered.loc[
            feat_tampered["date"] <= cutoff_t, ["crop_code", "market_code", "date"] + feature_cols
        ]
        .sort_values(["crop_code", "market_code", "date"])
        .reset_index(drop=True)
    )
    pd.testing.assert_frame_equal(
        orig_le_t,
        tampered_le_t,
        check_exact=False,
        rtol=1e-12,
        atol=1e-12,
    )
