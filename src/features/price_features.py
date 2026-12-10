# -*- coding: utf-8 -*-
"""
批發市場歷史價量與空間價差特徵工程模組 (Price & Spatial Market Features)

核心領域約束：
1. 嚴格因果性（Causal / No Future Leakage）：所有特徵皆僅使用時間點 t 及 t 以前的
   「實際交易日」觀測值計算，絕不使用 t+1 或任何未來資訊。
2. 嚴禁補造休市日：滯後階數 lag_{1, 2, 3, 5, 7, 14, 28} 與滾動窗口 {7, 14, 28}
   皆沿著實際交易日序列計算，並搭配 days_since_prev_trade 捕捉週一休市、連假及
   愛文芒果 (R1) 跨產季斷檔。
3. 空間價差：同日消費端台北市場（104 台北二 / 109 台北一）與產地端市場（400 台中市 / 800 高雄市）
   之價差與價格比值。
"""

from typing import Any, Dict, List, Optional
import numpy as np
import pandas as pd


PRICE_LAGS = [1, 2, 3, 5, 7, 14, 28]
VOLUME_LAGS = [1, 3, 7, 14]
ROLLING_WINDOWS = [7, 14, 28]


def _rolling_mad(series: pd.Series, window: int) -> pd.Series:
    """
    計算嚴格向後（<= t）之滾動中位數絕對偏差 (Median Absolute Deviation, MAD)。
    pandas rolling(window, min_periods=1) 僅使用 [t-window+1, ..., t] 窗口，絕無未來洩漏。
    """
    return series.rolling(window=window, min_periods=1).apply(
        lambda x: float(np.median(np.abs(x - np.median(x)))),
        raw=True,
    )


def _compute_spatial_spread_table(df_market_source: pd.DataFrame) -> pd.DataFrame:
    """
    依同日 (date, crop_code) 計算台北消費端市場 (104, 109) 與產地近端市場 (400, 800) 之價差與比值。
    僅使用當日 t 已揭露之各市場成交行情，無任何跨日未來資訊。
    """
    work = df_market_source[["date", "crop_code", "market_code", "avg_price", "volume_kg"]].copy()
    work["market_code"] = work["market_code"].astype(str).str.strip()
    work["valid_vol"] = work["volume_kg"].where(work["volume_kg"] > 0, np.nan)
    work["pv"] = work["avg_price"] * work["valid_vol"]

    piv_price = work.pivot_table(
        index=["date", "crop_code"],
        columns="market_code",
        values="avg_price",
        aggfunc="first",
    )

    # 台北市場群 (104 台北二, 109 台北一) 交易量加權均價
    tpe_sub = work[work["market_code"].isin(["104", "109"])]
    tpe_grp = tpe_sub.groupby(["date", "crop_code"], as_index=True).agg(
        tpe_pv=("pv", "sum"),
        tpe_vol=("valid_vol", "sum"),
        tpe_mean=("avg_price", "mean"),
    )
    taipei_price = np.where(
        tpe_grp["tpe_vol"] > 0,
        tpe_grp["tpe_pv"] / tpe_grp["tpe_vol"],
        tpe_grp["tpe_mean"],
    )
    s_taipei = pd.Series(taipei_price, index=tpe_grp.index, name="spatial_taipei_avg_price")

    # 產地近端市場群 (400 台中市, 800 高雄市) 交易量加權均價
    org_sub = work[work["market_code"].isin(["400", "800"])]
    org_grp = org_sub.groupby(["date", "crop_code"], as_index=True).agg(
        org_pv=("pv", "sum"),
        org_vol=("valid_vol", "sum"),
        org_mean=("avg_price", "mean"),
    )
    origin_price = np.where(
        org_grp["org_vol"] > 0,
        org_grp["org_pv"] / org_grp["org_vol"],
        org_grp["org_mean"],
    )
    s_origin = pd.Series(origin_price, index=org_grp.index, name="spatial_origin_avg_price")

    # 全市場當日算術均價（作為空間基準）
    all_grp = work.groupby(["date", "crop_code"], as_index=True)["avg_price"].mean()
    s_all_mean = all_grp.rename("spatial_all_mkt_mean_price")

    spatial_df = pd.concat([s_taipei, s_origin, s_all_mean], axis=1)

    for m_code in ["104", "109", "400", "800"]:
        if m_code in piv_price.columns:
            spatial_df[f"spatial_mkt_{m_code}_price"] = piv_price[m_code]
        else:
            spatial_df[f"spatial_mkt_{m_code}_price"] = np.nan

    # 台北整體 vs 產地整體價差與比值
    spatial_df["spatial_taipei_origin_spread"] = (
        spatial_df["spatial_taipei_avg_price"] - spatial_df["spatial_origin_avg_price"]
    )
    spatial_df["spatial_taipei_origin_ratio"] = np.where(
        spatial_df["spatial_origin_avg_price"] > 0,
        spatial_df["spatial_taipei_avg_price"] / spatial_df["spatial_origin_avg_price"],
        np.nan,
    )

    # 台北一 (109) vs 高雄市 (800) / 台中市 (400) / 台北二 (104) 價差與比值
    spatial_df["spatial_109_800_spread"] = (
        spatial_df["spatial_mkt_109_price"] - spatial_df["spatial_mkt_800_price"]
    )
    spatial_df["spatial_109_800_ratio"] = np.where(
        spatial_df["spatial_mkt_800_price"] > 0,
        spatial_df["spatial_mkt_109_price"] / spatial_df["spatial_mkt_800_price"],
        np.nan,
    )
    spatial_df["spatial_109_400_spread"] = (
        spatial_df["spatial_mkt_109_price"] - spatial_df["spatial_mkt_400_price"]
    )
    spatial_df["spatial_109_400_ratio"] = np.where(
        spatial_df["spatial_mkt_400_price"] > 0,
        spatial_df["spatial_mkt_109_price"] / spatial_df["spatial_mkt_400_price"],
        np.nan,
    )
    spatial_df["spatial_109_104_spread"] = (
        spatial_df["spatial_mkt_109_price"] - spatial_df["spatial_mkt_104_price"]
    )

    spatial_df = spatial_df.reset_index()
    drop_raw = [f"spatial_mkt_{m}_price" for m in ["104", "109", "400", "800"]]
    return spatial_df.drop(columns=drop_raw)


def add_price_features(
    df: pd.DataFrame,
    config: Optional[Dict[str, Any]] = None,
    df_market_reference: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """
    為交易資料集建立歷史價量滯後、滾動穩健統計量、品質價差比、空間價差與交易間隔特徵。
    支援各市場層級 (date, crop_code, market_code) 與全台加權層級 (date, crop_code)。
    """
    has_market = "market_code" in df.columns
    group_cols = ["crop_code", "market_code"] if has_market else ["crop_code"]

    out = df.sort_values(group_cols + ["date"]).reset_index(drop=True).copy()
    grouped = out.groupby(group_cols, sort=False)

    # 1. 交易間隔特徵（嚴格 <= t）：捕捉週一休市、國定連假及愛文芒果 R1 跨產季斷檔
    out["days_since_prev_trade"] = grouped["date"].diff().dt.days
    out["is_post_holiday_gap"] = (out["days_since_prev_trade"] >= 2).astype("float64")
    out["is_long_holiday_gap"] = (out["days_since_prev_trade"] >= 3).astype("float64")
    out["is_off_season_reopen"] = (out["days_since_prev_trade"] >= 30).astype("float64")
    out["prev_trade_gap_7d_max"] = grouped["days_since_prev_trade"].transform(
        lambda s: s.rolling(7, min_periods=1).max()
    )

    # 2. 滯後均價與交易量特徵（嚴格 shift(k), k >= 1）
    for k in PRICE_LAGS:
        out[f"avg_price_lag_{k}"] = grouped["avg_price"].shift(k)

    for k in VOLUME_LAGS:
        out[f"volume_kg_lag_{k}"] = grouped["volume_kg"].shift(k)

    # 3. 滾動動能與波動指標（過去 7 / 14 / 28 個實際交易日，包含 t 及其前 w-1 個交易日）
    for w in ROLLING_WINDOWS:
        roll_med = grouped["avg_price"].transform(
            lambda s, win=w: s.rolling(window=win, min_periods=1).median()
        )
        roll_mad = grouped["avg_price"].transform(
            lambda s, win=w: _rolling_mad(s, window=win)
        )
        scaled_mad = 1.4826 * roll_mad
        robust_z = np.where(
            scaled_mad > 1e-6,
            (out["avg_price"] - roll_med) / scaled_mad,
            0.0,
        )

        out[f"avg_price_roll_median_{w}"] = roll_med
        out[f"avg_price_roll_mad_{w}"] = roll_mad
        out[f"avg_price_robust_zscore_{w}"] = robust_z
        out[f"avg_price_ma_ratio_{w}"] = np.where(
            roll_med > 0,
            out["avg_price"] / roll_med,
            np.nan,
        )

        vol_med = grouped["volume_kg"].transform(
            lambda s, win=w: s.rolling(window=win, min_periods=1).median()
        )
        out[f"volume_kg_roll_median_{w}"] = vol_med
        out[f"volume_kg_ma_ratio_{w}"] = np.where(
            vol_med > 0,
            out["volume_kg"] / vol_med,
            np.nan,
        )

    # 4. 短期與週期價格／交易量漲跌幅（1日與7日報酬率）
    out["price_return_1d"] = np.where(
        out["avg_price_lag_1"] > 0,
        (out["avg_price"] - out["avg_price_lag_1"]) / out["avg_price_lag_1"],
        np.nan,
    )
    out["price_return_7d"] = np.where(
        out["avg_price_lag_7"] > 0,
        (out["avg_price"] - out["avg_price_lag_7"]) / out["avg_price_lag_7"],
        np.nan,
    )
    out["volume_return_1d"] = np.where(
        out["volume_kg_lag_1"] > 0,
        (out["volume_kg"] - out["volume_kg_lag_1"]) / out["volume_kg_lag_1"],
        np.nan,
    )

    # 5. 當日品質價差比（反映市場分級結構與高檔果稀缺程度）
    out["quality_spread_ratio"] = np.where(
        out["middle_price"] > 0,
        (out["upper_price"] - out["lower_price"]) / out["middle_price"],
        np.nan,
    )
    out["upper_middle_spread_ratio"] = np.where(
        out["middle_price"] > 0,
        (out["upper_price"] - out["middle_price"]) / out["middle_price"],
        np.nan,
    )
    out["middle_lower_spread_ratio"] = np.where(
        out["middle_price"] > 0,
        (out["middle_price"] - out["lower_price"]) / out["middle_price"],
        np.nan,
    )

    # 6. 同日跨市場空間價差特徵（台北市場 104/109 vs 產地端市場 400/800）
    spatial_source = df_market_reference if df_market_reference is not None else (
        out if has_market else None
    )
    if spatial_source is not None and "market_code" in spatial_source.columns:
        spatial_tbl = _compute_spatial_spread_table(spatial_source)
        overlap_cols = [
            c for c in spatial_tbl.columns if c not in ["date", "crop_code"] and c in out.columns
        ]
        if overlap_cols:
            out = out.drop(columns=overlap_cols)
        out = out.merge(spatial_tbl, on=["date", "crop_code"], how="left")

        if has_market:
            out["spatial_self_vs_taipei_spread"] = (
                out["avg_price"] - out["spatial_taipei_avg_price"]
            )
            out["spatial_self_vs_origin_spread"] = (
                out["avg_price"] - out["spatial_origin_avg_price"]
            )
            out["spatial_self_vs_all_ratio"] = np.where(
                out["spatial_all_mkt_mean_price"] > 0,
                out["avg_price"] / out["spatial_all_mkt_mean_price"],
                np.nan,
            )

    return out.sort_values(group_cols + ["date"]).reset_index(drop=True)


def get_price_feature_columns(df: pd.DataFrame) -> List[str]:
    """回傳資料集中所有歷史價量與空間價差特徵欄位名稱。"""
    prefixes = (
        "days_since_prev_trade",
        "is_post_holiday_gap",
        "is_long_holiday_gap",
        "is_off_season_reopen",
        "prev_trade_gap_",
        "avg_price_lag_",
        "volume_kg_lag_",
        "avg_price_roll_",
        "avg_price_robust_zscore_",
        "avg_price_ma_ratio_",
        "volume_kg_roll_",
        "volume_kg_ma_ratio_",
        "price_return_",
        "volume_return_",
        "quality_spread_ratio",
        "upper_middle_spread_ratio",
        "middle_lower_spread_ratio",
        "spatial_",
    )
    base_price_cols = ["avg_price", "upper_price", "middle_price", "lower_price", "volume_kg"]
    engineered = [c for c in df.columns if c.startswith(prefixes)]
    return [c for c in base_price_cols if c in df.columns] + engineered
