# -*- coding: utf-8 -*-
"""
多尺度產區農業氣象特徵工程模組 (Multi-Scale Agro-Meteorological Features)

核心領域規則：
1. 嚴格因果性（<= t）：所有滯後與滾動窗口皆先在「連續日曆時間軸 (2016-01-01 ~ 2025-12-31)」上
   嚴格向後計算，再對齊合併至交易日 t，絕不混入任何 t+1 未來天氣觀測。
2. 負對照組隔離：進口富士蘋果 (X69) 不配對任何台灣產區氣象站（crop_stations['X69'] == []），
   其所有氣象特徵欄位皆保留為 NaN。
3. 保留測站長期缺值為 NaN 供樹模型原生處理，不做跨日均值插補。
4. 三大時間尺度與複合逆境氣象特徵：
   - 短期（1 / 3 / 7 日）：累積雨量、大雨/豪雨旗標、最大陣風 WSGust、連續降雨日數、風雨複合衝擊。
   - 中期（14 / 30 日）：累積雨量、日溫差、高溫熱害、低溫寒害、高溫乾熱逆境、高濕降雨病害風險。
   - 長期（31–60 日、61–90 日、91–180 日）：前期極端累積雨量與最大陣風（颱風復耕斷層）。
"""

from typing import Any, Dict, List
import numpy as np
import pandas as pd


def _compute_consecutive_rain_days(precp_series: pd.Series, threshold_mm: float = 1.0) -> pd.Series:
    """
    嚴格因果計算截至當日 t 為止的連續降雨日數（日雨量 >= threshold_mm）。
    若當日為 NaN 則輸出 NaN 並重置連續計數，絕不偷看未來日期。
    """
    vals = precp_series.to_numpy(dtype=np.float64)
    out = np.full(len(vals), np.nan, dtype=np.float64)
    streak = 0
    for i, v in enumerate(vals):
        if np.isnan(v):
            streak = 0
            out[i] = np.nan
        elif v >= threshold_mm:
            streak += 1
            out[i] = float(streak)
        else:
            streak = 0
            out[i] = 0.0
    return pd.Series(out, index=precp_series.index)


def _compute_crop_daily_weather_features(
    df_weather_wide: pd.DataFrame,
    assigned_stations: List[str],
) -> pd.DataFrame:
    """
    針對單一作物的專屬產區測站清單，在連續日曆時間軸上計算全套多尺度農業氣象特徵。
    若 assigned_stations 為空（如負對照組 X69），則回傳全為 NaN 的特徵表。
    """
    wx = df_weather_wide.sort_values("date").reset_index(drop=True).copy()
    dates = pd.to_datetime(wx["date"])
    n_days = len(wx)

    def _cross_station_stat(var_name: str, stat: str) -> pd.Series:
        if not assigned_stations:
            return pd.Series(np.nan, index=wx.index, dtype="float64")
        cols = [f"{stn}_{var_name}" for stn in assigned_stations if f"{stn}_{var_name}" in wx.columns]
        if not cols:
            return pd.Series(np.nan, index=wx.index, dtype="float64")
        mat = wx[cols]
        if stat == "mean":
            return mat.mean(axis=1, skipna=True).astype("float64")
        if stat == "max":
            return mat.max(axis=1, skipna=True).astype("float64")
        if stat == "min":
            return mat.min(axis=1, skipna=True).astype("float64")
        raise ValueError(f"不支援的聚合方式：{stat}")

    precp_mean = _cross_station_stat("Precp", "mean")
    precp_max = _cross_station_stat("Precp", "max")
    wsgust_max = _cross_station_stat("WSGust", "max")
    wsgust_mean = _cross_station_stat("WSGust", "mean")
    tx_mean = _cross_station_stat("Tx", "mean")
    txmax_max = _cross_station_stat("TxMaxAbs", "max")
    txmin_min = _cross_station_stat("TxMinAbs", "min")
    rh_mean = _cross_station_stat("RH", "mean")
    sunshine_mean = _cross_station_stat("SunShine", "mean")
    globlrad_mean = _cross_station_stat("GloblRad", "mean")
    ws_mean = _cross_station_stat("WS", "mean")
    stnpres_min = _cross_station_stat("StnPres", "min")

    if assigned_stations:
        dtr_cols = []
        temp_dtr_df = pd.DataFrame(index=wx.index)
        for stn in assigned_stations:
            hi_col = f"{stn}_TxMaxAbs"
            lo_col = f"{stn}_TxMinAbs"
            if hi_col in wx.columns and lo_col in wx.columns:
                temp_dtr_df[stn] = wx[hi_col] - wx[lo_col]
                dtr_cols.append(stn)
        if dtr_cols:
            dtr_mean = temp_dtr_df[dtr_cols].mean(axis=1, skipna=True).astype("float64")
        else:
            dtr_mean = (txmax_max - txmin_min).astype("float64")
    else:
        dtr_mean = pd.Series(np.nan, index=wx.index, dtype="float64")

    heavy_rain_40 = pd.Series(
        np.where(precp_max.isna(), np.nan, (precp_max >= 40.0).astype("float64")),
        index=wx.index,
    )
    torrential_rain_80 = pd.Series(
        np.where(precp_max.isna(), np.nan, (precp_max >= 80.0).astype("float64")),
        index=wx.index,
    )
    strong_wind_10_8 = pd.Series(
        np.where(wsgust_max.isna(), np.nan, (wsgust_max >= 10.8).astype("float64")),
        index=wx.index,
    )
    typhoon_wind_17_2 = pd.Series(
        np.where(wsgust_max.isna(), np.nan, (wsgust_max >= 17.2).astype("float64")),
        index=wx.index,
    )
    heat_day_35c = pd.Series(
        np.where(txmax_max.isna(), np.nan, (txmax_max >= 35.0).astype("float64")),
        index=wx.index,
    )
    cold_day_12c = pd.Series(
        np.where(txmin_min.isna(), np.nan, (txmin_min <= 12.0).astype("float64")),
        index=wx.index,
    )

    feats: Dict[str, pd.Series] = {"date": dates}

    if assigned_stations:
        tx_cols = [f"{stn}_Tx" for stn in assigned_stations if f"{stn}_Tx" in wx.columns]
        feats["wx_station_avail_count"] = (
            wx[tx_cols].notna().sum(axis=1).astype("float64")
            if tx_cols
            else pd.Series(0.0, index=wx.index)
        )
    else:
        feats["wx_station_avail_count"] = pd.Series(np.nan, index=wx.index, dtype="float64")

    # A. 短期採收與物流干擾特徵（1 / 3 / 7 日滯後窗口，嚴格 <= t）
    feats["wx_precp_sum_1d"] = precp_mean
    feats["wx_precp_sum_3d"] = precp_mean.rolling(3, min_periods=1).sum()
    feats["wx_precp_sum_7d"] = precp_mean.rolling(7, min_periods=1).sum()

    feats["wx_precp_max_stn_1d"] = precp_max
    feats["wx_precp_max_stn_3d"] = precp_max.rolling(3, min_periods=1).max()
    feats["wx_precp_max_stn_7d"] = precp_max.rolling(7, min_periods=1).max()

    feats["wx_heavy_rain_40mm_1d"] = heavy_rain_40
    feats["wx_torrential_rain_80mm_1d"] = torrential_rain_80
    feats["wx_heavy_rain_days_3d"] = heavy_rain_40.rolling(3, min_periods=1).sum()
    feats["wx_heavy_rain_days_7d"] = heavy_rain_40.rolling(7, min_periods=1).sum()
    feats["wx_torrential_rain_days_7d"] = torrential_rain_80.rolling(7, min_periods=1).sum()

    feats["wx_wsgust_max_1d"] = wsgust_max
    feats["wx_wsgust_max_3d"] = wsgust_max.rolling(3, min_periods=1).max()
    feats["wx_wsgust_max_7d"] = wsgust_max.rolling(7, min_periods=1).max()
    feats["wx_wsgust_mean_7d"] = wsgust_mean.rolling(7, min_periods=1).mean()

    feats["wx_strong_wind_10_8_1d"] = strong_wind_10_8
    feats["wx_typhoon_wind_17_2_1d"] = typhoon_wind_17_2
    feats["wx_strong_wind_days_7d"] = strong_wind_10_8.rolling(7, min_periods=1).sum()
    feats["wx_typhoon_wind_days_7d"] = typhoon_wind_17_2.rolling(7, min_periods=1).sum()

    feats["wx_consec_rain_days"] = _compute_consecutive_rain_days(precp_mean, threshold_mm=1.0)
    feats["wx_tx_mean_1d"] = tx_mean
    feats["wx_tx_mean_7d"] = tx_mean.rolling(7, min_periods=1).mean()
    feats["wx_rh_mean_7d"] = rh_mean.rolling(7, min_periods=1).mean()
    feats["wx_ws_mean_7d"] = ws_mean.rolling(7, min_periods=1).mean()
    feats["wx_stnpres_min_3d"] = stnpres_min.rolling(3, min_periods=1).min()

    # 短期複合風雨災害交互指標（強風日數 x 7日累積雨量）
    feats["wx_compound_typhoon_rain_7d"] = (
        feats["wx_strong_wind_days_7d"] * feats["wx_precp_sum_7d"]
    )

    # B. 中期果實發育、裂果與寒熱害特徵（14 / 30 日滾動窗口，嚴格 <= t）
    for w in [14, 30]:
        feats[f"wx_precp_sum_{w}d"] = precp_mean.rolling(w, min_periods=1).sum()
        feats[f"wx_precp_max_1d_{w}d"] = precp_max.rolling(w, min_periods=1).max()
        feats[f"wx_heavy_rain_days_{w}d"] = heavy_rain_40.rolling(w, min_periods=1).sum()
        feats[f"wx_torrential_rain_days_{w}d"] = torrential_rain_80.rolling(w, min_periods=1).sum()

        feats[f"wx_dtr_mean_{w}d"] = dtr_mean.rolling(w, min_periods=1).mean()
        feats[f"wx_tx_mean_{w}d"] = tx_mean.rolling(w, min_periods=1).mean()
        feats[f"wx_txmax_max_{w}d"] = txmax_max.rolling(w, min_periods=1).max()
        feats[f"wx_txmin_min_{w}d"] = txmin_min.rolling(w, min_periods=1).min()

        feats[f"wx_heat_days_35c_{w}d"] = heat_day_35c.rolling(w, min_periods=1).sum()
        feats[f"wx_cold_days_12c_{w}d"] = cold_day_12c.rolling(w, min_periods=1).sum()

        feats[f"wx_rh_mean_{w}d"] = rh_mean.rolling(w, min_periods=1).mean()
        feats[f"wx_sunshine_mean_{w}d"] = sunshine_mean.rolling(w, min_periods=1).mean()
        feats[f"wx_sunshine_sum_{w}d"] = sunshine_mean.rolling(w, min_periods=1).sum()
        feats[f"wx_globlrad_mean_{w}d"] = globlrad_mean.rolling(w, min_periods=1).mean()

    # 中期複合農學逆境交互特徵（14日高溫乾熱落果逆境 & 14日高濕降雨病害風險）
    feats["wx_heat_dry_stress_14d"] = feats["wx_heat_days_35c_14d"] * np.maximum(
        0.0, 100.0 - feats["wx_rh_mean_14d"]
    )
    feats["wx_rain_humidity_fungal_14d"] = (
        feats["wx_heavy_rain_days_14d"] * feats["wx_rh_mean_14d"]
    )

    # C. 長期開花著果災害與颱風復耕供給斷層特徵（31–60 日、61–90 日、91–180 日窗口，嚴格 <= t）
    for lag_offset, win_len, label in [
        (30, 30, "31_60d"),
        (60, 30, "61_90d"),
        (90, 90, "91_180d"),
    ]:
        p_mean_lag = precp_mean.shift(lag_offset)
        p_max_lag = precp_max.shift(lag_offset)
        tor_lag = torrential_rain_80.shift(lag_offset)
        gust_lag = wsgust_max.shift(lag_offset)
        typ_lag = typhoon_wind_17_2.shift(lag_offset)
        tx_lag = tx_mean.shift(lag_offset)
        heat_lag = heat_day_35c.shift(lag_offset)
        cold_lag = cold_day_12c.shift(lag_offset)

        feats[f"wx_precp_sum_{label}"] = p_mean_lag.rolling(win_len, min_periods=1).sum()
        feats[f"wx_precp_max_1d_{label}"] = p_max_lag.rolling(win_len, min_periods=1).max()
        feats[f"wx_torrential_rain_days_{label}"] = tor_lag.rolling(win_len, min_periods=1).sum()
        feats[f"wx_wsgust_max_{label}"] = gust_lag.rolling(win_len, min_periods=1).max()
        feats[f"wx_typhoon_wind_days_{label}"] = typ_lag.rolling(win_len, min_periods=1).sum()
        feats[f"wx_tx_mean_{label}"] = tx_lag.rolling(win_len, min_periods=1).mean()
        feats[f"wx_heat_days_35c_{label}"] = heat_lag.rolling(win_len, min_periods=1).sum()
        feats[f"wx_cold_days_12c_{label}"] = cold_lag.rolling(win_len, min_periods=1).sum()

    res = pd.DataFrame(feats)
    assert len(res) == n_days
    return res


def add_weather_features(
    df: pd.DataFrame,
    df_weather_wide: pd.DataFrame,
    config: Dict[str, Any],
) -> pd.DataFrame:
    """
    依作物專屬產區測站映射 (crop_stations) 為交易資料集加入多尺度農業氣象特徵。
    """
    crop_stations_map: Dict[str, List[str]] = config["crop_stations"]

    existing_wx_cols = [c for c in df.columns if c.startswith("wx_")]
    base_df = df.drop(columns=existing_wx_cols).copy()
    base_df["date"] = pd.to_datetime(base_df["date"])

    crop_wx_tables: List[pd.DataFrame] = []
    for crop_code in base_df["crop_code"].unique():
        assigned_stns = crop_stations_map.get(crop_code, [])
        crop_daily_wx = _compute_crop_daily_weather_features(
            df_weather_wide=df_weather_wide,
            assigned_stations=assigned_stns,
        )
        crop_daily_wx["crop_code"] = crop_code
        crop_wx_tables.append(crop_daily_wx)

    all_crop_wx = pd.concat(crop_wx_tables, ignore_index=True)
    out = base_df.merge(all_crop_wx, on=["date", "crop_code"], how="left")

    wx_cols = [c for c in out.columns if c.startswith("wx_")]
    if "X69" in out["crop_code"].values and wx_cols:
        x69_non_null = int(out.loc[out["crop_code"] == "X69", wx_cols].notna().sum().sum())
        if x69_non_null != 0:
            raise AssertionError(
                f"負對照組 X69 出現 {x69_non_null} 個非空氣象特徵值，違反領域約束！"
            )

    sort_cols = (
        ["crop_code", "market_code", "date"]
        if "market_code" in out.columns
        else ["crop_code", "date"]
    )
    return out.sort_values(sort_cols).reset_index(drop=True)


def get_weather_feature_columns(df: pd.DataFrame) -> List[str]:
    """回傳資料集中所有多尺度農業氣象特徵欄位名稱。"""
    return [c for c in df.columns if c.startswith("wx_") and c != "wx_station_avail_count"]
