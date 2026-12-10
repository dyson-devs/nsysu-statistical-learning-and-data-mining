#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
模型與特徵工程進階優化模組 (由 apply_optimizations.py 自動生成)
包含：
1. 因果氣候異常值特徵 (Weather Anomaly Z-score)
2. 依預測視界分流特徵 (Horizon-specific Feature Selection)
3. 愛文芒果 (R1) 產季尾聲極端低量日過濾
"""

from __future__ import annotations

import logging
from typing import Dict, List
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def add_weather_anomaly_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    將多尺度氣象特徵轉換為相對於歷史同旬 (Dekad, 每年 1~36 旬) 氣候常態的標準化異常值 (Z-score)。
    採用嚴格因果計算 (Strictly Causal)：僅使用當前交易日 t 之前的歷史同旬資料計算均值與標準差，
    確保竄改 t+1 未來資訊時，t 日特徵 100% 不變（零資料洩漏）。
    """
    out = df.copy()
    if "date" not in out.columns or "crop_code" not in out.columns:
        return out

    out["date"] = pd.to_datetime(out["date"])

    # 挑選最具農氣意義且易與季節共線的核心氣象特徵進行去季節化 (Anomaly)
    target_prefixes = (
        "wx_tx_mean_",
        "wx_txmin_min_",
        "wx_precp_sum_",
        "wx_precp_max_1d_",
        "wx_dtr_mean_",
        "wx_wsgust_max_",
        "wx_cold_days_",
        "wx_heat_dry_stress_",
    )
    wx_base_cols = [
        c for c in out.columns
        if c.startswith(target_prefixes) and not c.startswith("wx_anom_")
    ]
    if not wx_base_cols:
        return out

    # 計算每年第幾旬 (1 ~ 36)，每旬約 10 天，精準對齊台灣農業物候期
    day_of_year = out["date"].dt.dayofyear
    dekad = np.minimum(((day_of_year - 1) // 10) + 1, 36)
    out["_tmp_dekad"] = dekad

    # 以 (crop_code, date) 去重計算氣候基準，避免同一作物在五大市場重複計算同一測站權重
    dedup_cols = ["crop_code", "date", "_tmp_dekad"] + wx_base_cols
    daily_crop_wx = (
        out[dedup_cols]
        .drop_duplicates(subset=["crop_code", "date"])
        .sort_values(["crop_code", "date"])
        .reset_index(drop=True)
    )

    anom_frames = [daily_crop_wx[["crop_code", "date"]]]
    new_anom_cols: Dict[str, pd.Series] = {}

    grouped = daily_crop_wx.groupby(["crop_code", "_tmp_dekad"], sort=False)
    for col in wx_base_cols:
        # shift(1) 確保只使用「嚴格早於 date」的歷史同旬觀測值
        hist_mean = grouped[col].transform(
            lambda s: s.shift(1).expanding(min_periods=15).mean()
        )
        hist_std = grouped[col].transform(
            lambda s: s.shift(1).expanding(min_periods=15).std(ddof=1)
        )
        # 若歷史同旬樣本不足（例如第一年 2016），退回該作物截至 t-1 日的整體擴展氣候基準
        fallback_mean = daily_crop_wx.groupby("crop_code", sort=False)[col].transform(
            lambda s: s.shift(1).expanding(min_periods=5).mean()
        )
        fallback_std = daily_crop_wx.groupby("crop_code", sort=False)[col].transform(
            lambda s: s.shift(1).expanding(min_periods=5).std(ddof=1)
        )

        mu = hist_mean.fillna(fallback_mean)
        sigma = hist_std.fillna(fallback_std)

        z_score = np.where(
            (sigma.notna()) & (sigma > 1e-6),
            (daily_crop_wx[col] - mu) / sigma,
            0.0,
        )
        # 裁切極端 Z-score 防止單日極端值過度放大
        new_anom_cols[f"wx_anom_{col}"] = np.clip(z_score, -5.0, 5.0).astype(np.float32)

    anom_df = pd.concat([anom_frames[0], pd.DataFrame(new_anom_cols)], axis=1)

    # 若原表已存在同名欄位則先移除再合併
    existing_anom = [c for c in out.columns if c.startswith("wx_anom_")]
    if existing_anom:
        out = out.drop(columns=existing_anom)

    out = out.merge(anom_df, on=["crop_code", "date"], how="left")
    out = out.drop(columns=["_tmp_dekad"])

    logger.info("已新增 %d 個因果氣候異常值特徵 (wx_anom_*)", len(new_anom_cols))
    return out


def build_horizon_feature_maps(
    feature_cols_map: Dict[str, List[str]],
    short_horizon_cutoff: int = 3,
) -> tuple[Dict[str, List[str]], Dict[str, List[str]]]:
    """
    依預測視界分流特徵集合：
    - short_map (h <= short_horizon_cutoff)：剔除產區氣象特徵 (weather_cols = [])，
      專注於歷史價量動能、空間價差與台灣農曆節慶特徵，避免短天期雜訊過擬合。
    - long_map (h > short_horizon_cutoff)：保留完整多尺度氣象特徵與氣候異常值特徵。
    """
    short_map = {
        "price_cols": list(feature_cols_map.get("price_cols", [])),
        "calendar_cols": list(feature_cols_map.get("calendar_cols", [])),
        "weather_cols": [],
    }
    long_map = {
        "price_cols": list(feature_cols_map.get("price_cols", [])),
        "calendar_cols": list(feature_cols_map.get("calendar_cols", [])),
        "weather_cols": list(feature_cols_map.get("weather_cols", [])),
    }
    return short_map, long_map


def filter_mango_tail_volume(
    df: pd.DataFrame,
    train_end: str = "2022-12-31",
    min_volume_ratio: float = 0.05,
    target_crop: str = "R1",
) -> pd.DataFrame:
    """
    針對季節性作物愛文芒果 (R1)，過濾產季頭尾日交易量低於訓練集同市場中位數 5% 的極端稀少交易日，
    避免極少量禮盒果導致批發均價暴衝 (>400元/公斤) 干擾訓練與區間校準。
    閾值嚴格僅由訓練集 (<= train_end) 計算，無資料洩漏。
    """
    if "crop_code" not in df.columns or "volume_kg" not in df.columns:
        return df

    out = df.copy()
    out["date"] = pd.to_datetime(out["date"])
    train_mask = out["date"] <= pd.to_datetime(train_end)

    r1_train = out[(out["crop_code"] == target_crop) & train_mask]
    if r1_train.empty:
        return out

    # 計算各市場訓練集日交易量中位數
    med_vol_by_mkt = r1_train.groupby("market_code")["volume_kg"].median().to_dict()

    keep_mask = pd.Series(True, index=out.index)
    removed_total = 0

    for mkt, med_vol in med_vol_by_mkt.items():
        if pd.isna(med_vol) or med_vol <= 0:
            continue
        threshold = med_vol * min_volume_ratio
        is_tail = (
            (out["crop_code"] == target_crop)
            & (out["market_code"] == mkt)
            & (out["volume_kg"] < threshold)
        )
        n_rem = int(is_tail.sum())
        if n_rem > 0:
            removed_total += n_rem
            keep_mask &= ~is_tail

    if removed_total > 0:
        logger.info(
            "【愛文芒果 R1 尾聲低量過濾】已排除 %d 筆交易量低於訓練集中位數 %.0f%% 的極端尾端日",
            removed_total,
            min_volume_ratio * 100,
        )
    return out[keep_mask].reset_index(drop=True)
