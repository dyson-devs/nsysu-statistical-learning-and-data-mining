# -*- coding: utf-8 -*-
"""
國曆週期與台灣農曆節慶特徵工程模組 (Calendar & Taiwanese Lunar Festival Features)

核心領域功能：
1. 國曆週期與休市隔日效應：
   - dayofweek（週二開市效應 is_tuesday_reopen）
   - 月份、年週期 sin/cos 傅立葉編碼（1階與2階諧波）
2. 台灣五大水果拜拜與送禮需求高峰節慶（使用 lunardate 精確換算農曆）：
   - 除夕 / 春節 (cny_eve): 農曆正月初一前一日
   - 清明節 (qingming): 國曆二十四節氣清明（4月4日或4月5日）
   - 端午節 (dragon_boat): 農曆五月初五
   - 中元節 (ghost_festival): 農曆七月十五
   - 中秋節 (mid_autumn): 農曆八月十五
   計算每個交易日距離各節慶的倒數天數、最近節慶有號距離，以及節前 1–14 天備貨期旗標。
"""

import datetime
from typing import Dict, List, Tuple
import numpy as np
import pandas as pd

try:
    from lunardate import LunarDate
except ImportError as exc:
    raise ImportError(
        "缺少 lunardate 套件，請先執行 `pip install lunardate` 後再執行特徵工程。"
    ) from exc


FESTIVAL_KEYS = [
    "cny_eve",
    "qingming",
    "dragon_boat",
    "ghost_festival",
    "mid_autumn",
]


def _qingming_solar_date(year: int) -> datetime.date:
    """計算指定西元年（2000–2099）之清明節國曆日期（4月4日或4月5日）。"""
    day = int((year - 2000) * 0.2422 + 4.81) - int((year - 2000) // 4)
    return datetime.date(year, 4, day)


def _build_festival_calendar_arrays(
    start_year: int,
    end_year: int,
) -> Dict[str, np.ndarray]:
    """
    建立 [start_year - 1, end_year + 1] 範圍內五大台灣傳統節慶的國曆日期序列（轉為 epoch days 整數陣列），
    確保研究期間首尾日期（如 2016-01-01 與 2025-12-31）皆能正確計算前後節慶距離。
    """
    fest_dates: Dict[str, List[datetime.date]] = {k: [] for k in FESTIVAL_KEYS}

    for y in range(start_year - 1, end_year + 2):
        # 1. 除夕（農曆正月初一的前一天）
        cny_day = LunarDate(y, 1, 1, is_leap_month=False).toSolarDate()
        cny_eve = cny_day - datetime.timedelta(days=1)
        fest_dates["cny_eve"].append(cny_eve)

        # 2. 清明節（國曆節氣）
        fest_dates["qingming"].append(_qingming_solar_date(y))

        # 3. 端午節（農曆五月初五）
        fest_dates["dragon_boat"].append(
            LunarDate(y, 5, 5, is_leap_month=False).toSolarDate()
        )

        # 4. 中元節（農曆七月十五）
        fest_dates["ghost_festival"].append(
            LunarDate(y, 7, 15, is_leap_month=False).toSolarDate()
        )

        # 5. 中秋節（農曆八月十五）
        fest_dates["mid_autumn"].append(
            LunarDate(y, 8, 15, is_leap_month=False).toSolarDate()
        )

    epoch = datetime.date(1970, 1, 1)
    fest_epoch_days: Dict[str, np.ndarray] = {}
    for k, dt_list in fest_dates.items():
        arr = np.array(sorted((d - epoch).days for d in dt_list), dtype=np.int64)
        fest_epoch_days[k] = arr

    return fest_epoch_days


def _compute_single_festival_distances(
    date_epoch_days: np.ndarray,
    fest_epoch_days: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    向量化計算每個日期相對於某節慶的：
    - days_until: 距離下一次（含當日）該節慶的天數 (>= 0；0=當日，1=節前1天)
    - days_since: 距離上一次（含當日）該節慶的天數 (>= 0；0=當日，1=節後1天)
    - signed_days: 距離最近一次該節慶的有號天數（正值=節前倒數天數，0=當日，負值=節後已過天數）
    """
    next_idx = np.searchsorted(fest_epoch_days, date_epoch_days, side="left")
    next_idx = np.clip(next_idx, 0, len(fest_epoch_days) - 1)
    days_until = fest_epoch_days[next_idx] - date_epoch_days

    prev_idx = np.where(days_until == 0, next_idx, np.maximum(next_idx - 1, 0))
    days_since = date_epoch_days - fest_epoch_days[prev_idx]

    signed_days = np.where(days_until <= days_since, days_until, -days_since)
    return days_until, days_since, signed_days


def add_calendar_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    為交易資料集加入國曆週期、傅立葉編碼與台灣五大農曆節慶距離及備貨期旗標。
    純粹由當日 date 決定，嚴格無任何未來價格或氣象資訊洩漏。
    """
    out = df.copy()
    dates = pd.to_datetime(out["date"])

    # 1. 基礎國曆時間特徵與休市隔日效應
    dow = dates.dt.dayofweek
    month = dates.dt.month
    doy = dates.dt.dayofyear

    out["cal_dayofweek"] = dow.astype("int8")
    out["cal_is_tuesday_reopen"] = (dow == 1).astype("int8")
    out["cal_is_weekend"] = dow.isin([5, 6]).astype("int8")
    out["cal_month"] = month.astype("int8")
    out["cal_day"] = dates.dt.day.astype("int8")
    out["cal_dayofyear"] = doy.astype("int16")
    out["cal_quarter"] = dates.dt.quarter.astype("int8")

    # 2. 週期性 sin / cos 傅立葉編碼
    out["cal_dow_sin"] = np.sin(2.0 * np.pi * dow / 7.0)
    out["cal_dow_cos"] = np.cos(2.0 * np.pi * dow / 7.0)
    out["cal_month_sin"] = np.sin(2.0 * np.pi * month / 12.0)
    out["cal_month_cos"] = np.cos(2.0 * np.pi * month / 12.0)
    out["cal_doy_sin_1"] = np.sin(2.0 * np.pi * doy / 365.25)
    out["cal_doy_cos_1"] = np.cos(2.0 * np.pi * doy / 365.25)
    out["cal_doy_sin_2"] = np.sin(4.0 * np.pi * doy / 365.25)
    out["cal_doy_cos_2"] = np.cos(4.0 * np.pi * doy / 365.25)

    # 3. 台灣五大農曆節慶（除夕/春節、清明、端午、中元、中秋）距離與備貨期旗標
    min_year = int(dates.dt.year.min())
    max_year = int(dates.dt.year.max())
    fest_arrays = _build_festival_calendar_arrays(min_year, max_year)

    epoch_ts = pd.Timestamp("1970-01-01")
    date_epoch_days = ((dates.dt.normalize() - epoch_ts) // pd.Timedelta(days=1)).to_numpy(
        dtype=np.int64
    )

    until_list = []
    pre_14_list = []
    pre_7_list = []

    for fest in FESTIVAL_KEYS:
        days_until, days_since, signed_days = _compute_single_festival_distances(
            date_epoch_days=date_epoch_days,
            fest_epoch_days=fest_arrays[fest],
        )
        out[f"cal_days_until_{fest}"] = days_until.astype("int16")
        out[f"cal_signed_days_{fest}"] = signed_days.astype("int16")

        pre_14 = ((days_until >= 1) & (days_until <= 14)).astype("int8")
        pre_7 = ((days_until >= 1) & (days_until <= 7)).astype("int8")
        post_5 = ((days_since >= 1) & (days_since <= 5)).astype("int8")

        out[f"cal_pre_{fest}_1_14d"] = pre_14
        out[f"cal_pre_{fest}_1_7d"] = pre_7
        out[f"cal_post_{fest}_1_5d"] = post_5

        until_list.append(days_until)
        pre_14_list.append(pre_14)
        pre_7_list.append(pre_7)

    # 綜合五大節慶需求高峰指標
    out["cal_min_days_until_festival"] = np.minimum.reduce(until_list).astype("int16")
    out["cal_is_any_festival_pre_14d"] = np.maximum.reduce(pre_14_list).astype("int8")
    out["cal_is_any_festival_pre_7d"] = np.maximum.reduce(pre_7_list).astype("int8")

    return out


def get_calendar_feature_columns(df: pd.DataFrame) -> List[str]:
    """回傳資料集中所有國曆與台灣農曆節慶特徵欄位名稱。"""
    return [c for c in df.columns if c.startswith("cal_")]
