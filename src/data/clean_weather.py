# -*- coding: utf-8 -*-
"""
中央氣象署逐日測站資料清洗模組 (data/raw/weather/*_daily.csv)

核心領域規則：
1. 微量雨 'T' 轉為 0.0。
2. 特殊缺值符號（'X', '...', '--', '/', '' 等）轉為 NaN。
3. 排除物理不可能極值（氣溫超出 [-20, 50]、濕度超出 [0, 100]、風速/雨量/日照 < 0）。
4. 嚴禁跨日均值插補！保留測站長期缺值為 NaN 供樹模型原生處理，並建立缺失旗標。
"""

import logging
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union
import numpy as np
import pandas as pd

from src.config_loader import get_project_root, resolve_path

logger = logging.getLogger(__name__)


def clean_single_weather_series(
    series: pd.Series,
    col_name: str,
    bounds: Optional[Sequence[float]],
    trace_tokens: set,
    missing_tokens: set,
) -> pd.Series:
    """清洗單一氣象數值欄位：處理微量雨 'T'、特殊缺值符號與物理極值過濾。"""
    s_str = series.astype(str).str.strip()

    # 1. 雨量欄位微量雨 'T' -> 0.0
    if col_name == "Precp":
        s_str = s_str.where(~s_str.isin(trace_tokens), other="0.0")

    # 2. 特殊缺值符號 -> NaN
    s_clean = s_str.where(~s_str.isin(missing_tokens), other=np.nan)
    s_num = pd.to_numeric(s_clean, errors="coerce").astype("float64")

    # 3. 物理不可能極值過濾 -> NaN
    if bounds is not None and len(bounds) == 2:
        low, high = float(bounds[0]), float(bounds[1])
        invalid_mask = (s_num < low) | (s_num > high)
        if invalid_mask.any():
            s_num = s_num.mask(invalid_mask, np.nan)

    return s_num


def _detect_date_column(df: pd.DataFrame) -> str:
    """自動辨識氣象 CSV 中的觀測日期欄位名稱（支援 'Unnamed: 0', 'date', 'ObsTime' 等）。"""
    for candidate in ["date", "Date", "ObsTime", "obs_time", "Unnamed: 0"]:
        if candidate in df.columns:
            return candidate
    return str(df.columns[0])


def load_and_clean_station_file(
    csv_path: Path,
    station_id: str,
    config: Dict[str, Any],
) -> pd.DataFrame:
    """讀取單一測站年度逐日 CSV 並執行標準化清洗。"""
    df_raw = pd.read_csv(csv_path, dtype=str, low_memory=False)
    if df_raw.empty:
        return pd.DataFrame(
            columns=["date", "station_id"] + config["weather_cleaning"]["target_columns"]
        )

    date_col = _detect_date_column(df_raw)
    dates = pd.to_datetime(df_raw[date_col].astype(str).str.strip(), errors="coerce")

    wx_cfg = config["weather_cleaning"]
    target_cols: List[str] = wx_cfg["target_columns"]
    bounds_map: Dict[str, Sequence[float]] = wx_cfg.get("physical_bounds", {})
    trace_tokens = set(wx_cfg["trace_rain_tokens"])
    missing_tokens = set(wx_cfg["missing_tokens"])

    cleaned_data: Dict[str, Any] = {
        "date": dates,
        "station_id": station_id,
    }

    for col in target_cols:
        if col in df_raw.columns:
            cleaned_data[col] = clean_single_weather_series(
                series=df_raw[col],
                col_name=col,
                bounds=bounds_map.get(col),
                trace_tokens=trace_tokens,
                missing_tokens=missing_tokens,
            )
        else:
            # 部分自動測站缺少 SunShine 或 GloblRad，依領域約束補 NaN 保留缺失狀態
            cleaned_data[col] = pd.Series(np.nan, index=df_raw.index, dtype="float64")

    df_out = pd.DataFrame(cleaned_data)
    df_out = df_out[df_out["date"].notna()].copy()

    # 額外物理邏輯檢查：同日最高溫不得低於最低溫
    if "TxMaxAbs" in df_out.columns and "TxMinAbs" in df_out.columns:
        inverted = (
            df_out["TxMaxAbs"].notna()
            & df_out["TxMinAbs"].notna()
            & (df_out["TxMaxAbs"] < df_out["TxMinAbs"])
        )
        if inverted.any():
            logger.warning(
                "測站 %s 檔案 %s 發現 %d 筆最高溫低於最低溫異常，已設為 NaN。",
                station_id,
                csv_path.name,
                int(inverted.sum()),
            )
            df_out.loc[inverted, ["TxMaxAbs", "TxMinAbs"]] = np.nan

    return df_out


def build_weather_wide_table(
    df_weather_long: pd.DataFrame,
    config: Dict[str, Any],
) -> pd.DataFrame:
    """將標準化長表 (date, station_id) 轉為以 date 為索引的寬表 ({station_id}_{var})。"""
    target_cols: List[str] = config["weather_cleaning"]["target_columns"]
    station_ids: List[str] = list(config["stations"].keys())

    start_dt = pd.Timestamp(config["study_period"]["start_date"])
    end_dt = pd.Timestamp(config["study_period"]["end_date"])
    full_dates = pd.date_range(start_dt, end_dt, freq="D")

    wide_frames: List[pd.DataFrame] = []
    for stn in station_ids:
        sub = df_weather_long[df_weather_long["station_id"] == stn].set_index("date")
        sub = sub.reindex(full_dates)[target_cols]
        sub.columns = [f"{stn}_{c}" for c in target_cols]
        wide_frames.append(sub)

    df_wide = pd.concat(wide_frames, axis=1)
    df_wide.index.name = "date"
    df_wide = df_wide.reset_index()
    return df_wide


def validate_existing_weather_file(
    existing_path: Path,
    config: Dict[str, Any],
    df_rebuilt_long: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """驗證既有清洗後氣象資料檔與重建資料的一致性。"""
    if existing_path.suffix.lower() == ".parquet":
        df_exist = pd.read_parquet(existing_path)
    else:
        df_exist = pd.read_csv(existing_path)

    if "date" not in df_exist.columns:
        first_col = _detect_date_column(df_exist)
        df_exist = df_exist.rename(columns={first_col: "date"})
    df_exist["date"] = pd.to_datetime(df_exist["date"])

    compatibility_columns = {
        "Tx": "temp_mean_c",
        "TxMaxAbs": "temp_max_c",
        "TxMinAbs": "temp_min_c",
        "RH": "humidity_pct",
        "WS": "wind_mean_ms",
        "WSGust": "wind_gust_ms",
        "Precp": "precip_mm",
        "SunShine": "sunshine_hr",
    }
    for raw_name, existing_name in compatibility_columns.items():
        if raw_name not in df_exist.columns and existing_name in df_exist.columns:
            df_exist[raw_name] = df_exist[existing_name]

    if df_rebuilt_long is not None and "station_id" in df_exist.columns:
        merged = pd.merge(
            df_rebuilt_long[["date", "station_id", "Tx", "Precp"]],
            df_exist[["date", "station_id", "Tx", "Precp"]],
            on=["date", "station_id"],
            how="inner",
            suffixes=("_rebuilt", "_existing"),
        )
        tx_diff = (
            float((merged["Tx_rebuilt"] - merged["Tx_existing"]).abs().max())
            if len(merged) > 0
            else 0.0
        )
        logger.info(
            "既有氣象清洗檔一致性驗證：重疊站日數=%d，氣溫 Tx 最大差異=%.4f °C",
            len(merged),
            tx_diff,
        )

    return df_exist


def clean_weather_data(
    config: Dict[str, Any],
    project_root: Optional[Union[str, Path]] = None,
    force_rebuild: bool = True,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    執行所有產區氣象站逐日資料清洗，產出：
    1. weather_clean.parquet: 標準化長表 (date, station_id + 氣象變數 + 缺失旗標)
    2. weather_wide.parquet: 標準化寬表 (date x {station_id}_{var})
    """
    root = Path(project_root) if project_root is not None else get_project_root()
    raw_wx_dir = resolve_path(config, "raw_weather_dir", root)
    existing_csv = resolve_path(config, "existing_weather_clean_csv", root)
    out_long_parquet = resolve_path(config, "weather_clean_parquet", root)
    out_wide_parquet = resolve_path(config, "weather_wide_parquet", root)
    out_long_parquet.parent.mkdir(parents=True, exist_ok=True)

    if not force_rebuild and out_long_parquet.exists() and out_wide_parquet.exists():
        logger.info("偵測到既有標準化氣象主表，直接讀取：%s", out_long_parquet)
        return pd.read_parquet(out_long_parquet), pd.read_parquet(out_wide_parquet)

    if not raw_wx_dir.exists():
        raise FileNotFoundError(f"找不到原始氣象資料目錄：{raw_wx_dir}")

    csv_files = sorted(raw_wx_dir.glob("*_daily.csv"))
    if not csv_files:
        raise FileNotFoundError(f"目錄 {raw_wx_dir} 下找不到任何 *_daily.csv 檔案。")

    allowed_stations = set(config["stations"].keys())
    target_cols: List[str] = config["weather_cleaning"]["target_columns"]
    start_dt = pd.Timestamp(config["study_period"]["start_date"])
    end_dt = pd.Timestamp(config["study_period"]["end_date"])

    frames: List[pd.DataFrame] = []
    matched_files = 0

    for fp in csv_files:
        match = re.match(r"^([A-Za-z0-9]+)_\d{4}_daily\.csv$", fp.name)
        stn_id = match.group(1) if match else fp.name.split("_")[0]
        if stn_id not in allowed_stations:
            continue
        matched_files += 1
        df_part = load_and_clean_station_file(fp, stn_id, config)
        frames.append(df_part)

    logger.info(
        "共掃描 %d 個氣象 CSV 檔案，符合研究測站清單共 %d 個檔案。",
        len(csv_files),
        matched_files,
    )

    if not frames:
        raise ValueError(
            f"在 {raw_wx_dir} 中找不到任何屬於設定測站 {sorted(allowed_stations)} 的資料。"
        )

    df_all = pd.concat(frames, ignore_index=True)
    df_all = df_all[(df_all["date"] >= start_dt) & (df_all["date"] <= end_dt)].copy()

    # 若同測站同日有多筆檔案紀錄，取第一個非空觀測值
    df_all = (
        df_all.sort_values(["station_id", "date"])
        .groupby(["date", "station_id"], as_index=False)
        .first()
    )

    # 對每個測站對齊完整研究日曆 (2016-01-01 ~ 2025-12-31)，保留缺測為 NaN，絕不插補
    full_dates = pd.date_range(start_dt, end_dt, freq="D")
    aligned_panels: List[pd.DataFrame] = []
    for stn_id in config["stations"].keys():
        stn_meta = config["stations"][stn_id]
        sub = df_all[df_all["station_id"] == stn_id].set_index("date")
        sub = sub.reindex(full_dates)[target_cols].reset_index().rename(columns={"index": "date"})
        sub["station_id"] = stn_id
        sub["station_name"] = stn_meta["name"]
        sub["county"] = stn_meta["county"]
        aligned_panels.append(sub)

    df_long = pd.concat(aligned_panels, ignore_index=True)

    # 建立缺失旗標 (Missing Indicator)，供樹模型區分觀測缺值與真實零值
    for col in target_cols:
        df_long[f"{col}_isna"] = df_long[col].isna().astype("int8")

    ordered_cols = (
        ["date", "station_id", "station_name", "county"]
        + target_cols
        + [f"{c}_isna" for c in target_cols]
    )
    df_long = df_long[ordered_cols].sort_values(["station_id", "date"]).reset_index(drop=True)

    # 驗證主鍵唯一性
    dup_cnt = int(df_long.duplicated(subset=["date", "station_id"]).sum())
    if dup_cnt > 0:
        raise AssertionError(f"氣象清洗後存在 {dup_cnt} 筆重複主鍵！")

    if existing_csv.exists():
        validate_existing_weather_file(existing_csv, config, df_rebuilt_long=df_long)

    df_wide = build_weather_wide_table(df_long, config)

    df_long.to_parquet(out_long_parquet, index=False)
    df_wide.to_parquet(out_wide_parquet, index=False)
    logger.info(
        "已輸出標準化氣象長表：%s（%d 筆）與寬表：%s（%d 日 x %d 欄）",
        out_long_parquet,
        len(df_long),
        out_wide_parquet,
        len(df_wide),
        df_wide.shape[1],
    )
    return df_long, df_wide
