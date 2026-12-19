# -*- coding: utf-8 -*-
"""
農糧署批發市場交易行情清洗模組 (data/raw/agri/moa_*.json)

核心領域規則：
1. 民國年字串（如 '105.12.31'）轉換為西元日期（2016-12-31）。
2. 精確篩選研究作物代號（A1, P1, I1, R1, X69）與五大批發市場代號（104, 109, 241, 400, 800）。
3. 過濾無效價量：價格 <= 0 轉 NaN，交易量 < 0 轉 NaN。
4. 以交易量 (volume_kg) 加權彙整同一 (date, crop_code, market_code) 紀錄。
5. 嚴禁使用 ffill 或線性插補偽造週一與國定假日休市日紀錄。
"""

import json
import logging
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Union
import numpy as np
import pandas as pd

from src.config_loader import get_project_root, resolve_path

logger = logging.getLogger(__name__)


def roc_to_gregorian(roc_date_str: Any) -> pd.Timestamp:
    """將民國年日期字串（如 '105.12.31' 或 '105/12/31'）轉換為西元 pd.Timestamp。"""
    if roc_date_str is None or (isinstance(roc_date_str, float) and np.isnan(roc_date_str)):
        return pd.NaT

    text = str(roc_date_str).strip()
    if not text:
        return pd.NaT

    # 支援 '105.12.31'、'105/12/31'、'105-12-31' 格式
    match = re.match(r"^(\d{2,3})[./-](\d{1,2})[./-](\d{1,2})$", text)
    if match:
        roc_year = int(match.group(1))
        month = int(match.group(2))
        day = int(match.group(3))
    else:
        # 支援 7 碼連續數字格式，如 '1051231'
        match_compact = re.match(r"^(\d{3})(\d{2})(\d{2})$", text)
        if not match_compact:
            return pd.NaT
        roc_year = int(match_compact.group(1))
        month = int(match_compact.group(2))
        day = int(match_compact.group(3))

    gregorian_year = roc_year + 1911
    try:
        return pd.Timestamp(year=gregorian_year, month=month, day=day)
    except ValueError:
        return pd.NaT


def load_raw_agri_files(raw_agri_dir: Path) -> pd.DataFrame:
    """讀取目錄下所有 moa_*.json 原始交易行情檔案並合併為 DataFrame。"""
    if not raw_agri_dir.exists():
        raise FileNotFoundError(f"找不到原始農糧資料目錄：{raw_agri_dir}")

    json_files = sorted(raw_agri_dir.glob("moa_*.json"))
    if not json_files:
        raise FileNotFoundError(f"目錄 {raw_agri_dir} 下找不到任何 moa_*.json 檔案。")

    records: List[Dict[str, Any]] = []
    empty_files = 0

    for fp in json_files:
        with open(fp, "r", encoding="utf-8") as f:
            content = json.load(f)
        if isinstance(content, list):
            if len(content) == 0:
                empty_files += 1
            else:
                records.extend(content)
        elif isinstance(content, dict):
            # 相容部分 API 外層包一層 dict 的格式
            data_list = content.get("Data") or content.get("data") or []
            if len(data_list) == 0:
                empty_files += 1
            else:
                records.extend(data_list)

    logger.info(
        "共掃描 %d 個農糧 JSON 檔案（其中空檔 %d 個），載入原始紀錄 %d 筆。",
        len(json_files),
        empty_files,
        len(records),
    )

    if not records:
        raise ValueError("所有 moa_*.json 檔案皆無有效交易紀錄。")

    return pd.DataFrame(records)


def _weighted_agg_group(df_raw: pd.DataFrame) -> pd.DataFrame:
    """
    對相同 (date, crop_code, market_code) 的多筆紀錄執行交易量加權彙整。
    若同組內有效交易量總和 > 0，則以 volume_kg 加權平均各價格欄位；
    若有效交易量總和為 0 或 NaN，則退回有效價格的算術平均（不補造休市日）。
    """
    price_cols = ["upper_price", "middle_price", "lower_price", "avg_price"]
    group_keys = ["date", "crop_code", "market_code"]

    # 先取得每組第一個非空的作物與市場標準名稱
    meta_df = (
        df_raw.groupby(group_keys, as_index=False, sort=True)
        .agg(
            crop_name=("crop_name", "first"),
            market_name=("market_name", "first"),
            volume_kg=("volume_kg", lambda s: s.sum(min_count=1)),
            raw_record_count=("avg_price", "size"),
        )
    )

    # 向量化計算各價格欄位的交易量加權平均
    work = df_raw[group_keys + price_cols + ["volume_kg"]].copy()
    valid_vol = work["volume_kg"].where(work["volume_kg"] > 0, np.nan)

    weighted_results = {}
    for col in price_cols:
        valid_mask = work[col].notna() & valid_vol.notna()
        w_price = work[col].where(valid_mask, 0.0) * valid_vol.where(valid_mask, 0.0)
        w_vol = valid_vol.where(valid_mask, 0.0)

        tmp = pd.DataFrame(
            {
                "date": work["date"],
                "crop_code": work["crop_code"],
                "market_code": work["market_code"],
                "w_price": w_price,
                "w_vol": w_vol,
                "raw_price": work[col],
            }
        )
        grp = tmp.groupby(group_keys, as_index=False, sort=True).agg(
            sum_w_price=("w_price", "sum"),
            sum_w_vol=("w_vol", "sum"),
            fallback_mean=("raw_price", "mean"),
        )
        weighted_col = np.where(
            grp["sum_w_vol"] > 0,
            grp["sum_w_price"] / grp["sum_w_vol"],
            grp["fallback_mean"],
        )
        weighted_results[col] = weighted_col

    agg_df = meta_df.copy()
    for col in price_cols:
        agg_df[col] = weighted_results[col]

    # 欄位順序標準化
    ordered_cols = [
        "date",
        "crop_code",
        "crop_name",
        "market_code",
        "market_name",
        "upper_price",
        "middle_price",
        "lower_price",
        "avg_price",
        "volume_kg",
        "raw_record_count",
    ]
    return agg_df[ordered_cols]


def clean_market_records(df_raw: pd.DataFrame, config: Dict[str, Any]) -> pd.DataFrame:
    """清洗原始農糧交易資料 DataFrame 並執行交易量加權彙整。"""
    col_mapping = {
        "交易日期": "roc_date",
        "種類代碼": "category_code",
        "作物代號": "crop_code",
        "作物名稱": "crop_name",
        "市場代號": "market_code",
        "市場名稱": "market_name",
        "上價": "upper_price",
        "中價": "middle_price",
        "下價": "lower_price",
        "平均價": "avg_price",
        "交易量": "volume_kg",
    }

    df = df_raw.rename(columns=col_mapping).copy()
    required_cols = [
        "roc_date",
        "crop_code",
        "market_code",
        "upper_price",
        "middle_price",
        "lower_price",
        "avg_price",
        "volume_kg",
    ]
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise KeyError(f"農糧原始資料缺少必要欄位：{missing}")

    # 1. 代號去空白並精確篩選研究作物與五大市場
    df["crop_code"] = df["crop_code"].astype(str).str.strip()
    df["market_code"] = df["market_code"].astype(str).str.strip()

    allowed_crops = set(config["crops"].keys())
    allowed_markets = set(config["markets"].keys())
    df = df[
        df["crop_code"].isin(allowed_crops) & df["market_code"].isin(allowed_markets)
    ].copy()

    # 2. 民國年轉西元年並過濾研究期間 (2016-01-01 ~ 2025-12-31)
    df["date"] = df["roc_date"].map(roc_to_gregorian)
    invalid_date_cnt = int(df["date"].isna().sum())
    if invalid_date_cnt > 0:
        logger.warning("發現 %d 筆無法解析的民國日期紀錄，已剔除。", invalid_date_cnt)
    df = df[df["date"].notna()].copy()

    start_dt = pd.Timestamp(config["study_period"]["start_date"])
    end_dt = pd.Timestamp(config["study_period"]["end_date"])
    df = df[(df["date"] >= start_dt) & (df["date"] <= end_dt)].copy()

    # 標準化作物與市場中文名稱
    df["crop_name"] = df["crop_code"].map(lambda c: config["crops"][c]["name"])
    df["market_name"] = df["market_code"].map(lambda m: config["markets"][m]["name"])

    # 3. 無效價量過濾：價格 <= 0 轉 NaN，交易量 < 0 轉 NaN
    price_cols = ["upper_price", "middle_price", "lower_price", "avg_price"]
    for p_col in price_cols:
        df[p_col] = pd.to_numeric(df[p_col], errors="coerce")
        df.loc[df[p_col] <= 0, p_col] = np.nan

    df["volume_kg"] = pd.to_numeric(df["volume_kg"], errors="coerce")
    df.loc[df["volume_kg"] < 0, "volume_kg"] = np.nan

    # 4. 以交易量加權彙整 (date, crop_code, market_code)
    df_agg = _weighted_agg_group(df)

    # 剔除彙整後仍無有效平均價或交易量 <= 0 的無效交易列（絕不補造休市日）
    before_drop = len(df_agg)
    df_agg = df_agg[
        df_agg["avg_price"].notna()
        & (df_agg["avg_price"] > 0)
        & df_agg["volume_kg"].notna()
        & (df_agg["volume_kg"] > 0)
    ].copy()
    dropped_zero_cnt = before_drop - len(df_agg)
    if dropped_zero_cnt > 0:
        logger.info("已過濾 %d 筆無有效正價格或正交易量之紀錄。", dropped_zero_cnt)

    df_agg = df_agg.sort_values(["crop_code", "market_code", "date"]).reset_index(drop=True)

    # 驗證主鍵唯一性
    dup_cnt = int(df_agg.duplicated(subset=["date", "crop_code", "market_code"]).sum())
    if dup_cnt > 0:
        raise AssertionError(f"農糧清洗後存在 {dup_cnt} 筆重複主鍵！")

    return df_agg


def validate_existing_market_file(
    existing_path: Path,
    config: Dict[str, Any],
    df_rebuilt: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """讀取並驗證既有之清洗後農糧檔案；若同時提供重建資料則比對一致性。"""
    if existing_path.suffix.lower() == ".parquet":
        df_exist = pd.read_parquet(existing_path)
    else:
        df_exist = pd.read_csv(existing_path, dtype={"market_code": str, "市場代號": str})

    rename_map = {
        "交易日期": "date",
        "作物代號": "crop_code",
        "作物名稱": "crop_name",
        "市場代號": "market_code",
        "市場名稱": "market_name",
        "上價": "upper_price",
        "中價": "middle_price",
        "下價": "lower_price",
        "平均價": "avg_price",
        "交易量": "volume_kg",
    }
    df_exist = df_exist.rename(columns=rename_map).copy()
    df_exist["date"] = pd.to_datetime(df_exist["date"])

    if "crop_code" not in df_exist.columns:
        crop_by_en = {v["en_name"]: k for k, v in config["crops"].items()}
        crop_by_name = {v["name"]: k for k, v in config["crops"].items()}
        if "crop_en" in df_exist.columns:
            df_exist["crop_code"] = df_exist["crop_en"].map(crop_by_en)
        elif "crop_name" in df_exist.columns:
            df_exist["crop_code"] = df_exist["crop_name"].map(crop_by_name)
        else:
            raise KeyError("既有農糧檔案缺少作物代號欄位，且無 crop_en/crop_name 可對應")

    if "market_code" not in df_exist.columns:
        market_by_en = {v["en_name"]: k for k, v in config["markets"].items()}
        market_by_name = {v["name"]: k for k, v in config["markets"].items()}
        if "market_en" in df_exist.columns:
            df_exist["market_code"] = df_exist["market_en"].map(market_by_en)
        elif "market_name" in df_exist.columns:
            df_exist["market_name"] = df_exist["market_name"].astype(str).str.strip()
            df_exist["market_code"] = df_exist["market_name"].map(market_by_name)
        else:
            raise KeyError("既有農糧檔案缺少市場代號欄位，且無 market_en/market_name 可對應")

    df_exist["crop_code"] = df_exist["crop_code"].astype(str).str.strip()
    df_exist["market_code"] = df_exist["market_code"].astype(str).str.strip()

    start_dt = pd.Timestamp(config["study_period"]["start_date"])
    end_dt = pd.Timestamp(config["study_period"]["end_date"])
    df_exist = df_exist[
        df_exist["crop_code"].isin(set(config["crops"].keys()))
        & df_exist["market_code"].isin(set(config["markets"].keys()))
        & (df_exist["date"] >= start_dt)
        & (df_exist["date"] <= end_dt)
    ].copy()

    if "crop_name" not in df_exist.columns:
        df_exist["crop_name"] = df_exist["crop_code"].map(lambda c: config["crops"][c]["name"])
    if "market_name" not in df_exist.columns:
        df_exist["market_name"] = df_exist["market_code"].map(
            lambda m: config["markets"][m]["name"]
        )

    df_exist = df_exist.sort_values(["crop_code", "market_code", "date"]).reset_index(drop=True)

    if df_rebuilt is not None:
        merged = pd.merge(
            df_rebuilt[["date", "crop_code", "market_code", "avg_price", "volume_kg"]],
            df_exist[["date", "crop_code", "market_code", "avg_price", "volume_kg"]],
            on=["date", "crop_code", "market_code"],
            how="outer",
            suffixes=("_rebuilt", "_existing"),
            indicator=True,
        )
        both_cnt = int((merged["_merge"] == "both").sum())
        max_price_diff = (
            float((merged["avg_price_rebuilt"] - merged["avg_price_existing"]).abs().max())
            if both_cnt > 0
            else 0.0
        )
        logger.info(
            "既有農糧清洗檔一致性驗證：重建筆數=%d，既有筆數=%d，主鍵重疊=%d，平均價最大差異=%.4f 元/公斤",
            len(df_rebuilt),
            len(df_exist),
            both_cnt,
            max_price_diff,
        )

    return df_exist


def clean_market_data(
    config: Dict[str, Any],
    project_root: Optional[Union[str, Path]] = None,
    force_rebuild: bool = True,
) -> pd.DataFrame:
    """執行農糧交易行情完整清洗流程並輸出 market_clean.parquet。"""
    root = Path(project_root) if project_root is not None else get_project_root()
    raw_agri_dir = resolve_path(config, "raw_agri_dir", root)
    existing_csv = resolve_path(config, "existing_market_clean_csv", root)
    out_parquet = resolve_path(config, "market_clean_parquet", root)
    out_parquet.parent.mkdir(parents=True, exist_ok=True)

    if not force_rebuild and out_parquet.exists():
        logger.info("偵測到既有標準化市場主表，直接讀取：%s", out_parquet)
        return pd.read_parquet(out_parquet)

    if not force_rebuild and existing_csv.exists():
        logger.info("偵測到既有清洗 CSV，進行驗證並載入：%s", existing_csv)
        df_clean = validate_existing_market_file(existing_csv, config)
        df_clean.to_parquet(out_parquet, index=False)
        return df_clean

    df_raw = load_raw_agri_files(raw_agri_dir)
    df_clean = clean_market_records(df_raw, config)

    if existing_csv.exists():
        validate_existing_market_file(existing_csv, config, df_rebuilt=df_clean)

    df_clean.to_parquet(out_parquet, index=False)
    logger.info("已輸出標準化農糧市場主表：%s（共 %d 筆）", out_parquet, len(df_clean))
    return df_clean
