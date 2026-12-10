# -*- coding: utf-8 -*-
"""設定檔讀取與領域約束驗證模組。"""

from pathlib import Path
from typing import Any, Dict, Union
import pandas as pd
import yaml


REQUIRED_TOP_KEYS = [
    "project",
    "study_period",
    "paths",
    "crops",
    "markets",
    "stations",
    "crop_stations",
    "weather_cleaning",
    "forecast",
    "splits",
]


def get_project_root() -> Path:
    """回傳專案根目錄路徑（即 src/ 的上一層目錄）。"""
    return Path(__file__).resolve().parent.parent


def resolve_path(
    config: Dict[str, Any],
    path_key: str,
    project_root: Union[str, Path, None] = None,
) -> Path:
    """將 config['paths'] 中的相對路徑解析為絕對路徑。"""
    root = Path(project_root) if project_root is not None else get_project_root()
    raw_val = config["paths"][path_key]
    p = Path(raw_val)
    return p if p.is_absolute() else (root / p)


def validate_config(config: Dict[str, Any]) -> Dict[str, Any]:
    """驗證 YAML 設定檔完整性與核心領域約束條件。"""
    if not isinstance(config, dict):
        raise ValueError("設定檔格式錯誤：頂層必須為 YAML 映射物件 (dict)。")

    missing_keys = [k for k in REQUIRED_TOP_KEYS if k not in config]
    if missing_keys:
        raise KeyError(f"設定檔缺少必要區塊：{missing_keys}")

    # 強制將市場代號轉為字串，避免 YAML 將 '104' 解析為整數 104
    normalized_markets = {str(k).strip(): v for k, v in config["markets"].items()}
    config["markets"] = normalized_markets

    # 驗證研究期間約束 (2016-01-01 至 2025-12-31)
    start_dt = pd.Timestamp(config["study_period"]["start_date"])
    end_dt = pd.Timestamp(config["study_period"]["end_date"])
    if start_dt != pd.Timestamp("2016-01-01") or end_dt != pd.Timestamp("2025-12-31"):
        raise ValueError(
            f"違反研究期間約束：必須為 2016-01-01 至 2025-12-31，"
            f"目前設定為 {start_dt.date()} 至 {end_dt.date()}"
        )

    # 驗證負對照組 X69 不得配對任何台灣產區氣象站
    crop_stations = config["crop_stations"]
    if "X69" not in crop_stations or len(crop_stations["X69"]) != 0:
        raise ValueError(
            "違反負對照組領域約束：進口富士蘋果 (X69) 不得配對台灣產區氣象站，"
            "crop_stations['X69'] 必須為空串列 []。"
        )

    # 驗證所有作物皆有定義測站映射，且測站代碼皆存在於 stations
    defined_stations = set(config["stations"].keys())
    for crop_code in config["crops"].keys():
        if crop_code not in crop_stations:
            raise KeyError(f"作物代號 {crop_code} 缺少 crop_stations 映射設定。")
        invalid_stns = set(crop_stations[crop_code]) - defined_stations
        if invalid_stns:
            raise ValueError(
                f"作物 {crop_code} 映射了未定義的測站代號：{sorted(invalid_stns)}"
            )

    # 驗證時間切分無重疊且嚴格遞增
    splits = config["splits"]
    train_start = pd.Timestamp(splits["train"]["start"])
    train_end = pd.Timestamp(splits["train"]["end"])
    val_start = pd.Timestamp(splits["val"]["start"])
    val_end = pd.Timestamp(splits["val"]["end"])
    test_start = pd.Timestamp(splits["test"]["start"])
    test_end = pd.Timestamp(splits["test"]["end"])

    if not (train_start <= train_end < val_start <= val_end < test_start <= test_end):
        raise ValueError(
            "資料集時間切分必須嚴格依序遞增且不可重疊 (Train < Val < Test)。"
        )

    # 驗證預測視界設定
    expected_horizons = [1, 3, 7, 14]
    if list(config["forecast"]["horizons"]) != expected_horizons:
        raise ValueError(
            f"預測視界 forecast.horizons 必須為 {expected_horizons}，"
            f"目前為 {config['forecast']['horizons']}"
        )

    return config


def load_config(config_path: Union[str, Path, None] = None) -> Dict[str, Any]:
    """讀取並驗證 YAML 設定檔。"""
    if config_path is None:
        path = get_project_root() / "configs" / "config.yaml"
    else:
        path = Path(config_path)

    if not path.exists():
        raise FileNotFoundError(f"找不到設定檔：{path}")

    with open(path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    return validate_config(config)
