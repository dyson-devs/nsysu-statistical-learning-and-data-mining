# -*- coding: utf-8 -*-
"""
SHAP 可解釋性分析與農業氣象滯後期貢獻拆解模組
修復項目：
1. 嚴格互斥且窮盡 (MECE) 之三尺度氣象滯後窗口分類：
   - 先檢查長期窗口 (31_60d / 61_90d / 91_180d)，再檢查中期 (14d / 30d)，其餘為短期 (1–7日)，
     徹底杜絕 wx_precp_max_1d_31_60d 或 91_180d 被誤歸為短期，並保證三尺度佔比加總嚴格為 100.0%。
2. 動態對齊模型訓練特徵清單（相容視界分層門控 h <= 3 與 h >= 7 之不同維度）。
"""

from typing import Any, Dict, List, Tuple
import logging
import numpy as np
import pandas as pd
import shap


logger = logging.getLogger(__name__)


DOMAIN_WEATHER = "產區農業氣象特徵"
DOMAIN_CALENDAR = "日曆週期與農曆節慶"
DOMAIN_PRICE = "歷史價量與市場動態"

BUCKET_SHORT = "短期採收與物流干擾 (1–7日)"
BUCKET_MID = "中期果實發育與病害 (14–30日)"
BUCKET_LONG = "長期開花著果與復耕災害 (31–180日)"


def classify_feature_domain(feature_name: str) -> str:
    c = feature_name.lower()
    if c.startswith("wx_"):
        return DOMAIN_WEATHER
    if c.startswith("cal_"):
        return DOMAIN_CALENDAR
    return DOMAIN_PRICE


def classify_weather_lag_bucket(feature_name: str) -> str:
    """
    嚴格依時間尺度歸類氣象特徵（先長後中再短，避免 _1d_31_60d 等複合命名誤判）。
    """
    c = feature_name.lower()
    if not c.startswith("wx_"):
        return "非氣象特徵"
    if any(tok in c for tok in ("91_180d", "61_90d", "31_60d")):
        return BUCKET_LONG
    if any(tok in c for tok in ("_14d", "_30d")):
        return BUCKET_MID
    return BUCKET_SHORT


def _extract_model_feature_names(wrapper: Any, fallback_cols: List[str]) -> List[str]:
    if hasattr(wrapper, "feature_names_") and wrapper.feature_names_:
        return list(wrapper.feature_names_)
    raw = getattr(wrapper, "model", wrapper)
    for attr in ("feature_names_in_", "feature_name_", "feature_names_"):
        val = getattr(raw, attr, None)
        if val is not None and len(val) > 0:
            return list(val)
    return list(fallback_cols)


def compute_shap_analysis(
    trained_models: Dict[Tuple[str, str, int, str], Any],
    df: pd.DataFrame,
    feature_cols_map: Dict[str, List[str]],
    test_start: str = "2024-01-01",
    test_end: str = "2025-12-31",
    max_samples: int = 300,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    針對已訓練之 Tier 2 樹模型計算測試集 SHAP Values，輸出：
    1. shap_imp_df: 各作物、市場、視界之逐特徵平均絕對 SHAP 值與領域/滯後尺度標籤
    2. lag_contrib_df: 各特徵領域佔比及氣象內部短/中/長期滯後窗口佔比（嚴格加總 100%）
    """
    if not trained_models:
        return pd.DataFrame(), pd.DataFrame()

    from src.models.trainer import add_seasonal_lifecycle_features, classify_feature_columns, select_weather_cols_for_horizon
    work_df = add_seasonal_lifecycle_features(df)
    work_df["date"] = pd.to_datetime(work_df["date"])
    fmap = classify_feature_columns(work_df)
    tier1_cols = fmap["tier1_cols"]
    all_wx_cols = fmap["weather_cols"]

    imp_records: List[Dict[str, Any]] = []
    lag_records: List[Dict[str, Any]] = []

    for key, wrapper in sorted(trained_models.items()):
        if len(key) != 4:
            continue
        crop, market, h, tag = key
        if tag != "Tier2" or crop == "X69":
            continue

        sub = work_df[
            (work_df["crop_code"] == crop)
            & (work_df["market_code"] == market)
            & (work_df["date"] >= pd.Timestamp(test_start))
            & (work_df["date"] <= pd.Timestamp(test_end))
        ].copy()

        if sub.empty:
            continue
        if len(sub) > max_samples:
            sub = sub.tail(max_samples).copy()

        fallback_cols = tier1_cols + select_weather_cols_for_horizon(all_wx_cols, int(h))
        model_cols = _extract_model_feature_names(wrapper, fallback_cols)
        missing = [c for c in model_cols if c not in sub.columns]
        if missing:
            logger.warning(f"略過 SHAP ({crop}, {market}, h={h})，缺少特徵：{missing[:3]}")
            continue

        X_eval = sub[model_cols]
        raw_model = getattr(wrapper, "model", wrapper)

        try:
            explainer = shap.TreeExplainer(raw_model)
            shap_vals = explainer.shap_values(X_eval)
            if isinstance(shap_vals, list):
                shap_vals = shap_vals[0]
            shap_arr = np.asarray(shap_vals, dtype=float)
        except Exception as exc:
            logger.warning(f"TreeExplainer 計算失敗 ({crop}, {market}, h={h}): {exc}")
            continue

        mean_abs = np.mean(np.abs(shap_arr), axis=0)
        total_shap = float(np.sum(mean_abs))
        if total_shap <= 1e-12:
            continue

        dom_sums = {DOMAIN_PRICE: 0.0, DOMAIN_CALENDAR: 0.0, DOMAIN_WEATHER: 0.0}
        wx_bucket_sums = {BUCKET_SHORT: 0.0, BUCKET_MID: 0.0, BUCKET_LONG: 0.0}

        for feat_name, val in zip(model_cols, mean_abs):
            v = float(val)
            dom = classify_feature_domain(feat_name)
            bucket = classify_weather_lag_bucket(feat_name)
            dom_sums[dom] = dom_sums.get(dom, 0.0) + v
            if dom == DOMAIN_WEATHER:
                wx_bucket_sums[bucket] = wx_bucket_sums.get(bucket, 0.0) + v

            imp_records.append({
                "crop_code": crop,
                "market_code": market,
                "horizon": int(h),
                "feature": feat_name,
                "feature_domain": dom,
                "weather_lag_bucket": bucket,
                "mean_abs_shap": v,
                "shap_share_pct": v / total_shap * 100.0,
            })

        wx_total = dom_sums[DOMAIN_WEATHER]
        if wx_total > 1e-12:
            s_pct = wx_bucket_sums[BUCKET_SHORT] / wx_total * 100.0
            m_pct = wx_bucket_sums[BUCKET_MID] / wx_total * 100.0
            l_pct = wx_bucket_sums[BUCKET_LONG] / wx_total * 100.0
        else:
            s_pct, m_pct, l_pct = 0.0, 0.0, 0.0

        lag_records.append({
            "crop_code": crop,
            "market_code": market,
            "horizon": int(h),
            "price_domain_share_pct": dom_sums[DOMAIN_PRICE] / total_shap * 100.0,
            "calendar_domain_share_pct": dom_sums[DOMAIN_CALENDAR] / total_shap * 100.0,
            "weather_domain_share_pct": wx_total / total_shap * 100.0,
            "weather_short_1_7d_share_of_weather_pct": s_pct,
            "weather_mid_14_30d_share_of_weather_pct": m_pct,
            "weather_long_31_90d_share_of_weather_pct": l_pct,
        })

    return pd.DataFrame(imp_records), pd.DataFrame(lag_records)

categorize_feature_domain = classify_feature_domain
categorize_weather_lag_bucket = classify_weather_lag_bucket
