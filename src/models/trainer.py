# -*- coding: utf-8 -*-
"""
時間序列模型訓練器 (Time Series Trainer)
負責：
1. 嚴格特徵白名單與防洩漏過濾（徹底排除 y_target_*、y_return_* 與原始測站共線欄位）。
2. 嚴格因果產季生命週期特徵（days_since_season_start 等），協助季節性果品（如愛文芒果 R1）區分產季阶段。
3. 視界分層氣象特徵門控 (Horizon-Specific Weather Gating)：
   - 短視界 (h <= 3)：僅納入短期採收與物流干擾特徵 (1–7日)，過濾慢變數雜訊。
   - 中長視界 (h >= 7)：納入完整多尺度氣象特徵 (1–180日)，捕捉開花著果與復耕供給斷層。
4. 對數報酬率目標 + LightGBM & CatBoost 雙模型等權集成 + 保形分位數校準 (CQR)。
"""

import re
from typing import Any, Dict, List, Optional, Tuple
import logging
import numpy as np
import pandas as pd

from src.models.baselines import PersistenceBaseline, SeasonalNaiveBaseline
from src.models.tree_models import MultiTreeModelRunner, QuantileLightGBMWrapper
from src.evaluation.metrics import (
    compute_regression_metrics,
    compute_interval_metrics,
    diebold_mariano_test,
)

logger = logging.getLogger(__name__)


NON_FEATURE_PREFIXES = (
    "y_target_",
    "y_return_",
    "target_",
    "horizon_calendar_days",
    "future_",
    "label_",
    "pred_",
    "wx_station_avail",
)

NON_FEATURE_COLS = {
    "date",
    "crop_code",
    "crop_name",
    "market_code",
    "market_name",
    "split",
    "year",
    "raw_record_count",
    "active_market_count",
    "is_holiday",
    "is_market_open",
}

RAW_STATION_COL_PATTERN = re.compile(
    r"^[A-Za-z0-9]{6}_(StnPres|Tx|TxMaxAbs|TxMinAbs|RH|RHMin|WS|WSGust|Precp|SunShine|GloblRad)$"
)

REGULARIZED_TREE_PARAMS: Dict[str, Dict[str, Any]] = {
    "lightgbm": {
        "n_estimators": 1000,
        "learning_rate": 0.025,
        "num_leaves": 23,
        "max_depth": 5,
        "min_child_samples": 35,
        "subsample": 0.8,
        "subsample_freq": 1,
        "colsample_bytree": 0.7,
        "reg_alpha": 0.2,
        "reg_lambda": 2.0,
        "random_state": 42,
        "n_jobs": -1,
        "verbose": -1,
    },
    "xgboost": {
        "n_estimators": 1000,
        "learning_rate": 0.025,
        "max_depth": 5,
        "min_child_weight": 15,
        "subsample": 0.8,
        "colsample_bytree": 0.7,
        "reg_alpha": 0.2,
        "reg_lambda": 2.0,
        "random_state": 42,
        "n_jobs": -1,
        "tree_method": "hist",
    },
    "catboost": {
        "iterations": 1000,
        "learning_rate": 0.03,
        "depth": 5,
        "l2_leaf_reg": 5.0,
        "random_seed": 42,
        "verbose": False,
        "thread_count": -1,
    },
}


def add_seasonal_lifecycle_features(df: pd.DataFrame, gap_reset_days: int = 30) -> pd.DataFrame:
    """
    嚴格因果計算產季生命週期特徵（<= t）：
    當相鄰交易日日曆間隔超過 gap_reset_days（如愛文芒果 R1 跨年休產期）時視為新產季開市，
    計算截至當日 t 為止已開市天數、開季初期旗標與季末尾貨階段旗標。
    """
    out = df.copy()
    out["date"] = pd.to_datetime(out["date"])
    sort_cols = ["crop_code", "market_code", "date"] if "market_code" in out.columns else ["crop_code", "date"]
    grp_cols = ["crop_code", "market_code"] if "market_code" in out.columns else ["crop_code"]
    out = out.sort_values(sort_cols).reset_index(drop=True)

    gap_days = out.groupby(grp_cols)["date"].diff().dt.days
    is_new_season = (gap_days.isna() | (gap_days > gap_reset_days)).astype(int)
    season_id = is_new_season.groupby([out[c] for c in grp_cols]).cumsum()

    season_start_date = out.groupby(grp_cols + [season_id])["date"].transform("first")
    days_since_start = (out["date"] - season_start_date).dt.days.astype("float64")

    out["season_days_since_start"] = days_since_start
    out["season_is_opening_14d"] = (days_since_start <= 14.0).astype("float64")
    out["season_is_late_150d"] = (days_since_start >= 150.0).astype("float64")
    return out


def is_short_term_weather_col(col_name: str) -> bool:
    """
    判斷氣象特徵是否屬於短期採收與物流干擾尺度 (1–7日)。
    注意：先排除 14d / 30d / 31_60d / 61_90d / 91_180d 避免子字串誤判。
    """
    c = col_name.lower()
    if not c.startswith("wx_"):
        return False
    long_or_mid_tokens = ("91_180d", "61_90d", "31_60d", "_14d", "_30d")
    if any(tok in c for tok in long_or_mid_tokens):
        return False
    return True


def select_weather_cols_for_horizon(weather_cols: List[str], horizon: int) -> List[str]:
    """
    視界分層氣象特徵門控 (Horizon-Specific Weather Gating)：
    - h <= 3：僅保留短期採收與物流干擾氣象特徵 (1–7日)，避免長期慢變數稀釋短線樹分裂。
    - h >= 7：保留完整多尺度氣象特徵 (1–180日)。
    """
    if int(horizon) <= 3:
        gated = [c for c in weather_cols if is_short_term_weather_col(c)]
        return gated if gated else list(weather_cols)
    return list(weather_cols)


def classify_feature_columns(df: pd.DataFrame) -> Dict[str, List[str]]:
    """
    將特徵寬表的欄位嚴格分類為：
    - price_cols: 歷史價量、動能、波動、空間價差、產季階段特徵
    - calendar_cols: 國曆週期與台灣農曆節慶特徵 (cal_*)
    - weather_cols: 產區多尺度農業氣象特徵 (wx_*)
    """
    price_cols: List[str] = []
    calendar_cols: List[str] = []
    weather_cols: List[str] = []

    for col in df.columns:
        col_low = col.lower()
        if col in NON_FEATURE_COLS or col_low in NON_FEATURE_COLS:
            continue
        if any(col_low.startswith(p) for p in NON_FEATURE_PREFIXES):
            continue
        if RAW_STATION_COL_PATTERN.match(col):
            continue
        if not pd.api.types.is_numeric_dtype(df[col]):
            continue

        if col_low.startswith("cal_"):
            calendar_cols.append(col)
        elif col_low.startswith("wx_"):
            weather_cols.append(col)
        else:
            price_cols.append(col)

    return {
        "price_cols": price_cols,
        "calendar_cols": calendar_cols,
        "weather_cols": weather_cols,
        "tier1_cols": price_cols + calendar_cols,
        "tier2_cols": price_cols + calendar_cols + weather_cols,
    }


def ensure_horizon_targets(
    df: pd.DataFrame,
    horizons: List[int] = [1, 3, 7, 14],
    price_col: str = "avg_price",
) -> pd.DataFrame:
    """
    確認資料集中存在 y_target_h{h} 與因果產季生命週期特徵。
    """
    out = add_seasonal_lifecycle_features(df)
    for h in horizons:
        target_col = f"y_target_h{h}"
        if target_col not in out.columns:
            out[target_col] = out.groupby(["crop_code", "market_code"])[price_col].shift(-h)
    return out


def compute_log_return_series(df: pd.DataFrame, target_col: str, base_col: str = "avg_price") -> pd.Series:
    """計算對數報酬率 r_{t+h} = ln(y_{t+h} / y_t)。"""
    y_fut = pd.to_numeric(df[target_col], errors="coerce")
    y_cur = pd.to_numeric(df[base_col], errors="coerce")
    valid = (y_fut > 0) & (y_cur > 0)
    res = pd.Series(np.nan, index=df.index, dtype="float64")
    res[valid] = np.log(y_fut[valid] / y_cur[valid])
    return res


def reconstruct_price_from_log_return(
    base_prices: np.ndarray,
    pred_log_returns: np.ndarray,
    clip_low: float = -1.2,
    clip_high: float = 1.2,
) -> np.ndarray:
    """將模型預測之對數報酬率還原為實際批發均價 y_hat_{t+h} = y_t * exp(r_hat_{t+h})。"""
    clipped_r = np.clip(np.asarray(pred_log_returns, dtype=float), clip_low, clip_high)
    return np.asarray(base_prices, dtype=float) * np.exp(clipped_r)


def predict_lgb_cat_ensemble(runner: MultiTreeModelRunner, X: pd.DataFrame) -> np.ndarray:
    """
    在對數報酬率空間計算 LightGBM + CatBoost 雙模型等權集成預測；
    若其中一模型未啟用則自動退回可用模型預測。
    """
    avail = runner.wrappers
    if "lightgbm" in avail and "catboost" in avail:
        r_lgb = avail["lightgbm"].predict(X)
        r_cat = avail["catboost"].predict(X)
        return 0.5 * r_lgb + 0.5 * r_cat
    return runner.predict(X)


class TimeSeriesTrainer:
    """
    多作物、多市場、多預測視界之時間序列消融實驗訓練器（視界門控 + 雙模型集成 + CQR 區間校準）。
    """

    def __init__(
        self,
        train_start: str = "2016-01-01",
        train_end: str = "2022-12-31",
        val_start: str = "2023-01-01",
        val_end: str = "2023-12-31",
        test_start: str = "2024-01-01",
        test_end: str = "2025-12-31",
        horizons: Optional[List[int]] = None,
        model_types: Tuple[str, ...] = ("lightgbm", "xgboost", "catboost"),
        custom_params: Optional[Dict[str, Dict[str, Any]]] = None,
        early_stopping_rounds: int = 50,
    ):
        self.train_start = pd.Timestamp(train_start)
        self.train_end = pd.Timestamp(train_end)
        self.val_start = pd.Timestamp(val_start)
        self.val_end = pd.Timestamp(val_end)
        self.test_start = pd.Timestamp(test_start)
        self.test_end = pd.Timestamp(test_end)
        self.horizons = horizons or [1, 3, 7, 14]
        self.model_types = model_types

        merged_params: Dict[str, Dict[str, Any]] = {
            k: dict(v) for k, v in REGULARIZED_TREE_PARAMS.items()
        }
        if custom_params:
            for k, v in custom_params.items():
                merged_params.setdefault(k, {}).update(v)
        self.custom_params = merged_params
        self.early_stopping_rounds = early_stopping_rounds

        self.trained_models: Dict[Tuple[str, str, int, str], Any] = {}
        self.quantile_models: Dict[Tuple[str, str, int], QuantileLightGBMWrapper] = {}

    def split_by_date(
        self, df: pd.DataFrame
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        dates = pd.to_datetime(df["date"])
        train_df = df[(dates >= self.train_start) & (dates <= self.train_end)].copy()
        val_df = df[(dates >= self.val_start) & (dates <= self.val_end)].copy()
        test_df = df[(dates >= self.test_start) & (dates <= self.test_end)].copy()
        return train_df, val_df, test_df

    def _refresh_feature_map(
        self, df: pd.DataFrame, feature_cols_map: Dict[str, List[str]]
    ) -> Dict[str, List[str]]:
        """將動態加入之因果產季特徵同步納入 tier1 / tier2 欄位清單。"""
        latest_map = classify_feature_columns(df)
        extra_seasonal = [c for c in latest_map["price_cols"] if c not in feature_cols_map["price_cols"]]
        if not extra_seasonal:
            return feature_cols_map
        p_cols = feature_cols_map["price_cols"] + extra_seasonal
        c_cols = feature_cols_map["calendar_cols"]
        w_cols = feature_cols_map["weather_cols"]
        return {
            "price_cols": p_cols,
            "calendar_cols": c_cols,
            "weather_cols": w_cols,
            "tier1_cols": p_cols + c_cols,
            "tier2_cols": p_cols + c_cols + w_cols,
        }

    def run_expanding_window_cv(
        self,
        df: pd.DataFrame,
        feature_cols_map: Dict[str, List[str]],
        cv_val_years: Optional[List[int]] = None,
        target_crops: Optional[List[str]] = None,
        target_markets: Optional[List[str]] = None,
    ) -> pd.DataFrame:
        cv_years = cv_val_years or [2019, 2020, 2021, 2022, 2023]
        df = ensure_horizon_targets(df, self.horizons)
        fmap = self._refresh_feature_map(df, feature_cols_map)
        df["date"] = pd.to_datetime(df["date"])
        df["_year"] = df["date"].dt.year

        crops = target_crops or sorted(df["crop_code"].unique().tolist())
        markets = target_markets or sorted(df["market_code"].unique().tolist())

        tier1_cols = fmap["tier1_cols"]
        all_weather_cols = fmap["weather_cols"]

        cv_records: List[Dict[str, Any]] = []

        for crop in crops:
            for market in markets:
                sub = df[(df["crop_code"] == crop) & (df["market_code"] == market)].copy()
                if len(sub) < 120:
                    continue

                for h in self.horizons:
                    target_col = f"y_target_h{h}"
                    valid_sub = sub.dropna(subset=[target_col, "avg_price"]).copy()
                    valid_sub = valid_sub[
                        (valid_sub[target_col] > 0) & (valid_sub["avg_price"] > 0)
                    ].copy()
                    if len(valid_sub) < 100:
                        continue

                    valid_sub["_log_ret"] = compute_log_return_series(valid_sub, target_col)
                    gated_wx = select_weather_cols_for_horizon(all_weather_cols, h)
                    tier2_cols_h = tier1_cols + gated_wx

                    for fold_idx, val_year in enumerate(cv_years, start=1):
                        tr = valid_sub[valid_sub["_year"] < val_year]
                        va = valid_sub[valid_sub["_year"] == val_year]
                        if len(tr) < 60 or len(va) < 15:
                            continue

                        r_min = float(np.nanpercentile(tr["_log_ret"], 0.1)) - 0.15
                        r_max = float(np.nanpercentile(tr["_log_ret"], 99.9)) + 0.15
                        clip_lo = min(r_min, -1.2)
                        clip_hi = max(r_max, 1.2)

                        m_t1 = MultiTreeModelRunner(
                            model_types=("lightgbm", "catboost"),
                            custom_params=self.custom_params,
                            early_stopping_rounds=self.early_stopping_rounds,
                        ).fit(tr[tier1_cols], tr["_log_ret"], va[tier1_cols], va["_log_ret"])

                        m_t2 = MultiTreeModelRunner(
                            model_types=("lightgbm", "catboost"),
                            custom_params=self.custom_params,
                            early_stopping_rounds=self.early_stopping_rounds,
                        ).fit(tr[tier2_cols_h], tr["_log_ret"], va[tier2_cols_h], va["_log_ret"])

                        y_true = va[target_col].to_numpy(dtype=float)
                        base_va = va["avg_price"].to_numpy(dtype=float)
                        p_t1 = reconstruct_price_from_log_return(
                            base_va, predict_lgb_cat_ensemble(m_t1, va[tier1_cols]), clip_lo, clip_hi
                        )
                        p_t2 = reconstruct_price_from_log_return(
                            base_va, predict_lgb_cat_ensemble(m_t2, va[tier2_cols_h]), clip_lo, clip_hi
                        )

                        met_t1 = compute_regression_metrics(y_true, p_t1)
                        met_t2 = compute_regression_metrics(y_true, p_t2)

                        mae_gain_pct = (
                            (met_t1["MAE"] - met_t2["MAE"]) / met_t1["MAE"] * 100.0
                            if met_t1["MAE"] > 1e-8
                            else 0.0
                        )

                        cv_records.append({
                            "fold": fold_idx,
                            "train_years": f"2016-{val_year - 1}",
                            "val_year": val_year,
                            "crop_code": crop,
                            "market_code": market,
                            "horizon": h,
                            "n_train": len(tr),
                            "n_val": len(va),
                            "tier1_mae": met_t1["MAE"],
                            "tier2_mae": met_t2["MAE"],
                            "tier1_rmse": met_t1["RMSE"],
                            "tier2_rmse": met_t2["RMSE"],
                            "mae_improvement_pct": mae_gain_pct,
                        })

        return pd.DataFrame(cv_records)

    def run_ablation_experiment(
        self,
        df: pd.DataFrame,
        feature_cols_map: Dict[str, List[str]],
        target_crops: Optional[List[str]] = None,
        target_markets: Optional[List[str]] = None,
        train_quantiles: bool = True,
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        df = ensure_horizon_targets(df, self.horizons)
        fmap = self._refresh_feature_map(df, feature_cols_map)
        df["date"] = pd.to_datetime(df["date"])

        crops = target_crops or sorted(df["crop_code"].unique().tolist())
        markets = target_markets or sorted(df["market_code"].unique().tolist())

        tier1_cols = fmap["tier1_cols"]
        all_weather_cols = fmap["weather_cols"]

        all_results: List[Dict[str, Any]] = []
        model_comparisons: List[Dict[str, Any]] = []
        all_predictions: List[pd.DataFrame] = []

        for crop in crops:
            for market in markets:
                sub = df[(df["crop_code"] == crop) & (df["market_code"] == market)].copy()
                sub = sub.sort_values("date").reset_index(drop=True)
                if len(sub) < 150:
                    logger.warning(f"略過樣本數不足之組合: crop={crop}, market={market} (n={len(sub)})")
                    continue

                for h in self.horizons:
                    target_col = f"y_target_h{h}"
                    sub_h = sub.dropna(subset=[target_col, "avg_price"]).copy()
                    sub_h = sub_h[(sub_h[target_col] > 0) & (sub_h["avg_price"] > 0)].copy()
                    sub_h["_log_ret"] = compute_log_return_series(sub_h, target_col)

                    gated_wx = select_weather_cols_for_horizon(all_weather_cols, h)
                    tier2_cols_h = tier1_cols + gated_wx

                    train_df, val_df, test_df = self.split_by_date(sub_h)

                    if len(train_df) < 80 or len(test_df) < 20:
                        logger.warning(
                            f"切分後樣本數不足: crop={crop}, market={market}, h={h} "
                            f"(train={len(train_df)}, val={len(val_df)}, test={len(test_df)})"
                        )
                        continue

                    r_train = train_df["_log_ret"]
                    r_val = val_df["_log_ret"] if len(val_df) > 0 else None
                    y_test = test_df[target_col].to_numpy(dtype=float)
                    base_test = test_df["avg_price"].to_numpy(dtype=float)

                    r_min = float(np.nanpercentile(r_train, 0.1)) - 0.15
                    r_max = float(np.nanpercentile(r_train, 99.9)) + 0.15
                    clip_lo = min(r_min, -1.2)
                    clip_hi = max(r_max, 1.2)

                    # Tier 0: Naive 基準
                    avail_hist = sub[sub["date"] <= self.test_end].copy()
                    pers_model = PersistenceBaseline().fit(train_df)
                    seas_model = SeasonalNaiveBaseline(horizon=h).fit(avail_hist)

                    pred_pers = pers_model.predict(test_df)
                    pred_seas = seas_model.predict(test_df)

                    met_pers = compute_regression_metrics(y_test, pred_pers)
                    met_seas = compute_regression_metrics(y_test, pred_seas)

                    all_results.append({
                        "crop_code": crop,
                        "market_code": market,
                        "horizon": h,
                        "tier": "Tier0_Persistence",
                        "model_name": "Persistence",
                        "n_train": len(train_df),
                        "n_val": len(val_df),
                        "n_test": len(test_df),
                        **met_pers,
                        "PICP_80": np.nan,
                        "MPIW_80": np.nan,
                        "Pinball_Loss": np.nan,
                    })
                    all_results.append({
                        "crop_code": crop,
                        "market_code": market,
                        "horizon": h,
                        "tier": "Tier0_SeasonalNaive",
                        "model_name": "SeasonalNaive",
                        "n_train": len(train_df),
                        "n_val": len(val_df),
                        "n_test": len(test_df),
                        **met_seas,
                        "PICP_80": np.nan,
                        "MPIW_80": np.nan,
                        "Pinball_Loss": np.nan,
                    })

                    # Tier 1: Price + Calendar (LGB + CatBoost 雙模型集成)
                    runner_t1 = MultiTreeModelRunner(
                        model_types=self.model_types,
                        custom_params=self.custom_params,
                        early_stopping_rounds=self.early_stopping_rounds,
                    ).fit(
                        train_df[tier1_cols],
                        r_train,
                        val_df[tier1_cols] if len(val_df) > 0 else None,
                        r_val,
                    )
                    pred_t1_ens = reconstruct_price_from_log_return(
                        base_test, predict_lgb_cat_ensemble(runner_t1, test_df[tier1_cols]), clip_lo, clip_hi
                    )
                    pred_t1_lgb = reconstruct_price_from_log_return(
                        base_test,
                        runner_t1.predict(test_df[tier1_cols], model_name="lightgbm"),
                        clip_lo,
                        clip_hi,
                    )
                    met_t1_ens = compute_regression_metrics(y_test, pred_t1_ens)
                    t1_model_label = (
                        "Ensemble(LGB+CatBoost)"
                        if ("lightgbm" in runner_t1.wrappers and "catboost" in runner_t1.wrappers)
                        else runner_t1.best_model_name_
                    )

                    self.trained_models[(crop, market, h, "Tier1")] = runner_t1.best_model

                    all_results.append({
                        "crop_code": crop,
                        "market_code": market,
                        "horizon": h,
                        "tier": "Tier1_NoWeather",
                        "model_name": t1_model_label,
                        "n_train": len(train_df),
                        "n_val": len(val_df),
                        "n_test": len(test_df),
                        **met_t1_ens,
                        "PICP_80": np.nan,
                        "MPIW_80": np.nan,
                        "Pinball_Loss": np.nan,
                    })

                    # Tier 2: Price + Calendar + Gated Weather (LGB + CatBoost 雙模型集成)
                    runner_t2 = MultiTreeModelRunner(
                        model_types=self.model_types,
                        custom_params=self.custom_params,
                        early_stopping_rounds=self.early_stopping_rounds,
                    ).fit(
                        train_df[tier2_cols_h],
                        r_train,
                        val_df[tier2_cols_h] if len(val_df) > 0 else None,
                        r_val,
                    )
                    pred_t2_ens = reconstruct_price_from_log_return(
                        base_test, predict_lgb_cat_ensemble(runner_t2, test_df[tier2_cols_h]), clip_lo, clip_hi
                    )
                    pred_t2_lgb = reconstruct_price_from_log_return(
                        base_test,
                        runner_t2.predict(test_df[tier2_cols_h], model_name="lightgbm"),
                        clip_lo,
                        clip_hi,
                    )
                    met_t2_ens = compute_regression_metrics(y_test, pred_t2_ens)
                    t2_model_label = (
                        "Ensemble(LGB+CatBoost)"
                        if ("lightgbm" in runner_t2.wrappers and "catboost" in runner_t2.wrappers)
                        else runner_t2.best_model_name_
                    )

                    self.trained_models[(crop, market, h, "Tier2")] = runner_t2.best_model
                    if "lightgbm" in runner_t2.wrappers:
                        self.trained_models[(crop, market, h, "Tier2_lgb")] = runner_t2.wrappers["lightgbm"]

                    # 保形分位數回歸校準 (CQR)
                    if train_quantiles:
                        q_model = QuantileLightGBMWrapper(
                            quantiles=(0.1, 0.5, 0.9),
                            params=self.custom_params.get("lightgbm"),
                            early_stopping_rounds=self.early_stopping_rounds,
                        ).fit(
                            train_df[tier2_cols_h],
                            r_train,
                            val_df[tier2_cols_h] if len(val_df) > 0 else None,
                            r_val,
                        )
                        q_test_r = q_model.predict_intervals(test_df[tier2_cols_h])

                        cqr_margin_r = 0.0
                        if len(val_df) >= 15 and r_val is not None:
                            q_val_r = q_model.predict_intervals(val_df[tier2_cols_h])
                            r_va_arr = r_val.to_numpy(dtype=float)
                            conf_scores = np.maximum(
                                q_val_r["pred_q10"].to_numpy() - r_va_arr,
                                r_va_arr - q_val_r["pred_q90"].to_numpy(),
                            )
                            conf_scores = conf_scores[np.isfinite(conf_scores)]
                            if len(conf_scores) > 0:
                                q_level = min(1.0, np.ceil((len(conf_scores) + 1) * 0.80) / len(conf_scores))
                                cqr_margin_r = float(np.quantile(conf_scores, q_level))

                        cal_r10 = q_test_r["pred_q10"].to_numpy(dtype=float) - cqr_margin_r
                        cal_r50 = q_test_r["pred_q50"].to_numpy(dtype=float)
                        cal_r90 = q_test_r["pred_q90"].to_numpy(dtype=float) + cqr_margin_r

                        pred_q10 = reconstruct_price_from_log_return(base_test, cal_r10, clip_lo, clip_hi)
                        pred_q50 = reconstruct_price_from_log_return(base_test, cal_r50, clip_lo, clip_hi)
                        pred_q90 = reconstruct_price_from_log_return(base_test, cal_r90, clip_lo, clip_hi)

                        q_sorted = np.sort(np.column_stack([pred_q10, pred_q50, pred_q90]), axis=1)
                        q_preds = pd.DataFrame({
                            "pred_q10": q_sorted[:, 0],
                            "pred_q50": q_sorted[:, 1],
                            "pred_q90": q_sorted[:, 2],
                        })

                        int_metrics = compute_interval_metrics(
                            y_true=y_test,
                            y_lower=q_preds["pred_q10"].to_numpy(),
                            y_median=q_preds["pred_q50"].to_numpy(),
                            y_upper=q_preds["pred_q90"].to_numpy(),
                        )
                        self.quantile_models[(crop, market, h)] = q_model
                    else:
                        q_preds = pd.DataFrame({
                            "pred_q10": np.full(len(test_df), np.nan),
                            "pred_q50": pred_t2_ens,
                            "pred_q90": np.full(len(test_df), np.nan),
                        })
                        int_metrics = {"PICP_80": np.nan, "MPIW_80": np.nan, "Pinball_Loss": np.nan}

                    all_results.append({
                        "crop_code": crop,
                        "market_code": market,
                        "horizon": h,
                        "tier": "Tier2_WithWeather",
                        "model_name": t2_model_label,
                        "n_train": len(train_df),
                        "n_val": len(val_df),
                        "n_test": len(test_df),
                        **met_t2_ens,
                        **int_metrics,
                    })

                    for m_type in self.model_types:
                        p_m1 = reconstruct_price_from_log_return(
                            base_test,
                            runner_t1.predict(test_df[tier1_cols], model_name=m_type),
                            clip_lo,
                            clip_hi,
                        )
                        p_m2 = reconstruct_price_from_log_return(
                            base_test,
                            runner_t2.predict(test_df[tier2_cols_h], model_name=m_type),
                            clip_lo,
                            clip_hi,
                        )
                        m1_test = compute_regression_metrics(y_test, p_m1)
                        m2_test = compute_regression_metrics(y_test, p_m2)
                        dm_m = diebold_mariano_test(y_test, p_m1, p_m2, h=h)
                        model_comparisons.append({
                            "crop_code": crop,
                            "market_code": market,
                            "horizon": h,
                            "model_type": m_type,
                            "tier1_val_mae": runner_t1.val_scores[m_type]["val_mae"],
                            "tier2_val_mae": runner_t2.val_scores[m_type]["val_mae"],
                            "tier1_test_mae": m1_test["MAE"],
                            "tier2_test_mae": m2_test["MAE"],
                            "tier1_test_rmse": m1_test["RMSE"],
                            "tier2_test_rmse": m2_test["RMSE"],
                            "mae_gain_pct": (m1_test["MAE"] - m2_test["MAE"]) / max(m1_test["MAE"], 1e-8) * 100.0,
                            "dm_stat": dm_m["dm_stat"],
                            "dm_p_value": dm_m["p_value_two_sided"],
                        })

                    if "lightgbm" in runner_t1.wrappers and "catboost" in runner_t1.wrappers:
                        dm_ens = diebold_mariano_test(y_test, pred_t1_ens, pred_t2_ens, h=h)
                        model_comparisons.append({
                            "crop_code": crop,
                            "market_code": market,
                            "horizon": h,
                            "model_type": "ensemble_lgb_cat",
                            "tier1_val_mae": min(
                                runner_t1.val_scores["lightgbm"]["val_mae"],
                                runner_t1.val_scores["catboost"]["val_mae"],
                            ),
                            "tier2_val_mae": min(
                                runner_t2.val_scores["lightgbm"]["val_mae"],
                                runner_t2.val_scores["catboost"]["val_mae"],
                            ),
                            "tier1_test_mae": met_t1_ens["MAE"],
                            "tier2_test_mae": met_t2_ens["MAE"],
                            "tier1_test_rmse": met_t1_ens["RMSE"],
                            "tier2_test_rmse": met_t2_ens["RMSE"],
                            "mae_gain_pct": (met_t1_ens["MAE"] - met_t2_ens["MAE"]) / max(met_t1_ens["MAE"], 1e-8) * 100.0,
                            "dm_stat": dm_ens["dm_stat"],
                            "dm_p_value": dm_ens["p_value_two_sided"],
                        })

                    pred_frame = pd.DataFrame({
                        "date": test_df["date"].values,
                        "crop_code": crop,
                        "market_code": market,
                        "horizon": h,
                        "current_price": base_test,
                        "y_true": y_test,
                        "pred_tier0_persistence": pred_pers,
                        "pred_tier0_seasonal": pred_seas,
                        "pred_tier1_best": pred_t1_ens,
                        "pred_tier1_lgb": pred_t1_lgb,
                        "pred_tier2_best": pred_t2_ens,
                        "pred_tier2_lgb": pred_t2_lgb,
                        "pred_q10": q_preds["pred_q10"].to_numpy(dtype=float),
                        "pred_q50": q_preds["pred_q50"].to_numpy(dtype=float),
                        "pred_q90": q_preds["pred_q90"].to_numpy(dtype=float),
                    })
                    all_predictions.append(pred_frame)

        results_df = pd.DataFrame(all_results)
        model_comp_df = pd.DataFrame(model_comparisons)
        predictions_df = (
            pd.concat(all_predictions, ignore_index=True)
            if all_predictions
            else pd.DataFrame()
        )
        return results_df, model_comp_df, predictions_df
