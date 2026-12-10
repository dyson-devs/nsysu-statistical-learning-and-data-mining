# -*- coding: utf-8 -*-
"""
Tier 0 基準模型模組 (Baselines)
實作：
1. Persistence 基準 (持續法): y_hat_{t+h} = y_t
2. 去年同期季節基準 (Seasonal Naive): 以去年同日曆時期（約 t - 365 + h，嚴格不超過 t）之實際交易均價作為預測值
"""

from typing import Optional
import numpy as np
import pandas as pd


class PersistenceBaseline:
    """
    持續法基準模型 (Persistence Model):
    假設未來第 h 個實際交易日的批發均價等於當日 (t) 的批發均價：y_hat_{t+h} = y_t。
    """

    def __init__(self, price_col: str = "avg_price", fallback_col: str = "avg_price_lag_1"):
        self.price_col = price_col
        self.fallback_col = fallback_col
        self.train_median_: float = np.nan

    def fit(self, df: pd.DataFrame, y: Optional[pd.Series] = None) -> "PersistenceBaseline":
        if self.price_col in df.columns and df[self.price_col].notna().any():
            self.train_median_ = float(df[self.price_col].median())
        elif y is not None and pd.Series(y).notna().any():
            self.train_median_ = float(pd.Series(y).median())
        else:
            self.train_median_ = 0.0
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        if self.price_col in df.columns:
            preds = df[self.price_col].to_numpy(dtype=float, copy=True)
            if self.fallback_col in df.columns:
                mask = np.isnan(preds)
                preds[mask] = df[self.fallback_col].to_numpy(dtype=float)[mask]
        elif self.fallback_col in df.columns:
            preds = df[self.fallback_col].to_numpy(dtype=float, copy=True)
        else:
            preds = np.full(len(df), self.train_median_, dtype=float)

        nan_mask = np.isnan(preds)
        if nan_mask.any():
            preds[nan_mask] = self.train_median_
        return preds


class SeasonalNaiveBaseline:
    """
    去年同期季節基準模型 (Seasonal Naive Model):
    針對每個 (crop_code, market_code) 序列，於評估時間點 t 預測 t+h 時，
    嚴格僅查詢 t 日（含）以前之歷史交易紀錄，尋找最接近目標日曆日 (target_date - 365 天) 的實際交易價格。
    若歷史資料不足一年（例如 2016 年初期），則退回使用當日價格 y_t（Persistence）。
    """

    def __init__(
        self,
        horizon: int = 1,
        price_col: str = "avg_price",
        tolerance_days: int = 14,
    ):
        self.horizon = int(horizon)
        self.price_col = price_col
        self.tolerance_days = int(tolerance_days)
        self.history_df_: Optional[pd.DataFrame] = None

    def fit(self, history_df: pd.DataFrame, y: Optional[pd.Series] = None) -> "SeasonalNaiveBaseline":
        cols = ["date", self.price_col]
        for key in ["crop_code", "market_code"]:
            if key in history_df.columns:
                cols.append(key)
        clean = history_df[cols].dropna(subset=["date", self.price_col]).copy()
        clean["date"] = pd.to_datetime(clean["date"])
        clean = clean.sort_values("date").reset_index(drop=True)
        self.history_df_ = clean
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        persistence = PersistenceBaseline(price_col=self.price_col).fit(
            self.history_df_ if self.history_df_ is not None else df
        )
        fallback_preds = persistence.predict(df)

        if self.history_df_ is None or self.history_df_.empty or "date" not in df.columns:
            return fallback_preds

        query = df.copy()
        query["date"] = pd.to_datetime(query["date"])
        cal_col = f"horizon_calendar_days_h{self.horizon}"
        if cal_col in query.columns and query[cal_col].notna().any():
            offset_days = query[cal_col].fillna(self.horizon).astype(int)
            target_approx_date = query["date"] + pd.to_timedelta(offset_days, unit="D")
        else:
            approx_cal_offset = int(round(self.horizon * 7.0 / 6.0))
            target_approx_date = query["date"] + pd.to_timedelta(approx_cal_offset, unit="D")

        query["_lookup_date"] = target_approx_date - pd.to_timedelta(365, unit="D")
        query["_orig_idx"] = np.arange(len(query))

        group_keys = [k for k in ["crop_code", "market_code"] if k in query.columns and k in self.history_df_.columns]

        preds = fallback_preds.copy()
        tol = pd.Timedelta(days=self.tolerance_days)

        if group_keys:
            for keys, sub_q in query.groupby(group_keys, sort=False):
                if not isinstance(keys, tuple):
                    keys = (keys,)
                mask = np.ones(len(self.history_df_), dtype=bool)
                for k, v in zip(group_keys, keys):
                    mask &= (self.history_df_[k].to_numpy() == v)
                sub_h = self.history_df_.loc[mask, ["date", self.price_col]].sort_values("date")
                if sub_h.empty:
                    continue

                sub_q_sorted = sub_q.sort_values("_lookup_date")
                merged = pd.merge_asof(
                    sub_q_sorted[["_orig_idx", "date", "_lookup_date"]],
                    sub_h.rename(columns={"date": "_hist_date", self.price_col: "_hist_price"}),
                    left_on="_lookup_date",
                    right_on="_hist_date",
                    direction="nearest",
                    tolerance=tol,
                )
                valid = merged["_hist_price"].notna() & (merged["_hist_date"] <= merged["date"])
                valid_rows = merged.loc[valid]
                preds[valid_rows["_orig_idx"].to_numpy()] = valid_rows["_hist_price"].to_numpy(dtype=float)
        else:
            sub_h = self.history_df_[["date", self.price_col]].sort_values("date")
            sub_q_sorted = query.sort_values("_lookup_date")
            merged = pd.merge_asof(
                sub_q_sorted[["_orig_idx", "date", "_lookup_date"]],
                sub_h.rename(columns={"date": "_hist_date", self.price_col: "_hist_price"}),
                left_on="_lookup_date",
                right_on="_hist_date",
                direction="nearest",
                tolerance=tol,
            )
            valid = merged["_hist_price"].notna() & (merged["_hist_date"] <= merged["date"])
            valid_rows = merged.loc[valid]
            preds[valid_rows["_orig_idx"].to_numpy()] = valid_rows["_hist_price"].to_numpy(dtype=float)

        return preds


def compute_tier0_predictions(
    full_df: pd.DataFrame,
    eval_df: pd.DataFrame,
    horizon: int,
    price_col: str = "avg_price",
) -> pd.DataFrame:
    """
    同時計算 Persistence 與 Seasonal Naive 兩種 Tier 0 基準預測結果。
    """
    pers_model = PersistenceBaseline(price_col=price_col).fit(full_df)
    seas_model = SeasonalNaiveBaseline(horizon=horizon, price_col=price_col).fit(full_df)

    out = pd.DataFrame(index=eval_df.index)
    out["pred_persistence"] = pers_model.predict(eval_df)
    out["pred_seasonal_naive"] = seas_model.predict(eval_df)
    return out
