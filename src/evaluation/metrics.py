# -*- coding: utf-8 -*-
"""
模型評估指標、Diebold-Mariano 統計檢定與 X69 負對照安慰劑檢定模組
"""

from typing import Any, Dict, List, Optional
import logging
import numpy as np
import pandas as pd
from scipy import stats


logger = logging.getLogger(__name__)


def compute_regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    valid = np.isfinite(yt) & np.isfinite(yp)
    yt = yt[valid]
    yp = yp[valid]

    if len(yt) == 0:
        return {"MAE": np.nan, "RMSE": np.nan, "MAPE": np.nan, "sMAPE": np.nan, "R2": np.nan}

    err = yt - yp
    abs_err = np.abs(err)
    mae = float(np.mean(abs_err))
    rmse = float(np.sqrt(np.mean(err ** 2)))

    nonzero = np.abs(yt) > 1e-6
    mape = float(np.mean(abs_err[nonzero] / np.abs(yt[nonzero])) * 100.0) if nonzero.any() else np.nan

    denom = np.abs(yt) + np.abs(yp)
    valid_s = denom > 1e-6
    smape = float(np.mean(2.0 * abs_err[valid_s] / denom[valid_s]) * 100.0) if valid_s.any() else np.nan

    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((yt - np.mean(yt)) ** 2))
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 1e-12 else np.nan

    return {"MAE": mae, "RMSE": rmse, "MAPE": mape, "sMAPE": smape, "R2": r2}


def _pinball_loss(y_true: np.ndarray, y_quant: np.ndarray, alpha: float) -> float:
    diff = y_true - y_quant
    return float(np.mean(np.maximum(alpha * diff, (alpha - 1.0) * diff)))


def compute_interval_metrics(
    y_true: np.ndarray,
    y_lower: np.ndarray,
    y_median: np.ndarray,
    y_upper: np.ndarray,
    quantiles: tuple = (0.1, 0.5, 0.9),
) -> Dict[str, float]:
    yt = np.asarray(y_true, dtype=float)
    yl = np.asarray(y_lower, dtype=float)
    ym = np.asarray(y_median, dtype=float)
    yu = np.asarray(y_upper, dtype=float)

    valid = np.isfinite(yt) & np.isfinite(yl) & np.isfinite(ym) & np.isfinite(yu)
    yt, yl, ym, yu = yt[valid], yl[valid], ym[valid], yu[valid]

    if len(yt) == 0:
        return {"PICP_80": np.nan, "MPIW_80": np.nan, "Pinball_Loss": np.nan}

    covered = (yt >= yl) & (yt <= yu)
    picp = float(np.mean(covered))
    mpiw = float(np.mean(yu - yl))

    pb_10 = _pinball_loss(yt, yl, quantiles[0])
    pb_50 = _pinball_loss(yt, ym, quantiles[1])
    pb_90 = _pinball_loss(yt, yu, quantiles[2])
    pinball_avg = float((pb_10 + pb_50 + pb_90) / 3.0)

    return {"PICP_80": picp, "MPIW_80": mpiw, "Pinball_Loss": pinball_avg}


def diebold_mariano_test(
    y_true: np.ndarray,
    pred_model1: np.ndarray,
    pred_model2: np.ndarray,
    h: int = 1,
    loss: str = "mae",
) -> Dict[str, float]:
    yt = np.asarray(y_true, dtype=float)
    p1 = np.asarray(pred_model1, dtype=float)
    p2 = np.asarray(pred_model2, dtype=float)

    valid = np.isfinite(yt) & np.isfinite(p1) & np.isfinite(p2)
    yt, p1, p2 = yt[valid], p1[valid], p2[valid]
    n = len(yt)

    if n < 10:
        return {
            "dm_stat": np.nan,
            "p_value_two_sided": np.nan,
            "p_value_one_sided": np.nan,
            "mean_loss_diff": np.nan,
            "is_significant_005": False,
        }

    e1 = yt - p1
    e2 = yt - p2
    d = (e1 ** 2) - (e2 ** 2) if loss.lower() == "mse" else (np.abs(e1) - np.abs(e2))

    d_mean = float(np.mean(d))
    d_centered = d - d_mean

    max_lag = max(0, int(h) - 1)
    gamma0 = float(np.dot(d_centered, d_centered) / n)
    var_d = gamma0

    for lag in range(1, min(max_lag + 1, n - 1)):
        weight = 1.0 - lag / (max_lag + 1.0)
        gamma_lag = float(np.dot(d_centered[lag:], d_centered[:-lag]) / n)
        var_d += 2.0 * weight * gamma_lag

    if var_d <= 1e-16:
        var_d = max(gamma0, 1e-16)

    dm_raw = d_mean / np.sqrt(var_d / n)
    k = min(max_lag, n - 1)
    hln_factor = np.sqrt(max((n + 1 - 2 * k + (k * (k - 1)) / n) / n, 1e-8))
    dm_stat = float(dm_raw * hln_factor)

    df_t = max(n - 1, 1)
    p_two = float(2.0 * stats.t.sf(np.abs(dm_stat), df=df_t))
    p_one = float(stats.t.sf(dm_stat, df=df_t))

    return {
        "dm_stat": dm_stat,
        "p_value_two_sided": p_two,
        "p_value_one_sided": p_one,
        "mean_loss_diff": d_mean,
        "is_significant_005": bool((dm_stat > 0) and (p_two < 0.05)),
    }


def evaluate_dm_across_predictions(predictions_df: pd.DataFrame) -> pd.DataFrame:
    if predictions_df.empty:
        return pd.DataFrame()

    records: List[Dict[str, Any]] = []
    for (crop, market, h), grp in predictions_df.groupby(["crop_code", "market_code", "horizon"]):
        y_true = grp["y_true"].to_numpy(dtype=float)
        p_t1 = grp["pred_tier1_best"].to_numpy(dtype=float)
        p_t2 = grp["pred_tier2_best"].to_numpy(dtype=float)

        mae_t1 = float(np.mean(np.abs(y_true - p_t1)))
        mae_t2 = float(np.mean(np.abs(y_true - p_t2)))
        rmse_t1 = float(np.sqrt(np.mean((y_true - p_t1) ** 2)))
        rmse_t2 = float(np.sqrt(np.mean((y_true - p_t2) ** 2)))

        mae_imp_pct = (mae_t1 - mae_t2) / max(mae_t1, 1e-8) * 100.0
        rmse_imp_pct = (rmse_t1 - rmse_t2) / max(rmse_t1, 1e-8) * 100.0

        dm_mae = diebold_mariano_test(y_true, p_t1, p_t2, h=int(h), loss="mae")
        dm_mse = diebold_mariano_test(y_true, p_t1, p_t2, h=int(h), loss="mse")

        records.append({
            "crop_code": crop,
            "market_code": market,
            "horizon": int(h),
            "n_test": len(grp),
            "tier1_mae": mae_t1,
            "tier2_mae": mae_t2,
            "mae_diff": mae_t1 - mae_t2,
            "mae_improvement_pct": mae_imp_pct,
            "tier1_rmse": rmse_t1,
            "tier2_rmse": rmse_t2,
            "rmse_improvement_pct": rmse_imp_pct,
            "dm_stat_mae": dm_mae["dm_stat"],
            "dm_p_two_sided_mae": dm_mae["p_value_two_sided"],
            "dm_p_one_sided_mae": dm_mae["p_value_one_sided"],
            "dm_stat_mse": dm_mse["dm_stat"],
            "dm_p_two_sided_mse": dm_mse["p_value_two_sided"],
            "significant_p05": dm_mae["is_significant_005"],
        })

    return pd.DataFrame(records)


def run_x69_negative_control_test(
    df: pd.DataFrame,
    feature_cols_map: Dict[str, List[str]],
    domestic_dm_df: pd.DataFrame,
    horizons: List[int] = [1, 3, 7, 14],
    train_end: str = "2022-12-31",
    val_start: str = "2023-01-01",
    val_end: str = "2023-12-31",
    test_start: str = "2024-01-01",
    test_end: str = "2025-12-31",
    model_types: tuple = ("lightgbm", "xgboost", "catboost"),
    custom_params: Optional[Dict[str, Dict[str, Any]]] = None,
) -> pd.DataFrame:
    from src.models.tree_models import MultiTreeModelRunner
    from src.models.trainer import (
        REGULARIZED_TREE_PARAMS,
        add_seasonal_lifecycle_features,
        classify_feature_columns,
        compute_log_return_series,
        predict_lgb_cat_ensemble,
        reconstruct_price_from_log_return,
        select_weather_cols_for_horizon,
    )

    merged_params = {k: dict(v) for k, v in REGULARIZED_TREE_PARAMS.items()}
    if custom_params:
        for k, v in custom_params.items():
            merged_params.setdefault(k, {}).update(v)

    work_df = add_seasonal_lifecycle_features(df)
    for h in horizons:
        tcol = f"y_target_h{h}"
        if tcol not in work_df.columns:
            work_df[tcol] = work_df.groupby(["crop_code", "market_code"])["avg_price"].shift(-h)

    latest_fmap = classify_feature_columns(work_df)
    tier1_cols = latest_fmap["tier1_cols"]
    weather_cols = latest_fmap["weather_cols"]

    x69_df = work_df[work_df["crop_code"] == "X69"].copy()
    if x69_df.empty or not weather_cols:
        return pd.DataFrame()

    donor_priority = ["I1", "A1", "R1", "P1"]
    donor_frames = []
    for dc in donor_priority:
        sub_d = work_df[work_df["crop_code"] == dc][["date"] + weather_cols].drop_duplicates(subset=["date"])
        if not sub_d.empty:
            donor_frames.append(sub_d.set_index("date"))

    if not donor_frames:
        return pd.DataFrame()

    placebo_weather = donor_frames[0].copy()
    for extra_df in donor_frames[1:]:
        placebo_weather = placebo_weather.combine_first(extra_df)
    placebo_weather = placebo_weather.reset_index()

    x69_placebo = x69_df.drop(columns=weather_cols, errors="ignore").merge(
        placebo_weather, on="date", how="left"
    )

    domestic_only = domestic_dm_df[domestic_dm_df["crop_code"] != "X69"] if not domestic_dm_df.empty else pd.DataFrame()
    domestic_mean_imp_by_h: Dict[int, float] = {}
    if not domestic_only.empty:
        for h_val, grp_d in domestic_only.groupby("horizon"):
            domestic_mean_imp_by_h[int(h_val)] = float(grp_d["mae_improvement_pct"].mean())

    records: List[Dict[str, Any]] = []
    markets = sorted(x69_placebo["market_code"].unique().tolist())

    for market in markets:
        sub_m = x69_placebo[x69_placebo["market_code"] == market].sort_values("date").reset_index(drop=True)
        for h in horizons:
            tcol = f"y_target_h{h}"
            sub_h = sub_m.dropna(subset=[tcol, "avg_price"]).copy()
            sub_h = sub_h[(sub_h[tcol] > 0) & (sub_h["avg_price"] > 0)].copy()
            sub_h["_log_ret"] = compute_log_return_series(sub_h, tcol)

            gated_wx = select_weather_cols_for_horizon(weather_cols, int(h))
            tier2_cols_h = tier1_cols + gated_wx

            tr = sub_h[sub_h["date"] <= pd.Timestamp(train_end)]
            va = sub_h[(sub_h["date"] >= pd.Timestamp(val_start)) & (sub_h["date"] <= pd.Timestamp(val_end))]
            te = sub_h[(sub_h["date"] >= pd.Timestamp(test_start)) & (sub_h["date"] <= pd.Timestamp(test_end))]

            if len(tr) < 80 or len(te) < 20:
                continue

            r_tr = tr["_log_ret"]
            r_va = va["_log_ret"] if len(va) > 0 else None
            y_te = te[tcol].to_numpy(dtype=float)
            base_te = te["avg_price"].to_numpy(dtype=float)

            r_min = float(np.nanpercentile(r_tr, 0.1)) - 0.15
            r_max = float(np.nanpercentile(r_tr, 99.9)) + 0.15
            clip_lo = min(r_min, -1.2)
            clip_hi = max(r_max, 1.2)

            m_t1 = MultiTreeModelRunner(
                model_types=model_types,
                custom_params=merged_params,
            ).fit(tr[tier1_cols], r_tr, va[tier1_cols] if len(va) > 0 else None, r_va)

            m_t2_placebo = MultiTreeModelRunner(
                model_types=model_types,
                custom_params=merged_params,
            ).fit(tr[tier2_cols_h], r_tr, va[tier2_cols_h] if len(va) > 0 else None, r_va)

            p_t1 = reconstruct_price_from_log_return(base_te, predict_lgb_cat_ensemble(m_t1, te[tier1_cols]), clip_lo, clip_hi)
            p_t2 = reconstruct_price_from_log_return(base_te, predict_lgb_cat_ensemble(m_t2_placebo, te[tier2_cols_h]), clip_lo, clip_hi)

            met_t1 = compute_regression_metrics(y_te, p_t1)
            met_t2 = compute_regression_metrics(y_te, p_t2)
            dm_res = diebold_mariano_test(y_te, p_t1, p_t2, h=int(h), loss="mae")

            x69_imp_pct = (met_t1["MAE"] - met_t2["MAE"]) / max(met_t1["MAE"], 1e-8) * 100.0
            dom_ref_imp = domestic_mean_imp_by_h.get(int(h), np.nan)

            no_spurious_sig_gain = not dm_res["is_significant_005"]
            smaller_than_domestic = (
                np.isfinite(dom_ref_imp) and (dom_ref_imp > 0) and (x69_imp_pct < dom_ref_imp * 0.5)
            )
            passed = bool(no_spurious_sig_gain or smaller_than_domestic)

            records.append({
                "crop_code": "X69",
                "crop_name": "蘋果-富士進口 (負對照組)",
                "placebo_stations": "高樹(C0R470)/旗山(C0V740)/左鎮(C0X200)",
                "market_code": market,
                "horizon": int(h),
                "n_test": len(te),
                "tier1_mae": met_t1["MAE"],
                "placebo_tier2_mae": met_t2["MAE"],
                "tier1_rmse": met_t1["RMSE"],
                "placebo_tier2_rmse": met_t2["RMSE"],
                "x69_mae_improvement_pct": x69_imp_pct,
                "domestic_avg_mae_improvement_pct": dom_ref_imp,
                "dm_stat": dm_res["dm_stat"],
                "dm_p_value": dm_res["p_value_two_sided"],
                "statistically_significant_p05": dm_res["is_significant_005"],
                "placebo_check_passed": passed,
            })

    return pd.DataFrame(records)
