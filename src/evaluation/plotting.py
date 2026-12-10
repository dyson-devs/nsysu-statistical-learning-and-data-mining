# -*- coding: utf-8 -*-
"""
視覺化圖表繪製模組 (Plotting with Traditional Chinese Font Support)
"""

from pathlib import Path
from typing import Dict, List, Optional
import logging
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib import font_manager

logger = logging.getLogger(__name__)


CROP_NAME_MAP: Dict[str, str] = {
    "A1": "香蕉 (A1)",
    "P1": "珍珠芭樂 (P1)",
    "I1": "網室紅肉木瓜 (I1)",
    "R1": "愛文芒果 (R1)",
    "X69": "進口富士蘋果 [負對照] (X69)",
}

CROP_NAME_MAP_COMPACT: Dict[str, str] = {
    "A1": "香蕉\n(A1)",
    "P1": "珍珠芭樂\n(P1)",
    "I1": "網室紅肉木瓜\n(I1)",
    "R1": "愛文芒果\n(R1)",
    "X69": "進口富士蘋果\n[負對照] (X69)",
}

MARKET_NAME_MAP: Dict[str, str] = {
    "104": "台北二 (104)",
    "109": "台北一 (109)",
    "241": "三重區 (241)",
    "400": "台中市 (400)",
    "800": "高雄市 (800)",
    "ALL": "全台五大市場加權均價 (ALL)",
}


def setup_chinese_font() -> str:
    candidate_fonts = [
        "Microsoft JhengHei",
        "Microsoft JhengHei UI",
        "Noto Sans CJK TC",
        "Noto Sans TC",
        "PingFang TC",
        "Heiti TC",
        "WenQuanYi Zen Hei",
        "Arial Unicode MS",
        "SimHei",
        "DejaVu Sans",
    ]
    available_fonts = {f.name for f in font_manager.fontManager.ttflist}
    chosen_font = "DejaVu Sans"
    for font_name in candidate_fonts:
        if font_name in available_fonts:
            chosen_font = font_name
            break

    plt.rcParams["font.sans-serif"] = [chosen_font] + [
        f for f in candidate_fonts if f in available_fonts and f != chosen_font
    ]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["figure.dpi"] = 150
    plt.rcParams["savefig.dpi"] = 300
    return chosen_font


def _insert_gap_breaks(df_sub: pd.DataFrame, max_gap_days: int = 14) -> pd.DataFrame:
    if len(df_sub) <= 1:
        return df_sub
    s = df_sub.sort_values("date").reset_index(drop=True)
    gap_days = s["date"].diff().dt.days
    gap_indices = np.where(gap_days > max_gap_days)[0]
    if len(gap_indices) == 0:
        return s

    chunks: List[pd.DataFrame] = []
    prev_idx = 0
    num_cols = [c for c in s.columns if c != "date" and pd.api.types.is_numeric_dtype(s[c])]

    for g_idx in gap_indices:
        chunks.append(s.iloc[prev_idx:g_idx])
        brk = s.iloc[[g_idx - 1]].copy()
        brk["date"] = brk["date"] + pd.Timedelta(days=1)
        for nc in num_cols:
            brk[nc] = np.nan
        chunks.append(brk)
        prev_idx = g_idx
    chunks.append(s.iloc[prev_idx:])
    return pd.concat(chunks, ignore_index=True)


def plot_ablation_comparison(
    ablation_summary_df: pd.DataFrame,
    dm_df: Optional[pd.DataFrame],
    output_dir: str | Path,
) -> List[Path]:
    setup_chinese_font()
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    saved_files: List[Path] = []

    if ablation_summary_df.empty:
        return saved_files

    horizons = sorted(ablation_summary_df["horizon"].unique().tolist())
    crops = [c for c in ["A1", "P1", "I1", "R1", "X69"] if c in ablation_summary_df["crop_code"].unique()]
    if not crops:
        crops = sorted(ablation_summary_df["crop_code"].unique().tolist())

    n_h = len(horizons)
    ncols = 2
    nrows = max(1, int(np.ceil(n_h / ncols)))
    fig, axes = plt.subplots(nrows, ncols, figsize=(15.5, 5.5 * nrows), squeeze=False)

    tier_order = ["Tier0_Persistence", "Tier1_NoWeather", "Tier2_WithWeather"]
    tier_labels = ["Tier 0: 持續法基準", "Tier 1: 無氣象 (價量+節慶)", "Tier 2: 完整氣象模型"]
    colors = ["#95A5A6", "#3498DB", "#E74C3C"]

    for idx, h in enumerate(horizons):
        ax = axes[idx // ncols][idx % ncols]
        sub_h = ablation_summary_df[ablation_summary_df["horizon"] == h]
        x = np.arange(len(crops))
        width = 0.26

        for t_idx, (tier_key, label, color) in enumerate(zip(tier_order, tier_labels, colors)):
            vals = []
            for c in crops:
                row = sub_h[(sub_h["crop_code"] == c) & (sub_h["tier"] == tier_key)]
                vals.append(float(row["MAE"].mean()) if not row.empty else np.nan)

            bars = ax.bar(x + (t_idx - 1) * width, vals, width, label=label, color=color, edgecolor="white")
            for bar, v in zip(bars, vals):
                if np.isfinite(v):
                    ax.text(
                        bar.get_x() + bar.get_width() / 2.0,
                        bar.get_height() + 0.15,
                        f"{v:.2f}",
                        ha="center",
                        va="bottom",
                        fontsize=8,
                    )

        ax.set_title(f"預測視界 h = {h} 個交易日之平均絕對誤差 (MAE)", fontsize=12, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels([CROP_NAME_MAP_COMPACT.get(c, c) for c in crops], fontsize=9.5)
        ax.set_ylabel("MAE (元 / 公斤)", fontsize=10)
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        if idx == 0:
            ax.legend(frameon=True, fontsize=9, loc="upper left")

    for empty_idx in range(n_h, nrows * ncols):
        axes[empty_idx // ncols][empty_idx % ncols].axis("off")

    fig.suptitle(
        "台灣水果批發價格消融實驗對比 (2024–2025 Hold-out 測試集)",
        fontsize=15,
        fontweight="bold",
        y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig1_path = out_path / "ablation_mae_comparison.png"
    fig.savefig(fig1_path)
    plt.close(fig)
    saved_files.append(fig1_path)

    if dm_df is not None and not dm_df.empty:
        fig2, ax2 = plt.subplots(figsize=(12.5, 6.2))
        x = np.arange(len(crops))
        total_w = 0.72
        bar_w = total_w / max(len(horizons), 1)
        h_colors = ["#2E86C1", "#28B463", "#F39C12", "#8E44AD"]

        for h_idx, h in enumerate(horizons):
            sub_dm = dm_df[dm_df["horizon"] == h]
            gains = []
            sig_stars = []
            for c in crops:
                c_rows = sub_dm[sub_dm["crop_code"] == c]
                if c_rows.empty:
                    gains.append(0.0)
                    sig_stars.append("")
                else:
                    g = float(c_rows["mae_improvement_pct"].mean())
                    sig_cnt = int(c_rows["significant_p05"].sum())
                    p_min = float(c_rows["dm_p_two_sided_mae"].min())
                    gains.append(g)
                    if g > 0 and sig_cnt > 0 and p_min < 0.01:
                        sig_stars.append("**")
                    elif g > 0 and sig_cnt > 0 and p_min < 0.05:
                        sig_stars.append("*")
                    else:
                        sig_stars.append("")

            offset = (h_idx - (len(horizons) - 1) / 2.0) * bar_w
            bars = ax2.bar(
                x + offset,
                gains,
                bar_w * 0.92,
                label=f"h = {h} 交易日",
                color=h_colors[h_idx % len(h_colors)],
            )
            for bar, g, star in zip(bars, gains, sig_stars):
                va = "bottom" if g >= 0 else "top"
                y_pos = g + (0.12 if g >= 0 else -0.18)
                ax2.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    y_pos,
                    f"{g:+.1f}%{star}",
                    ha="center",
                    va=va,
                    fontsize=8.5,
                    fontweight="bold" if star else "normal",
                )

        ax2.axhline(0, color="black", linewidth=1.0)
        ax2.set_title(
            "加入產區氣象特徵 (Tier 2 vs Tier 1) 之 MAE 誤差改善率 (%)\n(* 表 DM 檢定正向顯著 p < 0.05，** 表 p < 0.01)",
            fontsize=13,
            fontweight="bold",
        )
        ax2.set_xticks(x)
        ax2.set_xticklabels([CROP_NAME_MAP_COMPACT.get(c, c) for c in crops], fontsize=10.5)
        ax2.set_ylabel("MAE 誤差下降改善率 (%)", fontsize=11)
        ax2.grid(axis="y", linestyle="--", alpha=0.4)
        ax2.spines["top"].set_visible(False)
        ax2.spines["right"].set_visible(False)
        ax2.legend(title="預測視界", frameon=True, fontsize=9.5)

        plt.tight_layout()
        fig2_path = out_path / "ablation_gain_by_horizon.png"
        fig2.savefig(fig2_path)
        plt.close(fig2)
        saved_files.append(fig2_path)

    return saved_files


def _resolve_feature_bar_color(feature_name: str, feature_domain: str) -> str:
    f_low = str(feature_name).lower()
    if f_low.startswith("wx_") or "氣象" in str(feature_domain):
        return "#E74C3C"
    if f_low.startswith("cal_") or "日曆" in str(feature_domain) or "節慶" in str(feature_domain):
        return "#F39C12"
    return "#2980B9"


def plot_shap_top15(
    shap_importance_df: pd.DataFrame,
    output_dir: str | Path,
    target_horizon: int = 7,
) -> List[Path]:
    """
    繪製 (2A) 各國產作物之 SHAP 特徵重要度 Top-15 水平長條圖（依氣象/節慶/價量三色著色）。
    """
    setup_chinese_font()
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    saved_files: List[Path] = []

    if shap_importance_df.empty:
        return saved_files

    domain_colors = {
        "產區農業氣象特徵": "#E74C3C",
        "日曆週期與農曆節慶": "#F39C12",
        "歷史價量與市場動態": "#2980B9",
    }

    crops = [c for c in ["A1", "P1", "I1", "R1"] if c in shap_importance_df["crop_code"].unique()]
    if not crops:
        crops = sorted(shap_importance_df["crop_code"].unique().tolist())

    for crop in crops:
        sub_c = shap_importance_df[shap_importance_df["crop_code"] == crop]
        sub_h = sub_c[sub_c["horizon"] == target_horizon] if target_horizon in sub_c["horizon"].unique() else sub_c

        agg = (
            sub_h.groupby(["feature", "feature_domain"], as_index=False)["mean_abs_shap"]
            .mean()
            .sort_values("mean_abs_shap", ascending=False)
            .head(15)
        )
        if agg.empty:
            continue

        agg = agg.iloc[::-1].reset_index(drop=True)
        bar_colors = [
            _resolve_feature_bar_color(f, d)
            for f, d in zip(agg["feature"], agg["feature_domain"])
        ]

        fig, ax = plt.subplots(figsize=(11, 6.8))
        bars = ax.barh(agg["feature"], agg["mean_abs_shap"], color=bar_colors, height=0.68)

        max_val = float(agg["mean_abs_shap"].max())
        for bar, val in zip(bars, agg["mean_abs_shap"]):
            ax.text(
                val + max_val * 0.015,
                bar.get_y() + bar.get_height() / 2.0,
                f"{val:.4f}",
                va="center",
                ha="left",
                fontsize=8.5,
            )

        legend_handles = [
            plt.Rectangle((0, 0), 1, 1, color=color, label=dom)
            for dom, color in domain_colors.items()
        ]
        ax.legend(handles=legend_handles, loc="lower right", frameon=True, fontsize=9.5)

        crop_label = CROP_NAME_MAP.get(crop, crop)
        ax.set_title(
            f"{crop_label} — SHAP 特徵重要度 Top-15 (預測視界 h = {target_horizon} 交易日)",
            fontsize=13,
            fontweight="bold",
        )
        ax.set_xlabel("平均絕對 SHAP 值 (Mean |SHAP value|，對預測對數報酬率之邊際貢獻)", fontsize=10.5)
        ax.set_xlim(0, max_val * 1.16)
        ax.grid(axis="x", linestyle="--", alpha=0.4)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        plt.tight_layout()
        fig_path = out_path / f"shap_top15_{crop}_h{target_horizon}.png"
        fig.savefig(fig_path)
        plt.close(fig)
        saved_files.append(fig_path)

    return saved_files


def plot_weather_lag_contributions(
    lag_contrib_df: pd.DataFrame,
    output_dir: str | Path,
) -> Optional[Path]:
    setup_chinese_font()
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    if lag_contrib_df.empty:
        return None

    crops = [c for c in ["A1", "P1", "I1", "R1"] if c in lag_contrib_df["crop_code"].unique()]
    if not crops:
        return None

    agg = (
        lag_contrib_df[lag_contrib_df["crop_code"].isin(crops)]
        .groupby(["crop_code", "horizon"], as_index=False)[
            [
                "weather_short_1_7d_share_of_weather_pct",
                "weather_mid_14_30d_share_of_weather_pct",
                "weather_long_31_90d_share_of_weather_pct",
            ]
        ]
        .mean()
    )

    fig, axes = plt.subplots(1, len(crops), figsize=(4.5 * len(crops), 5.2), sharey=True, squeeze=False)
    bucket_cols = [
        ("weather_short_1_7d_share_of_weather_pct", "短期採收與物流干擾 (1–7日)", "#5DADE2"),
        ("weather_mid_14_30d_share_of_weather_pct", "中期果實發育與病害 (14–30日)", "#F5B041"),
        ("weather_long_31_90d_share_of_weather_pct", "長期開花著果與復耕災害 (31–180日)", "#EC7063"),
    ]

    for idx, crop in enumerate(crops):
        ax = axes[0][idx]
        sub = agg[agg["crop_code"] == crop].sort_values("horizon")
        x_labels = [f"h={int(h)}" for h in sub["horizon"]]
        x = np.arange(len(x_labels))
        bottom = np.zeros(len(x))

        for col, label, color in bucket_cols:
            vals = sub[col].to_numpy(dtype=float)
            ax.bar(x, vals, bottom=bottom, width=0.58, label=label, color=color, edgecolor="white")
            for xi, v, b in zip(x, vals, bottom):
                if v >= 10.0:
                    ax.text(xi, b + v / 2.0, f"{v:.0f}%", ha="center", va="center", fontsize=8.5, color="white", fontweight="bold")
            bottom += vals

        ax.set_title(CROP_NAME_MAP.get(crop, crop), fontsize=11.5, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(x_labels, fontsize=9.5)
        ax.set_ylim(0, 105)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        if idx == 0:
            ax.set_ylabel("氣象特徵總 SHAP 貢獻佔比 (%)", fontsize=10.5)
        if idx == len(crops) - 1:
            ax.legend(loc="upper right", fontsize=8, frameon=True)

    fig.suptitle("不同農業氣象滯後時間尺度對批發價格之 SHAP 貢獻佔比拆解", fontsize=13.5, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    out_file = out_path / "shap_weather_lag_breakdown.png"
    fig.savefig(out_file)
    plt.close(fig)
    return out_file


def plot_forecast_intervals(
    predictions_df: pd.DataFrame,
    features_df: Optional[pd.DataFrame],
    output_dir: str | Path,
    target_horizon: int = 7,
    preferred_market: str = "ALL",
) -> List[Path]:
    setup_chinese_font()
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    saved_files: List[Path] = []

    if predictions_df.empty:
        return saved_files

    crops = [c for c in ["A1", "P1", "I1", "R1", "X69"] if c in predictions_df["crop_code"].unique()]
    if not crops:
        crops = sorted(predictions_df["crop_code"].unique().tolist())

    for crop in crops:
        sub_c = predictions_df[
            (predictions_df["crop_code"] == crop) & (predictions_df["horizon"] == target_horizon)
        ].copy()
        if sub_c.empty:
            continue

        avail_markets = sub_c["market_code"].unique().tolist()
        if preferred_market in avail_markets:
            chosen_market = preferred_market
        elif "109" in avail_markets:
            chosen_market = "109"
        else:
            chosen_market = avail_markets[0]

        sub_raw = sub_c[sub_c["market_code"] == chosen_market].copy()
        sub_raw["date"] = pd.to_datetime(sub_raw["date"])
        sub_raw = sub_raw.sort_values("date").reset_index(drop=True)

        y_raw = sub_raw["y_true"].to_numpy(dtype=float)
        p_t2_raw = sub_raw["pred_tier2_best"].to_numpy(dtype=float)
        p_t1_raw = sub_raw["pred_tier1_best"].to_numpy(dtype=float)
        q10_raw = sub_raw["pred_q10"].to_numpy(dtype=float)
        q90_raw = sub_raw["pred_q90"].to_numpy(dtype=float)

        valid_pi = np.isfinite(y_raw) & np.isfinite(q10_raw) & np.isfinite(q90_raw)
        picp = float(np.mean((y_raw[valid_pi] >= q10_raw[valid_pi]) & (y_raw[valid_pi] <= q90_raw[valid_pi]))) if valid_pi.any() else np.nan
        mae_t2 = float(np.mean(np.abs(y_raw - p_t2_raw)))
        mae_t1 = float(np.mean(np.abs(y_raw - p_t1_raw)))

        sub = _insert_gap_breaks(sub_raw, max_gap_days=14)
        y_true = sub["y_true"].to_numpy(dtype=float)
        p_t2 = sub["pred_tier2_best"].to_numpy(dtype=float)
        p_t1 = sub["pred_tier1_best"].to_numpy(dtype=float)
        q10 = sub["pred_q10"].to_numpy(dtype=float)
        q90 = sub["pred_q90"].to_numpy(dtype=float)

        fig, ax = plt.subplots(figsize=(14, 5.8))

        if valid_pi.any():
            pi_label = f"CQR 校準 80% 預測區間 [Q10, Q90] (實際覆蓋率 PICP={picp*100:.1f}%)"
            ax.fill_between(sub["date"], q10, q90, color="#F5B7B1", alpha=0.45, label=pi_label)

        ax.plot(sub["date"], y_true, color="#1C2833", linewidth=1.6, label="實際批發均價 (y_true)")
        ax.plot(
            sub["date"],
            p_t1,
            color="#3498DB",
            linewidth=1.1,
            linestyle="--",
            alpha=0.8,
            label=f"Tier 1 無氣象模型 (MAE={mae_t1:.2f})",
        )
        ax.plot(
            sub["date"],
            p_t2,
            color="#C0392B",
            linewidth=1.4,
            label=f"Tier 2 完整氣象模型 (MAE={mae_t2:.2f})",
        )

        if features_df is not None and not features_df.empty and crop != "X69":
            f_sub = features_df[
                (features_df["crop_code"] == crop) & (features_df["market_code"] == chosen_market)
            ].copy()
            f_sub["date"] = pd.to_datetime(f_sub["date"])
            f_sub = f_sub[(f_sub["date"] >= sub_raw["date"].min()) & (f_sub["date"] <= sub_raw["date"].max())]

            rain_cols = [c for c in f_sub.columns if "precp" in c.lower() and ("7d" in c.lower() or "3d" in c.lower())]
            gust_cols = [c for c in f_sub.columns if "wsgust" in c.lower()]

            extreme_dates = pd.Series(dtype="datetime64[ns]")
            if rain_cols:
                r_col = rain_cols[0]
                ext = f_sub[f_sub[r_col] >= 150.0]["date"]
                if not ext.empty:
                    extreme_dates = ext
            elif gust_cols:
                g_col = gust_cols[0]
                ext = f_sub[f_sub[g_col] >= 17.2]["date"]
                if not ext.empty:
                    extreme_dates = ext

            marked_dates: List[pd.Timestamp] = []
            for dt in sorted(extreme_dates.unique()):
                dt_ts = pd.Timestamp(dt)
                if not marked_dates or (dt_ts - marked_dates[-1]).days > 21:
                    marked_dates.append(dt_ts)
                if len(marked_dates) >= 4:
                    break

            y_top = float(np.nanmax(np.concatenate([y_raw, q90_raw[valid_pi]]))) if valid_pi.any() else float(np.nanmax(y_raw))
            for evt_dt in marked_dates:
                ax.axvline(evt_dt, color="#7D3C98", linestyle=":", linewidth=1.2, alpha=0.85)
                ax.text(
                    evt_dt,
                    y_top * 0.97,
                    f"極端豪雨/颱風\n({evt_dt.strftime('%Y-%m-%d')})",
                    color="#6C3483",
                    fontsize=8,
                    ha="left",
                    va="top",
                    bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor="#D2B4DE", alpha=0.85),
                )

        crop_label = CROP_NAME_MAP.get(crop, crop)
        mkt_label = MARKET_NAME_MAP.get(chosen_market, chosen_market)
        ax.set_title(
            f"{crop_label} — {mkt_label}：2024–2025 實際價格 vs 預測區間走勢 (h = {target_horizon} 交易日)",
            fontsize=13,
            fontweight="bold",
        )
        ax.set_xlabel("交易日期 (2024–2025 Hold-out 測試集)", fontsize=10.5)
        ax.set_ylabel("批發平均價格 (元 / 公斤)", fontsize=10.5)
        ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
        plt.xticks(rotation=30)
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.legend(loc="upper left", frameon=True, fontsize=9)

        plt.tight_layout()
        fig_path = out_path / f"forecast_interval_{crop}_{chosen_market}_h{target_horizon}.png"
        fig.savefig(fig_path)
        plt.close(fig)
        saved_files.append(fig_path)

    return saved_files
