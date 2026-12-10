# -*- coding: utf-8 -*-
"""
樹模型封裝模組 (Tree Models Wrapper)
支援：
1. LightGBM 回歸模型 (LGBMRegressor)
2. XGBoost 回歸模型 (XGBRegressor)
3. CatBoost 回歸模型 (CatBoostRegressor)
4. LightGBM 分位數回歸 (Quantile Regression, alpha=[0.1, 0.5, 0.9]) 以建構 80% 價格預測區間
"""

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import warnings
import joblib
import numpy as np
import pandas as pd

import lightgbm as lgb
import xgboost as xgb
from catboost import CatBoostRegressor


DEFAULT_TREE_PARAMS: Dict[str, Dict[str, Any]] = {
    "lightgbm": {
        "n_estimators": 1200,
        "learning_rate": 0.03,
        "num_leaves": 31,
        "max_depth": 6,
        "min_child_samples": 20,
        "subsample": 0.8,
        "subsample_freq": 1,
        "colsample_bytree": 0.8,
        "reg_alpha": 0.1,
        "reg_lambda": 1.0,
        "random_state": 42,
        "n_jobs": -1,
        "verbose": -1,
    },
    "xgboost": {
        "n_estimators": 1200,
        "learning_rate": 0.03,
        "max_depth": 6,
        "min_child_weight": 5,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "reg_alpha": 0.1,
        "reg_lambda": 1.0,
        "random_state": 42,
        "n_jobs": -1,
        "tree_method": "hist",
    },
    "catboost": {
        "iterations": 1200,
        "learning_rate": 0.04,
        "depth": 6,
        "l2_leaf_reg": 3.0,
        "random_seed": 42,
        "verbose": False,
        "thread_count": -1,
    },
}


class TreeRegressorWrapper:
    """
    統一介面之梯度提升樹回歸封裝器，原生支援缺失值 (NaN) 與驗證集早停 (Early Stopping)。
    """

    def __init__(
        self,
        model_type: str = "lightgbm",
        params: Optional[Dict[str, Any]] = None,
        early_stopping_rounds: int = 50,
    ):
        self.model_type = model_type.lower()
        if self.model_type not in ("lightgbm", "xgboost", "catboost"):
            raise ValueError(f"不支援的樹模型類型: {model_type}，請選擇 lightgbm / xgboost / catboost")

        base_params = dict(DEFAULT_TREE_PARAMS[self.model_type])
        if params:
            base_params.update(params)
        self.params = base_params
        self.early_stopping_rounds = early_stopping_rounds
        self.model: Any = None
        self.feature_names_: List[str] = []
        self.best_iteration_: Optional[int] = None

    def _build_estimator(self, use_early_stopping: bool = True) -> Any:
        p = dict(self.params)
        if self.model_type == "lightgbm":
            return lgb.LGBMRegressor(**p)
        elif self.model_type == "xgboost":
            if use_early_stopping:
                p["early_stopping_rounds"] = self.early_stopping_rounds
            return xgb.XGBRegressor(**p)
        elif self.model_type == "catboost":
            return CatBoostRegressor(**p)

    def fit(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_val: Optional[pd.DataFrame] = None,
        y_val: Optional[pd.Series] = None,
    ) -> "TreeRegressorWrapper":
        self.feature_names_ = list(X_train.columns)
        has_val = (
            X_val is not None
            and y_val is not None
            and len(X_val) >= 5
            and pd.Series(y_val).notna().sum() >= 5
        )

        X_tr = X_train.astype(float)
        y_tr = np.asarray(y_train, dtype=float)

        self.model = self._build_estimator(use_early_stopping=has_val)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            if self.model_type == "lightgbm":
                if has_val:
                    X_va = X_val[self.feature_names_].astype(float)
                    y_va = np.asarray(y_val, dtype=float)
                    self.model.fit(
                        X_tr,
                        y_tr,
                        eval_set=[(X_va, y_va)],
                        callbacks=[lgb.early_stopping(self.early_stopping_rounds, verbose=False)],
                    )
                    self.best_iteration_ = getattr(self.model, "best_iteration_", None)
                else:
                    self.model.fit(X_tr, y_tr)

            elif self.model_type == "xgboost":
                if has_val:
                    X_va = X_val[self.feature_names_].astype(float)
                    y_va = np.asarray(y_val, dtype=float)
                    self.model.fit(
                        X_tr,
                        y_tr,
                        eval_set=[(X_va, y_va)],
                        verbose=False,
                    )
                    self.best_iteration_ = getattr(self.model, "best_iteration", None)
                else:
                    self.model.fit(X_tr, y_tr, verbose=False)

            elif self.model_type == "catboost":
                if has_val:
                    X_va = X_val[self.feature_names_].astype(float)
                    y_va = np.asarray(y_val, dtype=float)
                    self.model.fit(
                        X_tr,
                        y_tr,
                        eval_set=(X_va, y_va),
                        early_stopping_rounds=self.early_stopping_rounds,
                        verbose=False,
                    )
                    self.best_iteration_ = self.model.get_best_iteration()
                else:
                    self.model.fit(X_tr, y_tr, verbose=False)

        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("模型尚未訓練，請先呼叫 fit()。")
        X_eval = X[self.feature_names_].astype(float)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            preds = self.model.predict(X_eval)
        return np.asarray(preds, dtype=float)

    def get_feature_importance(self) -> pd.DataFrame:
        if self.model is None:
            raise RuntimeError("模型尚未訓練。")
        if self.model_type == "lightgbm":
            imp = self.model.booster_.feature_importance(importance_type="gain")
        elif self.model_type == "xgboost":
            imp = self.model.feature_importances_
        elif self.model_type == "catboost":
            imp = self.model.get_feature_importance()
        else:
            imp = np.zeros(len(self.feature_names_))

        df_imp = pd.DataFrame({
            "feature": self.feature_names_,
            "importance": np.asarray(imp, dtype=float),
        }).sort_values("importance", ascending=False).reset_index(drop=True)
        return df_imp

    def save(self, filepath: str | Path) -> None:
        path = Path(filepath)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)

    @staticmethod
    def load(filepath: str | Path) -> "TreeRegressorWrapper":
        return joblib.load(filepath)


class QuantileLightGBMWrapper:
    """
    LightGBM 分位數回歸封裝器 (Quantile Regression):
    預設針對 alpha = [0.1, 0.5, 0.9] 分別訓練分位數回歸模型，
    輸出下界 (Q10)、中位數預測 (Q50) 與上界 (Q90)，構成名目覆蓋率 80% 的價格預測區間。
    """

    def __init__(
        self,
        quantiles: Tuple[float, ...] = (0.1, 0.5, 0.9),
        params: Optional[Dict[str, Any]] = None,
        early_stopping_rounds: int = 50,
    ):
        self.quantiles = tuple(sorted(quantiles))
        self.base_params = dict(DEFAULT_TREE_PARAMS["lightgbm"])
        if params:
            self.base_params.update(params)
        self.early_stopping_rounds = early_stopping_rounds
        self.models: Dict[float, lgb.LGBMRegressor] = {}
        self.feature_names_: List[str] = []

    def fit(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_val: Optional[pd.DataFrame] = None,
        y_val: Optional[pd.Series] = None,
    ) -> "QuantileLightGBMWrapper":
        self.feature_names_ = list(X_train.columns)
        X_tr = X_train.astype(float)
        y_tr = np.asarray(y_train, dtype=float)

        has_val = (
            X_val is not None
            and y_val is not None
            and len(X_val) >= 5
            and pd.Series(y_val).notna().sum() >= 5
        )
        if has_val:
            X_va = X_val[self.feature_names_].astype(float)
            y_va = np.asarray(y_val, dtype=float)

        self.models = {}
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for q in self.quantiles:
                q_params = dict(self.base_params)
                q_params["objective"] = "quantile"
                q_params["alpha"] = float(q)
                model = lgb.LGBMRegressor(**q_params)
                if has_val:
                    model.fit(
                        X_tr,
                        y_tr,
                        eval_set=[(X_va, y_va)],
                        callbacks=[lgb.early_stopping(self.early_stopping_rounds, verbose=False)],
                    )
                else:
                    model.fit(X_tr, y_tr)
                self.models[float(q)] = model

        return self

    def predict_intervals(self, X: pd.DataFrame) -> pd.DataFrame:
        if not self.models:
            raise RuntimeError("分位數模型尚未訓練，請先呼叫 fit()。")
        X_eval = X[self.feature_names_].astype(float)
        raw_preds = {}
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for q in self.quantiles:
                raw_preds[q] = np.asarray(self.models[q].predict(X_eval), dtype=float)

        # 確保分位數單調不交叉 (Q10 <= Q50 <= Q90)
        stacked = np.column_stack([raw_preds[q] for q in self.quantiles])
        stacked_sorted = np.sort(stacked, axis=1)

        result = pd.DataFrame(index=X.index)
        for idx, q in enumerate(self.quantiles):
            col_name = f"pred_q{int(round(q * 100)):02d}"
            result[col_name] = stacked_sorted[:, idx]
        return result

    def save(self, filepath: str | Path) -> None:
        path = Path(filepath)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)

    @staticmethod
    def load(filepath: str | Path) -> "QuantileLightGBMWrapper":
        return joblib.load(filepath)


class MultiTreeModelRunner:
    """
    同時訓練 LightGBM、XGBoost、CatBoost 三種樹模型，依據驗證集 MAE 選出最佳架構，
    同時保留各模型個別驗證集與測試集預測，供跨模型比較與可解釋性分析使用。
    """

    def __init__(
        self,
        model_types: Tuple[str, ...] = ("lightgbm", "xgboost", "catboost"),
        custom_params: Optional[Dict[str, Dict[str, Any]]] = None,
        early_stopping_rounds: int = 50,
    ):
        self.model_types = model_types
        self.custom_params = custom_params or {}
        self.early_stopping_rounds = early_stopping_rounds
        self.wrappers: Dict[str, TreeRegressorWrapper] = {}
        self.val_scores: Dict[str, Dict[str, float]] = {}
        self.best_model_name_: str = "lightgbm"

    def fit(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_val: Optional[pd.DataFrame] = None,
        y_val: Optional[pd.Series] = None,
    ) -> "MultiTreeModelRunner":
        self.wrappers = {}
        self.val_scores = {}

        best_mae = float("inf")
        best_name = self.model_types[0]

        for m_type in self.model_types:
            wrapper = TreeRegressorWrapper(
                model_type=m_type,
                params=self.custom_params.get(m_type),
                early_stopping_rounds=self.early_stopping_rounds,
            )
            wrapper.fit(X_train, y_train, X_val=X_val, y_val=y_val)
            self.wrappers[m_type] = wrapper

            if X_val is not None and y_val is not None and len(X_val) > 0:
                val_pred = wrapper.predict(X_val)
                y_va_arr = np.asarray(y_val, dtype=float)
                mae = float(np.mean(np.abs(y_va_arr - val_pred)))
                rmse = float(np.sqrt(np.mean((y_va_arr - val_pred) ** 2)))
            else:
                tr_pred = wrapper.predict(X_train)
                y_tr_arr = np.asarray(y_train, dtype=float)
                mae = float(np.mean(np.abs(y_tr_arr - tr_pred)))
                rmse = float(np.sqrt(np.mean((y_tr_arr - tr_pred) ** 2)))

            self.val_scores[m_type] = {"val_mae": mae, "val_rmse": rmse}
            if mae < best_mae:
                best_mae = mae
                best_name = m_type

        self.best_model_name_ = best_name
        return self

    @property
    def best_model(self) -> TreeRegressorWrapper:
        return self.wrappers[self.best_model_name_]

    def predict(self, X: pd.DataFrame, model_name: Optional[str] = None) -> np.ndarray:
        target = model_name or self.best_model_name_
        return self.wrappers[target].predict(X)
