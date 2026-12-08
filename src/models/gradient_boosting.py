"""Feature-based Gradient Boosting forecaster (HistGradientBoostingRegressor)."""

import time
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, HistGradientBoostingRegressor

from src.features.feature_engineering import FeatureConfig
from src.models._tabular_common import (
    build_tabular_day_features,
    compute_tabular_training_artifacts,
    format_tabular_day_predictions,
    prepare_tabular_training_data,
)
from src.models.base import BaseForecaster
from src.utils.config import RANDOM_STATE


class GradientBoostingForecaster(BaseForecaster):
    """Leakage-safe tree ensemble forecaster using calendar and historical demand lags."""

    model_key = "hist_gradient_boosting"
    display_name = "HistGradientBoosting Regressor"
    complexity_label = "Medium (Tree Ensemble)"

    def __init__(
        self,
        estimator_type: str = "hist_gbm",
        feature_config: Optional[FeatureConfig] = None,
        max_iter: int = 300,
        max_depth: Optional[int] = 8,
        max_leaf_nodes: Optional[int] = 31,
        learning_rate: float = 0.05,
        min_samples_leaf: int = 20,
        l2_regularization: float = 1.0,
        loss: str = "squared_error",
        target_transform: str = "none",
        train_window_days: Optional[int] = None,
        random_state: int = RANDOM_STATE,
    ) -> None:
        super().__init__()
        self.estimator_type = estimator_type
        self.feature_config = feature_config or FeatureConfig()
        self.max_iter = max_iter
        self.max_depth = max_depth
        self.max_leaf_nodes = max_leaf_nodes
        self.learning_rate = learning_rate
        self.min_samples_leaf = min_samples_leaf
        self.l2_regularization = l2_regularization
        self.loss = loss
        self.target_transform = target_transform
        self.train_window_days = train_window_days
        self.random_state = random_state

        if estimator_type == "gbr":
            self.model_key = "gradient_boosting"
            self.display_name = "GradientBoosting Regressor"
            self.model = GradientBoostingRegressor(
                n_estimators=max_iter,
                max_depth=max_depth or 5,
                learning_rate=learning_rate,
                min_samples_leaf=min_samples_leaf,
                random_state=random_state,
            )
        else:
            self.model = HistGradientBoostingRegressor(
                max_iter=max_iter,
                max_depth=max_depth,
                max_leaf_nodes=max_leaf_nodes,
                learning_rate=learning_rate,
                min_samples_leaf=min_samples_leaf,
                l2_regularization=l2_regularization,
                loss=loss,
                random_state=random_state,
            )

        self.feature_names: List[str] = []
        self.background_features: Optional[pd.DataFrame] = None
        self.feature_importances_: Dict[str, float] = {}
        self.training_stats: Dict[str, Any] = {}

    def fit(self, train_df: pd.DataFrame, compute_artifacts: bool = True) -> "GradientBoostingForecaster":
        """Train model strictly on pre-test training rows with observed target values."""
        t0 = time.perf_counter()
        X_train, y_train, train_valid_df, feat_cols = prepare_tabular_training_data(
            train_df,
            self.feature_config,
            train_window_days=getattr(self, "train_window_days", None),
        )
        y_fit = np.log1p(y_train) if getattr(self, "target_transform", "none") == "log1p" else y_train
        self.model.fit(X_train, y_fit)
        self.feature_names = feat_cols

        if compute_artifacts:
            bg, stats, perm_imp = compute_tabular_training_artifacts(
                estimator=self.model,
                X_train=X_train,
                y_train=y_fit,
                train_valid_df=train_valid_df,
                feature_names=self.feature_names,
                random_state=self.random_state,
            )
            self.background_features = bg
            self.training_stats = stats
            self.feature_importances_ = perm_imp

        self.train_runtime_sec = float(time.perf_counter() - t0)
        self.is_fitted = True
        return self

    def build_day_features(
        self,
        full_df: pd.DataFrame,
        target_date: pd.Timestamp,
        weather_override: Optional[pd.DataFrame] = None,
    ) -> pd.DataFrame:
        """Build the 24-row feature matrix for target_date strictly from history <= D-1 23:00 (or live weather scenario)."""
        return build_tabular_day_features(
            full_df=full_df,
            target_date=target_date,
            feature_config=self.feature_config,
            feature_names=self.feature_names,
            weather_override=weather_override,
        )

    def predict_from_features(self, X: pd.DataFrame) -> np.ndarray:
        """Predict directly from a pre-built feature DataFrame (used in counterfactuals/SHAP)."""
        preds = self.model.predict(X[self.feature_names])
        if getattr(self, "target_transform", "none") == "log1p":
            preds = np.expm1(preds)
        return np.clip(preds, 0.0, None)

    def predict_day(
        self,
        full_df: pd.DataFrame,
        target_date: pd.Timestamp,
        weather_override: Optional[pd.DataFrame] = None,
    ) -> pd.DataFrame:
        """Generate 24 hourly predictions for target_date using only data <= D-1 23:00 (plus optional weather scenario)."""
        if not self.is_fitted:
            raise RuntimeError("Model must be fitted before calling predict_day.")

        target_day = pd.Timestamp(target_date).normalize()
        forecast_origin = target_day - pd.Timedelta(hours=1)
        X_day = self.build_day_features(full_df, target_day, weather_override=weather_override)
        preds = self.predict_from_features(X_day)

        return format_tabular_day_predictions(
            X_day=X_day,
            preds=preds,
            target_day=target_day,
            forecast_origin=forecast_origin,
            model_key=self.model_key,
            display_name=self.display_name,
        )

    def get_config_summary(self) -> str:
        xtra = []
        if getattr(self, "max_leaf_nodes", 31) != 31:
            xtra.append(f"leaves={self.max_leaf_nodes}")
        if getattr(self, "min_samples_leaf", 20) != 20:
            xtra.append(f"min_leaf={self.min_samples_leaf}")
        if getattr(self, "l2_regularization", 1.0) != 1.0:
            xtra.append(f"l2={self.l2_regularization}")
        if getattr(self, "train_window_days", None) is not None:
            xtra.append(f"train_win={self.train_window_days}d")
        if getattr(self, "loss", "squared_error") != "squared_error":
            xtra.append(f"loss={self.loss}")
        if getattr(self, "target_transform", "none") != "none":
            xtra.append(f"target={self.target_transform}")
        if self.feature_config.include_short_rolling:
            xtra.append("short_roll=True")
        if self.feature_config.include_momentum:
            xtra.append("momentum=True")
        if self.feature_config.include_interactions:
            xtra.append("interactions=True")
        if self.feature_config.include_weather:
            xtra.append("weather=True")
        suffix = (", " + ", ".join(xtra)) if xtra else ""
        return (
            f"max_iter={self.max_iter}, max_depth={self.max_depth}, "
            f"lr={self.learning_rate}, window={self.feature_config.history_window_days}d, "
            f"lags={self.feature_config.lag_mode}{suffix}"
        )
