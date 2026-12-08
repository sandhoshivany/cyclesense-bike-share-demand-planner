"""Feature-based Random Forest forecaster using leakage-safe calendar and lag features."""

import time
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor

from src.features.feature_engineering import FeatureConfig
from src.models._tabular_common import (
    build_tabular_day_features,
    compute_tabular_training_artifacts,
    format_tabular_day_predictions,
    prepare_tabular_training_data,
)
from src.models.base import BaseForecaster
from src.utils.config import RANDOM_STATE


class RandomForestForecaster(BaseForecaster):
    """Bagged decision-tree ensemble forecaster over deterministic calendar and causal lag features."""

    model_key = "random_forest"
    display_name = "Random Forest Regressor"
    complexity_label = "Medium (Bagged Tree Ensemble)"

    def __init__(
        self,
        feature_config: Optional[FeatureConfig] = None,
        n_estimators: int = 80,
        max_depth: Optional[int] = 12,
        min_samples_leaf: int = 8,
        max_features: str = "sqrt",
        use_extra_trees: bool = False,
        target_transform: str = "none",
        train_window_days: Optional[int] = None,
        random_state: int = RANDOM_STATE,
    ) -> None:
        super().__init__()
        self.feature_config = feature_config or FeatureConfig(history_window_days=28, lag_mode="lag_24", include_rolling=False)
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.use_extra_trees = use_extra_trees
        self.target_transform = target_transform
        self.train_window_days = train_window_days
        self.random_state = random_state

        tree_cls = ExtraTreesRegressor if use_extra_trees else RandomForestRegressor
        self.model = tree_cls(
            n_estimators=n_estimators,
            max_depth=max_depth,
            min_samples_leaf=min_samples_leaf,
            max_features=max_features,
            random_state=random_state,
            n_jobs=1,
        )
        self.feature_names: List[str] = []
        self.background_features: Optional[pd.DataFrame] = None
        self.feature_importances_: Dict[str, float] = {}
        self.training_stats: Dict[str, Any] = {}

    def fit(self, train_df: pd.DataFrame, compute_artifacts: bool = True) -> "RandomForestForecaster":
        """Fit RandomForestRegressor strictly on observed pre-test training rows."""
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
    ) -> pd.DataFrame:
        return build_tabular_day_features(
            full_df=full_df,
            target_date=target_date,
            feature_config=self.feature_config,
            feature_names=self.feature_names,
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
    ) -> pd.DataFrame:
        """Generate 24 hourly predictions for target_date strictly <= D-1 23:00."""
        if not self.is_fitted:
            raise RuntimeError("Model must be fitted before calling predict_day.")
        target_day = pd.Timestamp(target_date).normalize()
        forecast_origin = target_day - pd.Timedelta(hours=1)
        X_day = self.build_day_features(full_df, target_day)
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
        t_win = f", train_win={self.train_window_days}d" if getattr(self, "train_window_days", None) else ""
        return (
            f"n_estimators={self.n_estimators}, max_depth={self.max_depth}, "
            f"min_leaf={self.min_samples_leaf}, lags={self.feature_config.lag_mode}{t_win}"
        )
