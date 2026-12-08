"""Unified model-faithful explanation orchestrator."""

from typing import Any, Dict, Optional

import numpy as np
import pandas as pd

from src.explainability.baseline_explainer import BaselineExplainer, HourlyMeanExplainer
from src.explainability.counterfactual import SarimaExplainer
from src.explainability.shap_explainer import ShapModelExplainer
from src.explainability.uncertainty import assess_forecast_uncertainty
from src.forecasting.rolling_forecaster import mask_future_observations
from src.models.base import BaseForecaster
from src.models.baseline import SeasonalNaiveBaseline
from src.models.gradient_boosting import GradientBoostingForecaster
from src.models.hourly_mean import HourlyMeanBaseline
from src.models.random_forest import RandomForestForecaster
from src.models.sarima import SarimaForecaster


def generate_explanation(
    model: BaseForecaster,
    full_df: pd.DataFrame,
    target_date: pd.Timestamp,
    train_df: pd.DataFrame,
    daily_predictions_by_model: Optional[Dict[str, np.ndarray]] = None,
    weather_override: Optional[pd.DataFrame] = None,
) -> Dict[str, Any]:
    """Generate model-specific day, peak-hour, and uncertainty explanations strictly from <= D-1 23:00 (plus optional weather scenario)."""
    target_day = pd.Timestamp(target_date).normalize()
    forecast_origin = target_day - pd.Timedelta(hours=1)
    masked_df = mask_future_observations(full_df, forecast_origin)

    if isinstance(model, (GradientBoostingForecaster, RandomForestForecaster)):
        explanation = ShapModelExplainer(model).explain_day(
            masked_df, target_day, train_df, weather_override=weather_override
        )
    elif isinstance(model, SeasonalNaiveBaseline):
        explanation = BaselineExplainer(model).explain_day(
            masked_df, target_day, train_df, weather_override=weather_override
        )
    elif isinstance(model, HourlyMeanBaseline):
        explanation = HourlyMeanExplainer(model).explain_day(masked_df, target_day, train_df)
    elif isinstance(model, SarimaForecaster):
        explanation = SarimaExplainer(model).explain_day(
            masked_df, target_day, train_df, weather_override=weather_override
        )
    else:
        raise TypeError(f"No explainer implemented for model type: {type(model)}")

    explanation["uncertainty"] = assess_forecast_uncertainty(
        masked_df=masked_df,
        target_date=target_day,
        train_df=train_df,
        daily_predictions_by_model=daily_predictions_by_model,
        weather_override=weather_override,
    )
    return explanation
