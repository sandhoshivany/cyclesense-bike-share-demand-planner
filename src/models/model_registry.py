"""Unified model registry for creating, saving, and loading the three active forecasting models."""

from pathlib import Path
from typing import Callable, Dict, List

from src.models.base import BaseForecaster
from src.models.baseline import SeasonalNaiveBaseline
from src.models.gradient_boosting import GradientBoostingForecaster
from src.models.sarima import SarimaForecaster
from src.utils.config import MODELS_DIR


MODEL_FACTORIES: Dict[str, Callable[[], BaseForecaster]] = {
    "seasonal_naive": SeasonalNaiveBaseline,
    "hist_gradient_boosting": GradientBoostingForecaster,
    "sarima": SarimaForecaster,
}


def list_registered_models() -> List[str]:
    """Return all active registered model keys (strictly 3 models)."""
    return list(MODEL_FACTORIES.keys())


def create_model(model_key: str, **kwargs) -> BaseForecaster:
    """Instantiate a forecasting model by registry key."""
    if model_key not in MODEL_FACTORIES:
        raise KeyError(f"Unknown model key '{model_key}'. Available: {list_registered_models()}")
    return MODEL_FACTORIES[model_key](**kwargs)


def get_model_artifact_path(model_key: str, models_dir: Path = MODELS_DIR) -> Path:
    """Return canonical joblib artifact path for a model key."""
    return Path(models_dir) / f"{model_key}.joblib"


def save_model(model: BaseForecaster, models_dir: Path = MODELS_DIR) -> Path:
    """Persist fitted model to saved_models directory."""
    return model.save(get_model_artifact_path(model.model_key, models_dir=models_dir))


def load_saved_model(model_key: str, models_dir: Path = MODELS_DIR) -> BaseForecaster:
    """Load persisted model artifact by registry key."""
    path = get_model_artifact_path(model_key, models_dir=models_dir)
    if not path.exists():
        raise FileNotFoundError(
            f"Model artifact not found at {path}. Run the training/evaluation pipeline first."
        )
    return BaseForecaster.load(path)
