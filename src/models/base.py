"""Base interface for all CycleSense AI forecasting models."""

import sys
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Dict

import joblib
import pandas as pd


def _ensure_pickle_compat() -> None:
    """Ensure project modules and scikit-learn Cython aliases resolve across Python/OS builds."""
    project_root = str(Path(__file__).resolve().parents[2])
    if project_root not in sys.path:
        sys.path.insert(0, project_root)

    try:
        import sklearn._loss._loss as _sklearn_cy_loss  # noqa: PLC0415
        import sklearn._loss.loss  # noqa: F401, PLC0415
        import sklearn.ensemble._hist_gradient_boosting.gradient_boosting  # noqa: F401, PLC0415

        # HistGradientBoosting pickles created on some platforms reference top-level '_loss'.
        sys.modules.setdefault("_loss", _sklearn_cy_loss)
    except ImportError:
        pass


class BaseForecaster(ABC):
    """Common interface exposed by every forecasting model in the registry."""

    model_key: str = "base"
    display_name: str = "Base Forecaster"
    complexity_label: str = "Low"

    def __init__(self) -> None:
        self.train_runtime_sec: float = 0.0
        self.is_fitted: bool = False

    @abstractmethod
    def fit(self, train_df: pd.DataFrame) -> "BaseForecaster":
        """Fit model strictly on pre-test training observations."""

    @abstractmethod
    def predict_day(
        self,
        full_df: pd.DataFrame,
        target_date: pd.Timestamp,
    ) -> pd.DataFrame:
        """Generate 24 hourly predictions for ``target_date`` using only data <= D-1 23:00."""

    @abstractmethod
    def get_config_summary(self) -> str:
        """Return concise human-readable configuration string."""

    def get_metadata(self) -> Dict[str, Any]:
        """Return model metadata for registry and comparison tables."""
        return {
            "model_key": self.model_key,
            "display_name": self.display_name,
            "complexity_label": self.complexity_label,
            "config_summary": self.get_config_summary(),
            "train_runtime_sec": self.train_runtime_sec,
            "is_fitted": self.is_fitted,
        }

    def save(self, path: Path) -> Path:
        """Persist fitted model object with compressed joblib."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path, compress=3)
        return path

    @classmethod
    def load(cls, path: Path) -> "BaseForecaster":
        """Load persisted model object with joblib after ensuring pickle module compatibility."""
        _ensure_pickle_compat()
        return joblib.load(path)
