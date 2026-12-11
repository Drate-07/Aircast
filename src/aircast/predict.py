"""Reusable inference helpers for the saved AirCast model bundle."""

from pathlib import Path
from typing import Any

import joblib
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL_BUNDLE = PROJECT_ROOT / "models" / "aircast_models.pkl"
LEGACY_MODEL_BUNDLE = (
    PROJECT_ROOT / "notebooks" / "models" / "aircast_models.pkl"
)


def load_model_bundle(model_path: str | Path | None = None) -> dict[str, Any]:
    """Load the trained pipelines and feature definitions saved by the notebook."""
    path = Path(model_path) if model_path is not None else DEFAULT_MODEL_BUNDLE
    if model_path is None and not path.is_file() and LEGACY_MODEL_BUNDLE.is_file():
        path = LEGACY_MODEL_BUNDLE
    if not path.is_file():
        raise FileNotFoundError(
            f"AirCast model bundle not found at {path}. "
            "Pass its path explicitly if it is stored elsewhere."
        )

    bundle = joblib.load(path)
    required_keys = {"random_forest", "historical_linear_regression", "features"}
    missing_keys = required_keys.difference(bundle)
    if missing_keys:
        raise ValueError(
            f"Model bundle is missing required keys: {sorted(missing_keys)}"
        )
    return bundle


def predict_next_day_aqi(
    city_history: pd.DataFrame,
    model: Any,
    features: list[str] | tuple[str, ...],
) -> float:
    """Predict next-day AQI from a city's dated daily history.

    ``features`` should come from the saved model bundle so inference uses the
    exact feature names and ordering used during training.
    """
    if not isinstance(city_history, pd.DataFrame):
        raise TypeError("city_history must be a pandas DataFrame.")

    missing_columns = [
        column for column in ("Date", "AQI") if column not in city_history.columns
    ]
    if missing_columns:
        raise ValueError(f"Missing required columns: {missing_columns}")
    if not features:
        raise ValueError("features must contain the model's saved feature names.")

    history = city_history.copy()
    history["Date"] = pd.to_datetime(history["Date"], errors="coerce")
    history = history.dropna(subset=["Date"]).sort_values("Date")
    if len(history) < 8:
        raise ValueError("At least 8 dated observations are required.")

    history["AQI_Lag_1"] = history["AQI"].shift(1)
    history["AQI_Rolling_3"] = history["AQI"].shift(1).rolling(3).mean()
    history["AQI_Rolling_7"] = history["AQI"].shift(1).rolling(7).mean()

    latest = history.iloc[[-1]]
    missing_features = [name for name in features if name not in latest.columns]
    if missing_features:
        raise ValueError(
            "History is missing columns required by the saved model: "
            f"{missing_features}"
        )

    prediction = model.predict(latest.loc[:, list(features)])[0]
    return float(prediction)


def predict_with_bundle(
    city_history: pd.DataFrame,
    model_name: str = "random_forest",
    model_bundle: dict[str, Any] | None = None,
) -> float:
    """Predict with a named pipeline from the saved bundle."""
    bundle = model_bundle if model_bundle is not None else load_model_bundle()
    if model_name not in bundle:
        available = [key for key in bundle if key != "features" and key != "target"]
        raise KeyError(
            f"Unknown model {model_name!r}. Available models: {available}"
        )
    return predict_next_day_aqi(city_history, bundle[model_name], bundle["features"])
