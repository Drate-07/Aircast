from datetime import date, timedelta

import pandas as pd
import pytest

from src.aircast.predict import (
    load_model_bundle,
    predict_next_day_aqi,
)

FEATURES = [
    "AQI", "PM2.5", "CO", "PM10", "SO2", "NO2", "NOx",
    "AQI_Lag_1", "AQI_Rolling_3", "AQI_Rolling_7",
]


class CaptureModel:
    def predict(self, frame):
        self.frame = frame.copy()
        return [123.0]


def make_history(rows=8):
    dates = [date(2020, 1, 1) + timedelta(days=i) for i in range(rows)]
    return pd.DataFrame({
        "Date": dates,
        "AQI": [10.0 * (i + 1) for i in range(rows)],
        "PM2.5": [1.0] * rows,
        "CO": [1.0] * rows,
        "PM10": [1.0] * rows,
        "SO2": [1.0] * rows,
        "NO2": [1.0] * rows,
        "NOx": [1.0] * rows,
        "Next_Day_AQI": [99999.0] * rows,
    })


def test_prediction_features_do_not_use_target_day_values():
    history = make_history()
    model = CaptureModel()

    prediction = predict_next_day_aqi(history, model, FEATURES)

    assert prediction == 123.0
    assert list(model.frame.columns) == FEATURES
    row = model.frame.iloc[0]
    assert row["AQI"] == 80.0
    assert row["AQI_Lag_1"] == 70.0
    assert row["AQI_Rolling_3"] == pytest.approx(60.0)
    assert row["AQI_Rolling_7"] == pytest.approx(40.0)
    assert "Next_Day_AQI" not in model.frame.columns


def test_prediction_requires_at_least_eight_rows():
    with pytest.raises(ValueError, match="At least 8"):
        predict_next_day_aqi(make_history(7), CaptureModel(), FEATURES)


def test_saved_bundle_has_expected_features():
    bundle = load_model_bundle()

    assert bundle["features"] == FEATURES
    assert "random_forest" in bundle
    assert "historical_linear_regression" in bundle
