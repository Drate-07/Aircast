# AirCast

**Next-day Air Quality Index forecasts for Indian cities.**

AirCast predicts a city's AQI for tomorrow from today's AQI and pollutant readings, together with the AQI history available through today. The model features are today's AQI, PM2.5, CO, PM10, SO2, NO2 and NOx; yesterday's AQI; and the 3-day and 7-day rolling AQI averages calculated from prior days. Missing pollutant readings are imputed by the fitted pipeline.

## Held-out results

All models below are scored on the same **7,977 test rows** for which the next-day target, persistence baseline and 7-day baseline window are observed. The split is chronological: training uses dates before **27 May 2019**, and testing uses dates from that date onward. A date-based split keeps future observations out of training and better reflects forecasting on later days than a random row split would.

| Model | MAE | RMSE | R² | Test rows |
|---|---:|---:|---:|---:|
| Persistence (tomorrow = today) | 21.89 | 45.82 | 0.801 | 7,977 |
| Reduced Linear Regression | 22.54 | 39.82 | 0.850 | 7,977 |
| Historical Linear Regression | 21.24 | 38.83 | 0.857 | 7,977 |
| Tuned Random Forest | **19.21** | 40.37 | 0.846 | 7,977 |
| Gradient Boosting | 20.83 | 40.66 | 0.843 | 7,977 |
| XGBoost | 19.83 | 41.93 | 0.834 | 7,977 |

The Random Forest was selected using chronological cross-validation on the training period (500 trees, `min_samples_leaf=5`, `max_features=0.7`). The final table uses the shared test subset for every model.

## Known weak spots

- Errors are substantially larger for **Ahmedabad**, whose AQI distribution is unusually high and variable.
- Predictions are less reliable on **very high-AQI days** and pollution spikes; the overall MAE does not describe those extremes well.
- The source data is historical daily data through 2020, not a live feed. A forecast for a selected historical date can be compared with the next recorded AQI when available.
- The project covers the cities and reporting patterns present in the source dataset; it may not generalize to other locations or monitoring systems.

## Run the app

From the project root, install dependencies and start Streamlit:

```bash
python -m venv .venv
# Activate the environment, then:
pip install -r requirements.txt
streamlit run app/streamlit_app.py
```

The repository includes `data/raw/city_day.csv` and the compressed tuned model bundle at `models/aircast_models.pkl`; the app loads both from those paths. To run the tests, install the development requirements and run `pytest`:

```bash
pip install -r requirements-dev.txt
pytest -q
```

## Project files

- `notebooks/01_eda.ipynb` — exploratory data analysis.
- `notebooks/02_model_training.ipynb` — feature engineering, model selection, shared-row evaluation, and monthly error analysis.
- `src/aircast/predict.py` — reusable model loading and inference functions.
- `app/streamlit_app.py` — Streamlit interface.
- `tests/test_predict.py` — inference, leakage, and bundle tests.
