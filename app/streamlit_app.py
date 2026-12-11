"""AirCast: Streamlit demo for next-day AQI prediction.

Run from the project root:
    streamlit run app/streamlit_app.py
"""

import sys
from datetime import date, timedelta
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.predict import load_model_bundle, predict_next_day_aqi  # noqa: E402

DATA_PATH = ROOT / "data" / "raw" / "city_day.csv"

MODELS = {
    "Random Forest": "random_forest",
    "Linear Regression (with AQI history)": "historical_linear_regression",
}
# Test-set scores from notebooks/02_model_training.ipynb (split at 2019-05-27).
MODEL_SCORES = {
    "random_forest": {"MAE": 19.89, "RMSE": 42.28, "R2": 0.835},
    "historical_linear_regression": {"MAE": 21.82, "RMSE": 39.84, "R2": 0.853},
}
PERSISTENCE_MAE = 21.89

POLLUTANTS = ["PM2.5", "PM10", "CO", "SO2", "NO2", "NOx"]
POLLUTANT_UNITS = {
    "PM2.5": "µg/m³",
    "PM10": "µg/m³",
    "CO": "mg/m³",
    "SO2": "µg/m³",
    "NO2": "µg/m³",
    "NOx": "ppb",
}

# CPCB National AQI categories.
AQI_CATEGORIES = [
    (50, "Good", "#009966", "Minimal impact."),
    (100, "Satisfactory", "#84CF33", "Minor breathing discomfort for sensitive people."),
    (200, "Moderate", "#FFDE33", "Breathing discomfort for people with lung or heart disease, children and older adults."),
    (300, "Poor", "#FF9933", "Breathing discomfort for most people on prolonged exposure."),
    (400, "Very Poor", "#CC0033", "Respiratory illness on prolonged exposure."),
    (float("inf"), "Severe", "#7E0023", "Affects healthy people; serious impact on those with existing disease."),
]


def aqi_category(aqi: float) -> tuple[str, str, str]:
    for upper, name, colour, note in AQI_CATEGORIES:
        if aqi <= upper:
            return name, colour, note
    return AQI_CATEGORIES[-1][1:]


def category_badge(aqi: float) -> None:
    name, colour, note = aqi_category(aqi)
    text_colour = "#000000" if name in {"Satisfactory", "Moderate"} else "#FFFFFF"
    st.markdown(
        f"""
        <div style="background:{colour};color:{text_colour};padding:0.9rem 1.1rem;
                    border-radius:0.6rem;margin:0.4rem 0 1rem 0;">
            <div style="font-size:1.25rem;font-weight:700;">{name}</div>
            <div style="font-size:0.95rem;">{note}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


@st.cache_resource(show_spinner="Loading the trained models…")
def get_bundle() -> dict:
    return load_model_bundle()


@st.cache_data(show_spinner="Loading air-quality data…")
def get_data() -> pd.DataFrame:
    df = pd.read_csv(DATA_PATH, parse_dates=["Date"])
    return df.sort_values(["City", "Date"]).reset_index(drop=True)


def predict(history: pd.DataFrame, bundle: dict, model_key: str) -> float:
    value = predict_next_day_aqi(history, bundle[model_key], bundle["features"])
    return max(0.0, value)


def history_chart(
    recent: pd.DataFrame,
    forecast_date: pd.Timestamp,
    predicted: float,
    actual: float | None,
) -> alt.LayerChart:
    observed = recent[["Date", "AQI"]].dropna().assign(Series="Observed AQI")
    points = [{"Date": forecast_date, "AQI": predicted, "Series": "Predicted"}]
    if actual is not None:
        points.append({"Date": forecast_date, "AQI": actual, "Series": "Actual"})
    markers = pd.DataFrame(points)

    colour = alt.Scale(
        domain=["Observed AQI", "Predicted", "Actual"],
        range=["#4C78A8", "#E45756", "#54A24B"],
    )
    line = (
        alt.Chart(observed)
        .mark_line(point=True)
        .encode(
            x=alt.X("Date:T", title=None),
            y=alt.Y("AQI:Q", title="AQI"),
            color=alt.Color(
                "Series:N", scale=colour, title=None,
                legend=alt.Legend(orient="top"),
            ),
            tooltip=[alt.Tooltip("Date:T"), alt.Tooltip("AQI:Q", format=".0f")],
        )
    )
    dots = (
        alt.Chart(markers)
        .mark_point(size=160, filled=True)
        .encode(
            x="Date:T",
            y="AQI:Q",
            color=alt.Color("Series:N", scale=colour, title=None),
            tooltip=[
                alt.Tooltip("Series:N"),
                alt.Tooltip("Date:T"),
                alt.Tooltip("AQI:Q", format=".0f"),
            ],
        )
    )
    return (line + dots).properties(height=320)


# ---------------------------------------------------------------- page setup
st.set_page_config(page_title="AirCast", page_icon="🌫️", layout="wide")

try:
    bundle = get_bundle()
except (FileNotFoundError, ValueError) as error:
    st.error(f"Couldn't load the model bundle: {error}")
    st.info("Run notebooks/02_model_training.ipynb to create notebooks/models/aircast_models.pkl.")
    st.stop()

if not DATA_PATH.is_file():
    st.error(f"Data file not found at {DATA_PATH}.")
    st.info("Download city_day.csv from the Kaggle 'Air Quality Data in India' dataset into data/raw/.")
    st.stop()

data = get_data()
cities = sorted(data["City"].unique())

with st.sidebar:
    st.header("Model")
    model_label = st.radio("Choose a model", list(MODELS), label_visibility="collapsed")
    model_key = MODELS[model_label]
    scores = MODEL_SCORES[model_key]
    st.markdown(
        f"**Test-set error**  \n"
        f"MAE {scores['MAE']:.1f} · RMSE {scores['RMSE']:.1f} · R² {scores['R2']:.3f}  \n"
        f"<small>Baseline (\"tomorrow = today\") MAE: {PERSISTENCE_MAE:.1f}</small>",
        unsafe_allow_html=True,
    )
    st.divider()
    st.subheader("How it works")
    st.markdown(
        "The model uses today's AQI and six pollutant readings, plus "
        "yesterday's AQI and the 3- and 7-day AQI averages, to predict "
        "tomorrow's AQI.\n\n"
        "Data: CPCB daily readings for 26 Indian cities, Jan 2015 – Jul 2020. "
        "Trained on data before 27 May 2019 and tested on the rest."
    )

st.title("🌫️ AirCast")
st.caption("Next-day Air Quality Index (AQI) forecasts for Indian cities")

city_tab, manual_tab = st.tabs(["📍 City history", "✍️ Enter your own readings"])

# ------------------------------------------------------------ city history
with city_tab:
    left, right = st.columns([1, 1])
    with left:
        default_city = cities.index("Delhi") if "Delhi" in cities else 0
        city = st.selectbox("City", cities, index=default_city)

    city_df = data[data["City"] == city].reset_index(drop=True)
    first_usable = city_df["Date"].iloc[min(7, len(city_df) - 1)].date()
    last_date = city_df["Date"].iloc[-1].date()

    with right:
        chosen = st.date_input(
            "Predict the day after",
            value=last_date - timedelta(days=1),
            min_value=first_usable,
            max_value=last_date,
            key=f"date_{city}",
            help="The model sees readings up to this date and forecasts the next day.",
        )

    chosen_ts = pd.Timestamp(chosen)
    history = city_df[city_df["Date"] <= chosen_ts]
    today_row = history.iloc[-1]
    forecast_date = chosen_ts + pd.Timedelta(days=1)

    if pd.isna(today_row["AQI"]):
        st.warning(
            f"{city} has no AQI recorded on {chosen:%d %b %Y}, so the model fills it "
            "with a typical value. Expect a rough forecast; try another date."
        )

    predicted = predict(history, bundle, model_key)
    next_row = city_df[city_df["Date"] == forecast_date]
    actual = None
    if not next_row.empty and pd.notna(next_row["AQI"].iloc[0]):
        actual = float(next_row["AQI"].iloc[0])

    today_aqi = today_row["AQI"]
    m1, m2, m3 = st.columns(3)
    m1.metric(
        f"AQI on {chosen:%d %b %Y}",
        "—" if pd.isna(today_aqi) else f"{today_aqi:.0f}",
    )
    m2.metric(
        f"Predicted for {forecast_date:%d %b %Y}",
        f"{predicted:.0f}",
        delta=None if pd.isna(today_aqi) else f"{predicted - today_aqi:+.0f} vs today",
        delta_color="inverse",
    )
    if actual is not None:
        m3.metric(f"Actual ({abs(predicted - actual):.0f} points off)", f"{actual:.0f}")
    else:
        m3.metric("Actual", "not in data")

    category_badge(predicted)

    recent = history.tail(30)
    st.altair_chart(
        history_chart(recent, forecast_date, predicted, actual),
        width="stretch",
    )

    with st.expander("Readings the model used"):
        shown = history.tail(8)[["Date", "AQI", *POLLUTANTS]].copy()
        shown["Date"] = shown["Date"].dt.strftime("%d %b %Y")
        st.dataframe(shown.set_index("Date").round(1), width="stretch")
        st.caption("Missing values (blank) are filled with training-set medians.")

# --------------------------------------------------------- manual readings
with manual_tab:
    st.write(
        "Enter today's readings and the AQI for the past week. "
        "Values are pre-filled from a city's last day in the dataset; change any of them."
    )
    prefill_city = st.selectbox("Pre-fill from", cities, index=default_city, key="prefill")
    prefill = data[data["City"] == prefill_city].dropna(subset=["AQI"]).tail(8)

    def default(column: str, row: int = -1) -> float:
        if len(prefill) == 0:
            return 0.0
        value = prefill[column].iloc[row] if len(prefill) >= abs(row) else None
        return 0.0 if value is None or pd.isna(value) else float(round(value, 2))

    with st.form("manual_form"):
        st.markdown("**Today**")
        today_cols = st.columns(len(POLLUTANTS) + 1)
        today_values = {
            "AQI": today_cols[0].number_input(
                "AQI", min_value=0.0, value=default("AQI"), step=1.0,
                key=f"aqi_today_{prefill_city}",
            )
        }
        for col, pollutant in zip(today_cols[1:], POLLUTANTS):
            today_values[pollutant] = col.number_input(
                f"{pollutant} ({POLLUTANT_UNITS[pollutant]})",
                min_value=0.0,
                value=default(pollutant),
                step=1.0,
                key=f"{pollutant}_{prefill_city}",
            )

        st.markdown("**AQI on the previous 7 days**")
        past_cols = st.columns(7)
        past_aqi = []
        for days_ago, col in zip(range(7, 0, -1), past_cols):
            label = "Yesterday" if days_ago == 1 else f"{days_ago} days ago"
            past_aqi.append(
                col.number_input(
                    label,
                    min_value=0.0,
                    value=default("AQI", -1 - days_ago),
                    step=1.0,
                    key=f"aqi_{days_ago}_{prefill_city}",
                )
            )

        submitted = st.form_submit_button("Predict tomorrow's AQI", type="primary")

    if submitted:
        today = pd.Timestamp(date.today())
        dates = [today - pd.Timedelta(days=d) for d in range(7, -1, -1)]
        manual_history = pd.DataFrame({"Date": dates, "AQI": [*past_aqi, today_values["AQI"]]})
        for pollutant in POLLUTANTS:
            manual_history[pollutant] = [None] * 7 + [today_values[pollutant]]

        manual_pred = predict(manual_history, bundle, model_key)
        a, b = st.columns(2)
        a.metric("Today's AQI", f"{today_values['AQI']:.0f}")
        b.metric(
            "Predicted AQI tomorrow",
            f"{manual_pred:.0f}",
            delta=f"{manual_pred - today_values['AQI']:+.0f} vs today",
            delta_color="inverse",
        )
        category_badge(manual_pred)
        st.caption(
            f"Typical error on held-out data: about ±{MODEL_SCORES[model_key]['MAE']:.0f} AQI points, "
            "larger on very polluted days."
        )
