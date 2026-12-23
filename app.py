
import streamlit as st
import pandas as pd
import joblib

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Bike Rental Demand Predictor",
    page_icon="🚲",
    layout="wide"
)

# --------------------------------------------------
# LOAD TRAINED MODELS
# --------------------------------------------------

@st.cache_resource
def load_models():
    return joblib.load("model/models.joblib")


try:
    bundle = load_models()
except FileNotFoundError:
    st.error(
        "Trained models not found. "
        "Please run: python train_model.py"
    )
    st.stop()

regression_model = bundle["regression_pipeline"]
classifier_model = bundle["classifier_pipeline"]

features = bundle["features"]
classifier_name = bundle["classifier_name"]
cutoff = bundle["cutoff"]

# --------------------------------------------------
# WEBSITE HEADER
# --------------------------------------------------

st.title("🚲 Bike Rental Demand Prediction System")

st.markdown(
    """
    ### Smart demand forecasting for bicycle rental operators

    This application helps rental operators plan bicycle availability.

    Enter the weather and time conditions to receive:

    - An estimated number of hourly bicycle rentals.
    - A separate high-demand alert.

    **Alert threshold:** 100 or more rentals per hour.
    """
)

st.divider()

# --------------------------------------------------
# INPUT FORM
# --------------------------------------------------

st.subheader("Enter Rental Conditions")

with st.form("prediction_form"):

    st.markdown("### Time and Calendar Information")

    col1, col2, col3 = st.columns(3)

    with col1:
        season = st.selectbox(
            "Season",
            options=[1, 2, 3, 4],
            format_func=lambda x: {
                1: "Spring",
                2: "Summer",
                3: "Fall",
                4: "Winter"
            }[x]
        )

    with col2:
        year = st.selectbox(
            "Year",
            options=[0, 1],
            format_func=lambda x: {
                0: "2011",
                1: "2012"
            }[x]
        )

    with col3:
        month = st.number_input(
            "Month (1–12)",
            min_value=1,
            max_value=12,
            value=6,
            step=1
        )

    col4, col5, col6 = st.columns(3)

    with col4:
        hour = st.number_input(
            "Hour (0–23)",
            min_value=0,
            max_value=23,
            value=9,
            step=1
        )

    with col5:
        weekday = st.number_input(
            "Weekday (0=Sunday, 6=Saturday)",
            min_value=0,
            max_value=6,
            value=1,
            step=1
        )

    with col6:
        holiday = st.selectbox(
            "Is it a holiday?",
            options=[0, 1],
            format_func=lambda x: "Yes" if x == 1 else "No"
        )

    workingday = st.selectbox(
        "Is it a working day?",
        options=[0, 1],
        format_func=lambda x: "Yes" if x == 1 else "No"
    )

    st.divider()

    st.markdown("### Weather Information")

    col7, col8, col9 = st.columns(3)

    with col7:
        weather = st.selectbox(
            "Weather Situation",
            options=[1, 2, 3, 4],
            format_func=lambda x: {
                1: "Clear / Mostly Clear",
                2: "Mist / Cloudy",
                3: "Light Snow / Rain",
                4: "Heavy Rain / Snow"
            }[x]
        )

    with col8:
        temperature = st.number_input(
            "Temperature (normalized 0–1)",
            min_value=0.0,
            max_value=1.0,
            value=0.50,
            step=0.01
        )

    with col9:
        feels_like = st.number_input(
            "Feels-like Temperature (normalized 0–1)",
            min_value=0.0,
            max_value=1.0,
            value=0.48,
            step=0.01
        )

    col10, col11 = st.columns(2)

    with col10:
        humidity = st.number_input(
            "Humidity (normalized 0–1)",
            min_value=0.0,
            max_value=1.0,
            value=0.50,
            step=0.01
        )

    with col11:
        windspeed = st.number_input(
            "Wind Speed (normalized 0–1)",
            min_value=0.0,
            max_value=1.0,
            value=0.20,
            step=0.01
        )

    submitted = st.form_submit_button(
        "Predict Rental Demand",
        type="primary",
        use_container_width=True
    )

# --------------------------------------------------
# PREDICTION
# --------------------------------------------------

if submitted:

    # Validate calendar consistency
    if holiday == 1 and workingday == 1:
        st.error(
            "Invalid input: A holiday cannot be a working day."
        )

    else:

        input_data = {
            "season": season,
            "yr": year,
            "mnth": month,
            "hr": hour,
            "holiday": holiday,
            "weekday": weekday,
            "workingday": workingday,
            "weathersit": weather,
            "temp": temperature,
            "atemp": feels_like,
            "hum": humidity,
            "windspeed": windspeed
        }

        # Preserve training feature order
        input_df = pd.DataFrame(
            [input_data],
            columns=features
        )

        # Run both saved pipelines
        estimated_rentals = regression_model.predict(
            input_df
        )[0]

        alert_prediction = classifier_model.predict(
            input_df
        )[0]

        # ------------------------------------------
        # DISPLAY RESULTS
        # ------------------------------------------

        st.divider()

        st.header("Prediction Results")

        result1, result2 = st.columns(2)

        with result1:
            st.metric(
                label="Estimated Hourly Rentals",
                value=f"{estimated_rentals:.2f} bicycles"
            )

            st.caption(
                "Model: Linear Regression"
            )

        with result2:

            if alert_prediction == 1:
                st.error(
                    "HIGH DEMAND ALERT: "
                    "100 or more rentals expected"
                )
            else:
                st.success(
                    "LOW DEMAND ALERT: "
                    "Below 100 rentals expected"
                )

            st.caption(
                f"Model: {classifier_name}"
            )

        # ------------------------------------------
        # EXPLAIN THE RESULTS
        # ------------------------------------------

        st.divider()

        st.subheader("Decision Guidance")

        if estimated_rentals >= cutoff and alert_prediction == 1:

            st.success(
                "Both models indicate high demand. "
                "Consider arranging additional bicycles."
            )

        elif estimated_rentals < cutoff and alert_prediction == 0:

            st.info(
                "Both models indicate demand below the "
                "selected capacity threshold."
            )

        else:

            st.warning(
                "The two models disagree. They learned "
                "different objectives: regression estimates "
                "a numerical quantity, while classification "
                "predicts a threshold category."
            )

        st.markdown(
            """
            **Before making a decision:**

            - Check current bicycle availability.
            - Consider weather and local events.
            - Verify the prediction against actual demand.
            """
        )

        # ------------------------------------------
        # MODEL LIMITATION
        # ------------------------------------------

        with st.expander("Model information and limitations"):

            st.write(
                "**Regression:** Linear Regression estimates "
                "the number of rentals."
            )

            st.write(
                f"**Classification:** {classifier_name} "
                "predicts whether demand reaches the threshold."
            )

            st.write(
                f"**Alert threshold:** {cutoff} rentals per hour."
            )

            st.write(
                f"**Regression test MAE:** "
                f"{bundle['test_mae']:.2f} rentals."
            )

            st.warning(
                "The models are trained on historical data "
                "from 2011–2012. They may not accurately "
                "represent current rental behaviour, special "
                "events or sudden changes in demand."
            )

        # ------------------------------------------
        # INPUT DETAILS
        # ------------------------------------------

        with st.expander("View submitted input values"):
            st.dataframe(
                input_df,
                use_container_width=True
            )
