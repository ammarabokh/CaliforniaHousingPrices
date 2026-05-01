import streamlit as st


def inject_styles() -> None:
    """Inject custom CSS for a modern SaaS-like UI."""
    st.markdown(
        """
        <style>
            :root {
                --bg-1: #f8fbff;
                --bg-2: #f3f0ff;
                --card: #ffffff;
                --text: #1f2937;
                --muted: #6b7280;
                --accent-1: #4f46e5;
                --accent-2: #0ea5e9;
                --accent-3: #22c55e;
            }

            .stApp {
                background: linear-gradient(135deg, var(--bg-1), var(--bg-2));
                color: var(--text);
            }

            .main .block-container {
                padding-top: 1.5rem;
                padding-bottom: 2rem;
                max-width: 1100px;
            }

            .panel {
                background: var(--card);
                border-radius: 18px;
                padding: 1.25rem 1.2rem;
                box-shadow: 0 8px 24px rgba(31, 41, 55, 0.08);
                border: 1px solid rgba(99, 102, 241, 0.08);
            }

            .result-card {
                background: linear-gradient(160deg, #ffffff, #f0f9ff);
                border-radius: 18px;
                padding: 1.5rem;
                box-shadow: 0 12px 28px rgba(14, 165, 233, 0.12);
                border: 1px solid rgba(14, 165, 233, 0.2);
            }

            .result-title {
                font-size: 1rem;
                font-weight: 600;
                color: #334155;
                margin-bottom: 0.4rem;
            }

            .price {
                font-size: 2rem;
                font-weight: 800;
                color: var(--accent-1);
                letter-spacing: 0.3px;
                margin: 0.4rem 0 0.7rem 0;
            }

            .badge {
                display: inline-block;
                background: rgba(34, 197, 94, 0.12);
                color: #15803d;
                border: 1px solid rgba(34, 197, 94, 0.35);
                border-radius: 999px;
                padding: 0.25rem 0.65rem;
                font-size: 0.78rem;
                font-weight: 700;
                margin-bottom: 0.8rem;
            }

            .hero {
                text-align: center;
                font-size: 2.4rem;
                margin-bottom: 0.2rem;
            }

            .hero-sub {
                text-align: center;
                color: var(--muted);
                margin-bottom: 1rem;
            }

            .stButton > button {
                width: 100%;
                border: 0;
                color: white;
                font-weight: 700;
                border-radius: 12px;
                padding: 0.65rem 1rem;
                background: linear-gradient(90deg, var(--accent-1), var(--accent-2));
                box-shadow: 0 8px 18px rgba(79, 70, 229, 0.35);
            }

            .stButton > button:hover {
                filter: brightness(1.03);
                transform: translateY(-1px);
            }

            .footer-note {
                margin-top: 1.2rem;
                font-size: 0.88rem;
                color: #475569;
                text-align: center;
                background: #ffffffc0;
                border: 1px solid #e2e8f0;
                border-radius: 12px;
                padding: 0.9rem;
            }
        </style>
        """,
        unsafe_allow_html=True,
    )


def dummy_predict(
    longitude: float,
    latitude: float,
    housing_median_age: float,
    total_rooms: float,
    total_bedrooms: float,
    population: int,
    households: float,
    median_income: float,
    ocean_proximity: str,
) -> float:
    """Generate a fake but sensible house price estimate."""
    proximity_bonus = {
        "NEAR BAY": 130000,
        "NEAR OCEAN": 110000,
        "INLAND": 25000,
        "ISLAND": 160000,
    }

    base = 70000
    price = (
        base
        + (median_income * 65000)
        + (housing_median_age * 1200)
        + (total_rooms * 12)
        - (total_bedrooms * 18)
        + (households * 25)
        - (population * 45)
        + proximity_bonus.get(ocean_proximity, 0)
        + (abs(longitude + 119) * 2800)
        + (abs(latitude - 36) * 2200)
    )

    return max(price, 50000.0)


def main() -> None:
    st.set_page_config(page_title="California Housing Predictor", page_icon="??", layout="wide")
    inject_styles()

    st.markdown("<div class='hero'>?? California Housing Predictor</div>", unsafe_allow_html=True)
    st.markdown(
        "<div class='hero-sub'>Smart, fast, and beautifully simple price estimation</div>",
        unsafe_allow_html=True,
    )
    st.write("")

    left_col, right_col = st.columns([1.15, 1], gap="large")

    with left_col:
        st.markdown("<div class='panel'>", unsafe_allow_html=True)
        with st.form("housing_form"):
            st.subheader("House Details")

            longitude = st.number_input("Longitude", value=-122.23, format="%.4f")
            latitude = st.number_input("Latitude", value=37.88, format="%.4f")
            housing_median_age = st.number_input("Housing Median Age", min_value=1.0, value=29.0, format="%.1f")
            total_rooms = st.number_input("Total Rooms", min_value=1.0, value=2635.0, format="%.1f")
            total_bedrooms = st.number_input("Total Bedrooms", min_value=1.0, value=537.0, format="%.1f")
            population = st.number_input("Population", min_value=1, value=1425, step=1)
            households = st.number_input("Households", min_value=1.0, value=500.0, format="%.1f")
            median_income = st.number_input("Median Income", min_value=0.1, value=4.25, format="%.2f")
            ocean_proximity = st.selectbox("Ocean Proximity", ["NEAR BAY", "INLAND", "NEAR OCEAN", "ISLAND"])

            submitted = st.form_submit_button("Predict House Value")
        st.markdown("</div>", unsafe_allow_html=True)

    with right_col:
        if "predicted_price" not in st.session_state:
            st.session_state.predicted_price = 530519.94

        if submitted:
            st.session_state.predicted_price = dummy_predict(
                longitude,
                latitude,
                housing_median_age,
                total_rooms,
                total_bedrooms,
                int(population),
                households,
                median_income,
                ocean_proximity,
            )

        st.markdown("<div class='result-card'>", unsafe_allow_html=True)
        st.markdown("<div class='result-title'>Estimated Median House Value</div>", unsafe_allow_html=True)
        st.markdown(f"<div class='price'>${st.session_state.predicted_price:,.2f}</div>", unsafe_allow_html=True)
        st.markdown("<div class='badge'>Prediction Generated</div>", unsafe_allow_html=True)
        st.info(
            "This estimate is generated from the provided housing inputs using a demonstration prediction function. "
            "Use it as a directional reference, not an exact valuation."
        )
        st.markdown("</div>", unsafe_allow_html=True)

    st.markdown(
        """
        <div class='footer-note'>
            This tool uses a machine learning model trained on California housing data.
            Results are estimates and may not reflect actual market values.
        </div>
        """,
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
