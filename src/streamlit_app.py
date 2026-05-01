from pathlib import Path

import streamlit as st

from predict import EXAMPLE_INPUT, load_metadata, load_model, predict_one

MODEL_DIR = Path(__file__).resolve().parent.parent / "model"


def main():
    st.set_page_config(page_title="California Housing Predictor", layout="centered")
    st.title("California Housing Prediction")

    try:
        model = load_model(MODEL_DIR)
        metadata = load_metadata(MODEL_DIR)
    except Exception as exc:
        st.error(f"Failed to load model artifacts: {exc}")
        return

    numerical_features = metadata.get("numerical_features", [])
    categorical_features = metadata.get("categorical_features", [])

    st.write(f"Model: {metadata.get('best_model_name', 'unknown')}")
    st.caption("Enter feature values, then click Predict.")

    input_data = {}

    st.subheader("Numeric Features")
    for feature in numerical_features:
        default_value = float(EXAMPLE_INPUT.get(feature, 0.0))
        input_data[feature] = st.number_input(feature, value=default_value)

    st.subheader("Categorical Features")
    for feature in categorical_features:
        default_value = str(EXAMPLE_INPUT.get(feature, "unknown"))
        input_data[feature] = st.text_input(feature, value=default_value)

    if st.button("Predict"):
        try:
            prediction = predict_one(model, input_data)
            st.success(f"Predicted median house value: {prediction:,.2f}")
        except Exception as exc:
            st.error(f"Prediction failed: {exc}")


if __name__ == "__main__":
    main()
