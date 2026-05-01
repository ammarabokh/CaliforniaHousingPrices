from pathlib import Path

from flask import Flask, render_template, request

try:
    from .predict import EXAMPLE_INPUT, load_metadata, load_model, predict_one
except ImportError:
    from predict import EXAMPLE_INPUT, load_metadata, load_model, predict_one

BASE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = BASE_DIR.parent
MODEL_DIR = PROJECT_DIR / "model"

app = Flask(
    __name__,
    template_folder=str(PROJECT_DIR / "templates"),
    static_folder=str(PROJECT_DIR / "static"),
)

model = None
metadata = {}
model_error = None

try:
    model = load_model(MODEL_DIR)
    metadata = load_metadata(MODEL_DIR)
except Exception as exc:
    model_error = str(exc)


def _parse_inputs(form_data, numerical_features, categorical_features):
    input_data = {}
    for feature in numerical_features:
        raw_value = form_data.get(feature, EXAMPLE_INPUT.get(feature, 0.0))
        input_data[feature] = float(raw_value)

    for feature in categorical_features:
        # For checkbox groups with same name, take the first selected option.
        selected_values = form_data.getlist(feature)
        if selected_values:
            raw_value = selected_values[0]
        else:
            fallback = EXAMPLE_INPUT.get(feature, "unknown")
            raw_value = fallback[0] if isinstance(fallback, list) and fallback else fallback
        input_data[feature] = str(raw_value).strip()

    return input_data


def _build_categorical_options(metadata, categorical_features):
    options_map = metadata.get("categorical_options", {})
    if isinstance(options_map, dict):
        normalized = {
            feature: list(options_map.get(feature, []))
            for feature in categorical_features
        }
    else:
        normalized = {feature: [] for feature in categorical_features}

    for feature in categorical_features:
        if not normalized.get(feature):
            fallback = EXAMPLE_INPUT.get(feature, [])
            normalized[feature] = fallback if isinstance(fallback, list) else [str(fallback)]

    return normalized


@app.route("/", methods=["GET", "POST"])
def home():
    prediction = None
    error = None

    numerical_features = metadata.get("numerical_features", [])
    categorical_features = metadata.get("categorical_features", [])
    categorical_options = _build_categorical_options(metadata, categorical_features)

    form_values = {}
    for feature in numerical_features:
        form_values[feature] = EXAMPLE_INPUT.get(feature, "")
    for feature in categorical_features:
        fallback = EXAMPLE_INPUT.get(feature, "")
        form_values[feature] = fallback[0] if isinstance(fallback, list) and fallback else fallback

    if request.method == "POST":
        form_values.update(request.form.to_dict())

        if model_error:
            error = f"Model loading failed: {model_error}"
        else:
            try:
                input_data = _parse_inputs(request.form, numerical_features, categorical_features)
                prediction = predict_one(model, input_data)
            except Exception as exc:
                error = f"Prediction failed: {exc}"

    return render_template(
        "index.html",
        model_name=metadata.get("best_model_name", "unknown"),
        numerical_features=numerical_features,
        categorical_features=categorical_features,
        categorical_options=categorical_options,
        form_values=form_values,
        prediction=prediction,
        error=error,
        model_error=model_error,
    )


if __name__ == "__main__":
    app.run(debug=True)
