import argparse
import json
import sys
from pathlib import Path

import joblib
import pandas as pd

EXAMPLE_INPUT = {
    "longitude": -122.23,
    "latitude": 37.88,
    "housing_median_age": 41.0,
    "total_rooms": 880.0,
    "total_bedrooms": 129.0,
    "population": 322.0,
    "households": 126.0,
    "median_income": 8.3252,
    "ocean_proximity": ["NEAR BAY", "<1H OCEAN", "INLAND", "NEAR OCEAN", "ISLAND"],
}
def load_model(model_dir: Path):
    model_path = model_dir / "pipe.joblib"
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")
    return joblib.load(model_path)


def load_metadata(model_dir: Path):
    metadata_path = model_dir / "metadata.json"
    if not metadata_path.exists():
        raise FileNotFoundError(f"Metadata not found: {metadata_path}")
    with metadata_path.open("r", encoding="utf-8") as f:
        return json.load(f)


def predict_one(model, input_data: dict) -> float:
    df = pd.DataFrame([input_data])
    pred = model.predict(df)
    return float(pred[0])


def main():
    parser = argparse.ArgumentParser(description="Simple single-row prediction")
    parser.add_argument("--model-dir", default="model", help="Folder containing pipe.joblib and metadata.json")
    parser.add_argument("--input-json", required=True, help="Path to input JSON file")
    args = parser.parse_args()

    model_dir = Path(args.model_dir)
    model = load_model(model_dir)
    metadata = load_metadata(model_dir)

    with Path(args.input_json).open("r", encoding="utf-8") as f:
        input_data = json.load(f)

    prediction = predict_one(model, input_data)

    print("Model:", metadata.get("best_model_name", "unknown"))
    print("Prediction:", prediction)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)
