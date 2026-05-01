import argparse
import json
import os
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBRegressor

EXPECTED_COLUMNS = [
    "longitude",
    "latitude",
    "housing_median_age",
    "total_rooms",
    "total_bedrooms",
    "population",
    "households",
    "median_income",
    "median_house_value",
    "ocean_proximity",
]
TARGET_COLUMN = "median_house_value"
NUMERICAL_FEATURES = [
    "longitude",
    "latitude",
    "housing_median_age",
    "total_rooms",
    "total_bedrooms",
    "population",
    "households",
    "median_income",
]
CATEGORICAL_FEATURES = ["ocean_proximity"]


def load_data(data_path: Path) -> pd.DataFrame:
    if not data_path.exists():
        raise FileNotFoundError(f"Data file not found: {data_path}")

    try:
        df = pd.read_csv(data_path)
    except Exception as exc:
        raise IOError(f"Failed to read CSV file: {exc}") from exc

    if df.empty:
        raise ValueError("Loaded data is empty")

    return df


def validate_required_columns(df: pd.DataFrame):
    missing = [col for col in EXPECTED_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")


def build_preprocessor(numerical_features, categorical_features):
    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    transformers = [("num", numeric_pipeline, numerical_features)]

    if categorical_features:
        categorical_pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ])
        transformers.append(("cat", categorical_pipeline, categorical_features))

    return ColumnTransformer(transformers, remainder="drop")


def build_models():
    return {
        "xgboost": XGBRegressor(random_state=42, n_jobs=-1, verbosity=0),
        "lightgbm": LGBMRegressor(random_state=42, n_jobs=-1),
        "hist_gradient_boosting": HistGradientBoostingRegressor(random_state=42),
    }


def build_param_grids():
    return {
        "xgboost": {
            "regressor__n_estimators": [50, 100],
            "regressor__learning_rate": [0.05, 0.1],
            "regressor__max_depth": [4, 6],
        },
        "lightgbm": {
            "regressor__n_estimators": [50, 100],
            "regressor__learning_rate": [0.05, 0.1],
            "regressor__num_leaves": [31, 63],
        },
        "hist_gradient_boosting": {
            "regressor__max_iter": [50, 100],
            "regressor__learning_rate": [0.05, 0.1],
        },
    }


def save_artifacts(model, metadata, model_dir: Path):
    model_path = model_dir / "pipe.joblib"
    metadata_path = model_dir / "metadata.json"

    try:
        joblib.dump(model, model_path)
    except Exception as exc:
        raise IOError(f"Failed to save model to {model_path}: {exc}") from exc

    try:
        with metadata_path.open("w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2)
    except Exception as exc:
        raise IOError(f"Failed to save metadata to {metadata_path}: {exc}") from exc

    return model_path, metadata_path


def main(args):
    data_path = Path(args.data_path)
    model_dir = Path(args.model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)

    df = load_data(data_path)
    validate_required_columns(df)

    X = df[NUMERICAL_FEATURES + CATEGORICAL_FEATURES]
    y = df[TARGET_COLUMN]

    preprocessor = build_preprocessor(NUMERICAL_FEATURES, CATEGORICAL_FEATURES)

    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.40, random_state=42)
    X_test, X_eval, y_test, y_eval = train_test_split(
        X_temp, y_temp, test_size=0.50, random_state=42)

    models = build_models()
    param_grids = build_param_grids()

    best_model = None
    best_score = float("-inf")
    results = {}

    for name, estimator in models.items():
        pipeline = Pipeline([
            ("preprocessor", preprocessor),
            ("regressor", estimator),
        ])

        grid_search = GridSearchCV(
            pipeline,
            param_grids.get(name, {}),
            cv=3,
            scoring="r2",
            n_jobs=-1,
            error_score="raise",
        )

        grid_search.fit(X_train, y_train)
        score = grid_search.best_score_

        results[name] = {
            "best_score": float(score),
            "best_params": grid_search.best_params_,
        }

        if score > best_score:
            best_score = score
            best_model = grid_search.best_estimator_
            best_name = name

    if best_model is None:
        raise RuntimeError("No model was successfully trained")

    eval_score = best_model.score(X_eval, y_eval)
    test_score = best_model.score(X_test, y_test)
    categorical_options = {
        feature: sorted(df[feature].dropna().astype(str).unique().tolist())
        for feature in CATEGORICAL_FEATURES
    }

    metadata = {
        "best_model_name": best_name,
        "cross_validation_best_score": float(best_score),
        "test_score": float(test_score),
        "evaluation_score": float(eval_score),
        "numerical_features": NUMERICAL_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "categorical_options": categorical_options,
        "expected_columns": EXPECTED_COLUMNS,
        "target_column": TARGET_COLUMN,
        "results": results,
        "data_path": str(data_path),
    }

    model_path, metadata_path = save_artifacts(best_model, metadata, model_dir)

    print(f"Best model: {best_name}")
    print(f"Saved pipeline to: {model_path}")
    print(f"Saved metadata to: {metadata_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train regression models on the California housing dataset")
    parser.add_argument("--data-path", default="housing.csv", help="Path to the CSV data file")
    parser.add_argument("--model-dir", default="model", help="Directory to save the model and metadata")
    args = parser.parse_args()

    try:
        main(args)
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)
