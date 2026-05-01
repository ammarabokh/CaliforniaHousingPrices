# California Housing Prices

This project trains regression models on the California Housing dataset and serves predictions through a Flask web app.

## Project Structure

- `src/train.py`: train models and save artifacts
- `src/predict.py`: prediction utilities and CLI prediction
- `src/flask_app.py`: Flask web app
- `templates/index.html`: Flask template
- `static/style.css`: app styling
- `model/`: saved model pipeline and metadata
- `housing.csv`: dataset

## Setup

```powershell
cd a:\mystroAI\MLOPS_CaliforniaHousingDataset002
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install --upgrade pip setuptools wheel
python -m pip install -r requirements.txt
```

## Train Model

```powershell
python .\src\train.py --data-path .\housing.csv --model-dir .\model
```

This saves:
- `model/pipe.joblib`
- `model/metadata.json`

## Run Flask App

```powershell
python .\src\flask_app.py
```

Open:
- `http://127.0.0.1:5000`

## Notes

- Categorical suggestions in the form come from `metadata.json` (`categorical_options`).
- If you retrain, metadata is regenerated with current category values.
