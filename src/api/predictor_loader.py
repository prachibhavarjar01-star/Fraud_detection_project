import joblib
from pathlib import Path


MODEL_PATH = Path(
    "models/artifacts/production/predictor.pkl"
)


def load_predictor():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model not found at {MODEL_PATH}"
        )

    predictor = joblib.load(MODEL_PATH)

    return predictor


predictor = load_predictor() 