from pathlib import Path
import joblib

MODEL_PATH = Path(__file__).resolve().parent / "models" / "disease_model.joblib"

def predict_category(text):
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Please enter text.")
    if not MODEL_PATH.exists():
        raise FileNotFoundError("Model not found. Run: python train_model.py")
    model = joblib.load(MODEL_PATH)
    return str(model.predict([text])[0])
