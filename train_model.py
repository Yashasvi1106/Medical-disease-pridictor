from pathlib import Path
import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, classification_report

ROOT = Path(__file__).resolve().parent
CSV_PATH = ROOT / "dataset" / "disease_dataset.csv"
MODEL_PATH = ROOT / "models" / "disease_model.joblib"

def train():
    data = pd.read_csv(CSV_PATH).dropna(subset=["text", "disease"])
    if data["disease"].nunique() < 2:
        raise ValueError("Dataset must contain at least two categories.")

    x_train, x_test, y_train, y_test = train_test_split(
        data["text"].astype(str), data["disease"].astype(str),
        test_size=0.25, random_state=42, stratify=data["disease"]
    )
    model = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), lowercase=True)),
        ("classifier", LogisticRegression(max_iter=1000)),
    ])
    model.fit(x_train, y_train)
    predictions = model.predict(x_test)
    print("Hold-out accuracy:", round(accuracy_score(y_test, predictions), 3))
    print(classification_report(y_test, predictions, zero_division=0))
    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    print("Saved model:", MODEL_PATH)
    print("The small synthetic dataset is for code demonstration only.")

if __name__ == "__main__":
    train()
