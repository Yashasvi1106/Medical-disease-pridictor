# Medical Text Processing

Beginner-friendly educational NLP project with two features:
1. Phrase chunking using NLTK POS tagging and RegexpParser.
2. Text category classification using TF-IDF and Logistic Regression.

## Important
The included CSV contains a small set of illustrative synthetic examples. It is not clinically validated. The classifier is a programming demonstration only and must not be used to diagnose, treat, or make health decisions. Its test score is not evidence of medical accuracy.

## Setup (VS Code terminal)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

If activation is blocked, use `.venv\Scripts\python.exe` in place of `python`.

## Train the model

```powershell
python train_model.py
```

This creates `models/disease_model.joblib`.

## Run the app

```powershell
python -m streamlit run app.py
```

## Main files
- `app.py`: simplified Streamlit interface.
- `chunker.py`: phrase chunking.
- `train_model.py`: model training and evaluation.
- `disease_predictor.py`: loads the saved model and predicts a category.
- `medical_terms.py`: retained legacy dictionary; no separate UI section.

For meaningful experiments, replace the sample CSV with a properly sourced, permitted, de-identified dataset and document its source and limitations. Do not use identifiable patient information.
