# Language Detection ML — Project Report

Date: 2025-10-07
Project Path: D:\language-detection-ml

## 1) Executive Summary
This project implements a fast, accurate language detection system using classical machine learning:
- Representation: character-level TF‑IDF with n‑grams (1–5)
- Classifier: Logistic Regression (default) and Multinomial Naive Bayes (optional)
- UI: Modern Gradio app with Light/Dark themes, examples, and a confidence progress bar
- Result: 98.98% test accuracy on the provided dataset (see artifacts/classification_report.txt)

The system is lightweight, CPU-friendly, and provides near-instant predictions for short text.

## 2) Objectives
- Train a robust language detection model for short texts.
- Provide a clean, attractive frontend for user interaction.
- Ensure easy local setup on Windows with clear documentation.

## 3) Data
- Source CSV used for training: D:\language-detection-ml\data\Language Detection.csv (copied from the user’s dataset)
- Expected columns: text, language (also accepts lang or label)
- Encoding handling: utils.load_dataset attempts utf-8, utf-8-sig, cp1252, latin1
- Observed labels include (from evaluation report): Arabic, Danish, Dutch, English, French, German, Greek, Hindi, Italian, Kannada, Malayalam, Portugeese, Russian, Spanish, Sweedish, Tamil, Turkish
  - Note: The dataset contains label spellings like “Portugeese” and “Sweedish.” These were preserved as provided.

## 4) Preprocessing
- Normalization to NFC, whitespace trimming, collapsing internal whitespace
- Lowercasing (diacritics preserved, important for language ID)
- NaN removal and duplicate (text, language) pair removal
- Train/test split with stratification (fallback to non-stratified if needed)

## 5) Modeling
- Vectorizer: TfidfVectorizer(analyzer="char", ngram_range=(1, 5))
- Classifiers:
  - Logistic Regression (max_iter=1000, lbfgs) — default
  - Multinomial Naive Bayes — optional via --clf mnb
- Pipeline persisted via joblib to artifacts/language_model.joblib

Rationale: Character n‑gram TF‑IDF is a strong baseline for language identification, especially for short inputs, capturing script and orthographic patterns.

## 6) Training & Evaluation
- Command used (example):
  - Training
    - & 'D:\language-detection-ml\.venv\Scripts\python.exe' 'D:\language-detection-ml\src\train_model.py' --data 'D:\language-detection-ml\data\Language Detection.csv' --model-out 'D:\language-detection-ml\artifacts\language_model.joblib' --report-out 'D:\language-detection-ml\artifacts\classification_report.txt' --clf logreg --ngram-max 5
  - Evaluation
    - & 'D:\language-detection-ml\.venv\Scripts\python.exe' 'D:\language-detection-ml\src\evaluate_model.py' --data 'D:\language-detection-ml\data\Language Detection.csv' --model 'D:\language-detection-ml\artifacts\language_model.joblib'

- Split: test_size=0.2, random_state=42, stratified when possible
- Key Result (from artifacts/classification_report.txt):
  - Accuracy: 0.9898 (98.98%)
  - Macro/weighted F1 ≈ 0.99

The model performs consistently well across languages present in the dataset.

## 7) Frontend (Gradio UI)
- File: src/app_gradio.py
- Features:
  - Large input textbox
  - Detect Language button
  - Output: language name (bold/large), ISO code badge, confidence progress bar
  - Examples: English, French, Arabic, Urdu
  - Theme toggle: Light (Day) and Dark (Night) with full-page background switches
- Performance: Character n‑gram + linear models ensure low-latency predictions

How to run:
- One-liner (no activation):
  - & 'D:\language-detection-ml\.venv\Scripts\python.exe' 'D:\language-detection-ml\src\app_gradio.py' --model 'D:\language-detection-ml\artifacts\language_model.joblib' --host 127.0.0.1 --port 7860
- Helper scripts:
  - Start: powershell -ExecutionPolicy Bypass -File D:\language-detection-ml\scripts\start_app.ps1
  - Stop:  powershell -ExecutionPolicy Bypass -File D:\language-detection-ml\scripts\stop_app.ps1

## 8) Engineering Notes
- OS: Windows (PowerShell)
- Python: Virtual environment located at D:\language-detection-ml\.venv (Python 3.12)
- To mitigate C: disk pressure, packages were installed with --no-cache-dir and work was done on D:
- Robust CSV reading implemented in utils.py to handle varied encodings

## 9) Reproducibility Steps
1. Create venv and install dependencies
   - python -m venv D:\language-detection-ml\.venv
   - & 'D:\language-detection-ml\.venv\Scripts\python.exe' -m pip install --upgrade pip
   - & 'D:\language-detection-ml\.venv\Scripts\python.exe' -m pip install -r 'D:\language-detection-ml\requirements.txt'
2. Train
   - & 'D:\language-detection-ml\.venv\Scripts\python.exe' 'D:\language-detection-ml\src\train_model.py' --data 'D:\language-detection-ml\data\Language Detection.csv' --model-out 'D:\language-detection-ml\artifacts\language_model.joblib' --report-out 'D:\language-detection-ml\artifacts\classification_report.txt' --clf logreg --ngram-max 5
3. Evaluate (optional)
   - & 'D:\language-detection-ml\.venv\Scripts\python.exe' 'D:\language-detection-ml\src\evaluate_model.py' --data 'D:\language-detection-ml\data\Language Detection.csv' --model 'D:\language-detection-ml\artifacts\language_model.joblib'
4. Run the UI
   - powershell -ExecutionPolicy Bypass -File D:\language-detection-ml\scripts\start_app.ps1
   - Open http://127.0.0.1:7860

## 10) Limitations & Risks
- Similar languages (e.g., close dialects) may be confused, especially with very short text
- Spelling variations or typos in label names can propagate to outputs (e.g., “Sweedish”)
- Confidence is model probability; calibration could improve reliability
- Dataset balance and coverage determine generalization; unseen languages/scripts won’t be detected correctly

## 11) Recommendations / Future Work
- Clean/standardize labels (map to ISO codes and human-readable names consistently)
- Probability calibration (e.g., Platt scaling) to improve confidence quality
- Add confusion matrix and detailed per-class metrics report
- Expand dataset coverage, including more languages and dialects
- Add a “System” theme option based on prefers-color-scheme
- Provide Dockerfile for easier deployment
- Optional: try lightweight multilingual transformers (e.g., DistilBERT-based) for comparison
- Add automated tests and CI (lint, unit tests for utils and pipeline)

## 12) Repository Structure (Summary)
- src/: training, evaluation, utilities, and Gradio app
- artifacts/: saved model and evaluation report
- data/: dataset CSVs
- scripts/: start/stop convenience scripts; desktop shortcuts were added
- prompts/: prompt engineering notes
- docs/: this report and user guide

## 13) References
- Scikit-learn: https://scikit-learn.org
- Gradio: https://www.gradio.app
- langcodes: https://pypi.org/project/langcodes/

---
Prepared by: Agent Mode (AI assistant)
