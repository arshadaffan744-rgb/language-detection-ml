# Language Detection ML — User Guide

This guide walks you through setup, training, evaluation, and using the Gradio UI (with Light/Dark theme toggle). Use this as your GitHub documentation in addition to the root README.

## Project Overview

A lightweight multi-language detection system using character n-gram TF-IDF and a simple classifier (Logistic Regression by default). Includes:
- Training/evaluation scripts
- A modern Gradio UI with examples, confidence progress bar, and theme toggle
- Prompt engineering notes

## Directory Structure

```
language-detection-ml/
├── data/
│   └── languages.csv                 # example dataset (optional)
├── src/
│   ├── train_model.py               # Train (TF-IDF + classifier)
│   ├── evaluate_model.py            # Evaluate metrics
│   ├── app_gradio.py                # Gradio UI (Light/Dark toggle)
│   └── utils.py                     # Cleaning & dataset loading
├── artifacts/
│   ├── language_model.joblib        # trained model (created after training)
│   └── classification_report.txt    # evaluation report (created after training)
├── prompts/
│   └── prompt_documentation.md      # prompts & outcomes
├── scripts/
│   ├── start_app.ps1                # start UI (PowerShell)
│   ├── stop_app.ps1                 # stop UI (PowerShell)
│   ├── start_app.bat                # start UI (Batch wrapper)
│   └── stop_app.bat                 # stop UI (Batch wrapper)
├── requirements.txt
├── README.md
└── docs/
    └── USER_GUIDE.md                # this guide
```

## Requirements

- Python 3.10+
- OS: Windows, macOS, or Linux (commands shown for Windows PowerShell)
- Packages: pandas, scikit-learn, joblib, gradio, (optional) langcodes

## Installation (Windows PowerShell)

```
py -3.12 -m venv .venv   # or py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```
If activation is blocked:
```
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass -Force
```

## Dataset Format

CSV columns required:
- text: the input sentence/string
- language (or lang/label): the target label (ideally ISO codes like en, es, fr)

Example (data/languages.csv):
```
text,language
Hello, how are you?,en
Bonjour, comment ça va ?,fr
...
```

## Training

Run training (adjust path to your dataset):
```
py .\src\train_model.py --data "D:\\language-detection-ml\\data\\Language Detection.csv" --model-out .\artifacts\language_model.joblib --report-out .\artifacts\classification_report.txt --clf logreg --ngram-max 5
```
Notes:
- Char-level TF-IDF with n-gram (1–5)
- Classifier: logreg (default) or mnb
- Result files saved to artifacts/

## Evaluation

```
py .\src\evaluate_model.py --data "D:\\language-detection-ml\\data\\Language Detection.csv" --model .\artifacts\language_model.joblib
```
Outputs accuracy and per-class metrics. A text report is also created during training at artifacts/classification_report.txt.

## Gradio UI

Start the app from PowerShell:
```
powershell -ExecutionPolicy Bypass -File .\scripts\start_app.ps1 -ListenHost 127.0.0.1 -Port 7860
```
Then open: http://127.0.0.1:7860

Features:
- Large input textbox
- Detect Language button
- Outputs: language name (large/bold), code badge, confidence progress bar
- Examples: English, French, Arabic, Urdu
- Theme toggle: Light or Dark

Stop the app:
```
powershell -ExecutionPolicy Bypass -File .\scripts\stop_app.ps1
```

## Theme Toggle Details

The UI supports two themes:
- Light (Day) — brighter background and subtle shadows
- Dark (Night) — deep tones with vivid accents

How it works:
- The app injects a <style> block dynamically to apply full-page theme CSS.
- The base UI styling is theme-agnostic; colors and backgrounds come from the theme CSS.

If you want a “System” option that respects OS preferences, add a “System” radio choice and detect prefers-color-scheme in CSS.

## Troubleshooting

- If pip installs fail due to disk space, use a venv on a drive with more space and disable cache:
  - python -m venv D:\myenv
  - D:\myenv\Scripts\python.exe -m pip install --no-cache-dir -r requirements.txt
- If the app doesn’t open, check Windows Firewall and allow Python to listen on localhost.
- For datasets with a different encoding, utils.load_dataset tries multiple encodings (utf-8, utf-8-sig, cp1252, latin1).

## License and Credits

This project is provided as-is for educational purposes. Ensure your dataset license permits usage.
