# Prompt Engineering Documentation

This project used prompt-driven iterations to refine the dataset, model, and UI. Below are at least 5 prompts and their key outcomes.

1) Prompt: “Suggest a strong baseline for short-text language identification in scikit-learn.”
- Outcome: Use character-level TF-IDF with n-gram range (1–5) and a linear classifier (Logistic Regression) as the default; MultinomialNB as a lightweight alternative.

2) Prompt: “Provide a minimal Gradio UI that loads a saved sklearn pipeline and returns language name, code, and confidence.”
- Outcome: Implemented a Blocks UI with a textbox input, button, and three outputs (name, code, confidence), plus examples. Confidence uses predict_proba.

3) Prompt: “How to robustly read Windows CSV files that might be UTF-8, UTF-8 with BOM, or cp1252?”
- Outcome: utils._read_csv_robust attempts multiple encodings: None (pandas default), utf-8, utf-8-sig, cp1252, latin1, and raises a clear error if all fail.

4) Prompt: “Map ISO language codes to human-readable names in English.”
- Outcome: Added optional dependency `langcodes`. If installed, display_name("en") is used; otherwise the code/label is shown as-is.

5) Prompt: “What split strategy should be used for imbalanced multi-class classification?”
- Outcome: Attempt stratified train/test split; if it fails due to rare classes, fall back to a regular split while keeping a fixed random_state.

6) Prompt: “How to expose classifier and n-gram choices via CLI flags for quick experimentation?”
- Outcome: Added --clf {logreg,mnb} and --ngram-max in train_model.py with sensible defaults.

Notes:
- Prompts were executed iteratively to converge on a simple, reproducible baseline that runs quickly on CPU.
- Outcomes were captured in code comments and utilities.
