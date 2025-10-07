import argparse
from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import classification_report, accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from utils import load_dataset, ensure_dir


def build_pipeline(clf: str = "logreg", ngram_max: int = 5) -> Pipeline:
    tfidf = TfidfVectorizer(analyzer="char", ngram_range=(1, ngram_max))
    if clf == "logreg":
        model = LogisticRegression(max_iter=1000, solver="lbfgs", multi_class="auto")
    elif clf == "mnb":
        model = MultinomialNB()
    else:
        raise ValueError("Unsupported classifier. Use 'logreg' or 'mnb'.")
    return Pipeline([("tfidf", tfidf), ("clf", model)])


def main():
    parser = argparse.ArgumentParser(description="Train a language detection model (char n-gram TF-IDF + classifier)")
    parser.add_argument("--data", type=str, required=True, help="Path to CSV with columns: text, language")
    parser.add_argument("--model-out", type=str, default=str(Path("artifacts") / "language_model.joblib"), help="Output path for saved model")
    parser.add_argument("--report-out", type=str, default=str(Path("artifacts") / "classification_report.txt"), help="Output path for classification report")
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--clf", type=str, choices=["logreg", "mnb"], default="logreg")
    parser.add_argument("--ngram-max", type=int, default=5)
    args = parser.parse_args()

    data_path = Path(args.data)
    model_out = Path(args.model_out)
    report_out = Path(args.report_out)

    ensure_dir(model_out.parent)

    print(f"Loading dataset from: {data_path}")
    df = load_dataset(data_path)
    X = df["text"].tolist()
    y = df["language"].tolist()

    # Try stratified split; fall back if not possible
    try:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=args.test_size, random_state=args.random_state, stratify=y
        )
    except Exception:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=args.test_size, random_state=args.random_state
        )

    print(f"Training pipeline: clf={args.clf}, ngram_max={args.ngram_max}")
    pipe = build_pipeline(args.clf, args.ngram_max)
    pipe.fit(X_train, y_train)

    print("Evaluating on test set...")
    y_pred = pipe.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred, digits=4)

    print(f"Test accuracy: {acc:.4f}")
    print(report)

    print(f"Saving model to: {model_out}")
    joblib.dump(pipe, model_out)

    print(f"Saving classification report to: {report_out}")
    with open(report_out, "w", encoding="utf-8") as f:
        f.write(f"Accuracy: {acc:.4f}\n\n")
        f.write(report)

    print("Done.")


if __name__ == "__main__":
    main()
