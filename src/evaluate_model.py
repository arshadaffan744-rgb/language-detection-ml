import argparse
from pathlib import Path

import joblib
from sklearn.metrics import classification_report, accuracy_score
from sklearn.model_selection import train_test_split

from utils import load_dataset


def main():
    parser = argparse.ArgumentParser(description="Evaluate a saved language detection model")
    parser.add_argument("--data", type=str, required=True, help="Path to CSV with columns: text, language")
    parser.add_argument("--model", type=str, default=str(Path("artifacts") / "language_model.joblib"), help="Path to saved model")
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--random-state", type=int, default=42)
    args = parser.parse_args()

    data_path = Path(args.data)
    model_path = Path(args.model)

    print(f"Loading dataset from: {data_path}")
    df = load_dataset(data_path)
    X = df["text"].tolist()
    y = df["language"].tolist()

    try:
        from sklearn.utils.multiclass import type_of_target  # noqa: F401
        stratify = y
    except Exception:
        stratify = None

    try:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=args.test_size, random_state=args.random_state, stratify=stratify
        )
    except Exception:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=args.test_size, random_state=args.random_state
        )

    print(f"Loading model from: {model_path}")
    model = joblib.load(model_path)

    print("Evaluating...")
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred, digits=4)

    print(f"Test accuracy: {acc:.4f}")
    print(report)


if __name__ == "__main__":
    main()
