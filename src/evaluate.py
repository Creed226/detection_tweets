import argparse
import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.preprocessing import LabelEncoder

from src.utils import suspicious_class_index


def extract_scores(model, X: pd.Series):
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(X)
        if proba.ndim == 2 and proba.shape[1] > 1:
            idx = suspicious_class_index(model.classes_)
            return proba[:, idx]
    if hasattr(model, "decision_function"):
        scores = model.decision_function(X)
        if hasattr(scores, "shape") and len(scores.shape) > 1:
            return scores[:, 1]
        return scores
    return None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--test-input", default="data/processed/test.csv")
    parser.add_argument("--model-input", default="models/best_model.pkl")
    parser.add_argument("--metrics-output", default="reports/metrics.json")
    parser.add_argument("--report-output", default="reports/classification_report.txt")
    parser.add_argument("--figures-dir", default="reports/figures")
    args = parser.parse_args()

    test_df = pd.read_csv(args.test_input)
    X_test = test_df["clean_text"].fillna("")
    y_test = test_df["label"]

    model = joblib.load(args.model_input)
    y_pred = model.predict(X_test)

    metrics = {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred, average="weighted", zero_division=0)),
        "recall": float(recall_score(y_test, y_pred, average="weighted", zero_division=0)),
        "f1": float(f1_score(y_test, y_pred, average="weighted", zero_division=0)),
        "n_test_samples": int(len(y_test)),
    }

    le = LabelEncoder()
    y_true_encoded = le.fit_transform(y_test)
    y_pred_encoded = le.transform(y_pred)

    scores = extract_scores(model, X_test)
    if scores is not None and len(le.classes_) == 2:
        try:
            metrics["roc_auc"] = float(roc_auc_score(y_true_encoded, scores))
        except ValueError:
            metrics["roc_auc"] = None
    else:
        metrics["roc_auc"] = None

    cm = confusion_matrix(y_true_encoded, y_pred_encoded)

    figures_dir = Path(args.figures_dir)
    figures_dir.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
    plt.title("Matrice de confusion")
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.tight_layout()
    plt.savefig(figures_dir / "confusion_matrix.png", dpi=150)
    plt.close()

    if scores is not None and len(le.classes_) == 2:
        fpr, tpr, _ = roc_curve(y_true_encoded, scores)
        plt.figure(figsize=(6, 5))
        label = "AUC unavailable" if metrics["roc_auc"] is None else f"AUC = {metrics['roc_auc']:.4f}"
        plt.plot(fpr, tpr, label=label)
        plt.plot([0, 1], [0, 1], linestyle="--", color="gray")
        plt.title("ROC Curve")
        plt.xlabel("False Positive Rate")
        plt.ylabel("True Positive Rate")
        plt.legend(loc="lower right")
        plt.tight_layout()
        plt.savefig(figures_dir / "roc_curve.png", dpi=150)
        plt.close()

    with Path(args.metrics_output).open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)

    with Path(args.report_output).open("w", encoding="utf-8") as f:
        f.write(classification_report(y_test, y_pred, zero_division=0))


if __name__ == "__main__":
    main()
