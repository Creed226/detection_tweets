import argparse
import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, make_scorer, precision_score, recall_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_validate
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from src.utils import build_vectorizer, load_params, representation_methods


def build_pipeline(model, params, method):
    return Pipeline([
        ("vectorizer", build_vectorizer(params, method)),
        ("clf", model),
    ])


def models_for_method(method: str, random_state: int):
    sparse_models = {
        "logistic_regression": LogisticRegression(max_iter=3000, class_weight="balanced", random_state=random_state),
        "naive_bayes": MultinomialNB(),
        "linear_svm": LinearSVC(class_weight="balanced", random_state=random_state),
    }
    dense_models = {
        "logistic_regression": LogisticRegression(max_iter=3000, class_weight="balanced", random_state=random_state),
        "linear_svm": LinearSVC(class_weight="balanced", random_state=random_state),
        "random_forest": RandomForestClassifier(n_estimators=200, random_state=random_state, class_weight="balanced_subsample"),
    }
    return dense_models if method == "tfidf_svd" else sparse_models


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-input", default="data/processed/train.csv")
    parser.add_argument("--model-output", default="models/best_model.pkl")
    parser.add_argument("--comparison-output", default="reports/model_comparison.csv")
    parser.add_argument("--summary-output", default="reports/train_summary.json")
    parser.add_argument("--params", default="params.yaml")
    args = parser.parse_args()

    params = load_params(args.params)
    df = pd.read_csv(args.train_input)
    X = df["clean_text"].fillna("")
    y = df["label"]

    rs = params.get("random_state", 42)
    requested_folds = int(params.get("cross_validation", {}).get("folds", 5))
    min_class_count = int(y.value_counts().min())
    if min_class_count < 2:
        raise ValueError("Each class must contain at least 2 samples for stratified cross-validation.")
    folds = min(requested_folds, min_class_count)
    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=rs)

    scoring = {
        "accuracy": "accuracy",
        "precision": make_scorer(precision_score, average="weighted", zero_division=0),
        "recall": make_scorer(recall_score, average="weighted", zero_division=0),
        "f1": make_scorer(f1_score, average="weighted", zero_division=0),
    }

    rows = []
    methods = representation_methods(params)
    for method in methods:
        models = models_for_method(method, rs)
        for name, model in models.items():
            pipe = build_pipeline(model, params, method)
            result = cross_validate(pipe, X, y, cv=cv, scoring=scoring, n_jobs=-1)
            rows.append({
                "representation": method,
                "model": name,
                "cv_accuracy": float(result["test_accuracy"].mean()),
                "cv_precision": float(result["test_precision"].mean()),
                "cv_recall": float(result["test_recall"].mean()),
                "cv_f1": float(result["test_f1"].mean()),
            })

    comparison = pd.DataFrame(rows).sort_values("cv_f1", ascending=False)
    Path(args.comparison_output).parent.mkdir(parents=True, exist_ok=True)
    comparison.to_csv(args.comparison_output, index=False)

    best_name = comparison.iloc[0]["model"]
    best_representation = comparison.iloc[0]["representation"]
    best_models = models_for_method(best_representation, rs)
    best_pipe = build_pipeline(best_models[best_name], params, best_representation)

    grids = params.get("models", {}).get(best_name, {})
    grid = {f"clf__{k}": v for k, v in grids.items()}

    if grid:
        search = GridSearchCV(
            estimator=best_pipe,
            param_grid=grid,
            cv=cv,
            scoring=make_scorer(f1_score, average="weighted", zero_division=0),
            n_jobs=-1,
        )
        search.fit(X, y)
        final_model = search.best_estimator_
        best_params = search.best_params_
    else:
        final_model = best_pipe.fit(X, y)
        best_params = {}

    Path(args.model_output).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(final_model, args.model_output)

    with Path(args.summary_output).open("w", encoding="utf-8") as f:
        json.dump({
            "selected_model": best_name,
            "selected_representation": best_representation,
            "best_params": best_params,
            "cv_results": rows,
        }, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
