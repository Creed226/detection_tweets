import argparse
from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from src.utils import load_params


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-input", default="data/processed/train.csv")
    parser.add_argument("--vectorizer-output", default="models/tfidf_vectorizer.pkl")
    parser.add_argument("--params", default="params.yaml")
    args = parser.parse_args()

    params = load_params(args.params)
    train_df = pd.read_csv(args.train_input)

    cfg = params.get("vectorizer", {})
    vectorizer = TfidfVectorizer(
        max_features=cfg.get("max_features", 20000),
        ngram_range=tuple(cfg.get("ngram_range", [1, 2])),
        min_df=cfg.get("min_df", 1),
    )
    vectorizer.fit(train_df["clean_text"].fillna(""))

    Path(args.vectorizer_output).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(vectorizer, args.vectorizer_output)


if __name__ == "__main__":
    main()
