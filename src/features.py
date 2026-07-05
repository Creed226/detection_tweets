import argparse
from pathlib import Path

import joblib
import pandas as pd

from src.utils import build_vectorizer, default_representation_method, load_params


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-input", default="data/processed/train.csv")
    parser.add_argument("--vectorizer-output", default="models/vectorizer.pkl")
    parser.add_argument("--params", default="params.yaml")
    args = parser.parse_args()

    params = load_params(args.params)
    train_df = pd.read_csv(args.train_input)

    vectorizer = build_vectorizer(params)
    vectorizer.fit(train_df["clean_text"].fillna(""))

    Path(args.vectorizer_output).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(vectorizer, args.vectorizer_output)
    print(f"Saved {default_representation_method(params)} vectorizer to {args.vectorizer_output}")


if __name__ == "__main__":
    main()
