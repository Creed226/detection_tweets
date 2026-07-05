import argparse
import json
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from sklearn.model_selection import train_test_split

from src.utils import clean_text, infer_columns, load_params


FRENCH_STOP_WORDS = {
    "a", "au", "aux", "avec", "ce", "ces", "dans", "de", "des", "du", "elle", "en",
    "et", "eux", "il", "je", "la", "le", "leur", "lui", "ma", "mais", "me", "meme",
    "mes", "moi", "mon", "ne", "nos", "notre", "nous", "on", "ou", "par", "pas",
    "pour", "qu", "que", "qui", "sa", "se", "ses", "son", "sur", "ta", "te", "tes",
    "toi", "ton", "tu", "un", "une", "vos", "votre", "vous", "c", "d", "j", "l", "n",
    "s", "t", "y"
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="data/raw/tweets.csv")
    parser.add_argument("--train-output", default="data/processed/train.csv")
    parser.add_argument("--test-output", default="data/processed/test.csv")
    parser.add_argument("--summary-output", default="data/processed/preprocess_summary.json")
    parser.add_argument("--params", default="params.yaml")
    args = parser.parse_args()

    params = load_params(args.params)
    df = pd.read_csv(args.input)

    text_col, label_col = infer_columns(
        df,
        params.get("text_column_candidates", []),
        params.get("label_column_candidates", []),
    )

    work_df = df[[text_col, label_col]].rename(columns={text_col: "text", label_col: "label"})
    work_df = work_df.dropna(subset=["text", "label"]).drop_duplicates()

    stop_words = set(ENGLISH_STOP_WORDS).union(FRENCH_STOP_WORDS)
    work_df["clean_text"] = work_df["text"].apply(lambda x: clean_text(x, stop_words))
    work_df = work_df[work_df["clean_text"].str.len() > 0]

    train_df, test_df = train_test_split(
        work_df,
        test_size=params.get("test_size", 0.2),
        random_state=params.get("random_state", 42),
        stratify=work_df["label"],
    )

    Path(args.train_output).parent.mkdir(parents=True, exist_ok=True)
    train_df.to_csv(args.train_output, index=False)
    test_df.to_csv(args.test_output, index=False)

    summary = {
        "rows_total": int(len(work_df)),
        "rows_train": int(len(train_df)),
        "rows_test": int(len(test_df)),
        "class_distribution": work_df["label"].value_counts().to_dict(),
        "text_column_used": text_col,
        "label_column_used": label_col,
    }

    with Path(args.summary_output).open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
