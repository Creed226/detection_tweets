import re
from pathlib import Path
from typing import Tuple

import pandas as pd
import yaml
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import CountVectorizer, HashingVectorizer, TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.pipeline import Pipeline


def load_params(params_path: str = "params.yaml") -> dict:
    with Path(params_path).open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def infer_columns(df: pd.DataFrame, text_candidates: list[str], label_candidates: list[str]) -> Tuple[str, str]:
    text_col = next((c for c in text_candidates if c in df.columns), None)
    label_col = next((c for c in label_candidates if c in df.columns), None)

    if text_col is None:
        object_cols = [c for c in df.columns if df[c].dtype == "object"]
        if not object_cols:
            raise ValueError("No text column found in dataset.")
        text_col = object_cols[0]

    if label_col is None:
        remaining = [c for c in df.columns if c != text_col]
        if not remaining:
            raise ValueError("No label column found in dataset.")
        label_col = remaining[-1]

    return text_col, label_col


def clean_text(text: str, stop_words: set[str]) -> str:
    text = str(text).lower().strip()
    text = re.sub(r"https?://\\S+|www\\.\\S+", " ", text)
    text = re.sub(r"[@#]", " ", text)
    text = re.sub(r"[^a-z0-9\\s]", " ", text)
    text = re.sub(r"\\s+", " ", text).strip()
    tokens = [t for t in text.split() if t not in stop_words and len(t) > 1]
    return " ".join(tokens)


def suspicious_class_index(classes) -> int:
    normalized = [str(c).lower() for c in classes]
    aliases = {"1", "true", "suspicious", "suspect", "toxic", "offensive", "hate"}
    for idx, class_name in enumerate(normalized):
        if class_name in aliases:
            return idx
    return 1 if len(classes) > 1 else 0


def representation_methods(params: dict) -> list[str]:
    representation_cfg = params.get("representation", {})
    methods = representation_cfg.get("compare_methods")
    if methods:
        return methods
    default_method = representation_cfg.get("default_method", "tfidf")
    return [default_method]


def default_representation_method(params: dict) -> str:
    representation_cfg = params.get("representation", {})
    return representation_cfg.get("default_method", "tfidf")


def build_vectorizer(params: dict, method: str | None = None):
    cfg = params.get("vectorizer", {})
    selected_method = method or default_representation_method(params)
    common_kwargs = {
        "max_features": cfg.get("max_features", 20000),
        "ngram_range": tuple(cfg.get("ngram_range", [1, 2])),
        "min_df": cfg.get("min_df", 1),
    }

    if selected_method == "bow":
        return CountVectorizer(**common_kwargs)
    if selected_method == "tfidf":
        return TfidfVectorizer(**common_kwargs)
    if selected_method == "hashing":
        return HashingVectorizer(
            n_features=cfg.get("max_features", 20000),
            ngram_range=tuple(cfg.get("ngram_range", [1, 2])),
            alternate_sign=False,
            norm="l2",
        )
    if selected_method == "tfidf_svd":
        reduction_cfg = params.get("dimensionality_reduction", {})
        return Pipeline([
            ("tfidf", TfidfVectorizer(**common_kwargs)),
            ("svd", TruncatedSVD(n_components=reduction_cfg.get("n_components", 100), random_state=params.get("random_state", 42))),
        ])

    raise ValueError(f"Unsupported representation method: {selected_method}")
