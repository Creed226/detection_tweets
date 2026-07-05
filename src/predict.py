import argparse
import json

import joblib

from src.utils import suspicious_class_index


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="models/best_model.pkl")
    parser.add_argument("--text", required=True)
    args = parser.parse_args()

    model = joblib.load(args.model)
    pred = model.predict([args.text])[0]

    suspicious_probability = None
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba([args.text])[0]
        idx = suspicious_class_index(model.classes_)
        suspicious_probability = float(proba[idx])

    print(json.dumps({
        "prediction": str(pred),
        "suspicious_probability": suspicious_probability,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
