import joblib
import streamlit as st

from src.utils import suspicious_class_index

st.set_page_config(page_title="Tweet Suspicious Detection", page_icon="🧪", layout="centered")
st.title("Detection de Tweets Suspects")
st.write("Entrez un tweet pour predire s'il est suspect.")

model = None
model_error = None
try:
    model = joblib.load("models/best_model.pkl")
except Exception as exc:
    model_error = str(exc)

text = st.text_area("Tweet", placeholder="Type your tweet here...")
if st.button("Predire"):
    if model is None:
        st.error("Modele indisponible. Lancez d'abord le pipeline d'entrainement (dvc repro).")
        if model_error:
            st.caption(f"Erreur detaillee: {model_error}")
    elif not text.strip():
        st.warning("Veuillez saisir un tweet.")
    else:
        pred = model.predict([text])[0]
        st.success(f"Prediction: {pred}")

        if hasattr(model, "predict_proba"):
            proba = model.predict_proba([text])[0]
            idx = suspicious_class_index(model.classes_)
            st.info(f"Probabilite suspect: {float(proba[idx]):.4f}")
