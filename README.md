# Tweet Suspicious Detection

Projet complet de classification de tweets suspects avec Git et DVC.

## 1) Objectif

Detecter automatiquement si un tweet est suspect (contenu haineux, offensant, trompeur, etc.) a partir de texte brut.

## 2) Arborescence du projet

- data/raw
- data/processed
- data/external
- notebooks/01_EDA.ipynb
- notebooks/02_Preprocessing.ipynb
- notebooks/03_Modeling.ipynb
- notebooks/04_Evaluation.ipynb
- src/preprocessing.py
- src/features.py
- src/train.py
- src/evaluate.py
- src/predict.py
- src/utils.py
- models/best_model.pkl
- reports/figures
- reports/rapport.pdf
- app/app.py
- app/requirements.txt
- params.yaml
- dvc.yaml
- dvc.lock
- requirements.txt

## 3) Installation

1. Creer l'environnement virtuel:

python -m venv .venv

1. Activer l'environnement (Windows PowerShell):

.venv\Scripts\Activate.ps1

1. Installer les dependances:

pip install -r requirements.txt

## 4) Dataset

1. Telecharger le dataset depuis le lien fourni dans l'enonce.
2. Placer le fichier dans data/raw.
3. Renommer le fichier en tweets.csv.

Chemin attendu:

data/raw/tweets.csv

## 5) Pipeline ML

Le pipeline contient:

1. Pretraitement texte:

- minuscules
- suppression URLs
- suppression caracteres speciaux
- suppression stop words

1. Representation:

- Bag of Words (CountVectorizer)
- TF-IDF (unigrammes + bigrammes)
- TF-IDF + TruncatedSVD (LSA)
- HashingVectorizer

Le projet compare a ce stade `bow`, `tfidf`, `tfidf_svd` et `hashing` dans le meme pipeline, puis retient la meilleure representation selon le score F1 moyen en validation croisee.

1. Modeles compares:

- Logistic Regression (class_weight=balanced)
- Naive Bayes
- Linear SVM (class_weight=balanced)

1. Validation et optimisation:

- train/test split
- Stratified K-Fold cross-validation
- GridSearchCV sur le meilleur modele en CV

1. Evaluation:

- Accuracy, Precision, Recall, F1-score
- Matrice de confusion
- Courbe ROC et AUC (binaire)

## 6) Utilisation de DVC

Initialisation:

git init
dvc init

Configuration du depot GitHub:

```bash
git remote add origin https://github.com/Creed226/detection_tweets.git
```

Versionner le dataset:

dvc add data/raw/tweets.csv
git add data/raw/tweets.csv.dvc .gitignore .dvc/config

Configurer un remote local (exemple):

mkdir .dvc\storage
dvc remote add -d localstorage .dvc/storage
dvc push

Executer le pipeline:

dvc repro

Reproduire chez une autre personne:

dvc pull
dvc repro

Remarque importante:

Le projet est actuellement configure avec un remote DVC local pour la validation technique. Pour qu'une autre personne puisse executer `dvc pull` depuis une autre machine, il faudra remplacer ce remote local par un stockage partage accessible, par exemple Google Drive, S3 ou un chemin reseau commun.

## 7) Fichiers de sortie attendus

- data/processed/train.csv
- data/processed/test.csv
- data/processed/preprocess_summary.json
- reports/model_comparison.csv
- reports/train_summary.json
- reports/metrics.json
- reports/classification_report.txt
- reports/figures/confusion_matrix.png
- reports/figures/roc_curve.png
- models/best_model.pkl

## 8) Deploiement (Option A - Streamlit)

Lancer l'application:

streamlit run app/app.py

Fonctionnalites:

- saisie de tweet
- prediction du label
- probabilite associee (si le modele expose predict_proba)

## 9) Notebook par etape

- 01_EDA: exploration des variables et visualisations
- 02_Preprocessing: execution du nettoyage et controle des sorties
- 03_Modeling: entrainement et comparaison des modeles
- 04_Evaluation: metriques finales et figures

## 10) Rapport final

Le fichier reports/rapport.pdf est le livrable final. Il doit inclure:

- Introduction
- Methodologie
- Resultats
- Discussion
- Captures d'ecran: EDA, DVC pipeline, matrice confusion, ROC, interface Streamlit

## 11) Commandes utiles

Prediction CLI:

python src/predict.py --text "I hate this community"

Execution manuelle sans DVC:

python src/preprocessing.py
python src/features.py
python src/train.py
python src/evaluate.py
