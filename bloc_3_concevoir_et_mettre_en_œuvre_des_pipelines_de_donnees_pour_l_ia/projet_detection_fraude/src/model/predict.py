"""
Inference du modele de detection de fraude sur les donnees Gold.
"""

import joblib
import pandas as pd

# Import de la liste unique des 9 features utilisees lors de l'entrainement.
# Evite toute difference de colonnes entre train.py et l'inference.
from src.etl.transforms import MODEL_FEATURES


def predict_fraud(
    df_gold: pd.DataFrame,
    model_path: str = "models/fraud_catboost_prod.joblib",
    model_version: str = "catboost_v1",
) -> pd.DataFrame:
    """
    Charge le modele serialise et enrichit df_gold avec :
    - fraud_prediction : classe predite (0 = normal, 1 = fraude)
    - fraud_probability : probabilite de fraude entre 0 et 1
    - model_version : identifiant de version pour la tracabilite en base
    """
    # Travail sur une copie pour ne pas alterer le DataFrame d'origine
    df = df_gold.copy()

    # Protection contre les lots vides (ex: 100 % des lignes en quarantaine).
    # Scikit-learn leve une erreur si on appelle predict() sur 0 ligne.
    if df.empty:
        df["fraud_prediction"] = pd.Series(dtype="int64")
        df["fraud_probability"] = pd.Series(dtype="float64")
        df["model_version"] = pd.Series(dtype="object")
        return df

    # Charge le Pipeline complet (StandardScaler + OneHotEncoder + CatBoost)
    model = joblib.load(model_path)

    # Ne passe que les 9 features attendues (exclut trans_num, cc_hash, is_fraud)
    x_infer = df[MODEL_FEATURES]

    # Classe binaire (0 ou 1) convertie en entier standard
    df["fraud_prediction"] = model.predict(x_infer).astype(int)

    # Colonne index 1 = probabilite de la classe positive (fraude).
    # Arrondi a 4 decimales pour correspondre au type SQL NUMERIC(6, 4).
    df["fraud_probability"] = model.predict_proba(x_infer)[:, 1].round(4)

    # Enregistre la version du modele ayant produit ce score
    df["model_version"] = model_version
    return df