import os
import joblib
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.compose import ColumnTransformer
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# Import des fonctions ETL et des listes de variables centralisées
# Garantit que l'entraînement et la prédiction temps réel utilisent exactement la même logique
from src.etl.transforms import (
    CAT_FEATURES,
    MODEL_FEATURES,
    NUM_FEATURES,
    bronze_to_silver,
    silver_to_gold,
)

# Chemins d'entrée (jeu historique) et de sortie (artefact modèle sauvegardé)
DATA_PATH = "data/fraudTest.csv"
MODEL_PATH = "models/fraud_catboost_prod.joblib"


def train(salt: str) -> None:
    """
    Exécute le pipeline complet : ingestion CSV -> Silver -> Gold -> entraînement -> sauvegarde.
    """
    # 1. Chargement de l'intégralité du fichier historique (~555 000 lignes)
    print(f"Chargement de {DATA_PATH}...")
    df_raw = pd.read_csv(DATA_PATH)

    # 2. Nettoyage, anonymisation RGPD et filtrage des anomalies
    df_silver, df_rejected = bronze_to_silver(df_raw, salt=salt)
    print(f"Silver -> Valides : {len(df_silver)} | Quarantaine : {len(df_rejected)}")

    # 3. Calcul des variables métier (heure, jour, week-end, distance Haversine)
    df_gold = silver_to_gold(df_silver)

    # 4. Séparation des variables explicatives (X) et de la cible à prédire (y)
    X = df_gold[MODEL_FEATURES]
    y = df_gold["is_fraud"]

    # 5. Découpage Train (80 %) / Test (20 %) stratifié
    # stratify=y conserve la même proportion rare de fraudes (~0,4 %) dans les deux lots
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # 6. Prétraitement des colonnes intégré dans le pipeline Scikit-learn (évite toute fuite de données)
    # - StandardScaler : centre et réduit les variables numériques (moyenne=0, écart-type=1)
    # - OneHotEncoder : transforme les catégories en colonnes binaires ; ignore les catégories inédites en prod
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUM_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CAT_FEATURES),
        ]
    )

    # 7. Assemblage du pipeline complet (Prétraitement + Classifieur CatBoost)
    model_pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "classifier",
                CatBoostClassifier(
                    iterations=300,                 # Nombre d'arbres de décision construits séquentiellement
                    learning_rate=0.1,              # Pas d'apprentissage à chaque itération
                    depth=6,                        # Profondeur maximale des arbres
                    auto_class_weights="Balanced",  # Compense automatiquement le déséquilibre fraude / non-fraude
                    allow_writing_files=False,      # Empêche la création du dossier de logs catboost_info/
                    random_seed=42,                 # Reproductibilité des résultats
                    verbose=0,                      # Désactive l'affichage ligne par ligne dans le terminal
                ),
            ),
        ]
    )

    # 8. Entraînement du pipeline sur les données d'apprentissage uniquement
    print("Entraînement du modèle en cours...")
    model_pipeline.fit(X_train, y_train)

    # 9. Évaluation sur le jeu de test inédit
    y_pred = model_pipeline.predict(X_test)              # Classes binaires (0 ou 1)
    y_proba = model_pipeline.predict_proba(X_test)[:, 1] # Probabilité d'appartenance à la classe 1 (fraude)

    print(f"\nROC-AUC Score : {roc_auc_score(y_test, y_proba):.4f}")
    print(classification_report(y_test, y_pred))

    # 10. Création du dossier models/ si absent et sérialisation de l'artefact complet
    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    joblib.dump(model_pipeline, MODEL_PATH)
    print(f"Modèle sauvegardé dans {MODEL_PATH}")


# Point d'entrée exécuté uniquement quand on lance ce script directement (pas lors d'un import)
if __name__ == "__main__":
    # Récupère la clé secrète depuis les variables d'environnement (ou utilise la valeur par défaut en local)
    salt = os.getenv("HASH_SALT", "mon_sel_secret")
    train(salt=salt)