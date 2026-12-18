"""
Tests automatises (pytest) des regles critiques du pipeline de fraude.

Objectif :
- Verrouiller le comportement metier (RGPD, quarantaine, features, inference)
  pour detecter immediatement toute regression si le code de src/ evolue.
- Executer les tests hors-ligne, de facon deterministe et sans dependre de
  l'API distante ni de PostgreSQL.
"""

import json
import os

import pandas as pd

from src.etl.transforms import (
    MODEL_FEATURES,
    TRANSFORM_VERSION,
    bronze_to_silver,
    silver_to_gold,
)
from src.ingestion.collect import collect_to_bronze, load_bronze_to_df
from src.model.predict import predict_fraud


def _make_raw_row(**overrides) -> dict:
    """
    Fabrique une transaction brute valide (format API) servant de base aux tests.

    Le parametre **overrides permet de surcharger un ou plusieurs champs a la
    volee (ex: amt=-10.0) sans dupliquer tout le dictionnaire dans chaque test.
    """
    # Date fixe choisie volontairement (samedi 19/12/2026 a 14h30 UTC) pour
    # connaitre a l'avance les valeurs attendues : hour=14, day_of_week=5,
    # is_weekend=1. L'API renvoie un timestamp en millisecondes (* 1000).
    ts_ms = int(pd.Timestamp("2026-12-19 14:30:00", tz="UTC").timestamp() * 1000)

    row = {
        "trans_num": "tx_001",
        "current_time": ts_ms,
        # Donnees personnelles (PII) qui devront disparaitre en zone Silver
        "cc_num": "4532123456783456",
        "first": "Jean",
        "last": "Dupont",
        "street": "10 rue de la Paix",
        "dob": "1980-05-12",
        # Attributs metier et geographiques de la transaction
        "merchant": "fraud_Test_Shop",
        "category": "grocery_pos",
        "amt": 42.50,
        "gender": "M",
        "state": "NY",
        "city_pop": 15000,
        # Ecart exact de 1 degre de latitude (45.0 -> 46.0) a meme longitude :
        # permet de verifier facilement la formule Haversine (~111.19 km).
        "lat": 45.0,
        "long": 5.0,
        "merch_lat": 46.0,
        "merch_long": 5.0,
        # Cible presente dans les donnees brutes mais jamais passee au modele
        "is_fraud": 0,
    }
    row.update(overrides)
    return row


def test_collect_replay_and_load(tmp_path):
    """
    Teste l'ingestion hors-ligne (mode rejeu) et la relecture JSON Bronze.

    tmp_path est une fixture native de pytest : elle cree un dossier temporaire
    isole pour ce test puis le supprime automatiquement, sans polluer data/.
    """
    # 1. Preparation : ecrit un faux fichier Bronze au format pandas 'split'
    src_file = tmp_path / "sample.json"
    df_init = pd.DataFrame([_make_raw_row()])
    src_file.write_text(
        json.dumps(df_init.to_dict(orient="split")),
        encoding="utf-8",
    )

    # 2. Execution : copie ce fichier dans <tmp_path>/bronze/ via le mode rejeu
    bronze_path = collect_to_bronze(
        output_dir=str(tmp_path),
        replay_file=str(src_file),
    )

    # 3. Verifications : le fichier existe et sa relecture retrouve la ligne
    assert os.path.exists(bronze_path)
    df_loaded = load_bronze_to_df(bronze_path)
    assert len(df_loaded) == 1
    assert df_loaded.loc[0, "trans_num"] == "tx_001"


def test_rgpd_anonymisation_et_suppression_pii():
    """
    Verifie le Privacy by Design : suppression des PII, masquage de la carte
    et caractere deterministe du hash SHA-256 sale.
    """
    # Deux transactions distinctes mais realisees avec la meme carte bancaire
    df_raw = pd.DataFrame([
        _make_raw_row(trans_num="tx_1"),
        _make_raw_row(trans_num="tx_2"),
    ])

    # On applique bronze_to_silver avec deux sels differents pour comparer
    df_clean, df_rejected = bronze_to_silver(df_raw, salt="sel_test")
    df_other_salt, _ = bronze_to_silver(df_raw, salt="autre_sel")

    # Aucune ligne valide ne doit partir en quarantaine
    assert df_rejected.empty

    # Aucune colonne directement identifiante ne doit subsister en Silver
    for pii_col in ("cc_num", "first", "last", "street", "dob"):
        assert pii_col not in df_clean.columns

    # Seuls les 4 derniers chiffres restent visibles pour le support metier
    assert df_clean.loc[0, "cc_masked"] == "************3456"

    # Un hash SHA-256 hexadecimal fait toujours exactement 64 caracteres
    assert len(df_clean.loc[0, "cc_hash"]) == 64

    # Meme carte + meme sel => meme hash (permet le suivi d'une carte sans PII)
    assert df_clean.loc[0, "cc_hash"] == df_clean.loc[1, "cc_hash"]

    # Meme carte + sel different => hash different (protege contre rainbow table)
    assert df_clean.loc[0, "cc_hash"] != df_other_salt.loc[0, "cc_hash"]


def test_quarantaine_et_deduplication():
    """
    Verifie que les doublons sont elimines, que les anomalies sont isolees avec
    leur cause exacte, et que la quarantaine ne contient aucune PII.
    """
    df_raw = pd.DataFrame([
        _make_raw_row(trans_num="tx_ok"),
        _make_raw_row(trans_num="tx_ok"),  # Doublon exact sur la cle metier
        _make_raw_row(trans_num="tx_bad_amt", amt=-10.0),  # Montant negatif
        _make_raw_row(trans_num="tx_bad_gender", gender="X"),  # Genre inconnu
    ])

    df_clean, df_rejected = bronze_to_silver(df_raw, salt="sel_test")

    # Sur 4 lignes en entree : 1 doublon supprime, 2 rejets, 1 seule valide
    assert len(df_clean) == 1
    assert df_clean.iloc[0]["trans_num"] == "tx_ok"

    # Les 2 lignes invalides sont routees en quarantaine sans fuite de cc_num
    assert len(df_rejected) == 2
    assert "cc_num" not in df_rejected.columns

    # Verifie que chaque ligne rejetee porte bien le bon motif (reject_reason)
    reasons = dict(zip(df_rejected["trans_num"], df_rejected["reject_reason"]))
    assert "amt_invalide" in reasons["tx_bad_amt"]
    assert "gender_invalide" in reasons["tx_bad_gender"]


def test_silver_to_gold_features():
    """
    Verifie le calcul exact des variables temporelles, de la distance Haversine
    et l'ajout de la version de transformation pour la tracabilite.
    """
    df_raw = pd.DataFrame([_make_raw_row()])
    df_silver, _ = bronze_to_silver(df_raw, salt="sel_test")
    df_gold = silver_to_gold(df_silver)

    row = df_gold.iloc[0]

    # Controle sur la date fixe du helper : samedi (5) 19/12/2026 a 14h30 UTC
    assert row["hour"] == 14
    assert row["day_of_week"] == 5
    assert row["is_weekend"] == 1

    # 1 degre de latitude sur un meridien vaut environ 111.19 km
    assert 110.0 < row["distance_km"] < 112.0

    # La version des regles ETL doit correspondre a la constante du module
    assert row["transform_version"] == TRANSFORM_VERSION


def test_predict_fraud_empty_df():
    """
    Verifie la robustesse face a un lot vide (ex: 100 % des lignes rejetees
    en quarantaine). Scikit-learn planterait sans cette protection.
    """
    df_empty = pd.DataFrame(columns=MODEL_FEATURES)
    result = predict_fraud(df_empty, model_version="catboost_v1")

    # Le DataFrame reste vide mais expose les 3 colonnes attendues par load.py
    assert result.empty
    for col in ("fraud_prediction", "fraud_probability", "model_version"):
        assert col in result.columns


def test_predict_fraud_real_model():
    """
    Test d'integration leger : enchaine Silver -> Gold -> modele CatBoost reel
    et controle le contrat de sortie attendu par PostgreSQL.
    """
    df_raw = pd.DataFrame([_make_raw_row()])
    df_silver, _ = bronze_to_silver(df_raw, salt="sel_test")
    df_gold = silver_to_gold(df_silver)

    df_scored = predict_fraud(
        df_gold,
        model_path="models/fraud_catboost_prod.joblib",
        model_version="catboost_v1",
    )

    row = df_scored.iloc[0]

    # Classe binaire stricte (0 = normal, 1 = fraude)
    assert row["fraud_prediction"] in (0, 1)
    # Probabilite bornee entre 0 et 1
    assert 0.0 <= row["fraud_probability"] <= 1.0
    # Tracabilite de la version du modele enregistree en base
    assert row["model_version"] == "catboost_v1"