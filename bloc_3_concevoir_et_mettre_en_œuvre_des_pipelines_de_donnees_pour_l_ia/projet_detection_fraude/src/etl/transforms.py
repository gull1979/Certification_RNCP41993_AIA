"""
Transformations ETL du pipeline de detection de fraude (Bronze -> Silver -> Gold).

Choix techniques :
- Fonctions pures et deterministes : meme code a l'entrainement et en inference.
- Privacy by Design des Silver : hash SHA-256 sale, masquage et suppression des PII
  avant le routage en quarantaine.
- Quarantaine explicite : chaque rejet porte sa cause (reject_reason).
- Versionnage (TRANSFORM_VERSION) : trace en base la version des regles appliquees.
"""

import hashlib
import numpy as np
import pandas as pd

TRANSFORM_VERSION = "v1.0"

# Features du modele centralisees pour garantir la coherence train / inference
NUM_FEATURES = ["amt", "city_pop", "hour", "day_of_week", "is_weekend", "distance_km"]
CAT_FEATURES = ["category", "gender", "state"]
MODEL_FEATURES = NUM_FEATURES + CAT_FEATURES


def _build_reject_reasons(df: pd.DataFrame) -> pd.Series:
    """Retourne les anomalies detectees par ligne (chaine vide si valide)."""
    rules = {
        "trans_num_null": df["trans_num"].isna(),
        "timestamp_null": df["timestamp"].isna(),
        "amt_invalide": df["amt"].isna() | (df["amt"] < 0),
        "gender_invalide": ~df["gender"].isin(["M", "F"]),
    }
    reasons = pd.Series("", index=df.index, dtype="object")
    for label, bad_mask in rules.items():
        reasons.loc[bad_mask] += label + ";"
    return reasons.str.rstrip(";")


def bronze_to_silver(
    df_raw: pd.DataFrame, salt: str
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Nettoie, anonymise (RGPD) et separe les lignes valides des rejets."""
    df = df_raw.copy()

    # 1. Harmonisation du timestamp UTC (API en ms, CSV en s)
    # errors="coerce" convertit une date invalide en NaT -> quarantaine
    if "current_time" in df.columns:
        df["timestamp"] = pd.to_datetime(
            df["current_time"], unit="ms", utc=True, errors="coerce"
        )
    elif "unix_time" in df.columns:
        df["timestamp"] = pd.to_datetime(
            df["unix_time"], unit="s", utc=True, errors="coerce"
        )

    # 2. Privacy by Design (avant quarantaine pour eviter toute fuite de PII)
    cc_str = df["cc_num"].astype(str)
    df["cc_hash"] = cc_str.apply(
        lambda x: hashlib.sha256((salt + x).encode("utf-8")).hexdigest()
    )
    df["cc_masked"] = "************" + cc_str.str[-4:]

    cols_to_drop = [
        "cc_num", "first", "last", "street", "dob",
        "current_time", "unix_time", "trans_date_trans_time", "Unnamed: 0",
    ]
    df = df.drop(columns=[c for c in cols_to_drop if c in df.columns])

    # 3. Idempotence : suppression des doublons sur l'ID transaction
    df = df.drop_duplicates(subset=["trans_num"])

    # 4. Controle qualite et routage en quarantaine
    reasons = _build_reject_reasons(df)
    valid_mask = reasons == ""

    df_clean = df[valid_mask].copy()
    df_rejected = df[~valid_mask].copy()
    df_rejected["reject_reason"] = reasons[~valid_mask]

    # 5. Assertions d'integrite sur le lot valide
    assert df_clean["trans_num"].is_unique, "Doublons detectes dans Silver"
    assert (df_clean["amt"] >= 0).all(), "Montant negatif detecte dans Silver"
    assert "cc_num" not in df_clean.columns, "Violation RGPD : cc_num present"

    return df_clean, df_rejected


def silver_to_gold(df_silver: pd.DataFrame) -> pd.DataFrame:
    """Calcule les features metier et ajoute la version de transformation."""
    df = df_silver.copy()

    # Securise le type date en UTC (utile apres relecture d'un CSV)
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)

    # Variables temporelles
    df["hour"] = df["timestamp"].dt.hour
    df["day_of_week"] = df["timestamp"].dt.dayofweek
    df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)

    # Distance Haversine (km) entre domicile client et terminal commercant
    lat1, lon1 = np.radians(df["lat"]), np.radians(df["long"])
    lat2, lon2 = np.radians(df["merch_lat"]), np.radians(df["merch_long"])
    dlat, dlon = lat2 - lat1, lon2 - lon1
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    df["distance_km"] = 2 * 6371.0 * np.arcsin(np.sqrt(a))

    df["transform_version"] = TRANSFORM_VERSION
    return df

# Moyenne de reference des montants issue du jeu d'entrainement (baseline)
BASELINE_AMT_MEAN = 70.0


def check_amount_drift(
    df: pd.DataFrame,
    baseline_mean: float = BASELINE_AMT_MEAN,
    max_deviation_ratio: float = 0.5,
) -> tuple[bool, str]:
    """Detecte une derive simple sur la moyenne de amt par rapport a la baseline."""
    if df.empty:
        return False, ""
    current_mean = float(df["amt"].mean())
    deviation = abs(current_mean - baseline_mean) / baseline_mean
    if deviation > max_deviation_ratio:
        msg = (
            f"Derive detectee sur amt : moyenne={current_mean:.2f} "
            f"(baseline={baseline_mean:.2f}, ecart={deviation:.0%})"
        )
        return True, msg
    return False, ""