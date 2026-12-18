"""
Ingestion des transactions depuis l'API temps reel vers la zone Bronze.

Choix techniques :
- Stockage JSON brut (Bronze) : donnee source immuable pour permettre le rejeu.
- Timeout et retries bornes : absorbe les coupures reseau et le reveil de l'API.
- Mode rejeu local : execution deterministe hors-ligne pour les tests.
"""

import json
import os
import shutil
import time
from datetime import datetime, timezone

import pandas as pd
import requests


def fetch_from_api(
    api_url: str,
    timeout: int = 15,
    max_retries: int = 3,
    retry_delay: int = 5,
) -> dict:
    """Interroge l'API avec retries bornes et renvoie la charge utile decodee."""
    for attempt in range(1, max_retries + 1):
        try:
            response = requests.get(api_url, timeout=timeout)
            response.raise_for_status()

            # Decodage du JSON doublement encode (format pandas 'split')
            raw = response.json()
            payload = json.loads(raw) if isinstance(raw, str) else raw

            if "columns" not in payload or "data" not in payload:
                raise ValueError("Structure JSON invalide : 'columns'/'data' absents.")

            return payload

        except (requests.RequestException, json.JSONDecodeError, ValueError) as exc:
            if attempt == max_retries:
                raise RuntimeError(
                    f"Echec collecte API apres {max_retries} essais : {exc}"
                ) from exc
            time.sleep(retry_delay)


def collect_to_bronze(
    output_dir: str,
    api_url: str | None = None,
    replay_file: str | None = None,
) -> str:
    """Ecrit le lot brut horodate (UTC) dans <output_dir>/bronze/ et renvoie son chemin."""
    bronze_dir = os.path.join(output_dir, "bronze")
    os.makedirs(bronze_dir, exist_ok=True)

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    dest_path = os.path.join(bronze_dir, f"transactions_{timestamp}.json")

    # Mode rejeu : copyfile copie le contenu sans toucher aux dates/droits NTFS
    if replay_file:
        shutil.copyfile(replay_file, dest_path)
        return dest_path

    if not api_url:
        raise ValueError("api_url est obligatoire hors mode rejeu.")

    payload = fetch_from_api(api_url)
    with open(dest_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False)

    return dest_path


def load_bronze_to_df(bronze_path: str) -> pd.DataFrame:
    """Relit un fichier Bronze JSON (format split) et valide le schema minimal."""
    with open(bronze_path, "r", encoding="utf-8") as f:
        payload = json.load(f)
    df = pd.DataFrame(data=payload["data"], columns=payload["columns"])

    required_cols = {"trans_num", "cc_num", "amt", "gender", "category", "state"}
    assert required_cols.issubset(df.columns), (
        f"Colonnes obligatoires manquantes : {required_cols - set(df.columns)}"
    )
    assert pd.api.types.is_numeric_dtype(df["amt"]), "Type invalide : amt non numerique"
    assert pd.api.types.is_numeric_dtype(df["lat"]), "Type invalide : lat non numerique"
    return df


if __name__ == "__main__":
    url = os.getenv(
        "FRAUD_API_URL",
        "https://sdacelo-real-time-fraud-detection.hf.space/current-transactions",
    )
    path = collect_to_bronze(output_dir="outputs/data_test", api_url=url)
    df = load_bronze_to_df(path)
    print(f"Bronze ecrit : {path} ({len(df)} ligne(s))")