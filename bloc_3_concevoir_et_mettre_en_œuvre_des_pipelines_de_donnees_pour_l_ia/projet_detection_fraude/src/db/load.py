"""
Chargement idempotent des resultats dans PostgreSQL (base fraud_db).
"""

import pandas as pd
import psycopg2
from psycopg2.extras import execute_values


def _connect(conn_uri: str):
    """
    Ouvre une connexion psycopg2.
    Retire le prefixe '+psycopg2' utilise par SQLAlchemy/Airflow mais non
    reconnu directement par psycopg2.connect().
    """
    clean_uri = conn_uri.replace("postgresql+psycopg2://", "postgresql://", 1)
    return psycopg2.connect(clean_uri)


def upsert_predictions(df: pd.DataFrame, conn_uri: str) -> int:
    """
    Insere ou met a jour les predictions dans fraud_db.predictions.
    Retourne le nombre de lignes traitees.
    """
    if df.empty:
        return 0

    # Conversion en tuples de types Python natifs (psycopg2 n'accepte pas les
    # types NumPy ni les NaN pandas -> convertis en None / NULL SQL).
    rows = [
        (
            row["trans_num"],
            row["timestamp"],
            row["cc_hash"],
            row["cc_masked"],
            row.get("merchant"),
            row.get("category"),
            round(float(row["amt"]), 2),
            round(float(row["distance_km"]), 2),
            int(row["is_fraud"]) if pd.notna(row.get("is_fraud")) else None,
            int(row["fraud_prediction"]),
            round(float(row["fraud_probability"]), 4),
            row["transform_version"],
            row["model_version"],
        )
        for _, row in df.iterrows()
    ]

    # Requete Upsert : si trans_num (PRIMARY KEY) existe deja, met a jour les
    # champs avec les valeurs entrantes (EXCLUDED.*) sans creer de doublon.
    sql = """
        INSERT INTO predictions (
            trans_num, timestamp_utc, cc_hash, cc_masked, merchant, category,
            amt, distance_km, is_fraud_actual, fraud_prediction,
            fraud_probability, transform_version, model_version
        ) VALUES %s
        ON CONFLICT (trans_num) DO UPDATE SET
            amt = EXCLUDED.amt,
            distance_km = EXCLUDED.distance_km,
            is_fraud_actual = EXCLUDED.is_fraud_actual,
            fraud_prediction = EXCLUDED.fraud_prediction,
            fraud_probability = EXCLUDED.fraud_probability,
            transform_version = EXCLUDED.transform_version,
            model_version = EXCLUDED.model_version,
            scored_at = NOW();
    """

    # Le bloc 'with' fait un COMMIT automatique si tout reussit, ou un ROLLBACK
    # en cas d'erreur. execute_values insere tout le lot en une seule requete.
    with _connect(conn_uri) as conn, conn.cursor() as cur:
        execute_values(cur, sql, rows)
    return len(rows)


def upsert_daily_summary(summary_date: str, conn_uri: str) -> None:
    """
    Calcule la synthese d'une journee (YYYY-MM-DD) directement en SQL et met
    a jour daily_summary de facon idempotente (cle primaire : summary_date).
    """
    # COALESCE(..., 0) evite un NULL si aucune transaction n'existe a cette date.
    # Les parametres %s protegent contre les injections SQL.
    sql = """
        INSERT INTO daily_summary (
            summary_date, total_transactions, total_amount,
            predicted_frauds, avg_fraud_proba, updated_at
        )
        SELECT
            %s::date,
            COUNT(*),
            COALESCE(SUM(amt), 0),
            COALESCE(SUM(fraud_prediction), 0),
            AVG(fraud_probability),
            NOW()
        FROM predictions
        WHERE DATE(timestamp_utc) = %s::date
        ON CONFLICT (summary_date) DO UPDATE SET
            total_transactions = EXCLUDED.total_transactions,
            total_amount = EXCLUDED.total_amount,
            predicted_frauds = EXCLUDED.predicted_frauds,
            avg_fraud_proba = EXCLUDED.avg_fraud_proba,
            updated_at = NOW();
    """
    with _connect(conn_uri) as conn, conn.cursor() as cur:
        cur.execute(sql, (summary_date, summary_date))


def insert_alert(
    conn_uri: str,
    alert_type: str,
    message: str,
    dag_id: str | None = None,
    task_id: str | None = None,
    trans_num: str | None = None,
) -> None:
    """Enregistre une alerte (fraude, echec DAG ou SLA) dans alert_logs."""
    sql = """
        INSERT INTO alert_logs (alert_type, dag_id, task_id, trans_num, message)
        VALUES (%s, %s, %s, %s, %s);
    """
    with _connect(conn_uri) as conn, conn.cursor() as cur:
        cur.execute(sql, (alert_type, dag_id, task_id, trans_num, message))