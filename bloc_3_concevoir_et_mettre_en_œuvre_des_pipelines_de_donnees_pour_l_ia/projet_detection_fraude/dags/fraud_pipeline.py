"""
DAG principal de detection de fraude (Architecture Medallion).
Orchestre les 4 modules metier de src/ sans embarquer de logique ETL ou ML.
"""

import logging
import os
from datetime import datetime, timedelta

import pandas as pd
from airflow.datasets import Dataset
from airflow.decorators import dag, task
from airflow.operators.python import get_current_context

from src.db.load import insert_alert, upsert_daily_summary, upsert_predictions
from src.etl.transforms import (
    bronze_to_silver,
    check_amount_drift,
    silver_to_gold,
)
from src.ingestion.collect import collect_to_bronze, load_bronze_to_df
from src.model.predict import predict_fraud

# Chemins et variables d'environnement (injectes par .env.test / .env.prod)
DATA_DIR = "/opt/airflow/data"
MODEL_PATH = "/opt/airflow/models/fraud_catboost_prod.joblib"
DEFAULT_API_URL = (
    "https://sdacelo-real-time-fraud-detection.hf.space/current-transactions"
)

# Datasets Airflow pour le lineage visuel dans l'interface web
DS_BRONZE = Dataset("file:///opt/airflow/data/bronze")
DS_GOLD = Dataset("file:///opt/airflow/data/gold")
DS_PREDICTIONS = Dataset("postgres://postgres:5432/fraud_db/public/predictions")


def _on_task_failure(context) -> None:
    """Callback Airflow : journalise tout echec de tache dans alert_logs."""
    ti = context["task_instance"]
    err = context.get("exception")
    try:
        insert_alert(
            conn_uri=os.environ["AIRFLOW_CONN_FRAUD_POSTGRES"],
            alert_type="DAG_FAILURE",
            dag_id=ti.dag_id,
            task_id=ti.task_id,
            message=f"Echec run {ti.run_id} : {err}",
        )
    except Exception as exc:
        # Ne masque jamais l'erreur d'origine si PostgreSQL est indisponible
        logging.error("Impossible d'ecrire l'alerte en base : %s", exc)


def _on_sla_miss(dag, task_list, blocking_task_list, slas, blocking_tis) -> None:
    """Enregistre tout depassement de SLA dans la table PostgreSQL alert_logs."""
    try:
        insert_alert(
            conn_uri=os.environ["AIRFLOW_CONN_FRAUD_POSTGRES"],
            alert_type="SLA_MISS",
            dag_id=dag.dag_id,
            task_id=str(task_list),
            message=f"Depassement SLA detecte sur : {blocking_task_list}",
        )
    except Exception as exc:
        logging.error("Impossible d'ecrire l'alerte SLA en base : %s", exc)


default_args = {
    "owner": "data_engineering",
    "retries": 1,
    "retry_delay": timedelta(minutes=2),
    "sla": timedelta(minutes=15),
    "on_failure_callback": _on_task_failure,
}


@dag(
    dag_id="fraud_pipeline",
    description="Pipeline Medallion de detection de fraude (Bronze -> Postgres)",
    start_date=datetime(2026, 12, 1),
    schedule="@hourly",
    catchup=False,
    max_active_runs=1,
    default_args=default_args,
    sla_miss_callback=_on_sla_miss,
    tags=["fraud", "medallion", "ml"],
)
def fraud_pipeline():

    @task(outlets=[DS_BRONZE])
    def collect() -> str:
        """Collecte l'API (ou un fichier local via dag_run.conf) vers Bronze."""
        ctx = get_current_context()
        conf = ctx["dag_run"].conf or {}
        replay_file = conf.get("replay_file")
        api_url = os.getenv("AIRFLOW_VAR_FRAUD_API_URL", DEFAULT_API_URL)

        bronze_path = collect_to_bronze(
            output_dir=DATA_DIR,
            api_url=api_url,
            replay_file=replay_file,
        )
        logging.info("[Lineage] run=%s | bronze=%s", ctx["run_id"], bronze_path)
        return bronze_path

    @task(outlets=[DS_GOLD])
    def transform(bronze_path: str) -> str:
        """Nettoie (RGPD + quarantaine) et calcule les features Gold."""
        ctx = get_current_context()
        stem = os.path.basename(bronze_path).replace(".json", "")

        df_raw = load_bronze_to_df(bronze_path)
        salt = os.environ["AIRFLOW_VAR_HASH_SALT_SECRET"]
        df_silver, df_rejected = bronze_to_silver(df_raw, salt=salt)
        df_gold = silver_to_gold(df_silver)

        # Creation des sous-dossiers Medallion si absents
        for zone in ("silver", "quarantine", "gold"):
            os.makedirs(os.path.join(DATA_DIR, zone), exist_ok=True)

        silver_path = os.path.join(DATA_DIR, "silver", f"{stem}.csv")
        gold_path = os.path.join(DATA_DIR, "gold", f"{stem}.csv")
        df_silver.to_csv(silver_path, index=False)
        df_gold.to_csv(gold_path, index=False)

        if not df_rejected.empty:
            q_path = os.path.join(DATA_DIR, "quarantine", f"{stem}.csv")
            df_rejected.to_csv(q_path, index=False)
            logging.warning(
                "Lignes en quarantaine : %d -> %s", len(df_rejected), q_path
            )

        logging.info(
            "[Lineage] run=%s | valides=%d | rejets=%d | gold=%s",
            ctx["run_id"], len(df_gold), len(df_rejected), gold_path,
        )
        return gold_path

    @task
    def predict(gold_path: str) -> str:
        """Applique le modele CatBoost sur les donnees Gold."""
        ctx = get_current_context()
        df_gold = pd.read_csv(
            gold_path, dtype={"trans_num": str, "cc_hash": str, "cc_masked": str}
        )
        model_version = os.environ["AIRFLOW_VAR_MODEL_VERSION"]
        df_scored = predict_fraud(
            df_gold=df_gold,
            model_path=MODEL_PATH,
            model_version=model_version,
        )

        scored_path = gold_path.replace(".csv", "_scored.csv")
        df_scored.to_csv(scored_path, index=False)
        logging.info("[Lineage] run=%s | scored=%s", ctx["run_id"], scored_path)
        return scored_path

    @task(outlets=[DS_PREDICTIONS])
    def load(scored_path: str) -> list[str]:
        """Insere les predictions (idempotent) et logue fraudes / derive."""
        ctx = get_current_context()
        conn_uri = os.environ["AIRFLOW_CONN_FRAUD_POSTGRES"]

        df = pd.read_csv(
            scored_path, dtype={"trans_num": str, "cc_hash": str, "cc_masked": str}
        )
        if not df.empty:
            df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)

        # Controle leger de derive sur la moyenne de amt vs baseline
        is_drift, drift_msg = check_amount_drift(df)
        if is_drift:
            logging.warning(drift_msg)
            insert_alert(
                conn_uri=conn_uri,
                alert_type="DATA_DRIFT",
                dag_id=ctx["dag"].dag_id,
                task_id=ctx["task"].task_id,
                message=drift_msg,
            )

        count = upsert_predictions(df, conn_uri)
        logging.info("Predictions upsert : %d ligne(s)", count)

        # Alerte metier pour chaque fraude predite
        frauds = df[df["fraud_prediction"] == 1]
        for _, row in frauds.iterrows():
            insert_alert(
                conn_uri=conn_uri,
                alert_type="FRAUD_DETECTED",
                dag_id=ctx["dag"].dag_id,
                task_id=ctx["task"].task_id,
                trans_num=row["trans_num"],
                message=(
                    f"Fraude detectee (proba={row['fraud_probability']}, "
                    f"montant={row['amt']}, commercant={row.get('merchant')})"
                ),
            )

        # Retourne les dates presentes dans le lot pour mettre a jour daily_summary
        if df.empty:
            return [ctx["ds"]]
        return sorted(df["timestamp"].dt.strftime("%Y-%m-%d").unique().tolist())

    @task
    def update_summary(summary_dates: list[str]) -> None:
        """Recalcule daily_summary pour chaque date touchee par le lot."""
        conn_uri = os.environ["AIRFLOW_CONN_FRAUD_POSTGRES"]
        for date_str in summary_dates:
            upsert_daily_summary(date_str, conn_uri)
            logging.info("daily_summary mis a jour pour %s", date_str)

    # Enchainement explicite du pipeline (XCom automatique entre taches)
    bronze = collect()
    gold = transform(bronze)
    scored = predict(gold)
    dates = load(scored)
    update_summary(dates)


fraud_pipeline()