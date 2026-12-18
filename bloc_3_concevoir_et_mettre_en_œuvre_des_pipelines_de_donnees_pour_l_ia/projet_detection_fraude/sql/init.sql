CREATE DATABASE fraud_db;

\c fraud_db

CREATE TABLE IF NOT EXISTS predictions (
    trans_num VARCHAR(64) PRIMARY KEY,
    timestamp_utc TIMESTAMPTZ NOT NULL,
    cc_hash VARCHAR(64) NOT NULL,
    cc_masked VARCHAR(20) NOT NULL,
    merchant VARCHAR(255),
    category VARCHAR(100),
    amt NUMERIC(12, 2) NOT NULL,
    distance_km NUMERIC(10, 2),
    is_fraud_actual SMALLINT,
    fraud_prediction SMALLINT NOT NULL,
    fraud_probability NUMERIC(6, 4) NOT NULL,
    transform_version VARCHAR(20) NOT NULL,
    model_version VARCHAR(50) NOT NULL,
    scored_at TIMESTAMPTZ DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS daily_summary (
    summary_date DATE PRIMARY KEY,
    total_transactions INTEGER NOT NULL,
    total_amount NUMERIC(14, 2) NOT NULL,
    predicted_frauds INTEGER NOT NULL,
    avg_fraud_proba NUMERIC(6, 4),
    updated_at TIMESTAMPTZ DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS alert_logs (
    id SERIAL PRIMARY KEY,
    alert_type VARCHAR(30) NOT NULL,
    dag_id VARCHAR(100),
    task_id VARCHAR(100),
    trans_num VARCHAR(64),
    message TEXT NOT NULL,
    created_at TIMESTAMPTZ DEFAULT NOW()
);

-- Bilan matinal quotidien : synthese des paiements et fraudes de la veille
CREATE OR REPLACE VIEW v_daily_morning_report AS
SELECT
    summary_date AS report_date,
    total_transactions,
    total_amount,
    predicted_frauds,
    ROUND(
        CASE WHEN total_transactions > 0
             THEN (predicted_frauds::NUMERIC / total_transactions) * 100
             ELSE 0 END,
        2
    ) AS fraud_rate_pct,
    avg_fraud_proba,
    updated_at
FROM daily_summary
WHERE summary_date = CURRENT_DATE - INTERVAL '1 day';