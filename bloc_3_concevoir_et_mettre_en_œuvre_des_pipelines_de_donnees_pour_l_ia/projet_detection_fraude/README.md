# Pipeline de détection de fraude (Airflow, Docker, Architecture Medallion)

Pipeline industriel de détection de fraude bancaire en quasi temps réel.
Il collecte les transactions depuis une API, applique les règles RGPD et de
qualité de données selon une architecture Medallion (Bronze, Silver, Gold),
exécute l'inférence via un modèle CatBoost sérialisé et stocke les résultats
de manière idempotente dans PostgreSQL.

## Architecture et lineage des données

```text
API Transactions (JSON split)
        │
        ▼
[collect] ──────────► Zone Bronze (JSON brut horodaté UTC, immuable)
        │
        ▼
[transform] ────────► Zone Silver (RGPD : SHA-256 salé, masquage, sans PII)
        │       ├───► Zone Quarantine (rejets tracés via reject_reason, sans PII)
        │       └───► Zone Gold (features temporelles + Haversine, v1.0)
        ▼
[predict] ──────────► Inférence CatBoost (models/fraud_catboost_prod.joblib)
        │
        ▼
[load] ─────────────► PostgreSQL (fraud_db.predictions, UPSERT idempotent)
        │       └───► PostgreSQL (fraud_db.alert_logs, alertes fraude / échec)
        ▼
[update_summary] ───► PostgreSQL (fraud_db.daily_summary, agrégats journaliers)
```

Traçabilité (lineage) assurée à trois niveaux :
- **Airflow Datasets** déclarés sur les zones `bronze`, `gold` et la table
  `postgres://postgres:5432/fraud_db/public/predictions`.
- **Versionnage en base** sur chaque ligne de `predictions` (`transform_version`,
  `model_version`, `scored_at`).
- **Logs Airflow** enregistrant le `run_id` et les chemins des fichiers produits
  à chaque étape (seuls les chemins transitent par XCom, jamais les DataFrames).

## Arborescence du dépôt

```text
projet_detection_fraude/
├── compose.yaml              # Pile Docker (PostgreSQL 16 + Airflow LocalExecutor)
├── Dockerfile                # Image Airflow avec dépendances ML alignées
├── requirements.txt          # Versions figées (scikit-learn, catboost, pandas...)
├── .env.example              # Modèle de configuration sans secrets
├── .gitignore                # Exclut .env.*, outputs/, logs/ et caches
├── sql/
│   └── init.sql              # Création de fraud_db, predictions, daily_summary, alert_logs
├── dags/
│   └── fraud_pipeline.py     # DAG Airflow (5 tâches TaskFlow, @hourly, mode rejeu)
├── src/
│   ├── ingestion/collect.py  # Collecte API (retries/timeout) et rejeu local Bronze
│   ├── etl/transforms.py     # RGPD, déduplication, quarantaine et features Gold
│   ├── model/predict.py      # Inférence CatBoost avec garde sur les lots vides
│   └── db/load.py            # UPSERT idempotent (ON CONFLICT) et alertes SQL
├── models/
│   └── fraud_catboost_prod.joblib  # Pipeline scikit-learn + CatBoost entraîné
└── tests/
    └── test_pipeline.py      # Suite de 6 tests automatisés (pytest)
```

## Choix techniques clés

- **Orchestration pure :** le DAG `fraud_pipeline` n'embarque aucune logique
  métier et appelle uniquement les modules de `src/`.
- **LocalExecutor (Docker Compose) :** exécution parallèle sur hôte unique sans
  broker Redis/Celery, ce qui réduit l'empreinte mémoire et le coût d'hébergement.
- **Privacy by Design (RGPD) :** dès la couche Silver (et avant le routage en
  quarantaine), les PII (`cc_num`, `first`, `last`, `street`, `dob`) sont
  supprimées et remplacées par un hash SHA-256 salé (`cc_hash`) et un masquage
  (`cc_masked`).
- **Idempotence :** déduplication sur `trans_num` en Silver et insertion SQL par
  `ON CONFLICT DO UPDATE` pour garantir l'absence de doublons en cas de rejeu.
- **Isolation des environnements :** un même `compose.yaml` pilote des piles
  étanches (`test` et `prod`) via `.env.test` et `.env.prod` (ports, volumes
  PostgreSQL, dossiers de données et clés cryptographiques distincts).
- **Sécurité :** aucun secret en dur dans le code ; les variables sensibles sont
  injectées en mémoire par environnement et masquées dans les logs Airflow.

## Arbitrages d'architecture et sécurité

- **Micro-batch (`@hourly`) vs Streaming (Kafka/CDC) :** le besoin métier porte
  sur une détection quasi temps réel et un bilan matinal quotidien (`v_daily_morning_report`).
  Le volume source de l'API (quelques transactions par appel) ne justifie pas le
  coût d'exploitation d'un cluster Kafka/Spark. Le micro-batch horaire via
  Airflow offre un compromis optimal entre fraîcheur, simplicité et coût.
- **Dimensionnement de la collecte :** l'API REST est interrogée avec timeout
  (15 s) et retries bornés (3 essais), puis stockée immédiatement en Bronze
  immuable pour absorber les coupures sans perte de données.
- **Gestion des secrets :** en local, les identifiants sont externalisés dans
  `.env.test` / `.env.prod` (exclus de Git), chiffrés par clé Fernet dans Airflow
  et masqués dans les logs. En cible cloud, ces fichiers sont remplacés par un
  coffre-fort dédié (AWS Secrets Manager ou HashiCorp Vault) via le backend
  natif d'Airflow.
- **Chiffrement en transit :** les appels vers l'API externe transitent en
  HTTPS (TLS). En déploiement local Docker, le trafic Airflow <-> PostgreSQL
  reste isolé sur le réseau bridge interne privé sans exposition externe ; en
  cible de production cloud, la connexion impose `sslmode=require` (TLS).
- **Observabilité et SLA :** chaque tâche est soumise à un SLA de 15 minutes
  (`sla_miss_callback`) et toute panne ou dérive sur `amt` est tracée dans
  `alert_logs`. En production, ces événements sont relayés en temps réel via
  webhook (Slack/Teams) ou serveur SMTP.

## Analyse FinOps (estimation mensuelle)

L'utilisation de `LocalExecutor` sur hôte unique évite le déploiement d'un
broker Redis et de workers Celery dédiés.

| Poste | On-premise (local) | Cible Cloud (ex. AWS) | Détail du dimensionnement |
| :--- | :--- | :--- | :--- |
| **Calcul (Airflow + ML)** | ~3 € / mois (électricité) | ~30 € / mois | 1 instance type `t3.medium` (2 vCPU, 4 Go RAM) |
| **Base PostgreSQL** | Inclus (conteneur local) | ~15 € / mois | Instance managée légère type `db.t4g.micro` |
| **Stockage (Bronze/Gold)** | Négligeable (< 50 Mo/an) | < 1 € / mois | S3 Standard (~500 octets/lot × 24 × 365) |
| **Transfert réseau** | Inclus (box locale) | < 1 € / mois | Flux JSON léger (< 100 Mo / mois) |
| **Total estimé** | **~3 € / mois** | **~47 € / mois** | Contre > 150 €/mois avec Celery + Redis + Kafka |

## Pilotage du projet (Backlog en sprints)

| Sprint | Objectif principal | Priorité (MoSCoW) | Livrables clés |
| :--- | :--- | :--- | :--- |
| **Sprint 1** | Cadrage, modèle ML et schéma SQL | Must | `init.sql`, `fraud_catboost_prod.joblib` |
| **Sprint 2** | Ingestion Bronze et ETL Medallion RGPD | Must | `collect.py`, `transforms.py`, quarantaine |
| **Sprint 3** | Inférence, chargement idempotent et Docker | Must | `predict.py`, `load.py`, `compose.yaml` |
| **Sprint 4** | Orchestration Airflow, Datasets et rejeu | Must | `fraud_pipeline.py`, `alert_logs`, SLA |
| **Sprint 5** | Tests `pytest`, isolation test/prod, FinOps | Should | `test_pipeline.py`, `.env.prod`, `README.md` |


## Mise en route

### 1. Préparer le fichier d'environnement

Copier `.env.example` vers `.env.test` (ou `.env.prod`) et renseigner les mots
de passe ainsi que les 3 clés aléatoires générées par :

```bash
python -c "
import secrets
from cryptography.fernet import Fernet
print('AIRFLOW__CORE__FERNET_KEY=' + Fernet.generate_key().decode())
print('AIRFLOW__WEBSERVER__SECRET_KEY=' + secrets.token_hex(32))
print('HASH_SALT_SECRET=' + secrets.token_hex(24))
"
```

### 2. Démarrer la pile Docker

```bash
docker compose --env-file .env.test up -d --build
```

Interface web Airflow accessible sur `http://localhost:8081` (ou `8080` en prod).

### 3. Activer et déclencher le pipeline

```bash
docker compose --env-file .env.test exec airflow-scheduler airflow dags unpause fraud_pipeline
docker compose --env-file .env.test exec airflow-scheduler airflow dags trigger fraud_pipeline
```

Mode rejeu hors-ligne sur un fichier Bronze existant :

```bash
docker compose --env-file .env.test exec airflow-scheduler airflow dags trigger fraud_pipeline \
  --conf '{"replay_file": "/opt/airflow/data/bronze/<fichier>.json"}'
```

### 4. Contrôler les tables PostgreSQL

```bash
docker compose --env-file .env.test exec postgres psql -U airflow -d fraud_db -c "
SELECT trans_num, amt, fraud_prediction, fraud_probability, scored_at FROM predictions;
SELECT * FROM daily_summary;
SELECT * FROM alert_logs;
"
```

## Tests automatisés

Les 6 tests unitaires et d'intégration couvrent le mode rejeu, la conformité RGPD,
la quarantaine, la déduplication, les features Gold, la gestion des lots vides et
l'inférence sur le modèle de production :

```bash
python -m pytest -v
```