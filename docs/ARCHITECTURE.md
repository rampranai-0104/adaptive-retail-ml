# System Architecture

```mermaid
flowchart TD
    RAW["Raw workbook (data/raw/Online Retail.xlsx)"] --> LOAD["load_raw (src/data/loading.py)"]
    LOAD --> CLEAN["clean: transactions and adjustments (src/data/loading.py)"]
    CLEAN --> PROC["Processed files and SHA-256 manifest (data/processed)"]
    PROC --> PANEL["build_panel: features and labels per cutoff (src/features)"]
    PANEL --> TESTROWS["Test cutoff rows in panel (2011-10-09)"]
    PANEL --> SPLIT["split_panel: train, validation, test by cutoff (src/features/splits.py)"]
    SPLIT -->|"train and validation cutoffs"| SUP["Supervised models (src/supervised)"]
    SPLIT -->|"validation cutoff 2011-08-09"| UNSUP["Unsupervised models (src/unsupervised)"]
    PROC -->|"transactions including missing CustomerID"| RL["RL simulator (src/rl)"]
    PANEL -->|"train and validation cutoffs only"| DRIFT["Drift check (src/monitoring/drift.py)"]
    DRIFT --> DRIFTOUT["Drift reports (reports/drift/)"]
    SPLIT -->|"final locked test metrics"| REP["Reports, figures, tables (reports/)"]
    SUP --> ART["Saved artifacts and manifest (models/)"]
    UNSUP --> ART
    RL --> ART
    SUP --> REP
    UNSUP --> REP
    RL --> REP
    ART --> API["FastAPI service (src/api)"]
    API --> RENDER["Render"]
    REP --> DASH["Streamlit dashboard (dashboard/)"]
    API -->|"train and validation derived artifacts only"| DASH
    DASH --> SCC["Streamlit Community Cloud"]
    NB["Notebooks (notebooks/)"] -->|"read train and validation cutoffs + stored final test metrics"| REP
    SPLIT -->|"train and validation cutoffs for development"| NB
```

## Pipeline Stages

**Data loading and cleaning (`src/data/loading.py`, `src/data/io.py`):** `load_raw` reads the Excel workbook at `data/raw/Online Retail.xlsx`, and `clean` partitions rows into `transactions` (`535305` rows) and `adjustments` (`1336` rows) while flagging cancellations, zero-price rows, missing customer IDs, and non-product codes. `write_processed` and `read_processed` in `src/data/io.py` persist Parquet files to `data/processed/` alongside `data/processed/manifest.json` with SHA-256 checksums. These stages are covered by `tests/test_cleaning.py` and `tests/test_io.py`.

**Feature engineering, labelling, and cutoff splitting (`src/features/rfm.py`, `src/features/target.py`, `src/features/splits.py`):** `build_customer_features` computes the `10` customer RFM and return features strictly from transactions before each cutoff, and `build_labels` assigns binary `30`-day repurchase labels from paid purchases in the target window. `build_panel` assembles all five cutoffs (`15202` panel rows), and `split_panel` separates train (`2011-05-09`, `2011-06-09`, `2011-07-09`), validation (`2011-08-09`), and held-out test (`2011-10-09`) rows by cutoff so notebooks and monitoring isolate the test cutoff. These stages are covered by `tests/test_features.py` and `tests/test_leakage.py`.

**Supervised repurchase modelling (`src/supervised/models.py`, `src/supervised/calibration.py`, `src/supervised/tuning.py`, `src/supervised/evaluation.py`, `src/supervised/harness.py`):** Candidate pipelines are defined in `src/supervised/models.py`, tuned via `src/supervised/tuning.py`, calibrated out-of-fold in `src/supervised/calibration.py`, and evaluated on validation in `src/supervised/harness.py` and `src/supervised/evaluation.py` before a single locked test evaluation exports `models/final_model.joblib` and `reports/tables/phase4_selection.json`. These modules are covered by `tests/test_supervised.py`, `tests/test_candidates.py`, and `tests/test_calibration.py`.

**Unsupervised segmentation and anomaly detection (`src/unsupervised/clustering.py`, `src/unsupervised/pca.py`, `src/unsupervised/anomalies.py`):** Using only the `2011-08-09` reference cutoff, `src/unsupervised/clustering.py` scales features and fits K-Means (`models/segmentation_scaler.joblib` and `models/segmentation_kmeans.joblib`), `src/unsupervised/pca.py` computes the two-dimensional projection, and `src/unsupervised/anomalies.py` scores outliers with Isolation Forest (`models/isolation_forest.joblib`) and LOF. These modules are covered by `tests/test_unsupervised.py`.

**Simulated inventory reinforcement learning (`src/rl/product.py`, `src/rl/demand.py`, `src/rl/environment.py`, `src/rl/baselines.py`, `src/rl/q_learning.py`, `src/rl/sarsa.py`, `src/rl/evaluate.py`):** Product selection and historical daily demand paths are built in `src/rl/product.py` and `src/rl/demand.py`, stepped inside the simulated environment in `src/rl/environment.py`, and compared against the `(s, S)` and random baselines in `src/rl/baselines.py`, `src/rl/q_learning.py`, `src/rl/sarsa.py`, and `src/rl/evaluate.py`, writing `models/q_table_q_learning.npy`, `models/q_table_sarsa.npy`, and `reports/tables/` outputs. These modules are covered by `tests/test_rl_env.py`.

**Monitoring and drift reporting (`src/monitoring/drift.py`):** `src/monitoring/drift.py` loads only allowed train and validation cutoffs (`2011-05-09` and `2011-08-09`) from `data/processed/panel.parquet`, computes KS, PSI, predicted-probability drift, and positive-rate drift, and writes HTML and JSON artifacts to `reports/drift/`. This module is covered by `tests/test_drift.py`.

**Serving API and deployment (`src/api/app.py`, `src/api/artifacts.py`, `src/api/schemas.py`, `src/api/export.py`):** `src/api/artifacts.py` verifies SHA-256 hashes from `models/api_manifest.json` at startup, `src/api/schemas.py` validates request payloads, `src/api/export.py` packages serving artifacts, and `src/api/app.py` serves `/health`, `/predict-repurchase`, `/segment`, `/anomaly-score`, and `/reorder-recommendation` on Render without ever reading raw or test-cutoff panel rows. These modules are covered by `tests/test_api.py`.

**Dashboard (`dashboard/app.py`):** The Streamlit app in `dashboard/app.py` runs on Streamlit Community Cloud, calls the live FastAPI endpoints on Render for interactive scoring, and reads stored static reports and figures from `reports/` without touching raw data, models, or the test panel. This interface is covered by `tests/test_dashboard.py`.
