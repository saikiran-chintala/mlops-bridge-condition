# MLOps Bridge Condition Prediction System

[![Python](https://img.shields.io/badge/Python-3.11-3776AB?style=flat&logo=python&logoColor=white)](https://www.python.org/)
[![DVC](https://img.shields.io/badge/DVC-Pipeline-945DD6?style=flat&logo=dvc&logoColor=white)](https://dvc.org/)
[![MLflow](https://img.shields.io/badge/MLflow-Tracking-0194E2?style=flat&logo=mlflow&logoColor=white)](https://mlflow.org/)
[![Optuna](https://img.shields.io/badge/Optuna-Bayesian%20HPT-2882C7?style=flat)](https://optuna.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Application-FF4B4B?style=flat&logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Docker](https://img.shields.io/badge/Docker-Containerized-2496ED?style=flat&logo=docker&logoColor=white)](https://www.docker.com/)
[![Pytest](https://img.shields.io/badge/Pytest-Tested-0A9EDC?style=flat&logo=pytest&logoColor=white)](https://docs.pytest.org/)

An end-to-end, reproducible MLOps project for predicting whether a bridge is in **Good** or **Poor** condition. The system demonstrates the complete machine-learning lifecycle: data ingestion and validation, pipeline versioning, data preprocessing, automated multi-model hyperparameter tuning, multi-criteria champion selection, quarantined test-set evaluation, MLflow tracking, containerized Streamlit serving, production inference logging, and data-drift monitoring.

The current pipeline selects **Decision Tree** as the champion model. With balanced class handling, it achieved **84.17% test accuracy**, **95.24% recall for Good bridges**, and **78.65% macro F1 score**.

---

## System Architecture

```text
Raw CSV
   |
   v
Data Ingestion + Validation
   |
   v
Deduplication + Stratified Train/Test Split
   |
   v
Feature and Target Separation
   |
   v
Optuna Hyperparameter Search
   |
   +--> Logistic Regression
   +--> Decision Tree
   +--> Random Forest
   +--> Gaussian Naive Bayes
   +--> Support Vector Machine
   |
   v
5-Fold Cross-Validation + Multi-Criteria Selection
   |
   v
Champion Model (models/model.pkl)
   |
   +--> MLflow Metrics and Experiment Tracking
   +--> Quarantined Test-Set Evaluation
   +--> Streamlit Prediction Dashboard
   +--> Production Inference Logging
               |
               v
         KS and Chi-Square Drift Tests
               |
               v
       JSON, HTML, and Markdown Reports
```

The ML pipeline is reproducible with DVC, while MLflow tracks model-building and final evaluation runs. The Streamlit application provides live and batch predictions and optional webhook drift alerts.

---

## Repository Directory Structure

```text
.
|-- .dvc/
|   `-- .gitignore                     # DVC internal configuration
|-- .github/
|   `-- workflows/
|       `-- main.yaml                  # Project workflow script
|-- data/
|   |-- raw/
|   |   `-- bridge_data.csv            # Original source dataset
|   |-- ingested/
|   |   `-- bridge_data.csv            # Validated model-ready dataset
|   |-- processed/
|   |   |-- train.csv
|   |   |-- test.csv
|   |   |-- X_train.csv
|   |   |-- X_test.csv
|   |   |-- y_train.csv
|   |   `-- y_test.csv
|   `-- monitoring/
|       `-- inference_logs.csv         # Production prediction logs
|-- models/
|   |-- LogisticRegression.pkl
|   |-- DecisionTree.pkl
|   |-- RandomForest.pkl
|   |-- GaussianNB.pkl
|   |-- SVM.pkl
|   `-- model.pkl                       # Active champion used in production
|-- reports/
|   |-- metrics.json
|   |-- evaluation_details.json
|   |-- model_comparison.csv
|   |-- model_comparison.md
|   |-- model_selection.json
|   |-- drift_report.json
|   |-- drift_report.html
|   `-- drift_alert.md
|-- src/
|   |-- data_ingestion.py
|   |-- data_preprocessing.py
|   |-- feature_engineering.py
|   |-- model_building.py
|   |-- model_evaluation.py
|   `-- monitor_drift.py
|-- tests/
|   |-- test_data.py
|   |-- test_model.py
|   `-- test_monitoring.py
|-- app.py                              # Streamlit production application
|-- Dockerfile
|-- dvc.yaml
|-- dvc.lock
|-- params.yaml
|-- requirements.txt
|-- requirements-dvc.txt
|-- mlflow.db
`-- README.md
```

---

## Dataset and Target

The raw dataset is stored at `data/raw/bridge_data.csv`.

| Column | Type | Description |
|---|---|---|
| `age_of_bridge` | Numeric | Age of the bridge in years |
| `traffic_volume` | Numeric | Daily traffic volume |
| `material_type` | Categorical | Construction material |
| `maintenance_level` | Categorical | Maintenance frequency or level |
| `bridge_condition` | Binary | `0 = Poor`, `1 = Good` |

Material and maintenance options in the Streamlit dashboard are loaded from
the current training split so inference uses only categories the model saw.
For the checked-in training data, these are:

- **Material:** `Concrete`, `Steel`
- **Maintenance:** `Annual`, `Bi-Annual`, `No-Maintainance`

The dashboard rejects uploaded category values absent from the training data.
After adding new categories, retrain the model before using them for inference.

---

## Core MLOps Pillars

### 1. Data and Pipeline Versioning

The five-stage DVC pipeline is declared in `dvc.yaml`. DVC tracks source data, code dependencies, parameters, intermediate outputs, model artifacts, and generated reports.

```bat
dvc repro
dvc dag
dvc status
dvc metrics show
```

When source files or parameters have not changed, DVC skips unchanged stages using dependency hashes.

### 2. Multi-Model Competition and Champion Selection

`src/model_building.py` uses Optuna to tune five model architectures with stratified five-fold cross-validation:

- Logistic Regression
- Decision Tree
- Random Forest
- Gaussian Naive Bayes
- Support Vector Machine

Automated selection rules are configured in `params.yaml`:

1. The training/validation accuracy gap must be strictly below `5.0%`.
2. Models within `1.0` percentage point of the best validation accuracy become finalists.
3. Finalists are ranked with normalized model size, training time, and prediction latency.
4. The lowest weighted cost becomes the champion.

All candidate models use balanced class weights (or equal class priors for
Gaussian Naive Bayes) to improve recall for the minority **Good** class. This
can also increase false-Good predictions; treat the output as a screening aid,
not a structural safety assessment.

Current normalized cost weights:

- Model size: `30%`
- Training time: `30%`
- Prediction latency: `40%`

The current champion is **Decision Tree**:

| Criterion | Value |
|---|---:|
| Validation accuracy | 85.71% |
| Accuracy gap | 0.42 percentage points |
| Model size | 0.0058 MB |
| Training time | 0.0086 seconds |
| Prediction latency | 5.093 ms |

### 3. Test-Set Quarantine

Champion selection reads only training data and cross-validation results. The untouched test set is evaluated only by `src/model_evaluation.py`.

| Metric | Value |
|---|---:|
| Test accuracy | 84.17% |
| Good-class precision | 52.63% |
| Good-class recall | 95.24% |
| Good-class F1 | 67.80% |
| Macro precision | 75.71% |
| Macro recall | 88.53% |
| Macro F1 | 78.65% |

Candidate results are available in [reports/model_comparison.md](reports/model_comparison.md) and [reports/evaluation_details.json](reports/evaluation_details.json).

### 4. MLflow Experiment Tracking

Model-building and final evaluation runs are logged under the `BRIDGE_PL_RUNS` experiment.

Start the local MLflow UI from Command Prompt:

```bat
mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000
```

Open [http://localhost:5000](http://localhost:5000/).

### 5. Production Monitoring and Data Drift

The Streamlit application and monitoring module append inference requests to `data/monitoring/inference_logs.csv`.

Drift monitoring compares production traffic with the processed training baseline:

- Numeric features use the **Kolmogorov-Smirnov (KS) test**.
- Categorical features use the **Chi-Square test**.
- Dataset drift is reported when at least `50%` of monitored features drift.

Generated outputs:

- `reports/drift_report.json`
- `reports/drift_report.html`
- `reports/drift_alert.md`

---

## Quickstart Guide

All commands below use Windows Command Prompt (`cmd.exe`).

### 1. Clone and Set Up the Project

```bat
git clone https://github.com/saikiran-chintala/mlops-bridge-condition.git
cd mlops-bridge-condition

python -m venv .venv
.venv\Scripts\activate.bat

python -m pip install --upgrade pip
pip install -r requirements-dvc.txt
pip install -r requirements.txt
```

For a pipeline-only environment, `requirements-dvc.txt` is sufficient. The Streamlit application also uses dependencies from `requirements.txt`.

Deactivate the virtual environment when finished:

```bat
deactivate
```

### 2. Run the Full DVC Pipeline

```bat
dvc repro
dvc metrics show
```

You can also run every stage directly:

```bat
python src/data_ingestion.py
python src/data_preprocessing.py
python src/feature_engineering.py
python src/model_building.py
python src/model_evaluation.py
```

Training behavior is controlled through [params.yaml](params.yaml).

### 3. Run the Automated Test Suite

```bat
pytest tests/ -v
```

The tests cover dataset validation, train/test consistency, model structure, inference, prediction determinism, inference logging, drift detection, and alert behavior.

### 4. Run Production Data-Drift Analysis

Analyze available live logs:

```bat
python src/monitor_drift.py
```

Generate healthy synthetic traffic:

```bat
python src/monitor_drift.py --generate-sample-data
```

Simulate a distribution shift:

```bat
python src/monitor_drift.py --simulate-drift
```

Fail with exit code `1` when drift is detected:

```bat
python src/monitor_drift.py --fail-on-drift
```

Send a drift alert with a webhook:

```bat
set "ALERT_WEBHOOK_URL=https://example.com/webhook"
python src/monitor_drift.py --simulate-drift
set "ALERT_WEBHOOK_URL="
```

Open `reports/drift_report.html` in a browser to inspect the visual report, or view `reports/drift_alert.md` for the Markdown incident summary.

### 5. Launch the Streamlit Production Application

```bat
streamlit run app.py
```

Open [http://localhost:8501](http://localhost:8501/) in your browser.

The dashboard provides:

- Live bridge-condition prediction
- Batch CSV prediction
- Model comparison and selection details
- Test metrics and evaluation output
- Live inference logging
- KS and Chi-Square drift checks
- JSON, HTML, and Markdown report downloads

### Complete Command Prompt Workflow

```bat
cd /d "C:\Users\CHINTALA\OneDrive\Desktop\mlops bridge"
python -m venv .venv
.venv\Scripts\activate.bat
python -m pip install --upgrade pip
pip install -r requirements-dvc.txt
pip install -r requirements.txt
dvc repro
pytest tests/ -v
streamlit run app.py
```

Press `Ctrl+C` to stop Streamlit or the MLflow UI.

---

## Batch Prediction CSV

Upload a CSV containing these columns:

```csv
age_of_bridge,traffic_volume,material_type,maintenance_level
35,12000,Concrete,Annual
75,28000,Steel,No-Maintainance
```

The dashboard normalizes column names and validates all categorical values
against the training data before inference.

---

## Docker Deployment

The Docker image uses `python:3.11-slim`, installs the application dependencies, and starts Streamlit on port `8501`.

```bat
docker build -t mlops-bridge-condition:latest .
docker run --rm -p 8501:8501 --name bridge-app mlops-bridge-condition:latest
```

Check the running container:

```bat
docker ps
docker logs bridge-app
docker stop bridge-app
```

Open [http://localhost:8501](http://localhost:8501/) after the container starts.

---

## Cloud Deployment Options

### DVC Remote Storage

Configure a cloud storage bucket for DVC cache and pipeline outputs:

```bat
dvc remote add -d s3remote s3://your-bucket/dvcstore
dvc remote modify s3remote region us-east-1
dvc push
```

### Docker Hosting

The container can be deployed to services that support Docker applications, such as:

- AWS App Runner
- AWS ECS
- Azure Container Apps
- Google Cloud Run
- A virtual machine running Docker

Expose the application on port `8501` and configure HTTPS through the hosting platform or a reverse proxy.

---

## License

This project is open-source and available under the MIT License.
