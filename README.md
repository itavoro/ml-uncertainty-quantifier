# ML Uncertainty Quantifier

An end-to-end machine learning system for **uncertainty quantification** in production. The system generates predictions with calibrated confidence estimates, monitors data drift, and serves results via a REST API backed by a streaming pipeline and interactive dashboard.

## Features

- **Three uncertainty methods**: Monte Carlo Dropout, Deep Ensemble, Conformal Prediction
- **Meta-learning**: a `ReliabilityPredictor` that learns when predictions are trustworthy
- **FastAPI** REST service with Redis caching and Prometheus metrics
- **Kafka** streaming pipeline for asynchronous prediction processing
- **PySpark** distributed feature engineering
- **Evidently** data and model drift monitoring
- **Streamlit** dashboard for real-time visualization
- **MLflow** experiment tracking and **Optuna** hyperparameter optimization
- **Docker Compose** for one-command deployment

---

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│  Training Pipeline                                          │
│  Raw Data → Spark Feature Engineering → PyTorch Lightning   │
│             → Base Models + Meta-Learner → model.pt         │
└────────────────────────┬────────────────────────────────────┘
                         │
┌────────────────────────▼────────────────────────────────────┐
│  Inference Pipeline                                         │
│  POST /predict → Redis Cache → Uncertainty Methods          │
│                             → Meta-Model Reliability Score  │
│                             → Prometheus Metrics            │
└────────────────────────┬────────────────────────────────────┘
                         │
┌────────────────────────▼────────────────────────────────────┐
│  Streaming & Monitoring                                     │
│  Kafka Producer → Consumer → PostgreSQL                     │
│  Evidently Drift Monitor → Drift Metrics DB                 │
└─────────────────────────────────────────────────────────────┘
```

---

## Project Structure

```
ml-uncertainty-quantifier/
├── config/
│   ├── model_config.yaml       # Model architecture & training settings
│   ├── serving_config.yaml     # API, Ray Serve, and cache settings
│   └── spark_config.yaml       # Spark and feature engineering settings
├── models/
│   ├── base/architectures.py   # BaseModel, MCDropoutModel, DeepResNet
│   ├── uncertainty/methods.py  # MonteCarloDropout, DeepEnsemble, ConformalPredictor
│   └── meta/meta_model.py      # MetaLearner, ReliabilityPredictor
├── services/
│   ├── api/                    # FastAPI app, model service, Pydantic schemas
│   ├── database/               # SQLAlchemy ORM (PostgreSQL)
│   ├── monitoring/             # Evidently drift detector
│   ├── streaming/              # Kafka producer & consumer
│   └── training/               # PyTorch Lightning modules & data loaders
├── spark/
│   └── feature_engineering/    # PySpark feature pipeline
├── dashboard/
│   └── app.py                  # Streamlit dashboard
├── scripts/
│   ├── generate_data.py        # Synthetic dataset generation (100k samples)
│   ├── init_db.py              # PostgreSQL schema initialization
│   └── run_spark_pipeline.py   # Distributed feature engineering runner
├── docker/
│   ├── docker-compose.yml      # Full stack: API, DB, Redis, Kafka, Grafana
│   └── prometheus.yml          # Prometheus scrape config
├── tests/
│   ├── test_api.py
│   ├── test_models.py
│   └── test_uncertainty.py
├── requirements.txt            # Full dependencies
└── requirements-minimal.txt    # Core inference only
```

---

## Quick Start

### Prerequisites

- Python 3.9+
- Docker & Docker Compose

### 1. Clone and install dependencies

```bash
git clone <repo-url>
cd ml-uncertainty-quantifier

# Core inference only
pip install -r requirements-minimal.txt

# Full stack (training, monitoring, Spark, Kafka)
pip install -r requirements.txt
```

### 2. Start infrastructure with Docker

```bash
docker-compose -f docker/docker-compose.yml up -d
```

This starts PostgreSQL, Redis, Kafka, Prometheus, and Grafana.

### 3. Initialize the database

```bash
python scripts/init_db.py
```

### 4. Generate synthetic training data

```bash
python scripts/generate_data.py
```

Produces a 100k-sample dataset with 128 features for both classification and regression tasks, split into train/val/test sets.

### 5. Run feature engineering (optional, requires Spark)

```bash
python scripts/run_spark_pipeline.py
```

### 6. Train models

```bash
python services/training/train.py
```

Trains base models (MC Dropout, Deep Ensemble, Conformal) and a meta-learner using PyTorch Lightning. Checkpoints are saved to `models/saved/`.

### 7. Start the API server

```bash
uvicorn services.api.main:app --host 0.0.0.0 --port 8000
```

### 8. Launch the dashboard

```bash
streamlit run dashboard/app.py
```

---

## API Reference

### `POST /predict`

```json
{
  "features": [0.1, 0.2, ...],
  "return_uncertainty": true,
  "model_type": "ensemble"
}
```

**Response:**

```json
{
  "prediction": [0.45],
  "uncertainties": {
    "ensemble": {
      "prediction": [0.45],
      "uncertainty": 0.082,
      "confidence": 0.918,
      "method": "ensemble",
      "timestamp": "2024-01-15T10:30:00"
    }
  },
  "meta_reliability": 0.92,
  "meta_confidence": 0.88,
  "latency_ms": 12.5,
  "timestamp": "2024-01-15T10:30:00"
}
```

`model_type` options: `ensemble`, `mc_dropout`, `conformal`

### `POST /predict_batch`

Batch version of `/predict`. Accepts an array of feature vectors and returns an array of prediction responses.

### `GET /health`

```json
{
  "status": "healthy",
  "models_loaded": ["mc_dropout", "ensemble", "conformal"],
  "uptime_seconds": 3600.5,
  "total_requests": 25000
}
```

### `GET /metrics/summary`

Returns total predictions, uptime, and loaded model list.

### `GET /metrics`

Prometheus metrics endpoint. Exposes `predictions_total` and `prediction_latency_seconds`.

---

## Configuration

### `config/model_config.yaml`

| Key | Default | Description |
|-----|---------|-------------|
| `model.input_dim` | `128` | Input feature dimension |
| `model.hidden_dims` | `[256, 512, 256, 128]` | Hidden layer sizes |
| `model.output_dim` | `10` | Number of output classes |
| `model.dropout_rate` | `0.3` | Dropout rate |
| `uncertainty.mc_dropout.n_samples` | `50` | MC Dropout forward passes |
| `uncertainty.ensemble.n_models` | `5` | Ensemble size |
| `uncertainty.conformal.alpha` | `0.1` | Conformal prediction error rate |
| `training.batch_size` | `256` | Training batch size |
| `training.learning_rate` | `0.001` | Initial learning rate |
| `training.max_epochs` | `100` | Maximum training epochs |

### `config/serving_config.yaml`

| Key | Default | Description |
|-----|---------|-------------|
| `api.port` | `8000` | API server port |
| `api.workers` | `4` | Uvicorn worker count |
| `ray.num_replicas` | `3` | Ray Serve replicas |
| `inference.max_batch_size` | `32` | Max batch size |
| `cache.ttl` | `3600` | Redis cache TTL (seconds) |

### `config/spark_config.yaml`

| Key | Default | Description |
|-----|---------|-------------|
| `spark.master` | `local[*]` | Spark master URL |
| `spark.executor_memory` | `4g` | Executor memory |
| `feature_engineering.n_partitions` | `8` | Number of data partitions |

---

## Uncertainty Methods

| Method | Description |
|--------|-------------|
| **Monte Carlo Dropout** | Runs multiple stochastic forward passes with dropout enabled at inference time; uses variance across passes as uncertainty estimate |
| **Deep Ensemble** | Trains multiple independent models; uses prediction variance across the ensemble as uncertainty |
| **Conformal Prediction** | Provides statistically guaranteed prediction intervals at a specified coverage level (controlled by `alpha`) |
| **Uncertainty Ensemble** | Combines all three methods; aggregates their uncertainty estimates for a consensus output |

---

## Monitoring

The `DriftMonitor` (powered by Evidently) compares a reference dataset against current production data to detect:

- **Data drift** — shifts in feature distributions
- **Data quality** — missing values, outliers, schema changes

Drift reports and metrics are stored in PostgreSQL (`drift_metrics` table) and visualized in the Streamlit dashboard.

---

## Tech Stack

| Layer | Technology |
|-------|------------|
| ML Framework | PyTorch 2.1, PyTorch Lightning 2.1 |
| API | FastAPI 0.104, Uvicorn, Pydantic v2 |
| Dashboard | Streamlit 1.29 |
| Big Data | PySpark 3.5, DuckDB 0.9 |
| Streaming | Apache Kafka (confluent-kafka) |
| Monitoring | Evidently 0.4, Prometheus, Grafana |
| MLOps | MLflow 2.8, Optuna 3.4, Great Expectations |
| Database | PostgreSQL 15 (SQLAlchemy 2.0) |
| Cache | Redis |
| Deployment | Docker Compose |

---

## Running Tests

```bash
pytest tests/
```

Individual test suites:

```bash
pytest tests/test_models.py
pytest tests/test_uncertainty.py
pytest tests/test_api.py
```

---

## License

MIT
