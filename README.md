# 🛡️ FinShield PK

### AI-Powered Transaction Fraud Detection Platform

FinShield PK is an end-to-end **AI-powered fraud detection system** designed to simulate a production-grade financial transaction monitoring platform.

The project combines **machine learning, explainable AI, FastAPI, PostgreSQL/SQLite-compatible persistence, Redis caching, Streamlit, Docker, database migrations, automated testing, and a reproducible ML pipeline** into a single deployable application.

The goal is not simply to train a fraud detection model, but to demonstrate how a machine learning model can be transformed into a **usable, explainable, testable, and containerized AI application**.

---

##  What FinShield PK Does

FinShield PK accepts transaction information and evaluates its likelihood of being fraudulent.

For every transaction, the system can:

* Generate a fraud probability
* Assign a risk level
* Produce an automated transaction decision
* Explain the factors influencing the prediction
* Identify factors increasing fraud risk
* Identify factors reducing fraud risk
* Persist the transaction and prediction
* Cache predictions using Redis
* Retrieve historical transactions
* Expose the model through a REST API
* Provide an interactive Streamlit dashboard
* Run as a multi-container Docker application

The resulting architecture resembles the type of system that could sit behind a financial transaction monitoring interface.

---

#  Core Concept

A transaction is evaluated using behavioral and transactional features such as:

* Transaction amount
* Transaction timestamp
* Customer transaction frequency
* Customer average transaction amount
* Terminal transaction frequency
* Terminal average transaction amount

The machine-learning model evaluates these signals and produces a fraud probability.

The API then converts the model output into a more useful business-level result:

```text
Transaction
     │
     ▼
Feature Processing
     │
     ▼
XGBoost Fraud Detector
     │
     ├── Fraud Probability
     │
     ├── Risk Level
     │
     └── Decision
     │
     ▼
SHAP Explainability
     │
     ├── Risk Increasing Factors
     └── Risk Reducing Factors
     │
     ▼
Persistence + Redis Cache
     │
     ▼
FastAPI
     │
     ▼
Streamlit Dashboard
```

---

#  System Architecture

```text
                         ┌──────────────────────┐
                         │   Streamlit UI       │
                         │   Port 8501          │
                         └──────────┬───────────┘
                                    │
                                    │ HTTP
                                    ▼
                         ┌──────────────────────┐
                         │     FastAPI API      │
                         │     Port 8000        │
                         └───────┬───────┬──────┘
                                 │       │
                    ┌────────────┘       └─────────────┐
                    │                                  │
                    ▼                                  ▼
          ┌──────────────────┐              ┌──────────────────┐
          │ XGBoost Model    │              │ Redis Cache      │
          │ Fraud Detection  │              │ Prediction Cache │
          └────────┬─────────┘              └──────────────────┘
                   │
                   ▼
          ┌──────────────────┐
          │ SHAP Explainability│
          │ Feature Attribution│
          └────────┬─────────┘
                   │
                   ▼
          ┌──────────────────┐
          │ SQLite Database  │
          │ Transaction      │
          │ History          │
          └──────────────────┘
```

---

#  Technology Stack

| Component            | Technology     |
| -------------------- | -------------- |
| Programming Language | Python 3.11    |
| ML Model             | XGBoost        |
| Explainability       | SHAP           |
| API                  | FastAPI        |
| API Server           | Uvicorn        |
| Validation           | Pydantic       |
| Database ORM         | SQLAlchemy     |
| Database Migration   | Alembic        |
| Development Database | SQLite         |
| Cache                | Redis          |
| Dashboard            | Streamlit      |
| HTTP Client          | Requests       |
| Data Processing      | Pandas / NumPy |
| Data Storage         | Parquet        |
| Testing              | Pytest         |
| Containerization     | Docker         |
| Orchestration        | Docker Compose |

---

#  Project Structure

```text
finshield-pk/
│
├── app/
│   ├── __init__.py
│   ├── config.py
│   ├── database.py
│   ├── main.py
│   ├── ml_engine.py
│   ├── models.py
│   ├── redis_client.py
│   ├── schemas.py
│   └── services.py
│
├── dashboard/
│   ├── app.py
│   └── Dockerfile
│
├── ml/
│   ├── __init__.py
│   ├── data_loader.py
│   ├── features.py
│   ├── leakage_check.py
│   ├── model_config.py
│   ├── model_data.py
│   ├── prepare_dataset.py
│   ├── train.py
│   ├── train_test_split.py
│   │
│   └── artifacts/
│       ├── finshield_xgboost.json
│       └── model_config.json
│
├── data/
│   ├── raw/
│   └── processed/
│       ├── splits/
│       │   ├── train.parquet
│       │   ├── validation.parquet
│       │   └── test.parquet
│       │
│       └── transactions_features/
│
├── alembic/
│   ├── env.py
│   ├── script.py.mako
│   └── versions/
│       └── e2cc4d30567d_create_transactions_table.py
│
├── tests/
│   ├── conftest.py
│   ├── test_api.py
│   ├── test_redis.py
│   └── test_schemas.py
│
├── .dockerignore
├── .env
├── .env.example
├── .gitignore
├── alembic.ini
├── Dockerfile
├── docker-compose.yml
├── finshield.db
├── pytest.ini
├── requirements.txt
└── README.md
```

---

#  Machine Learning Pipeline

The ML component is intentionally separated from the API layer.

This makes the project easier to maintain and demonstrates a cleaner separation between:

* Data preparation
* Feature engineering
* Dataset splitting
* Model training
* Model artifacts
* Model serving

The pipeline follows the general flow:

```text
Raw Data
   │
   ▼
Data Loading
   │
   ▼
Feature Engineering
   │
   ▼
Leakage Checks
   │
   ▼
Train / Validation / Test Split
   │
   ▼
XGBoost Training
   │
   ▼
Model Evaluation
   │
   ▼
Model Artifact
   │
   ▼
FastAPI Inference
```

---

#  XGBoost Fraud Detector

FinShield PK uses **XGBoost** as its fraud classification model.

XGBoost was selected because it performs particularly well on structured/tabular data and is well suited to transaction-level classification problems.

The model is stored as:

```text
ml/artifacts/finshield_xgboost.json
```

Model configuration is stored separately:

```text
ml/artifacts/model_config.json
```

Keeping model artifacts separate from application code allows the inference layer to load the trained model without retraining it.

---

#  Explainable AI

Fraud detection systems should not behave like black boxes.

A prediction such as:

```text
Fraud Probability: 87%
```

is much more useful when the system can also explain:

```text
Why did the model consider this transaction risky?
```

FinShield PK addresses this through **SHAP-based model explanations**.

The API generates feature-level explanations and separates them into:

### Risk Increasing Factors

Features that contributed toward increasing the fraud risk.

### Risk Reducing Factors

Features that contributed toward reducing the fraud risk.

The dashboard exposes these explanations directly to the user.

This creates a much more useful workflow:

```text
Prediction
    +
Probability
    +
Risk Level
    +
Decision
    +
Explanation
```

rather than returning only a binary fraud/not-fraud result.

---

#  Redis Prediction Caching

FinShield PK also incorporates Redis to reduce unnecessary repeated inference.

When a transaction is submitted, the API first checks Redis using the transaction ID.

```text
Request
  │
  ▼
Redis Lookup
  │
  ├── Cache Hit ──────► Return cached prediction
  │
  └── Cache Miss
          │
          ▼
      Run Model
          │
          ▼
      Save Result
          │
          ▼
      Cache Result
```

This demonstrates an important production engineering principle:

> Do not repeatedly perform expensive computation when an identical result can safely be reused.

Redis runs as a separate Docker service.

---

#  Database & Persistence

Transaction information and prediction results are persisted through SQLAlchemy.

The current development setup uses SQLite:

```text
finshield.db
```

Database schema changes are managed using Alembic.

The migration history currently includes the creation of the transactions table.

The database layer provides:

* Transaction persistence
* Historical transaction retrieval
* Individual transaction lookup
* Database health checking

The architecture is intentionally structured so that the persistence layer can evolve independently from the API layer.

---

#  FastAPI

The application exposes a REST API through FastAPI.

The primary API is:

```text
http://localhost:8000
```

FastAPI also provides interactive API documentation.

---

## Health Check

```http
GET /health
```

The health endpoint reports the status of:

* Application
* Database
* Redis
* Model

Example conceptual response:

```json
{
  "status": "healthy",
  "model": "FinShield XGBoost Fraud Detector",
  "database": "healthy",
  "redis": "connected"
}
```

---

#  Validate a Transaction

```http
POST /transactions/validate
```

This endpoint accepts a transaction and performs fraud detection.

Example request:

```json
{
  "transaction_id": "TX-001",
  "amount": 250.0,
  "transaction_datetime": "2018-09-30T21:30:00",
  "customer_tx_count": 8,
  "customer_avg_amount": 50.0,
  "terminal_tx_count": 20,
  "terminal_avg_amount": 55.0
}
```

The endpoint performs:

1. Request validation
2. Redis cache lookup
3. Model inference if necessary
4. SHAP explanation
5. Risk categorization
6. Database persistence
7. Redis caching
8. Response generation

---

#  Transaction History

```http
GET /transactions
```

Returns stored transaction history.

A limit can be provided to control the number of returned records.

Example:

```text
GET /transactions?limit=100
```

---

#  Transaction Lookup

```http
GET /transactions/{transaction_id}
```

Retrieves a specific transaction.

Example:

```text
GET /transactions/TX-001
```

If the transaction does not exist, the API returns:

```text
404 Transaction not found
```

---

#  Streamlit Dashboard

The project includes a browser-based dashboard built with Streamlit.

The dashboard runs on:

```text
http://localhost:8501
```

It provides a simple interface for interacting with the fraud detection API.

The user can enter:

* Transaction ID
* Amount
* Transaction datetime
* Customer transaction count
* Customer average amount
* Terminal transaction count
* Terminal average amount

and submit the transaction for validation.

---

## Dashboard Results

After validation, the dashboard displays:

### Fraud Probability

The model's estimated probability that the transaction is fraudulent.

### Risk Level

A business-friendly classification of the model output.

### Decision

The resulting transaction decision.

### Transaction Information

The dashboard displays key transaction details.

### Risk Increasing Factors

SHAP-derived explanations that increase the model's fraud risk assessment.

### Risk Reducing Factors

SHAP-derived explanations that reduce the model's fraud risk assessment.

### Model Explanation

A structured table showing:

* Feature
* Value
* SHAP Value
* Direction
* Explanation

---

#  Docker Architecture

FinShield PK is containerized using Docker Compose.

The system consists of three services:

```text
┌───────────────────────┐
│      dashboard        │
│      Port 8501        │
└───────────┬───────────┘
            │
            ▼
┌───────────────────────┐
│         api           │
│      Port 8000        │
└───────────┬───────────┘
            │
            ▼
┌───────────────────────┐
│        redis          │
│      Port 6379        │
└───────────────────────┘
```

The services are defined in:

```text
docker-compose.yml
```

---

#  Environment Configuration

Environment variables are managed through:

```text
.env
```

A template is provided as:

```text
.env.example
```

Example configuration:

```env
APP_NAME=FinShield PK
APP_ENV=development
DEBUG=True

DATABASE_URL=
REDIS_URL=

GROQ_API_KEY=

MODEL_PATH=ml/model.pkl
```

Sensitive values should remain in `.env` and should **never be committed to Git**.

The repository's `.gitignore` excludes `.env`.

---

#  Running with Docker

Make sure Docker Desktop is running.

From the project root:

```powershell
docker compose up --build
```

The first build may take some time because the Python dependencies and ML stack need to be installed.

Once the containers are running:

### API

```text
http://localhost:8000
```

### API documentation

```text
http://localhost:8000/docs
```

### Dashboard

```text
http://localhost:8501
```

### Redis

```text
localhost:6379
```

---

#  Running the API Locally

Activate the virtual environment:

```powershell
.\.venv\Scripts\Activate.ps1
```

Then start the API:

```powershell
uvicorn app.main:app --reload
```

The API will be available at:

```text
http://127.0.0.1:8000
```

---

#  Running the Dashboard Locally

With the virtual environment activated:

```powershell
streamlit run dashboard/app.py
```

The dashboard will normally be available at:

```text
http://localhost:8501
```

When running locally rather than through Docker, the dashboard defaults to:

```text
http://127.0.0.1:8000
```

for the API.

---

#  Testing

The project includes automated tests using Pytest.

Tests cover important parts of the application including:

* API behavior
* Request/response schemas
* Redis functionality

Run the test suite with:

```powershell
pytest
```

A successful test run provides confidence that changes to the application have not broken existing functionality.

---

#  Database Migrations

Alembic manages database schema migrations.

To upgrade the database to the latest migration:

```powershell
alembic upgrade head
```

The Docker API container automatically performs:

```text
alembic upgrade head
```

before starting Uvicorn.

This ensures the database schema is brought up to date when the container starts.

---

#  Security Considerations

This project is designed as an engineering portfolio application and therefore does not claim to be production-ready financial infrastructure.

Important production considerations would include:

* Authentication and authorization
* API rate limiting
* HTTPS/TLS
* Secret management
* Structured audit logging
* PII protection
* Encryption at rest
* Encryption in transit
* Model monitoring
* Data drift detection
* Concept drift detection
* Fraud analyst workflows
* Role-based access control
* Production database infrastructure
* High availability
* Disaster recovery
* Model versioning
* Feature-store integration

These represent natural areas for future development.

---

# 🧪 Example End-to-End Workflow

A typical transaction flows through the platform as follows:

```text
1. User enters transaction
          │
          ▼
2. Streamlit sends HTTP request
          │
          ▼
3. FastAPI validates request
          │
          ▼
4. Redis checks transaction ID
          │
          ├── Existing result
          │       │
          │       ▼
          │    Return cached result
          │
          └── New transaction
                  │
                  ▼
5. XGBoost generates prediction
                  │
                  ▼
6. SHAP generates explanation
                  │
                  ▼
7. Risk level + decision generated
                  │
                  ▼
8. Transaction stored in database
                  │
                  ▼
9. Prediction stored in Redis
                  │
                  ▼
10. Result returned to dashboard
                  │
                  ▼
11. User sees prediction + explanation
```

---

#  Why This Project Matters

Many machine learning projects stop at:

```text
Dataset → Model → Accuracy Score
```

FinShield PK deliberately goes further.

It demonstrates the transition from:

```text
Machine Learning Experiment
```

to:

```text
AI Application
```

The project brings together:

```text
Data Engineering
       +
Machine Learning
       +
Explainable AI
       +
Backend Engineering
       +
Caching
       +
Database Design
       +
API Development
       +
Frontend/Dashboard
       +
Testing
       +
Containerization
```

This makes the project representative of a broader **AI engineering workflow**, rather than a standalone notebook-based machine learning exercise.

---

#  Engineering Principles Demonstrated

## Separation of Concerns

The application separates:

* API logic
* Database logic
* ML inference
* Redis functionality
* Request schemas
* Services
* Dashboard
* ML training pipeline

This makes individual components easier to modify and test.

---

## Reproducibility

The project uses:

* `requirements.txt`
* Docker
* Docker Compose
* Model artifacts
* Database migrations
* Structured project directories

These make the application easier to reproduce across environments.

---

## Explainability

The model does not merely return a prediction.

It also provides interpretable feature-level explanations using SHAP.

---

## Performance Awareness

Redis caching demonstrates how repeated inference can be optimized.

---

## API-First Architecture

The Streamlit dashboard communicates with the application through the FastAPI interface rather than directly accessing the ML internals.

This keeps the frontend and backend loosely coupled.

---

## Testing

Automated tests are included to validate important application behavior.

---

#  Roadmap

FinShield PK can be expanded significantly beyond its current implementation.

Potential future improvements include:

### Phase 1 — Production API

* Authentication
* API keys
* Rate limiting
* Structured logging
* Better error handling
* Request IDs
* Observability

### Phase 2 — Advanced Fraud Intelligence

* Velocity features
* Geographic features
* Device fingerprints
* Merchant behavior
* Time-of-day patterns
* Customer behavioral profiles
* Graph-based transaction relationships

### Phase 3 — Model Monitoring

* Prediction drift
* Feature drift
* Data quality monitoring
* Model performance monitoring
* False-positive tracking
* Fraud detection recall monitoring

### Phase 4 — MLOps

* Experiment tracking
* Model registry
* Automated training
* Model versioning
* CI/CD
* Automated model validation
* Deployment pipelines

### Phase 5 — Production Infrastructure

* PostgreSQL
* Managed Redis
* Cloud deployment
* Kubernetes
* Horizontal scaling
* Message queues
* Distributed inference

### Phase 6 — Fraud Analyst Platform

A future version could provide analysts with:

* Transaction investigation
* Case management
* Customer risk profiles
* Fraud alerts
* Historical behavior
* Explanation dashboards
* Analyst feedback
* Manual approval/rejection
* Investigation notes

---

#  Current Project Status

FinShield PK currently includes the core end-to-end application architecture:

* [x] Machine-learning fraud detector
* [x] XGBoost model artifact
* [x] Feature processing pipeline
* [x] Dataset splitting
* [x] Leakage checking
* [x] FastAPI backend
* [x] Transaction validation endpoint
* [x] Transaction history
* [x] Transaction lookup
* [x] SQLAlchemy persistence
* [x] Alembic migrations
* [x] Redis integration
* [x] Prediction caching
* [x] SHAP explanations
* [x] Risk increasing factors
* [x] Risk reducing factors
* [x] Streamlit dashboard
* [x] Docker API container
* [x] Docker dashboard container
* [x] Docker Compose orchestration
* [x] Automated tests
* [x] Environment configuration
* [x] Project-level `.gitignore`

---

#  Disclaimer

FinShield PK is an educational and portfolio project.

It is **not a production financial fraud detection service**, and its predictions should not be used to make real financial decisions.

Real-world fraud detection systems require extensive validation, monitoring, security controls, regulatory compliance, carefully governed data pipelines, and continuous model evaluation.

---

#  Project Philosophy

FinShield PK was built around a simple principle:

> **A useful AI system is more than a model.**

A strong AI engineering solution must connect the model to reliable software infrastructure.

That means the journey is:

```text
Data
 ↓
Features
 ↓
Model
 ↓
Prediction
 ↓
Explanation
 ↓
API
 ↓
Persistence
 ↓
Caching
 ↓
Dashboard
 ↓
Testing
 ↓
Deployment
```

FinShield PK brings those layers together into one coherent system.

---

#  Final Overview

**FinShield PK** is an end-to-end fraud detection platform demonstrating how a structured-data machine learning model can be integrated into a modern application architecture.

It combines:

**XGBoost + SHAP + FastAPI + SQLAlchemy + Alembic + Redis + Streamlit + Docker + Pytest**

to create an AI system capable of:

> **Detecting → Explaining → Persisting → Caching → Serving → Visualizing**

transaction fraud predictions.

The project is designed not merely to demonstrate that a machine-learning model can classify transactions, but to demonstrate the engineering required to turn that model into a complete AI-powered application.
