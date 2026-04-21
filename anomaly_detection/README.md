# Enterprise Insider Threat Detection System

Production-ready, modular Python codebase for detecting sophisticated insider
threats — including coordinated collusion, slow-burn behavioral changes, and
peer-group anomalies — with classical ML, gradient boosting, Transformer
autoencoders, graph neural networks and peer-group outlier detection.

## Quick start

```bash
# 1. Install dependencies (Python 3.10+)
pip install -r requirements.txt

# 2. Copy the env template and adjust if needed
cp .env.example .env

# 3. Train the pipeline end-to-end
python anomaly_detection.py

# 4. Start the FastAPI dashboard
uvicorn app:app --reload --host 0.0.0.0 --port 8000
# Browse to http://localhost:8000

# 5. (Optional) Streamlit alternative UI
streamlit run dashboard.py

# 6. Run unit tests
pytest tests/
```

## Docker

```bash
docker compose up --build
```

Once the containers are healthy:

* FastAPI / integrated HTML dashboard: http://localhost:8000
* Streamlit dashboard: http://localhost:8501

## Project layout

See the top-level documentation / spec for the full module breakdown.
The key entrypoints are:

| File | Purpose |
| ---- | ------- |
| `anomaly_detection.py` | Main training + evaluation pipeline |
| `inference.py` | Base inference using saved models |
| `advanced_inference.py` | Advanced ensemble inference |
| `app.py` | FastAPI + integrated HTML dashboard |
| `dashboard.py` | Streamlit alternative UI |
| `report_generator.py` | Standalone HTML report |
| `test_scenarios.py` | Quick verification of the data generator |

## Configuration

Every runtime parameter lives in `config.yaml` and is validated by
`config_loader.py` using Pydantic. Secrets and credentials are injected via
environment variables — see `.env.example` for the full list.
