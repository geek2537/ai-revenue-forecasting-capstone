# AAVAIL 30-Day Revenue Forecast Service

IBM AI Enterprise Workflow capstone: ingest AAVAIL invoice files, compare models, and serve country-level 30-day revenue forecasts from a Dockerized Flask API.

## Business opportunity

AAVAIL needs a reliable 30-day revenue projection that leadership can request on any day of the month, either for a single country or for all countries combined. The working hypotheses are:

1. Recent invoice, stream, and viewing activity contains enough signal to beat a naive trailing-revenue baseline.
2. The United Kingdom dominates revenue, so country-specific models should outperform a single worldwide model for local planning.
3. Retraining from every JSON file in a directory is enough to keep the service current as new months arrive.

## Repository layout

| Path | Role |
| --- | --- |
| `ingest.py` / `cslib.py` | Automated data ingestion and daily time-series features |
| `eda.py` | EDA visualizations |
| `compare_models.py` | Baseline, Ridge, Random Forest, and Gradient Boosting comparison |
| `model.py` | Train / load / predict |
| `logger.py` | Isolated test vs production logs |
| `monitor.py` | Performance monitoring vs realized 30-day revenue |
| `app.py` | Flask API (`/predict`, `/train`, `/logs/<file>`, `/monitor`) |
| `unittests/` | API, model, and logging unit tests |
| `run-tests.py` | Single entry point for the full suite |
| `Dockerfile` | Container that trains models and serves the API |

## Quick start

```bash
python3 -m pip install -r requirements.txt
python ingest.py --data-dir cs-train
python eda.py
python compare_models.py
python -c "from model import model_train; model_train()"
python run-tests.py
python app.py
```

Example predictions:

```bash
curl -X POST http://127.0.0.1:8080/predict \
  -H 'Content-Type: application/json' \
  -d '{"query":{"country":"all","year":"2018","month":"01","day":"05"}}'

curl -X POST http://127.0.0.1:8080/predict \
  -H 'Content-Type: application/json' \
  -d '{"query":{"country":"united_kingdom","year":"2018","month":"01","day":"05"}}'
```

## Docker

```bash
docker build -t aavail-revenue-forecast .
docker run --rm -p 8080:8080 aavail-revenue-forecast
```

## Tests and isolation

`python run-tests.py` discovers `unittests/*Tests.py`. Training and logging in test mode write `models/test-*.joblib` plus `logs/train-test.log` and `logs/predict-test.log`. Production artifacts use the `sl-` model prefix and `*-prod.log` files.

## Monitoring

`GET /monitor?country=all` returns RMSE/MAPE against realized 30-day revenue. `python monitor.py` also writes `reports/figures/monitor_all.png`.
