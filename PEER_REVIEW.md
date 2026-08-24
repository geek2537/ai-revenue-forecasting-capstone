# Peer review answers

**Project title:** AAVAIL 30-Day Country Revenue Forecast API

**GitHub URL:** *replace after the repository is published*

| Review question | Evidence in this repo |
| --- | --- |
| Unit tests for the API? | `unittests/ApiTests.py` |
| Unit tests for the model? | `unittests/ModelTests.py` |
| Unit tests for the logging? | `unittests/LoggerTests.py` |
| Single script, all tests pass? | `python run-tests.py` |
| Mechanism to monitor performance? | `/monitor` endpoint and `monitor.py` |
| Isolated read/write tests from production models/logs? | `test-*.joblib`, `*-test.log` vs `sl-*.joblib`, `*-prod.log` |
| API works for one country and all countries? | `/predict` with `country=all` or `united_kingdom` |
| Data ingestion as a function or script? | `cslib.fetch_data` / `fetch_ts` and `ingest.py` |
| Multiple models compared? | Baseline, Ridge, Random Forest, Gradient Boosting in `compare_models.py` |
| EDA used visualizations? | `eda.py` → `reports/figures/eda_*.png` |
| Everything containerized in a working Docker image? | `Dockerfile` |
| Visualization comparing the model to the baseline? | `reports/figures/model_vs_baseline.png` and `model_vs_baseline_timeseries.png` |
