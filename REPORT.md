# AAVAIL Capstone Report

## Opportunity and hypotheses

AAVAIL leadership wants a 30-day revenue forecast they can request on any calendar day, for one country or for all markets combined. The UK accounts for about 90% of invoice revenue, so a worldwide total is not a substitute for country planning.

Testable hypotheses:

1. Lagged revenue, invoice, and viewing windows beat a naive “last 28 days scaled to 30 days” baseline.
2. Country-specific models are needed because the UK series dominates the combined series.
3. Directory-based ingestion is enough to retrain when new monthly JSON files arrive.

## Ideal data

Before opening the files, the ideal inputs were dated invoices with country, customer, stream, price, and views. Those fields are exactly what is required to build a daily revenue target and activity lags.

## Ingestion and EDA

`ingest.py` / `cslib.fetch_data` normalize inconsistent column names (`StreamID`, `TimesViewed`, `total_price`), strip letters from invoice IDs, and return a single feature table. Daily series are cached for `all` plus the top ten countries.

EDA plots in `reports/figures/` show:

- UK dominance and a long right tail of smaller markets
- Strong day-to-day and month-to-month variation
- Little missingness after column standardization

The business metric is next-30-day revenue from each origin date.

## Model comparison

On a time-series holdout for all countries:

| Model | RMSE | MAE |
| --- | --- | --- |
| Scaled 28-day baseline | 28097 | 23782 |
| Ridge | **25199** | **21001** |
| Gradient boosting | 42041 | 36230 |
| Random forest | 53143 | 45564 |

Ridge beat the baseline. Tree models overfit the noisy daily series on this split, so Ridge is the selected production model. The bar chart and predicted-vs-actual plot are saved as `reports/figures/model_vs_baseline*.png`.

## Deployment, tests, and monitoring

The Flask API exposes `/train`, `/predict`, `/logs/<file>`, and `/monitor`. Predictions accept `country=all` or a specific country plus a year/month/day. Unit tests cover the API, model, and logger. `run-tests.py` runs them together. Test mode writes `test-*.joblib` and `*-test.log` so production artifacts are not touched. `monitor.py` and `/monitor` compare forecasts with realized 30-day revenue. The `Dockerfile` installs the stack, trains production models, and serves port 8080.
