# SENTINELX

**Detect the Unusual. Understand the Behavior. Protect the Application.**

A local-first educational web application for web-activity analysis. It combines an interactive dashboard, CSV validation, behavioral summaries, unsupervised anomaly detection, transparent heuristic risk indicators, investigation notes, synthetic what-if scenarios, and downloadable reports.

> An anomaly is an investigation signal, not proof of an attack. Scores are not calibrated probabilities. Do not use this demo to make automated decisions about people.

## Run locally

Requirements: Python 3.10+ and pip.

```powershell
cd C:\Users\rayan\sentinelx
python -m pip install -r requirements.txt
python -m uvicorn backend.main:APP --reload
```

Open [http://127.0.0.1:8000](http://127.0.0.1:8000). On first run, SENTINELX creates `sentinelx.db` and seeds it with deterministic synthetic activity. The API and database run on your machine; no activity is sent to a third party. Google Fonts are requested by the browser for typography; the interface uses local fallback fonts if they are unavailable.

After installing the Python requirements, you can also start the API with `npm run start` and run the test suite with `npm test`.

## Included modules

- **Overview:** dataset-derived totals, hourly activity, heuristic risk distribution, top users, and recent signals.
- **Activity monitor:** search and filter event records; upload validated CSV (5 MB / 10,000 row limit); export processed results.
- **Behavioral profiles:** per-user median activity summaries, common endpoint, failures, and mean activity hour. Event explanations also compare numeric features with that user's robust median baseline when at least three records are available.
- **Detection:** Isolation Forest, Local Outlier Factor, Z-score, and a transparent rule-based baseline.
- **Risk analysis:** additive weighted heuristic. Request volume (28), failed logins (25), transfer volume (24), session duration (13), and a model flag (10); each component is capped.
- **Explainable AI and patterns:** evidence-based summaries and educational pattern categories.
- **What-if simulator:** generates an in-memory synthetic event for comparison; it makes no external requests and does not persist the simulated event.
- **Investigation room:** mark saved records reviewed/unresolved and save notes in SQLite. Avoid entering sensitive or personal information.
- **Model comparison:** measured detection counts and runtime. When an uploaded CSV contains `label` values (`normal`/`anomaly`, `benign`/`attack`, or `0`/`1`), valid ground truth is compared with each method and precision, recall, F1, and a confusion matrix are shown. Otherwise those metrics are omitted.
- **Reports and learning center:** download a PDF report and processed CSV; review plain-language method notes and limitations.

## CSV format

Required headers: `user_id`, `timestamp`, `endpoint`. Supported optional headers: `ip_address`, `login_status`, `method`, `session_duration`, `request_count`, `response_status`, `data_transfer_bytes`, `user_agent`, `geo`, `label`. Labels accepted for evaluation: normal (`normal`, `benign`, `regular`, `0`, `false`) and anomalous (`anomaly`, `outlier`, `suspicious`, `attack`, `malicious`, `1`, `true`). Unknown or empty labels are excluded from evaluation. Missing optional columns receive conservative defaults. Timestamps must be parseable. Upload replaces the current activity dataset, so export anything you need before loading a new CSV. A sample is included at `sample_activity.csv`.

## API

- `GET /api/health`
- `GET /api/overview?method=isolation_forest`
- `GET /api/events?method=isolation_forest&q=...&user_id=...&risk=...`
- `GET /api/dataset.csv` (download source activity records)
- `GET /api/profiles`
- `POST /api/events/upload` (multipart field `file`)
- `POST /api/simulate`
- `PATCH /api/events/{id}/review`
- `GET|POST /api/notes`
- `GET /api/export.csv`
- `GET /api/report.pdf`

## Privacy and limitations

Use synthetic or appropriately de-identified data. The demo does not collect passwords, contact external websites, or confirm attacks. Scores and thresholds are illustrative; unsupervised results depend on data quality, population, feature choices, and model parameters. A small or shifted dataset may produce unstable flags. CSV exports prefix spreadsheet formula-like text with an apostrophe to reduce formula-injection risk. Review the underlying activity and corroborate signals with trusted sources before acting.
