# Predictive Maintenance & Equipment Failure Analysis

A Flask-based industrial analytics demonstration that explores machine condition, labelled failures, multivariate anomalies, maintenance recommendations and downloadable reports. The bundled data is **synthetic demo data**, not actual factory telemetry.

## Problem statement and objectives
Manufacturing teams need a practical way to inspect machine condition data, identify unusual patterns, evaluate failure classifiers and organize preventive work. This project demonstrates an integrated Python workflow while explicitly separating measured data, model estimates and assumptions.

## Features
- Ten integrated pages: Overview, Equipment Health, Failure Prediction, Dataset Explorer, Model Performance, Maintenance Plan, Smart Alerts, Anomaly Detection, Analytics, and Reports & Insights.
- CSV and Excel upload, column alias detection, validation summary, conservative cleaning log and preview.
- Equipment-level failure-label proxy, dataset analytics and sensor-field discovery.
- Logistic Regression, Decision Tree, Random Forest and optional XGBoost comparison with chronological, machine-group-aware or stratified validation as appropriate.
- Isolation Forest anomaly detection.
- Evidence-based maintenance recommendations and local CSV maintenance updates.
- PDF, Excel and PowerPoint report exports.
- Dark industrial responsive UI based on the supplied reference image.

## Technology stack
Python, Flask, Jinja2, Pandas, NumPy, scikit-learn, Plotly, OpenPyXL, ReportLab, HTML and CSS. The dashboard includes a Plotly failure-record trend alongside CSS-based visual elements.

## Project structure
```text
api/                 Vercel entry point
data/sample/         Synthetic manufacturing dataset
ml/                  Failure prediction and anomaly detection
routes/              Flask page routes
services/            Data loading, cleaning, analytics and maintenance logic
static/css/          Dashboard styles
static/images/       Sidebar video poster
static/videos/       Local dashboard and sidebar videos
templates/           Jinja2 page templates
tests/               Automated tests
app.py               Local Flask entry point
config.py            Application configuration
pyproject.toml      Python dependencies and supported runtime
uv.lock             Cross-platform resolved dependency lock
requirements.txt    Pip-compatible runtime dependency export
vercel.json          Vercel routing configuration
```

## Workflow
Upload CSV/XLS/XLSX → detect dynamic column roles and machine identifiers → validate and clean → explore the active dataset → train classifiers when labelled data is suitable or use anomaly/K-Means analysis otherwise → review alerts and maintenance recommendations → export PDF/XLSX/PPTX.

## Dataset
`data/sample/synthetic_manufacturing.csv` contains 480 generated rows, 12 machine IDs, four equipment types, sensor fields, labelled failure events and downtime. Values are synthetic and only suitable for software demonstration. AI4I 2020 aliases such as `UDI`, `Product ID`, `Type`, `Air temperature [K]`, `Process temperature [K]`, `Rotational speed [rpm]`, `Torque [Nm]`, `Tool wear [min]` and `Machine failure` are recognized where applicable.

## Installation (local full mode)
```bash
uv sync
uv run python app.py
```
Open http://127.0.0.1:5000.
Use `uv sync --all-groups` to install test tools.

PowerPoint charts are native editable charts and PDF charts use ReportLab. Kaleido
and a local Chrome/Chromium installation are not required for report generation.

## Use the application
- Navigate through the persistent sidebar.
- Upload CSV/XLSX in Analytics (12 MB limit). Validation and cleaning are reported; cleaned data is written locally to `data/processed/cleaned.csv`.
- Failure Prediction trains against the bundled demo dataset in this release. It requires a binary labelled target with enough examples.
- Anomaly Detection uses Isolation Forest on numeric sensor columns.
- Maintenance Plan allows local CSV status updates.
- Reports & Insights exports PDF, Excel and PowerPoint summaries.

## Machine-learning evaluation
The training route compares available suitable classifiers and reports accuracy, precision, recall, F1, ROC-AUC and a confusion matrix. Time-series records use a chronological holdout. Repeated machines use a machine-group-aware holdout when no reliable timestamp is available. Feature engineering excludes machine identifiers, timestamps and detected target fields to reduce leakage.

## Health, anomalies and limitations
The current health score is a transparent binary proxy based on whether any failure label exists for a machine, not a physical degradation model. Engineering limits are not invented. Isolation Forest flags unusual multivariate patterns; an anomaly is not proof of failure. Remaining useful life is not estimated because the bundled dataset does not establish degradation trajectories and failure endpoints adequate for RUL.

## GitHub
Create a repository, then:
```bash
git init
git add .
git commit -m "Initial predictive maintenance application"
git branch -M main
git remote add origin https://github.com/YOUR-USER/YOUR-REPO.git
git push -u origin main
```
Review `.gitignore` before pushing. Never commit private datasets, uploads, secrets, virtual environments or trained model binaries.

## Vercel demo mode
The included Vercel entry point serves the same pages against the bundled sample dataset. Serverless instances are ephemeral: uploaded files, in-memory data, generated local files and maintenance CSV updates are not guaranteed to persist. Full upload workflows, large data processing and model training should be run locally. Free Hobby execution and request limits apply; no unlimited execution is promised. See [DEPLOYMENT.md](DEPLOYMENT.md).

## Screenshots
No screenshots are currently included in the repository. Capture the dashboard locally if visual documentation is needed.
