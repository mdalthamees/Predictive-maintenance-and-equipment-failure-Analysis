# Project status

## Completed in this build

- Integrated Flask app and seven page routes/templates.
- Reference-inspired dark industrial responsive layout and sidebar.
- Synthetic manufacturing sample dataset (480 records).
- CSV/Excel parsing, common column alias detection, validation and basic cleaning log.
- Dataset summary, machine-level failure-label health proxy and evidence-led recommendations.
- Baseline ML model comparison, classification metrics and confusion matrix.
- Isolation Forest anomaly detection.
- Local CSV maintenance update workflow.
- PDF and Excel report generation.
- README, deployment guide, Vercel entry point/configuration and tests.

## Pending / not fully implemented

- Uploaded dataset state is not shared across all analytics/ML pages; ML currently trains on the bundled sample.
- Excel worksheet selection UI and manual column mapping UI need further work.
- Full Plotly chart suite (sensor trends, correlation heatmap, machine-wise comparisons) and result-specific exports are not implemented.
- Maintenance recommendation persistence/editing is local CSV only; no durable Vercel storage.
- Model-group-aware and chronological validation need dataset-specific workflow selection.
- Advanced anomaly methods (Z-score, IQR, rolling thresholds, LOF) are not yet exposed.
- Optional user-configured downtime/cost assumptions and RUL are not implemented.

## Verification

Automated tests are included. Run `pytest -q` locally to execute them. Do not interpret demo metrics as production model performance.

## Known limitations

- No database and no custom JavaScript by design.
- Vercel is demo mode only; serverless local filesystem is ephemeral.
- Health score is a failure-label proxy, not a condition/degradation score.
- Dashboard charts include illustrative CSS visual elements and are not all derived time-series plots.
- No real-time sensor connection or manufacturer-specific thresholds.

## Next steps

1. Connect uploaded processed dataset to every analytics and ML route in local mode.
2. Add manual column mapping and Excel sheet selection.
3. Add Plotly charts generated from processed data.
4. Add time/group-aware model validation and model artifact lifecycle for local use.
5. Expand anomaly methods and downloadable per-module exports.
6. Run full end-to-end tests with representative AI4I and time-series datasets.
