# Deployment guide

## Local deployment (recommended for full functionality)
1. Use Python 3.12 (the recommended runtime; Python 3.10+ is declared).
2. Open this folder in VS Code.
3. Install `uv` and run `uv sync --active --no-dev --link-mode hardlink --locked --no-editable`.
4. Start local development with `uv run --no-sync python app.py` and open http://127.0.0.1:5000.

## GitHub setup
1. Create an empty GitHub repository.
2. In the project terminal run `git init`, `git add .`, `git commit -m "Initial project"`.
3. Add your repository as `origin` and push the `main` branch.
4. Confirm `.gitignore` excludes uploads, processed files, secrets, caches and environments.

## Vercel Hobby deployment
1. Push the project to GitHub.
2. Sign in to Vercel and choose **Add New → Project**.
3. Import the GitHub repository.
4. Keep the repository root as the project root. The included `vercel.json` routes requests to `api/index.py`, which exports the Flask app for Vercel's Python builder. The `requirements.txt` file is a pip-compatible export of the locked runtime dependencies. `.vercelignore` excludes tests, local caches, generated uploads/models/reports and documentation while retaining the templates, static UI assets and bundled demo dataset.
5. Select Python 3.12 in the deployment settings and set a strong `SECRET_KEY` environment variable.
6. Deploy. No API keys or paid external services are required.
7. Open the generated deployment URL and verify all ten navigation pages and report downloads.

The project uses the CPU-only `xgboost-cpu` distribution, which provides the
usual `xgboost` Python API without pulling in the 336 MB Linux NVIDIA NCCL
wheel. Regenerate the committed resolver and Vercel pip export together after
dependency changes:

```bash
uv lock
uv export --locked --format requirements.txt --no-hashes --no-dev --no-emit-project --no-annotate --output-file requirements.txt
```

## Free-plan and serverless limitations
Vercel functions are stateless/ephemeral. Do not rely on uploaded datasets, model files, generated reports, local CSV maintenance changes or in-memory objects surviving another invocation. The deployed app is a lightweight demonstration using the bundled synthetic sample. Full dataset upload, large Pandas operations, training, and durable maintenance records belong in local mode. Request size, execution duration, memory and build limits apply on the Hobby plan and can change; check Vercel's current plan documentation before deployment. This project does not promise unlimited free execution.

## Troubleshooting
- **Build/import error:** use Python 3.12 and synchronize dependencies from the committed `uv.lock`.
- **Missing template/static file:** deploy from the project root; do not move `templates/` or `static/` outside it.
- **Upload fails:** check the 12 MB app limit and Vercel request limits; use local mode for full datasets.
- **PDF/Excel/PowerPoint export fails:** test locally first and check function execution/memory limits on Vercel.
- **Maintenance update disappears:** expected in serverless mode; local CSV persistence is only for local development.
- **Cold start/timeout:** avoid large uploads or model training on Vercel; use the local application.

## Complete workload deployment assessment

The existing Vercel deployment can serve the UI and small synthetic-data demonstrations, but it is not a reliable durable backend for the complete workload:

- Upload files, cleaned datasets, joblib models, maintenance CSV files and alert history use local `/tmp` or repository filesystem paths. Serverless filesystem state is ephemeral.
- Flask sessions do not provide durable uploaded dataset storage across instances or cold starts.
- CSV/Excel parsing, scikit-learn/XGBoost training, Plotly chart rendering and PPTX generation may exceed serverless request duration or memory limits on large datasets.
- Model training and large report generation may exceed serverless request duration or memory limits.

Plotly charts in the browser render as interactive HTML. PDF charts are drawn by
ReportLab, and PowerPoint charts use native editable Office chart objects; neither
path uses Kaleido or requires Chrome/Chromium.

For production, deploy the Flask/Python workload as a persistent external backend, such as a container service or VM, and keep Vercel as the web frontend or reverse-proxy host. Recommended architecture:

1. Use object storage or a database for original/processed datasets.
2. Store model pipelines and metadata in object storage or a model registry.
3. Store alert history and maintenance records in a database.
4. Use signed upload/download URLs or a backend upload endpoint.
5. Run training and PPTX generation as background jobs with status polling.
6. Configure CORS and a stable API base URL.
7. Set `SECRET_KEY` and other secrets through environment variables.
8. Mount persistent storage or use managed storage for temporary chart/PPTX files.
