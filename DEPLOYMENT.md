# Deployment guide

## Local deployment (recommended for full functionality)
1. Install Python 3.10 or newer.
2. Open this folder in VS Code.
3. Create and activate a virtual environment.
4. Run `pip install -r requirements.txt`.
5. Run `python app.py` and open http://127.0.0.1:5000.

## GitHub setup
1. Create an empty GitHub repository.
2. In the project terminal run `git init`, `git add .`, `git commit -m "Initial project"`.
3. Add your repository as `origin` and push the `main` branch.
4. Confirm `.gitignore` excludes uploads, processed files, secrets, caches and environments.

## Vercel Hobby deployment
1. Push the project to GitHub.
2. Sign in to Vercel and choose **Add New → Project**.
3. Import the GitHub repository.
4. Keep the repository root as the project root. The included `vercel.json` routes requests to `api/index.py` using Vercel's Python builder.
5. Deploy. No API keys or paid external services are required.
6. Open the generated deployment URL and verify all seven navigation pages and report downloads.

## Free-plan and serverless limitations
Vercel functions are stateless/ephemeral. Do not rely on uploaded datasets, model files, generated reports, local CSV maintenance changes or in-memory objects surviving another invocation. The deployed app is a lightweight demonstration using the bundled synthetic sample. Full dataset upload, large Pandas operations, training, and durable maintenance records belong in local mode. Request size, execution duration, memory and build limits apply on the Hobby plan and can change; check Vercel's current plan documentation before deployment. This project does not promise unlimited free execution.

## Troubleshooting
- **Build/import error:** check Python version and install `requirements.txt` in a clean environment.
- **Missing template/static file:** deploy from the project root; do not move `templates/` or `static/` outside it.
- **Upload fails:** check the 12 MB app limit and Vercel request limits; use local mode for full datasets.
- **PDF/Excel export fails:** test locally first and check function execution/memory limits on Vercel.
- **Maintenance update disappears:** expected in serverless mode; local CSV persistence is only for local development.
- **Cold start/timeout:** avoid large uploads or model training on Vercel; use the local application.
