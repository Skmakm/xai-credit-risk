# Deployment guide

Everything below is one-time setup. After it, `git push` to `main` is the whole release process:

```
push → CI (lint, types, tests, image build + container smoke test)
     → GHCR images (:latest, :<sha>)
     → Render deploys the API (only if CI passed)
     → Hugging Face Space rebuilds the demo (only if CI passed)
```

You need: a GitHub account (already set up), a free [Render](https://render.com) account and a free [Hugging Face](https://huggingface.co) account. Docker on your laptop is **optional**, because every image is built in CI and on the hosting platforms.

---

## 1. Merge to `main` and check CI

CI must be green first, because Render waits for checks to pass. On GitHub, open **Actions → CI** and confirm every job passes, including `build`, which boots the real containers.

## 2. API on Render (free)

1. Sign up at render.com with **"Sign in with GitHub"**.
2. Dashboard → **New → Blueprint** → choose the `xai-credit-risk` repo. Render reads `render.yaml` and proposes one web service, `xai-credit-risk-api`.
3. Click **Apply**. The first build takes about 5–8 minutes.
4. When it shows **Live**, open `https://<service-name>.onrender.com/docs`.
5. Verify from your terminal:
   ```bash
   make smoke URL=https://<service-name>.onrender.com
   ```
6. Paste the URL into the **Live** table at the top of `README.md`.

Notes:
- **Free instances sleep after ~15 min idle**, and the first request then takes about 60 s. Open the link a minute before an interview.
- **To require an API key**, go to Render → service → Environment, add `API_KEY=<random string>`, and send it as the `X-API-Key` header. Leave it unset if you want interviewers to use Swagger directly.
- **Rollback:** Render → service → Events → pick an earlier deploy → **Rollback**.

## 3. Demo on Hugging Face Spaces (free)

1. Hugging Face → Settings → **Access Tokens** → create a token with **Write** permission.
2. GitHub repo → Settings → **Secrets and variables → Actions**:
   - **Secrets** tab: `HF_TOKEN` = the token
   - **Variables** tab: `HF_SPACE_ID` = `<your-hf-username>/xai-credit-risk`
3. GitHub → Actions → **Deploy demo to Hugging Face Spaces** → **Run workflow**. The workflow creates the Space if it doesn't exist and uploads the app.
4. The Space builds for about 5 minutes. Then open `https://huggingface.co/spaces/<your-hf-username>/xai-credit-risk`.
5. Paste the URL into the README **Live** table.

From then on, the Space redeploys automatically whenever CI succeeds on `main`.

## 4. Container images (GHCR)

These are published automatically by the `publish` job on every push to `main`:

```bash
docker run -p 8000:8000 ghcr.io/skmakm/xai-credit-risk-api:latest
```

The first time, GitHub makes the package private. To let anyone pull it, go to GitHub → your profile → **Packages** → `xai-credit-risk-api` → Package settings → **Change visibility → Public**.

## 5. Retraining and releasing a new model

```bash
make train-serving        # rewrites artifacts/ + MODEL_CARD.md
make test                 # includes the contract test on the new bundle
git add artifacts MODEL_CARD.md && git commit -m "model: retrain serving bundle"
git push                  # CI → Render + HF redeploy with the new model
```

The `model_version` (`lightgbm-calibrated-<train-data-hash>`) changes only when the training data changes. `/v1/model-info` always reports what is live.

## Troubleshooting

| Symptom | Fix |
|:---|:---|
| Render build OK but deploy fails health check | Check the logs for `model_loaded`. The startup self-test fails if the bundle is missing or corrupt. |
| `Can't get attribute 'ServingBundle' on <module '__main__'>` | The bundle was saved by a script run directly. Use `make train-serving` (`python -m src.train_serving`). |
| `libgomp.so.1: cannot open shared object file` | The base image is missing `libgomp1`. It is installed in the provided Dockerfiles. |
| HF Space stuck on "Building" | Space → **Logs** tab; usually a pip install error. Re-run the workflow after fixing it. |
| Render never deploys after a push | `autoDeployTrigger: checksPass` waits for a green CI run on `main`. Check GitHub Actions. |
