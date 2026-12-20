# Operations

The site is meant to run without supervision. Upstream outages (NESO) fix themselves and never
alert. You only hear from it when you must act.

## What runs where

| What | Where | When |
|---|---|---|
| Website + API routes (`web/`) | Vercel, deploys on every push to `main` | always |
| Forecast logger, primary: `POST /api/cron/log-forecast?wait=1` | cron-job.org calls Vercel | every 30 min |
| Forecast logger, backup: `python -m jobs.forecast_logger` | GitHub Actions "Forecast logger" | :17 and :47; skips if the primary logged in the last 20 min |
| Health check: `GET /api/health/forecast` | cron-job.org calls Vercel | every 3 hours |
| Python API (`api/`) | Render (free; sleeps when idle) | on request |
| Database | Neon Postgres, `main` branch = production | always |
| Dependency updates | Dependabot: grouped PRs, monthly, never auto-merged | 1st of the month |

Carbon data: the NESO Carbon Intensity API, falling back to the NESO Data Portal when it fails.
If both fail, nothing is written and the next run retries. Prices (landing page, calculator):
Octopus, with no dependence on NESO.

## What alerts mean

| You get | Means | Do |
|---|---|---|
| cron-job.org: **health check failed** | No fresh carbon forecast for 24 h (503 `stale`), or the database can't be queried (503 `unavailable`). | Open the URL. `stale` with NESO down (check api.carbonintensity.org.uk): nothing to do, it recovers by itself and you get a "succeeded" email. `stale` with NESO up: check the logger job (below) and the Vercel logs (`log-forecast` lines). `unavailable`: check Neon, then the Vercel env vars. |
| cron-job.org: **logger job failed / disabled** | Our fault, never NESO: 401 (CRON_SECRET mismatch), 503 (env vars missing), 500 (code or database), or a run over 30 s (timeout). | Fix the cause, then re-enable the job (task 1). |
| GitHub: **"Forecast logger" run failed** | Our fault (code, database, missing secret). A NESO outage is a green run with a yellow warning. | Read the failed step's log. |
| GitHub: **Dependabot PR** | Monthly grouped updates. | Merge if CI is green. For `*-major` PRs, read the changelogs first. |

Health states: `ok` (under 75 min old) and `degraded` (75 min to 24 h, usually NESO down) both
return 200. The response's `source` says whether the newest data came from `neso` or `neso-portal`.

## The three things you might need to do

**1. Re-enable the cron job.** cron-job.org → Cronjobs → the logger job → enable → Save. Settings:
POST `https://carbon-aware-ml-scheduler.vercel.app/api/cron/log-forecast?wait=1`, header
`Authorization: Bearer <CRON_SECRET>`, every 30 min, default 30 s timeout, notify only when the
job is disabled. The next run should be 200 with `logged`, `skipped` or `upstream_unavailable`.

Keep `?wait=1`. Without it the route answers 202 and logs after the response (Next `after()`).
The last time we ran that way (Sat 19 Dec, 19:34) logging silently stopped on Vercel. With
`?wait=1` the run finishes before the response. While NESO is failing a run takes at most about
18 s, inside the 30 s timeout.

**Open check, before ever dropping `?wait=1`:** when NESO is back, call the route once without
`?wait=1` (expect 202). Then in Vercel → Logs, filter `log-forecast` and confirm that call is
followed by `log-forecast done status=logged`. Until that is proven, `?wait=1` stays.

**2. Run database migrations.** Only when a release note or Claude says "migration pending".
Nothing migrates automatically. GitHub → Actions → **Migrate production** → Run workflow → type
`migrate` → Run. The last step must end in `(head)`. Safe to re-run.

**3. Redeploy after changing environment variables.** Vercel only reads env vars at deploy time.
Vercel → project → Settings → Environment Variables → edit → Deployments → latest → ⋯ →
Redeploy. If you changed `CRON_SECRET`, update the logger job's `Authorization` header on
cron-job.org to `Bearer <new secret>`. If you changed `DATABASE_URL`, also update the GitHub
secret `DATABASE_URL` and the Render env var (Render redeploys when you save).
