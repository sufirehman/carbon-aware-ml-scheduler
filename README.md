# CAML-TC: run your GPUs on the cheapest power

[![PyPI](https://img.shields.io/pypi/v/caml-tc)](https://pypi.org/project/caml-tc)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.9+-blue?logo=python)](https://pypi.org/project/caml-tc)
[![Live app](https://img.shields.io/badge/Live%20app-carbon--aware--ml--scheduler.vercel.app-15803d)](https://carbon-aware-ml-scheduler.vercel.app)
![IEEE EEEIC 2026](https://img.shields.io/badge/IEEE%20EEEIC-2026-blue)

CAML-TC cuts the electricity bill of people who run their own GPUs on a UK time-of-use tariff
such as Octopus Agile. It measures what a job really costs, then shifts, pauses and power-limits
work into the cheapest hours before your deadline. Cost first; carbon saved is shown too.

It is for home AI rigs, small teams with their own GPU servers, and GPU marketplace hosts. It is
not for cloud GPUs (the hourly price is flat) or fixed-rate tariffs, where there is nothing to
shift. On those it can only measure.

- **[Live app](https://carbon-aware-ml-scheduler.vercel.app)**
- **[GPU cost calculator](https://carbon-aware-ml-scheduler.vercel.app/calculator):** price a job
  against live Agile half-hourly prices, starting now vs the cheapest window before your deadline.
- **[Join the beta](https://carbon-aware-ml-scheduler.vercel.app/beta)** for the on-machine agent.

Savings are always measured against running the job now, never against the worst window.

## What's live today

| Page | What it does |
|---|---|
| [Calculator](https://carbon-aware-ml-scheduler.vercel.app/calculator) | GPU job cost on Octopus Agile (14 regions): start now vs cheapest window, 30-day price history, power-limit what-if |
| [Grid](https://carbon-aware-ml-scheduler.vercel.app/grid) | 48h carbon forecast for GB, its 14 regions or a postcode, plus generation mix, clean-hours heatmap and prices |
| [Plan a job](https://carbon-aware-ml-scheduler.vercel.app/plan) | Run now vs best window vs a split plan that pauses and resumes before the deadline |
| [Beta](https://carbon-aware-ml-scheduler.vercel.app/beta) | Waitlist for the agent |

The carbon signal is **average** carbon intensity from NESO, not marginal intensity.

## What CAML-TC adds

Carbon-aware scheduling isn't new. The Green Software Foundation's
[Carbon Aware SDK](https://github.com/Green-Software-Foundation/carbon-aware-sdk) is an open
API over several carbon data providers. CAML-TC is narrower and adds:

- **UK regional forecasts:** NESO's 48h forecast for the 14 DNO regions or an outward postcode,
  with an uncertainty band estimated from NESO's past forecast error.
- **Real prices:** Octopus Agile half-hourly rates per region, so plans are priced in £, not
  just CO₂.
- **Split plans:** an interruptible job can run in several chunks that pause and resume (with a
  resume overhead), always finishing before its deadline.

## Python library

```bash
pip install caml-tc
```

```python
from camltc import CarbonScheduler

result = CarbonScheduler(duration_minutes=90, urgency="low").recommend()
print(result.best_window)        # e.g. "03:00 — 04:30 UTC"
print(result.carbon_saving_pct)  # vs running now
```

`plan_job` (split plans, £ and CO₂) is on `main` and not yet released to PyPI:

```bash
pip install "caml-tc @ git+https://github.com/sufirehman/carbon-aware-ml-scheduler"
```

```python
from datetime import datetime, timedelta, timezone
import camltc

due = datetime.now(timezone.utc) + timedelta(hours=36)
plan = camltc.plan_job(compute_hours=14, gpu="a100", gpu_count=4, interruptible=True,
                       deadline=due, region_id=12, objective="cost")  # 12 = South England

best = plan["options"][plan["recommended"]]
print(best["segments"])            # when to run and when to pause (never past the deadline)
print(best["savings_vs_run_now"])  # £ and kgCO2e, always against starting now
```

Energy is estimated from GPU rated power plus host overhead (`host_watts`, default 150 W per
machine). Cost uses Agile prices where published. Measured GPU power comes with the agent.

## How it works

```
NESO Carbon Intensity API ──┐ (fallback: NESO Data Portal)
Octopus Agile prices ───────┤
                            ↓
  cron-job.org, every 30 min ──→ POST /api/cron/log-forecast?wait=1   (Next.js on Vercel)
  GitHub Actions logger (backup)       │
                                       ↓
                               Neon Postgres: forecast_log, generation_mix, hardware, waitlist
                                       │
              ┌────────────────────────┴───────────────────────┐
              ↓                                                ↓
  Next.js web app (Vercel)                         FastAPI service (Render)
  calculator, grid, beta, /api/health/forecast    /grid, /prices, /hardware, POST /plan
                                                   (planner used by "Plan a job")
```

- **Data:** NESO Carbon Intensity API for carbon. When it fails, the NESO Data Portal. If both
  fail, nothing is written and the next run retries. Octopus Agile for prices. The calculator
  and landing page use only Octopus and the hardware table, never NESO.
- **Scheduling:** cron-job.org calls `/api/cron/log-forecast?wait=1` every 30 minutes. The
  GitHub Actions "Forecast logger" is the backup and skips if the primary logged in the last 20
  minutes.
- **Monitoring:** `GET /api/health/forecast` returns 200 while there is a fresh forecast (`ok`
  under 75 minutes old, `degraded` up to 24 hours, usually during a NESO outage). It returns 503
  only after 24 hours without one, or when the database can't be queried. What runs where, what
  alerts mean and the manual tasks: [docs/OPERATIONS.md](docs/OPERATIONS.md).

## Tech stack

Next.js (TypeScript, Tailwind, shadcn/ui, ECharts) on Vercel · FastAPI + SQLAlchemy + Alembic on
Render · Neon Postgres · Python 3.9+ package (pandas, NumPy) · NESO Carbon Intensity API and NESO
Data Portal · Octopus Agile API.

## Repository layout

```text
camltc/            pip package: NESO + Octopus providers, grid analytics, planner, hardware library
api/               FastAPI service, SQLAlchemy models, Alembic migrations
web/               Next.js app: landing, calculator, beta, grid, plan a job, API routes
jobs/              forecast logger (backup) and history backfill
legacy_streamlit/  the original Streamlit research demo
tests/             pytest for camltc/ and api/
docs/              product spec (PRODUCT_SPEC_V2.md), operations, design
```

Local development:

```bash
pip install -e ".[dev,api]"
cp .env.example .env                    # DATABASE_URL = your Neon dev branch
alembic -c api/alembic.ini upgrade head
uvicorn api.main:app --reload           # http://localhost:8000/docs
python -m jobs.forecast_logger          # log one forecast
python -m jobs.backfill --weeks 8       # NESO history for the heatmap and band
cd web && npm install && npm run dev    # needs web/.env.local with DATABASE_URL
```

Tests: `pytest` and `ruff check .` for Python, and `npm run typecheck && npm test && npm run build`
in `web/`. Production migrations run only through the manual "Migrate production" workflow.

## Roadmap

From [docs/PRODUCT_SPEC_V2.md](docs/PRODUCT_SPEC_V2.md). Each phase starts when the previous
one passes its test.

| Phase | Build | Done when |
|---|---|---|
| V. Validation (now) | Landing page, GPU cost calculator, beta waitlist | 3-week test: sign-ups and people who'd pay |
| A. Agent: measure | `camltc agent`: real GPU power (NVML), per-machine dashboard, £ and CO₂ per hour, dry-run advice | 5 beta testers see their real costs |
| B. Agent: act | `camltc run` with deadlines, pause/resume callbacks, price-based power limits, idle detector | Monthly reports show £ saved vs running immediately |
| C. Paid launch | Accounts, payments, alerts, monthly email report | First paying customers |

## Research

CAML-TC grew out of peer-reviewed research on carbon-aware scheduling for machine learning,
accepted at **IEEE EEEIC 2026**. In the paper's offline experiments on real UK grid data
(CodeCarbon, NESO average intensity), a heuristic scheduler cut emissions by about 28% and a
risk-aware Q-learning scheduler by 28–34% against running immediately. The RL agent is a research
strategy that searches the current forecast. It is not a model trained on unseen days.

```bibtex
@inproceedings{rehman2026camltc,
  title     = {Adaptive Carbon-Aware Machine Learning Training under Uncertainty:
               A Unified Scheduling Framework},
  author    = {Rehman, Sufiyan Ul},
  booktitle = {2026 IEEE International Conference on Environment and
               Electrical Engineering (EEEIC)},
  year      = {2026},
  publisher = {IEEE}
}
```

## Author

Sufiyan Ul Rehman, AI researcher and computing lecturer at universities in London.
[Live app](https://carbon-aware-ml-scheduler.vercel.app) · [PyPI](https://pypi.org/project/caml-tc)

## License

MIT © 2026 Sufiyan Ul Rehman. See [LICENSE](LICENSE).
