# CAML-TC product spec v1

Dec 11, 2026 · @Sufiyan Ul Rehman

## Product summary

CAML-TC becomes a carbon-aware control plane for ML compute. It tells a team when and where to run GPU work, runs that work to plan, and keeps an auditable record of the energy, carbon and cost of every job.

Today it is a one-shot recommender: enter a duration, get a window. The product version covers the whole loop:

1. **See**: live and forecast grid carbon (and price) for the user's region, with honest uncertainty.
2. **Plan**: describe a job once (GPUs, hours, deadline, can it pause) and get a plan with expected carbon, cost and confidence.
3. **Run**: the plan executes itself through a callback, CLI, Slurm or cloud hook. It pauses, resumes, throttles or shifts as the grid changes.
4. **Account**: every job lands in a ledger with measured energy, gCO₂, £ and savings against "run now".
5. **Improve**: budgets, policies, alerts and weekly insights move the team's whole workload, not one job.

Why someone would use it over what exists:

| Existing tool | What it does | What it does not do |
| --- | --- | --- |
| CodeCarbon | Measures emissions after a run | Doesn't decide when to run or change the run |
| WattTime / Electricity Maps | Sell grid carbon data | No job planning, no ML integration |
| Cloud carbon dashboards | Monthly totals after the fact | No control over individual training jobs |
| **CAML-TC** | Plans, runs and accounts for ML jobs against the grid | (UK first; other grids later) |

The one-line pitch: **"Run the same training for less carbon and less money, with a report to prove it."** Cost matters here. UK half-hourly electricity prices often track carbon, and many buyers will act on £ before CO₂.

Adrian Friday's feedback (pause/resume for long jobs, whole-run confidence) is covered in the deep dive below, as one part of the Run and Plan modules.

## Who it's for

Build for the first two users now. The others shape the paid tiers later.

| User | Setup | What they need done | What makes them come back |
| --- | --- | --- | --- |
| PhD student / researcher | 1–4 GPUs, a workstation or a uni server | "Start my 12h run whenever it's cleanest, before Thursday" | One-line callback; a carbon line for the thesis or paper |
| Small ML team / startup | Cloud or a few on-prem GPU boxes | Cut the power bill and carbon without babysitting jobs | £ saved per month; Slack alerts; team ledger |
| University HPC / research group lead | Slurm cluster, many users | Shift deferrable jobs; report carbon per project and grant | Slurm integration; per-project budgets; exportable reports |
| Sustainability / ESG lead | No GPUs themselves | Numbers they can put in a report | Monthly carbon statement with clear method notes |
| Teacher / student | Laptop, Colab | Understand carbon-aware computing | Free Grid page, Lab, Docs (doubles as your teaching material) |

Design rule that follows: the researcher must get value in under 5 minutes with no account. Everything that needs an account (ledger, team, alerts) comes after they've seen a plan for their own job.

## Product modules

Six modules. **v1** marks what ships in the first real release; everything else is later.

### 1. Grid Intelligence

- **v1** Live intensity, 48h forecast with an uncertainty band, generation mix, for national + 14 GB regions or a postcode.
- **v1** "Best times this week": the cleanest 1h/4h/8h/12h blocks, ranked.
- **v1** Clean-hours heatmap: hour of day × day of week over the last 8 weeks, so users learn their grid's pattern.
- **v1** Price layer: half-hourly UK tariff prices (Octopus Agile publishes these through a free public API) shown alongside carbon.
- Later: your own forecast model on top of NESO's, shipped only if backtests show it beats their forecast. This is a research contribution in its own right.
- Later: marginal signal (WattTime) and non-UK grids (Electricity Maps) behind the same provider layer.

### 2. Planner

- **v1** Job spec form: GPU model and count (from a hardware library), hours, deadline, pausable or not, region.
- **v1** Plan modes: single window, split segments (pausable jobs), or run now. Every plan shows carbon, £, delay and confidence side by side.
- **v1** Objective slider: carbon ↔ cost ↔ speed. The plan updates live.
- **v1** "What if" comparison: run now vs best window vs split vs a deadline one day later.
- Later: "where to run": compare sites or cloud regions the user registers, not just times.

### 3. Run Control

- **v1** Callbacks for PyTorch Lightning, Hugging Face Trainer and Keras; a plain-PyTorch context manager; `camltc run -- python train.py` for anything else.
- **v1** Pause/resume through checkpoints, re-planning every 30 min (deep dive below).
- **v1** Carbon-aware power capping: when the grid is dirty but the deadline is close, lower the GPU power limit (`nvidia-smi -pl`) instead of pausing. GPUs often lose less speed than power when capped, so energy per epoch can fall. Measure this in the Lab before claiming numbers.
- Later: Slurm (`--begin` times plus a submit filter), Kubernetes, GitHub Actions, and cloud VM start/stop.

### 4. GPU & energy

- **v1** Hardware library with vendor power ratings (e.g. H100 SXM 700 W, A100 SXM 400 W, RTX 4090 450 W, T4 70 W), editable per user.
- **v1** Measured power through NVML (or CodeCarbon) when the agent runs on the GPU box. Estimates are always labelled as estimates.
- **v1** Idle-GPU detector: allocated but near 0% utilisation for N minutes → alert, with the energy wasted.
- Later: efficiency hints from utilisation traces (low utilisation → data-loader bottleneck; mixed precision not on).

### 5. Ledger & reporting

- **v1** Job ledger: every run with intensity trace, pause points, kWh, gCO₂e, £, savings vs run-now.
- **v1** Import a CodeCarbon `emissions.csv`: "here's what these past runs would have emitted with CAML-TC". This is the best onboarding hook because it shows value from data people already have.
- **v1** Reports: per job, project and month, as PDF/CSV, with a methods appendix (data source, average vs marginal, estimate vs measured).
- **v1** Paper snippet: a ready-made sentence and table for the compute and carbon section of a paper.
- Later: Software Carbon Intensity (SCI) score from the Green Software Foundation, and embodied-carbon estimates per GPU.

### 6. Team & automation

- Later (Team tier): workspaces, roles, per-project carbon budgets.
- Later: policies such as "jobs tagged low-priority only run under 100 g" or "auto-defer anything that can pause".
- **v1** (single user) Alerts by email or Slack: "clean window starts in 30 min", "your job paused/resumed", "weekly summary".
- **v1** Green-hours calendar feed (.ics) so clean windows show up in Outlook or Google Calendar.
- Later: REST API, API keys and webhooks so other tools can ask "when should I run this?"

## Interface

The product moves off Streamlit to a proper web app: a Next.js frontend, a FastAPI backend that imports the `camltc` package, and Postgres. Everything stays on free tiers until there are paying users. The new look is light: white and pale-grey surfaces, IBM Plex Sans with IBM Plex Mono for numbers, and a deep green accent (#15803d). The approved mockups are in the "CAML-TC product redesign" canvas. The Streamlit app stays live until the new app matches it, so existing links keep working.

### Key screens

| Screen | What the user sees | Main action |
| --- | --- | --- |
| Landing (public) | Big live number: "GB grid now: 142 g. Cleanest in next 24h: 61 g at 03:30"; 3-step how-it-works; code snippet; "upload your CodeCarbon CSV" card | Plan a job |
| Home (command centre) | This month: kWh, kgCO₂e, £, saved vs run-now; active jobs with state chips (Waiting, Running, Paused, Done); countdown to next clean window; 48h strip | Open a job / new job |
| Plan a job | Form on the left; on the right, the plan drawn over the intensity curve (run segments shaded, pauses marked); confidence card; run-now vs best vs split comparison | Copy code or Start |
| Job detail | Intensity trace with pause/resume markers, power trace, event log, totals | Download report |
| Grid | Regional forecast + band, generation mix, clean-hours heatmap, price overlay | Set alert |
| Ledger & Reports | Filterable job table, monthly totals, export | Export PDF/CSV |
| Lab | Strategy backtests (run-now, window, DP, RL, power cap) | Run backtest |
| Settings | Region, hardware library, alert channels, integrations, objective defaults | Save |
| Docs / Pricing | Install, integrations, method and limits; tier table + waitlist | Join waitlist |

### Design rules

- Tokens in one place: page #f8fafc, card #ffffff, border #e6e8ec, text #0b1220, secondary text #4b5563, accent #15803d (tint #f0fdf4), forecast blue #1d4ed8, warning #92400e on #fffbeb, danger #b91c1c; IBM Plex Sans for text, IBM Plex Mono for every number.
- One primary button per screen. Everything else is secondary.
- Every number says where it comes from (tooltip or small caption): live, forecast, cached, estimated or measured.
- Empty states show a sample job with a "sample data" label, never a blank panel.
- Status colours mean one thing each across the app: green = clean/running, amber = waiting/paused, red = dirty/missed deadline.

### Stack and free hosting

| Layer | Choice | Why | Free hosting and its catch |
| --- | --- | --- | --- |
| Frontend | Next.js (App Router) + TypeScript + Tailwind + shadcn/ui; Apache ECharts for charts | Full control of layout and interaction; ECharts handles uncertainty bands, heatmaps and long time series | Vercel Hobby, for personal non-commercial use only. Move to Vercel Pro or another host before charging anyone |
| API | FastAPI (Python) | Imports `camltc` directly, so planner and confidence code are written once | Render free web service: sleeps after 15 min idle, wakes in about a minute, and its local disk is wiped on restart (so no SQLite) |
| Database | Postgres on Neon | Ledger, forecast log, hardware library, users later | Neon Free: 1 GB storage per project, plenty for forecast logs and a ledger |
| Scheduled work | GitHub Actions cron | Forecast logger every 30 min, nightly backtests, writes a cached grid snapshot | Free for public repos |
| Run agent | The `camltc` pip package on the user's GPU machine | Pause/resume and power capping happen locally, next to the GPU | Runs on the user's hardware, so a sleeping API never interrupts a job |
| Auth + payments | Added in the paid phase | Not needed for v1 | — |

Cold starts are the main free-tier risk. The landing and Grid pages read the snapshot JSON that the GitHub Action writes every 30 minutes, so a first visit loads instantly even while the API is still waking. Only planning and the ledger call the API.

### Code layout (monorepo)

```text
camltc/                      # pip package: providers, planner, confidence, controller, integrations, CLI
api/                         # FastAPI
  main.py
  routers/ grid.py plan.py jobs.py reports.py
  db.py models.py            # SQLAlchemy + Alembic migrations, Neon Postgres
web/                         # Next.js
  app/(marketing)/page.tsx pricing/ docs/
  app/(app)/home/ plan/ jobs/[id]/ grid/ ledger/ lab/ settings/
  components/ui/             # shadcn/ui, design tokens
  components/charts/         # IntensityChart, PlanTimeline, ConfidenceCard, CleanHoursHeatmap
  lib/api.ts                 # typed client generated from FastAPI's OpenAPI schema
jobs/                        # forecast_logger.py, backtest.py, snapshot.py
.github/workflows/           # logger.yml (every 30 min), ci.yml (tests + lint + type-check)
.env.example                 # DATABASE_URL (Neon dev branch locally, Neon main in prod)
legacy_streamlit/            # current app, kept running until parity
```

## Fix first: correctness bugs

These go in before any new feature. Several of them inflate the savings figure, which is the first thing a reviewer or paying customer will check.

| # | File | Problem | Fix |
| --- | --- | --- | --- |
| 1 | `carbon_api.py` | `get_forecast()` calls `/intensity/date`, which returns **today's** slots (UTC midnight to midnight), not the next 24h. Late in the day there is almost nothing ahead to schedule into | Use `/intensity/{now}/fw48h` (national) or `/regional/intensity/{now}/fw48h/regionid/{id}` |
| 2 | `carbon_api.py`, `scheduler.py` | Past slots are not dropped. `hours_ahead` goes negative, so the urgency "penalty" becomes a bonus and the scheduler can recommend a window that has already passed | Keep only slots with `to > now`; clip delay at 0 |
| 3 | `__init__.py`, `overview.py` | Savings are measured against the **worst** window, but the UI and README call it "vs immediate execution" (the chart even labels the worst window "Now") | Baseline = run now. Show savings vs worst separately, if at all |
| 4 | `__init__.py` | RL path maps the chosen slot to a fixed 1h window (`rl_index + 2`), ignoring `duration_minutes` | Use the job's real slot count |
| 5 | `scheduler.py` | `int(duration/30)` rounds down (a 45-min job gets 1h of slots by luck, a 75-min job gets 1h); the loop also skips the last window | `ceil`, and `range(len - window_size + 1)` |
| 6 | `app.py`, `forecast.py` | Hard-coded figures: ticker values, the "GOOD 22:00–01:00 / OK 03:00–06:00" windows (`avg * 0.72`), "94%+ forecast accuracy", "up to 70%" (README says 28–34%, >50% best case) | Compute everything live, or remove it. One headline claim everywhere |
| 7 | `overview.py` | The "UK Region" dropdown does nothing | Wire it to the regional endpoint (14 DNO regions + postcode) |
| 8 | `overview.py`, `simulator.py` | Energy is a fixed 0.25 kW on a 1-second sleep | Hardware profiles now; measured power (NVML/CodeCarbon) in Phase 3 |
| 9 | `carbon_api.py` | No timeout, retry or cache, so one slow API call breaks a live demo | `requests` timeout + `st.cache_data(ttl=1800)` + a bundled fallback snapshot, clearly labelled "cached" |

A research note to keep in mind: `RLScheduler` trains on the same day's curve it then acts on, so it is effectively searching a known series. That is fine for a demo, but describe it that way. Phase 4 below trains on history and evaluates on unseen days.

## Deep dive: long-running jobs and whole-run confidence

The new core is three parts: a job description, a planner that can split work across slots, and a controller that follows the plan while training runs.

### 1. Job spec

A job becomes a small object instead of `duration_minutes` + `urgency`:

| Field | Example | Used for |
| --- | --- | --- |
| `compute_hours` | 14 | Total GPU time needed |
| `power_kw` | 0.35 × 4 GPUs + 0.2 host | Energy and gCO₂ per slot |
| `deadline` | Fri 18:00 | Hard limit on the plan |
| `interruptible` | true | Whether the plan may split the run |
| `min_chunk_min` | 60 | Shortest worthwhile run segment |
| `resume_overhead_min` | 8 | Checkpoint save + reload cost per pause |
| `max_intensity` | 120 gCO₂/kWh | Optional threshold for the confidence check |
| `region` | postcode or DNO region | Which forecast to use |

### 2. Planner

Non-interruptible jobs keep today's sliding-window search, with the bug fixes applied. Interruptible jobs use dynamic programming over the half-hour slots up to the deadline. It chooses which slots to run in, with a cost for every extra pause:

```latex
\min_{x \in \{0,1\}^T} \; \sum_{t} x_t \, P \, \Delta t \, \hat{c}_t \; + \; \sum_{\text{resumes}} P \, o \, \hat{c}_{t} \quad \text{s.t.} \quad \sum_t x_t \Delta t = H + n_{\text{resumes}} \, o, \; \text{segments} \ge m
```

Here x marks slots that run, P is power, ĉ is forecast intensity, H is compute hours, o is resume overhead and m is the minimum chunk. The DP state is (slot, slots done, running or not), about 96 × N × 2 states for a 48h horizon, so it solves in milliseconds. The output is a list of run segments, e.g. "01:00–06:30, 12:00–14:30, 23:30–04:00".

The RL agent stays as a research strategy in the Lab. The DP plan is the production default, because it is exact for a known forecast and easy to explain to customers.

### 3. Whole-run carbon confidence

For any plan (single window or split), report three numbers: the expected run-average intensity, its uncertainty, and the probability of staying under `max_intensity`.

```latex
\bar{c} = \frac{1}{|S|}\sum_{t \in S} \hat{c}_t, \qquad \sigma_{\text{run}} \approx \frac{1}{|S|}\sum_{t \in S} \sigma(h_t), \qquad P(\text{run avg} < \tau) = \Phi\!\left(\frac{\tau - \bar{c}}{\sigma_{\text{run}}}\right)
```

- σ(h) is forecast error by lead time h, measured from history. Start logging every forecast you fetch with its fetch time, then compare against the later `actual`. Until enough is logged, use a published error profile or a conservative default and label it as such.
- Averaging the σ values (rather than adding them in quadrature) treats errors as fully correlated across slots. That is the cautious choice, because forecast errors on a windy day move together.
- Slots beyond the 48h forecast use a seasonal fallback (same half-hour over the last 4 weeks) with its own wider spread. The UI marks that part of the run as "beyond forecast".
- UI output: "Expected 84 gCO₂/kWh (±19). 91% chance the run stays under 120. 6h of this run is beyond the forecast horizon."

This replaces the current `wt = exp(−λΔt)` confidence weight with a measured error model. The README claim should be updated to match.

### 4. Runtime controller (pause/resume)

While a job runs, the controller does this every 30 minutes (one API slot):

1. Fetch the latest forecast and re-plan the remaining compute hours.
2. If the current slot is not in the new plan, ask the training loop to checkpoint, then pause.
3. While paused, sleep until the next planned segment, then resume from the last checkpoint.
4. If the deadline would be missed, switch to "run to finish" and log the reason.
5. Write every decision (time, intensity, action, energy) to a job ledger for the dashboard and reports.

A hysteresis margin stops the plan from flapping between run and pause when two slots differ by a few grams.

Two pause modes:

- **Checkpoint and exit**: frees the GPU, needs a resumable script. This is the default for long jobs and shared clusters.
- **Suspend in place** (SIGSTOP/SIGCONT): no code changes, but the GPU stays allocated and still draws idle power. The UI should show that idle energy so savings are not overstated.

### 5. Integration surface

```python
from camltc import Job, CarbonController
from camltc.integrations.lightning import CarbonPauseCallback

job = Job(compute_hours=14, power_kw=1.6, deadline="2026-12-19T18:00Z",
          interruptible=True, resume_overhead_min=8, max_intensity=120)

controller = CarbonController(job, region="postcode:SW1")
print(controller.plan())          # segments + confidence
trainer = Trainer(callbacks=[CarbonPauseCallback(controller)])
```

Ship callbacks for PyTorch Lightning, Hugging Face `TrainerCallback` and Keras, plus a CLI wrapper for any script: `camltc run --hours 14 --deadline fri18:00 -- python train.py`.

## Pricing tiers

Keep the pip library, the Grid page and single-job planning free and open source; that is the adoption engine and the research credibility. Charge for running work for people over time: history, automation, teams and premium data. Prices below are placeholders to test, not decisions.

| Tier | Who | Includes | Indicative price |
| --- | --- | --- | --- |
| Free | Students, individual researchers | Grid, Planner, callbacks/CLI, CodeCarbon import, 30-day local ledger | £0 |
| Pro | Independent ML engineers, PhD students with GPUs | Hosted ledger, alerts, reports, measured energy, power capping, price co-optimisation | \~£9–15 / user / month |
| Team | Research groups, startups | Workspaces, budgets, policies, Slurm/K8s/cloud hooks, API + webhooks, WattTime signal | \~£49–99 / workspace / month |
| Enterprise | University HPC, companies | SSO, audit log, on-prem, custom reporting | Annual licence |

Before charging, check the data licences. The Carbon Intensity API is CC BY 4.0, so commercial use with attribution is fine. WattTime's full data needs a licence, so it stays in a paid tier and its cost is passed through. Add login and Stripe only once 5–10 people use the ledger every week.

## Roadmap

Six phases, each handed to Claude Code on its own. Every phase ends with tests passing and the deployed app working. Phases 0–3 make the real v1 product.

| Phase | Scope | Done when |
| --- | --- | --- |
| 0. Foundation | "Fix first" bugs 1–9 in `camltc`; provider layer + cache; monorepo layout; Neon schema + migrations; forecast logger + snapshot Action; FastAPI skeleton (`/grid`, `/plan`); Next.js scaffold with design tokens, nav shell and CI; both deployed | `pytest` and web type-check pass in CI; the deployed web app shows live grid data from the snapshot; `/plan` returns a correct plan |
| 1. See & Plan | Landing, Grid (regions, band, mix, heatmap, best times, price layer), Planner (job spec, hardware library, plan modes, objective slider, what-if, shareable URL). Build from approved mockups | A new visitor plans their own job in under 5 minutes with no account; Streamlit app redirects to the new one |
| 2. Run | Controller, pause/resume, confidence, callbacks (Lightning/HF/Keras/torch), `camltc run`, agent → API job events, ledger, Job detail, Home | A real training script pauses at a dirty slot, resumes from checkpoint, and appears in the web ledger with its trace |
| 3. Measure & report | NVML/CodeCarbon measured power, idle-GPU detector, power capping (Lab-tested first), CodeCarbon CSV import, PDF/CSV reports, paper snippet, email/Slack alerts, .ics feed | Monthly report exports with a methods appendix; CSV import shows a what-if for past runs |
| 4. Evidence | Lab backtests over months of logged data: run-now vs window vs DP vs RL vs power cap, on unseen days | One results table replaces the README's headline numbers; enough for a follow-up paper |
| 5. Paid | Auth, Stripe, workspaces, budgets, policies, Slurm/K8s/cloud hooks, REST API keys + webhooks, WattTime provider; move frontend off Vercel Hobby | Only after 5–10 weekly ledger users |

Starter prompt for Phase 0:

```text
Read CLAUDE.md and docs/PRODUCT_SPEC.md (sections "Fix first", "Interface", "Roadmap").
Do Phase 0 only. Do not spend any more time on the Streamlit styling.
1. Check git log and the code: list which "Fix first" bugs are already fixed and which remain.
   Fix only the remaining ones; don't redo work.
2. Restructure into the monorepo layout in the spec. Move the Streamlit app to legacy_streamlit/
   unchanged (with its fixes) so it keeps deploying.
3. camltc/providers/ (neso.py, cache.py) with timeouts and retries; camltc/ must not import Streamlit.
4. api/: FastAPI app with /health, /grid and /plan, SQLAlchemy models + Alembic migration for
   forecast_log, jobs, job_events, hardware. DATABASE_URL from .env (Neon dev branch locally,
   Neon main in prod). No Docker.
5. jobs/ + .github/workflows/logger.yml: every 30 min, log the fw48h forecast to Postgres and write
   web/public/snapshot.json. DATABASE_URL comes from the repo secret.
6. web/: Next.js + TypeScript + Tailwind + shadcn/ui, LIGHT theme. Tokens: page #f8fafc, card #ffffff,
   border #e6e8ec, text #0b1220, secondary #4b5563, accent #15803d, accent tint #f0fdf4,
   forecast #1d4ed8. IBM Plex Sans for text, IBM Plex Mono for numbers. App shell = left sidebar
   (Home, Plan a job, Jobs, Grid, Ledger & reports, Lab, Settings); marketing pages = top nav.
   Stub every page from the spec. Grid page reads snapshot.json and draws the 48h curve with ECharts.
   Match the mockup screenshots in docs/design/ for layout and spacing.
7. ci.yml: pytest, ruff, tsc, next build. Run everything locally, then commit and push.
```
