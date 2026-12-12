# 🌍 Carbon-Aware ML Training Controller — CAML-TC

[![PyPI version](https://badge.fury.io/py/caml-tc.svg)](https://badge.fury.io/py/caml-tc)
![PyPI version](https://img.shields.io/pypi/v/caml-tc)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.9+-blue?logo=python)](https://pypi.org/project/caml-tc)
[![Streamlit](https://img.shields.io/badge/Live%20App-Streamlit-red?logo=streamlit)](https://carbon-aware-ml-scheduler-ilmd5zrsv44sc6ub3vhbtu.streamlit.app/)
[![IEEE EEEIC 2026](https://img.shields.io/badge/IEEE%20EEEIC-2026%20%7C%20Q1-blue)](https://ieeexplore.ieee.org)
[![Green AI](https://img.shields.io/badge/AI-Carbon%20Aware-success)](https://github.com/sufirehman/carbon-aware-ml-scheduler)
[![Status](https://img.shields.io/badge/Status-Active%20Research-brightgreen)](https://github.com/sufirehman/carbon-aware-ml-scheduler)

---

## ⚡ Executive Summary

A **reinforcement learning–driven carbon-aware scheduling system** that dynamically optimises machine learning workloads using real-time and forecasted UK electricity grid carbon intensity.

> 📄 **Peer-reviewed research** — Accepted at **IEEE EEEIC 2026** (Q1, Scopus-indexed, Web of Science)  
> 🔗 **[Try the live app](https://carbon-aware-ml-scheduler-ilmd5zrsv44sc6ub3vhbtu.streamlit.app/)** — uses live UK National Grid data, no login required  
> 📦 **`pip install caml-tc`** — use as a Python library in your own ML pipeline

The system integrates:

- 🔮 **Carbon forecasting** with uncertainty-aware confidence weighting
- 🧠 **Heuristic optimisation** with multi-window holistic scoring
- 🤖 **Risk-aware reinforcement learning** — a Q-learning agent (8,000 episodes) that searches the day's forecast curve; it is a research strategy, not a model trained on unseen days

to shift compute workloads into low-emission periods: **28–34% less CO₂ than running immediately** in the paper's experiments on real UK grid data, without changing a single line of model code. Savings are always measured against running now; the live app computes them from the current forecast.

---

## 💡 Problem Statement

The UK electricity grid fluctuates between **50 and 260 gCO₂/kWh** within a single day. The same ML training job at 3am versus 7pm evening peak can produce **3–5× different carbon emissions**.

Modern machine learning workloads are executed without any environmental awareness. This results in:

- ❌ Unnecessary CO₂ emissions from poorly timed execution
- ❌ No integration between carbon intelligence and scheduling decisions
- ❌ Lack of sustainability in ML pipelines despite available grid data
- ❌ Existing solutions (Google, Meta, Microsoft) are proprietary and inaccessible

**Google has done this internally since 2020. Microsoft released a partial SDK. Nobody built an open, deployable version for individual researchers and engineers. Until now.**

---

## 📊 Validated Results

Offline experiments from the paper on real UK National Grid data, measured with **CodeCarbon** against running immediately. The signal is NESO average (not marginal) intensity. These figures will be replaced by multi-month backtests on unseen days.

| Strategy | Carbon Reduction | Conditions |
|---|---|---|
| Baseline (immediate execution) | 0% | — |
| Heuristic Scheduler | ~28% | Realistic UK grid |
| **RL Scheduler (CAML-TC)** | **28–34%** | Realistic UK grid |

> RL outperforms heuristics under **high grid variability** — the conditions where static rules fail and adaptive learning matters most.

---

## 🚀 Install & Quickstart

```bash
pip install caml-tc
```

```python
from camltc import CarbonScheduler

scheduler = CarbonScheduler(duration_minutes=90, urgency="low")
result = scheduler.recommend()

print(result.best_window)        # "03:00 — 04:30 UTC"
print(result.carbon_saving_pct)  # 31.4
print(result.strategy)           # "rl" or "heuristic"
print(result)                    # full formatted summary
```

### Plan a job (run now vs best window vs split plan)

`plan_job` is on `main` and in the next release; until then install from GitHub:

```bash
pip install "caml-tc @ git+https://github.com/sufirehman/carbon-aware-ml-scheduler"
```

```python
from datetime import datetime, timedelta, timezone
import camltc

due = datetime.now(timezone.utc) + timedelta(hours=36)
plan = camltc.plan_job(compute_hours=14, gpu="a100", gpu_count=4,
                       interruptible=True, deadline=due, region_id=12)  # 12 = South England

best = plan["options"][plan["recommended"]]
print(best["segments"])            # when to run and when to pause (never past the deadline)
print(best["savings_vs_run_now"])  # kgCO2e and £, always against starting now
```

Energy is estimated: GPU rated power plus host overhead (CPU, RAM, cooling) of `host_watts` per
machine, default 150 W with up to `gpus_per_machine=8` GPUs each (`host_watts=0` leaves it out).
Carbon is NESO average intensity (not marginal);
cost uses Octopus Agile half-hourly prices where published.

### Urgency levels

```python
# Low — aggressive carbon optimisation, longer delay allowed
CarbonScheduler(duration_minutes=120, urgency="low").recommend()

# Medium — balanced (default)
CarbonScheduler(duration_minutes=60, urgency="medium").recommend()

# High — run as soon as a clean-enough window appears
CarbonScheduler(duration_minutes=30, urgency="high").recommend()
```

---

## 🧠 Key Innovations

- 🌱 Carbon intensity used as a **first-class scheduling signal** — not an afterthought
- 🤖 **Hybrid scheduling architecture** — heuristic for stable grids, RL for volatile ones
- ⚖️ **Multi-objective RL reward design** — jointly optimises carbon intensity, forecast uncertainty, delay penalty, and deadline constraints
- 📉 **Exponential forecast confidence decay** — `wₜ = exp(−λ·Δt)` — prevents over-commitment to unreliable long-horizon predictions
- 🎲 **Stochastic noise injection** — forces RL agent to learn policies robust to real grid variability, not just noise-free signals
- 📡 **End-to-end closed-loop pipeline** — from raw National Grid API to scheduling decision in one system
- 🧪 **CodeCarbon-integrated emissions measurement** — validated, reproducible results

---

## ⚙️ System Architecture

```
┌──────────────────────────────────────┐
│   UK National Grid Carbon API        │
│   Real-time + 48h Forecast           │
└──────────────────┬───────────────────┘
                   ↓
┌──────────────────────────────────────┐
│   Carbon Intelligence Layer          │
│   Confidence decay · Volatility      │
│   Peak/low detection · Uncertainty   │
└──────────────────┬───────────────────┘
                   ↓
┌──────────────────────────────────────┐
│   Scheduling Engine                  │
│   ├─ Heuristic Optimizer             │
│   │    Window scoring · Delay penalty│
│   └─ RL Policy Agent (Q-Learning MDP)│
│        State: (μ, σ, delay)          │
│        Reward: carbon+uncertainty    │
│               +delay+deadline        │
└──────────────────┬───────────────────┘
                   ↓
┌──────────────────────────────────────┐
│   ML Workload Simulator              │
│   Synthetic training load            │
│   CodeCarbon emissions tracking      │
└──────────────────┬───────────────────┘
                   ↓
┌──────────────────────────────────────┐
│   Analytics Dashboard (Streamlit)    │
│   Forecast Explorer · Simulation Lab │
│   Strategy Comparison · KPI View     │
└──────────────────────────────────────┘
```

---

## ✨ Key Features

- 📡 Real-time UK carbon intensity integration via National Grid API
- 🔮 48-hour average carbon intensity forecast (NESO), national, 14 regions or postcode
- 🧠 Heuristic + RL scheduling engine — automatically selects best strategy
- 🤖 Risk-aware Q-learning agent (research strategy; searches the current forecast)
- 🧪 ML workload simulation with CodeCarbon emissions tracking
- 📊 Interactive multi-page Streamlit dashboard
- 📈 Carbon peak/low detection and optimal window identification
- ⚙️ Multi-strategy emissions comparison (baseline vs heuristic vs RL)
- 📦 pip-installable Python library for direct pipeline integration

---

## 🗂️ Repository layout

```text
camltc/            pip package: NESO (national, 14 regions, postcode) + Octopus Agile providers,
                   grid analytics (best times, heatmap, error band), planner (DP split plans), hardware library
api/               FastAPI service + SQLAlchemy models and Alembic migrations:
                   /health, /grid, /grid/best-times, /grid/heatmap, /prices, /hardware, POST /plan
web/               Next.js app (TypeScript, Tailwind, shadcn/ui, ECharts): landing, Grid, Plan a job
jobs/              scheduled scripts: forecast logger (every 30 min, GitHub Actions)
legacy_streamlit/  the original Streamlit demo, kept live until the web app matches it
tests/             pytest for camltc/ and api/
```

Local development:

```bash
pip install -e ".[dev,api]"
cp .env.example .env              # DATABASE_URL = your Neon dev branch
alembic -c api/alembic.ini upgrade head
uvicorn api.main:app --reload     # http://localhost:8000/docs
python -m jobs.forecast_logger    # log one forecast to forecast_log
python -m jobs.backfill --weeks 8      # one-off: 8 weeks of NESO history (heatmap + uncertainty band)
                                       # production: Actions -> "Backfill history" -> Run workflow
cd web && npm install && npm run dev   # needs web/.env.local with DATABASE_URL for /api/snapshot
```

Deployment: the web app is on Vercel (DATABASE_URL, CRON_SECRET). The Grid page reads Neon
directly. The planner (Plan a job) calls the FastAPI service on Render (`render.yaml`, DATABASE_URL =
Neon main), and the web app finds it through `NEXT_PUBLIC_API_URL`. Until that is set, Plan a job
says the planner is not connected and offers the Python snippet instead.

Monitoring: `GET /api/health/forecast` (public) returns 200 while the newest live national
forecast is under 75 minutes old and 503 when logging has stopped; it reports only the age.

---

## 🧰 Tech Stack

- **Python 3.9+**
- **Streamlit** — interactive dashboard
- **Plotly** — visualisations
- **Pandas / NumPy** — data processing
- **CodeCarbon** — emissions measurement
- **Custom RL Agent** — Q-learning MDP
- **UK Carbon Intensity API** — `api.carbonintensity.org.uk`

---

## 🌍 Environmental Impact

| CO₂ Saved | Real-World Equivalent |
|---|---|
| 1 kg | 🌳 ~0.045 trees planted |
| 10 kg | 🚗 ~40 km of driving avoided |
| 100 kg | ✈️ One short-haul flight offset |

> **Example:** A team running 10 GPU training jobs per week, each saving 28–34% emissions, saves hundreds of kg of CO₂ annually — with zero infrastructure changes.

---

## 🇬🇧 UK Net Zero Relevance

This system is **directly aligned with the UK's Net Zero 2050 commitment**. It uses the National Grid's own free public carbon intensity API — infrastructure the UK government has already built.

Data centres and AI infrastructure are among the fastest-growing electricity consumers in the UK. CAML-TC provides the scheduling intelligence layer that was missing — making carbon-aware ML accessible to any researcher or engineer, not just those inside Google or Microsoft.

---

## 🚀 Roadmap

- [ ] PyTorch training callback (`on_epoch_end` auto-scheduling)
- [ ] HuggingFace Trainer integration
- [ ] AWS / Azure / GCP cloud scheduler hooks
- [ ] Transformer-based CI forecasting (replacing LSTM baseline)
- [ ] Continuous-action RL — DQN, PPO
- [ ] Multi-region geographic shifting (EU / US grids)
- [ ] Carbon-aware CI/CD for ML training pipelines
- [ ] Kubernetes-based orchestration

---

## 📄 Research & Citation

**Published at IEEE EEEIC 2026** — International Conference on Environment and Electrical Engineering (Q1, Scopus-indexed, Web of Science)

If you use CAML-TC in your work, please cite:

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

---

## 👨‍💻 Author

**Sufiyan Ul Rehman**  
AI/ML Researcher · Lecturer, Ulster University & Solent University (via QA Higher Education), London  
Building intelligent, carbon-aware AI systems for sustainable machine learning infrastructure.

🔗 [Live App](https://carbon-aware-ml-scheduler-ilmd5zrsv44sc6ub3vhbtu.streamlit.app/) · 
📦 [PyPI](https://pypi.org/project/caml-tc) · 
🔬 [IEEE Paper](https://ieeexplore.ieee.org)

---

## 📌 Closing Statement

The future of machine learning is not only about **accuracy and performance**,  
but also about **when and how sustainably computation is executed**.

The carbon cost of AI is real. The fix is simpler than anyone realises.  
**It is just a matter of timing.**

---

## 📜 License

MIT © 2026 Sufiyan Ul Rehman — see [LICENSE](LICENSE)
