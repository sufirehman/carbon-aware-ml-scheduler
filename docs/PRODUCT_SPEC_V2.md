# CAML-TC product spec v2: GPU energy cost

Dec 14, 2026 · @Sufiyan Ul Rehman

## Summary

CAML-TC cuts the electricity bill of people who run their own GPUs. A small agent on their machine measures real GPU power, reads their time-of-use tariff, and runs, pauses or power-limits work so it happens in the cheapest hours. Each month it shows the money saved, with carbon saved as a bonus.

- **Who:** owners of home AI rigs, small teams with a few on-prem GPU servers, and people renting out GPUs on marketplaces such as Vast.ai.
- **Promise:** "Same work, smaller power bill, no babysitting."
- **Price (to test):** free to monitor one machine; about £6 per machine per month for automation.
- **Where first:** the UK (Octopus Agile and other half-hourly tariffs). Europe later, where dynamic tariffs are common.
- **Not for:** cloud GPU users (flat hourly price) or anyone on a fixed-rate tariff. They get measurement only, never savings claims.

The current build carries over: the price and grid data, the planner, the design system and the deployment stack. What changes is the buyer, the headline (cost first, carbon second) and what Phase 2 builds (the on-machine agent).

Nothing gets built beyond a landing page until the 3-week validation test passes.

## Customers

Three segments, all reachable online and all paying their own electricity bill. Start with the first; the others follow if it works.

| Segment | Typical setup | What they care about | Where to find them |
| --- | --- | --- | --- |
| Home AI rig owners | 1–4 consumer GPUs (3090/4090/5090) for local LLMs, fine-tuning, image generation | Power bill, heat and noise; running long jobs overnight | r/LocalLLaMA, r/homelab, r/StableDiffusion, Discord servers, YouTube comments |
| Small teams with on-prem GPUs | A few GPU servers in an office or small rack | Running cost per experiment; knowing what each job really costs | LinkedIn, Hacker News, ML Discords, startup communities |
| GPU marketplace hosts | Machines rented out on Vast.ai and similar | Profit after electricity, which is often thin | Host Discord servers, host subreddits and forums |

All three must be on a **time-of-use tariff** for real savings. On a fixed rate, CAML-TC can only measure and report.

Realistic size: a niche. Success in year one looks like hundreds of paying machines, not thousands of companies. That is a meaningful side income, and it can grow into Europe and into small-business sales later.

## Product

The product is an agent on the user's machine plus a web dashboard. The agent does the work; the website shows the results and settings.

### Core loop

1. **Install:** `pip install caml-tc` or a Docker image, then `camltc agent start`. Linux first; Windows later.
2. **Connect a tariff:** pick Octopus Agile and a region (no key needed), or enter fixed peak/off-peak times.
3. **Measure:** the agent reads real GPU power through NVIDIA's driver (NVML) and sends it to the dashboard every minute.
4. **Act:** jobs started with `camltc run` or the Python callback run in the cheapest hours before their deadline. Long jobs pause and resume from checkpoints. When prices spike, the agent can lower the GPU power limit instead of stopping.
5. **Report:** the dashboard shows £ spent, £ saved against running immediately, kWh and CO₂, per machine and per job, plus a monthly email.

### Features

| Feature | v1 | Later |
| --- | --- | --- |
| Live power and £ per machine and per job (measured, not estimated) | ✓ |  |
| Octopus Agile and fixed peak/off-peak tariffs | ✓ |  |
| Cheapest-hours scheduling for `camltc run` jobs, with deadlines | ✓ |  |
| Pause and resume for long jobs (PyTorch Lightning, Hugging Face, plain PyTorch) | ✓ |  |
| Price-based GPU power limits, with clear rules the user sets | ✓ |  |
| Monthly savings report and alerts (email, Discord) | ✓ |  |
| Idle GPU detector (power drawn, nothing running) | ✓ |  |
| Other UK tariffs and European day-ahead prices |  | ✓ |
| Home batteries and solar (use own solar first) |  | ✓ |
| Host mode: profit after electricity, power rules during rentals |  | ✓ |
| Team accounts, multiple sites, API access |  | ✓ |
| Carbon reports for small businesses |  | ✓ |

### Risks to design for

- **Permissions:** setting GPU power limits needs admin rights. The agent must explain exactly what it changes and undo it on exit.
- **Trust:** it touches people's machines. It must be open source, with no remote command execution and a dry-run mode that only recommends.
- **Host mode:** power limits slow down a renter's job. That needs care and the marketplace's rules checked before shipping it.

## Pricing

Price by machine, well below the savings, so the decision is easy. All prices are hypotheses for the validation test.

| Plan | Price | Includes |
| --- | --- | --- |
| Free | £0 | 1 machine: live power, £ cost, savings estimate, 30 days of history |
| Pro | \~£6 per machine per month (or \~£60 a year) | Automation: scheduling, pause/resume, power limits, alerts, monthly report, full history |
| Host (later) | \~£10 per machine per month | Host mode and profit-after-electricity reports |
| Team (later) | From \~£49 per month | Several sites, users and API access |

Rule of thumb: a Pro plan should save the user at least 3× its price. If a typical tester saves less than £18 a month, either the price drops or the product isn't worth it for that segment.

How the money comes in: Stripe subscriptions on the website. The agent stays open source, which builds trust; the hosted dashboard, history, alerts and automation rules are what people pay for.

Side channels:

- **Grid and price API** listed on API marketplaces such as RapidAPI, free tier plus small paid tiers.
- **Free tool** such as "What does your GPU really cost to run?" as a calculator page for search traffic and sign-ups.

## Validation test

Three weeks to find out whether GPU owners will pay, before building the agent. This test is also the first round of finding customers: everyone who signs up is a beta tester.

1. **Week 1: build the bait.** Landing page with the copy below, a waitlist form asking four questions (GPUs, tariff, rough monthly power bill, would you pay £6), and a free "what does your GPU cost to run" calculator using live Agile prices.
2. **Week 2: go where they are.** Post in r/LocalLLaMA, r/homelab and two Discord servers, plus one LinkedIn post. Lead with a question or a useful finding, not an advert. Reply to every comment.
3. **Week 3: talk to people.** Message 10 sign-ups for a 15-minute chat. Ask what they run, what they pay, what they've tried, and whether £6 a month is a yes. Offer free Pro for life to the first 20 beta testers.

### Decision rule

| Result after 3 weeks | Decision |
| --- | --- |
| 50+ sign-ups, 5+ people say they'd pay, most on time-of-use tariffs | Build the agent (Phase 2) for them |
| Interest, but most on fixed tariffs or savings under £10/month | Rethink: a cheaper tool, or a different segment (hosts, small teams) |
| Under 20 sign-ups and no one would pay | Stop paid work; keep CAML-TC as an open-source and research asset |

Track it in one simple sheet: date, channel, sign-ups, replies, "would pay" count.

## Landing page copy

Plain, specific and honest. No invented numbers: every figure on the page comes from the live calculator.

**Headline:** Your GPUs, on the cheapest power. Automatically.

**Subheading:** CAML-TC measures what your GPUs really cost to run, then shifts, pauses and power-limits your jobs into the cheapest hours of your electricity tariff. Same work. Smaller bill. No babysitting.

**Primary button:** Join the beta (free Pro for the first 20)

**Secondary button:** What does my GPU cost to run? (calculator)

**How it works**

1. Install the open-source agent on your GPU machine.
2. Tell it your tariff. Octopus Agile works out of the box.
3. Run jobs with a deadline. CAML-TC picks the cheapest hours, pauses through price spikes and shows you the £ saved.

**Built for:** home AI rigs running local LLMs and fine-tunes; small teams with their own GPU servers; GPU hosts who want to know profit after electricity.

**FAQ**

- *Does it work on a fixed-rate tariff?* It measures and reports, but it can't save money: savings need a tariff whose price changes through the day.
- *Does it work with cloud GPUs?* No. Cloud prices don't change by the hour, so there's nothing to save.
- *Is it safe to run on my machine?* The agent is open source, never runs remote commands, and has a dry-run mode that only recommends. Any power limit it sets is undone when it stops.
- *What about carbon?* Cheaper hours are often cleaner hours. CAML-TC shows CO₂ saved too, using live UK grid data.
- *Who's behind it?* Sufiyan Ul Rehman, an AI researcher and computing lecturer at universities in London. CAML-TC grew out of his peer-reviewed research on carbon-aware scheduling for machine learning, published at IEEE EEEIC 2026.

**Waitlist form (4 questions)**

1. Which GPUs do you run, and how many?
2. What electricity tariff are you on? (Octopus Agile / other time-of-use / fixed / not sure)
3. Roughly what do your GPUs add to your monthly power bill?
4. Would you pay £6 a month per machine if it saved you at least £18? (Yes / Maybe / No)

## Community posts

Rules for every post: read the community's self-promotion rules first, lead with something useful or a genuine question, mention the product once at the end, and reply to every comment. Space posts a few days apart.

### r/LocalLLaMA (question-led)

```text
Title: What do your local LLM rigs actually cost you in electricity?

I've been measuring my GPU's real power draw with NVML and pricing it against my
half-hourly UK tariff (Octopus Agile). The same 4-hour fine-tune costs very different
amounts depending on when it runs: overnight is often a fraction of the 4-7pm peak.

Curious how others handle this:
- Do you know what your rig costs per month to run?
- Anyone on a time-of-use tariff scheduling jobs for cheap hours?
- Do you power-limit your cards to save on electricity?

I'm building a small open-source tool that does the measuring and scheduling
automatically. Happy to share the numbers I'm seeing if useful.
```

### r/homelab (finding-led)

```text
Title: I priced every half hour of my GPU box against a dynamic tariff. Timing matters more than I expected.

[One chart: your machine's cost for the same job at different start times, from the
calculator. Real numbers only.]

What I learned: <2-3 honest findings>.

If you're on a time-of-use tariff and run GPUs at home, I'm looking for a few beta
testers for a free tool that schedules jobs into the cheapest hours. Link in comments
if that's allowed here.
```

### Discord (short)

```text
Quick question for anyone on a dynamic tariff (Agile etc.): do you schedule GPU jobs
around prices, or just run them whenever? Building a small tool for this and trying to
learn what people actually do. Not selling anything yet.
```

### LinkedIn (short, technical, human)

```text
Same model. Same GPU. Same 4 hours.
Different price, just from when it starts.

I've been pricing GPU jobs against half-hourly UK electricity prices.
The gap between the cheapest and most expensive start time is bigger than most people think.

So I'm turning my carbon-aware scheduling research into a small tool:
it measures real GPU power and runs jobs in the cheapest hours automatically.

Looking for 20 beta testers who run their own GPUs. Free Pro for life.
Comment or DM "beta".
```

## Roadmap

Each phase starts only when the one before it has passed its "done when" test.

| Phase | Build | Done when |
| --- | --- | --- |
| V. Validation (now) | New landing page, GPU cost calculator, waitlist stored in Neon, privacy page, simple analytics | Live and posted; then the 3-week decision rule |
| A. Agent: measure | `camltc agent`: real GPU power via NVML, sent to the API; per-machine dashboard; £ and CO₂ per hour; dry-run advice | 5 beta testers see their real costs |
| B. Agent: act | `camltc run` scheduling with deadlines, pause/resume callbacks, price-based power limits, idle detector | Beta testers' monthly reports show £ saved against running immediately |
| C. Paid launch | Accounts, Stripe, alerts, monthly email report; move Vercel off the Hobby plan | First paying customers |
| D. Grow | More UK tariffs, European prices, host mode, teams, API listing | Driven by what paying users ask for |

The existing Grid and Plan a job pages stay, linked from the calculator as tools.

### Claude Code prompt for Phase V

```text
Read CLAUDE.md and docs/PRODUCT_SPEC_V2.md (export of the v2 spec). Do Phase V only.
The product is now repositioned: cost first, carbon second, for people who run their own GPUs
on time-of-use tariffs. Keep the existing design system.

1. Landing page: replace the copy with the "Landing page copy" section of the spec, exactly.
   No invented numbers: any figure shown must come from live data or the calculator.
2. GPU cost calculator page (/calculator): inputs GPU model (hardware library) and count,
   host watts, job length in hours, region, tariff (Octopus Agile region, or a fixed p/kWh).
   Output: cost if started now vs in the cheapest window before a chosen deadline, using live
   Agile prices; and an estimated monthly cost for N hours a day. Label every number's source.
   Shareable URL.
3. Waitlist: form with email plus the 4 questions in the spec and a consent checkbox. Store in a
   new Neon table (migration), with basic spam protection (honeypot + rate limit). Thank-you
   page offering the calculator. A protected CSV export for me (secret token, server-side only).
4. Privacy page: what we collect (email, answers), why, how to delete it, no selling of data.
5. Simple privacy-friendly analytics on landing, calculator and waitlist (e.g. Vercel Web Analytics).
6. Navigation: Landing, Calculator, Join beta; Grid and Plan a job stay available under Tools.
Show me your plan first, then build in parts with tests, push after each passing part.
```
