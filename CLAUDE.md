# CAML-TC — working rules

- Current product spec: docs/PRODUCT_SPEC_V2.md (GPU owners, cost first, carbon second).
  docs/archive/PRODUCT_SPEC_V1.md is history: use it only for the "Deep dive" pause/resume
  and confidence design when Phase B needs it. Never follow its roadmap or audience.
- Work one phase at a time; don't start the next phase unless asked.
- Layout: camltc/ (pip package), api/ (FastAPI), web/ (Next.js), jobs/ (scheduled scripts),
  legacy_streamlit/ (old app, keep deploying until the new web app matches it).
- camltc/ must not import Streamlit or FastAPI.
- Database: Postgres on Neon. DATABASE_URL in .env (dev branch locally). No Docker. Never commit .env.
- UI: light theme. Page #f8fafc, card #ffffff, text #0b1220, accent #15803d. IBM Plex Sans, IBM Plex Mono for numbers. Match docs/design/. Never shrink text or buttons.
- No hard-coded numbers in the UI. Every value is live, forecast, cached, estimated or measured, and labelled.
- Savings are always measured against "run now", never against the worst window.
- Label the carbon signal as average intensity (NESO), not marginal.
- Tests: pytest for camltc/ and api/; tsc + next build for web/. Run them before committing.
- Commit and push together. Plain commit messages, no Claude/Anthropic attribution or Co-authored-by lines.