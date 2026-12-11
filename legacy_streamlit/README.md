# Legacy Streamlit app

The original CAML-TC demo, with the "Fix first" correctness fixes applied. It stays deployed
until the new web app (`web/`) reaches parity; no further styling work goes into it.

Run locally from the repo root:

```bash
pip install -r legacy_streamlit/requirements.txt
streamlit run legacy_streamlit/app.py
```

Streamlit Community Cloud: set the app's main file path to `legacy_streamlit/app.py`.
