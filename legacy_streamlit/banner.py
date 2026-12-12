"""Banner pointing users of the old Streamlit app to the new web app."""
import streamlit as st

NEW_SITE = "https://carbon-aware-ml-scheduler.vercel.app"


def new_site_banner() -> None:
    st.markdown(
        f"""
<div style="margin:0 0 18px;padding:14px 18px;border-radius:10px;background:#15803d;color:#ffffff;
            font-family:'IBM Plex Sans',sans-serif;font-size:16px;line-height:1.5;">
  <strong>CAML-TC has a new home.</strong>
  Regional forecasts, clean-hours heatmap, electricity prices and the job planner are on the new site.
  <a href="{NEW_SITE}" target="_blank" rel="noopener"
     style="color:#ffffff;font-weight:600;text-decoration:underline;margin-left:6px;">
    Open the new CAML-TC &rarr;</a>
  <span style="opacity:.85;"> This app stays up until the new one covers everything here.</span>
</div>
""",
        unsafe_allow_html=True,
    )
