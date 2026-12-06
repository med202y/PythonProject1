"""Morocco AquaSense — Streamlit entry point.

Run from the project root:
    streamlit run app.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from aquasense.i18n import tr

st.set_page_config(
    page_title="Morocco AquaSense",
    page_icon="💧",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.session_state.setdefault("lang", "en")
_q_lang = st.query_params.get("lang")
if _q_lang in ("en", "fr"):
    st.session_state["lang"] = _q_lang

st.markdown(
    """
    <style>
      :root {
        --ink: #173042;
        --muted: #5d7480;
        --teal: #1d7874;
        --deep: #0b3c5d;
        --sand: #e6b85c;
        --clay: #c8553d;
        --line: #dce7eb;
      }
      html, body, [class*="css"] {
        font-family: Inter, "Segoe UI", system-ui, sans-serif;
      }
      .stApp {
        background:
          radial-gradient(1200px 500px at 85% -10%, rgba(29,120,116,0.08), transparent 60%),
          radial-gradient(900px 420px at 0% 0%, rgba(11,60,93,0.07), transparent 55%),
          #f7fafb;
      }
      .block-container {max-width: 1180px; padding-top: 2.4rem; padding-bottom: 4rem;}
      section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0b3c5d 0%, #0f4c5c 60%, #1d7874 130%);
      }
      section[data-testid="stSidebar"] * {color: #eef7f8 !important;}
      section[data-testid="stSidebar"] a[data-testid="stSidebarNavLink"] {
        border-radius: 10px; padding: 0.45rem 0.65rem;
      }
      section[data-testid="stSidebar"] a[aria-current="page"] {
        background: rgba(255,255,255,0.14);
      }
      .aq-side-brand {
        padding: 0.2rem 0 1.2rem 0.2rem;
        border-bottom: 1px solid rgba(255,255,255,0.16);
        margin-bottom: 1rem;
      }
      .aq-side-brand .name {font-size: 1.12rem; font-weight: 800; letter-spacing: .2px;}
      .aq-side-brand .tag {font-size: .78rem; opacity: .78; margin-top: .25rem; line-height: 1.4;}
      .aq-hero {
        background: linear-gradient(135deg, #0b3c5d 0%, #135a6d 55%, #1d7874 100%);
        color: #fff;
        border-radius: 22px;
        padding: 2.55rem 2.7rem 2.2rem 2.7rem;
        margin-bottom: 1.8rem;
        box-shadow: 0 24px 60px -30px rgba(11,60,93,0.65);
        position: relative;
        overflow: hidden;
      }
      .aq-hero:after {
        content: "";
        position: absolute;
        width: 360px; height: 360px; border-radius: 50%;
        right: -120px; top: -150px;
        background: radial-gradient(circle, rgba(230,184,92,0.35), transparent 65%);
      }
      .aq-hero h1 {
        font-size: clamp(2rem, 3.7vw, 3.15rem);
        line-height: 1.06; margin: .35rem 0 .75rem 0; font-weight: 800;
        letter-spacing: -1px; color: #fff;
      }
      .aq-hero p {
        font-size: 1.02rem; line-height: 1.6; color: #d9ecef;
        max-width: 820px; margin: 0;
      }
      .aq-kicker {
        text-transform: uppercase; letter-spacing: 1.7px; font-size: .72rem;
        font-weight: 800; color: #e6b85c; margin-bottom: .2rem;
      }
      .aq-chips {margin-top: 1.25rem; display: flex; flex-wrap: wrap; gap: .45rem;}
      .aq-chip {
        font-size: .74rem; font-weight: 700; padding: .33rem .65rem;
        border-radius: 999px; border: 1px solid rgba(255,255,255,0.28);
        background: rgba(255,255,255,0.1); color: #f2fbfc;
      }
      .aq-section {margin: 2.2rem 0 .9rem 0;}
      .aq-section h2 {
        font-size: 1.55rem; margin: .15rem 0 .25rem 0; color: var(--ink);
        letter-spacing: -.3px; font-weight: 800;
      }
      .aq-muted {color: var(--muted); margin: 0 0 .4rem 0; font-size: .95rem;}
      .aq-card {
        background: #fff; border: 1px solid var(--line); border-radius: 16px;
        padding: 1.25rem 1.3rem; height: 100%;
        box-shadow: 0 10px 30px -24px rgba(11,60,93,0.45);
      }
      .aq-card-icon {font-size: 1.35rem; margin-bottom: .45rem;}
      .aq-card h3 {font-size: 1.02rem; margin: .1rem 0 .4rem 0; color: var(--ink);}
      .aq-card p {font-size: .9rem; line-height: 1.55; color: var(--muted); margin: 0;}
      .aq-callout {
        border-left: 4px solid var(--teal); background: #eef7f6;
        border-radius: 0 12px 12px 0; padding: .9rem 1rem;
        font-size: .9rem; line-height: 1.55; color: #29505a; margin: .7rem 0;
      }
      .aq-callout.aq-warn {border-color: var(--sand); background: #fff7e8; color: #6b541a;}
      .aq-callout.aq-danger {border-color: var(--clay); background: #fdf0ec; color: #6d2b20;}
      .aq-source {
        color: #7b9099; font-size: .76rem; line-height: 1.5;
        border-top: 1px solid var(--line); padding-top: .7rem; margin-top: 1.4rem;
      }
      .aq-stat {
        background: #fff; border: 1px solid var(--line); border-radius: 14px;
        padding: 1rem 1.05rem; min-height: 108px;
        box-shadow: 0 8px 26px -24px rgba(11,60,93,0.45);
      }
      .aq-stat-value {font-size: 1.55rem; font-weight: 800; color: var(--deep); letter-spacing: -.5px;}
      .aq-stat-label {font-size: .8rem; font-weight: 700; color: var(--teal); margin-top: .15rem;}
      .aq-stat-note {font-size: .76rem; color: var(--muted); margin-top: .3rem; line-height: 1.4;}
      div[data-testid="stMetric"] {
        background: #fff; border: 1px solid var(--line); border-radius: 14px;
        padding: .9rem 1rem; box-shadow: 0 8px 26px -24px rgba(11,60,93,0.4);
      }
      div[data-testid="stMetricLabel"] {color: var(--muted);}
      div[data-testid="stMetricValue"] {color: var(--deep);}
      .stTabs [data-baseweb="tab-list"] {gap: .35rem;}
      .stTabs [data-baseweb="tab"] {
        border-radius: 10px 10px 0 0; padding: .5rem .9rem; font-weight: 650;
      }
      .aq-flow {
        display: grid; grid-template-columns: repeat(5, 1fr); gap: .55rem;
        align-items: stretch; margin: .8rem 0 1.2rem 0;
      }
      .aq-flow .step {
        background: #fff; border: 1px solid var(--line); border-radius: 14px;
        padding: .9rem .8rem; position: relative;
      }
      .aq-flow .step .n {
        font-size: .68rem; font-weight: 800; color: var(--teal); letter-spacing: 1px;
      }
      .aq-flow .step strong {display: block; font-size: .88rem; margin: .25rem 0 .3rem 0;}
      .aq-flow .step span {font-size: .76rem; color: var(--muted); line-height: 1.4;}
      @media (max-width: 900px) {.aq-flow {grid-template-columns: 1fr 1fr;}}
      .aq-footer {
        margin-top: 3rem; padding-top: 1rem; border-top: 1px solid var(--line);
        color: #8498a0; font-size: .76rem;
      }
    </style>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    lang_choice = st.radio(
        "Language / Langue",
        ["English", "Français"],
        index=1 if st.session_state.get("lang") == "fr" else 0,
        horizontal=True,
        key="lang_choice",
    )
    st.session_state["lang"] = "fr" if lang_choice == "Français" else "en"
    if st.query_params.get("lang") != st.session_state["lang"]:
        st.query_params["lang"] = st.session_state["lang"]

    st.markdown(
        f"""
        <div class="aq-side-brand">
          <div class="name">💧 Morocco AquaSense</div>
          <div class="tag">{tr("Satellite water-use intelligence", "Intelligence satellitaire sur l'usage de l'eau")}<br>FAO WaPOR v3 · 2018–2026</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

pages = {
    tr("Understand", "Comprendre"): [
        st.Page("app_pages/problem.py",
                title=tr("Problem & solution", "Problème & solution"),
                icon="🎯", url_path="problem", default=True),
    ],
    tr("Explore", "Explorer"): [
        st.Page("app_pages/analysis.py",
                title=tr("Analysis", "Analyse"),
                icon="📊", url_path="analysis"),
        st.Page("app_pages/models.py",
                title=tr("Models & metrics", "Modèles & métriques"),
                icon="🧠", url_path="models"),
        st.Page("app_pages/haouz.py",
                title=tr("Haouz (ConvLSTM)", "Haouz (ConvLSTM)"),
                icon="🛰️", url_path="haouz"),
    ],
    tr("Act", "Agir"): [
        st.Page("app_pages/predict.py",
                title=tr("Predict a scenario", "Prédire un scénario"),
                icon="🔮", url_path="predict"),
    ],
}

pg = st.navigation(pages, position="sidebar")
pg.run()

st.markdown(
    f'<div class="aq-footer">Morocco AquaSense · FAO WaPOR v3 · '
    f'{tr("research prototype, not an operational water-accounting system.", "prototype de recherche, non destiné à la comptabilité opérationnelle de l'eau.")}</div>',
    unsafe_allow_html=True,
)
