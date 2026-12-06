"""Small presentation helpers shared by all Streamlit pages."""
from __future__ import annotations

import html

import streamlit as st


def hero(kicker: str, title: str, subtitle: str, chips: list[str] | None = None) -> None:
    chip_html = "".join(f'<span class="aq-chip">{html.escape(c)}</span>' for c in (chips or []))
    st.markdown(
        f"""
        <div class="aq-hero">
          <div class="aq-kicker">{html.escape(kicker)}</div>
          <h1>{html.escape(title)}</h1>
          <p>{html.escape(subtitle)}</p>
          <div class="aq-chips">{chip_html}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def section(title: str, description: str | None = None, kicker: str | None = None) -> None:
    k = f'<div class="aq-kicker">{html.escape(kicker)}</div>' if kicker else ""
    d = f'<p class="aq-muted">{html.escape(description)}</p>' if description else ""
    st.markdown(f'<div class="aq-section">{k}<h2>{html.escape(title)}</h2>{d}</div>',
                unsafe_allow_html=True)


def card(icon: str, title: str, body: str) -> None:
    st.markdown(
        f"""
        <div class="aq-card">
          <div class="aq-card-icon">{html.escape(icon)}</div>
          <h3>{html.escape(title)}</h3>
          <p>{body}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def callout(title: str, body: str, kind: str = "info") -> None:
    st.markdown(
        f'<div class="aq-callout aq-{kind}"><strong>{html.escape(title)}</strong> {body}</div>',
        unsafe_allow_html=True,
    )


def source_note(text: str) -> None:
    st.markdown(f'<div class="aq-source">{text}</div>', unsafe_allow_html=True)


def glossary() -> None:
    from aquasense.i18n import tr
    with st.expander(tr("📖 Glossary (variables & terms)", "📖 Glossaire (variables & termes)"), expanded=False):
        st.markdown(tr(
            """
| Term | Meaning |
|---|---|
| **AETI** (Actual EvapoTranspiration + Interception) | Real water used by crops/plants and evaporated from wet surfaces, in **mm/month** (or mm/year). Proxy for agricultural water consumption. |
| **PCP / Rainfall** | Precipitation in **mm/month** (rain + snow equivalent as in source). |
| **RET** (Reference EvapoTranspiration) | Atmospheric water demand (climate) in **mm/month**, like “how thirsty” the air is. |
| **NPP** (Net Primary Production) | Plant growth/vigour in **gC/m²/month** (carbon fixed by vegetation). |
| **GBWP** (Gross Biomass Water Productivity) | Biomass produced per unit of water consumed, **kg/m³** (from WaPOR). |
| **WP class** | Water-productivity trend category (stable / declining / critical / improving) based on GBWP trend vs ET. |
| **Climatology** | Long-term monthly average for each pixel/month (normal for that calendar month). |
| **Anomaly** | Value minus its climatology (how different from normal), sometimes normalized (z-score). |
| **Horizon** | Forecast lead time in months ahead (e.g. +1 = next month, +6 = six months ahead). |
| **RMSE** | Root mean square error (mm/month). Lower is better. |
| **MAE** | Mean absolute error (mm/month). Lower is better. |
| **Skill vs climatology** | 1 − (model RMSE / climatology RMSE). > 0 means better than predicting the normal. |
| **P10 / P90** | 10th/90th percentile (uncertainty range): rough lower/upper bounds from quantile models. |
| **Pixel-month** | One grid cell in one month (a single data point in time+space). |
| **Hold-out / test period** | Last 12 months never used to fit the back-test model (honest out-of-sample check). |
| **Vegetation/crop mask** | Pixels considered (proxy) cropland/vegetation used for averaging and maps. |
| **Mm³** | Million cubic metres (volume = area × depth/1000 over the mask). Indicative, not official accounting. |
""",
            """
| Terme | Signification |
|---|---|
| **AETI** (évapotranspiration réelle + interception) | Eau réellement utilisée par les cultures/végétation et évaporée des surfaces mouillées, en **mm/mois** (ou mm/an). Indicateur de consommation d'eau agricole. |
| **PCP / Précipitations** | Précipitations en **mm/mois** (pluie/neige équivalente selon la source). |
| **RET** (évapotranspiration de référence) | Demande atmosphérique en eau (climat) en **mm/mois** (« soif » de l'air). |
| **NPP** (production primaire nette) | Vigueur/croissance végétale en **gC/m²/mois** (carbone fixé). |
| **GBWP** (productivité brute de l'eau en biomasse) | Biomasse produite par unité d'eau consommée, **kg/m³** (WaPOR). |
| **Classe de WP** | Catégorie de tendance de productivité de l'eau (stable / en baisse / critique / en hausse) selon la tendance GBWP vs ET. |
| **Climatologie** | Moyenne mensuelle de long terme par pixel/mois (normale pour ce mois calendaire). |
| **Anomalie** | Valeur moins sa climatologie (écart à la normale), parfois normalisée (score z). |
| **Horizon** | Délai de prévision en mois (ex. +1 = mois prochain, +6 = dans six mois). |
| **RMSE** | Erreur quadratique moyenne (mm/mois). Plus petit = mieux. |
| **MAE** | Erreur absolue moyenne (mm/mois). Plus petit = mieux. |
| **Compétence vs climatologie** | 1 − (RMSE modèle / RMSE climatologie). > 0 = mieux que la normale. |
| **P10 / P90** | 10e/90e percentile (incertitude) : bornes approximatives issues des modèles de quantiles. |
| **Pixel-mois** | Une cellule de grille pour un mois (point de donnée espace-temps). |
| **Validation / hold-out** | 12 derniers mois non utilisés pour ajuster le modèle de rétrotest (vérification hors échantillon). |
| **Masque végétation/cultures** | Pixels considérés (proxy) cultures/végétation pour moyennes et cartes. |
| **Mm³** | Million de mètres cubes (volume = surface × profondeur/1000 sur le masque). Indicatif, non comptabilité officielle. |
""",
        ))


def stat_strip(items: list[tuple[str, str, str]]) -> None:
    cols = st.columns(len(items))
    for col, (value, label, note) in zip(cols, items):
        with col:
            st.markdown(
                f"""
                <div class="aq-stat">
                  <div class="aq-stat-value">{html.escape(value)}</div>
                  <div class="aq-stat-label">{html.escape(label)}</div>
                  <div class="aq-stat-note">{html.escape(note)}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
