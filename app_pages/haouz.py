"""Haouz region — ConvLSTM + Sentinel-2 forecast (separate from Morocco-wide models)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import rasterio
import streamlit as st

from aquasense import charts
from aquasense.i18n import tr
from aquasense.ui import callout, glossary, hero, section, source_note

HAOUZ_OUT = Path("outputs_haouz")
HAOUZ_DATA = Path("data_haouz")


def _read_csv(name: str) -> pd.DataFrame:
    return pd.read_csv(HAOUZ_OUT / name)


def _read_tif(name: str):
    with rasterio.open(HAOUZ_OUT / name) as src:
        return src.read(1).astype("float32"), src.transform, src.crs


hero(
    tr("Haouz (Marrakech) — ConvLSTM forecast", "Haouz (Marrakech) — prévision ConvLSTM"),
    tr("A separate experiment: image-sequence deep learning for the Haouz plain.",
       "Expérience séparée : apprentissage profond sur séquences d’images pour la plaine du Haouz."),
    tr(
        "Steps 05–06 train a ConvLSTM on WaPOR + (synthetic) Sentinel-2 monthly composites for the Haouz bounding box, "
        "then forecast AETI anomaly maps 1–6 months ahead. This is separate from the Morocco-wide boosting/LSTM models above.",
        "Les étapes 05–06 entraînent un ConvLSTM sur des composites mensuels WaPOR + Sentinel-2 (synthétiques) pour la boîte du Haouz, "
        "puis prévoient des cartes d’anomalie AETI à 1–6 mois. Ceci est séparé des modèles Maroc (boosting/LSTM) de l’application.",
    ),
    [tr("Haouz bbox", "Emprise Haouz"), tr("ConvLSTM", "ConvLSTM"), tr("Sentinel-2 (synthetic in this run)", "Sentinel-2 (synthétique ici)"), tr("6-month forecast", "Prévision 6 mois")],
)

callout(
    tr("How it predicts (plain language)", "Comment ça prédit (langage simple)"),
    tr(
        "The model looks at a short sequence of past monthly maps (AETI, rainfall, reference ET, NPP, plus NDVI/NDMI/SWIR from Sentinel-2) "
        "and learns spatio-temporal patterns with a convolutional LSTM. It outputs an AETI anomaly map for each forecast month; "
        "those anomalies are added back to the monthly climatology to produce mm/month maps, then summed over the Haouz mask for regional volumes.",
        "Le modèle examine une courte séquence de cartes mensuelles passées (AETI, pluie, ET de référence, NPP, plus NDVI/NDMI/SWIR Sentinel-2) "
        "et apprend des motifs spatio-temporels avec un ConvLSTM. Il produit une carte d’anomalie AETI pour chaque mois prévu ; "
        "ces anomalies sont réajoutées à la climatologie mensuelle pour donner des cartes mm/mois, puis sommées sur le masque du Haouz pour les volumes régionaux.",
    ),
    "info",
)

section(tr("What 05 and 06 do", "Ce que font les étapes 05 et 06"))
st.markdown(tr(
    """
**05_download_sentinel2.py** builds monthly Sentinel-2 composites (NDVI, NDMI, SWIR) on the same grid as WaPOR for the Haouz box. In this run it used `--synthetic` (offline demo) because the real Planetary Computer download hit a `stackstac` rescale issue; outputs are saved under `data_haouz/s2_cube.npz` (copied from the run).

**06_forecast_convlstm.py** trains a ConvLSTM on sequences of these maps (+ WaPOR variables + calendar/position features), runs a back-test on the last 12 months, then produces 6 forecast maps `forecast_convlstm_aeti_h1..h6.tif` and a regional table `forecast_convlstm_regional.csv` in `outputs_haouz/`.
""",
    """
**05_download_sentinel2.py** construit des composites mensuels Sentinel-2 (NDVI, NDMI, SWIR) sur la même grille que WaPOR pour le Haouz. Dans cette exécution, `--synthetic` a été utilisé (démo hors ligne) car le téléchargement Planetary Computer a rencontré un problème de rescale `stackstac` ; les sorties sont dans `data_haouz/s2_cube.npz`.

**06_forecast_convlstm.py** entraîne un ConvLSTM sur des séquences de ces cartes (+ variables WaPOR + caractéristiques calendrier/position), fait un back-test sur les 12 derniers mois, puis produit 6 cartes `forecast_convlstm_aeti_h1..h6.tif` et un tableau régional `forecast_convlstm_regional.csv` dans `outputs_haouz/`.
""",
))

# Load Haouz results
try:
    convcmp = _read_csv("model_comparison.csv")
except Exception as e:
    convcmp = None
    st.warning(tr(f"Could not load outputs_haouz/model_comparison.csv: {e}", f"Impossible de charger outputs_haouz/model_comparison.csv : {e}"))

try:
    convfc = _read_csv("forecast_convlstm_regional.csv")
except Exception as e:
    convfc = None
    st.warning(tr(f"Could not load outputs_haouz/forecast_convlstm_regional.csv: {e}", f"Impossible de charger outputs_haouz/forecast_convlstm_regional.csv : {e}"))

section(tr("Back-test comparison (Haouz)", "Comparaison back-test (Haouz)"))
if convcmp is not None:
    st.dataframe(convcmp, hide_index=True, width="stretch")
    st.caption(tr("Source: `outputs_haouz/model_comparison.csv` from `06_forecast_convlstm.py` (Haouz run).",
                  "Source : `outputs_haouz/model_comparison.csv` depuis `06_forecast_convlstm.py` (exécution Haouz)."))
else:
    st.info(tr("No Haouz comparison file found.", "Aucun fichier de comparaison Haouz trouvé."))

section(tr("6-month Haouz forecast (ConvLSTM)", "Prévision Haouz à 6 mois (ConvLSTM)"))
if convfc is not None:
    fig = go.Figure(go.Bar(
        x=convfc["month"].astype(str), y=convfc["volume_Mm3"], marker_color="#1d7874",
        customdata=convfc["mean_mm"].to_numpy(),
        hovertemplate=tr("%{x}<br>%{y:,.2f} Mm³<br>mean %{customdata:.2f} mm<extra></extra>",
                         "%{x}<br>%{y:,.2f} Mm³<br>moyenne %{customdata:.2f} mm<extra></extra>"),
    ))
    fig.update_layout(xaxis_title="", yaxis_title=tr("Volume (Mm³)", "Volume (Mm³)"))
    st.plotly_chart(charts._layout(fig, tr("Regional forecast volume (Haouz)", "Volume prévisionnel régional (Haouz)"), 380), width="stretch")
    st.dataframe(convfc.rename(columns={"month": tr("Month", "Mois"), "mean_mm": tr("Mean AETI (mm)", "AETI moyen (mm)"), "volume_Mm3": tr("Volume (Mm³)", "Volume (Mm³)")}), hide_index=True, width="stretch")
else:
    st.info(tr("No Haouz forecast table found.", "Aucun tableau de prévision Haouz trouvé."))

section(tr("Forecast maps (Haouz)", "Cartes de prévision (Haouz)"))
horizon_pick = st.radio(tr("Horizon", "Horizon"), [1, 2, 3, 4, 5, 6], horizontal=True, format_func=lambda h: tr(f"+{h} months", f"+{h} mois"))
try:
    arr, _tfm, _crs = _read_tif(f"forecast_convlstm_aeti_h{horizon_pick}.tif")
    # use rough lat/lon from Haouz bbox for display
    import config as C
    ny, nx = arr.shape
    lats = np.linspace(C.BBOX[3], C.BBOX[1], ny)
    lons = np.linspace(C.BBOX[0], C.BBOX[2], nx)
    vmax = float(np.nanpercentile(arr, 99)) if np.isfinite(arr).any() else 1.0
    fig = charts.map_figure(arr, lats, lons, tr(f"ConvLSTM forecast +{horizon_pick} months (Haouz)", f"Prévision ConvLSTM +{horizon_pick} mois (Haouz)"), charts.SEQ_BLUE, zmin=0, zmax=vmax, label=tr("mm/month", "mm/mois"), height=520)
    st.plotly_chart(fig, width="stretch")
    st.caption(tr(f"Source: `outputs_haouz/forecast_convlstm_aeti_h{horizon_pick}.tif`",
                  f"Source : `outputs_haouz/forecast_convlstm_aeti_h{horizon_pick}.tif`"))
except Exception as e:
    st.warning(tr(f"Map not available for h{horizon_pick}: {e}", f"Carte non disponible pour h{horizon_pick} : {e}"))

section(tr("Simulation (simple demo)", "Simulation (démo simple)"))
st.markdown(tr(
    "Pick a forecast month from the table above and see the predicted regional mean AETI and volume. "
    "This is a demonstration of the Haouz ConvLSTM outputs (not the Morocco interactive surrogate).",
    "Choisissez un mois de prévision dans le tableau ci-dessus et voyez l’AETI moyenne régionale et le volume prévus. "
    "Ceci est une démonstration des sorties ConvLSTM Haouz (pas du modèle de substitution interactif Maroc).",
))
if convfc is not None and len(convfc):
    pick = st.selectbox(tr("Forecast month", "Mois de prévision"), convfc["month"].astype(str).tolist(), index=0)
    row = convfc[convfc["month"].astype(str) == pick].iloc[0]
    c1, c2 = st.columns(2)
    c1.metric(tr("Mean AETI (Haouz)", "AETI moyenne (Haouz)"), f"{row['mean_mm']:.2f} mm/month")
    c2.metric(tr("Volume (Haouz)", "Volume (Haouz)"), f"{row['volume_Mm3']:.2f} Mm³")
    st.info(tr("This simulation reads directly from the saved Haouz ConvLSTM forecast table (no live model run).",
               "Cette simulation lit directement le tableau de prévision ConvLSTM Haouz enregistré (pas d’exécution de modèle en direct)."))
else:
    st.info(tr("No forecast data to simulate.", "Pas de données de prévision pour la simulation."))

glossary()
source_note(tr(
    "Haouz outputs are stored in `outputs_haouz/` and `data_haouz/` (separate from Morocco main outputs). "
    "Scripts: `05_download_sentinel2.py`, `06_forecast_convlstm.py`. ConvLSTM run used synthetic Sentinel-2 in this demo.",
    "Les sorties Haouz sont dans `outputs_haouz/` et `data_haouz/` (séparées des sorties principales Maroc). "
    "Scripts : `05_download_sentinel2.py`, `06_forecast_convlstm.py`. Le run ConvLSTM a utilisé des Sentinel-2 synthétiques dans cette démo.",
))