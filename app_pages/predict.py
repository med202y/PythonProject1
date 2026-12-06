"""Page 4 — interactive scenario prediction."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from aquasense import charts, data
from aquasense.i18n import local_month, local_stress, metric_columns, month_names, tr
from aquasense.model import MONTH_NAMES, get_model, predict
from aquasense.ui import callout, glossary, hero, section, source_note

fc = data.read_csv("forecast_regional.csv")
back = data.read_csv("forecast_backtest.csv")

hero(
    tr("Scenario predictor", "Prédicteur de scénario"),
    tr("Change the weather, see the water use.", "Changez la météo, voyez l'usage de l'eau."),
    tr("Pick a location and forecast month, then move rainfall, atmospheric demand, crop vigour and recent ET "
       "above or below normal. A gradient-boosting surrogate trained on the project cube returns an AETI estimate, "
       "an uncertainty range and an indicative water volume.",
       "Choisissez un lieu et un mois de prévision, puis situez la pluie, la demande atmosphérique, la vigueur des "
       "cultures et l'ET récente au-dessus ou en dessous de la normale. Un modèle de substitution par gradient "
       "boosting, entraîné sur le cube du projet, renvoie une estimation d'AETI, une plage d'incertitude et un "
       "volume d'eau indicatif."),
    [tr("User-defined scenario", "Scénario défini par l'utilisateur"), tr("AETI forecast", "Prévision AETI"),
     tr("P10–P90 range", "Plage P10–P90"), tr("Water volume", "Volume d'eau"), tr("Water stress", "Stress hydrique")],
)

section(tr("Reference: production forecast", "Référence : prévision de production"),
        tr("The operational six-month forecast is read directly from `outputs/forecast_regional.csv`.",
           "La prévision opérationnelle à six mois est lue directement depuis `outputs/forecast_regional.csv`."))
with st.expander(tr("Show the production forecast table and uncertainty",
                    "Afficher le tableau de prévision de production et son incertitude"), expanded=False):
    fig = go.Figure(go.Bar(
        x=fc.month, y=fc.volume_Mm3, marker_color="#1d7874",
        error_y=dict(type="data", symmetric=False,
                     array=fc.p90_Mm3 - fc.volume_Mm3, arrayminus=fc.volume_Mm3 - fc.p10_Mm3,
                     color="#0b3c5d", width=5),
    ))
    fig.update_layout(yaxis_title=tr("Volume (Mm³), P10–P90 error bars", "Volume (Mm³), barres P10–P90"),
                      xaxis_title="")
    st.plotly_chart(charts._layout(fig, tr("Production forecast water volume", "Volume d'eau prévu en production"), 340),
                    width="stretch")
    st.dataframe(
        fc.rename(columns={
            "month": tr("Month", "Mois"), "mean_mm": tr("Mean AETI (mm)", "AETI moyen (mm)"),
            "volume_Mm3": tr("Volume (Mm³)", "Volume (Mm³)"),
            "p10_Mm3": tr("P10 (Mm³)", "P10 (Mm³)"), "p90_Mm3": tr("P90 (Mm³)", "P90 (Mm³)"),
        }),
        hide_index=True, width="stretch",
    )
    st.caption(tr(
        "Source: `outputs/forecast_regional.csv` — six monthly rows produced by `02_forecast.py` "
        "(hybrid climatology + gradient boosting, quantile P10/P90). These are the production "
        "forecast values; the predictor below is a separate, interactive surrogate model.",
        "Source : `outputs/forecast_regional.csv` — six lignes mensuelles produites par `02_forecast.py` "
        "(climatologie hybride + gradient boosting, quantiles P10/P90). Ce sont les valeurs de prévision de "
        "production ; le prédicteur ci-dessous est un modèle de substitution interactif distinct.",
    ))

# ---------------------------------------------------------------- inputs
PRESETS = {
    "Doukkala (irrigated plain)": (32.55, -8.50),
    "Souss (Agadir plain)": (30.42, -9.20),
    "Haouz (Marrakech)": (31.55, -7.85),
    "Saïss (Fès–Meknès)": (34.00, -5.55),
    "Oriental (Oujda)": (34.70, -2.20),
    "Custom point": (31.54, -6.76),
}
PRESET_FR = {
    "Doukkala (irrigated plain)": "Doukkala (plaine irriguée)",
    "Souss (Agadir plain)": "Souss (plaine d'Agadir)",
    "Haouz (Marrakech)": "Haouz (Marrakech)",
    "Saïss (Fès–Meknès)": "Saïss (Fès–Meknès)",
    "Oriental (Oujda)": "Oriental (Oujda)",
    "Custom point": "Point personnalisé",
}
SCENARIOS = {
    "Normal": dict(rain=0, ret=0, npp=0, aeti=0),
    "Drought": dict(rain=-70, ret=15, npp=-30, aeti=-15),
    "Heatwave": dict(rain=-25, ret=35, npp=-20, aeti=10),
    "High vigour": dict(rain=30, ret=0, npp=30, aeti=15),
}
SCENARIO_FR = {
    "Normal": "Normal", "Drought": "Sécheresse",
    "Heatwave": "Canicule", "High vigour": "Forte vigueur",
}

st.session_state.setdefault("rain_pct", 0)
st.session_state.setdefault("ret_pct", 0)
st.session_state.setdefault("npp_pct", 0)
st.session_state.setdefault("aeti_pct", 0)

section(tr("Build your scenario", "Construisez votre scénario"),
        tr("All anomalies are relative to the selected pixel's own monthly climatology.",
           "Toutes les anomalies sont relatives à la climatologie mensuelle du pixel sélectionné."))
left, right = st.columns([0.92, 1.08], gap="large")

with left:
    with st.container(border=True):
        st.markdown(tr("#### 📍 Location & timing", "#### 📍 Lieu & calendrier"))
        loc_name = st.selectbox(tr("Location preset", "Lieu prédéfini"), list(PRESETS), index=0,
                                format_func=lambda x: tr(x, PRESET_FR[x]))
        dlat, dlon = PRESETS[loc_name]
        lat = st.slider(tr("Latitude", "Latitude"), 27.70, 35.95, dlat, 0.01, key=f"lat_{loc_name}")
        lon = st.slider(tr("Longitude", "Longitude"), -13.45, -0.95, dlon, 0.01, key=f"lon_{loc_name}")

        timing = st.radio(
            tr("Forecast timing", "Calendrier de prévision"),
            ["production", "custom"],
            horizontal=True,
            format_func=lambda x: tr("Use a production forecast month", "Utiliser un mois de prévision de production")
            if x == "production" else tr("Custom month & horizon", "Mois et horizon personnalisés"),
        )
        if timing == "production":
            month_opts = [str(m) for m in fc.month]
            pick_month = st.selectbox(
                tr("Production forecast month", "Mois de prévision de production"), month_opts, index=2,
                help=tr("Horizon is inferred from the position in the six-month forecast table.",
                        "L'horizon est déduit de la position dans le tableau de prévision à six mois."),
            )
            hi = month_opts.index(pick_month) + 1
            target_month = int(pick_month[5:7])
            horizon = hi
        else:
            target_month = month_names().index(
                st.selectbox(tr("Target calendar month", "Mois calendaire cible"), month_names(), index=4)
            ) + 1
            horizon = st.slider(tr("Months ahead", "Mois à l'avance"), 1, 6, 3)
        origin_month = month_names()[(target_month - 1 - horizon) % 12]
        st.caption(tr(
            f"Inputs describe **{origin_month}**; the prediction is for **{month_names()[target_month-1]}** "
            f"(+{horizon} month{'s' if horizon > 1 else ''}).",
            f"Les entrées décrivent **{origin_month}** ; la prédiction concerne **{month_names()[target_month-1]}** "
            f"(+{horizon} mois).",
        ))

        st.markdown(tr("#### 🌦️ Conditions", "#### 🌦️ Conditions"))
        st.caption(tr(
            "Move a slider to see the prediction update. Values are % above/below the pixel's normal for the origin month.",
            "Déplacez un curseur pour actualiser la prédiction. Les valeurs sont en % au-dessus/en dessous de la "
            "normale du pixel pour le mois d'origine.",
        ))
        b1, b2, b3, b4 = st.columns(4)
        for col, (name, vals) in zip((b1, b2, b3, b4), SCENARIOS.items()):
            if col.button(tr(name, SCENARIO_FR[name]), width="stretch"):
                for k, v in vals.items():
                    st.session_state[f"{k}_pct"] = v
                st.rerun()
        rain = st.slider(tr("Rainfall anomaly (%)", "Anomalie de pluie (%)"), -90, 100, key="rain_pct", step=5)
        ret = st.slider(tr("Reference ET anomaly (%)", "Anomalie d'ET de référence (%)"), -50, 80, key="ret_pct", step=5)
        npp = st.slider(tr("NPP / crop vigour anomaly (%)", "Anomalie de NPP / vigueur des cultures (%)"),
                        -80, 100, key="npp_pct", step=5)
        aeti = st.slider(tr("Recent AETI anomaly (%)", "Anomalie d'AETI récente (%)"), -80, 80, key="aeti_pct", step=5)
        area_ha = st.number_input(tr("Field / area to scale the volume (ha)", "Parcelle / surface pour le volume (ha)"),
                                  min_value=0.1, max_value=1_000_000.0, value=100.0, step=10.0)

    callout(tr("What the inputs mean", "Que signifient les entrées"),
            tr("Rainfall and reference ET set the water supply and atmospheric demand. "
               "NPP is a proxy for crop vigour. Recent AETI carries the memory of current water use. "
               "The model translates these anomalies into an AETI anomaly around the target month's climatology.",
               "La pluie et l'ET de référence déterminent l'offre en eau et la demande atmosphérique. "
               "La NPP est un proxy de la vigueur des cultures. L'AETI récente porte la mémoire de l'usage actuel "
               "de l'eau. Le modèle traduit ces anomalies en une anomalie d'AETI autour de la climatologie du mois cible."), "warn")

with right:
    with st.spinner(tr("Loading the interactive model (first load can take a minute)…",
                       "Chargement du modèle interactif (le premier chargement peut prendre une minute)…")):
        bundle = get_model()
    p = predict(bundle, lat, lon, target_month, horizon, rain, ret, npp, aeti, area_ha)
    target_month_disp = local_month(p["target_month"])

    section(tr("Prediction", "Prédiction"),
            tr(f"Nearest model pixel: {p['lat']:.3f}°N, {p['lon']:.3f}°E "
               f"({p['distance_km']:.1f} km from your pin).",
               f"Pixel de modèle le plus proche : {p['lat']:.3f}°N, {p['lon']:.3f}°E "
               f"({p['distance_km']:.1f} km de votre point)."))
    m1, m2, m3 = st.columns(3)
    m1.metric(tr("Predicted AETI", "AETI prévu"), f"{p['pred_mm']:.1f} mm",
              tr(f"{p['delta_pct']:+.1f}% vs normal", f"{p['delta_pct']:+.1f}% vs normale"))
    m2.metric(tr(f"Volume over {area_ha:,.0f} ha", f"Volume sur {area_ha:,.0f} ha"), f"{p['volume_m3']:,.0f} m³",
              tr(f"{(p['volume_m3'] - p['normal_volume_m3']):+,.0f} m³ vs normal",
                 f"{(p['volume_m3'] - p['normal_volume_m3']):+,.0f} m³ vs normale"))
    m3.metric(tr("Relative ET", "ET relative"), f"{p['ratio']:.2f}", local_stress(p["stress"]),
              delta_color="normal" if p["stress"] == "Low stress" else "inverse")

    fig = go.Figure(go.Bar(
        x=[tr("Normal", "Normale"), tr("Scenario", "Scénario")], y=[p["normal_mm"], p["pred_mm"]],
        marker_color=["#c7dfe8", "#1d7874"], width=0.55,
        error_y=dict(type="data", symmetric=False, array=[0, p["p90_mm"] - p["pred_mm"]],
                     arrayminus=[0, p["pred_mm"] - p["p10_mm"]], color="#0b3c5d", width=6),
        text=[f"{p['normal_mm']:.1f}", f"{p['pred_mm']:.1f}"], textposition="outside",
    ))
    fig.update_layout(yaxis_title=tr("AETI (mm/month)", "AETI (mm/mois)"), showlegend=False)
    st.plotly_chart(charts._layout(fig, tr("Scenario vs normal water use", "Scénario vs usage normal de l'eau"), 330),
                    width="stretch")

    st.markdown(tr(
        f"""
        **Prediction interval:** `{p['p10_mm']:.1f}` to `{p['p90_mm']:.1f}` mm/month  
        **Normal for {target_month_disp}:** `{p['normal_mm']:.1f}` mm/month  
        **Scenario reference ET:** `{p['ret_target']:.1f}` mm/month  
        **Hold-out skill at +{horizon} month(s):** `{p['skill']:+.3f}`
        """,
        f"""
        **Intervalle de prédiction :** `{p['p10_mm']:.1f}` à `{p['p90_mm']:.1f}` mm/mois  
        **Normale pour {target_month_disp} :** `{p['normal_mm']:.1f}` mm/mois  
        **ET de référence du scénario :** `{p['ret_target']:.1f}` mm/mois  
        **Compétence de validation à +{horizon} mois :** `{p['skill']:+.3f}`
        """,
    ))

    if timing == "production" and pick_month in set(fc.month.astype(str)):
        prow = fc.loc[fc.month.astype(str) == pick_month].iloc[0]
        section(tr("Production forecast for the selected month", "Prévision de production pour le mois sélectionné"),
                tr(f"Row for **{pick_month}** read from `outputs/forecast_regional.csv`.",
                   f"Ligne pour **{pick_month}** lue depuis `outputs/forecast_regional.csv`."))
        f1, f2, f3, f4 = st.columns(4)
        f1.metric(tr("Mean AETI (regional)", "AETI moyen (régional)"), f"{prow.mean_mm:.1f} mm",
                  help=tr("Production hybrid forecast, area-weighted over the vegetation mask",
                          "Prévision hybride de production, pondérée par la surface du masque de végétation"))
        f2.metric(tr("Forecast volume", "Volume prévu"), f"{prow.volume_Mm3:,.0f} Mm³",
                  help=tr("Regional total across the mask", "Total régional sur le masque"))
        f3.metric(tr("P10 volume", "Volume P10"), f"{prow.p10_Mm3:,.0f} Mm³",
                  help=tr("10th-percentile quantile model", "Modèle de quantile au 10e centile"))
        f4.metric(tr("P90 volume", "Volume P90"), f"{prow.p90_Mm3:,.0f} Mm³",
                  help=tr("90th-percentile quantile model", "Modèle de quantile au 90e centile"))
        st.caption(tr(
            f"`forecast_regional.csv` row {list(fc.month.astype(str)).index(pick_month) + 1} of "
            f"{len(fc)} · horizon +{horizon}. The production forecast is regional (all vegetation pixels), "
            "while the surrogate prediction above is for the single pixel nearest your pin — compare direction, "
            "not absolute magnitude.",
            f"ligne {list(fc.month.astype(str)).index(pick_month) + 1} sur {len(fc)} de "
            f"`forecast_regional.csv` · horizon +{horizon}. La prévision de production est régionale (tous les "
            "pixels de végétation), tandis que la prédiction de substitution ci-dessus concerne le seul pixel le "
            "plus proche de votre point — comparez la direction, pas la magnitude absolue.",
        ))
    if p["stress"] == "High stress":
        callout(tr("High water stress signal", "Signal de fort stress hydrique"),
                tr("Predicted ET is below half of atmospheric demand. This scenario resembles "
                   "a strongly water-limited month; verify irrigation availability before interpreting it as crop failure.",
                   "L'ET prévue est inférieure à la moitié de la demande atmosphérique. Ce scénario ressemble à "
                   "un mois fortement limité en eau ; vérifiez la disponibilité de l'irrigation avant d'y voir un échec de culture."), "danger")
    elif p["delta_pct"] > 10:
        callout(tr("Above-normal consumption", "Consommation supérieure à la normale"),
                tr("The scenario produces more ET than the pixel's normal month. If this is not "
                   "supported by rainfall or irrigation, it is the pattern to investigate for over-consumption.",
                   "Le scénario produit plus d'ET que le mois normal du pixel. Si cela n'est pas "
                   "soutenu par la pluie ou l'irrigation, c'est le schéma à examiner pour une surconsommation."), "warn")
    elif p["delta_pct"] < -10:
        callout(tr("Below-normal consumption", "Consommation inférieure à la normale"),
                tr("The scenario produces less ET than normal. This can mean water limitation, "
                   "fallow land, or a genuinely cooler/wetter month — check rainfall and NPP together.",
                   "Le scénario produit moins d'ET que la normale. Cela peut signifier une limitation en eau, "
                   "une terre en friche ou un mois réellement plus frais/humide — vérifiez ensemble la pluie et la NPP."), "info")
    else:
        callout(tr("Near-normal consumption", "Consommation proche de la normale"),
                tr("The scenario stays close to the pixel's climatology. Use the interval and the "
                   "production forecast to judge whether the difference matters operationally.",
                   "Le scénario reste proche de la climatologie du pixel. Utilisez l'intervalle et la "
                   "prévision de production pour juger si la différence compte opérationnellement."), "info")

# ---------------------------------------------------------------- annual cycle
section(tr("Where the prediction sits in the annual cycle", "Où se situe la prédiction dans le cycle annuel"),
        tr("The bars are the selected pixel's normal AETI; the star is your scenario.",
           "Les barres représentent l'AETI normale du pixel sélectionné ; l'étoile est votre scénario."))
cyc = p["clim_series"].copy()
cyc["month"] = cyc.month.map(local_month)
colors = ["#1d7874" if i == p["target_month_index"] else "#c7dfe8" for i in range(12)]
fig = go.Figure()
fig.add_trace(go.Bar(x=cyc.month, y=cyc.AETI, marker_color=colors, name=tr("Normal AETI", "AETI normale")))
fig.add_trace(go.Scatter(
    x=[target_month_disp], y=[p["pred_mm"]], mode="markers+text", name=tr("Scenario", "Scénario"),
    marker=dict(size=13, color="#c8553d", symbol="star"), text=[f"{p['pred_mm']:.1f}"],
    textposition="top center",
))
fig.update_layout(yaxis_title=tr("AETI (mm/month)", "AETI (mm/mois)"), xaxis_title="")
st.plotly_chart(charts._layout(fig, tr("Monthly climatology and scenario", "Climatologie mensuelle et scénario"), 380),
                width="stretch")

# ---------------------------------------------------------------- transparency
with st.expander(tr("How this prediction was made", "Comment cette prédiction a été faite")):
    st.markdown(tr(
        f"""
        The app trains a **HistGradientBoostingRegressor** on sampled pixel-months from `data/cube.npz`.
        It learns the AETI anomaly at a given horizon from:

        - rainfall, reference ET, NPP and recent AETI anomalies (your sliders);
        - the origin-month climatology of those variables;
        - the target-month climatology of AETI, rainfall and reference ET;
        - month sine/cosine, horizon, latitude and longitude.

        The final model is fitted on **{bundle.n_train:,}** rows. Metrics below come from a 12-month hold-out
        (**{bundle.n_test:,}** rows) evaluated with a model that never saw those target months.
        """,
        f"""
        L'application entraîne un **HistGradientBoostingRegressor** sur des pixel-mois échantillonnés de `data/cube.npz`.
        Il apprend l'anomalie d'AETI à un horizon donné à partir de :

        - anomalies de pluie, d'ET de référence, de NPP et d'AETI récente (vos curseurs) ;
        - climatologie du mois d'origine de ces variables ;
        - climatologie du mois cible pour l'AETI, la pluie et l'ET de référence ;
        - sinus/cosinus du mois, horizon, latitude et longitude.

        Le modèle final est ajusté sur **{bundle.n_train:,}** lignes. Les métriques ci-dessous proviennent d'une "
        validation sur 12 mois (**{bundle.n_test:,}** lignes) évaluée avec un modèle n'ayant jamais vu ces mois cibles.
        """,
    ))
    st.dataframe(bundle.metrics.rename(columns=metric_columns()), hide_index=True, width="stretch")
    imp = bundle.importance.head(10).iloc[::-1]
    fig = go.Figure(go.Bar(x=imp.importance, y=imp.feature, orientation="h", marker_color="#1d7874"))
    fig.update_layout(xaxis_title=tr("Permutation importance (increase in hold-out RMSE)",
                                     "Importance par permutation (augmentation du RMSE de validation)"))
    st.plotly_chart(charts._layout(fig, tr("What drives the scenario model", "Ce qui pilote le modèle de scénario"), 360),
                    width="stretch")
    callout(tr("This is a surrogate", "Ceci est un modèle de substitution"),
            tr("The production model in 02_forecast.py additionally uses lagged ET, rolling "
               "means and neighbourhood context. Use this page for direction and scenario comparison; use the production "
               "forecast on the Models page for the six-month regional outlook.",
               "Le modèle de production de 02_forecast.py utilise en plus l'ET retardée, les moyennes "
               "glissantes et le contexte de voisinage. Utilisez cette page pour la direction et la comparaison de "
               "scénarios ; utilisez la prévision de production de la page Modèles pour la perspective régionale à six mois."), "warn")

# ---------------------------------------------------------------- provenance
with st.expander(tr("📁 Files used on this page", "📁 Fichiers utilisés sur cette page")):
    st.markdown(
        tr(
            """
        | File | Role on this page |
        |---|---|
        | `outputs/forecast_regional.csv` | Production six-month regional forecast (mean, volume, P10, P90). Shown in the reference table and in the selected-month comparison. |
        | `outputs/forecast_backtest.csv` | Hold-out skill per horizon, shown in the prediction details. |
        | `data/cube.npz` | Source cube used to train the interactive surrogate (AETI, rainfall, reference ET, NPP climatologies). |
        | `data/interactive_model.joblib` | Cached surrogate model (HistGradientBoosting) so the page loads instantly. |
        """,
            """
        | Fichier | Rôle sur cette page |
        |---|---|
        | `outputs/forecast_regional.csv` | Prévision régionale de production à six mois (moyenne, volume, P10, P90). Affichée dans le tableau de référence et dans la comparaison du mois sélectionné. |
        | `outputs/forecast_backtest.csv` | Compétence de validation par horizon, affichée dans les détails de la prédiction. |
        | `data/cube.npz` | Cube source utilisé pour entraîner le modèle de substitution (climatologies AETI, pluie, ET de référence, NPP). |
        | `data/interactive_model.joblib` | Modèle de substitution en cache (HistGradientBoosting) pour un chargement instantané. |
        """,
        )
    )
    st.caption(tr(
        "The production forecast maps `outputs/forecast_aeti_h1.tif` … `h6.tif` (and the LSTM benchmark "
        "`forecast_dl_aeti_h*.tif`) are visualised on the Models page.",
        "Les cartes de prévision de production `outputs/forecast_aeti_h1.tif` … `h6.tif` (et la référence LSTM "
        "`forecast_dl_aeti_h*.tif`) sont visualisées sur la page Modèles.",
    ))

# ---------------------------------------------------------------- download
out = pd.DataFrame([{
    "latitude": p["lat"], "longitude": p["lon"], "distance_km": p["distance_km"],
    "origin_month": p["origin_month"], "target_month": p["target_month"], "horizon": horizon,
    "rain_anomaly_pct": rain, "refET_anomaly_pct": ret, "npp_anomaly_pct": npp, "aeti_anomaly_pct": aeti,
    "pred_aeti_mm": p["pred_mm"], "p10_mm": p["p10_mm"], "p90_mm": p["p90_mm"],
    "normal_aeti_mm": p["normal_mm"], "delta_pct": p["delta_pct"], "relative_ET": p["ratio"],
    "stress": p["stress"], "area_ha": area_ha, "volume_m3": p["volume_m3"],
    "holdout_skill": p["skill"],
}])
st.download_button(tr("Download this scenario (CSV)", "Télécharger ce scénario (CSV)"),
                   out.to_csv(index=False).encode("utf-8"),
                   file_name="aquasense_scenario.csv", mime="text/csv")

glossary()
source_note(
    tr("Scenario estimates are indicative and inherit the uncertainty of the underlying satellite data and model. "
       "They are not farm-level irrigation advice. Production forecast read from `outputs/forecast_regional.csv`; "
       "skill from `outputs/forecast_backtest.csv`; surrogate trained on `data/cube.npz`.",
       "Les estimations de scénario sont indicatives et héritent de l'incertitude des données satellitaires et du "
       "modèle sous-jacents. Elles ne constituent pas un conseil d'irrigation à la parcelle. Prévision de production "
       "lue depuis `outputs/forecast_regional.csv` ; compétence depuis `outputs/forecast_backtest.csv` ; modèle de "
       "substitution entraîné sur `data/cube.npz`.")
)
