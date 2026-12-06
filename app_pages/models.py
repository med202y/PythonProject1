"""Page 3 — prediction models, design choices, metrics and forecast outputs."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from aquasense import charts, data
from aquasense.i18n import metric_columns, tr
from aquasense.ui import callout, card, glossary, hero, section, source_note

s = data.summary()
back = data.read_csv("forecast_backtest.csv")
dl = data.read_csv("dl_vs_gboost_backtest.csv")
fc = data.read_csv("forecast_regional.csv")
dlfc = data.read_csv("forecast_dl_regional.csv")
wp = data.read_csv("water_productivity_summary.csv")

hero(
    tr("Models & metrics", "Modèles & métriques"),
    tr("Two forecast families, one honest comparison.", "Deux familles de prévision, une comparaison honnête."),
    tr("A feature-engineered gradient-boosting model is the production forecast. A shared LSTM was trained "
       "as a deep-learning benchmark. Both use the same 12-month hold-out, so their errors are directly comparable.",
       "Un modèle de gradient boosting enrichi de variables est la prévision de production. Un LSTM partagé a été "
       "entraîné comme référence en apprentissage profond. Les deux utilisent la même validation sur 12 mois, "
       "leurs erreurs sont donc directement comparables."),
    [tr("Hybrid climatology + boosting", "Climatologie hybride + boosting"),
     tr("LSTM benchmark", "Référence LSTM"), tr("12-month hold-out", "Validation sur 12 mois"),
     tr("6-month horizon", "Horizon de 6 mois")],
)

best_skill = back.skill_vs_clim.max()
best_row = back.loc[back.skill_vs_clim.idxmax()]
critical_area = float(wp.loc[wp.wp_class.str.contains("CRITICAL"), "area_km2"].iloc[0])
c = st.columns(4)
c[0].metric(tr("Best skill vs climatology", "Meilleure compétence vs climatologie"), f"{best_skill:.3f}",
            help=tr(f"Horizon {int(best_row.horizon)} month(s)", f"Horizon {int(best_row.horizon)} mois"))
c[1].metric(tr("1-month RMSE", "RMSE à 1 mois"),
            f"{back.loc[back.horizon == 1, 'rmse_model'].iloc[0]:.2f} mm",
            help=tr("Gradient boosting", "Gradient boosting"))
c[2].metric(tr("Next-month volume", "Volume du mois prochain"), f"{fc.volume_Mm3.iloc[0]:,.0f} Mm³",
            help=str(fc.month.iloc[0]))
c[3].metric(tr("Critical WP area", "Surface WP critique"), f"{critical_area:,.0f} km²",
            help=tr("2018–2025 trend class", "Classe de tendance 2018–2025"))

tabs = st.tabs([tr("🧭 Design choices", "🧭 Choix de conception"),
                tr("📐 Metrics", "📐 Métriques"),
                tr("🗺️ Forecast outputs", "🗺️ Résultats de prévision"),
                tr("🔮 Interactive model", "🔮 Modèle interactif")])

# ---------------------------------------------------------------- design
with tabs[0]:
    section(tr("Why gradient boosting is the production model",
               "Pourquoi le gradient boosting est le modèle de production"),
            tr("The target is a noisy, tabular, pixel-month anomaly with strong seasonality.",
               "La cible est une anomalie pixel-mois bruitée, tabulaire, avec une forte saisonnalité."))
    a, b = st.columns(2)
    with a:
        card("🌲", tr("Hybrid climatology + HistGradientBoosting", "Climatologie hybride + HistGradientBoosting"),
             tr("The model learns the AETI <em>anomaly</em> around a per-pixel monthly climatology. "
                "This separates the predictable seasonal cycle from the harder weather-driven residual.",
                "Le modèle apprend l'<em>anomalie</em> d'AETI autour d'une climatologie mensuelle par pixel. "
                "Cela sépare le cycle saisonnier prévisible du résidu, plus difficile, lié à la météo."))
        st.markdown(tr(
            """
            **Why this model type (HistGradientBoosting)?** Gradient boosting trees handle tabular, non-linear relationships well, are robust to missing values, train fast on CPU, and work well with ~100 months × thousands of pixels. Predicting anomalies (not raw AETI) lets the model focus on weather/vigour signals instead of relearning the seasonal cycle.

            **Inputs used by the production model**
            - Lagged AETI anomalies (1 and 2 months)
            - 3- and 6-month rolling AETI / rainfall / NPP anomalies
            - Current rainfall, reference ET and NPP anomalies
            - 5×5 neighbourhood AETI anomaly and its 3-month mean
            - Target-month climatologies for AETI, rainfall and reference ET
            - Seasonality (`sin`/`cos`), horizon, latitude, longitude
            """,
            """
            **Pourquoi ce type de modèle (HistGradientBoosting) ?** Le gradient boosting sur arbres gère bien les relations non linéaires en tableau, est robuste aux valeurs manquantes, s'entraîne vite sur CPU et convient à ~100 mois × des milliers de pixels. Prédire des anomalies (et non l'AETI brute) fait porter l'effort sur les signaux météo/vigueur plutôt que sur le cycle saisonnier.

            **Variables utilisées par le modèle de production**
            - Anomalies d'AETI retardées (1 et 2 mois)
            - Anomalies glissantes sur 3 et 6 mois d'AETI / pluie / NPP
            - Anomalies actuelles de pluie, d'ET de référence et de NPP
            - Anomalie d'AETI de voisinage 5×5 et sa moyenne sur 3 mois
            - Climatologies du mois cible pour l'AETI, la pluie et l'ET de référence
            - Saisonnalité (`sin`/`cos`), horizon, latitude, longitude
            """,
        ))
    with b:
        card("🧪", tr("LSTM benchmark", "Référence LSTM"),
             tr("A shared 2-layer LSTM reads 12-month sequences and predicts all six horizons at once. "
                "It tests whether an end-to-end sequence model can beat explicit feature engineering.",
                "Un LSTM partagé à 2 couches lit des séquences de 12 mois et prédit les six horizons à la fois. "
                "Il teste si un modèle de séquence de bout en bout peut battre l'ingénierie explicite des variables."))
        st.markdown(tr(
            """
            **Why this model type (LSTM)?** We chose a recurrent neural network (LSTM) as a deep-learning baseline because it can learn temporal patterns from past months automatically, without hand-crafted lag/rolling features. With only ~100 months it is data-limited, so it mainly serves as a benchmark against the feature-engineered model.

            **Inputs used by the LSTM**
            - 12 months of AETI, rainfall, reference ET and NPP anomalies
            - Neighbourhood AETI anomaly
            - Month sine/cosine
            - Static latitude, longitude and mean AETI

            **Training:** Huber loss, AdamW, cosine schedule, gradient clipping, 12 epochs on CPU.
            """,
            """
            **Pourquoi ce type de modèle (LSTM) ?** Nous avons choisi un réseau récurrent (LSTM) comme référence d'apprentissage profond car il peut apprendre automatiquement des motifs temporels à partir des mois passés, sans variables construites à la main (lags/moyennes glissantes). Avec seulement ~100 mois, les données sont limitées ; il sert surtout de référence face au modèle à variables explicites.

            **Variables utilisées par le LSTM**
            - 12 mois d'anomalies d'AETI, de pluie, d'ET de référence et de NPP
            - Anomalie d'AETI de voisinage
            - Sinus/cosinus du mois
            - Latitude, longitude et AETI moyenne statiques

            **Entraînement :** perte de Huber, AdamW, planification cosinus, écrêtage du gradient, 12 époques sur CPU.
            """,
        ))

    left, right = st.columns(2)
    with left:
        st.markdown(tr(
            """
            | Criterion | Gradient boosting | LSTM |
            |---|---|---|
            | Data volume | Strong with ~100 months × 40k pixels | Data-hungry |
            | Missing values | Handled natively | Requires imputation |
            | Training cost | Seconds to minutes on CPU | Minutes on CPU |
            | Interpretability | Clear feature blocks | Opaque hidden state |
            | Uncertainty | Quantile models | Residual approximation |
            | Honest skill (1 mo) | **0.257** | 0.217 |
            | Honest skill (2–6 mo) | Best or tied | Negative |
            """,
            """
            | Critère | Gradient boosting | LSTM |
            |---|---|---|
            | Volume de données | Solide avec ~100 mois × 40k pixels | Gourmand en données |
            | Valeurs manquantes | Gérées nativement | Nécessite une imputation |
            | Coût d'entraînement | Secondes à minutes sur CPU | Minutes sur CPU |
            | Interprétabilité | Blocs de variables clairs | État caché opaque |
            | Incertitude | Modèles de quantiles | Approximation des résidus |
            | Compétence honnête (1 mois) | **0,257** | 0,217 |
            | Compétence honnête (2–6 mois) | Meilleure ou à égalité | Négative |
            """,
        ))
    with right:
        callout(tr("Decision", "Décision"),
                tr("Gradient boosting is used for the operational six-month forecast because it wins at every "
                   "horizon, handles missing rainfall layers, and trains cheaply. The LSTM stays in the repository as a "
                   "reproducible benchmark, not as the default.",
                   "Le gradient boosting est utilisé pour la prévision opérationnelle à six mois car il gagne à chaque "
                   "horizon, gère les couches de pluie manquantes et s'entraîne à moindre coût. Le LSTM reste dans le "
                   "dépôt comme référence reproductible, pas comme modèle par défaut."))
        callout(tr("Why the anomaly target?", "Pourquoi cibler l'anomalie ?"),
                tr("Predicting raw AETI makes the model spend capacity on the seasonal cycle. "
                   "Predicting the anomaly around a monthly climatology focuses learning on departures driven by weather, "
                   "crop vigour and management.",
                   "Prédire l'AETI brute pousse le modèle à consacrer sa capacité au cycle saisonnier. "
                   "Prédire l'anomalie autour d'une climatologie mensuelle concentre l'apprentissage sur les écarts "
                   "liés à la météo, à la vigueur des cultures et à la gestion."), "warn")
        callout(tr("Why hold out 12 months?", "Pourquoi valider sur 12 mois ?"),
                tr("The last 12 months are never used for fitting the back-test model. "
                   "This is a true out-of-sample test of the forecast, not an in-sample fit.",
                   "Les 12 derniers mois ne servent jamais à ajuster le modèle de rétrotest. "
                   "Il s'agit d'un véritable test hors échantillon de la prévision, et non d'un ajustement sur l'échantillon."), "danger")

# ---------------------------------------------------------------- metrics
with tabs[1]:
    section(tr("Hold-out performance", "Performance sur l'échantillon de validation"),
            tr("Last 12 months, crop pixels, mm/month. Lower RMSE is better; skill > 0 beats climatology.",
               "12 derniers mois, pixels de cultures, mm/mois. Un RMSE plus faible est meilleur ; une compétence > 0 bat la climatologie."))
    st.dataframe(back.rename(columns=metric_columns()), hide_index=True, width="stretch")
    st.caption(tr("Source: `outputs/forecast_backtest.csv` — written by `02_forecast.py`.",
                  "Source : `outputs/forecast_backtest.csv` — écrit par `02_forecast.py`."))

    a, b = st.columns(2)
    with a:
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=back.horizon, y=back.rmse_model,
                                 name=tr("Hybrid model", "Modèle hybride"), mode="lines+markers",
                                 line=dict(width=3, color="#1d7874")))
        fig.add_trace(go.Scatter(x=back.horizon, y=back.rmse_climatology,
                                 name=tr("Climatology", "Climatologie"), mode="lines+markers",
                                 line=dict(width=2, color="#d98e04", dash="dash")))
        fig.add_trace(go.Scatter(x=back.horizon, y=back.rmse_persistence,
                                 name=tr("Persistence", "Persistance"), mode="lines+markers",
                                 line=dict(width=2, color="#7a6c9d", dash="dot")))
        fig.update_layout(xaxis_title=tr("Forecast horizon (months)", "Horizon de prévision (mois)"),
                          yaxis_title=tr("RMSE (mm/month)", "RMSE (mm/mois)"))
        st.plotly_chart(charts._layout(fig, tr("RMSE by horizon", "RMSE par horizon"), 380), width="stretch")
    with b:
        fig = go.Figure(go.Bar(x=back.horizon, y=back.skill_vs_clim, marker_color="#1d7874",
                               text=[f"{v:+.3f}" for v in back.skill_vs_clim], textposition="outside"))
        fig.add_hline(y=0, line_color="#8498a0", line_width=1)
        fig.update_layout(xaxis_title=tr("Forecast horizon (months)", "Horizon de prévision (mois)"),
                          yaxis_title=tr("Skill vs climatology", "Compétence vs climatologie"))
        st.plotly_chart(charts._layout(fig, tr("Forecast skill (positive = useful)", "Compétence (positif = utile)"), 380),
                        width="stretch")
    st.caption(tr("Both charts plot columns of `outputs/forecast_backtest.csv`.",
                  "Les deux graphiques tracent des colonnes de `outputs/forecast_backtest.csv`."))

    section(tr("Gradient boosting vs LSTM", "Gradient boosting vs LSTM"),
            tr("Same hold-out, same target, same evaluation.",
               "Même validation, même cible, même évaluation."))
    st.dataframe(dl.rename(columns=metric_columns()), hide_index=True, width="stretch")
    st.caption(tr("Source: `outputs/dl_vs_gboost_backtest.csv` — LSTM metrics from `04_forecast_dl.py`.",
                  "Source : `outputs/dl_vs_gboost_backtest.csv` — métriques LSTM de `04_forecast_dl.py`."))
    fig = go.Figure()
    fig.add_trace(go.Bar(x=dl.horizon, y=dl.skill_gboost, name=tr("Boosting", "Boosting"), marker_color="#1d7874"))
    fig.add_trace(go.Bar(x=dl.horizon, y=dl.skill_vs_clim, name="LSTM", marker_color="#c8553d"))
    fig.add_hline(y=0, line_color="#8498a0", line_width=1)
    fig.update_layout(barmode="group", xaxis_title=tr("Forecast horizon (months)", "Horizon de prévision (mois)"),
                      yaxis_title=tr("Skill vs climatology", "Compétence vs climatologie"))
    st.plotly_chart(charts._layout(fig, tr("Skill comparison", "Comparaison des compétences"), 380), width="stretch")
    callout(tr("Interpretation", "Interprétation"),
            tr("The LSTM beats climatology only at one month. Beyond that, its errors exceed "
               "climatology. With 107 monthly samples, sequence depth is a disadvantage; the engineered anomaly "
               "features carry more usable signal.",
               "Le LSTM ne bat la climatologie qu'à un mois. Au-delà, ses erreurs dépassent "
               "la climatologie. Avec 107 échantillons mensuels, la profondeur de séquence est un handicap ; les "
               "variables d'anomalie construites portent plus de signal utile."))

# ---------------------------------------------------------------- forecasts
with tabs[2]:
    section(tr("Six-month production forecast", "Prévision de production à six mois"),
            tr("Read directly from outputs/forecast_regional.csv.",
               "Lue directement depuis outputs/forecast_regional.csv."))
    fig = go.Figure(go.Bar(
        x=fc.month, y=fc.volume_Mm3, marker_color="#1d7874",
        error_y=dict(type="data", symmetric=False,
                     array=(fc.p90_Mm3 - fc.volume_Mm3), arrayminus=(fc.volume_Mm3 - fc.p10_Mm3),
                     color="#0b3c5d", thickness=1.2, width=5),
        customdata=np.column_stack([fc.mean_mm, fc.p10_Mm3, fc.p90_Mm3]),
        hovertemplate=tr("%{x}<br>%{y:,.0f} Mm³<br>mean %{customdata[0]:.1f} mm<br>"
                         "P10 %{customdata[1]:,.0f} · P90 %{customdata[2]:,.0f} Mm³<extra></extra>",
                         "%{x}<br>%{y:,.0f} Mm³<br>moyenne %{customdata[0]:.1f} mm<br>"
                         "P10 %{customdata[1]:,.0f} · P90 %{customdata[2]:,.0f} Mm³<extra></extra>"),
    ))
    fig.update_layout(xaxis_title="",
                      yaxis_title=tr("Volume (Mm³), error bars = P10–P90", "Volume (Mm³), barres = P10–P90"))
    st.plotly_chart(charts._layout(fig, tr("Forecast water volume", "Volume d'eau prévu"), 400), width="stretch")
    st.dataframe(
        fc.rename(columns={
            "month": tr("Month", "Mois"), "mean_mm": tr("Mean AETI (mm)", "AETI moyen (mm)"),
            "volume_Mm3": tr("Volume (Mm³)", "Volume (Mm³)"),
            "p10_Mm3": tr("P10 (Mm³)", "P10 (Mm³)"), "p90_Mm3": tr("P90 (Mm³)", "P90 (Mm³)"),
        }),
        hide_index=True, width="stretch",
    )
    st.caption(tr("Chart and table source: `outputs/forecast_regional.csv` (hybrid production model).",
                  "Source du graphique et du tableau : `outputs/forecast_regional.csv` (modèle de production hybride)."))

    section(tr("Forecast maps", "Cartes de prévision"),
            tr("Gradient boosting (top) and LSTM (bottom) at +1, +3 and +6 months.",
               "Gradient boosting (haut) et LSTM (bas) à +1, +3 et +6 mois."))
    horizon_pick = st.radio(tr("Horizon", "Horizon"), [1, 3, 6], horizontal=True,
                            format_func=lambda h: tr(f"+{h} months", f"+{h} mois"))
    gb, _ = data.read_tif(f"forecast_aeti_h{horizon_pick}.tif")
    dl_arr, _ = data.read_tif(f"forecast_dl_aeti_h{horizon_pick}.tif")
    vmax = float(np.nanpercentile(gb, 99))
    a, b = st.columns(2)
    with a:
        fig = charts.map_figure(gb, s["lats"], s["lons"],
                                tr(f"Hybrid forecast +{horizon_pick} months", f"Prévision hybride +{horizon_pick} mois"),
                                charts.SEQ_BLUE, zmin=0, zmax=vmax, label=tr("mm/month", "mm/mois"), height=500)
        st.plotly_chart(fig, width="stretch")
        st.caption(tr(f"Source: `outputs/forecast_aeti_h{horizon_pick}.tif` (production hybrid model).",
                      f"Source : `outputs/forecast_aeti_h{horizon_pick}.tif` (modèle de production hybride)."))
    with b:
        fig = charts.map_figure(dl_arr, s["lats"], s["lons"],
                                tr(f"LSTM forecast +{horizon_pick} months", f"Prévision LSTM +{horizon_pick} mois"),
                                charts.SEQ_BLUE, zmin=0, zmax=vmax, label=tr("mm/month", "mm/mois"), height=500)
        st.plotly_chart(fig, width="stretch")
        st.caption(tr(f"Source: `outputs/forecast_dl_aeti_h{horizon_pick}.tif` (LSTM benchmark).",
                      f"Source : `outputs/forecast_dl_aeti_h{horizon_pick}.tif` (référence LSTM)."))
    callout(tr("Map interpretation", "Interprétation des cartes"),
            tr("Maps are scenario forecasts for the vegetation mask, not parcel-level advice. "
               "The production forecast is the hybrid model; the LSTM map is shown for comparison only.",
               "Les cartes sont des prévisions de scénario pour le masque de végétation, pas des conseils à la "
               "parcelle. La prévision de production est le modèle hybride ; la carte LSTM n'est montrée que pour comparaison."))

    with st.expander(tr("LSTM regional forecast (outputs/forecast_dl_regional.csv)",
                        "Prévision régionale LSTM (outputs/forecast_dl_regional.csv)")):
        st.dataframe(
            dlfc.rename(columns={
                "month": tr("Month", "Mois"), "mean_mm": tr("Mean AETI (mm)", "AETI moyen (mm)"),
                "volume_Mm3": tr("Volume (Mm³)", "Volume (Mm³)"),
            }),
            hide_index=True, width="stretch",
        )
        st.caption(tr("Source: `outputs/forecast_dl_regional.csv` — LSTM benchmark volumes for comparison only.",
                      "Source : `outputs/forecast_dl_regional.csv` — volumes de référence LSTM, pour comparaison uniquement."))



# ---------------------------------------------------------------- interactive
with tabs[3]:
    section(tr("The interactive scenario model", "Le modèle de scénario interactif"),
            tr("A smaller boosting model trained on demand so users can enter values.",
               "Un modèle de boosting plus petit, entraîné à la demande, pour saisir des valeurs."))
    st.markdown(tr(
        "The production model needs lagged ET, rolling means and neighbourhood context that a user cannot type in. "
        "The app therefore trains a **surrogate HistGradientBoosting model** from the same cube, using only controllable "
        "inputs: location, target month, horizon, and rainfall / reference ET / NPP / recent-AETI anomalies. "
        "**Why this type?** Same reason as the production booster: fast, handles non-linear tabular relations, good with limited features. "
        "It is retrained on all data for prediction, while its metrics below come from the same 12-month hold-out logic.",
        "Le modèle de production a besoin d'ET retardée, de moyennes glissantes et d'un contexte de voisinage qu'un "
        "utilisateur ne peut pas saisir. L'application entraîne donc un **modèle de substitution HistGradientBoosting** "
        "à partir du même cube, en n'utilisant que des entrées contrôlables : lieu, mois cible, horizon et anomalies "
        "de pluie / ET de référence / NPP / AETI récente. **Pourquoi ce type ?** Comme le booster de production : rapide, gère les relations tabulaires non linéaires, adapté à peu de variables. "
        "Il est réentraîné sur toutes les données pour la prédiction, tandis que ses métriques ci-dessous proviennent de la même logique de validation sur 12 mois.",
    ))
    if st.button(tr("Train and show interactive model metrics", "Entraîner et afficher les métriques du modèle interactif"),
                 type="primary"):
        from aquasense.model import get_model
        with st.spinner(tr("Training the interactive scenario model (first load only)…",
                           "Entraînement du modèle de scénario interactif (premier chargement uniquement)…")):
            b = get_model()
        st.success(tr(f"Trained on {b.n_train:,} rows; evaluated on {b.n_test:,} hold-out rows.",
                      f"Entraîné sur {b.n_train:,} lignes ; évalué sur {b.n_test:,} lignes de validation."))
        st.dataframe(b.metrics.rename(columns=metric_columns()), hide_index=True, width="stretch")
        a, c = st.columns(2)
        with a:
            imp = b.importance.head(12).iloc[::-1]
            fig = go.Figure(go.Bar(x=imp.importance, y=imp.feature, orientation="h", marker_color="#1d7874"))
            fig.update_layout(xaxis_title=tr("Increase in hold-out RMSE when shuffled",
                                             "Augmentation du RMSE de validation après permutation"))
            st.plotly_chart(charts._layout(fig, tr("Permutation importance", "Importance par permutation"), 390),
                            width="stretch")
        with c:
            st.markdown(tr(
                f"""
                **Uncertainty range:** P10–P90 residual band = `{b.residual_q10:+.2f}` to `{b.residual_q90:+.2f}` mm/month  
                **Training rows:** `{b.n_train:,}`  
                **Hold-out rows:** `{b.n_test:,}`  
                **Features:** `{b.n_features}`
                """,
                f"""
                **Plage d'incertitude :** bande résiduelle P10–P90 = `{b.residual_q10:+.2f}` à `{b.residual_q90:+.2f}` mm/mois  
                **Lignes d'entraînement :** `{b.n_train:,}`  
                **Lignes de validation :** `{b.n_test:,}`  
                **Variables :** `{b.n_features}`
                """,
            ))
            callout(tr("Use it for direction, not precision", "À utiliser pour la direction, pas la précision"),
                    tr("The surrogate is transparent and instant, but it has "
                       "less context than the production model. Use it to compare scenarios, then read the production "
                       "forecast for the official six-month view.",
                       "Le modèle de substitution est transparent et instantané, mais il a "
                       "moins de contexte que le modèle de production. Utilisez-le pour comparer des scénarios, puis "
                       "lisez la prévision de production pour la vue officielle à six mois."), "warn")
    else:
        callout(tr("On-demand training", "Entraînement à la demande"),
                tr("Click the button to fit the interactive model. It is cached for the rest of the "
                   "session; the Predict page uses the same cached model.",
                   "Cliquez sur le bouton pour ajuster le modèle interactif. Il est mis en cache pour le reste de la "
                   "session ; la page Prédire utilise le même modèle en cache."))

    st.page_link("app_pages/predict.py", label=tr("Open the scenario predictor", "Ouvrir le prédicteur de scénario"),
                 icon="🔮")

with st.expander(tr("📁 Files used on this page", "📁 Fichiers utilisés sur cette page")):
    st.markdown(
        tr(
            """
        | File | Role on this page |
        |---|---|
        | `outputs/forecast_backtest.csv` | Hold-out RMSE/MAE and skill per horizon for the production hybrid model (Morocco). |
        | `outputs/dl_vs_gboost_backtest.csv` | LSTM vs gradient-boosting comparison on the same hold-out (Morocco). |
        | `outputs/forecast_regional.csv` | Six monthly production forecast volumes with P10/P90 bounds (Morocco). |
        | `outputs/forecast_dl_regional.csv` | LSTM benchmark regional volumes (Morocco). |
        | `outputs/forecast_aeti_h1.tif` … `h6.tif` | Production forecast AETI maps, horizons +1 to +6 months (Morocco). |
        | `outputs/forecast_dl_aeti_h1.tif` … `h6.tif` | LSTM benchmark forecast maps (Morocco). |
        | `data/cube.npz` | Source cube for the interactive surrogate trained on this page (Morocco). |
        | `data/interactive_model.joblib` | Cached interactive surrogate model. |
        """,
            """
        | Fichier | Rôle sur cette page |
        |---|---|
        | `outputs/forecast_backtest.csv` | RMSE/MAE et compétence de validation par horizon pour le modèle hybride de production (Maroc). |
        | `outputs/dl_vs_gboost_backtest.csv` | Comparaison LSTM vs gradient boosting sur la même validation (Maroc). |
        | `outputs/forecast_regional.csv` | Six volumes mensuels de prévision de production avec bornes P10/P90 (Maroc). |
        | `outputs/forecast_dl_regional.csv` | Volumes régionaux de référence LSTM (Maroc). |
        | `outputs/forecast_aeti_h1.tif` … `h6.tif` | Cartes AETI de prévision de production, horizons +1 à +6 mois (Maroc). |
        | `outputs/forecast_dl_aeti_h1.tif` … `h6.tif` | Cartes de prévision de référence LSTM (Maroc). |
        | `data/cube.npz` | Cube source du modèle de substitution interactif entraîné sur cette page (Maroc). |
        | `data/interactive_model.joblib` | Modèle de substitution interactif mis en cache. |
        """,
        )
    )

glossary()
source_note(
    tr("Morocco-wide metrics/tables/maps come from `outputs/forecast_backtest.csv`, `outputs/dl_vs_gboost_backtest.csv`, "
       "`outputs/forecast_regional.csv`, `outputs/forecast_dl_regional.csv`, and `outputs/forecast*_aeti_h*.tif`. "
       "Haouz (ConvLSTM + Sentinel-2) results are in the separate “Haouz (ConvLSTM)” page (`outputs_haouz/`, `data_haouz/`).",
       "Les métriques/tableaux/cartes du Maroc proviennent de `outputs/forecast_backtest.csv`, `outputs/dl_vs_gboost_backtest.csv`, "
       "`outputs/forecast_regional.csv`, `outputs/forecast_dl_regional.csv` et `outputs/forecast*_aeti_h*.tif`. "
       "Les résultats Haouz (ConvLSTM + Sentinel-2) sont sur la page séparée « Haouz (ConvLSTM) » (`outputs_haouz/`, `data_haouz/`).")
)
