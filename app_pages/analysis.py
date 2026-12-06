"""Page 2 — exploratory analysis of water use, productivity, hotspots and anomalies."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from aquasense import charts, data
from aquasense.i18n import tr
from aquasense.ui import callout, glossary, hero, section, source_note

s = data.summary()
d = data.load_cube()
crop = d["crop"]
ts = data.monthly_means()
annual = data.annual_means()
wp = data.read_csv("water_productivity_summary.csv")
hot = data.read_csv("hotspots_top2000.csv")
events = data.read_csv("anomaly_events_recent.csv")

WP_LABELS = {
    "stable": ("Stable", "Stable"),
    "WP declining": ("WP declining", "WP en baisse"),
    "CRITICAL: WP down, ET not down": ("Critical: WP down, ET not down", "Critique : WP en baisse, ET stable"),
    "WP improving": ("WP improving", "WP en hausse"),
}


def wp_label(name: str) -> str:
    en, fr = WP_LABELS.get(name, (name, name))
    return tr(en, fr)


hero(
    tr("Analysis", "Analyse"),
    tr("Where is water used, where is it stressed, and where is productivity slipping?",
       "Où l'eau est-elle utilisée, où est-elle sous stress, et où la productivité recule-t-elle ?"),
    tr("Explore the full 2018–2026 record: monthly water use and climate, water-productivity trends, "
       "priority hotspots and recent anomalies. Every chart is computed from data/cube.npz and the files in outputs/.",
       "Explorez toute la période 2018–2026 : usage mensuel de l'eau et climat, tendances de productivité, "
       "points chauds prioritaires et anomalies récentes. Chaque graphique est calculé à partir de data/cube.npz et des fichiers de outputs/."),
    [tr("Observed AETI", "AETI observé"), tr("Seasonality", "Saisonnalité"),
     tr("WP trends", "Tendances WP"), tr("Hotspots", "Points chauds"), tr("Anomalies", "Anomalies")],
)

mean_aeti = float(np.nanmean(ts.AETI))
mean_pcp = float(np.nanmean(ts.Rainfall))
critical_area = float(wp.loc[wp.wp_class.str.contains("CRITICAL"), "area_km2"].iloc[0])
n_priority = int((hot.priority_0_4 >= 3).sum())
cols = st.columns(4)
cols[0].metric(tr("Mean AETI", "AETI moyen"), f"{mean_aeti:.1f} mm/{tr('month', 'mois')}",
               help=tr("Average over all vegetation pixels and months", "Moyenne sur tous les pixels de végétation et tous les mois"))
cols[1].metric(tr("Mean rainfall", "Précipitations moyennes"), f"{mean_pcp:.1f} mm/{tr('month', 'mois')}",
               help=tr("Average over all vegetation pixels and months", "Moyenne sur tous les pixels de végétation et tous les mois"))
cols[2].metric(tr("Critical WP area", "Surface WP critique"), f"{critical_area:,.0f} km²",
               help=tr("WP falling significantly while ET does not fall", "WP en baisse significative alors que l'ET ne baisse pas"))
cols[3].metric(tr("Priority ≥ 3 hotspots", "Points chauds de priorité ≥ 3"), f"{n_priority:,}",
               help=tr("Pixels in the top two priority classes", "Pixels des deux classes de priorité les plus hautes"))

tabs = st.tabs([tr("💧 Water use & climate", "💧 Usage de l'eau & climat"),
                tr("🌾 Water productivity", "🌾 Productivité de l'eau"),
                tr("🔥 Hotspots", "🔥 Points chauds"),
                tr("⚠️ Anomalies", "⚠️ Anomalies")])

# ---------------------------------------------------------------- water use
with tabs[0]:
    section(tr("Monthly water use", "Usage mensuel de l'eau"),
            tr("Mean AETI across the vegetation mask, with a 12-month rolling mean.",
               "AETI moyen sur le masque de végétation, avec une moyenne glissante sur 12 mois."))
    ts["AETI 12-month mean"] = ts.AETI.rolling(12, min_periods=6).mean()
    fig = charts.series_figure(
        ts, ["AETI", "AETI 12-month mean"],
        tr("Crop water consumption (AETI)", "Consommation d'eau des cultures (AETI)"),
        tr("mm/month", "mm/mois"), 400,
        labels=[tr("AETI", "AETI"), tr("AETI 12-month mean", "Moyenne AETI sur 12 mois")],
    )
    fig.update_traces(selector=dict(name=tr("AETI", "AETI")), line=dict(width=1.2, color="#8cc0cd"))
    fig.update_traces(selector=dict(name=tr("AETI 12-month mean", "Moyenne AETI sur 12 mois")),
                      line=dict(width=3, color="#0b3c5d"))
    st.plotly_chart(fig, width="stretch")

    left, right = st.columns(2)
    with left:
        fig = charts.series_figure(
            ts, ["Rainfall", "Reference ET"],
            tr("Rainfall and atmospheric demand", "Précipitations et demande atmosphérique"),
            tr("mm/month", "mm/mois"), 380,
            labels=[tr("Rainfall", "Précipitations"), tr("Reference ET", "ET de référence")],
        )
        st.plotly_chart(fig, width="stretch")
    with right:
        seasonal = ts.assign(month_no=ts.month.dt.month).groupby("month_no")[["AETI", "Rainfall", "Reference ET"]].mean()
        fig = go.Figure()
        fig.add_trace(go.Bar(x=seasonal.index, y=seasonal["Reference ET"],
                             name=tr("Reference ET", "ET de référence"), marker_color="#e6b85c"))
        fig.add_trace(go.Bar(x=seasonal.index, y=seasonal["AETI"], name="AETI", marker_color="#1d7874"))
        fig.add_trace(go.Scatter(x=seasonal.index, y=seasonal["Rainfall"],
                                 name=tr("Rainfall", "Précipitations"), mode="lines+markers",
                                 line=dict(color="#4f8fbf", width=2.5)))
        fig.update_layout(barmode="group", xaxis=dict(tickmode="array", tickvals=list(range(1, 13)),
                                                      ticktext=["J", "F", "M", "A", "M", "J", "J", "A", "S", "O", "N", "D"]),
                          yaxis_title=tr("mm/month", "mm/mois"), title=tr("Average seasonal cycle", "Cycle saisonnier moyen"))
        fig = charts._layout(fig, "", 380)
        st.plotly_chart(fig, width="stretch")

    section(tr("Annual totals", "Totaux annuels"),
            tr("AETI is an annual sum; GBWP is the annual biomass produced per cubic metre of water.",
               "L'AETI est une somme annuelle ; la GBWP est la biomasse annuelle produite par mètre cube d'eau."))
    a, b = st.columns(2)
    with a:
        fig = charts.bar_figure(annual.year, annual.AETI, tr("Annual AETI", "AETI annuel"),
                                tr("mm/year", "mm/an"), "#1d7874", 340)
        st.plotly_chart(fig, width="stretch")
    with b:
        fig = charts.bar_figure(annual.year, annual.GBWP,
                                tr("Annual gross biomass water productivity", "Productivité annuelle brute de l'eau en biomasse"),
                                "kg/m³", "#d98e04", 340)
        st.plotly_chart(fig, width="stretch")

    section(tr("Average spatial pattern", "Répartition spatiale moyenne"),
            tr("Mean AETI over 2018–2026 inside the vegetation mask.",
               "AETI moyen sur 2018–2026 à l'intérieur du masque de végétation."))
    mean_map = np.where(crop, np.nanmean(d["aeti"], 0), np.nan)
    fig = charts.map_figure(mean_map, d["lats"], d["lons"],
                            tr("Mean AETI, 2018–2026", "AETI moyen, 2018–2026"), charts.SEQ_BLUE,
                            label=tr("mm/month", "mm/mois"), height=560)
    st.plotly_chart(fig, width="stretch")

# ---------------------------------------------------------------- water productivity
with tabs[1]:
    section(tr("Water-productivity trajectory", "Trajectoire de la productivité de l'eau"),
            tr("Annual GBWP trends, 2018–2025, classified by Theil–Sen slope and Mann–Kendall significance.",
               "Tendances annuelles de la GBWP, 2018–2025, classées par pente de Theil–Sen et significativité de Mann–Kendall."))
    left, right = st.columns([1, 1.25])
    with left:
        labels = wp.wp_class.map(wp_label)
        colors = ["#9bb7a5", "#e6b85c", "#c8553d", "#4f8fbf"]
        fig = go.Figure(go.Bar(
            x=wp.share_pct, y=labels, orientation="h", marker_color=colors,
            text=[f"{v:.1f}%" for v in wp.share_pct], textposition="outside",
            customdata=wp.area_km2,
            hovertemplate=tr("%{y}<br>%{x:.1f}% · %{customdata:,.0f} km²<extra></extra>",
                             "%{y}<br>%{x:.1f}% · %{customdata:,.0f} km²<extra></extra>"),
        ))
        fig.update_layout(xaxis_title=tr("Share of mapped area (%)", "Part de la surface cartographiée (%)"),
                          yaxis=dict(autorange="reversed"))
        fig = charts._layout(fig, tr("Area share by WP class", "Part de surface par classe de WP"), 340)
        st.plotly_chart(fig, width="stretch")
    with right:
        show = wp.copy()
        show["wp_class"] = show.wp_class.map(wp_label)
        st.dataframe(
            show.rename(columns={
                "wp_class": tr("Class", "Classe"), "pixels": tr("Pixels", "Pixels"),
                "area_km2": tr("Area (km²)", "Surface (km²)"), "share_pct": tr("Share (%)", "Part (%)"),
            }),
            hide_index=True, width="stretch",
        )
        callout(tr("The critical class", "La classe critique"),
                tr("These pixels combine a significant decline in GBWP with an ET trend that is not "
                   "falling. That is the signature of water being spent without a matching gain in biomass.",
                   "Ces pixels combinent une baisse significative de la GBWP avec une tendance de l'ET qui ne "
                   "baisse pas. C'est la signature d'une eau dépensée sans gain équivalent en biomasse."), "warn")

    a, b = st.columns(2)
    with a:
        arr, _ = data.read_tif("wp_trend_pct_per_yr.tif")
        fig = charts.map_figure(np.where(crop, arr, np.nan), d["lats"], d["lons"],
                                tr("GBWP trend (% of mean per year)", "Tendance GBWP (% de la moyenne par an)"),
                                charts.DIVERGING, zmin=-8, zmax=8, label=tr("%/year", "%/an"), height=520)
        st.plotly_chart(fig, width="stretch")
    with b:
        arr, _ = data.read_tif("wp_class.tif")
        fig = charts.map_figure(arr, d["lats"], d["lons"],
                                tr("Water-productivity class", "Classe de productivité de l'eau"),
                                label=tr("class", "classe"), categorical="wp_class", height=520)
        st.plotly_chart(fig, width="stretch")

    section(tr("Where the critical pixels are", "Où se trouvent les pixels critiques"),
            tr("Top rows from the ranked hotspot table.", "Premières lignes du tableau classé des points chauds."))
    crit = hot[hot.wp_class == 2].sort_values("wp_pct_per_yr").head(50)
    st.dataframe(
        crit[["lat", "lon", "wp_pct_per_yr", "wp_p", "aeti_slope_mm_yr", "stress_months_last12", "priority_0_4"]]
        .round(3).rename(columns={
            "wp_pct_per_yr": tr("WP trend (%/yr)", "Tendance WP (%/an)"), "wp_p": tr("p-value", "valeur p"),
            "aeti_slope_mm_yr": tr("AETI slope (mm/yr)", "Pente AETI (mm/an)"),
            "stress_months_last12": tr("Stress months", "Mois de stress"),
            "priority_0_4": tr("Priority", "Priorité"),
        }),
        hide_index=True, width="stretch",
    )

# ---------------------------------------------------------------- hotspots
with tabs[2]:
    section(tr("Priority hotspots", "Points chauds prioritaires"),
            tr("A 0–4 heuristic combining WP decline, critical class, recent stress months and anomaly frequency.",
               "Heuristique de 0 à 4 combinant la baisse de WP, la classe critique, les mois de stress récents et la fréquence des anomalies."))
    left, right = st.columns([0.3, 1.7])
    with left:
        min_prio = st.slider(tr("Minimum priority", "Priorité minimale"), 0, 4, 3, key="hot_min")
        classes = st.multiselect(
            tr("WP class", "Classe de WP"), [0, 1, 2, 3], default=[1, 2, 3],
            format_func=lambda x: {
                0: tr("Stable", "Stable"), 1: tr("Declining", "En baisse"),
                2: tr("Critical", "Critique"), 3: tr("Improving", "En hausse"),
            }[x],
        )
        max_rows = st.slider(tr("Rows in table", "Lignes du tableau"), 50, 2000, 250, step=50)
    filt = hot[(hot.priority_0_4 >= min_prio) & (hot.wp_class.isin(classes))]
    with right:
        arr, _ = data.read_tif("priority.tif")
        fig = charts.map_figure(arr, d["lats"], d["lons"],
                                tr("Priority score (0–4)", "Score de priorité (0–4)"),
                                label=tr("priority", "priorité"), categorical="priority", height=540)
        top = filt.head(600)
        if len(top):
            fig.add_trace(go.Scatter(
                x=top.lon, y=top.lat, mode="markers", name=tr("hotspots", "points chauds"),
                marker=dict(size=4, color="#7f0000", opacity=0.55, line=dict(width=0)),
                customdata=np.column_stack([top.priority_0_4, top.wp_pct_per_yr]),
                hovertemplate=tr(
                    "lon %{x:.2f} · lat %{y:.2f}<br>priority %{customdata[0]:.0f}<br>WP trend %{customdata[1]:.1f}%/yr<extra></extra>",
                    "lon %{x:.2f} · lat %{y:.2f}<br>priorité %{customdata[0]:.0f}<br>tendance WP %{customdata[1]:.1f}%/an<extra></extra>",
                ),
            ))
        st.plotly_chart(fig, width="stretch")

    st.markdown(tr(
        f"**{len(filt):,} pixels match the filters.** Showing the top {min(max_rows, len(filt)):,} by priority and WP decline.",
        f"**{len(filt):,} pixels correspondent aux filtres.** Affichage des {min(max_rows, len(filt)):,} premiers par priorité et baisse de WP.",
    ))
    table = filt.sort_values(["priority_0_4", "wp_pct_per_yr"], ascending=[False, True]).head(max_rows).copy()
    table["wp_class"] = table.wp_class.map({
        0: tr("Stable", "Stable"), 1: tr("Declining", "En baisse"),
        2: tr("Critical", "Critique"), 3: tr("Improving", "En hausse"),
    })
    st.dataframe(
        table[["lat", "lon", "priority_0_4", "wp_class", "wp_pct_per_yr", "wp_p", "aeti_slope_mm_yr",
               "stress_months_last12", "anomaly_months_last12"]].round(3)
        .rename(columns={
            "wp_pct_per_yr": tr("WP trend (%/yr)", "Tendance WP (%/an)"), "wp_p": "p",
            "aeti_slope_mm_yr": tr("AETI slope", "Pente AETI"),
            "stress_months_last12": tr("Stress months", "Mois de stress"),
            "anomaly_months_last12": tr("Anomaly months", "Mois d'anomalie"),
            "priority_0_4": tr("Priority", "Priorité"), "wp_class": tr("Class", "Classe"),
        }),
        hide_index=True, width="stretch", height=420,
    )
    callout(tr("Reading a hotspot row", "Lire une ligne de point chaud"),
            tr("A high priority can come from a steep WP decline, recurring stress, or repeated "
               "AETI anomalies. Check the component columns before interpreting the score as a causal signal.",
               "Une priorité élevée peut venir d'une forte baisse de WP, d'un stress récurrent ou d'anomalies "
               "AETI répétées. Vérifiez les colonnes composantes avant d'interpréter le score comme un signal causal."))

# ---------------------------------------------------------------- anomalies
with tabs[3]:
    section(tr("Recent anomalous pixel-months", "Pixels-mois anormaux récents"),
            tr("Robust monthly z-scores plus a multivariate Isolation Forest. The export is capped at the 5,000 strongest events.",
               "Scores z mensuels robustes et forêt d'isolement multivariée. L'export est limité aux 5 000 événements les plus forts."))
    arr, _ = data.read_tif("anomaly_freq_pct.tif")
    a, b = st.columns([1.3, 1])
    with a:
        fig = charts.map_figure(arr, d["lats"], d["lons"],
                                tr("Share of months flagged as anomalous", "Part des mois signalés comme anormaux"),
                                charts.SEQ_WARM, zmin=0, zmax=10,
                                label=tr("% of months", "% des mois"), height=500)
        st.plotly_chart(fig, width="stretch")
    with b:
        counts = events.groupby("month").size().reset_index(name="events")
        fig = charts.bar_figure(counts.month, counts.events,
                                tr("Flagged events by month", "Événements signalés par mois"),
                                tr("pixel-months", "pixels-mois"), "#c8553d", 330)
        fig.update_xaxes(tickangle=-45)
        st.plotly_chart(fig, width="stretch")
        st.markdown(tr(
            f"**{len(events):,} events** exported  \n"
            f"Months: `{events.month.min()}` to `{events.month.max()}`  \n"
            f"Largest month: **{counts.loc[counts.events.idxmax(), 'month']}** "
            f"({counts.events.max():,} pixels)",
            f"**{len(events):,} événements** exportés  \n"
            f"Mois : `{events.month.min()}` à `{events.month.max()}`  \n"
            f"Mois le plus fort : **{counts.loc[counts.events.idxmax(), 'month']}** "
            f"({counts.events.max():,} pixels)",
        ))

    months = ["All"] + sorted(events.month.unique().tolist())
    left, right = st.columns([0.35, 1.65])
    with left:
        pick = st.selectbox(tr("Month", "Mois"), months, key="ev_month",
                            format_func=lambda x: tr("All", "Tous") if x == "All" else x)
        pick_type = st.selectbox(tr("Type", "Type"), ["All"] + sorted(events.type.unique().tolist()),
                                 key="ev_type", format_func=lambda x: tr("All", "Tous") if x == "All" else x)
        min_z = st.slider(tr("Minimum |z(AETI)|", "|z(AETI)| minimum"),
                          0.0, 6.0, float(round(events.z_aeti.abs().quantile(0.5), 1)), 0.1)
    ev = events.copy()
    if pick != "All":
        ev = ev[ev.month == pick]
    if pick_type != "All":
        ev = ev[ev.type == pick_type]
    ev = ev[ev.z_aeti.abs() >= min_z]
    st.markdown(tr(f"**{len(ev):,} events** after filters.", f"**{len(ev):,} événements** après filtres."))
    st.dataframe(
        ev.head(500).rename(columns={
            "aeti_mm": tr("AETI (mm)", "AETI (mm)"), "z_aeti": tr("z AETI", "z AETI"),
            "z_pcp": tr("z rainfall", "z précipitations"), "z_relET": tr("z relative ET", "z ET relative"),
            "type": tr("Type", "Type"),
        }),
        hide_index=True, width="stretch", height=430,
    )

    with st.expander(tr("Static summary figure (stress_maps.png)", "Figure de synthèse statique (stress_maps.png)")):
        st.image(str(data.OUT / "stress_maps.png"), width="stretch")

glossary()
source_note(
    tr("Cube: `data/cube.npz` (AETI, rainfall, reference ET, NPP, GBWP, 2018–2026). "
       "Water productivity: `outputs/water_productivity_summary.csv`, `outputs/wp_trend_pct_per_yr.tif`, "
       "`outputs/wp_class.tif`. Hotspots: `outputs/hotspots_top2000.csv`, `outputs/priority.tif`. "
       "Anomalies: `outputs/anomaly_events_recent.csv`, `outputs/anomaly_freq_pct.tif`, "
       "`outputs/stress_maps.png`.",
       "Cube : `data/cube.npz` (AETI, précipitations, ET de référence, NPP, GBWP, 2018–2026). "
       "Productivité de l'eau : `outputs/water_productivity_summary.csv`, `outputs/wp_trend_pct_per_yr.tif`, "
       "`outputs/wp_class.tif`. Points chauds : `outputs/hotspots_top2000.csv`, `outputs/priority.tif`. "
       "Anomalies : `outputs/anomaly_events_recent.csv`, `outputs/anomaly_freq_pct.tif`, "
       "`outputs/stress_maps.png`.") 
)

with st.expander(tr("📁 Files used on this page", "📁 Fichiers utilisés sur cette page")):
    st.markdown(
        tr(
            """
        | File | Role on this page |
        |---|---|
        | `data/cube.npz` | Monthly cube and grid used for all time series, seasonal cycle and mean-AETI map. |
        | `outputs/water_productivity_summary.csv` | Area share of each WP class. |
        | `outputs/wp_trend_pct_per_yr.tif` | GBWP Theil–Sen trend map (% of mean per year). |
        | `outputs/wp_class.tif` | WP class map (stable / declining / critical / improving). |
        | `outputs/hotspots_top2000.csv` | Ranked hotspot table with priority scores. |
        | `outputs/priority.tif` | Priority score map (0–4). |
        | `outputs/anomaly_events_recent.csv` | Recent anomalous pixel-months (capped at 5,000). |
        | `outputs/anomaly_freq_pct.tif` | Share of months flagged as anomalous. |
        | `outputs/stress_maps.png` | Static summary figure. |
        """,
            """
        | Fichier | Rôle sur cette page |
        |---|---|
        | `data/cube.npz` | Cube mensuel et grille utilisés pour les séries temporelles, le cycle saisonnier et la carte AETI moyenne. |
        | `outputs/water_productivity_summary.csv` | Part de surface de chaque classe de WP. |
        | `outputs/wp_trend_pct_per_yr.tif` | Carte de tendance GBWP de Theil–Sen (% de la moyenne par an). |
        | `outputs/wp_class.tif` | Carte des classes de WP (stable / en baisse / critique / en hausse). |
        | `outputs/hotspots_top2000.csv` | Tableau classé des points chauds avec scores de priorité. |
        | `outputs/priority.tif` | Carte des scores de priorité (0–4). |
        | `outputs/anomaly_events_recent.csv` | Pixels-mois anormaux récents (limité à 5 000). |
        | `outputs/anomaly_freq_pct.tif` | Part des mois signalés comme anormaux. |
        | `outputs/stress_maps.png` | Figure de synthèse statique. |
        """,
        )
    )
