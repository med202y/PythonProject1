"""Page 1 — the problem, the data and the proposed solution."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from aquasense import data
from aquasense.i18n import tr
from aquasense.ui import callout, card, glossary, hero, section, source_note, stat_strip

s = data.summary()
area = data.mask_area_km2()
wp = data.read_csv("water_productivity_summary.csv")
critical = wp.loc[wp.wp_class.str.contains("CRITICAL"), "area_km2"].iloc[0]
fc = data.read_csv("forecast_regional.csv")
next_volume = fc.volume_Mm3.iloc[0]

hero(
    tr("Morocco · agricultural water intelligence", "Maroc · intelligence sur l'eau agricole"),
    tr("See where water is used, where it is wasted, and what comes next.",
       "Voyez où l'eau est utilisée, où elle est gaspillée, et ce qui nous attend."),
    tr("Morocco AquaSense turns open FAO WaPOR v3 satellite data into a monthly picture of "
       "crop water consumption, water stress and water productivity — then forecasts the next six months "
       "and lets you test rainfall, heat and crop-vigour scenarios.",
       "Morocco AquaSense transforme les données satellitaires ouvertes FAO WaPOR v3 en une image mensuelle "
       "de la consommation d'eau des cultures, du stress hydrique et de la productivité de l'eau — puis "
       "prévoit les six prochains mois et vous permet de tester des scénarios de pluie, de chaleur et de vigueur des cultures."),
    [tr("2018 – 2026", "2018 – 2026"), tr("~2.5 km grid", "grille ~2,5 km"),
     tr("Monthly AETI", "AETI mensuel"), tr("6-month forecast", "prévision à 6 mois"),
     tr("Open data", "données ouvertes")],
)

stat_strip([
    (f"{s['months']}", tr("months of satellite data", "mois de données satellitaires"),
     tr(f"{s['first']} to {s['last']}", f"{s['first']} à {s['last']}")),
    (f"{s['pixels']:,}", tr("vegetated pixels analysed", "pixels végétalisés analysés"),
     tr(f"{area:,.0f} km² mask", f"masque de {area:,.0f} km²")),
    (f"{critical:,.0f} km²", tr("critical water-productivity area", "surface critique de productivité de l'eau"),
     tr("WP falling while ET does not", "WP en baisse sans baisse de l'ET")),
    (f"{next_volume:,.0f} Mm³", tr("forecast water use next month", "usage d'eau prévu le mois prochain"),
     str(fc.month.iloc[0])),
])

section(tr("The problem", "Le problème"),
        tr("Water is being consumed faster than it can be measured, explained or replaced.",
           "L'eau est consommée plus vite qu'elle ne peut être mesurée, expliquée ou remplacée."))
c1, c2, c3, c4 = st.columns(4)
with c1:
    card("🕳️", tr("Invisible consumption", "Consommation invisible"),
         tr("Agricultural water use is distributed across millions of fields. Metering is sparse, so the "
            "true volume consumed by crops is rarely visible at regional scale.",
            "L'usage agricole de l'eau est réparti sur des millions de parcelles. Les compteurs sont rares, "
            "si bien que le volume réel consommé par les cultures est rarement visible à l'échelle régionale."))
with c2:
    card("🌡️", tr("Drought and heat", "Sécheresse et chaleur"),
         tr("Rainfall is highly variable and reference evapotranspiration is rising. A dry month does not "
            "automatically mean low water use — irrigated crops can keep consuming at full rate.",
            "Les précipitations sont très variables et l'évapotranspiration de référence augmente. Un mois sec "
            "ne signifie pas automatiquement une faible consommation d'eau — les cultures irriguées peuvent continuer à consommer à plein régime."))
with c3:
    card("📉", tr("Productivity loss", "Perte de productivité"),
         tr("More water does not always mean more biomass. When water productivity falls while ET stays "
            "flat, water is being spent without an economic or agronomic return.",
            "Plus d'eau ne signifie pas toujours plus de biomasse. Lorsque la productivité de l'eau baisse "
            "alors que l'ET reste stable, l'eau est dépensée sans retour économique ni agronomique."))
with c4:
    card("🐢", tr("Slow diagnosis", "Diagnostic tardif"),
         tr("By the time a hotspot appears in statistics, the season is over. Managers need early, "
            "spatially explicit signals and a way to test what-if scenarios.",
            "Lorsqu'un point chaud apparaît dans les statistiques, la saison est déjà terminée. Les gestionnaires "
            "ont besoin de signaux précoces et spatialisés et d'un moyen de tester des scénarios prospectifs."))

section(tr("The proposed solution", "La solution proposée"),
        tr("A reproducible pipeline from open satellite data to a decision-support screen.",
           "Une chaîne reproductible, des données satellitaires ouvertes à un écran d'aide à la décision."))
st.markdown(
    tr(
        """
    <div class="aq-flow">
      <div class="step"><div class="n">STEP 01</div><strong>Acquire</strong>
        <span>Download WaPOR AETI, rainfall, reference ET, NPP and GBWP for Morocco.</span></div>
      <div class="step"><div class="n">STEP 02</div><strong>Build cube</strong>
        <span>Clip remote COGs, resample to a 0.025° grid, cache layers and assemble a monthly cube.</span></div>
      <div class="step"><div class="n">STEP 03</div><strong>Forecast</strong>
        <span>Combine per-pixel climatology with gradient boosting; benchmark against an LSTM.</span></div>
      <div class="step"><div class="n">STEP 04</div><strong>Diagnose</strong>
        <span>Robust anomaly z-scores, water-stress months and Theil–Sen trends in water productivity.</span></div>
      <div class="step"><div class="n">STEP 05</div><strong>Act</strong>
        <span>Rank hotspots and let users test rainfall, heat, NPP and recent-ET scenarios.</span></div>
    </div>
    """,
        """
    <div class="aq-flow">
      <div class="step"><div class="n">ÉTAPE 01</div><strong>Acquérir</strong>
        <span>Télécharger AETI, précipitations, ET de référence, NPP et GBWP de WaPOR pour le Maroc.</span></div>
      <div class="step"><div class="n">ÉTAPE 02</div><strong>Construire le cube</strong>
        <span>Découper les COG distants, rééchantillonner sur une grille de 0,025°, mettre en cache et assembler un cube mensuel.</span></div>
      <div class="step"><div class="n">ÉTAPE 03</div><strong>Prévoir</strong>
        <span>Combiner la climatologie par pixel avec le gradient boosting ; comparer à un LSTM.</span></div>
      <div class="step"><div class="n">ÉTAPE 04</div><strong>Diagnostiquer</strong>
        <span>Scores z robustes, mois de stress hydrique et tendances de Theil–Sen de la productivité de l'eau.</span></div>
      <div class="step"><div class="n">ÉTAPE 05</div><strong>Agir</strong>
        <span>Classer les points chauds et tester des scénarios de pluie, chaleur, NPP et ET récente.</span></div>
    </div>
    """,
    ),
    unsafe_allow_html=True,
)

section(tr("What you can do in this app", "Ce que vous pouvez faire dans cette application"),
        tr("Four linked views, one consistent dataset.", "Quatre vues liées, un seul jeu de données cohérent."))
c1, c2, c3, c4 = st.columns(4)
with c1:
    card("📊", tr("Analysis", "Analyse"),
         tr("Explore 107 months of water use, rainfall and demand; map water-productivity classes, "
            "stress months, anomaly frequency and priority hotspots.",
            "Explorez 107 mois d'usage de l'eau, de pluie et de demande ; cartographiez les classes de "
            "productivité, les mois de stress, la fréquence des anomalies et les points chauds prioritaires."))
with c2:
    card("🧠", tr("Models & metrics", "Modèles & métriques"),
         tr("See why gradient boosting was chosen over an LSTM, compare hold-out RMSE and skill, "
            "and inspect the six monthly forecast maps and volumes.",
            "Découvrez pourquoi le gradient boosting a été préféré au LSTM, comparez le RMSE et la compétence "
            "sur l'échantillon de validation, et examinez les six cartes et volumes de prévision."))
with c3:
    card("🔮", tr("Scenario predictor", "Prédicteur de scénario"),
         tr("Choose a location and month, change rainfall / reference ET / NPP / recent ET, and get "
            "an instant AETI estimate with an uncertainty range.",
            "Choisissez un lieu et un mois, modifiez la pluie / l'ET de référence / la NPP / l'ET récente, "
            "et obtenez une estimation instantanée de l'AETI avec une plage d'incertitude."))
with c4:
    card("🗺️", tr("Hotspots", "Points chauds"),
         tr("Filter the ranked hotspot table to find places where water productivity is falling and "
            "stress or anomalies are recurring.",
            "Filtrez le tableau classé des points chauds pour trouver les lieux où la productivité de l'eau "
            "baisse et où le stress ou les anomalies se répètent."))

section(tr("Study area and data", "Zone d'étude et données"),
        tr("Transparent inputs, no proprietary API key.", "Des entrées transparentes, sans clé API propriétaire."))
left, right = st.columns([1.15, 1])
with left:
    st.markdown(
        tr(
            f"""
        **Domain:** Morocco bounding box `(-13.5, 27.6, -0.9, 36.0)`  
        **Working grid:** {s['ny']} × {s['nx']} cells at 0.025° (~2.5 km)  
        **Period:** {s['first']} to {s['last']} ({s['months']} months)  
        **Annual series:** {s['years'][0]}–{s['years'][1]}  
        **Source:** [FAO WaPOR v3](https://www.fao.org/wapor) — level L1, 300 m, read remotely as COGs.
        """,
            f"""
        **Domaine :** emprise du Maroc `(-13.5, 27.6, -0.9, 36.0)`  
        **Grille de travail :** {s['ny']} × {s['nx']} cellules à 0,025° (~2,5 km)  
        **Période :** {s['first']} à {s['last']} ({s['months']} mois)  
        **Série annuelle :** {s['years'][0]}–{s['years'][1]}  
        **Source :** [FAO WaPOR v3](https://www.fao.org/wapor) — niveau L1, 300 m, lu à distance en COG.
        """,
        )
    )
    st.markdown(
        tr(
            """
        | Variable | What it tells us | Unit |
        |---|---|---|
        | **AETI** | Actual crop water consumption + interception | mm/month |
        | **PCP** | Rainfall | mm/month |
        | **RET** | Reference evapotranspiration (atmospheric demand) | mm/month |
        | **NPP** | Net primary production (crop vigour) | gC/m²/month |
        | **GBWP** | Gross biomass water productivity | kg/m³ |
        """,
            """
        | Variable | Ce qu'elle indique | Unité |
        |---|---|---|
        | **AETI** | Consommation réelle d'eau des cultures + interception | mm/mois |
        | **PCP** | Précipitations | mm/mois |
        | **RET** | Évapotranspiration de référence (demande atmosphérique) | mm/mois |
        | **NPP** | Production primaire nette (vigueur des cultures) | gC/m²/mois |
        | **GBWP** | Productivité brute de l'eau en biomasse | kg/m³ |
        """,
        )
    )
with right:
    callout(
        tr("Why AETI?", "Pourquoi l'AETI ?"),
        tr("Actual evapotranspiration is the closest satellite observable to agricultural water <em>consumption</em>. "
           "It captures both rainfall-fed and irrigated fields, and it can be compared with atmospheric demand (RET) "
           "to identify stress.",
           "L'évapotranspiration réelle est l'observable satellitaire la plus proche de la <em>consommation</em> "
           "d'eau agricole. Elle couvre à la fois les parcelles alimentées par la pluie et les parcelles irriguées, "
           "et peut être comparée à la demande atmosphérique (RET) pour identifier le stress."),
    )
    callout(
        tr("Why water productivity?", "Pourquoi la productivité de l'eau ?"),
        tr("GBWP links biomass produced to water consumed. A declining trend is a warning that the same water is "
           "delivering less output — a more actionable signal than ET alone.",
           "La GBWP relie la biomasse produite à l'eau consommée. Une tendance à la baisse signale que la même "
           "quantité d'eau produit moins — un signal plus exploitable que l'ET seule."),
        "warn",
    )
    callout(
        tr("Important caveat", "Mise en garde importante"),
        tr("The 2023 WaPOR land-cover layer was unavailable (HTTP 404) during this build, so the crop mask is a "
           "productive-vegetation proxy based on mean NPP. Re-run the downloader when the layer is published.",
           "La couche d'occupation des sols WaPOR 2023 était indisponible (HTTP 404) lors de cette construction ; "
           "le masque de cultures est donc un proxy de végétation productive basé sur la NPP moyenne. Relancez le "
           "téléchargeur lorsque la couche sera publiée."),
        "danger",
    )

section(tr("Headline signals from the last run", "Signaux clés de la dernière exécution"),
        tr("All values below are read live from the files in outputs/.",
           "Toutes les valeurs ci-dessous sont lues en direct depuis les fichiers de outputs/."))
a, b = st.columns([1, 1.15])
with a:
    st.markdown(tr("**Water-productivity classes (2018–2025)**",
                   "**Classes de productivité de l'eau (2018–2025)**"))
    st.dataframe(
        wp.rename(columns={
            "wp_class": tr("Class", "Classe"), "pixels": tr("Pixels", "Pixels"),
            "area_km2": tr("Area (km²)", "Surface (km²)"), "share_pct": tr("Share (%)", "Part (%)"),
        }),
        hide_index=True, width="stretch",
    )
with b:
    st.markdown(tr("**Six-month production forecast**", "**Prévision de production à six mois**"))
    show = fc.copy()
    show["month"] = show["month"].astype(str)
    st.dataframe(
        show.rename(columns={
            "month": tr("Month", "Mois"), "mean_mm": tr("Mean AETI (mm)", "AETI moyen (mm)"),
            "volume_Mm3": tr("Volume (Mm³)", "Volume (Mm³)"),
            "p10_Mm3": tr("P10 (Mm³)", "P10 (Mm³)"), "p90_Mm3": tr("P90 (Mm³)", "P90 (Mm³)"),
        }),
        hide_index=True, width="stretch",
    )
    st.caption(tr(
        "Source: `outputs/forecast_regional.csv` — six-month hybrid production forecast.",
        "Source : `outputs/forecast_regional.csv` — prévision de production hybride à six mois.",
    ))

callout(
    tr("How to read the numbers", "Comment lire les chiffres"),
    tr("Volumes are pixel-area × AETI across the vegetation mask. They are indicative and designed for relative "
       "comparison and prioritisation — not for official water accounting.",
       "Les volumes correspondent à la surface des pixels × AETI sur le masque de végétation. Ils sont indicatifs "
       "et destinés à la comparaison relative et à la priorisation — pas à la comptabilité officielle de l'eau."),
)

glossary()
source_note(
    tr("Data: FAO WaPOR v3 (open). Pipeline: Python, rasterio, scikit-learn, PyTorch. "
       "All layers were downloaded directly from the WaPOR mapset service; see README.md for the full method.",
       "Données : FAO WaPOR v3 (ouvertes). Chaîne : Python, rasterio, scikit-learn, PyTorch. "
       "Toutes les couches ont été téléchargées directement depuis le service WaPOR ; voir README.md pour la méthode complète.")
)
