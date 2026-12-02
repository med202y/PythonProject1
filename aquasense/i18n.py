"""Bilingual UI helper: English source text with on-the-fly French translation."""
from __future__ import annotations

import streamlit as st

LANGS = {"en": "English", "fr": "Français"}

MONTHS_EN = ["January", "February", "March", "April", "May", "June",
             "July", "August", "September", "October", "November", "December"]
MONTHS_FR = ["Janvier", "Février", "Mars", "Avril", "Mai", "Juin",
             "Juillet", "Août", "Septembre", "Octobre", "Novembre", "Décembre"]

STRESS_FR = {
    "Low stress": "Faible stress",
    "Moderate stress": "Stress modéré",
    "High stress": "Fort stress",
}
WP_CLASS_FR = {
    "Stable": "Stable",
    "Declining": "En baisse",
    "Critical": "Critique",
    "Improving": "En hausse",
}


def get_lang() -> str:
    return st.session_state.get("lang", "en")


def is_fr() -> bool:
    return get_lang() == "fr"


def tr(en: str, fr: str) -> str:
    """Return the French text when the app language is French, else English."""
    return fr if is_fr() else en


def month_names() -> list[str]:
    return MONTHS_FR if is_fr() else MONTHS_EN


def local_month(name: str) -> str:
    """Translate an English month name produced by the model."""
    try:
        return MONTHS_FR[MONTHS_EN.index(name)]
    except ValueError:
        return name


def local_stress(name: str) -> str:
    return STRESS_FR.get(name, name) if is_fr() else name


def local_wp_class(name: str) -> str:
    return WP_CLASS_FR.get(name, name) if is_fr() else name


def metric_columns() -> dict[str, str]:
    """Column labels shared by the metrics dataframes."""
    return {
        "horizon": tr("Horizon", "Horizon"),
        "rmse_model": tr("RMSE model", "RMSE modèle"),
        "mae_model": tr("MAE model", "MAE modèle"),
        "rmse_climatology": tr("RMSE climatology", "RMSE climatologie"),
        "rmse_persistence": tr("RMSE persistence", "RMSE persistance"),
        "skill_vs_clim": tr("Skill vs climatology", "Compétence vs climatologie"),
        "skill_gboost": tr("Skill boosting", "Compétence boosting"),
        "skill_lstm": tr("Skill LSTM", "Compétence LSTM"),
        "rmse_gboost": tr("RMSE boosting", "RMSE boosting"),
        "rmse_lstm": tr("RMSE LSTM", "RMSE LSTM"),
        "mae_lstm": tr("MAE LSTM", "MAE LSTM"),
        "n_test": tr("Test rows", "Lignes de test"),
    }
