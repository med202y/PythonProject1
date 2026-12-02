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
