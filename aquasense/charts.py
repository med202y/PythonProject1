"""Plotly chart builders with a consistent look."""
from __future__ import annotations

import numpy as np
import plotly.graph_objects as go

PALETTE = ["#0b3c5d", "#1d7874", "#d98e04", "#c8553d", "#6b8f71", "#7a6c9d"]
SEQ_BLUE = [[0, "#f2f7fa"], [0.25, "#c7dfe8"], [0.5, "#7db7c9"], [0.75, "#2f7f96"], [1, "#0b3c5d"]]
SEQ_WARM = [[0, "#fff7ec"], [0.25, "#fdd49e"], [0.5, "#fdbb84"], [0.75, "#e34a33"], [1, "#7f0000"]]
DIVERGING = [[0, "#2166ac"], [0.5, "#f7f7f7"], [1, "#b2182b"]]
CATEGORICAL = {
    "wp_class": ["#9bb7a5", "#e6b85c", "#c8553d", "#4f8fbf"],
    "priority": ["#e8eef2", "#c7dfe8", "#8cc0cd", "#e6b85c", "#c8553d"],
}


def _layout(fig: go.Figure, title: str = "", height: int = 420) -> go.Figure:
    fig.update_layout(
        title=dict(text=title, font=dict(size=15, color="#173042")),
        height=height,
        margin=dict(l=10, r=10, t=48 if title else 16, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, Segoe UI, sans-serif", color="#334e5c", size=12),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
        hovermode="x unified",
    )
    fig.update_xaxes(showgrid=False, linecolor="#dce6ea")
    fig.update_yaxes(gridcolor="#e8eff2", zeroline=False, linecolor="#dce6ea")
    return fig


def discrete_scale(colors: list[str]) -> list:
    n = len(colors)
    stops = []
    for i, color in enumerate(colors):
        stops += [[i / n, color], [(i + 1) / n, color]]
    return stops


def map_figure(
    arr: np.ndarray,
    lats: np.ndarray,
    lons: np.ndarray,
    title: str,
    colorscale=SEQ_BLUE,
    zmin: float | None = None,
    zmax: float | None = None,
    label: str = "",
    categorical: str | None = None,
    height: int = 520,
) -> go.Figure:
    arr = arr[::2, ::2]
    lats, lons = lats[::2], lons[::2]
    if categorical:
        colors = CATEGORICAL[categorical]
        colorscale = discrete_scale(colors)
        zmin, zmax = -0.5, len(colors) - 0.5
        tickvals = list(range(len(colors)))
        ticktext = ["Stable", "WP declining", "Critical", "WP improving"] if categorical == "wp_class" else \
                   ["0", "1", "2", "3", "4"]
    else:
        tickvals = ticktext = None
    colorbar = dict(title=label, thickness=12, len=0.75)
    if tickvals is not None:
        colorbar.update(tickvals=tickvals, ticktext=ticktext, tickmode="array")
    fig = go.Figure(go.Heatmap(
        x=lons, y=lats, z=arr, colorscale=colorscale, zmin=zmin, zmax=zmax,
        colorbar=colorbar,
        hovertemplate="lon %{x:.2f}<br>lat %{y:.2f}<br>value %{z:.2f}<extra></extra>",
    ))
    fig.update_layout(
        height=height,
        margin=dict(l=0, r=0, t=42, b=0),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        title=dict(text=title, font=dict(size=15, color="#173042")),
        font=dict(family="Inter, Segoe UI, sans-serif", color="#334e5c"),
        xaxis=dict(visible=False, fixedrange=True),
        yaxis=dict(visible=False, fixedrange=True, scaleanchor="x", scaleratio=1),
    )
    return fig


def series_figure(df, ycols: list[str], title: str, ylabel: str, height: int = 380,
                  labels: list[str] | None = None) -> go.Figure:
    fig = go.Figure()
    for i, col in enumerate(ycols):
        fig.add_trace(go.Scatter(
            x=df["month"], y=df[col], name=(labels[i] if labels else col), mode="lines",
            line=dict(width=2.2, color=PALETTE[i % len(PALETTE)]),
        ))
    fig.update_layout(yaxis_title=ylabel, xaxis_title="")
    return _layout(fig, title, height)


def bar_figure(x, y, title: str, ylabel: str = "", color: str = PALETTE[1], height: int = 360) -> go.Figure:
    fig = go.Figure(go.Bar(x=x, y=y, marker_color=color, hovertemplate="%{x}: %{y:.2f}<extra></extra>"))
    fig.update_layout(yaxis_title=ylabel)
    return _layout(fig, title, height)
