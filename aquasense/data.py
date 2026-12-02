"""Cached access to the project data cube, result tables and GeoTIFFs."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = ROOT / "outputs"
CUBE = DATA / "cube.npz"


def _mtime(path: Path) -> int:
    return path.stat().st_mtime_ns if path.exists() else 0


@st.cache_resource(show_spinner=False)
def _load_cube(path: str, mtime: int) -> dict:
    del mtime
    with np.load(path, allow_pickle=False) as d:
        return {k: d[k] for k in d.files}


def load_cube() -> dict:
    return _load_cube(str(CUBE), _mtime(CUBE))


@st.cache_data(show_spinner=False)
def _read_csv(path: str, mtime: int) -> pd.DataFrame:
    del mtime
    return pd.read_csv(path)


def read_csv(name: str) -> pd.DataFrame:
    path = OUT / name
    return _read_csv(str(path), _mtime(path))


@st.cache_data(show_spinner=False)
def _read_tif(path: str, mtime: int) -> tuple[np.ndarray, tuple]:
    del mtime
    with rasterio.open(path) as src:
        return src.read(1).astype("float32"), src.bounds


def read_tif(name: str) -> tuple[np.ndarray, tuple]:
    path = OUT / name
    return _read_tif(str(path), _mtime(path))


def summary() -> dict:
    """Small set of headline numbers used across pages."""
    d = load_cube()
    times, years, crop = d["times"], d["years"], d["crop"]
    aeti = d["aeti"][:, crop]
    valid_pix = int(crop.sum())
    months = len(times)
    return {
        "first": str(times[0]),
        "last": str(times[-1]),
        "months": months,
        "years": (int(years.min()), int(years.max())),
        "pixels": valid_pix,
        "mean_aeti": float(np.nanmean(aeti)),
        "ny": int(crop.shape[0]),
        "nx": int(crop.shape[1]),
        "lats": d["lats"],
        "lons": d["lons"],
    }


def pixel_area_km2(lat: float) -> float:
    return (0.025 * 111.32) ** 2 * np.cos(np.deg2rad(lat))


def mask_area_km2() -> float:
    d = load_cube()
    area = (0.025 * 111.32) ** 2 * np.cos(np.deg2rad(d["lats"]))
    return float(np.sum(area[:, None] * d["crop"]))


def monthly_means() -> pd.DataFrame:
    d = load_cube()
    crop = d["crop"]
    out = pd.DataFrame({"month": pd.PeriodIndex(d["times"], freq="M").to_timestamp()})
    for k, label in (("aeti", "AETI"), ("pcp", "Rainfall"), ("ret", "Reference ET"), ("npp", "NPP")):
        out[label] = np.nanmean(d[k][:, crop], axis=1)
    return out


def annual_means() -> pd.DataFrame:
    d = load_cube()
    crop = d["crop"]
    rows = []
    for i, y in enumerate(d["years"]):
        rows.append({
            "year": int(y),
            "AETI": float(np.nanmean(d["aeti_a"][i][crop])),
            "GBWP": float(np.nanmean(d["gbwp_a"][i][crop])),
        })
    return pd.DataFrame(rows)
