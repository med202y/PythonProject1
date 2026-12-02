"""Interactive scenario model.

The production forecast in ``02_forecast.py`` uses many engineered features that a
user cannot reasonably type in (lagged ET, rolling means, neighbourhood means).
This module trains a smaller, cached gradient-boosting model from the same cube so
the Streamlit app can answer user scenarios:

    "At this location, for this month and horizon, what AETI should we expect if
     rainfall / reference ET / NPP / recent ET are X % above or below normal?"
"""
from __future__ import annotations

from dataclasses import dataclass

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.ensemble import HistGradientBoostingRegressor as HGB
from sklearn.inspection import permutation_importance

from aquasense.data import CUBE, DATA, load_cube

H = 6
TEST_MONTHS = 12
N_ROWS = 60_000
MODEL_VERSION = 2
MODEL_PATH = DATA / "interactive_model.joblib"
FEATURES = [
    "aeti_anom_now", "pcp_anom_now", "ret_anom_now", "npp_anom_now",
    "clim_aeti_now", "clim_pcp_now", "clim_ret_now", "clim_npp_now",
    "clim_aeti_target", "clim_pcp_target", "clim_ret_target",
    "sin_target_month", "cos_target_month", "horizon", "lat", "lon",
]
MONTH_NAMES = ["January", "February", "March", "April", "May", "June",
               "July", "August", "September", "October", "November", "December"]


@dataclass
class ModelBundle:
    model: HGB
    metrics: pd.DataFrame
    importance: pd.DataFrame
    clim: dict
    lat: np.ndarray
    lon: np.ndarray
    pix: np.ndarray
    residual_q10: float
    residual_q90: float
    n_train: int
    n_test: int
    n_features: int

    def nearest(self, lat: float, lon: float) -> tuple[int, float]:
        dlat = self.lat - lat
        dlon = (self.lon - lon) * np.cos(np.deg2rad(lat))
        dist = np.sqrt(dlat ** 2 + dlon ** 2) * 111.0
        i = int(np.argmin(dist))
        return i, float(dist[i])

    def normal_series(self, i: int) -> pd.DataFrame:
        return pd.DataFrame({
            "month": MONTH_NAMES,
            "AETI": self.clim["aeti"][:, i],
            "Rainfall": self.clim["pcp"][:, i],
            "Reference ET": self.clim["ret"][:, i],
            "NPP": self.clim["npp"][:, i],
        })


def _clim(X: dict, upto: int) -> dict:
    months = X["_months"]
    with np.errstate(all="ignore"):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            return {
                v: np.stack([np.nanmean(X[v][:upto][months[:upto] == m], 0) for m in range(1, 13)])
                for v in ("aeti", "pcp", "ret", "npp")
            }


def _build_rows(t, p, h, X, CL, months):
    m0 = months[t] - 1
    tm = (m0 + h) % 12
    aeti_now = X["aeti"][t, p]
    pcp_now = X["pcp"][t, p]
    ret_now = X["ret"][t, p]
    npp_now = X["npp"][t, p]
    cl_a, cl_p, cl_r, cl_n = (CL[k][m0, p] for k in ("aeti", "pcp", "ret", "npp"))
    ta_a, ta_p, ta_r = (CL[k][tm, p] for k in ("aeti", "pcp", "ret"))
    Xm = np.column_stack([
        aeti_now - cl_a, pcp_now - cl_p, ret_now - cl_r, npp_now - cl_n,
        cl_a, cl_p, cl_r, cl_n, ta_a, ta_p, ta_r,
        np.sin(2 * np.pi * tm / 12), np.cos(2 * np.pi * tm / 12),
        h, X["_lat"][p], X["_lon"][p],
    ]).astype("float32")
    y = X["aeti"][t + h, p] - ta_a
    return Xm, y.astype("float32"), ta_a.astype("float32"), tm


def _model(**kw) -> HGB:
    return HGB(
        max_iter=100, learning_rate=0.07, max_leaf_nodes=31,
        min_samples_leaf=50, l2_regularization=1.0, random_state=0, **kw,
    )


def train_bundle(d: dict | None = None) -> ModelBundle:
    d = d or load_cube()
    times, months_all = d["times"], np.array([int(t[5:]) for t in d["times"]])
    T = len(times)
    crop = d["crop"]
    valid = crop & (np.isfinite(d["aeti"]).sum(0) > 0.8 * T)
    pix = np.argwhere(valid)
    P = len(pix)
    X = {v: d[v][:, pix[:, 0], pix[:, 1]] for v in ("aeti", "pcp", "ret", "npp")}
    X["_months"] = months_all
    X["_lat"] = d["lats"][pix[:, 0]]
    X["_lon"] = d["lons"][pix[:, 1]]

    rng = np.random.default_rng(42)
    t = rng.integers(0, T - H, N_ROWS)
    p = rng.integers(0, P, N_ROWS)
    h = rng.integers(1, H + 1, N_ROWS)

    # Evaluation row set: climatology from the training period only (no leakage).
    cut = T - TEST_MONTHS
    CL_train = _clim(X, cut)
    Xe, ye, cle, tme = _build_rows(t, p, h, X, CL_train, months_all)
    ok = np.isfinite(ye) & np.isfinite(cle) & np.isfinite(Xe[:, 0])
    Xe, ye, cle, te, he = Xe[ok], ye[ok], cle[ok], t[ok], h[ok]
    target_time = te + he
    tr = target_time < cut
    Xtr, ytr = Xe[tr], ye[tr]
    Xte, yte, clte, hte = Xe[~tr], ye[~tr], cle[~tr], he[~tr]

    m = _model().fit(Xtr, ytr)
    pred_anom = m.predict(Xte)
    obs = yte + clte
    pred = np.clip(pred_anom + clte, 0, None)
    rows = []
    for hz in range(1, H + 1):
        k = hte == hz
        if not k.any():
            continue
        o, p_, c = obs[k], pred[k], clte[k]
        rmse = lambda a: float(np.sqrt(np.mean((o - a) ** 2)))
        rows.append({
            "horizon": hz,
            "rmse_model": rmse(p_),
            "mae_model": float(np.mean(np.abs(o - p_))),
            "rmse_climatology": rmse(c),
            "skill_vs_clim": 1 - rmse(p_) / rmse(c),
            "n_test": int(k.sum()),
        })
    metrics = pd.DataFrame(rows).round(3)
    resid = obs - pred
    q10, q90 = np.quantile(resid, [0.10, 0.90])

    n_imp = min(4000, len(Xte))
    imp_idx = rng.choice(len(Xte), n_imp, replace=False)
    imp = permutation_importance(
        m, Xte[imp_idx], yte[imp_idx], n_repeats=2, random_state=0,
        scoring="neg_root_mean_squared_error", n_jobs=1,
    )
    importance = (pd.DataFrame({"feature": FEATURES, "importance": imp.importances_mean})
                  .sort_values("importance", ascending=False).reset_index(drop=True))

    # Final model uses the full climatology and all sampled rows.
    CL_full = _clim(X, T)
    Xf, yf, cf, _ = _build_rows(t, p, h, X, CL_full, months_all)
    okf = np.isfinite(yf) & np.isfinite(cf) & np.isfinite(Xf[:, 0])
    final = _model().fit(Xf[okf], yf[okf])

    return ModelBundle(
        model=final, metrics=metrics, importance=importance, clim=CL_full,
        lat=X["_lat"], lon=X["_lon"], pix=pix,
        residual_q10=float(q10), residual_q90=float(q90),
        n_train=int(okf.sum()), n_test=int(len(yte)), n_features=len(FEATURES),
    )


@st.cache_resource(show_spinner=False)
def _cached(path: str, mtime: int) -> ModelBundle:
    del path
    if MODEL_PATH.exists():
        try:
            payload = joblib.load(MODEL_PATH)
            if payload.get("version") == MODEL_VERSION and payload.get("cube_mtime") == mtime:
                return payload["bundle"]
        except Exception:
            pass
    bundle = train_bundle()
    try:
        joblib.dump({"version": MODEL_VERSION, "cube_mtime": mtime, "bundle": bundle}, MODEL_PATH)
    except Exception:
        pass
    return bundle


def get_model() -> ModelBundle:
    return _cached(str(CUBE), CUBE.stat().st_mtime_ns)


def predict(
    b: ModelBundle,
    lat: float,
    lon: float,
    target_month: int,
    horizon: int,
    pcp_pct: float = 0.0,
    ret_pct: float = 0.0,
    npp_pct: float = 0.0,
    aeti_pct: float = 0.0,
    area_ha: float = 1.0,
) -> dict:
    i, dist = b.nearest(lat, lon)
    tm = int(target_month) - 1
    m0 = (tm - int(horizon)) % 12
    ca0, cp0, cr0, cn0 = (b.clim[k][m0, i] for k in ("aeti", "pcp", "ret", "npp"))
    cat, cpat, crt = (b.clim[k][tm, i] for k in ("aeti", "pcp", "ret"))
    ca0, cp0, cr0, cn0, cat, cpat, crt = (
        float(np.nan_to_num(v)) for v in (ca0, cp0, cr0, cn0, cat, cpat, crt)
    )

    x = np.array([[
        ca0 * aeti_pct / 100, cp0 * pcp_pct / 100, cr0 * ret_pct / 100, cn0 * npp_pct / 100,
        ca0, cp0, cr0, cn0, cat, cpat, crt,
        np.sin(2 * np.pi * tm / 12), np.cos(2 * np.pi * tm / 12),
        int(horizon), b.lat[i], b.lon[i],
    ]], dtype="float32")
    anom = float(b.model.predict(x)[0])
    normal = max(cat, 1e-3)
    pred = float(np.clip(cat + anom, 0, None))
    lo = float(np.clip(pred + b.residual_q10, 0, None))
    hi = float(np.clip(pred + b.residual_q90, 0, None))
    ret_target = max(crt * (1 + ret_pct / 100), 1e-3)
    ratio = pred / ret_target
    if ratio >= 0.8:
        stress = "Low stress"
    elif ratio >= 0.5:
        stress = "Moderate stress"
    else:
        stress = "High stress"
    skill = b.metrics.loc[b.metrics.horizon == int(horizon), "skill_vs_clim"]
    return {
        "pred_mm": pred, "normal_mm": normal, "delta_mm": pred - normal,
        "delta_pct": 100 * (pred - normal) / normal,
        "p10_mm": lo, "p90_mm": hi,
        "volume_m3": pred * area_ha * 10,
        "normal_volume_m3": normal * area_ha * 10,
        "ratio": ratio, "stress": stress,
        "skill": float(skill.iloc[0]) if len(skill) else np.nan,
        "lat": float(b.lat[i]), "lon": float(b.lon[i]), "distance_km": dist,
        "origin_month": MONTH_NAMES[m0], "target_month": MONTH_NAMES[tm],
        "clim_series": b.normal_series(i),
        "ret_target": ret_target, "area_ha": area_ha, "horizon": int(horizon),
        "target_month_index": tm,
    }
