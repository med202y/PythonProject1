"""Step 2 - hybrid spatiotemporal forecast of agricultural water consumption (AETI, mm/month).

Hybrid = physical/seasonal baseline (per-pixel monthly climatology)
       + gradient-boosting model that learns the *anomaly* from rainfall, evaporative demand,
         crop vigour (NPP), lagged ET and the surrounding pixels (spatial context).
One model serves all pixels and horizons 1..H (horizon is a feature).
"""
import warnings
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from scipy.ndimage import uniform_filter
from sklearn.ensemble import HistGradientBoostingRegressor as HGB
import config as C, utils
warnings.filterwarnings("ignore")
rng = np.random.default_rng(0)

d = utils.load_cube()
times = d["times"]; months = np.array([int(t[5:]) for t in times]); T = len(times)
lats, lons, crop = d["lats"], d["lons"], d["crop"]
VARS = ["aeti", "pcp", "ret", "npp"]; H = C.HORIZON
valid = crop & (np.isfinite(d["aeti"]).sum(0) > 0.8 * T)
pix = np.argwhere(valid); P = len(pix); ny, nx = valid.shape
X = {v: d[v][:, pix[:, 0], pix[:, 1]] for v in VARS}             # (T, P)
LAT, LON = lats[pix[:, 0]], lons[pix[:, 1]]
AREA = utils.pixel_area_m2(lats)[pix[:, 0]]
print(f"{P} crop pixels, {T} months ({times[0]} .. {times[-1]})")


def shift(x, k):
    y = np.full_like(x, np.nan); y[k:] = x[:len(x) - k]; return y


def rollmean(x, k):
    return np.nanmean(np.stack([shift(x, i) for i in range(k)]), 0)


def spatial_mean(an, size=5):
    g = np.zeros((T, ny, nx), "float32"); w = np.zeros_like(g)
    g[:, pix[:, 0], pix[:, 1]] = np.nan_to_num(an); w[:, pix[:, 0], pix[:, 1]] = np.isfinite(an)
    num = uniform_filter(g, size=(1, size, size), mode="constant"); den = uniform_filter(w, size=(1, size, size), mode="constant")
    return (num / np.maximum(den, 1e-6))[:, pix[:, 0], pix[:, 1]]


def prepare(upto):
    """climatology + anomalies using ONLY the first `upto` months (no leakage)"""
    clim = {v: np.stack([np.nanmean(X[v][:upto][months[:upto] == m], 0) for m in range(1, 13)]) for v in VARS}
    an = {v: X[v] - clim[v][months - 1] for v in VARS}
    nb = spatial_mean(an["aeti"])
    F = {"a0": an["aeti"], "a1": shift(an["aeti"], 1), "a2": shift(an["aeti"], 2),
         "a3m": rollmean(an["aeti"], 3), "a6m": rollmean(an["aeti"], 6),
         "p0": an["pcp"], "p3m": rollmean(an["pcp"], 3), "p6m": rollmean(an["pcp"], 6),
         "r0": an["ret"], "n0": an["npp"], "n3m": rollmean(an["npp"], 3),
         "nb0": nb, "nb3m": rollmean(nb, 3)}
    return clim, an, F


def rows(t, h, F, clim, sel):
    tm = (months[t] - 1 + h) % 12                                 # calendar month index of the target
    n = len(sel); const = lambda v: np.full(n, v)
    cols = [F[k][t][sel] for k in F] + [clim["aeti"][tm][sel], clim["pcp"][tm][sel], clim["ret"][tm][sel],
            const(np.sin(2 * np.pi * tm / 12)), const(np.cos(2 * np.pi * tm / 12)), const(h), LAT[sel], LON[sel]]
    return np.column_stack(cols).astype("float32")


def build(pairs, F, clim, an, sel):
    Xs, ys = [], []
    for t, h in pairs:
        Xs.append(rows(t, h, F, clim, sel)); ys.append(an["aeti"][t + h][sel])
    Xm, y = np.vstack(Xs), np.concatenate(ys); ok = np.isfinite(y)
    return Xm[ok], y[ok], ok


def model(**kw):
    return HGB(max_iter=200, learning_rate=0.06, max_leaf_nodes=31, min_samples_leaf=50, l2_regularization=1.0, random_state=0, **kw)


# ---------- 1) honest back-test on the last TEST_MONTHS ----------
cut = T - C.TEST_MONTHS
clim, an, F = prepare(cut)
tr_sel = rng.choice(P, min(P, C.N_TRAIN_PIX), replace=False)
te_sel = rng.choice(P, min(P, 3000), replace=False)
Xtr, ytr, _ = build([(t, h) for h in range(1, H + 1) for t in range(5, cut - h)], F, clim, an, tr_sel)
m = model().fit(Xtr, ytr)
names = list(F) + ["clim_aeti", "clim_pcp", "clim_ret", "msin", "mcos", "h", "lat", "lon"]
res = []
for h in range(1, H + 1):
    Xte, yte, ok = build([(t, h) for t in range(cut - h, T - h)], F, clim, an, te_sel)
    if len(yte) == 0:
        continue
    cl = Xte[:, names.index("clim_aeti")]; obs = yte + cl
    pred = np.clip(m.predict(Xte) + cl, 0, None)
    pers = Xte[:, names.index("a0")] + cl
    rm = lambda p: float(np.sqrt(np.nanmean((obs - p) ** 2)))
    res.append(dict(horizon=h, rmse_model=rm(pred), rmse_climatology=rm(cl), rmse_persistence=rm(pers),
                    mae_model=float(np.nanmean(np.abs(obs - pred))), skill_vs_clim=1 - rm(pred) / rm(cl)))
res = pd.DataFrame(res).round(3); res.to_csv(C.OUT / "forecast_backtest.csv", index=False)
print("\nBack-test on hold-out (mm/month; skill>0 means better than climatology):\n", res.to_string(index=False))

# ---------- 2) final model on all data, forecast from the last observed month ----------
clim, an, F = prepare(T)
Xtr, ytr, _ = build([(t, h) for h in range(1, H + 1) for t in range(5, T - h)], F, clim, an, tr_sel)
mm = model().fit(Xtr, ytr)
q10 = model(loss="quantile", quantile=0.1).fit(Xtr, ytr); q90 = model(loss="quantile", quantile=0.9).fit(Xtr, ytr)
last = pd.Period(times[-1], "M"); allp = np.arange(P); rec = []; fmaps = {}
for h in range(1, H + 1):
    Xf = rows(T - 1, h, F, clim, allp); cl = clim["aeti"][(months[-1] - 1 + h) % 12]
    p, lo, hi = [np.clip(mod.predict(Xf) + cl, 0, None) for mod in (mm, q10, q90)]
    lo = np.minimum(lo, p); hi = np.maximum(hi, p)
    fmaps[h] = utils.to_grid(p, pix, (ny, nx))
    utils.save_tif(C.OUT / f"forecast_aeti_h{h}.tif", fmaps[h])
    vol = lambda a: float(np.nansum(a / 1000 * AREA) / 1e6)       # million m3 (pixel area x mm; indicative)
    rec.append(dict(month=str(last + h), mean_mm=float(np.nanmean(p)), volume_Mm3=vol(p), p10_Mm3=vol(lo), p90_Mm3=vol(hi)))
fc = pd.DataFrame(rec).round(2); fc.to_csv(C.OUT / "forecast_regional.csv", index=False); print("\nForecast:\n", fc.to_string(index=False))

hist = pd.Series(np.nanmean(X["aeti"], 1), index=pd.PeriodIndex(times, freq="M"))
fig, ax = plt.subplots(figsize=(10, 4)); hist.plot(ax=ax, label="observed mean AETI")
pd.Series(fc.mean_mm.values, index=pd.PeriodIndex(fc.month, freq="M")).plot(ax=ax, color="C3", label="forecast")
ax.set_ylabel("mm/month (crop pixels)"); ax.legend(); fig.tight_layout(); fig.savefig(C.OUT / "forecast_timeseries.png", dpi=130)
utils.panel([(f"Forecast AETI {last + h} (+{h} mo), mm/month", fmaps[h], "YlGnBu", 0, None) for h in (1, 3, 6) if h <= H],
            C.OUT / "forecast_maps.png", 3)
print("\nSaved to", C.OUT)