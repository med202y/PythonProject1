"""Step 3 - anomalous consumption, water-stress months and deteriorating water productivity."""
import warnings
import numpy as np, pandas as pd
from scipy.stats import norm
from sklearn.ensemble import IsolationForest
import config as C, utils
warnings.filterwarnings("ignore")

d = utils.load_cube()
times = d["times"]; months = np.array([int(t[5:]) for t in times]); T = len(times); years = d["years"].astype(float)
lats, lons, crop = d["lats"], d["lons"], d["crop"]; shp = crop.shape
valid = crop & (np.isfinite(d["aeti"]).sum(0) > 0.8 * T)
pix = np.argwhere(valid); P = len(pix)
g = lambda a: a[..., pix[:, 0], pix[:, 1]]
aeti, pcp, ret, npp = (g(d[k]) for k in ("aeti", "pcp", "ret", "npp"))
LAT, LON = lats[pix[:, 0]], lons[pix[:, 1]]
AREA_KM2 = utils.pixel_area_m2(lats)[pix[:, 0]] / 1e6
G = lambda v: utils.to_grid(v, pix, shp)


def robust_z(x, floor_abs, floor_rel=0.1):
    z = np.full_like(x, np.nan)
    for m in range(1, 13):
        i = months == m
        if i.sum() < 3:
            continue
        med = np.nanmedian(x[i], 0); mad = 1.4826 * np.nanmedian(np.abs(x[i] - med), 0)
        z[i] = (x[i] - med) / np.maximum(mad, floor_abs + floor_rel * np.abs(med))
    return z


re = np.clip(aeti / np.maximum(ret, 1e-3), 0, 2)                  # relative ET (AETI/RET): 1 = no stress
za, zp, zr, zn, zre = robust_z(aeti, 1.0), robust_z(pcp, 2.0), robust_z(ret, 2.0, .05), robust_z(npp, .01), robust_z(re, .03)

# ---------- A) anomalous consumption ----------
flag_hi, flag_lo = za > C.Z_THR, za < -C.Z_THR
Fm = np.column_stack([a.ravel() for a in (za, zp, zr, zn, zre)])
ok = np.isfinite(Fm).all(1)
iso = IsolationForest(n_estimators=150, contamination=0.01, random_state=0, n_jobs=-1)
idx = np.flatnonzero(ok); iso.fit(Fm[np.random.default_rng(0).choice(idx, min(len(idx), 200_000), replace=False)])
iso_flag = np.zeros(T * P, bool); iso_flag[idx] = iso.predict(Fm[idx]) == -1; iso_flag = iso_flag.reshape(T, P)

R = C.RECENT_MONTHS; recent = np.arange(T) >= T - R
ev = []
for t in np.flatnonzero(recent):
    for p in np.flatnonzero(flag_hi[t] | flag_lo[t] | iso_flag[t]):
        kind = "over-consumption" if flag_hi[t, p] else "under-consumption/stress" if (flag_lo[t, p] or zre[t, p] < -C.Z_THR) else "unusual combination"
        ev.append((times[t], LAT[p], LON[p], aeti[t, p], za[t, p], zp[t, p], zre[t, p], kind))
ev = pd.DataFrame(ev, columns=["month", "lat", "lon", "aeti_mm", "z_aeti", "z_pcp", "z_relET", "type"])
ev = ev.reindex(ev.z_aeti.abs().sort_values(ascending=False).index).head(5000).round(3)
ev.to_csv(C.OUT / "anomaly_events_recent.csv", index=False)
print("Recent anomalous pixel-months by type:\n", ev.type.value_counts().to_string())
print(ev.groupby("month").size().rename("flagged pixels per month").to_string())

# ---------- B) water stress (low ET relative to demand AND worse than the pixel's normal) ----------
stress = (re < 0.5) & (zre < -1.0)
st12 = np.nansum(stress[recent], 0)

# ---------- C) water-productivity deterioration (annual GBWP, kg/m3) ----------
wp, ea = g(d["gbwp_a"]), g(d["aeti_a"]); N = wp.shape[0]


def trend(y):
    sl, sg = [], np.zeros(P)
    for i in range(N):
        for j in range(i + 1, N):
            dy = y[j] - y[i]; sl.append(dy / (years[j] - years[i])); sg += np.where(np.isfinite(dy), np.sign(dy), 0)
    n = np.isfinite(y).sum(0); var = np.maximum(n * (n - 1) * (2 * n + 5) / 18, 1e-9)
    z = np.where(sg > 0, sg - 1, np.where(sg < 0, sg + 1, 0)) / np.sqrt(var)
    s = np.nanmedian(np.stack(sl), 0); s[n < 5] = np.nan
    return s, 2 * (1 - norm.cdf(np.abs(z)))                        # Theil-Sen slope, Mann-Kendall p


s_wp, p_wp = trend(wp); s_et, _ = trend(ea)
rel = 100 * s_wp / np.nanmean(wp, 0)                               # % per year
decl = (s_wp < 0) & (p_wp < 0.10) & (rel < -1.5)
cls = np.where(np.isnan(s_wp), np.nan, 0.0)
cls[decl] = 1; cls[decl & (s_et >= 0)] = 2                          # 2 = more water, less output
cls[(s_wp > 0) & (p_wp < 0.10) & (rel > 1.5)] = 3
prio = np.where(np.isnan(s_wp), np.nan, (cls >= 1) * 1 + (cls == 2) * 1 + (st12 >= 3) * 1
                + (np.nansum(flag_hi[recent] | flag_lo[recent], 0) >= 2) * 1)

lab = {0: "stable", 1: "WP declining", 2: "CRITICAL: WP down, ET not down", 3: "WP improving"}
summ = pd.DataFrame([dict(wp_class=lab[k], pixels=int((cls == k).sum()), area_km2=float(AREA_KM2[cls == k].sum()),
                          share_pct=100 * float(AREA_KM2[cls == k].sum() / AREA_KM2[~np.isnan(cls)].sum())) for k in lab]).round(1)
summ.to_csv(C.OUT / "water_productivity_summary.csv", index=False); print("\nWater-productivity trend (annual GBWP):\n", summ.to_string(index=False))

hot = pd.DataFrame(dict(lat=LAT, lon=LON, wp_slope_kg_m3_yr=s_wp, wp_pct_per_yr=rel, wp_p=p_wp, aeti_slope_mm_yr=s_et,
                        wp_class=cls, stress_months_last12=st12,
                        anomaly_months_last12=np.nansum(flag_hi[recent] | flag_lo[recent], 0), priority_0_4=prio))
hot.sort_values(["priority_0_4", "wp_pct_per_yr"], ascending=[False, True]).head(2000).round(3).to_csv(C.OUT / "hotspots_top2000.csv", index=False)
for name, v in dict(wp_trend_pct_per_yr=rel, wp_class=cls, stress_months_last12=st12, priority=prio,
                    anomaly_freq_pct=100 * np.nanmean(flag_hi | flag_lo, 0)).items():
    utils.save_tif(C.OUT / f"{name}.tif", G(v))

utils.panel([("Priority hotspots (0-4, heuristic)", G(prio), "OrRd", 0, 4),
             ("Water-productivity class (2 = critical)", G(cls), "RdYlGn_r", 0, 3),
             ("WP trend (% per year)", G(rel), "RdBu", -8, 8),
             (f"Water-stress months, last {R}", G(st12), "YlOrRd", 0, 12),
             (f"Consumption z-score, {times[-1]}", G(za[-1]), "PuOr_r", -4, 4),
             ("Anomaly frequency (% months)", G(100 * np.nanmean(flag_hi | flag_lo, 0)), "magma_r", 0, 10)],
            C.OUT / "stress_maps.png", 3)
print("\nSaved to", C.OUT)