"""Step 4 - deep learning forecast: one global LSTM shared by all pixels (PyTorch).

Input : last LOOKBACK months of [AETI, rain, ref-ET, NPP anomalies, neighbour AETI anomaly, month sin/cos]
        + static [lat, lon, mean AETI]
Output: AETI anomaly for the next 1..HORIZON months (all horizons at once)  -> added back to the climatology.
Same hold-out as 02_forecast.py, so the scores are directly comparable.
"""
import warnings
import numpy as np, pandas as pd, torch, torch.nn as nn
from scipy.ndimage import uniform_filter
import config as C, utils
warnings.filterwarnings("ignore")
torch.manual_seed(0); rng = np.random.default_rng(0)
dev = "cuda" if torch.cuda.is_available() else "cpu"
LOOKBACK, HID, EPOCHS, STEPS, BATCH = 12, 64, 12, 150, 512
H = C.HORIZON

d = utils.load_cube()
times = d["times"]; months = np.array([int(t[5:]) for t in times]); T = len(times)
lats, lons, crop = d["lats"], d["lons"], d["crop"]
VARS = ["aeti", "pcp", "ret", "npp"]
valid = crop & (np.isfinite(d["aeti"]).sum(0) > 0.8 * T)
pix = np.argwhere(valid); P = len(pix); ny, nx = valid.shape
X = {v: d[v][:, pix[:, 0], pix[:, 1]] for v in VARS}
LAT, LON = lats[pix[:, 0]], lons[pix[:, 1]]; AREA = utils.pixel_area_m2(lats)[pix[:, 0]]
print(f"{P} crop pixels, {T} months, device={dev}")


def neighbour(an, size=5):
    g = np.zeros((T, ny, nx), "float32"); w = np.zeros_like(g)
    g[:, pix[:, 0], pix[:, 1]] = np.nan_to_num(an); w[:, pix[:, 0], pix[:, 1]] = np.isfinite(an)
    num = uniform_filter(g, size=(1, size, size), mode="constant"); den = uniform_filter(w, size=(1, size, size), mode="constant")
    return (num / np.maximum(den, 1e-6))[:, pix[:, 0], pix[:, 1]]


def prepare(upto):
    """climatology + normalised input tensor Z (T,P,F) built only from the first `upto` months"""
    clim = {v: np.stack([np.nanmean(X[v][:upto][months[:upto] == m], 0) for m in range(1, 13)]) for v in VARS}
    an = {v: X[v] - clim[v][months - 1] for v in VARS}
    chans = [an[v] for v in VARS] + [neighbour(an["aeti"])]
    sd = [np.nanstd(c[:upto]) + 1e-6 for c in chans]
    dyn = [np.nan_to_num(c / s) for c, s in zip(chans, sd)]
    cal = [np.repeat(np.sin(2 * np.pi * (months - 1) / 12)[:, None], P, 1), np.repeat(np.cos(2 * np.pi * (months - 1) / 12)[:, None], P, 1)]
    st = [np.repeat(((a - a.mean()) / (a.std() + 1e-6))[None], T, 0) for a in (LAT, LON, np.nanmean(clim["aeti"], 0))]
    Z = np.stack(dyn + cal + st, -1).astype("float32")
    return clim, an["aeti"] / sd[0], sd[0], torch.tensor(Z)


class Net(nn.Module):
    def __init__(s, f):
        super().__init__(); s.lstm = nn.LSTM(f, HID, 2, batch_first=True, dropout=0.1)
        s.head = nn.Sequential(nn.Linear(HID, HID), nn.ReLU(), nn.Linear(HID, H))
    def forward(s, x): return s.head(s.lstm(x)[0][:, -1])


def windows(Z, t, p):
    idx = torch.as_tensor(t)[:, None] + torch.arange(-LOOKBACK + 1, 1)[None]
    return Z[idx, torch.as_tensor(p)[:, None]]


def targets(yn, t, p, end):
    """normalised AETI anomaly at t+1..t+H, NaN where t+h >= end (unseen) or missing"""
    y = np.full((len(t), H), np.nan, "float32")
    for h in range(1, H + 1):
        ok = t + h < end; y[ok, h - 1] = yn[t[ok] + h, p[ok]]
    return torch.tensor(y)


def train(Z, yn, end):
    net = Net(Z.shape[-1]).to(dev); opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EPOCHS * STEPS)
    for ep in range(EPOCHS):
        tot = 0
        for _ in range(STEPS):
            t = rng.integers(LOOKBACK - 1, end - 1, BATCH); p = rng.integers(0, P, BATCH)
            x, y = windows(Z, t, p).to(dev), targets(yn, t, p, end).to(dev); m = torch.isfinite(y)
            if m.sum() == 0: continue
            loss = nn.functional.huber_loss(net(x)[m], y[m]); opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); sched.step(); tot += loss.item()
        print(f"  epoch {ep + 1}/{EPOCHS}  loss {tot / STEPS:.4f}", flush=True)
    return net.eval()


@torch.no_grad()
def predict(net, Z, t, p):
    return torch.cat([net(windows(Z, np.full(len(c), t), c).to(dev)).cpu() for c in np.array_split(p, max(1, len(p) // 4096))]).numpy()


# ---------- 1) back-test on the last TEST_MONTHS (same split as the boosting model) ----------
cut = T - C.TEST_MONTHS
print("Training back-test model ..."); clim, yn, sd, Z = prepare(cut); net = train(Z, yn, cut)
te = rng.choice(P, min(P, 3000), replace=False); res = []
for h in range(1, H + 1):
    obs, pred, cl = [], [], []
    for t in range(cut - h, T - h):
        if t < LOOKBACK - 1: continue
        c = clim["aeti"][(months[t] - 1 + h) % 12][te]
        obs.append(X["aeti"][t + h][te]); cl.append(c)
        pred.append(np.clip(predict(net, Z, t, te)[:, h - 1] * sd + c, 0, None))
    obs, pred, cl = map(np.concatenate, (obs, pred, cl)); ok = np.isfinite(obs)
    rm = lambda a: float(np.sqrt(np.mean((obs[ok] - a[ok]) ** 2)))
    res.append(dict(horizon=h, rmse_lstm=rm(pred), mae_lstm=float(np.mean(np.abs(obs[ok] - pred[ok]))), rmse_climatology=rm(cl), skill_vs_clim=1 - rm(pred) / rm(cl)))
res = pd.DataFrame(res).round(3)
try:
    g = pd.read_csv(C.OUT / "forecast_backtest.csv")[["horizon", "rmse_model", "skill_vs_clim"]]
    res = res.merge(g.rename(columns={"rmse_model": "rmse_gboost", "skill_vs_clim": "skill_gboost"}), on="horizon")
except Exception:
    print("(run 02_forecast.py first to get the boosting comparison)")
res.to_csv(C.OUT / "dl_vs_gboost_backtest.csv", index=False); print("\nHold-out (mm/month):\n", res.to_string(index=False))

# ---------- 2) final model on all data, forecast from the last observed month ----------
print("\nTraining final model ..."); clim, yn, sd, Z = prepare(T); net = train(Z, yn, T)
raw = predict(net, Z, T - 1, np.arange(P)) * sd; last = pd.Period(times[-1], "M"); rec = []
for h in range(1, H + 1):
    p = np.clip(raw[:, h - 1] + clim["aeti"][(months[-1] - 1 + h) % 12], 0, None)
    utils.save_tif(C.OUT / f"forecast_dl_aeti_h{h}.tif", utils.to_grid(p, pix, (ny, nx)))
    rec.append(dict(month=str(last + h), mean_mm=float(np.nanmean(p)), volume_Mm3=float(np.nansum(p / 1000 * AREA) / 1e6)))
fc = pd.DataFrame(rec).round(2); fc.to_csv(C.OUT / "forecast_dl_regional.csv", index=False); print("\nLSTM forecast:\n", fc.to_string(index=False))