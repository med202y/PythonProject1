"""Step 6 - ConvLSTM on image sequences: Sentinel-2 (NDVI, NDMI, SWIR) + WaPOR (AETI, rain, ref-ET, NPP)
-> AETI anomaly maps for the next 1..HORIZON months. Added back to the climatology, scored on the same hold-out
as 02 (boosting) and 04 (LSTM).

    python 06_forecast_convlstm.py --epochs 10
"""
import argparse, warnings
import numpy as np, pandas as pd, torch, torch.nn as nn
import config as C, utils
warnings.filterwarnings("ignore")
ap = argparse.ArgumentParser(); ap.add_argument("--epochs", type=int, default=10); ap.add_argument("--skip-final", action="store_true")
args = ap.parse_args()
torch.manual_seed(0); rng = np.random.default_rng(0)
dev = "cuda" if torch.cuda.is_available() else "cpu"
LOOK, HID, PATCH, BATCH, STEPS, H = 6, 24, 32, 16, 60, C.HORIZON

d = utils.load_cube(); s = np.load(C.DATA / "s2_cube.npz")
assert list(s["times"]) == list(d["times"]), "re-run 05_download_sentinel2.py after 01_download_wapor.py"
times = d["times"]; months = np.array([int(t[5:]) for t in times]); T = len(times)
lats, crop = d["lats"], d["crop"]
VARS = {"aeti": d["aeti"], "pcp": d["pcp"], "ret": d["ret"], "npp": d["npp"],
        "ndvi": s["ndvi"], "ndmi": s["ndmi"], "swir": s["swir"]}
valid = crop & (np.isfinite(d["aeti"]).sum(0) > 0.8 * T)
ny, nx = valid.shape; vy, vx = np.nonzero(valid)
AREA = utils.pixel_area_m2(lats)[:, None] * np.ones((1, nx))
print(f"grid {ny}x{nx}, {int(valid.sum())} crop pixels, {T} months, device={dev}")


def prepare(upto):
    """normalised anomaly images U (T,C,Y,X, float16) using only the first `upto` months for climatology/std"""
    n = len(VARS); U = torch.zeros((T, n + 4, ny, nx), dtype=torch.float16)
    for c, (k, A) in enumerate(VARS.items()):
        clim = np.stack([np.nanmean(A[:upto][months[:upto] == m], 0) for m in range(1, 13)])
        an = A - clim[months - 1]; sd = np.nanstd(an[:upto]) + 1e-6
        U[:, c] = torch.from_numpy(np.nan_to_num(an / sd).astype("float32")).half()
        if k == "aeti":
            clim_aeti, sd_aeti = clim, sd
            yn = np.where(valid[None], an / sd, np.nan).astype("float32")
            cm = np.nan_to_num((clim.mean(0) - np.nanmean(clim)) / (np.nanstd(clim) + 1e-6)).astype("float32")
    U[:, n] = torch.from_numpy(np.sin(2 * np.pi * (months - 1) / 12).astype("float32"))[:, None, None].half()
    U[:, n + 1] = torch.from_numpy(np.cos(2 * np.pi * (months - 1) / 12).astype("float32"))[:, None, None].half()
    U[:, n + 2] = torch.from_numpy(valid.astype("float32")).half()[None]
    U[:, n + 3] = torch.from_numpy(cm).half()[None]
    return clim_aeti, sd_aeti, yn, U


class Cell(nn.Module):
    def __init__(s, cin, ch):
        super().__init__(); s.ch = ch; s.conv = nn.Conv2d(cin + ch, 4 * ch, 3, padding=1)
    def forward(s, x, h, c):
        i, f, o, g = s.conv(torch.cat([x, h], 1)).chunk(4, 1)
        c = torch.sigmoid(f) * c + torch.sigmoid(i) * torch.tanh(g)
        return torch.sigmoid(o) * torch.tanh(c), c


class Net(nn.Module):
    def __init__(s, cin):
        super().__init__(); s.c1, s.c2 = Cell(cin, HID), Cell(HID, HID); s.head = nn.Conv2d(HID, H, 1)
    def forward(s, x):                                            # x: (B, L, C, Y, X)
        B, L, _, Y, X = x.shape; z = lambda: x.new_zeros(B, HID, Y, X)
        h1, c1, h2, c2 = z(), z(), z(), z()
        for t in range(L):
            h1, c1 = s.c1(x[:, t], h1, c1); h2, c2 = s.c2(h1, h2, c2)
        return s.head(h2)                                         # (B, H, Y, X)


def batch(U, yn, end):
    xs, ys = [], []
    for _ in range(BATCH):
        t = int(rng.integers(LOOK - 1, end - 1)); i = rng.integers(len(vy))      # patch centred on a crop pixel
        y0 = int(np.clip(vy[i] - PATCH // 2, 0, ny - PATCH)); x0 = int(np.clip(vx[i] - PATCH // 2, 0, nx - PATCH))
        xs.append(U[t - LOOK + 1:t + 1, :, y0:y0 + PATCH, x0:x0 + PATCH])
        y = np.full((H, PATCH, PATCH), np.nan, "float32")
        for h in range(1, H + 1):
            if t + h < end:
                y[h - 1] = yn[t + h, y0:y0 + PATCH, x0:x0 + PATCH]
        ys.append(torch.from_numpy(y))
    return torch.stack(xs).float().to(dev), torch.stack(ys).to(dev)


def train(U, yn, end):
    net = Net(U.shape[1]).to(dev); opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs * STEPS)
    for ep in range(args.epochs):
        tot = 0
        for _ in range(STEPS):
            x, y = batch(U, yn, end); m = torch.isfinite(y)
            if m.sum() == 0: continue
            loss = nn.functional.huber_loss(net(x)[m], y[m]); opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); sched.step(); tot += loss.item()
        print(f"  epoch {ep + 1}/{args.epochs}  loss {tot / STEPS:.4f}", flush=True)
    return net.eval()


@torch.no_grad()
def predict(net, U, t):                                           # whole map at once -> (H, Y, X) normalised anomaly
    return net(U[t - LOOK + 1:t + 1].float()[None].to(dev))[0].cpu().numpy()


# ---------- 1) back-test on the last TEST_MONTHS ----------
cut = T - C.TEST_MONTHS
print("Training back-test model ..."); clim, sd, yn, U = prepare(cut); net = train(U, yn, cut); res = []
for h in range(1, H + 1):
    o, p, c = [], [], []
    for t in range(max(cut - h, LOOK - 1), T - h):
        cl = clim[(months[t] - 1 + h) % 12]; obs = d["aeti"][t + h]; m = valid & np.isfinite(obs)
        o.append(obs[m]); c.append(cl[m]); p.append(np.clip(predict(net, U, t)[h - 1] * sd + cl, 0, None)[m])
    o, p, c = map(np.concatenate, (o, p, c)); rm = lambda a: float(np.sqrt(np.mean((o - a) ** 2)))
    res.append(dict(horizon=h, rmse_convlstm=rm(p), mae_convlstm=float(np.mean(np.abs(o - p))), rmse_climatology=rm(c), skill_convlstm=1 - rm(p) / rm(c)))
res = pd.DataFrame(res).round(3)
for f, ren in (("forecast_backtest.csv", {"rmse_model": "rmse_gboost"}), ("dl_vs_gboost_backtest.csv", {})):
    try:
        g = pd.read_csv(C.OUT / f)[["horizon"] + [k for k in ("rmse_model", "rmse_lstm") if k in pd.read_csv(C.OUT / f)]]
        res = res.merge(g.rename(columns=ren), on="horizon")
    except Exception:
        pass
res.to_csv(C.OUT / "model_comparison.csv", index=False); print("\nHold-out RMSE (mm/month):\n", res.to_string(index=False))

# ---------- 2) final model on all data, forecast from the last observed month ----------
if not args.skip_final:
    print("\nTraining final model ..."); clim, sd, yn, U = prepare(T); net = train(U, yn, T)
    out = predict(net, U, T - 1) * sd; last = pd.Period(times[-1], "M"); rec = []
    for h in range(1, H + 1):
        p = np.clip(out[h - 1] + clim[(months[-1] - 1 + h) % 12], 0, None); p[~valid] = np.nan
        utils.save_tif(C.OUT / f"forecast_convlstm_aeti_h{h}.tif", p)
        rec.append(dict(month=str(last + h), mean_mm=float(np.nanmean(p)), volume_Mm3=float(np.nansum(p / 1000 * AREA) / 1e6)))
    fc = pd.DataFrame(rec).round(2); fc.to_csv(C.OUT / "forecast_convlstm_regional.csv", index=False)
    print("\nConvLSTM forecast:\n", fc.to_string(index=False))
