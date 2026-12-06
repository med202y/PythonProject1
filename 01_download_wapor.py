"""Step 1 - get Morocco WaPOR v3 data (no API key needed) and build data/cube.npz

    python 01_download_wapor.py              # real data from FAO (resumable: re-run if it stops)
    python 01_download_wapor.py --synthetic  # fake data to test the pipeline offline
"""
import argparse
import os
import warnings
import numpy as np, rasterio
from rasterio.enums import Resampling
from rasterio.windows import from_bounds
from concurrent.futures import ThreadPoolExecutor
from scipy.ndimage import gaussian_filter
import config as C, utils

BASE = "https://gismgr.fao.org/DATA/WAPOR-3/MAPSET"
GDAL = dict(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif",
            GDAL_HTTP_MAX_RETRY="5", GDAL_HTTP_RETRY_DELAY="2")


def url(code, freq, tag):
    return f"{BASE}/{C.LEVEL}-{code}-{freq}/WAPOR-3.{C.LEVEL}-{code}-{freq}.{tag}.tif"


def cached(f):
    """True only for a complete array written by a previous run.

    An interrupted np.save leaves just the 128-byte header, which used to make
    assemble() crash with "cannot reshape array of size 0".
    """
    if not f.exists():
        return False
    try:
        a = np.load(f, mmap_mode="r")
        return a.shape == utils.shape() and a.dtype == np.float32
    except Exception:
        return False


def fetch(job):
    name, code, freq, tag, scale, method = job
    f = C.RAW / f"{name}_{tag}.npy"
    if cached(f):
        return True
    f.unlink(missing_ok=True)                    # drop a truncated/corrupt cache
    ny, nx = utils.shape()
    try:
        with rasterio.Env(**GDAL), rasterio.open("/vsicurl/" + url(code, freq, tag)) as src:
            win = from_bounds(*C.BBOX, transform=src.transform)     # reads only Morocco from the remote COG
            a = src.read(1, window=win, out_shape=(ny, nx), resampling=method, masked=True)
        a = a.astype("float32").filled(np.nan)
        a[a < 0] = np.nan
        if a.shape != (ny, nx):
            raise ValueError(f"unexpected array shape {a.shape}")
        tmp = f.with_name(f.name + ".part")
        with open(tmp, "wb") as fh:              # atomic write: never leave a half file in place
            np.save(fh, a * scale)
        os.replace(tmp, f)
        print("ok  ", name, tag, flush=True)
        return True
    except Exception as e:
        print("skip", name, tag, "-", str(e)[:90], flush=True)
        return False


def download():
    R = Resampling
    jobs = []
    for y in C.YEARS:
        for m in range(1, 13):
            for k, (code, sc) in C.MONTHLY.items():
                jobs.append((k, code, "M", f"{y}-{m:02d}", sc, R.average))
        for k, (code, sc) in C.ANNUAL.items():
            jobs.append((k, code, "A", str(y), sc, R.average))
    jobs.append(("lcc", "LCC", "A", str(C.LCC_YEAR), 1.0, R.mode))
    with ThreadPoolExecutor(6) as ex:
        res = list(ex.map(fetch, jobs))
    print(f"{sum(res)}/{len(jobs)} layers available")


def load_layer(k, tag, shp, nan):
    """Load a cached layer, falling back to NaN if it is missing or unreadable."""
    f = C.RAW / f"{k}_{tag}.npy"
    if f.exists():
        try:
            a = np.load(f)
            if a.shape == shp:
                return a
            print(f"WARNING: ignoring {f.name} with shape {a.shape}")
        except Exception as e:
            print(f"WARNING: ignoring unreadable {f.name}: {str(e)[:60]}")
    return nan


def assemble():
    shp = utils.shape(); nan = np.full(shp, np.nan, "float32")
    ld = lambda k, tag: load_layer(k, tag, shp, nan)
    months = [(y, m) for y in C.YEARS for m in range(1, 13)]
    times = [f"{y}-{m:02d}" for y, m in months
             if (C.RAW / f"aeti_{y}-{m:02d}.npy").exists()]
    if not times:
        raise SystemExit("No AETI months downloaded - check internet / URLs (see messages above).")
    # only stack months whose AETI layer is actually valid (otherwise the month is unusable anyway)
    valid = [t for t in times if (C.RAW / f"aeti_{t}.npy").exists() and cached(C.RAW / f"aeti_{t}.npy")]
    if len(valid) < len(times):
        print(f"WARNING: skipping {len(times) - len(valid)} incomplete AETI month(s)")
    times = valid
    out = {k: np.stack([ld(k, t) for t in times]) for k in C.MONTHLY}
    years = [y for y in C.YEARS if (C.RAW / f"gbwp_a_{y}.npy").exists()
             and cached(C.RAW / f"gbwp_a_{y}.npy") and cached(C.RAW / f"aeti_a_{y}.npy")]
    for k in C.ANNUAL:
        out[k] = np.stack([ld(k, str(y)) for y in years])
    lcc = ld("lcc", C.LCC_YEAR)
    crop = np.isin(lcc, C.CROP_CODES)
    if crop.sum() < 50:      # fallback if land-cover is missing: productive vegetated land
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            npp = np.nanmean(out["npp"], 0)
        crop = npp > np.nanpercentile(npp, 60)
        print("WARNING: cropland mask not found - using NPP-based vegetation mask instead")
    save(times, years, crop, out)


def save(times, years, crop, out):
    la, lo = utils.grid()
    np.savez_compressed(C.CUBE, times=np.array(times), years=np.array(years), lats=la, lons=lo, crop=crop, **out)
    print(f"saved {C.CUBE}: {len(times)} months, {len(years)} years, crop pixels={int(crop.sum())}")


def synthetic():
    rng = np.random.default_rng(0)
    la, lo = utils.grid(); ny, nx = len(la), len(lo)
    LA, LO = np.meshgrid(la, lo, indexing="ij"); north = (LA - C.BBOX[1]) / (C.BBOX[3] - C.BBOX[1])
    years = list(range(2018, 2026)); times = [f"{y}-{m:02d}" for y in years for m in range(1, 13)]
    mo = np.array([int(t[5:]) for t in times]); T = len(times)
    yr_f = np.repeat(rng.normal(1, 0.25, len(years)), 12)[:, None, None]        # wet/dry years
    pcp = 70 * north * np.clip(np.cos(2 * np.pi * (mo - 1) / 12), 0, None)[:, None, None] * yr_f * rng.gamma(4, .25, (T, ny, nx))
    ret = (110 + 80 * np.sin(2 * np.pi * (mo - 4) / 12))[:, None, None] * (1 - .2 * north) * (1 + rng.normal(0, .03, (T, ny, nx)))
    f = gaussian_filter(rng.normal(size=(ny, nx)), 4); crop = f > np.percentile(f, 78)
    irr = gaussian_filter(rng.normal(size=(ny, nx)), 6) > 0
    veg = (0.35 + 0.65 * np.clip(np.sin(2 * np.pi * (mo - 1) / 12), 0, 1))[:, None, None]
    pcp_l = np.concatenate([pcp[:1], pcp[:-1]])
    aeti = np.clip(0.18 * ret * veg * (1 + irr * 1.5) + 0.45 * pcp_l, 0, 0.95 * ret) * rng.normal(1, .07, (T, ny, nx))
    aeti[-3:, 20:26, 30:36] *= 1.8                                          # injected over-consumption
    npp = 0.55 * aeti * (1 + 0.3 * veg)
    ya = len(years); aeti_a = np.stack([aeti[i * 12:(i + 1) * 12].sum(0) for i in range(ya)])
    gbwp = 1.3 + 0.1 * rng.normal(size=(ya, ny, nx)) + 0.5 * irr
    bad = np.zeros((ny, nx), bool); bad[40:80, 40:90] = True                # deteriorating zone
    gbwp = gbwp - bad * 0.09 * np.arange(ya)[:, None, None]
    save(times, years, crop, dict(aeti=aeti.astype("float32"), pcp=pcp.astype("float32"), ret=ret.astype("float32"),
                                  npp=npp.astype("float32"), aeti_a=aeti_a.astype("float32"), gbwp_a=gbwp.astype("float32")))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--synthetic", action="store_true"); a = ap.parse_args()
    if a.synthetic:
        synthetic()
    else:
        download(); assemble()