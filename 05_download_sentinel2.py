"""Step 5 - monthly Sentinel-2 composites for the study area (Microsoft Planetary Computer, free, no account needed).

For every month in data/cube.npz (run step 1 first) it builds a cloud/snow-masked median composite and keeps
NDVI (greenness), NDMI (canopy water) and SWIR reflectance, on the SAME grid as the WaPOR data.
Result: data/s2_cube.npz.   Resumable: finished months are cached in data/s2/.

    pip install stackstac pystac-client planetary-computer
    python 05_download_sentinel2.py              # real imagery
    python 05_download_sentinel2.py --synthetic  # fake imagery (offline test)
"""
import argparse
import numpy as np
import config as C, utils

S2 = C.DATA / "s2"; S2.mkdir(parents=True, exist_ok=True)
GOOD = [4, 5, 6, 7]       # SCL: vegetation, bare soil, water, unclassified (drops clouds, shadow, snow, no-data)


def month_composite(cat, month, ny, nx):
    import stackstac, planetary_computer as pc
    from rasterio.enums import Resampling
    y, m = map(int, month.split("-")); end = f"{y + (m == 12)}-{m % 12 + 1:02d}-01"
    items = cat.search(collections=["sentinel-2-l2a"], bbox=C.BBOX, datetime=f"{month}-01/{end}",
                       query={"eo:cloud_cover": {"lt": 70}}).item_collection()
    if len(items) == 0:
        return None
    kw = dict(bounds_latlon=C.BBOX, epsg=4326, resolution=C.RES, snap_bounds=False, chunksize=512, dtype="float32", fill_value=np.nan)
    spec = stackstac.stack(items, assets=["B04", "B08", "B11"], resampling=Resampling.average, rescale=True, **kw)   # reflectance 0-1
    scl = stackstac.stack(items, assets=["SCL"], resampling=Resampling.nearest, rescale=False, **kw)
    ok = scl.sel(band="SCL").isin(GOOD)
    b = spec.where(ok)
    red, nir, sw = (b.sel(band=k) for k in ("B04", "B08", "B11"))
    ndvi = (nir - red) / (nir + red); ndmi = (nir - sw) / (nir + sw)
    out = {k: v.median("time", skipna=True).compute().values for k, v in dict(ndvi=ndvi, ndmi=ndmi, swir=sw).items()}
    out = {k: v[:ny, :nx] for k, v in out.items()}                       # guard against +-1 pixel rounding
    if any(v.shape != (ny, nx) for v in out.values()):
        raise RuntimeError(f"grid mismatch {out['ndvi'].shape} vs {(ny, nx)}")
    return out


def download():
    import pystac_client, planetary_computer as pc
    cat = pystac_client.Client.open("https://planetarycomputer.microsoft.com/api/stac/v1", modifier=pc.sign_inplace)
    ny, nx = utils.shape(); times = [str(t) for t in utils.load_cube()["times"]]
    for mo in times:
        if (S2 / f"ndvi_{mo}.npy").exists():
            continue
        try:
            r = month_composite(cat, mo, ny, nx)
        except Exception as e:
            print("skip", mo, "-", str(e)[:100], flush=True); continue
        if r is None:
            print("no scenes", mo, flush=True); continue
        for k, v in r.items():
            np.save(S2 / f"{k}_{mo}.npy", v.astype("float32"))
        print("ok  ", mo, f"NDVI mean {np.nanmean(r['ndvi']):.2f}", flush=True)
    assemble(times)


def assemble(times):
    ny, nx = utils.shape(); nan = np.full((ny, nx), np.nan, "float32")
    ld = lambda k, mo: np.load(S2 / f"{k}_{mo}.npy") if (S2 / f"{k}_{mo}.npy").exists() else nan
    out = {k: np.stack([ld(k, mo) for mo in times]) for k in ("ndvi", "ndmi", "swir")}
    np.savez_compressed(C.DATA / "s2_cube.npz", times=np.array(times), **out)
    have = int(np.isfinite(out["ndvi"]).any((1, 2)).sum()); print(f"saved data/s2_cube.npz: {have}/{len(times)} months with imagery")


def synthetic():
    d = utils.load_cube(); rng = np.random.default_rng(1); a = d["aeti"]
    z = (a - np.nanmean(a)) / np.nanstd(a)
    out = dict(ndvi=0.35 + 0.18 * z + rng.normal(0, .03, a.shape), ndmi=0.15 + 0.12 * z + rng.normal(0, .03, a.shape),
               swir=0.25 - 0.04 * z + rng.normal(0, .01, a.shape))
    np.savez_compressed(C.DATA / "s2_cube.npz", times=d["times"], **{k: v.astype("float32") for k, v in out.items()})
    print("saved synthetic data/s2_cube.npz")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--synthetic", action="store_true")
    synthetic() if ap.parse_args().synthetic else download()