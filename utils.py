import numpy as np, rasterio
from rasterio.transform import from_origin
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import config as C


def grid():
    lon0, lat0, lon1, lat1 = C.BBOX
    nx = int(round((lon1 - lon0) / C.RES)); ny = int(round((lat1 - lat0) / C.RES))
    lons = lon0 + (np.arange(nx) + 0.5) * C.RES
    lats = lat1 - (np.arange(ny) + 0.5) * C.RES        # north -> south
    return lats, lons


def shape():
    la, lo = grid(); return len(la), len(lo)


def pixel_area_m2(lats):
    return (C.RES * 111_320.0) ** 2 * np.cos(np.deg2rad(lats))


def save_tif(path, arr):
    tr = from_origin(C.BBOX[0], C.BBOX[3], C.RES, C.RES)
    with rasterio.open(path, "w", driver="GTiff", height=arr.shape[0], width=arr.shape[1], count=1,
                       dtype="float32", crs="EPSG:4326", transform=tr, nodata=np.nan, compress="deflate") as dst:
        dst.write(arr.astype("float32"), 1)


def to_grid(vals, pix, shp):
    g = np.full(shp, np.nan, "float32"); g[pix[:, 0], pix[:, 1]] = vals; return g


def panel(maps, path, ncols=2):
    """maps: list of (title, 2D array, cmap, vmin, vmax)"""
    nrows = int(np.ceil(len(maps) / ncols))
    fig, axs = plt.subplots(nrows, ncols, figsize=(6.5 * ncols, 5 * nrows), squeeze=False)
    ext = [C.BBOX[0], C.BBOX[2], C.BBOX[1], C.BBOX[3]]
    for ax, (t, a, cm, lo, hi) in zip(axs.ravel(), maps):
        im = ax.imshow(a, extent=ext, cmap=cm, vmin=lo, vmax=hi, interpolation="nearest")
        ax.set_title(t, fontsize=10); ax.set_facecolor("#e8e8e8"); plt.colorbar(im, ax=ax, shrink=0.8)
    for ax in axs.ravel()[len(maps):]:
        ax.axis("off")
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def load_cube():
    return np.load(C.CUBE, allow_pickle=False)