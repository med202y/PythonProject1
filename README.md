# Morocco AquaSense — WaPOR v3 water-use pipeline

End-to-end analysis of **agricultural water consumption in Morocco** using FAO WaPOR v3
open data (no API key required):

1. download WaPOR layers for a Morocco bounding box and build a data cube;
2. forecast monthly crop water consumption (AETI) six months ahead;
3. detect anomalous consumption, water-stress months and deteriorating water productivity.

All three steps are resumable and run offline once `data/raw/` is populated.

---

## 1. Setup

Python 3.13 is used in this project.

```powershell
# from the project root
python -m pip install -r requirements.txt
```

Dependencies: `numpy`, `scipy`, `pandas`, `scikit-learn`, `rasterio`, `matplotlib`,
`torch` (PyTorch, used only by `04_forecast_dl.py`), plus `streamlit` and `plotly`
for the dashboard.

Run the pipeline in order:

```powershell
python 01_download_wapor.py     # real WaPOR v3 data (resumable, no API key)
python 02_forecast.py
python 03_anomaly_stress.py
python 04_forecast_dl.py        # optional LSTM forecast (needs PyTorch)
```

Then launch the dashboard:

```powershell
streamlit run app.py
```

The app opens at `http://localhost:8501` and reads `data/cube.npz` plus the files in
`outputs/`; no extra export step is needed.

Optional offline smoke test with synthetic data (does not touch the real `data/raw/`):

```powershell
python 01_download_wapor.py --synthetic
python 02_forecast.py
python 03_anomaly_stress.py
python 04_forecast_dl.py
```

---

## 2. Data and grid

| Item | Value |
|---|---|
| Source | FAO WaPOR v3, `https://gismgr.fao.org/DATA/WAPOR-3/MAPSET` |
| Product level | `L1` (global 300 m, read remotely as Cloud-Optimized GeoTIFF) |
| Bounding box | lon `-13.5 .. -0.9`, lat `27.6 .. 36.0` |
| Working resolution | `0.025°` (~2.5 km) |
| Grid size | 336 rows × 504 columns |
| Period | 2018-01 .. 2026-11 (107 months) |
| Annual series | 2018 .. 2025 (8 years) |

Only the Morocco window is read from each remote COG, then resampled to the working
grid. Layers are cached as `.npy` files so the download step can be interrupted and
re-run safely.

### Climate / production variables

| Variable | Meaning | Unit | Scale |
|---|---|---|---|
| `aeti` / `aeti_a` | Actual evapotranspiration + interception (water use) | mm/month, mm/year | ×0.1 |
| `pcp` | Precipitation | mm/month | ×0.1 |
| `ret` | Reference evapotranspiration (atmospheric demand) | mm/month | ×0.1 |
| `npp` | Net primary production (crop vigour) | gC/m²/month | ×0.001 |
| `gbwp_a` | Gross biomass water productivity | kg/m³ | ×0.001 |
| `lcc` | Land-cover classification | class code | ×1 |

WaPOR pixels equal to 0 or negative are stored as `NaN` (no data). Oceans and
non-covered areas therefore remain `NaN` throughout the analysis.

---

## 3. Files and their utility

### `config.py`
Single place for all settings:
- `BBOX`, `RES`, `LEVEL` — spatial domain and resolution;
- `YEARS`, `LCC_YEAR` — time range and land-cover year;
- `MONTHLY`, `ANNUAL` — WaPOR variable names, product codes and scale factors;
- `HORIZON`, `TEST_MONTHS`, `N_TRAIN_PIX` — forecast settings;
- `Z_THR`, `RECENT_MONTHS` — anomaly/stress settings;
- output paths `DATA`, `RAW`, `OUT`, `CUBE`.

### `utils.py`
Shared helpers:
- `grid()` / `shape()` — build the latitude/longitude grid and its dimensions;
- `pixel_area_m2()` — pixel area from latitude (for km² and volume conversions);
- `save_tif()` — write a georeferenced float32 GeoTIFF (EPSG:4326, NaN nodata);
- `to_grid()` — map per-pixel values back onto the full 2-D grid;
- `panel()` — multi-panel PNG figures;
- `load_cube()` — load `data/cube.npz`.

### `01_download_wapor.py`
Downloads and assembles the data cube.

- `fetch()` downloads one layer, clips it to `BBOX`, resamples it, applies the scale
  factor and caches the result in `data/raw/<variable>_<tag>.npy`.
- Existing caches are validated (shape `336×504`, `float32`) before being trusted.
- Files are written to a temporary `.part` file and atomically renamed, so an
  interrupted download can never leave a half-written cache in place.
- Corrupt/truncated caches are deleted and downloaded again.
- `assemble()` stacks valid monthly layers, builds the annual stacks, creates the
  crop mask and saves `data/cube.npz`.
- If the WaPOR land-cover layer is unavailable, the crop mask falls back to the
  top 40 % of pixels by mean NPP (productive vegetated land).
- `--synthetic` generates a fully synthetic cube for offline testing, including an
  injected over-consumption zone and a deteriorating water-productivity zone.

### `02_forecast.py`
Hybrid spatiotemporal forecast of monthly AETI:

- **Baseline:** per-pixel monthly climatology.
- **Model:** `HistGradientBoostingRegressor` predicts the AETI *anomaly* from rainfall,
  reference ET, NPP, lagged ET (1–2 months), 3/6-month rolling means, a 5×5 spatial
  neighbourhood mean, target-month climatology, seasonality, horizon, latitude and longitude.
- **Honest evaluation:** the last 12 months are held out; the model and climatology are
  compared with RMSE/MAE and forecast skill.
- **Final forecast:** retrained on all data and applied from the last observed month
  for horizons 1–6, with 10th/90th percentile models for uncertainty bounds.
- Outputs GeoTIFF maps, regional monthly volumes and figures.

### `03_anomaly_stress.py`
Three complementary diagnostics:

- **A. Anomalous consumption** — robust monthly z-scores (median/MAD) of AETI,
  rainfall, reference ET, NPP and relative ET (`AETI/RET`), plus an
  `IsolationForest` for unusual multivariate combinations. Recent pixel-months are
  exported as events.
- **B. Water stress** — low relative ET (`AETI/RET < 0.5`) that is also unusually low
  for that pixel (z-score < −1), counted over the last 12 months.
- **C. Water-productivity deterioration** — Theil–Sen slope and Mann–Kendall test on
  annual GBWP, classified as stable / declining / critical (WP down while ET does not
  fall) / improving. A 0–4 priority score combines WP decline, stress months and
  recent anomalies.

### `04_forecast_dl.py`
Deep-learning alternative to the gradient-boosting forecast in `02_forecast.py`,
implemented in PyTorch.

- **Model:** a 2-layer LSTM (hidden size 64) shared by every pixel, trained on
  12-month sequences to predict the next six AETI anomalies simultaneously.
- **Inputs per month:** anomalies of AETI, rainfall, reference ET and NPP, a 5×5
  neighbourhood AETI anomaly, and sine/cosine month encodings.
- **Static inputs:** latitude, longitude and mean AETI climatology, repeated over time.
- **Training:** 12 epochs × 150 random batches of 512 pixel-months, Huber loss,
  AdamW, cosine learning-rate decay and gradient clipping. CPU or CUDA is selected
  automatically (this machine runs on CPU).
- **Evaluation:** uses the same last-12-month hold-out as `02_forecast.py`, then
  merges its scores with the boosting scores in `dl_vs_gboost_backtest.csv`
  (run `02_forecast.py` first for the comparison).
- **Final forecast:** retrained on all 107 months and applied from the last observed
  month, producing six monthly maps and a regional volume table.

The LSTM is more expensive to train and, with only 107 months and no GPU, is mainly
useful as a benchmark against the much faster boosting model.

### `app.py`, `aquasense/`, `app_pages/`
The Streamlit decision-support dashboard. `app.py` defines the navigation shell and the
visual theme; `aquasense/` contains shared data loaders, Plotly chart builders and the
interactive scenario model; `app_pages/` contains the four pages.

| Page | What it does |
|---|---|
| **Problem & solution** (`app_pages/problem.py`) | Frames the water-monitoring problem, the study area, the five-step pipeline and the headline signals read from `outputs/`. |
| **Analysis** (`app_pages/analysis.py`) | Interactive exploration of monthly water use and climate, the seasonal cycle, water-productivity classes and trends, ranked hotspots and recent anomaly events. |
| **Models & metrics** (`app_pages/models.py`) | Explains why gradient boosting is the production model and the LSTM is a benchmark, shows the hold-out RMSE/skill tables and charts, and displays the six forecast maps and volumes from `outputs/`. |
| **Predict a scenario** (`app_pages/predict.py`) | Takes user values (location, target month, horizon, rainfall/ref-ET/NPP/recent-AETI anomalies, area) and returns an AETI estimate, P10–P90 interval, relative ET and indicative volume. |

The Predict page uses a cached **surrogate HistGradientBoosting model** trained from
`data/cube.npz` on first use (then stored in `data/interactive_model.joblib`). It mirrors
the production anomaly-modelling logic but only uses inputs a user can control, so it is
fast enough for live scenario exploration. Its metrics are shown alongside the production
metrics on the Models page.

**Forecast provenance in the app.** The production forecast is never recomputed in the
dashboard; it is read from the files in `outputs/` and every chart/table names its source:

- `outputs/forecast_regional.csv` — six monthly rows (`month`, `mean_mm`, `volume_Mm3`,
  `p10_Mm3`, `p90_Mm3`) from the hybrid production model. Shown on the Problem page, the
  Models *Forecast outputs* tab, and the Predict page (both the reference table and the
  selected-month comparison).
- `outputs/forecast_backtest.csv` — hold-out RMSE/MAE/persistence/climatology and skill per
  horizon. Used on the Models *Metrics* tab and the Predict page skill readout.
- `outputs/dl_vs_gboost_backtest.csv` — LSTM vs gradient-boosting skill on the same hold-out.
- `outputs/forecast_aeti_h1.tif` … `h6.tif` — production forecast AETI maps (Models page).
- `outputs/forecast_dl_aeti_h1.tif` … `h6.tif` and `outputs/forecast_dl_regional.csv` — LSTM
  benchmark maps and volumes.
- `outputs/water_productivity_summary.csv`, `wp_trend_pct_per_yr.tif`, `wp_class.tif`,
  `hotspots_top2000.csv`, `priority.tif`, `anomaly_events_recent.csv`, `anomaly_freq_pct.tif`,
  `stress_maps.png` — Analysis page layers.
- `data/cube.npz` — source cube for analysis and for training the interactive surrogate.

**Recommended demo path:** open *Problem & solution* for the framing and the six-month
forecast, *Analysis* for the observed record and hotspots, *Models & metrics* for the
hold-out evidence and forecast maps, then *Predict a scenario* to compare your own
conditions against the production forecast row for the same month.

### `main.py`
Unused PyCharm template. The pipeline entry points are the four numbered scripts plus
`app.py` for the dashboard.

### `requirements.txt`, `pyproject.toml`, `uv.lock`
Environment/dependency metadata. `requirements.txt` is the simplest way to install
the packages needed by all pipeline scripts and the dashboard.

---

## 4. Data products

### `data/raw/*.npy`
Per-layer cache. One file per variable and month/year, e.g.
`aeti_2026-11.npy`, `gbwp_a_2025.npy`. Each is a `336×504` `float32` array,
north-to-south, with `NaN` for no data.

### `data/cube.npz`
Compressed analysis cube containing:

| Key | Shape | Description |
|---|---|---|
| `times` | `(107,)` | month labels, `YYYY-MM` |
| `years` | `(8,)` | annual labels |
| `lats`, `lons` | `(336,)`, `(504,)` | grid coordinates |
| `crop` | `(336, 504)` | boolean crop/vegetation mask |
| `aeti`, `pcp`, `ret`, `npp` | `(107, 336, 504)` | monthly stacks |
| `aeti_a`, `gbwp_a` | `(8, 336, 504)` | annual stacks |

### `outputs/`

| File | Content |
|---|---|
| `forecast_backtest.csv` | Hold-out RMSE/MAE and skill vs. climatology per horizon |
| `forecast_regional.csv` | Forecast mean AETI and water volume (Mm³) with P10/P90 |
| `forecast_aeti_h1.tif` … `forecast_aeti_h6.tif` | Forecast AETI maps, mm/month |
| `forecast_dl_aeti_h1.tif` … `forecast_dl_aeti_h6.tif` | LSTM forecast AETI maps, mm/month |
| `forecast_dl_regional.csv` | LSTM forecast mean AETI and water volume (Mm³) |
| `dl_vs_gboost_backtest.csv` | LSTM vs. gradient-boosting hold-out comparison |
| `forecast_timeseries.png` | Observed vs. forecast mean AETI |
| `forecast_maps.png` | Forecast maps for +1, +3 and +6 months |
| `anomaly_events_recent.csv` | Top 5,000 recent anomalous pixel-months |
| `water_productivity_summary.csv` | Area and share per WP trend class |
| `hotspots_top2000.csv` | Highest-priority pixels with trend/stress/anomaly metrics |
| `wp_trend_pct_per_yr.tif` | Annual GBWP trend, % of mean per year |
| `wp_class.tif` | WP class (0 stable, 1 declining, 2 critical, 3 improving) |
| `stress_months_last12.tif` | Number of water-stress months in the last 12 |
| `priority.tif` | Heuristic priority score 0–4 |
| `anomaly_freq_pct.tif` | Share of months flagged as anomalous |
| `stress_maps.png` | Six-panel summary of anomalies, stress and WP classes |

---

## 5. Results of the last full run (2026-12-02)

### Data availability

- **443 / 451 layers** downloaded; the 8 missing layers return HTTP 404 because
  WaPOR has not published them yet:
  `pcp 2026-11`, `pcp 2026-12`, `aeti/ret/npp 2026-12`, `aeti_a 2026`,
  `gbwp_a 2026`, `lcc 2023`.
- The cube therefore ends at **2026-11** and contains **2018-01 .. 2026-11**.
- `pcp 2026-11` is absent, so that rainfall layer is `NaN`; the gradient-boosting
  model handles missing features natively.
- The WaPOR land-cover layer (`lcc 2023`) also returned 404, so the pipeline used
  the documented **NPP-based fallback mask**: the top 40 % most productive vegetated
  pixels, **41,917 pixels** (~272,800 km² of the bounding box, including non-crop
  vegetation).

### Forecast skill (12-month hold-out, mm/month)

| Horizon | RMSE model | RMSE climatology | RMSE persistence | Skill vs. climatology |
|---:|---:|---:|---:|---:|
| 1 | 7.78 | 10.47 | 7.89 | **+0.257** |
| 2 | 9.19 | 10.47 | 11.15 | **+0.123** |
| 3 | 10.18 | 10.47 | 13.02 | **+0.028** |
| 4 | 10.53 | 10.47 | 13.66 | −0.006 |
| 5 | 10.81 | 10.47 | 13.26 | −0.032 |
| 6 | 10.80 | 10.47 | 12.92 | −0.031 |

The hybrid model clearly beats both climatology and persistence at 1–2 months,
is marginally better than climatology at 3 months, and has no useful skill at 4–6
months. This is expected for monthly ET beyond a season: the seasonal cycle dominates.

### LSTM comparison (`04_forecast_dl.py`)

The PyTorch LSTM was trained and evaluated on exactly the same last-12-month hold-out.
It is **worse than gradient boosting at every horizon**:

| Horizon | RMSE LSTM | RMSE boosting | Skill LSTM | Skill boosting |
|---:|---:|---:|---:|---:|
| 1 | 8.25 | **7.78** | 0.217 | **0.257** |
| 2 | 10.97 | **9.19** | −0.042 | **0.123** |
| 3 | 11.40 | **10.18** | −0.082 | **0.028** |
| 4 | 11.07 | **10.53** | −0.052 | −0.006 |
| 5 | 11.41 | **10.81** | −0.084 | −0.032 |
| 6 | 11.47 | **10.80** | −0.089 | −0.031 |

The LSTM only beats climatology at a 1-month horizon (skill 0.217). With 107 monthly
samples, a shared 2-layer LSTM and CPU-only training, it cannot match the feature-engineered
boosting model; it is retained as a benchmark rather than the production forecast.

LSTM six-month regional forecast (for comparison with the boosting forecast below):

| Month | Mean AETI (mm) | Volume (Mm³) | Boosting volume (Mm³) |
|---|---:|---:|---:|
| 2026-12 | 17.53 | 4,782.5 | 4,448.8 |
| 2027-01 | 20.40 | 5,559.7 | 4,194.2 |
| 2027-02 | 24.03 | 6,532.1 | 6,024.6 |
| 2027-03 | 23.55 | 6,387.0 | 7,732.0 |
| 2027-04 | 32.20 | 8,754.4 | 9,213.4 |
| 2027-05 | 36.44 | 9,893.3 | 11,299.6 |

The LSTM predicts a flatter spring peak; the boosting forecast rises more steeply
towards May.

### Boosting six-month regional forecast

| Month | Mean AETI (mm) | Volume (Mm³) | P10 (Mm³) | P90 (Mm³) |
|---|---:|---:|---:|---:|
| 2026-12 | 16.32 | 4,448.8 | 3,200.8 | 5,480.7 |
| 2027-01 | 15.41 | 4,194.2 | 3,073.0 | 5,440.3 |
| 2027-02 | 22.15 | 6,024.6 | 4,304.2 | 7,730.8 |
| 2027-03 | 28.45 | 7,732.0 | 5,220.1 | 10,299.0 |
| 2027-04 | 33.93 | 9,213.4 | 6,963.3 | 11,972.7 |
| 2027-05 | 41.64 | 11,299.6 | 8,661.3 | 13,737.6 |

Volumes use the masked-vegetation area and are **indicative** (not an official
water-accounting figure).

### Anomalies and water stress

- 5,000 recent anomalous pixel-months exported (the file is capped at the 5,000
  largest absolute AETI z-scores); all top-ranked events are classified as
  **over-consumption**.
- Largest flagged month: **2026-04** (2,007 pixels), followed by 2026-05 (828),
  2026-02 (720) and 2026-11 (656).

### Water-productivity trends (annual GBWP, 2018–2025)

| Class | Pixels | Area (km²) | Share |
|---|---:|---:|---:|
| Stable | 24,727 | 161,007 | 59.0 % |
| WP declining | 16,037 | 104,348 | 38.3 % |
| **Critical: WP down, ET not down** | **1,016** | **6,532** | **2.4 %** |
| WP improving | 137 | 895 | 0.3 % |

The **6,532 km² critical class** is the main actionable signal: water productivity is
falling significantly while evapotranspiration is not decreasing, i.e. more water is
being used without a corresponding gain in biomass. The top-priority hotspot in
`hotspots_top2000.csv` is near **31.54°N, 6.76°W** (priority 4/4, WP −4.3 %/yr,
4 stress months and 2 anomaly months in the last year).

---

## 6. Fixes applied

The original pipeline crashed in `assemble()` with:

```text
ValueError: cannot reshape array of size 0 into shape (336,504)
```

**Cause:** two cached files, `data/raw/aeti_2020-03.npy` and
`data/raw/ret_2020-03.npy`, contained only the 128-byte NumPy header (an interrupted
`np.save`). `assemble()` trusted any existing file, while `fetch()` skipped it because
the path existed, so the corruption was never repaired.

**Fix in `01_download_wapor.py`:**

1. `cached()` validates shape and dtype before a cache is accepted.
2. Invalid caches are deleted and re-downloaded.
3. Layers are written to a `.part` file and atomically replaced, preventing new
   truncated files.
4. `load_layer()` safely returns `NaN` for missing/unreadable layers instead of
   crashing, and skips incomplete months/years.
5. The NPP fallback mask suppresses the empty-slice warning when some pixels have
   no NPP data.

After the fix, the missing `2020-03` AETI/RET layers were re-downloaded successfully
and all three scripts completed.

---

## 7. Caveats

- WaPOR v3 is continuously updated; 2026 annual layers and 2026-12 do not exist yet.
- `L1` data are resampled from ~300 m to 0.025° (~2.5 km); results are regional,
  not field-scale.
- The crop mask is a vegetation proxy this run because `lcc 2023` was unavailable.
  Re-run once the land-cover layer is published to get a true cropland mask.
- Annual GBWP covers only 8 years, so Mann–Kendall trends have limited statistical
  power; the 10 % significance threshold and the 1.5 %/yr effect-size filter reduce
  false positives but do not eliminate them.
- Forecast skill disappears beyond ~3 months; use horizons 1–2 quantitatively and
  treat 4–6 months as seasonal outlooks.
- The LSTM (`04_forecast_dl.py`) underperforms gradient boosting at every horizon in
  this run. This is expected with only 107 monthly samples and CPU-only training;
  it is a benchmark, not the recommended forecast.
- Water volumes are pixel-area × depth estimates across the vegetation mask, useful
  for relative comparison, not for official reporting.
