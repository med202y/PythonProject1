# Morocco AquaSense — WaPOR v3 water-use pipeline

End-to-end analysis of agricultural water consumption using FAO WaPOR v3 open data (no API key required), with an interactive Streamlit dashboard.

- **Morocco (main):** download WaPOR layers for the Morocco bounding box, build a data cube, forecast monthly crop water consumption (AETI) up to 6 months ahead, and detect anomalies, stress signals, and water-productivity trends.
- **Haouz (separate):** a ConvLSTM + Sentinel-2 experiment for the Haouz (Marrakech) region, available in the app as **Explore → Haouz (ConvLSTM)** using data under `outputs_haouz/` and `data_haouz/`.

---

## 1. Setup

Python 3.10+ recommended (tested with Python 3.13).

```powershell
python -m pip install -r requirements.txt
```

Key dependencies (see `requirements.txt`): streamlit, numpy, pandas, plotly, rasterio, scikit-learn, joblib. Optional/script extras may include scipy, matplotlib, and torch (for DL scripts like `04_forecast_dl.py`).

### Run the Morocco pipeline (example)
```powershell
python 01_download_wapor.py
python 02_forecast.py
python 03_anomaly_stress.py
python 04_forecast_dl.py        # optional, needs PyTorch
```

### Launch the dashboard
```powershell
streamlit run app.py
```
Main entry for deployment: `app.py` (Streamlit). The app reads from `data/cube.npz` and `outputs/` (Morocco) and from `outputs_haouz/`, `data_haouz/` (Haouz page). These generated folders/files are often not committed to git; provide them by running the pipelines or by your deployment data strategy.

### Haouz ConvLSTM (separate)
`05_download_sentinel2.py` and `06_forecast_convlstm.py` support the Haouz experiment (outputs in `outputs_haouz/`, inputs in `data_haouz/`). See the in-app Haouz page for details.

### Optional offline smoke test (synthetic)
```powershell
python 01_download_wapor.py --synthetic
python 02_forecast.py
python 03_anomaly_stress.py
python 04_forecast_dl.py
```
