"""Morocco AquaSense - shared settings. Edit here only."""
from pathlib import Path

# Morocco bounding box (lon_min, lat_min, lon_max, lat_max)
BBOX = (-13.5, 27.6, -0.9, 36.0)
RES = 0.025             # working grid in degrees (~2.5 km). Use 0.01 for finer maps (slower, bigger)
LEVEL = "L1"            # "L1" = global 300 m, "L2" = national 100 m (covers Morocco; bigger downloads)
YEARS = range(2018, 2027)   # WaPOR v3 starts 2018; months not yet published are skipped automatically
LCC_YEAR = 2023        # land-cover year used for the cropland mask
CROP_CODES = [41, 42, 43]   # WaPOR LCC: rainfed / irrigated / fallow cropland (verify in WaPOR docs)

# name -> (WaPOR variable, scale factor)  [scale factors from the WaPOR v3 mapset table]
MONTHLY = {"aeti": ("AETI", 0.1),    # actual ET + interception, mm/month  (= agricultural water use)
           "pcp":  ("PCP", 0.1),     # precipitation, mm/month
           "ret":  ("RET", 0.1),     # reference ET, mm/month (atmospheric demand / temperature proxy)
           "npp":  ("NPP", 0.001)}   # net primary production, gC/m2/month (crop vigour)
ANNUAL = {"aeti_a": ("AETI", 0.1),   # mm/year
          "gbwp_a": ("GBWP", 0.001)} # gross biomass water productivity, kg/m3

# forecasting
HORIZON = 6            # months ahead
TEST_MONTHS = 12       # hold-out period for honest evaluation
N_TRAIN_PIX = 1500     # pixels sampled per origin month for training
# anomaly / stress
Z_THR = 2.5            # robust z-score threshold
RECENT_MONTHS = 12

DATA = Path("data"); RAW = DATA / "raw"; OUT = Path("outputs")
CUBE = DATA / "cube.npz"
for p in (RAW, OUT):
    p.mkdir(parents=True, exist_ok=True)
