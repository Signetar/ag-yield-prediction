# US corn yield forecasts, Model 1 v1

## 1. Objective

Forecast county corn yields each week using free public satellite imagery, gridded weather and USDA yield records. Each forecast must use the information available on its issue date.

Start with Story County, Iowa (FIPS `19169`), for 2005–2024 so the record includes the 2012 drought. After validating Story County, extend the pipeline to a configurable list of leading Corn Belt counties.

Collaborators should be able to open `notebooks/explore_model1.ipynb`, inspect satellite images and weather curves, follow weekly forecasts and change inputs to see how the forecast responds. Write all out-of-sample weekly predictions to `data/predictions.parquet` so a future `model2/` can read them directly.

## 2. Code and dependencies

Keep the pipeline in three Python scripts (`ingest.py`, `features.py` and `train.py`), one notebook and one test file. Aim for roughly 150–250 lines per `.py` file. Use plain functions, pandas DataFrames and module-level constants. Exclude abstract base classes, factories and layered YAML configuration. Use comments to explain choices such as cloud masking, PRISM caching and detrending. Omit docstrings that repeat parameter names.

Pin the direct dependencies in `pyproject.toml` and limit them to these packages.

| Purpose | Packages |
| --- | --- |
| Data and models | `pandas`, `numpy`, `pyarrow`, `scikit-learn`, `lightgbm` |
| APIs and rasters | `requests`, `pystac-client`, `planetary-computer`, `rasterio`, `python-dotenv` |
| Notebook and tests | `jupyterlab`, `ipywidgets`, `matplotlib`, `pytest` |

Do not add Dask, xarray, GeoPandas, DuckDB, Streamlit, Pydantic, Hydra, Airflow, Prefect or custom ORM or logging frameworks.

Keep raw data, Parquet files and `.env` secrets out of Git. Clear Jupyter cell outputs before committing or document the use of `nbstripout` in `README.md`.

## 3. Repository layout

```text
us-ag-forecast/
├── SPEC.md
├── README.md                  # 10-line setup, API key instructions and run order
├── pyproject.toml             # Pinned dependencies
├── .env.example               # NASS_API_KEY=your_free_usda_key_here
├── .gitignore                 # Ignore data/, .env, __pycache__/ and .ipynb_checkpoints/
├── data/                      # Local files excluded from Git
│   ├── cache/                 # PRISM grids, NASS responses and satellite image patches
│   ├── features.parquet       # Weekly weather and vegetation measurements by county
│   ├── model1_lgbm.pkl        # Trained quantile models used by the notebook
│   └── predictions.parquet    # Out-of-sample Model 1 forecasts for Model 2
├── src/
│   ├── ingest.py              # Download and cache data from NASS, PRISM and Planetary Computer
│   ├── features.py            # Mask clouds and write weekly county measurements to features.parquet
│   └── train.py               # Detrend yields, validate by year and write quantile forecasts to predictions.parquet
├── notebooks/
│   └── explore_model1.ipynb   # Interactive imagery, weather and yield forecasts
└── tests/
    └── test_leakage.py        # Cache reuse, detrending and forecast cutoffs
```

## 4. Data sources

Use free public APIs and cache their responses under `data/cache/`. Repeat runs must reuse cached data.

### USDA NASS Quick Stats

Download annual county corn yields in bu/acre for 1981–2024. Read `NASS_API_KEY` from `.env`. Request one state and year at a time to stay well below the 50,000-record limit. Save the raw JSON responses.

### PRISM daily weather

For April–October, download daily 4 km grids for `ppt`, `tmax`, `tmin` and `vpdmax` from `services.nacse.org/prism/data/get/us/4km/<var>/<date>`. Check `data/cache/prism/` before each HTTP request. PRISM can block an IP address for repeat downloads. Never download the same file more than once in 24 hours.

### Microsoft Planetary Computer

Use the STAC API with `pystac-client`, `planetary-computer` and `rasterio`. Stream only the county bounding box from each Cloud-Optimized GeoTIFF (COG). Never download a full unclipped satellite tile.

For training, use the MODIS 250 m vegetation indices (`modis-13Q1-061`, 2000–present). They cover 20 or more seasons, including the 2012 drought.

For the notebook, provide a helper that fetches a clear RGB and NDVI patch for any selected county and week from 2015 onward. Use Sentinel-2 (`sentinel-2-l2a`) or HLS. For earlier years, including 2012, return MODIS NDVI. Cache each patch locally for plotting.

## 5. Features and models

### Weekly county features

Write one row to `data/features.parquet` per `(county_fips, year, week)` for weeks 18–42. Set `as_of_date` to that week’s Monday. Use only satellite scenes and weather files published on or before `as_of_date`.

- Mask cloudy pixels before calculating county NDVI. Include `ndvi_mean`, `ndvi_p10`, `ndvi_p90`, `ndvi_change_14d` and `valid_sat_pct` (the share of cloud-free pixels).
- Include cumulative precipitation, growing degree days (GDD), the count of days with a maximum temperature above 30 °C, mean and maximum vapor pressure deficit (VPD), and a VPD × dry-spell interaction.

### Training and validation

Fit a linear yield trend for each county using only years earlier than the test year. Predict `yield_pct_dev`, the percentage deviation from that trend. Do not train directly on raw yields in bu/acre.

Fit quantile LightGBM at `alpha = 0.10, 0.50, 0.90`. Include a Ridge or linear regression baseline. Use leave-one-year-out cross-validation (LOYO), expanding-window walk-forward validation, or both. Never use random train/test splits.

Print out-of-sample RMSE for weeks 22, 28, 34 and 40 alongside RMSE for the naive linear trend. Report performance separately for the 2012 drought and the wet 2019 season, when planting was late.

### Model 2 forecast file

Write out-of-sample predictions to `data/predictions.parquet` with these exact columns, in order.

`as_of_date`, `year`, `week`, `county_fips`, `trend_yield_bpa`, `pred_p10_bpa`, `pred_p50_bpa`, `pred_p90_bpa`, `pred_pct_dev`, `delta_7d_bpa`, `actual_yield_bpa`, `valid_sat_pct`, `is_oos`

## 6. Jupyter notebook

Build `notebooks/explore_model1.ipynb` as a classic Jupyter notebook using `ipywidgets` and `matplotlib`. Load `data/features.parquet`, `data/predictions.parquet` and `data/model1_lgbm.pkl`. Run all training outside the notebook.

1. **Imagery and weather.** Provide `County` and `Year` dropdowns and a `Week` slider spanning 18–42. Use contrasting seasons such as 2012 and 2023 for the default comparison. Show the cached satellite RGB or masked NDVI patch beside that season’s cumulative rainfall, extreme heat days and VPD through the selected week.
2. **Weekly yield forecasts.** Plot `pred_p50_bpa` for weeks 18–42. Shade the P10–P90 interval and overlay both the county trend (`trend_yield_bpa`) and the final harvest yield (`actual_yield_bpa`).
3. **What-if forecasts.** Provide three sliders labeled `NDVI Shift %`, `Heat Days Shift` and `Rainfall Shift %`. When a slider moves, pass the changed inputs for the selected week through `model1_lgbm.pkl`. Immediately show the updated P10, P50 and P90 yield estimates and the change from baseline.

## 7. Build order and acceptance checks

Complete and verify each step before starting the next.

1. **Set up the project.** Create `pyproject.toml`, `.gitignore`, `.env.example`, `README.md` and the empty Python modules. Confirm the dependencies install successfully.
2. **Run Story County.** Run `ingest.py`, `features.py` and `train.py` in that order for Story County, Iowa (FIPS `19169`), for 2005–2024. The second run of `ingest.py` must make zero PRISM HTTP requests. Training must beat the naive trend baseline in July–August and produce `data/predictions.parquet`.
3. **Test for leakage.** Write three `pytest` tests in `tests/test_leakage.py`. Check that a cached PRISM file prevents another download, that changing the yield in year `Y + 1` leaves detrended targets and predictions in year `Y` unchanged, and that every row in `features.parquet` uses only timestamps on or before `as_of_date`.
4. **Verify the notebook.** Build `notebooks/explore_model1.ipynb`, check that all widgets and satellite patches render correctly in JupyterLab, and clear the cell outputs before the final commit.
5. **Add counties.** After steps 2–4 pass, expand the county list constant in `ingest.py` to 10–25 leading Corn Belt counties across Iowa, Illinois, Nebraska, Minnesota and Indiana. Check runtime and accuracy again.
