# Weekly US Corn Yield Forecasting (Model 1)

Model 1 produces weekly county-level forecasts of US corn grain yield in bushels per acre (bu/acre), issued every Monday from May through October (ISO weeks 18 to 42). Alongside a median estimate (`P50`), it outputs a calibrated 80% prediction interval (`P10` to `P90`).

This README gives an overview of the statistical formulation, the domain inputs, and the backtest results for collaborators coming from a math or statistics background. All plots below are exported from [`notebooks/explore_model1.ipynb`](notebooks/explore_model1.ipynb).

## Setup of the problem

Corn in the US Corn Belt is planted in May, pollinates (silks) in July, fills kernels in August, and is harvested in October. Official county yields from the USDA are not released until early the next year.

For a county `c`, harvest year `y`, and Monday forecast date in week `w` (weeks 18 to 42, at 00:00 UTC), we condition only on data published on or before that Monday and estimate the 10th, 50th, and 90th conditional quantiles of final yield:

$$
\hat{Q}_\tau(Y_{c,y} \mid \mathcal{F}_{c,y,w}), \qquad \tau \in \{0.10,\; 0.50,\; 0.90\}
$$

Every forecast is out-of-sample: for test year `y`, all trend parameters, feature normalizers, regression models, shrinkage weights, and conformal adjustments are fitted using only earlier years whose yields were available before week 18 of year `y`.

Three properties shape the modeling choices:

- Small effective sample size. There are 25 weekly rows per county-year, but only one harvest outcome per county per year, and nearby counties share the same regional weather.
- Secular trend. Better seed genetics and agronomy push average corn yields up by roughly 1.5 to 2.0 bu/acre per year.
- Varying signal across the season. May weather has almost no predictive power for October harvest, whereas July heat and summer rainfall matter much more.

## Model overview

### 1. Robust detrending

Rather than predicting raw bu/acre directly, we first estimate a pre-season trend and model percentage deviations from it. Standard OLS trends are fragile here because a single severe drought near the end of the training window (like 2012) has high leverage and pulls the trend line down.

Inside each walk-forward fold, we fit a penalized 1D Huber M-estimator (`epsilon = 1.35`, MAD scale, ridge penalty `alpha = 10`) via iteratively reweighted least squares, constrained to a non-negative slope:

$$
(\hat{\beta}_0, \hat{\beta}_1) = \arg\min_{\beta_0,\, \beta_1 \ge 0} \sum_i \rho_{\mathrm{Huber}}\!\left(\frac{y_i - (\beta_0 + \beta_1 \tilde{t}_i)}{\hat{\sigma}}\right) + \frac{\alpha}{2}\beta_1^2
$$

When multiple counties are in the dataset, each county's local slope is shrunk toward the pooled regional Huber slope:

$$
\hat{\beta}_{1,c} = w_c \hat{\beta}_{1,c}^{\mathrm{local}} + (1 - w_c)\hat{\beta}_1^{\mathrm{regional}}, \qquad w_c = \frac{n_c}{n_c + 10}
$$

All models predict the percentage deviation from this out-of-sample trend:

$$
d_{c,y} = 100 \left(\frac{Y_{c,y}}{\hat{T}_{c,y}} - 1\right)
$$

Predicted quantile deviations are mapped back to bu/acre via `max(0, T * (1 + d / 100))`.

![Robust trend vs harvests and stage signal weight](docs/figures/01_trend_and_stages.png)

Left: Story County's out-of-sample Huber trend (dashed line) compared to final USDA harvests. Green markers are above-trend years and red markers are stress years such as the 2012 drought and the 2020 derecho/drought. Right: for the 2024 fold of the offline station backtest, the bars show how much weight the model puts on weather signals in each growth stage (0% in early stages, rising to 45% in Grain Fill and 90% in Maturity), while the orange line shows the `P10` to `P90` interval width narrowing as signal arrives.

### 2. Weather and satellite features as county-week anomalies

Raw cumulative weather mixes calendar time with weather stress: 200 mm of rain can mean planting delays in May, or drought if that is the cumulative total by August. Inside each fold, every continuous feature is standardized against that county's historical mean and standard deviation for week `w` (falling back to cross-county week moments when history is short), clipped to `[-4, 4]`, with missing values set to 0:

$$
z_{c,y,w}^{(j)} = \min\!\left(4,\; \max\!\left(-4,\; \frac{x_{c,y,w}^{(j)} - \hat{\mu}_{c,w}^{(j)}}{\hat{\sigma}_{c,w}^{(j)}}\right)\right)
$$

Because both drought and spring flooding hurt corn yield, each standardized precipitation feature is paired with its square to allow an inverted-U response.

A quick translation of the domain features used in the full pipeline:

| Group | Features | Meaning |
| --- | --- | --- |
| Useful heat | `gdd_cum` | Growing Degree Days: daily average of `Tmin` and `Tmax` clipped to `[10, 30]` C, minus 10 C, summed over the season. |
| Heat stress | `heat_days`, `edd_30c`, `edd_repro_30c`, `tmin_warm_nights` | Days with `Tmax > 30` C, excess degree days `(Tmax - 30)+` (especially in July-August pollination), and warm nights (`Tmin > 20` C). |
| Air dryness | `vpd_mean_kpa`, `vpd_14d_kpa`, `dry_spell_days`, `vpd_dry_spell` | Vapor Pressure Deficit (VPD, kPa) measures atmospheric drying power. `vpd_dry_spell` multiplies consecutive dry days by the mean VPD during that active dry spell. |
| Rainfall timing | `precip_cum_mm`, `precip_spring_mm`, `precip_repro_mm`, `precip_14d_mm` | Cumulative rain split into planting (Apr-May), reproductive window (Jun 15-Aug 15), and recent 14 days. |
| Satellite canopy | `ndvi_mean` (`p10`, `p90`), `ndvi_change_14d`, `evi_mean`, `nirv_mean`, `lswi_mean` | Cloud-masked MODIS 250 m optical indices: NDVI `(NIR - Red)/(NIR + Red)` for greenness, EVI to reduce high-biomass saturation, NIRv (`NDVI * NIR`) for photosynthetic activity, and LSWI `(NIR - MIR)/(NIR + MIR)` for leaf water. `ndvi_change_14d` is scaled by actual elapsed days between composites. |
| Crop mask | USDA CDL mask | Strictly prior-year (`< y`) 30 m crop-type maps used to restrict both MODIS pixels and PRISM weather averages to active row crops rather than towns or forests. |
| Crop surveys | `pct_planted`, `pct_silking`, `pct_good_excellent` | Optional weekly state-level USDA Crop Progress and Condition reports. |

The repository also bundles an offline Story County backtest using USDA yields and completed-month rainfall and temperature from one weather station (Ames 8 WSW). It runs through the exact same detrending, standardization, stage modeling, shrinkage, and conformal calibration code, without needing API keys or downloads.

### 3. Stage-localized models and empirical-Bayes shrinkage

Instead of pooling all 25 weeks into a single model, the season is split into 5 growth stages: Planting (18-22), Vegetative (23-26), Silking (27-31), Grain Fill (32-36), and Maturity (37-42). For stage `s` with midpoint `w_s`, training rows within 6 weeks receive Gaussian horizon weights:

$$
K_s(w) = \exp\!\left(-\frac{(w - \bar{w}_s)^2}{2 h^2}\right), \qquad h = 3
$$

Weights are normalized inside every `(county, year)` so each independent harvest has equal total weight regardless of how many weeks were observed.

We compare three models on identical inputs: the pre-season Huber trend (`d = 0`), an L2-regularized Ridge regression, and quantile LightGBM (whose tree depth, leaves, minimum leaf size, and L2 penalty scale with the number of independent county-years rather than weekly rows).

To keep early-season noise from hurting accuracy, an inner year-blocked cross-validation (refitting the trend inside each inner fold so residuals include trend-extrapolation error) computes an empirical-Bayes shrinkage factor for each stage:

$$
\lambda_s = \min\!\left(1,\; \max\!\left(0,\; \frac{\langle \hat{d}_s^{\mathrm{oof}},\, d^{\mathrm{loyo}} \rangle}{\|\hat{d}_s^{\mathrm{oof}}\|_2^2 + \varepsilon}\right)\right)
$$

When out-of-fold predictions have no positive correlation with actual yield deviations, `lambda_s` drops to 0 and the stage stays on the county trend.

### 4. Conformalized quantile intervals

Tree-based quantile estimates tend to be too narrow on small samples. Using the inner out-of-fold residuals, we calibrate the `P10` and `P90` bounds with asymmetric Conformalized Quantile Regression (CQR):

$$
E_i^{-} = \lambda_s \hat{q}_{0.10}(x_i) - d_i^{\mathrm{loyo}}, \qquad E_i^{+} = d_i^{\mathrm{loyo}} - \lambda_s \hat{q}_{0.90}(x_i)
$$

$$
\hat{C}_{0.10}(x) = \lambda_s \hat{q}_{0.10}(x) - \hat{Q}_{0.90}(E^{-}), \qquad \hat{C}_{0.90}(x) = \lambda_s \hat{q}_{0.90}(x) + \hat{Q}_{0.90}(E^{+})
$$

The finite-sample conformal quantile level `0.90 * (n + 1) / n` uses `n` equal to the number of independent years (blended with a Student-t quantile when fewer than 10 years are available) so spatial correlation across counties does not cause under-coverage.

### 5. Point-in-time cutoffs

Public archives overwrite older files: PRISM replaces provisional grids with stable ones about 6 months later, MODIS Collection 6.1 reprocessed historical scenes, and USDA NASS updates timestamps after 5-year Census revisions. Filtering historical data strictly on archive overwrite timestamps discards decades of training data.

The pipeline supports two modes via `--availability-mode`:

- `operational` (default): enforces realistic publication lags from the observation date (PRISM +42h UTC, MODIS +3 days after composite end, NASS Crop Progress +45h, annual yields available by March 15 of the following year), while always honoring true `available_at` timestamps on any user-archived real-time snapshots (`*_vintages.parquet`).
- `strict`: filters strictly on archive release/overwrite timestamps.

Weather aggregation requires at least 90% daily completeness per window so a single missing day does not wipe out a whole season, while real outages still return `NaN`.

## Notebook walkthrough (Story County backtest, 2005-2024)

### Contrasting seasons: 2012 drought vs. 2023 harvest

![Contrasting Story County seasons: 2012 drought vs 2023 strong harvest](docs/figures/02_contrasting_seasons.png)

Plotting 2012 and 2023 on the same y-axis shows the forecast starting near the pre-season trend and shifting once summer weather completes, with both final harvests inside the `P10` to `P90` band.

### Inputs against historical normal (2012, Week 38)

![2012 Week 38 rainfall and temperature vs county historical normal](docs/figures/03_inputs_2012_wk38.png)

Weather curves are shown over the county's 25th to 75th percentile historical range across other years, stopping at the selected Monday (the shaded right side is hidden future data). In 2012, cumulative rain drops well below normal by July while monthly mean daily highs pass 33 C.

### Forecast trajectory and LightGBM split drivers

![2012 weekly yield forecast trajectory and top LightGBM drivers](docs/figures/04_trajectory_and_drivers.png)

The left panel tracks the weekly forecast and marks the selected week. The right panel shows relative tree split gain for the active stage's median model. In Maturity, the quadratic summer and spring rainfall terms dominate, reflecting the nonlinear penalty on both drought and excess wetness. When a stage has 0% weather weight, the right panel notes that the model is holding on the county trend.

### Sensitivity explorer

![Observational sensitivity explorer for 2012 Week 38 with +50% rainfall shift](docs/figures/05_sensitivity_explorer.png)

The notebook includes sliders to shift weather (or vegetation and heat days in full mode) for a chosen week, moving correlated sub-seasonal features together. This is observational sensitivity of the fitted function rather than a causal simulation, since rainfall, temperature, VPD, and canopy greenness move together in nature. Because LightGBM uses shallow trees, predictions move in steps at split thresholds. Above, shifting 2012 Week 38 rainfall by +50% under the 2024 fold lifts the median estimate from 161.0 to 177.9 bu/acre (+16.8).

## Backtest verification

The numbers below come from 486 out-of-sample county-weeks across 20 Story County harvests (2005-2024) in the bundled Ames-station backtest.

RMSE skill is `100 * (1 - RMSE_model / RMSE_trend)`, where positive values beat the robust trend. The 90% skill confidence interval uses a year-clustered block bootstrap (400 resamples of whole years) so correlated weeks are not treated as independent observations. Quantiles are also checked with pinball loss against an out-of-fold climatological trend-quantile baseline:

$$
\rho_\tau(u) = \max(\tau u,\; (\tau - 1)u), \qquad u = y - \hat{q}_\tau
$$

### Point accuracy

| Period | Forecasts (Harvests) | Model | MAE (bu/ac) | RMSE (bu/ac) | Bias | RMSE skill (%) | 90% year-clustered CI |
| --- | ---: | --- | ---: | ---: | ---: | ---: | --- |
| All weeks | 486 (20) | LightGBM median | 17.33 | 20.66 | -0.52 | +0.73% | [-4.0%, +3.0%] |
| | | Ridge | 17.79 | 21.13 | -0.70 | -1.52% | [-7.5%, +1.4%] |
| | | Robust trend | 17.39 | 20.81 | -0.12 | 0.00% | baseline |
| July-August | 178 (20) | LightGBM median | 17.51 | 20.88 | -0.29 | -0.46% | [-2.0%, +0.4%] |
| | | Ridge | 17.57 | 20.96 | -0.31 | -0.82% | [-2.0%, -0.2%] |
| | | Robust trend | 17.37 | 20.79 | -0.17 | 0.00% | baseline |
| Week 40 (Maturity) | 20 (20) | LightGBM median | 16.86 | 19.75 | -1.77 | +5.02% | [-12.7%, +15.3%] |
| | | Ridge | 18.71 | 21.75 | -2.36 | -4.57% | [-25.9%, +8.0%] |
| | | Robust trend | 17.36 | 20.79 | -0.01 | 0.00% | baseline |
| 2012 drought | 24 (1) | LightGBM median | 14.92 | 15.03 | +14.92 | +5.68% | n < 5 yrs |
| | | Robust trend | 15.93 | 15.93 | +15.93 | 0.00% | baseline |
| 2019 wet spring | 24 (1) | LightGBM median | 0.97 | 1.14 | -0.23 | +19.19% | n < 5 yrs |
| | | Robust trend | 1.41 | 1.41 | -1.41 | 0.00% | baseline |

![Out-of-sample RMSE and MAE by week across the growing season](docs/figures/06_accuracy_by_week.png)

In this single-county monthly-weather test, shrinkage prevents early-season overfitting (keeping RMSE flat near the trend instead of blowing up) and LightGBM beats both Ridge and the trend once full summer weather arrives in Maturity (Week 40 RMSE 19.75 vs. 20.79). The wide bootstrap CI on `n = 20` single-county years reflects the small sample size and motivates running the full 15-county Corn Belt panel with daily PRISM and MODIS data.

### Interval calibration

Across all 486 forecasts, 393 actual harvests (80.9%) fell inside the `P10` to `P90` interval (target 80.0%), with an average width of 48.8 bu/acre.

| Quantile | Target (%) | Harvest <= Quantile (%) | Pinball loss (bu/ac) | Climatology pinball | Pinball skill (%) |
| --- | ---: | ---: | ---: | ---: | ---: |
| P10 | 10.0 | 13.99 | 4.42 | 4.78 | +7.57% |
| P50 | 50.0 | 47.12 | 8.67 | 8.69 | +0.32% |
| P90 | 90.0 | 94.86 | 3.31 | 3.29 | -0.75% |

![Empirical coverage reliability and P10-P90 width across the season](docs/figures/07_calibration_coverage.png)

Empirical coverage stays close to 80% across every stage of the season (up from 50.6% before CQR calibration), and downside `P10` pinball loss improves by 7.6% over historical climatology.

### Predicted vs. recorded harvest at Week 40

![Week 40 predicted median and P10-P90 ranges vs recorded USDA harvests](docs/figures/08_scatter_week40.png)

Each point is one Story County harvest at Week 40, with vertical lines showing its `P10` to `P90` range. Lines crossing the dashed diagonal indicate harvests covered by the forecast interval.

## Running the project

Requirements: Python 3.11 (or 3.12) and [`uv`](https://docs.astral.sh/uv/). On macOS, install OpenMP (`brew install libomp`) if LightGBM reports a missing `libomp.dylib`.

### Offline notebook and tests

```sh
make setup
source .venv/bin/activate
make check
jupyter lab notebooks/explore_model1.ipynb
```

Open [`notebooks/explore_model1.ipynb`](notebooks/explore_model1.ipynb) and run all cells. With no local `data/predictions.parquet`, it loads the bundled Story County backtest automatically.

### Full satellite and PRISM pipeline

Request a free [USDA NASS Quick Stats key](https://quickstats.nass.usda.gov/api), copy `.env.example` to `.env`, and set `NASS_API_KEY`.

For Story County (FIPS `19169`, 2005-2024):

```sh
python src/ingest.py
python src/features.py
python src/train.py
make check
```

For the 15-county Corn Belt panel (IA, IL, NE, MN, IN):

```sh
python src/ingest.py --corn-belt
python src/features.py --corn-belt
python src/train.py
```

Pass `--availability-mode strict` to `src/features.py` and `src/train.py` to filter on archive revision timestamps instead of operational latencies. To rebuild the bundled station backtest from the CSVs under `notebooks/example/`, run `python notebooks/example_data.py`.

## Repository layout

```text
.
├── README.md
├── THEORETICAL_CHANGES.md   # Detailed rationale for the modeling and data-integrity changes
├── spec.md                  # Initial project specification
├── Makefile
├── pyproject.toml
├── docs/figures/            # Plots exported from the notebook
├── src/
│   ├── ingest.py            # Cached downloads for NASS, PRISM, MODIS, CDL, and Sentinel-2
│   ├── features.py          # Monday 00:00 UTC cutoffs, crop masking, weather and optical features
│   └── train.py             # Huber detrending, anomaly normalization, stage shrinkage, and CQR
├── notebooks/
│   ├── explore_model1.ipynb # Interactive forecast explorer and sensitivity sandbox
│   ├── example_data.py      # Loader and builder for the bundled Ames station backtest
│   └── example/             # Story County yields, Ames weather CSV, and saved example models
└── tests/
    └── test_leakage.py      # 7 tests covering caching, leakage, cutoffs, CQR, and notebook execution
```

## Data sources

- Gridded weather: PRISM Climate Group, Oregon State University ([PRISM FAQ](https://prism.oregonstate.edu/faq/)).
- Satellite imagery and crop masks: MODIS (`MOD13Q1`/`MYD13Q1` Collection 6.1, [DOI](https://doi.org/10.5067/MODIS/MOD13Q1.061)), Sentinel-2 L2A, and USDA Cropland Data Layer via Microsoft Planetary Computer.
- Yields and crop progress: USDA NASS Quick Stats API (this product uses the NASS API but is not endorsed or certified by NASS).
- Bundled Ames station data: [IEM rainfall](https://mesonet.agron.iastate.edu/climodat/index.phtml?network=IACLIMATE&report=17&station=IA0200), [IEM mean temperature](https://mesonet.agron.iastate.edu/climodat/index.phtml?network=IACLIMATE&report=16&station=IA0200), [NOAA GHCN-Daily highs](https://www.ncei.noaa.gov/pub/data/ghcn/daily/all/USC00130200.dly), [Story County yields](https://www.argenfields.com/us-farmland-data/iowa/story-county), [Iowa State Extension](https://www.extension.iastate.edu/agdm/crops/pdf/a1-12.pdf).
